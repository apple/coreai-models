# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

"""Compare single-layer MoE outputs across a rounded top-k boundary."""

import logging
import warnings
from itertools import combinations

import torch
from typing_extensions import override

from ..common.types.dependency_types import PRECISION_IN_SOURCE, Tensor
from ..common.types.source_types import Author, Precision, Source, SourceConfig
from ..common.utils.test import _to_numpy
from .model import Model

# The 8–20 token fixtures needed at most three alternate rows per comparison
# across the seed sweeps, including GPT-OSS bf16 seeds 379 and 5284.
_MAX_ROUTE_SWAPS = 3


def _plausible_routes(logits: torch.Tensor, k: int, margin: float) -> set[tuple[int, ...]]:
    """Return top-k expert sets, including the winner when the cutoff is clear."""
    values, order = logits.sort(descending=True)
    if k == len(values) or values[k - 1] - values[k] > margin:
        return {tuple(sorted(order[:k].tolist()))}
    fixed = order[values > values[k] + margin].tolist()
    candidates = order[(values <= values[k] + margin) & (values >= values[k - 1] - margin)]
    routes = set()
    for choice in combinations(candidates.tolist(), k - len(fixed)):
        route = (*fixed, *choice)
        # In a multi-way tie, two experts on opposite edges of the band
        # can still be too far apart to swap.
        excluded = next(i for i in order.tolist() if i not in route)
        if logits[excluded] - logits[list(route)].min() <= margin:
            routes.add(tuple(sorted(route)))
    return routes


def _router_logits(
    model: torch.nn.Module, inputs: dict[str, Tensor], router: torch.nn.Module
) -> torch.Tensor:
    """Run the entire HF layer so the logits include rounding upstream of the router."""
    captured: list[torch.Tensor] = []
    with router.register_forward_hook(lambda _, args, out: captured.append(out[0])):
        model(**inputs)
    (logits,) = captured
    return logits.float()


class MoELayerModel(Model):
    """Parity tests with one top-k router and one hidden-state output."""

    _hf_router_path: str

    def _hf_layer(
        self, precision: Precision
    ) -> tuple[torch.nn.Module, dict[str, Tensor], torch.nn.Module]:
        config = SourceConfig(author=Author.oss, precision=precision)
        model = self.source_model(config)
        return model, self.reference_inputs(config), model.get_submodule(self._hf_router_path)

    @override
    @torch.no_grad()
    def _comparison_reference(
        self,
        actual: dict[str, Tensor],
        desired: dict[str, Tensor],
        precision: Precision,
        rtol: float,
        atol: float,
    ) -> dict[str, Tensor]:
        (output,) = actual.values()
        ((name, reference),) = desired.items()
        actual_tensor = torch.as_tensor(_to_numpy(output))
        reference_tensor = torch.as_tensor(_to_numpy(reference))
        if actual_tensor.shape != reference_tensor.shape or torch.equal(
            actual_tensor, reference_tensor
        ):
            return desired

        with torch.random.fork_rng(devices=[]):
            fp32 = self._hf_layer(Precision.f32)
            tested = fp32 if precision == Precision.f32 else self._hf_layer(precision)
        logits32 = _router_logits(*fp32)
        logits = logits32 if precision == Precision.f32 else _router_logits(*tested)
        model, inputs, router = tested
        # Apply the five-epsilon near-tie allowance separately to each reference.
        # Upstream rounding can move the cutoff further. Mixtral seed 216 swaps
        # at 4.94 bf16 epsilons, and seed 808 ties in bf16 despite a float32
        # gap of 10.00 bf16 epsilons (#662).
        eps = torch.finfo(PRECISION_IN_SOURCE[Source.torch][precision]).eps
        margin = 5 * eps
        actual_rows = actual_tensor.flatten(0, 1)
        result = reference_tensor.flatten(0, 1).clone()
        swapped = []
        for token, row in enumerate(logits32):
            # Keep whole routes from each reference. A change in rank within
            # the same expert set is not a change of route.
            routes = _plausible_routes(row, router.top_k, margin)
            if precision != Precision.f32:
                routes.update(_plausible_routes(logits[token], router.top_k, margin))
            if len(routes) == 1:
                continue
            # At Mixtral seed 32, four rows looked closer to other routes
            # despite identical expert IDs. Keep the original reference for
            # differences within one epsilon at the row's peak magnitude.
            if (actual_rows[token] - result[token]).abs().max() <= eps * result[token].abs().max():
                continue
            candidates = torch.stack(
                [_replay_row(model, inputs, router, token, route) for route in sorted(routes)]
            )
            # Require both backends to match distinct, complete HF rows.
            # Never splice individual elements or mutate cached runner outputs.
            actual_route = _match_route(actual_rows[token], candidates, rtol, atol)
            reference_route = _match_route(result[token], candidates, rtol, atol)
            if actual_route is None or reference_route is None or actual_route == reference_route:
                continue
            result[token] = candidates[actual_route]
            swapped.append(divmod(token, reference_tensor.shape[1]))
        if swapped:
            message = (
                f"{self.model_name} ({precision}) used alternate MoE routes for "
                f"{len(swapped)}/{len(result)} tokens at (batch, token) indices {swapped}"
            )
            if len(swapped) > _MAX_ROUTE_SWAPS:
                raise AssertionError(f"{message}, exceeding the limit of {_MAX_ROUTE_SWAPS}")
            if len(swapped) == _MAX_ROUTE_SWAPS:
                warnings.warn(message, stacklevel=4)
            else:
                logging.getLogger(__name__).info(message)
        return {name: result.view_as(reference_tensor)}


def _match_route(
    row: torch.Tensor, candidates: torch.Tensor, rtol: float, atol: float
) -> int | None:
    """Find the nearest route among those passing the full elementwise check."""
    errors = (candidates - row).abs()
    close = (errors <= atol + rtol * candidates.abs()).all(dim=-1)
    if not close.any():
        return None
    return int(errors.square().sum(-1).masked_fill(~close, torch.inf).argmin())


def _replay_row(
    model: torch.nn.Module,
    inputs: dict[str, Tensor],
    router: torch.nn.Module,
    token: int,
    route: tuple[int, ...],
) -> torch.Tensor:
    """Run the HF layer with just this token's selection overridden."""

    def select(
        module: torch.nn.Module,
        _args: tuple[torch.Tensor, ...],
        output: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        logits, scores, indices = output
        indices = indices.clone()
        scores = scores.clone()
        indices[token] = torch.tensor(route)
        row = logits[token].float()
        if getattr(module, "norm_topk_prob", True):
            scores[token] = row[indices[token]].softmax(-1)
        else:
            scores[token] = row.softmax(-1)[indices[token]]
        return logits, scores, indices

    with router.register_forward_hook(select):
        return model(**inputs).flatten(0, 1)[token].float()
