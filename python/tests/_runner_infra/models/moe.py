# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

"""Compare single-layer MoE outputs across a rounded top-k boundary."""

from itertools import combinations

import torch
from typing_extensions import override

from ..common.types.dependency_types import PRECISION_IN_SOURCE, Tensor
from ..common.types.source_types import Author, Precision, Source, SourceConfig
from ..common.utils.test import _to_numpy
from .model import Model


def _plausible_routes(logits: torch.Tensor, k: int, margin: float) -> list[tuple[int, ...]]:
    """Only exchange experts whose float32 logits could cross the cutoff."""
    values, order = logits.sort(descending=True)
    if k == len(values) or values[k - 1] - values[k] > margin:
        return []
    fixed = order[values > values[k] + margin].tolist()
    candidates = order[(values <= values[k] + margin) & (values >= values[k - 1] - margin)]
    routes = []
    for choice in combinations(candidates.tolist(), k - len(fixed)):
        route = (*fixed, *choice)
        # In a multi-way tie, two experts on opposite edges of the band
        # can still be too far apart to swap.
        excluded = next(i for i in order.tolist() if i not in route)
        if logits[excluded] - logits[list(route)].min() <= margin:
            routes.append(route)
    return routes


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

        # Recompute the whole reference in float32, including attention upstream
        # of the router. Casting already rounded logits would miss near ties.
        with torch.random.fork_rng(devices=[]):
            fp32, inputs32, router32 = self._hf_layer(Precision.f32)
            model, inputs, router = self._hf_layer(precision)
        captured: list[torch.Tensor] = []
        with router32.register_forward_hook(lambda _, args, out: captured.append(out[0])):
            fp32(**inputs32)
        (logits,) = captured
        # Across seeds 0-99, observed route changes spanned gaps of up to
        # 4.01 bf16 and 4.21 f16 epsilons in these toy layers (#662).
        margin = 5 * torch.finfo(PRECISION_IN_SOURCE[Source.torch][precision]).eps
        actual_rows = actual_tensor.flatten(0, 1)
        result = reference_tensor.flatten(0, 1).clone()
        for token, row in enumerate(logits):
            routes = _plausible_routes(row, router.top_k, margin)
            if not routes:
                continue
            candidates = torch.stack(
                [_replay_row(model, inputs, router, token, route) for route in routes]
            )
            # Require both backends to match distinct, complete HF rows.
            # Never splice individual elements or mutate cached runner outputs.
            actual_route = _match_route(actual_rows[token], candidates, rtol, atol)
            reference_route = _match_route(result[token], candidates, rtol, atol)
            if actual_route is None or reference_route is None or actual_route == reference_route:
                continue
            result[token] = candidates[actual_route]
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
