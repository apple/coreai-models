# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

"""Regression tests for the top-k boundary in MoE layer comparisons."""

import logging
from unittest.mock import patch

import pytest
import torch

from tests._runner_infra.common.types.export_types import Backend
from tests._runner_infra.common.types.run_types import RunConfig
from tests._runner_infra.common.types.source_types import Precision, SourceConfig
from tests._runner_infra.models.moe import _plausible_routes
from tests._runner_infra.testing_utils import randn_linear_weight
from tests.test_model_units.test_models.test_macos_layers.test_mixtral import MixtralSparseMoeBlock


def test_multiway_boundary():
    logits = torch.tensor([3.0, 1.01, 1.0, 0.99, -1.0])
    # The closest swap is within 0.015. Dropping 1.01 for 0.99 needs 0.02.
    assert _plausible_routes(logits, 3, 0.015) == {(0, 1, 2), (0, 1, 3)}
    assert _plausible_routes(logits, 3, 0.025) == {(0, 1, 2), (0, 1, 3), (0, 2, 3)}
    assert _plausible_routes(logits, 1, 0.025) == {(0,)}
    assert _plausible_routes(logits, 5, 0.025) == {(0, 1, 2, 3, 4)}
    # A rank change inside the top k leaves the same expert set.
    assert _plausible_routes(torch.tensor([1.0, 2.0, 0.0]), 2, 0.025) == {(0, 1)}


def test_route_parity(tmp_path, monkeypatch, recwarn, caplog):
    # Token 0 has an exact tie, token 1 has a clear winner. Each expert
    # writes a different pair of values, so a mixture cannot match either.
    layer = MixtralSparseMoeBlock(
        tmp_path,
        hidden_size=2,
        intermediate_size=1,
        num_local_experts=3,
        top_k=1,
        batch_size=4,
        seq_len=2,
    )
    layer.reference_inputs(SourceConfig())["x"].copy_(torch.eye(2))
    layer._moe_gate_weight.copy_(torch.tensor([[1.0, 1.0], [1.0, 0.0], [-1.0, -1.0]]))
    layer._switch_gate_proj_weight.fill_(1)
    layer._switch_up_proj_weight.fill_(1)
    weights = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    layer._switch_down_proj_weight.copy_(weights.unsqueeze(-1))
    first, second, third = weights * torch.nn.functional.silu(torch.tensor(1.0))
    desired = first.repeat(4, 2, 1)
    actual = desired.clone()
    actual[:2, 0] = second
    original = desired.clone()

    def outputs(run_config):
        return {}, {"sum": actual} if run_config.backend == Backend.coreai else {"out": desired}

    monkeypatch.setattr(layer, "generate_reference_io", outputs)
    runtime = RunConfig(backend=Backend.coreai)
    exported = RunConfig(backend=Backend.torch_export)
    with (
        caplog.at_level(logging.INFO, logger="tests._runner_infra.models.moe"),
        patch.object(layer, "_hf_layer", wraps=layer._hf_layer) as build,
    ):
        layer.validate(runtime, exported)
        build.assert_called_once_with(Precision.f32)
    assert not recwarn
    assert "2/8 tokens at (batch, token) indices [(0, 0), (1, 0)]" in caplog.text

    # Count swaps across the batch, independently for each comparison.
    actual[2, 0] = second
    layer.validate(runtime, exported)
    assert len(recwarn) == 1
    message = str(recwarn.pop(UserWarning).message)
    assert "MixtralSparseMoeBlock (f32)" in message
    assert "3/8 tokens" in message
    assert "[(0, 0), (1, 0), (2, 0)]" in message
    actual[3, 0] = second
    with pytest.raises(AssertionError, match=r"4/8 tokens.*\(3, 0\).*limit of 3"):
        layer.validate(runtime, exported)
    torch.testing.assert_close(desired, original)
    actual[1:, 0] = first

    # Alternate rows must still pass the signal checks.
    actual[0, 0, 0] += 0.1
    with pytest.raises(AssertionError, match="PSNR"):
        layer.validate(runtime, exported, atol=0.2, psnr_threshold=60)
    actual[0, 0] = second

    for bad in (third, torch.stack([first[0], second[1]]), second + 0.01):
        actual[0, 0] = bad
        with pytest.raises(AssertionError, match="all elements close"):
            layer.validate(runtime, exported)
    actual[0, 0] = second
    desired[0, 0] = third
    with pytest.raises(AssertionError, match="all elements close"):
        layer.validate(runtime, exported)
    assert not recwarn

    # A valid swap at token 0 must not hide a wrong choice at token 1.
    desired.copy_(original)
    actual[0, 1] = second
    with pytest.raises(AssertionError, match="all elements close"):
        layer.validate(runtime, exported)
    assert not recwarn


def test_rounding_does_not_count_as_four_swaps(tmp_path):
    # Mixtral seed 32 had identical expert IDs but different nearest replays.
    layer = MixtralSparseMoeBlock(
        tmp_path,
        hidden_size=2,
        intermediate_size=1,
        num_local_experts=2,
        top_k=1,
        batch_size=1,
        seq_len=4,
    )
    layer.reference_inputs(SourceConfig())["x"].fill_(1)
    layer._moe_gate_weight.zero_()
    layer._switch_gate_proj_weight.fill_(0.5)
    layer._switch_up_proj_weight.fill_(0.5)
    weights = torch.tensor([[1.0, 2.0], [1.0 + torch.finfo(torch.bfloat16).eps, 2.0]])
    layer._switch_down_proj_weight.copy_(weights.unsqueeze(-1))
    scale = torch.nn.functional.silu(torch.tensor(1.0, dtype=torch.bfloat16))
    first, second = (weights.bfloat16() * scale).float()
    desired = {"out": first.repeat(1, 4, 1)}
    actual = {"sum": second.repeat(1, 4, 1)}
    assert not torch.equal(first, second)
    result = layer._comparison_reference(actual, desired, Precision.bf16, 0.2, 0.2)
    assert torch.equal(result["out"], desired["out"])


@pytest.mark.parametrize(
    "second,third,accept_bf16",
    [
        ((0.0, 0.0), (-0.02, 0.0), True),
        # Mixtral seed 216 was close to the five-epsilon cutoff.
        ((0.0, 0.0), (-4.94 * torch.finfo(torch.bfloat16).eps, 0.0), True),
        # Same float32 gap. Only the first pair ties after rounding the weights.
        ((0.0, 0.0), (31.95, -32.0), True),
        ((0.0, 0.0), (-0.05, 0.0), False),
        # Both gaps exceed five epsilons, but rounding 32.125 to 32 flips the winner.
        ((32.125, -32.0), (0.0625, 0.0), True),
    ],
)
def test_top_two_replay_uses_reference_gaps_and_selected_weights(
    tmp_path, second, third, accept_bf16, recwarn
):
    layer = MixtralSparseMoeBlock(
        tmp_path,
        hidden_size=2,
        intermediate_size=1,
        num_local_experts=3,
        top_k=2,
        batch_size=1,
        seq_len=1,
    )
    layer.reference_inputs(SourceConfig())["x"].fill_(1)
    layer._moe_gate_weight.copy_(torch.tensor([[1.0, 0.0], second, third]))
    layer._switch_gate_proj_weight.fill_(0.5)
    layer._switch_up_proj_weight.fill_(0.5)
    weights = torch.tensor([[1.0, 1.0], [5.0, 0.0], [0.0, 5.0]])
    layer._switch_down_proj_weight.copy_(weights.unsqueeze(-1))

    def mix(expert, logit):
        scores = torch.tensor([1.0, logit]).softmax(-1)
        return (scores @ weights[[0, expert]] * torch.nn.functional.silu(torch.tensor(1.0))).view(
            1, 1, 2
        )

    rounded = layer._moe_gate_weight.bfloat16().float().sum(dim=1)
    actual = {"sum": mix(2, rounded[2].item())}
    desired = {"out": mix(1, rounded[1].item())}
    bf16 = layer._comparison_reference(actual, desired, Precision.bf16, 0, 0.02)
    expected = actual["sum"] if accept_bf16 else desired["out"]
    torch.testing.assert_close(bf16["out"], expected, rtol=0, atol=0.02)
    for precision in (Precision.f16, Precision.f32):
        unchanged = layer._comparison_reference(actual, desired, precision, 0, 0.02)
        torch.testing.assert_close(unchanged["out"], desired["out"])
    assert not recwarn


def test_variance_preserving_expert_weights():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        expected = torch.randn(1, 3, 2, 16) / 4
        torch.manual_seed(42)
        torch.testing.assert_close(randn_linear_weight(1, 3, 2, 16), expected)
