# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

"""Tests for the iOS (Neural Engine) selected-experts primitive against the SwitchGLU math."""

import pytest
import torch

from coreai_models.primitives.ios.moe import (
    CENTERED_CODE_OFFSET,
    EXPERT_INPUT_SHIFT,
    SelectedExpertsSwiGLU,
    codes_affine_matmul,
    dequantize_affine_groups,
    exact_silu,
    pack_nibbles,
    packed_affine_matmul,
    quantize_affine_groups,
    unpack_nibbles,
)
from coreai_models.primitives.macos.switch import SwitchGLU


class TestAffineQuantization:
    """4-bit affine group quantization and nibble packing of expert weights."""

    def test_affine_round_trip_error(self):
        torch.manual_seed(0)
        w = torch.randn(6, 16, 128)
        q, s, b = quantize_affine_groups(w, bits=4, group_size=64)
        assert q.dtype == torch.uint8 and int(q.max()) <= 15
        assert s.shape == b.shape == (6, 16, 2)
        back = dequantize_affine_groups(q, s, b, torch.float32)
        # Half a step, plus the float16 rounding of scale and bias.
        bound = s.float().repeat_interleave(64, dim=-1) * 0.5 + 2e-3
        assert torch.all((back - w).abs() <= bound)

    def test_nibbles_round_trip(self):
        q = torch.randint(0, 16, (3, 5, 64), dtype=torch.uint8)
        packed = pack_nibbles(q)
        assert packed.shape == (3, 5, 32)
        assert torch.equal(packed[..., 0] & 0xF, q[..., 0])
        assert torch.equal(packed[..., 0] >> 4, q[..., 1])
        assert torch.equal(unpack_nibbles(packed), q)


class TestSelectedExperts:
    def test_matches_switch_glu(self):
        torch.manual_seed(0)
        d, f, e, k = 32, 24, 8, 3
        switch = SwitchGLU(d, f, e).eval()
        with torch.no_grad():
            for p in switch.parameters():
                p.normal_(0, 0.2)
        x = torch.randn(1, 1, 1, d)
        ids = torch.tensor([5, 0, 6])
        weights = torch.softmax(torch.randn(1, k), dim=-1)
        expected = switch(x.reshape(1, 1, d), ids.reshape(1, 1, k).to(torch.int32))
        expected = (expected.reshape(k, d) * weights.reshape(k, 1)).sum(0)
        layer = SelectedExpertsSwiGLU(d, k)
        out = layer(
            x,
            switch.gate_proj.weight[0][ids],
            switch.up_proj.weight[0][ids],
            switch.down_proj.weight[0][ids],
            weights,
        )
        torch.testing.assert_close(out.reshape(-1), expected, atol=1e-5, rtol=1e-5)

    def test_sum_runs_in_slot_order(self):
        torch.manual_seed(1)
        d, f, k = 64, 32, 4
        x = torch.randn(1, 1, 1, d).half()
        g, u = torch.randn(k, f, d).half() * 0.3, torch.randn(k, f, d).half() * 0.3
        dn = torch.randn(k, d, f).half() * 0.3
        w = torch.softmax(torch.randn(1, k), dim=-1).half()
        out = SelectedExpertsSwiGLU(d, k)(x, g, u, dn, w)
        acc = None
        scale = float(2**EXPERT_INPUT_SHIFT)
        xs = x.reshape(1, d) * scale
        for i in range(k):
            gate = (xs @ g[i].T) / scale
            y = (exact_silu(gate) * (xs @ u[i].T)) @ dn[i].T / scale
            y = y * w[0, i]
            acc = y if acc is None else acc + y
        assert torch.equal(out.reshape(-1), acc.reshape(-1))

    def test_scaling_and_exact_silu_keep_the_function(self):
        torch.manual_seed(2)
        d, f, k = 64, 32, 4
        x = torch.randn(1, 1, 1, d, dtype=torch.float64)
        g, u = torch.randn(k, f, d).double() * 0.3, torch.randn(k, f, d).double() * 0.3
        dn = torch.randn(k, d, f).double() * 0.3
        w = torch.softmax(torch.randn(1, k), dim=-1).double()
        out = SelectedExpertsSwiGLU(d, k)(x, g, u, dn, w)
        xr = x.reshape(1, d)
        want = sum(
            w[0, i] * (torch.nn.functional.silu(xr @ g[i].T) * (xr @ u[i].T)) @ dn[i].T
            for i in range(k)
        )
        torch.testing.assert_close(out.reshape(-1), want.reshape(-1), rtol=1e-12, atol=1e-12)
        z = torch.tensor([-1e4, -30.0, -11.5, 0.0, 3.0, 1e4], dtype=torch.float16)
        torch.testing.assert_close(
            exact_silu(z).float(), torch.nn.functional.silu(z.float()), rtol=2e-3, atol=2e-4
        )


class TestPackedAffine:
    """Packed 4-bit affine experts multiply without unpacking into input order."""

    @pytest.mark.parametrize("dtype,tol", [(torch.float32, 1e-5), (torch.float16, 2e-2)])
    def test_matmul_matches_dequantized_weights(self, dtype, tol):
        torch.manual_seed(0)
        k, rows, n, group = 3, 24, 128, 32
        codes = torch.randint(0, 16, (k, rows, n), dtype=torch.uint8)
        scale = (torch.rand(k, rows, n // group) * 0.1).to(dtype)
        bias = (torch.randn(k, rows, n // group) * 0.1).to(dtype)
        x = torch.randn(k, 1, n).to(dtype)
        w = dequantize_affine_groups(codes, scale, bias, torch.float32)
        expected = x.float() @ w.transpose(1, 2)
        actual = packed_affine_matmul(x, pack_nibbles(codes), scale, bias)
        assert actual.dtype == dtype and actual.shape == (k, 1, rows)
        torch.testing.assert_close(actual.float(), expected, atol=tol, rtol=tol)

    def test_packed_experts_match_unpacked(self):
        torch.manual_seed(1)
        d, f, k, group = 64, 32, 4, 16
        x = torch.randn(1, 1, 1, d)
        shapes = ((k, f, d), (k, f, d), (k, d, f))
        codes = [torch.randint(0, 16, s, dtype=torch.uint8) for s in shapes]
        scales = [torch.rand(*s[:-1], s[-1] // group) * 0.05 for s in shapes]
        biases = [torch.randn(*s[:-1], s[-1] // group) * 0.05 for s in shapes]
        w = torch.softmax(torch.randn(1, k), dim=-1)
        layer = SelectedExpertsSwiGLU(d, k)
        weights = [
            dequantize_affine_groups(c, s, b, torch.float32)
            for c, s, b in zip(codes, scales, biases, strict=True)
        ]
        expected = layer(x, *weights, w)
        actual = layer.forward_packed_affine(
            x, tuple(pack_nibbles(c) for c in codes), tuple(scales), tuple(biases), w
        )
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)

    @pytest.mark.parametrize("form", ["packed", "codes"])
    def test_float16_with_subnormals_flushed_matches_float64(self, monkeypatch, form):
        """The Neural Engine flushes float16 subnormals to zero. Small activations times small
        weights (``silu(gate) * up`` near 1e-5 here) fall in that range unless every projection
        input is scaled by ``2**EXPERT_INPUT_SHIFT``, so both quantized forms must scale."""
        import coreai_models.primitives.ios.moe as moe

        tiny = torch.finfo(torch.float16).tiny

        def flush(t):
            return torch.where(t.abs() < tiny, torch.zeros_like(t), t)

        for name in ("packed_affine_matmul", "codes_affine_matmul"):
            matmul = getattr(moe, name)
            monkeypatch.setattr(
                moe, name, lambda x, *a, _m=matmul, **kw: flush(_m(flush(x), *a, **kw))
            )
        torch.manual_seed(0)
        d, f, k, group = 64, 64, 2, 16
        shapes = ((k, f, d), (k, f, d), (k, d, f))
        codes = [torch.randint(0, 16, s, dtype=torch.uint8) for s in shapes]
        # Weights of about +-8e-3 (gate, up) and +-0.25 (down).
        scales = [
            (torch.rand(*s[:-1], s[-1] // group) * a / 8 + a / 16).half()
            for s, a in zip(shapes, (8e-3, 8e-3, 0.25), strict=True)
        ]
        biases = [(-8 * s.float()).half() for s in scales]
        x = (torch.randn(1, 1, 1, d) * 0.5).half()
        w = torch.softmax(torch.randn(1, k), dim=-1).half()
        dense = [
            dequantize_affine_groups(c, s, b, torch.float64)
            for c, s, b in zip(codes, scales, biases, strict=True)
        ]
        xr = x.double().reshape(1, d)
        want = sum(
            w[0, i].double()
            * (torch.nn.functional.silu(xr @ dense[0][i].T) * (xr @ dense[1][i].T))
            @ dense[2][i].T
            for i in range(k)
        ).reshape(-1)
        layer = SelectedExpertsSwiGLU(d, k)
        if form == "packed":
            packed = tuple(pack_nibbles(c) for c in codes)
            got = layer.forward_packed_affine(x, packed, tuple(scales), tuple(biases), w)
        else:
            centered = tuple(c.to(torch.int8) - CENTERED_CODE_OFFSET for c in codes)
            got = layer.forward_codes_affine(x, centered, tuple(scales), tuple(biases), w)
        error = (got.double().reshape(-1) - want).norm() / want.norm()
        assert error < 0.02, error


class TestCodesMatmul:
    """codes_affine_matmul: expert codes multiplied without forming the dequantized weights."""

    @pytest.mark.parametrize("dtype,tol", [(torch.float32, 1e-5), (torch.float16, 2e-2)])
    def test_matmul_matches_dequantized_weights(self, dtype, tol):
        torch.manual_seed(2)
        k, rows, n, group = 3, 24, 128, 32
        q = torch.randint(0, 16, (k, rows, n), dtype=torch.int8)
        scale = (torch.rand(k, rows, n // group) * 0.1).to(dtype)
        bias = (torch.randn(k, rows, n // group) * 0.1).to(dtype)
        w = dequantize_affine_groups(q, scale, bias, torch.float32)
        for x in (torch.randn(1, 1, n).to(dtype), torch.randn(k, 1, n).to(dtype)):
            expected = x.float() @ w.transpose(1, 2)
            actual = codes_affine_matmul(x, q - CENTERED_CODE_OFFSET, scale, bias)
            assert actual.dtype == dtype and actual.shape == (k, 1, rows)
            torch.testing.assert_close(actual.float(), expected, atol=tol, rtol=tol)
            uncentered = codes_affine_matmul(x, q, scale, bias, code_offset=0)
            torch.testing.assert_close(uncentered.float(), expected, atol=tol, rtol=tol)
