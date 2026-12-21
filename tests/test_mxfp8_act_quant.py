"""silu_and_mul_clamp_mxfp8 / rmsnorm_mxfp8: MXFP8 quantization fused into the
producer kernel, against the SYCL producer + sgl_per_token_group_quant_8bit."""

import pytest
import torch

if not torch.xpu.is_available():
    pytest.skip("compares with the SYCL kernels", allow_module_level=True)

from sgl_kernel import rmsnorm, sgl_per_token_group_quant_8bit, silu_and_mul_clamp
from sgl_kernel.mxfp8_act_quant import (
    mxfp8_quantize,
    rmsnorm_mxfp8,
    silu_and_mul_clamp_mxfp8,
)


def _mxfp8(x):
    fp8 = torch.finfo(torch.float8_e4m3fn)
    q = torch.empty(x.shape, dtype=torch.float8_e4m3fn, device=x.device)
    s = torch.empty(
        x.shape[0], x.shape[1] // 32, dtype=torch.float8_e8m0fnu, device=x.device
    )
    sgl_per_token_group_quant_8bit(
        input=x,
        output_q=q,
        output_s=s,
        group_size=32,
        eps=1e-10,
        fp8_min=fp8.min,
        fp8_max=fp8.max,
        scale_ue8m0=True,
        enable_v2=True,
    )
    return q, s


def _same(a, b):
    return torch.equal(a.view(torch.uint8), b.view(torch.uint8))


def _dequant(q, s):
    scale = s.float().repeat_interleave(32, dim=1)
    return q.float() * scale, scale


def _assert_dequant_close(q, s, x):
    """Each MXFP8 value is within half an e4m3 step (3 mantissa bits) of x, or of
    the e4m3 subnormal spacing at its block scale."""
    deq, scale = _dequant(q, s)
    err = (deq - x.float()).abs()
    bound = x.float().abs() * 2.0**-4 + scale * 2.0**-10
    assert bool((err <= bound).all()), (err - bound).max().item()


@pytest.mark.parametrize("rows", [1, 16, 37])
@pytest.mark.parametrize("hidden", [576, 2048])
@pytest.mark.parametrize("limit", [10.0, None])
def test_swiglu_mxfp8_matches_unfused(rows, hidden, limit):
    torch.manual_seed(rows + hidden)
    gate_up = (torch.randn(rows, 2 * hidden) * 3).bfloat16().xpu()
    act = gate_up.new_empty(rows, hidden)
    if limit is None:
        from sgl_kernel import silu_and_mul

        silu_and_mul(gate_up, act)
    else:
        silu_and_mul_clamp(gate_up, act, limit)
    q_ref, s_ref = _mxfp8(act)
    q, s = silu_and_mul_clamp_mxfp8(gate_up, limit)
    if limit is not None:
        assert _same(q, q_ref) and _same(s, s_ref)
    else:
        # silu_and_mul rounds differently from the fp32 product rounded once.
        assert (q.view(torch.uint8) == q_ref.view(torch.uint8)).float().mean() > 0.95
        assert (s.view(torch.uint8) == s_ref.view(torch.uint8)).float().mean() > 0.99
        # Both roundings are at most one bf16 ulp of act away.
        act_hi = act.float() * (1 + 2.0**-7)
        act_lo = act.float() * (1 - 2.0**-7)
        deq, scale = _dequant(q, s)
        bound = act_hi.abs() * 2.0**-4 + scale * 2.0**-10 + (act_hi - act_lo).abs()
        assert bool(((deq - act.float()).abs() <= bound).all())


@pytest.mark.parametrize("limit", [0.0, -1.0, float("nan")])
def test_swiglu_mxfp8_rejects_nonpositive_limits(limit):
    gate_up = torch.randn(4, 128, device="xpu").bfloat16()
    with pytest.raises(ValueError, match="swiglu_limit"):
        silu_and_mul_clamp_mxfp8(gate_up, limit)


def test_swiglu_mxfp8_captures_with_xpu_default_device():
    torch.manual_seed(0)
    gate_up = (torch.randn(16, 2 * 576, device="xpu") * 3).bfloat16()
    q_ref, s_ref = silu_and_mul_clamp_mxfp8(gate_up, 10.0)
    graph = torch.xpu.XPUGraph()
    torch.xpu.synchronize()
    with torch.device("xpu"), torch.xpu.graph(graph):
        q, s = silu_and_mul_clamp_mxfp8(gate_up, 10.0)
    graph.replay()
    torch.xpu.synchronize()
    assert _same(q, q_ref) and _same(s, s_ref)


@pytest.mark.parametrize("rows", [1, 16, 37])
@pytest.mark.parametrize("hidden", [1280, 1536])
def test_rmsnorm_mxfp8_matches_unfused(rows, hidden):
    torch.manual_seed(rows + hidden)
    x = (
        (torch.randn(rows, hidden) * torch.logspace(-2, 2, rows)[:, None])
        .bfloat16()
        .xpu()
    )
    w = (torch.rand(hidden) + 0.5).bfloat16().xpu()
    y_ref = rmsnorm(x, w, 1e-6)
    q_ref, s_ref = _mxfp8(y_ref)
    y, q, s = rmsnorm_mxfp8(x, w, 1e-6)
    # The row sum is reduced in another order, so a few bf16 outputs may move by an ulp.
    same_y = (y == y_ref).float().mean().item()
    assert same_y > 0.995, same_y
    torch.testing.assert_close(y, y_ref, rtol=2.0**-7, atol=0.0)
    _assert_dequant_close(q, s, y)
    assert (q.view(torch.uint8) == q_ref.view(torch.uint8)).float().mean() > 0.99
    assert (s.view(torch.uint8) == s_ref.view(torch.uint8)).float().mean() > 0.99
    q_from_y, s_from_y = _mxfp8(y)
    assert _same(q, q_from_y) and _same(s, s_from_y)


@pytest.mark.parametrize("rows", [1, 7, 64, 333])
@pytest.mark.parametrize("hidden", [1280, 5120, 8192, 576])
def test_mxfp8_quantize_matches_sycl(rows, hidden):
    """The standalone Triton quantizer is bit-identical to the SYCL v2 one,
    across magnitudes and on a non-contiguous row stride."""
    torch.manual_seed(rows * 7 + hidden)
    big = (
        (torch.randn(rows, hidden + 64) * torch.logspace(-3, 3, rows)[:, None])
        .bfloat16()
        .xpu()
    )
    x = big[:, :hidden]
    q_ref, s_ref = _mxfp8(x.contiguous())
    q, s = mxfp8_quantize(x)
    assert _same(q, q_ref) and _same(s, s_ref)


@pytest.mark.parametrize("rows", [1, 3, 5, 64, 333, 2051])
@pytest.mark.parametrize("hidden", [576, 1280, 4096])
def test_mxfp8_quantize_grouped_scales(rows, hidden):
    """grouped_scales=True writes the one-expert A surface: the row-major
    scales packed by pack_single_expert_a_scales."""
    import sgl_kernel.grouped_scale_layout as layout_mod

    torch.manual_seed(rows + hidden)
    x = (torch.randn(rows, hidden) * 4).bfloat16().xpu()
    q, surface = mxfp8_quantize(x, grouped_scales=True)
    q_ref, s_ref = mxfp8_quantize(x)
    expected = layout_mod.pack_single_expert_a_scales(s_ref)
    assert _same(q, q_ref)
    assert (
        surface.shape
        == expected.shape
        == (
            1,
            layout_mod.scale_a_block_elems(rows, hidden // 32, 1),
        )
    )
    assert _same(surface, expected)
