"""moe_combine: the MoE weighted combine (apply_shuffle_mul_sum) as one Triton
launch, with the SYCL kernel's skip of -1 routes and accumulation order.

Runs on XPU, or on CPU under TRITON_INTERPRET=1."""

import os

import pytest
import torch
from sgl_kernel.moe_combine_triton import (
    Fp8BlockTarget,
    combine_to_fp8_blocks,
    moe_combine,
    take_fp8_combine_target,
)

if torch.xpu.is_available():
    DEVICE = "xpu"
elif os.environ.get("TRITON_INTERPRET") == "1":
    DEVICE = "cpu"
else:
    pytest.skip("needs XPU or TRITON_INTERPRET=1", allow_module_level=True)


def _reference(src, routes, weights, scale, dtype):
    """fp32 sum over k ascending of (x * w) * scale, -1 routes skipped."""
    m, topk = weights.shape
    out = torch.zeros(m, src.shape[1], dtype=torch.float32)
    for t in range(m):
        for k in range(topk):
            route = int(routes[t * topk + k])
            if route < 0:
                continue
            term = src[route].float() * weights[t, k].float()
            if scale != 1.0:
                term = term * scale
            out[t] += term
    return out.to(dtype)


def _routes(m, topk, rows, drop, generator):
    routes = torch.randperm(m * topk, generator=generator).int() % rows
    if drop:
        # EP: some (token, k) pairs and one whole token belong to other ranks.
        routes[torch.rand(m * topk, generator=generator) < 0.3] = -1
        routes[:topk] = -1
    return routes


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("scale", [None, 2.5])
@pytest.mark.parametrize("drop", [False, True])
@pytest.mark.parametrize("hidden", [96, 1500])
def test_matches_reference(dtype, scale, drop, hidden):
    """Matches the fp32 reference, including a token whose routes are all
    dropped (written as zeros) and a hidden size that is not a multiple of the
    column block."""
    g = torch.Generator().manual_seed(0)
    m, topk, rows = 7, 6, 30
    src = torch.randn(rows, hidden, generator=g).to(dtype)
    routes = _routes(m, topk, rows, drop, g)
    weights = torch.rand(m, topk, generator=g)
    out = torch.full((m, hidden), float("nan"), dtype=dtype, device=DEVICE)
    moe_combine(src.to(DEVICE), out, routes.to(DEVICE), weights.to(DEVICE), scale)
    want = _reference(src, routes, weights, 1.0 if scale is None else scale, dtype)
    # FMA contraction perturbs the fp32 sum by < 1 fp32 ulp per route, which can
    # flip the final rounding: at most 1 ulp (<= eps * |x|) of the output dtype.
    torch.testing.assert_close(
        out.cpu().float(), want.float(), rtol=torch.finfo(dtype).eps, atol=0
    )
    if drop:
        assert torch.equal(out[0].cpu(), torch.zeros(hidden, dtype=dtype))


@pytest.mark.skipif(DEVICE != "xpu", reason="compares with the SYCL kernel")
@pytest.mark.parametrize("scale", [None, 2.5])
@pytest.mark.parametrize("drop", [False, True])
def test_against_apply_shuffle_mul_sum(scale, drop):
    import sgl_kernel  # noqa: F401  (registers torch.ops.sgl_kernel)

    g = torch.Generator().manual_seed(0)
    m, topk, rows, hidden = 300, 6, 1800, 5120
    src = torch.randn(rows, hidden, generator=g).bfloat16().xpu()
    routes = _routes(m, topk, rows, drop, g).xpu()
    weights = torch.rand(m, topk, generator=g).xpu()
    want = torch.empty((m, hidden), dtype=torch.bfloat16, device="xpu")
    torch.ops.sgl_kernel.apply_shuffle_mul_sum.default(
        src, want, routes, 1.0 if scale is None else scale, weights
    )
    got = moe_combine(src, torch.empty_like(want), routes, weights, scale)
    # Same order and fp32 accumulation; a compiler may still contract to FMA.
    torch.testing.assert_close(got.float(), want.float(), rtol=2**-7, atol=1e-6)


@pytest.mark.parametrize("own", [(0, 3), (2, 5), (5, 7)])
def test_fp8_blocks_match_combine_then_quantize(own):
    """With an fp8_target, rows outside [own_start, own_end) are the e4m3 blocks
    quantize_blocks makes of the bf16 combine; own rows stay bf16."""
    from sgl_kernel.fp8_reduce_scatter import quantize_blocks

    g = torch.Generator().manual_seed(1)
    m, topk, rows, hidden = 7, 6, 30, 1280
    src = torch.randn(rows, hidden, generator=g).bfloat16().to(DEVICE)
    routes = _routes(m, topk, rows, True, g).to(DEVICE)
    weights = torch.rand(m, topk, generator=g).to(DEVICE)
    ref = torch.empty((m, hidden), dtype=torch.bfloat16, device=DEVICE)
    moe_combine(src, ref, routes, weights, 2.5)
    q_ref, s_ref = quantize_blocks(ref)

    target = Fp8BlockTarget(
        q=torch.zeros((m, hidden), dtype=torch.float8_e4m3fn, device=DEVICE),
        s=torch.zeros((m, hidden // 128), dtype=torch.float32, device=DEVICE),
        own_start=own[0],
        own_end=own[1],
    )
    out = torch.full((m, hidden), float("nan"), dtype=torch.bfloat16, device=DEVICE)
    moe_combine(src, out, routes, weights, 2.5, fp8_target=target)
    lo, hi = own
    other = torch.ones(m, dtype=torch.bool)
    other[lo:hi] = False
    assert torch.equal(out[lo:hi].cpu(), ref[lo:hi].cpu())
    assert torch.equal(
        target.q[other].view(torch.uint8).cpu(), q_ref[other].view(torch.uint8).cpu()
    )
    assert torch.equal(target.s[other].cpu(), s_ref[other].cpu())


def test_combine_holds_no_state_across_calls():
    """moe_combine reads no target it was not given: inside an open
    combine_to_fp8_blocks block it still writes every row of out."""
    g = torch.Generator().manual_seed(3)
    m, topk, rows, hidden = 4, 2, 8, 256
    src = torch.randn(rows, hidden, generator=g).bfloat16().to(DEVICE)
    routes = _routes(m, topk, rows, False, g).to(DEVICE)
    weights = torch.rand(m, topk, generator=g).to(DEVICE)
    ref = torch.empty((m, hidden), dtype=torch.bfloat16, device=DEVICE)
    moe_combine(src, ref, routes, weights)
    target = Fp8BlockTarget(
        q=torch.zeros((m, hidden), dtype=torch.float8_e4m3fn, device=DEVICE),
        s=torch.zeros((m, hidden // 128), dtype=torch.float32, device=DEVICE),
        own_start=0,
        own_end=1,
    )
    with combine_to_fp8_blocks(target):
        for _ in range(2):
            out = torch.empty_like(ref)
            moe_combine(src, out, routes, weights)
            assert torch.equal(out.cpu(), ref.cpu())


def test_fp8_target_scope():
    """take_fp8_combine_target hands the innermost open block's target to one
    combine, marks it written, and holds nothing once the blocks exit."""

    def target():
        q = torch.zeros((1, 128), dtype=torch.float8_e4m3fn, device=DEVICE)
        s = torch.zeros((1, 1), dtype=torch.float32, device=DEVICE)
        return Fp8BlockTarget(q=q, s=s, own_start=0, own_end=0)

    outer, inner = target(), target()
    assert take_fp8_combine_target() is None
    with combine_to_fp8_blocks(outer) as outer_written:
        with combine_to_fp8_blocks(inner) as inner_written:
            assert take_fp8_combine_target() is inner
            assert take_fp8_combine_target() is None
        assert inner_written == [True]
        assert take_fp8_combine_target() is outer
    assert outer_written == [True]
    with combine_to_fp8_blocks(target()) as untaken:
        pass
    assert untaken == [False]
    assert take_fp8_combine_target() is None


def test_fp8_target_buffers_are_validated():
    """The FP8 combine writes q and s as dense buffers: a short or strided
    scale target is rejected before launching."""
    g = torch.Generator().manual_seed(2)
    m, topk, rows, hidden = 4, 2, 8, 256
    src = torch.randn(rows, hidden, generator=g).bfloat16().to(DEVICE)
    routes = _routes(m, topk, rows, False, g).to(DEVICE)
    weights = torch.rand(m, topk, generator=g).to(DEVICE)
    q = torch.zeros((m, hidden), dtype=torch.float8_e4m3fn, device=DEVICE)
    bad_scales = {
        "shape": torch.zeros((m - 1, hidden // 128), device=DEVICE),
        "contiguous": torch.zeros((m, 2 * hidden // 128), device=DEVICE)[:, ::2],
        "fp32": torch.zeros((m, hidden // 128), dtype=torch.bfloat16, device=DEVICE),
    }
    for match, s in bad_scales.items():
        target = Fp8BlockTarget(q=q, s=s, own_start=0, own_end=1)
        out = torch.empty((m, hidden), dtype=torch.bfloat16, device=DEVICE)
        with pytest.raises(ValueError, match=match):
            moe_combine(src, out, routes, weights, fp8_target=target)
