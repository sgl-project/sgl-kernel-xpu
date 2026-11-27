"""moe_combine: the MoE weighted combine (apply_shuffle_mul_sum) as one Triton
launch, with the SYCL kernel's skip of -1 routes and accumulation order.

Runs on XPU, or on CPU under TRITON_INTERPRET=1."""

import os

import pytest
import torch
from sgl_kernel.moe_combine_triton import moe_combine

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
    """Bit-exact with the fp32 reference, including a token whose routes are all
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
    assert torch.equal(out.cpu(), want)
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
