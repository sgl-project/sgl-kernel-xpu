"""fp8_reduce_scatter's two kernels: per-128-column e4m3 quantization of the
blocks to push, and the receiving rank's dequantize + sum.

Runs on XPU, or on CPU under TRITON_INTERPRET=1."""

import os

import pytest
import torch
from sgl_kernel.fp8_reduce_scatter import GROUP, dequant_sum, quantize_blocks

if torch.xpu.is_available():
    DEVICE = "xpu"
elif os.environ.get("TRITON_INTERPRET") == "1":
    DEVICE = "cpu"
else:
    pytest.skip("needs XPU or TRITON_INTERPRET=1", allow_module_level=True)


def _reference_quant(x):
    v = x.float().view(x.shape[0], -1, GROUP)
    scale = (v.abs().amax(-1) / 448.0).clamp(min=1e-12)
    q = (v / scale.unsqueeze(-1)).half().to(torch.float8_e4m3fn)
    return q.view_as(x), scale


@pytest.mark.parametrize("rows,hidden", [(5, 128), (24, 640), (40, 5120)])
def test_quantize_matches_reference(rows, hidden):
    torch.manual_seed(rows)
    x = (torch.randn(rows, hidden) * torch.logspace(-2, 2, rows)[:, None]).bfloat16()
    q, s = quantize_blocks(x.to(DEVICE))
    q_ref, s_ref = _reference_quant(x)
    # The kernel's fp32 division can differ from torch's in the last bit, which
    # moves a rare value across an e4m3 rounding boundary: one step at most.
    torch.testing.assert_close(s.cpu(), s_ref, rtol=1e-6, atol=0)
    a, b = q.cpu().float(), q_ref.float()
    step = b.abs().clamp(min=2.0**-6) * 2.0**-3
    assert torch.all((a - b).abs() <= step + 1e-12)
    assert (a != b).float().mean() < 1e-2


@pytest.mark.parametrize("rows", [1, 9])
@pytest.mark.parametrize("world,rank", [(2, 0), (4, 1), (4, 3)])
def test_dequant_sum_skips_own_slot(world, rank, rows):
    torch.manual_seed(world * 10 + rank)
    hidden = 256
    blocks = [torch.randn(rows, hidden).bfloat16() for _ in range(world)]
    q, s = zip(*(_reference_quant(b) for b in blocks))
    q, s = torch.stack(q), torch.stack(s)
    own = torch.randn(rows, hidden).bfloat16()
    out = dequant_sum(
        own.to(DEVICE),
        q.to(DEVICE),
        s.to(DEVICE),
        rank,
        torch.empty_like(own, device=DEVICE),
    ).cpu()
    deq = q.float().view(world, rows, -1, GROUP) * s.unsqueeze(-1)
    ref = own.float() + sum(
        deq[i].view(rows, hidden) for i in range(world) if i != rank
    )
    # fp32 accumulation order / FMA may move the bf16 result by one ulp.
    torch.testing.assert_close(
        out.float(), ref.bfloat16().float(), rtol=2**-7, atol=1e-6
    )


def test_round_trip_error_is_e4m3_level():
    """Quantizing a block and dequantizing it stays within e4m3's half-ulp
    (2^-4 relative) of each value's group scale."""
    torch.manual_seed(0)
    x = torch.randn(16, 1024).bfloat16()
    q, s = quantize_blocks(x.to(DEVICE))
    back = (q.cpu().float().view(16, -1, GROUP) * s.cpu().unsqueeze(-1)).view(16, 1024)
    err = (back - x.float()).abs().view(16, -1, GROUP)
    bound = x.float().abs().view(16, -1, GROUP).amax(-1, keepdim=True) * 2.0**-4
    assert torch.all(err <= bound)


def test_dequant_sum_add_equals_sum_then_add():
    """The shared-expert add folded into the sum rounds like `out = rs(x); out += add`."""
    torch.manual_seed(3)
    world, rows, hidden = 4, 9, 256
    x = torch.randn(world * rows, hidden).bfloat16().to(DEVICE)
    q, s = quantize_blocks(x)
    q, s = q.view(world, rows, hidden), s.view(world, rows, hidden // GROUP)
    own = x.view(world, rows, hidden)[1]
    add = torch.randn(rows, hidden).bfloat16().to(DEVICE)
    want = dequant_sum(own, q, s, 1, torch.empty_like(own)) + add
    got = dequant_sum(own, q, s, 1, torch.empty_like(own), add=add)
    assert torch.equal(got.cpu(), want.cpu())


def test_dequant_sum_rejects_strided_and_unsupported_buffers():
    """The kernel indexes every buffer as dense row-major and rounds through
    bf16 / fp16 only."""
    world, rows, hidden = 2, 3, 256
    x = torch.randn(world * rows, hidden).bfloat16().to(DEVICE)
    q, s = quantize_blocks(x)
    q, s = q.view(world, rows, hidden), s.view(world, rows, hidden // GROUP)
    own = x.view(world, rows, hidden)[0]
    padded = torch.zeros(rows, 2 * hidden, dtype=torch.bfloat16, device=DEVICE)
    with pytest.raises(ValueError, match="contiguous"):
        dequant_sum(padded[:, :hidden], q, s, 0, torch.empty_like(own))
    with pytest.raises(ValueError, match="contiguous"):
        dequant_sum(own, q, s, 0, padded[:, :hidden])
    with pytest.raises(ValueError, match="bf16 / fp16 out"):
        dequant_sum(own.float(), q, s, 0, torch.empty_like(own, dtype=torch.float32))
    q_odd = torch.zeros(world, rows, 129, dtype=torch.float8_e4m3fn, device=DEVICE)
    s_odd = torch.zeros(world, rows, 1, device=DEVICE)
    own_odd = torch.zeros(rows, 129, dtype=torch.bfloat16, device=DEVICE)
    with pytest.raises(ValueError, match="GROUP"):
        dequant_sum(own_odd, q_odd, s_odd, 0, torch.empty_like(own_odd))


def test_push_reduce_scatter_validates_before_the_collective(monkeypatch):
    """Bad buffers raise before the first barrier (and before deep_symm is
    imported), so no rank is left waiting in the collective."""
    import sgl_kernel.fp8_reduce_scatter as rs

    world, rows, hidden = 2, 3, 256
    monkeypatch.setattr(rs.dist, "get_world_size", lambda group=None: world)
    x = torch.randn(world * rows, hidden).bfloat16().to(DEVICE)
    q, s = quantize_blocks(x)
    own = x.view(world, rows, hidden)[0]
    out = torch.empty_like(own)
    padded = torch.zeros(rows, 2 * hidden, dtype=torch.bfloat16, device=DEVICE)
    bad_calls = {
        "shape": (q, s[:, :1], own, out),
        "contiguous": (q, s, padded[:, :hidden], out),
        "bf16 / fp16": (q, s, own, out.float()),
        "e4m3": (q.view(torch.uint8), s, own, out),
    }
    for match, (q_, s_, own_, out_) in bad_calls.items():
        with pytest.raises(ValueError, match=match):
            rs.fp8_push_reduce_scatter_quantized(q_, s_, own_, None, out_)
