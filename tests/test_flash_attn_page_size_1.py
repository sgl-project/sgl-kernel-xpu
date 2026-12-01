"""Tests for the page_size == 1 path of flash_attn_with_kvcache.

The paged kernel only supports page sizes 64/128, so page size 1 gathers
the per-token cache slots into a dense ragged buffer and runs the varlen
kernel. The single-request branch gathers a fixed-width row (for XPU
graph capture) with the padding indices clamped into range; these tests
check that path, the eager sliced path, and the multi-request masked
path against an fp32 reference over the valid prefix only. One test
captures the decode path into a real XPU graph and replays it.
"""

import pytest
import sgl_kernel  # noqa: F401 - registers torch.ops.sgl_kernel.*
import torch
from sgl_kernel.flash_attn import flash_attn_with_kvcache

DEVICE = "xpu"
pytestmark = pytest.mark.skipif(
    not torch.xpu.is_available(), reason="requires an XPU device"
)

NUM_SLOTS = 256  # cache slots (page size 1: one token per slot)
TABLE_WIDTH = 160  # page_table row width, wider than any live length below
HEADS_Q = 4
HEADS_K = 2
HEAD_DIM = 64


def build_case(seqlen_k, sentinel=-1, seed=0):
    """One request whose tokens live in scattered slots, row padded."""
    gen = torch.Generator().manual_seed(seed)
    slots = torch.randperm(NUM_SLOTS, generator=gen)[:seqlen_k]
    page_table = torch.full((1, TABLE_WIDTH), sentinel, dtype=torch.int32)
    page_table[0, :seqlen_k] = slots.to(torch.int32)
    k_cache = torch.randn(NUM_SLOTS, 1, HEADS_K, HEAD_DIM, generator=gen)
    v_cache = torch.randn(NUM_SLOTS, 1, HEADS_K, HEAD_DIM, generator=gen)
    return slots, page_table, k_cache, v_cache


def reference(q, k_cache, v_cache, slots, causal):
    """fp32 attention of q over the valid slots only, GQA-expanded."""
    k = k_cache[slots, 0].float()  # [seqlen_k, HEADS_K, HEAD_DIM]
    v = v_cache[slots, 0].float()
    repeat = HEADS_Q // HEADS_K
    k = k.repeat_interleave(repeat, dim=1)
    v = v.repeat_interleave(repeat, dim=1)
    qf = q[0].float()  # [seqlen_q, HEADS_Q, HEAD_DIM]
    scale = 1.0 / (HEAD_DIM**0.5)
    scores = torch.einsum("qhd,khd->hqk", qf, k) * scale
    if causal:
        seqlen_q, seqlen_k = qf.shape[0], k.shape[0]
        rows = torch.arange(seqlen_q).unsqueeze(1)
        cols = torch.arange(seqlen_k).unsqueeze(0)
        scores = scores.masked_fill(cols > (seqlen_k - seqlen_q) + rows, float("-inf"))
    out = torch.einsum("hqk,khd->qhd", torch.softmax(scores, dim=-1), v)
    return out.unsqueeze(0)


def run_and_check(seqlen_q, seqlen_k, dtype, causal, seed=0):
    slots, page_table, k_cache, v_cache = build_case(seqlen_k, seed=seed)
    gen = torch.Generator().manual_seed(seed + 1)
    q = torch.randn(1, seqlen_q, HEADS_Q, HEAD_DIM, generator=gen)
    ref = reference(q, k_cache, v_cache, slots, causal)
    out = flash_attn_with_kvcache(
        q.to(device=DEVICE, dtype=dtype),
        k_cache.to(device=DEVICE, dtype=dtype),
        v_cache.to(device=DEVICE, dtype=dtype),
        cache_seqlens=torch.tensor([seqlen_k], dtype=torch.int32, device=DEVICE),
        page_table=page_table.to(DEVICE),
        causal=causal,
    )
    torch.xpu.synchronize()
    tol = (
        dict(atol=2e-2, rtol=2e-2)
        if dtype == torch.float16
        else dict(atol=5e-2, rtol=5e-2)
    )
    assert torch.allclose(out.float().cpu(), ref.to(dtype).float(), **tol)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_page_size_1_decode_eager(dtype):
    run_and_check(seqlen_q=1, seqlen_k=37, dtype=dtype, causal=True)


def test_page_size_1_verify_eager():
    run_and_check(seqlen_q=4, seqlen_k=64, dtype=torch.float16, causal=True)


def test_page_size_1_full_row_no_padding():
    run_and_check(seqlen_q=1, seqlen_k=TABLE_WIDTH, dtype=torch.float16, causal=False)


@pytest.mark.parametrize("sentinel", [-1, 1_000_000])
def test_page_size_1_capture_width_clamps_padding(monkeypatch, sentinel):
    # Force the capture branch: the gather spans the full table width, so
    # the padding reaches index_select. Without clamping, -1 (or any junk
    # sentinel) is an out-of-bounds read; with clamping the result must
    # still match the reference over the valid prefix.
    monkeypatch.setattr(torch.xpu, "is_current_stream_capturing", lambda: True)
    slots, page_table, k_cache, v_cache = build_case(37, sentinel=sentinel)
    gen = torch.Generator().manual_seed(3)
    q = torch.randn(1, 1, HEADS_Q, HEAD_DIM, generator=gen)
    ref = reference(q, k_cache, v_cache, slots, causal=True)
    out = flash_attn_with_kvcache(
        q.to(device=DEVICE, dtype=torch.float16),
        k_cache.to(device=DEVICE, dtype=torch.float16),
        v_cache.to(device=DEVICE, dtype=torch.float16),
        cache_seqlens=torch.tensor([37], dtype=torch.int32, device=DEVICE),
        page_table=page_table.to(DEVICE),
        causal=True,
    )
    torch.xpu.synchronize()
    assert torch.allclose(
        out.float().cpu(), ref.to(torch.float16).float(), atol=2e-2, rtol=2e-2
    )


def test_page_size_1_real_xpu_graph_capture_replay():
    # Real capture/replay (not a monkeypatched capturing flag): capture
    # the single-request decode into an XPU graph, load a new query into
    # the static input buffer, replay, and check the graph's static
    # output against the fp32 reference and an eager run of the new
    # query. The captured output is only populated by replay.
    if not hasattr(torch.xpu, "graph") or not hasattr(torch.xpu, "XPUGraph"):
        pytest.skip("torch.xpu graph capture is not available")
    seqlen_k = 37
    slots, page_table, k_cache, v_cache = build_case(seqlen_k, seed=0)
    gen = torch.Generator().manual_seed(1)
    q = torch.randn(1, 1, HEADS_Q, HEAD_DIM, generator=gen)

    static_q = q.to(device=DEVICE, dtype=torch.float16).clone()
    static_k = k_cache.to(device=DEVICE, dtype=torch.float16).clone()
    static_v = v_cache.to(device=DEVICE, dtype=torch.float16).clone()
    static_page_table = page_table.to(DEVICE).clone()
    static_seqlens = torch.tensor([seqlen_k], dtype=torch.int32, device=DEVICE)

    def call(q_, k_, v_, table, seqlens):
        return flash_attn_with_kvcache(
            q_,
            k_,
            v_,
            cache_seqlens=seqlens,
            page_table=table,
            causal=True,
        )

    # Warm up on the static inputs so any lazy kernel loading/JIT happens
    # outside capture.
    for _ in range(3):
        call(static_q, static_k, static_v, static_page_table, static_seqlens)
    torch.xpu.synchronize()

    graph = torch.xpu.XPUGraph()
    with torch.xpu.graph(graph):
        static_out = call(
            static_q, static_k, static_v, static_page_table, static_seqlens
        )

    # New query in the static buffer, then replay.
    gen2 = torch.Generator().manual_seed(99)
    q2 = torch.randn(1, 1, HEADS_Q, HEAD_DIM, generator=gen2)
    static_q.copy_(q2.to(device=DEVICE, dtype=torch.float16))
    graph.replay()
    torch.xpu.synchronize()

    ref = reference(q2, k_cache, v_cache, slots, causal=True)
    tol = dict(atol=2e-2, rtol=2e-2)
    assert torch.allclose(
        static_out.float().cpu(), ref.to(torch.float16).float(), **tol
    )
    eager = call(
        q2.to(device=DEVICE, dtype=torch.float16),
        static_k,
        static_v,
        static_page_table,
        static_seqlens,
    )
    torch.xpu.synchronize()
    assert torch.allclose(static_out.float().cpu(), eager.float().cpu(), **tol)

    # Update the sequence length and the page-table entries in place and
    # replay again: the graph must pick up the new length and slots from
    # the static buffers, not the values present at capture time.
    seqlen_k2 = 50
    gen3 = torch.Generator().manual_seed(123)
    slots2 = torch.randperm(k_cache.shape[0], generator=gen3)[:seqlen_k2]
    page_table2 = torch.full((1, TABLE_WIDTH), -1, dtype=torch.int32)
    page_table2[0, :seqlen_k2] = slots2.to(torch.int32)
    q3 = torch.randn(1, 1, HEADS_Q, HEAD_DIM, generator=gen3)
    static_page_table.copy_(page_table2.to(DEVICE))
    static_seqlens.copy_(torch.tensor([seqlen_k2], dtype=torch.int32, device=DEVICE))
    static_q.copy_(q3.to(device=DEVICE, dtype=torch.float16))
    graph.replay()
    torch.xpu.synchronize()
    ref2 = reference(q3, k_cache, v_cache, slots2, causal=True)
    assert torch.allclose(
        static_out.float().cpu(), ref2.to(torch.float16).float(), **tol
    )


def test_page_size_1_multi_request_masked_path():
    # Batch > 1 takes the masked gather; both rows must match their
    # references (this is the path the single-request result is compared
    # against for consistency).
    gen = torch.Generator().manual_seed(7)
    lengths = [37, 100]
    slots = torch.randperm(NUM_SLOTS, generator=gen)
    page_table = torch.full((2, TABLE_WIDTH), -1, dtype=torch.int32)
    page_table[0, : lengths[0]] = slots[: lengths[0]].to(torch.int32)
    page_table[1, : lengths[1]] = slots[lengths[0] : lengths[0] + lengths[1]].to(
        torch.int32
    )
    k_cache = torch.randn(NUM_SLOTS, 1, HEADS_K, HEAD_DIM, generator=gen)
    v_cache = torch.randn(NUM_SLOTS, 1, HEADS_K, HEAD_DIM, generator=gen)
    q = torch.randn(2, 1, HEADS_Q, HEAD_DIM, generator=gen)
    out = flash_attn_with_kvcache(
        q.to(device=DEVICE, dtype=torch.float16),
        k_cache.to(device=DEVICE, dtype=torch.float16),
        v_cache.to(device=DEVICE, dtype=torch.float16),
        cache_seqlens=torch.tensor(lengths, dtype=torch.int32, device=DEVICE),
        page_table=page_table.to(DEVICE),
        causal=True,
    )
    torch.xpu.synchronize()
    for row, length in enumerate(lengths):
        row_slots = page_table[row, :length].long()
        ref = reference(q[row : row + 1], k_cache, v_cache, row_slots, causal=True)
        assert torch.allclose(
            out[row : row + 1].float().cpu(),
            ref.to(torch.float16).float(),
            atol=2e-2,
            rtol=2e-2,
        )
