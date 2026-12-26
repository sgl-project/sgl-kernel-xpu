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


def build_case(seqlen_k, sentinel=-1, seed=0, head_dim=HEAD_DIM):
    """One request whose tokens live in scattered slots, row padded."""
    gen = torch.Generator().manual_seed(seed)
    slots = torch.randperm(NUM_SLOTS, generator=gen)[:seqlen_k]
    page_table = torch.full((1, TABLE_WIDTH), sentinel, dtype=torch.int32)
    page_table[0, :seqlen_k] = slots.to(torch.int32)
    k_cache = torch.randn(NUM_SLOTS, 1, HEADS_K, head_dim, generator=gen)
    v_cache = torch.randn(NUM_SLOTS, 1, HEADS_K, head_dim, generator=gen)
    return slots, page_table, k_cache, v_cache


def reference(
    q,
    k_cache,
    v_cache,
    slots,
    causal,
    window_size=(-1, -1),
    softcap=0.0,
    return_lse=False,
):
    """fp32 attention of q over the valid slots only, GQA-expanded."""
    k = k_cache[slots, 0].float()  # [seqlen_k, HEADS_K, HEAD_DIM]
    v = v_cache[slots, 0].float()
    repeat = HEADS_Q // HEADS_K
    k = k.repeat_interleave(repeat, dim=1)
    v = v.repeat_interleave(repeat, dim=1)
    qf = q[0].float()  # [seqlen_q, HEADS_Q, HEAD_DIM]
    scale = 1.0 / (qf.shape[-1] ** 0.5)
    scores = torch.einsum("qhd,khd->hqk", qf, k) * scale
    if softcap > 0:
        scores = softcap * torch.tanh(scores / softcap)
    seqlen_q, seqlen_k = qf.shape[0], k.shape[0]
    rows = torch.arange(seqlen_q).unsqueeze(1)
    cols = torch.arange(seqlen_k).unsqueeze(0)
    pos = (seqlen_k - seqlen_q) + rows  # query position in the full sequence
    if causal:
        scores = scores.masked_fill(cols > pos, float("-inf"))
    left, right = window_size
    if left >= 0:
        scores = scores.masked_fill(cols < pos - left, float("-inf"))
    if right >= 0:
        scores = scores.masked_fill(cols > pos + right, float("-inf"))
    out = torch.einsum("hqk,khd->qhd", torch.softmax(scores, dim=-1), v)
    out = out.unsqueeze(0)
    if return_lse:
        return out, torch.logsumexp(scores, dim=-1)
    return out


def run_and_check(
    seqlen_q,
    seqlen_k,
    dtype,
    causal,
    seed=0,
    window_size=(-1, -1),
    softcap=0.0,
    head_dim=HEAD_DIM,
):
    slots, page_table, k_cache, v_cache = build_case(
        seqlen_k, seed=seed, head_dim=head_dim
    )
    gen = torch.Generator().manual_seed(seed + 1)
    q = torch.randn(1, seqlen_q, HEADS_Q, head_dim, generator=gen)
    ref = reference(
        q,
        k_cache,
        v_cache,
        slots,
        causal,
        window_size=window_size,
        softcap=softcap,
    )
    out = flash_attn_with_kvcache(
        q.to(device=DEVICE, dtype=dtype),
        k_cache.to(device=DEVICE, dtype=dtype),
        v_cache.to(device=DEVICE, dtype=dtype),
        cache_seqlens=torch.tensor([seqlen_k], dtype=torch.int32, device=DEVICE),
        page_table=page_table.to(DEVICE),
        causal=causal,
        window_size=window_size,
        softcap=softcap,
    )
    torch.xpu.synchronize()
    tol = (
        dict(atol=2e-2, rtol=2e-2)
        if dtype == torch.float16
        else dict(atol=5e-2, rtol=5e-2)
    )
    # Compare against the fp32 reference directly (no pre-rounding of the
    # reference to the input dtype).
    assert torch.allclose(out.float().cpu(), ref, **tol)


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
    assert torch.allclose(out.float().cpu(), ref, atol=2e-2, rtol=2e-2)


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
    assert torch.allclose(static_out.float().cpu(), ref, **tol)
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
    assert torch.allclose(static_out.float().cpu(), ref2, **tol)


def test_page_size_1_real_xpu_graph_capture_replay_bounded_max_seqlen_k():
    # Same real capture/replay as above, but with a caller-provided
    # max_seqlen_k smaller than the page-table width: the gather is
    # bounded to max_seqlen_k entries instead of spanning the full row,
    # and replay must stay correct when the live length grows within
    # the bound.
    if not hasattr(torch.xpu, "graph") or not hasattr(torch.xpu, "XPUGraph"):
        pytest.skip("torch.xpu graph capture is not available")
    bound = 64
    assert bound < TABLE_WIDTH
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
            max_seqlen_k=bound,
        )

    for _ in range(3):
        call(static_q, static_k, static_v, static_page_table, static_seqlens)
    torch.xpu.synchronize()

    graph = torch.xpu.XPUGraph()
    with torch.xpu.graph(graph):
        static_out = call(
            static_q, static_k, static_v, static_page_table, static_seqlens
        )

    gen2 = torch.Generator().manual_seed(99)
    q2 = torch.randn(1, 1, HEADS_Q, HEAD_DIM, generator=gen2)
    static_q.copy_(q2.to(device=DEVICE, dtype=torch.float16))
    graph.replay()
    torch.xpu.synchronize()

    ref = reference(q2, k_cache, v_cache, slots, causal=True)
    tol = dict(atol=2e-2, rtol=2e-2)
    assert torch.allclose(static_out.float().cpu(), ref, **tol)

    # Grow the live length within the bound and update the slots in
    # place: the captured graph must pick up the new length and slots.
    seqlen_k2 = 50
    assert seqlen_k2 <= bound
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
    assert torch.allclose(static_out.float().cpu(), ref2, **tol)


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
            ref,
            atol=2e-2,
            rtol=2e-2,
        )


def test_page_size_1_window_size():
    # Sliding window: decode attends only to the last left+1 keys.
    run_and_check(
        seqlen_q=1,
        seqlen_k=37,
        dtype=torch.float16,
        causal=True,
        window_size=(8, 0),
    )


def test_page_size_1_softcap():
    # The kernel only compiles logit soft-capping for head_dim 128/256.
    run_and_check(
        seqlen_q=1,
        seqlen_k=37,
        dtype=torch.float16,
        causal=True,
        softcap=10.0,
        head_dim=128,
    )


def test_page_size_1_return_softmax_lse():
    seqlen_k = 37
    slots, page_table, k_cache, v_cache = build_case(seqlen_k, seed=0)
    gen = torch.Generator().manual_seed(5)
    q = torch.randn(1, 1, HEADS_Q, HEAD_DIM, generator=gen)
    ref, ref_lse = reference(q, k_cache, v_cache, slots, causal=True, return_lse=True)
    out, lse = flash_attn_with_kvcache(
        q.to(device=DEVICE, dtype=torch.float16),
        k_cache.to(device=DEVICE, dtype=torch.float16),
        v_cache.to(device=DEVICE, dtype=torch.float16),
        cache_seqlens=torch.tensor([seqlen_k], dtype=torch.int32, device=DEVICE),
        page_table=page_table.to(DEVICE),
        causal=True,
        return_softmax_lse=True,
    )
    torch.xpu.synchronize()
    assert torch.allclose(out.float().cpu(), ref, atol=2e-2, rtol=2e-2)
    assert lse.shape == ref_lse.shape
    assert torch.allclose(lse.float().cpu(), ref_lse, atol=2e-2, rtol=2e-2)


def test_page_size_1_max_seqlen_k_provided():
    # A caller-provided max_seqlen_k bounds the gather width without a
    # host-device sync: both an exact bound and a wider bucket bound must
    # give the same result as the live-length path.
    seqlen_k = 37
    slots, page_table, k_cache, v_cache = build_case(seqlen_k, seed=0)
    gen = torch.Generator().manual_seed(11)
    q = torch.randn(1, 1, HEADS_Q, HEAD_DIM, generator=gen)
    ref = reference(q, k_cache, v_cache, slots, causal=True)
    for bound in (seqlen_k, 64):
        out = flash_attn_with_kvcache(
            q.to(device=DEVICE, dtype=torch.float16),
            k_cache.to(device=DEVICE, dtype=torch.float16),
            v_cache.to(device=DEVICE, dtype=torch.float16),
            cache_seqlens=torch.tensor([seqlen_k], dtype=torch.int32, device=DEVICE),
            page_table=page_table.to(DEVICE),
            causal=True,
            max_seqlen_k=bound,
        )
        torch.xpu.synchronize()
        assert torch.allclose(out.float().cpu(), ref, atol=2e-2, rtol=2e-2)


def _multi_request_case(lengths, seed=7):
    """Batch > 1 case: rows share one cache, slots scattered per row."""
    gen = torch.Generator().manual_seed(seed)
    slots = torch.randperm(NUM_SLOTS, generator=gen)
    page_table = torch.full((len(lengths), TABLE_WIDTH), -1, dtype=torch.int32)
    row_slots = []
    offset = 0
    for row, length in enumerate(lengths):
        row_slots.append(slots[offset : offset + length])
        page_table[row, :length] = slots[offset : offset + length].to(torch.int32)
        offset += length
    k_cache = torch.randn(NUM_SLOTS, 1, HEADS_K, HEAD_DIM, generator=gen)
    v_cache = torch.randn(NUM_SLOTS, 1, HEADS_K, HEAD_DIM, generator=gen)
    q = torch.randn(len(lengths), 1, HEADS_Q, HEAD_DIM, generator=gen)
    return q, page_table, k_cache, v_cache, row_slots


def _check_multi_request(lengths, window_size=(-1, -1), **kwargs):
    q, page_table, k_cache, v_cache, row_slots = _multi_request_case(lengths)
    out = flash_attn_with_kvcache(
        q.to(device=DEVICE, dtype=torch.float16),
        k_cache.to(device=DEVICE, dtype=torch.float16),
        v_cache.to(device=DEVICE, dtype=torch.float16),
        cache_seqlens=torch.tensor(lengths, dtype=torch.int32, device=DEVICE),
        page_table=page_table.to(DEVICE),
        causal=True,
        window_size=window_size,
        **kwargs,
    )
    torch.xpu.synchronize()
    for row, length in enumerate(lengths):
        ref = reference(
            q[row : row + 1],
            k_cache,
            v_cache,
            row_slots[row],
            causal=True,
            window_size=window_size,
        )
        assert torch.allclose(
            out[row : row + 1].float().cpu(),
            ref,
            atol=2e-2,
            rtol=2e-2,
        )


@pytest.mark.parametrize("bound", [37, 64])
def test_page_size_1_multi_request_max_seqlen_k_positive(bound):
    # B > 1 with a caller-provided bound (exact max, and a wider bucket):
    # the bound is forwarded to the varlen kernel and both rows must
    # match their fp32 references.
    _check_multi_request([37, 37], max_seqlen_k=bound)


@pytest.mark.parametrize("window_size", [(-1, -1), (8, 0)])
def test_page_size_1_multi_request_negative_max_seqlen_k_falls_back(window_size):
    # Regression test for the Round 3 blocking item: on the B > 1 branch
    # a negative max_seqlen_k sentinel is truthy, so `if not
    # max_seqlen_k` forwarded it into the varlen kernel, where it
    # silently corrupted the attention mask (no exception, no NaN).
    # Like the B == 1 branch, it must fall back to the live maximum.
    _check_multi_request([37, 37], window_size=window_size, max_seqlen_k=-5)


def _tiny_inputs(page_table, cache_seqlens, num_slots=NUM_SLOTS, **kwargs):
    gen = torch.Generator().manual_seed(0)
    q = torch.randn(1, 1, HEADS_Q, HEAD_DIM, generator=gen)
    k_cache = torch.randn(num_slots, 1, HEADS_K, HEAD_DIM, generator=gen)
    v_cache = torch.randn(num_slots, 1, HEADS_K, HEAD_DIM, generator=gen)
    return dict(
        q=q.to(device=DEVICE, dtype=torch.float16),
        k_cache=k_cache.to(device=DEVICE, dtype=torch.float16),
        v_cache=v_cache.to(device=DEVICE, dtype=torch.float16),
        cache_seqlens=cache_seqlens,
        page_table=page_table,
        causal=True,
        **kwargs,
    )


def test_page_size_1_rejects_mismatched_page_table_rows():
    # Two requests of cache_seqlens but a single page_table row: the
    # single-request branch must not index the second request's length
    # against the first request's row.
    page_table = torch.full((1, TABLE_WIDTH), -1, dtype=torch.int32, device=DEVICE)
    inputs = _tiny_inputs(
        page_table,
        torch.tensor([37, 50], dtype=torch.int32, device=DEVICE),
    )
    inputs["q"] = torch.randn(
        2, 1, HEADS_Q, HEAD_DIM, generator=torch.Generator().manual_seed(0)
    ).to(device=DEVICE, dtype=torch.float16)
    with pytest.raises(AssertionError):
        flash_attn_with_kvcache(**inputs)


def test_page_size_1_rejects_seqlen_beyond_table_width():
    # cache_seqlens wider than the page_table row would slice-truncate
    # the row and read out of bounds; it must be rejected eagerly.
    page_table = torch.full((1, 32), -1, dtype=torch.int32, device=DEVICE)
    inputs = _tiny_inputs(
        page_table,
        torch.tensor([64], dtype=torch.int32, device=DEVICE),
    )
    with pytest.raises(AssertionError):
        flash_attn_with_kvcache(**inputs)


def test_page_size_1_rejects_max_seqlen_k_beyond_table_width():
    page_table = torch.full((1, 32), -1, dtype=torch.int32, device=DEVICE)
    inputs = _tiny_inputs(
        page_table,
        torch.tensor([16], dtype=torch.int32, device=DEVICE),
        max_seqlen_k=64,
    )
    with pytest.raises(AssertionError):
        flash_attn_with_kvcache(**inputs)


def test_page_size_1_rejects_empty_cache():
    page_table = torch.full((1, TABLE_WIDTH), -1, dtype=torch.int32, device=DEVICE)
    inputs = _tiny_inputs(
        page_table,
        torch.tensor([37], dtype=torch.int32, device=DEVICE),
        num_slots=0,
    )
    with pytest.raises(AssertionError):
        flash_attn_with_kvcache(**inputs)


def test_page_size_1_rejects_bad_cu_seqlens_q():
    page_table = torch.full((1, TABLE_WIDTH), -1, dtype=torch.int32, device=DEVICE)
    inputs = _tiny_inputs(
        page_table,
        torch.tensor([37], dtype=torch.int32, device=DEVICE),
        cu_seqlens_q=torch.tensor([0, 37, 74], dtype=torch.int32, device=DEVICE),
    )
    with pytest.raises(AssertionError):
        flash_attn_with_kvcache(**inputs)
