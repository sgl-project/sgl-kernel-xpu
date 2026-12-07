# SPDX-License-Identifier: Apache-2.0
"""Decode split-KV GQA FMHA coverage for the Xe3 (CRI) paged path.

Every case below runs on the GQA decode tile (`use_gqa_decode_tile` in
`flash_attentionXe35_common.hpp`): one query token per request, GQA ratio at
most 8, paged BF16 cache, page size 64 or 128, no sinks or LSE output.  The
tile runs the decode split-KV kernel (xe_fmha_fwd_decode_splitkv_kernel.hpp),
whose last split merges the fp32 partials in the same launch.
Cases cover ragged cache lengths, page-tail handling, sliding windows that
start inside a tile, GQA ratios 1/4/8, head dims 64/128/256, page sizes 64 and
128, and split counts that leave some splits empty.  The default heuristic
(`choose_decode_kv_splits`) targets about 64 workgroups.  The B=8 KV16 cases
run one split, the Muse TP4 B=8 KV4 cases run 2 splits, and the small-slot
cases run up to 8.  num_splits=0 picks the split count from the heuristic;
num_splits=1 forces one split (batch-invariant, no merge).
"""

import pytest
import sgl_kernel  # noqa: F401 - registers torch.ops.sgl_kernel.* custom ops
import torch
from sgl_kernel.flash_attn import flash_attn_with_kvcache

pytestmark = pytest.mark.arch("xe35")


def is_xpu_available():
    return hasattr(torch, "xpu") and torch.xpu.is_available()


def is_cri_device():
    if not is_xpu_available():
        return False
    return sgl_kernel.is_xe3_arch()


def reference(q, k_cache, v_cache, page_table, cache_seqlens, window_left):
    """FP32 CPU reference for one-token paged decode with GQA."""
    batch, heads_q, head_dim = q.shape
    _, page_size, heads_kv, _ = k_cache.shape
    group = heads_q // heads_kv
    k_cache = k_cache.cpu().float()
    v_cache = v_cache.cpu().float()
    page_table = page_table.cpu()
    out = torch.zeros(batch, heads_q, head_dim, dtype=torch.float32)
    for b in range(batch):
        length = int(cache_seqlens[b])
        if length == 0:
            continue
        pages = page_table[b, : (length + page_size - 1) // page_size]
        k = k_cache[pages].reshape(-1, heads_kv, head_dim)[:length]
        v = v_cache[pages].reshape(-1, heads_kv, head_dim)[:length]
        qb = q[b].cpu().float().view(heads_kv, group, head_dim)
        scores = torch.einsum("kgd,skd->kgs", qb, k) * head_dim**-0.5
        if window_left >= 0:
            first = length - 1 - window_left
            if first > 0:
                scores[..., :first] = float("-inf")
        probs = torch.softmax(scores, dim=-1)
        out[b] = torch.einsum("kgs,skd->kgd", probs, v).reshape(heads_q, head_dim)
    return out


def run_case(lengths, heads_q, heads_kv, head_dim, page_size, window, seed=0):
    device = torch.device("xpu")
    dtype = torch.bfloat16
    torch.manual_seed(seed)
    batch = len(lengths)
    max_len = max(lengths)
    pages_per_seq = max(1, (max_len + page_size - 1) // page_size)
    num_pages = batch * pages_per_seq + 3
    q = torch.randn(batch, heads_q, head_dim, device=device, dtype=dtype)
    k_cache = torch.randn(
        num_pages, page_size, heads_kv, head_dim, device=device, dtype=dtype
    )
    v_cache = torch.randn_like(k_cache)
    page_table = torch.randperm(num_pages, dtype=torch.int32, device=device)[
        : batch * pages_per_seq
    ].view(batch, pages_per_seq)
    cache_seqlens = torch.tensor(lengths, dtype=torch.int32, device=device)
    cu_seqlens_q = torch.arange(batch + 1, dtype=torch.int32, device=device)

    out = flash_attn_with_kvcache(
        q,
        k_cache,
        v_cache,
        cache_seqlens=cache_seqlens,
        page_table=page_table,
        cu_seqlens_q=cu_seqlens_q,
        max_seqlen_q=1,
        max_seqlen_k=max_len,
        softmax_scale=head_dim**-0.5,
        causal=True,
        window_size=window,
        rotary_interleaved=False,
    )
    torch.xpu.synchronize()
    ref = reference(q, k_cache, v_cache, page_table, lengths, window[0])
    return out.float().cpu(), ref


CASES = [
    # Muse Spark production decode shape: B=8, 4096 prefill + 1 token.
    pytest.param([4097] * 8, 128, 16, 64, 64, (-1, -1), id="decode-b8-global"),
    pytest.param([4097] * 8, 128, 16, 64, 64, (2047, 0), id="decode-b8-swa2047"),
    # An empty cache slot must give a zero (not NaN) row and not disturb its neighbours.
    pytest.param([0, 65, 4097], 128, 16, 64, 64, (-1, -1), id="empty-slot-global"),
    pytest.param([0, 65, 4097], 128, 16, 64, 64, (2047, 0), id="empty-slot-swa2047"),
    # Ragged lengths, tile and page tails, windows that start mid tile.
    pytest.param([1, 63, 64, 65, 129], 128, 16, 64, 64, (-1, -1), id="ragged-global"),
    pytest.param([1, 63, 64, 65, 129], 128, 16, 64, 64, (63, 0), id="ragged-swa63"),
    pytest.param(
        [200, 4097, 1, 2048, 2049, 2112],
        128,
        16,
        64,
        64,
        (2047, 0),
        id="ragged-swa2047",
    ),
    pytest.param(
        [200, 4097, 1, 2048, 2049, 2112],
        128,
        16,
        64,
        64,
        (-1, -1),
        id="ragged-long-global",
    ),
    # Other GQA ratios and tiny batch (many splits per slot).
    pytest.param([777, 4097], 32, 8, 64, 64, (-1, -1), id="gqa4-global"),
    pytest.param([777, 4097], 16, 16, 64, 64, (300, 0), id="gqa1-swa300"),
    pytest.param([5000], 8, 1, 64, 64, (-1, -1), id="gqa8-single-slot"),
    # Three slots force 8 splits; the 1- and 63-token requests leave 7 splits
    # empty, and the 2048-token request ends exactly on a tile boundary.
    pytest.param(
        [1, 63, 4097, 2048], 8, 1, 64, 64, (-1, -1), id="gqa8-ragged-many-splits"
    ),
    pytest.param(
        [1, 63, 4097, 2048], 8, 1, 64, 64, (2047, 0), id="gqa8-ragged-many-splits-swa"
    ),
    # head_dim 128 goes through the same dispatch (decode_128 target).
    pytest.param([4097, 130, 1], 128, 16, 128, 64, (-1, -1), id="hd128-global"),
    pytest.param([4097, 130, 1], 128, 16, 128, 64, (2047, 0), id="hd128-swa2047"),
    # head_dim 256 (decode_256 target).  Page size 64 and local windows are not
    # on the tuned HD256 KV-split tile, so these take the GQA decode tile.
    pytest.param([4097, 130, 1], 64, 8, 256, 64, (-1, -1), id="hd256-global"),
    pytest.param([4097, 130, 1], 64, 8, 256, 64, (2047, 0), id="hd256-swa2047"),
    pytest.param(
        [4097, 130, 1], 64, 8, 256, 128, (2047, 0), id="hd256-page128-swa2047"
    ),
    # Page size 128 uses the generic tile-in-page addressing.
    pytest.param([4097, 130, 1], 128, 16, 64, 128, (-1, -1), id="page128-global"),
    pytest.param([4097, 130, 1], 128, 16, 64, 128, (2047, 0), id="page128-swa2047"),
]


@pytest.mark.skipif(not is_xpu_available(), reason="Intel XPU not available")
@pytest.mark.skipif(not is_cri_device(), reason="Requires a CRI (Xe3P) device")
@pytest.mark.parametrize("lengths,heads_q,heads_kv,head_dim,page_size,window", CASES)
def test_decode_splitkv(lengths, heads_q, heads_kv, head_dim, page_size, window):
    out, ref = run_case(lengths, heads_q, heads_kv, head_dim, page_size, window)
    assert torch.isfinite(out).all()
    torch.testing.assert_close(out, ref, rtol=5e-3, atol=5e-3)


@pytest.mark.skipif(not is_xpu_available(), reason="Intel XPU not available")
@pytest.mark.skipif(not is_cri_device(), reason="Requires a CRI (Xe3P) device")
def test_decode_splitkv_repeat_is_deterministic():
    """The split-KV merge runs in fixed split order: repeated launches agree bit for bit.

    One request with 16 KV heads gives 16 slots, which the default heuristic
    (about 64 workgroups) cuts into 4 splits, so the ReduceSplitK path is exercised.
    """
    outs = []
    for _ in range(3):
        out, _ = run_case([4097], 128, 16, 64, 64, (-1, -1), seed=1)
        outs.append(out)
    assert torch.equal(outs[0], outs[1])
    assert torch.equal(outs[0], outs[2])


# ---------------------------------------------------------------------------
# Muse-Spark-Open TP4 decode (B=8 only).
#
# Each TP4 rank has Q32 / KV4 heads (GQA 8), head_dim 64, page_size 64, a BF16
# cache and softmax scale 64**-0.5 * qk_scale_factor.  The 46 sliding layers
# pass the 2048-token window as (2047, 0); the 16 NoPE layers are global.
# Serving decode KV lengths run from ISL+1 = 4097 to ISL+OSL = 5120; the
# "window-edges" set adds shorter lengths around the window.  The call mirrors
# XPUAttentionBackend.forward_decode: q is the Q slot of the per-rank
# [M, 4608] qkv buffer made contiguous, cache_seqlens and the page table are
# int32, max_seqlen_k keeps its default 0, and softcap is 0.  sglang passes
# num_splits=1 under deterministic inference and 0 otherwise.  With 0 the Xe35
# path picks 2 splits for this shape (32 slots); with 1 it runs one split.
# ---------------------------------------------------------------------------

MUSE_BATCH = 8
MUSE_HQ, MUSE_HKV, MUSE_D, MUSE_PAGE = 32, 4, 64, 64
MUSE_QKV_WIDTH = 4608  # Q32 + K4 + V-slot 36, each 64 wide
MUSE_SCALE = MUSE_D**-0.5 * 5.4730064863875
MUSE_SWA = (2047, 0)
MUSE_GLOBAL = (-1, -1)
# XPU graph decode binds the page table at the full ceil(max_context / 64)
# width and zero-fills the tail, so padding entries point at page 0.  Eager
# decode uses ceil(max_len / 64).
MUSE_GRAPH_PAGES = 160
# Finite stand-in for stale cache rows that the window or length must mask:
# if one leaked into the softmax it would dominate the output.
MUSE_STALE = 1.0e4
MUSE_V_OUTLIER_CHANNELS = [5, 33]

MUSE_LENGTHS = {
    # Mixed decode progress in one batch: the first step, page and tile edges
    # (4160 = 65 pages, 4223 is one short of 66 pages) and the last step.
    "mixed": [4097, 4160, 4223, 4800, 5119, 5120, 4352, 4999],
    "first-step": [4097] * 8,
    "last-step": [5120] * 8,
    # Lengths around the window: 2047 and 2048 see every key, 2049 masks only
    # the first key.  The window start is on a tile boundary for 4096 (2048),
    # one key past it for 4097 (2049), and one key before one for 4159 (2111).
    "window-edges": [2047, 2048, 2049, 2050, 4096, 4097, 4159, 2112],
}


def _rms_heads(x):
    """Weightless per-head RMSNorm (eps 1e-5), giving each head a norm of about sqrt(64)."""
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-5)


def _muse_tensors(dist, num_pages, gen):
    """Return fp32 CPU q [8, 32, 64] and k/v caches [num_pages, 64, 4, 64].

    "peaked" also returns, per (request, KV head), the query direction to
    plant as one key.
    """
    shape = (num_pages, MUSE_PAGE, MUSE_HKV, MUSE_D)
    q = torch.randn(MUSE_BATCH, MUSE_HQ, MUSE_D, generator=gen)
    k = torch.randn(shape, generator=gen)
    v = torch.randn(shape, generator=gen)
    planted = None
    if dist == "normal":
        pass
    elif dist == "qknorm":
        # Production: q and k leave the weightless QK RMSNorm.
        q, k = _rms_heads(q), _rms_heads(k)
    elif dist == "peaked":
        # The 8 query heads of a group are nearly parallel, and one visible key
        # matches them.  Its logit is ~0.684 * 64 = 44, while the others spread ~5.5.
        q = q.view(MUSE_BATCH, MUSE_HKV, MUSE_HQ // MUSE_HKV, MUSE_D)
        q = _rms_heads(q[:, :, :1] + 0.05 * q)
        planted = q[:, :, 0].clone()
        q = q.reshape(MUSE_BATCH, MUSE_HQ, MUSE_D)
        k = _rms_heads(k)
    elif dist == "outlier":
        # Student-t (df=2) keys plus large outlier channels on k and v.
        chi2 = (torch.randn((2,) + shape, generator=gen) ** 2).mean(0)
        k = (k / chi2.sqrt()).clamp(-60, 60)
        k[..., [3, 17, 40]] *= 12.0
        v[..., MUSE_V_OUTLIER_CHANNELS] *= 50.0
        q = _rms_heads(q)
    elif dist == "constkey":
        # Every key of a head is identical, so all logits tie and the output
        # is the plain mean of the visible V rows.
        q = _rms_heads(q)
        key = _rms_heads(torch.randn(MUSE_HKV, MUSE_D, generator=gen))
        k = key.expand(shape).clone()
    elif dist == "tinyq":
        # Near-zero query: near-uniform attention over thousands of keys.
        q = q * 1e-3
    else:
        raise ValueError(dist)
    return q, k, v, planted


def _visible_range(length, window_left):
    first = 0
    if window_left >= 0:
        first = max(0, length - 1 - window_left)
    return first, length


def muse_decode_case(
    lengths,
    window,
    dist="qknorm",
    seed=0,
    num_splits=0,
    graph_width=False,
    compute_ref=True,
):
    """Run one Muse TP4 B=8 decode step; return (kernel out, fp64 reference or None)."""
    assert len(lengths) == MUSE_BATCH
    device = torch.device("xpu")
    gen = torch.Generator().manual_seed(seed)
    pages_needed = [(n + MUSE_PAGE - 1) // MUSE_PAGE for n in lengths]
    # Page 0 is the padding page that zero-filled page-table tails point at,
    # and 9 spare pages stay unreferenced.  The request pages are distinct but
    # scattered over the pool.
    num_pages = 1 + sum(pages_needed) + 9
    q, k, v, planted = _muse_tensors(dist, num_pages, gen)

    width = MUSE_GRAPH_PAGES if graph_width else max(pages_needed)
    page_table = torch.zeros(MUSE_BATCH, width, dtype=torch.int32)
    perm = torch.randperm(num_pages - 1, generator=gen)[: sum(pages_needed)] + 1
    start = 0
    for b, n in enumerate(pages_needed):
        page_table[b, :n] = perm[start : start + n].to(torch.int32)
        start += n

    # Fill every slot outside a request's visible range.  Rows in a page
    # that holds a visible key get MUSE_STALE: the kernel loads them and must
    # mask them.  Pages with no visible key (out of window, padding, spare)
    # get NaN: the kernel must not read them at all.
    k_flat = k.view(-1, MUSE_HKV, MUSE_D)
    v_flat = v.view(-1, MUSE_HKV, MUSE_D)
    visible = torch.zeros(num_pages * MUSE_PAGE, dtype=torch.bool)
    touched = torch.zeros(num_pages, dtype=torch.bool)
    for b, length in enumerate(lengths):
        first, last = _visible_range(length, window[0])
        pos = torch.arange(first, last)
        pages = page_table[b, pos // MUSE_PAGE].long()
        visible[pages * MUSE_PAGE + pos % MUSE_PAGE] = True
        touched[pages] = True
        if planted is not None:
            p = int(torch.randint(first, last, (1,), generator=gen))
            slot = int(page_table[b, p // MUSE_PAGE]) * MUSE_PAGE + p % MUSE_PAGE
            k_flat[slot] = planted[b]
    stale = ~visible & touched.repeat_interleave(MUSE_PAGE)
    unread = ~touched.repeat_interleave(MUSE_PAGE)
    for t in (k_flat, v_flat):
        t[stale] = MUSE_STALE
        t[unread] = float("nan")

    q_bf = q.to(torch.bfloat16)
    k_bf = k.to(torch.bfloat16)
    v_bf = v.to(torch.bfloat16)

    # Serving layout: q is the Q slot of the per-rank qkv buffer.
    qkv = torch.randn(MUSE_BATCH, MUSE_QKV_WIDTH, generator=gen).to(torch.bfloat16)
    qkv[:, : MUSE_HQ * MUSE_D] = q_bf.reshape(MUSE_BATCH, -1)
    qkv = qkv.to(device)
    q_dev = qkv[:, : MUSE_HQ * MUSE_D].contiguous().view(-1, MUSE_HQ, MUSE_D)

    out = flash_attn_with_kvcache(
        q=q_dev,
        k_cache=k_bf.to(device),
        v_cache=v_bf.to(device),
        page_table=page_table.to(device),
        cache_seqlens=torch.tensor(lengths, dtype=torch.int32, device=device),
        cu_seqlens_q=torch.arange(0, MUSE_BATCH + 1, dtype=torch.int32, device=device),
        cu_seqlens_k_new=None,
        max_seqlen_q=1,
        softmax_scale=MUSE_SCALE,
        causal=True,
        window_size=window,
        softcap=0.0,
        k_descale=None,
        v_descale=None,
        return_softmax_lse=False,
        num_splits=num_splits,
    )
    torch.xpu.synchronize()
    ref = None
    if compute_ref:
        ref = muse_reference(q_bf, k_bf, v_bf, page_table, lengths, window[0])
    return out.float().cpu(), ref


def muse_reference(q, k_cache, v_cache, page_table, lengths, window_left):
    """FP64 reference over the bf16 inputs that reads only the visible keys."""
    group = MUSE_HQ // MUSE_HKV
    out = torch.empty(MUSE_BATCH, MUSE_HQ, MUSE_D, dtype=torch.float64)
    for b, length in enumerate(lengths):
        first, last = _visible_range(length, window_left)
        pages = page_table[b, : (length + MUSE_PAGE - 1) // MUSE_PAGE].long()
        k = k_cache[pages].reshape(-1, MUSE_HKV, MUSE_D)[first:last].double()
        v = v_cache[pages].reshape(-1, MUSE_HKV, MUSE_D)[first:last].double()
        qb = q[b].double().view(MUSE_HKV, group, MUSE_D)
        probs = torch.softmax(torch.einsum("kgd,skd->kgs", qb, k) * MUSE_SCALE, -1)
        out[b] = torch.einsum("kgs,skd->kgd", probs, v).reshape(MUSE_HQ, MUSE_D)
    return out


def assert_muse_close(out, ref, dist):
    assert torch.isfinite(out).all(), "non-finite decode output"
    ref = ref.float()
    if dist == "outlier":
        # The output and P in the P*V MMA are BF16, so the error scales with
        # |V|.  Bring the 50x V channels back to unit scale so the other
        # channels keep the normal tolerance.
        unscale = torch.ones(MUSE_D)
        unscale[MUSE_V_OUTLIER_CHANNELS] = 1 / 50.0
        out, ref = out * unscale, ref * unscale
    # Near-uniform attention (tiny q, tied keys) averages thousands of V rows
    # into an output of about 0.02, so it needs a tighter absolute tolerance.
    atol = 1e-3 if dist in ("tinyq", "constkey") else 8e-3
    torch.testing.assert_close(out, ref, rtol=1e-2, atol=atol)


MUSE_WINDOWS = [
    pytest.param(MUSE_SWA, id="swa2047"),
    pytest.param(MUSE_GLOBAL, id="global"),
]
MUSE_DISTS = ["normal", "qknorm", "peaked", "outlier", "constkey", "tinyq"]


def requires_cri(fn):
    fn = pytest.mark.skipif(not is_cri_device(), reason="Requires a CRI (Xe3P) device")(
        fn
    )
    return pytest.mark.skipif(not is_xpu_available(), reason="Intel XPU not available")(
        fn
    )


@requires_cri
@pytest.mark.parametrize("window", MUSE_WINDOWS)
@pytest.mark.parametrize("graph_width", [False, True], ids=["eager-pt", "graph-pt"])
@pytest.mark.parametrize("lengths", list(MUSE_LENGTHS))
def test_muse_tp4_decode(lengths, graph_width, window):
    out, ref = muse_decode_case(
        MUSE_LENGTHS[lengths], window, num_splits=1, graph_width=graph_width
    )
    assert_muse_close(out, ref, "qknorm")


@requires_cri
@pytest.mark.parametrize("window", MUSE_WINDOWS)
def test_muse_tp4_decode_num_splits_auto_matches_one(window):
    """num_splits=0 (auto, 2 splits here) and num_splits=1 (deterministic, one split)
    agree to bf16 accuracy; the split partials are fp32, so they differ only in merge order.
    """
    outs = [
        muse_decode_case(
            MUSE_LENGTHS["mixed"],
            window,
            seed=6,
            num_splits=n,
            graph_width=True,
            compute_ref=False,
        )[0]
        for n in (0, 1)
    ]
    torch.testing.assert_close(outs[0], outs[1], rtol=5e-3, atol=5e-3)


@requires_cri
@pytest.mark.long_test
@pytest.mark.parametrize("window", MUSE_WINDOWS)
@pytest.mark.parametrize("lengths", ["mixed", "window-edges"])
@pytest.mark.parametrize("dist", MUSE_DISTS)
def test_muse_tp4_decode_distributions(dist, lengths, window):
    out, ref = muse_decode_case(
        MUSE_LENGTHS[lengths], window, dist=dist, seed=11, graph_width=True
    )
    assert_muse_close(out, ref, dist)


@requires_cri
@pytest.mark.parametrize("window", MUSE_WINDOWS)
def test_muse_tp4_decode_repeat_is_bitwise(window):
    """Deterministic inference pins num_splits=1, so repeated runs must match bit for bit."""
    outs = [
        muse_decode_case(
            MUSE_LENGTHS["mixed"],
            window,
            seed=3,
            num_splits=1,
            graph_width=True,
            compute_ref=False,
        )[0]
        for _ in range(4)
    ]
    for other in outs[1:]:
        assert torch.equal(outs[0], other)


@requires_cri
@pytest.mark.parametrize("window", MUSE_WINDOWS)
def test_muse_tp4_decode_eager_matches_graph_page_table(window):
    """Eager (narrow) and XPU-graph (wide, zero-padded) page tables agree bitwise.

    The data and scattered pages are the same.  Only the page-table width
    differs, as it does between eager decode and graph replay in serving.
    """
    lengths = MUSE_LENGTHS["mixed"]
    eager, _ = muse_decode_case(
        lengths, window, seed=4, num_splits=1, compute_ref=False
    )
    graph, _ = muse_decode_case(
        lengths, window, seed=4, num_splits=1, graph_width=True, compute_ref=False
    )
    assert torch.equal(eager, graph)


@requires_cri
@pytest.mark.parametrize("window", MUSE_WINDOWS)
def test_muse_tp4_decode_batch_invariant(window):
    """With num_splits=1, a request's output does not depend on the other 7 requests.

    Request 0 keeps its data, pages and length while every other request is
    redrawn with different lengths at the same page-table width.
    """
    device = torch.device("xpu")
    gen = torch.Generator().manual_seed(8)
    length0 = 4800
    pages0 = (length0 + MUSE_PAGE - 1) // MUSE_PAGE
    num_pages = 1 + MUSE_BATCH * MUSE_GRAPH_PAGES
    shape = (num_pages, MUSE_PAGE, MUSE_HKV, MUSE_D)
    k = _rms_heads(torch.randn(shape, generator=gen)).to(torch.bfloat16)
    v = torch.randn(shape, generator=gen).to(torch.bfloat16)
    q = _rms_heads(torch.randn(MUSE_BATCH, MUSE_HQ, MUSE_D, generator=gen))
    q = q.to(torch.bfloat16)
    perm = (torch.randperm(num_pages - 1, generator=gen) + 1).to(torch.int32)
    outs = []
    for others in ([4097, 4160, 4223, 5119, 5120, 4352, 4999], [5120] * 7):
        lengths = [length0] + others
        page_table = torch.zeros(MUSE_BATCH, MUSE_GRAPH_PAGES, dtype=torch.int32)
        page_table[0, :pages0] = perm[:pages0]
        for b, n in enumerate(lengths[1:], start=1):
            n_pages = (n + MUSE_PAGE - 1) // MUSE_PAGE
            base = b * MUSE_GRAPH_PAGES
            page_table[b, :n_pages] = perm[base : base + n_pages]
        out = flash_attn_with_kvcache(
            q=q.to(device),
            k_cache=k.to(device),
            v_cache=v.to(device),
            page_table=page_table.to(device),
            cache_seqlens=torch.tensor(lengths, dtype=torch.int32, device=device),
            cu_seqlens_q=torch.arange(
                0, MUSE_BATCH + 1, dtype=torch.int32, device=device
            ),
            max_seqlen_q=1,
            softmax_scale=MUSE_SCALE,
            causal=True,
            window_size=window,
            softcap=0.0,
            num_splits=1,
        )
        torch.xpu.synchronize()
        outs.append(out[0].cpu())
    assert torch.equal(outs[0], outs[1])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
