# SPDX-License-Identifier: Apache-2.0
"""Minimal Xe3 flash attention UT for simulator validation.

This covers the Xe3P/Xe35 flash-attention entry via flash_attn_with_kvcache
and keeps shapes intentionally tiny so it can run on simulator hardware.
"""

import pytest
import sgl_kernel  # noqa: F401 - registers torch.ops.sgl_kernel.* custom ops
import torch
import torch.nn.functional as F
from sgl_kernel.flash_attn import flash_attn_with_kvcache

pytestmark = pytest.mark.arch("xe35")


def cpu_ref(
    q,
    k_cache,
    v_cache,
    page_table,
    cache_seqlens,
    seqlen_q,
    softmax_scale,
    window_size=(-1, -1),
    causal=False,
    sinks=None,
    upcast=False,
):
    """
    CPU reference implementation for paged flash attention.

    Args:
        q: (batch, seqlen_q, num_heads_q, head_dim)
        k_cache: (batch, page_size, num_heads_kv, head_dim)
        v_cache: (batch, page_size, num_heads_kv, head_dim)
        page_table: (batch, num_pages_per_seq)
        cache_seqlens: (batch,) - cache length per batch
        seqlen_q: query sequence length
        softmax_scale: scaling factor for attention
        window_size: local attention window, inclusive, on the query row index
        causal: whether to force right window size to 0
        sinks: optional per-head sink scores
        upcast: whether to upcast to fp32 for computation

    Returns:
        out: (batch, seqlen_q, num_heads_q, head_dim) attention output
    """
    batch, _, num_heads_q, head_dim = q.shape
    _, page_size, num_heads_kv, _ = k_cache.shape

    q = q.cpu()
    k_cache = k_cache.cpu()
    v_cache = v_cache.cpu()
    page_table = page_table.cpu()
    cache_seqlens = cache_seqlens.cpu()
    sinks = sinks.cpu() if isinstance(sinks, torch.Tensor) else sinks

    if isinstance(window_size, torch.Tensor):
        window_size = tuple(int(w) for w in window_size)
    if causal:
        window_size = (window_size[0], 0)

    if upcast:
        q_compute = q.float()
        k_cache_compute = k_cache.float()
        v_cache_compute = v_cache.float()
    else:
        q_compute = q
        k_cache_compute = k_cache
        v_cache_compute = v_cache

    out = torch.zeros(
        batch, seqlen_q, num_heads_q, head_dim, dtype=q_compute.dtype, device="cpu"
    )

    for b in range(batch):
        cache_len = cache_seqlens[b].item()
        page_indices = page_table[b]

        k_seq = []
        v_seq = []
        for page_idx in page_indices:
            if len(k_seq) * page_size >= cache_len:
                break
            k_seq.append(k_cache_compute[page_idx.item()])
            v_seq.append(v_cache_compute[page_idx.item()])

        if len(k_seq) == 0:
            continue

        k_full = torch.cat(k_seq, dim=0)[:cache_len]
        v_full = torch.cat(v_seq, dim=0)[:cache_len]
        q_batch = q_compute[b]

        for h in range(num_heads_q):
            # GQA mapping: contiguous groups of Q heads share one KV head.
            # Example: nheads_q=4, nheads_kv=2 -> [0, 0, 1, 1].
            group_size = num_heads_q // num_heads_kv if num_heads_kv > 0 else 1
            h_kv = h // group_size if num_heads_kv > 0 else 0
            q_head = q_batch[:, h, :]
            k_head = k_full[:, h_kv, :]
            v_head = v_full[:, h_kv, :]

            scores = torch.matmul(q_head, k_head.t()) * softmax_scale

            if window_size[0] >= 0 or window_size[1] >= 0:
                local_mask = torch.ones_like(scores, dtype=torch.bool)
                left_window, right_window = window_size
                for row_idx in range(seqlen_q):
                    row_kv_idx = row_idx + cache_len - seqlen_q
                    left_bound = (
                        0 if left_window < 0 else max(0, row_kv_idx - left_window)
                    )
                    right_bound = (
                        cache_len - 1
                        if right_window < 0
                        else min(cache_len - 1, row_kv_idx + right_window)
                    )
                    if left_bound <= right_bound:
                        local_mask[row_idx, left_bound : right_bound + 1] = False
                scores = scores.masked_fill(local_mask, float("-inf"))

            if sinks is not None:
                sink_score = sinks[h].to(scores.dtype).view(1, 1).expand(seqlen_q, 1)
                scores = torch.cat([scores, sink_score], dim=-1)

            attn_weights = F.softmax(scores, dim=-1, dtype=q_compute.dtype)
            if sinks is not None:
                attn_weights = attn_weights[..., :-1]
            if window_size[0] >= 0 or window_size[1] >= 0:
                attn_weights = attn_weights.masked_fill(
                    torch.all(local_mask, dim=-1, keepdim=True), 0.0
                )

            out[b, :, h, :] = torch.matmul(attn_weights, v_head)

    return out


def is_xpu_available() -> bool:
    return hasattr(torch, "xpu") and torch.xpu.is_available()


def is_cri_device() -> bool:
    if not is_xpu_available():
        return False
    try:
        from sgl_kernel import is_xe3_arch

        return is_xe3_arch()
    except ImportError:
        return False


@pytest.mark.skipif(not is_xpu_available(), reason="Intel XPU not available")
@pytest.mark.skipif(not is_cri_device(), reason="Requires a CRI (Xe3P) device")
@pytest.mark.parametrize("window_left", [0, 1, 63, 1023, 2046, 2047, 2048, 4095])
@pytest.mark.parametrize("page_size", [64, 128])
def test_flash_attention_xe3_prefill_local_window_boundary(window_left, page_size):
    batch, seqlen_q, seqlen_k = 1, 128, 2113
    nheads_q, nheads_kv, head_dim = 4, 2, 64
    pages_per_seq = (seqlen_k + page_size - 1) // page_size
    q = torch.randn(
        batch, seqlen_q, nheads_q, head_dim, device="xpu", dtype=torch.bfloat16
    )
    k_cache = torch.randn(
        batch * pages_per_seq,
        page_size,
        nheads_kv,
        head_dim,
        device="xpu",
        dtype=torch.bfloat16,
    )
    v_cache = torch.randn_like(k_cache)
    page_table = torch.arange(
        batch * pages_per_seq, device="xpu", dtype=torch.int32
    ).view(batch, pages_per_seq)
    cache_seqlens = torch.full((batch,), seqlen_k, device="xpu", dtype=torch.int32)
    cu_seqlens_q = torch.arange(batch + 1, device="xpu", dtype=torch.int32) * seqlen_q
    scale = head_dim**-0.5
    window_size = (window_left, 0)

    out = flash_attn_with_kvcache(
        q.view(batch * seqlen_q, nheads_q, head_dim),
        k_cache,
        v_cache,
        cache_seqlens=cache_seqlens,
        page_table=page_table,
        cu_seqlens_q=cu_seqlens_q,
        max_seqlen_q=seqlen_q,
        max_seqlen_k=seqlen_k,
        softmax_scale=scale,
        causal=True,
        window_size=window_size,
        rotary_interleaved=False,
    )
    expected = cpu_ref(
        q.cpu().float(),
        k_cache.cpu().float(),
        v_cache.cpu().float(),
        page_table,
        cache_seqlens,
        seqlen_q,
        scale,
        window_size=window_size,
        causal=True,
        upcast=True,
    )
    torch.testing.assert_close(
        out.float().cpu().reshape_as(expected), expected.float(), rtol=5e-3, atol=5e-3
    )
    torch.xpu.synchronize()


@pytest.mark.skipif(not is_xpu_available(), reason="Intel XPU not available")
@pytest.mark.skipif(not is_cri_device(), reason="Requires a CRI (Xe3P) device")
@pytest.mark.parametrize(
    "nheads_q,nheads_kv",
    [(4, 2), (1, 1), (12, 4), (16, 4), (8, 1), (16, 1), (128, 16)],
)
@pytest.mark.parametrize("causal,local", [(False, False), (False, True), (True, False)])
@pytest.mark.parametrize("window_left", [1, 2047])
@pytest.mark.parametrize("use_sinks", [False, True])
@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("seqlen_q", [1, 128])
@pytest.mark.parametrize("seqlen_k", [128])
@pytest.mark.parametrize("page_size", [128, 64])
@pytest.mark.parametrize("batch", [2])
def test_flash_attention_xe3_fwd(
    batch,
    seqlen_q,
    seqlen_k,
    head_dim,
    page_size,
    causal,
    local,
    window_left,
    use_sinks,
    nheads_q,
    nheads_kv,
):

    device = torch.device("xpu")
    dtype = torch.bfloat16

    if use_sinks and head_dim != 64:
        pytest.skip("use_sinks is only covered for head_dim == 64 in Xe3 minimal UT")

    if local and seqlen_q == 1:
        pytest.skip("local-window coverage uses seqlen_q > 1")

    if not local and window_left != 1:
        pytest.skip("window_left only applies to local attention")

    if (nheads_q, nheads_kv) != (4, 2) and (
        causal or local or use_sinks or head_dim != 64 or page_size != 128
    ):
        pytest.skip("expanded GQA ratios use one representative global configuration")

    window_size = (window_left, 0) if local else (-1, -1)
    case_name = (
        f"b{batch}_q{seqlen_q}_k{seqlen_k}_d{head_dim}_p{page_size}"
        f"_causal{int(causal)}_local{int(local)}_wl{window_left}_sink{int(use_sinks)}"
    )

    num_pages_per_seq = (seqlen_k + page_size - 1) // page_size
    num_pages = batch * num_pages_per_seq

    torch.manual_seed(0)
    q = torch.randn(batch, seqlen_q, nheads_q, head_dim, device=device, dtype=dtype)
    k_cache = torch.randn(
        num_pages, page_size, nheads_kv, head_dim, device=device, dtype=dtype
    )
    v_cache = torch.randn(
        num_pages, page_size, nheads_kv, head_dim, device=device, dtype=dtype
    )
    page_table = torch.arange(num_pages, dtype=torch.int32, device=device).view(
        batch, num_pages_per_seq
    )
    cache_seqlens = torch.full((batch,), seqlen_k, dtype=torch.int32, device=device)
    softmax_scale = head_dim**-0.5
    sinks = torch.randn(nheads_q, device=device, dtype=dtype) if use_sinks else None

    cu_seqlens_q = (
        torch.arange(0, batch + 1, dtype=torch.int32, device=device) * seqlen_q
    )
    q_unpad = q.view(batch * seqlen_q, nheads_q, head_dim)

    out, *_ = flash_attn_with_kvcache(
        q_unpad,
        k_cache,
        v_cache,
        cache_seqlens=cache_seqlens,
        page_table=page_table,
        cu_seqlens_q=cu_seqlens_q,
        max_seqlen_q=seqlen_q,
        max_seqlen_k=seqlen_k,
        softmax_scale=softmax_scale,
        causal=causal,
        window_size=window_size,
        sinks=sinks,
        rotary_interleaved=False,
        return_softmax_lse=True,
    )
    torch.xpu.synchronize()

    out_ref_fp32 = cpu_ref(
        q,
        k_cache,
        v_cache,
        page_table,
        cache_seqlens,
        seqlen_q,
        softmax_scale,
        window_size=window_size,
        causal=causal,
        sinks=sinks,
        upcast=True,
    )
    out_kernel = out.view(batch, seqlen_q, nheads_q, head_dim)
    torch.testing.assert_close(
        out_kernel.float().cpu(),
        out_ref_fp32,
        atol=5e-3,
        rtol=5e-3,
        msg=f"Xe3 flash attention case={case_name}",
    )


@pytest.mark.skipif(not is_xpu_available(), reason="Intel XPU not available")
@pytest.mark.skipif(not is_cri_device(), reason="Requires a CRI (Xe3P) device")
@pytest.mark.parametrize("window_size", [(-1, -1), (63, 0)])
def test_flash_attention_xe3_decode_gqa_fusion(window_size):
    """Cover decode GQA packing, paged tail handling, and local cache bounds."""
    batch, seqlen_q, seqlen_k = 2, 1, 129
    nheads_q, nheads_kv, head_dim, page_size = 128, 16, 64, 64
    device = torch.device("xpu")
    dtype = torch.bfloat16
    pages_per_seq = (seqlen_k + page_size - 1) // page_size
    num_pages = batch * pages_per_seq

    torch.manual_seed(0)
    q = torch.randn(batch, seqlen_q, nheads_q, head_dim, device=device, dtype=dtype)
    k_cache = torch.randn(
        num_pages, page_size, nheads_kv, head_dim, device=device, dtype=dtype
    )
    v_cache = torch.randn_like(k_cache)
    page_table = torch.randperm(num_pages, dtype=torch.int32, device=device).view(
        batch, pages_per_seq
    )
    cache_seqlens = torch.full((batch,), seqlen_k, dtype=torch.int32, device=device)
    cu_seqlens_q = torch.arange(batch + 1, dtype=torch.int32, device=device)
    softmax_scale = head_dim**-0.5

    out, *_ = flash_attn_with_kvcache(
        q.view(batch, nheads_q, head_dim),
        k_cache,
        v_cache,
        cache_seqlens=cache_seqlens,
        page_table=page_table,
        cu_seqlens_q=cu_seqlens_q,
        max_seqlen_q=seqlen_q,
        max_seqlen_k=seqlen_k,
        softmax_scale=softmax_scale,
        causal=True,
        window_size=window_size,
        rotary_interleaved=False,
        return_softmax_lse=True,
    )
    torch.xpu.synchronize()

    ref_fp32 = cpu_ref(
        q,
        k_cache,
        v_cache,
        page_table,
        cache_seqlens,
        seqlen_q,
        softmax_scale,
        window_size=window_size,
        causal=True,
        upcast=True,
    )
    torch.testing.assert_close(
        out.view_as(q).float().cpu(),
        ref_fp32,
        atol=5e-3,
        rtol=5e-3,
    )


# ---------------------------------------------------------------------------
# Muse-Spark-Open TP4 extend (prefill) path.
#
# Mirrors sglang srt/layers/attention/xpu_backend.py::forward_extend for an
# unchunked extend batch without prefix:
#   cu_seqlens_q == cu_seqlens_k = pad(cumsum(seq_lens, int32), (1, 0))
#   cache_seqlens int32, max_seqlen_q = max(seq_lens), max_seqlen_k left at 0,
#   page_table = req_to_token[:, :max_len][:, ::64] // 64 (int32; unused
#   trailing columns are 0, the reserved padding page), num_splits 0,
#   softcap 0, causal=True.
# Per TP4 rank: Q32 / KV4 heads (GQA 8), head_dim 64, page_size 64.
# Sliding layers pass window (2047, 0) (key j visible iff i - 2047 <= j <= i);
# full NoPE layers pass (-1, -1). Softmax scale is 64**-0.5 * qk_scale_factor.
# ---------------------------------------------------------------------------
MUSE_NQ, MUSE_NKV, MUSE_D, MUSE_PAGE = 32, 4, 64, 64
MUSE_SCALE = 64**-0.5 * 5.4730064863875
MUSE_WINDOWS = [(2047, 0), (-1, -1)]
MUSE_DISTS = ["normal", "outlier", "student_t", "near_const_k_spike_v", "large"]
# atol is scaled by the V magnitude of each distribution.
MUSE_TOL = 1e-2
# Eight requests, 3498 tokens: odd lengths and page-tail boundaries.
MUSE_MIXED_SHORT = [1, 63, 64, 65, 127, 129, 1000, 2049]
# Eight requests, 14464 tokens: window edges 2047/2048/2049 and 4095/4096.
MUSE_MIXED_LONG = [2047, 4096, 1, 2049, 63, 4095, 65, 2048]

# is_cri_device() is False when no XPU is present.
requires_xe3 = pytest.mark.skipif(
    not is_cri_device(), reason="Requires a CRI (Xe3P) device"
)


def _weightless_rmsnorm(x, eps=1e-5):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)


def _muse_qkv(seqlens, dist, seed=0):
    """Return bf16 q [T,32,64], k/v [T,4,64] on xpu, and the V magnitude."""
    gen = torch.Generator().manual_seed(seed)
    total = sum(seqlens)

    def randn(*shape):
        return torch.randn(*shape, generator=gen)

    q = randn(total, MUSE_NQ, MUSE_D)
    k = randn(total, MUSE_NKV, MUSE_D)
    v = randn(total, MUSE_NKV, MUSE_D)
    # Per-channel V magnitude, used to scale atol.
    v_scale = torch.ones(MUSE_D)
    if dist == "outlier":
        # A few hot channels before the QK RMSNorm and in V.
        ch = torch.tensor([3, 17, 40, 63])
        q[..., ch] *= 30.0
        k[..., ch] *= 30.0
        v[..., ch] *= 30.0
        v_scale[ch] = 30.0
    elif dist == "student_t":
        # Student-t with 3 degrees of freedom: randn / sqrt(chi2_3 / 3).
        def student_t(*shape):
            chi2 = sum(randn(*shape) ** 2 for _ in range(3))
            return randn(*shape) / torch.sqrt(chi2 / 3.0)

        q = student_t(total, MUSE_NQ, MUSE_D)
        k = student_t(total, MUSE_NKV, MUSE_D)
        v = student_t(total, MUSE_NKV, MUSE_D).clamp(-50, 50)
        v_scale *= 2.0
    elif dist == "near_const_k_spike_v":
        # Near-uniform softmax over the whole window (key logits differ by
        # ~0.1, above bf16 resolution); V spikes of +-64 on each request's
        # first two keys shift a window-edge row by ~64/2048 if the window
        # edge is off by one.
        k = randn(1, MUSE_NKV, MUSE_D) + 3e-2 * k
        start = 0
        for n in seqlens:
            v[start] = 64.0
            if n > 1:
                v[start + 1] = -64.0
            start += n
    elif dist == "large":
        # No QK norm: logits reach ~1e3 and V is ~256.
        q, k, v = 8.0 * q, 8.0 * k, 256.0 * v
        v_scale *= 256.0
    if dist != "large":
        q, k = _weightless_rmsnorm(q), _weightless_rmsnorm(k)
    to = dict(device="xpu", dtype=torch.bfloat16)
    return q.to(**to), k.to(**to), v.to(**to), v_scale.to("xpu")


def _muse_paged_kv(k, v, seqlens, fill=None, seed=1):
    """Scatter k/v into a shuffled paged pool like the serving token pool.

    Page 0 is the reserved padding page. Unused pages and the tail slots of
    each request's last page hold stale data: large garbage, or ``fill``.
    """
    gen = torch.Generator().manual_seed(seed)
    pages = [(n + MUSE_PAGE - 1) // MUSE_PAGE for n in seqlens]
    num_pages = 1 + sum(pages) + 7
    perm = (torch.randperm(num_pages - 1, generator=gen) + 1).tolist()
    shape = (num_pages, MUSE_PAGE, MUSE_NKV, MUSE_D)
    if fill is None:
        k_cache = (100.0 * torch.randn(*shape, generator=gen)).to(k.dtype)
        v_cache = (100.0 * torch.randn(*shape, generator=gen)).to(v.dtype)
    else:
        k_cache = torch.full(shape, fill, dtype=k.dtype)
        v_cache = torch.full(shape, fill, dtype=v.dtype)
    page_table = torch.zeros(len(seqlens), max(pages), dtype=torch.int32)
    k_cpu, v_cpu = k.cpu(), v.cpu()
    start = 0
    for b, n in enumerate(seqlens):
        for p in range(pages[b]):
            page = perm.pop()
            page_table[b, p] = page
            lo = start + p * MUSE_PAGE
            hi = min(start + n, lo + MUSE_PAGE)
            k_cache[page, : hi - lo] = k_cpu[lo:hi]
            v_cache[page, : hi - lo] = v_cpu[lo:hi]
        start += n
    return k_cache.to("xpu"), v_cache.to("xpu"), page_table.to("xpu")


def _muse_extend(q, k_cache, v_cache, page_table, seqlens, window, out=None):
    """Exact flash_attn_with_kvcache call of XPUAttentionBackend.forward_extend."""
    seq_lens = torch.tensor(seqlens, dtype=torch.int64, device="xpu")
    cache_seqlens = seq_lens.to(torch.int32)
    cu_seqlens_k = F.pad(torch.cumsum(seq_lens, dim=0, dtype=torch.int32), (1, 0))
    return flash_attn_with_kvcache(
        q=q.view(-1, MUSE_NQ, MUSE_D),
        k_cache=k_cache,
        v_cache=v_cache,
        page_table=page_table,
        cache_seqlens=cache_seqlens,
        cu_seqlens_q=cu_seqlens_k,
        cu_seqlens_k_new=None,
        max_seqlen_q=max(seqlens),
        softmax_scale=MUSE_SCALE,
        causal=True,
        window_size=window,
        softcap=0.0,
        k_descale=None,
        v_descale=None,
        return_softmax_lse=False,
        num_splits=0,
        out=out,
    )


def _muse_ref(q, k, v, seqlens, window, chunk=512):
    """Per-request fp32 causal (optionally sliding-window) GQA attention."""
    group = MUSE_NQ // MUSE_NKV
    out = torch.empty(q.shape, dtype=torch.float32, device=q.device)
    left = window[0]
    start = 0
    for n in seqlens:
        qr = q[start : start + n].float().view(n, MUSE_NKV, group, MUSE_D)
        kr = k[start : start + n].float()
        vr = v[start : start + n].float()
        j = torch.arange(n, device=q.device)[None, :]
        for r0 in range(0, n, chunk):
            r1 = min(n, r0 + chunk)
            i = torch.arange(r0, r1, device=q.device)[:, None]
            visible = j <= i
            if left >= 0:
                visible &= j >= i - left
            s = torch.einsum("qhgd,khd->hgqk", qr[r0:r1], kr) * MUSE_SCALE
            p = torch.softmax(s.masked_fill(~visible, float("-inf")), dim=-1)
            o = torch.einsum("hgqk,khd->qhgd", p, vr)
            out[start + r0 : start + r1] = o.reshape(r1 - r0, MUSE_NQ, MUSE_D)
        start += n
    return out


def _muse_check(seqlens, window, dist, seed=0, fill=None, extend=_muse_extend):
    """Run ``extend`` (default: the production XPU call) and check it against
    the fp32 oracle."""
    q, k, v, v_scale = _muse_qkv(seqlens, dist, seed)
    k_cache, v_cache, page_table = _muse_paged_kv(k, v, seqlens, fill=fill)
    out = extend(q, k_cache, v_cache, page_table, seqlens, window)
    torch.xpu.synchronize()
    ref = _muse_ref(q, k, v, seqlens, window)
    assert out.shape == (sum(seqlens), MUSE_NQ, MUSE_D)
    assert out.dtype == torch.bfloat16
    assert torch.isfinite(out).all()
    err = (out.float() - ref).abs()
    bound = MUSE_TOL * v_scale + MUSE_TOL * ref.abs()
    if dist == "near_const_k_spike_v":
        # bf16 rounding of P on the two +-64 spikes scales with 1/(visible
        # keys); a misplaced window edge still shifts a row by ~64/2048.
        pos = torch.cat([torch.arange(n, device=ref.device) for n in seqlens])
        visible = pos + 1
        if window[0] >= 0:
            visible = visible.clamp(max=window[0] + 1)
        bound = bound + (MUSE_TOL * 64.0 / visible)[:, None, None]
    bad = err > bound
    if bad.any():
        raise AssertionError(
            f"muse extend lens={seqlens} window={window} dist={dist}: "
            f"{int(bad.sum())}/{bad.numel()} mismatches, max_abs_err="
            f"{err.max().item():.4g}, max_err/bound={(err / bound).max().item():.3g}, "
            f"first bad (token, head, dim)={bad.nonzero()[0].tolist()}"
        )
    return q, k_cache, v_cache, page_table, out


@requires_xe3
@pytest.mark.parametrize("window", MUSE_WINDOWS)
@pytest.mark.parametrize(
    "seqlen,dist",
    [(n, "normal") for n in (1, 63, 65, 2047, 2048, 2049, 4095)]
    + [(n, d) for n in (65, 2049) for d in MUSE_DISTS[1:]],
)
def test_muse_extend_single_request(seqlen, dist, window):
    _muse_check([seqlen], window, dist)


@requires_xe3
@pytest.mark.parametrize("dist", MUSE_DISTS)
@pytest.mark.parametrize("window", MUSE_WINDOWS)
def test_muse_extend_mixed_b8(window, dist):
    _muse_check(MUSE_MIXED_SHORT, window, dist)


def _muse_extend_strided_q(q, k_cache, v_cache, page_table, seqlens, window):
    # Q occupies only the first slice of each fused QKV row, as in Muse text.
    qkv = torch.empty(
        (q.shape[0], MUSE_NQ + 2 * MUSE_NKV, MUSE_D),
        device=q.device,
        dtype=q.dtype,
    )
    q_view = qkv[:, :MUSE_NQ]
    q_view.copy_(q)
    assert q_view.stride(0) > MUSE_NQ * MUSE_D
    return _muse_extend(q_view, k_cache, v_cache, page_table, seqlens, window)


@requires_xe3
@pytest.mark.parametrize("window", MUSE_WINDOWS)
def test_muse_extend_strided_q_mixed_b8(window):
    _muse_check(MUSE_MIXED_SHORT, window, "normal", extend=_muse_extend_strided_q)


@pytest.mark.long_test
@requires_xe3
@pytest.mark.parametrize("dist", MUSE_DISTS)
@pytest.mark.parametrize("window", MUSE_WINDOWS)
def test_muse_extend_single_4096(window, dist):
    _muse_check([4096], window, dist)


@pytest.mark.long_test
@requires_xe3
@pytest.mark.parametrize("dist", ["normal", "outlier", "near_const_k_spike_v"])
@pytest.mark.parametrize("window", MUSE_WINDOWS)
def test_muse_extend_mixed_long_b8(window, dist):
    _muse_check(MUSE_MIXED_LONG, window, dist)


@pytest.mark.long_test
@requires_xe3
@pytest.mark.parametrize("dist", ["normal", "large"])
@pytest.mark.parametrize("window", MUSE_WINDOWS)
def test_muse_extend_wave_8x4096(window, dist):
    """Unchunked B=8 x ISL 4096 extend wave (32768 tokens), plus determinism."""
    seqlens = [4096] * 8
    q, k_cache, v_cache, page_table, out = _muse_check(seqlens, window, dist)
    again = _muse_extend(q, k_cache, v_cache, page_table, seqlens, window)
    torch.xpu.synchronize()
    assert torch.equal(out, again), "8x4096 extend is not run-to-run deterministic"


@pytest.mark.long_test
@requires_xe3
@pytest.mark.parametrize("window", MUSE_WINDOWS)
def test_muse_extend_strided_q_wave_8x4096(window):
    seqlens = [4096] * 8
    _muse_check(seqlens, window, "normal", extend=_muse_extend_strided_q)


@requires_xe3
@pytest.mark.parametrize("window", MUSE_WINDOWS)
def test_muse_extend_deterministic_and_out_buffer(window):
    """Repeat runs are bitwise equal; the piecewise-graph ``out=`` path writes
    the same bits into the caller's buffer and returns an alias of it."""
    seqlens = MUSE_MIXED_SHORT
    q, k_cache, v_cache, page_table, out = _muse_check(seqlens, window, "normal")
    for _ in range(3):
        again = _muse_extend(q, k_cache, v_cache, page_table, seqlens, window)
        assert torch.equal(out, again)
    buf = torch.full_like(out, float("nan"))
    res = _muse_extend(q, k_cache, v_cache, page_table, seqlens, window, out=buf)
    torch.xpu.synchronize()
    assert res.data_ptr() == buf.data_ptr()
    assert torch.equal(buf, out)


@requires_xe3
@pytest.mark.parametrize("fill", [0.0, float("nan"), float("inf")])
@pytest.mark.parametrize("window", MUSE_WINDOWS)
def test_muse_extend_ignores_stale_slots(window, fill):
    """Output must not depend on unused pages, page 0, or last-page tail slots.

    Stale data, finite or not, is ignored bitwise. The kernel zeroes V rows
    past cache_seqlens in each request's partial last tile, so P=0 never
    multiplies a NaN/Inf tail slot.
    """
    seqlens = MUSE_MIXED_SHORT
    _, _, _, page_table, out = _muse_check(seqlens, window, "normal")
    _, _, _, pt2, res = _muse_check(seqlens, window, "normal", fill=fill)
    assert torch.equal(pt2, page_table)
    assert torch.equal(res, out), f"output depends on stale slots (fill={fill})"


@requires_xe3
@pytest.mark.parametrize("fill", [float("nan"), float("inf")])
@pytest.mark.parametrize("page_size", [64, 128])
@pytest.mark.parametrize("window", MUSE_WINDOWS)
def test_muse_decode_b8_ignores_nonfinite_stale_tail(window, page_size, fill):
    """B=8 decode shares the mainloop: non-finite V/K slots past cache_seqlens
    in each request's last page must not reach the output."""
    seqlens = MUSE_MIXED_SHORT
    gen = torch.Generator().manual_seed(8)
    pages = [(n + page_size - 1) // page_size for n in seqlens]
    shape = (1 + sum(pages), page_size, MUSE_NKV, MUSE_D)
    clean_k = torch.randn(*shape, generator=gen).to(torch.bfloat16)
    clean_v = torch.randn(*shape, generator=gen).to(torch.bfloat16)
    k_cache, v_cache = clean_k.clone(), clean_v.clone()
    page_table = torch.zeros(len(seqlens), max(pages), dtype=torch.int32)
    page = 1
    for b, n in enumerate(seqlens):
        for p in range(pages[b]):
            page_table[b, p] = page
            used = min(page_size, n - p * page_size)
            k_cache[page, used:] = fill
            v_cache[page, used:] = fill
            page += 1
    q = torch.randn(len(seqlens), 1, MUSE_NQ, MUSE_D, generator=gen).to(torch.bfloat16)

    def run(kc, vc):
        return flash_attn_with_kvcache(
            q=q.xpu(),
            k_cache=kc.xpu(),
            v_cache=vc.xpu(),
            page_table=page_table.xpu(),
            cache_seqlens=torch.tensor(seqlens, dtype=torch.int32, device="xpu"),
            causal=True,
            window_size=window,
            softmax_scale=MUSE_SCALE,
        )

    out = run(k_cache, v_cache)
    assert torch.isfinite(out).all(), f"stale {fill} tail leaked into decode"
    assert torch.equal(out, run(clean_k, clean_v))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
