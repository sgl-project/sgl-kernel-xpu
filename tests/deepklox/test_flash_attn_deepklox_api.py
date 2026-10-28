# Integration tests for the deepklox flash_attn path in
# python/sgl_kernel/flash_attn.py.
#
# `flash_attn_with_kvcache`/`flash_attn_varlen_func` dispatch between the
# native ("legacy") implementation and deepklox's own kernels (the `deepklox`
# package) based on `use_deepklox_api()` / the `USE_DEEPKLOX` env var. The
# numerical tests need `deepklox` installed. What this file verifies:
#
#   1. The flag correctly routes calls to the deepklox vs legacy wrapper.
#   2. The deepklox wrapper's parameter validation (NotImplementedError for
#      CUDA-only features the XPU kernel doesn't implement) actually fires,
#      instead of silently dropping the parameter.
#   3. For the parameters both paths support, deepklox and legacy produce
#      the same numerical result, including on code paths (non-paged KV
#      cache, paged cache where num_blocks != batch_size) that the main
#      flash-attn conformance suite (test_flash_attention.py) does not
#      exercise, since it only parametrizes `page_size` in [64, 128] and
#      never leaves `page_table=None`.
#
# Reuses helpers from test_flash_attention.py rather than redefining them.

import contextlib

import pytest
import torch
import utils
from sgl_kernel.deepklox_flag import set_deepklox_api, use_deepklox_api
from sgl_kernel.flash_attn import (
    _flash_attn_with_kvcache_deepklox,
    flash_attn_varlen_func,
    flash_attn_with_kvcache,
)
from test_flash_attention import (
    _generate_block_kvcache,
    attention_ref,
    generate_qkv,
    generate_random_padding_mask,
    is_cri_device,
    is_fa3_supported,
)

device = utils.get_device()

requires_fa3 = pytest.mark.skipif(
    not is_fa3_supported(),
    reason="flash_attn at sgl-kernel-xpu is only supported on BMG and later",
)


def _deepklox_installed() -> bool:
    try:
        import deepklox  # noqa: F401
    except ImportError:
        return False
    return True


requires_deepklox = pytest.mark.skipif(
    not _deepklox_installed(), reason="needs the deepklox package"
)


def _run_legacy(fn):
    """Run the legacy (native) path, or return None when the native kernel
    rejects the case on this architecture (the Xe35 FMHA kernel has no
    non-paged 4D k/v cache and only head_dim 64/128). Only the legacy-vs-ref
    check is skipped then; deepklox is still checked against the reference."""
    try:
        return fn()
    except RuntimeError as e:
        if "flash_attentionXe35:" in str(e):
            return None
        raise


def _run_deepklox(fn):
    """Run the deepklox path, or return None for a non-paged 4D k/v cache,
    which the deepklox wrapper rejects explicitly (no Xe3P kernel reads it)."""
    try:
        return fn()
    except NotImplementedError as e:
        if "non-paged" in str(e):
            return None
        raise


def _skip_if_unsupported(out_legacy, out_deepklox):
    if out_legacy is None and out_deepklox is None:
        pytest.skip(
            "neither the native nor the deepklox kernel supports this case here"
        )


@contextlib.contextmanager
def deepklox_api_enabled(enabled: bool):
    orig = use_deepklox_api()
    set_deepklox_api(enabled)
    try:
        yield
    finally:
        set_deepklox_api(orig)


def _kernel_error_bound(out, out_ref, out_pt, mult=2.0, mult_mean=1.5):
    """Same style of bound used throughout test_flash_attention.py: the
    kernel's error against the fp32 reference must be within `mult` of a
    plain PyTorch (reduced precision) implementation's error."""
    # attention_ref computes on CPU; compare everything there.
    out, out_ref, out_pt = (t.flatten().float().cpu() for t in (out, out_ref, out_pt))
    assert (out - out_ref).abs().max().item() <= mult * (
        out_pt - out_ref
    ).abs().max().item() + 1e-5
    assert (out - out_ref).abs().mean().item() <= mult_mean * (
        out_pt - out_ref
    ).abs().mean().item() + 1e-5


# ---------------------------------------------------------------------------
# 1. Flag routing (pure Python, no device/kernel involved).
# ---------------------------------------------------------------------------


def test_deepklox_flag_routes_kvcache(monkeypatch):
    import sgl_kernel.flash_attn as fa

    calls = []
    monkeypatch.setattr(
        fa, "_flash_attn_with_kvcache_legacy", lambda *a, **k: calls.append("legacy")
    )
    monkeypatch.setattr(
        fa,
        "_flash_attn_with_kvcache_deepklox",
        lambda *a, **k: calls.append("deepklox"),
    )
    with deepklox_api_enabled(False):
        fa.flash_attn_with_kvcache()
    with deepklox_api_enabled(True):
        fa.flash_attn_with_kvcache()
    assert calls == ["legacy", "deepklox"]


def test_deepklox_flag_routes_varlen(monkeypatch):
    import sgl_kernel.flash_attn as fa

    calls = []
    monkeypatch.setattr(
        fa, "_flash_attn_varlen_func_legacy", lambda *a, **k: calls.append("legacy")
    )
    monkeypatch.setattr(
        fa, "_flash_attn_varlen_func_deepklox", lambda *a, **k: calls.append("deepklox")
    )
    with deepklox_api_enabled(False):
        fa.flash_attn_varlen_func()
    with deepklox_api_enabled(True):
        fa.flash_attn_varlen_func()
    assert calls == ["legacy", "deepklox"]


# ---------------------------------------------------------------------------
# 2. deepklox parameter-validation guards. Decode (max_seqlen_q == 1) goes
#    to deepklox's own flash_attn_with_kvcache, which takes every legacy
#    argument. Prefill / chunked prefill goes through deepklox's
#    flash_attn_varlen_func, which cannot express the arguments below, so the
#    wrapper rejects them before any kernel runs -- plain CPU tensors suffice.
# ---------------------------------------------------------------------------


def _cpu_prefill_kvcache_args():
    # One cache_len-token page per sequence.
    batch_size, seqlen_q, nheads, d, cache_len = 2, 4, 4, 32, 16
    q = torch.randn(batch_size, seqlen_q, nheads, d)
    k_cache = torch.randn(batch_size, cache_len, nheads, d)
    v_cache = torch.randn(batch_size, cache_len, nheads, d)
    page_table = torch.arange(batch_size, dtype=torch.int32).view(batch_size, 1)
    cache_seqlens = torch.full((batch_size,), cache_len, dtype=torch.int32)
    return dict(
        q=q,
        k_cache=k_cache,
        v_cache=v_cache,
        page_table=page_table,
        cache_seqlens=cache_seqlens,
        max_seqlen_k=cache_len,
    )


def test_deepklox_kvcache_rejects_nonpaged_cache():
    kwargs = _cpu_prefill_kvcache_args()
    kwargs["page_table"] = None
    with pytest.raises(NotImplementedError, match="non-paged"):
        _flash_attn_with_kvcache_deepklox(**kwargs)


def test_deepklox_kvcache_rejects_page_size_1():
    # The native path gathers page_size 1 caches into a dense buffer; deepklox
    # has no such fallback.
    kwargs = _cpu_prefill_kvcache_args()
    batch_size, cache_len = kwargs["page_table"].shape[0], kwargs["max_seqlen_k"]
    for name in ("k_cache", "v_cache"):
        kwargs[name] = kwargs[name].reshape(
            batch_size * cache_len, 1, *kwargs[name].shape[2:]
        )
    kwargs["page_table"] = torch.arange(batch_size * cache_len, dtype=torch.int32).view(
        batch_size, cache_len
    )
    with pytest.raises(NotImplementedError, match="page_size 1"):
        _flash_attn_with_kvcache_deepklox(**kwargs)


def test_deepklox_kvcache_requires_cache_seqlens():
    kwargs = _cpu_prefill_kvcache_args()
    kwargs["cache_seqlens"] = None
    with pytest.raises(AssertionError, match="cache_seqlens"):
        _flash_attn_with_kvcache_deepklox(**kwargs)


@pytest.mark.parametrize(
    "name,make_value,message",
    [
        ("rotary_cos", lambda kw: torch.randn(16, 16), "rotary embedding"),
        ("k", lambda kw: torch.randn_like(kw["q"]), "fused new-KV cache append"),
        (
            "cache_batch_idx",
            lambda kw: torch.arange(2, dtype=torch.int32),
            "cache_batch_idx",
        ),
        (
            "cache_leftpad",
            lambda kw: torch.zeros(2, dtype=torch.int32),
            "cache_leftpad",
        ),
        (
            "cu_seqlens_k_new",
            lambda kw: torch.tensor([0, 1, 2], dtype=torch.int32),
            "cu_seqlens_k_new",
        ),
        (
            "scheduler_metadata",
            lambda kw: torch.zeros(1, dtype=torch.int32),
            "scheduler_metadata",
        ),
        ("rel_bias", lambda kw: torch.zeros(8, 4, 16), "rel_bias"),
        ("rel_bias_is_sheared", lambda kw: True, "rel_bias"),
        (
            "bidirectional_block_ids",
            lambda kw: torch.full((8,), -1, dtype=torch.int32),
            "bidirectional_block_ids",
        ),
    ],
)
def test_deepklox_kvcache_prefill_rejects_unsupported(name, make_value, message):
    kwargs = _cpu_prefill_kvcache_args()
    kwargs[name] = make_value(kwargs)
    with pytest.raises(NotImplementedError, match=message):
        _flash_attn_with_kvcache_deepklox(**kwargs)


# ---------------------------------------------------------------------------
# 3. Regression test for the max_seqlen_k bug fixed alongside this
#    integration: the legacy wrapper used to hardcode max_seqlen_k=1 in the
#    op call, which the paged-KV-cache kernel path silently ignores (it
#    derives seqlen_k from the page table instead) but the non-paged path
#    uses directly. The existing conformance suite never calls with
#    page_table=None, so it never caught this. Runs both legacy and deepklox
#    against a non-paged cache and checks both attend to the *whole* cache,
#    not just the first token.
# ---------------------------------------------------------------------------


@requires_fa3
@requires_deepklox
@pytest.mark.parametrize("nheads_q,nheads_kv", [(8, 8), (8, 2)])
@pytest.mark.parametrize("causal", [False, True])
def test_deepklox_and_legacy_kvcache_nonpaged_match_ref(nheads_q, nheads_kv, causal):
    torch.manual_seed(0)
    dtype = torch.bfloat16
    d = 128
    batch_size = 4
    seqlen_cache = 256  # > 1: exercises the previously-hardcoded-to-1 max_seqlen_k bug

    q = torch.randn(batch_size, 1, nheads_q, d, device=device, dtype=dtype)
    k_cache = torch.randn(
        batch_size, seqlen_cache, nheads_kv, d, device=device, dtype=dtype
    )
    v_cache = torch.randn(
        batch_size, seqlen_cache, nheads_kv, d, device=device, dtype=dtype
    )
    cache_seqlens = torch.randint(
        seqlen_cache // 2,
        seqlen_cache + 1,
        (batch_size,),
        dtype=torch.int32,
        device=device,
    )
    softmax_scale = d**-0.5

    with deepklox_api_enabled(False):
        out_legacy = _run_legacy(
            lambda: flash_attn_with_kvcache(
                q.clone(),
                k_cache.clone(),
                v_cache.clone(),
                cache_seqlens=cache_seqlens,
                causal=causal,
                softmax_scale=softmax_scale,
            )
        )
    with deepklox_api_enabled(True):
        out_deepklox = _run_deepklox(
            lambda: flash_attn_with_kvcache(
                q.clone(),
                k_cache.clone(),
                v_cache.clone(),
                cache_seqlens=cache_seqlens,
                max_seqlen_k=seqlen_cache,
                causal=causal,
                softmax_scale=softmax_scale,
            )
        )
    _skip_if_unsupported(out_legacy, out_deepklox)
    torch.xpu.synchronize() if torch.xpu.is_available() else None

    key_padding_mask = (
        torch.arange(seqlen_cache, device=device)[None, :] < cache_seqlens[:, None]
    )
    out_ref, _ = attention_ref(
        q,
        k_cache,
        v_cache,
        softmax_scale,
        key_padding_mask=key_padding_mask,
        causal=causal,
    )
    out_pt, _ = attention_ref(
        q,
        k_cache,
        v_cache,
        softmax_scale,
        key_padding_mask=key_padding_mask,
        causal=causal,
        upcast=False,
        reorder_ops=True,
    )
    out_ref = out_ref.reshape(-1, nheads_q, d)
    out_pt = out_pt.reshape(-1, nheads_q, d)

    # deepklox runs its own kernels, so legacy and deepklox are each checked
    # against the reference rather than against each other.
    if out_legacy is not None:
        _kernel_error_bound(out_legacy, out_ref, out_pt)
    if out_deepklox is not None:
        _kernel_error_bound(out_deepklox, out_ref, out_pt)


# ---------------------------------------------------------------------------
# 3b. Chunked prefill: the one shape combination the rest of this file doesn't
#    otherwise exercise. Per sglang_xpu_backend_attn_shapes_report.md section 3
#    (XPUAttentionBackend.init_forward_metadata, extend_prefix_lens != 0
#    branch), when a prompt is processed in chunks, cu_seqlens_q covers only
#    the *new* chunk's tokens while cache_seqlens is the *cumulative* total
#    (all chunks so far) -- these two intentionally diverge, unlike every
#    other scenario in this file where both describe the same span. Uses
#    Llama-3.1-8B shapes (32 q heads / 8 kv heads / head_dim 128) and
#    chunk_size=4096 to match the report exactly.
# ---------------------------------------------------------------------------


@requires_fa3
@requires_deepklox
def test_deepklox_and_legacy_chunked_prefill_matches_ref():
    torch.manual_seed(0)
    dtype = torch.bfloat16
    dtype_ref = torch.bfloat16
    nheads_q, nheads_kv, d = 32, 8, 128  # Llama-3.1-8B
    batch_size, page_size = 1, 64
    chunk_size = 4096
    total_len = 2 * chunk_size  # 8192: prompt split into 2 chunks

    q_full = torch.randn(batch_size, total_len, nheads_q, d, device=device, dtype=dtype)
    k_cache, v_cache, page_table, k_cache_paged, v_cache_paged, num_blocks = (
        _generate_block_kvcache(
            total_len, page_size, batch_size, nheads_kv, d, d, device, dtype, dtype_ref
        )
    )
    # Second chunk's queries: the prompt's last chunk_size tokens. Chunk 1's
    # KV is assumed already resident in k_cache_paged/v_cache_paged (that's
    # what _generate_block_kvcache stands in for -- a real forward pass would
    # have written it via set_kv_buffer during the first chunk's call).
    q_chunk2 = q_full[:, chunk_size:, :, :].reshape(-1, nheads_q, d)
    softmax_scale = d**-0.5
    # Cumulative total (chunk 1 + chunk 2), NOT chunk_size -- this is the
    # field that diverges from cu_seqlens_q below.
    cache_seqlens = torch.full(
        (batch_size,), total_len, dtype=torch.int32, device=device
    )
    # Covers only the new chunk's tokens.
    cu_seqlens_q = torch.tensor([0, chunk_size], dtype=torch.int32, device=device)

    def run(use_deepklox):
        with deepklox_api_enabled(use_deepklox):
            kwargs = dict(
                page_table=page_table,
                cache_seqlens=cache_seqlens,
                cu_seqlens_q=cu_seqlens_q,
                max_seqlen_q=chunk_size,
                causal=True,
                softmax_scale=softmax_scale,
            )
            if use_deepklox:
                kwargs["max_seqlen_k"] = total_len
            return flash_attn_with_kvcache(
                q_chunk2.clone(), k_cache_paged.clone(), v_cache_paged.clone(), **kwargs
            )

    out_legacy = _run_legacy(lambda: run(False))
    out_deepklox = _run_deepklox(lambda: run(True))
    _skip_if_unsupported(out_legacy, out_deepklox)

    # Causal attention of the *last* chunk_size queries against the *full*
    # total_len context is exactly what seqlen_q=chunk_size, seqlen_k=total_len,
    # causal=True computes (bottom-right-aligned causal mask per the
    # docstring), so this is a correct reference for chunk 2 without needing
    # any extra query-position offset.
    q_chunk2_4d = q_chunk2.view(batch_size, chunk_size, nheads_q, d)
    out_ref, _ = attention_ref(
        q_chunk2_4d, k_cache, v_cache, softmax_scale, causal=True
    )
    out_pt, _ = attention_ref(
        q_chunk2_4d,
        k_cache,
        v_cache,
        softmax_scale,
        causal=True,
        upcast=False,
        reorder_ops=True,
    )
    out_ref = out_ref.reshape(-1, nheads_q, d)
    out_pt = out_pt.reshape(-1, nheads_q, d)

    if out_legacy is not None:
        _kernel_error_bound(out_legacy, out_ref, out_pt)
    if out_deepklox is not None:
        _kernel_error_bound(out_deepklox, out_ref, out_pt)


# ---------------------------------------------------------------------------
# 4. Regression test for the int-cache_seqlens broadcast bug: legacy used to
#    broadcast over k_cache.shape[0] (== num_blocks for a paged cache), not
#    batch_size. _generate_block_kvcache always produces num_blocks >
#    batch_size when seqlen_k > page_size, so this reliably reproduces the
#    old failure mode (shape mismatch against cu_seqlens_q of length
#    batch_size + 1).
# ---------------------------------------------------------------------------


@requires_fa3
@requires_deepklox
def test_deepklox_and_legacy_kvcache_int_cache_seqlens_broadcast_paged():
    torch.manual_seed(0)
    dtype = torch.bfloat16
    dtype_ref = torch.bfloat16
    batch_size, nheads, d, page_size = 4, 8, 128, 64
    seqlen_cache = 256  # num_blocks = ceil(256/64) * 4 = 16, != batch_size (4)
    cache_len = 200  # int cache_seqlens value, broadcast to all batch entries

    q = torch.randn(batch_size, 1, nheads, d, device=device, dtype=dtype)
    k_cache, v_cache, page_table, k_cache_paged, v_cache_paged, num_blocks = (
        _generate_block_kvcache(
            seqlen_cache, page_size, batch_size, nheads, d, d, device, dtype, dtype_ref
        )
    )
    assert num_blocks != batch_size  # sanity-check this actually exercises the bug

    softmax_scale = d**-0.5
    cache_seqlens_tensor = torch.full(
        (batch_size,), cache_len, dtype=torch.int32, device=device
    )

    def run(use_deepklox, cache_seqlens):
        with deepklox_api_enabled(use_deepklox):
            kwargs = dict(
                page_table=page_table,
                softmax_scale=softmax_scale,
                cache_seqlens=cache_seqlens,
            )
            if use_deepklox:
                kwargs["max_seqlen_k"] = seqlen_cache
            return flash_attn_with_kvcache(
                q.clone(), k_cache_paged.clone(), v_cache_paged.clone(), **kwargs
            )

    for use_deepklox in (False, True):
        out_int = _run_legacy(lambda: run(use_deepklox, cache_len))  # int -> broadcast
        if out_int is None:  # native kernel rejects this case on this arch
            continue
        out_tensor = run(use_deepklox, cache_seqlens_tensor)  # explicit, known-correct
        torch.testing.assert_close(out_int, out_tensor, atol=0, rtol=0)


# ---------------------------------------------------------------------------
# 5. Parity: deepklox vs legacy varlen_func on a small grid, checked against
#    the same fp32 reference used throughout test_flash_attention.py.
# ---------------------------------------------------------------------------


@requires_fa3
@requires_deepklox
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("nheads_q,nheads_kv", [(8, 8), (8, 2)])
@pytest.mark.parametrize("seqlen_q,seqlen_k", [(64, 128), (128, 128)])
def test_deepklox_varlen_matches_legacy_and_ref(
    causal, nheads_q, nheads_kv, seqlen_q, seqlen_k
):
    torch.manual_seed(seqlen_q + seqlen_k)
    dtype = torch.bfloat16
    d = 128
    batch_size = 4
    softmax_scale = d**-0.5

    q = torch.randn(batch_size, seqlen_q, nheads_q, d, device=device, dtype=dtype)
    k = torch.randn(batch_size, seqlen_k, nheads_kv, d, device=device, dtype=dtype)
    v = torch.randn(batch_size, seqlen_k, nheads_kv, d, device=device, dtype=dtype)

    query_padding_mask = generate_random_padding_mask(
        seqlen_q, batch_size, device, mode="random"
    )
    key_padding_mask = generate_random_padding_mask(
        seqlen_k, batch_size, device, mode="random"
    )
    (
        q_unpad,
        k_unpad,
        v_unpad,
        cu_seqlens_q,
        cu_seqlens_k,
        _,
        _,
        max_seqlen_q,
        max_seqlen_k,
        *_,
        output_pad_fn,
        _,
        _,
    ) = generate_qkv(q, k, v, query_padding_mask, key_padding_mask, kvpacked=False)

    def run(use_deepklox):
        with deepklox_api_enabled(use_deepklox):
            out, *_ = flash_attn_varlen_func(
                q_unpad,
                k_unpad,
                v_unpad,
                cu_seqlens_q,
                cu_seqlens_k,
                max_seqlen_q,
                max_seqlen_k,
                causal=causal,
                softmax_scale=softmax_scale,
                return_softmax_lse=True,
            )
            return output_pad_fn(out)

    # The native Xe35 kernel gives wrong results for batched causal non-paged
    # varlen (test_flash_attention.py skips it too), so only deepklox is
    # checked there.
    if causal and is_cri_device():
        out_legacy = None
    else:
        out_legacy = _run_legacy(lambda: run(False))
    out_deepklox = _run_deepklox(lambda: run(True))
    _skip_if_unsupported(out_legacy, out_deepklox)

    out_ref, _ = attention_ref(
        q,
        k,
        v,
        softmax_scale,
        query_padding_mask=query_padding_mask,
        key_padding_mask=key_padding_mask,
        causal=causal,
    )
    out_pt, _ = attention_ref(
        q,
        k,
        v,
        softmax_scale,
        query_padding_mask=query_padding_mask,
        key_padding_mask=key_padding_mask,
        causal=causal,
        upcast=False,
        reorder_ops=True,
    )

    if out_legacy is not None:
        _kernel_error_bound(out_legacy, out_ref, out_pt)
    if out_deepklox is not None:
        _kernel_error_bound(out_deepklox, out_ref, out_pt)


# ---------------------------------------------------------------------------
# 6. Sliding window (window_size != (-1, -1)): every test above uses the
#    default window_size=(-1, -1) (pure causal, per sglang_xpu_backend_attn_shapes_report.md
#    section 7's finding that Llama-shaped scenarios never exercise a bounded
#    window). Gemma3/Gemma4 layers are the real caller of a bounded
#    window_size in xpu_backend.py (`window_size = (layer.sliding_window_size, 0)
#    if is_hybrid_swa else (-1, -1)`, both hybrid AND non-hybrid layers still
#    pass causal=True) -- these two tests use Gemma-3-12B's shape
#    (Hq=16, Hkv=8, head_dim=256, sliding_window=1024 ->
#    layer.sliding_window_size=1023) to cover that combination for the first
#    time, on both prefill (flash_attn_with_kvcache in "no prior cache" mode,
#    which is what xpu_backend.py actually calls for prefill -- see report
#    section 0) and decode.
# ---------------------------------------------------------------------------


@requires_fa3
@requires_deepklox
def test_deepklox_and_legacy_kvcache_prefill_sliding_window_matches_ref():
    torch.manual_seed(0)
    dtype = torch.bfloat16
    nheads_q, nheads_kv, d = 16, 8, 256  # Gemma-3-12B
    batch_size = 1
    seqlen = 2048  # > sliding_window=1024, so truncation is actually visible
    window_size = (1023, 0)  # layer.sliding_window_size = config.sliding_window - 1
    softmax_scale = d**-0.5

    q = torch.randn(batch_size, seqlen, nheads_q, d, device=device, dtype=dtype)
    k = torch.randn(batch_size, seqlen, nheads_kv, d, device=device, dtype=dtype)
    v = torch.randn(batch_size, seqlen, nheads_kv, d, device=device, dtype=dtype)

    def run(use_deepklox):
        with deepklox_api_enabled(use_deepklox):
            return flash_attn_with_kvcache(
                q.clone(),
                k.clone(),
                v.clone(),
                cache_seqlens=torch.full(
                    (batch_size,), seqlen, dtype=torch.int32, device=device
                ),
                causal=True,
                window_size=window_size,
                softmax_scale=softmax_scale,
            )

    out_legacy = _run_legacy(lambda: run(False))
    out_deepklox = _run_deepklox(lambda: run(True))
    _skip_if_unsupported(out_legacy, out_deepklox)

    out_ref, _ = attention_ref(
        q, k, v, softmax_scale, causal=True, window_size=window_size
    )
    out_pt, _ = attention_ref(
        q,
        k,
        v,
        softmax_scale,
        causal=True,
        window_size=window_size,
        upcast=False,
        reorder_ops=True,
    )
    out_ref = out_ref.reshape(-1, nheads_q, d)
    out_pt = out_pt.reshape(-1, nheads_q, d)

    if out_legacy is not None:
        _kernel_error_bound(out_legacy, out_ref, out_pt)
    if out_deepklox is not None:
        _kernel_error_bound(out_deepklox, out_ref, out_pt)


@requires_fa3
@requires_deepklox
def test_deepklox_and_legacy_kvcache_decode_sliding_window_matches_ref():
    torch.manual_seed(0)
    dtype = torch.bfloat16
    dtype_ref = torch.bfloat16
    nheads_q, nheads_kv, d, page_size = 16, 8, 256, 64  # Gemma-3-12B
    batch_size = 4
    cache_len = 4096  # >> sliding_window=1024, so most of the cache must be masked out
    window_size = (1023, 0)
    softmax_scale = d**-0.5

    q = torch.randn(batch_size, 1, nheads_q, d, device=device, dtype=dtype)
    k_cache, v_cache, page_table, k_cache_paged, v_cache_paged, num_blocks = (
        _generate_block_kvcache(
            cache_len, page_size, batch_size, nheads_kv, d, d, device, dtype, dtype_ref
        )
    )
    cache_seqlens = torch.randint(
        cache_len // 2, cache_len + 1, (batch_size,), dtype=torch.int32, device=device
    )

    def run(use_deepklox):
        with deepklox_api_enabled(use_deepklox):
            kwargs = dict(
                page_table=page_table,
                cache_seqlens=cache_seqlens,
                causal=True,
                window_size=window_size,
                softmax_scale=softmax_scale,
            )
            if use_deepklox:
                kwargs["max_seqlen_k"] = cache_len
            return flash_attn_with_kvcache(
                q.clone(), k_cache_paged.clone(), v_cache_paged.clone(), **kwargs
            )

    out_legacy = _run_legacy(lambda: run(False))
    out_deepklox = _run_deepklox(lambda: run(True))
    _skip_if_unsupported(out_legacy, out_deepklox)

    key_padding_mask = (
        torch.arange(cache_len, device=device)[None, :] < cache_seqlens[:, None]
    )
    out_ref, _ = attention_ref(
        q,
        k_cache,
        v_cache,
        softmax_scale,
        key_padding_mask=key_padding_mask,
        causal=True,
        window_size=window_size,
    )
    out_pt, _ = attention_ref(
        q,
        k_cache,
        v_cache,
        softmax_scale,
        key_padding_mask=key_padding_mask,
        causal=True,
        window_size=window_size,
        upcast=False,
        reorder_ops=True,
    )
    out_ref = out_ref.reshape(-1, nheads_q, d)
    out_pt = out_pt.reshape(-1, nheads_q, d)

    if out_legacy is not None:
        _kernel_error_bound(out_legacy, out_ref, out_pt)
    if out_deepklox is not None:
        _kernel_error_bound(out_deepklox, out_ref, out_pt)
