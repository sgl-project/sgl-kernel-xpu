from typing import Optional, Tuple, Union

import torch
from sgl_kernel.deepklox_flag import DEEPKLOX_API_ENV_VAR, use_deepklox_api

# Runtime flag (shared across all deepklox-ported kernel families, see
# sgl_kernel/deepklox_flag.py) that selects between sgl-kernel-xpu's own
# native MLA kernel (default) and applications.ai.gpu.deepklox's MLA kernel,
# called directly via `from deepklox import flash_mla_with_kvcache,
# flash_mla_sparse_fwd` -- a real integration of deepklox's own compiled
# kernel, not a Python-level re-implementation of its API on top of
# sgl-kernel-xpu's own kernel. `deepklox` must be installed for the
# deepklox path to work; existing callers are unaffected until they opt in,
# since the flag defaults to off and `deepklox` is only imported when the
# deepklox path actually runs.


def lightning_attention_decode(q, k, v, past_kv, slope, output, new_kv):
    torch.ops.sgl_kernel.lightning_attention_decode.default(
        q, k, v, past_kv, slope, output, new_kv
    )


def merge_state(
    v_a: torch.Tensor,
    s_a: torch.Tensor,
    v_b: torch.Tensor,
    s_b: torch.Tensor,
    v_merged: Optional[torch.Tensor] = None,
    s_merged: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    s_a = s_a.to(torch.float32)
    s_b = s_b.to(torch.float32)
    # Avoid creating new tensors if they are already provided
    if v_merged is None:
        v_merged = torch.empty_like(v_a)
    if s_merged is None:
        s_merged = torch.empty_like(s_a)
    torch.ops.sgl_kernel.merge_state.default(v_a, s_a, v_b, s_b, v_merged, s_merged)
    return v_merged, s_merged


def merge_state_v2(
    v_a: torch.Tensor,
    s_a: torch.Tensor,
    v_b: torch.Tensor,
    s_b: torch.Tensor,
    v_merged: Optional[torch.Tensor] = None,
    s_merged: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    s_a = s_a.to(torch.float32)
    s_b = s_b.to(torch.float32)
    # TODO(DefTruth): Currently, the custom merge_attn_states kernel
    # does not support the FP8 data type and non - CUDA devices.
    # It may be necessary to fall back to using the Triton kernel.

    # Avoid creating new tensors if they are already provided
    if v_merged is None:
        v_merged = torch.empty_like(v_a)
    if s_merged is None:
        s_merged = torch.empty_like(s_a)
    torch.ops.sgl_kernel.merge_state_v2.default(v_a, s_a, v_b, s_b, v_merged, s_merged)
    return v_merged, s_merged


def flash_mla_decode(
    q_nope: torch.Tensor,
    q_pe: torch.Tensor,
    kv_c_and_k_pe_cache: torch.Tensor,
    seq_lens: torch.Tensor,
    page_table: torch.Tensor,
    workspace: torch.Tensor,
    sm_scale: float,
    num_kv_splits: int = 1,
    return_lse: bool = False,
) -> Union[Tuple[torch.Tensor, torch.Tensor], torch.Tensor]:
    """MLA decode.

    Args:
        return_lse: also return the softmax log-sum-exp. Default False.

    Returns:
        (out, lse) when return_lse, else out.
        out: (batch, [s_q,] num_heads, latent_dim)  same dtype as q_nope
        lse: (batch, [s_q,] num_heads)              fp32, log2-domain log-sum-exp
    """
    assert q_nope.ndim in (
        3,
        4,
    ), f"q_nope must be a 3D or 4D tensor, but got {q_nope.ndim}"
    assert (
        q_pe.ndim == q_nope.ndim
    ), f"q_pe must have the same rank as q_nope ({q_nope.ndim}), but got {q_pe.ndim}"
    assert (
        kv_c_and_k_pe_cache.ndim == 3
    ), f"kv_c_and_k_pe_cache must be a 3D tensor, but got {kv_c_and_k_pe_cache.ndim}"

    device_type = q_nope.device.type
    if q_nope.ndim == 4:
        B_q, S_q, H, D_q_nope = q_nope.shape
        assert S_q >= 1, f"s_q must be >= 1, but got {S_q}"
        assert device_type == "xpu", "4D (multi-token) q is only supported on xpu"
    else:
        B_q, H, D_q_nope = q_nope.shape
    assert (
        q_pe.shape[:-1] == q_nope.shape[:-1]
    ), f"q_pe leading dims {tuple(q_pe.shape[:-1])} must match q_nope {tuple(q_nope.shape[:-1])}"
    D_q_pe = q_pe.shape[-1]

    _, PAGE_SIZE, D_ckv = kv_c_and_k_pe_cache.shape

    D_latent = D_q_nope
    D_rope = D_q_pe
    assert (
        D_ckv == D_latent + D_rope
    ), f"kv dim {D_ckv} must equal D_latent({D_latent}) + D_rope({D_rope})"

    MAX_HEADS = 128
    assert H <= MAX_HEADS, f"H must be <= {MAX_HEADS}, but got {H}"
    if H < MAX_HEADS and device_type != "xpu":
        q_nope_padded = q_nope.new_empty((B_q, MAX_HEADS, D_q_nope))
        q_nope_padded[:, :H] = q_nope
        q_nope = q_nope_padded

        q_pe_padded = q_pe.new_empty((B_q, MAX_HEADS, D_q_pe))
        q_pe_padded[:, :H] = q_pe
        q_pe = q_pe_padded
    elif device_type == "xpu":
        q_nope = q_nope.contiguous()
        q_pe = q_pe.contiguous()

    assert len(page_table.shape) == 2
    B_block_table, block_num = page_table.shape
    assert B_block_table == B_q
    assert block_num > 0, f"block num must be greater than 0, got {block_num}"
    assert block_num % (128 / PAGE_SIZE) == 0

    assert q_nope.dtype in (
        torch.float16,
        torch.bfloat16,
    ), f"q_nope.dtype needs to be fp16 or bf16 but got {q_nope.dtype}."
    assert q_nope.dtype == q_pe.dtype == kv_c_and_k_pe_cache.dtype
    assert (
        seq_lens.dtype == torch.int32
    ), f"seq_lens.dtype needs to be int32 but got {seq_lens.dtype}."
    assert (
        page_table.dtype == torch.int32
    ), f"page_table.dtype needs to be int32 but got {page_table.dtype}."

    out = (
        q_nope.new_empty((*q_nope.shape[:-1], D_latent))
        if device_type == "xpu"
        else q_nope.new_empty((B_q, MAX_HEADS, D_latent))
    )
    lse = (
        torch.empty(q_nope.shape[:-1], dtype=torch.float32, device=q_nope.device)
        if return_lse
        else None
    )

    torch.ops.sgl_kernel.flash_mla_decode.default(
        out,
        lse,
        q_nope,
        q_pe,
        kv_c_and_k_pe_cache,
        seq_lens,
        page_table,
        workspace,
        sm_scale,
        num_kv_splits,
    )
    if device_type != "xpu":
        out = out[:, :H].contiguous()
        if return_lse:
            lse = lse[:, :H].contiguous()
    return (out, lse) if return_lse else out


def flash_mla_get_workspace_size(
    max_seq_len: int,
    num_batches: int,
    num_heads: int = 0,
    page_size: int = 0,
    num_kv_splits: int = -1,
    seq_len_q: int = 1,
) -> int:
    return flash_mla_decode_get_workspace_size(
        max_seq_len, num_batches, num_heads, page_size, num_kv_splits, seq_len_q
    )


def flash_mla_decode_get_workspace_size(
    max_seq_len: int,
    num_batches: int,
    num_heads: int = 0,
    page_size: int = 0,
    num_kv_splits: int = -1,
    seq_len_q: int = 1,
) -> int:
    assert max_seq_len > 0, f"max_seq_len must be greater than 0, got {max_seq_len}"
    assert num_batches > 0, f"num_batches must be greater than 0, got {num_batches}"
    assert seq_len_q > 0, f"seq_len_q must be greater than 0, got {seq_len_q}"
    return torch.ops.sgl_kernel.flash_mla_decode_get_workspace_size.default(
        max_seq_len, num_batches, num_heads, page_size, num_kv_splits, seq_len_q
    )


def flash_mla_prefill(
    q_nope: torch.Tensor,
    q_pe: torch.Tensor,
    kv_c_and_k_pe_cache: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    seq_lens_k: torch.Tensor,
    max_seqlen_q: int,
    page_table: torch.Tensor,
    workspace: torch.Tensor,
    sm_scale: float,
    causal: bool = True,
    num_kv_splits: int = -1,
    return_lse: bool = False,
) -> Union[Tuple[torch.Tensor, torch.Tensor], torch.Tensor]:
    """MLA prefill with varlen/ragged Q and causal masking.

    Supports full prefill (seqlen_q == seqlen_k) and incremental prefill
    (seqlen_q < seqlen_k). Prefix tokens are unmasked; only new prompt
    tokens get triangular causal mask.

    Args:
        q_nope: (total_q, num_heads, latent_dim)  fp16/bf16, ragged
        q_pe:   (total_q, num_heads, rope_dim)    fp16/bf16, ragged
        kv_c_and_k_pe_cache: (total_pages, page_size, latent_dim + rope_dim)
        cu_seqlens_q: (batch + 1,) int32  cumulative Q lengths
        seq_lens_k:   (batch,) int32  KV sequence length per request
        max_seqlen_q: int  max Q length across batch
        page_table:   (batch, max_pages_per_seq)  int32
        workspace:    uint8 workspace tensor
        sm_scale:     softmax scale factor
        causal:       apply causal masking (default True)
        num_kv_splits: KV split count. -1 = auto-select. Split-KV is not yet
                       implemented for MLA prefill; reserved for future use.
        return_lse:   also return the softmax log-sum-exp. Default False.

    Returns:
        (out, lse) when return_lse, else out.
        out: (total_q, num_heads, latent_dim)  ragged, same layout as q_nope
        lse: (total_q, num_heads)              fp32, log2-domain log-sum-exp
    """
    assert (
        q_nope.ndim == 3
    ), f"q_nope must be 3D (total_q, heads, dim), got {q_nope.ndim}"
    assert q_pe.ndim == 3, f"q_pe must be 3D (total_q, heads, dim), got {q_pe.ndim}"
    assert (
        kv_c_and_k_pe_cache.ndim == 3
    ), f"kv_c_and_k_pe_cache must be 3D (pages, page_size, dim), got {kv_c_and_k_pe_cache.ndim}"

    total_q, H, D_latent = q_nope.shape
    _, _, D_rope = q_pe.shape
    _, PAGE_SIZE, D_ckv = kv_c_and_k_pe_cache.shape

    assert (
        D_ckv == D_latent + D_rope
    ), f"kv dim {D_ckv} must equal D_latent({D_latent}) + D_rope({D_rope})"
    assert q_nope.dtype in (
        torch.float16,
        torch.bfloat16,
    ), f"q_nope.dtype must be fp16 or bf16, got {q_nope.dtype}"
    assert q_nope.dtype == q_pe.dtype == kv_c_and_k_pe_cache.dtype
    assert cu_seqlens_q.dtype == torch.int32
    assert seq_lens_k.dtype == torch.int32
    assert page_table.dtype == torch.int32

    batch_size = cu_seqlens_q.shape[0] - 1
    assert seq_lens_k.shape[0] == batch_size

    # The kernel epilogue writes Q_TILE_M rows per tile without bounds-checking.
    # Pad the output to the next multiple of Q_TILE_M (max 256 for the Large
    # bucket) so partial last tiles don't cause OOB writes and device-lost.
    _Q_TILE_MAX = 256
    total_q_padded = (total_q + _Q_TILE_MAX - 1) // _Q_TILE_MAX * _Q_TILE_MAX
    out = q_nope.new_empty((total_q_padded, H, D_latent))
    lse = (
        torch.empty((total_q, H), dtype=torch.float32, device=q_nope.device)
        if return_lse
        else None
    )

    torch.ops.sgl_kernel.flash_mla_prefill.default(
        out,
        lse,
        q_nope.contiguous(),
        q_pe.contiguous(),
        kv_c_and_k_pe_cache,
        cu_seqlens_q,
        seq_lens_k.contiguous(),
        max_seqlen_q,
        page_table,
        workspace,
        sm_scale,
        causal,
        num_kv_splits,
    )
    return (out[:total_q], lse) if return_lse else out[:total_q]


def flash_mla_prefill_get_workspace_size(
    max_seq_len: int,
    num_batches: int,
    num_heads: int = 0,
    page_size: int = 0,
    num_kv_splits: int = -1,
) -> int:
    assert max_seq_len > 0, f"max_seq_len must be > 0, got {max_seq_len}"
    assert num_batches > 0, f"num_batches must be > 0, got {num_batches}"
    return torch.ops.sgl_kernel.flash_mla_prefill_get_workspace_size.default(
        max_seq_len, num_batches, num_heads, page_size, num_kv_splits
    )


def _flash_mla_with_kvcache_legacy(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    block_table: Optional[torch.Tensor] = None,
    cache_seqlens: Optional[torch.Tensor] = None,
    head_dim_v: int = 512,
    tile_scheduler_metadata: Optional[torch.Tensor] = None,
    num_splits: Optional[torch.Tensor] = None,
    softmax_scale: Optional[float] = None,
    causal: bool = False,
    is_fp8_kvcache: bool = False,
    indices: Optional[torch.Tensor] = None,
    attn_sink: Optional[torch.Tensor] = None,
    extra_k_cache: Optional[torch.Tensor] = None,
    extra_indices_in_kvcache: Optional[torch.Tensor] = None,
    topk_length: Optional[torch.Tensor] = None,
    extra_topk_length: Optional[torch.Tensor] = None,
    is_prefill: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    DeepSeek V4 MLA Decode Attention with KVCache.

    When block_table is None: Performs sparse attention via indices.
    When block_table is provided: Performs dense attention via block_table.

    Returns:
        out: [B, s_q, H, head_dim_v]  bf16 — final output
        lse: [B, H, s_q]              fp32 — log-sum-exp
    """
    if is_prefill:
        raise NotImplementedError(
            "is_prefill (the sparse MXFP8 paged prefill) needs the deepklox MLA API"
        )
    assert (
        tile_scheduler_metadata is None
    ), "tile_scheduler_metadata is not supported for xpu"
    assert num_splits is None, "num_splits is not supported for xpu"
    assert not causal, "causal attention is not supported for xpu"
    assert q.ndim == 4, f"q must be 4D [B, s_q, H, D_qk], got {q.ndim}D"
    assert (
        k_cache.ndim == 4
    ), f"k_cache must be 4D [num_pages, P, 1, D], got {k_cache.ndim}D"

    B, s_q, H, D_qk = q.shape

    if softmax_scale is None:
        softmax_scale = D_qk ** (-0.5)

    assert q.dtype in (torch.bfloat16,), f"q.dtype must be bf16, got {q.dtype}"

    # Allocate outputs
    out = q.new_empty((B, s_q, H, head_dim_v))
    lse = torch.empty((B, H, s_q), dtype=torch.float32, device=q.device)

    if block_table is None:
        assert indices is not None, "indices must be provided for sparse decode path"
        if topk_length is not None:
            assert (
                topk_length.device == q.device
                and topk_length.dtype == torch.int32
                and topk_length.shape == (B,)
            ), "topk_length must be int32 on the same device with shape [B]"
        if attn_sink is not None:
            assert (
                attn_sink.device == q.device
                and attn_sink.dtype == torch.float32
                and attn_sink.shape == (H,)
            ), "attn_sink must be float32 on the same device with shape [H]"
        if (extra_k_cache is None) ^ (extra_indices_in_kvcache is None):
            raise AssertionError(
                "extra_k_cache and extra_indices_in_kvcache must be provided together"
            )
        if extra_indices_in_kvcache is not None:
            assert (
                extra_indices_in_kvcache.dtype == torch.int32
            ), "extra_indices_in_kvcache.dtype must be int32"
            assert extra_indices_in_kvcache.device == q.device and extra_indices_in_kvcache.shape[
                :2
            ] == (
                B,
                s_q,
            ), "extra_indices_in_kvcache must be on the same device with shape [B, s_q, extra_topk]"
        if extra_topk_length is not None:
            assert (
                extra_topk_length.device == q.device
                and extra_topk_length.dtype == torch.int32
                and extra_topk_length.shape == (B,)
            ), "extra_topk_length must be int32 on the same device with shape [B]"
        torch.ops.sgl_kernel.flash_mla_sparse_decode.default(
            out,
            lse,
            q,
            k_cache,
            indices,
            topk_length,
            extra_k_cache,
            extra_indices_in_kvcache,
            extra_topk_length,
            attn_sink,
            softmax_scale,
            head_dim_v,
            is_fp8_kvcache,
        )
    else:
        assert (
            block_table is not None and cache_seqlens is not None
        ), "block_table path is not enabled yet for xpu"

    return out, lse


def _flash_mla_sparse_fwd_legacy(
    q: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    sm_scale: float,
    d_v: int = 512,
    attn_sink: Optional[torch.Tensor] = None,
    topk_length: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Sparse attention prefill kernel

    Args:
        q: [s_q, h_q, d_qk], bfloat16
        kv: [s_kv, h_kv, d_qk], bfloat16
        indices: [s_q, h_kv, topk], int32. Invalid indices should be set to -1 or numbers >= s_kv
        sm_scale: float
        d_v: The dimension of value vectors. Can only be 512
        attn_sink: optional, [h_q], float32.
            If attn_sink is provided, when computing output, output will be additionally multiplied by exp(lse) / (exp(lse) + exp(attn_sink)).
            +-inf in attn_sink will be handled normally (i.e., -inf has no effect, +inf will make corresponding output all zeros).
            This argument has no effect on lse and max_logits.
        topk_length: optional, [s_q], int32. If provided, the i-th q token will only attend to k tokens specified by indices[i, :, :topk_length[i]], ignoring later k/v tokens (even if provided in indices).
            In extremely rare cases (topk_length provided, there is a valid topk index between topk_length[i] ~ s_kv, and that topk index points to a k token containing NaN), operator output will contain NaN, so please avoid this situation.

    Returns:
        (output, max_logits, lse)
        Please refer to tests/ref.py for the precise definitions of these parameters.
        - output: [s_q, h_q, d_v], bfloat16
        - max_logits:  [s_q, h_q], float
        - lse: [s_q, h_q], float, log-sum-exp of attention scores
    """
    output = torch.empty((q.shape[0], q.shape[1], d_v), device=q.device, dtype=q.dtype)
    max_logits = torch.empty(
        (q.shape[0], q.shape[1]), device=q.device, dtype=torch.float32
    )
    lse = torch.empty((q.shape[0], q.shape[1]), device=q.device, dtype=torch.float32)

    torch.ops.sgl_kernel.flash_mla_sparse_prefill.default(
        output, max_logits, lse, q, kv, indices, sm_scale, d_v, attn_sink, topk_length
    )
    return output, max_logits, lse


# ---------------------------------------------------------------------------
# API integration with applications.ai.gpu.deepklox (gated behind
# `use_deepklox_api()`, see the flag defined above). Calls deepklox's own
# compiled `deepklox` package directly -- see the module-level comment for
# `DEEPKLOX_API_ENV_VAR` in deepklox_flag.py.
# ---------------------------------------------------------------------------


def _import_deepklox_flash_mla():
    try:
        from deepklox import flash_mla_sparse_fwd, flash_mla_with_kvcache
    except ImportError as e:
        raise ImportError(
            f"{DEEPKLOX_API_ENV_VAR} is enabled but the `deepklox` package "
            "(applications.ai.gpu.deepklox) is not installed. Install it, or "
            "disable the deepklox MLA API."
        ) from e
    return flash_mla_with_kvcache, flash_mla_sparse_fwd


def _flash_mla_with_kvcache_deepklox(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    block_table: Optional[torch.Tensor] = None,
    cache_seqlens: Optional[torch.Tensor] = None,
    head_dim_v: int = 512,
    tile_scheduler_metadata: Optional[torch.Tensor] = None,
    num_splits: Optional[torch.Tensor] = None,
    softmax_scale: Optional[float] = None,
    causal: bool = False,
    is_fp8_kvcache: bool = False,
    indices: Optional[torch.Tensor] = None,
    attn_sink: Optional[torch.Tensor] = None,
    extra_k_cache: Optional[torch.Tensor] = None,
    extra_indices_in_kvcache: Optional[torch.Tensor] = None,
    topk_length: Optional[torch.Tensor] = None,
    extra_topk_length: Optional[torch.Tensor] = None,
    is_prefill: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Same signature and return as `_flash_mla_with_kvcache_legacy`:
    `(out, softmax_lse)`, lse shaped (batch, num_heads_q, seq_len_q). Calls
    applications.ai.gpu.deepklox's own flash_mla_with_kvcache, which accepts
    block_table / cache_seqlens = None for sparse attention like legacy."""
    deepklox_flash_mla_with_kvcache, _ = _import_deepklox_flash_mla()
    # Only the FP8 direct prefill passes is_prefill: deepklox before 335d61eb does
    # not take the keyword, and decode must keep working there.
    prefill_kwargs = {"is_prefill": True} if is_prefill else {}
    out, lse = deepklox_flash_mla_with_kvcache(
        q,
        k_cache,
        block_table,
        cache_seqlens,
        head_dim_v,
        tile_scheduler_metadata=tile_scheduler_metadata,
        num_splits=num_splits,
        softmax_scale=softmax_scale,
        causal=causal,
        is_fp8_kvcache=is_fp8_kvcache,
        indices=indices,
        attn_sink=attn_sink,
        extra_k_cache=extra_k_cache,
        extra_indices_in_kvcache=extra_indices_in_kvcache,
        topk_length=topk_length,
        extra_topk_length=extra_topk_length,
        # legacy always returns the lse; deepklox returns None unless asked.
        return_softmax_lse=True,
        # One query per batch row read straight from the paged FP8 caches.
        **prefill_kwargs,
    )
    # deepklox lays the lse out (batch, seq_len_q, num_heads_q).
    return out, lse.transpose(1, 2).contiguous()


def _flash_mla_sparse_fwd_deepklox(
    q: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    sm_scale: float,
    d_v: int = 512,
    attn_sink: Optional[torch.Tensor] = None,
    topk_length: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Calls applications.ai.gpu.deepklox's own flash_mla_sparse_fwd directly.

    No `return_softmax_lse` param here (unlike deepklox's own function, which
    defaults it to False and returns a bare tensor in that case): legacy's
    `_flash_mla_sparse_fwd_legacy` has no such switch and always returns the
    fixed 3-tuple `(output, max_logits, lse)` -- every real caller
    (`dsa_backend.py`, `deepseek_v4_backend.py`) relies on that and always
    unpacks `o, _, _ = flash_mla_sparse_fwd(...)`. So this wrapper always
    passes `return_softmax_lse=True` to deepklox to match that fixed contract;
    exposing the toggle here would make deepklox's default return a bare
    tensor and break every existing 3-way unpack with a `TypeError`.
    """
    _, deepklox_flash_mla_sparse_fwd = _import_deepklox_flash_mla()
    return deepklox_flash_mla_sparse_fwd(
        q,
        kv,
        indices,
        sm_scale,
        d_v=d_v,
        attn_sink=attn_sink,
        topk_length=topk_length,
        return_softmax_lse=True,
    )


def flash_mla_with_kvcache(*args, **kwargs):
    """Dispatches to the deepklox-ported or legacy sgl-kernel-xpu MLA
    sparse-decode implementation depending on `use_deepklox_api()`. Both take
    the same parameters and return `(out, softmax_lse)`."""
    impl = (
        _flash_mla_with_kvcache_deepklox
        if use_deepklox_api()
        else _flash_mla_with_kvcache_legacy
    )
    return impl(*args, **kwargs)


def flash_mla_sparse_fwd(*args, **kwargs):
    """Dispatches to the deepklox-ported or legacy sgl-kernel-xpu MLA
    sparse-prefill implementation depending on `use_deepklox_api()`. See
    `flash_mla_with_kvcache`."""
    impl = (
        _flash_mla_sparse_fwd_deepklox
        if use_deepklox_api()
        else _flash_mla_sparse_fwd_legacy
    )
    return impl(*args, **kwargs)
