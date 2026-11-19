from typing import List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
from sgl_kernel.deepklox_flag import (
    DEEPKLOX_API_ENV_VAR,
    disable_deepklox_fa,
    use_deepklox_api,
)
from sgl_kernel.utils import is_xe3_arch, quantize_per_tensor_fp8


def build_bidirectional_block_ids(
    seq_lens: Sequence[int],
    block_spans: Sequence[Sequence[Tuple[int, int]]],
    device,
) -> Optional[torch.Tensor]:
    """Build the per-token ``bidirectional_block_ids`` for ``flash_attn_with_kvcache``.

    Tokens inside a span share a unique block id (attended bidirectionally in
    prefill); every other token is ``-1`` (causal). Ids are concatenated over the
    sequences in token order (matching a ragged ``total_q`` layout).

    seq_lens: per-sequence token counts.
    block_spans: per-sequence list of ``(begin, end)`` inclusive, sequence-relative.
    Returns an int32 tensor of length ``sum(seq_lens)``, or ``None`` when there
    are no spans (so callers can skip the mask entirely).
    """
    if len(seq_lens) != len(block_spans):
        raise ValueError("seq_lens and block_spans must have the same length")
    per_seq = []
    next_id = 0
    for length, spans in zip(seq_lens, block_spans):
        ids = torch.full((length,), -1, dtype=torch.int32, device=device)
        for begin, end in spans:
            if not (0 <= begin <= end < length):
                raise ValueError(
                    f"block span ({begin}, {end}) out of range for sequence length {length}"
                )
            ids[begin : end + 1] = next_id
            next_id += 1
        per_seq.append(ids)
    return torch.cat(per_seq) if next_id > 0 else None


# Runtime flag (shared across all deepklox-ported kernel families, see
# sgl_kernel/deepklox_flag.py) that selects between sgl-kernel-xpu's own
# native flash_attn kernel (default) and applications.ai.gpu.deepklox's
# flash_attn kernel, called directly via `from deepklox import
# flash_attn_varlen_func, flash_attn_with_kvcache` -- this is a real
# integration of deepklox's own compiled kernel, not a Python-level
# re-implementation of its API on top of sgl-kernel-xpu's own kernel.
# `deepklox` must be installed for the deepklox path to work; existing
# callers are unaffected until they opt in, since the flag defaults to off
# and `deepklox` is only imported when the deepklox path actually runs.


def is_fa3_supported(device=None) -> bool:
    #  There some fa3 FYI
    #  FA3 can fail without a enough shared memory for a some shapes, such as higher
    #  hidden_dim or some special cases.
    #  Right now, fa3 is supported for sm80/sm87 and sm86/sm89. The main different
    #  Between sm80/sm87 and sm86/sm89 is the shared memory size. you can follow the link below for more information
    #  https://docs.nvidia.com/cuda/cuda-c-programming-guide/#shared-memory-8-x
    #  And for sgl-kernel right now, we can build fa3 on sm80/sm86/sm89/sm90a.
    #  That means if you use A100/A*0/L20/L40/L40s/4090 you can use fa3.
    if torch.cuda.is_available():
        return (
            torch.cuda.get_device_capability(device)[0] == 9
            or torch.cuda.get_device_capability(device)[0] == 8
        ) and (torch.version.cuda >= "12.3")
    elif torch.xpu.is_available():
        return torch.xpu.get_device_properties().has_fp64
    else:
        return False


def _maybe_quantize_q_for_fp8_kv(q, q_descale, kv_dtype):
    # Xe3 attention requires full-QKV FP8.
    if (
        q.dtype == torch.bfloat16
        and kv_dtype in (torch.float8_e4m3fn, torch.float8_e5m2)
        and is_xe3_arch()
    ):
        q, q_descale = quantize_per_tensor_fp8(q, kv_dtype)
    return q, q_descale


def maybe_contiguous(x):
    return x.contiguous() if x is not None and x.stride(-1) != 1 else x


def flash_attn_extended(
    q,
    k_cache,
    v_cache,
    k=None,
    v=None,
    qv=None,
    rotary_cos=None,
    rotary_sin=None,
    cache_seqlens: Optional[Union[(int, torch.Tensor)]] = None,
    cache_batch_idx: Optional[torch.Tensor] = None,
    cache_leftpad: Optional[torch.Tensor] = None,
    page_table: Optional[torch.Tensor] = None,
    cu_seqlens_q: Optional[torch.Tensor] = None,
    cu_seqlens_k_new: Optional[torch.Tensor] = None,
    max_seqlen_q: Optional[int] = None,
    rotary_seqlens: Optional[torch.Tensor] = None,
    q_descale: Optional[torch.Tensor] = None,
    k_descale: Optional[torch.Tensor] = None,
    v_descale: Optional[torch.Tensor] = None,
    softmax_scale=None,
    softmax_sink=None,
    causal=False,
    window_size=(-1, -1),  # -1 means infinite context window
    softcap=0.0,  # 0.0 means deactivated
    rotary_interleaved=True,
    scheduler_metadata=None,
    num_splits=0,  # Can be tuned for speed
    pack_gqa=None,  # Can be tuned for speed
    sm_margin=0,  # Can be tuned if some SMs are used for communication
    return_softmax_lse=False,
):
    assert k_cache.stride(-1) == 1, "k_cache must have contiguous last dimension"
    assert v_cache.stride(-1) == 1, "v_cache must have contiguous last dimension"


def flash_attn_decode(
    q,
    k_cache,
    v_cache,
    k=None,
    v=None,
    qv=None,
    rotary_cos=None,
    rotary_sin=None,
    cache_seqlens: Optional[Union[(int, torch.Tensor)]] = None,
    cache_batch_idx: Optional[torch.Tensor] = None,
    cache_leftpad: Optional[torch.Tensor] = None,
    page_table: Optional[torch.Tensor] = None,
    cu_seqlens_q: Optional[torch.Tensor] = None,
    cu_seqlens_k_new: Optional[torch.Tensor] = None,
    max_seqlen_q: Optional[int] = None,
    rotary_seqlens: Optional[torch.Tensor] = None,
    q_descale: Optional[torch.Tensor] = None,
    k_descale: Optional[torch.Tensor] = None,
    v_descale: Optional[torch.Tensor] = None,
    softmax_scale=None,
    softmax_sink=None,
    causal=False,
    window_size=(-1, -1),  # -1 means infinite context window
    softcap=0.0,  # 0.0 means deactivated
    rotary_interleaved=True,
    scheduler_metadata=None,
    num_splits=0,  # Can be tuned for speed
    pack_gqa=None,  # Can be tuned for speed
    sm_margin=0,  # Can be tuned if some SMs are used for communication
    return_softmax_lse=False,
):
    assert k_cache.stride(-1) == 1, "k_cache must have contiguous last dimension"
    assert v_cache.stride(-1) == 1, "v_cache must have contiguous last dimension"


def _flash_attn_with_kvcache_legacy(
    q,
    k_cache,
    v_cache,
    k=None,
    v=None,
    qv=None,
    rotary_cos=None,
    rotary_sin=None,
    cache_seqlens: Optional[Union[(int, torch.Tensor)]] = None,
    cache_batch_idx: Optional[torch.Tensor] = None,
    cache_leftpad: Optional[torch.Tensor] = None,
    page_table: Optional[torch.Tensor] = None,
    cu_seqlens_q: Optional[torch.Tensor] = None,
    cu_seqlens_k_new: Optional[torch.Tensor] = None,
    max_seqlen_q: Optional[int] = 0,
    max_seqlen_k: Optional[int] = 0,
    rotary_seqlens: Optional[torch.Tensor] = None,
    q_descale: Optional[torch.Tensor] = None,
    k_descale: Optional[torch.Tensor] = None,
    v_descale: Optional[torch.Tensor] = None,
    softmax_scale=None,
    sinks=None,
    causal=False,
    window_size=(-1, -1),  # -1 means infinite context window
    softcap=0.0,  # 0.0 means deactivated
    rotary_interleaved=True,
    scheduler_metadata=None,
    num_splits=0,  # Can be tuned for speed
    pack_gqa=None,  # Can be tuned for speed
    sm_margin=0,  # Can be tuned if some SMs are used for communication
    return_softmax_lse=False,
    out=None,
    rel_bias=None,
    rel_bias_is_sheared=False,
    bidirectional_block_ids=None,  # Optional per-token block id (-1 = none): keys sharing a
    # query's non-negative id attend bidirectionally, causal otherwise. Prefill
    # only; pair with causal=False.
    alibi_slopes=None,
):
    """
    NOTE: fused new-KV cache append (passing k/v to update k_cache/v_cache
    in-place as part of this call) is NOT supported by the sgl-kernel-xpu
    `fwd` kernel; passing k or v raises NotImplementedError. Update
    k_cache/v_cache yourself before calling this function.

    Also apply rotary embedding if rotary_cos and rotary_sin are passed in. The key @k will be
    rotated by rotary_cos and rotary_sin at indices cache_seqlens, cache_seqlens + 1, etc.
    If causal or local (i.e., window_size != (-1, -1)), the query @q will be rotated by rotary_cos
    and rotary_sin at indices cache_seqlens, cache_seqlens + 1, etc.
    If not causal and not local, the query @q will be rotated by rotary_cos and rotary_sin at
    indices cache_seqlens only (i.e. we consider all tokens in @q to be at position cache_seqlens).

    See tests/test_flash_attn.py::test_flash_attn_kvcache for examples of how to use this function.

    Supports multi-query and grouped-query attention (MQA/GQA) by passing in KV with fewer heads
    than Q. Note that the number of heads in Q must be divisible by the number of heads in KV.
    For example, if Q has 6 heads and K, V have 2 heads, head 0, 1, 2 of Q will attention to head
    0 of K, V, and head 3, 4, 5 of Q will attention to head 1 of K, V.

    If causal=True, the causal mask is aligned to the bottom right corner of the attention matrix.
    For example, if seqlen_q = 2 and seqlen_k = 5, the causal mask (1 = keep, 0 = masked out) is:
        1 1 1 1 0
        1 1 1 1 1
    If seqlen_q = 5 and seqlen_k = 2, the causal mask is:
        0 0
        0 0
        0 0
        1 0
        1 1
    If the row of the mask is all zero, the output will be zero.

    If window_size != (-1, -1), implements sliding window local attention. Query at position i
    will only attend to keys between
    [i + seqlen_k - seqlen_q - window_size[0], i + seqlen_k - seqlen_q + window_size[1]] inclusive.

    Note: Does not support backward pass.

    Arguments:
        q: (batch_size, seqlen, nheads, headdim)
        k_cache: (batch_size_cache, seqlen_cache, nheads_k, headdim) if there's no page_table,
            or (num_blocks, page_block_size, nheads_k, headdim) if there's a page_table (i.e. paged KV cache)
            page_block_size must be 64 or 128 (see the `params.page_size == 64 ||
            params.page_size == 128` check in src/sycl/flash_attention.cpp).
        v_cache: (batch_size_cache, seqlen_cache, nheads_k, headdim_v) if there's no page_table,
            or (num_blocks, page_block_size, nheads_k, headdim_v) if there's a page_table (i.e. paged KV cache)
        k, v: not supported (fused new-KV cache append); must be None or this
            function raises NotImplementedError.
        qv [optional]: (batch_size, seqlen, nheads, headdim_v)
        rotary_cos [optional]: (seqlen_ro, rotary_dim / 2). If not None, we apply rotary embedding
            to k and q. Only applicable if k and v are passed in. rotary_dim must be divisible by 16.
        rotary_sin [optional]: (seqlen_ro, rotary_dim / 2). Similar to rotary_cos.
        cache_seqlens: int, or (batch_size,), dtype torch.int32. The sequence lengths of the
            KV cache.
        cache_batch_idx: (batch_size,), dtype torch.int32. The indices used to index into the KV cache.
            If None, we assume that the batch indices are [0, 1, 2, ..., batch_size - 1].
            If the indices are not distinct, and k and v are provided, the values updated in the cache
                 might come from any of the duplicate indices.
        cache_leftpad: (batch_size,), dtype torch.int32. The index that the KV cache starts. If None, assume 0.
        page_table [optional]: (batch_size, max_num_blocks_per_seq), dtype torch.int32.
        q_descale [optional]: float32 scalar (CPU or XPU) used to dequantize FP8 query values.
        k_descale [optional]: float32 scalar (CPU or XPU) used to dequantize FP8 key values.
        v_descale [optional]: float32 scalar (CPU or XPU) used to dequantize FP8 value values.
        softmax_scale: float. The scaling of QK^T before applying softmax.
            Default to 1 / sqrt(headdim).
        causal: bool. Whether to apply causal attention mask (e.g., for auto-regressive modeling).
        window_size: (left, right). If not (-1, -1), implements sliding window local attention.
        softcap: float. Anything > 0 activates softcapping attention.
        rotary_interleaved: bool. Only applicable if rotary_cos and rotary_sin are passed in.
            If True, rotary embedding will combine dimensions 0 & 1, 2 & 3, etc. If False,
            rotary embedding will combine dimensions 0 & rotary_dim / 2, 1 & rotary_dim / 2 + 1
            (i.e. GPT-NeoX style).
        num_splits: int. If > 1, split the key/value into this many chunks along the sequence.
           If num_splits == 1, we don't split the key/value. If num_splits == 0, we use a heuristic
           to automatically determine the number of splits.
           Don't change this unless you know what you are doing.
        return_softmax_lse: bool. Whether to return the logsumexp of the attention scores.
            Supported alongside causal and local (sliding-window) masking. Not supported
            with sink logits (``sinks``), an fp8 KV cache, or relative attention
            (``rel_bias``) -- no LSE kernel instantiation exists for those; requesting
            it there raises a ``RuntimeError``.
        out [optional]: a preallocated output buffer. When provided, the native
            operator writes into and returns this buffer; otherwise it allocates
            the output tensor. Its dtype matches q for BF16 input and is BF16 for
            FP8 input.
        rel_bias [optional]: device-resident Inkling relative logits with shape
            ``(total_q, nheads, extent)``. The kernel shears this source on the
            current XPU stream for its fixed 256x32 relative-attention tiles. Its
            dtype must match ``q`` and it must be contiguous.
            Supported for paged KV attention with head dimension 128, and with
            head dimension 512 for single-token decode.
        rel_bias_is_sheared: decode-only fast path for a producer that already
            emits the sheared relative-bias surface. The surface's final
            dimension must be the decode padded width (a multiple of page size);
            this avoids the compatibility shear dispatch.
        alibi_slopes [optional]: fp32 ``(nheads,)``. Adds ``-slope * |i + seqlen_k - seqlen_q - j|``
            to the scores. Supported for paged KV attention with head dimension 128.

    Return:
        out: (total_q, nheads, headdim_v), where total_q = batch_size * seqlen (non-varlen)
            or the sum of actual sequence lengths (varlen).
        softmax_lse [optional, if return_softmax_lse=True]: (nheads, total_q). The
            logsumexp of each row of the matrix QK^T * scaling (e.g., log of the softmax
            normalization factor).
    """
    assert k_cache.stride(-1) == 1, "k_cache must have contiguous last dimension"
    assert v_cache.stride(-1) == 1, "v_cache must have contiguous last dimension"
    assert (
        cache_seqlens is not None
    ), "flash_attn_with_kvcache requires cache_seqlens to be provided"
    if k is not None or v is not None:
        raise NotImplementedError(
            "flash_attn_with_kvcache: fused new-KV cache append (k/v) is not "
            "supported by the sgl-kernel-xpu fwd kernel; update k_cache/v_cache "
            "before calling"
        )
    if softmax_scale is None:
        softmax_scale = (q.shape[-1] + (qv.shape[-1] if qv is not None else 0)) ** (
            -0.5
        )

    batch_size = cu_seqlens_q.size(0) - 1 if cu_seqlens_q is not None else q.size(0)
    if isinstance(cache_seqlens, int):
        cache_seqlens = torch.full(
            (batch_size,), cache_seqlens, dtype=torch.int32, device=k_cache.device
        )
        cache_seqlens = maybe_contiguous(cache_seqlens)

    q, q_descale = _maybe_quantize_q_for_fp8_kv(q, q_descale, k_cache.dtype)

    # The paged decode kernel has no page_size == 1 variant (only 64/128), so
    # gather the scattered per-token cache slots into a dense ragged buffer and
    # dispatch to the non-paged varlen kernel instead.
    if page_table is not None and k_cache.shape[1] == 1:
        # The non-paged varlen kernel this dispatches to does not carry the block
        # mask; reject here rather than silently drop it (needs page_size > 1).
        if bidirectional_block_ids is not None:
            raise NotImplementedError(
                "bidirectional_block_ids (bidirectional-block mask) requires page_size > 1"
            )
        if alibi_slopes is not None:
            raise NotImplementedError("alibi_slopes requires page_size > 1")
        return _flash_attn_with_kvcache_page_size_1(
            q=q,
            k_cache=k_cache,
            v_cache=v_cache,
            k=k,
            v=v,
            qv=qv,
            rotary_cos=rotary_cos,
            rotary_sin=rotary_sin,
            cache_seqlens=cache_seqlens,
            cache_batch_idx=cache_batch_idx,
            cache_leftpad=cache_leftpad,
            page_table=page_table,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k_new=cu_seqlens_k_new,
            max_seqlen_q=max_seqlen_q,
            q_descale=q_descale,
            k_descale=k_descale,
            v_descale=v_descale,
            softmax_scale=softmax_scale,
            sinks=sinks,
            causal=causal,
            window_size=window_size,
            softcap=softcap,
            num_splits=num_splits,
            pack_gqa=pack_gqa,
            sm_margin=sm_margin,
            return_softmax_lse=return_softmax_lse,
            out=out,
        )

    q, k_cache = [maybe_contiguous(x) for x in (q, k_cache)]
    v_cache = (
        v_cache.contiguous()
        if v_cache.stride(-1) != 1 and v_cache.stride(-3) != 1
        else v_cache
    )
    cu_seqlens_q = maybe_contiguous(cu_seqlens_q)
    page_table, cache_batch_idx, cache_leftpad = [
        maybe_contiguous(x) for x in (page_table, cache_batch_idx, cache_leftpad)
    ]
    rotary_cos, rotary_sin = [maybe_contiguous(x) for x in (rotary_cos, rotary_sin)]
    rotary_seqlens = maybe_contiguous(rotary_seqlens)

    if cu_seqlens_q is None:  # !is_varlen_q
        cu_seqlens_q = torch.arange(
            0, q.size(0) + 1, dtype=torch.int, device=q.device
        ) * q.size(1)
        max_seqlen_q = q.size(1)
        q = q.view(-1, q.size(-2), q.size(-1)).contiguous()
    assert cache_seqlens.size(0) + 1 == cu_seqlens_q.size(0)
    cu_seqlens_k = cache_seqlens
    if not max_seqlen_k:
        if page_table is not None:
            max_seqlen_k = int(page_table.shape[1] * k_cache.shape[1])
        elif k_cache is not None and k_cache.dim() == 4:
            max_seqlen_k = int(k_cache.shape[1])
    out, softmax_lse = torch.ops.sgl_kernel.fwd.default(
        q,
        k_cache,
        v_cache,
        qv,
        cu_seqlens_q,
        cu_seqlens_k,
        max_seqlen_q,
        max_seqlen_k,
        page_table,
        cache_batch_idx,
        cache_leftpad,
        rotary_cos,
        rotary_sin,
        rotary_seqlens,
        q_descale,
        k_descale,
        v_descale,
        softmax_scale,
        sinks,
        causal,
        window_size[0],
        window_size[1],
        softcap,
        rotary_interleaved,
        scheduler_metadata,
        num_splits,
        pack_gqa,
        sm_margin,
        out,
        return_softmax_lse,
        rel_bias,
        rel_bias_is_sheared,
        bidirectional_block_ids,
        alibi_slopes,
    )
    return (out, softmax_lse) if return_softmax_lse else out


def _flash_attn_with_kvcache_page_size_1(
    q,
    k_cache,
    v_cache,
    k,
    v,
    qv,
    rotary_cos,
    rotary_sin,
    cache_seqlens,
    cache_batch_idx,
    cache_leftpad,
    page_table,
    cu_seqlens_q,
    cu_seqlens_k_new,
    max_seqlen_q,
    q_descale,
    k_descale,
    v_descale,
    softmax_scale,
    sinks,
    causal,
    window_size,
    softcap,
    num_splits,
    pack_gqa,
    sm_margin,
    return_softmax_lse,
    out,
):
    """page_size == 1 workaround: gather per-token cache slots into a dense
    ragged buffer (in ``cu_seqlens_k`` order) and run the non-paged varlen
    kernel, since the paged kernel only supports page_size in {64, 128}.
    """
    assert k is None and v is None, (
        "flash_attn_with_kvcache page_size=1 workaround does not support "
        "appending new k/v to the cache"
    )
    assert (
        rotary_cos is None and rotary_sin is None
    ), "flash_attn_with_kvcache page_size=1 workaround does not support rotary embedding"
    assert (
        cache_leftpad is None
    ), "flash_attn_with_kvcache page_size=1 workaround does not support cache_leftpad"
    assert (
        cu_seqlens_k_new is None
    ), "flash_attn_with_kvcache page_size=1 workaround does not support cu_seqlens_k_new"
    assert (
        cache_seqlens is not None
    ), "cache_seqlens is required for page_size=1 workaround"

    if cache_batch_idx is not None:
        page_table = page_table.index_select(0, cache_batch_idx.long())

    num_blocks, _, nheads_k, head_dim = k_cache.shape
    head_dim_v = v_cache.shape[-1]
    k_flat = k_cache.reshape(num_blocks, nheads_k, head_dim)
    v_flat = v_cache.reshape(num_blocks, nheads_k, head_dim_v)

    if cu_seqlens_q is None:  # !is_varlen_q
        cu_seqlens_q = torch.arange(
            0, q.size(0) + 1, dtype=torch.int32, device=q.device
        ) * q.size(1)
        max_seqlen_q = q.size(1)
        q = q.reshape(-1, q.size(-2), q.size(-1)).contiguous()

    seqlens = cache_seqlens.long()
    num_slots = page_table.shape[1]
    # page_table packs the valid (occupied) slots first per row, so masking
    # by cache_seqlens and flattening yields slots in cu_seqlens_k order.
    valid = torch.arange(num_slots, device=page_table.device).unsqueeze(
        0
    ) < seqlens.unsqueeze(1)
    flat_slots = page_table.long()[valid]
    k_ragged = k_flat.index_select(0, flat_slots).contiguous()
    v_ragged = v_flat.index_select(0, flat_slots).contiguous()

    cu_seqlens_k = torch.nn.functional.pad(
        torch.cumsum(cache_seqlens, dim=0, dtype=torch.int32), (1, 0)
    )
    max_seqlen_k = int(seqlens.max().item()) if seqlens.numel() > 0 else 0

    result = _flash_attn_varlen_func_legacy(
        q,
        k_ragged,
        v_ragged,
        cu_seqlens_q,
        cu_seqlens_k,
        max_seqlen_q,
        max_seqlen_k,
        softmax_scale=softmax_scale,
        sinks=sinks,
        causal=causal,
        qv=qv,
        q_descale=q_descale,
        k_descale=k_descale,
        v_descale=v_descale,
        window_size=window_size,
        softcap=softcap,
        num_splits=num_splits,
        pack_gqa=pack_gqa,
        sm_margin=sm_margin,
        return_softmax_lse=return_softmax_lse,
        out=out,
    )
    out, softmax_lse = result if return_softmax_lse else (result, None)
    return (out, softmax_lse) if return_softmax_lse else out


def _flash_attn_varlen_func_legacy(
    q,
    k,
    v,
    cu_seqlens_q,
    cu_seqlens_k,
    max_seqlen_q,
    max_seqlen_k,
    seqused_q=None,
    seqused_k=None,
    softmax_scale=None,
    sinks=None,
    causal=False,
    qv=None,
    q_descale=None,
    k_descale=None,
    v_descale=None,
    window_size=(-1, -1),
    softcap=0.0,
    num_splits=0,
    pack_gqa=None,
    sm_margin=0,
    return_softmax_lse=False,
    out=None,
):
    if not is_fa3_supported():
        raise NotImplementedError(
            "flash_attn at sgl-kernel-xpu is only supported on BMG and later"
        )

    if softmax_scale is None:
        softmax_scale = (q.shape[-1] + (qv.shape[-1] if qv is not None else 0)) ** (
            -0.5
        )
    if cu_seqlens_q is None:  # !is_varlen_q
        cu_seqlens_q = torch.arange(
            0, q.size(0) + 1, dtype=torch.int, device=q.device
        ) * q.size(1)
        max_seqlen_q = q.size(1)
        q = q.view(-1, q.size(-2), q.size(-1)).contiguous()

    out, softmax_lse = torch.ops.sgl_kernel.fwd.default(
        q,
        k,
        v,
        qv,  # qv
        cu_seqlens_q,
        cu_seqlens_k,
        max_seqlen_q,
        max_seqlen_k,
        None,  # page_table,
        None,  # kv_batch_idx
        None,  # leftpad_k
        None,  # rotary cos
        None,  # rotary sin
        None,  # rotary_seqlens
        q_descale,
        k_descale,
        v_descale,
        softmax_scale,
        sinks,
        causal,
        window_size[0],
        window_size[1],
        softcap,
        False,  # rotary_interleaved
        None,  # scheduler_metadata
        num_splits,
        pack_gqa,
        sm_margin,
        out,
        return_softmax_lse,
    )

    return (out, softmax_lse) if return_softmax_lse else out


# ---------------------------------------------------------------------------
# API integration with applications.ai.gpu.deepklox (gated behind
# `use_deepklox_api()`, see the flag defined above).
#
# Unlike the legacy wrappers above (which call sgl-kernel-xpu's own
# `torch.ops.sgl_kernel.fwd.default`), the functions below call
# deepklox's *own* compiled `deepklox` package directly -- this is a real
# integration of deepklox's kernel, not a Python-level re-implementation of
# its API surface on top of sgl-kernel-xpu's kernel. `deepklox` must be
# installed for this path to work; it is only imported when this path is
# actually invoked, so sgl-kernel-xpu has no hard dependency on it otherwise.
# ---------------------------------------------------------------------------


def _import_deepklox_flash_attn_varlen_func():
    try:
        from deepklox import flash_attn_varlen_func
    except ImportError as e:
        raise ImportError(
            f"{DEEPKLOX_API_ENV_VAR} is enabled but the `deepklox` package "
            "(applications.ai.gpu.deepklox) is not installed. Install it, or "
            "disable the deepklox flash_attn API."
        ) from e
    return flash_attn_varlen_func


def _import_deepklox_flash_attn_with_kvcache():
    # Used only for the max_seqlen_q == 1 (pure decode) branch of
    # _flash_attn_with_kvcache_deepklox -- see that function's docstring for
    # why decode must go through deepklox's own flash_attn_with_kvcache
    # (seqused_k-based) rather than flash_attn_varlen_func (cu_seqlens_k-based,
    # confirmed numerically broken for decode).
    try:
        from deepklox import flash_attn_with_kvcache
    except ImportError as e:
        raise ImportError(
            f"{DEEPKLOX_API_ENV_VAR} is enabled but the `deepklox` package "
            "(applications.ai.gpu.deepklox) is not installed. Install it, or "
            "disable the deepklox flash_attn API."
        ) from e
    return flash_attn_with_kvcache


def _legacy_fa_result(result, return_softmax_lse):
    """Return deepklox's result in the legacy shape: `out`, or
    `(out, softmax_lse)` with return_softmax_lse."""
    if not return_softmax_lse:
        return result
    return result[0], result[1]


def _flash_attn_varlen_func_deepklox(
    q,
    k,
    v,
    cu_seqlens_q,
    cu_seqlens_k,
    max_seqlen_q,
    max_seqlen_k,
    seqused_q=None,
    seqused_k=None,
    softmax_scale=None,
    sinks=None,
    causal=False,
    qv=None,
    q_descale=None,
    k_descale=None,
    v_descale=None,
    window_size=(-1, -1),
    softcap=0.0,
    num_splits=0,
    pack_gqa=None,
    sm_margin=0,
    return_softmax_lse=False,
    out=None,
):
    """Same signature and return shape as `_flash_attn_varlen_func_legacy`;
    calls applications.ai.gpu.deepklox's own flash_attn_varlen_func."""
    deepklox_flash_attn_varlen_func = _import_deepklox_flash_attn_varlen_func()
    result = deepklox_flash_attn_varlen_func(
        q,
        k,
        v,
        cu_seqlens_q,
        cu_seqlens_k,
        max_seqlen_q,
        max_seqlen_k,
        seqused_q=seqused_q,
        seqused_k=seqused_k,
        softmax_scale=softmax_scale,
        causal=causal,
        qv=qv,
        q_descale=q_descale,
        k_descale=k_descale,
        v_descale=v_descale,
        window_size=window_size,
        softcap=softcap,
        sinks=sinks,
        num_splits=num_splits,
        pack_gqa=pack_gqa,
        sm_margin=sm_margin,
        return_softmax_lse=return_softmax_lse,
        out=out,
    )
    return _legacy_fa_result(result, return_softmax_lse)


def _flash_attn_with_kvcache_deepklox(
    q,
    k_cache,
    v_cache,
    k=None,
    v=None,
    qv=None,
    rotary_cos=None,
    rotary_sin=None,
    cache_seqlens: Optional[Union[(int, torch.Tensor)]] = None,
    cache_batch_idx: Optional[torch.Tensor] = None,
    cache_leftpad: Optional[torch.Tensor] = None,
    page_table: Optional[torch.Tensor] = None,
    cu_seqlens_q: Optional[torch.Tensor] = None,
    cu_seqlens_k_new: Optional[torch.Tensor] = None,
    max_seqlen_q: int = 0,
    max_seqlen_k: int = 0,
    rotary_seqlens: Optional[torch.Tensor] = None,
    q_descale: Optional[torch.Tensor] = None,
    k_descale: Optional[torch.Tensor] = None,
    v_descale: Optional[torch.Tensor] = None,
    softmax_scale=None,
    sinks=None,
    causal=False,
    window_size=(-1, -1),  # -1 means infinite context window
    softcap=0.0,  # 0.0 means deactivated
    rotary_interleaved=True,
    scheduler_metadata=None,
    num_splits=0,  # Can be tuned for speed
    pack_gqa=None,  # Can be tuned for speed
    sm_margin=0,  # Can be tuned if some SMs are used for communication
    return_softmax_lse=False,
    out=None,
    rel_bias=None,
    rel_bias_is_sheared=False,
    bidirectional_block_ids=None,
    alibi_slopes=None,
):
    """Same signature and return shape as `_flash_attn_with_kvcache_legacy`.
    Routes to applications.ai.gpu.deepklox's flash_attn_with_kvcache for
    pure decode (max_seqlen_q == 1), and to its flash_attn_varlen_func for
    prefill / chunked prefill (max_seqlen_q > 1).

    Why the split: sgl-kernel-xpu's own flash_attn_with_kvcache
    handles prefill/chunked-prefill/decode uniformly, but deepklox's own
    flash_attn_with_kvcache is hard-restricted to decode
    (`assert max_seqlen_q == 1`), so prefill/chunked-prefill (max_seqlen_q > 1)
    still has to go through flash_attn_varlen_func (translating
    cache_seqlens -> cu_seqlens_k, page_table -> block_table), which is the
    ONLY mechanism deepklox's prefill kernel supports for expressing
    per-request cache length in varlen mode.

    But for max_seqlen_q == 1 specifically, routing through
    flash_attn_varlen_func's cu_seqlens_k/is_varlen_k path is numerically
    WRONG, not just unsupported: repro'd on real XPU hardware (see the report)
    -- same shape, same inputs, output vs. fp32-reference max diff was 0.498
    through flash_attn_varlen_func's cu_seqlens_k path vs. 0.00195 (matching
    the plain-pytorch reference's own error) through deepklox's own
    flash_attn_with_kvcache's seqused_k-based path. deepklox's own
    flash_attn_with_kvcache is otherwise a near-full-featured function (it
    supports rotary_cos/rotary_sin, fused k/v append, cache_leftpad,
    cu_seqlens_k_new, scheduler_metadata and `out` directly -- none of the
    NotImplementedError guards below apply to it), so for decode this is a
    straight passthrough with no argument translation beyond the same
    int/cache_seqlens normalization the legacy path already does. It does
    not support cache_batch_idx and asserts on it.
    """
    assert (
        cache_seqlens is not None
    ), "flash_attn_with_kvcache requires cache_seqlens to be provided"
    if rel_bias is not None or rel_bias_is_sheared:
        raise NotImplementedError(
            "flash_attn_with_kvcache: rel_bias is not supported by deepklox"
        )
    if bidirectional_block_ids is not None:
        raise NotImplementedError(
            "flash_attn_with_kvcache: bidirectional_block_ids is not supported "
            "by deepklox"
        )
    if alibi_slopes is not None:
        raise NotImplementedError(
            "flash_attn_with_kvcache: alibi_slopes is not supported by deepklox"
        )
    if page_table is not None and k_cache.shape[1] == 1:
        # The native path gathers page_size == 1 caches into a dense buffer
        # for its non-paged kernel; deepklox's paged kernels need 16-128.
        raise NotImplementedError(
            "flash_attn_with_kvcache: page_size 1 is not supported by deepklox"
        )
    if page_table is None and k_cache.dim() == 4:
        # deepklox's Xe3P kernels read a 4D cache only as paged blocks, so a
        # (batch, seqlen, heads, dim) cache without page_table would be
        # misread (it fails deep inside the kernel with an unrelated head-count
        # error). The native Xe35 kernel rejects this layout as well.
        raise NotImplementedError(
            "flash_attn_with_kvcache: a non-paged (batch, seqlen, heads, dim) "
            "k/v cache is not supported by deepklox; pass page_table"
        )

    batch_size = cu_seqlens_q.size(0) - 1 if cu_seqlens_q is not None else q.size(0)
    if isinstance(cache_seqlens, int):
        cache_seqlens = torch.full(
            (batch_size,), cache_seqlens, dtype=torch.int32, device=k_cache.device
        )
    cache_seqlens = maybe_contiguous(cache_seqlens)

    if cu_seqlens_q is None:  # !is_varlen_q
        cu_seqlens_q = torch.arange(
            0, q.size(0) + 1, dtype=torch.int, device=q.device
        ) * q.size(1)
        max_seqlen_q = q.size(1)
        q = q.view(-1, q.size(-2), q.size(-1)).contiguous()
    assert cache_seqlens.size(0) + 1 == cu_seqlens_q.size(0)

    q, q_descale = _maybe_quantize_q_for_fp8_kv(q, q_descale, k_cache.dtype)

    if not max_seqlen_k:
        # Both deepklox call targets below always pass cache_seqlens (as
        # seqused_k) or a derived cu_seqlens_k -- i.e. is_varlen_k is always
        # True from deepklox's C++ point of view (mha_fwd.cpp) -- so deepklox
        # NEVER falls back to deriving max_seqlen_k from the page table size
        # itself (that fallback only applies when `!is_varlen_k`); the value
        # must be the real total cache capacity, computed the same way
        # deepklox's own fallback would (page_size * max_num_pages_per_seq),
        # not just k_cache.shape[1] (which is only the per-page size, i.e.
        # wrong whenever a sequence spans more than one page/block).
        max_seqlen_k = (
            k_cache.shape[1] * page_table.shape[1]
            if page_table is not None
            else k_cache.shape[1]
        )

    if max_seqlen_q == 1:
        deepklox_flash_attn_with_kvcache = _import_deepklox_flash_attn_with_kvcache()
        result_out, result_lse = deepklox_flash_attn_with_kvcache(
            q,
            k_cache,
            v_cache,
            k=k,
            v=v,
            qv=qv,
            out=out,
            rotary_cos=rotary_cos,
            rotary_sin=rotary_sin,
            cache_seqlens=cache_seqlens,
            cache_batch_idx=cache_batch_idx,
            cache_leftpad=cache_leftpad,
            page_table=page_table,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k_new=cu_seqlens_k_new,
            max_seqlen_q=max_seqlen_q,
            max_seqlen_k=max_seqlen_k,
            rotary_seqlens=rotary_seqlens,
            q_descale=q_descale,
            k_descale=k_descale,
            v_descale=v_descale,
            softmax_scale=softmax_scale,
            sinks=sinks,
            causal=causal,
            window_size=window_size,
            softcap=softcap,
            rotary_interleaved=rotary_interleaved,
            scheduler_metadata=scheduler_metadata,
            num_splits=num_splits,
            pack_gqa=pack_gqa,
            sm_margin=sm_margin,
            return_softmax_lse=return_softmax_lse,
        )
        if return_softmax_lse:
            return result_out, result_lse
        return result_out

    # max_seqlen_q > 1: prefill / chunked prefill. deepklox's own
    # flash_attn_with_kvcache hard-asserts max_seqlen_q == 1, so it cannot
    # serve this case -- fall back to flash_attn_varlen_func, which is not
    # affected by the decode-path bug above (different C++ dispatch branch,
    # mha_prefill_interface rather than mha_decode_interface).
    if rotary_cos is not None or rotary_sin is not None:
        raise NotImplementedError(
            "flash_attn_with_kvcache: rotary embedding is not supported by "
            "deepklox's flash_attn_varlen_func (what this integration routes "
            "prefill/chunked-prefill kvcache-style calls through)"
        )
    if k is not None or v is not None:
        raise NotImplementedError(
            "flash_attn_with_kvcache: fused new-KV cache append (k/v) is not "
            "supported by deepklox's flash_attn_varlen_func; update "
            "k_cache/v_cache before calling"
        )
    if cache_batch_idx is not None:
        raise NotImplementedError(
            "flash_attn_with_kvcache: cache_batch_idx is not supported by "
            "deepklox's flash_attn_varlen_func"
        )
    if cache_leftpad is not None:
        raise NotImplementedError(
            "flash_attn_with_kvcache: cache_leftpad is not supported by "
            "deepklox's flash_attn_varlen_func"
        )
    if cu_seqlens_k_new is not None:
        raise NotImplementedError(
            "flash_attn_with_kvcache: cu_seqlens_k_new is not supported by "
            "deepklox's flash_attn_varlen_func"
        )
    if scheduler_metadata is not None:
        raise NotImplementedError(
            "flash_attn_with_kvcache: scheduler_metadata is not supported by "
            "deepklox's flash_attn_varlen_func"
        )

    # with_kvcache's cache_seqlens (per-request total length) -> varlen_func's
    # cu_seqlens_k (cumulative prefix sum). torch.cumsum promotes int32 inputs
    # to int64 (same reduction-op promotion as torch.sum), so dtype=torch.int32
    # must be passed explicitly -- deepklox's C++ side hard-checks
    # `cu_seqlens_k_.dtype() == torch::kInt32` (csrc/mha_fwd.cpp) and raises
    # `RuntimeError: cu_seqlens_k_ must have dtype torch::kInt32` otherwise.
    cu_seqlens_k = torch.nn.functional.pad(
        torch.cumsum(cache_seqlens.to(torch.int32), dim=0, dtype=torch.int32), (1, 0)
    )
    # max_seqlen_k fallback already resolved above (shared with the decode
    # branch) -- correctly accounts for paged capacity, not just page size.

    deepklox_flash_attn_varlen_func = _import_deepklox_flash_attn_varlen_func()
    result = deepklox_flash_attn_varlen_func(
        q,
        k_cache,
        v_cache,
        cu_seqlens_q,
        cu_seqlens_k,
        max_seqlen_q,
        max_seqlen_k,
        softmax_scale=softmax_scale,
        causal=causal,
        qv=qv,
        out=out,
        block_table=page_table,
        q_descale=q_descale,
        k_descale=k_descale,
        v_descale=v_descale,
        window_size=window_size,
        softcap=softcap,
        sinks=sinks,
        num_splits=num_splits,
        pack_gqa=pack_gqa,
        sm_margin=sm_margin,
        return_softmax_lse=return_softmax_lse,
    )
    return _legacy_fa_result(result, return_softmax_lse)


def flash_attn_varlen_func(*args, **kwargs):
    """Dispatches to the deepklox-ported or legacy sgl-kernel-xpu implementation
    depending on `use_deepklox_api()`. Both implementations take the same
    parameters (names, order, defaults) and return the same shape: `out`, or
    `(out, softmax_lse)` with `return_softmax_lse=True`."""
    impl = (
        _flash_attn_varlen_func_deepklox
        if use_deepklox_api() and not disable_deepklox_fa()
        else _flash_attn_varlen_func_legacy
    )
    return impl(*args, **kwargs)


def flash_attn_with_kvcache(*args, **kwargs):
    """Dispatches to the deepklox-ported or legacy sgl-kernel-xpu implementation
    depending on `use_deepklox_api()`. Same parameter and return contract on
    both paths; see `flash_attn_varlen_func`."""
    impl = (
        _flash_attn_with_kvcache_deepklox
        if use_deepklox_api() and not disable_deepklox_fa()
        else _flash_attn_with_kvcache_legacy
    )
    return impl(*args, **kwargs)
