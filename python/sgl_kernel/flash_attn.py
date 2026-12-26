from typing import List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn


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


def get_decode_max_nosplit_seqlen_k(
    page_size: int,
    head_size_v: int,
    has_sinks: bool = False,
) -> int:
    """Return the inclusive max effective KV sequence length at which decode
    attention stays on the single-stage non-split kernel for the loaded
    XPU target architecture:

    Requires ``page_size`` to be one of ``1``, ``64``, or ``128`` and
    ``head_size_v > 0``. The underlying op raises ``RuntimeError`` otherwise.

    - ``> 0``: single-stage non-split for ``[1, threshold]``; may use split-KV
      above ``threshold`` depending on occupancy.
    - ``0``: no guaranteed non-split short regime (may split at any length).
    - ``-1``: never splits at any sequence length.
    """
    op = getattr(
        getattr(torch.ops, "sgl_kernel", None),
        "mha_decode_max_nosplit_seqlen_k",
        None,
    )
    if op is not None:
        return int(op.default(page_size, head_size_v, has_sinks))
    return 0


def get_decode_context_tier_limits(
    max_context_len: int,
    page_size: int,
    layer_shapes: Sequence[Union[Tuple[int, int], Tuple[int, int, bool]]],
) -> Tuple[Tuple[str, int], ...]:
    """Return the tightest single ``"short"`` tier across ``layer_shapes``.

    Each entry in ``layer_shapes`` is either ``(v_head_dim, sliding_window_size)``
    or ``(v_head_dim, sliding_window_size, has_sinks)``, where ``sliding_window_size < 0``
    denotes full (unwindowed) attention. The result is ``(("short", min_threshold),)``
    when at least one layer has a usable non-split threshold below its effective
    context bound, or ``()`` when no such threshold applies. The tuple return
    shape is retained for possible additional tiers. ``page_size`` must be one
    of ``1``, ``64``, or ``128``, and each ``v_head_dim`` must be positive;
    invalid values are rejected by the underlying op with ``RuntimeError``.
    """
    threshold_set = set()
    for shape in layer_shapes:
        v_head_dim = shape[0]
        sw = shape[1]
        has_sinks = bool(shape[2]) if len(shape) > 2 else False
        effective_bound = min(max_context_len, sw + 1) if sw >= 0 else max_context_len
        threshold = get_decode_max_nosplit_seqlen_k(page_size, v_head_dim, has_sinks)
        if 0 < threshold < effective_bound:
            threshold_set.add(threshold)

    thresholds = sorted(threshold_set)
    return (("short", thresholds[0]),) if thresholds else ()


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


def flash_attn_with_kvcache(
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
    If k and v are not None, k_cache and v_cache will be updated *inplace* with the new values from
    k and v. This is useful for incremental decoding: you can pass in the cached keys/values from
    the previous step, and update them with the new keys/values from the current step, and do
    attention with the updated cache, all in 1 kernel.

    If you pass in k / v, you must make sure that the cache is large enough to hold the new values.
    For example, the KV cache could be pre-allocated with the max sequence length, and you can use
    cache_seqlens to keep track of the current sequence lengths of each sequence in the batch.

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
            page_block_size must be a multiple of 256.
        v_cache: (batch_size_cache, seqlen_cache, nheads_k, headdim_v) if there's no page_table,
            or (num_blocks, page_block_size, nheads_k, headdim_v) if there's a page_table (i.e. paged KV cache)
        k [optional]: (batch_size, seqlen_new, nheads_k, headdim). If not None, we concatenate
            k with k_cache, starting at the indices specified by cache_seqlens.
        v [optional]: (batch_size, seqlen_new, nheads_k, headdim_v). Similar to k.
        cu_seqlens_q [optional]: int32 cumulative query sequence offsets with shape
            (batch_size + 1,). Must be non-decreasing with cu_seqlens_q[-1] <= q.size(0);
            rows past cu_seqlens_q[-1] are padding and are left untouched. Out-of-bounds
            or non-monotonic offsets are not validated on the host (no D2H sync, to stay
            XPUGraph-capture safe) and are unsupported.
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
        max_seqlen_k [optional]: int. A caller-provided upper bound on
            cache_seqlens, used to size buffers without a host-device sync.
            On the page_size == 1 path it sizes the gathered KV buffer, so
            it must be >= max(cache_seqlens): a smaller value reads out of
            bounds, and the bound cannot be checked on the host without
            reintroducing the sync it exists to avoid. Non-positive values
            (the default 0, or a negative sentinel) mean "no bound" and
            fall back to the live maximum.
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
            the output tensor.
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
    if softmax_scale is None:
        softmax_scale = (q.shape[-1] + (qv.shape[-1] if qv is not None else 0)) ** (
            -0.5
        )
    if cache_seqlens is not None and isinstance(cache_seqlens, int):
        cache_seqlens = torch.full(
            (k_cache.shape[0],), cache_seqlens, dtype=torch.int32, device=k_cache.device
        )
        cache_seqlens = maybe_contiguous(cache_seqlens)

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
            max_seqlen_k=max_seqlen_k,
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

    q, k_cache, k, v = [maybe_contiguous(x) for x in (q, k_cache, k, v)]
    v_cache = (
        v_cache.contiguous()
        if v_cache.stride(-1) != 1 and v_cache.stride(-3) != 1
        else v_cache
    )
    cu_seqlens_q, cu_seqlens_k_new = [
        maybe_contiguous(x) for x in (cu_seqlens_q, cu_seqlens_k_new)
    ]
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
    if cache_seqlens is not None:
        assert cache_seqlens.size(0) + 1 == cu_seqlens_q.size(0)
        cu_seqlens_k = cache_seqlens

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
    max_seqlen_k,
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
    assert num_blocks > 0, "k_cache must contain at least one block"
    assert page_table.shape[0] == cache_seqlens.numel(), (
        "page_table must have one row per request in cache_seqlens "
        f"(got {page_table.shape[0]} rows for {cache_seqlens.numel()} requests)"
    )
    head_dim_v = v_cache.shape[-1]
    k_flat = k_cache.reshape(num_blocks, nheads_k, head_dim)
    v_flat = v_cache.reshape(num_blocks, nheads_k, head_dim_v)

    if cu_seqlens_q is None:  # !is_varlen_q
        cu_seqlens_q = torch.arange(
            0, q.size(0) + 1, dtype=torch.int32, device=q.device
        ) * q.size(1)
        max_seqlen_q = q.size(1)
        q = q.reshape(-1, q.size(-2), q.size(-1)).contiguous()

    num_slots = page_table.shape[1]
    if page_table.shape[0] == 1:
        # The single-request branch indexes cache_seqlens and cu_seqlens_q
        # as scalars; reject anything else here instead of reading the
        # page table out of bounds in the kernel.
        assert cache_seqlens.numel() == 1, (
            "single-row page_table requires exactly one cache_seqlen "
            f"(got {cache_seqlens.numel()})"
        )
        assert cu_seqlens_q.numel() == 2, (
            "single-request page_size=1 path requires cu_seqlens_q with "
            f"2 entries (got {cu_seqlens_q.numel()})"
        )
        # One request: the row is a valid prefix plus -1 padding. Gathering a
        # fixed-width row keeps the index count static, so an XPU graph can
        # capture it. Boolean masking cannot (Level Zero error 44).
        # cu_seqlens_k limits the varlen kernel to the occupied prefix.
        #
        # The slot indices are clamped into range first: an unclamped gather
        # reads the -1 padding as an out-of-bounds index. Clamped entries
        # land in the tail past cache_seqlens, which the kernel never
        # attends to, so the result is unchanged.
        #
        # The gather width comes from the caller-provided max_seqlen_k when
        # one is given: that avoids a host-device sync on every call and
        # lets callers bound the capture width. During capture without a
        # provided bound the width stays at num_slots, the static shape the
        # graph was captured with. Otherwise the row is sliced to the live
        # length, so the gather costs the real sequence length instead of
        # the full table width.
        if max_seqlen_k is not None and max_seqlen_k > 0:
            assert max_seqlen_k <= num_slots, (
                f"max_seqlen_k ({max_seqlen_k}) must not exceed the "
                f"page_table width ({num_slots})"
            )
            width = max_seqlen_k
        else:
            capturing = getattr(torch.xpu, "is_current_stream_capturing", None)
            if capturing is not None and capturing():
                width = num_slots
            else:
                width = max(int(cache_seqlens.max().item()), 1)
                assert width <= num_slots, (
                    f"cache_seqlens ({width}) must not exceed the "
                    f"page_table width ({num_slots})"
                )
        flat_slots = (
            page_table.reshape(-1)[:width]
            .to(torch.int64)
            .clamp(min=0, max=num_blocks - 1)
        )
        max_seqlen_k = width
    else:
        seqlens = cache_seqlens.long()
        # page_table packs the valid (occupied) slots first per row, so masking
        # by cache_seqlens and flattening yields slots in cu_seqlens_k order.
        valid = torch.arange(num_slots, device=page_table.device).unsqueeze(
            0
        ) < seqlens.unsqueeze(1)
        flat_slots = page_table.long()[valid]
        if max_seqlen_k is None or max_seqlen_k <= 0:
            # No caller-provided bound (0, None, or a negative sentinel):
            # fall back to the live maximum, which costs a host-device
            # sync. A bare `if not max_seqlen_k` would let a negative
            # sentinel through to the kernel and silently corrupt the
            # attention mask.
            max_seqlen_k = int(seqlens.max().item()) if seqlens.numel() > 0 else 0
    k_ragged = k_flat.index_select(0, flat_slots).contiguous()
    v_ragged = v_flat.index_select(0, flat_slots).contiguous()

    cu_seqlens_k = torch.nn.functional.pad(
        torch.cumsum(cache_seqlens, dim=0, dtype=torch.int32), (1, 0)
    )

    result = flash_attn_varlen_func(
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


def flash_attn_varlen_func(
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
        # Xe20 non-paged only; Xe35 raises if either is set.
        seqused_q=seqused_q,
        seqused_k=seqused_k,
    )

    return (out, softmax_lse) if return_softmax_lse else out
