from typing import Optional, Tuple

import torch

_VALID_FP8_DTYPES = (torch.uint8, torch.float8_e4m3fn)

# Minimum sizes for torch._scaled_mm alignment requirement:
# mat1 rows, mat2 cols, and K must all be divisible by 16.
_SCALED_MM_ALIGN = 16

# Minimum output elements (M*Nk) above which heads are processed one at a time
# to avoid allocating a large (M, Nk) intermediate tensor.  128M fp32 ≈ 512MB.
_HEAD_LOOP_THRESHOLD = 1 << 27


def _check_fp8_dtype(t: torch.Tensor, name: str) -> None:
    if t.dtype not in _VALID_FP8_DTYPES:
        raise TypeError(f"{name} must be uint8 or float8_e4m3fn, got {t.dtype}")


def _fp8_mqa_logits_impl(
    q_fp8: torch.Tensor,
    k_fp8: torch.Tensor,
    k_scale: torch.Tensor,
    weights: torch.Tensor,
    ks: torch.Tensor,
    ke: torch.Tensor,
) -> torch.Tensor:
    """Core FP8 MQA logits computation (pure Python/PyTorch).

    Math: score[i,j] = k_scale[j] * Σ_h ReLU( q[i,h,:] · k[j,:] ) * weights[i,h]
    Only positions j in [ks[i], ke[i]) are non-zero.

    Args:
        q_fp8: (Nq, H, D) — fp8_e4m3 queries (as uint8 or float8_e4m3fn)
        k_fp8: (Nk, D) — fp8_e4m3 keys (as uint8 or float8_e4m3fn)
        k_scale: (Nk,) float32 — per-token dequant scales
        weights: (Nq, H) float32 — combined head gate weights
        ks: (Nq,) int32 — start index per query
        ke: (Nq,) int32 — end index (exclusive) per query

    Returns:
        logits: (Nq, Nk) float32
    """
    q_fp8 = q_fp8.view(torch.float8_e4m3fn) if q_fp8.dtype == torch.uint8 else q_fp8
    k_fp8 = k_fp8.view(torch.float8_e4m3fn) if k_fp8.dtype == torch.uint8 else k_fp8
    Nq, H, D = q_fp8.shape
    Nk = k_fp8.shape[0]

    if Nq == 0 or Nk == 0:
        return torch.zeros(Nq, Nk, dtype=torch.float32, device=q_fp8.device)

    M = Nq * H
    q_2d = q_fp8.contiguous().reshape(M, D)
    k_2d = k_fp8.contiguous()

    # torch._scaled_mm requires alignment: both dims of mat2 (Nk, D) and M divisible by 16.
    use_scaled_mm = (
        hasattr(torch, "_scaled_mm")
        and Nk % _SCALED_MM_ALIGN == 0
        and D % _SCALED_MM_ALIGN == 0
    )

    # For large prefill batches, M*Nk can be very large (e.g. 4096*32*4096 = 2GB).
    # Process heads one at a time to avoid OOM.  Convert fp8→bf16 ONCE (not per-head)
    # because the cast is expensive on some devices (e.g. XPU ~15ms/head).
    if M * Nk > _HEAD_LOOP_THRESHOLD:
        score = torch.zeros(Nq, Nk, dtype=torch.float32, device=q_fp8.device)
        if use_scaled_mm and Nq % _SCALED_MM_ALIGN == 0:
            # _scaled_mm path: convert k once; q_h is passed as fp8 per head
            k_t = k_2d.t().contiguous()
            one = torch.ones(1, dtype=torch.float32, device=q_fp8.device)
            for h in range(H):
                q_h = q_fp8[:, h, :].contiguous()
                dots_h = torch._scaled_mm(
                    q_h, k_t, scale_a=one, scale_b=one, out_dtype=torch.float32
                )
                score += dots_h.relu_() * weights[:, h : h + 1]
        else:
            # bf16 path: convert q and k to bf16 once, then slice per head
            q_bf16 = q_fp8.to(torch.bfloat16)  # (Nq, H, D)
            k_bf16 = k_2d.to(torch.bfloat16)  # (Nk, D)
            k_bf16_t = k_bf16.t().contiguous()
            for h in range(H):
                dots_h = torch.mm(q_bf16[:, h, :].contiguous(), k_bf16_t).float()
                score += dots_h.relu_() * weights[:, h : h + 1]
        score *= k_scale
    else:
        if use_scaled_mm and M % _SCALED_MM_ALIGN == 0:
            one = torch.ones(1, dtype=torch.float32, device=q_fp8.device)
            # dots: (M, Nk) = (Nq*H, Nk)
            dots = torch._scaled_mm(
                q_2d, k_2d.t(), scale_a=one, scale_b=one, out_dtype=torch.float32
            )
        else:
            dots = torch.mm(
                q_2d.to(torch.bfloat16), k_2d.to(torch.bfloat16).t()
            ).float()

        # Reduce across heads: score[i,j] = Σ_h ReLU(dots[i*H+h, j]) * weights[i,h]
        # then multiply by k_scale[j]
        score = (dots.view(Nq, H, Nk).relu() * weights.unsqueeze(-1)).sum(
            dim=1
        ) * k_scale

    # Mask out positions outside [ks[i], ke[i])
    j = torch.arange(Nk, device=q_fp8.device, dtype=torch.int32).unsqueeze(0)  # (1, Nk)
    mask = (j >= ks.unsqueeze(1)) & (j < ke.unsqueeze(1))
    return score * mask


def fp8_mqa_logits(
    q_fp8: torch.Tensor,
    kv_fp8: Tuple[torch.Tensor, torch.Tensor],
    weights: torch.Tensor,
    ks: torch.Tensor,
    ke: torch.Tensor,
    clean_logits: bool = False,
) -> torch.Tensor:
    """FP8 MQA logits for ragged (prefill/extend) path.

    Computes indexer scores: for each query, dot-product with K tokens
    in range [ks, ke), apply ReLU, weight by head gates, reduce across
    heads, and scale by per-token K scale.

    Args:
        q_fp8: (Nq, H, D) fp8 e4m3 queries (stored as uint8 or float8_e4m3fn)
        kv_fp8: tuple of (k_fp8, k_scale) where
            k_fp8: (Nk, D) fp8 e4m3 keys
            k_scale: (Nk,) float32 per-token dequant scales
        weights: (Nq, H) float32 combined gate weights
        ks: (Nq,) int32 start indices
        ke: (Nq,) int32 end indices
        clean_logits: unused, kept for API compatibility

    Returns:
        logits: (Nq, Nk) float32
    """
    k_fp8, k_scale = kv_fp8
    _check_fp8_dtype(q_fp8, "q_fp8")
    _check_fp8_dtype(k_fp8, "k_fp8")
    return _fp8_mqa_logits_impl(q_fp8, k_fp8, k_scale, weights, ks, ke)


def _native_op_available(name: str) -> bool:
    """Whether this build registered the native kernel ``name`` (the paged MQA
    logits kernels are registered per architecture)."""
    return hasattr(torch.ops.sgl_kernel, name)


def _valid_logit_limits(seq_lens: torch.Tensor, next_n: int) -> torch.Tensor:
    """Per output row, the first position without a valid logit: row
    ``i * next_n + j`` is causally limited to ``seq_lens[i] - next_n + j + 1``."""
    if next_n == 1:
        return seq_lens
    steps = torch.arange(1, next_n + 1, device=seq_lens.device, dtype=seq_lens.dtype)
    return (seq_lens.unsqueeze(1) - next_n + steps).flatten()


def _normalize_seq_lens(seq_lens: torch.Tensor) -> torch.Tensor:
    if seq_lens.ndim == 2 and seq_lens.shape[1] == 1:
        seq_lens = seq_lens.squeeze(-1)
    if seq_lens.ndim != 1:
        raise ValueError("seq_lens must have shape [batch] or [batch, 1]")
    return seq_lens.to(dtype=torch.int32)


_E2M1_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def _dequant_mxfp4(packed: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """``[..., D / 2]`` E2M1 bytes (low nibble first) and ``[..., D / 32]`` UE8M0
    exponents as ``[..., D]`` fp32."""
    lut = torch.tensor(_E2M1_VALUES, dtype=torch.float32, device=packed.device)
    lut = torch.cat((lut, -lut))
    packed = packed.view(torch.uint8).long()
    values = torch.stack((lut[packed & 0xF], lut[packed >> 4]), dim=-1).flatten(-2)
    scale = torch.exp2(scales.view(torch.uint8).float() - 127.0)
    return (values.unflatten(-1, (scale.shape[-1], -1)) * scale.unsqueeze(-1)).flatten(
        -2
    )


def _paged_mqa_logits_torch(
    q: torch.Tensor,
    k: torch.Tensor,
    k_scale: Optional[torch.Tensor],
    weights: torch.Tensor,
    seq_lens: torch.Tensor,
) -> torch.Tensor:
    """``q`` ``[B, next_n, H, D]`` and per-row keys ``k`` ``[B, L, D]`` (fp32) as
    ``[B * next_n, L]`` logits ``sum_h relu(q . k) * weights (* k_scale)``, zero
    at positions without a valid logit."""
    batch, next_n, heads, _ = q.shape
    dots = torch.einsum("bnhd,bld->bnhl", q, k).relu_()
    logits = (dots * weights.view(batch, next_n, heads, 1).float()).sum(dim=2)
    if k_scale is not None:
        logits = logits * k_scale.unsqueeze(1)
    logits = logits.reshape(batch * next_n, logits.shape[-1])
    limits = _valid_logit_limits(seq_lens, next_n)
    positions = torch.arange(logits.shape[-1], device=logits.device)
    return logits.masked_fill_(positions.unsqueeze(0) >= limits.unsqueeze(1), 0)


def _paged_token_slots(
    block_tables: torch.Tensor, seq_lens: torch.Tensor, page_size: int, max_seq_len: int
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Page id and in-page offset ``[B, max_seq_len]`` of every context position;
    positions at or past a row's ``seq_lens`` read page 0, so unused table
    entries are never dereferenced."""
    positions = torch.arange(max_seq_len, device=block_tables.device)
    cols = (positions // page_size).clamp_max(block_tables.shape[1] - 1)
    live = positions.unsqueeze(0) < seq_lens.unsqueeze(1)
    pages = torch.where(live, block_tables.long()[:, cols], 0)
    return pages, (positions % page_size).expand_as(pages)


def _fp8_paged_mqa_logits_torch(
    q_fp8: torch.Tensor,
    kv_cache: torch.Tensor,
    weights: torch.Tensor,
    seq_lens: torch.Tensor,
    block_tables: torch.Tensor,
    max_seq_len: int,
) -> torch.Tensor:
    # Torch reference implementation for builds without the native kernel.
    # TODO: will be optimized with kernel libs.
    if q_fp8.ndim == 3:
        q_fp8 = q_fp8.unsqueeze(1)
    elif q_fp8.ndim != 4:
        raise ValueError(
            "q_fp8 must have shape [batch, heads, dim] or [batch, next_n, heads, dim]"
        )
    seq_lens = _normalize_seq_lens(seq_lens)
    head_dim = q_fp8.shape[-1]
    page_size = kv_cache.shape[1]
    if not (max_seq_len > 0 and block_tables.shape[1] * page_size >= max_seq_len):
        raise ValueError("block table does not cover max_seq_len")
    # Each token record is D e4m3 bytes followed by one fp32 scale.
    records = kv_cache.view(torch.uint8).reshape(kv_cache.shape[0], page_size, -1)
    pages, offsets = _paged_token_slots(block_tables, seq_lens, page_size, max_seq_len)
    tokens = records[pages, offsets]
    k = tokens[..., :head_dim].view(torch.float8_e4m3fn).float()
    k_scale = tokens[..., head_dim : head_dim + 4].contiguous().view(torch.float32)
    q = q_fp8.view(torch.float8_e4m3fn).float()
    return _paged_mqa_logits_torch(q, k, k_scale.squeeze(-1), weights, seq_lens)


def _fp4_paged_k(
    kv_cache: torch.Tensor,
    block_tables: torch.Tensor,
    seq_lens: torch.Tensor,
    max_seq_len: int,
) -> torch.Tensor:
    """Dequantized keys ``[B, max_seq_len, 128]`` of an FP4 paged cache whose pages
    hold ``page_size * 64`` E2M1 bytes followed by ``page_size * 4`` UE8M0 bytes."""
    num_pages, page_size = kv_cache.shape[0], kv_cache.shape[1]
    page_bytes = kv_cache.view(torch.uint8).as_strided(
        (num_pages, page_size * 68), (kv_cache.stride(0) * kv_cache.element_size(), 1)
    )
    payload = page_bytes[:, : page_size * 64].reshape(num_pages, page_size, 64)
    scales = page_bytes[:, page_size * 64 :].reshape(num_pages, page_size, 4)
    pages, offsets = _paged_token_slots(block_tables, seq_lens, page_size, max_seq_len)
    return _dequant_mxfp4(payload[pages, offsets], scales[pages, offsets])


def _fp4_query(q_fp4: Tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
    """``(payload [B, (next_n,) H, 64], scales [B, (next_n,) H(, 4)])`` as fp32
    ``[B, next_n, H, 128]``."""
    q_packed, q_scale = q_fp4
    if q_packed.ndim == 3:
        q_packed = q_packed.unsqueeze(1)
        q_scale = q_scale.unsqueeze(1)
    elif q_packed.ndim != 4:
        raise ValueError(
            "q_fp4 payload must have shape [batch, heads, dim/2] or "
            "[batch, next_n, heads, dim/2]"
        )
    # int32 scales pack the 4 UE8M0 bytes of a head.
    q_scale = q_scale.contiguous().view(torch.uint8).reshape(*q_packed.shape[:-1], 4)
    return _dequant_mxfp4(q_packed, q_scale)


def fp8_paged_mqa_logits(
    q_fp8: torch.Tensor,
    kv_cache: torch.Tensor,
    weights: torch.Tensor,
    seq_lens: torch.Tensor,
    block_tables: torch.Tensor,
    schedule_metadata: Optional[torch.Tensor],
    max_seq_len: int,
    clean_logits: bool = False,
) -> torch.Tensor:
    """FP8 MQA logits for paged (decode) path.

    Args:
        q_fp8: (B, 1, H, D) or (B, H, D) fp8 e4m3 queries (stored as uint8)
        kv_cache: (num_pages, page_size, 1, D+4) uint8 paged KV cache
        weights: (B, H) float32 combined gate weights
        seq_lens: (B,) or (B,1) int32 actual sequence lengths
        block_tables: (B, max_num_blocks) int32 page table
        schedule_metadata: optional scheduling metadata (ignored on XPU)
        max_seq_len: maximum sequence length
        clean_logits: unused on XPU (output is always zero-initialized), kept for API compatibility

    Builds without the native kernel (Xe35) take a torch implementation.

    Returns:
        logits: (B, max_seq_len) float32
    """
    _check_fp8_dtype(q_fp8, "q_fp8")
    if not _native_op_available("fp8_paged_mqa_logits"):
        return _fp8_paged_mqa_logits_torch(
            q_fp8, kv_cache, weights, seq_lens, block_tables, max_seq_len
        )
    # The SYCL kernel expects q_fp8 to be 4D (B, 1, H, D). Add the next_n=1 dimension
    # if a 3D tensor (B, H, D) is passed (e.g. from _get_topk_paged in decode mode).
    if q_fp8.dim() == 3:
        q_fp8 = q_fp8.unsqueeze(1)
    q_input = q_fp8.view(torch.uint8) if q_fp8.dtype != torch.uint8 else q_fp8
    return torch.ops.sgl_kernel.fp8_paged_mqa_logits.default(
        q_input,
        kv_cache,
        weights,
        seq_lens,
        block_tables,
        schedule_metadata,
        max_seq_len,
        clean_logits,
    )


def fp4_paged_mqa_logits(
    q_fp4: tuple[torch.Tensor, torch.Tensor],
    kv_cache: torch.Tensor,
    weights: torch.Tensor,
    seq_lens: torch.Tensor,
    block_tables: torch.Tensor,
    schedule_metadata: Optional[torch.Tensor],
    max_seq_len: int,
    clean_logits: bool = False,
    *,
    zero_invalid_logits: bool = True,
) -> torch.Tensor:
    """FP4 E2M1/UE8M0 paged MQA logits on XPU.

    Positions without a valid logit are zero and ``q_fp4`` may be 3D (next_n=1)
    or 4D, with uint8 or int8 payload. Builds without the native kernel take a
    torch implementation.

    zero_invalid_logits=False allows invalid positions to be left unspecified,
    skipping a pass over the logits on backends that do not zero them. Row
    i*next_n+j is valid only below seq_lens[i] - next_n + j + 1 (seq_lens[i]
    when next_n == 1), so the consumer must read only those positions: e.g.
    topk_transform* / topk_among_blocks with per-row lengths.
    """
    del zero_invalid_logits  # both implementations below always zero them
    if not _native_op_available("fp4_paged_mqa_logits"):
        # Torch reference implementation for builds without the native kernel.
        # TODO: will be optimized with kernel libs.
        # The native kernel's precondition: a shorter table would reuse its last page.
        if not (
            max_seq_len > 0 and block_tables.shape[1] * kv_cache.shape[1] >= max_seq_len
        ):
            raise ValueError("block table does not cover max_seq_len")
        seq_lens = _normalize_seq_lens(seq_lens)
        k = _fp4_paged_k(kv_cache, block_tables, seq_lens, max_seq_len)
        return _paged_mqa_logits_torch(_fp4_query(q_fp4), k, None, weights, seq_lens)

    q_fp4, q_scale = q_fp4
    return torch.ops.sgl_kernel.fp4_paged_mqa_logits.default(
        q_fp4,
        q_scale,
        kv_cache,
        weights,
        seq_lens,
        block_tables,
        schedule_metadata,
        max_seq_len,
        clean_logits,
    )


def fp4_paged_sparse_mqa_logits(
    q_fp4: tuple[torch.Tensor, torch.Tensor],
    kv_cache: torch.Tensor,
    weights: torch.Tensor,
    seq_lens: torch.Tensor,
    block_tables: torch.Tensor,
    sparse_block_ids: torch.Tensor,
    sparse_block_size: int,
) -> torch.Tensor:
    """FP4 paged MQA logits of each row's sparse blocks only.

    q_fp4: ``([rows, heads, 64] or [rows, 1, heads, 64]`` int8/uint8 payload,
    the matching int32 packed UE8M0 scales); 32 heads, or 4.
    kv_cache: uint8 ``[pages, page_size, 1, 68]``, page stride a multiple of
    512 bytes. weights: ``[rows, heads]``, scored in bf16. seq_lens: ``[rows]``
    KV length of each row; block_tables: ``[rows, pages]``.
    sparse_block_ids: int32 ``[rows, n]`` context-relative block ids, n a
    positive multiple of 4; each row lists its first
    ``min(n, ceil(seq_len / sparse_block_size))`` entries as valid blocks.

    Returns bf16 ``[rows, n * sparse_block_size]``: column
    ``j * sparse_block_size + o`` scores token
    ``sparse_block_ids[:, j] * sparse_block_size + o``. Columns of invalid
    entries and of tokens >= seq_len in a row's last block are unspecified.
    """
    # Torch reference implementation.
    # TODO: will be optimized with kernel libs.
    rows, num_blocks = sparse_block_ids.shape
    seq_lens = _normalize_seq_lens(seq_lens)
    q = _fp4_query(q_fp4)
    if q.shape[1] != 1:
        raise ValueError("fp4_paged_sparse_mqa_logits takes one query per row")
    page_size = kv_cache.shape[1]
    max_seq_len = block_tables.shape[1] * page_size
    k = _fp4_paged_k(kv_cache, block_tables, seq_lens, max_seq_len)
    weights = weights.to(torch.bfloat16)
    dense = _paged_mqa_logits_torch(q, k, None, weights, seq_lens)
    offsets = torch.arange(sparse_block_size, device=dense.device)
    tokens = sparse_block_ids.long().unsqueeze(-1) * sparse_block_size + offsets
    tokens = tokens.reshape(rows, num_blocks * sparse_block_size)
    valid = (tokens >= 0) & (tokens < max_seq_len)
    logits = dense.gather(1, tokens.clamp(0, max_seq_len - 1))
    return logits.masked_fill_(~valid, 0).to(torch.bfloat16)
