"""Permutation maps for the sync-free MXFP4 grouped GEMM MoE.

``mxfp4_blockwise_scaled_grouped_mm`` in its ``rows_per_expert`` mode reads one
row block per expert, each padded to a row multiple that keeps every per-expert
base pointer aligned. These Triton kernels build the maps between the routed
``(token, top-k slot)`` pairs and that padded, expert-sorted row surface
without a device-to-host sync:

- ``perm_src[r]``: the token row that padded row ``r`` reads (pad and slack rows
  read token 0, which the GEMM and the combine never observe).
- ``expanded_to_permuted[t * topk + k]``: the padded row of a routed pair, or
  ``-1`` for a pair dropped by expert parallelism.
- ``scale_map[r] = (start, rows)``: the padded expert block holding row ``r``,
  which lets ``sgl_per_token_group_quant_fp4`` write its scales straight into
  the per-expert MN-major surface the grouped GEMM reads. ``rows`` is negated
  on a block's pad rows and 0 on the slack past the last block.
- ``row_expert[r]`` (``mxfp4_moe_small_permutation_with_expert`` only): the
  expert owning row ``r``, for callers that expand a per-expert bias to a
  per-row bias without a separate ``searchsorted``.

They are Triton for now; a SYCL port can replace them behind the same API.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import triton
import triton.language as tl

# Decode-sized routing fits in one work-group: one launch replaces the ~25 torch
# kernels of a torch permutation plus ``mxfp4_moe_write_permutation_maps`` and
# yields the same maps bit for bit.
SMALL_PERMUTATION_MAX_PAIRS = 256
SMALL_PERMUTATION_MAX_EXPERTS = 1024


@triton.jit
def _write_permutation_maps_kernel(
    order_ptr,
    dst_rows_ptr,
    perm_src_ptr,
    expanded_to_permuted_ptr,
    num_pairs: tl.constexpr,
    topk: tl.constexpr,
    write_expanded: tl.constexpr,
    block: tl.constexpr,
):
    sorted_row = tl.program_id(0) * block + tl.arange(0, block)
    valid = sorted_row < num_pairs
    expanded_slot = tl.load(order_ptr + sorted_row, mask=valid, other=0)
    padded_row = tl.load(dst_rows_ptr + sorted_row, mask=valid, other=0)
    tl.store(
        perm_src_ptr + padded_row,
        expanded_slot // topk,
        mask=valid,
    )
    if write_expanded:
        tl.store(
            expanded_to_permuted_ptr + expanded_slot,
            padded_row,
            mask=valid,
        )


def mxfp4_moe_write_permutation_maps(
    order: torch.Tensor,
    dst_rows: torch.Tensor,
    perm_src: torch.Tensor,
    expanded_to_permuted: Optional[torch.Tensor],
    topk: int,
) -> None:
    """Fill ``perm_src`` and, if given, ``expanded_to_permuted`` from a sorted
    permutation.

    ``order[i]`` is the expanded slot (``token * topk + k``) at sorted position
    ``i`` and ``dst_rows[i]`` the padded row it goes to, both int64.
    ``perm_src`` (int32, at least ``order.numel()`` rows) is written only at the
    ``dst_rows`` positions; the caller initializes its pad and slack rows.
    Every ``dst_rows`` value must be below ``perm_src.numel()``: they are device
    values, so checking them here would cost a sync. A permutation padded with
    the same ``alignment`` stays below ``mxfp4_moe_padded_rows_bound``.
    ``expanded_to_permuted`` (int32, ``order.shape``) is written at every slot.
    """
    if (
        order.device.type != "xpu"
        or order.ndim != 1
        or dst_rows.ndim != 1
        or perm_src.ndim != 1
        or dst_rows.shape != order.shape
        or perm_src.numel() < order.numel()
        or order.dtype != torch.int64
        or dst_rows.dtype != torch.int64
        or perm_src.dtype != torch.int32
        or topk <= 0
        or order.numel() % topk
        or not order.is_contiguous()
        or not dst_rows.is_contiguous()
        or not perm_src.is_contiguous()
        or dst_rows.device != order.device
        or perm_src.device != order.device
        or (
            expanded_to_permuted is not None
            and (
                expanded_to_permuted.device != order.device
                or expanded_to_permuted.dtype != torch.int32
                or expanded_to_permuted.shape != order.shape
                or not expanded_to_permuted.is_contiguous()
            )
        )
    ):
        raise ValueError("invalid MXFP4 MoE permutation map inputs")
    if order.numel() == 0:
        return
    block = 256
    _write_permutation_maps_kernel[(triton.cdiv(order.numel(), block),)](
        order,
        dst_rows,
        perm_src,
        expanded_to_permuted if expanded_to_permuted is not None else perm_src,
        order.numel(),
        topk,
        expanded_to_permuted is not None,
        block,
        num_warps=4,
    )


@triton.jit
def _small_permutation_kernel(
    topk_ids_ptr,
    padded_counts_ptr,
    perm_src_ptr,
    expanded_to_permuted_ptr,
    scale_map_ptr,
    row_expert_ptr,
    num_pairs,
    num_rows,
    topk,
    NUM_EXPERTS: tl.constexpr,
    ALIGNMENT: tl.constexpr,
    BLOCK_PAIRS: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    WRITE_ROW_EXPERT: tl.constexpr,
):
    # One program; pairs are (token, top-k slot) in expanded order.
    pair = tl.arange(0, BLOCK_PAIRS)
    valid = pair < num_pairs
    expert = tl.load(topk_ids_ptr + pair, mask=valid, other=-1).to(tl.int32)
    # A negative id is a slot dropped by expert parallelism: it takes no
    # row and its expanded entry reads back as -1 (skip) on combine.
    routed = valid & (expert >= 0)
    experts = tl.arange(0, NUM_EXPERTS)
    counts = tl.histogram(tl.where(routed, expert, 0), NUM_EXPERTS, mask=routed)
    padded = (counts + (ALIGNMENT - 1)) // ALIGNMENT * ALIGNMENT
    tl.store(padded_counts_ptr + experts, padded)
    block_start = tl.cumsum(padded, 0) - padded
    safe_expert = tl.where(routed, expert, 0)
    base = tl.gather(block_start, safe_expert, 0)
    # A stable sort ranks a pair after every earlier pair of the same
    # expert. Dropped pairs all share id -1, never a routed expert's id.
    other = tl.arange(0, BLOCK_PAIRS)
    earlier = (expert[None, :] == expert[:, None]) & (other[None, :] < pair[:, None])
    rank = tl.sum(earlier.to(tl.int32), axis=1)
    dst = base + rank
    tl.store(expanded_to_permuted_ptr + pair, tl.where(routed, dst, -1), mask=valid)
    # Every row is written exactly once: a routed row by its pair, the
    # (< ALIGNMENT) pad rows of a block by the expert's last pair, and the
    # allocation slack past the last block by the loop below. Pad and
    # slack rows read token 0; scale_map gives every row its block's
    # (start, rows), negated on pad rows and 0 on slack.
    block_rows = tl.gather(padded, safe_expert, 0)
    last = routed & (rank == tl.gather(counts, safe_expert, 0) - 1)
    tl.store(perm_src_ptr + dst, pair // topk, mask=routed)
    tl.store(scale_map_ptr + 2 * dst, base, mask=routed)
    tl.store(scale_map_ptr + 2 * dst + 1, block_rows, mask=routed)
    if WRITE_ROW_EXPERT:
        # The expert owning each row, for callers that must expand a
        # per-expert bias ([E, N]) to a per-row bias ([num_rows, N]) by
        # ``bias.index_select(0, row_expert)``. Pad rows take their block's
        # expert (never read downstream, but must stay a valid expert id
        # for the index_select bounds check); slack rows take expert 0 for
        # the same reason.
        tl.store(row_expert_ptr + dst, safe_expert, mask=routed)
    for k in tl.static_range(1, ALIGNMENT):
        pad = last & (dst + k < base + block_rows)
        tl.store(perm_src_ptr + dst + k, 0, mask=pad)
        tl.store(scale_map_ptr + 2 * (dst + k), base, mask=pad)
        tl.store(scale_map_ptr + 2 * (dst + k) + 1, -block_rows, mask=pad)
        if WRITE_ROW_EXPERT:
            tl.store(row_expert_ptr + dst + k, safe_expert, mask=pad)
    total_rows = tl.sum(padded, 0)
    for row0 in range(0, num_rows, BLOCK_ROWS):
        row = row0 + tl.arange(0, BLOCK_ROWS)
        slack = (row < num_rows) & (row >= total_rows)
        tl.store(perm_src_ptr + row, 0, mask=slack)
        tl.store(scale_map_ptr + 2 * row, row, mask=slack)
        tl.store(scale_map_ptr + 2 * row + 1, 0, mask=slack)
        if WRITE_ROW_EXPERT:
            tl.store(row_expert_ptr + row, 0, mask=slack)


def mxfp4_moe_small_permutation_supported(num_pairs: int, num_experts: int) -> bool:
    """Whether ``mxfp4_moe_small_permutation`` handles this routing shape."""
    return (
        0 <= num_pairs <= SMALL_PERMUTATION_MAX_PAIRS
        and 0 < num_experts <= SMALL_PERMUTATION_MAX_EXPERTS
        and num_experts & (num_experts - 1) == 0
    )


def mxfp4_moe_padded_rows_bound(
    num_pairs: int, num_experts: int, alignment: int
) -> int:
    """Upper bound on the padded row count, from shapes only (no device sync).

    Each routed pair takes one row and each expert that is hit adds at most
    ``alignment - 1`` pad rows; at most ``min(num_experts, num_pairs)`` experts
    can be hit, and a dropped pair takes no row.
    """
    return num_pairs + (alignment - 1) * min(num_experts, num_pairs)


_NDENSE_SCALE_BLOCK_N = 32
_NDENSE_SCALE_BLOCK_K = 32


@triton.jit
def _ndense_scale_kernel(
    scale_ptr,
    out_ptr,
    N,
    K,
    stride_se,
    stride_sn,
    stride_sk,
    stride_oe,
    stride_ok,
    stride_on,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    # Widened to int64 before any multiplication by a stride: program_id and
    # arange are int32, and a plain int32 * int32 stays int32 even when the
    # byte offset it computes does not fit (e.g. expert index * per-expert
    # stride overflows int32 well before either operand alone would).
    e = tl.program_id(0).to(tl.int64)
    offs_n = (tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)).to(tl.int64)
    offs_k = (tl.program_id(2) * BLOCK_K + tl.arange(0, BLOCK_K)).to(tl.int64)
    mask_n = offs_n < N
    mask_k = offs_k < K
    src = (
        scale_ptr
        + e * stride_se
        + offs_n[:, None] * stride_sn
        + offs_k[None, :] * stride_sk
    )
    tile = tl.load(src, mask=mask_n[:, None] & mask_k[None, :], other=0)
    dst = (
        out_ptr
        + e * stride_oe
        + offs_k[:, None] * stride_ok
        + offs_n[None, :] * stride_on
    )
    tl.store(dst, tl.trans(tile), mask=mask_k[:, None] & mask_n[None, :])


def mxfp4_w4a4_ndense_scale_triton(scale: torch.Tensor) -> torch.Tensor:
    """Triton replacement for ``scale.view(torch.uint8).transpose(1,
    2).contiguous().transpose(1, 2)``: builds the same N-dense relayout (an
    ``[E, N, K]`` view, strides making ``N`` the dense dimension, of a fresh
    ``[E, K, N]``-contiguous uint8 buffer) with a single tiled-transpose
    launch per call instead of a generic strided copy kernel.

    ``scale`` is ``[E, N, K]`` (``K`` is a weight's ``K/32`` scale-block
    count); any dtype that views to uint8 without changing the byte layout
    (the UE8M0 scales this is used for are already uint8).
    """
    if scale.ndim != 3:
        raise ValueError(f"scale must be 3D [E, N, K], got {tuple(scale.shape)}")
    if scale.device.type != "xpu":
        raise ValueError("mxfp4_w4a4_ndense_scale_triton requires an XPU tensor")
    scale_u8 = scale.view(torch.uint8)
    e, n, k = scale_u8.shape
    out = torch.empty((e, k, n), dtype=torch.uint8, device=scale.device)
    if e == 0 or n == 0 or k == 0:
        return out.transpose(1, 2)
    block_n = min(_NDENSE_SCALE_BLOCK_N, triton.next_power_of_2(n))
    block_k = min(_NDENSE_SCALE_BLOCK_K, triton.next_power_of_2(k))
    grid = (e, triton.cdiv(n, block_n), triton.cdiv(k, block_k))
    _ndense_scale_kernel[grid](
        scale_u8,
        out,
        n,
        k,
        scale_u8.stride(0),
        scale_u8.stride(1),
        scale_u8.stride(2),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        num_warps=4,
    )
    return out.transpose(1, 2)


def _validate_small_permutation_args(
    topk_ids: torch.Tensor, num_experts: int, alignment: int, num_rows: int
) -> int:
    num_pairs = topk_ids.numel()
    if topk_ids.ndim != 2 or not mxfp4_moe_small_permutation_supported(
        num_pairs, num_experts
    ):
        raise ValueError(
            f"unsupported small permutation: topk_ids {tuple(topk_ids.shape)}, "
            f"{num_experts} experts"
        )
    # The grouped GEMM starts each expert's scale block on a 4-row boundary, so
    # the scale map must place the blocks there too.
    if alignment < 1 or alignment % 4:
        raise ValueError(f"alignment must be a positive multiple of 4, got {alignment}")
    min_rows = mxfp4_moe_padded_rows_bound(num_pairs, num_experts, alignment)
    if num_rows < min_rows:
        raise ValueError(
            f"num_rows={num_rows} is below the padded row bound {min_rows} "
            f"({num_pairs} pairs, {num_experts} experts, alignment {alignment})"
        )
    return num_pairs


def mxfp4_moe_small_permutation(
    topk_ids: torch.Tensor, num_experts: int, alignment: int, num_rows: int
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build every permutation map of a decode-sized routing in one launch.

    Returns ``(padded_counts, perm_src, expanded_to_permuted, scale_map)``:
    ``padded_counts[e]`` is expert ``e``'s token count rounded up to
    ``alignment`` (the grouped GEMM's ``rows_per_expert``); the other three are
    described in the module docstring, over ``num_rows`` padded rows.
    ``topk_ids`` is ``[tokens, topk]`` with ids in ``[0, num_experts)``; a
    negative id is a dropped slot (its expert is on another EP rank): it is left
    out of the histogram, takes no row, and maps to ``-1`` in
    ``expanded_to_permuted``. The shape must satisfy
    ``mxfp4_moe_small_permutation_supported``, ``alignment`` must be a positive
    multiple of 4 (the grouped GEMM's scale-block row granularity; callers also
    need the base-pointer alignment of their projection widths), and
    ``num_rows`` must be at
    least ``mxfp4_moe_padded_rows_bound(topk_ids.numel(), num_experts,
    alignment)`` so every routed and pad row fits; rows past the last expert
    block are written as slack.
    """
    num_pairs = _validate_small_permutation_args(
        topk_ids, num_experts, alignment, num_rows
    )
    device = topk_ids.device
    padded_counts = torch.empty(num_experts, dtype=torch.int32, device=device)
    perm_src = torch.empty(num_rows, dtype=torch.int32, device=device)
    expanded_to_permuted = torch.empty(num_pairs, dtype=torch.int32, device=device)
    scale_map = torch.empty(num_rows, 2, dtype=torch.int32, device=device)
    # WRITE_ROW_EXPERT=False never dereferences row_expert_ptr; a 1-element
    # dummy keeps the launch's pointer argument valid without an extra alloc.
    dummy_row_expert = perm_src[:1]
    _small_permutation_kernel[(1,)](
        topk_ids.contiguous(),
        padded_counts,
        perm_src,
        expanded_to_permuted,
        scale_map,
        dummy_row_expert,
        num_pairs,
        num_rows,
        topk_ids.size(1),
        NUM_EXPERTS=num_experts,
        ALIGNMENT=alignment,
        BLOCK_PAIRS=max(16, triton.next_power_of_2(num_pairs)),
        BLOCK_ROWS=64,
        WRITE_ROW_EXPERT=False,
        num_warps=8,
    )
    return padded_counts, perm_src, expanded_to_permuted, scale_map


def mxfp4_moe_small_permutation_with_expert(
    topk_ids: torch.Tensor, num_experts: int, alignment: int, num_rows: int
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """``mxfp4_moe_small_permutation``, plus ``row_expert`` (int32
    ``[num_rows]``): the expert that owns each padded row, for callers that
    must expand a per-expert bias (``[E, N]``) to a per-row bias
    (``[num_rows, N]``) via ``bias.index_select(0, row_expert)`` without an
    extra ``searchsorted`` over the expert block boundaries. Pad rows get
    their block's expert (never read downstream); slack rows get expert 0.
    Same arguments, shape rules and errors as ``mxfp4_moe_small_permutation``.
    """
    num_pairs = _validate_small_permutation_args(
        topk_ids, num_experts, alignment, num_rows
    )
    device = topk_ids.device
    padded_counts = torch.empty(num_experts, dtype=torch.int32, device=device)
    perm_src = torch.empty(num_rows, dtype=torch.int32, device=device)
    expanded_to_permuted = torch.empty(num_pairs, dtype=torch.int32, device=device)
    scale_map = torch.empty(num_rows, 2, dtype=torch.int32, device=device)
    row_expert = torch.empty(num_rows, dtype=torch.int32, device=device)
    _small_permutation_kernel[(1,)](
        topk_ids.contiguous(),
        padded_counts,
        perm_src,
        expanded_to_permuted,
        scale_map,
        row_expert,
        num_pairs,
        num_rows,
        topk_ids.size(1),
        NUM_EXPERTS=num_experts,
        ALIGNMENT=alignment,
        BLOCK_PAIRS=max(16, triton.next_power_of_2(num_pairs)),
        BLOCK_ROWS=64,
        WRITE_ROW_EXPERT=True,
        num_warps=8,
    )
    return padded_counts, perm_src, expanded_to_permuted, scale_map, row_expert
