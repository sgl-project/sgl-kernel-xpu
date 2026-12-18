from typing import Optional

import torch
import triton
import triton.language as tl

# topk_transform / topk_transform_ragged go through fast_topk, whose DSA kernels
# (narrow, medium capture, register, streaming) replace the radix select for the
# top-k sizes below; False keeps the radix kernels (the tests compare both).
_dsa_topk_transform = True
_FAST_TOPK_SIZES = (512, 2048)


def fast_topk_v2(
    score: torch.Tensor,
    lengths: torch.Tensor,
    topk: int,
    row_starts: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Get the topk indices of the score tensor.
    Args:
        score: The score tensor of shape (B, L). The score tensor is the logits
            between the query and the key whose layout is either ragged or paged.
            row_starts is only required when the key is ragged.
        lengths: The lengths tensor of shape (B)
        topk: The number of topk indices to get
        row_starts: The start index of each row in the score tensor of shape (B).
            For each row i, topk only applies to section [row_starts[i], row_starts[i] + lengths[i]]
            of the score tensor.
    Returns:
        The topk indices tensor of shape (B, topk)
    """
    return torch.ops.sgl_kernel.fast_topk(score, lengths, topk, row_starts)


def fast_topk_transform_fused(
    score: torch.Tensor,
    lengths: torch.Tensor,
    page_table_size_1: torch.Tensor,  # NOTE: page size should be 1
    cu_seqlens_q: torch.Tensor,
    topk: int,
    row_starts: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Get the topk indices of the score tensor and then transform the topk indices
    to indices to the page table (page_size = 1)
    Args:
        score: The score tensor of shape (B, L). The score tensor is the logits
            between the query and the key whose layout is either ragged or paged.
            row_starts is only required when the key is ragged.
        lengths: The lengths tensor of shape (B)
        page_table_size_1: The page table tensor of shape (Batch, topk)
        cu_seqlens_q: The cumulative sequence lengths tensor of shape (Batch + 1)
        topk: The number of topk indices to get
        row_starts: The start index of each row in the score tensor of shape (B).
            For each row i, topk only applies to section [row_starts[i], row_starts[i] + lengths[i]]
            of the score tensor. It's only used for cases where the key is
            ragged, i.e. during extend and draft extend.
    Returns:
        The topk indices tensor of shape (B, topk)
    """
    return torch.ops.sgl_kernel.fast_topk_transform_fused(
        score, lengths, page_table_size_1, cu_seqlens_q, topk, row_starts
    )


def fast_topk_transform_ragged_fused(
    score: torch.Tensor,
    lengths: torch.Tensor,
    topk_indices_offset: torch.Tensor,  # ragged kv
    topk: int,
    row_starts: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Get the topk indices of the score tensor and then transform the topk indices to
    indices to ragged kv (non-paged). This function is only used for extend,
    not including draft extend.
    Args:
        score: The score tensor of shape (B, L). The score tensor is the logits
            between the query and the key which can be ragged or paged.
            row_starts is only required when the key is ragged.
        lengths: The lengths tensor of shape (B)
        topk_indices_offset: The offset of topk indices in ragged kv of shape (B)
        topk: The number of topk indices to get
        row_starts: The start index of each row in the score tensor of shape (B).
            For each row i, topk only applies to section [row_starts[i], row_starts[i] + lengths[i]]
            of the score tensor. It can be None if only the fast path is triggered,
            in the case of all values in lengths <= topk (not checked in the kernel,
            guaranteed by the caller).
    Returns:
        The topk indices tensor of shape (B, topk)
    """
    return torch.ops.sgl_kernel.fast_topk_transform_ragged_fused(
        score, lengths, topk_indices_offset, topk, row_starts
    )


def topk_transform(
    scores: torch.Tensor,
    seq_lens: torch.Tensor,
    page_tables: torch.Tensor,
    out_page_indices: torch.Tensor,
    page_size: int,
    out_raw_indices: Optional[torch.Tensor] = None,
) -> None:
    # Anything else goes to the op, which reports a bad page table clearly.
    if (
        isinstance(page_tables, torch.Tensor)
        and page_tables.dim() == 2
        and _use_fast_topk(scores, out_page_indices.shape[1])
    ):
        _write_selection(
            positions=_fast_topk_positions(scores, seq_lens, out_page_indices.shape[1]),
            page_tables=page_tables,
            page_size=page_size,
            out_pages=out_page_indices,
            out_raw=out_raw_indices,
        )
        return
    torch.ops.sgl_kernel.topk_transform(
        scores, seq_lens, page_tables, out_page_indices, page_size, out_raw_indices
    )


def topk_among_blocks(
    scores: torch.Tensor,
    lengths: torch.Tensor,
    blocks: Optional[torch.Tensor],
    topk: int,
    block_size: int = 1,
) -> torch.Tensor:
    """Top-``topk`` int32 positions of each row of ``scores`` among the columns of
    its ``blocks`` (``-1`` padded) below ``lengths``, unordered, ``-1`` past the
    finite candidates; any ``topk``. ``blocks=None`` takes the row's first
    ``lengths`` columns, i.e. ``fast_topk`` for any ``topk``."""
    return torch.ops.sgl_kernel.topk_among_blocks(
        scores,
        lengths,
        blocks,
        topk,
        block_size,
    )


def topk_transform_paged(
    scores: torch.Tensor,
    seq_lens: torch.Tensor,
    page_tables: Optional[torch.Tensor],
    out_page_indices: torch.Tensor,
    page_size: int,
    metadata: torch.Tensor,
) -> None:
    torch.ops.sgl_kernel.topk_transform_paged(
        scores, seq_lens, page_tables, out_page_indices, page_size, metadata
    )


def topk_transform_ragged(
    scores: torch.Tensor,
    seq_lens: torch.Tensor,
    out_indices: torch.Tensor,
    out_offsets: torch.Tensor,
    row_starts: Optional[torch.Tensor] = None,
) -> None:
    """
    Ragged (prefill) top-k: select inside a per-row window and rebase the
    selected positions onto the flattened KV.
    Args:
        scores: The score tensor of shape (B, L).
        seq_lens: The per-row window length of shape (B,).
        out_indices: The output tensor of shape (B, topk). topk is inferred
            from out_indices.size(1).
        out_offsets: Added to every selected position of shape (B,).
        row_starts: The start column of each row's window of shape (B).
            Defaults to 0 for every row when omitted.
    """
    if _use_fast_topk(scores, out_indices.shape[1]):
        _write_selection(
            positions=_fast_topk_positions(
                scores, seq_lens, out_indices.shape[1], row_starts
            ),
            offsets=out_offsets,
            out_raw=out_indices,
        )
        return
    torch.ops.sgl_kernel.topk_transform_ragged(
        scores, seq_lens, out_indices, out_offsets, row_starts
    )


def _use_fast_topk(scores: torch.Tensor, topk: int) -> bool:
    return (
        _dsa_topk_transform
        and topk in _FAST_TOPK_SIZES
        and scores.shape[0] > 0
        and scores.dtype == torch.float32
        and scores.is_contiguous()
    )


def _fast_topk_positions(
    scores: torch.Tensor,
    seq_lens: torch.Tensor,
    topk: int,
    row_starts: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """[rows, topk] int32 positions of each row's top-k relative to its start,
    unordered, -1 padded past a row shorter than topk."""
    lengths = seq_lens.reshape(-1).to(torch.int32).contiguous()
    return torch.ops.sgl_kernel.fast_topk(scores, lengths, topk, row_starts)


@triton.jit
def _write_selection_kernel(
    POSITIONS,
    PAGE_TABLE,
    OFFSETS,
    OUT_PAGES,
    OUT_RAW,
    PAGE_STRIDE,
    TOPK: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    WRITE_PAGES: tl.constexpr,
    HAS_OFFSETS: tl.constexpr,
    WRITE_RAW: tl.constexpr,
    TILE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * TILE + tl.arange(0, TILE)
    in_row = cols < TOPK
    position = tl.load(POSITIONS + row * TOPK + cols, in_row, -1)
    live = in_row & (position >= 0)
    if WRITE_PAGES:
        page = tl.load(PAGE_TABLE + row * PAGE_STRIDE + position // PAGE_SIZE, live, 0)
        slot = tl.where(live, page * PAGE_SIZE + position % PAGE_SIZE, -1)
        tl.store(OUT_PAGES + row * TOPK + cols, slot, in_row)
    if WRITE_RAW:
        raw = position
        if HAS_OFFSETS:
            raw = tl.where(live, position + tl.load(OFFSETS + row), -1)
        tl.store(OUT_RAW + row * TOPK + cols, raw, in_row)


def _write_selection(
    *,
    positions: torch.Tensor,
    page_tables: Optional[torch.Tensor] = None,
    page_size: int = 1,
    offsets: Optional[torch.Tensor] = None,
    out_pages: Optional[torch.Tensor] = None,
    out_raw: Optional[torch.Tensor] = None,
) -> None:
    """Writes fast_topk positions as topk_transform* do: pool slots through the
    row's page table into out_pages, and the positions (plus offsets) into out_raw;
    -1 stays -1."""
    rows, topk = positions.shape
    for out in (out_pages, out_raw):
        assert out is None or (out.is_contiguous() and out.shape == positions.shape)
    assert page_tables is None or page_tables.stride(1) == 1
    _write_selection_kernel[(rows, triton.cdiv(topk, 256))](
        positions,
        page_tables,
        offsets,
        out_pages,
        out_raw,
        page_tables.stride(0) if page_tables is not None else 0,
        topk,
        page_size,
        out_pages is not None,
        offsets is not None,
        out_raw is not None,
        256,
    )
