from typing import Optional

import torch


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
    torch.ops.sgl_kernel.topk_transform_ragged(
        scores, seq_lens, out_indices, out_offsets, row_starts
    )
