"""Python entry points for the QSA indexer scoring ops on XPU
(torch.ops.sgl_kernel.qsa_mqa_prefill / qsa_mqa_decode).

Each row scores its visible key columns as sum_h relu(q[row, h] . k[col]) /
score_scale (default sqrt(head_dim)); columns outside the row's range are
-inf.
"""

import math
from typing import Optional

import torch
from sgl_kernel.deepklox_flag import use_deepklox_api
from sgl_kernel.deepklox_utils import import_deepklox


def _qsa_mqa_prefill_legacy(
    q: torch.Tensor,
    k: torch.Tensor,
    row_starts: torch.Tensor,
    row_ends: torch.Tensor,
    score_scale: Optional[float] = None,
) -> torch.Tensor:
    return torch.ops.sgl_kernel.qsa_mqa_prefill(q, k, row_starts, row_ends, score_scale)


def _qsa_mqa_decode_legacy(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    context_lens: torch.Tensor,
    max_model_len: int,
    score_scale: Optional[float] = None,
) -> torch.Tensor:
    return torch.ops.sgl_kernel.qsa_mqa_decode(
        q, k_cache, page_table, context_lens, max_model_len, score_scale
    )


def _deepklox_qsa_mqa(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    row_to_req: torch.Tensor,
    visible: torch.Tensor,
    num_columns: int,
    score_scale: Optional[float],
) -> torch.Tensor:
    """deepklox's paged scoring, BF16 or FP8 by q's dtype. Columns at or past
    `visible` come back -inf."""
    deepklox = import_deepklox()
    # deepklox's FP8 op defaults to an unscaled score, its BF16 op to
    # sqrt(head_dim); the native ops use sqrt(head_dim) for both.
    divisor = score_scale or math.sqrt(q.shape[-1])
    if q.dtype == torch.float8_e4m3fn:
        rows = q.shape[0]
        # One query row per request, in order.
        query_start_loc = torch.searchsorted(
            row_to_req,
            torch.arange(
                page_table.shape[0] + 1, device=q.device, dtype=row_to_req.dtype
            ),
        ).to(torch.int32)
        logits = deepklox.qsa_mqa_paged_fp8(
            q, k_cache, page_table, query_start_loc, visible, rows, num_columns, divisor
        )
    else:
        logits = deepklox.qsa_mqa_paged(
            q, k_cache, page_table, row_to_req, visible, num_columns, divisor
        )
    columns = torch.arange(num_columns, device=q.device)
    return logits.masked_fill(columns >= visible.unsqueeze(1), float("-inf"))


def _qsa_mqa_prefill_deepklox(
    q: torch.Tensor,
    k: torch.Tensor,
    row_starts: torch.Tensor,
    row_ends: torch.Tensor,
    score_scale: Optional[float] = None,
) -> torch.Tensor:
    """Same contract as `_qsa_mqa_prefill_legacy`. The [columns, 1, dim] keys
    are scored as a single page; columns before row_starts are masked after."""
    rows, columns = q.shape[0], k.shape[0]
    if not rows or not columns:
        return torch.empty((rows, columns), dtype=torch.float32, device=q.device)
    logits = _deepklox_qsa_mqa(
        q,
        k.unsqueeze(0),
        torch.zeros((1, 1), dtype=torch.int32, device=q.device),
        torch.zeros(rows, dtype=torch.int32, device=q.device),
        row_ends,
        columns,
        score_scale,
    )
    column = torch.arange(columns, device=q.device)
    return logits.masked_fill(column < row_starts.unsqueeze(1), float("-inf"))


def _qsa_mqa_decode_deepklox(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    context_lens: torch.Tensor,
    max_model_len: int,
    score_scale: Optional[float] = None,
) -> torch.Tensor:
    """Same contract as `_qsa_mqa_decode_legacy`: row r reads page_table[r]
    and sees context_lens[r] columns."""
    rows = q.shape[0]
    if not rows or not max_model_len:
        return torch.empty((rows, max_model_len), dtype=torch.float32, device=q.device)
    return _deepklox_qsa_mqa(
        q,
        k_cache,
        page_table,
        torch.arange(rows, dtype=torch.int32, device=q.device),
        context_lens,
        max_model_len,
        score_scale,
    )


def qsa_mqa_prefill(*args, **kwargs) -> torch.Tensor:
    """QSA indexer scoring of q [rows, 4, 128] against non-paged keys
    k [columns, 1, 128], row r seeing columns [row_starts[r], row_ends[r]).
    Native kernel by default, deepklox's with `use_deepklox_api()`."""
    impl = _qsa_mqa_prefill_deepklox if use_deepklox_api() else _qsa_mqa_prefill_legacy
    return impl(*args, **kwargs)


def qsa_mqa_decode(*args, **kwargs) -> torch.Tensor:
    """QSA indexer scoring of q [rows, 4, 128] against the paged key cache
    [pages, page_size, 1, 128], returning [rows, max_model_len] logits.
    Native kernel by default, deepklox's with `use_deepklox_api()`."""
    impl = _qsa_mqa_decode_deepklox if use_deepklox_api() else _qsa_mqa_decode_legacy
    return impl(*args, **kwargs)
