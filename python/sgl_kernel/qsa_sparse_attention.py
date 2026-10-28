"""Python entry point for QSA sparse attention on XPU."""

from typing import Optional

import torch
from sgl_kernel.deepklox_flag import use_deepklox_api
from sgl_kernel.deepklox_utils import import_deepklox


def _qsa_sparse_attention_legacy(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    token_slots: torch.Tensor,
    softmax_scale: Optional[float] = None,
) -> torch.Tensor:
    return torch.ops.sgl_kernel.qsa_sparse_attention(
        q, k_cache, v_cache, token_slots, softmax_scale
    )


def _qsa_sparse_attention_deepklox(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    token_slots: torch.Tensor,
    softmax_scale: Optional[float] = None,
) -> torch.Tensor:
    """Same contract as `_qsa_sparse_attention_legacy`, on deepklox's
    qsa_sparse_paged_attention.

    deepklox addresses a paged cache through logical indices and a block
    table. Viewing the [slots, kv_heads, dim] cache as one page with block
    table [[0]] makes every logical index the physical slot itself, and -1
    pads a row in both APIs.
    """
    if token_slots.shape[1] == 0:
        return torch.zeros_like(q)
    rows = q.shape[0]
    return import_deepklox().qsa_sparse_paged_attention(
        q,
        k_cache.unsqueeze(0),
        v_cache.unsqueeze(0),
        token_slots,
        torch.zeros((1, 1), dtype=torch.int32, device=q.device),
        torch.zeros(rows, dtype=torch.int32, device=q.device),
        sm_scale=softmax_scale or None,
    )


def qsa_sparse_attention(*args, **kwargs) -> torch.Tensor:
    """Apply sparse attention over physical K/V cache slots. Native kernel by
    default, deepklox's with `use_deepklox_api()`."""
    impl = (
        _qsa_sparse_attention_deepklox
        if use_deepklox_api()
        else _qsa_sparse_attention_legacy
    )
    return impl(*args, **kwargs)
