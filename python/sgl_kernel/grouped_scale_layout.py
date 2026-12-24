"""Geometry of the grouped MoE GEMM's packed A-scale surface.

Expert ``e`` owns one block of ``round_up(m_e, row_align)`` rows x ``scale_k``
entries, K-major: (row j, k) sits at ``j + k * round_up(m_e, row_align)``. Blocks
are back to back and each block's size is rounded up to ``align_elems`` entries,
so every block starts ``base_align_bytes`` aligned. Padding entries are zero.

Must match the GEMM's reader; a mismatch is silent (the kernel reads the next
expert's scales).
"""

from __future__ import annotations

from typing import NamedTuple, Optional

import torch


class AScaleLayout(NamedTuple):
    row_align: int
    base_align_bytes: int

    def align_elems(self, element_size: int) -> int:
        return max(1, self.base_align_bytes // element_size)


CURRENT_LAYOUT = AScaleLayout(row_align=4, base_align_bytes=64)


def a_scale_layout() -> AScaleLayout:
    return CURRENT_LAYOUT


def _round_up(value, alignment: int):
    return (value + alignment - 1) // alignment * alignment


def scale_a_rows(m, layout: Optional[AScaleLayout] = None):
    """Leading dimension of an expert's block: ``m`` rounded up to the row
    alignment. Works on ints and int tensors."""
    layout = layout or a_scale_layout()
    return _round_up(m, layout.row_align)


def scale_a_block_elems(
    m, scale_k: int, element_size: int, layout: Optional[AScaleLayout] = None
):
    """Entries of one expert's block. Works on ints and
    int tensors."""
    layout = layout or a_scale_layout()
    return _round_up(
        scale_a_rows(m, layout) * scale_k, layout.align_elems(element_size)
    )


def scale_a_max_elems(
    total_m: int,
    num_experts: int,
    scale_k: int,
    element_size: int,
    layout: Optional[AScaleLayout] = None,
) -> int:
    """Entries of a surface that fits any counts summing to at most ``total_m``,
    so allocation never depends on the device counts."""
    layout = layout or a_scale_layout()
    align = layout.align_elems(element_size)
    n = (total_m + (layout.row_align - 1) * num_experts) * scale_k
    return (n + (align - 1) * num_experts) // align * align


def pack_single_expert_a_scales(
    a_scale: torch.Tensor, layout: Optional[AScaleLayout] = None
) -> torch.Tensor:
    """Row-major ``[m, scale_k]`` scales (1- or 4-byte) as the one-expert A surface
    ``[1, scale_a_block_elems(m)]``."""
    if not (a_scale.dim() == 2):
        raise ValueError(f"expected a_scale.dim() == 2, got {a_scale.shape}")
    layout = layout or a_scale_layout()
    m, scale_k = a_scale.shape
    store = a_scale.view(torch.uint8) if a_scale.element_size() == 1 else a_scale
    rows = scale_a_rows(m, layout)
    surface = torch.zeros(
        scale_a_block_elems(m, scale_k, store.element_size(), layout),
        dtype=store.dtype,
        device=a_scale.device,
    )
    surface[: rows * scale_k].view(scale_k, rows)[:, :m] = store.t()
    return surface.view(a_scale.dtype).unsqueeze(0)


# Per-tensor FP8 stores each row's scale twice.
_TENSOR_SCALE_K = 2


def pack_grouped_a_scales(
    a_scale: torch.Tensor,
    m_counts: torch.Tensor,
    layout: Optional[AScaleLayout] = None,
) -> torch.Tensor:
    """Pack expert-grouped A scales into the grouped MoE GEMM's A-scale surface.

    ``a_scale`` is ``[rows, scale_k]`` (group-scaled kinds) or ``[rows]``
    (per-tensor FP8, stored twice per row), rows grouped by expert in
    ``m_counts`` order. The surface has ``scale_a_max_elems`` entries, so its size
    does not depend on the device counts. Returns ``[1, len]`` for group scales
    and ``[len]`` for per-tensor scales; the rank tells the GEMM the kind.
    """
    # Torch reference implementation.
    # TODO: will be optimized with kernel libs.
    if a_scale.dim() not in (1, 2):
        raise ValueError(f"expected a_scale.dim() in (1, 2), got {a_scale.dim()}")
    if not (
        m_counts.dim() == 1
        and m_counts.numel() > 0
        and m_counts.dtype in (torch.int32, torch.int64)
    ):
        raise ValueError(
            "expected a non-empty 1-D int32 / int64 m_counts, got "
            f"{(m_counts.dtype, tuple(m_counts.shape))}"
        )
    per_tensor = a_scale.dim() == 1
    rows = a_scale.shape[0]
    scale_k = _TENSOR_SCALE_K if per_tensor else a_scale.shape[1]
    num_experts = m_counts.numel()
    layout = layout or a_scale_layout()
    element_size = a_scale.element_size()
    surface_len = scale_a_max_elems(rows, num_experts, scale_k, element_size, layout)
    if per_tensor:
        a_scale = a_scale.unsqueeze(1).expand(-1, _TENSOR_SCALE_K)
    store = a_scale.view(torch.uint8) if element_size == 1 else a_scale
    device = a_scale.device
    if not rows:
        surface = torch.zeros(surface_len, dtype=store.dtype, device=device)
    else:
        # Gather each surface entry from its (expert, row, k) source.
        counts = m_counts.to(device=device, dtype=torch.int64)
        padded = scale_a_rows(counts, layout)
        block = scale_a_block_elems(counts, scale_k, element_size, layout)
        block_end = torch.cumsum(block, 0)
        pos = torch.arange(surface_len, device=device)
        # Empty experts own no entries; positions past the last block are padding.
        expert = torch.searchsorted(block_end, pos, right=True)
        e = expert.clamp(max=num_experts - 1)
        local = pos - (block_end - block).index_select(0, e)
        stride = padded.index_select(0, e).clamp(min=1)
        k, j = local // stride, local % stride
        valid = (expert < num_experts) & (j < counts.index_select(0, e)) & (k < scale_k)
        row = (torch.cumsum(counts, 0) - counts).index_select(0, e) + j
        src = row.clamp(max=rows - 1) * scale_k + k.clamp(max=scale_k - 1)
        surface = store.contiguous().reshape(-1).index_select(0, src)
        surface = torch.where(valid, surface, torch.zeros_like(surface))
    surface = surface.view(a_scale.dtype)
    return surface if per_tensor else surface.unsqueeze(0)
