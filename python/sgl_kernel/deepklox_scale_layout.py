"""Geometry of deepklox ``moe_gemm``'s packed A-scale surface.

Expert ``e`` owns one block of ``round_up(m_e, row_align)`` rows x ``scale_k``
entries, K-major: (row j, k) sits at ``j + k * round_up(m_e, row_align)``. Blocks
are back to back and each block's size is rounded up to ``align_elems`` entries,
so every block starts ``base_align_bytes`` aligned. Padding entries are zero.

Must match ``deepklox::moe::ScaleABlock`` (csrc/.../moe_scale_layout.hpp) and
``deepklox/moe_scales.py``; a mismatch is silent (the kernel reads the next
expert's scales). Two layouts exist:

- current (deepklox #847 and later): rows padded to 4, blocks 64-byte aligned;
- legacy (before #847): rows padded to 64, no extra block alignment.

The layout is read once from the installed deepklox (``XE3_SCALE_ALIGN_A`` exists
from #847 on); without deepklox the current layout is assumed.

TODO: the legacy layout only bridges images that still ship a pre-#847 deepklox
(e.g. dev311). Remove ``LEGACY_LAYOUT`` and its branches once every supported image
has deepklox #847 or later; it is not meant to be kept.
"""

from __future__ import annotations

import functools
import logging
from typing import NamedTuple, Optional

import torch

logger = logging.getLogger(__name__)


class DeepkloxAScaleLayout(NamedTuple):
    row_align: int
    base_align_bytes: int
    legacy: bool

    def align_elems(self, element_size: int) -> int:
        return max(1, self.base_align_bytes // element_size)


# deepklox::moe::kScaleAlignA / kScaleBaseAlignBytes (deepklox #847).
CURRENT_LAYOUT = DeepkloxAScaleLayout(row_align=4, base_align_bytes=64, legacy=False)
# deepklox::moe::kScaleAlign rows per expert, before #847.
# TODO: remove with pre-#847 deepklox support (see the module docstring).
LEGACY_LAYOUT = DeepkloxAScaleLayout(row_align=64, base_align_bytes=1, legacy=True)

_override: Optional[DeepkloxAScaleLayout] = None


@functools.lru_cache(maxsize=1)
def _detect_layout() -> DeepkloxAScaleLayout:
    try:
        from deepklox import moe_scales
    except ImportError:  # no deepklox (CPU tests): nothing reads the surface
        return CURRENT_LAYOUT
    except Exception as e:  # deepklox installed but broken: say which layout is used
        logger.warning(
            "deepklox.moe_scales failed to import (%r); assuming the current "
            "moe_gemm A-scale layout %s",
            e,
            CURRENT_LAYOUT,
        )
        return CURRENT_LAYOUT
    row_align = getattr(moe_scales, "XE3_SCALE_ALIGN_A", None)
    if row_align is None:
        # TODO: remove with pre-#847 deepklox support (see the module docstring).
        logger.warning(
            "deepklox predates #847 (no XE3_SCALE_ALIGN_A): packing moe_gemm A "
            "scales in the legacy 64-row layout; this fallback will be removed"
        )
        return LEGACY_LAYOUT
    return DeepkloxAScaleLayout(
        row_align=int(row_align),
        # #847 added XE3_SCALE_BASE_ALIGN_BYTES together with XE3_SCALE_ALIGN_A.
        base_align_bytes=int(moe_scales.XE3_SCALE_BASE_ALIGN_BYTES),
        legacy=False,
    )


def deepklox_a_scale_layout() -> DeepkloxAScaleLayout:
    return _override if _override is not None else _detect_layout()


def set_deepklox_a_scale_layout(layout: Optional[DeepkloxAScaleLayout]) -> None:
    """Force a layout (tests, or a deepklox build the detection gets wrong);
    ``None`` goes back to detecting it from the installed deepklox."""
    global _override
    _override = layout


def _round_up(value, alignment: int):
    return (value + alignment - 1) // alignment * alignment


def scale_a_rows(m, layout: Optional[DeepkloxAScaleLayout] = None):
    """Leading dimension of an expert's block: ``m`` rounded up to the row
    alignment. Works on ints and int tensors."""
    layout = layout or deepklox_a_scale_layout()
    return _round_up(m, layout.row_align)


def scale_a_block_elems(
    m, scale_k: int, element_size: int, layout: Optional[DeepkloxAScaleLayout] = None
):
    """Entries of one expert's block (``ScaleABlock::elems``). Works on ints and
    int tensors."""
    layout = layout or deepklox_a_scale_layout()
    return _round_up(
        scale_a_rows(m, layout) * scale_k, layout.align_elems(element_size)
    )


def scale_a_max_elems(
    total_m: int,
    num_experts: int,
    scale_k: int,
    element_size: int,
    layout: Optional[DeepkloxAScaleLayout] = None,
) -> int:
    """Entries of a surface that fits any counts summing to at most ``total_m``
    (``ScaleABlock::max_elems``); moe_gemm accepts this size for dynamic M and
    for ``uniform_m``, so allocation never depends on the device counts."""
    layout = layout or deepklox_a_scale_layout()
    if layout.legacy:  # TODO: remove with pre-#847 deepklox support
        # Pre-#847 moe_gemm wants a multiple of 64 * scale_k rows, at most rows + 63 E.
        rows = (total_m + (layout.row_align - 1) * num_experts) // layout.row_align
        return rows * layout.row_align * scale_k
    align = layout.align_elems(element_size)
    n = (total_m + (layout.row_align - 1) * num_experts) * scale_k
    return (n + (align - 1) * num_experts) // align * align


def pack_single_expert_a_scales(
    a_scale: torch.Tensor, layout: Optional[DeepkloxAScaleLayout] = None
) -> torch.Tensor:
    """Row-major ``[m, scale_k]`` scales (1- or 4-byte) as the one-expert A surface
    ``[1, scale_a_block_elems(m)]`` that ``moe_gemm(..., uniform_m=m)`` takes."""
    assert a_scale.dim() == 2, a_scale.shape
    layout = layout or deepklox_a_scale_layout()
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


# DeepKlox per-tensor FP8 stores each row's scale twice (cutlass::moe::kTensorScaleK).
_TENSOR_SCALE_K = 2


def deepklox_pack_a_scales(
    a_scale: torch.Tensor,
    m_counts: torch.Tensor,
    layout: Optional[DeepkloxAScaleLayout] = None,
) -> torch.Tensor:
    """Pack expert-grouped A scales into deepklox ``moe_gemm``'s A-scale surface.

    ``a_scale`` is ``[rows, scale_k]`` (group-scaled kinds) or ``[rows]``
    (per-tensor FP8, stored twice per row), rows grouped by expert in
    ``m_counts`` order. The surface has ``scale_a_max_elems`` entries, so its size
    does not depend on the device counts. Returns ``[1, len]`` for group scales
    and ``[len]`` for per-tensor scales; the rank tells ``moe_gemm`` the kind.
    """
    # TODO(deepklox): torch reference; will be replaced by the one-launch
    # deepklox_pack_a_scales kernel together with the DeepKlox MoE backend.
    per_tensor = a_scale.dim() == 1
    rows = a_scale.shape[0]
    scale_k = _TENSOR_SCALE_K if per_tensor else a_scale.shape[1]
    num_experts = m_counts.numel()
    layout = layout or deepklox_a_scale_layout()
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
