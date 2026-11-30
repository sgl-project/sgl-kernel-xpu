"""Intel XPU kernels for GGUF quantized weights (Q8_0, Q4_K, Q5_K, Q6_K).

A raw GGUF matrix [N, blocks * block_bytes] (uint8) is prepared once on the
device into planes that keep every byte of the blocks, so the prepared weight is
exactly as large as the GGUF one:

    Q8_0  weights int8 [N, K], scales fp16 [N, K/32]
    Q4_K  low uint8 [N, K/2], meta uint8 [N, K/16]
    Q5_K  low uint8 [N, K/2], meta uint8 [N, K/16], high uint8 [N, K/8]
    Q6_K  low uint8 [N, K/2], scales int8 [N, K/16], high uint8 [N, K/4],
          d fp16 [N, K/256]

The prepared planes are read by
- gguf_<type>_dequantize: expands them into a dense weight [N, K], for a dense
  GEMM at large M (each plane may also be split-K slices [S, N, K/S/..], K/S a
  multiple of the block);
- gguf_<type>_gemv: multiplies one activation row [1, K] (decode; split-K slices
  as for dequantize);
- gguf_<type>_grouped_mm: the MoE grouped GEMM, every plane [E, N, ..] (prepare
  all experts' raw rows [E * N, ..] at once and view each plane as [E, N, ..]).
  The activation rows of expert e follow those of experts < e, and
  rows_per_expert (int32, on the device) must sum to the activation row count --
  not checked, as that would need a device sync.
"""

from __future__ import annotations

from typing import NamedTuple

import torch


class _Plane(NamedTuple):
    name: str
    dtype: torch.dtype
    div: int  # K values per element


class _Format(NamedTuple):
    block_bytes: int
    block_values: int
    planes: tuple[_Plane, ...]


_FORMATS = {
    "q8_0": _Format(
        34, 32, (_Plane("weights", torch.int8, 1), _Plane("scales", torch.float16, 32))
    ),
    "q4_k": _Format(
        144, 256, (_Plane("low", torch.uint8, 2), _Plane("meta", torch.uint8, 16))
    ),
    "q5_k": _Format(
        176,
        256,
        (
            _Plane("low", torch.uint8, 2),
            _Plane("meta", torch.uint8, 16),
            _Plane("high", torch.uint8, 8),
        ),
    ),
    "q6_k": _Format(
        210,
        256,
        (
            _Plane("low", torch.uint8, 2),
            _Plane("scales", torch.int8, 16),
            _Plane("high", torch.uint8, 4),
            _Plane("d", torch.float16, 256),
        ),
    ),
}

Q8_0_BLOCK_BYTES = _FORMATS["q8_0"].block_bytes
Q4_K_BLOCK_BYTES = _FORMATS["q4_k"].block_bytes
Q5_K_BLOCK_BYTES = _FORMATS["q5_k"].block_bytes
Q6_K_BLOCK_BYTES = _FORMATS["q6_k"].block_bytes


def _prepare(fmt: str, raw_qweight: torch.Tensor) -> tuple[torch.Tensor, ...]:
    spec = _FORMATS[fmt]
    if raw_qweight.dtype != torch.uint8:
        raise TypeError(f"raw_qweight must be uint8, got {raw_qweight.dtype}")
    if raw_qweight.ndim != 2 or raw_qweight.shape[0] == 0:
        raise ValueError(
            "raw_qweight must be a non-empty rank-2 [N, blocks * block_bytes]"
        )
    if raw_qweight.shape[1] == 0 or raw_qweight.shape[1] % spec.block_bytes:
        raise ValueError(
            f"raw_qweight width must be a non-zero multiple of {spec.block_bytes}, "
            f"got {raw_qweight.shape[1]}"
        )
    rows = raw_qweight.shape[0]
    k = raw_qweight.shape[1] // spec.block_bytes * spec.block_values
    planes = tuple(
        torch.empty(
            (rows, k // plane.div), dtype=plane.dtype, device=raw_qweight.device
        )
        for plane in spec.planes
    )
    getattr(torch.ops.sgl_kernel, f"gguf_{fmt}_prepare")(raw_qweight, *planes)
    return planes


def _gemv(
    fmt: str, activations: torch.Tensor, planes: tuple[torch.Tensor, ...]
) -> torch.Tensor:
    if activations.ndim != 2 or activations.shape[0] != 1:
        raise ValueError("activations must be [1, K]")
    if planes[0].ndim not in (2, 3):
        raise ValueError("prepared planes must be [N, ..] or split-K [S, N, ..]")
    output = torch.empty(
        (1, planes[0].shape[-2]), dtype=activations.dtype, device=activations.device
    )
    getattr(torch.ops.sgl_kernel, f"gguf_{fmt}_gemv")(output, activations, *planes)
    return output


def _grouped_mm(
    fmt: str,
    activations: torch.Tensor,
    planes: tuple[torch.Tensor, ...],
    rows_per_expert: torch.Tensor,
) -> torch.Tensor:
    if activations.ndim != 2:
        raise ValueError("activations must be rank 2 [total_m, K]")
    if planes[0].ndim != 3:
        raise ValueError("prepared planes must be rank 3 [E, N, ..]")
    output = torch.empty(
        (activations.shape[0], planes[0].shape[1]),
        dtype=activations.dtype,
        device=activations.device,
    )
    getattr(torch.ops.sgl_kernel, f"gguf_{fmt}_grouped_mm")(
        output, activations, *planes, rows_per_expert, planes[0].shape[0]
    )
    return output


def _dequantize(
    fmt: str, planes: tuple[torch.Tensor, ...], dtype: torch.dtype
) -> torch.Tensor:
    first = planes[0]
    if first.ndim not in (2, 3):
        raise ValueError("prepared planes must be [N, ..] or split-K [S, N, ..]")
    slices = first.shape[0] if first.ndim == 3 else 1
    k = first.shape[-1] * _FORMATS[fmt].planes[0].div * slices
    output = torch.empty((first.shape[-2], k), dtype=dtype, device=first.device)
    getattr(torch.ops.sgl_kernel, f"gguf_{fmt}_dequantize")(output, *planes)
    return output


# Q8_0


def gguf_q8_0_prepare(raw_qweight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Prepare raw Q8_0 blocks [N, blocks * 34] -> (weights int8 [N, K], scales fp16 [N, K/32])."""
    return _prepare("q8_0", raw_qweight)


def gguf_q8_0_gemv(
    activations: torch.Tensor, weights: torch.Tensor, scales: torch.Tensor
) -> torch.Tensor:
    """[1, K] x prepared Q8_0 [N, K] -> [1, N]."""
    return _gemv("q8_0", activations, (weights, scales))


def gguf_q8_0_grouped_mm(
    activations: torch.Tensor,
    weights: torch.Tensor,
    scales: torch.Tensor,
    rows_per_expert: torch.Tensor,
) -> torch.Tensor:
    """Grouped [total_m, K] x prepared Q8_0 experts [E, N, ..] -> [total_m, N]."""
    return _grouped_mm("q8_0", activations, (weights, scales), rows_per_expert)


def gguf_q8_0_dequantize(
    weights: torch.Tensor, scales: torch.Tensor, dtype: torch.dtype = torch.float16
) -> torch.Tensor:
    """Expand prepared Q8_0 into a dense [N, K] weight."""
    return _dequantize("q8_0", (weights, scales), dtype)


# Q4_K


def gguf_q4_k_prepare(raw_qweight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Prepare raw Q4_K blocks [N, blocks * 144] -> (low [N, K/2], meta [N, K/16])."""
    return _prepare("q4_k", raw_qweight)


def gguf_q4_k_gemv(
    activations: torch.Tensor, low: torch.Tensor, meta: torch.Tensor
) -> torch.Tensor:
    """[1, K] x prepared Q4_K [N, K] -> [1, N]."""
    return _gemv("q4_k", activations, (low, meta))


def gguf_q4_k_grouped_mm(
    activations: torch.Tensor,
    low: torch.Tensor,
    meta: torch.Tensor,
    rows_per_expert: torch.Tensor,
) -> torch.Tensor:
    """Grouped [total_m, K] x prepared Q4_K experts [E, N, ..] -> [total_m, N]."""
    return _grouped_mm("q4_k", activations, (low, meta), rows_per_expert)


def gguf_q4_k_dequantize(
    low: torch.Tensor, meta: torch.Tensor, dtype: torch.dtype = torch.float16
) -> torch.Tensor:
    """Expand prepared Q4_K into a dense [N, K] weight."""
    return _dequantize("q4_k", (low, meta), dtype)


# Q5_K


def gguf_q5_k_prepare(
    raw_qweight: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Prepare raw Q5_K blocks [N, blocks * 176] -> (low [N, K/2], meta [N, K/16], high [N, K/8])."""
    return _prepare("q5_k", raw_qweight)


def gguf_q5_k_gemv(
    activations: torch.Tensor, low: torch.Tensor, meta: torch.Tensor, high: torch.Tensor
) -> torch.Tensor:
    """[1, K] x prepared Q5_K [N, K] -> [1, N]."""
    return _gemv("q5_k", activations, (low, meta, high))


def gguf_q5_k_grouped_mm(
    activations: torch.Tensor,
    low: torch.Tensor,
    meta: torch.Tensor,
    high: torch.Tensor,
    rows_per_expert: torch.Tensor,
) -> torch.Tensor:
    """Grouped [total_m, K] x prepared Q5_K experts [E, N, ..] -> [total_m, N]."""
    return _grouped_mm("q5_k", activations, (low, meta, high), rows_per_expert)


def gguf_q5_k_dequantize(
    low: torch.Tensor,
    meta: torch.Tensor,
    high: torch.Tensor,
    dtype: torch.dtype = torch.float16,
) -> torch.Tensor:
    """Expand prepared Q5_K into a dense [N, K] weight."""
    return _dequantize("q5_k", (low, meta, high), dtype)


# Q6_K


def gguf_q6_k_prepare(
    raw_qweight: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Prepare raw Q6_K blocks [N, blocks * 210] ->
    (low [N, K/2], scales int8 [N, K/16], high [N, K/4], d fp16 [N, K/256])."""
    return _prepare("q6_k", raw_qweight)


def gguf_q6_k_gemv(
    activations: torch.Tensor,
    low: torch.Tensor,
    scales: torch.Tensor,
    high: torch.Tensor,
    d: torch.Tensor,
) -> torch.Tensor:
    """[1, K] x prepared Q6_K [N, K] -> [1, N]."""
    return _gemv("q6_k", activations, (low, scales, high, d))


def gguf_q6_k_grouped_mm(
    activations: torch.Tensor,
    low: torch.Tensor,
    scales: torch.Tensor,
    high: torch.Tensor,
    d: torch.Tensor,
    rows_per_expert: torch.Tensor,
) -> torch.Tensor:
    """Grouped [total_m, K] x prepared Q6_K experts [E, N, ..] -> [total_m, N]."""
    return _grouped_mm("q6_k", activations, (low, scales, high, d), rows_per_expert)


def gguf_q6_k_dequantize(
    low: torch.Tensor,
    scales: torch.Tensor,
    high: torch.Tensor,
    d: torch.Tensor,
    dtype: torch.dtype = torch.float16,
) -> torch.Tensor:
    """Expand prepared Q6_K into a dense [N, K] weight."""
    return _dequantize("q6_k", (low, scales, high, d), dtype)


__all__ = [
    "Q8_0_BLOCK_BYTES",
    "Q4_K_BLOCK_BYTES",
    "Q5_K_BLOCK_BYTES",
    "Q6_K_BLOCK_BYTES",
    "gguf_q8_0_prepare",
    "gguf_q8_0_gemv",
    "gguf_q8_0_grouped_mm",
    "gguf_q8_0_dequantize",
    "gguf_q4_k_prepare",
    "gguf_q4_k_gemv",
    "gguf_q4_k_grouped_mm",
    "gguf_q4_k_dequantize",
    "gguf_q5_k_prepare",
    "gguf_q5_k_gemv",
    "gguf_q5_k_grouped_mm",
    "gguf_q5_k_dequantize",
    "gguf_q6_k_prepare",
    "gguf_q6_k_gemv",
    "gguf_q6_k_grouped_mm",
    "gguf_q6_k_dequantize",
]
