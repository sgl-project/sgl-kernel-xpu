"""Intel XPU kernels for GGUF quantized weights (Q8_0, Q4_K, Q5_K, Q6_K).

A raw GGUF matrix [N, blocks * block_bytes] (uint8) is prepared once on the
device into planes that keep every byte of the blocks, so the prepared weight is
exactly as large as the GGUF one:

    Q8_0  weights int8 [N, K], scales fp16 [N, K/32]
    Q4_K  low uint8 [N, K/2], meta uint8 [N, K/16]
    Q5_K  low uint8 [N, K/2], meta uint8 [N, K/16], high uint8 [N, K/8]
    Q6_K  low uint8 [N, K/2], scales int8 [N, K/16], high uint8 [N, K/4],
          d fp16 [N, K/256]

gguf_<type>_prepare returns a PreparedWeight: the planes with the format and the
logical shape [N, K] of the weight. The prepared planes are read by
- gguf_<type>_dequantize: expands them into a dense weight [N, K], for a dense
  GEMM at large M. Each plane may also be split-K slices [S, N, K/S/..], K/S a
  multiple of the block, where slice s holds values s*K/S .. (s+1)*K/S - 1 of
  every row: plane.view(N, S, -1).transpose(0, 1).contiguous(), not
  plane.view(S, N, -1). Pass weight._replace(planes=...); N and K stay the same.
- gguf_<type>_gemv: input [1, K] (FP16/BF16, 16-byte aligned) @ W.T -> [1, N]
  of the input's dtype, decoding and accumulating in FP32; for decode (M = 1).
  It reads split-K slices like dequantize.
- gguf_<type>_grouped_mm: the grouped GEMM of MoE experts (Xe2 builds). Prepare
  the E experts' raw rows [E * N, ..] as one weight; rows_per_expert (int32 [E],
  on the device) splits input [total_m, K] (FP16/BF16) into each expert's rows,
  in expert order, and the output [total_m, N] row of an input row is that row @
  W_e.T, decoding the weight to the input's dtype and accumulating in FP32. The
  counts are read on the device, and each is clamped independently against the
  remaining rows: a negative count is 0, and a sum above total_m truncates the
  later experts (the expert that crosses total_m keeps the rows left, the ones
  after it get none). Output rows past the sum of the clamped counts are not
  written (the returned tensor is allocated with torch.empty, so they hold
  unspecified values). N must be a multiple of 8, and of 32 with several
  experts. With FP16 input, the K-quants also round each group's scale and
  minimum to FP16, so the GGUF block scales must keep them finite: |d|, |dmin| <=
  1039 for Q4_K and Q5_K, |d| <= 511.75 for Q6_K, the largest FP16 values whose
  product with the largest scale code (63, -128) is at most 65504 (real GGUF
  weights are orders of magnitude below). Past that bound the output can hold
  inf or NaN where the exact result is finite.

Every plane must be 64-byte aligned. The prepare functions allocate the planes
with torch.empty, which gives such tensors; a view at an offset into one may not
be, so shard or stack before preparing, or .clone() a view.

The ops reject a tensor they write that aliases another tensor of the call;
planes that are only read may overlap. Keeping a prepared plane unchanged while
an op reads it (for example, not preparing into it again) is the caller's job.

The ops check all their preconditions themselves, except the values in the
planes (the FP16 scale bound above), and are the contract; they can be called
directly through torch.ops.sgl_kernel. The Python wrappers check only
raw_qweight before sizing the planes from it, and the PreparedWeight fields,
which the ops do not see.
"""

from __future__ import annotations

from typing import NamedTuple

import torch


class PreparedWeight(NamedTuple):
    """The prepared planes of a GGUF weight, as returned by gguf_<type>_prepare."""

    fmt: str  # "q8_0", "q4_k", "q5_k" or "q6_k"
    planes: tuple[torch.Tensor, ...]
    n: int  # rows of the dense weight
    k: int  # values per row of the dense weight, over all split-K slices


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


def _prepare(fmt: str, raw_qweight: torch.Tensor) -> PreparedWeight:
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
    return PreparedWeight(fmt, planes, rows, k)


def _check_weight(fmt: str, op: str, weight: PreparedWeight) -> None:
    """Check the PreparedWeight fields, which the ops do not see, against its planes."""
    if not isinstance(weight, PreparedWeight):
        raise TypeError(
            f"gguf_{fmt}_{op} takes the PreparedWeight returned by "
            f"gguf_{fmt}_prepare, got {type(weight).__name__}"
        )
    if weight.fmt != fmt:
        raise ValueError(f"expected a {fmt} weight, got {weight.fmt}")
    spec = _FORMATS[fmt]
    if len(weight.planes) != len(spec.planes):
        raise ValueError(f"a {fmt} weight has {len(spec.planes)} planes")
    first = weight.planes[0]
    if first.ndim not in (2, 3):
        raise ValueError("prepared planes must be [N, ..] or split-K [S, N, ..]")
    slices = first.shape[0] if first.ndim == 3 else 1
    if (first.shape[-2], first.shape[-1] * spec.planes[0].div * slices) != (
        weight.n,
        weight.k,
    ):
        raise ValueError(
            f"the planes hold a [{first.shape[-2]}, "
            f"{first.shape[-1] * spec.planes[0].div * slices}] weight, "
            f"not [{weight.n}, {weight.k}]"
        )


def _dequantize(fmt: str, weight: PreparedWeight, dtype: torch.dtype) -> torch.Tensor:
    _check_weight(fmt, "dequantize", weight)
    output = torch.empty(
        (weight.n, weight.k), dtype=dtype, device=weight.planes[0].device
    )
    getattr(torch.ops.sgl_kernel, f"gguf_{fmt}_dequantize")(output, *weight.planes)
    return output


def _gemv(fmt: str, input: torch.Tensor, weight: PreparedWeight) -> torch.Tensor:
    _check_weight(fmt, "gemv", weight)
    output = torch.empty((1, weight.n), dtype=input.dtype, device=input.device)
    getattr(torch.ops.sgl_kernel, f"gguf_{fmt}_gemv")(output, input, *weight.planes)
    return output


def _grouped_mm(
    fmt: str, input: torch.Tensor, weight: PreparedWeight, rows_per_expert: torch.Tensor
) -> torch.Tensor:
    _check_weight(fmt, "grouped_mm", weight)
    if weight.planes[0].ndim != 2:
        raise ValueError("grouped_mm takes a weight without split-K slices")
    experts = rows_per_expert.numel()
    if experts == 0 or weight.n % experts:
        raise ValueError(
            f"the weight's {weight.n} rows do not split into {experts} experts"
        )
    n = weight.n // experts
    planes = tuple(plane.view(experts, n, -1) for plane in weight.planes)
    output = torch.empty((input.shape[0], n), dtype=input.dtype, device=input.device)
    getattr(torch.ops.sgl_kernel, f"gguf_{fmt}_grouped_mm")(
        output, input, *planes, rows_per_expert
    )
    return output


# Q8_0


def gguf_q8_0_prepare(raw_qweight: torch.Tensor) -> PreparedWeight:
    """Prepare raw Q8_0 blocks [N, blocks * 34] -> planes (weights int8 [N, K], scales fp16 [N, K/32])."""
    return _prepare("q8_0", raw_qweight)


def gguf_q8_0_dequantize(weight: PreparedWeight, dtype: torch.dtype) -> torch.Tensor:
    """Expand a prepared Q8_0 weight into a dense [N, K] weight."""
    return _dequantize("q8_0", weight, dtype)


def gguf_q8_0_gemv(input: torch.Tensor, weight: PreparedWeight) -> torch.Tensor:
    """input [1, K] @ W.T for a prepared Q8_0 weight W [N, K] -> [1, N] of input's dtype."""
    return _gemv("q8_0", input, weight)


def gguf_q8_0_grouped_mm(
    input: torch.Tensor, weight: PreparedWeight, rows_per_expert: torch.Tensor
) -> torch.Tensor:
    """Grouped input [total_m, K] @ W_e.T for prepared Q8_0 experts W [E * N, K] -> [total_m, N]."""
    return _grouped_mm("q8_0", input, weight, rows_per_expert)


# Q4_K


def gguf_q4_k_prepare(raw_qweight: torch.Tensor) -> PreparedWeight:
    """Prepare raw Q4_K blocks [N, blocks * 144] -> planes (low [N, K/2], meta [N, K/16])."""
    return _prepare("q4_k", raw_qweight)


def gguf_q4_k_dequantize(weight: PreparedWeight, dtype: torch.dtype) -> torch.Tensor:
    """Expand a prepared Q4_K weight into a dense [N, K] weight."""
    return _dequantize("q4_k", weight, dtype)


def gguf_q4_k_gemv(input: torch.Tensor, weight: PreparedWeight) -> torch.Tensor:
    """input [1, K] @ W.T for a prepared Q4_K weight W [N, K] -> [1, N] of input's dtype."""
    return _gemv("q4_k", input, weight)


def gguf_q4_k_grouped_mm(
    input: torch.Tensor, weight: PreparedWeight, rows_per_expert: torch.Tensor
) -> torch.Tensor:
    """Grouped input [total_m, K] @ W_e.T for prepared Q4_K experts W [E * N, K] -> [total_m, N]."""
    return _grouped_mm("q4_k", input, weight, rows_per_expert)


# Q5_K


def gguf_q5_k_prepare(raw_qweight: torch.Tensor) -> PreparedWeight:
    """Prepare raw Q5_K blocks [N, blocks * 176] -> planes (low [N, K/2], meta [N, K/16], high [N, K/8])."""
    return _prepare("q5_k", raw_qweight)


def gguf_q5_k_dequantize(weight: PreparedWeight, dtype: torch.dtype) -> torch.Tensor:
    """Expand a prepared Q5_K weight into a dense [N, K] weight."""
    return _dequantize("q5_k", weight, dtype)


def gguf_q5_k_gemv(input: torch.Tensor, weight: PreparedWeight) -> torch.Tensor:
    """input [1, K] @ W.T for a prepared Q5_K weight W [N, K] -> [1, N] of input's dtype."""
    return _gemv("q5_k", input, weight)


def gguf_q5_k_grouped_mm(
    input: torch.Tensor, weight: PreparedWeight, rows_per_expert: torch.Tensor
) -> torch.Tensor:
    """Grouped input [total_m, K] @ W_e.T for prepared Q5_K experts W [E * N, K] -> [total_m, N]."""
    return _grouped_mm("q5_k", input, weight, rows_per_expert)


# Q6_K


def gguf_q6_k_prepare(raw_qweight: torch.Tensor) -> PreparedWeight:
    """Prepare raw Q6_K blocks [N, blocks * 210] ->
    planes (low [N, K/2], scales int8 [N, K/16], high [N, K/4], d fp16 [N, K/256])."""
    return _prepare("q6_k", raw_qweight)


def gguf_q6_k_dequantize(weight: PreparedWeight, dtype: torch.dtype) -> torch.Tensor:
    """Expand a prepared Q6_K weight into a dense [N, K] weight."""
    return _dequantize("q6_k", weight, dtype)


def gguf_q6_k_gemv(input: torch.Tensor, weight: PreparedWeight) -> torch.Tensor:
    """input [1, K] @ W.T for a prepared Q6_K weight W [N, K] -> [1, N] of input's dtype."""
    return _gemv("q6_k", input, weight)


def gguf_q6_k_grouped_mm(
    input: torch.Tensor, weight: PreparedWeight, rows_per_expert: torch.Tensor
) -> torch.Tensor:
    """Grouped input [total_m, K] @ W_e.T for prepared Q6_K experts W [E * N, K] -> [total_m, N]."""
    return _grouped_mm("q6_k", input, weight, rows_per_expert)


__all__ = [
    "PreparedWeight",
    "gguf_q8_0_prepare",
    "gguf_q8_0_dequantize",
    "gguf_q8_0_gemv",
    "gguf_q8_0_grouped_mm",
    "gguf_q4_k_prepare",
    "gguf_q4_k_dequantize",
    "gguf_q4_k_gemv",
    "gguf_q4_k_grouped_mm",
    "gguf_q5_k_prepare",
    "gguf_q5_k_dequantize",
    "gguf_q5_k_gemv",
    "gguf_q5_k_grouped_mm",
    "gguf_q6_k_prepare",
    "gguf_q6_k_dequantize",
    "gguf_q6_k_gemv",
    "gguf_q6_k_grouped_mm",
]
