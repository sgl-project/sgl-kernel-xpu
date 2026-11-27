"""The MoE weighted combine as one Triton launch per token block.

``moe_combine`` computes what ``apply_shuffle_mul_sum`` does:
``out[t] = sum_k w[t, k] * scale * src[routes[t * topk + k]]`` in fp32, routes
of -1 (dropped by EP) skipped, the sum rounded once to ``out``'s dtype. The
routes are unrolled at compile time so all of a token's expert rows are read
in flight together; the accumulation order (k ascending, ``(x * w) * scale``)
matches the SYCL kernel.
"""

from __future__ import annotations

import os
from typing import Optional

import torch
import triton
import triton.language as tl

from .deepklox_moe_act_quant import _round_to_bf16

TRITON_COMBINE_ENV_VAR = "SGL_KERNEL_MOE_TRITON_COMBINE"
_triton_combine = os.environ.get(TRITON_COMBINE_ENV_VAR, "0") not in (
    "0",
    "",
    "false",
    "False",
)

_MAX_TOPK = 16
# Arbitrary; tune on CRI with the DSv4.1 hidden size.
_BLOCK = 1024


def use_triton_combine() -> bool:
    return _triton_combine


@triton.jit
def _combine_kernel(
    SRC,
    OUT,
    ROUTES,
    WEIGHTS,
    hidden,
    scale,
    TOPK: tl.constexpr,
    HAS_SCALE: tl.constexpr,
    IS_BF16: tl.constexpr,
    BLOCK: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    in_row = cols < hidden
    acc = tl.zeros((BLOCK,), tl.float32)
    for k in tl.static_range(TOPK):
        route = tl.load(ROUTES + token * TOPK + k)
        weight = tl.load(WEIGHTS + token * TOPK + k).to(tl.float32)
        x = tl.load(
            SRC + route.to(tl.int64) * hidden + cols,
            in_row & (route >= 0),
            other=0.0,
        ).to(tl.float32)
        if HAS_SCALE:
            term = x * weight * scale
        else:
            term = x * weight
        acc = tl.where(route >= 0, acc + term, acc)
    if IS_BF16:
        acc = _round_to_bf16(acc)
    tl.store(OUT + token * hidden + cols, acc.to(OUT.dtype.element_ty), in_row)


def moe_combine(
    src: torch.Tensor,
    out: torch.Tensor,
    routes: torch.Tensor,
    weights: torch.Tensor,
    routed_scaling_factor: Optional[float] = None,
) -> torch.Tensor:
    """``out [m, hidden] = sum_k weights[t, k] * scale * src[routes[t * topk + k]]``.

    src: ``[rows, hidden]`` expert-grouped GEMM output, row-major.
    routes: int32 ``[m * topk]`` source row of each (token, k), -1 to skip.
    weights: ``[m, topk]`` floating router weights.
    """
    m, hidden = out.shape
    if m == 0:
        return out
    assert routes.numel() % m == 0, "routes must hold m * topk entries"
    topk = routes.numel() // m
    assert 1 <= topk <= _MAX_TOPK, f"topk must be in [1, {_MAX_TOPK}], got {topk}"
    assert src.shape[1] == hidden and src.stride(1) == 1 and src.stride(0) == hidden
    assert out.is_contiguous() and routes.dtype == torch.int32
    assert weights.numel() == m * topk
    scale = 1.0 if routed_scaling_factor is None else float(routed_scaling_factor)
    _combine_kernel[(m, triton.cdiv(hidden, _BLOCK))](
        src,
        out,
        routes.contiguous(),
        weights.contiguous(),
        hidden,
        scale,
        topk,
        scale != 1.0,
        out.dtype == torch.bfloat16,
        _BLOCK,
    )
    return out
