"""The MoE weighted combine as one Triton launch per token block.

``moe_combine`` computes what ``apply_shuffle_mul_sum`` does:
``out[t] = sum_k w[t, k] * scale * src[routes[t * topk + k]]`` in fp32, routes
of -1 (dropped by EP) skipped, the sum rounded once to ``out``'s dtype. The
routes are unrolled at compile time so all of a token's expert rows are read
in flight together; the accumulation order (k ascending, ``(x * w) * scale``)
matches the SYCL kernel.
"""

from __future__ import annotations

import threading
from contextlib import contextmanager
from typing import Iterator, List, NamedTuple, Optional, Tuple

import torch
import triton
import triton.language as tl

from .mxfp4_act_quant import _round_to_bf16

# Off by default; a framework turns it on per model (sglang does for DeepSeek-V4.1
# on XPU).
_triton_combine = False

_MAX_TOPK = 16
_BLOCK = 1024


def use_triton_combine() -> bool:
    return _triton_combine


def set_triton_combine(enabled: bool) -> None:
    """Run the MoE weighted combine as this Triton kernel instead of the SYCL
    ``apply_shuffle_mul_sum``.
    Only a build whose ``fused_experts`` consumes MXFP4 activations
    (``fused_experts_features().mxfp4_act_input``) reads this switch."""
    global _triton_combine
    _triton_combine = bool(enabled)


class Fp8BlockTarget(NamedTuple):
    """Where a combine writes e4m3 rows (one fp32 scale per 128 columns) instead
    of bf16, for a reduce-scatter that pushes them (sgl_kernel.fp8_reduce_scatter).
    Rows in ``[own_start, own_end)`` stay bf16 in ``out``: they are summed exactly."""

    q: torch.Tensor  # e4m3 [m, hidden]
    s: torch.Tensor  # fp32 [m, hidden // 128]
    own_start: int
    own_end: int


# Per thread, so a combine only ever sees the targets its own call stack pushed.
_fp8_state = threading.local()


def _fp8_stacks() -> Tuple[List[Fp8BlockTarget], List[bool]]:
    if not hasattr(_fp8_state, "targets"):
        _fp8_state.targets, _fp8_state.written = [], []
    return _fp8_state.targets, _fp8_state.written


@contextmanager
def combine_to_fp8_blocks(target: Fp8BlockTarget) -> Iterator[List[bool]]:
    """Ask the next ``fused_experts`` combine in the block, on this thread, to
    write ``target``; the yielded flag list holds True once one did (a rank with
    no routed rows never combines). The caller owns ``target``: it is dropped when
    the block exits. Only a ``fused_experts`` that combines with this kernel
    (``use_triton_combine()`` in a build with
    ``fused_experts_features().mxfp4_act_input``) takes it, through
    ``take_fp8_combine_target``, so callers check that first: otherwise the flag
    stays False for every rank."""
    targets, written_stack = _fp8_stacks()
    written: List[bool] = []
    targets.append(target)
    written_stack.append(False)
    try:
        yield written
    finally:
        targets.pop()
        written.append(written_stack.pop())


def take_fp8_combine_target() -> Optional[Fp8BlockTarget]:
    """The target of the innermost open ``combine_to_fp8_blocks`` block on this
    thread that no combine has taken yet, marked taken; None otherwise. A
    ``fused_experts`` passes it to ``moe_combine(fp8_target=...)``."""
    targets, written_stack = _fp8_stacks()
    if not targets or written_stack[-1]:
        return None
    written_stack[-1] = True
    return targets[-1]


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
    Q=None,
    S=None,
    own_start=0,
    own_end=0,
    FP8_OUT: tl.constexpr = False,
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
    if FP8_OUT:
        if (token >= own_start) & (token < own_end):
            tl.store(OUT + token * hidden + cols, acc.to(OUT.dtype.element_ty), in_row)
        else:
            # Same math as fp8_reduce_scatter._quant_blocks_kernel on the bf16 sum.
            g = tl.reshape(acc, (BLOCK // 128, 128))
            sc = tl.maximum(tl.max(tl.abs(g), axis=1) / 448.0, 1e-12)
            q = (g / sc[:, None]).to(tl.float16).to(tl.float8e4nv)
            tl.store(Q + token * hidden + cols, tl.reshape(q, (BLOCK,)), in_row)
            grp = tl.program_id(1) * (BLOCK // 128) + tl.arange(0, BLOCK // 128)
            tl.store(S + token * (hidden // 128) + grp, sc, grp < hidden // 128)
    else:
        tl.store(OUT + token * hidden + cols, acc.to(OUT.dtype.element_ty), in_row)


def moe_combine(
    src: torch.Tensor,
    out: torch.Tensor,
    routes: torch.Tensor,
    weights: torch.Tensor,
    routed_scaling_factor: Optional[float] = None,
    *,
    fp8_target: Optional[Fp8BlockTarget] = None,
) -> torch.Tensor:
    """``out [m, hidden] = sum_k weights[t, k] * scale * src[routes[t * topk + k]]``.

    src: ``[rows, hidden]`` expert-grouped GEMM output, row-major.
    routes: int32 ``[m * topk]`` source row of each (token, k), -1 to skip.
    weights: ``[m, topk]`` floating router weights.
    fp8_target: when given, rows outside ``[own_start, own_end)`` go to its e4m3
    blocks instead of ``out`` (see :class:`Fp8BlockTarget`).
    """
    m, hidden = out.shape
    if m == 0:
        return out
    if not (routes.numel() % m == 0):
        raise ValueError("routes must hold m * topk entries")
    topk = routes.numel() // m
    if not (1 <= topk <= _MAX_TOPK):
        raise ValueError(f"topk must be in [1, {_MAX_TOPK}], got {topk}")
    if not (src.shape[1] == hidden and src.stride(1) == 1 and src.stride(0) == hidden):
        raise ValueError(
            "expected src.shape[1] == hidden and src.stride(1) == 1 and src.stride(0) == hidden"
        )
    if not (out.is_contiguous() and routes.dtype == torch.int32):
        raise ValueError("expected out.is_contiguous() and routes.dtype == torch.int32")
    if not (weights.numel() == m * topk):
        raise ValueError("expected weights.numel() == m * topk")
    scale = 1.0 if routed_scaling_factor is None else float(routed_scaling_factor)
    fp8 = {}
    if fp8_target is not None:
        t = fp8_target
        if not (
            hidden % 128 == 0
            and t.q.shape == out.shape
            and t.s.shape == (m, hidden // 128)
        ):
            raise ValueError(
                "expected hidden % 128 == 0, t.q.shape == out.shape and "
                f"t.s.shape == (m, hidden // 128), got {(t.q.shape, t.s.shape, out.shape)}"
            )
        # The kernel writes both as dense row-major buffers.
        if not (
            t.q.dtype == torch.float8_e4m3fn
            and t.s.dtype == torch.float32
            and t.q.is_contiguous()
            and t.s.is_contiguous()
        ):
            raise ValueError("expected contiguous e4m3 t.q and fp32 t.s")
        # The kernel rounds the sum to bf16 before quantizing; other dtypes would
        # quantize the fp32 sum instead of the combine result.
        if not (out.dtype == torch.bfloat16):
            raise ValueError("FP8 combine output needs a bf16 out")
        fp8 = dict(Q=t.q, S=t.s, own_start=t.own_start, own_end=t.own_end, FP8_OUT=True)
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
        **fp8,
    )
    return out
