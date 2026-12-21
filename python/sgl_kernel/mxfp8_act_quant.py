"""MXFP8 (e4m3 + ue8m0 per 32 columns) activation quantization, standalone or
fused into the producer that writes the activation: SwiGLU-with-clamp and RMSNorm.

Outputs match ``sgl_per_token_group_quant_8bit(group_size=32, scale_ue8m0=True)``
applied to the bf16 result of ``silu_and_mul_clamp`` / ``rmsnorm``: the same
row-major ``[M, K]`` e4m3 values and ``[M, K // 32]`` float8_e8m0fnu scales.

Runs on XPU, or on CPU under TRITON_INTERPRET=1."""

from __future__ import annotations

from typing import Tuple

import torch
import triton
import triton.language as tl

from .grouped_scale_layout import a_scale_layout, scale_a_block_elems, scale_a_rows
from .mxfp4_act_quant import _round_to_bf16

_GROUP = 32


@triton.jit
def _mxfp8_quantize(v, ROWS: tl.constexpr, GROUPS: tl.constexpr):
    """v: fp32 [ROWS, GROUPS * 32] -> (fp8 e4m3 values, biased ue8m0 exponents [ROWS, GROUPS])."""
    g = tl.reshape(v, (ROWS, GROUPS, 32))
    amax = tl.max(tl.abs(g), axis=2)
    # 448 is the e4m3 max; 1e-10 is the SYCL quantizer's floor on absmax / 448.
    y = tl.maximum(amax / 448.0, 1e-10)
    # ceil(log2(y)) from the bits, exact like the SYCL kernel's ceil(log2()).
    bits = y.to(tl.int32, bitcast=True)
    exp = ((bits >> 23) & 0xFF) - 127 + ((bits & 0x7FFFFF) != 0).to(tl.int32)
    inv = ((127 - exp) << 23).to(tl.float32, bitcast=True)
    x = g * inv[:, :, None]
    x = tl.minimum(tl.maximum(x, -448.0), 448.0)
    # Xe35's fused conversion goes fp32 -> fp16 -> e4m3; round the same way.
    q = x.to(tl.float16).to(tl.float8e4nv)
    return tl.reshape(q, (ROWS, GROUPS * 32)), (exp + 127).to(tl.uint8)


@triton.jit
def _swiglu_mxfp8_kernel(
    x_ptr,
    q_ptr,
    s_ptr,
    rows,
    stride_x,
    limit,
    HIDDEN: tl.constexpr,
    HAS_LIMIT: tl.constexpr,
    BLOCK_M: tl.constexpr,
    GROUPS: tl.constexpr,
):
    # int64 rows: row * stride passes 2^31 elements for large M.
    r = (tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
    c = tl.program_id(1) * GROUPS * 32 + tl.arange(0, GROUPS * 32)
    ok = (r[:, None] < rows) & (c[None, :] < HIDDEN)
    offs = r[:, None] * stride_x + c[None, :]
    gate = tl.load(x_ptr + offs, mask=ok, other=0.0).to(tl.float32)
    up = tl.load(x_ptr + offs + HIDDEN, mask=ok, other=0.0).to(tl.float32)
    if HAS_LIMIT:
        gate = tl.minimum(gate, limit)
        up = tl.minimum(tl.maximum(up, -limit), limit)
    sig = 1.0 / (1.0 + tl.exp2(-gate * 1.442695040888963))
    v = _round_to_bf16(gate * sig * up)
    q, s = _mxfp8_quantize(v, BLOCK_M, GROUPS)
    tl.store(q_ptr + r[:, None] * HIDDEN + c[None, :], q, mask=ok)
    g = tl.program_id(1) * GROUPS + tl.arange(0, GROUPS)
    s_ok = (r[:, None] < rows) & (g[None, :] < HIDDEN // 32)
    tl.store(s_ptr + r[:, None] * (HIDDEN // 32) + g[None, :], s, mask=s_ok)


def silu_and_mul_clamp_mxfp8(
    gate_up: torch.Tensor, swiglu_limit: float | None
) -> Tuple[torch.Tensor, torch.Tensor]:
    """MXFP8 of ``silu_and_mul_clamp(gate_up, limit)`` for ``gate_up`` bf16
    ``[M, 2 * N]`` (gate first): e4m3 ``[M, N]`` and float8_e8m0fnu ``[M, N // 32]``."""
    if not (gate_up.dim() == 2 and gate_up.stride(1) == 1):
        raise ValueError("expected gate_up.dim() == 2 and gate_up.stride(1) == 1")
    if not (gate_up.dtype == torch.bfloat16):
        raise ValueError(
            f"expected gate_up.dtype == torch.bfloat16, got {gate_up.dtype}"
        )
    if not (swiglu_limit is None or swiglu_limit > 0):
        raise ValueError(
            f"expected swiglu_limit is None or swiglu_limit > 0, got {swiglu_limit}"
        )
    rows, width = gate_up.shape
    hidden = width // 2
    if not (width % 2 == 0 and hidden % _GROUP == 0):
        raise ValueError(
            f"expected width % 2 == 0 and hidden % _GROUP == 0, got {width}"
        )
    q = torch.empty((rows, hidden), dtype=torch.float8_e4m3fn, device=gate_up.device)
    s = torch.empty((rows, hidden // _GROUP), dtype=torch.uint8, device=gate_up.device)
    if rows:
        block_m, groups = 4, min(4, triton.next_power_of_2(hidden // _GROUP))
        limit = 0.0
        if swiglu_limit is not None:
            # silu_and_mul_clamp clamps at the limit rounded to bf16.
            limit = float(
                torch.tensor(swiglu_limit, dtype=torch.bfloat16, device="cpu").float()
            )
        grid = (triton.cdiv(rows, block_m), triton.cdiv(hidden // _GROUP, groups))
        _swiglu_mxfp8_kernel[grid](
            gate_up,
            q,
            s,
            rows,
            gate_up.stride(0),
            limit,
            HIDDEN=hidden,
            HAS_LIMIT=swiglu_limit is not None,
            BLOCK_M=block_m,
            GROUPS=groups,
        )
    return q, s.view(torch.float8_e8m0fnu)


@triton.jit
def _rmsnorm_mxfp8_kernel(
    x_ptr,
    w_ptr,
    y_ptr,
    q_ptr,
    s_ptr,
    stride_x,
    eps,
    HIDDEN: tl.constexpr,
    GROUPS: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    c = tl.arange(0, GROUPS * 32)
    ok = c < HIDDEN
    x = tl.load(x_ptr + row * stride_x + c, mask=ok, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + c, mask=ok, other=0.0).to(tl.float32)
    rstd = tl.math.rsqrt(tl.sum(x * x, axis=0) / HIDDEN + eps)
    y = x * rstd * w
    tl.store(y_ptr + row * HIDDEN + c, y.to(tl.bfloat16), mask=ok)
    q, s = _mxfp8_quantize(tl.reshape(_round_to_bf16(y), (1, GROUPS * 32)), 1, GROUPS)
    tl.store(q_ptr + row * HIDDEN + c, tl.reshape(q, (GROUPS * 32,)), mask=ok)
    g = tl.arange(0, GROUPS)
    tl.store(
        s_ptr + row * (HIDDEN // 32) + g,
        tl.reshape(s, (GROUPS,)),
        mask=g < HIDDEN // 32,
    )


def rmsnorm_mxfp8(
    x: torch.Tensor, weight: torch.Tensor, eps: float
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``rmsnorm(x, weight, eps)`` for ``x`` bf16 ``[M, K]``, returned both as bf16
    and as its MXFP8 (e4m3 ``[M, K]``, float8_e8m0fnu ``[M, K // 32]``)."""
    if not (x.dim() == 2 and x.stride(1) == 1 and x.dtype == torch.bfloat16):
        raise ValueError(
            "expected x.dim() == 2 and x.stride(1) == 1 and x.dtype == torch.bfloat16"
        )
    rows, hidden = x.shape
    if not (hidden % _GROUP == 0 and weight.shape == (hidden,)):
        raise ValueError(
            f"expected hidden % _GROUP == 0 and weight.shape == (hidden,), got {(hidden, weight.shape)}"
        )
    # The kernel reads the weight without its stride.
    if not weight.is_contiguous():
        raise ValueError("rmsnorm_mxfp8 needs a contiguous weight")
    y = torch.empty((rows, hidden), dtype=x.dtype, device=x.device)
    q = torch.empty((rows, hidden), dtype=torch.float8_e4m3fn, device=x.device)
    s = torch.empty((rows, hidden // _GROUP), dtype=torch.uint8, device=x.device)
    if rows:
        _rmsnorm_mxfp8_kernel[(rows,)](
            x,
            weight,
            y,
            q,
            s,
            x.stride(0),
            eps,
            HIDDEN=hidden,
            GROUPS=triton.next_power_of_2(hidden // _GROUP),
        )
    return y, q, s.view(torch.float8_e8m0fnu)


@triton.jit
def _mxfp8_rows_kernel(
    x_ptr,
    q_ptr,
    s_ptr,
    rows,
    stride_x,
    s_row_stride,
    s_group_stride,
    HIDDEN: tl.constexpr,
    BLOCK_M: tl.constexpr,
    GROUPS: tl.constexpr,
):
    r = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    c = tl.program_id(1) * (GROUPS * 32) + tl.arange(0, GROUPS * 32)
    ok = (r < rows)[:, None] & (c < HIDDEN)[None, :]
    r64 = r.to(tl.int64)
    v = tl.load(x_ptr + r64[:, None] * stride_x + c[None, :], mask=ok, other=0.0)
    q, s = _mxfp8_quantize(v.to(tl.float32), BLOCK_M, GROUPS)
    tl.store(q_ptr + r64[:, None] * HIDDEN + c[None, :], q, mask=ok)
    g = tl.program_id(1) * GROUPS + tl.arange(0, GROUPS)
    tl.store(
        s_ptr + r64[:, None] * s_row_stride + g[None, :].to(tl.int64) * s_group_stride,
        s,
        mask=(r < rows)[:, None] & (g < HIDDEN // 32)[None, :],
    )


def mxfp8_quantize(
    x: torch.Tensor, grouped_scales: bool = False
) -> Tuple[torch.Tensor, torch.Tensor]:
    """MXFP8 of a bf16 / fp16 ``[M, K]`` (last dim contiguous): e4m3 ``[M, K]`` and
    float8_e8m0fnu ``[M, K // 32]``, bit-identical to ``sgl_per_token_group_quant_8bit``
    with ``group_size=32, scale_ue8m0=True``.

    With ``grouped_scales`` the scales come as the grouped MoE GEMM's single-expert
    MX A surface instead (``grouped_scale_layout.pack_single_expert_a_scales``):
    ``[1, scale_a_block_elems(M, K // 32, 1)]``, K-major over ``Mp`` = M rounded up to
    the layout's row alignment, padding zero."""
    if not (x.dim() == 2 and x.stride(1) == 1):
        raise ValueError(
            f"expected x.dim() == 2 and x.stride(1) == 1, got {(x.shape, x.stride())}"
        )
    if x.dtype not in (torch.bfloat16, torch.float16):
        raise ValueError(
            f"expected x.dtype in (torch.bfloat16, torch.float16), got {x.dtype}"
        )
    rows, hidden = x.shape
    if hidden % _GROUP:
        raise ValueError(f"expected hidden % _GROUP == 0, got {hidden}")
    q = torch.empty((rows, hidden), dtype=torch.float8_e4m3fn, device=x.device)
    if grouped_scales:
        layout = a_scale_layout()
        padded = scale_a_rows(rows, layout)
        surface = torch.zeros(
            scale_a_block_elems(rows, hidden // _GROUP, 1, layout),
            dtype=torch.uint8,
            device=x.device,
        )
        s = surface[: hidden // _GROUP * padded]
        s_strides = (1, padded)
    else:
        s = torch.empty((rows, hidden // _GROUP), dtype=torch.uint8, device=x.device)
        s_strides = (hidden // _GROUP, 1)
    if rows:
        block_m, groups = (4, 8) if rows >= 64 else (1, 16)
        grid = (triton.cdiv(rows, block_m), triton.cdiv(hidden // _GROUP, groups))
        _mxfp8_rows_kernel[grid](
            x,
            q,
            s,
            rows,
            x.stride(0),
            *s_strides,
            HIDDEN=hidden,
            BLOCK_M=block_m,
            GROUPS=groups,
        )
    if grouped_scales:
        return q, surface.view(torch.float8_e8m0fnu).unsqueeze(0)
    return q, s.view(torch.float8_e8m0fnu)
