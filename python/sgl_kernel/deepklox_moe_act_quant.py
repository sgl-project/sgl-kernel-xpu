"""The deepklox MoE's MXFP4 A operands, each written by one Triton launch.

``deepklox.moe_gemm`` reads its A operand as compact expert-grouped rows
(``m_counts`` rows per expert) and its A scales as a per-expert MN-major
surface in which every expert block is padded to 64 rows. The unfused path
gets there in three launches per GEMM: a row producer (``scatter_tokens_to_experts``
for the first GEMM, ``silu_and_mul(_clamp)`` for the second) writes bf16 rows,
``sgl_per_token_group_quant_fp4`` quantizes them with row-major scales, and
``deepklox_pack_a_scales`` moves the scales into the surface. Here one kernel
reads the source once and writes the packed E2M1 rows and the surface:

- ``gather_mxfp4_quant_deepklox``: the first GEMM's rows, gathered from the
  tokens through ``prepare_moe_input``'s row -> token map. Bit-exact with the
  unfused path (the scatter is a copy).
- ``swiglu_mxfp4_quant_deepklox``: the second GEMM's rows from the gate/up
  output. The clamp of ``silu_and_mul_clamp`` (gate clamped above, up on both
  sides, at ``bf16(limit)``), the product rounded once to the input dtype; the
  sigmoid uses Triton's ``exp2``, so a product can differ from the SYCL kernels
  in its last bit.

Quantization follows ``sgl_per_token_group_quant_fp4``: shared exponent
``floor(log2(max(absmax, 1e-10))) - 2`` read from the fp32 exponent field,
round-to-nearest-even E2M1 codes, the first value of a pair in the low nibble.
"""

from __future__ import annotations

import os
from typing import Optional, Tuple

import torch
import triton
import triton.language as tl


def _env_flag(name: str) -> bool:
    return os.environ.get(name, "0") not in ("0", "", "false", "False")


FUSED_ACT_QUANT_ENV_VAR = "SGL_KERNEL_DEEPKLOX_MOE_FUSED_ACT_QUANT"
FUSED_GATHER_QUANT_ENV_VAR = "SGL_KERNEL_DEEPKLOX_MOE_FUSED_GATHER_QUANT"
_fused_act_quant = _env_flag(FUSED_ACT_QUANT_ENV_VAR)
_fused_gather_quant = _env_flag(FUSED_GATHER_QUANT_ENV_VAR)

_GROUP = 32  # MXFP4 block
_SCALE_ALIGN = 64  # deepklox A-scale surface: expert blocks padded to 64 rows
_EPS = 1e-10  # the quantizer's absmax floor
_LOG2E = 1.442695040888963
_MAX_EXPERTS = 4096
_BLOCK_M = 16
_GROUPS_PER_PROGRAM = 4
# (BLOCK_M, groups per program, num_warps) per producer, swept on CRI with the
# DSv4.1 32K-prefill EP4 shapes (49K routed rows, hidden 5120 / intermediate
# 2304): gather 10.6 ms (all 196608 routes, 16 x 4) -> 1.23 ms (routed rows,
# 8 x 32), SwiGLU 1.39 -> 0.91 ms. Every tiling writes the same bytes.
_GATHER_TILE = (8, 32, 2)
_SWIGLU_TILE = (16, 16, 4)


def use_fused_act_quant() -> bool:
    return _fused_act_quant


def use_fused_gather_quant() -> bool:
    return _fused_gather_quant


@triton.jit
def _round_to_bf16(v):
    """fp32 -> bf16 -> fp32, round to nearest even on the bits, so every backend
    rounds like the SYCL cast."""
    bits = v.to(tl.int32, bitcast=True)
    bits = (bits + (((bits >> 16) & 1) + 0x7FFF)) & -65536
    return bits.to(tl.float32, bitcast=True)


@triton.jit
def _e2m1_codes(a):
    # Interval ladder of the SYCL quantizer: strict / non-strict bounds put a
    # tie on the even mantissa.
    return (
        (a > 0.25).to(tl.int32)
        + (a >= 0.75).to(tl.int32)
        + (a > 1.25).to(tl.int32)
        + (a >= 1.75).to(tl.int32)
        + (a > 2.5).to(tl.int32)
        + (a >= 3.5).to(tl.int32)
        + (a > 5.0).to(tl.int32)
    )


@triton.jit
def _mxfp4_surface_kernel(
    x_ptr,
    row_map_ptr,
    counts_ptr,
    q_ptr,
    s_ptr,
    num_rows,
    num_experts,
    x_row_stride,
    limit,
    HIDDEN: tl.constexpr,
    SWIGLU: tl.constexpr,
    HAS_LIMIT: tl.constexpr,
    IS_BF16: tl.constexpr,
    E_BLOCK: tl.constexpr,
    BLOCK_M: tl.constexpr,
    GROUPS: tl.constexpr,
    EPS: tl.constexpr,
    LOG2E: tl.constexpr,
):
    NUM_GROUPS: tl.constexpr = HIDDEN // 32
    row = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    group = tl.program_id(1) * GROUPS + tl.arange(0, GROUPS)

    # Expert of each row from the device counts: experts whose rows all lie
    # before it. Rows past the routed ones (expert == num_experts) are skipped.
    experts = tl.arange(0, E_BLOCK)
    counts = tl.load(counts_ptr + experts, mask=experts < num_experts, other=0)
    counts = counts.to(tl.int64)
    ends = tl.cumsum(counts, 0)
    padded = (counts + 63) // 64 * 64
    padded_ends = tl.cumsum(padded, 0)
    expert = tl.sum((ends[None, :] <= row[:, None]).to(tl.int32), axis=1)
    pick = experts[None, :] == expert[:, None]
    row_start = tl.sum(tl.where(pick, (ends - counts)[None, :], 0), axis=1)
    block_start = tl.sum(tl.where(pick, (padded_ends - padded)[None, :], 0), axis=1)
    block_rows = tl.sum(tl.where(pick, padded[None, :], 0), axis=1)
    row_ok = (row < num_rows) & (expert < num_experts)
    group_ok = group < NUM_GROUPS

    cols = group[:, None] * 32 + tl.arange(0, 32)[None, :]  # [GROUPS, 32]
    ok = row_ok[:, None, None] & group_ok[None, :, None]
    if SWIGLU:
        src = row.to(tl.int64)
    else:
        src = tl.load(row_map_ptr + row, mask=row_ok, other=0).to(tl.int64)
    offs = src[:, None, None] * x_row_stride + cols[None, :, :]
    if SWIGLU:
        gate = tl.load(x_ptr + offs, mask=ok, other=0.0).to(tl.float32)
        up = tl.load(x_ptr + offs + HIDDEN, mask=ok, other=0.0).to(tl.float32)
        if HAS_LIMIT:
            # bf16 min / max of bf16 operands are exact: no re-rounding needed.
            gate = tl.minimum(gate, limit)
            up = tl.minimum(tl.maximum(up, -limit), limit)
        sig = 1.0 / (1.0 + tl.exp2(-gate * LOG2E))
        val = gate * sig * up
        if IS_BF16:
            val = _round_to_bf16(val)
        else:
            val = val.to(tl.float16).to(tl.float32)
    else:
        val = tl.load(x_ptr + offs, mask=ok, other=0.0).to(tl.float32)

    absmax = tl.maximum(tl.max(tl.abs(val), axis=2), EPS)  # [BLOCK_M, GROUPS]
    field = (absmax.to(tl.int32, bitcast=True) >> 23) & 0xFF
    floor_log2 = tl.where(field == 0xFF, 129, field - 127)
    exp = tl.minimum(tl.maximum(floor_log2 - 2, -127), 127)
    # 2**-exp as fp32 bits; exp == 127 (inf absmax) is the subnormal 2**-127.
    inv_bits = tl.where(exp == 127, 0x00400000, (127 - exp) << 23)
    inv_scale = inv_bits.to(tl.float32, bitcast=True)

    scaled = val * inv_scale[:, :, None]
    code = _e2m1_codes(tl.abs(scaled)) | ((scaled < 0).to(tl.int32) << 3)
    lo, hi = tl.split(tl.reshape(code, (BLOCK_M, GROUPS, 16, 2)))
    packed = (lo | (hi << 4)).to(tl.uint8)
    q_cols = group[:, None] * 16 + tl.arange(0, 16)[None, :]
    q_offs = row.to(tl.int64)[:, None, None] * (HIDDEN // 2) + q_cols[None, :, :]
    tl.store(q_ptr + q_offs, packed, mask=ok)

    # Surface entry of (row j of expert e, group k): 64-row padded block of e,
    # NUM_GROUPS columns of block_rows each.
    j = row - row_start
    s_offs = (
        block_start[:, None] * NUM_GROUPS
        + group[None, :].to(tl.int64) * block_rows[:, None]
        + j[:, None]
    )
    tl.store(
        s_ptr + s_offs,
        (exp + 127).to(tl.uint8),
        mask=row_ok[:, None] & group_ok[None, :],
    )


def deepklox_surface_rows(num_rows: int, num_experts: int) -> int:
    """Rows of the A-scale surface: the worst-case 64-row padding of
    ``num_rows`` over ``num_experts`` blocks, as ``_deepklox_pack_a_scales``."""
    return (num_rows + (_SCALE_ALIGN - 1) * num_experts) // _SCALE_ALIGN * _SCALE_ALIGN


def _launch(
    x: torch.Tensor,
    row_map: Optional[torch.Tensor],
    m_counts: torch.Tensor,
    rows: int,
    hidden: int,
    swiglu_limit: Optional[float],
    block_m: int = _BLOCK_M,
    groups_per_program: int = _GROUPS_PER_PROGRAM,
    num_warps: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    assert x.dim() == 2 and x.stride(1) == 1, x.stride()
    assert x.dtype in (torch.bfloat16, torch.float16), x.dtype
    assert hidden % _GROUP == 0, hidden
    assert m_counts.dim() == 1 and m_counts.dtype == torch.int32, m_counts.dtype
    num_experts = m_counts.numel()
    assert 0 < num_experts <= _MAX_EXPERTS, num_experts

    num_groups = hidden // _GROUP
    q = torch.empty((rows, hidden // 2), dtype=torch.uint8, device=x.device)
    surface = torch.zeros(
        num_groups * deepklox_surface_rows(rows, num_experts),
        dtype=torch.uint8,
        device=x.device,
    )
    if rows:
        groups = min(groups_per_program, triton.next_power_of_2(num_groups))
        limit = 0.0
        if swiglu_limit is not None:
            # silu_and_mul_clamp clamps at the limit rounded to bf16.
            limit = float(torch.tensor(swiglu_limit, dtype=torch.bfloat16).float())
        grid = (triton.cdiv(rows, block_m), triton.cdiv(num_groups, groups))
        extra = {} if num_warps is None else {"num_warps": num_warps}
        _mxfp4_surface_kernel[grid](
            x,
            m_counts if row_map is None else row_map,
            m_counts,
            q,
            surface,
            rows,
            num_experts,
            x.stride(0),
            limit,
            HIDDEN=hidden,
            SWIGLU=row_map is None,
            HAS_LIMIT=swiglu_limit is not None,
            IS_BF16=x.dtype == torch.bfloat16,
            E_BLOCK=triton.next_power_of_2(num_experts),
            BLOCK_M=block_m,
            GROUPS=groups,
            EPS=_EPS,
            LOG2E=_LOG2E,
            **extra,
        )
    return q, surface.view(torch.float8_e8m0fnu).unsqueeze(0)


def gather_mxfp4_quant_deepklox(
    x: torch.Tensor,
    row_map: torch.Tensor,
    m_counts: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Rows ``x[row_map[r]]`` of the tokens ``x`` ``[tokens, hidden]`` as deepklox
    MXFP4 A operands: ``quantize(scatter_tokens_to_experts(x))`` packed for
    ``deepklox.moe_gemm``.

    ``row_map`` (int32 ``[rows]``) is ``prepare_moe_input``'s input permutation:
    the token of each expert-grouped row, valid for the first ``sum(m_counts)``
    rows. ``m_counts`` (int32 ``[E]``, device) are the rows per expert. Rows past
    ``sum(m_counts)`` are neither read nor written. Returns the packed E2M1 rows
    (uint8 ``[rows, hidden // 2]``) and the scale surface (float8_e8m0fnu
    ``[1, hidden // 32 * surface_rows]``, padding entries zero), the operands
    ``deepklox.moe_gemm`` takes as ``a`` and ``a_scale``.
    """
    assert row_map.dim() == 1 and row_map.dtype == torch.int32, row_map.dtype
    assert row_map.is_contiguous()
    return _launch(
        x, row_map, m_counts, row_map.numel(), x.shape[1], None, *_GATHER_TILE
    )


def swiglu_mxfp4_quant_deepklox(
    gate_up: torch.Tensor,
    m_counts: torch.Tensor,
    swiglu_limit: Optional[float] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """SwiGLU of ``gate_up`` ``[rows, 2 * hidden]`` (gate first) as deepklox
    MXFP4 A operands.

    Rows are grouped by expert in ``m_counts`` (int32 ``[E]``, device) order;
    rows past ``sum(m_counts)`` are neither read nor written. Returns what
    ``gather_mxfp4_quant_deepklox`` returns, for ``hidden`` columns.
    """
    rows, width = gate_up.shape
    assert width % 2 == 0, width
    assert swiglu_limit is None or swiglu_limit > 0, swiglu_limit
    return _launch(
        gate_up, None, m_counts, rows, width // 2, swiglu_limit, *_SWIGLU_TILE
    )
