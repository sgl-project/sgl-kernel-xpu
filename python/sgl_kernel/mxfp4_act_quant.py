"""The grouped MXFP4 MoE GEMM's A operands, each written by one Triton launch.

The GEMM reads its A operand as compact expert-grouped rows
(``m_counts`` rows per expert) and its A scales as a per-expert MN-major
surface (geometry in ``grouped_scale_layout``). The unfused path
gets there in three launches per GEMM: a row producer (``scatter_tokens_to_experts``
for the first GEMM, ``silu_and_mul(_clamp)`` for the second) writes bf16 rows,
``sgl_per_token_group_quant_fp4`` quantizes them with row-major scales, and
``pack_grouped_a_scales`` moves the scales into the surface. Here one kernel
reads the source once and writes the packed E2M1 rows and the surface:

- ``gather_mxfp4_quant_grouped``: the first GEMM's rows, gathered from the
  tokens through ``prepare_moe_input``'s row -> token map. Bit-exact with the
  unfused path (the scatter is a copy).
- ``swiglu_mxfp4_quant_grouped``: the second GEMM's rows from the gate/up
  output. The clamp of ``silu_and_mul_clamp`` (gate clamped above, up on both
  sides, at ``bf16(limit)``), the product rounded once to the input dtype; the
  sigmoid uses Triton's ``exp2``, so a product can differ from the SYCL kernels
  in its last bit.

Quantization follows ``sgl_per_token_group_quant_fp4``: shared exponent
``floor(log2(max(absmax, 1e-10))) - 2`` read from the fp32 exponent field,
round-to-nearest-even E2M1 codes, the first value of a pair in the low nibble.

The grouped producers are validated on Xe3 only; on other XPUs they raise.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import triton
import triton.language as tl

from .grouped_scale_layout import a_scale_layout, scale_a_max_elems
from .utils import is_xe3_arch

# Off by default; a framework turns them on per model (sglang does for DeepSeek-V4.1
# on XPU), so other models keep the unfused path.
_fused_act_quant = False
_fused_gather_quant = False
# Large eager MoE calls keep every row instead of reading the routed row count
# back to the host. That read drains the queue once per MoE layer, after which
# the short kernels that follow are launch-bound.
_no_host_sync = False
# With no host sync the producers launch for every row; this caps the row
# programs (each strides over the routed row blocks). 0 keeps one per block.
_surface_programs = 0
DEFAULT_SURFACE_PROGRAMS = 256


def set_moe_fused_quant(enabled: bool) -> None:
    """Quantize the grouped MXFP4 MoE GEMM's A operands in one launch per GEMM
    (``gather_mxfp4_quant_grouped`` / ``swiglu_mxfp4_quant_grouped``).
    Only a build whose ``fused_experts`` consumes MXFP4 activations
    (``fused_experts_features().mxfp4_act_input``) reads this switch."""
    global _fused_act_quant, _fused_gather_quant
    _fused_act_quant = _fused_gather_quant = bool(enabled)


def set_moe_no_host_sync(
    enabled: bool, surface_programs: int = DEFAULT_SURFACE_PROGRAMS
) -> None:
    """Keep every expert-grouped row of large eager MoE calls instead of reading
    the routed row count back to the host; buffers are sized for all rows.
    Only a build whose ``fused_experts`` consumes MXFP4 activations
    (``fused_experts_features().mxfp4_act_input``) reads this switch."""
    global _no_host_sync, _surface_programs
    if surface_programs < 0:
        raise ValueError(f"surface_programs must be >= 0, got {surface_programs}")
    _no_host_sync = bool(enabled)
    _surface_programs = surface_programs


_GROUP = 32  # MXFP4 block
_EPS = 1e-10  # the quantizer's absmax floor
_LOG2E = 1.442695040888963
_MAX_EXPERTS = 4096
_BLOCK_M = 16
_GROUPS_PER_PROGRAM = 4
# (BLOCK_M, groups per program, num_warps) per producer; every tiling writes the
# same bytes.
_GATHER_TILE = (8, 32, 2)
_SWIGLU_TILE = (16, 16, 4)


def use_fused_act_quant() -> bool:
    return _fused_act_quant


def use_fused_gather_quant() -> bool:
    return _fused_gather_quant


def use_moe_no_host_sync() -> bool:
    return _no_host_sync


def _max_row_programs() -> Optional[int]:
    return _surface_programs if (_no_host_sync and _surface_programs > 0) else None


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
def _mxfp4_quantize(
    val, BLOCK_M: tl.constexpr, GROUPS: tl.constexpr, EPS: tl.constexpr
):
    """``val`` fp32 ``[BLOCK_M, GROUPS, 32]`` -> packed E2M1 ``[BLOCK_M, GROUPS, 16]``
    uint8 and the shared exponent ``[BLOCK_M, GROUPS]`` (unbiased, int32)."""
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
    return packed, exp


@triton.jit
def _mxfp4_rows_kernel(
    x_ptr,
    q_ptr,
    s_ptr,
    num_rows,
    x_row_stride,
    HIDDEN: tl.constexpr,
    BLOCK_M: tl.constexpr,
    GROUPS: tl.constexpr,
    EPS: tl.constexpr,
):
    """Row-major MXFP4 of ``x``: packed rows ``[rows, HIDDEN // 2]`` and biased
    E8M0 exponents ``[rows, HIDDEN // 32]``, the bytes ``_mxfp4_surface_kernel``
    writes for the same row."""
    NUM_GROUPS: tl.constexpr = HIDDEN // 32
    row = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    group = tl.program_id(1) * GROUPS + tl.arange(0, GROUPS)
    row_ok = row < num_rows
    group_ok = group < NUM_GROUPS
    cols = group[:, None] * 32 + tl.arange(0, 32)[None, :]
    ok = row_ok[:, None, None] & group_ok[None, :, None]
    offs = row.to(tl.int64)[:, None, None] * x_row_stride + cols[None, :, :]
    val = tl.load(x_ptr + offs, mask=ok, other=0.0).to(tl.float32)
    packed, exp = _mxfp4_quantize(val, BLOCK_M, GROUPS, EPS)
    q_cols = group[:, None] * 16 + tl.arange(0, 16)[None, :]
    q_offs = row.to(tl.int64)[:, None, None] * (HIDDEN // 2) + q_cols[None, :, :]
    tl.store(q_ptr + q_offs, packed, mask=ok)
    s_offs = row.to(tl.int64)[:, None] * NUM_GROUPS + group[None, :]
    tl.store(
        s_ptr + s_offs,
        (exp + 127).to(tl.uint8),
        mask=row_ok[:, None] & group_ok[None, :],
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
    xs_ptr,
    surface_len,
    HIDDEN: tl.constexpr,
    SWIGLU: tl.constexpr,
    PREQUANT: tl.constexpr,
    HAS_LIMIT: tl.constexpr,
    IS_BF16: tl.constexpr,
    E_BLOCK: tl.constexpr,
    ROW_ALIGN: tl.constexpr,
    ALIGN_ELEMS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    GROUPS: tl.constexpr,
    EPS: tl.constexpr,
    LOG2E: tl.constexpr,
):
    NUM_GROUPS: tl.constexpr = HIDDEN // 32
    group = tl.program_id(1) * GROUPS + tl.arange(0, GROUPS)

    # Expert of each row from the device counts: experts whose rows all lie
    # before it. Rows past the routed ones (expert == num_experts) are skipped.
    experts = tl.arange(0, E_BLOCK)
    counts = tl.load(counts_ptr + experts, mask=experts < num_experts, other=0)
    # Malformed counts (negative, or summing past num_rows) must not write out of
    # bounds: rows past num_rows are skipped and scale stores bounded by surface_len.
    counts = tl.maximum(counts.to(tl.int64), 0)
    ends = tl.cumsum(counts, 0)
    # Expert blocks of the A-scale surface (grouped_scale_layout): padded rows
    # each, NUM_GROUPS * padded entries rounded up to ALIGN_ELEMS.
    padded = (counts + ROW_ALIGN - 1) // ROW_ALIGN * ROW_ALIGN
    block_elems = (padded * NUM_GROUPS + ALIGN_ELEMS - 1) // ALIGN_ELEMS * ALIGN_ELEMS
    block_ends = tl.cumsum(block_elems, 0)
    # Only blocks holding routed rows run: an upper-bound launch that keeps all
    # rows (see use_moe_no_host_sync) may use fewer programs, each striding
    # over the live blocks.
    live_rows = tl.minimum(tl.sum(counts, 0), num_rows)
    live_blocks = (live_rows + BLOCK_M - 1) // BLOCK_M
    for blk in range(tl.program_id(0), live_blocks, tl.num_programs(0)):
        _mxfp4_surface_block(
            x_ptr,
            row_map_ptr,
            q_ptr,
            s_ptr,
            num_rows,
            num_experts,
            x_row_stride,
            limit,
            xs_ptr,
            surface_len,
            blk * BLOCK_M + tl.arange(0, BLOCK_M),
            group,
            experts,
            counts,
            ends,
            padded,
            block_ends - block_elems,
            HIDDEN,
            SWIGLU,
            PREQUANT,
            HAS_LIMIT,
            IS_BF16,
            BLOCK_M,
            GROUPS,
            EPS,
            LOG2E,
        )


@triton.jit
def _mxfp4_surface_block(
    x_ptr,
    row_map_ptr,
    q_ptr,
    s_ptr,
    num_rows,
    num_experts,
    x_row_stride,
    limit,
    xs_ptr,
    surface_len,
    row,
    group,
    experts,
    counts,
    ends,
    padded,
    block_starts,
    HIDDEN: tl.constexpr,
    SWIGLU: tl.constexpr,
    PREQUANT: tl.constexpr,
    HAS_LIMIT: tl.constexpr,
    IS_BF16: tl.constexpr,
    BLOCK_M: tl.constexpr,
    GROUPS: tl.constexpr,
    EPS: tl.constexpr,
    LOG2E: tl.constexpr,
):
    NUM_GROUPS: tl.constexpr = HIDDEN // 32
    expert = tl.sum((ends[None, :] <= row[:, None]).to(tl.int32), axis=1)
    pick = experts[None, :] == expert[:, None]
    row_start = tl.sum(tl.where(pick, (ends - counts)[None, :], 0), axis=1)
    block_start = tl.sum(tl.where(pick, block_starts[None, :], 0), axis=1)
    block_rows = tl.sum(tl.where(pick, padded[None, :], 0), axis=1)
    row_ok = (row < num_rows) & (expert < num_experts)
    group_ok = group < NUM_GROUPS

    cols = group[:, None] * 32 + tl.arange(0, 32)[None, :]  # [GROUPS, 32]
    ok = row_ok[:, None, None] & group_ok[None, :, None]
    if SWIGLU:
        src = row.to(tl.int64)
    else:
        src = tl.load(row_map_ptr + row, mask=row_ok, other=0).to(tl.int64)
    q_cols = group[:, None] * 16 + tl.arange(0, 16)[None, :]
    if PREQUANT:
        # x holds packed rows [tokens, HIDDEN // 2] (row stride x_row_stride
        # bytes) and xs their biased exponents [tokens, NUM_GROUPS].
        src_offs = src[:, None, None] * x_row_stride + q_cols[None, :, :]
        packed = tl.load(x_ptr + src_offs, mask=ok, other=0)
        biased = tl.load(
            xs_ptr + src[:, None] * NUM_GROUPS + group[None, :],
            mask=row_ok[:, None] & group_ok[None, :],
            other=0,
        )
        exp = biased.to(tl.int32) - 127
    else:
        packed, exp = _mxfp4_surface_values(
            x_ptr,
            src,
            cols,
            ok,
            x_row_stride,
            limit,
            HIDDEN,
            SWIGLU,
            HAS_LIMIT,
            IS_BF16,
            BLOCK_M,
            GROUPS,
            EPS,
            LOG2E,
        )
    q_offs = row.to(tl.int64)[:, None, None] * (HIDDEN // 2) + q_cols[None, :, :]
    tl.store(q_ptr + q_offs, packed, mask=ok)

    # Surface entry of (row j of expert e, group k): e's block, K-major over
    # block_rows padded rows.
    j = row - row_start
    s_offs = (
        block_start[:, None]
        + group[None, :].to(tl.int64) * block_rows[:, None]
        + j[:, None]
    )
    tl.store(
        s_ptr + s_offs,
        (exp + 127).to(tl.uint8),
        mask=row_ok[:, None] & group_ok[None, :] & (s_offs < surface_len),
    )


@triton.jit
def _mxfp4_surface_values(
    x_ptr,
    src,
    cols,
    ok,
    x_row_stride,
    limit,
    HIDDEN: tl.constexpr,
    SWIGLU: tl.constexpr,
    HAS_LIMIT: tl.constexpr,
    IS_BF16: tl.constexpr,
    BLOCK_M: tl.constexpr,
    GROUPS: tl.constexpr,
    EPS: tl.constexpr,
    LOG2E: tl.constexpr,
):
    offs = src[:, None, None] * x_row_stride + cols[None, :, :]
    if SWIGLU:
        gate = tl.load(x_ptr + offs, mask=ok, other=0.0).to(tl.float32)
        up = tl.load(x_ptr + offs + HIDDEN, mask=ok, other=0.0).to(tl.float32)
        if HAS_LIMIT:
            if not IS_BF16:
                # silu_and_mul_clamp rounds both operands to bf16 before clamping.
                gate = _round_to_bf16(gate)
                up = _round_to_bf16(up)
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
    return _mxfp4_quantize(val, BLOCK_M, GROUPS, EPS)


def grouped_scale_surface_elems(
    num_rows: int, num_experts: int, num_groups: int
) -> int:
    """Entries of the E8M0 A-scale surface for ``num_rows`` rows over
    ``num_experts`` experts, as ``pack_grouped_a_scales`` sizes it."""
    return scale_a_max_elems(num_rows, num_experts, num_groups, 1)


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
    x_scales: Optional[torch.Tensor] = None,
    surface: Optional[torch.Tensor] = None,
    max_row_programs: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if x.device.type == "xpu" and not is_xe3_arch():
        raise RuntimeError(
            "the grouped MXFP4 producers are supported on Xe3 only "
            "(their Triton kernel does not compile for Xe2)"
        )
    if not (x.dim() == 2 and x.stride(1) == 1):
        raise ValueError(
            f"expected x.dim() == 2 and x.stride(1) == 1, got {x.stride()}"
        )
    prequant = x_scales is not None
    if prequant:
        if not (x.dtype == torch.uint8 and row_map is not None):
            raise ValueError(
                f"expected x.dtype == torch.uint8 and row_map is not None, got {x.dtype}"
            )
    else:
        if x.dtype not in (torch.bfloat16, torch.float16):
            raise ValueError(
                f"expected x.dtype in (torch.bfloat16, torch.float16), got {x.dtype}"
            )
    if hidden % _GROUP:
        raise ValueError(f"expected hidden % _GROUP == 0, got {hidden}")
    if not (m_counts.dim() == 1 and m_counts.dtype == torch.int32):
        raise ValueError(
            f"expected m_counts.dim() == 1 and m_counts.dtype == torch.int32, got {m_counts.dtype}"
        )
    if not m_counts.is_contiguous():
        raise ValueError("expected m_counts.is_contiguous()")
    num_experts = m_counts.numel()
    if not (0 < num_experts <= _MAX_EXPERTS):
        raise ValueError(f"expected 0 < num_experts <= _MAX_EXPERTS, got {num_experts}")

    num_groups = hidden // _GROUP
    q = torch.empty((rows, hidden // 2), dtype=torch.uint8, device=x.device)
    layout = a_scale_layout()
    surface_len = scale_a_max_elems(rows, num_experts, num_groups, 1, layout)
    if surface is None:
        surface = torch.zeros(surface_len, dtype=torch.uint8, device=x.device)
    else:
        # Caller-zeroed uint8 scratch; the padding entries must stay zero.
        # The kernel indexes it as a dense byte array.
        if not (
            surface.dtype == torch.uint8
            and surface.dim() == 1
            and surface.is_contiguous()
            and surface.numel() >= surface_len
        ):
            raise ValueError(
                "expected a contiguous 1-D uint8 surface of at least "
                f"{surface_len} bytes, got {(surface.dtype, tuple(surface.shape), surface.stride())}"
            )
        surface = surface[:surface_len]
    if rows:
        groups = min(groups_per_program, triton.next_power_of_2(num_groups))
        limit = 0.0
        if swiglu_limit is not None:
            # silu_and_mul_clamp clamps at the limit rounded to bf16.
            limit = float(
                torch.tensor(swiglu_limit, dtype=torch.bfloat16, device="cpu").float()
            )
        row_programs = triton.cdiv(rows, block_m)
        if max_row_programs is not None:
            row_programs = min(row_programs, max_row_programs)
        grid = (row_programs, triton.cdiv(num_groups, groups))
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
            x_scales if prequant else x,
            surface.numel(),
            HIDDEN=hidden,
            SWIGLU=row_map is None,
            PREQUANT=prequant,
            HAS_LIMIT=swiglu_limit is not None,
            IS_BF16=x.dtype == torch.bfloat16,
            # Masked experts have no rows. Floor of 16: the SWIGLU variant fails
            # to compile ("failed to translate module to LLVM IR") at E_BLOCK=4
            # with the XPU Triton backend (2, 8 and 16 compile).
            E_BLOCK=max(16, triton.next_power_of_2(num_experts)),
            ROW_ALIGN=layout.row_align,
            ALIGN_ELEMS=layout.align_elems(1),
            BLOCK_M=block_m,
            GROUPS=groups,
            EPS=_EPS,
            LOG2E=_LOG2E,
            **extra,
        )
    return q, surface.view(torch.float8_e8m0fnu).unsqueeze(0)


def gather_mxfp4_quant_grouped(
    x: torch.Tensor,
    row_map: torch.Tensor,
    m_counts: torch.Tensor,
    surface: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Rows ``x[row_map[r]]`` of the tokens ``x`` ``[tokens, hidden]`` as grouped
    MXFP4 A operands: ``quantize(scatter_tokens_to_experts(x))`` packed for the
    grouped MoE GEMM.

    ``row_map`` (int32 ``[rows]``) is ``prepare_moe_input``'s input permutation:
    the token of each expert-grouped row, valid for the first ``sum(m_counts)``
    rows. ``m_counts`` (int32 ``[E]``, device) are the rows per expert,
    nonnegative and summing to at most ``rows``; other counts give unspecified
    values but no out-of-bounds writes. Rows past ``sum(m_counts)`` are neither
    read nor written. Returns the packed E2M1 rows
    (uint8 ``[rows, hidden // 2]``) and the scale surface (float8_e8m0fnu
    ``[1, grouped_scale_surface_elems(rows, E, hidden // 32)]``, padding entries
    zero), the GEMM's A operand and A scales. ``surface``, when
    given, is a zeroed uint8 buffer at least that long to write the scales into.
    """
    if not (row_map.dim() == 1 and row_map.dtype == torch.int32):
        raise ValueError(
            f"expected row_map.dim() == 1 and row_map.dtype == torch.int32, got {row_map.dtype}"
        )
    if not row_map.is_contiguous():
        raise ValueError("expected row_map.is_contiguous()")
    return _launch(
        x,
        row_map,
        m_counts,
        row_map.numel(),
        x.shape[1],
        None,
        *_GATHER_TILE,
        surface=surface,
        max_row_programs=_max_row_programs(),
    )


def swiglu_mxfp4_quant_grouped(
    gate_up: torch.Tensor,
    m_counts: torch.Tensor,
    swiglu_limit: Optional[float] = None,
    surface: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """SwiGLU of ``gate_up`` ``[rows, 2 * hidden]`` (gate first) as grouped
    MXFP4 A operands.

    Rows are grouped by expert in ``m_counts`` (int32 ``[E]``, device) order;
    rows past ``sum(m_counts)`` are neither read nor written. Returns what
    ``gather_mxfp4_quant_grouped`` returns, for ``hidden`` columns.
    """
    rows, width = gate_up.shape
    if width % 2:
        raise ValueError(f"expected width % 2 == 0, got {width}")
    if not (swiglu_limit is None or swiglu_limit > 0):
        raise ValueError(
            f"expected swiglu_limit is None or swiglu_limit > 0, got {swiglu_limit}"
        )
    return _launch(
        gate_up,
        None,
        m_counts,
        rows,
        width // 2,
        swiglu_limit,
        *_SWIGLU_TILE,
        surface=surface,
        max_row_programs=_max_row_programs(),
    )


def quantize_mxfp4_rows(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Row-major MXFP4 of the tokens ``x`` ``[tokens, hidden]`` (bf16 / fp16):
    packed E2M1 rows (uint8 ``[tokens, hidden // 2]``) and biased E8M0 exponents
    (uint8 ``[tokens, hidden // 32]``). Bit-exact with the rows and scales
    ``gather_mxfp4_quant_grouped`` produces, so quantizing before a token
    all-gather and gathering with ``gather_prequant_mxfp4_grouped`` equals
    gathering bf16 tokens and quantizing after."""
    if not (x.dim() == 2 and x.stride(1) == 1):
        raise ValueError(
            f"expected x.dim() == 2 and x.stride(1) == 1, got {x.stride()}"
        )
    if x.dtype not in (torch.bfloat16, torch.float16):
        raise ValueError(
            f"expected x.dtype in (torch.bfloat16, torch.float16), got {x.dtype}"
        )
    rows, hidden = x.shape
    if hidden % _GROUP:
        raise ValueError(f"expected hidden % _GROUP == 0, got {hidden}")
    num_groups = hidden // _GROUP
    q = torch.empty((rows, hidden // 2), dtype=torch.uint8, device=x.device)
    s = torch.empty((rows, num_groups), dtype=torch.uint8, device=x.device)
    if rows:
        block_m, groups_per_program, num_warps = _GATHER_TILE
        groups = min(groups_per_program, triton.next_power_of_2(num_groups))
        grid = (triton.cdiv(rows, block_m), triton.cdiv(num_groups, groups))
        _mxfp4_rows_kernel[grid](
            x,
            q,
            s,
            rows,
            x.stride(0),
            HIDDEN=hidden,
            BLOCK_M=block_m,
            GROUPS=groups,
            EPS=_EPS,
            num_warps=num_warps,
        )
    return q, s


def gather_prequant_mxfp4_grouped(
    x_q: torch.Tensor,
    x_scales: torch.Tensor,
    row_map: torch.Tensor,
    m_counts: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """``gather_mxfp4_quant_grouped`` for tokens already quantized by
    ``quantize_mxfp4_rows``: copies the packed rows ``x_q[row_map[r]]`` and writes
    their exponents into the grouped A-scale surface."""
    if not (row_map.dim() == 1 and row_map.dtype == torch.int32):
        raise ValueError(
            f"expected row_map.dim() == 1 and row_map.dtype == torch.int32, got {row_map.dtype}"
        )
    if not row_map.is_contiguous():
        raise ValueError("expected row_map.is_contiguous()")
    if not (x_q.dtype == torch.uint8 and x_scales.dtype == torch.uint8):
        raise ValueError(
            "expected x_q.dtype == torch.uint8 and x_scales.dtype == torch.uint8"
        )
    if not (x_scales.is_contiguous() and x_scales.shape[0] == x_q.shape[0]):
        raise ValueError(
            "expected x_scales.is_contiguous() and x_scales.shape[0] == x_q.shape[0]"
        )
    hidden = x_q.shape[1] * 2
    if not (x_scales.shape[1] == hidden // _GROUP):
        raise ValueError(
            f"expected x_scales.shape[1] == hidden // _GROUP, got {(x_scales.shape, hidden)}"
        )
    return _launch(
        x_q,
        row_map,
        m_counts,
        row_map.numel(),
        hidden,
        None,
        *_GATHER_TILE,
        x_scales=x_scales,
        max_row_programs=_max_row_programs(),
    )
