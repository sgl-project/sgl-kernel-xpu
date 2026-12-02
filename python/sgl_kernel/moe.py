import functools
import logging
from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, NamedTuple, Optional, Tuple

import torch

from .deepklox_flag import use_deepklox_api
from .deepklox_moe_act_quant import (
    deepklox_surface_rows,
    gather_mxfp4_quant_deepklox,
    gather_prequant_mxfp4_deepklox,
    swiglu_mxfp4_quant_deepklox,
    use_fused_act_quant,
    use_fused_gather_quant,
    use_moe_no_host_sync,
)
from .deepklox_utils import import_deepklox
from .gemm import sgl_per_token_group_quant_8bit, sgl_per_token_group_quant_fp4
from .moe_combine_triton import moe_combine, use_triton_combine
from .utils import is_xe2_arch, is_xe3_arch

logger = logging.getLogger(__name__)

_MOE_SCORING_FUNC_MAP = {
    "sigmoid": 0,
    "softmax": 1,
}

_MOE_BIASED_TOPK_SCORING_MAP = {
    "sigmoid": 0,
    "sqrtsoftplus": 1,
}


# ---------------------------------------------------------------------------
# deepklox grouped GEMM behind the MoE entry points (USE_DEEPKLOX=1, Xe3P only).
#
# fused_experts runs bf16 and per-tensor FP8 on deepklox itself and forwards
# the block-scaled formats (MXFP8, 128x128-block FP8, MXFP4) to
# cutlass_fused_experts_*, which own both backends for those formats.
#
# deepklox.moe_gemm reads B as a prepacked register image and its scales as
# padded device "surfaces" (deepklox/moe_scales.py). The caller packs the
# weights and their scales once, at weight-load time, with
# prepack_moe_weights_xe3 and prepack_moe_weight_scales_xe3; the entry points
# never pack them. The A scales depend on each call's per-expert token
# counts, so they are packed per call on the device, without reading the
# counts back to the host. The one host read is _routed_rows, for large eager
# calls only, and none with set_moe_no_host_sync.
# ---------------------------------------------------------------------------

_FP8_E4M3_MAX = 448.0
_FP8_BLOCK = 128  # deepklox fp8_block_moe: 1x128 A groups, 128x128 B blocks.
_MXFP8_MXFP4_GROUP = 32  # MXFP8 and MXFP4 use 1x32 groups on A and B.
_DEEPKLOX_SCALE_ALIGN = 64  # cutlass::moe::kScaleAlign
_DEEPKLOX_TENSOR_SCALE_K = 2  # cutlass::moe::kTensorScaleK
_DEEPKLOX_TENSOR_PADDED_N = 64  # cutlass::moe::kTensorPaddedScaleN
_DEEPKLOX_DIM_ALIGN = 32  # moe_gemm requires N % 32 == 0 and K % 32 == 0.
_DEEPKLOX_MXFP4_K_ALIGN = 64  # Prepacked MXFP4 weights use whole 64-element K atoms.
_E8M0_DTYPES = (torch.uint8, torch.float8_e8m0fnu)
# bf16 weights carry no scales to tell packed from natural layout, so
# prepack_moe_weights_xe3 marks what it returns.
_DEEPKLOX_PREPACKED_ATTR = "_sgl_deepklox_prepacked"
# Kinds owned by cutlass_fused_experts_*; fused_experts forwards them there.
_DEEPKLOX_BLOCK_SCALED = ("mxfp8", "fp8_block", "mxfp4")
# FP8 kinds fused_experts tries without block_shape, first fit wins. Packed
# MXFP8 and per-tensor scales are equally long when (K/32) * round_up(N, 64)
# == 128; no block_shape then means per-tensor, and MXFP8 must pass [1, 32].
_DEEPKLOX_FP8_KINDS_UNHINTED = ("fp8_block", "fp8_tensor", "mxfp8")
# Arbitrary floor on token-expert rows for reading the routed row count back
# to the host; smaller (decode-sized) calls run every row instead of syncing.
_DEEPKLOX_TRIM_MIN_ROWS = 4096


def _round_up(value: int, alignment: int) -> int:
    return (value + alignment - 1) // alignment * alignment


def _deepklox_enabled() -> bool:
    return use_deepklox_api() and is_xe3_arch()


def _unpacked_error(entry: str) -> ValueError:
    return ValueError(
        f"{entry} with USE_DEEPKLOX: pack the weights and scales at load time "
        "with prepack_moe_weights_xe3 and prepack_moe_weight_scales_xe3"
    )


def _reject_prepacked_on_native(w1: torch.Tensor, w2: torch.Tensor, entry: str):
    # The native kernels would read a prepacked image as a natural layout.
    if any(getattr(w, _DEEPKLOX_PREPACKED_ATTR, False) for w in (w1, w2)):
        raise ValueError(
            f"{entry}: w1/w2 are prepacked for deepklox, which cannot run this "
            "call (USE_DEEPKLOX off, not Xe3, non-bf16 activations, bias or shape)"
        )


def _deepklox_scale_grid(w: torch.Tensor, kind: str) -> Tuple[int, ...]:
    """The logical (unpacked) scale shape of `w` for `kind`."""
    E, N, K = w.shape
    if kind == "fp8_tensor":
        return (E,)
    if kind == "fp8_block":
        return (E, -(-N // _FP8_BLOCK), K // _FP8_BLOCK)
    if kind == "mxfp4":
        return (E, N, 2 * K // _MXFP8_MXFP4_GROUP)
    return (E, N, K // _MXFP8_MXFP4_GROUP)


def _deepklox_b_scale_numel(scale_grid: Tuple[int, ...]) -> int:
    if len(scale_grid) == 1:
        return scale_grid[0] * _DEEPKLOX_TENSOR_SCALE_K * _DEEPKLOX_TENSOR_PADDED_N
    E, scale_n, scale_k = scale_grid
    return E * scale_k * _round_up(scale_n, _DEEPKLOX_SCALE_ALIGN)


def _deepklox_dims_ok(w: torch.Tensor, kind: str) -> bool:
    _, N, K = w.shape
    if kind == "mxfp4":
        return N % _DEEPKLOX_DIM_ALIGN == 0 and (2 * K) % _DEEPKLOX_MXFP4_K_ALIGN == 0
    k_align = _FP8_BLOCK if kind == "fp8_block" else _DEEPKLOX_DIM_ALIGN
    return N % _DEEPKLOX_DIM_ALIGN == 0 and K % k_align == 0


def _as_int8_mxfp4_weight(weight: torch.Tensor) -> torch.Tensor:
    return weight.view(torch.int8) if weight.dtype == torch.uint8 else weight


def _deepklox_packed_kind(
    w1: torch.Tensor,
    w2: torch.Tensor,
    w1_scale: Optional[torch.Tensor],
    w2_scale: Optional[torch.Tensor],
    kinds: Tuple[str, ...],
    entry: str,
) -> Optional[str]:
    """The kind in `kinds` whose prepacked layout w1/w2 and their scales are
    in, or None when they fit none (the caller keeps its native kernels).

    Raises if the inputs are one of those kinds' unpacked layouts: running
    them natively would hide a missing prepack, and deepklox would read them
    as garbage.
    """
    if not _deepklox_enabled():
        return None
    if kinds == ("bf16",):
        marked = all(getattr(w, _DEEPKLOX_PREPACKED_ATTR, False) for w in (w1, w2))
        if not marked:
            raise _unpacked_error(entry)
        return "bf16" if all(_deepklox_dims_ok(w, "bf16") for w in (w1, w2)) else None
    if w1_scale is None or w2_scale is None:
        return None
    for kind in kinds:
        packed = unpacked = True
        for w, w_scale in ((w1, w1_scale), (w2, w2_scale)):
            grid = _deepklox_scale_grid(w, kind)
            fits = _deepklox_dims_ok(w, kind) and w_scale.dtype in (
                (torch.float32,) if kind == "fp8_block" else _E8M0_DTYPES
            )
            packed &= fits and tuple(w_scale.shape) == (_deepklox_b_scale_numel(grid),)
            unpacked &= fits and tuple(w_scale.shape) == grid
        if packed:
            return kind
        if unpacked:
            raise _unpacked_error(entry)
    return None


def prepack_moe_weights_xe3(w: torch.Tensor) -> torch.Tensor:
    """Pack fused_experts' or cutlass_fused_experts_*'s w1 or w2 for the
    deepklox grouped GEMM.

    Call once at weight-load time, when the MoE will run on deepklox
    (USE_DEEPKLOX=1 on Xe3). Takes [E, N, K] bf16 or float8_e4m3fn, or
    [E, N, K/2] MXFP4 (int8 or uint8) weights and returns a tensor of the same
    shape and dtype holding deepklox's register image
    (deepklox.prepack_moe_weights_xe3). Packing twice gives wrong results.
    Pass the returned tensor itself: bf16 weights are recognised as packed
    only by a mark on it.
    """
    deepklox = import_deepklox()
    iface = getattr(deepklox, "moe_gemm_interface", None)
    # An older _C reads B in its natural layout, so it would compute garbage
    # from every packed weight.
    if iface is not None and not getattr(iface, "_HAS_PREPACKED_B", True):
        raise ImportError(
            "deepklox._C predates the prepacked-B Xe3 moe_gemm (sycl-tla #1405); "
            "rebuild deepklox"
        )
    store = w.view(torch.uint8) if w.dtype == torch.int8 else w
    packed = deepklox.prepack_moe_weights_xe3(store).view(w.dtype)
    setattr(packed, _DEEPKLOX_PREPACKED_ATTR, True)
    return packed


def prepack_moe_weight_scales_xe3(scale_grid: torch.Tensor) -> torch.Tensor:
    """Pack w1_scale or w2_scale for the deepklox grouped GEMM.

    Call once at weight-load time, next to prepack_moe_weights_xe3. Takes the
    scale grid the MoE entry points document ([E, ceil(N/128), K/128] float32
    for FP8 block, [E, N, K/32] E8M0 for MXFP8 and MXFP4, [E] E8M0 for
    per-tensor FP8) and returns the flat B surface of
    deepklox.moe_scales.pack_moe_scales_xe3, in the same dtype.
    """
    if scale_grid.dim() == 1:
        # Per-tensor: one scale per expert, duplicated over the 2 x 64 stripe
        # the tensor-scaled kernel reads.
        return (
            scale_grid.view(-1, 1)
            .expand(-1, _DEEPKLOX_TENSOR_SCALE_K * _DEEPKLOX_TENSOR_PADDED_N)
            .contiguous()
            .reshape(-1)
        )
    E, scale_n, scale_k = scale_grid.shape
    packed = torch.zeros(
        (E, scale_k, _round_up(scale_n, _DEEPKLOX_SCALE_ALIGN)),
        dtype=scale_grid.dtype,
        device=scale_grid.device,
    )
    packed[:, :, :scale_n] = scale_grid.transpose(1, 2)
    return packed.reshape(-1)


class MoeWeightQuantization(str, Enum):
    FP8_BLOCK = "fp8_block"
    MXFP8 = "mxfp8"
    MXFP4 = "mxfp4"


class MoeWeightLayout(str, Enum):
    STANDARD = "standard"
    PREPACKED = "prepacked"


class MoeWeightPlan(NamedTuple):
    quantization: MoeWeightQuantization
    weight_layout: MoeWeightLayout
    scale_layout: MoeWeightLayout


def _moe_weight_scale_spec(
    quantization: MoeWeightQuantization, weight: torch.Tensor
) -> Tuple[Tuple[int, int, int], Tuple[torch.dtype, ...], int]:
    if weight.ndim != 3:
        raise ValueError(f"MoE weights must be rank 3, got shape {tuple(weight.shape)}")

    experts, n, k = weight.shape
    if quantization == MoeWeightQuantization.FP8_BLOCK:
        if weight.dtype != torch.float8_e4m3fn:
            raise ValueError("FP8 block MoE weights must use float8_e4m3fn")
        k_alignment = _FP8_BLOCK
        scale_shape = (
            experts,
            _round_up(n, _FP8_BLOCK) // _FP8_BLOCK,
            k // _FP8_BLOCK,
        )
        scale_dtypes = (torch.float32,)
    elif quantization == MoeWeightQuantization.MXFP8:
        if weight.dtype != torch.float8_e4m3fn:
            raise ValueError("MXFP8 MoE weights must use float8_e4m3fn")
        k_alignment = _MXFP8_MXFP4_GROUP
        scale_shape = (experts, n, k // _MXFP8_MXFP4_GROUP)
        scale_dtypes = _E8M0_DTYPES
    elif quantization == MoeWeightQuantization.MXFP4:
        if weight.dtype not in (torch.int8, torch.uint8):
            raise ValueError("MXFP4 MoE weights must use int8 or uint8")
        k *= 2
        k_alignment = _DEEPKLOX_MXFP4_K_ALIGN
        scale_shape = (experts, n, k // _MXFP8_MXFP4_GROUP)
        scale_dtypes = _E8M0_DTYPES
    else:
        raise NotImplementedError("Unsupported MOE quantization", quantization)

    group_size = (
        _FP8_BLOCK
        if quantization == MoeWeightQuantization.FP8_BLOCK
        else _MXFP8_MXFP4_GROUP
    )
    if k % group_size:
        raise ValueError(
            f"{quantization.value} MoE K dimension {k} must be divisible by {group_size}"
        )
    return scale_shape, scale_dtypes, k_alignment


def _validate_moe_weight_inputs(
    quantization: MoeWeightQuantization,
    weights: Tuple[torch.Tensor, torch.Tensor],
    scales: Tuple[torch.Tensor, torch.Tensor],
) -> bool:
    if len(weights) != 2 or len(scales) != 2:
        raise ValueError("MoE weight preparation requires two weights and two scales")

    aligned = True
    device = weights[0].device
    for weight, scale in zip(weights, scales):
        if weight.device != device or scale.device != device:
            raise ValueError("MoE weights and scales must be on the same device")
        scale_shape, scale_dtypes, k_alignment = _moe_weight_scale_spec(
            quantization, weight
        )
        if scale.dtype not in scale_dtypes:
            expected = ", ".join(str(dtype) for dtype in scale_dtypes)
            raise ValueError(
                f"{quantization.value} MoE scales must use {expected}, got {scale.dtype}"
            )
        if tuple(scale.shape) != scale_shape:
            raise ValueError(
                f"{quantization.value} MoE scales must have shape {scale_shape}, "
                f"got {tuple(scale.shape)}"
            )
        logical_k = weight.shape[-1] * (
            2 if quantization == MoeWeightQuantization.MXFP4 else 1
        )
        aligned = aligned and weight.shape[1] % _DEEPKLOX_DIM_ALIGN == 0
        aligned = aligned and logical_k % k_alignment == 0
    if weights[0].shape[0] != weights[1].shape[0]:
        raise ValueError("MoE weight pairs must have the same number of experts")
    return aligned


def get_moe_weight_plan(
    quantization: str,
    weights: Tuple[torch.Tensor, torch.Tensor],
    scales: Tuple[torch.Tensor, torch.Tensor],
    has_bias: bool = False,
) -> MoeWeightPlan:
    """Plan layouts for two expert weights and their scales.

    ``quantization`` is ``fp8_block``, ``mxfp8``, or ``mxfp4``. FP8 weights use
    ``[E, N, K]`` E4M3 tensors; MXFP4 weights use packed int8/uint8 tensors.
    Scales use the corresponding FP32 block grid or E8M0 group grid.
    """
    try:
        quantization = MoeWeightQuantization(quantization)
    except ValueError as exc:
        supported = ", ".join(item.value for item in MoeWeightQuantization)
        raise ValueError(
            f"Unsupported MoE quantization {quantization!r}; expected one of {supported}"
        ) from exc

    aligned = _validate_moe_weight_inputs(quantization, weights, scales)
    deepklox = use_deepklox_api() and is_xe3_arch()
    if deepklox and not (aligned and not has_bias):
        _warn_native_moe_fallback(
            quantization.value,
            tuple(tuple(w.shape) for w in weights),
            _moe_weight_scale_spec(quantization, weights[0])[2],
            "a bias" if has_bias else "N or K off deepklox's alignment",
        )
    layout = (
        MoeWeightLayout.PREPACKED
        if deepklox and not has_bias and aligned
        else MoeWeightLayout.STANDARD
    )
    return MoeWeightPlan(quantization, layout, layout)


@functools.lru_cache(maxsize=None)
def _warn_native_moe_fallback(
    quantization: str, shapes: tuple, k_alignment: int, reason: str
) -> None:
    # Once per shape: every MoE layer of a model plans the same shapes.
    logger.warning(
        "USE_DEEPKLOX is set but the %s MoE weights %s run on sgl-kernel-xpu's "
        "native kernels: %s (deepklox needs N %% %d == 0 and K %% %d == 0, K "
        "counted in elements)",
        quantization,
        shapes,
        reason,
        _DEEPKLOX_DIM_ALIGN,
        k_alignment,
    )


def prepare_moe_weights(
    plan: MoeWeightPlan,
    weights: Tuple[torch.Tensor, torch.Tensor],
    scales: Tuple[torch.Tensor, torch.Tensor],
) -> Tuple[Tuple[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor]]:
    """Prepare a weight pair according to its plan, returning new tensors atomically."""
    aligned = _validate_moe_weight_inputs(plan.quantization, weights, scales)
    if plan.weight_layout != plan.scale_layout:
        raise ValueError("MoE weight and scale layouts must match")
    if plan.weight_layout == MoeWeightLayout.STANDARD:
        return weights, scales
    if plan.weight_layout != MoeWeightLayout.PREPACKED:
        raise ValueError(f"Unsupported MoE weight layout: {plan.weight_layout}")
    if not aligned:
        raise ValueError("The supplied tensors do not satisfy the planned MoE layout")

    prepared_weights = tuple(prepack_moe_weights_xe3(w) for w in weights)
    prepared_scales = tuple(prepack_moe_weight_scales_xe3(s) for s in scales)
    return prepared_weights, prepared_scales


def _deepklox_pack_a_scales(a_scale: torch.Tensor, m_counts: torch.Tensor):
    """Pack the A scales into deepklox's A surface on the device.

    a_scale is [rows, scale_k] for the group-scaled kinds or [rows] for
    per-tensor FP8, rows grouped by expert in m_counts order. Expert e owns a
    block of scale_k * padded_e entries (padded_e = m_counts[e] rounded up to
    64) in which (row j, k) sits at j + k * padded_e; per-tensor stores each
    row's scale twice (scale_k = 2). The surface is sized for the worst-case
    padding, rows + 63 * E (rounded down to 64), so its size does not depend
    on the counts; moe_gemm only bounds-checks the size and reads each
    expert's block from the device counts. Its rank tells moe_gemm the scale
    kind: 1-D for per-tensor, 2-D otherwise.

    On XPU this is one kernel launch (deepklox_pack_a_scales); the torch-op
    path below is the CPU reference the tests check against deepklox's packer.
    """
    per_tensor = a_scale.dim() == 1
    rows = a_scale.shape[0]
    scale_k = _DEEPKLOX_TENSOR_SCALE_K if per_tensor else a_scale.shape[1]
    num_experts = m_counts.numel()
    surface_rows = (
        (rows + (_DEEPKLOX_SCALE_ALIGN - 1) * num_experts)
        // _DEEPKLOX_SCALE_ALIGN
        * _DEEPKLOX_SCALE_ALIGN
    )
    if a_scale.device.type == "xpu":
        src = a_scale.view(torch.uint8) if a_scale.element_size() == 1 else a_scale
        surface = torch.empty(
            scale_k * surface_rows, dtype=src.dtype, device=a_scale.device
        )
        torch.ops.sgl_kernel.deepklox_pack_a_scales.default(
            src.contiguous(), m_counts.to(torch.int32), scale_k, surface
        )
        surface = surface.view(a_scale.dtype)
        return surface if per_tensor else surface.unsqueeze(0)
    if per_tensor:
        a_scale = a_scale.unsqueeze(1).expand(-1, _DEEPKLOX_TENSOR_SCALE_K)
    store = a_scale.view(torch.uint8) if a_scale.element_size() == 1 else a_scale
    device = a_scale.device
    if not rows:
        surface = torch.zeros(scale_k * surface_rows, dtype=store.dtype, device=device)
    else:
        # Gather each surface entry from its (expert, row, k) source, so the only
        # write is the contiguous surface.
        counts = m_counts.to(torch.int64)
        padded = (counts + _DEEPKLOX_SCALE_ALIGN - 1) // _DEEPKLOX_SCALE_ALIGN
        padded = padded * _DEEPKLOX_SCALE_ALIGN
        block_end = scale_k * torch.cumsum(padded, 0)
        pos = torch.arange(scale_k * surface_rows, device=device)
        # Empty experts own no entries; positions past the last block are padding.
        expert = torch.searchsorted(block_end, pos, right=True)
        e = expert.clamp(max=num_experts - 1)
        local = pos - (block_end - scale_k * padded).index_select(0, e)
        stride = padded.index_select(0, e).clamp(min=1)
        k, j = local // stride, local % stride
        valid = (expert < num_experts) & (j < counts.index_select(0, e))
        row = (torch.cumsum(counts, 0) - counts).index_select(0, e) + j
        src = row.clamp(max=rows - 1) * scale_k + k.clamp(max=scale_k - 1)
        surface = store.reshape(-1).index_select(0, src)
        surface = torch.where(valid, surface, torch.zeros_like(surface))
    surface = surface.view(a_scale.dtype)
    return surface if per_tensor else surface.unsqueeze(0)


def _per_token_quant_fp8_e8m0(x: torch.Tensor):
    """Per-token FP8 quant with a power-of-two scale, as deepklox's per-tensor
    kind reads it. Returns (x_q float8_e4m3fn [M, K], x_s float8_e8m0fnu [M]).

    On XPU this is one kernel launch (deepklox_quant_fp8_per_token)."""
    if x.device.type == "xpu":
        x_q = torch.empty(x.shape, dtype=torch.float8_e4m3fn, device=x.device)
        x_s = torch.empty(x.shape[0], dtype=torch.uint8, device=x.device)
        torch.ops.sgl_kernel.deepklox_quant_fp8_per_token.default(
            x.contiguous(), x_q, x_s
        )
        return x_q, x_s.view(torch.float8_e8m0fnu)
    amax = x.abs().amax(dim=-1).float().clamp_(min=1e-10)
    # ceil(log2(v)) exactly, as the kernel computes it: v = m * 2^e, m in [0.5, 1).
    m, e = torch.frexp(amax / _FP8_E4M3_MAX)
    scale = torch.exp2((e - (m == 0.5).to(e.dtype)).float())
    x_q = (
        (x.float() / scale.unsqueeze(-1))
        .clamp_(-_FP8_E4M3_MAX, _FP8_E4M3_MAX)
        .to(torch.float8_e4m3fn)
    )
    return x_q, scale.to(torch.float8_e8m0fnu)


def _deepklox_quantize_a(a: torch.Tensor, quant: str):
    """quant(a) and its logical scales, as the kind's kernel reads them."""
    if quant == "mxfp4":
        a_q, a_scale = sgl_per_token_group_quant_fp4(a, group_size=_MXFP8_MXFP4_GROUP)
        return a_q, a_scale.view(torch.float8_e8m0fnu)
    if quant == "mxfp8":
        a_q, a_scale = _per_token_group_quant_mxfp8(a, group_size=_MXFP8_MXFP4_GROUP)
        return a_q, a_scale.view(torch.float8_e8m0fnu)
    if quant == "fp8_tensor":
        return _per_token_quant_fp8_e8m0(a)
    a_q = torch.empty(a.shape, device=a.device, dtype=torch.float8_e4m3fn)
    a_scale = torch.empty(
        (a.shape[0], a.shape[1] // _FP8_BLOCK), device=a.device, dtype=torch.float32
    )
    sgl_per_token_group_quant_8bit(
        a,
        a_q,
        a_scale,
        _FP8_BLOCK,
        1e-10,
        -_FP8_E4M3_MAX,
        _FP8_E4M3_MAX,
        False,  # scale_ue8m0
        False,  # fuse_silu_and_mul
        None,  # masked_m
        False,  # enable_v2: v1 writes row-major scales
    )
    return a_q, a_scale


def _deepklox_grouped_gemm(
    out: torch.Tensor,
    a: torch.Tensor | Tuple[torch.Tensor, torch.Tensor],
    w: torch.Tensor,
    w_scale: Optional[torch.Tensor],
    m_counts: torch.Tensor,
    quant: str,
) -> None:
    """out[rows of expert e] = quant(a)[rows of e] @ w[e].T via deepklox.moe_gemm.
    w and w_scale are prepacked."""
    if quant == "bf16":
        import_deepklox().moe_gemm(a.contiguous(), w, m_counts=m_counts, out=out)
        return
    if isinstance(a, tuple):
        a_q, a_scale = a
        a_scale = a_scale.view(torch.float8_e8m0fnu)
    else:
        a_q, a_scale = _deepklox_quantize_a(a.contiguous(), quant)
    _deepklox_quantized_gemm(
        out,
        a_q,
        _deepklox_pack_a_scales(a_scale, m_counts),
        w,
        w_scale,
        m_counts,
        quant,
    )


def _deepklox_quantized_gemm(
    out: torch.Tensor,
    a_q: torch.Tensor,
    a_surface: torch.Tensor,
    w: torch.Tensor,
    w_scale: torch.Tensor,
    m_counts: torch.Tensor,
    quant: str,
) -> None:
    """deepklox.moe_gemm on quantized A with its scales already in the surface."""
    if quant == "mxfp4":
        w = w.view(torch.uint8)
    if quant != "fp8_block":
        w_scale = w_scale.view(torch.float8_e8m0fnu)
    import_deepklox().moe_gemm(
        a_q,
        w,
        a_scale=a_surface,
        b_scale=w_scale,
        m_counts=m_counts,
        out=out,
    )


def _validate_moe_activation(
    activation: str,
    gemm1_alpha: Optional[float],
    gemm1_limit: Optional[float],
    swiglu_limit: Optional[float],
) -> None:
    assert activation in (
        "silu",
        "gelu",
        "relu2",
    ), f"Only silu, gelu and relu2 are supported but got {activation}"
    if activation in ("gelu", "relu2"):
        assert (
            gemm1_alpha is None and gemm1_limit is None and swiglu_limit is None
        ), f"{activation} cannot be combined with a SwiGLU alpha or clamp"
    elif gemm1_alpha is not None:
        assert gemm1_limit is not None and swiglu_limit is None, (
            "GPT-OSS SwiGLU requires gemm1_alpha and gemm1_limit, "
            "and cannot use swiglu_limit"
        )
    else:
        assert (
            gemm1_limit is None
        ), "gemm1_limit requires gemm1_alpha for GPT-OSS SwiGLU"


def _moe_unfused_activation(
    gemm1_out: torch.Tensor,
    activation: str,
    gemm1_alpha: Optional[float],
    gemm1_limit: Optional[float],
    swiglu_limit: Optional[float],
) -> torch.Tensor:
    """The activation between two grouped GEMMs that fuse none (deepklox's,
    and the cutlass wrappers' native ones), with the same kernels as
    fused_experts' unfused path."""
    if activation == "relu2":
        return torch.square(torch.relu(gemm1_out))
    if activation == "silu" and gemm1_alpha is not None:
        return torch.ops.sgl_kernel.swiglu_gpt_oss_sigmoid_alpha(
            gemm1_out, gemm1_alpha, gemm1_limit
        )
    out = gemm1_out.new_empty(gemm1_out.shape[0], gemm1_out.shape[1] // 2)
    if activation == "gelu":
        torch.ops.sgl_kernel.gelu_tanh_and_mul(out, gemm1_out)
    elif swiglu_limit is not None:
        torch.ops.sgl_kernel.silu_and_mul_clamp(out, gemm1_out, swiglu_limit)
    else:
        torch.ops.sgl_kernel.silu_and_mul(out, gemm1_out)
    return out


def _routed_rows(m_counts: torch.Tensor, num_rows: int) -> int:
    """How many leading rows of the expert-grouped activations hold routes.

    prepare_moe_input drops the -1 ids expert parallelism gives other ranks'
    experts and packs the rest from row 0, so the rows past sum(m_counts) are
    never read by moe_gemm or the combine. Reading the sum back syncs with the
    host, so small calls, graph capture and set_moe_no_host_sync
    keep every row: the producers skip the rows past the device count, the
    buffers are sized for all of them."""
    if _keep_all_rows(num_rows, m_counts.device):
        return num_rows
    return int(m_counts.sum())


def _keep_all_rows(num_rows: int, device: torch.device) -> bool:
    """Whether a call keeps every expert-grouped row instead of trimming to the
    routed count read back from the device (see _routed_rows)."""
    return (
        num_rows < _DEEPKLOX_TRIM_MIN_ROWS
        or use_moe_no_host_sync()
        or (device.type == "xpu" and torch.xpu.is_current_stream_capturing())
    )


def _zeroed_moe_scratch(
    *,
    num_experts: int,
    num_rows: int,
    k: int,
    n: int,
    with_surfaces: bool,
    device: torch.device,
) -> Tuple[torch.Tensor, ...]:
    """prepare_moe_input's zero-initialized outputs (int32 counts [E], problem
    sizes [E, 3] twice) and, when every row is kept, the two deepklox A-scale
    surfaces (GEMM1 over k, GEMM2 over n), all carved from one zeroed buffer."""
    # Rows are trimmed to the routed count only on large eager calls (_routed_rows),
    # where sizing the surfaces for every row would zero far more than is used.
    keep_all_rows = _keep_all_rows(num_rows, device)
    surface_rows = deepklox_surface_rows(num_rows, num_experts)
    sizes = [num_experts * 7 * 4]
    if with_surfaces and keep_all_rows:
        sizes += [
            k // _MXFP4_BLOCK_SIZE * surface_rows,
            n // _MXFP4_BLOCK_SIZE * surface_rows,
        ]
    # 256-byte aligned pieces, so each surface starts as aligned as its own allocation would.
    starts = [0]
    for size in sizes[:-1]:
        starts.append(starts[-1] + (size + 255) // 256 * 256)
    scratch = torch.zeros(starts[-1] + sizes[-1], dtype=torch.uint8, device=device)
    meta = scratch[: sizes[0]].view(torch.int32)
    counts = meta[:num_experts]
    problem_sizes1 = meta[num_experts : 4 * num_experts].view(num_experts, 3)
    problem_sizes2 = meta[4 * num_experts :].view(num_experts, 3)
    surfaces = [scratch[s : s + size] for s, size in zip(starts[1:], sizes[1:])]
    a_surface, act_surface = surfaces if surfaces else (None, None)
    return counts, problem_sizes1, problem_sizes2, a_surface, act_surface


def _deepklox_fused_moe(
    rep_a: Optional[torch.Tensor | Tuple[torch.Tensor, torch.Tensor]],
    w1: torch.Tensor,
    w2: torch.Tensor,
    w1_scale: Optional[torch.Tensor],
    w2_scale: Optional[torch.Tensor],
    quant: str,
    m_counts: torch.Tensor,
    c_map: torch.Tensor,
    topk_weights: torch.Tensor,
    out: torch.Tensor,
    activation: str,
    gemm1_alpha: Optional[float],
    gemm1_limit: Optional[float],
    swiglu_limit: Optional[float],
    routed_scaling_factor: Optional[float],
    cache3: Optional[torch.Tensor] = None,
    gemm1_a: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    act_surface: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Both MoE GEMMs on deepklox from expert-grouped activations (bf16, or
    prequantized MXFP4 with its scales), then the weighted combine into out.
    gemm1_a, given instead of rep_a, is the first GEMM's quantized A and its
    scale surface (gather_mxfp4_quant_deepklox), already cut to the routed rows."""
    assert (rep_a is None) != (gemm1_a is None)
    if gemm1_a is not None:
        rows = gemm1_a[0].shape[0]
    else:
        rows = _routed_rows(
            m_counts, (rep_a[0] if isinstance(rep_a, tuple) else rep_a).shape[0]
        )
        if isinstance(rep_a, tuple):
            rep_a = tuple(t[:rows] for t in rep_a)
        else:
            rep_a = rep_a[:rows]
    if rows == 0:
        # Every route went to another rank's experts.
        return out.zero_()
    if cache3 is not None:
        cache3 = cache3[:rows]
    cache1 = torch.empty((rows, w1.shape[1]), device=out.device, dtype=out.dtype)
    if gemm1_a is not None:
        _deepklox_quantized_gemm(cache1, *gemm1_a, w1, w1_scale, m_counts, quant)
    else:
        _deepklox_grouped_gemm(cache1, rep_a, w1, w1_scale, m_counts, quant)
    if cache3 is None:
        cache3 = torch.empty((rows, w2.shape[1]), device=out.device, dtype=out.dtype)
    if (
        quant == "mxfp4"
        and activation == "silu"
        and gemm1_alpha is None
        and cache1.device.type == "xpu"
        and use_fused_act_quant()
    ):
        # One launch for the activation, its MXFP4 quantization and the A-scale
        # surface, instead of activation + quantize + pack_a_scales.
        a_q, a_surface = swiglu_mxfp4_quant_deepklox(
            cache1, m_counts.to(torch.int32), swiglu_limit, surface=act_surface
        )
        _deepklox_quantized_gemm(cache3, a_q, a_surface, w2, w2_scale, m_counts, quant)
    else:
        cache2 = _moe_unfused_activation(
            cache1, activation, gemm1_alpha, gemm1_limit, swiglu_limit
        )
        _deepklox_grouped_gemm(cache3, cache2, w2, w2_scale, m_counts, quant)
    if out.device.type == "xpu" and use_triton_combine():
        moe_combine(cache3, out, c_map, topk_weights, routed_scaling_factor)
        return out
    torch.ops.sgl_kernel.apply_shuffle_mul_sum.default(
        cache3,
        out,
        c_map,
        1.0 if routed_scaling_factor is None else routed_scaling_factor,
        topk_weights,
    )
    return out


def _mxfp4_e8m0_to_fp32(scale: torch.Tensor) -> torch.Tensor:
    """Decode E8M0 exponent-byte MXFP4 block scales into fp32 direct
    multipliers: value = 2^(byte - 127) (OCP MX spec bias 127; byte 0xFF is
    reserved/NaN and is not special-cased here).

    moe_grouped_mm_nt_xe35_mxfp4_w4a16 (Xe3/CRI) requires pre-decoded fp32
    scales -- unlike moe_grouped_mm_nt_xe20_w4a16 (Xe2/BMG), which decodes
    E8M0 bytes on-device as part of a fused dequant trick. This helper
    bridges that gap so callers can keep passing raw E8M0 bytes/
    torch.float8_e8m0fnu regardless of target architecture.

    Uses exp2 rather than a (byte << 23) bit-cast: the bit-cast trick maps
    byte=0 (true value 2^-127, representable as an fp32 subnormal) to a hard
    zero, because an all-zero IEEE-754 exponent field means subnormal/zero,
    not "unbiased exponent -127". exp2 rounds to the correct subnormal
    instead.
    """
    byte = scale.view(torch.uint8) if scale.dtype == torch.float8_e8m0fnu else scale
    return torch.exp2(byte.to(torch.float32) - 127.0)


def _apply_per_expert_channel_gather(
    x: torch.Tensor,
    perm: torch.Tensor,
    rows_per_expert: torch.Tensor,
    num_experts: int,
) -> torch.Tensor:
    """Gather channels of `x` per contiguous expert row-block according to a
    per-expert permutation.

    Used to implement GPTQ desc_act/g_idx support: weights are sorted by
    g_idx at weight-load time (so their K-dim is contiguous per quantization
    group), and the corresponding activation slice for each expert must be
    re-ordered the same way before the 4-bit GEMM. `x` rows are already
    grouped contiguously by expert (as produced by
    scatter_tokens_to_experts/prepare_moe_input), and `rows_per_expert` gives
    the row count for each expert (not cumulative offsets).

    - x: [total_rows, C] activation slice for one GEMM.
    - perm: [num_experts, C] int64/int32 per-expert channel permutation;
      out[:, c'] = x[:, perm[e, c']] for expert e's row block.
    - rows_per_expert: [num_experts] int32 row count per expert.
    """
    expert_ids = torch.repeat_interleave(
        torch.arange(num_experts, device=x.device),
        rows_per_expert.to(torch.int64),
        output_size=x.size(0),
    )
    return x.gather(1, perm.index_select(0, expert_ids))


def moe_align_block_size(
    topk_ids,
    num_experts,
    block_size,
    sorted_token_ids,
    experts_ids,
    num_tokens_post_pad,
    cumsum_buffer,
    pad_sorted_token_ids=False,
):
    torch.ops.sgl_kernel.moe_align_block_size.default(
        topk_ids,
        num_experts,
        block_size,
        sorted_token_ids,
        experts_ids,
        num_tokens_post_pad,
        cumsum_buffer,
        pad_sorted_token_ids,
    )


def topk_softmax(
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    gating_output: float,
    renormalize: bool = False,
) -> None:
    torch.ops.sgl_kernel.topk_softmax.default(
        topk_weights, topk_ids, gating_output, renormalize
    )


@dataclass(frozen=True)
class MuseRoutingOptions:
    """Options of the Muse-Spark sigmoid top-k routing (see ``topk_sigmoid``).

    ``router_output_multiplier`` scales the logits before the sigmoid.
    ``division_eps`` is added to the renormalization denominator.
    ``local_expert_mapping`` is an int32 ``[num_experts]`` global->local expert id
    table. ``num_valid_tokens`` is a device int32 scalar: rows at or after it get
    id -1 and weight 0.
    """

    router_output_multiplier: float = 1.0
    division_eps: float = 1e-20
    local_expert_mapping: Optional[torch.Tensor] = None
    num_valid_tokens: Optional[torch.Tensor] = None


def topk_sigmoid(
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    gating_output: torch.Tensor,
    renormalize: bool = False,
    correction_bias: Optional[torch.Tensor] = None,
    routed_scaling_factor: float = 1.0,
    num_fused_shared_experts: int = 0,
    muse_routing: Optional[MuseRoutingOptions] = None,
) -> None:
    """Sigmoid top-k routing.

    ``muse_routing=None`` runs the plain sigmoid top-k op.

    A ``MuseRoutingOptions`` runs the Muse-Spark routing op
    (``topk_sigmoid.muse_routing``): XPU tensors, <= 256 experts, top-k <= 8 and
    ``num_fused_shared_experts == 0`` (otherwise ``ValueError``).
    ``routed_scaling_factor`` is Muse's ``route_scale``.
    """
    if muse_routing is None:
        torch.ops.sgl_kernel.topk_sigmoid.default(
            topk_weights,
            topk_ids,
            gating_output,
            renormalize,
            correction_bias,
            routed_scaling_factor,
            num_fused_shared_experts,
        )
        return
    if num_fused_shared_experts != 0:
        raise ValueError("muse_routing does not support fused shared experts")
    torch.ops.sgl_kernel.topk_sigmoid.muse_routing(
        topk_weights,
        topk_ids,
        gating_output,
        renormalize,
        correction_bias,
        routed_scaling_factor,
        muse_routing.router_output_multiplier,
        muse_routing.division_eps,
        muse_routing.local_expert_mapping,
        muse_routing.num_valid_tokens,
    )


def hash_topk(
    router_logits: torch.Tensor,
    input_ids: torch.Tensor,
    tid2eid: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    routed_scaling_factor: float = 1.0,
    scoring_func: str = "sqrtsoftplus",
) -> None:

    assert (
        scoring_func == "sqrtsoftplus"
    ), "hash_topk only supports scoring_func of 'sqrtsoftplus'"
    torch.ops.sgl_kernel.hash_topk.default(
        router_logits,
        input_ids,
        tid2eid,
        topk_weights,
        topk_ids,
        routed_scaling_factor,
    )


def moe_sum_reduce(
    input_tensor,
    output_tensor,
    routed_scaling_factor=0,
):
    torch.ops.sgl_kernel.moe_sum_reduce.default(
        input_tensor,
        output_tensor,
        routed_scaling_factor,
    )


def swiglu_gpt_oss_sigmoid_alpha(x, gemm1_alpha, gemm1_limit):
    assert gemm1_limit > 0, f"gemm1_limit must be positive, got {gemm1_limit}"
    assert x.dim() == 2, f"x must be 2D [B, 2H], got {x.dim()}D"
    assert (
        x.size(1) % 2 == 0
    ), f"Last dim must be even for gate/up split, got {x.size(1)}"
    return torch.ops.sgl_kernel.swiglu_gpt_oss_sigmoid_alpha.default(
        x,
        gemm1_alpha,
        gemm1_limit,
    )


def moe_sum(
    input_tensor: torch.Tensor,
    output_tensor: torch.Tensor,
):
    torch.ops.sgl_kernel.moe_sum.default(
        input_tensor,
        output_tensor,
    )


def moe_fused_gate(
    input_tensor,
    bias: Optional[torch.Tensor],
    num_expert_group,
    topk_group,
    topk,
    renormalize=True,
    scoring_func="sigmoid",
    num_fused_shared_experts=0,
    routed_scaling_factor=0,
    apply_routed_scaling_factor_on_output=False,
):
    # This fused kernel function is used to select topk expert in a hierarchical 2-layer fashion
    # it split group of expert into num_expert_group, and use top2 expert weight sum in each group
    # as the group weight to select expert groups and then select topk experts within the selected groups
    # the #experts is decided by the input tensor shape and we currently only support power of 2 #experts
    # and #experts should be divisible by num_expert_group. #expert/num_expert_group <= 32 is limited for now.
    # for non-supported case, we suggest to use the biased_grouped_topk func in sglang.srt.layers.moe.topk
    # num_fused_shared_experts: if > 0, the last several experts will be
    #   replaced with shared experts. the shared experts will be divided by the
    #   routed_scaling_factor - this is intended to cancel out later when routed+shared
    #   output is scaled so that shared experts are not scaled.
    # routed_scaling_factor: if > 0, the experts will be scaled by this factor
    # apply_routed_scaling_factor_on_output: if true, output will be
    #   scaled by the routed_scaling_factor
    # renormalize: if true, normalize selected topk weights by their sum
    scoring_func_int = _MOE_SCORING_FUNC_MAP.get(scoring_func.lower())
    if scoring_func_int is None:
        raise ValueError(
            f"Unknown scoring_func '{scoring_func}', must be one of {list(_MOE_SCORING_FUNC_MAP.keys())}"
        )
    return torch.ops.sgl_kernel.moe_fused_gate.default(
        input_tensor,
        bias,
        num_expert_group,
        topk_group,
        topk,
        num_fused_shared_experts,
        scoring_func_int,
        renormalize,
        routed_scaling_factor,
        apply_routed_scaling_factor_on_output,
    )


def biased_topk(
    input_tensor,
    bias,
    output,
    indices,
    topk,
    scoring_func,
    num_fused_shared_experts=0,
    renormalize=False,
    routed_scaling_factor=1.0,
    apply_routed_scaling_factor_on_output=False,
):
    scoring_func_int = _MOE_BIASED_TOPK_SCORING_MAP.get(scoring_func.lower())
    if scoring_func_int is None:
        raise ValueError(
            f"Unknown scoring_func '{scoring_func}', must be one of {list(_MOE_BIASED_TOPK_SCORING_MAP.keys())}"
        )

    torch.ops.sgl_kernel.biased_topk.default(
        input_tensor,
        bias,
        output,
        indices,
        topk,
        scoring_func_int,
        num_fused_shared_experts,
        renormalize,
        routed_scaling_factor,
        apply_routed_scaling_factor_on_output,
    )


def fp8_blockwise_scaled_grouped_mm(
    output,
    a_ptrs,
    b_ptrs,
    out_ptrs,
    a_scales_ptrs,
    b_scales_ptrs,
    a,
    b,
    scales_a,
    scales_b,
    stride_a,
    stride_b,
    stride_c,
    layout_sfa,
    layout_sfb,
    problem_sizes,
    expert_offsets,
    workspace,
):
    torch.ops.sgl_kernel.fp8_blockwise_scaled_grouped_mm.default(
        output,
        a_ptrs,
        b_ptrs,
        out_ptrs,
        a_scales_ptrs,
        b_scales_ptrs,
        a,
        b,
        scales_a,
        scales_b,
        stride_a,
        stride_b,
        stride_c,
        layout_sfa,
        layout_sfb,
        problem_sizes,
        expert_offsets,
        workspace,
    )


def mxfp4_blockwise_scaled_grouped_mm(
    output,
    a_ptrs,
    b_ptrs,
    out_ptrs,
    a_scales_ptrs,
    b_scales_ptrs,
    a,
    b,
    scales_a,
    scales_b,
    problem_sizes,
    expert_offsets,
    workspace,
    rows_per_expert=None,
    bias=None,
):
    """MXFP4 x MXFP4 block-scaled grouped GEMM (E2M1 data, UE8M0 scales, block 32).

    Flat-2D mode (empty pointer tables, ``a`` [sum(M), K/2], row-major ``scales_a``
    [sum(M), K/32], ``b`` [E, N, K/2], row-major ``scales_b`` [E, N, K/32] or its N-dense
    ``[E, K/32, N].transpose(1, 2)`` view, tokens of expert e starting at
    ``expert_offsets[e]``) with a bfloat16 ``output`` runs on the vLLM Xe3 grouped-GEMM
    collective. An fp32 ``output`` or a caller-built pointer table runs on the
    pointer-table CUTLASS mainloop.

    ``rows_per_expert`` (int32 [E], on device) selects a sync-free mode: pointer tables,
    ``problem_sizes``, ``expert_offsets`` and ``workspace`` are ignored (pass empty
    tensors), N/K/E come from the shapes, ``output`` is bf16 [total_M, N], and
    ``scales_b`` must be N-dense ([E, K/32, N] contiguous, or the [E, N, K/32] transposed view; row-major
    [E, N, K/32] is only accepted by the flat mode, which transposes it), and ``scales_a`` must already be MN-major: [padded_M, K/32] holding, per expert, a
    K/32 x round_up(M_e, 4) block with M fastest. ``bias`` (fp32 [total_M, N]) is added
    to the result. The caller guarantees ``sum(rows_per_expert) <= total_M`` and that
    ``scales_a`` has at least ``sum(round_up(M_e, 4))`` rows; nothing is checked on the
    host (that would need a device-to-host sync).
    """
    assert (
        is_xe3_arch()
    ), "mxfp4_blockwise_scaled_grouped_mm is only supported on CRI (Xe3P) devices"
    torch.ops.sgl_kernel.mxfp4_blockwise_scaled_grouped_mm.default(
        output,
        a_ptrs,
        b_ptrs,
        out_ptrs,
        a_scales_ptrs,
        b_scales_ptrs,
        a,
        b,
        scales_a,
        scales_b,
        problem_sizes,
        expert_offsets,
        workspace,
        rows_per_expert,
        bias,
    )


def prepare_moe_input(
    topk_ids,
    expert_offsets,
    problem_sizes1,
    problem_sizes2,
    input_permutation,
    output_permutation,
    num_experts,
    n,
    k,
    blockscale_offsets: Optional[torch.Tensor] = None,
):
    torch.ops.sgl_kernel.prepare_moe_input.default(
        topk_ids,
        expert_offsets,
        blockscale_offsets,
        problem_sizes1,
        problem_sizes2,
        input_permutation,
        output_permutation,
        num_experts,
        n,
        k,
    )


def remap_hidden_states(
    hidden_states,
    hidden_states_scales,
    remapped_hidden_states,
    remapped_hidden_states_scales,
    expert_map,
    rows_per_expert,
    unpermuted_row_to_permuted_row,
    topk_ids,
    total_experts_num,
    local_experts_num,
    expert_scale_desc=None,
    expert_plan=None,
    local_expert_start=0,
    permuted_row_to_route=None,
):
    """Group routed token rows (and their block scales) by local expert in one step.

    Fuses ``prepare_moe_input`` (per-expert counts and route -> row index) and
    ``scatter_tokens_to_experts`` (row gather), and adds expert parallelism, the
    inverse map and a scale gather. Counts the routes of each of the
    ``local_experts_num`` local experts into ``rows_per_expert``, writes each
    route's destination row to ``unpermuted_row_to_permuted_row`` (-1 for routes
    that belong to no local expert), copies ``hidden_states[r // topk]`` to
    ``remapped_hidden_states[unpermuted_row_to_permuted_row[r]]``, and
    optionally records the inverse in ``permuted_row_to_route`` (int32
    ``[num_rows * topk]``, sorted row -> route index, for
    ``moe_grouped_mm_nt_restore``). Supports bf16, fp16, fp32, float8_e4m3fn
    and packed float4_e2m1fn_x2 ``hidden_states`` and top-k of 1, 2, 3, 4, 6, 7,
    8 or 10. Within an expert segment, the row order is stable for at most 512
    routes and unspecified above that. Rows of ``remapped_hidden_states`` and
    entries of ``permuted_row_to_route`` past the number of local routes are
    left untouched.

    Local experts are the contiguous shard
    ``[local_expert_start, local_expert_start + local_experts_num)`` or, with
    ``expert_map`` (int32 ``[total_experts_num]``, global id -> local id in
    ``[0, local_experts_num)`` or -1; other values are not checked), an
    arbitrary placement; the two cannot be combined.

    ``hidden_states_scales`` ``[rows, hidden // block_k]`` (required for fp4)
    are copied to ``remapped_hidden_states_scales`` with the rows of
    ``remapped_hidden_states``. With ``expert_scale_desc`` (int32
    ``[2, local_experts_num + 1]``, written: exclusive prefix sums of the expert
    row counts and of those counts rounded up to 4) the e8m0 scales are written
    to the padded MN-major layout, ``remapped_hidden_states_scales`` being
    ``[rows * topk + 3 * local_experts_num, hidden // block_k]`` column-major per
    expert. ``expert_plan`` (int32, 16-byte aligned, at least
    ``4 * (local_experts_num + 1)`` elements, needs ``expert_scale_desc``)
    receives the decode plan of the grouped GEMMs.
    """
    torch.ops.sgl_kernel.remap_hidden_states.default(
        hidden_states,
        hidden_states_scales,
        remapped_hidden_states,
        remapped_hidden_states_scales,
        expert_map,
        rows_per_expert,
        unpermuted_row_to_permuted_row,
        topk_ids,
        total_experts_num,
        local_experts_num,
        expert_scale_desc,
        expert_plan,
        local_expert_start,
        permuted_row_to_route,
    )


def apply_shuffle_mul_sum(
    input,
    output,
    permutation,
    factors,
    routed_scaling_factor: Optional[float] = None,
):
    rsf = 1.0

    if routed_scaling_factor is not None:
        rsf = routed_scaling_factor

    torch.ops.sgl_kernel.apply_shuffle_mul_sum.default(
        input, output, permutation, rsf, factors
    )


def moe_finalize_with_rmsnorm(
    *,
    gemm2_output: torch.Tensor,
    expert_weights: torch.Tensor,
    expanded_idx_to_permuted_idx: torch.Tensor,
    rms_norm_weight: torch.Tensor,
    output: torch.Tensor,
    topk: int,
    hidden_dim: int,
    eps: float,
    weight_first: bool,
) -> None:
    """Fused Muse-Spark-Open MoE finalize; ``output`` is fully overwritten.

    Gathers each token's top-k rows of ``gemm2_output`` through
    ``expanded_idx_to_permuted_idx`` (``-1`` skips a slot), RMSNorms them
    (``rms_norm(weight * x)``) and sums them by ``expert_weights`` in FP32.
    Only BF16 rows, ``hidden_dim == 4096``, FP32 ``expert_weights`` and
    ``weight_first=True`` are supported; other inputs raise.
    """
    torch.ops.sgl_kernel.moe_finalize_with_rmsnorm.default(
        gemm2_output,
        expert_weights,
        expanded_idx_to_permuted_idx,
        rms_norm_weight,
        output,
        topk,
        hidden_dim,
        eps,
        weight_first,
    )


def zero_unrouted_moe_rows(row_map, output):
    """Zero the rows of ``output`` whose route maps to no local expert (``row_map < 0``)."""
    torch.ops.sgl_kernel.zero_unrouted_moe_rows.default(row_map, output)


def scatter_tokens_to_experts(input, src2dst_map, output):
    torch.ops.sgl_kernel.scatter_tokens_to_experts.default(input, src2dst_map, output)


def shuffle_rows_with_scales(
    q: torch.Tensor,
    scale: torch.Tensor,
    dst2src_map: torch.Tensor,
    num_dst_rows: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Gather quantized rows and scales using the first ``num_dst_rows`` map entries.

    The default is to use the whole map. Entries outside ``[0, q.size(0))``,
    including -1, produce all-zero bytes in both outputs. Bounds checks stay
    on-device, without a device-to-host synchronization.

    ``cutlass_fused_experts_mxfp4`` relies on accepting out-of-range entries:
    under expert parallelism, ``prepare_moe_input`` leaves the tail of its
    ``torch.empty``-allocated map unwritten beyond the local-route count.
    Only the local-route prefix is consumed by the grouped GEMMs.
    """
    if num_dst_rows is None:
        num_dst_rows = int(dst2src_map.numel())
    return torch.ops.sgl_kernel.shuffle_rows_with_scales.default(
        q, scale, dst2src_map, num_dst_rows
    )


def cutlass_fp4_group_mm(
    a_fp4,
    b_fp4,
    a_blockscale,
    b_blockscale,
    alphas,
    out_dtype,
    device,
    params: Dict[str, Any],
):
    """
    An FP4 Blockscaled Group Gemm that takes in  a_tensors, b_tensors and runs
    the gemms for each combination based on the specified problem sizes.

    This is used as the MoE gemm during NVFP4 Quantized FusedMoE forward.
    - a/b_tensors: the NVFP4 a_ptrs and b_ptrs tensors which are quantized
                     input and expert weights.
    - a_/b_scales: The blockscales in FP8-E4M3 precision
    - ab_strides/c_strides: Strides for the a/b tensors between rows.
    - expert_offsets/sf_offsets: Indices that mark at which token index
                    each expert begins its computation. The number of tokens
                    computed with expert E is expert_offsets[E + 1] -
                    expert_offsets[E] And the sf_size per expert is
                    sf_offset[E+1] - sf_offset[E]
    - problem_sizes: MxNxK sizes of each expert's multiplication in two grouped
                     MMs used in the fused MoE operation.
    """
    m_topk = a_fp4.shape[0]
    n = b_fp4.shape[1]
    c_shape = (m_topk, n)
    c = torch.empty(c_shape, device=device, dtype=out_dtype)
    torch.ops.sgl_kernel.cutlass_fp4_group_mm.default(
        c,
        a_fp4,
        b_fp4,
        a_blockscale,
        b_blockscale,
        alphas,
        params["ab_strides"],
        params["c_strides"],
        params["problem_sizes"],
        params["expert_offsets"],
        params["blockscale_offsets"],
    )
    return c.to(dtype=out_dtype)


_MOE_WS_HEADROOM = 1
_MOE_SMALL_PREPARE_MAX_ROUTES = 64
_MOE_SMALL_PREPARE_MAX_TOPK = 16
_MOE_SMALL_PREPARE_MAX_ELEMENTS = 163840
_moe_ws_cache: Dict[Tuple[str, torch.device], torch.Tensor] = {}
_moe_ws_view_cache: Dict[
    Tuple[str, torch.device], Tuple[torch.Tensor, tuple, torch.Tensor]
] = {}


def _get_moe_ws(
    name: str,
    shape: tuple,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    """Return a tensor of `shape`/`dtype` on `device`, backed by a flat 1-D
    process-wide scratch buffer cached grow-only inside sgl-kernel-xpu.
    Reusing stable buffers across calls and MoE layers avoids the XPU caching
    allocator accumulating differently-shaped cached blocks."""
    numel = 1
    for d in shape:
        numel *= d
    key = (name, device)
    cur = _moe_ws_cache.get(key)
    if cur is None or cur.numel() < numel or cur.dtype != dtype:
        # Grow the buffer with headroom so reallocations are rare.
        # No explicit sync is needed: PyTorch's caching allocator inserts a
        # stream-ordered deallocation event when the old tensor is dropped, so
        # its memory cannot be reused until all in-flight kernels referencing
        # it have completed.
        new_numel = max(numel, int(numel * _MOE_WS_HEADROOM))
        cur = torch.empty(new_numel, dtype=dtype, device=device)
        _moe_ws_cache[key] = cur
    cached_view = _moe_ws_view_cache.get(key)
    shape = tuple(shape)
    if cached_view is None or cached_view[0] is not cur or cached_view[1] != shape:
        view = cur.narrow(0, 0, numel).view(shape)
        _moe_ws_view_cache[key] = (cur, shape, view)
        return view
    return cached_view[2]


def _should_use_small_moe_prepare(
    num_tokens: int, topk: int, hidden_dims: int, num_experts: int
) -> bool:
    routed_rows = num_tokens * topk
    return (
        1 <= topk <= _MOE_SMALL_PREPARE_MAX_TOPK
        and routed_rows <= _MOE_SMALL_PREPARE_MAX_ROUTES
        and routed_rows * hidden_dims <= _MOE_SMALL_PREPARE_MAX_ELEMENTS
    )


def _validate_fp8_weight_scale(
    scale: torch.Tensor,
    weights: torch.Tensor,
    name: str,
    allow_scalar: bool,
) -> None:
    """Validate an FP8 expert scale tensor against its physical weight shape."""
    is_mxfp8 = scale.dtype in (torch.uint8, torch.float8_e8m0fnu)
    if is_mxfp8:
        assert scale.ndim == 3, f"{name} MXFP8 scales must be 3D [E, N, K/32]"
        assert scale.shape[0] == weights.shape[0], (
            f"{name} expert dimension {scale.shape[0]} must match weights "
            f"expert dimension {weights.shape[0]}"
        )
        assert scale.shape[1] == weights.shape[1], (
            f"{name} MXFP8 scale N dimension {scale.shape[1]} must match weights "
            f"N dimension {weights.shape[1]}"
        )
        assert (
            weights.shape[2] % 32 == 0
        ), f"{name} MXFP8 scale requires K divisible by 32, got K={weights.shape[2]}"
        assert scale.shape[2] == weights.shape[2] // 32, (
            f"{name} MXFP8 scale K dimension {scale.shape[2]} must equal K/32 "
            f"({weights.shape[2] // 32})"
        )
        return

    assert (
        scale.dtype == torch.float32
    ), f"{name} must be float32 for scalar or 128x128 block scales"
    assert scale.ndim in (
        (1, 2, 3) if allow_scalar else (3,)
    ), f"{name} must be 3D block scales, 2D scalar scales, or 1D per-expert scales"
    assert scale.shape[0] == weights.shape[0], (
        f"{name} expert dimension {scale.shape[0]} must match weights "
        f"expert dimension {weights.shape[0]}"
    )
    if scale.ndim == 1:
        assert allow_scalar, f"{name} scalar scales are not supported for this FP8 path"
        return
    if scale.ndim == 2:
        assert allow_scalar, f"{name} scalar scales are not supported for this FP8 path"
        expected_columns = 2 if name == "w1_scale" else 1
        assert scale.shape[1] in (1, expected_columns), (
            f"{name} scalar scale shape must be [E, 1] or "
            f"[E, {expected_columns}], got {tuple(scale.shape)}"
        )
        return

    expected_shape = (
        weights.shape[0],
        (weights.shape[1] + 127) // 128,
        (weights.shape[2] + 127) // 128,
    )
    assert tuple(scale.shape) == expected_shape, (
        f"{name} block scales must have shape [E, ceil(N/128), ceil(K/128)] "
        f"={expected_shape}, got {tuple(scale.shape)}"
    )
    assert (
        weights.shape[2] % 128 == 0
    ), f"{name} block scales require K divisible by 128, got K={weights.shape[2]}"


def fused_experts(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    b1: Optional[torch.Tensor] = None,
    b2: Optional[torch.Tensor] = None,
    inplace: bool = False,
    activation: str = "silu",
    use_fp8_w8a8: bool = False,
    use_mxfp4_w4a16: bool = False,
    use_int4_w4a16: bool = False,
    w1_scale: Optional[torch.Tensor] = None,
    w2_scale: Optional[torch.Tensor] = None,
    w1_zp: Optional[torch.Tensor] = None,
    w2_zp: Optional[torch.Tensor] = None,
    w1_g_idx_perm: Optional[torch.Tensor] = None,
    w2_g_idx_perm: Optional[torch.Tensor] = None,
    a1_scale: Optional[torch.Tensor] = None,
    a2_scale: Optional[torch.Tensor] = None,
    block_shape: Optional[list[int]] = None,
    no_combine: bool = False,
    routed_scaling_factor: Optional[float] = None,
    gemm1_alpha: Optional[float] = None,
    gemm1_limit: Optional[float] = None,
    swiglu_limit: Optional[float] = None,
    a_mxfp4: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
) -> torch.Tensor:
    """
    This function computes a Mixture of Experts (MoE) layer using two sets of
    weights, w1 and w2, and top-k gating mechanism.

    ``a_mxfp4`` (deepklox MXFP4 only) is the tokens already quantized by
    ``quantize_mxfp4_rows``; ``hidden_states`` then only carries the shape and
    dtype and is never read (a zero-stride expanded view is enough).

    The deepklox path (USE_DEEPKLOX=1 on Xe3, no bias) takes w1, w2 and their
    scales prepacked at weight-load time: the weights with
    prepack_moe_weights_xe3, the scales with prepack_moe_weight_scales_xe3.
    fused_experts does not pack them. bf16 and per-tensor FP8 run on deepklox
    here; MXFP8, 128x128-block FP8 and MXFP4 are forwarded to
    cutlass_fused_experts_fp8 / cutlass_fused_experts_mxfp4.

    Parameters:
    - hidden_states [num_tokens, hidden_dim] (torch.Tensor): The input tensor to the MoE layer.
    - w1 [num_experts, hidden_dim, output_channel] (torch.Tensor): The first set of expert weights.
    - w2 [num_experts, output_channel, hidden_dim] (torch.Tensor): The second set of expert weights.
    - topk_weights [num_tokens, topk] (torch.Tensor): The top-k output of the experts.
    - topk_ids [num_tokens, topk] (torch.Tensor): The top-k indices of the experts.
    - b1 (Optional[torch.Tensor]): Optional bias for w1.
    - b2 (Optional[torch.Tensor]): Optional bias for w2.
    - inplace (bool): If True, perform operations in-place to save memory. Defaults to False.
    - activation (str): The activation function to use ('silu' or 'gelu'). Defaults to 'silu'.
    - use_fp8_w8a8 (bool): If True, use FP8 E4M3 expert weights from a W8A8
        checkpoint. Xe2 currently has no native FP8-A MoE kernel, so this
        path falls back to BF16 activations and the W8A16 operator. Xe3 (CRI)
        has no native FP8 MoE: there it runs on the deepklox grouped GEMM
        (USE_DEEPKLOX=1, no bias, prepacked), which quantizes the activations
        to match the weight scales (W8A8): float32 128x128 block scales
        [E, ceil(N/128), K/128] (1x128 groups), E8M0 MXFP8 scales [E, N, K/32]
        (1x32 groups), or one E8M0 scale per expert [E] (per token).
        Defaults to False.
    - use_mxfp4_w4a16 (bool): If True, w1 and w2 are in MXFP4 packed format
        (int8 or uint8, two E2M1 nibbles per byte) with corresponding E8M0 block
        scales supplied via w1_scale and w2_scale. Scales may be represented
        as uint8 exponent bytes or torch.float8_e8m0fnu.
        On Xe2 (BMG), routes through moe_grouped_mm_nt_xe20_w4a16, which
        dequantizes B per-tile in registers and feeds W4A16 DPAS with BF16
        or FP16 activations -- no dequantized weight tensor is materialized
        on device. On Xe3 (CRI), routes through
        moe_grouped_mm_nt_xe35_mxfp4_w4a16 instead (mxfp4-only, no
        zero-point/g_idx support, group_size fixed at 32, activation
        limited to silu/swiglu_deepseek_v4, and bias unsupported -- see
        that op's AOT instantiation matrix in
        src/GroupGemmMxfp4W4A16Xe35.cmake); the E8M0 scale bytes are
        decoded to fp32 direct multipliers on the host before the call,
        since unlike the Xe2 kernel this one expects pre-decoded scales.
        use_int4_w4a16 is not supported on Xe3. With USE_DEEPKLOX=1 on Xe3 (no
        bias, K % 64 == 0) it runs the deepklox MXFP4 grouped GEMM instead,
        which also quantizes the activations to MXFP4 (W4A4). Defaults to False.
    - use_int4_w4a16 (bool): If True, w1 and w2 are in INT4 packed format
        (int8 or uint8, two 4-bit values per byte) with BF16 or FP16 block scales
        (direct multiplier) matching hidden_states.dtype, supplied via
        w1_scale and w2_scale. Zero-points are optional and, if the checkpoint
        has them, must be supplied raw (unfolded) via w1_zp/w2_zp -- see below. Shares the
        moe_grouped_mm_nt_xe20_w4a16 kernel with mxfp4. Mutually exclusive
        with use_mxfp4_w4a16. Defaults to False.
    - w1_scale (Optional[torch.Tensor]): Optional scale to be used for
        w1.
    - w2_scale (Optional[torch.Tensor]): Optional scale to be used for
        w2.
    - w1_zp (Optional[torch.Tensor]): Optional explicit per-group
        zero-point for w1, same [num_experts, output_channel,
        hidden_dim // group_size] shape and BF16 or FP16 dtype as w1_scale
        (matching hidden_states.dtype), holding the raw zero-point in code units (i.e. weight dequants as
        `(code - zp) * scale`, not pre-folded into a signed 4-bit code).
        Only valid with use_int4_w4a16=True; None means the checkpoint has
        no zero-point (symmetric quantization).
    - w2_zp (Optional[torch.Tensor]): Optional explicit per-group
        zero-point for w2, analogous to w1_zp. Only valid with
        use_int4_w4a16=True.
    - w1_g_idx_perm (Optional[torch.Tensor]): [num_experts, hidden_dim]
        int64/int32 per-expert channel permutation for GPTQ desc_act/g_idx
        support. If provided, each expert's activation slice is gathered
        along the hidden dim to match the K-dim sort applied to w1 at
        weight-load time. Only valid with use_int4_w4a16=True.
    - w2_g_idx_perm (Optional[torch.Tensor]): [num_experts, output_channel]
        int64/int32 per-expert channel permutation for GPTQ desc_act/g_idx
        support, applied to the intermediate activation before GEMM2 to
        match the K-dim sort applied to w2 at weight-load time. Only valid
        with use_int4_w4a16=True.
    - a1_scale (Optional[torch.Tensor]): Reserved for a future prequantized
        FP8 activation input. It is currently rejected because the Xe2
        fallback consumes BF16 activations.
    - a2_scale (Optional[torch.Tensor]): Reserved for a future prequantized
        FP8 activation input. It is currently rejected because the Xe2
        fallback consumes BF16 activations.
    - block_shape: (Optional[List[int]]): Weight block size metadata. Standard FP8
        block scales use [128, 128]; MXFP8 uses [1, 32] or [32]. The value is validated when supplied.
    - no_combine (bool): If True, skip the combine step. Defaults to False.
    - routed_scaling_factor (Optional[float]): Optional scaling factor for routed tokens, used by Llama4 only.
    - gemm1_alpha (Optional[float]): Optional gemm1_alpha for the activation
        function.
    - gemm1_limit (Optional[float]): Optional gemm1_limit for the swiglu activation
        function.
    - swiglu_limit (Optional[float]): Optional swiglu_limit for the swiglu activation
        function.

    Returns:
    - torch.Tensor: The output tensor after applying the MoE layer.
    """

    assert (
        is_xe2_arch() or is_xe3_arch()
    ), "Current MoE is only supported on BMG (Xe2) or CRI (Xe3)"

    # Automatically detect FP8 expert weights from flag or tensor dtype.
    use_fp8_weight = use_fp8_w8a8 or (w1.dtype == torch.float8_e4m3fn)
    deepklox_quant = None
    if b1 is None and b2 is None:
        if use_fp8_weight:
            # block_shape tells MXFP8 from per-tensor when both layouts fit.
            if block_shape is not None and list(block_shape) in ([1, 32], [32]):
                kinds = ("mxfp8",)
            elif block_shape is not None:
                kinds = ("fp8_block",)
            else:
                kinds = _DEEPKLOX_FP8_KINDS_UNHINTED
        elif use_mxfp4_w4a16:
            kinds = ("mxfp4",)
        elif not use_int4_w4a16 and w1.dtype == torch.bfloat16:
            kinds = ("bf16",)
        else:
            kinds = ()
        if kinds:
            deepklox_quant = _deepklox_packed_kind(
                w1, w2, w1_scale, w2_scale, kinds, "fused_experts"
            )
    if deepklox_quant is None:
        _reject_prepacked_on_native(w1, w2, "fused_experts")
    # Every other backend reads hidden_states, which may then hold dummy rows.
    assert (
        a_mxfp4 is None or deepklox_quant == "mxfp4"
    ), "a_mxfp4 needs deepklox MXFP4 expert weights"
    assert not (use_fp8_weight and is_xe3_arch()) or deepklox_quant is not None, (
        "the W8A16 grouped GEMM (moe_grouped_mm_nt_xe20_w8a16) is not yet ported "
        "to CRI (Xe3); FP8 MoE on Xe3 runs on deepklox (USE_DEEPKLOX=1, no bias, "
        "128x128-block, MXFP8 or per-tensor scales, weights and scales prepacked "
        "with prepack_moe_weights_xe3 and prepack_moe_weight_scales_xe3)"
    )
    assert a1_scale is None, (
        "prequantized FP8 activation input is not supported: " "a1_scale must be None"
    )
    assert a2_scale is None, (
        "prequantized FP8 activation input is not supported: " "a2_scale must be None"
    )
    if block_shape is not None:
        assert use_fp8_weight, "block_shape is only supported for FP8 MoE paths"
        assert list(block_shape) in (
            [128, 128],
            [1, 32],
            [32],
        ), "FP8 MoE currently supports block_shape=[128, 128], [1, 32], or [32] (MXFP8)"
        if w1_scale is not None and w1_scale.dtype in _E8M0_DTYPES:
            assert list(block_shape) in (
                [1, 32],
                [32],
            ), f"MXFP8 scales require block_shape=[1, 32] or [32], got {block_shape}"
    if use_fp8_weight:
        assert activation in ("silu", "gelu", "relu2"), (
            "FP8 MoE supports silu, gelu, relu2, GPT-OSS SwiGLU, and "
            "DeepSeek-V4 clamped SwiGLU only"
        )
        assert (
            w1_g_idx_perm is None and w2_g_idx_perm is None
        ), "w1_g_idx_perm/w2_g_idx_perm are only supported by the INT4 W4A16 path"
        if activation == "gelu" or activation == "relu2":
            assert (
                gemm1_alpha is None and gemm1_limit is None and swiglu_limit is None
            ), f"{activation} cannot be combined with a SwiGLU alpha or clamp"
        elif gemm1_alpha is not None:
            assert gemm1_limit is not None and swiglu_limit is None, (
                "GPT-OSS SwiGLU requires gemm1_alpha and gemm1_limit, "
                "and cannot use swiglu_limit"
            )
        elif swiglu_limit is not None:
            assert (
                swiglu_limit == 10 and gemm1_limit is None and gemm1_alpha is None
            ), "FP8 DeepSeek-V4 SwiGLU currently requires swiglu_limit=10"
        else:
            assert (
                gemm1_limit is None
            ), "gemm1_limit requires gemm1_alpha for GPT-OSS SwiGLU"
    else:
        assert activation in (
            "silu",
            "gelu",
            "relu2",
        ), f"Only silu, gelu and relu2 are supported but got {activation}"

    # Unified 4-bit W4A16 MoE (mxfp4 or int4). Weights are packed int8/uint8
    # [E, N, K/2]; scales are [E, N, K/group_size] N-outer. For mxfp4 the
    # scale is an E8M0 byte (uint8 or float8_e8m0fnu); for int4 it is a direct multiplier
    # with the same dtype as hidden_states. int4 may optionally carry an explicit per-group
    # zero-point (w1_zp/w2_zp, same shape/dtype as the scale) applied as
    # `(code - zp) * scale` in-kernel -- this is NOT folded into the packed
    # weights, avoiding the signed 4-bit overflow that folding causes for
    # non-symmetric real-world AWQ checkpoints. Scales must be None on all
    # non-4bit code paths.
    use_4bit_w4a16 = use_mxfp4_w4a16 or use_int4_w4a16
    assert not (
        use_mxfp4_w4a16 and use_int4_w4a16
    ), "use_mxfp4_w4a16 and use_int4_w4a16 are mutually exclusive"
    assert not (
        use_4bit_w4a16 and use_fp8_weight
    ), "4-bit W4A16 and FP8 paths are mutually exclusive"
    assert not (
        use_int4_w4a16 and is_xe3_arch()
    ), "the int4 W4A16 grouped GEMM (moe_grouped_mm_nt_xe20_w4a16) is not ported to CRI (Xe3); only use_mxfp4_w4a16 is supported on Xe3"
    if use_4bit_w4a16:
        assert (
            w1.dtype == torch.int8 or w1.dtype == torch.uint8
        ), "4-bit W4A16 requires w1 to be int8 or uint8 (packed [E, N, K/2])"
        assert (
            w2.dtype == torch.int8 or w2.dtype == torch.uint8
        ), "4-bit W4A16 requires w2 to be int8 or uint8 (packed [E, N, K/2])"
        assert w1_scale is not None, "w1_scale must be provided for 4-bit W4A16"
        assert w2_scale is not None, "w2_scale must be provided for 4-bit W4A16"
        if use_mxfp4_w4a16:
            mxfp4_scale_dtypes = (torch.uint8, torch.float8_e8m0fnu)
            assert (
                w1_scale.dtype in mxfp4_scale_dtypes
                and w2_scale.dtype in mxfp4_scale_dtypes
            ), "mxfp4 scales must be uint8 or float8_e8m0fnu (E8M0 exponent)"
            assert (
                w1_zp is None and w2_zp is None
            ), "w1_zp/w2_zp are not supported for use_mxfp4_w4a16 (mxfp4 has no zero-point)"
        else:
            assert (
                w1_scale.dtype == hidden_states.dtype
                and w2_scale.dtype == hidden_states.dtype
            ), "int4 scales dtype must match hidden_states dtype"
            if w1_zp is not None:
                assert (
                    w1_zp.dtype == w1_scale.dtype and w1_zp.shape == w1_scale.shape
                ), "w1_zp must have the same dtype and shape as w1_scale"
            if w2_zp is not None:
                assert (
                    w2_zp.dtype == w2_scale.dtype and w2_zp.shape == w2_scale.shape
                ), "w2_zp must have the same dtype and shape as w2_scale"
    else:
        if not use_fp8_weight:
            assert w1_scale is None, "w1_scale is only supported for 4-bit W4A16 MoE"
            assert w2_scale is None, "w2_scale is only supported for 4-bit W4A16 MoE"
        assert (
            w1_zp is None and w2_zp is None
        ), "w1_zp/w2_zp are only supported for 4-bit W4A16 MoE"
    # GPTQ desc_act/g_idx support: the caller sorts each expert's weight
    # K-dim by g_idx at weight-load time, and passes the corresponding
    # per-expert channel permutation here so the activation can be reordered
    # to match before the 4-bit GEMM. Only meaningful for int4 (mxfp4 weights
    # are never g_idx-permuted).
    if w1_g_idx_perm is not None or w2_g_idx_perm is not None:
        assert (
            use_int4_w4a16
        ), "w1_g_idx_perm/w2_g_idx_perm only apply to use_int4_w4a16"
    elif use_fp8_weight:
        assert (
            w1.dtype == torch.float8_e4m3fn
        ), "FP8 weight-only MoE requires w1 to be float8_e4m3fn"
        assert (
            w2.dtype == torch.float8_e4m3fn
        ), "FP8 weight-only MoE requires w2 to be float8_e4m3fn"
        assert (
            w1_scale is not None and w2_scale is not None
        ), "w1_scale/w2_scale must be provided for FP8 weight-only MoE"
        assert (
            w1.is_contiguous() and w2.is_contiguous()
        ), "FP8 weight-only MoE requires contiguous expert weights"
        # The deepklox path takes its own packed scale layout, checked by
        # _deepklox_moe_quant.
        if deepklox_quant is None:
            _validate_fp8_weight_scale(w1_scale, w1, "w1_scale", allow_scalar=True)
            _validate_fp8_weight_scale(w2_scale, w2, "w2_scale", allow_scalar=True)
            if w1_scale.ndim == 1:
                w1_scale = w1_scale.unsqueeze(1)
            if w2_scale.ndim == 1:
                w2_scale = w2_scale.unsqueeze(1)
            w1_scale_is_mxfp8 = w1_scale.ndim == 3 and w1_scale.dtype in (
                torch.uint8,
                torch.float8_e8m0fnu,
            )
            w2_scale_is_mxfp8 = w2_scale.ndim == 3 and w2_scale.dtype in (
                torch.uint8,
                torch.float8_e8m0fnu,
            )
            assert (
                w1_scale.ndim == w2_scale.ndim
                and w1_scale_is_mxfp8 == w2_scale_is_mxfp8
            ), "w1_scale and w2_scale must use the same scalar, MXFP8, or 128x128 block layout"
            if block_shape is not None:
                norm_block_shape = list(block_shape)
                if w1_scale_is_mxfp8:
                    assert norm_block_shape in (
                        [1, 32],
                        [32],
                    ), f"MXFP8 scales require block_shape=[1, 32] or [32], got {block_shape}"
                elif w1_scale.ndim == 3:
                    assert norm_block_shape == [
                        128,
                        128,
                    ], f"Standard FP8 block scales require block_shape=[128, 128], got {block_shape}"
                else:
                    assert False, (
                        f"block_shape is only valid for 3D block scales, got {block_shape} "
                        f"with scalar scales (w1_scale.shape={w1_scale.shape})"
                    )
        assert hidden_states.dtype == torch.bfloat16, "hidden_states must be bfloat16"
    if b1 is not None:
        assert (
            b1.dtype == torch.bfloat16 or b1.dtype == torch.float32
        ), "b1 must be bfloat16 or float32"
        if (is_xe2_arch() or is_xe3_arch()) and b1.dtype == torch.bfloat16:
            # cast b1 to float32, since bias is accumulated in float32 in the kernel
            b1 = b1.float()
    if b2 is not None:
        assert (
            b2.dtype == torch.bfloat16 or b2.dtype == torch.float32
        ), "b2 must be bfloat16 or float32"
        if (is_xe2_arch() or is_xe3_arch()) and b2.dtype == torch.bfloat16:
            # cast b2 to float32, since bias is accumulated in float32 in the kernel
            b2 = b2.float()
    # Shape check
    # For packed 4-bit weights the last dim of w1/w2 is halved (2 values per
    # byte), so compute the actual (unpacked) inner dimensions for validation.
    _w1_inner = w1.shape[-1] * 2 if use_4bit_w4a16 else w1.shape[-1]
    _w2_inner = w2.shape[-1] * 2 if use_4bit_w4a16 else w2.shape[-1]
    assert hidden_states.ndim == 2, "hidden_states must be 2D"
    assert (
        hidden_states.shape[-1] == _w1_inner
    ), f"hidden_states shape[-1] {hidden_states.shape} must equal w1 inner dim {_w1_inner} (w1.shape={w1.shape})"
    assert (2 * _w2_inner == w1.shape[1]) or (
        (_w2_inner == w1.shape[1]) and (activation == "relu2")
    ), f"w2 inner dim {_w2_inner} must be half of w1 shape[1] {w1.shape[1]} except non-gate"
    assert (topk_ids.shape == topk_weights.shape) and (
        topk_ids.shape[0] == hidden_states.shape[0]
    ), f"topk_ids shape {topk_ids.shape} and topk_weights shape {topk_weights.shape} must be equal and match hidden_states shape[0] {hidden_states.shape[0]}"

    num_tokens, hidden_dims = hidden_states.shape

    E, _, K = w1.shape
    E, OutK, N = w2.shape
    w1_group_size = 0
    w2_group_size = 0
    use_mxfp4_xe3 = use_mxfp4_w4a16 and is_xe3_arch()
    w1_scale_xe35 = None
    w2_scale_xe35 = None
    if use_4bit_w4a16:
        # w1/w2 last dims are packed (H//2, I//2); recover actual dims
        K = K * 2
        N = N * 2
    if use_4bit_w4a16 and deepklox_quant is None:
        # scales are [E, N, K/group_size] N-outer; recover group_size per GEMM
        # (GEMM1 contracts over K=H, GEMM2 over N=I). The deepklox path takes
        # packed 1D scales and has no group size to recover.
        w1_group_size = K // w1_scale.shape[2]
        w2_group_size = N // w2_scale.shape[2]
        if use_mxfp4_xe3:
            assert w1_group_size == 32 and w2_group_size == 32, (
                "moe_grouped_mm_nt_xe35_mxfp4_w4a16 hardcodes MXFP4_GROUP_SIZE=32; "
                f"got w1_group_size={w1_group_size}, w2_group_size={w2_group_size}"
            )
            # moe_grouped_mm_nt_xe35_mxfp4_w4a16 expects pre-decoded fp32
            # direct-multiplier scales (unlike moe_grouped_mm_nt_xe20_w4a16,
            # which decodes E8M0 bytes on-device); decode once here.
            # TODO: Decodes E8M0 bytes on-device on Xe3, and remove this host-side decode.
            w1_scale_xe35 = _mxfp4_e8m0_to_fp32(w1_scale)
            w2_scale_xe35 = _mxfp4_e8m0_to_fp32(w2_scale)
    if b1 is not None:
        assert b1.shape == w1.shape[:2], "b1 shape must match w1 shape[:2]"
    if b2 is not None:
        assert b2.shape == w2.shape[:2], "b2 shape must match w2 shape[:2]"

    M = num_tokens
    TopK = topk_ids.shape[1]

    if no_combine:
        assert not inplace
        out_hidden_states = torch.empty(
            (num_tokens, OutK),
            device=hidden_states.device,
            dtype=hidden_states.dtype,
        )
    elif inplace:
        out_hidden_states = hidden_states
    else:
        out_hidden_states = torch.empty_like(hidden_states)

    if deepklox_quant in _DEEPKLOX_BLOCK_SCALED:
        # cutlass_fused_experts_* own both backends of these formats; the
        # deepklox path reads neither the workspace nor the CUDA-only slots.
        # prepare_moe_input reads the ids through a flat pointer.
        topk_ids = topk_ids.to(torch.int32).contiguous()
        opts = dict(
            activation=activation,
            gemm1_alpha=gemm1_alpha,
            gemm1_limit=gemm1_limit,
            swiglu_limit=swiglu_limit,
            routed_scaling_factor=routed_scaling_factor,
        )
        if deepklox_quant == "mxfp4":
            return cutlass_fused_experts_mxfp4(
                hidden_states,
                w1,
                w2,
                w1_scale,
                w2_scale,
                topk_weights,
                topk_ids,
                output=out_hidden_states,
                a_mxfp4=a_mxfp4,
                **opts,
            )
        device = hidden_states.device
        unused = torch.empty((0,), dtype=torch.int64, device=device)
        return cutlass_fused_experts_fp8(
            hidden_states,
            w1,
            w2,
            w1_scale,
            w2_scale,
            topk_weights,
            topk_ids,
            *([unused] * 4),
            torch.empty((0,), dtype=torch.uint8, device=device),
            *([unused] * 5),
            torch.empty((E,), dtype=torch.int32, device=device),
            torch.empty((E, 3), dtype=torch.int32, device=device),
            torch.empty((E, 3), dtype=torch.int32, device=device),
            use_mxfp8=deepklox_quant == "mxfp8",
            output=out_hidden_states,
            **opts,
        )

    expert_offsets = _get_moe_ws(
        "expert_offsets", (E,), torch.int32, hidden_states.device
    )
    use_small_prepare = (
        _should_use_small_moe_prepare(M, TopK, hidden_dims, E)
        and use_fp8_weight
        and deepklox_quant is None
    )
    c_map = _get_moe_ws("c_map", (topk_ids.numel(),), torch.int32, hidden_states.device)
    input_A_shuffle = _get_moe_ws(
        "input_A_shuffle",
        (num_tokens * TopK, K),
        hidden_states.dtype,
        hidden_states.device,
    )
    if use_small_prepare:
        # TODO: Support strided topk_ids in the prepare kernels and remove this copy.
        topk_ids_small = topk_ids if topk_ids.is_contiguous() else topk_ids.contiguous()
        torch.ops.sgl_kernel.prepare_moe_input_small.default(
            hidden_states, topk_ids_small, expert_offsets, c_map, input_A_shuffle
        )
    else:
        if topk_ids.dtype == torch.long:
            topk_ids_int = _get_moe_ws(
                "topk_ids_int", topk_ids.shape, torch.int32, hidden_states.device
            )
            topk_ids_int.copy_(topk_ids)
        else:
            topk_ids_int = topk_ids
        problem_sizes1 = _get_moe_ws(
            "problem_sizes1", (E, 3), torch.int32, hidden_states.device
        )
        problem_sizes2 = _get_moe_ws(
            "problem_sizes2", (E, 3), torch.int32, hidden_states.device
        )
        a_map = _get_moe_ws(
            "a_map", (topk_ids.numel(),), torch.int32, hidden_states.device
        )
        torch.ops.sgl_kernel.prepare_moe_input.default(
            topk_ids_int,
            expert_offsets,
            None,
            problem_sizes1,
            problem_sizes2,
            a_map,
            c_map,
            E,
            hidden_dims,
            TopK,
        )
        torch.ops.sgl_kernel.scatter_tokens_to_experts.default(
            hidden_states, c_map, input_A_shuffle
        )
    if w1_g_idx_perm is not None:
        # GPTQ desc_act/g_idx: reorder each expert's activation slice to
        # match the K-dim sort applied to w1 at weight-load time.
        input_A_shuffle = _apply_per_expert_channel_gather(
            input_A_shuffle, w1_g_idx_perm, expert_offsets, E
        )

    intermediate_cache3 = _get_moe_ws(
        "intermediate_cache3",
        (M * TopK, OutK),
        hidden_states.dtype,
        hidden_states.device,
    )

    if deepklox_quant is not None:
        return _deepklox_fused_moe(
            input_A_shuffle,
            w1,
            w2,
            w1_scale,
            w2_scale,
            deepklox_quant,
            expert_offsets,
            c_map,
            topk_weights,
            out_hidden_states,
            activation,
            gemm1_alpha,
            gemm1_limit,
            swiglu_limit,
            routed_scaling_factor,
            cache3=intermediate_cache3,
        )

    if use_mxfp4_xe3:
        # The native Xe3 op consumes packed nibble bytes as signed int8.
        w1 = _as_int8_mxfp4_weight(w1)
        w2 = _as_int8_mxfp4_weight(w2)

    if use_fp8_weight:
        if activation == "gelu":
            activation_type = 1
        elif activation == "relu2":
            activation_type = 3
        elif activation != "silu":
            raise ValueError(
                f"FP8 W8A16 Xe2 path does not support activation={activation!r}; "
                "supported activations are 'silu', 'gelu', and 'relu2'"
            )
        elif gemm1_alpha is not None:
            if gemm1_limit is None:
                raise AssertionError(
                    "gemm1_limit must be provided when gemm1_alpha is set for swiglu for GPT-OSS"
                )
            activation_type = 2
        elif swiglu_limit is not None:
            activation_type = 4
            gemm1_limit = float(swiglu_limit)
        else:
            activation_type = 0

        gemm1_output_width = N if activation_type == 3 else 2 * N
        intermediate_cache1 = _get_moe_ws(
            "intermediate_cache1",
            (M * TopK, gemm1_output_width),
            hidden_states.dtype,
            hidden_states.device,
        )
        torch.ops.sgl_kernel.moe_grouped_mm_nt_xe20_w8a16(
            intermediate_cache1,
            input_A_shuffle,
            w1,
            w1_scale,
            b1,
            expert_offsets,
            E,
        )

        if activation_type == 2:
            intermediate_cache2 = torch.ops.sgl_kernel.swiglu_gpt_oss_sigmoid_alpha(
                intermediate_cache1, gemm1_alpha, gemm1_limit
            )
        else:
            intermediate_cache2 = _get_moe_ws(
                "intermediate_cache2",
                (M * TopK, N),
                hidden_states.dtype,
                hidden_states.device,
            )
            if activation_type == 0:
                torch.ops.sgl_kernel.silu_and_mul(
                    intermediate_cache2, intermediate_cache1
                )
            elif activation_type == 4:
                torch.ops.sgl_kernel.silu_and_mul_clamp(
                    intermediate_cache2, intermediate_cache1, swiglu_limit
                )
            elif activation_type == 1:
                torch.ops.sgl_kernel.gelu_tanh_and_mul(
                    intermediate_cache2, intermediate_cache1
                )
            elif activation_type == 3:
                torch.clamp_min(intermediate_cache1, 0, out=intermediate_cache2)
                torch.square(intermediate_cache2, out=intermediate_cache2)
            else:
                raise AssertionError(
                    f"unsupported FP8 activation type: {activation_type}"
                )

        torch.ops.sgl_kernel.moe_grouped_mm_nt_xe20_w8a16(
            intermediate_cache3,
            intermediate_cache2,
            w2,
            w2_scale,
            b2,
            expert_offsets,
            E,
        )

        rsf = 1.0
        if routed_scaling_factor is not None:
            rsf = routed_scaling_factor
        torch.ops.sgl_kernel.apply_shuffle_mul_sum.default(
            intermediate_cache3, out_hidden_states, c_map, rsf, topk_weights
        )
        return out_hidden_states

    # 0=silu, 1=gelu, 2=swiglu (silu with alpha/limit clamping for gpt-oss),
    # 3=relu2, 4=swiglu_deepseek_v4 (clamp gate/up then plain silu * up).
    if activation == "silu":
        activation_type = 0
        if gemm1_alpha is not None:
            assert (
                gemm1_limit is not None
            ), "gemm1_limit must be provided when gemm1_alpha is set for swiglu for GPT-OSS"
            activation_type = 2
            activation = "swiglu_gpt_oss"
        elif swiglu_limit is not None:
            assert swiglu_limit == 10
            # DeepSeek-V4 swiglu clamp. The 4-bit grouped GEMM no longer fuses
            # activation, so the clamp is applied in the unfused activation path
            # below (see activation_type == 4 handling).
            assert (
                use_4bit_w4a16
            ), "swiglu_limit requires use_mxfp4_w4a16=True or use_int4_w4a16=True"
            activation_type = 4
            activation = "swiglu_deepseek_v4"
            # Carry the clamp threshold in gemm1_limit (the only limit slot).
            gemm1_limit = float(swiglu_limit)
    elif activation == "gelu":
        activation_type = 1
    elif activation == "relu2":
        activation_type = 3
    else:
        raise ValueError(f"Unsupported activation {activation}")

    # Gated activations (silu/gelu/swiglu) split w1's output into gate+up, so
    # w1.shape[1] == 2*N; non-gated relu2 has w1.shape[1] == N. Compare against
    # the recovered (unpacked) N — w2.shape[2] is the packed I/2 under MXFP4,
    # which would mis-detect the gated case as non-gated (gate_factor=1).
    gate_factor = 2 if (2 * N == w1.shape[1]) else 1

    if use_mxfp4_xe3:
        # moe_grouped_mm_nt_xe35_mxfp4_w4a16's AOT instantiation matrix is
        # pruned to activation_type in {0 silu, 4 swiglu_deepseek_v4} and
        # WithBias=false (see src/GroupGemmMxfp4W4A16Xe35.cmake); fail fast
        # with a clear message instead of letting the op's own TORCH_CHECK
        # fire deeper in the call stack.
        assert activation_type in (0, 4), (
            "moe_grouped_mm_nt_xe35_mxfp4_w4a16 only supports activation_type "
            f"0 (silu) or 4 (swiglu_deepseek_v4); got {activation_type} "
            f"(activation={activation!r})"
        )
        assert (
            b1 is None and b2 is None
        ), "moe_grouped_mm_nt_xe35_mxfp4_w4a16 does not support bias (b1/b2 must be None)"

    # Heuristic for choosing fused vs unfused activation. The K*N threshold
    # mirrors the small-weight cutoff in the C++ grouped-GEMM dispatchers
    # (MOE_GROUPED_GEMM_SMALL_WEIGHT_THRESHOLD in src/sycl/Utils.h). Keep
    # the two in sync if either side is re-tuned.
    _MOE_GROUPED_GEMM_SMALL_WEIGHT_THRESHOLD = 4096 * 4096
    avg_m = (M * TopK) // E
    big_weight = K * N > _MOE_GROUPED_GEMM_SMALL_WEIGHT_THRESHOLD
    # The 4-bit W4A16 grouped GEMM uses a two-GEMM path. Keep GEMM1 independent
    # and apply the gated activation with its dedicated elementwise kernel.
    # This preserves GEMM N-dimension parallelism.
    use_unfused_act = use_4bit_w4a16 or (avg_m <= 128 and big_weight)
    # Plain bf16 grouped GEMM: dispatch to the Xe3 (CRI) op when running on
    # Xe3, otherwise the Xe2 (BMG) op. use_fp8_weight and
    # use_int4_w4a16 are asserted unsupported on Xe3 above; use_mxfp4_w4a16
    # on Xe3 is handled separately below via use_mxfp4_xe3, so this only
    # guards the plain bf16 path.
    moe_grouped_mm_nt = (
        torch.ops.sgl_kernel.moe_grouped_mm_nt_xe35
        if is_xe3_arch()
        else torch.ops.sgl_kernel.moe_grouped_mm_nt_xe20
    )
    if use_unfused_act:
        intermediate_cache1 = _get_moe_ws(
            "intermediate_cache1_unfused",
            (M * TopK, gate_factor * N),
            hidden_states.dtype,
            hidden_states.device,
        )
        # GEMM1: B = w1 (gate+up).
        if use_mxfp4_xe3:
            torch.ops.sgl_kernel.moe_grouped_mm_nt_xe35_mxfp4_w4a16(
                intermediate_cache1,
                input_A_shuffle,
                w1,
                w1_scale_xe35,
                b1,
                expert_offsets,
                E,
                activation_type,
                False,  # fuse_act
                float(gemm1_alpha) if gemm1_alpha is not None else 1.702,
                float(gemm1_limit) if gemm1_limit is not None else 7.0,
            )
        elif use_4bit_w4a16:
            torch.ops.sgl_kernel.moe_grouped_mm_nt_xe20_w4a16(
                intermediate_cache1,
                input_A_shuffle,
                w1,
                w1_scale,
                w1_zp,
                b1,
                expert_offsets,
                E,
                use_int4_w4a16,
                w1_group_size,
            )
        else:
            moe_grouped_mm_nt(
                intermediate_cache1,
                input_A_shuffle,
                w1,
                b1,
                expert_offsets,
                E,
                activation_type,
                fuse_act=False,
                gemm1_alpha=float(gemm1_alpha) if gemm1_alpha is not None else 1.702,
                gemm1_limit=float(gemm1_limit) if gemm1_limit is not None else 7.0,
            )
        if activation_type == 2:
            intermediate_cache2 = torch.ops.sgl_kernel.swiglu_gpt_oss_sigmoid_alpha(
                intermediate_cache1, gemm1_alpha, gemm1_limit
            )
        else:
            intermediate_cache2 = _get_moe_ws(
                "intermediate_cache2",
                (M * TopK, N),
                hidden_states.dtype,
                hidden_states.device,
            )
            if activation_type == 0:
                torch.ops.sgl_kernel.silu_and_mul(
                    intermediate_cache2, intermediate_cache1
                )
            elif activation_type == 4:
                torch.ops.sgl_kernel.silu_and_mul_clamp(
                    intermediate_cache2, intermediate_cache1, swiglu_limit
                )
            elif activation_type == 1:
                torch.ops.sgl_kernel.gelu_tanh_and_mul(
                    intermediate_cache2, intermediate_cache1
                )
            elif activation_type == 3:
                torch.clamp_min(intermediate_cache1, 0, out=intermediate_cache2)
                torch.square(intermediate_cache2, out=intermediate_cache2)
        if w2_g_idx_perm is not None:
            # GPTQ desc_act/g_idx: reorder each expert's activation slice to
            # match the K-dim sort applied to w2 at weight-load time.
            intermediate_cache2 = _apply_per_expert_channel_gather(
                intermediate_cache2, w2_g_idx_perm, expert_offsets, E
            )
        # GEMM2: B = w2 (down).
        if use_mxfp4_xe3:
            torch.ops.sgl_kernel.moe_grouped_mm_nt_xe35_mxfp4_w4a16(
                intermediate_cache3,
                intermediate_cache2,
                w2,
                w2_scale_xe35,
                b2,
                expert_offsets,
                E,
                activation_type,
                False,  # fuse_act
                float(gemm1_alpha) if gemm1_alpha is not None else 1.702,
                float(gemm1_limit) if gemm1_limit is not None else 7.0,
            )
        elif use_4bit_w4a16:
            torch.ops.sgl_kernel.moe_grouped_mm_nt_xe20_w4a16(
                intermediate_cache3,
                intermediate_cache2,
                w2,
                w2_scale,
                w2_zp,
                b2,
                expert_offsets,
                E,
                use_int4_w4a16,
                w2_group_size,
            )
        else:
            moe_grouped_mm_nt(
                intermediate_cache3,
                intermediate_cache2,
                w2,
                b2,
                expert_offsets,
                E,
                activation_type,
                fuse_act=False,
                gemm1_alpha=float(gemm1_alpha) if gemm1_alpha is not None else 1.702,
                gemm1_limit=float(gemm1_limit) if gemm1_limit is not None else 7.0,
            )
    else:
        intermediate_cache1 = _get_moe_ws(
            "intermediate_cache1_fused",
            (M * TopK, N),
            hidden_states.dtype,
            hidden_states.device,
        )
        # GEMM1 (fused act): B = w1 (gate+up). The 4-bit W4A16 paths always use the
        # separate GEMM1 -> activation -> GEMM2 sequence above, so this branch is
        # only for the non-4-bit grouped-GEMM path.
        moe_grouped_mm_nt(
            intermediate_cache1,
            input_A_shuffle,
            w1,
            b1,
            expert_offsets,
            E,
            activation_type,
            fuse_act=True,
            gemm1_alpha=float(gemm1_alpha) if gemm1_alpha is not None else 1.702,
            gemm1_limit=float(gemm1_limit) if gemm1_limit is not None else 7.0,
        )
        # GEMM2: B = w2 (down). Always fuse_act=False on the second GEMM.
        moe_grouped_mm_nt(
            intermediate_cache3,
            intermediate_cache1,
            w2,
            b2,
            expert_offsets,
            E,
            activation_type,
            fuse_act=False,
            gemm1_alpha=float(gemm1_alpha) if gemm1_alpha is not None else 1.702,
            gemm1_limit=float(gemm1_limit) if gemm1_limit is not None else 7.0,
        )

    rsf = 1.0

    if routed_scaling_factor is not None:
        rsf = routed_scaling_factor

    torch.ops.sgl_kernel.apply_shuffle_mul_sum.default(
        intermediate_cache3, out_hidden_states, c_map, rsf, topk_weights
    )

    return out_hidden_states


# ---------------------------------------------------------------------------
# CUTLASS-based fused MoE wrapper (sglang-compatible), merged from the
# formerly-separate cutlass_moe.py. Signature-compatible with sglang's CUDA
# cutlass_fused_experts_fp8. CUDA-only args (*_strides, *_ptrs, enable_es) are
# unused on XPU. `use_mxfp8` selects between DSV3-style FP8 (BS=128, fp32
# scales) and OCP MXFP8 (BS=32, UE8M0 uint8 scales); C++ dispatches on
# scales_a dtype.
# ---------------------------------------------------------------------------


_FP8_E4M3_MIN = -448.0
_FP8_E4M3_MAX = 448.0

_MXFP8_BLOCK_SIZE = 32


def _gemm_out_dtype(out_dtype: torch.dtype) -> torch.dtype:
    """Element type the grouped GEMM stores.

    bf16 halves the D store and makes the following .to(out_dtype) a no-op. The
    kernel has no fp16 epilogue instantiation, so fp16 callers keep fp32 and pay
    the conversion pass.
    """
    return torch.bfloat16 if out_dtype == torch.bfloat16 else torch.float32


def _per_token_group_quant_fp8(x: torch.Tensor, group_size: int = 128):
    """Per-token group quant along last dim. Returns (x_q fp8_e4m3, x_s fp32)."""
    assert x.shape[-1] % group_size == 0
    out_q = torch.empty(x.shape, device=x.device, dtype=torch.float8_e4m3fn)
    out_s_shape = (*x.shape[:-1], x.shape[-1] // group_size)
    out_s = torch.empty(out_s_shape, device=x.device, dtype=torch.float32)
    sgl_per_token_group_quant_8bit(
        x,
        out_q,
        out_s,
        group_size,
        1e-10,
        _FP8_E4M3_MIN,
        _FP8_E4M3_MAX,
        False,
        False,
        None,
        False,
    )
    return out_q, out_s


def _per_token_group_quant_mxfp8(x: torch.Tensor, group_size: int = _MXFP8_BLOCK_SIZE):
    """MXFP8 per-token group quant. Returns (x_q float8_e4m3fn, x_s uint8 UE8M0).

    Uses v1 (enable_v2=False): v2 does not support row-major UE8M0 output.
    """
    assert x.shape[-1] % group_size == 0
    out_q = torch.empty(x.shape, device=x.device, dtype=torch.float8_e4m3fn)
    out_s_shape = (*x.shape[:-1], x.shape[-1] // group_size)
    out_s = torch.empty(out_s_shape, device=x.device, dtype=torch.uint8)
    sgl_per_token_group_quant_8bit(
        x,
        out_q,
        out_s,
        group_size,
        1e-10,
        _FP8_E4M3_MIN,
        _FP8_E4M3_MAX,
        True,  # scale_ue8m0
        False,
        None,
        False,  # enable_v2 (v1 supports row-major UE8M0; v2 does not)
    )
    return out_q, out_s


def cutlass_fused_experts_fp8(
    a: torch.Tensor,
    w1_q: torch.Tensor,
    w2_q: torch.Tensor,
    w1_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    a1_strides: torch.Tensor,
    c1_strides: torch.Tensor,
    a2_strides: torch.Tensor,
    c2_strides: torch.Tensor,
    workspace: torch.Tensor,
    a_ptrs: torch.Tensor,
    b_ptrs: torch.Tensor,
    out_ptrs: torch.Tensor,
    a_scales_ptrs: torch.Tensor,
    b_scales_ptrs: torch.Tensor,
    expert_offsets: torch.Tensor,
    problem_sizes1: torch.Tensor,
    problem_sizes2: torch.Tensor,
    use_fp8_blockscale: bool = True,
    use_mxfp8: bool = False,
    output: Optional[torch.Tensor] = None,
    enable_es: Tuple[bool, bool] = (False, False),
    *,
    activation: str = "silu",
    gemm1_alpha: Optional[float] = None,
    gemm1_limit: Optional[float] = None,
    swiglu_limit: Optional[float] = None,
    routed_scaling_factor: Optional[float] = None,
) -> torch.Tensor:
    """Fused MoE on Intel XPU.

    Mirrors sglang's CUDA cutlass_fused_experts_fp8 signature; CUDA-only args
    (*_strides, *_ptrs, enable_es) are unused on XPU.

    Weights expected in (E, N, K) row-major: w1=(E, n*2, k), w2=(E, k, n).
    MXFP8 scales are (E, n*2, k/32) and (E, k, n/32) un-transposed row-major;
    the kernel transposes B-scales on device. Sglang's dispatcher applies
    .transpose(1, 2) before calling; auto-detected and undone below.

    activation, gemm1_alpha, gemm1_limit and swiglu_limit select the
    activation between the GEMMs as in fused_experts (relu2 takes an n-wide
    w1); routed_scaling_factor scales the combine.

    With USE_DEEPKLOX=1 on Xe3 and bf16 `a`, the grouped GEMMs run on
    deepklox. w1_q/w2_q and their scales must then be prepacked at load time,
    un-transposed, with prepack_moe_weights_xe3 and
    prepack_moe_weight_scales_xe3; the workspace is not read.
    """
    assert use_fp8_blockscale, "Only support fp8 blockscale on XPU"
    assert enable_es == (False, False), "enable_es is CUDA-only"
    assert topk_weights.shape == topk_ids.shape, "topk shape mismatch"
    assert w1_q.dtype == torch.float8_e4m3fn
    assert w2_q.dtype == torch.float8_e4m3fn
    assert w1_q.dim() == 3 and w2_q.dim() == 3, "Weights must be 3D"
    assert w1_q.shape[0] == w2_q.shape[0], "Expert count mismatch w1/w2"
    assert a.dtype in (torch.half, torch.bfloat16), "Invalid input dtype"
    if use_mxfp8:
        assert (
            w1_scale.dtype in _E8M0_DTYPES and w2_scale.dtype in _E8M0_DTYPES
        ), "use_mxfp8=True requires uint8 UE8M0 weight scales"
    else:
        assert (
            w1_scale.dtype == torch.float32 and w2_scale.dtype == torch.float32
        ), "use_mxfp8=False requires fp32 weight scales"
    _validate_moe_activation(activation, gemm1_alpha, gemm1_limit, swiglu_limit)
    gate = 1 if activation == "relu2" else 2

    # Detect on w1 only — w2 is ambiguous when intermediate == k_hidden.
    # Sglang transposes both weights+scales together or not at all.
    hidden_size = a.shape[1]
    if w1_q.shape[2] == hidden_size:
        sglang_transposed = False
    elif w1_q.shape[1] == hidden_size:
        sglang_transposed = True
    else:
        raise AssertionError(
            f"w1_q shape {tuple(w1_q.shape)} incompatible with a.shape[1]={hidden_size}"
        )

    # Views until a path needs the copies: deepklox takes its inputs packed
    # at load time and only needs the shapes.
    if sglang_transposed:
        w1_q = w1_q.transpose(1, 2)
        w2_q = w2_q.transpose(1, 2)
        if w1_scale.dim() == 3:
            w1_scale = w1_scale.transpose(1, 2)
            w2_scale = w2_scale.transpose(1, 2)

    assert w1_q.shape[2] == hidden_size
    assert w2_q.shape[1] == hidden_size
    assert w1_q.shape[1] == gate * w2_q.shape[2]

    del a1_strides, c1_strides, a2_strides, c2_strides
    del a_ptrs, b_ptrs, out_ptrs, a_scales_ptrs, b_scales_ptrs

    out_dtype = a.dtype
    gemm_dtype = _gemm_out_dtype(out_dtype)
    num_experts = w1_q.size(0)
    m = a.size(0)
    k = a.size(1)
    n = w2_q.size(2)
    topk = topk_ids.size(1)
    device = a.device

    quant = "mxfp8" if use_mxfp8 else "fp8_block"
    deepklox_quant = None
    if a.dtype == torch.bfloat16:
        deepklox_quant = _deepklox_packed_kind(
            w1_q, w2_q, w1_scale, w2_scale, (quant,), "cutlass_fused_experts_fp8"
        )
    # After undoing a transposed copy, only contiguous() restores the
    # prepacked register image; it is a no-op for views.
    w1_q, w2_q = w1_q.contiguous(), w2_q.contiguous()
    if deepklox_quant is None:
        _reject_prepacked_on_native(w1_q, w2_q, "cutlass_fused_experts_fp8")
        if w1_scale.dim() != 3 or w2_scale.dim() != 3:
            raise ValueError(
                "cutlass_fused_experts_fp8: prepacked scales run only on deepklox "
                "(USE_DEEPKLOX=1 on Xe3, bf16 activations)"
            )
        w1_scale, w2_scale = w1_scale.contiguous(), w2_scale.contiguous()
        if use_mxfp8:
            w1_scale = w1_scale.view(torch.uint8)
            w2_scale = w2_scale.view(torch.uint8)

    if use_mxfp8 and deepklox_quant is None:
        # MXFP8 gating (mirrors CUDA use_mxfp8 checks).
        from sgl_kernel import is_xe3_arch

        assert is_xe3_arch(), "MXFP8 requires an Xe3P (CRI) XPU"
        assert (
            k % _MXFP8_BLOCK_SIZE == 0
        ), f"MXFP8 requires hidden size divisible by {_MXFP8_BLOCK_SIZE}, got k={k}"
        assert (
            n % _MXFP8_BLOCK_SIZE == 0
        ), f"MXFP8 requires intermediate size divisible by {_MXFP8_BLOCK_SIZE}, got n={n}"
        expected_w1_scale_shape = (
            num_experts,
            w1_q.shape[1],
            w1_q.shape[2] // _MXFP8_BLOCK_SIZE,
        )
        expected_w2_scale_shape = (
            num_experts,
            w2_q.shape[1],
            w2_q.shape[2] // _MXFP8_BLOCK_SIZE,
        )
        assert (
            w1_scale.shape == expected_w1_scale_shape
        ), f"MXFP8 w1_scale must be {expected_w1_scale_shape}, got {tuple(w1_scale.shape)}"
        assert (
            w2_scale.shape == expected_w2_scale_shape
        ), f"MXFP8 w2_scale must be {expected_w2_scale_shape}, got {tuple(w2_scale.shape)}"

    a_map = torch.empty((topk_ids.numel(),), dtype=torch.int32, device=device)
    c_map = torch.empty((topk_ids.numel(),), dtype=torch.int32, device=device)

    # sglang allocates expert_offsets as (E+1,) and slices [:-1]; XPU's
    # prepare_moe_input takes size E. Accept either.
    eo = (
        expert_offsets[:num_experts]
        if expert_offsets.numel() > num_experts
        else expert_offsets
    )

    # prepare_moe_input fills eo with per-expert M counts (not cumulative).
    prepare_moe_input(
        topk_ids,
        eo,
        problem_sizes1,
        problem_sizes2,
        a_map,
        c_map,
        num_experts,
        n,
        k,
    )
    if gate == 1:
        # prepare_moe_input assumes a gated GEMM1 (N = 2n); relu2's w1 is n wide.
        problem_sizes1[:, 1] = n

    # Scatter then quantize. scatter_tokens_to_experts uses c_map (the
    # src->dst permutation) to gather per-expert rows.
    rep_a = torch.empty((m * topk, k), dtype=a.dtype, device=device)
    scatter_tokens_to_experts(a, c_map, rep_a)

    if output is None:
        output = torch.empty((m, k), dtype=out_dtype, device=device)
    if deepklox_quant is not None:
        return _deepklox_fused_moe(
            rep_a,
            w1_q,
            w2_q,
            w1_scale,
            w2_scale,
            deepklox_quant,
            eo,
            c_map,
            topk_weights,
            output,
            activation,
            gemm1_alpha,
            gemm1_limit,
            swiglu_limit,
            routed_scaling_factor,
        )

    # Flat-2D kernel wants cumulative start offsets; exclusive-scan eo.
    expert_starts = torch.zeros(num_experts, dtype=torch.int32, device=device)
    if num_experts > 1:
        expert_starts[1:] = torch.cumsum(eo[:-1], dim=0).to(torch.int32)

    # Pass all experts (including zero-M) directly. The Xe group tile
    # scheduler skips zero-M groups at runtime via ceil_div(0, BLK_M) = 0
    # (xe_tile_scheduler_group.hpp), so the mainloop never runs for them.
    # The driver bypasses sycl-tla's spurious M==0 reject in
    # can_implement — see blockwise_moe_runner.hpp for details.
    if use_mxfp8:
        rep_a_q, rep_a1_scales = _per_token_group_quant_mxfp8(
            rep_a, group_size=_MXFP8_BLOCK_SIZE
        )
    else:
        rep_a_q, rep_a1_scales = _per_token_group_quant_fp8(rep_a, group_size=128)

    # empty is safe: ElementC=void, so C is never read, and every row is fully written.
    # Storing bf16 loses nothing here — the result is quantized to fp8 next anyway.
    c1 = torch.empty((m * topk, w1_q.shape[1]), dtype=gemm_dtype, device=device)

    # Empty int64 sentinels select on-device pointer-table + scale-transpose.
    empty_ptrs = torch.empty((0,), dtype=torch.int64, device=device)
    zeros_stride = torch.zeros((num_experts,), dtype=torch.int64, device=device)
    zeros_layout = torch.zeros((num_experts, 5), dtype=torch.int32, device=device)

    fp8_blockwise_scaled_grouped_mm(
        c1,
        empty_ptrs,
        empty_ptrs,
        empty_ptrs,
        empty_ptrs,
        empty_ptrs,
        rep_a_q,
        w1_q,
        rep_a1_scales,
        w1_scale,
        zeros_stride,
        zeros_stride,
        zeros_stride,
        zeros_layout,
        zeros_layout,
        problem_sizes1,
        expert_starts,
        workspace,
    )

    intermediate = _moe_unfused_activation(
        c1.to(out_dtype), activation, gemm1_alpha, gemm1_limit, swiglu_limit
    )

    if use_mxfp8:
        intermediate_q, a2_scale = _per_token_group_quant_mxfp8(
            intermediate, group_size=_MXFP8_BLOCK_SIZE
        )
    else:
        intermediate_q, a2_scale = _per_token_group_quant_fp8(
            intermediate, group_size=128
        )

    c2 = torch.empty((m * topk, k), dtype=gemm_dtype, device=device)
    fp8_blockwise_scaled_grouped_mm(
        c2,
        empty_ptrs,
        empty_ptrs,
        empty_ptrs,
        empty_ptrs,
        empty_ptrs,
        intermediate_q,
        w2_q,
        a2_scale,
        w2_scale,
        zeros_stride,
        zeros_stride,
        zeros_stride,
        zeros_layout,
        zeros_layout,
        problem_sizes2,
        expert_starts,
        workspace,
    )

    apply_shuffle_mul_sum(
        c2.to(out_dtype),
        output,
        c_map,
        topk_weights.to(out_dtype),
        routed_scaling_factor,
    )
    return output


_MXFP4_BLOCK_SIZE = 32


def cutlass_fused_experts_mxfp4(
    a: torch.Tensor,
    w1_q: torch.Tensor,
    w2_q: torch.Tensor,
    w1_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    output: Optional[torch.Tensor] = None,
    *,
    activation: str = "silu",
    gemm1_alpha: Optional[float] = None,
    gemm1_limit: Optional[float] = None,
    swiglu_limit: Optional[float] = None,
    routed_scaling_factor: Optional[float] = None,
    a_mxfp4: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
) -> torch.Tensor:
    """Fused MoE on XPU using mxfp4_blockwise_scaled_grouped_mm. Slim signature
    mirrors sglang's NVFP4 cutlass_moe_fp4 (no CUDA-only placeholders).
    Weights in (E, N, K/2) uint8 (or int8) packed E2M1 with UE8M0 block-32
    scales:
      w1_q (E, n*2, k/2), w2_q (E, k, n/2),
      w1_scale (E, n*2, k/32), w2_scale (E, k, n/32) (un-transposed).

    activation, gemm1_alpha, gemm1_limit and swiglu_limit select the
    activation between the GEMMs as in fused_experts (relu2 takes an n-wide
    w1); routed_scaling_factor scales the combine.

    With USE_DEEPKLOX=1 on Xe3 and bf16 `a`, the grouped GEMMs run on
    deepklox; the weights and scales must then be prepacked at load time with
    prepack_moe_weights_xe3 and prepack_moe_weight_scales_xe3.

    `a_mxfp4` is `a` already quantized by `quantize_mxfp4_rows` (deepklox
    only); `a` then only carries the shape and dtype and is never read.
    """
    assert topk_weights.shape == topk_ids.shape, "topk shape mismatch"
    assert w1_q.dtype in (torch.uint8, torch.int8), "w1_q must be uint8 (packed MXFP4)"
    assert w2_q.dtype in (torch.uint8, torch.int8), "w2_q must be uint8 (packed MXFP4)"
    assert w1_scale.dtype in _E8M0_DTYPES, "w1_scale must be uint8 (UE8M0)"
    assert w2_scale.dtype in _E8M0_DTYPES, "w2_scale must be uint8 (UE8M0)"
    assert w1_q.dim() == 3 and w2_q.dim() == 3, "Weights must be 3D (E, N, K/2)"
    assert w1_q.shape[0] == w2_q.shape[0], "Expert count mismatch w1/w2"
    assert a.dtype in (torch.half, torch.bfloat16), "Invalid input dtype"
    _validate_moe_activation(activation, gemm1_alpha, gemm1_limit, swiglu_limit)
    gate = 1 if activation == "relu2" else 2

    out_dtype = a.dtype
    gemm_dtype = _gemm_out_dtype(out_dtype)
    num_experts = w1_q.size(0)
    m = a.size(0)
    k = a.size(1)
    n = w2_q.size(2) * 2  # w2_q is (E, k, n/2)
    topk = topk_ids.size(1)
    device = a.device

    assert w1_q.size(2) * 2 == k
    assert w2_q.size(1) == k
    assert w1_q.size(1) == gate * n

    deepklox_quant = None
    if a.dtype == torch.bfloat16:
        deepklox_quant = _deepklox_packed_kind(
            w1_q, w2_q, w1_scale, w2_scale, ("mxfp4",), "cutlass_fused_experts_mxfp4"
        )
    if deepklox_quant is None:
        _reject_prepacked_on_native(w1_q, w2_q, "cutlass_fused_experts_mxfp4")
        if w1_scale.dim() != 3 or w2_scale.dim() != 3:
            raise ValueError(
                "cutlass_fused_experts_mxfp4: prepacked scales run only on deepklox "
                "(USE_DEEPKLOX=1 on Xe3, bf16 activations)"
            )
        w1_q, w2_q = w1_q.view(torch.uint8), w2_q.view(torch.uint8)
        w1_scale, w2_scale = w1_scale.view(torch.uint8), w2_scale.view(torch.uint8)

    a_map = torch.empty((topk_ids.numel(),), dtype=torch.int32, device=device)
    c_map = torch.empty((topk_ids.numel(),), dtype=torch.int32, device=device)

    # prepare_moe_input writes per-expert M counts (not cumulative starts).
    expert_offsets, problem_sizes1, problem_sizes2, a_surface, act_surface = (
        _zeroed_moe_scratch(
            num_experts=num_experts,
            num_rows=topk_ids.numel(),
            k=k,
            n=n,
            # Only the fused producers write into these; the unfused path allocates its own.
            with_surfaces=deepklox_quant is not None
            and device.type == "xpu"
            and (use_fused_gather_quant() or use_fused_act_quant()),
            device=device,
        )
    )

    prepare_moe_input(
        topk_ids,
        expert_offsets,
        problem_sizes1,
        problem_sizes2,
        a_map,
        c_map,
        num_experts,
        n,
        k,
    )
    if gate == 1:
        # prepare_moe_input assumes a gated GEMM1 (N = 2n); relu2's w1 is n wide.
        problem_sizes1[:, 1] = n

    rep_a: Optional[torch.Tensor | Tuple[torch.Tensor, torch.Tensor]] = None
    gemm1_a = None
    if a_mxfp4 is not None:
        if deepklox_quant is None:
            raise ValueError(
                "cutlass_fused_experts_mxfp4: a_mxfp4 runs only on deepklox"
            )
        a_q, a_s = a_mxfp4
        assert a_q.shape == (m, k // 2) and a_s.shape == (m, k // _MXFP4_BLOCK_SIZE)
        routed = _routed_rows(expert_offsets, a_map.numel())
        gemm1_a = gather_prequant_mxfp4_deepklox(
            a_q, a_s, a_map[:routed], expert_offsets
        )
    elif (
        deepklox_quant is not None
        and device.type == "xpu"
        and a.stride(1) == 1
        and use_fused_gather_quant()
    ):
        # One launch gathers the routed rows, quantizes them and writes the
        # A-scale surface, instead of scatter + quantize + pack_a_scales.
        # Under EP only the leading routed rows are gathered; the rest would
        # be other ranks' routes that no GEMM or combine reads.
        routed = _routed_rows(expert_offsets, a_map.numel())
        gemm1_a = gather_mxfp4_quant_deepklox(
            a, a_map[:routed], expert_offsets, surface=a_surface
        )
    elif deepklox_quant == "mxfp4":
        a_q, a_scale = sgl_per_token_group_quant_fp4(a, group_size=_MXFP8_MXFP4_GROUP)
        rep_a = shuffle_rows_with_scales(a_q, a_scale, a_map, m * topk)
    else:
        # XPU scatter doesn't support uint8/fp4; scatter bf16 then quantize.
        rep_a = torch.empty((m * topk, k), dtype=a.dtype, device=device)
        scatter_tokens_to_experts(a, c_map, rep_a)

    if output is None:
        output = torch.empty((m, k), dtype=out_dtype, device=device)
    if deepklox_quant is not None:
        return _deepklox_fused_moe(
            rep_a,
            w1_q,
            w2_q,
            w1_scale,
            w2_scale,
            deepklox_quant,
            expert_offsets,
            c_map,
            topk_weights,
            output,
            activation,
            gemm1_alpha,
            gemm1_limit,
            swiglu_limit,
            routed_scaling_factor,
            gemm1_a=gemm1_a,
            act_surface=act_surface,
        )

    # Flat-2D kernel needs cumulative start offsets.
    expert_starts = torch.zeros(num_experts, dtype=torch.int32, device=device)
    if num_experts > 1:
        expert_starts[1:] = torch.cumsum(expert_offsets[:-1], dim=0).to(torch.int32)

    rep_a_q, rep_a1_scales = sgl_per_token_group_quant_fp4(
        rep_a, group_size=_MXFP4_BLOCK_SIZE
    )

    # empty is safe: ElementC=void, so C is never read, and every row is fully written.
    c1 = torch.empty((m * topk, w1_q.shape[1]), dtype=gemm_dtype, device=device)
    # Empty sentinels -> on-device ptr-table + scale-transpose.
    empty_ptrs = torch.empty((0,), dtype=torch.int64, device=device)
    workspace = torch.zeros((64 * 1024 * 1024,), dtype=torch.uint8, device=device)

    mxfp4_blockwise_scaled_grouped_mm(
        c1,
        empty_ptrs,
        empty_ptrs,
        empty_ptrs,
        empty_ptrs,
        empty_ptrs,
        rep_a_q,
        w1_q,
        rep_a1_scales,
        w1_scale,
        problem_sizes1,
        expert_starts,
        workspace,
    )

    intermediate = _moe_unfused_activation(
        c1.to(out_dtype), activation, gemm1_alpha, gemm1_limit, swiglu_limit
    )

    intermediate_q, a2_scale = sgl_per_token_group_quant_fp4(
        intermediate, group_size=_MXFP4_BLOCK_SIZE
    )

    c2 = torch.empty((m * topk, k), dtype=gemm_dtype, device=device)
    mxfp4_blockwise_scaled_grouped_mm(
        c2,
        empty_ptrs,
        empty_ptrs,
        empty_ptrs,
        empty_ptrs,
        empty_ptrs,
        intermediate_q,
        w2_q,
        a2_scale,
        w2_scale,
        problem_sizes2,
        expert_starts,
        workspace,
    )

    apply_shuffle_mul_sum(
        c2.to(out_dtype),
        output,
        c_map,
        topk_weights.to(out_dtype),
        routed_scaling_factor,
    )
    return output


def restore_gemm_column_permutation(n: int, device=None) -> torch.Tensor:
    """Index that permutes a weight's N rows for the fused row restore.

    ``moe_grouped_mm_nt_xe35(..., row_dest=...)`` writes sorted GEMM rows to
    their routes; it needs the weights' N rows permuted within each 64-row
    block so that position ``16 * i + l`` holds column ``4 * l + i``: the
    fused GEMM's lane ``l`` then owns four adjacent output columns and stores
    each row with one contiguous write. Apply as ``weights[:, index, :]`` to
    ``[E, N, K]`` weights (N a multiple of 64).
    """
    if n % 64:
        raise ValueError("restore GEMM weights need N as a multiple of 64")
    return torch.arange(n, device=device).view(-1, 16, 4).transpose(1, 2).reshape(-1)
