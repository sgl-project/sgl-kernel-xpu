from enum import Enum
from typing import Any, Dict, NamedTuple, Optional, Tuple

import torch

from .elementwise import silu_and_mul
from .gemm import sgl_per_token_group_quant_8bit, sgl_per_token_group_quant_fp4
from .utils import _query_device, is_xe3_arch

_MOE_SCORING_FUNC_MAP = {
    "sigmoid": 0,
    "softmax": 1,
}

_MOE_BIASED_TOPK_SCORING_MAP = {
    "sigmoid": 0,
    "sqrtsoftplus": 1,
}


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


def topk_sigmoid(
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    gating_output: torch.Tensor,
    renormalize: bool = False,
    correction_bias: Optional[torch.Tensor] = None,
    routed_scaling_factor: float = 1.0,
    num_fused_shared_experts: int = 0,
) -> None:
    torch.ops.sgl_kernel.topk_sigmoid.default(
        topk_weights,
        topk_ids,
        gating_output,
        renormalize,
        correction_bias,
        routed_scaling_factor,
        num_fused_shared_experts,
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


def paged_experts_decide(
    topk: torch.Tensor,
    topk_weights: torch.Tensor,
    step: torch.Tensor,
    slot_expert: torch.Tensor,
    expert_slot: torch.Tensor,
    slot_lastuse: torch.Tensor,
    src: torch.Tensor,
    dst: torch.Tensor,
    count: torch.Tensor,
    run_ids: torch.Tensor,
    run_w: torch.Tensor,
) -> None:
    """Make every expert in ``topk`` (``[T]`` int32 routed ids, outside ``[0, E)`` = padding,
    ``T <= K``) resident in the layer's K expert slots, least recently used first.

    Keeps the resident ones and gives each missing one, in entry order, the least recently used
    slot the step does not use (lowest slot on ties). Moves the residency state in place: ``step``
    ``[1]``, ``slot_expert`` and ``slot_lastuse`` ``[K]``, ``expert_slot`` ``[E]`` (-1: none).
    Writes the page-in plan (expert -> slot) to ``src``/``dst`` ``[K]`` and its length to
    ``count`` ``[1]``, and the MoE runner's inputs: ``run_ids`` ``[T]``, the slot holding each
    entry's expert, and ``run_w`` ``[T]`` float32, its weight from ``topk_weights`` ``[T]``
    float32; padding gets slot 0 and weight 0. All other tensors are int32.
    """
    torch.ops.sgl_kernel.paged_experts_decide.default(
        topk,
        topk_weights,
        step,
        slot_expert,
        expert_slot,
        slot_lastuse,
        src,
        dst,
        count,
        run_ids,
        run_w,
    )


def paged_experts_gather(
    hosts: torch.Tensor,
    gpus: torch.Tensor,
    row_bytes: torch.Tensor,
    src: torch.Tensor,
    dst: torch.Tensor,
    count: torch.Tensor,
    blocks: int = 256,
) -> None:
    """Copy expert ``src[i]`` into slot ``dst[i]`` for ``i < count[0]``, for every paged tensor.

    ``hosts``/``gpus``/``row_bytes`` are int64 device tensors with one entry per paged tensor: the
    address of its expert store in pinned host memory (``data_ptr()``), the address of its K-slot
    device table, and its size per expert in bytes. ``src``/``dst``/``count`` are int32 device
    tensors, as ``paged_experts_decide`` writes them; the count is read on the device. ``blocks``
    work-groups of 128 work-items copy (fewer leave the device to a kernel running beside).
    """
    torch.ops.sgl_kernel.paged_experts_gather.default(
        hosts, gpus, row_bytes, src, dst, count, blocks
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
):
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


def scatter_tokens_to_experts(input, src2dst_map, output):
    torch.ops.sgl_kernel.scatter_tokens_to_experts.default(input, src2dst_map, output)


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


_MAX_INPLACE_TRANSPOSE_BYTES = 16 << 20


def _query_xpu_device_arch(dev_idx: int) -> Tuple[bool, bool]:
    major, minor = _query_device(dev_idx)
    return (major == 2), (major == 3 and minor == 5)


def _query_tensor_xpu_arch(
    w: torch.Tensor, *, allow_non_xpu_fallback: bool = False
) -> Tuple[bool, bool]:
    if w.device.type == "xpu":
        dev_idx = (
            torch.xpu.current_device() if w.device.index is None else w.device.index
        )
        return _query_xpu_device_arch(dev_idx)
    if allow_non_xpu_fallback and torch.xpu.is_available():
        return _query_xpu_device_arch(torch.xpu.current_device())
    return False, False


def _is_valid_w8a16_scale_layout(scale: torch.Tensor) -> bool:
    if scale.is_contiguous():
        return True
    return (
        scale.ndim == 3
        and scale.stride(1) == 1
        and scale.stride(2) >= scale.shape[1]
        and (scale.shape[0] <= 1 or scale.stride(0) >= scale.shape[2] * scale.stride(2))
    )


def _is_aligned_xe2_layout_b(w: torch.Tensor) -> bool:
    if w.ndim != 3 or w.stride(1) != 1 or w.stride(2) < w.shape[1]:
        return False
    if w.shape[0] > 1 and w.stride(0) < w.shape[2] * w.stride(2):
        return False
    elem_bytes = w.element_size()
    if (w.data_ptr() % 64) != 0:
        return False
    if (w.stride(2) * elem_bytes) % 16 != 0:
        return False
    if w.shape[0] > 1 and (w.stride(0) * elem_bytes) % 64 != 0:
        return False
    return True


def _normalize_col_major_view(
    w: torch.Tensor, *, require_hw_alignment: bool = False
) -> Optional[torch.Tensor]:
    """Return a zero-copy `[E, N, K]` view with `stride(1) == 1` if `w` is already Layout B."""
    if not (
        w.ndim == 3
        and w.stride(1) == 1
        and w.stride(2) >= w.shape[1]
        and (w.shape[0] <= 1 or w.stride(0) >= w.shape[2] * w.stride(2))
    ):
        return None
    if require_hw_alignment and not _is_aligned_xe2_layout_b(w):
        return None
    return w


def _can_reuse_storage_inplace(w: torch.Tensor) -> bool:
    elem_bytes = w.element_size()
    if not (
        w.storage_offset() == 0
        and w.untyped_storage().nbytes() == w.numel() * elem_bytes
        and (w.data_ptr() % 64) == 0
    ):
        return False
    # Prove exclusive StorageImpl ownership before destructive in-place set_():
    # `st = w.untyped_storage()` holds 1 ref and `w`'s TensorImpl holds 1 ref -> 2 iff no alias exists.
    storage_use_count = getattr(torch._C, "_storage_Use_Count", None)
    if storage_use_count is None:
        return False
    st = w.untyped_storage()
    return storage_use_count(st._cdata) == 2


def _alloc_aligned_layout_b(
    src: torch.Tensor, *, deinterleave_gpt_oss: bool = False
) -> torch.Tensor:
    """Allocate a hardware-aligned Layout-B `[E, N, K]` tensor from `[E, N, K]` `src` without extra `cat` copies."""
    e_dim, n_dim, k_dim = src.shape
    elem_bytes = src.element_size()
    pitch_align = max(1, 16 // elem_bytes)
    expert_align = max(1, 64 // elem_bytes)
    ld_b = ((n_dim + pitch_align - 1) // pitch_align) * pitch_align
    expert_stride = (((ld_b * k_dim) + expert_align - 1) // expert_align) * expert_align
    if e_dim == 0:
        return torch.empty((0, n_dim, k_dim), dtype=src.dtype, device=src.device)

    if ld_b == n_dim and expert_stride == n_dim * k_dim:
        out_kn = torch.empty((e_dim, k_dim, n_dim), dtype=src.dtype, device=src.device)
        if deinterleave_gpt_oss:
            half_n = n_dim // 2
            out_kn[:, :, :half_n].copy_(src[:, 0::2, :].transpose(1, 2))
            out_kn[:, :, half_n:].copy_(src[:, 1::2, :].transpose(1, 2))
        else:
            out_kn.copy_(src.transpose(1, 2))
        return out_kn.transpose(1, 2)

    total_elems = (e_dim - 1) * expert_stride + ld_b * k_dim
    storage_buf = torch.zeros((total_elems,), dtype=src.dtype, device=src.device)
    out = storage_buf.as_strided((e_dim, n_dim, k_dim), (expert_stride, 1, ld_b))
    if deinterleave_gpt_oss:
        half_n = n_dim // 2
        out[:, :half_n, :].copy_(src[:, 0::2, :])
        out[:, half_n:, :].copy_(src[:, 1::2, :])
    else:
        out.copy_(src)
    return out


def _ensure_xe2_col_major_weight(
    w: torch.Tensor, *, deinterleave_gpt_oss: bool = False
) -> torch.Tensor:
    """Return an aligned Layout-B `[E, N, K]` tensor using `O(1/E)` temporary memory.

    When `w` exclusively owns its contiguous `[E, N, K]` storage (verified via
    `StorageImpl` refcount) and satisfies 16B/64B alignment, transposes expert
    blocks in place using a staging buffer of size `max(16 MiB, 1 expert)`
    (`O(1/E)` of layer weight) and updates strides via `w.set_(...)` (preserving
    `w.untyped_storage()` and `w.data_ptr()` at 1.0x HBM). When storage is
    shared with any alias (e.g., `w.detach()`, view, or slice) or unaligned,
    allocates a fresh Layout-B buffer and rebinds `w.data` without mutating the
    shared storage.
    """
    expected_mode = "gpt_oss" if deinterleave_gpt_oss else "standard"
    existing_mode = getattr(w, "_sgl_moe_layout_b_mode", None)
    if existing_mode is not None and existing_mode != expected_mode:
        raise ValueError(
            f"MoE weight was prepared with Layout-B mode '{existing_mode}', which "
            f"conflicts with requested mode '{expected_mode}'. Call "
            "prepare_moe_weights(...) with matching activation/gemm1_alpha flags."
        )

    norm = _normalize_col_major_view(w, require_hw_alignment=True)
    if norm is not None:
        if w.dtype == torch.bfloat16 and existing_mode is None:
            w._sgl_moe_layout_b_mode = expected_mode
        return norm

    if w.device.type == "xpu" and torch.xpu.is_current_stream_capturing():
        raise RuntimeError(
            "MoE weights on XPU must be prepared via sgl_kernel.prepare_moe_weights(...) "
            "after loading or warmed up once in eager mode before XPU Graph capture."
        )

    src = _normalize_col_major_view(w)
    was_already_layout_b = src is not None
    if src is None:
        assert (
            w.ndim == 3 and w.stride(2) == 1
        ), f"Expected 3D MoE weight with unit N-stride or unit K-stride, got shape={w.shape}, stride={w.stride()}"
        src = w

    # Only deinterleave when transitioning from checkpoint K-major layout; an
    # unaligned Layout-B slice already holds canonical Layout-B row ordering.
    apply_deinterleave = deinterleave_gpt_oss and not was_already_layout_b
    e_dim, n_dim, k_dim = src.shape
    elem_bytes = src.element_size()
    naturally_aligned = (n_dim * elem_bytes) % 16 == 0 and (
        e_dim <= 1 or (n_dim * k_dim * elem_bytes) % 64 == 0
    )
    if (
        src is w
        and w.is_contiguous()
        and naturally_aligned
        and _can_reuse_storage_inplace(w)
        and e_dim > 0
    ):
        expert_bytes = n_dim * k_dim * elem_bytes
        chunk = max(
            1,
            min(e_dim, max(1, _MAX_INPLACE_TRANSPOSE_BYTES // max(1, expert_bytes))),
        )
        half_n = n_dim // 2
        with torch.no_grad():
            tmp = torch.empty((chunk, k_dim, n_dim), dtype=w.dtype, device=w.device)
            for e0 in range(0, e_dim, chunk):
                c = min(chunk, e_dim - e0)
                buf = tmp[:c]
                if apply_deinterleave:
                    buf[:, :, :half_n].copy_(w[e0 : e0 + c, 0::2, :].transpose(1, 2))
                    buf[:, :, half_n:].copy_(w[e0 : e0 + c, 1::2, :].transpose(1, 2))
                else:
                    buf.copy_(w[e0 : e0 + c].transpose(1, 2))
                w[e0 : e0 + c].view(c, k_dim, n_dim).copy_(buf)
            del tmp
            w.set_(
                w.untyped_storage(),
                w.storage_offset(),
                (e_dim, n_dim, k_dim),
                (n_dim * k_dim, 1, n_dim),
            )
        if w.dtype == torch.bfloat16:
            w._sgl_moe_layout_b_mode = expected_mode
        return w

    converted = _alloc_aligned_layout_b(src, deinterleave_gpt_oss=apply_deinterleave)
    with torch.no_grad():
        w.data = converted
    if w.dtype == torch.bfloat16:
        w._sgl_moe_layout_b_mode = expected_mode
    return w


def _canonicalize_xe2_mxfp8_zero_scales(
    w: torch.Tensor, scale: Optional[torch.Tensor]
) -> None:
    """Canonicalize OCP MX all-zero weight blocks (`e8m0 == 0`) to `127` (`1.0`) async on device.

    OCP MX quantizers encode all-zero 32-element weight blocks with `e8m0 = 0`
    (`2^-127`), which falls below the Xe2 folded fast-path range `[2^-117, 2^7]`.
    Rewriting `e8m0 = 0 -> 127` only where all 32 FP8 bytes are `±0.0` is
    bit-exact (`±0.0 * 1.0 == ±0.0 * 2^-127`) and keeps padded/pruned checkpoints
    on the fast path without any host-device synchronization.
    """
    if (
        scale is None
        or scale.ndim != 3
        or scale.dtype not in (torch.uint8, torch.float8_e8m0fnu)
        or w.ndim != 3
        or w.shape[0] != scale.shape[0]
        or w.shape[1] != scale.shape[1]
        or w.shape[2] != scale.shape[2] * 32
    ):
        return
    if w.device.type == "xpu" and torch.xpu.is_current_stream_capturing():
        return

    with torch.no_grad():
        e_dim, n_dim, k_dim = w.shape
        kb_dim = scale.shape[2]
        expert_bytes = n_dim * k_dim * w.element_size()
        # Account for peak live intermediates per expert: optional contiguous
        # chunk copy (when w is already Layout-B) + 1B/elem zero-comparison mask
        # + 3 scale-sized bool masks.
        per_expert_temp_bytes = (
            2 if not w.is_contiguous() else 1
        ) * expert_bytes + 3 * n_dim * kb_dim
        chunk = max(
            1,
            min(
                e_dim,
                max(1, _MAX_INPLACE_TRANSPOSE_BYTES // max(1, per_expert_temp_bytes)),
            ),
        )
        rebind_scale = not _can_reuse_storage_inplace(scale)
        target_scale = scale.clone() if rebind_scale else scale
        s_u8 = (
            target_scale.view(torch.uint8)
            if target_scale.dtype == torch.float8_e8m0fnu
            else target_scale
        )
        for e0 in range(0, e_dim, chunk):
            e1 = min(e_dim, e0 + chunk)
            w_chunk = w[e0:e1]
            if not w_chunk.is_contiguous():
                w_chunk = w_chunk.contiguous()
            block_all_zero = (w_chunk.view(e1 - e0, n_dim, kb_dim, 32) == 0).all(dim=-1)
            fix_mask = (s_u8[e0:e1] == 0) & block_all_zero
            s_u8[e0:e1].masked_fill_(fix_mask, 127)
            del w_chunk, block_all_zero, fix_mask
        if rebind_scale:
            scale.data = target_scale


_MOE_FP8_BLOCK = 128
_MOE_MXFP8_MXFP4_GROUP = 32  # MXFP8 and MXFP4 use 1x32 groups on A and B.
_E8M0_DTYPES = (torch.uint8, torch.float8_e8m0fnu)


def _round_up(value: int, alignment: int) -> int:
    return (value + alignment - 1) // alignment * alignment


class MoeWeightQuantization(str, Enum):
    FP8_BLOCK = "fp8_block"
    MXFP8 = "mxfp8"
    MXFP4 = "mxfp4"


class MoeWeightPlan(NamedTuple):
    """What :func:`get_moe_weight_plan` decided for one MoE layer's weights.

    Callers pass it to :func:`prepare_moe_weights` without reading its fields;
    a build whose MoE kernels read another weight layout records it here.
    """

    quantization: MoeWeightQuantization


def _moe_weight_scale_spec(
    quantization: MoeWeightQuantization, weight: torch.Tensor
) -> Tuple[Tuple[int, int, int], Tuple[torch.dtype, ...]]:
    if weight.ndim != 3:
        raise ValueError(f"MoE weights must be rank 3, got shape {tuple(weight.shape)}")

    experts, n, k = weight.shape
    if quantization == MoeWeightQuantization.FP8_BLOCK:
        if weight.dtype != torch.float8_e4m3fn:
            raise ValueError("FP8 block MoE weights must use float8_e4m3fn")
        scale_shape = (
            experts,
            _round_up(n, _MOE_FP8_BLOCK) // _MOE_FP8_BLOCK,
            k // _MOE_FP8_BLOCK,
        )
        scale_dtypes = (torch.float32,)
    elif quantization == MoeWeightQuantization.MXFP8:
        if weight.dtype != torch.float8_e4m3fn:
            raise ValueError("MXFP8 MoE weights must use float8_e4m3fn")
        scale_shape = (experts, n, k // _MOE_MXFP8_MXFP4_GROUP)
        scale_dtypes = _E8M0_DTYPES
    elif quantization == MoeWeightQuantization.MXFP4:
        if weight.dtype not in (torch.int8, torch.uint8):
            raise ValueError("MXFP4 MoE weights must use int8 or uint8")
        k *= 2
        scale_shape = (experts, n, k // _MOE_MXFP8_MXFP4_GROUP)
        scale_dtypes = _E8M0_DTYPES
    else:
        raise NotImplementedError("Unsupported MOE quantization", quantization)

    group_size = (
        _MOE_FP8_BLOCK
        if quantization == MoeWeightQuantization.FP8_BLOCK
        else _MOE_MXFP8_MXFP4_GROUP
    )
    if k % group_size:
        raise ValueError(
            f"{quantization.value} MoE K dimension {k} must be divisible by {group_size}"
        )
    return scale_shape, scale_dtypes


def _validate_moe_weight_inputs(
    quantization: MoeWeightQuantization,
    weights: Tuple[torch.Tensor, torch.Tensor],
    scales: Tuple[torch.Tensor, torch.Tensor],
) -> None:
    if len(weights) != 2 or len(scales) != 2:
        raise ValueError("MoE weight preparation requires two weights and two scales")

    device = weights[0].device
    for weight, scale in zip(weights, scales):
        if weight.device != device or scale.device != device:
            raise ValueError("MoE weights and scales must be on the same device")
        scale_shape, scale_dtypes = _moe_weight_scale_spec(quantization, weight)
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
    if weights[0].shape[0] != weights[1].shape[0]:
        raise ValueError("MoE weight pairs must have the same number of experts")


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

    _validate_moe_weight_inputs(quantization, weights, scales)
    # The native MoE kernels read the weights as given.
    # TODO: will be optimized with kernel libs.
    del has_bias
    return MoeWeightPlan(quantization)


def _prepare_moe_weights_with_plan(
    plan: MoeWeightPlan,
    weights: Tuple[torch.Tensor, torch.Tensor],
    scales: Tuple[torch.Tensor, torch.Tensor],
) -> Tuple[Tuple[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor]]:
    _validate_moe_weight_inputs(plan.quantization, weights, scales)
    prepare_moe_weights(
        weights[0],
        weights[1],
        w1_scale=scales[0],
        w2_scale=scales[1],
        use_mxfp4_w4a16=plan.quantization == MoeWeightQuantization.MXFP4,
    )
    return weights, scales


def prepare_moe_weights(
    w1: torch.Tensor,
    w2: torch.Tensor,
    scales: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    *,
    b1: Optional[torch.Tensor] = None,
    b2: Optional[torch.Tensor] = None,
    activation: str = "silu",
    use_fp8_w8a8: bool = False,
    use_int8_w8a8: bool = False,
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
    gemm1_alpha: Optional[float] = None,
    gemm1_limit: Optional[float] = None,
    swiglu_limit: Optional[float] = None,
    **kwargs: Any,
) -> Optional[
    Tuple[Tuple[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor]]
]:
    """Prepare MoE weights, scales, and biases in place for the active XPU architecture.

    Mirrors the semantic parameter vocabulary of `fused_experts` so upstream
    callers (`sglang`) invoke a single load-time hook on `nn.Parameter` tensors
    without exposing microarchitecture or layout details:
    - On Xe2: converts BF16 and FP8/MXFP8 weights in place (`max(16 MiB, 1 expert)`
      = `O(1/E)` temporary memory via `set_()` when storage is exclusively owned;
      otherwise allocates a fresh Layout-B buffer and rebinds `.data` so aliases
      are never corrupted), canonically block-splitting `[gate, up]` for BF16
      GPT-OSS (`gemm1_alpha` set); casts BF16 biases to FP32; for MXFP8 scales,
      asynchronously canonicalizes all-zero weight blocks with `e8m0 == 0` to
      `127` (`scale = 1.0`, bit-exact) so zero-padded/pruned checkpoints stay on
      the fast path without host sync (K-major `[E, N, K/32]` MXFP8 scales are
      preferred over N-major for L1 locality and 4x-K vectorized scale loads).
    - On Xe3 and future XPU architectures: currently a no-op (preserving existing
      Xe3 behavior unchanged while providing a stable entry point for future
      architecture-specific layout optimizations).
    - Idempotent across repeated calls and safely no-ops on unsupported dtypes
      or non-XPU tensors.

    Plan form: ``prepare_moe_weights(plan, (w1, w2), (w1_scale, w2_scale))``
    with a :class:`MoeWeightPlan` from :func:`get_moe_weight_plan` validates them,
    prepares them in place as above and returns the same
    ``((w1, w2), (w1_scale, w2_scale))`` tensors.
    """
    if isinstance(w1, MoeWeightPlan):
        return _prepare_moe_weights_with_plan(w1, w2, scales)
    if scales is not None:
        raise TypeError("scales is only accepted together with a MoeWeightPlan")
    del (
        use_fp8_w8a8,
        w1_zp,
        w2_zp,
        w1_g_idx_perm,
        w2_g_idx_perm,
        a1_scale,
        a2_scale,
        block_shape,
        gemm1_limit,
        swiglu_limit,
        kwargs,
    )
    xe2, _ = _query_tensor_xpu_arch(w1)
    if not xe2:
        return

    with torch.no_grad():
        if b1 is not None and b1.dtype == torch.bfloat16:
            b1.data = b1.float()
        if b2 is not None and b2.dtype == torch.bfloat16:
            b2.data = b2.float()

    if use_int4_w4a16 or use_mxfp4_w4a16:
        return

    if use_int8_w8a8:
        if w1.dtype == torch.int8 and w2.dtype == torch.int8:
            _ensure_xe2_col_major_weight(w1, deinterleave_gpt_oss=False)
            _ensure_xe2_col_major_weight(w2, deinterleave_gpt_oss=False)
        return

    if w1.dtype not in (torch.bfloat16, torch.float8_e4m3fn):
        return

    is_bf16_gpt_oss = (
        w1.dtype == torch.bfloat16 and activation == "silu" and gemm1_alpha is not None
    )
    if w1.dtype == torch.float8_e4m3fn:
        _canonicalize_xe2_mxfp8_zero_scales(w1, w1_scale)
        _canonicalize_xe2_mxfp8_zero_scales(w2, w2_scale)
    _ensure_xe2_col_major_weight(w1, deinterleave_gpt_oss=is_bf16_gpt_oss)
    _ensure_xe2_col_major_weight(w2, deinterleave_gpt_oss=False)


def _resolve_moe_activation_type(
    activation: str,
    gemm1_alpha: Optional[float] = None,
    gemm1_limit: Optional[float] = None,
    swiglu_limit: Optional[float] = None,
) -> Tuple[int, str, Optional[float]]:
    """Map activation name and optional clamp limits to numerical activation_type.

    Returns `(activation_type, activation_str, effective_gemm1_limit)`:
      0: silu
      1: gelu_tanh
      2: swiglu_gpt_oss
      3: relu2
      4: swiglu_deepseek_v4
      5: gelu_erf
    """
    if activation == "silu":
        if gemm1_alpha is not None:
            assert (
                gemm1_limit is not None
            ), "gemm1_limit must be provided when gemm1_alpha is set for swiglu for GPT-OSS"
            return 2, "swiglu_gpt_oss", gemm1_limit
        if swiglu_limit is not None:
            assert swiglu_limit > 0, "swiglu_limit must be > 0"
            return 4, "swiglu_deepseek_v4", float(swiglu_limit)
        return 0, "silu", None
    if activation in ("gelu", "gelu_tanh"):
        return 1, "gelu_tanh", None
    if activation == "gelu_erf":
        return 5, "gelu_erf", None
    if activation == "relu2":
        return 3, "relu2", None
    raise ValueError(f"Unsupported activation {activation}")


def _apply_unfused_moe_activation(
    intermediate_cache1: torch.Tensor,
    activation_type: int,
    gemm1_alpha: Optional[float],
    gemm1_limit: Optional[float],
    swiglu_limit: Optional[float],
    intermediate_cache2: torch.Tensor,
) -> torch.Tensor:
    """Apply standalone activation in the unfused GEMM1 -> activation -> GEMM2 sequence."""
    if activation_type == 2:
        return torch.ops.sgl_kernel.swiglu_gpt_oss_sigmoid_alpha(
            intermediate_cache1, gemm1_alpha, gemm1_limit
        )
    if activation_type == 0:
        torch.ops.sgl_kernel.silu_and_mul(intermediate_cache2, intermediate_cache1)
    elif activation_type == 4:
        torch.ops.sgl_kernel.silu_and_mul_clamp(
            intermediate_cache2, intermediate_cache1, float(swiglu_limit)
        )
    elif activation_type == 1:
        torch.ops.sgl_kernel.gelu_tanh_and_mul(intermediate_cache2, intermediate_cache1)
    elif activation_type == 5:
        torch.ops.sgl_kernel.gelu_and_mul(intermediate_cache2, intermediate_cache1)
    elif activation_type == 3:
        torch.clamp_min(intermediate_cache1, 0, out=intermediate_cache2)
        torch.square(intermediate_cache2, out=intermediate_cache2)
    else:
        raise AssertionError(f"unsupported unfused activation type: {activation_type}")
    return intermediate_cache2


def _normalize_block_shape(
    block_shape: Optional[list[int]], param_name: str = "block_shape"
) -> Optional[tuple[int, int]]:
    if block_shape is None:
        return None
    norm = list(block_shape)
    if len(norm) == 1:
        norm = [1, norm[0]]
    assert (
        len(norm) == 2
    ), f"{param_name} must have 1 or 2 dimensions, got {block_shape}"
    bn, bk = int(norm[0]), int(norm[1])
    assert (
        bn >= 1 and (bn & (bn - 1)) == 0
    ), f"{param_name} block_n must be a power of two >= 1, got {block_shape}"
    assert (
        bk >= 32 and (bk & (bk - 1)) == 0
    ), f"{param_name} block_k must be a power of two >= 32, got {block_shape}"
    return bn, bk


def _validate_fp8_weight_scale(
    scale: torch.Tensor,
    weights: torch.Tensor,
    name: str,
    allow_scalar: bool,
    block_shape: Optional[tuple[int, int]] = None,
    raw_block_shape: Optional[list[int]] = None,
) -> str:
    """Validate an FP8 expert scale tensor against logical `[E, N, K]` weights."""
    n_dim, k_dim = weights.shape[1], weights.shape[2]
    is_mxfp8 = scale.dtype in (torch.uint8, torch.float8_e8m0fnu)
    if is_mxfp8:
        if block_shape is not None:
            assert block_shape == (
                1,
                32,
            ), f"MXFP8 scales require block_shape=[1, 32] or [32], got {raw_block_shape}"
        assert scale.ndim == 3, f"{name} MXFP8 scales must be 3D [E, N, K/32]"
        assert scale.shape[0] == weights.shape[0], (
            f"{name} expert dimension {scale.shape[0]} must match weights "
            f"expert dimension {weights.shape[0]}"
        )
        assert scale.shape[1] == n_dim, (
            f"{name} MXFP8 scale N dimension {scale.shape[1]} must match weights "
            f"N dimension {n_dim}"
        )
        assert (
            k_dim % 32 == 0
        ), f"{name} MXFP8 scale requires K divisible by 32, got K={k_dim}"
        assert scale.shape[2] == k_dim // 32, (
            f"{name} MXFP8 scale K dimension {scale.shape[2]} must equal K/32 "
            f"({k_dim // 32})"
        )
        return "mxfp8"

    allowed_dtypes = (torch.float32, torch.bfloat16)
    assert (
        scale.dtype in allowed_dtypes
    ), f"{name} must have dtype in {allowed_dtypes}, got {scale.dtype}"
    assert scale.ndim in (
        (1, 2, 3) if allow_scalar else (3,)
    ), f"{name} must be 1D, 2D, or 3D, got shape {tuple(scale.shape)}"
    assert scale.shape[0] == weights.shape[0], (
        f"{name} expert dimension {scale.shape[0]} must match weights "
        f"expert dimension {weights.shape[0]}"
    )
    if scale.ndim == 1:
        assert allow_scalar, f"{name} scalar scales are not supported for this FP8 path"
        assert (
            block_shape is None
        ), f"block_shape is only valid for 3D block scales, got {raw_block_shape}"
        return "scalar"
    if scale.ndim == 2:
        assert allow_scalar, f"{name} 2D scales are not supported for this FP8 path"
        assert (
            block_shape is None
        ), f"block_shape is only valid for 3D block scales, got {raw_block_shape}"
        expected_columns = 2 if name == "w1_scale" else 1
        if scale.shape[1] == n_dim:
            return "channel"
        assert scale.shape[1] in (1, expected_columns), (
            f"{name} scalar scale shape must be [E, 1] or "
            f"[E, {expected_columns}], got {tuple(scale.shape)}"
        )
        return "scalar"

    s_n, s_k = scale.shape[1], scale.shape[2]
    if block_shape is not None:
        bn, bk = block_shape
        assert (
            k_dim % bk == 0
        ), f"{name} block scales require K divisible by {bk}, got K={k_dim}"
        expected_shape = (
            weights.shape[0],
            (n_dim + bn - 1) // bn,
            k_dim // bk,
        )
        assert tuple(scale.shape) == expected_shape, (
            f"{name} block scales for block_shape={[bn, bk]} must have shape "
            f"{expected_shape}, got {tuple(scale.shape)}"
        )
        return "block"

    if s_n == n_dim and s_k == 1:
        assert (
            allow_scalar
        ), f"{name} per-channel scales are not supported for this FP8 path"
        return "channel"

    assert (
        1 <= s_n <= n_dim
    ), f"{name} 3D scale N dimension {s_n} must be in [1, {n_dim}]"
    assert (
        s_k >= 1 and k_dim % s_k == 0
    ), f"{name} K={k_dim} must be divisible by scale groups {s_k}"
    if s_k > 1:
        group_size = k_dim // s_k
        assert (
            group_size >= 32 and (group_size & (group_size - 1)) == 0
        ), f"{name} group_size must be a power of two >= 32, got {group_size}"
    if 2 <= s_n < n_dim:
        matched = any(((n_dim + (1 << sh) - 1) >> sh) == s_n for sh in range(1, 21))
        assert matched, (
            f"{name} 3D block scales shape {tuple(scale.shape)} is incompatible "
            f"with N={n_dim} (expected ceil(N / block_n) for a power-of-two block_n)"
        )
    return "block"


class FusedExpertsFeatures(NamedTuple):
    """Optional ``fused_experts`` capabilities of this build.

    - ``mxfp4_act_input``: ``fused_experts`` with MXFP4 weights takes
      pre-quantized MXFP4 activations through ``a_mxfp4``.
    """

    mxfp4_act_input: bool


def fused_experts_features() -> FusedExpertsFeatures:
    """The optional ``fused_experts`` capabilities of this build (see :class:`FusedExpertsFeatures`)."""
    # TODO: will be optimized with kernel libs.
    return FusedExpertsFeatures(mxfp4_act_input=False)


def _quantize_moe_int8_activations(
    act: torch.Tensor,
    a_scale: Optional[torch.Tensor],
    w_scale: torch.Tensor,
    expert_offsets: torch.Tensor,
    ws_tag: str,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Quantize 2D BF16 MoE activations into workspace-backed INT8 + FP32 scales."""
    rows, cols = act.shape
    q_act = _get_moe_ws(f"{ws_tag}_q", (rows, cols), torch.int8, act.device)
    num_k_groups = w_scale.shape[2] if w_scale.ndim == 3 and w_scale.shape[2] > 1 else 1

    if a_scale is not None:
        assert (
            a_scale.dtype == torch.float32
        ), f"static INT8 activation scale must be float32, got {a_scale.dtype}"
        assert num_k_groups == 1, (
            "static INT8 activation scale is only supported for scalar or per-channel "
            "weight scales (not K-grouped block scales)"
        )
        num_experts = expert_offsets.numel()
        assert a_scale.numel() in (1, num_experts), (
            f"static INT8 activation scale must have 1 or E ({num_experts}) elements, "
            f"got shape {tuple(a_scale.shape)}"
        )
        s_static = a_scale.contiguous().view(-1)
        if s_static.numel() > 1:
            # Expand per-expert static scales into 2D (rows, 1) so total_m == E is unambiguous.
            s_act = _get_moe_ws(f"{ws_tag}_s", (rows, 1), torch.float32, act.device)
            torch.ops.sgl_kernel.moe_quantize_int8_rows(
                act, q_act, s_act.view(-1), s_static, expert_offsets
            )
            return q_act, s_act
        torch.ops.sgl_kernel.moe_quantize_int8_rows(act, q_act, None, s_static, None)
        return q_act, s_static

    if num_k_groups > 1:
        group_size = cols // num_k_groups
        s_act = _get_moe_ws(
            f"{ws_tag}_s", (rows, num_k_groups), torch.float32, act.device
        )
        torch.ops.sgl_kernel.moe_quantize_int8_rows(
            act.view(rows * num_k_groups, group_size),
            q_act.view(rows * num_k_groups, group_size),
            s_act.view(-1),
            None,
            None,
        )
        return q_act, s_act

    s_act = _get_moe_ws(f"{ws_tag}_s", (rows, 1), torch.float32, act.device)
    torch.ops.sgl_kernel.moe_quantize_int8_rows(act, q_act, s_act.view(-1), None, None)
    return q_act, s_act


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
    w2_block_shape: Optional[list[int]] = None,
    a_mxfp4: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    use_int8_w8a8: bool = False,
) -> torch.Tensor:
    """
    This function computes a Mixture of Experts (MoE) layer using two sets of
    weights, w1 and w2, and top-k gating mechanism.

    Parameters:
    - hidden_states [num_tokens, hidden_dim] (torch.Tensor): The input tensor to the MoE layer.
    - w1 [num_experts, hidden_dim, output_channel] (torch.Tensor): The first set of expert weights.
    - w2 [num_experts, output_channel, hidden_dim] (torch.Tensor): The second set of expert weights.
    - topk_weights [num_tokens, topk] (torch.Tensor): The top-k output of the experts.
    - topk_ids [num_tokens, topk] (torch.Tensor): The top-k indices of the experts.
    - b1 (Optional[torch.Tensor]): Optional bias for w1.
    - b2 (Optional[torch.Tensor]): Optional bias for w2.
    - inplace (bool): If True, perform operations in-place to save memory. Defaults to False.
    - activation (str): Activation function ('silu', 'gelu', 'gelu_tanh', 'gelu_erf',
        or 'relu2'). Note: for backward compatibility, 'gelu' and 'gelu_tanh'
        both compute the tanh approximation; pass 'gelu_erf' for exact erf GELU.
        Defaults to 'silu'.
    - use_fp8_w8a8 (bool): If True, use FP8 E4M3 expert weights from a W8A8
        checkpoint. Xe2 currently has no native FP8-A MoE kernel, so this
        path falls back to BF16 activations and the W8A16 operator. Defaults
        to False.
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
        use_int4_w4a16 is not supported on Xe3. Defaults to False.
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
    - block_shape (Optional[List[int]]): Weight block size metadata `[block_n, block_k]`
        for `w1_scale` (and `w2_scale` when `w2_block_shape` is None). Supports any
        power-of-two `block_n >= 1` and `block_k >= 32` for FP8 2D/K-group block
        scales, or `[1, 32]` / `[32]` for MXFP8. Leave None for scalar (`[E]` /
        `[E, 1]` / `[E, 2]`), per-channel (`[E, N]` / `[E, N, 1]`), or inferred
        3D block/K-group layouts.
    - no_combine (bool): If True, skip the combine step. Defaults to False.
    - routed_scaling_factor (Optional[float]): Optional scaling factor for routed tokens, used by Llama4 only.
    - gemm1_alpha (Optional[float]): Optional gemm1_alpha for the activation
        function.
    - gemm1_limit (Optional[float]): Optional gemm1_limit for the swiglu activation
        function.
    - swiglu_limit (Optional[float]): Optional positive clamp threshold for
        clamped SwiGLU (`silu(min(gate, L)) * clamp(up, -L, L)`).
    - w2_block_shape (Optional[List[int]]): Optional weight block size metadata for
        `w2_scale` when GEMM1 and GEMM2 use different 2D block shapes (e.g., TP-split
        `[64, 128]` vs `[128, 64]`). Defaults to `block_shape` when None.
    - a_mxfp4 (Optional[Tuple[torch.Tensor, torch.Tensor]]): ``hidden_states``
        already quantized to MXFP4 by ``mxfp4_act_quant.quantize_mxfp4_rows``
        (packed E2M1 rows and their E8M0 scales). Only accepted when
        ``fused_experts_features().mxfp4_act_input`` is True. Defaults to None.
    - use_int8_w8a8 (bool): If True, run native Xe2 INT8 W8A8 MoE (`dpas.s8.s8`
        into INT32 accumulators) with symmetric `int8` expert weights (`[E, N, K]`)
        and dynamic per-token/per-group or static (`a1_scale`/`a2_scale`) INT8
        activation quantization. Defaults to False.

    Returns:
    - torch.Tensor: The output tensor after applying the MoE layer.
    """

    if a_mxfp4 is not None:
        raise NotImplementedError(
            "fused_experts(a_mxfp4=...) is not supported: "
            "fused_experts_features().mxfp4_act_input is False"
        )
    xe2_arch, xe3_arch = _query_tensor_xpu_arch(w1, allow_non_xpu_fallback=True)
    assert (
        xe2_arch or xe3_arch
    ), "Current MoE is only supported on BMG (Xe2) or CRI (Xe3)"

    # Automatically detect FP8 expert weights from flag or tensor dtype.
    use_fp8_weight = use_fp8_w8a8 or (w1.dtype == torch.float8_e4m3fn)
    assert not (
        use_fp8_weight and use_int8_w8a8
    ), "use_fp8_w8a8 and use_int8_w8a8 are mutually exclusive"
    assert not (
        (use_fp8_weight or use_int8_w8a8) and xe3_arch
    ), "Xe2 FP8 W8A16 and INT8 W8A8 MoE grouped GEMMs are not yet ported to CRI (Xe3)"
    if not use_int8_w8a8:
        assert a1_scale is None, (
            "prequantized FP8 activation input is not supported: "
            "a1_scale must be None"
        )
        assert a2_scale is None, (
            "prequantized FP8 activation input is not supported: "
            "a2_scale must be None"
        )
    norm_w1_block_shape = None
    norm_w2_block_shape = None
    if block_shape is not None or w2_block_shape is not None:
        assert (
            use_fp8_weight or use_int8_w8a8
        ), "block_shape/w2_block_shape are only supported for FP8 or INT8 W8A8 MoE paths"
        norm_w1_block_shape = _normalize_block_shape(block_shape, "block_shape")
        norm_w2_block_shape = (
            _normalize_block_shape(w2_block_shape, "w2_block_shape")
            if w2_block_shape is not None
            else norm_w1_block_shape
        )
    _SUPPORTED_ACTIVATIONS = ("silu", "gelu", "gelu_tanh", "gelu_erf", "relu2")
    assert (
        activation in _SUPPORTED_ACTIVATIONS
    ), f"Only {_SUPPORTED_ACTIVATIONS} are supported, got {activation!r}"
    if activation != "silu":
        assert (
            gemm1_alpha is None and gemm1_limit is None and swiglu_limit is None
        ), f"{activation} cannot be combined with gemm1_alpha, gemm1_limit, or swiglu_limit"
    elif gemm1_alpha is not None:
        assert gemm1_limit is not None and swiglu_limit is None, (
            "GPT-OSS SwiGLU requires gemm1_alpha and gemm1_limit, "
            "and cannot be combined with swiglu_limit"
        )
    elif swiglu_limit is not None:
        assert (
            swiglu_limit > 0
            and (xe2_arch or swiglu_limit == 10)
            and gemm1_limit is None
            and gemm1_alpha is None
        ), "clamped SwiGLU requires swiglu_limit > 0 on Xe2 or swiglu_limit=10 on Xe3, without gemm1_alpha/gemm1_limit"
    else:
        assert (
            gemm1_limit is None
        ), "gemm1_limit requires gemm1_alpha for GPT-OSS SwiGLU"

    if use_fp8_weight or use_int8_w8a8:
        assert (
            w1_g_idx_perm is None and w2_g_idx_perm is None
        ), "w1_g_idx_perm/w2_g_idx_perm are only supported by the INT4 W4A16 path"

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
        use_4bit_w4a16 and (use_fp8_weight or use_int8_w8a8)
    ), "4-bit W4A16 and 8-bit W8A8/W8A16 paths are mutually exclusive"
    assert not (
        use_int4_w4a16 and xe3_arch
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
        if not (use_fp8_weight or use_int8_w8a8):
            assert w1_scale is None, "w1_scale is only supported for quantized MoE"
            assert w2_scale is None, "w2_scale is only supported for quantized MoE"
        assert (
            w1_zp is None and w2_zp is None
        ), "w1_zp/w2_zp are only supported for use_int4_w4a16"
    # GPTQ desc_act/g_idx support: the caller sorts each expert's weight
    # K-dim by g_idx at weight-load time, and passes the corresponding
    # per-expert channel permutation here so the activation can be reordered
    # to match before the quantized GEMM.
    if w1_g_idx_perm is not None or w2_g_idx_perm is not None:
        assert (
            use_int4_w4a16
        ), "w1_g_idx_perm/w2_g_idx_perm only apply to use_int4_w4a16"
    if use_fp8_weight:
        assert (
            w1.dtype == torch.float8_e4m3fn
        ), "FP8 weight-only MoE requires w1 to be float8_e4m3fn"
        assert (
            w2.dtype == torch.float8_e4m3fn
        ), "FP8 weight-only MoE requires w2 to be float8_e4m3fn"
        assert (
            w1_scale is not None and w2_scale is not None
        ), "w1_scale/w2_scale must be provided for FP8 weight-only MoE"
        w1_kind = _validate_fp8_weight_scale(
            w1_scale,
            w1,
            "w1_scale",
            allow_scalar=True,
            block_shape=norm_w1_block_shape,
            raw_block_shape=block_shape,
        )
        w2_kind = _validate_fp8_weight_scale(
            w2_scale,
            w2,
            "w2_scale",
            allow_scalar=True,
            block_shape=norm_w2_block_shape,
            raw_block_shape=(
                w2_block_shape if w2_block_shape is not None else block_shape
            ),
        )
        assert w1_kind == w2_kind, (
            "w1_scale and w2_scale must use the same scalar, channel, MXFP8, or block layout, "
            f"got {w1_kind} vs {w2_kind}"
        )
        assert (
            w1.shape[1] >= 64
            and w1.shape[2] > 0
            and w2.shape[1] >= 64
            and w2.shape[2] > 0
            and w1.shape[1] % 16 == 0
            and w1.shape[2] % 32 == 0
            and w2.shape[1] % 16 == 0
            and w2.shape[2] % 32 == 0
        ), (
            "FP8 W8A16 MoE requires N >= 64 divisible by 16 and K divisible by 32, "
            f"got w1={tuple(w1.shape)}, w2={tuple(w2.shape)}"
        )
        assert hidden_states.dtype == torch.bfloat16, "hidden_states must be bfloat16"
        if not _is_valid_w8a16_scale_layout(w1_scale):
            w1_scale = w1_scale.contiguous()
        if not _is_valid_w8a16_scale_layout(w2_scale):
            w2_scale = w2_scale.contiguous()
    elif use_int8_w8a8:
        assert (
            w1.dtype == torch.int8 and w2.dtype == torch.int8
        ), "INT8 W8A8 MoE requires w1 and w2 to have dtype torch.int8"
        assert (
            w1_scale is not None and w2_scale is not None
        ), "w1_scale/w2_scale must be provided for INT8 W8A8 MoE"
        w1_kind = _validate_fp8_weight_scale(
            w1_scale,
            w1,
            "w1_scale",
            allow_scalar=True,
            block_shape=norm_w1_block_shape,
            raw_block_shape=block_shape,
        )
        w2_kind = _validate_fp8_weight_scale(
            w2_scale,
            w2,
            "w2_scale",
            allow_scalar=True,
            block_shape=norm_w2_block_shape,
            raw_block_shape=(
                w2_block_shape if w2_block_shape is not None else block_shape
            ),
        )
        assert (
            w1_kind != "mxfp8" and w2_kind != "mxfp8"
        ), "INT8 W8A8 MoE requires float32 or bfloat16 scales (not MXFP8 UE8M0)"
        assert w1_kind == w2_kind, (
            "w1_scale and w2_scale must use the same scalar, channel, or block layout, "
            f"got {w1_kind} vs {w2_kind}"
        )
        assert (
            w1.shape[1] >= 64
            and w1.shape[2] > 0
            and w2.shape[1] >= 64
            and w2.shape[2] > 0
            and w1.shape[1] % 16 == 0
            and w1.shape[2] % 32 == 0
            and w2.shape[1] % 16 == 0
            and w2.shape[2] % 32 == 0
        ), (
            "INT8 W8A8 MoE requires N >= 64 divisible by 16 and K divisible by 32, "
            f"got w1={tuple(w1.shape)}, w2={tuple(w2.shape)}"
        )
        assert hidden_states.dtype == torch.bfloat16, "hidden_states must be bfloat16"
        if not w1_scale.is_contiguous():
            w1_scale = w1_scale.contiguous()
        if not w2_scale.is_contiguous():
            w2_scale = w2_scale.contiguous()
    elif not use_4bit_w4a16:
        assert (
            hidden_states.dtype == torch.bfloat16
            and w1.dtype == torch.bfloat16
            and w2.dtype == torch.bfloat16
        ), (
            "Unquantized MoE requires bfloat16 hidden_states, w1, and w2, got "
            f"hidden_states={hidden_states.dtype}, w1={w1.dtype}, w2={w2.dtype}"
        )
        assert (
            w1.shape[1] > 0 and w1.shape[2] > 0 and w2.shape[1] > 0 and w2.shape[2] > 0
        ), f"MoE weights must have positive N and K, got w1={tuple(w1.shape)}, w2={tuple(w2.shape)}"
        if xe2_arch:
            assert (
                w1.shape[1] % 8 == 0
                and w1.shape[2] % 8 == 0
                and w2.shape[1] % 8 == 0
                and w2.shape[2] % 8 == 0
            ), (
                "Xe2 BF16 MoE requires N and K divisible by 8 (16-byte alignment), "
                f"got w1={tuple(w1.shape)}, w2={tuple(w2.shape)}"
            )
    if b1 is not None:
        assert (
            b1.dtype == torch.bfloat16 or b1.dtype == torch.float32
        ), "b1 must be bfloat16 or float32"
        assert b1.shape == w1.shape[:2], "b1 shape must match w1 shape[:2]"
        if (xe2_arch or xe3_arch) and b1.dtype == torch.bfloat16:
            # cast b1 to float32, since bias is accumulated in float32 in the kernel
            b1 = b1.float()
    if b2 is not None:
        assert (
            b2.dtype == torch.bfloat16 or b2.dtype == torch.float32
        ), "b2 must be bfloat16 or float32"
        assert b2.shape == w2.shape[:2], "b2 shape must match w2 shape[:2]"
        if (xe2_arch or xe3_arch) and b2.dtype == torch.bfloat16:
            # cast b2 to float32, since bias is accumulated in float32 in the kernel
            b2 = b2.float()
    # Shape check
    # For packed 4-bit weights the last dim of w1/w2 is halved (2 values per
    # byte), so compute the actual (unpacked) inner dimensions for validation.
    assert (
        w1.ndim == 3 and w2.ndim == 3 and w1.shape[0] == w2.shape[0] and w1.shape[0] > 0
    ), f"w1 and w2 must be 3D with matching positive E, got w1={tuple(w1.shape)}, w2={tuple(w2.shape)}"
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

    assert (
        hidden_states.is_xpu and w1.is_xpu and w2.is_xpu
    ), "fused_experts requires hidden_states, w1, and w2 to be XPU tensors"

    # Materialize Layout-B on Xe2 only after all validation passes (Xe3 is left unchanged).
    is_bf16_gpt_oss = (
        not use_fp8_weight
        and not use_int8_w8a8
        and not use_4bit_w4a16
        and activation == "silu"
        and gemm1_alpha is not None
    )
    if not use_4bit_w4a16 and xe2_arch:
        w1 = _ensure_xe2_col_major_weight(w1, deinterleave_gpt_oss=is_bf16_gpt_oss)
        w2 = _ensure_xe2_col_major_weight(w2)

    num_tokens, hidden_dims = hidden_states.shape

    E, _, K = w1.shape
    E, OutK, N = w2.shape
    w1_group_size = 0
    w2_group_size = 0
    use_mxfp4_xe3 = use_mxfp4_w4a16 and xe3_arch
    w1_scale_xe35 = None
    w2_scale_xe35 = None
    if use_4bit_w4a16:
        # w1/w2 last dims are packed (H//2, I//2); recover actual dims
        K = K * 2
        N = N * 2
        # scales are [E, N, K/group_size] N-outer; recover group_size per GEMM
        # (GEMM1 contracts over K=H, GEMM2 over N=I).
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

    expert_offsets = _get_moe_ws(
        "expert_offsets", (E,), torch.int32, hidden_states.device
    )
    use_small_prepare = _should_use_small_moe_prepare(M, TopK, hidden_dims, E) and (
        use_fp8_weight or use_int8_w8a8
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

    if use_fp8_weight or use_int8_w8a8:
        activation_type, _, _ = _resolve_moe_activation_type(
            activation=activation,
            gemm1_alpha=gemm1_alpha,
            gemm1_limit=gemm1_limit,
            swiglu_limit=swiglu_limit,
        )

        gemm1_output_width = N if activation_type == 3 else 2 * N
        intermediate_cache1 = _get_moe_ws(
            "intermediate_cache1",
            (M * TopK, gemm1_output_width),
            hidden_states.dtype,
            hidden_states.device,
        )
        if use_int8_w8a8:
            q_act1, s_act1 = _quantize_moe_int8_activations(
                input_A_shuffle, a1_scale, w1_scale, expert_offsets, "int8_act1"
            )
            torch.ops.sgl_kernel.moe_grouped_mm_nt_xe20_int8_w8a8(
                intermediate_cache1,
                q_act1,
                s_act1,
                w1,
                w1_scale,
                b1,
                expert_offsets,
                E,
            )
        else:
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
            intermediate_cache2 = _apply_unfused_moe_activation(
                intermediate_cache1,
                activation_type,
                gemm1_alpha,
                gemm1_limit,
                swiglu_limit,
                intermediate_cache1,
            )
        else:
            intermediate_cache2 = _get_moe_ws(
                "intermediate_cache2",
                (M * TopK, N),
                hidden_states.dtype,
                hidden_states.device,
            )
            intermediate_cache2 = _apply_unfused_moe_activation(
                intermediate_cache1,
                activation_type,
                gemm1_alpha,
                gemm1_limit,
                swiglu_limit,
                intermediate_cache2,
            )

        if use_int8_w8a8:
            q_act2, s_act2 = _quantize_moe_int8_activations(
                intermediate_cache2, a2_scale, w2_scale, expert_offsets, "int8_act2"
            )
            torch.ops.sgl_kernel.moe_grouped_mm_nt_xe20_int8_w8a8(
                intermediate_cache3,
                q_act2,
                s_act2,
                w2,
                w2_scale,
                b2,
                expert_offsets,
                E,
            )
        else:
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

    activation_type, activation, gemm1_limit = _resolve_moe_activation_type(
        activation=activation,
        gemm1_alpha=gemm1_alpha,
        gemm1_limit=gemm1_limit,
        swiglu_limit=swiglu_limit,
    )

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
    # When GPT-OSS weights have been block-split into [gate, up] halves, always
    # use the fused kernel so interleaved bias and block-split weights stay aligned.
    use_unfused_act = (
        use_4bit_w4a16
        or activation_type in (4, 5)
        or (not (is_bf16_gpt_oss and xe2_arch) and avg_m <= 128 and big_weight)
    )
    # Plain bf16 grouped GEMM: dispatch to the Xe3 (CRI) op when running on
    # Xe3, otherwise the Xe2 (BMG) op. use_fp8_weight and
    # use_int4_w4a16 are asserted unsupported on Xe3 above; use_mxfp4_w4a16
    # on Xe3 is handled separately below via use_mxfp4_xe3, so this only
    # guards the plain bf16 path.
    moe_grouped_mm_nt = (
        torch.ops.sgl_kernel.moe_grouped_mm_nt_xe35
        if xe3_arch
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
            unfused_gemm_act_type = 0 if activation_type in (4, 5) else activation_type
            moe_grouped_mm_nt(
                intermediate_cache1,
                input_A_shuffle,
                w1,
                b1,
                expert_offsets,
                E,
                unfused_gemm_act_type,
                fuse_act=False,
                gemm1_alpha=float(gemm1_alpha) if gemm1_alpha is not None else 1.702,
                gemm1_limit=float(gemm1_limit) if gemm1_limit is not None else 7.0,
            )
        if activation_type == 2:
            intermediate_cache2 = _apply_unfused_moe_activation(
                intermediate_cache1,
                activation_type,
                gemm1_alpha,
                gemm1_limit,
                swiglu_limit,
                intermediate_cache1,
            )
        else:
            intermediate_cache2 = _get_moe_ws(
                "intermediate_cache2",
                (M * TopK, N),
                hidden_states.dtype,
                hidden_states.device,
            )
            intermediate_cache2 = _apply_unfused_moe_activation(
                intermediate_cache1,
                activation_type,
                gemm1_alpha,
                gemm1_limit,
                swiglu_limit,
                intermediate_cache2,
            )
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
                0 if activation_type in (4, 5) else activation_type,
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
) -> torch.Tensor:
    """Fused MoE on Intel XPU.

    Mirrors sglang's CUDA cutlass_fused_experts_fp8 signature; CUDA-only args
    (*_strides, *_ptrs, enable_es) are unused on XPU.

    Weights expected in (E, N, K) row-major: w1=(E, n*2, k), w2=(E, k, n).
    MXFP8 scales are (E, n*2, k/32) and (E, k, n/32) un-transposed row-major;
    the kernel transposes B-scales on device. Sglang's dispatcher applies
    .transpose(1, 2) before calling; auto-detected and undone below.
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
            w1_scale.dtype == torch.uint8 and w2_scale.dtype == torch.uint8
        ), "use_mxfp8=True requires uint8 UE8M0 weight scales"
    else:
        assert (
            w1_scale.dtype == torch.float32 and w2_scale.dtype == torch.float32
        ), "use_mxfp8=False requires fp32 weight scales"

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

    # A no-op for sglang, whose weights are contiguous as (E, 2n, k): undoing its
    # view lands back on the original layout and nothing is copied.
    if sglang_transposed:
        w1_q = w1_q.transpose(1, 2).contiguous()
        w2_q = w2_q.transpose(1, 2).contiguous()
        w1_scale = w1_scale.transpose(1, 2).contiguous()
        w2_scale = w2_scale.transpose(1, 2).contiguous()

    assert w1_q.shape[2] == hidden_size
    assert w2_q.shape[1] == hidden_size
    assert w1_q.shape[1] == 2 * w2_q.shape[2]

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

    if use_mxfp8:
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

    # Flat-2D kernel wants cumulative start offsets; exclusive-scan eo.
    expert_starts = torch.zeros(num_experts, dtype=torch.int32, device=device)
    if num_experts > 1:
        expert_starts[1:] = torch.cumsum(eo[:-1], dim=0).to(torch.int32)

    # Pass all experts (including zero-M) directly. The Xe group tile
    # scheduler skips zero-M groups at runtime via ceil_div(0, BLK_M) = 0
    # (xe_tile_scheduler_group.hpp), so the mainloop never runs for them.
    # The driver bypasses sycl-tla's spurious M==0 reject in
    # can_implement — see blockwise_moe_runner.hpp for details.

    # Scatter then quantize. scatter_tokens_to_experts uses c_map (the
    # src->dst permutation) to gather per-expert rows.
    rep_a = torch.empty((m * topk, k), dtype=a.dtype, device=device)
    scatter_tokens_to_experts(a, c_map, rep_a)
    if use_mxfp8:
        rep_a_q, rep_a1_scales = _per_token_group_quant_mxfp8(
            rep_a, group_size=_MXFP8_BLOCK_SIZE
        )
    else:
        rep_a_q, rep_a1_scales = _per_token_group_quant_fp8(rep_a, group_size=128)

    # empty is safe: ElementC=void, so C is never read, and every row is fully written.
    # Storing bf16 loses nothing here — the result is quantized to fp8 next anyway.
    c1 = torch.empty((m * topk, n * 2), dtype=gemm_dtype, device=device)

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

    intermediate = torch.empty((m * topk, n), dtype=out_dtype, device=device)
    silu_and_mul(c1.to(out_dtype), intermediate)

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

    if output is None:
        output = torch.empty((m, k), dtype=out_dtype, device=device)
    apply_shuffle_mul_sum(c2.to(out_dtype), output, c_map, topk_weights.to(out_dtype))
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
) -> torch.Tensor:
    """Fused MoE on XPU using mxfp4_blockwise_scaled_grouped_mm. Slim signature
    mirrors sglang's NVFP4 cutlass_moe_fp4 (no CUDA-only placeholders).
    Weights in (E, N, K/2) uint8 packed E2M1 with UE8M0 block-32 scales:
      w1_q (E, n*2, k/2), w2_q (E, k, n/2),
      w1_scale (E, n*2, k/32), w2_scale (E, k, n/32) (un-transposed).
    """
    assert topk_weights.shape == topk_ids.shape, "topk shape mismatch"
    assert w1_q.dtype == torch.uint8, "w1_q must be uint8 (packed MXFP4)"
    assert w2_q.dtype == torch.uint8, "w2_q must be uint8 (packed MXFP4)"
    assert w1_scale.dtype == torch.uint8, "w1_scale must be uint8 (UE8M0)"
    assert w2_scale.dtype == torch.uint8, "w2_scale must be uint8 (UE8M0)"
    assert w1_q.dim() == 3 and w2_q.dim() == 3, "Weights must be 3D (E, N, K/2)"
    assert w1_q.shape[0] == w2_q.shape[0], "Expert count mismatch w1/w2"
    assert a.dtype in (torch.half, torch.bfloat16), "Invalid input dtype"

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
    assert w1_q.size(1) == 2 * n

    a_map = torch.empty((topk_ids.numel(),), dtype=torch.int32, device=device)
    c_map = torch.empty((topk_ids.numel(),), dtype=torch.int32, device=device)

    # prepare_moe_input writes per-expert M counts (not cumulative starts).
    expert_offsets = torch.zeros(num_experts, dtype=torch.int32, device=device)
    problem_sizes1 = torch.zeros((num_experts, 3), dtype=torch.int32, device=device)
    problem_sizes2 = torch.zeros((num_experts, 3), dtype=torch.int32, device=device)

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

    # Flat-2D kernel needs cumulative start offsets.
    expert_starts = torch.zeros(num_experts, dtype=torch.int32, device=device)
    if num_experts > 1:
        expert_starts[1:] = torch.cumsum(expert_offsets[:-1], dim=0).to(torch.int32)

    # XPU scatter doesn't support uint8/fp4; scatter bf16 then quantize.
    rep_a = torch.empty((m * topk, k), dtype=a.dtype, device=device)
    scatter_tokens_to_experts(a, c_map, rep_a)
    rep_a_q, rep_a1_scales = sgl_per_token_group_quant_fp4(
        rep_a, group_size=_MXFP4_BLOCK_SIZE
    )

    # empty is safe: ElementC=void, so C is never read, and every row is fully written.
    c1 = torch.empty((m * topk, n * 2), dtype=gemm_dtype, device=device)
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

    intermediate = torch.empty((m * topk, n), dtype=out_dtype, device=device)
    silu_and_mul(c1.to(out_dtype), intermediate)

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

    if output is None:
        output = torch.empty((m, k), dtype=out_dtype, device=device)
    apply_shuffle_mul_sum(c2.to(out_dtype), output, c_map, topk_weights.to(out_dtype))
    return output
