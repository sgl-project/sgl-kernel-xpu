from typing import List, Optional, Tuple

import torch
from sgl_kernel.utils import _get_cache_buf, get_xpu_stream, is_xe2_arch


def bf16_dense_gemm_xe20(input: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Compute BF16 ``input @ weight.T`` on Xe2 with FP32 accumulation.

    Both tensors must be contiguous matrices on one XPU, with K divisible
    by 32 and N divisible by 64. The kernel uses static dense tiles without
    expert metadata or an atomic scheduler. Tile selection is fixed; callers
    should retain their ordinary GEMM path for shapes that are faster there.
    """
    return torch.ops.sgl_kernel.bf16_dense_gemm_xe20.default(input, weight)


if hasattr(torch.ops.sgl_kernel, "bf16_dense_gemm_xe20"):

    @torch.library.register_fake("sgl_kernel::bf16_dense_gemm_xe20")
    def _bf16_dense_gemm_xe20_fake(input, weight):
        torch._check(input.ndim == 2 and weight.ndim == 2)
        torch._check(input.shape[1] == weight.shape[1])
        return input.new_empty((input.shape[0], weight.shape[0]))


def bf16_dense_gelu_tanh_mul_lut_xe20_prefill_supported(m: int, n: int, k: int) -> bool:
    """Whether this native binary has an optimized fused prefill specialization.

    This checks specialization availability only. Callers own device, dtype,
    backend and tensor eligibility, and should query outside compiled/captured
    forwards. Older binaries expose the tensor API without this specialization;
    an absent predicate returns False so they can retain their ordinary GEMM.
    """
    if not hasattr(
        torch.ops.sgl_kernel, "bf16_dense_gelu_tanh_mul_lut_xe20_prefill_supported"
    ):
        return False
    return torch.ops.sgl_kernel.bf16_dense_gelu_tanh_mul_lut_xe20_prefill_supported.default(
        m, n, k
    )


def bf16_dense_gelu_tanh_mul_lut_xe20(
    input: torch.Tensor, weight: torch.Tensor, table: torch.Tensor
) -> torch.Tensor:
    """Fuse BF16 dense gate/up projection, native BF16 GELU(tanh), and multiply.

    ``weight`` concatenates gate and up rows. Both FP32 GEMM accumulators
    round to BF16 before activation. ``table`` has 65536 BF16 entries indexed
    by the gate's BF16 bit pattern and must contain the exact activation
    contract selected by the caller. For the native BF16 GELU contract, create
    it outside graph capture with ``gelu_tanh_and_mul`` on every BF16 bit
    pattern concatenated with ones. Keep the table alive for graph replay.

    Matrices must be contiguous BF16 on one Xe2 XPU, with positive K divisible
    by 32 and weight rows divisible by 64. Output has half the weight rows.
    The 2D descriptor requires M, K*2 and the weight row count to fit in
    24 bits. Misaligned contiguous input or weight bases are copied to aligned
    storage on the current stream. Input, weight and output element offsets
    must fit signed int32.
    Static tiles favor selected shapes; callers should retain a fallback.
    Query ``bf16_dense_gelu_tanh_mul_lut_xe20_prefill_supported`` before
    selecting the optimized prefill path, since older binaries expose this
    tensor API with the previous, slower large-M implementation.
    """
    return torch.ops.sgl_kernel.bf16_dense_gelu_tanh_mul_lut_xe20.default(
        input, weight, table
    )


if hasattr(torch.ops.sgl_kernel, "bf16_dense_gelu_tanh_mul_lut_xe20"):

    @torch.library.register_fake("sgl_kernel::bf16_dense_gelu_tanh_mul_lut_xe20")
    def _bf16_dense_gelu_tanh_mul_lut_xe20_fake(input, weight, table):
        torch._check(input.ndim == 2 and weight.ndim == 2)
        torch._check(input.shape[1] == weight.shape[1])
        torch._check(weight.shape[0] % 64 == 0)
        torch._check(input.shape[1] > 0)
        torch._check(input.shape[1] % 32 == 0)
        torch._check(input.shape[0] <= 0xFFFFFF)
        torch._check(input.shape[1] <= 0xFFFFFF // 2)
        torch._check(weight.shape[0] <= 0xFFFFFF)
        torch._check(input.numel() <= 0x7FFFFFFF)
        torch._check(weight.numel() <= 0x7FFFFFFF)
        torch._check(input.shape[0] * (weight.shape[0] // 2) <= 0x7FFFFFFF)
        torch._check(table.ndim == 1 and table.shape[0] == 65536)
        return input.new_empty((input.shape[0], weight.shape[0] // 2))


def awq_dequantize(
    qweight: torch.Tensor, scales: torch.Tensor, qzeros: torch.Tensor
) -> torch.ByteTensor:
    return torch.ops.sgl_kernel.awq_dequantize.default(qweight, scales, qzeros)


def int8_scaled_mm(mat_a, mat_b, scales_a, scales_b, out_dtype, bias=None):
    return torch.ops.sgl_kernel.int8_scaled_mm.default(
        mat_a,
        mat_b,
        scales_a,
        scales_b,
        out_dtype,
        bias,
    )


def fp8_blockwise_scaled_mm(mat_a, mat_b, scales_a, scales_b, out_dtype):
    return torch.ops.sgl_kernel.fp8_blockwise_scaled_mm.default(
        mat_a,
        mat_b,
        scales_a,
        scales_b,
        out_dtype,
    )


def fp8_scaled_mm(mat_a, mat_b, scales_a, scales_b, out_dtype, bias=None):
    return torch.ops.sgl_kernel.fp8_scaled_mm.default(
        mat_a,
        mat_b,
        scales_a,
        scales_b,
        out_dtype,
        bias,
    )


_FP8_BLOCK = 128


def fp8_linear_supported(
    n: Optional[int] = None, k: Optional[int] = None, block_scale: bool = False
) -> bool:
    """Whether ``fp8_linear`` runs on the current device and, given a weight
    shape, takes that layer.

    ``fp8_linear`` runs on BMG (Xe2) only; other devices keep their existing FP8
    path.

    Args:
        n, k: optional [N, K] weight shape (per rank, after tensor-parallel
            sharding). Without them, only the device is checked.
        block_scale: True for 128x128 block scales, False for per-tensor or
            per-channel scales.
    """
    if not is_xe2_arch():
        return False
    if n is None or k is None:
        return True
    # fp8_w8a16_mm_xe20 steps K by 64; block scales also need whole K blocks.
    return n % 64 == 0 and k % (_FP8_BLOCK if block_scale else 64) == 0


def _aligned64(t: torch.Tensor) -> bool:
    return t.data_ptr() % 64 == 0


def fp8_linear(
    input: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Weight-only FP8 (W8A16) dense linear on BMG (Xe2):
    ``out = input @ dequant(weight).T + bias``.

    Runs the Xe2 dense W8A16 GEMM: weights are dequantized in registers, so
    activations stay in bfloat16. Check the device and shape with
    ``fp8_linear_supported`` first.

    Args:
        input: [M, K] bfloat16 activations.
        weight: [N, K] float8_e4m3fn weights, contiguous and 64-byte aligned.
        weight_scale: float32 weight scales: one per-tensor value (any shape with
            a single element), 1D [N] per-channel scales, or 2D
            [ceil(N / 128), K / 128] 128x128 block scales.
        bias: optional [N].
        out: optional [M, N] bfloat16 output buffer.
    """
    assert is_xe2_arch(), "fp8_linear runs the BMG (Xe2) dense W8A16 GEMM"
    assert input.dtype == torch.bfloat16, "fp8_linear takes bfloat16 activations"
    m = input.shape[0]
    n = weight.shape[0]
    if out is None:
        out = torch.empty((m, n), dtype=torch.bfloat16, device=input.device)
    if m == 0:
        return out
    # The kernel reads and writes with block-2D accesses, which need 64-byte
    # aligned base addresses; views at an offset take a copy.
    input = input.contiguous()
    if not _aligned64(input):
        input = input.clone()
    if weight_scale.numel() == 1:
        weight_scale = weight_scale.reshape(1)
    if bias is not None:
        bias = bias.to(torch.float32).contiguous()
    dst = (
        out
        if out.is_contiguous() and _aligned64(out)
        else torch.empty_like(out, memory_format=torch.contiguous_format)
    )
    torch.ops.sgl_kernel.fp8_w8a16_mm_xe20(dst, input, weight, weight_scale, bias)
    if dst is not out:
        out.copy_(dst)
    return out


_MXFP8_GROUP = 32


def mxfp8_linear_supported(n: Optional[int] = None, k: Optional[int] = None) -> bool:
    """Whether ``mxfp8_linear`` has a native kernel here and, given a weight
    shape, should take that layer.

    Callers check this before prepacking a weight for ``mxfp8_linear``. This
    build has only the torch reference of ``mxfp8_linear``, so it returns
    False and callers keep their existing MXFP8 GEMM.

    Args:
        n, k: optional [N, K] weight shape (per rank). Without them, only the
            backend is checked.
    """
    # TODO: will be optimized with kernel libs.
    del n, k
    return False


def prepack_mxfp8_linear_weight(weight: torch.Tensor) -> torch.Tensor:
    """Pack an [N, K] float8_e4m3fn weight for ``mxfp8_linear``, once at load
    time, as one expert: [1, N, K]."""
    if not (weight.dim() == 2 and weight.dtype == torch.float8_e4m3fn):
        raise ValueError(
            f"expected weight.dim() == 2 and weight.dtype == torch.float8_e4m3fn, got {( weight.shape, weight.dtype, )}"
        )
    # The torch reference reads the natural layout, so nothing is repacked.
    return weight.unsqueeze(0)


def _dequant_mxfp8(q: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """e4m3 ``[R, K]`` with E8M0 ``[R, K / 32]`` group scales as fp32."""
    exp = scale.view(torch.uint8).float() - 127.0
    return (
        q.float().unflatten(-1, (-1, _MXFP8_GROUP)) * torch.exp2(exp)[..., None]
    ).flatten(-2)


def mxfp8_linear(
    input,
    weight_packed: torch.Tensor,
    weight_scale: torch.Tensor,
) -> torch.Tensor:
    """MXFP8 (W8A8, 1x32 E8M0 groups) dense linear:
    ``out = dequant(input) @ dequant(weight).T`` in bfloat16.

    Args:
        input: [..., K] bfloat16 / float16 activations, quantized here, or an
            already quantized ``(e4m3 [M, K], e8m0 [M, K / 32])`` tuple with
            row-major scales.
        weight_packed: ``prepack_mxfp8_linear_weight`` of the [N, K] weight.
        weight_scale: contiguous [K / 32, N] float8_e8m0fnu weight scales.

    Returns:
        [..., N] bfloat16 ([M, N] for a tuple input).
    """
    # Torch reference implementation.
    # TODO: will be optimized with kernel libs.
    from sgl_kernel.mxfp8_act_quant import mxfp8_quantize

    n, k_w = weight_packed.shape[1], weight_packed.shape[2]
    # [N, K / 32] has as many entries as [K / 32, N], so check the orientation.
    if not (weight_scale.shape == (k_w // _MXFP8_GROUP, n)):
        raise ValueError(
            f"expected weight_scale.shape == (k_w // _MXFP8_GROUP, n), got {weight_scale.shape}"
        )
    if not (weight_scale.dtype == torch.float8_e8m0fnu):
        raise ValueError(
            f"expected weight_scale.dtype == torch.float8_e8m0fnu, got {weight_scale.dtype}"
        )
    if isinstance(input, tuple):
        q_input, x_scale = input
        m, k = q_input.shape
        if not (x_scale.shape == (m, k // _MXFP8_GROUP)):
            raise ValueError(
                f"expected x_scale.shape == (m, k // _MXFP8_GROUP), got {x_scale.shape}"
            )
        lead = q_input.shape[:-1]
    else:
        lead = input.shape[:-1]
        x = input.reshape(-1, input.shape[-1])
        if x.dtype not in (torch.bfloat16, torch.float16):
            raise TypeError(f"mxfp8_linear input must be bf16 or fp16, got {x.dtype}")
        q_input, x_scale = mxfp8_quantize(x.contiguous())
    a = _dequant_mxfp8(q_input, x_scale)
    w = _dequant_mxfp8(weight_packed[0], weight_scale.t())
    return (a @ w.t()).to(torch.bfloat16).view(*lead, n)


def _bmm_fp8_internal(
    workspace_buffer: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    D: torch.Tensor,
    A_scale: torch.Tensor,
    B_scale: torch.Tensor,
) -> None:
    cublas_handle = torch.cuda.current_blas_handle()
    torch.ops.sgl_kernel.bmm_fp8.default(
        A,
        B,
        D,
        A_scale,
        B_scale,
        workspace_buffer,
        cublas_handle,
        get_xpu_stream(),
    )


def bmm_fp8(
    A: torch.Tensor,
    B: torch.Tensor,
    A_scale: torch.Tensor,
    B_scale: torch.Tensor,
    dtype: torch.dtype,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    if out is None:
        out = torch.empty(
            (A.shape[0], A.shape[1], B.shape[2]),
            device=A.device,
            dtype=dtype,
        )
    workspace_buffer = _get_cache_buf("bmm_fp8_workspace", 32 * 1024 * 1024, A.device)
    _bmm_fp8_internal(workspace_buffer, A, B, out, A_scale, B_scale)
    return out


def sgl_per_token_group_quant_8bit(
    input: torch.Tensor,
    output_q: torch.Tensor,
    output_s: torch.Tensor,
    group_size: int,
    eps: float,
    fp8_min: float,
    fp8_max: float,
    scale_ue8m0: bool = False,
    fuse_silu_and_mul: bool = False,
    masked_m: Optional[torch.Tensor] = None,
    enable_v2: Optional[bool] = None,
) -> None:
    if enable_v2 is None:
        from sglang.srt.utils import get_bool_env_var

        enable_v2 = get_bool_env_var("SGLANG_PER_TOKEN_GROUP_QUANT_8BIT_V2")

    if enable_v2:
        return torch.ops.sgl_kernel.sgl_per_token_group_quant_8bit_v2.default(
            input,
            output_q,
            output_s,
            group_size,
            eps,
            fp8_min,
            fp8_max,
            scale_ue8m0,
            fuse_silu_and_mul,
            masked_m,
        )

    assert not fuse_silu_and_mul, "only v2 support fuse_silu_and_mul"
    assert masked_m is None, "only v2 support masked_m"
    torch.ops.sgl_kernel.sgl_per_token_group_quant_8bit.default(
        input, output_q, output_s, group_size, eps, fp8_min, fp8_max, scale_ue8m0
    )


# For legacy usage
sgl_per_token_group_quant_fp8 = sgl_per_token_group_quant_8bit
sgl_per_token_group_quant_int8 = sgl_per_token_group_quant_8bit


def sgl_per_tensor_quant_fp8(
    input: torch.Tensor,
    output_q: torch.Tensor,
    output_s: torch.Tensor,
    is_static: bool,
) -> None:
    torch.ops.sgl_kernel.sgl_per_tensor_quant_fp8.default(
        input, output_q, output_s, is_static
    )


def sgl_per_token_group_quant_fp4(
    x: torch.Tensor,
    group_size: int = 32,
    eps: float = 1e-10,
    x_secondary: Optional[torch.Tensor] = None,
    column_major_scales: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Quantize input tensor to MXFP4 (E2M1) format with per-token group scaling.

    MXFP4 follows the OpenCompute MX (Microscaling) format specification:
    - Data type: E2M1 (4-bit float with 2-bit exponent, 1-bit mantissa)
    - Block size: 32 elements per scale factor (default)
    - Scale format: UE8M0 (unsigned 8-bit exponent-only, no mantissa)

    Args:
        x: Input tensor with shape (..., K) where K is divisible by group_size.
           Must be contiguous and dtype float16, bfloat16, or float32.
           When x_secondary is provided, this is interpreted as the gate projection.
        group_size: Number of elements per quantization group. Must be 32 for MXFP4.
        eps: Small epsilon to avoid division by zero. Default is 1e-10.
        x_secondary: Optional secondary input tensor for SiLU+Mul fusion.
                     When provided, computes quantize(SiLU(x) * x_secondary).
                     Must have same shape, dtype, and device as x.
        column_major_scales: If True, store scales in column-major interleaved layout
                             for better cache locality in MoE workloads. Default is False.

    Returns:
        Tuple[torch.Tensor, torch.Tensor]:
            - output_q: Packed FP4 tensor with shape (..., K // 2) and dtype uint8.
                        Two E2M1 values are packed into each byte.
            - output_s: Scale tensor with shape (..., K // group_size) and dtype uint8.
                        Scales are stored in UE8M0 format (exponent + 127 bias).
                        If column_major_scales=True, scales are interleaved in memory.
    """
    assert (
        x.shape[-1] % group_size == 0
    ), f"the last dimension of `x` ({x.shape[-1]}) must be divisible by `group_size` ({group_size})"
    assert x.is_contiguous(), "`x` is not contiguous"
    assert group_size == 32, f"group_size must be 32 for MXFP4, got {group_size}"

    # Validate x_secondary if provided
    if x_secondary is not None:
        assert (
            x_secondary.shape == x.shape
        ), f"x_secondary shape {x_secondary.shape} must match x shape {x.shape}"
        assert (
            x_secondary.dtype == x.dtype
        ), f"x_secondary dtype {x_secondary.dtype} must match x dtype {x.dtype}"
        assert (
            x_secondary.device == x.device
        ), f"x_secondary device {x_secondary.device} must match x device {x.device}"
        assert x_secondary.is_contiguous(), "`x_secondary` is not contiguous"

    # Ensure input is 2D for the kernel
    original_shape = x.shape
    if x.dim() == 1:
        x = x.unsqueeze(0)
        if x_secondary is not None:
            x_secondary = x_secondary.unsqueeze(0)
    elif x.dim() > 2:
        x = x.view(-1, x.shape[-1])
        if x_secondary is not None:
            x_secondary = x_secondary.view(-1, x_secondary.shape[-1])

    m, k = x.shape
    num_groups_per_row = k // group_size

    # Output is packed FP4 (2 values per byte)
    output_q = torch.empty((m, k // 2), device=x.device, dtype=torch.uint8)

    # Scales: create with transposed strides if column-major requested
    if column_major_scales:
        # Create as (groups, tokens) then permute to (tokens, groups)
        # This gives stride(0) < stride(1), triggering column-major in kernel
        output_s = torch.empty(
            (num_groups_per_row, m), device=x.device, dtype=torch.uint8
        ).permute(1, 0)
    else:
        # Row-major layout: (m, num_groups_per_row)
        output_s = torch.empty(
            (m, num_groups_per_row), device=x.device, dtype=torch.uint8
        )

    if x.shape[0] > 0:
        torch.ops.sgl_kernel.sgl_per_token_group_quant_fp4.default(
            x, output_q, output_s, group_size, eps, x_secondary
        )

    # Reshape output to match input shape
    output_shape_q = original_shape[:-1] + (original_shape[-1] // 2,)
    output_shape_s = original_shape[:-1] + (original_shape[-1] // group_size,)

    return output_q.view(output_shape_q), output_s.view(output_shape_s)


def sgl_per_token_quant_fp8(
    input: torch.Tensor,
    output_q: torch.Tensor,
    output_s: torch.Tensor,
) -> None:
    torch.ops.sgl_kernel.sgl_per_token_quant_fp8.default(input, output_q, output_s)


def cutlass_scaled_fp4_mm(
    a: torch.Tensor,
    b: torch.Tensor,
    block_scale_a: torch.Tensor,
    block_scale_b: torch.Tensor,
    alpha: Optional[torch.Tensor] = None,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """MXFP4 scaled GEMM: alpha * (a @ b.T), block size 32 with UE8M0 scales.

    NVFP4 (block 16, E4M3 scales) has no Intel Xe equivalent, so this op carries
    the MX flavour of the format. `sgl_per_token_group_quant_fp4` produces both
    operands in exactly the layout expected here.

    Args:
        a: (m, k // 2) uint8, two E2M1 values per byte (low nibble first).
        b: (n, k // 2) uint8, same packing.
        block_scale_a: (m, k // 32) uint8 UE8M0, row-major.
        block_scale_b: (n, k // 32) uint8 UE8M0, row-major.
        alpha: optional 1-element fp32 device tensor; read on device, so it
            never forces a host sync.
        out_dtype: float32, bfloat16, or float16.
    """
    assert a.ndim == 2 and b.ndim == 2
    m, n = a.shape[0], b.shape[0]
    out = torch.empty((m, n), dtype=out_dtype, device=a.device)
    torch.ops.sgl_kernel.cutlass_scaled_fp4_mm.default(
        out, a, b, block_scale_a, block_scale_b, alpha
    )
    return out


def scaled_fp4_quant(
    input: torch.Tensor, input_global_scale: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Quantize input tensor to FP4 and return quantized tensor and scale.

    This function quantizes the last dimension of the given tensor `input`. For
    every 16 consecutive elements, a single dynamically computed scaling factor
    is shared. This scaling factor is quantized using the `input_global_scale`
    and is stored in a swizzled layout (see
    https://docs.nvidia.com/cuda/parallel-thread-execution/#tcgen05-mma-scale-factor-b-layout-4x).

    Args:
        input: The input tensor to be quantized to FP4
        input_global_scale: A scalar scaling factor for the entire tensor.

    Returns:
        Tuple[torch.Tensor, torch.Tensor]: The output tensor in FP4 but every
            two values are packed into a uint8 and float8_e4m3 scaling factors
            in a sizzled layout.
    """
    assert input.ndim >= 1, f"input.ndim needs to be >= 1, but got {input.ndim}."
    other_dims = 1 if input.ndim == 1 else -1
    input = input.reshape(other_dims, input.shape[-1])
    m, n = input.shape
    block_size = 16
    device = input.device

    assert n % block_size == 0, f"last dim has to be multiple of 16, but got {n}."
    assert input.dtype in (
        torch.float16,
        torch.bfloat16,
    ), f"input.dtype needs to be fp16 or bf16 but got {input.dtype}."

    # Two fp4 values will be packed into an uint8.
    output = torch.empty((m, n // 2), device=device, dtype=torch.uint8)

    # We use the rounded values to store the swizzled values. Then, the scaling
    # factors in float8_e4m3fn are packed into an int32 for every 4 values.
    rounded_m = ((m + 128 - 1) // 128) * 128
    scale_n = n // block_size
    rounded_n = ((scale_n + 4 - 1) // 4) * 4
    output_scale = torch.empty(
        (rounded_m, rounded_n // 4), device=device, dtype=torch.int32
    )

    torch.ops.sgl_kernel.scaled_fp4_quant.default(
        output, input, output_scale, input_global_scale
    )
    output_scale = output_scale.view(torch.float8_e4m3fn)
    return output, output_scale


def qserve_w4a8_per_chn_gemm(
    in_feats: torch.Tensor,
    kernel: torch.Tensor,
    wscales: torch.Tensor,
    ascales: torch.Tensor,
    w_szs: torch.Tensor,
    a_ssums: torch.Tensor,
    out_feats: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    if out_feats is None:
        # NOTE(HandH1998): qserve_w4a8_per_chn_gemm only supports out dtype=torch.float16 now
        out_feats = torch.empty(
            (in_feats.shape[0], kernel.shape[0]),
            device=in_feats.device,
            dtype=torch.float16,
        )
    torch.ops.sgl_kernel.qserve_w4a8_per_chn_gemm.default(
        in_feats, kernel, wscales, ascales, w_szs, a_ssums, out_feats
    )
    return out_feats


def qserve_w4a8_per_group_gemm(
    in_feats: torch.Tensor,
    kernel: torch.Tensor,
    zeros: torch.Tensor,
    scales_i8: torch.Tensor,
    wscales: torch.Tensor,
    ascales: torch.Tensor,
    out_feats: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    if out_feats is None:
        # NOTE(HandH1998): qserve_w4a8_per_group_gemm only supports out dtype=torch.float16 now
        out_feats = torch.empty(
            (in_feats.shape[0], kernel.shape[0]),
            device=in_feats.device,
            dtype=torch.float16,
        )
    torch.ops.sgl_kernel.qserve_w4a8_per_group_gemm.default(
        in_feats, kernel, zeros, scales_i8, wscales, ascales, out_feats
    )
    return out_feats


def shuffle_rows(input_tensor, dst2src_map, output_tensor_shape):
    output_tensor = torch.empty(
        output_tensor_shape,
        device=input_tensor.device,
        dtype=input_tensor.dtype,
    )
    torch.ops.sgl_kernel.scatter_tokens_to_experts.default(
        input_tensor, dst2src_map, output_tensor
    )
    return output_tensor


def scaled_fp4_experts_quant(
    input_tensor: torch.Tensor,
    input_global_scale: torch.Tensor,
    expert_offsets: torch.Tensor,
    blockscale_offsets: torch.Tensor,
    topk: int,
    expert_map: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Quantize input tensor to FP4 and return quantized tensor and scale, for
    packed MoE Inputs.
    Args:
        input: The input tensor to be quantized to FP4
        expert_map: The expert map tensor
        input_global_scale: A scalar scaling factor for the entire tensor.
        expert_offsets: The expert offsets tensor
        blockscale_offsets: The blockscale offsets tensor
    Outputs:
        output: The quantized tensor in FP4
        output_scales: The blockscale tensor in FP8-E4M3
    """

    assert (
        input_tensor.ndim == 2
    ), f"input.ndim needs to be == 2, but got {input_tensor.ndim}."
    if expert_map is not None:
        m, k = input_tensor.shape
        output_tensor_shape = (m * topk, k)
        input_tensor = shuffle_rows(input_tensor, expert_map, output_tensor_shape)

    output, output_scales = sgl_per_token_group_quant_fp4(input_tensor)

    return output, output_scales, input_tensor


def dsv3_router_gemm(
    hidden_states: torch.Tensor,
    router_weights: torch.Tensor,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    output = torch.empty(
        hidden_states.shape[0],
        router_weights.shape[0],
        device=hidden_states.device,
        dtype=out_dtype,
    )
    torch.ops.sgl_kernel.dsv3_router_gemm.default(
        output,
        hidden_states,
        router_weights,
    )
    return output


def dsv3_fused_a_gemm(
    mat_a: torch.Tensor,
    mat_b: torch.Tensor,
    output: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    if output is None:
        output = torch.empty(
            (mat_a.shape[0], mat_b.shape[1]),
            device=mat_a.device,
            dtype=mat_a.dtype,
        )
    torch.ops.sgl_kernel.dsv3_fused_a_gemm.default(output, mat_a, mat_b)
    return output
