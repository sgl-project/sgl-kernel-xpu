import itertools
import os
import sys
from functools import lru_cache
from typing import Callable, Optional

import pytest
import torch
import torch.nn.functional as F
import utils

# Shared MXFP4 helpers live in a dedicated module next to this file.
from mxfp4_utils import MXFP4_BLOCK_SIZE
from mxfp4_utils import dequantize_mxfp4_2d as _dequantize_mxfp4_2d
from mxfp4_utils import quantize_mxfp4_2d as _quantize_mxfp4_2d
from sgl_kernel import fused_experts, prepare_moe_weights

device = utils.get_device()
ref_device = utils.get_reference_device()


def apply_act_and_mul(
    x: torch.Tensor, act_func: Callable[[torch.Tensor], torch.Tensor]
) -> torch.Tensor:
    d = x.shape[-1] // 2
    return act_func(x[..., :d]) * x[..., d:]


def create_random_xpu_tensor(shape, dtype, mean=0, std=0.01):
    """Create a random xpu tensor

    Args:
        shape: Tensor shape
        dtype: Data type
        mean: Mean value
        std: Standard deviation

    Returns:
        torch.Tensor: Randomly initialized xpu tensor
    """
    return torch.empty(shape, dtype=dtype, device="xpu").normal_(mean, std)


def create_random_cpu_tensor(shape, dtype, mean=0, std=0.01):
    return torch.empty(shape, dtype=dtype, device="cpu").normal_(mean, std)


def create_random_ref_tensor(shape, dtype, mean=0, std=0.01):
    return torch.empty(shape, dtype=dtype, device=ref_device).normal_(mean, std)


# GPT-OSS SwiGLU parameters (matches kernel defaults)
SWIGLU_ALPHA = 1.702
SWIGLU_LIMIT = 7.0


def swiglu_gpt_oss_sigmoid_alpha(
    x: torch.Tensor,
    alpha: float = SWIGLU_ALPHA,
    limit: float = SWIGLU_LIMIT,
) -> torch.Tensor:
    """Matches the kernel's swiglu_gpt_oss_sigmoid_alpha formula:
        gate = clamp(gate, -inf, limit)
        up   = clamp(up,   -limit, limit)
        out  = gate * sigmoid(gate * alpha) * (up + 1)

    Args:
        x: Input tensor of shape (..., 2*N).
           x is in [g0, u0, g1, u1, ...] layout
           (model weight format).
    Note: currently, only GPT-OSS uses this variant.
    """
    gate = x[..., 0::2].float()  # even columns
    up = x[..., 1::2].float()  # odd columns
    gate = gate.clamp(max=limit)
    up = up.clamp(-limit, limit)
    return (gate * torch.sigmoid(gate * alpha) * (up + 1.0)).to(x.dtype)


def torch_naive_moe(
    a,
    w1,
    w2,
    topk_ids,
    topk_weight,
    topk,
    b1,
    b2,
    activations="silu",
    gemm1_alpha: float = None,
    gemm1_limit: float = None,
    routed_scaling_factor=None,
):
    B, D = a.shape
    a = a.view(B, -1, D).repeat(1, topk, 1).reshape(-1, D)
    out = torch.zeros(B * topk, w2.shape[1], dtype=a.dtype, device=a.device)
    topk_weight = topk_weight.view(-1)
    topk_ids = topk_ids.view(-1)
    b1 = (
        b1
        if b1 is not None
        else torch.zeros(w1.shape[:2], dtype=a.dtype, device=a.device)
    )
    b2 = (
        b2
        if b2 is not None
        else torch.zeros(w2.shape[:2], dtype=a.dtype, device=a.device)
    )
    assert activations in [
        "silu",
        "gelu",
        "relu2",
    ], "Only silu, gelu and relu2 activations are supported."

    is_swiglu_gpt_oss = (
        activations == "silu" and gemm1_alpha is not None and gemm1_limit is not None
    )
    if is_swiglu_gpt_oss:
        # w1 is in interleaved layout [g0, u0, g1, u1, ...] (model weight format).
        # The GEMM output is therefore also interleaved along the N dimension.
        act_fn = lambda x: swiglu_gpt_oss_sigmoid_alpha(x, gemm1_alpha, gemm1_limit)
        for i in range(w1.shape[0]):
            mask = topk_ids == i
            if mask.sum():
                # Matches kernel behavior: accumulator is float32, bias is float32,
                gemm1 = (a[mask] @ w1[i].transpose(0, 1)).float() + b1[i].float()
                tmp = act_fn(gemm1).to(a.dtype)
                # Same for GEMM2.
                gemm2 = (tmp @ w2[i].transpose(0, 1)).float() + b2[i].float()
                out[mask] = gemm2.to(a.dtype)
    elif activations == "relu2":
        act_fn = lambda x: F.relu(x) ** 2
        for i in range(w1.shape[0]):
            mask = topk_ids == i
            if mask.sum():
                gemm1 = (a[mask] @ w1[i].transpose(0, 1)).float() + b1[i].float()
                tmp = act_fn(gemm1).to(a.dtype)
                gemm2 = (tmp @ w2[i].transpose(0, 1)).float() + b2[i].float()
                out[mask] = gemm2.to(a.dtype)
    else:
        act_fn = (
            F.silu if activations == "silu" else lambda x: F.gelu(x, approximate="tanh")
        )
        for i in range(w1.shape[0]):
            mask = topk_ids == i
            if mask.sum():
                gemm1 = (a[mask] @ w1[i].transpose(0, 1)).float() + b1[i].float()
                tmp = apply_act_and_mul(gemm1.to(a.dtype), act_fn)
                gemm2 = (tmp @ w2[i].transpose(0, 1)).float() + b2[i].float()
                out[mask] = gemm2.to(a.dtype)

    result = (
        out.view(B, -1, w2.shape[1]) * topk_weight.view(B, -1, 1).to(out.dtype)
    ).sum(dim=1)

    if routed_scaling_factor is not None:
        result = result * routed_scaling_factor

    return result


# Expert weights are E*(2*I*H + H*I) elements, i.e. 6*E*H*I bytes at bf16.
# The sweep below crosses num_experts=128 with the 4096 shapes, which would
# need up to ~12 GiB (E=128,H=4096,I=4096); skip those cells.
_MOE_WEIGHT_BUDGET_BYTES = 8 * 1024**3


def _check_moe_gemm(
    num_tokens,
    topk,
    num_experts,
    hidden_size,
    intermediate_size,
    bias_dtype,
    act,
    routed_scaling_factor,
):
    act_type, gemm1_alpha, gemm1_limit = act

    if 6 * num_experts * hidden_size * intermediate_size > _MOE_WEIGHT_BUDGET_BYTES:
        pytest.skip("expert weights exceed the memory budget for this combination")

    # For relu2 activation, only test bias_dtype=False
    if act_type == "relu2" and bias_dtype != False:
        pytest.skip("relu2 only supports bias_dtype=False")

    # Only the Xe2 kernel (moe_grouped_mm_nt_xe20) supports expert counts that
    # are not a multiple of 8; the Xe3 kernel still requires it.
    if num_experts % 8 != 0 and not utils.is_xe2_device():
        pytest.skip("n_experts not a multiple of 8 is only supported on Xe2")

    torch.xpu.manual_seed_all(0)

    # NOTE: Nemotron3 Nano is using a non-gated MoE w/ activation type ReLU2
    gating_factor = 1 if act_type == "relu2" else 2

    rtol, atol = 1e-4, 1e-3
    a = create_random_ref_tensor((num_tokens, hidden_size), torch.bfloat16)
    w1 = create_random_ref_tensor(
        (num_experts, gating_factor * intermediate_size, hidden_size), torch.bfloat16
    )
    w2 = create_random_ref_tensor(
        (num_experts, hidden_size, intermediate_size), torch.bfloat16
    )
    b1, b2 = None, None
    if bias_dtype:
        dtype = torch.bfloat16 if bias_dtype == "bfloat16" else torch.float32
        b1 = create_random_ref_tensor(
            (num_experts, gating_factor * intermediate_size), dtype, std=0.005
        )
        b2 = create_random_ref_tensor((num_experts, hidden_size), dtype, std=0.005)
    score = torch.randn(
        [num_tokens, num_experts], dtype=torch.bfloat16, device=ref_device
    )

    score = torch.softmax(score, dim=-1, dtype=torch.float32)
    topk_weight, topk_ids = torch.topk(score, topk)

    torch_output = torch_naive_moe(
        a,
        w1,
        w2,
        topk_ids,
        topk_weight,
        topk,
        b1,
        b2,
        activations=act_type,
        gemm1_alpha=gemm1_alpha,
        gemm1_limit=gemm1_limit,
        routed_scaling_factor=routed_scaling_factor,
    )
    kernel_output = fused_experts(
        a.to(device),
        w1.to(device),
        w2.to(device),
        topk_weight.to(device),
        topk_ids.to(device),
        b1.to(device) if b1 is not None else None,
        b2.to(device) if b2 is not None else None,
        activation=act_type,
        gemm1_alpha=gemm1_alpha,
        gemm1_limit=gemm1_limit,
        routed_scaling_factor=routed_scaling_factor,
    )

    torch.testing.assert_close(
        torch_output.cpu(), kernel_output.cpu(), rtol=rtol, atol=atol
    )


# Each parameter gets its own decorator so pytest numbers the ids per-parameter
# (act0..act3) instead of indexing every case of a single combined product.
@pytest.mark.parametrize("routed_scaling_factor", [2.5])
@pytest.mark.parametrize(
    "act",
    [
        ("silu", None, None),
        ("gelu", None, None),
        ("silu", SWIGLU_ALPHA, SWIGLU_LIMIT),  # swiglu_gpt_oss
        ("relu2", None, None),
    ],  # (act_type, gemm1_alpha, gemm1_limit)
)
@pytest.mark.parametrize("bias_dtype", [False, "bfloat16", "float32"])
@pytest.mark.parametrize("intermediate_size", [128, 512, 768, 1024, 4096])
@pytest.mark.parametrize("hidden_size", [128, 1024, 2048, 4096])
@pytest.mark.parametrize("num_experts", [8, 64, 128])
@pytest.mark.parametrize("topk", [1, 2, 6, 8])
@pytest.mark.parametrize("num_tokens", [1, 4, 33, 64, 128, 222])
def test_moe_gemm(
    num_tokens,
    topk,
    num_experts,
    hidden_size,
    intermediate_size,
    bias_dtype,
    act,
    routed_scaling_factor,
):
    _check_moe_gemm(
        num_tokens,
        topk,
        num_experts,
        hidden_size,
        intermediate_size,
        bias_dtype,
        act,
        routed_scaling_factor,
    )


# Gemma4-26B-A4B TP=4 shapes: hidden=2816, intermediate=176 (shard=352=2×176).
# GEMM1: K=2816, N=352, fuse_act=True  → narrow_n_fused branch (N≤512, avg_m>128)
# GEMM2: K=176,  N=2816, fuse_act=False → narrow_k branch (K≤256, avg_m>128)
# num_tokens=[1,64,256] covers avg_m≤8/16/128 branches; 1024 hits the new branches.
# Kept separate because the sweep above is a cartesian product and cannot
# express this single (hidden_size, intermediate_size) pairing.
@pytest.mark.parametrize("num_tokens", [1, 64, 256, 1024])
def test_moe_gemm_gemma4_tp4_shapes(num_tokens):
    _check_moe_gemm(
        num_tokens=num_tokens,
        topk=8,
        num_experts=128,
        hidden_size=2816,
        intermediate_size=176,
        bias_dtype=False,
        act=("silu", None, None),
        routed_scaling_factor=2.5,
    )


# Only the Xe2 kernel supports expert counts that are not a multiple of 8.
# Kept as a small separate test so it does not slow down test_moe_gemm.
@pytest.mark.parametrize(
    "act",
    [
        ("silu", None, None),
        ("gelu", None, None),
        ("silu", SWIGLU_ALPHA, SWIGLU_LIMIT),  # swiglu_gpt_oss
        ("relu2", None, None),
    ],
)
@pytest.mark.parametrize("bias_dtype", [False, "float32"])
@pytest.mark.parametrize("num_experts", [60, 62])
@pytest.mark.parametrize("topk", [2, 6])
@pytest.mark.parametrize("num_tokens", [1, 33, 222])
def test_moe_gemm_n_experts_not_multiple_of_8(
    num_tokens, topk, num_experts, bias_dtype, act
):
    _check_moe_gemm(
        num_tokens=num_tokens,
        topk=topk,
        num_experts=num_experts,
        hidden_size=1024,
        intermediate_size=512,
        bias_dtype=bias_dtype,
        act=act,
        routed_scaling_factor=2.5,
    )


# ---------------------------------------------------------------------------
# MXFP4 expert-weight helpers (W4A16)
# ---------------------------------------------------------------------------


def _quantize_weights_mxfp4(
    w: torch.Tensor,
    block_size: int = MXFP4_BLOCK_SIZE,
):
    """Quantize a 3-D expert weight tensor [E, rows, cols] to MXFP4 on CPU.

    The last dimension is quantised in blocks of *block_size* elements.
    Both *cols* and *block_size* must be compatible with MXFP4 packing
    (cols divisible by block_size and by 2).

    Returns:
        packed  – [E, rows, cols // 2] uint8, two E2M1 nibbles per byte
                  (low nibble = first element, matching pack_fp4 convention).
        scales  – [E, rows, cols // block_size] uint8, UE8M0 format
                  (stored_byte = biased_exp + 127).
    """
    E, rows, cols = w.shape
    assert (
        cols % block_size == 0
    ), f"last dim {cols} must be divisible by block_size {block_size}"
    flat = w.reshape(E * rows, cols).float().cpu()
    packed_flat, scales_flat = _quantize_mxfp4_2d(flat, block_size)
    return (
        packed_flat.reshape(E, rows, cols // 2),
        scales_flat.reshape(E, rows, cols // block_size),
    )


def _dequantize_weights_mxfp4(
    packed: torch.Tensor,
    scales: torch.Tensor,
    block_size: int = MXFP4_BLOCK_SIZE,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Dequantize 3-D packed MXFP4 weights [E, rows, packed_cols] to BF16 on CPU.

    Returns a [E, rows, cols] tensor where cols = packed_cols * 2.
    """
    E, rows, packed_cols = packed.shape
    cols = packed_cols * 2
    flat_packed = packed.reshape(E * rows, packed_cols).cpu()
    flat_scales = scales.reshape(E * rows, cols // block_size).cpu()
    flat_dq = _dequantize_mxfp4_2d(
        flat_packed, flat_scales, dtype=dtype, block_size=block_size
    )
    return flat_dq.reshape(E, rows, cols)


@lru_cache(maxsize=None)
def _mxfp4_expert_weights(num_experts: int, rows: int, cols: int):
    """Random expert weights quantised to MXFP4, plus their dequantised BF16.

    Returns ``(packed, scales, dequantised)``.

    Cached on the shape: the CPU-side quantise/dequantise pair dominates the
    MXFP4 cases in this file, and the two MXFP4 tests below sweep only a
    handful of distinct (E, rows, cols) shapes across hundreds of cases. Uses
    a private generator so the cached values do not depend on the ambient RNG
    stream (i.e. on which case populated the entry).

    Callers must treat the returned tensors as read-only.
    """
    gen = torch.Generator(device="cpu").manual_seed(0)
    w_bf16 = torch.empty((num_experts, rows, cols), dtype=torch.bfloat16).normal_(
        0, 0.01, generator=gen
    )
    packed, scales = _quantize_weights_mxfp4(w_bf16)
    return packed, scales, _dequantize_weights_mxfp4(packed, scales)


def _pack_int4_codes(codes: torch.Tensor) -> torch.Tensor:
    nibble_codes = torch.bitwise_and(codes.to(torch.int16), 0xF)
    return (nibble_codes[..., 0::2] | (nibble_codes[..., 1::2] << 4)).to(torch.uint8)


def _make_int4_weight(
    num_experts: int,
    output_size: int,
    input_size: int,
    group_size: int,
    dtype: torch.dtype,
    explicit_zero: bool,
    permutations: torch.Tensor | None = None,
    weight_dtype: torch.dtype = torch.int8,
):
    assert input_size % group_size == 0
    if explicit_zero:
        codes = torch.randint(
            0, 16, (num_experts, output_size, input_size), dtype=torch.int16
        )
        channel_zeros = torch.randint(
            3, 13, (num_experts, output_size, 1), dtype=torch.int16
        ).to(dtype)
    else:
        codes = torch.randint(
            -8, 8, (num_experts, output_size, input_size), dtype=torch.int16
        )
        channel_zeros = None

    channel_scales = torch.rand(num_experts, output_size, 1, dtype=dtype) * 0.02 + 0.005
    num_groups = input_size // group_size
    scales = channel_scales.expand(-1, -1, num_groups).contiguous()
    zeros = (
        channel_zeros.expand(-1, -1, num_groups).contiguous()
        if channel_zeros is not None
        else None
    )

    zero_for_reference = channel_zeros.float() if explicit_zero else 0.0
    dequantized = ((codes.float() - zero_for_reference) * channel_scales.float()).to(
        dtype
    )

    packed_codes = codes
    if permutations is not None:
        packed_codes = torch.gather(
            codes,
            2,
            permutations[:, None, :].expand(-1, output_size, -1),
        )

    return _pack_int4_codes(packed_codes).view(weight_dtype), scales, zeros, dequantized


def _check_int4_grouped_mm(explicit_zero, dtype, group_size, weight_dtype):
    torch.manual_seed(0)
    num_experts, rows_per_expert, gemm_n, gemm_k = 8, 2, 128, 256
    total_m = num_experts * rows_per_expert

    activations = torch.randn(total_m, gemm_k, dtype=dtype) * 0.1
    packed, scales, zeros, weights = _make_int4_weight(
        num_experts,
        gemm_n,
        gemm_k,
        group_size,
        dtype,
        explicit_zero,
        weight_dtype=weight_dtype,
    )
    expected = torch.cat(
        [
            activations[
                expert * rows_per_expert : (expert + 1) * rows_per_expert
            ].float()
            @ weights[expert].float().transpose(0, 1)
            for expert in range(num_experts)
        ]
    ).to(dtype)

    output = torch.empty(total_m, gemm_n, dtype=dtype, device="xpu")
    torch.ops.sgl_kernel.moe_grouped_mm_nt_xe20_w4a16(
        output,
        activations.to("xpu"),
        packed.to("xpu"),
        scales.to("xpu"),
        zeros.to("xpu") if zeros is not None else None,
        None,
        torch.full((num_experts,), rows_per_expert, dtype=torch.int32, device="xpu"),
        num_experts,
        True,
        group_size,
    )

    torch.testing.assert_close(output.cpu(), expected, rtol=5e-2, atol=2e-2)


@pytest.mark.parametrize("explicit_zero", [False, True])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("group_size", [32, 64, 128, 256])
def test_moe_grouped_mm_nt_xe20_int4_zero_point(explicit_zero, dtype, group_size):
    _check_int4_grouped_mm(explicit_zero, dtype, group_size, torch.int8)


def test_moe_grouped_mm_nt_xe20_int4_uint8_weights():
    """uint8-packed int4 weights hold the same nibbles as the int8 packing, so
    one representative case covers the relaxed dtype acceptance without
    crossing it into the whole parameter matrix."""
    _check_int4_grouped_mm(
        explicit_zero=True,
        dtype=torch.bfloat16,
        group_size=32,
        weight_dtype=torch.uint8,
    )


@pytest.mark.parametrize("explicit_zero", [False, True])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("with_bias", [False, True])
@pytest.mark.parametrize("activation", ["silu", "relu2"])
def test_fused_experts_int4_w4a16(explicit_zero, dtype, with_bias, activation):
    torch.manual_seed(1)
    num_tokens, topk, num_experts = 5, 2, 8
    hidden_size, intermediate_size, group_size = 128, 64, 32
    gate_factor = 1 if activation == "relu2" else 2

    activations = torch.randn(num_tokens, hidden_size, dtype=dtype) * 0.1
    w1, w1_scale, w1_zero, w1_reference = _make_int4_weight(
        num_experts,
        gate_factor * intermediate_size,
        hidden_size,
        group_size,
        dtype,
        explicit_zero,
    )
    w2, w2_scale, w2_zero, w2_reference = _make_int4_weight(
        num_experts,
        hidden_size,
        intermediate_size,
        group_size,
        dtype,
        explicit_zero,
    )
    topk_ids = torch.tensor([[0, 1], [2, 3], [4, 5], [6, 7], [0, 2]], dtype=torch.int64)
    topk_weights = torch.rand(num_tokens, topk, dtype=torch.float32)
    topk_weights /= topk_weights.sum(dim=-1, keepdim=True)

    b1, b2 = None, None
    if with_bias:
        b1 = torch.randn(num_experts, gate_factor * intermediate_size) * 0.005
        b2 = torch.randn(num_experts, hidden_size) * 0.005

    expected = torch_naive_moe(
        activations,
        w1_reference,
        w2_reference,
        topk_ids,
        topk_weights,
        topk,
        b1,
        b2,
        activations=activation,
    )
    actual = fused_experts(
        activations.to("xpu"),
        w1.to("xpu"),
        w2.to("xpu"),
        topk_weights.to("xpu"),
        topk_ids.to("xpu"),
        b1.to("xpu") if b1 is not None else None,
        b2.to("xpu") if b2 is not None else None,
        activation=activation,
        use_int4_w4a16=True,
        w1_scale=w1_scale.to("xpu"),
        w2_scale=w2_scale.to("xpu"),
        w1_zp=w1_zero.to("xpu") if w1_zero is not None else None,
        w2_zp=w2_zero.to("xpu") if w2_zero is not None else None,
    )

    torch.testing.assert_close(actual.cpu(), expected, rtol=1e-1, atol=2e-2)


def test_fused_experts_int4_w4a16_g_idx_permutations():
    torch.manual_seed(2)
    num_tokens, topk, num_experts = 4, 2, 8
    hidden_size, intermediate_size = 128, 64
    dtype = torch.bfloat16

    w1_permutations = torch.stack(
        [torch.randperm(hidden_size) for _ in range(num_experts)]
    )
    w2_permutations = torch.stack(
        [torch.randperm(intermediate_size) for _ in range(num_experts)]
    )
    w1, w1_scale, w1_zero, w1_reference = _make_int4_weight(
        num_experts,
        2 * intermediate_size,
        hidden_size,
        32,
        dtype,
        True,
        w1_permutations,
    )
    w2, w2_scale, w2_zero, w2_reference = _make_int4_weight(
        num_experts,
        hidden_size,
        intermediate_size,
        32,
        dtype,
        True,
        w2_permutations,
    )
    activations = torch.randn(num_tokens, hidden_size, dtype=dtype) * 0.1
    # Experts 3-7 intentionally receive no rows.
    topk_ids = torch.tensor([[0, 1], [1, 2], [2, 0], [0, 2]], dtype=torch.int64)
    topk_weights = torch.rand(num_tokens, topk, dtype=torch.float32)
    topk_weights /= topk_weights.sum(dim=-1, keepdim=True)

    expected = torch_naive_moe(
        activations,
        w1_reference,
        w2_reference,
        topk_ids,
        topk_weights,
        topk,
        None,
        None,
    )
    actual = fused_experts(
        activations.to("xpu"),
        w1.to("xpu"),
        w2.to("xpu"),
        topk_weights.to("xpu"),
        topk_ids.to("xpu"),
        use_int4_w4a16=True,
        w1_scale=w1_scale.to("xpu"),
        w2_scale=w2_scale.to("xpu"),
        w1_zp=w1_zero.to("xpu"),
        w2_zp=w2_zero.to("xpu"),
        w1_g_idx_perm=w1_permutations.to("xpu"),
        w2_g_idx_perm=w2_permutations.to("xpu"),
    )

    torch.testing.assert_close(actual.cpu(), expected, rtol=1e-1, atol=2e-2)


# ---------------------------------------------------------------------------
# MXFP4 expert-weight test
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "num_tokens,topk,num_experts,hidden_size,intermediate_size",
    list(
        itertools.product(
            [1, 33, 222],  # num_tokens
            [1, 2, 6],  # topk
            [8, 64],  # num_experts
            [128, 1024],  # hidden_size  – must be a multiple of MXFP4_BLOCK_SIZE
            [128, 512],  # intermediate_size – must be a multiple of MXFP4_BLOCK_SIZE
        )
    ),
)
def test_moe_gemm_mxfp4_weights(
    num_tokens,
    topk,
    num_experts,
    hidden_size,
    intermediate_size,
):
    """Test fused_experts with MXFP4-packed expert weights (W4A16).

    Weights are quantized to MXFP4 on CPU and passed to fused_experts as packed
    uint8 tensors together with their UE8M0 block scales via the
    ``use_mxfp4_w4a16=True`` flag. Scales may use either the uint8 or
    float8_e8m0fnu representation. Activations remain in BF16 throughout.

    The reference is torch_naive_moe run with the *dequantised* BF16 weights
    so that both code paths see identical effective weights; any numerical
    difference is purely from the BF16 grouped GeMM arithmetic, not from
    quantisation, and should be within the same tolerances as the BF16 test.

    activation=silu runs GEMM1 followed by the dedicated silu_and_mul kernel.
    Bias is left None here; the gpt-oss coverage below exercises per-expert
    MLP biases.
    """
    torch.manual_seed(0)
    torch.xpu.manual_seed_all(0)

    rtol, atol = 1e-1, 1e-2

    a = create_random_cpu_tensor((num_tokens, hidden_size), torch.bfloat16)

    score = torch.randn([num_tokens, num_experts], dtype=torch.bfloat16)
    score = torch.softmax(score, dim=-1, dtype=torch.float32)
    topk_weight, topk_ids = torch.topk(score, topk)

    # ---- Reference: quantise w1/w2 → dequantise to get MXFP4-rounded BF16 ----
    # Both the kernel and the reference operate on these rounded weights, so any
    # discrepancy is purely arithmetic (not quantisation error).
    # w1: gate+up projection  [E, 2*I, H];  w2: down projection  [E, H, I]
    w1_packed, w1_scale, w1_dq = _mxfp4_expert_weights(
        num_experts, 2 * intermediate_size, hidden_size
    )
    w2_packed, w2_scale, w2_dq = _mxfp4_expert_weights(
        num_experts, hidden_size, intermediate_size
    )

    torch_output = torch_naive_moe(
        a,
        w1_dq,
        w2_dq,
        topk_ids,
        topk_weight,
        topk,
        None,
        None,
        activations="silu",
    )

    # ---- fused_experts with packed MXFP4 weights on XPU ----
    # Feed the packing helper's native tensors straight through: uint8 packed
    # weights plus raw uint8 E8M0 block scales. The int8 weight and
    # float8_e8m0fnu scale representations are covered by the op-level dtype
    # test at the bottom of this file.
    device = "xpu"
    kernel_output = fused_experts(
        a.to(device),
        w1_packed.to(device),
        w2_packed.to(device),
        topk_weight.to(device),
        topk_ids.to(device),
        None,
        None,
        activation="silu",
        use_mxfp4_w4a16=True,
        w1_scale=w1_scale.to(device),
        w2_scale=w2_scale.to(device),
    )

    torch.testing.assert_close(
        torch_output, kernel_output.to("cpu"), rtol=rtol, atol=atol
    )


# ---------------------------------------------------------------------------
# MXFP4 expert-weight test — gpt-oss swiglu (ActType=2) + per-expert bias
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "num_tokens,topk,num_experts,hidden_size,intermediate_size,with_bias",
    list(
        itertools.product(
            [1, 33, 222],  # num_tokens
            [1, 2, 6],  # topk
            [8, 64],  # num_experts
            [128, 1024],  # hidden_size       – multiple of MXFP4_BLOCK_SIZE
            [128, 512],  # intermediate_size  – multiple of MXFP4_BLOCK_SIZE
            [False, True],  # with_bias
        )
    ),
)
def test_moe_gemm_mxfp4_weights_gpt_oss(
    num_tokens,
    topk,
    num_experts,
    hidden_size,
    intermediate_size,
    with_bias,
):
    """MXFP4-packed expert weights (W4A16) with the gpt-oss gated activation
    (swiglu_gpt_oss, ActType=2) and optional per-channel mlp1/mlp2 biases.

    This is the combination gpt-oss-20b (GptOssForCausalLM) needs: unified
    W4A16 GEMM followed by the swiglu_gpt_oss activation and optional
    per-channel mlp1/mlp2 bias. This test guards that path so a regression
    fails loudly at test time instead of at the first gpt-oss MoE forward.

    Weights are quantised to MXFP4 then dequantised for the reference, so both
    paths see identical MXFP4-rounded weights and any diff is bf16 GEMM noise.
    """
    torch.manual_seed(0)
    torch.xpu.manual_seed_all(0)

    rtol, atol = 1e-1, 1e-2

    a = create_random_cpu_tensor((num_tokens, hidden_size), torch.bfloat16)

    # Per-channel biases (float32, matching the kernel's fp32 bias accumulate).
    b1, b2 = None, None
    if with_bias:
        b1 = create_random_cpu_tensor(
            (num_experts, 2 * intermediate_size), torch.float32, std=0.005
        )
        b2 = create_random_cpu_tensor(
            (num_experts, hidden_size), torch.float32, std=0.005
        )

    score = torch.randn([num_tokens, num_experts], dtype=torch.bfloat16)
    score = torch.softmax(score, dim=-1, dtype=torch.float32)
    topk_weight, topk_ids = torch.topk(score, topk)

    # ---- quantise → dequantise so kernel + reference see the same weights ----
    # w1: gate+up projection [E, 2*I, H] (interleaved g0,u0,g1,u1,... for gpt-oss);
    # w2: down projection [E, H, I].
    w1_packed, w1_scale, w1_dq = _mxfp4_expert_weights(
        num_experts, 2 * intermediate_size, hidden_size
    )
    w2_packed, w2_scale, w2_dq = _mxfp4_expert_weights(
        num_experts, hidden_size, intermediate_size
    )

    torch_output = torch_naive_moe(
        a,
        w1_dq,
        w2_dq,
        topk_ids,
        topk_weight,
        topk,
        b1,
        b2,
        activations="silu",
        gemm1_alpha=SWIGLU_ALPHA,
        gemm1_limit=SWIGLU_LIMIT,
    )

    device = "xpu"
    kernel_output = fused_experts(
        a.to(device),
        w1_packed.view(torch.int8).to(device),
        w2_packed.view(torch.int8).to(device),
        topk_weight.to(device),
        topk_ids.to(device),
        b1.to(device) if b1 is not None else None,
        b2.to(device) if b2 is not None else None,
        activation="silu",
        use_mxfp4_w4a16=True,
        w1_scale=w1_scale.to(device),
        w2_scale=w2_scale.to(device),
        gemm1_alpha=SWIGLU_ALPHA,
        gemm1_limit=SWIGLU_LIMIT,
    )

    torch.testing.assert_close(
        torch_output, kernel_output.to("cpu"), rtol=rtol, atol=atol
    )


# ---------------------------------------------------------------------------
# Op-level test: unified W4A16 MXFP4 vs. PyTorch(dequant)
# ---------------------------------------------------------------------------
#
# Exercises the unified MXFP4 grouped GEMM op directly (no fused_experts
# orchestrator). Compares against PyTorch matmul on dequantized weights — both
# paths see the same MXFP4-rounded weight values, so any difference is GEMM
# arithmetic noise, not quantization.


def _build_moe_gemm_inputs(
    num_experts: int,
    avg_m_per_expert: int,
    gemm_n: int,
    gemm_k: int,
    dtype: torch.dtype,
    weight_dtype: torch.dtype = torch.int8,
    scale_dtype: torch.dtype = torch.uint8,
    seed: int = 0,
):
    """Construct (activations, dequantized_weights, mxfp4_packed, mxfp4_scales,
    total_rows_for_experts, bias_or_none) on XPU for the op-level test."""
    torch.manual_seed(seed)
    torch.xpu.manual_seed_all(seed)

    # Equal rows per expert for simplicity.
    total_m = num_experts * avg_m_per_expert
    total_rows = torch.full(
        (num_experts,), avg_m_per_expert, dtype=torch.int32, device="xpu"
    )

    activations = create_random_xpu_tensor((total_m, gemm_k), dtype)

    # Build weights on CPU, quantize to mxfp4 there, then move to XPU.
    weights_cpu = create_random_cpu_tensor((num_experts, gemm_n, gemm_k), dtype)
    w_packed_cpu, w_scale_cpu = _quantize_weights_mxfp4(weights_cpu)
    w_dq_cpu = _dequantize_weights_mxfp4(w_packed_cpu, w_scale_cpu, dtype=dtype)

    w_dq_xpu = w_dq_cpu.to("xpu")
    w_packed_xpu = w_packed_cpu.view(weight_dtype).to("xpu")
    w_scale_xpu = w_scale_cpu.view(scale_dtype).to("xpu")

    output_reference = torch.empty((total_m, gemm_n), dtype=dtype, device="xpu")
    output_mxfp4 = torch.empty((total_m, gemm_n), dtype=dtype, device="xpu")

    return {
        "activations": activations,
        "w_dq": w_dq_xpu,
        "w_packed": w_packed_xpu,
        "w_scale": w_scale_xpu,
        "total_rows": total_rows,
        "output_reference": output_reference,
        "output_mxfp4": output_mxfp4,
    }


def _launch_mxfp4_xe20(inputs, num_experts):
    torch.ops.sgl_kernel.moe_grouped_mm_nt_xe20_w4a16(
        inputs["output_mxfp4"],
        inputs["activations"],
        inputs["w_packed"],
        inputs["w_scale"],
        None,  # zeros
        None,  # bias
        inputs["total_rows"],
        num_experts,
        False,  # is_int4
        32,  # group_size
    )


def _launch_mxfp4_xe35(inputs, num_experts):
    # The Xe3 op has no int4 zeros/group_size operands; it takes the activation
    # descriptor instead. fuse_act=False keeps this a plain grouped GEMM so the
    # dequantised-weight reference below stays comparable with the Xe2 path.
    #
    # It also wants fp32 direct multipliers rather than raw E8M0 bytes -- only
    # the Xe2 kernel decodes E8M0 on-device. exp2 (not a byte<<23 bit-cast) so
    # byte=0 decodes to the 2^-127 subnormal instead of a hard zero, matching
    # both _mxfp4_e8m0_to_fp32 and the dequantised-weight reference.
    scale_bytes = inputs["w_scale"]
    if scale_bytes.dtype == torch.float8_e8m0fnu:
        scale_bytes = scale_bytes.view(torch.uint8)
    scales_fp32 = torch.exp2(scale_bytes.to(torch.float32) - 127.0)
    torch.ops.sgl_kernel.moe_grouped_mm_nt_xe35_mxfp4_w4a16(
        inputs["output_mxfp4"],
        inputs["activations"],
        inputs["w_packed"],
        scales_fp32,
        None,  # bias
        inputs["total_rows"],
        num_experts,
        0,  # activation_type
        False,  # fuse_act
    )


def _check_mxfp4_grouped_mm(
    num_tokens_per_expert,
    num_experts,
    hidden_size,
    intermediate_size,
    dtype,
    weight_dtype=torch.int8,
    scale_dtype=torch.uint8,
    launch=_launch_mxfp4_xe20,
):
    gemm_k = hidden_size
    gemm_n = 2 * intermediate_size
    assert gemm_n % 2 == 0
    assert gemm_k % 32 == 0, "gemm_k must be a multiple of MXFP4 group size"

    inputs = _build_moe_gemm_inputs(
        num_experts=num_experts,
        avg_m_per_expert=num_tokens_per_expert,
        gemm_n=gemm_n,
        gemm_k=gemm_k,
        dtype=dtype,
        weight_dtype=weight_dtype,
        scale_dtype=scale_dtype,
    )

    rows_per_expert = num_tokens_per_expert
    reference = torch.cat(
        [
            inputs["activations"][
                expert * rows_per_expert : (expert + 1) * rows_per_expert
            ].float()
            @ inputs["w_dq"][expert].float().transpose(0, 1)
            for expert in range(num_experts)
        ]
    ).to(dtype)
    inputs["output_reference"].copy_(reference)

    launch(inputs, num_experts)

    torch.testing.assert_close(
        inputs["output_reference"], inputs["output_mxfp4"], rtol=1e-1, atol=1e-2
    )


@pytest.mark.parametrize("num_tokens_per_expert", [2, 6, 33, 129])
@pytest.mark.parametrize("num_experts", [8])
@pytest.mark.parametrize("hidden_size", [1024])
@pytest.mark.parametrize("intermediate_size", [512])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_moe_grouped_mm_nt_xe20_w4a16_mxfp4_op(
    num_tokens_per_expert,
    num_experts,
    hidden_size,
    intermediate_size,
    dtype,
):
    """Compare the unified MXFP4 op with GEMM on dequantized weights.

    gemm_k = hidden_size (activation's inner dim)
    gemm_n = 2*intermediate_size (w1 style).
    """
    _check_mxfp4_grouped_mm(
        num_tokens_per_expert=num_tokens_per_expert,
        num_experts=num_experts,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        dtype=dtype,
    )


@pytest.mark.skipif(
    not utils.is_xe3_device(),
    reason="moe_grouped_mm_nt_xe35_mxfp4_w4a16 is only registered on Xe3 (CRI) builds",
)
@pytest.mark.parametrize("num_tokens_per_expert", [2, 6, 33, 129])
@pytest.mark.parametrize("num_experts", [8])
@pytest.mark.parametrize("hidden_size", [1024])
@pytest.mark.parametrize("intermediate_size", [512])
def test_moe_grouped_mm_nt_xe35_w4a16_mxfp4_op(
    num_tokens_per_expert,
    num_experts,
    hidden_size,
    intermediate_size,
):
    """Xe3 (CRI) counterpart of test_moe_grouped_mm_nt_xe20_w4a16_mxfp4_op.

    Per include/sgl_kernel_ops.h the Xe35 op reuses the Xe20 launcher instances
    and differs only in its tile-selection heuristic, so both paths see the same
    MXFP4-rounded weights and any difference is bf16 GEMM arithmetic noise.
    """
    _check_mxfp4_grouped_mm(
        num_tokens_per_expert=num_tokens_per_expert,
        num_experts=num_experts,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        dtype=torch.bfloat16,
        launch=_launch_mxfp4_xe35,
    )


@pytest.mark.parametrize("weight_dtype", [torch.int8, torch.uint8])
@pytest.mark.parametrize("scale_dtype", [torch.uint8, torch.float8_e8m0fnu])
def test_moe_grouped_mm_nt_xe20_w4a16_mxfp4_input_dtypes(weight_dtype, scale_dtype):
    """The op accepts both packed-weight dtypes (int8/uint8) and both E8M0
    scale dtypes (uint8/float8_e8m0fnu). All four spellings carry identical
    bits, so a single shape is enough to cover the dtype acceptance paths.
    """
    _check_mxfp4_grouped_mm(
        num_tokens_per_expert=33,
        num_experts=8,
        hidden_size=1024,
        intermediate_size=512,
        dtype=torch.bfloat16,
        weight_dtype=weight_dtype,
        scale_dtype=scale_dtype,
    )


# ---------------------------------------------------------------------------
# FP8 (E4M3) W8A16 expert-weight helpers
# ---------------------------------------------------------------------------
#
# Quantization is done with plain torch.float8_e4m3fn casts (a numeric cast,
# not a call into the kernel-under-test), so these helpers are independent of
# sgl_kernel and can run entirely on CPU. This mirrors the MXFP4 test's
# philosophy: both the kernel and the reference see the *same rounded*
# values, so any remaining numerical difference is GEMM arithmetic noise
# (FP32 reference accumulation vs. the kernel's BF16 DPAS path), not
# quantization error.

FP8_E4M3_MAX = 448.0
FP8_BLOCK_SIZE = 128  # matches FP8_GROUP_SIZE_K in w8a16/moe_mainloop.hpp


def _make_fp8_api_validation_inputs(hidden_dtype=torch.bfloat16):
    """Create CPU tensors that reach fused_experts' FP8 contract checks."""
    num_experts = 8
    hidden_size = intermediate_size = 128
    return dict(
        hidden_states=torch.zeros((1, hidden_size), dtype=hidden_dtype),
        w1=torch.zeros(
            (num_experts, 2 * intermediate_size, hidden_size),
            dtype=torch.float8_e4m3fn,
        ),
        w2=torch.zeros(
            (num_experts, hidden_size, intermediate_size),
            dtype=torch.float8_e4m3fn,
        ),
        topk_weights=torch.ones((1, 1), dtype=torch.float32),
        topk_ids=torch.zeros((1, 1), dtype=torch.long),
        w1_scale=torch.ones(
            (num_experts, 2, 1),
            dtype=torch.float32,
        ),
        w2_scale=torch.ones(
            (num_experts, 1, 1),
            dtype=torch.float32,
        ),
    )


def test_fp8_moe_requires_bfloat16_activation():
    inputs = _make_fp8_api_validation_inputs(hidden_dtype=torch.float16)
    with pytest.raises(AssertionError, match="hidden_states must be bfloat16"):
        fused_experts(**inputs, use_fp8_w8a8=True)


def test_fp8_moe_rejects_external_activation_scales():
    inputs = _make_fp8_api_validation_inputs()
    with pytest.raises(AssertionError, match="prequantized FP8 activation input"):
        fused_experts(**inputs, use_fp8_w8a8=True, a1_scale=torch.ones(1, 1))


def test_fp8_moe_validates_block_shape_metadata():
    inputs = _make_fp8_api_validation_inputs()
    # Scale shape (8, 2, 1) corresponds to [128, 128] for w1 (8, 256, 128), not [64, 128]
    with pytest.raises(
        AssertionError, match=r"block_shape=\[64, 128\] must have shape"
    ):
        fused_experts(**inputs, use_fp8_w8a8=True, block_shape=[64, 128])
    # Non-power-of-two block_n and block_k < 32 must be rejected
    with pytest.raises(AssertionError, match="block_n must be a power of two"):
        fused_experts(**inputs, use_fp8_w8a8=True, block_shape=[48, 128])
    with pytest.raises(AssertionError, match="block_k must be a power of two >= 32"):
        fused_experts(**inputs, use_fp8_w8a8=True, block_shape=[128, 16])


def test_fp8_moe_rejects_contradictory_block_shape_metadata():
    inputs = _make_fp8_api_validation_inputs()
    # 1. Standard FP8 128x128 block scale (8, 2, 1) with mismatched block_shape [1, 32]
    with pytest.raises(
        AssertionError,
        match=r"block_shape=\[1, 32\] must have shape",
    ):
        fused_experts(**inputs, use_fp8_w8a8=True, block_shape=[1, 32])

    # 2. MXFP8 scale (uint8 3D) with standard block_shape [128, 128]
    inputs_mxfp8 = _make_fp8_api_validation_inputs()
    inputs_mxfp8["w1_scale"] = torch.full((8, 256, 4), 127, dtype=torch.uint8)
    inputs_mxfp8["w2_scale"] = torch.full((8, 128, 4), 127, dtype=torch.uint8)
    with pytest.raises(
        AssertionError,
        match=r"MXFP8 scales require block_shape=\[1, 32\] or \[32\]",
    ):
        fused_experts(**inputs_mxfp8, use_fp8_w8a8=True, block_shape=[128, 128])

    # 3. Scalar scale with block_shape
    inputs_scalar = _make_fp8_api_validation_inputs()
    inputs_scalar["w1_scale"] = torch.ones((8, 1), dtype=torch.float32)
    inputs_scalar["w2_scale"] = torch.ones((8, 1), dtype=torch.float32)
    with pytest.raises(
        AssertionError,
        match=r"block_shape is only valid for 3D block scales",
    ):
        fused_experts(**inputs_scalar, use_fp8_w8a8=True, block_shape=[128, 128])


def test_fp8_moe_rejects_mismatched_channel_and_block_scales():
    inputs = _make_fp8_api_validation_inputs()
    inputs["w1_scale"] = torch.ones((8, 256, 1), dtype=torch.float32)  # channel
    with pytest.raises(
        AssertionError,
        match="w1_scale and w2_scale must use the same scalar, channel, MXFP8, or block layout",
    ):
        fused_experts(**inputs, use_fp8_w8a8=True)


def test_fp8_moe_rejects_incompatible_scale_layouts():
    inputs = _make_fp8_api_validation_inputs()
    inputs["w1_scale"] = torch.full((8, 256, 4), 127, dtype=torch.uint8)  # MXFP8
    inputs["w2_scale"] = torch.full(
        (8, 1, 1), 0.5, dtype=torch.float32
    )  # Standard Block FP8
    with pytest.raises(
        AssertionError,
        match="w1_scale and w2_scale must use the same scalar, channel, MXFP8, or block layout",
    ):
        fused_experts(**inputs, use_fp8_w8a8=True)


def _quant_dequant_fp8_block(w: torch.Tensor, block_size: int = FP8_BLOCK_SIZE):
    """2-D block (e.g. DeepSeek-style 128x128) fp8 e4m3 quantize + dequantize
    for a 3-D expert weight tensor [E, N, K]. N and K must be multiples of
    block_size.

    Returns (scale [E, N/block_size, K/block_size] fp32, q_fp8 [E, N, K], dequantized tensor
    in w's original dtype).
    """
    E, N, K = w.shape
    assert (
        N % block_size == 0 and K % block_size == 0
    ), f"N={N} and K={K} must both be multiples of block_size={block_size}"
    w_f32 = w.float().reshape(
        E, N // block_size, block_size, K // block_size, block_size
    )
    amax = w_f32.abs().amax(dim=(2, 4), keepdim=True).clamp(min=1e-12)
    scale = amax / FP8_E4M3_MAX
    q = (w_f32 / scale).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn)
    dq = (q.float() * scale).reshape(E, N, K).to(w.dtype)
    return scale.reshape(E, N // block_size, K // block_size), q.reshape(E, N, K), dq


def _quant_dequant_mxfp8_block(w: torch.Tensor, block_size: int = 32):
    """1-D block (OCP MXFP8 standard 1x32) fp8 e4m3 quantize + dequantize
    for a 3-D expert weight tensor [E, N, K]. K must be a multiple of 32.
    Scale is uint8 UE8M0 (2**(byte - 127)).

    Returns (scale [E, N, K/32] uint8, q_fp8 [E, N, K], dequantized tensor in w's dtype).
    """
    E, N, K = w.shape
    assert K % block_size == 0, f"K={K} must be a multiple of block_size={block_size}"
    num_blocks = K // block_size
    w_f32 = w.float().reshape(E, N, num_blocks, block_size)
    amax = w_f32.abs().amax(dim=-1).clamp(min=1e-12)
    exp = torch.ceil(torch.log2(amax / FP8_E4M3_MAX)).clamp(-127.0, 127.0)
    scale_biased = (exp + 127.0).to(torch.uint8)
    descale = torch.exp2(exp).unsqueeze(-1)
    q = (w_f32 / descale).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn)
    dq = (q.float() * descale).reshape(E, N, K).to(w.dtype)
    return scale_biased.reshape(E, N, num_blocks), q.reshape(E, N, K), dq


def torch_naive_moe_fp8_w8a16(
    a,
    w1_dq,
    w2_dq,
    topk_ids,
    topk_weight,
    topk,
    b1,
    b2,
    routed_scaling_factor=None,
    activation="silu",
    gemm1_alpha=None,
    gemm1_limit=None,
    swiglu_limit=None,
):
    """Reference for the Xe2 FP8-weight fallback path.

    ``use_fp8_w8a8=True`` identifies the checkpoint's FP8 weight format, but
    Xe2 executes the MoE with BF16 activations through the W8A16 operator.
    ``w1_dq`` and ``w2_dq`` must already be the dequantized FP8-rounded
    weights so the reference includes weight quantization noise.
    """
    B, D = a.shape
    a_rep = a.view(B, -1, D).repeat(1, topk, 1).reshape(-1, D)

    out = torch.zeros(B * topk, w2_dq.shape[1], dtype=a.dtype, device=a.device)
    topk_weight_flat = topk_weight.reshape(-1)
    topk_ids_flat = topk_ids.reshape(-1)
    b1 = (
        b1
        if b1 is not None
        else torch.zeros(w1_dq.shape[:2], dtype=torch.float32, device=a.device)
    )
    b2 = (
        b2
        if b2 is not None
        else torch.zeros(w2_dq.shape[:2], dtype=torch.float32, device=a.device)
    )

    for i in range(w1_dq.shape[0]):
        mask = topk_ids_flat == i
        if mask.sum():
            gemm1 = (a_rep[mask].float() @ w1_dq[i].float().transpose(0, 1)) + b1[
                i
            ].float()
            if gemm1_alpha is not None:
                tmp = swiglu_gpt_oss_sigmoid_alpha(
                    gemm1.to(a.dtype), gemm1_alpha, gemm1_limit
                )
            elif swiglu_limit is not None:
                gate, up = gemm1.to(a.dtype).chunk(2, dim=-1)
                gate = torch.minimum(gate, torch.tensor(swiglu_limit, dtype=gate.dtype))
                up = torch.clamp(up, -swiglu_limit, swiglu_limit)
                tmp = (F.silu(gate.float()) * up.float()).to(a.dtype)
            elif activation == "silu":
                act_fn = F.silu
            elif activation == "relu2":
                tmp = torch.square(torch.relu(gemm1.to(a.dtype)))
            elif activation == "gelu":
                act_fn = lambda x: F.gelu(x, approximate="tanh")
            else:
                raise AssertionError(f"unsupported test activation: {activation}")
            if activation != "relu2" and gemm1_alpha is None and swiglu_limit is None:
                tmp = apply_act_and_mul(gemm1.to(a.dtype), act_fn)
            gemm2 = (tmp.float() @ w2_dq[i].float().transpose(0, 1)) + b2[i].float()
            out[mask] = gemm2.to(a.dtype)

    result = (
        out.view(B, topk, w2_dq.shape[1]) * topk_weight.view(B, topk, 1).to(out.dtype)
    ).sum(dim=1)
    if routed_scaling_factor is not None:
        result = result * routed_scaling_factor
    return result


# ---------------------------------------------------------------------------
# FP8 W8A16 expert-weight tests (fused_experts level)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "num_tokens,topk,num_experts,hidden_size,intermediate_size,with_bias",
    [
        (1, 1, 8, 128, 128, False),
        (8, 2, 8, 128, 128, True),
        (16, 4, 8, 128, 128, False),
    ],
)
def test_moe_gemm_fp8_w8a16_block_weights(
    num_tokens,
    topk,
    num_experts,
    hidden_size,
    intermediate_size,
    with_bias,
):
    """Test fused_experts with FP8 E4M3 weights and 128x128 block scales.

    Weights are block-quantized (128x128, DeepSeek-style) then dequantized
    for the reference so both paths see identical fp8-rounded weights; the
    reference (torch_naive_moe_fp8_w8a16) dequantizes the FP8-rounded weights
    and keeps activations in BF16, matching the Xe2 W8A16 fallback.
    Any remaining numerical difference should be GEMM arithmetic noise only.

    The cases cover block scales, multiple top-k values, and optional bias.
    """

    from sgl_kernel.moe import _moe_ws_cache, _moe_ws_view_cache

    _moe_ws_cache.clear()
    _moe_ws_view_cache.clear()
    torch.xpu.synchronize()
    torch.xpu.empty_cache()
    torch.manual_seed(0)
    torch.xpu.manual_seed_all(0)

    rtol, atol = 5e-2, 2e-2

    a = create_random_cpu_tensor((num_tokens, hidden_size), torch.bfloat16)
    # w1: gate+up projection [E, 2*I, H]; w2: down projection [E, H, I].
    w1_bf16 = create_random_cpu_tensor(
        (num_experts, 2 * intermediate_size, hidden_size), torch.bfloat16
    )
    w2_bf16 = create_random_cpu_tensor(
        (num_experts, hidden_size, intermediate_size), torch.bfloat16
    )

    b1, b2 = None, None
    if with_bias:
        b1 = create_random_cpu_tensor(
            (num_experts, 2 * intermediate_size), torch.float32, std=0.005
        )
        b2 = create_random_cpu_tensor(
            (num_experts, hidden_size), torch.float32, std=0.005
        )

    score = torch.randn([num_tokens, num_experts], dtype=torch.bfloat16)
    score = torch.softmax(score, dim=-1, dtype=torch.float32)
    topk_weight, topk_ids = torch.topk(score, topk)

    w1_scale, w1_fp8, w1_dq = _quant_dequant_fp8_block(w1_bf16)
    w2_scale, w2_fp8, w2_dq = _quant_dequant_fp8_block(w2_bf16)

    torch_output = torch_naive_moe_fp8_w8a16(
        a,
        w1_dq,
        w2_dq,
        topk_ids,
        topk_weight,
        topk,
        b1,
        b2,
    )

    device = "xpu"
    sglang_output = fused_experts(
        a.to(device),
        w1_fp8.to(device),
        w2_fp8.to(device),
        topk_weight.to(device),
        topk_ids.to(device),
        b1.to(device) if b1 is not None else None,
        b2.to(device) if b2 is not None else None,
        activation="silu",
        use_fp8_w8a8=True,
        w1_scale=w1_scale.to(device),
        w2_scale=w2_scale.to(device),
    )

    torch.xpu.synchronize()
    torch.testing.assert_close(
        torch_output, sglang_output.to("cpu"), rtol=rtol, atol=atol
    )
    _moe_ws_cache.clear()
    _moe_ws_view_cache.clear()
    torch.xpu.synchronize()
    torch.xpu.empty_cache()


@pytest.mark.parametrize(
    "activation,activation_kwargs,gate_factor,topk,with_bias",
    [
        ("gelu", {}, 2, 1, False),
        ("relu2", {}, 1, 4, True),
        (
            "silu",
            {"gemm1_alpha": SWIGLU_ALPHA, "gemm1_limit": SWIGLU_LIMIT},
            2,
            2,
            False,
        ),
        ("silu", {"swiglu_limit": 10}, 2, 4, False),
    ],
)
def test_moe_gemm_fp8_activations(
    activation, activation_kwargs, gate_factor, topk, with_bias
):
    torch.manual_seed(1)
    torch.xpu.manual_seed_all(1)
    num_tokens, num_experts = 9, 8
    hidden_size = intermediate_size = 128

    a = create_random_cpu_tensor((num_tokens, hidden_size), torch.bfloat16)
    w1_bf16 = create_random_cpu_tensor(
        (num_experts, gate_factor * intermediate_size, hidden_size), torch.bfloat16
    )
    w2_bf16 = create_random_cpu_tensor(
        (num_experts, hidden_size, intermediate_size), torch.bfloat16
    )
    b1 = (
        create_random_cpu_tensor(
            (num_experts, gate_factor * intermediate_size), torch.float32, std=0.005
        )
        if with_bias
        else None
    )
    b2 = (
        create_random_cpu_tensor((num_experts, hidden_size), torch.float32, std=0.005)
        if with_bias
        else None
    )
    score = torch.randn((num_tokens, num_experts), dtype=torch.bfloat16)
    topk_weight, topk_ids = torch.topk(
        torch.softmax(score, dim=-1, dtype=torch.float32), topk
    )
    w1_scale, w1_fp8, w1_dq = _quant_dequant_fp8_block(w1_bf16)
    w2_scale, w2_fp8, w2_dq = _quant_dequant_fp8_block(w2_bf16)

    torch_output = torch_naive_moe_fp8_w8a16(
        a,
        w1_dq,
        w2_dq,
        topk_ids,
        topk_weight,
        topk,
        b1,
        b2,
        activation=activation,
        **activation_kwargs,
    )
    sglang_output = fused_experts(
        a.to("xpu"),
        w1_fp8.to("xpu"),
        w2_fp8.to("xpu"),
        topk_weight.to("xpu"),
        topk_ids.to("xpu"),
        b1.to("xpu") if b1 is not None else None,
        b2.to("xpu") if b2 is not None else None,
        activation=activation,
        w1_scale=w1_scale.to("xpu"),
        w2_scale=w2_scale.to("xpu"),
        use_fp8_w8a8=True,
        **activation_kwargs,
    )
    torch.testing.assert_close(
        torch_output, sglang_output.to("cpu"), rtol=5e-2, atol=1e-2
    )


@pytest.mark.parametrize(
    "num_tokens,topk,num_experts,with_bias,scale_1d",
    [
        (1, 1, 8, False, False),
        (8, 4, 8, True, False),
        (16, 2, 8, False, False),
        (8, 2, 32, False, True),  # 32 experts with 1D scales of shape [32]
    ],
)
def test_moe_gemm_fp8_w8a16_scalar_weights(
    num_tokens, topk, num_experts, with_bias, scale_1d
):
    """The W8A8 checkpoint flag must use W8A16 for scalar FP8 scales on Xe2."""
    torch.manual_seed(4)
    torch.xpu.manual_seed_all(4)
    hidden_size = intermediate_size = 128

    a = create_random_cpu_tensor((num_tokens, hidden_size), torch.bfloat16)
    w1_bf16 = create_random_cpu_tensor(
        (num_experts, 2 * intermediate_size, hidden_size), torch.bfloat16
    )
    w2_bf16 = create_random_cpu_tensor(
        (num_experts, hidden_size, intermediate_size), torch.bfloat16
    )
    score = torch.randn((num_tokens, num_experts), dtype=torch.bfloat16)
    topk_weight, topk_ids = torch.topk(
        torch.softmax(score, dim=-1, dtype=torch.float32), topk
    )
    if num_tokens == 1:
        topk_ids = torch.cat((topk_ids, topk_ids), dim=1)[:, ::2]

    s1 = (
        w1_bf16.float().abs().amax((1, 2), keepdim=True).clamp_min(1e-12) / FP8_E4M3_MAX
    )
    s2 = (
        w2_bf16.float().abs().amax((1, 2), keepdim=True).clamp_min(1e-12) / FP8_E4M3_MAX
    )
    w1_fp8 = (w1_bf16.float() / s1).to(torch.float8_e4m3fn)
    w2_fp8 = (w2_bf16.float() / s2).to(torch.float8_e4m3fn)
    w1_dq = (w1_fp8.float() * s1).to(torch.bfloat16)
    w2_dq = (w2_fp8.float() * s2).to(torch.bfloat16)
    b1 = (
        create_random_cpu_tensor(
            (num_experts, 2 * intermediate_size), torch.float32, std=0.005
        )
        if with_bias
        else None
    )
    b2 = (
        create_random_cpu_tensor((num_experts, hidden_size), torch.float32, std=0.005)
        if with_bias
        else None
    )
    if scale_1d:
        w1_scale = s1.view(num_experts).contiguous()
        w2_scale = s2.view(num_experts).contiguous()
    else:
        w1_scale = s1.view(num_experts, 1).repeat(1, 2).contiguous()
        w2_scale = s2.view(num_experts, 1).contiguous()

    torch_output = torch_naive_moe(a, w1_dq, w2_dq, topk_ids, topk_weight, topk, b1, b2)
    sglang_output = fused_experts(
        a.to("xpu"),
        w1_fp8.to("xpu"),
        w2_fp8.to("xpu"),
        topk_weight.to("xpu"),
        topk_ids.to("xpu"),
        b1.to("xpu") if b1 is not None else None,
        b2.to("xpu") if b2 is not None else None,
        activation="silu",
        use_fp8_w8a8=True,
        w1_scale=w1_scale.to("xpu"),
        w2_scale=w2_scale.to("xpu"),
    )
    torch.testing.assert_close(
        torch_output, sglang_output.to("cpu"), rtol=5e-2, atol=2e-2
    )


@pytest.mark.parametrize(
    "scale_count,rows_per_expert,num_experts",
    [
        (1, 4, 8),
        (2, 8, 8),
        (1, 16, 8),
        ("1d_32", 2, 32),  # 1D scale of shape [32]
    ],
)
def test_moe_grouped_mm_fp8_w8a16_scalar_scales(
    scale_count, rows_per_expert, num_experts
):
    gemm_n = gemm_k = 128
    torch.manual_seed(5)
    torch.xpu.manual_seed_all(5)
    total_rows = num_experts * rows_per_expert
    activations = torch.randn((total_rows, gemm_k), dtype=torch.bfloat16)
    source = torch.rand((num_experts, gemm_n, gemm_k), dtype=torch.bfloat16)

    if scale_count == "1d_32":
        scale = (
            source.float().abs().amax((1, 2), keepdim=True).clamp_min(1e-12)
            / FP8_E4M3_MAX
        )
        scales = scale.view(num_experts)  # 1D tensor [32]
        weights = (source.float() / scale).to(torch.float8_e4m3fn)
        weights_dequantized = (weights.float() * scale).to(torch.bfloat16)
    elif scale_count == 1:
        scale = (
            source.float().abs().amax((1, 2), keepdim=True).clamp_min(1e-12)
            / FP8_E4M3_MAX
        )
        scales = scale.view(num_experts, 1)
        weights = (source.float() / scale).to(torch.float8_e4m3fn)
        weights_dequantized = (weights.float() * scale).to(torch.bfloat16)
    else:
        first, second = source.chunk(2, dim=1)
        first *= 0.25
        second *= 0.03125
        first_scale = (
            first.float().abs().amax((1, 2), keepdim=True).clamp_min(1e-12)
            / FP8_E4M3_MAX
        )
        second_scale = (
            second.float().abs().amax((1, 2), keepdim=True).clamp_min(1e-12)
            / FP8_E4M3_MAX
        )
        scales = torch.cat((first_scale, second_scale), dim=2).view(num_experts, 2)
        first_fp8 = (first.float() / first_scale).to(torch.float8_e4m3fn)
        second_fp8 = (second.float() / second_scale).to(torch.float8_e4m3fn)
        weights = torch.cat((first_fp8, second_fp8), dim=1).contiguous()
        weights_dequantized = torch.cat(
            (
                first_fp8.float() * first_scale,
                second_fp8.float() * second_scale,
            ),
            dim=1,
        ).to(torch.bfloat16)

    reference = torch.cat(
        [
            activations[
                expert * rows_per_expert : (expert + 1) * rows_per_expert
            ].float()
            @ weights_dequantized[expert].float().transpose(0, 1)
            for expert in range(num_experts)
        ],
        dim=0,
    ).to(torch.bfloat16)

    output = torch.empty((total_rows, gemm_n), device="xpu", dtype=torch.bfloat16)
    torch.ops.sgl_kernel.moe_grouped_mm_nt_xe20_w8a16(
        output,
        activations.to("xpu"),
        weights.to("xpu"),
        scales.to("xpu"),
        None,
        torch.full((num_experts,), rows_per_expert, device="xpu", dtype=torch.int32),
        num_experts,
    )
    torch.testing.assert_close(reference, output.cpu(), rtol=1e-2, atol=5e-2)


@pytest.mark.parametrize("rows_per_expert", [(0, 1, 2, 3, 4, 5, 7, 10)])
def test_moe_grouped_mm_fp8_w8a16_heterogeneous_block_scales(rows_per_expert):
    torch.manual_seed(7)
    torch.xpu.manual_seed_all(7)
    num_experts = 8
    gemm_n = gemm_k = 256
    total_rows = sum(rows_per_expert)

    activations = torch.randn((total_rows, gemm_k), dtype=torch.bfloat16)
    block_values = torch.randn(
        (num_experts, 2, FP8_BLOCK_SIZE, 2, FP8_BLOCK_SIZE),
        dtype=torch.float32,
    )
    expert = torch.arange(num_experts, dtype=torch.int32).view(-1, 1, 1)
    n_block = torch.arange(2, dtype=torch.int32).view(1, -1, 1)
    k_block = torch.arange(2, dtype=torch.int32).view(1, 1, -1)
    exponents = ((expert * 3 + n_block * 2 + k_block) % 9 - 4).float()
    block_values *= torch.pow(2.0, exponents).view(num_experts, 2, 1, 2, 1)
    weights_bf16 = block_values.reshape(num_experts, gemm_n, gemm_k).to(torch.bfloat16)
    scales, weights_fp8, weights_dq = _quant_dequant_fp8_block(weights_bf16)

    reference_parts = []
    row_start = 0
    for expert_id, rows in enumerate(rows_per_expert):
        row_end = row_start + rows
        if rows:
            reference_parts.append(
                activations[row_start:row_end].float()
                @ weights_dq[expert_id].float().transpose(0, 1)
            )
        row_start = row_end
    reference = torch.cat(reference_parts, dim=0).to(torch.bfloat16)

    output = torch.empty((total_rows, gemm_n), device="xpu", dtype=torch.bfloat16)
    torch.ops.sgl_kernel.moe_grouped_mm_nt_xe20_w8a16(
        output,
        activations.to("xpu"),
        weights_fp8.to("xpu"),
        scales.to("xpu"),
        None,
        torch.tensor(rows_per_expert, device="xpu", dtype=torch.int32),
        num_experts,
    )
    actual = output.cpu().float()
    expected = reference.float()
    error = (actual - expected).abs()
    assert error.mean() <= expected.abs().mean() * 1e-2
    assert error.max() <= expected.abs().max() * 2e-2


@pytest.mark.parametrize(
    "num_tokens,topk,with_bias,explicit_flag,scale_dtype,block_shape",
    [
        (1, 1, False, True, torch.uint8, None),
        (
            8,
            2,
            True,
            False,
            torch.float8_e8m0fnu,
            [1, 32],
        ),  # Auto-detection, float8_e8m0fnu, block_shape=[1, 32]
        (
            16,
            4,
            False,
            False,
            torch.uint8,
            [32],
        ),  # Auto-detection, uint8, block_shape=[32]
        (
            8,
            4,
            False,
            True,
            torch.float8_e8m0fnu,
            None,
        ),  # Explicit flag, float8_e8m0fnu
        (
            8,
            2,
            False,
            False,
            (torch.uint8, torch.float8_e8m0fnu),
            [1, 32],
        ),  # Mixed MXFP8 scale storage (w1 uint8, w2 float8_e8m0fnu)
    ],
)
def test_moe_gemm_mxfp8_w8a16_block_weights(
    num_tokens, topk, with_bias, explicit_flag, scale_dtype, block_shape
):
    torch.manual_seed(42)
    torch.xpu.manual_seed_all(42)
    num_experts = 8
    hidden_size = intermediate_size = 128

    a = create_random_cpu_tensor((num_tokens, hidden_size), torch.bfloat16) * 0.1
    # Vary weight magnitudes across experts to ensure diverse, non-trivial UE8M0 scales
    expert_factors = (2.0 ** torch.arange(-3, 5)).view(num_experts, 1, 1)
    w1_bf16 = (
        create_random_cpu_tensor(
            (num_experts, 2 * intermediate_size, hidden_size), torch.bfloat16
        )
        * expert_factors
        * 0.05
    )
    w2_bf16 = (
        create_random_cpu_tensor(
            (num_experts, hidden_size, intermediate_size), torch.bfloat16
        )
        * expert_factors
        * 0.05
    )
    score = torch.randn((num_tokens, num_experts), dtype=torch.bfloat16)
    topk_weight, topk_ids = torch.topk(
        torch.softmax(score, dim=-1, dtype=torch.float32), topk
    )
    w1_scale, w1_fp8, w1_dq = _quant_dequant_mxfp8_block(w1_bf16)
    w2_scale, w2_fp8, w2_dq = _quant_dequant_mxfp8_block(w2_bf16)

    # Verify that scales are non-trivial and vary across blocks and experts
    assert not torch.all(w1_scale == 127), "scales must not be default/trivial 1.0"
    assert (
        len(torch.unique(w1_scale)) >= 5
    ), "scales must vary across experts and blocks"

    b1 = (
        create_random_cpu_tensor(
            (num_experts, 2 * intermediate_size), torch.float32, std=0.005
        )
        if with_bias
        else None
    )
    b2 = (
        create_random_cpu_tensor((num_experts, hidden_size), torch.float32, std=0.005)
        if with_bias
        else None
    )

    torch_output = torch_naive_moe_fp8_w8a16(
        a,
        w1_dq,
        w2_dq,
        topk_ids,
        topk_weight,
        topk,
        b1,
        b2,
    )
    if isinstance(scale_dtype, tuple):
        scale_dtype_w1, scale_dtype_w2 = scale_dtype
    else:
        scale_dtype_w1 = scale_dtype_w2 = scale_dtype
    w1_scale_xpu = w1_scale.to("xpu").view(scale_dtype_w1)
    w2_scale_xpu = w2_scale.to("xpu").view(scale_dtype_w2)

    extra_kwargs = {}
    if explicit_flag:
        extra_kwargs["use_fp8_w8a8"] = True
    if block_shape is not None:
        extra_kwargs["block_shape"] = block_shape

    sglang_output = fused_experts(
        a.to("xpu"),
        w1_fp8.to("xpu"),
        w2_fp8.to("xpu"),
        topk_weight.to("xpu"),
        topk_ids.to("xpu"),
        b1=b1.to("xpu") if b1 is not None else None,
        b2=b2.to("xpu") if b2 is not None else None,
        activation="silu",
        w1_scale=w1_scale_xpu,
        w2_scale=w2_scale_xpu,
        **extra_kwargs,
    )
    torch.testing.assert_close(
        torch_output, sglang_output.to("cpu"), rtol=5e-2, atol=2e-2
    )


@pytest.mark.parametrize(
    "rows_per_expert,scale_dtype",
    [
        ((0, 1, 2, 3, 4, 5, 7, 10), torch.uint8),
        ((4, 4, 4, 4, 4, 4, 4, 4), torch.float8_e8m0fnu),
    ],
)
def test_moe_grouped_mm_mxfp8_w8a16_heterogeneous_block_scales(
    rows_per_expert, scale_dtype
):
    """Stress-test MXFP8 grouped GEMM with heterogeneous UE8M0 scales that vary
    across experts, N columns, and K-blocks (avoiding trivial or all-1 scales)."""
    torch.manual_seed(43)
    torch.xpu.manual_seed_all(43)
    num_experts = len(rows_per_expert)
    gemm_n = gemm_k = 256
    num_k_blocks = gemm_k // 32
    total_rows = sum(rows_per_expert)

    activations = torch.randn((total_rows, gemm_k), dtype=torch.bfloat16)
    weights_fp8 = (
        torch.randn((num_experts, gemm_n, gemm_k), dtype=torch.float32)
        .clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX)
        .to(torch.float8_e4m3fn)
    )

    # Exponents strictly varying across (E, N, K_block) between 115 and 135 (2^-12 to 2^+8)
    e_idx = torch.arange(num_experts, dtype=torch.int32).view(-1, 1, 1)
    n_idx = torch.arange(gemm_n, dtype=torch.int32).view(1, -1, 1)
    k_idx = torch.arange(num_k_blocks, dtype=torch.int32).view(1, 1, -1)
    scales = ((e_idx * 7 + n_idx * 3 + k_idx * 5) % 21 + 115).to(torch.uint8)

    assert len(torch.unique(scales)) == 21
    assert scales.min().item() == 115 and scales.max().item() == 135

    # Exact dequantized reference
    weights_dq = torch.empty(num_experts, gemm_n, gemm_k, dtype=torch.bfloat16)
    for e in range(num_experts):
        for n in range(gemm_n):
            for kb in range(num_k_blocks):
                s_val = 2.0 ** (scales[e, n, kb].item() - 127)
                weights_dq[e, n, kb * 32 : (kb + 1) * 32] = (
                    weights_fp8[e, n, kb * 32 : (kb + 1) * 32].float() * s_val
                ).to(torch.bfloat16)

    reference_parts = []
    row_start = 0
    for expert_id, rows in enumerate(rows_per_expert):
        row_end = row_start + rows
        if rows:
            reference_parts.append(
                activations[row_start:row_end].float()
                @ weights_dq[expert_id].float().transpose(0, 1)
            )
        row_start = row_end
    reference = torch.cat(reference_parts, dim=0).to(torch.bfloat16)

    output = torch.empty((total_rows, gemm_n), device="xpu", dtype=torch.bfloat16)
    torch.ops.sgl_kernel.moe_grouped_mm_nt_xe20_w8a16(
        output,
        activations.to("xpu"),
        weights_fp8.to("xpu"),
        scales.to("xpu").view(scale_dtype),
        None,
        torch.tensor(rows_per_expert, device="xpu", dtype=torch.int32),
        num_experts,
    )
    actual = output.cpu().float()
    expected = reference.float()
    error = (actual - expected).abs()
    assert error.mean() <= expected.abs().mean() * 1e-2
    assert error.max() <= expected.abs().max() * 2e-2


def test_moe_grouped_mm_mxfp8_w8a16_subnormal_scale_byte0():
    """Verify that scale byte 0 decodes to 2^-127 (subnormal in IEEE 754 float32)
    and is not incorrectly flushed or mapped to zero."""
    torch.manual_seed(44)
    torch.xpu.manual_seed_all(44)
    num_experts = 8
    gemm_n = 128
    gemm_k_isolated = 64  # 2 blocks of 32

    # Part 1: Strictly isolate scale byte 0 with known inputs (all ones) and an
    # all-byte-0 scale tensor. If byte 0 is incorrectly mapped or flushed to zero,
    # the entire output would be 0.0 and fail this exact bit-level check.
    act_ones = torch.ones(
        (num_experts, gemm_k_isolated), device="xpu", dtype=torch.bfloat16
    )
    w_ones = torch.ones((num_experts, gemm_n, gemm_k_isolated), device="xpu").to(
        torch.float8_e4m3fn
    )
    scales_all_zero = torch.zeros(
        (num_experts, gemm_n, gemm_k_isolated // 32),
        device="xpu",
        dtype=torch.uint8,
    )
    rows_ones = torch.full((num_experts,), 1, device="xpu", dtype=torch.int32)
    out_isolated = torch.empty(
        (num_experts, gemm_n), device="xpu", dtype=torch.bfloat16
    )

    torch.ops.sgl_kernel.moe_grouped_mm_nt_xe20_w8a16(
        out_isolated,
        act_ones,
        w_ones,
        scales_all_zero,
        None,
        rows_ones,
        num_experts,
    )
    # gemm_k items of 1.0 * (2^-127) = gemm_k * 2^-127 = 64 * 2^-127 = 2^-121
    expected_isolated_val = gemm_k_isolated * (2.0**-127)
    expected_isolated = torch.full_like(out_isolated, expected_isolated_val)
    assert (
        out_isolated > 0.0
    ).all(), "Byte 0 scale must decode to 2^-127 and not be flushed to 0.0"
    torch.testing.assert_close(out_isolated, expected_isolated, rtol=0.0, atol=0.0)

    # Part 2: Boundary scales test across mixed blocks (byte 0, 1, 127, 130)
    gemm_k = 128  # 4 blocks of 32
    act = torch.randn(num_experts, gemm_k, dtype=torch.bfloat16) * 0.1
    weights_fp8 = (
        torch.randn((num_experts, gemm_n, gemm_k), dtype=torch.float32)
        .clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX)
        .to(torch.float8_e4m3fn)
    )

    # Scale tensor with boundary values including subnormal byte 0
    scales = torch.empty((num_experts, gemm_n, 4), dtype=torch.uint8)
    scales[:, :, 0] = 0  # subnormal 2^-127
    scales[:, :, 1] = 1  # min normal 2^-126
    scales[:, :, 2] = 127  # 1.0 (2^0)
    scales[:, :, 3] = 130  # 8.0 (2^3)

    weights_dq = torch.empty(num_experts, gemm_n, gemm_k, dtype=torch.bfloat16)
    for e in range(num_experts):
        for n in range(gemm_n):
            for kb in range(4):
                s_val = 2.0 ** (scales[e, n, kb].item() - 127)
                weights_dq[e, n, kb * 32 : (kb + 1) * 32] = (
                    weights_fp8[e, n, kb * 32 : (kb + 1) * 32].float() * s_val
                ).to(torch.bfloat16)

    reference = torch.cat(
        [
            act[e : e + 1].float() @ weights_dq[e].float().transpose(0, 1)
            for e in range(num_experts)
        ],
        dim=0,
    ).to(torch.bfloat16)

    output = torch.empty((num_experts, gemm_n), device="xpu", dtype=torch.bfloat16)
    torch.ops.sgl_kernel.moe_grouped_mm_nt_xe20_w8a16(
        output,
        act.to("xpu"),
        weights_fp8.to("xpu"),
        scales.to("xpu"),
        None,
        torch.full((num_experts,), 1, device="xpu", dtype=torch.int32),
        num_experts,
    )
    actual = output.cpu().float()
    expected = reference.float()
    error = (actual - expected).abs()
    assert error.mean() <= expected.abs().mean() * 1e-2
    assert error.max() <= expected.abs().max() * 2e-2


def test_moe_grouped_mm_w8a16_corner_values():
    """Verify numerical behavior for boundary/corner values across FP8 and MXFP8:
    1. MXFP8 scale 255 (0xff) decodes to NaN and propagates cleanly.
    2. MXFP8 scale 255 on one expert isolates to that expert without corrupting others.
    3. MXFP8 scale 254 (0xfe = 2^127) computes accurately without overflow/underflow.
    4. FP8 weight +/-0.0 both produce exact 0.0.
    5. FP8 weight max magnitude 448.0 computes accurately.
    6. FP8 weight subnormal (2^-9) computes accurately without being flushed to 0.
    7. FP8 weight NaN (0x7f) propagates to NaN in output.
    8. Standard FP8 scalar / block scale 0.0f and NaN produce exact 0.0 and NaN.
    """
    torch.manual_seed(42)
    torch.xpu.manual_seed_all(42)
    num_experts = 8
    gemm_n = 128
    gemm_k = 64
    rows = torch.full((num_experts,), 1, device="xpu", dtype=torch.int32)
    act_ones = torch.ones((num_experts, gemm_k), device="xpu", dtype=torch.bfloat16)
    w_ones = torch.ones((num_experts, gemm_n, gemm_k), device="xpu").to(
        torch.float8_e4m3fn
    )

    # 1. MXFP8 scale 255 (0xff -> NaN)
    scales_nan = torch.full(
        (num_experts, gemm_n, 2), 255, device="xpu", dtype=torch.uint8
    )
    out_nan = torch.empty((num_experts, gemm_n), device="xpu", dtype=torch.bfloat16)
    torch.ops.sgl_kernel.moe_grouped_mm_nt_xe20_w8a16(
        out_nan, act_ones, w_ones, scales_nan, None, rows, num_experts
    )
    assert torch.isnan(out_nan).all(), "MXFP8 scale 255 (0xff) must produce NaN"

    # 2. MXFP8 isolated NaN
    scales_iso = torch.full(
        (num_experts, gemm_n, 2), 127, device="xpu", dtype=torch.uint8
    )
    scales_iso[2, :, :] = 255
    out_iso = torch.empty((num_experts, gemm_n), device="xpu", dtype=torch.bfloat16)
    torch.ops.sgl_kernel.moe_grouped_mm_nt_xe20_w8a16(
        out_iso, act_ones, w_ones, scales_iso, None, rows, num_experts
    )
    assert torch.isnan(out_iso[2]).all(), "Expert 2 output must be NaN"
    assert (
        torch.isfinite(out_iso[:2]).all() and torch.isfinite(out_iso[3:]).all()
    ), "Other experts must remain finite and uncontaminated"

    # 3. MXFP8 scale 254 (0xfe = 2^127)
    act_small = torch.full(
        (num_experts, gemm_k), 2.0**-60, device="xpu", dtype=torch.bfloat16
    )
    w_small = torch.full((num_experts, gemm_n, gemm_k), 0.015625, device="xpu").to(
        torch.float8_e4m3fn
    )
    scales_254 = torch.full(
        (num_experts, gemm_n, 2), 254, device="xpu", dtype=torch.uint8
    )
    out_254 = torch.empty((num_experts, gemm_n), device="xpu", dtype=torch.bfloat16)
    torch.ops.sgl_kernel.moe_grouped_mm_nt_xe20_w8a16(
        out_254, act_small, w_small, scales_254, None, rows, num_experts
    )
    expected_254 = gemm_k * (2.0**-60) * 0.015625 * (2.0**127)  # 2^67
    assert torch.allclose(out_254, torch.full_like(out_254, expected_254), rtol=1e-2)

    # 4. FP8 weight +/-0.0, max magnitude 448.0, subnormal, NaN
    scales_127 = torch.full(
        (num_experts, gemm_n, 2), 127, device="xpu", dtype=torch.uint8
    )
    w_pos_zero = torch.zeros((num_experts, gemm_n, gemm_k), device="xpu").to(
        torch.float8_e4m3fn
    )
    w_neg_zero = torch.full(
        (num_experts, gemm_n, gemm_k), 0x80, device="xpu", dtype=torch.uint8
    ).view(torch.float8_e4m3fn)
    out_zero = torch.empty((num_experts, gemm_n), device="xpu", dtype=torch.bfloat16)

    torch.ops.sgl_kernel.moe_grouped_mm_nt_xe20_w8a16(
        out_zero, act_ones, w_pos_zero, scales_127, None, rows, num_experts
    )
    assert (out_zero == 0.0).all(), "+0.0 weight must yield exact 0.0"

    torch.ops.sgl_kernel.moe_grouped_mm_nt_xe20_w8a16(
        out_zero, act_ones, w_neg_zero, scales_127, None, rows, num_experts
    )
    assert (out_zero == 0.0).all(), "-0.0 weight must yield exact 0.0"

    w_max = torch.full((num_experts, gemm_n, gemm_k), 448.0, device="xpu").to(
        torch.float8_e4m3fn
    )
    out_test = torch.empty((num_experts, gemm_n), device="xpu", dtype=torch.bfloat16)
    torch.ops.sgl_kernel.moe_grouped_mm_nt_xe20_w8a16(
        out_test, act_ones, w_max, scales_127, None, rows, num_experts
    )
    assert torch.allclose(
        out_test, torch.full_like(out_test, 448.0 * gemm_k), rtol=1e-2
    )

    w_sub = torch.full((num_experts, gemm_n, gemm_k), 0.001953125, device="xpu").to(
        torch.float8_e4m3fn
    )
    torch.ops.sgl_kernel.moe_grouped_mm_nt_xe20_w8a16(
        out_test, act_ones, w_sub, scales_127, None, rows, num_experts
    )
    assert torch.allclose(
        out_test, torch.full_like(out_test, 0.001953125 * gemm_k), rtol=1e-2
    )

    w_nan = torch.full(
        (num_experts, gemm_n, gemm_k), 0x7F, device="xpu", dtype=torch.uint8
    ).view(torch.float8_e4m3fn)
    torch.ops.sgl_kernel.moe_grouped_mm_nt_xe20_w8a16(
        out_test, act_ones, w_nan, scales_127, None, rows, num_experts
    )
    assert torch.isnan(out_test).all(), "FP8 weight NaN must propagate to NaN"

    # 5. Standard FP8 (FP32 scalar and 128x128 block scales: 0.0f and NaN)
    scales_scalar_zero = torch.zeros(
        (num_experts, 1), device="xpu", dtype=torch.float32
    )
    torch.ops.sgl_kernel.moe_grouped_mm_nt_xe20_w8a16(
        out_test, act_ones, w_ones, scales_scalar_zero, None, rows, num_experts
    )
    assert (out_test == 0.0).all(), "Standard FP8 scalar scale 0.0f must produce 0.0"

    scales_scalar_nan = torch.full(
        (num_experts, 1), float("nan"), device="xpu", dtype=torch.float32
    )
    torch.ops.sgl_kernel.moe_grouped_mm_nt_xe20_w8a16(
        out_test, act_ones, w_ones, scales_scalar_nan, None, rows, num_experts
    )
    assert torch.isnan(out_test).all(), "Standard FP8 scalar scale NaN must produce NaN"

    # 128x128 block scales require gemm_k >= 128 and K % 128 == 0
    act128 = torch.ones((num_experts, 128), device="xpu", dtype=torch.bfloat16)
    w128 = torch.ones((num_experts, gemm_n, 128), device="xpu").to(torch.float8_e4m3fn)
    scales_block_zero = torch.zeros(
        (num_experts, (gemm_n + 127) // 128, 1), device="xpu", dtype=torch.float32
    )
    out128 = torch.empty((num_experts, gemm_n), device="xpu", dtype=torch.bfloat16)
    torch.ops.sgl_kernel.moe_grouped_mm_nt_xe20_w8a16(
        out128, act128, w128, scales_block_zero, None, rows, num_experts
    )
    assert (out128 == 0.0).all(), "Standard FP8 block scale 0.0f must produce 0.0"

    scales_block_nan = torch.full(
        (num_experts, (gemm_n + 127) // 128, 1),
        float("nan"),
        device="xpu",
        dtype=torch.float32,
    )
    torch.ops.sgl_kernel.moe_grouped_mm_nt_xe20_w8a16(
        out128, act128, w128, scales_block_nan, None, rows, num_experts
    )
    assert torch.isnan(out128).all(), "Standard FP8 block scale NaN must produce NaN"


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize(
    "gemm_n,gemm_k",
    [
        (320, 256),  # short K: 64x128 SG_N=16 with the half-tile N skip
        (256, 1056),  # long K: 64x256 SG_N=16 without an N tail
        (320, 1056),  # long K: 64x256 SG_N=16 with the N skip
    ],
)
def test_moe_grouped_mm_nt_xe20_w4a16_mxfp4_ragged_production_tiles(
    dtype, gemm_n, gemm_k
):
    """Reference-check all fmha-cri production large-M dispatch variants.

    The 64-row production tiles are selected from the mean row count, while
    each expert still has its own ragged tail.  This verifies both the
    tile-aligned A/B surfaces and the N-tail-skip variants against the
    dequantized MXFP4 reference without allocating full GPT-OSS weights.
    """
    rows_per_expert = [40, 0, 80]
    num_experts = len(rows_per_expert)
    total_m = sum(rows_per_expert)

    torch.manual_seed(17)
    torch.xpu.manual_seed_all(17)
    activations = create_random_xpu_tensor((total_m, gemm_k), dtype)
    weights_cpu = create_random_cpu_tensor((num_experts, gemm_n, gemm_k), dtype)
    packed_cpu, scales_cpu = _quantize_weights_mxfp4(weights_cpu)
    dequantized_cpu = _dequantize_weights_mxfp4(packed_cpu, scales_cpu, dtype=dtype)

    expected = torch.empty((total_m, gemm_n), dtype=dtype)
    row_start = 0
    for expert, row_count in enumerate(rows_per_expert):
        row_end = row_start + row_count
        if row_count:
            expected[row_start:row_end] = (
                activations[row_start:row_end].cpu().float()
                @ dequantized_cpu[expert].float().transpose(0, 1)
            ).to(dtype)
        row_start = row_end

    actual = torch.empty((total_m, gemm_n), dtype=dtype, device="xpu")
    torch.ops.sgl_kernel.moe_grouped_mm_nt_xe20_w4a16(
        actual,
        activations,
        packed_cpu.to("xpu"),
        scales_cpu.to("xpu"),
        None,
        None,
        torch.tensor(rows_per_expert, dtype=torch.int32, device="xpu"),
        num_experts,
        False,
        MXFP4_BLOCK_SIZE,
    )

    torch.testing.assert_close(actual.cpu(), expected, rtol=1e-1, atol=1e-2)


@pytest.mark.skipif(
    not utils.is_xe2_device(), reason="Layout-B and XPU Graph tests require Xe2"
)
def test_moe_weight_plan_prepares_mxfp8_for_xpu_graph():
    from sgl_kernel import get_moe_weight_plan

    torch.manual_seed(304)
    e_dim, num_tokens, hidden, inter = 4, 8, 128, 128

    def mxfp8_weights():
        w1 = torch.randn((e_dim, 2 * inter, hidden), device="xpu").to(
            torch.float8_e4m3fn
        )
        w2 = torch.randn((e_dim, hidden, inter), device="xpu").to(torch.float8_e4m3fn)
        s1 = torch.randint(
            120, 128, (e_dim, 2 * inter, hidden // 32), dtype=torch.uint8, device="xpu"
        )
        s2 = torch.randint(
            120, 128, (e_dim, hidden, inter // 32), dtype=torch.uint8, device="xpu"
        )
        return (w1, w2), (s1, s2)

    x = torch.randn((num_tokens, hidden), dtype=torch.bfloat16, device="xpu") * 0.2
    scores = torch.softmax(torch.randn((num_tokens, e_dim), device="xpu"), dim=-1)
    topk_w, topk_i = torch.topk(scores, 2, dim=-1)

    def run(weights, scales):
        return fused_experts(
            x,
            *weights,
            topk_w,
            topk_i,
            use_fp8_w8a8=True,
            w1_scale=scales[0],
            w2_scale=scales[1],
        )

    # Warm up the kernels on unrelated weights so only the plan form prepares these.
    run(*mxfp8_weights())
    weights, scales = mxfp8_weights()
    plan = get_moe_weight_plan("mxfp8", weights, scales)
    weights, scales = prepare_moe_weights(plan, weights, scales)
    assert weights[0].stride(1) == 1 and weights[1].stride(1) == 1

    out = torch.empty_like(x)
    graph = torch.xpu.XPUGraph()
    torch.xpu.synchronize()
    with torch.xpu.graph(graph):
        out.copy_(run(weights, scales))
    graph.replay()
    torch.xpu.synchronize()
    torch.testing.assert_close(out, run(weights, scales), rtol=0, atol=0)


@pytest.mark.skipif(
    not utils.is_xe2_device(), reason="Layout-B and XPU Graph tests require Xe2"
)
def test_layout_b_square_matrix_non_mutation_and_xpu_graph():
    """Verify square (N == K) Layout-B disambiguation, in-place upgrade without memory leak,
    GPT-OSS block-split BF16 fusion, and XPU Graph capture/replay."""
    torch.manual_seed(303)
    torch.xpu.manual_seed_all(303)

    # 1. Square matrix (N == K == 128): legacy K-major vs Layout-B N-major must produce identical results
    #    when passed directly to C++ op.
    e_sq, n_sq, k_sq = 5, 128, 128
    act = torch.randn((15, k_sq), dtype=torch.bfloat16, device="xpu") * 0.2
    w_legacy = (
        torch.randn((e_sq, n_sq, k_sq), dtype=torch.float32, device="xpu") * 2.0
    ).to(torch.float8_e4m3fn)
    orig_shape = tuple(w_legacy.shape)
    orig_stride = tuple(w_legacy.stride())
    orig_ptr = w_legacy.data_ptr()
    scales = torch.full((e_sq, 1), 0.125, dtype=torch.float32, device="xpu")
    rows = torch.full((e_sq,), 3, dtype=torch.int32, device="xpu")

    w_col = w_legacy.transpose(1, 2).contiguous().transpose(1, 2)
    assert w_col.shape == (e_sq, n_sq, k_sq)
    assert w_col.stride(1) == 1 and w_legacy.stride(2) == 1

    out_legacy = torch.empty((15, n_sq), dtype=torch.bfloat16, device="xpu")
    out_col = torch.empty((15, n_sq), dtype=torch.bfloat16, device="xpu")
    torch.ops.sgl_kernel.moe_grouped_mm_nt_xe20_w8a16(
        out_legacy, act, w_legacy, scales, None, rows, e_sq
    )
    torch.ops.sgl_kernel.moe_grouped_mm_nt_xe20_w8a16(
        out_col, act, w_col, scales, None, rows, e_sq
    )
    assert tuple(w_legacy.shape) == orig_shape
    assert tuple(w_legacy.stride()) == orig_stride
    assert w_legacy.data_ptr() == orig_ptr
    torch.testing.assert_close(out_legacy, out_col, rtol=0, atol=0)

    # 2. fused_experts with legacy [E, N, K] weights: in-place upgrade + XPU Graph capture & replay.
    num_tokens, topk, hidden, inter = 8, 2, 128, 128
    x = torch.randn((num_tokens, hidden), dtype=torch.bfloat16, device="xpu") * 0.2
    w1_fp8 = torch.randn(
        (e_sq, 2 * inter, hidden), dtype=torch.float32, device="xpu"
    ).to(torch.float8_e4m3fn)
    w2_fp8 = torch.randn((e_sq, hidden, inter), dtype=torch.float32, device="xpu").to(
        torch.float8_e4m3fn
    )
    s1 = torch.randint(
        120, 128, (e_sq, 2 * inter, hidden // 32), dtype=torch.uint8, device="xpu"
    )
    s2 = torch.randint(
        120, 128, (e_sq, hidden, inter // 32), dtype=torch.uint8, device="xpu"
    )
    scores = torch.softmax(
        torch.randn((num_tokens, e_sq), dtype=torch.float32, device="xpu"), dim=-1
    )
    topk_w, topk_i = torch.topk(scores, topk, dim=-1)

    eager_ref = fused_experts(
        x, w1_fp8, w2_fp8, topk_w, topk_i, use_fp8_w8a8=True, w1_scale=s1, w2_scale=s2
    ).clone()
    assert w1_fp8.shape == (e_sq, 2 * inter, hidden)
    assert w1_fp8.stride(1) == 1 and w2_fp8.stride(1) == 1

    # Capture XPU Graph after warmup and replay with fresh input values.
    static_x = x.clone()
    static_out = torch.empty_like(static_x)
    g = torch.xpu.XPUGraph()
    torch.xpu.synchronize()
    with torch.xpu.graph(g):
        static_out.copy_(
            fused_experts(
                static_x,
                w1_fp8,
                w2_fp8,
                topk_w,
                topk_i,
                use_fp8_w8a8=True,
                w1_scale=s1,
                w2_scale=s2,
            )
        )
    new_x = torch.randn_like(static_x) * 0.2
    static_x.copy_(new_x)
    g.replay()
    torch.xpu.synchronize()
    expected_new = fused_experts(
        new_x,
        w1_fp8,
        w2_fp8,
        topk_w,
        topk_i,
        use_fp8_w8a8=True,
        w1_scale=s1,
        w2_scale=s2,
    )
    torch.testing.assert_close(static_out, expected_new, rtol=0, atol=0)

    # 3. GPT-OSS BF16 block-split Layout-B fused kernel with interleaved bias.
    alpha, limit = 1.702, 7.0
    w1_bf16 = (
        torch.randn((e_sq, 2 * inter, hidden), dtype=torch.bfloat16, device="xpu") * 0.1
    )
    w2_bf16 = (
        torch.randn((e_sq, hidden, inter), dtype=torch.bfloat16, device="xpu") * 0.1
    )
    b1_bf16 = torch.randn((e_sq, 2 * inter), dtype=torch.float32, device="xpu") * 0.05
    b2_bf16 = torch.randn((e_sq, hidden), dtype=torch.float32, device="xpu") * 0.05
    w1_gpt_prep = torch.nn.Parameter(w1_bf16.clone(), requires_grad=False)
    w2_gpt_prep = torch.nn.Parameter(w2_bf16.clone(), requires_grad=False)
    prepare_moe_weights(
        w1_gpt_prep,
        w2_gpt_prep,
        b1=b1_bf16,
        b2=b2_bf16,
        gemm1_alpha=alpha,
        gemm1_limit=limit,
    )
    out_gpt_legacy = fused_experts(
        x,
        w1_bf16,
        w2_bf16,
        topk_w,
        topk_i,
        b1=b1_bf16,
        b2=b2_bf16,
        gemm1_alpha=alpha,
        gemm1_limit=limit,
    )
    out_gpt_prep = fused_experts(
        x,
        w1_gpt_prep,
        w2_gpt_prep,
        topk_w,
        topk_i,
        b1=b1_bf16,
        b2=b2_bf16,
        gemm1_alpha=alpha,
        gemm1_limit=limit,
    )
    torch.testing.assert_close(out_gpt_prep, out_gpt_legacy, rtol=0, atol=0)


def _dequant_general_block_fp32(
    w_q: torch.Tensor,
    scale: torch.Tensor,
    block_n: int,
    block_k: int,
) -> torch.Tensor:
    _, n_dim, k_dim = w_q.shape
    s_exp = (
        scale.float()
        .repeat_interleave(block_n, dim=1)[:, :n_dim, :]
        .repeat_interleave(block_k, dim=2)[:, :, :k_dim]
    )
    return (w_q.float() * s_exp).to(torch.bfloat16)


def _reference_moe_general(
    x: torch.Tensor,
    w1_bf16: torch.Tensor,
    w2_bf16: torch.Tensor,
    topk_w: torch.Tensor,
    topk_i: torch.Tensor,
    activation: str = "silu",
    swiglu_limit: Optional[float] = None,
) -> torch.Tensor:
    out = torch.zeros_like(x, dtype=torch.float32)
    inter = w2_bf16.shape[2]
    num_experts = w1_bf16.shape[0]
    for slot in range(topk_i.shape[1]):
        for exp_id in range(num_experts):
            mask = topk_i[:, slot] == exp_id
            if not mask.any():
                continue
            gu = x[mask].float() @ w1_bf16[exp_id].float().t()
            gate, up = gu[:, :inter], gu[:, inter:]
            if activation == "silu" and swiglu_limit is not None:
                gate_c = gate.clamp(max=swiglu_limit).to(torch.bfloat16).float()
                up_c = (
                    up.clamp(min=-swiglu_limit, max=swiglu_limit)
                    .to(torch.bfloat16)
                    .float()
                )
                act = (F.silu(gate_c) * up_c).to(torch.bfloat16).float()
            elif activation == "silu":
                act = (F.silu(gate) * up).to(torch.bfloat16).float()
            elif activation in ("gelu", "gelu_tanh"):
                act = (F.gelu(gate, approximate="tanh") * up).to(torch.bfloat16).float()
            elif activation == "gelu_erf":
                act = (F.gelu(gate, approximate="none") * up).to(torch.bfloat16).float()
            else:
                raise ValueError(activation)
            down = act @ w2_bf16[exp_id].float().t()
            out[mask] += down * topk_w[mask, slot : slot + 1]
    return out.to(torch.bfloat16)


@pytest.mark.skipif(
    not utils.is_xe2_device(), reason="W8A16 general scale tests require Xe2"
)
@pytest.mark.parametrize(
    "hidden,inter,w1_block,w2_block",
    [
        (288, 160, [32, 32], [32, 32]),
        (256, 192, [64, 128], [128, 64]),
        (256, 96, [32, 128], [128, 32]),
        (256, 128, [1, 64], [1, 64]),
    ],
)
@pytest.mark.parametrize("num_tokens", [19, 48, 192, 384])
def test_fused_experts_general_block_and_channel_scales(
    hidden, inter, w1_block, w2_block, num_tokens
):
    torch.manual_seed(517)
    torch.xpu.manual_seed_all(517)
    num_experts, topk = 6, 2
    x = torch.randn((num_tokens, hidden), dtype=torch.bfloat16, device="xpu") * 0.3
    scores = torch.softmax(
        torch.randn((num_tokens, num_experts), dtype=torch.float32, device="xpu"),
        dim=-1,
    )
    topk_w, topk_i = torch.topk(scores, topk, dim=-1)

    w1_fp8 = (torch.randn((num_experts, 2 * inter, hidden), device="xpu") * 2.0).to(
        torch.float8_e4m3fn
    )
    w2_fp8 = (torch.randn((num_experts, hidden, inter), device="xpu") * 2.0).to(
        torch.float8_e4m3fn
    )
    for scale_dt in (torch.float32, torch.bfloat16):
        s1 = (
            torch.rand(
                (
                    num_experts,
                    (2 * inter + w1_block[0] - 1) // w1_block[0],
                    hidden // w1_block[1],
                ),
                dtype=torch.float32,
                device="xpu",
            )
            * 0.08
            + 0.02
        ).to(scale_dt)
        s2 = (
            torch.rand(
                (
                    num_experts,
                    (hidden + w2_block[0] - 1) // w2_block[0],
                    inter // w2_block[1],
                ),
                dtype=torch.float32,
                device="xpu",
            )
            * 0.08
            + 0.02
        ).to(scale_dt)

        out = fused_experts(
            x,
            w1_fp8.clone(),
            w2_fp8.clone(),
            topk_w,
            topk_i,
            use_fp8_w8a8=True,
            w1_scale=s1,
            w2_scale=s2,
            block_shape=w1_block,
            w2_block_shape=w2_block,
        )
        ref = _reference_moe_general(
            x,
            _dequant_general_block_fp32(w1_fp8, s1, w1_block[0], w1_block[1]),
            _dequant_general_block_fp32(w2_fp8, s2, w2_block[0], w2_block[1]),
            topk_w,
            topk_i,
        )
        torch.testing.assert_close(
            out, ref, rtol=_XE2_MOE_BF16_RTOL, atol=_XE2_MOE_BF16_ATOL
        )

    # Verify Per-Channel FP8 ([E, N] 2D and [E, N, 1] 3D) and BF16 scales
    for scale_dt in (torch.float32, torch.bfloat16):
        sc1_2d = (
            torch.rand((num_experts, 2 * inter), dtype=torch.float32, device="xpu")
            * 0.08
            + 0.02
        ).to(scale_dt)
        sc2_2d = (
            torch.rand((num_experts, hidden), dtype=torch.float32, device="xpu") * 0.08
            + 0.02
        ).to(scale_dt)
        ref_ch = _reference_moe_general(
            x,
            (w1_fp8.float() * sc1_2d.float().unsqueeze(-1)).to(torch.bfloat16),
            (w2_fp8.float() * sc2_2d.float().unsqueeze(-1)).to(torch.bfloat16),
            topk_w,
            topk_i,
        )
        for sc1, sc2 in (
            (sc1_2d, sc2_2d),
            (sc1_2d.unsqueeze(-1), sc2_2d.unsqueeze(-1)),
        ):
            out_ch = fused_experts(
                x,
                w1_fp8.clone(),
                w2_fp8.clone(),
                topk_w,
                topk_i,
                use_fp8_w8a8=True,
                w1_scale=sc1,
                w2_scale=sc2,
            )
            torch.testing.assert_close(
                out_ch, ref_ch, rtol=_XE2_MOE_BF16_RTOL, atol=_XE2_MOE_BF16_ATOL
            )


@pytest.mark.skipif(
    not utils.is_xe2_device(), reason="W8A16 activation tests require Xe2"
)
def test_fused_experts_gelu_erf_and_arbitrary_swiglu_limit():
    torch.manual_seed(619)
    torch.xpu.manual_seed_all(619)
    num_experts, num_tokens, topk, hidden, inter = 4, 24, 2, 128, 128
    x = torch.randn((num_tokens, hidden), dtype=torch.bfloat16, device="xpu") * 0.45
    scores = torch.softmax(
        torch.randn((num_tokens, num_experts), dtype=torch.float32, device="xpu"),
        dim=-1,
    )
    topk_w, topk_i = torch.topk(scores, topk, dim=-1)

    w1_fp8 = (torch.randn((num_experts, 2 * inter, hidden), device="xpu") * 1.5).to(
        torch.float8_e4m3fn
    )
    w2_fp8 = (torch.randn((num_experts, hidden, inter), device="xpu") * 1.5).to(
        torch.float8_e4m3fn
    )
    s1 = torch.full((num_experts, 1), 0.125, dtype=torch.float32, device="xpu")
    s2 = torch.full((num_experts, 1), 0.125, dtype=torch.float32, device="xpu")
    w1_bf16 = (w1_fp8.float() * 0.125).to(torch.bfloat16)
    w2_bf16 = (w2_fp8.float() * 0.125).to(torch.bfloat16)

    ref_erf = _reference_moe_general(
        x, w1_bf16, w2_bf16, topk_w, topk_i, activation="gelu_erf"
    )
    ref_tanh = _reference_moe_general(
        x, w1_bf16, w2_bf16, topk_w, topk_i, activation="gelu_tanh"
    )
    assert (ref_erf.float() - ref_tanh.float()).abs().max().item() > 3e-3
    out_fp8_erf = fused_experts(
        x,
        w1_fp8,
        w2_fp8,
        topk_w,
        topk_i,
        activation="gelu_erf",
        use_fp8_w8a8=True,
        w1_scale=s1,
        w2_scale=s2,
    )
    out_fp8_tanh = fused_experts(
        x,
        w1_fp8,
        w2_fp8,
        topk_w,
        topk_i,
        activation="gelu_tanh",
        use_fp8_w8a8=True,
        w1_scale=s1,
        w2_scale=s2,
    )
    out_bf16_erf = fused_experts(
        x, w1_bf16, w2_bf16, topk_w, topk_i, activation="gelu_erf"
    )
    torch.testing.assert_close(
        out_fp8_erf, ref_erf, rtol=_XE2_MOE_BF16_RTOL, atol=_XE2_MOE_BF16_ATOL
    )
    torch.testing.assert_close(
        out_bf16_erf, ref_erf, rtol=_XE2_MOE_BF16_RTOL, atol=_XE2_MOE_BF16_ATOL
    )
    torch.testing.assert_close(
        out_fp8_tanh, ref_tanh, rtol=_XE2_MOE_BF16_RTOL, atol=_XE2_MOE_BF16_ATOL
    )

    for limit in (1.5, 5.0, 10.0, 14.5):
        ref_clamp = _reference_moe_general(
            x, w1_bf16, w2_bf16, topk_w, topk_i, activation="silu", swiglu_limit=limit
        )
        out_fp8_clamp = fused_experts(
            x,
            w1_fp8,
            w2_fp8,
            topk_w,
            topk_i,
            activation="silu",
            use_fp8_w8a8=True,
            w1_scale=s1,
            w2_scale=s2,
            swiglu_limit=limit,
        )
        out_bf16_clamp = fused_experts(
            x,
            w1_bf16.clone(),
            w2_bf16.clone(),
            topk_w,
            topk_i,
            activation="silu",
            swiglu_limit=limit,
        )
        torch.testing.assert_close(
            out_fp8_clamp, ref_clamp, rtol=_XE2_MOE_BF16_RTOL, atol=_XE2_MOE_BF16_ATOL
        )
        torch.testing.assert_close(
            out_bf16_clamp, ref_clamp, rtol=_XE2_MOE_BF16_RTOL, atol=_XE2_MOE_BF16_ATOL
        )

    # Verify positional `no_combine` argument order is preserved (w2_block_shape appended at end)
    out_pos = fused_experts(
        x,
        w1_bf16.clone(),
        w2_bf16.clone(),
        topk_w,
        topk_i,
        None,
        None,
        False,
        "silu",
        False,
        False,
        False,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        False,  # positional no_combine
    )
    assert out_pos.shape == x.shape

    # Verify relaxed swiglu_limit != 10 remains restricted to Xe2 (Xe3 BF16 still enforces 10)
    from unittest.mock import patch

    import sgl_kernel.moe as moe_mod

    with patch.object(moe_mod, "_query_xpu_device_arch", return_value=(False, True)):
        with pytest.raises(AssertionError, match="swiglu_limit=10 on Xe3"):
            fused_experts(
                x,
                w1_bf16.clone(),
                w2_bf16.clone(),
                topk_w,
                topk_i,
                activation="silu",
                swiglu_limit=5.0,
            )


@pytest.mark.skipif(
    not utils.is_xe2_device(), reason="W8A16 extreme-scale tests require Xe2"
)
@pytest.mark.parametrize("avg_m", [1, 64])
def test_w8a16_general_block_and_channel_extreme_scales(avg_m):
    """Verify 3-regime range-safe fallback on general 2D block (64x64) and PerChannelN ([E, N], [E, N, 1]) across FP32/BF16 scales."""
    num_experts = 4
    total_m = num_experts * avg_m
    rows = torch.full((num_experts,), avg_m, dtype=torch.int32, device="xpu")
    a_ext = torch.zeros((total_m, 128), dtype=torch.bfloat16, device="xpu")
    a_ext[:, 0] = 2.0**126
    w_ext = torch.zeros((num_experts, 128, 128), dtype=torch.bfloat16, device="xpu")
    w_ext[:, :, 0] = 8.0
    w_ext_b = w_ext.to(torch.float8_e4m3fn).transpose(1, 2).contiguous().transpose(1, 2)
    expected_2048 = torch.full(
        (total_m, 128), 2048.0, dtype=torch.bfloat16, device="xpu"
    )
    for scale_dt in (torch.float32, torch.bfloat16):
        for scale_shape in (
            (num_experts, 2, 2),
            (num_experts, 1, 2),
            (num_experts, 128),
            (num_experts, 128, 1),
        ):
            s_ext = torch.full(scale_shape, 2.0**-118, dtype=scale_dt, device="xpu")
            out_ext = torch.empty((total_m, 128), dtype=torch.bfloat16, device="xpu")
            torch.ops.sgl_kernel.moe_grouped_mm_nt_xe20_w8a16(
                out_ext, a_ext, w_ext_b, s_ext, None, rows, num_experts
            )
            torch.testing.assert_close(out_ext, expected_2048, rtol=0, atol=0)

    # Cover N % 32 == 16 (N=80), s_n == 1 && s_k > 1 ([E, 1, 2]), and BF16 scalar scales
    # ([E, 1], [E, 2]) across both avg_m=1 (tile 0) and avg_m=64 (tile 2)
    n_80, k_128 = 80, 128
    a_80 = torch.randn((total_m, k_128), dtype=torch.bfloat16, device="xpu") * 0.25
    w_80 = (torch.randn((num_experts, n_80, k_128), device="xpu") * 2.0).to(
        torch.float8_e4m3fn
    )
    w_80_b = w_80.transpose(1, 2).contiguous().transpose(1, 2)
    for s_case, s_exp in (
        (
            (
                torch.rand((num_experts, 1, 2), dtype=torch.float32, device="xpu")
                * 0.08
                + 0.02
            ),
            lambda s: s.repeat_interleave(n_80, dim=1).repeat_interleave(64, dim=2),
        ),
        (
            (
                torch.rand((num_experts, 1), dtype=torch.float32, device="xpu") * 0.08
                + 0.02
            ).to(torch.bfloat16),
            lambda s: s.float().unsqueeze(-1),
        ),
        (
            (
                torch.rand((num_experts, 2), dtype=torch.float32, device="xpu") * 0.08
                + 0.02
            ).to(torch.bfloat16),
            lambda s: s.float().repeat_interleave(n_80 // 2, dim=1).unsqueeze(-1),
        ),
    ):
        out_80 = torch.empty((total_m, n_80), dtype=torch.bfloat16, device="xpu")
        torch.ops.sgl_kernel.moe_grouped_mm_nt_xe20_w8a16(
            out_80, a_80, w_80_b, s_case, None, rows, num_experts
        )
        w_80_dq = w_80.float() * s_exp(s_case)
        ref_80 = torch.cat(
            [
                a_80[e * avg_m : (e + 1) * avg_m].float() @ w_80_dq[e].t()
                for e in range(num_experts)
            ],
            dim=0,
        ).to(torch.bfloat16)
        torch.testing.assert_close(
            out_80, ref_80, rtol=_XE2_MOE_BF16_RTOL, atol=_XE2_MOE_BF16_ATOL
        )

    if avg_m == 1:
        # Verify relaxed N >= 64 && N % 16 == 0 precondition rejects N < 64 and N % 16 != 0
        for bad_n in (48, 68):
            w_bad = torch.zeros(
                (num_experts, bad_n, 128), dtype=torch.float8_e4m3fn, device="xpu"
            )
            s_bad = torch.ones((num_experts, 1), dtype=torch.float32, device="xpu")
            out_bad = torch.empty((total_m, bad_n), dtype=torch.bfloat16, device="xpu")
            with pytest.raises(RuntimeError, match="N >= 64 divisible by 16"):
                torch.ops.sgl_kernel.moe_grouped_mm_nt_xe20_w8a16(
                    out_bad, a_80, w_bad, s_bad, None, rows, num_experts
                )


@pytest.mark.skipif(
    not utils.is_xe2_device(), reason="W8A16 extreme-scale tests require Xe2"
)
@pytest.mark.parametrize("avg_m", [8, 128])
def test_w8a16_mixed_normal_and_extreme_scales_same_workgroup(avg_m):
    """Regression test for P0 subgroup divergence inside a single workgroup:
    mix normal scales and extreme (< 2^-53 and > 2^71) scales across adjacent
    16-column subgroups within the same 64/128-column workgroup N-tile."""
    torch.manual_seed(701 + avg_m)
    torch.xpu.manual_seed_all(701 + avg_m)
    num_experts, n_dim, k_dim = 2, 256, 256
    total_m = num_experts * avg_m
    rows = torch.full((num_experts,), avg_m, dtype=torch.int32, device="xpu")
    act = torch.randn((total_m, k_dim), dtype=torch.bfloat16, device="xpu") * 0.1
    w_fp8 = (torch.randn((num_experts, n_dim, k_dim), device="xpu") * 1.5).to(
        torch.float8_e4m3fn
    )

    # 1. MXFP8: subgroup 0 normal (127), subgroup 1 subnormal byte=0 (2^-127 < 2^-53),
    #    subgroup 2 tiny byte=64 (2^-63 < 2^-53), subgroup 3 normal (126).
    s_mxfp8 = torch.full(
        (num_experts, n_dim, k_dim // 32), 127, dtype=torch.uint8, device="xpu"
    )
    s_mxfp8[:, 16:32, :] = 0
    s_mxfp8[:, 32:48, 0::2] = 64
    s_mxfp8[:, 32:48, 1::2] = 127
    s_mxfp8[:, 48:64, :] = 126
    s_mxfp8[:, 64:80, :] = 0

    out_mx = torch.empty((total_m, n_dim), dtype=torch.bfloat16, device="xpu")
    torch.ops.sgl_kernel.moe_grouped_mm_nt_xe20_w8a16(
        out_mx, act, w_fp8, s_mxfp8, None, rows, num_experts
    )
    s_mx_f32 = torch.exp2(s_mxfp8.float() - 127.0).repeat_interleave(32, dim=2)
    ref_mx = torch.empty_like(out_mx)
    for e in range(num_experts):
        sl = slice(e * avg_m, (e + 1) * avg_m)
        w_dq = w_fp8[e].float() * s_mx_f32[e]
        ref_mx[sl] = (act[sl].float() @ w_dq.t()).to(torch.bfloat16)
    torch.testing.assert_close(
        out_mx, ref_mx, rtol=_XE2_MOE_BF16_RTOL, atol=_XE2_MOE_BF16_ATOL
    )

    # 2. 128x128 FP32 block scales: mix normal 0.125 with tiny 1e-22 (< 2^-53)
    #    and huge 2^74 (> 2^71) across K/N blocks.
    s_fp32 = torch.full(
        (num_experts, n_dim // 128, k_dim // 128),
        0.125,
        dtype=torch.float32,
        device="xpu",
    )
    s_fp32[:, 0, 1] = 1e-22
    s_fp32[:, 1, 0] = 1e-20
    out_f32 = torch.empty((total_m, n_dim), dtype=torch.bfloat16, device="xpu")
    torch.ops.sgl_kernel.moe_grouped_mm_nt_xe20_w8a16(
        out_f32, act, w_fp8, s_fp32, None, rows, num_experts
    )
    s_f32_exp = s_fp32.repeat_interleave(128, dim=1).repeat_interleave(128, dim=2)
    ref_f32 = torch.empty_like(out_f32)
    for e in range(num_experts):
        sl = slice(e * avg_m, (e + 1) * avg_m)
        w_dq = w_fp8[e].float() * s_f32_exp[e]
        ref_f32[sl] = (act[sl].float() @ w_dq.t()).to(torch.bfloat16)
    torch.testing.assert_close(
        out_f32, ref_f32, rtol=_XE2_MOE_BF16_RTOL, atol=_XE2_MOE_BF16_ATOL
    )

    # Huge scale (> 2^71) mixed with normal scale across K-blocks.
    act_tiny = act * (2.0**-74)
    s_huge = torch.full(
        (num_experts, n_dim // 128, k_dim // 128),
        1.0,
        dtype=torch.float32,
        device="xpu",
    )
    s_huge[:, 0, 1] = 2.0**74
    out_huge = torch.empty((total_m, n_dim), dtype=torch.bfloat16, device="xpu")
    torch.ops.sgl_kernel.moe_grouped_mm_nt_xe20_w8a16(
        out_huge, act_tiny, w_fp8, s_huge, None, rows, num_experts
    )
    s_huge_exp = s_huge.repeat_interleave(128, dim=1).repeat_interleave(128, dim=2)
    ref_huge = torch.empty_like(out_huge)
    for e in range(num_experts):
        sl = slice(e * avg_m, (e + 1) * avg_m)
        w_dq = w_fp8[e].float() * s_huge_exp[e]
        ref_huge[sl] = (act_tiny[sl].float() @ w_dq.t()).to(torch.bfloat16)
    torch.testing.assert_close(
        out_huge, ref_huge, rtol=_XE2_MOE_BF16_RTOL, atol=_XE2_MOE_BF16_ATOL
    )


@pytest.mark.skipif(
    not utils.is_xe2_device(), reason="Xe2 guard-rail tests require Xe2"
)
def test_moe_guard_rails_and_parameter_wrapping():
    """Verify guard assertions (#2, #3, #4, #6, #8) and nn.Parameter wrapping."""
    torch.manual_seed(733)
    torch.xpu.manual_seed_all(733)
    e_dim, hidden, inter = 4, 128, 64
    x = torch.randn((8, hidden), dtype=torch.bfloat16, device="xpu") * 0.2
    topk_w = torch.full((8, 2), 0.5, dtype=torch.float32, device="xpu")
    topk_i = torch.zeros((8, 2), dtype=torch.int32, device="xpu")

    w1_fp8 = torch.zeros(
        (e_dim, 2 * inter, hidden), dtype=torch.float8_e4m3fn, device="xpu"
    )
    w2_fp8 = torch.zeros(
        (e_dim, hidden, inter), dtype=torch.float8_e4m3fn, device="xpu"
    )
    s1 = torch.ones((e_dim, 1), dtype=torch.float32, device="xpu")
    s2 = torch.ones((e_dim, 1), dtype=torch.float32, device="xpu")

    from unittest.mock import patch

    import sgl_kernel.moe as moe_mod

    # #3: Both load-time prepare_moe_weights and legacy lazy fused_experts upgrade produce
    # identical canonical Layout-B (including across fresh nn.Parameter re-wrapping, zero Python attributes)
    w1_bf16 = (
        torch.randn((e_dim, 2 * inter, hidden), dtype=torch.bfloat16, device="xpu")
        * 0.1
    )
    w2_bf16 = (
        torch.randn((e_dim, hidden, inter), dtype=torch.bfloat16, device="xpu") * 0.1
    )
    b1 = torch.randn((e_dim, 2 * inter), dtype=torch.float32, device="xpu") * 0.05
    b2 = torch.randn((e_dim, hidden), dtype=torch.float32, device="xpu") * 0.05
    w1_lazy = w1_bf16.clone()
    w2_lazy = w2_bf16.clone()
    ref_gpt = fused_experts(
        x,
        w1_lazy,
        w2_lazy,
        topk_w,
        topk_i,
        b1=b1,
        b2=b2,
        gemm1_alpha=1.702,
        gemm1_limit=7.0,
    )
    w1_prep = torch.nn.Parameter(w1_bf16.clone(), requires_grad=False)
    w2_prep = torch.nn.Parameter(w2_bf16.clone(), requires_grad=False)
    prepare_moe_weights(
        w1_prep,
        w2_prep,
        b1=b1,
        b2=b2,
        gemm1_alpha=1.702,
        gemm1_limit=7.0,
    )
    # Even if re-wrapped in a brand-new nn.Parameter (dropping all Python attributes),
    # canonical Layout-B strides preserve full semantics with zero extra flags.
    w1_param = torch.nn.Parameter(w1_prep.detach(), requires_grad=False)
    w2_param = torch.nn.Parameter(w2_prep.detach(), requires_grad=False)
    out_param = fused_experts(
        x,
        w1_param,
        w2_param,
        topk_w,
        topk_i,
        b1=b1,
        b2=b2,
        gemm1_alpha=1.702,
        gemm1_limit=7.0,
    )
    torch.testing.assert_close(out_param, ref_gpt, rtol=0, atol=0)

    # #4: In-place layout upgrade reuses storage and eliminates duplicate cache
    w1_unwarmed = torch.randn(
        (e_dim, 2 * inter, hidden), dtype=torch.bfloat16, device="xpu"
    )
    w2_unwarmed = torch.randn(
        (e_dim, hidden, inter), dtype=torch.bfloat16, device="xpu"
    )
    orig_unwarmed_ptr = w1_unwarmed.data_ptr()
    out_buf = torch.empty_like(x)
    fused_experts(x, w1_unwarmed, w2_unwarmed, topk_w, topk_i)
    assert w1_unwarmed.stride(1) == 1 and w2_unwarmed.stride(1) == 1
    assert w1_unwarmed.data_ptr() == orig_unwarmed_ptr

    g_warm = torch.xpu.XPUGraph()
    torch.xpu.synchronize()
    seen_w1_ptrs = []
    orig_xe20_op = torch.ops.sgl_kernel.moe_grouped_mm_nt_xe20

    def spy_xe20(output, activations, weights, *args, **kwargs):
        seen_w1_ptrs.append(weights.data_ptr())
        return orig_xe20_op(output, activations, weights, *args, **kwargs)

    with patch.object(
        torch.ops.sgl_kernel, "moe_grouped_mm_nt_xe20", side_effect=spy_xe20
    ):
        with torch.xpu.graph(g_warm):
            out_buf.copy_(fused_experts(x, w1_unwarmed, w2_unwarmed, topk_w, topk_i))
    assert seen_w1_ptrs[0] == orig_unwarmed_ptr

    # Un-warmed graph capture fails fast instead of locking weight copies into graph private pool
    w_capture = torch.randn(w1_bf16.shape, dtype=w1_bf16.dtype, device=w1_bf16.device)
    orig_c_ptr = w_capture.data_ptr()
    g_unwarmed = torch.xpu.XPUGraph()
    torch.xpu.synchronize()
    with pytest.raises(RuntimeError, match="before XPU Graph capture"):
        with torch.xpu.graph(g_unwarmed):
            out_buf.copy_(fused_experts(x, w_capture, w2_unwarmed, topk_w, topk_i))
    assert w_capture.data_ptr() == orig_c_ptr and w_capture.is_contiguous()

    # Xe2 prepare_moe_weights on int4 is a no-op (never converts packed 4-bit weights to Layout-B)
    w1_int4_dummy = torch.randint(
        -128, 127, (e_dim, 2 * inter, hidden // 2), dtype=torch.int8, device="xpu"
    )
    w2_int4_dummy = torch.randint(
        -128, 127, (e_dim, hidden, inter // 2), dtype=torch.int8, device="xpu"
    )
    prepare_moe_weights(w1_int4_dummy, w2_int4_dummy, use_int4_w4a16=True)
    assert w1_int4_dummy.is_contiguous() and w2_int4_dummy.is_contiguous()

    # #6: BF16 path also enforces activation / swiglu_limit / gemm1_alpha mutual exclusion
    with pytest.raises(AssertionError, match="cannot be combined with"):
        fused_experts(
            x,
            w1_bf16,
            w2_bf16,
            topk_w,
            topk_i,
            activation="gelu_erf",
            swiglu_limit=5.0,
        )
    with pytest.raises(AssertionError, match="cannot be combined with swiglu_limit"):
        fused_experts(
            x,
            w1_bf16,
            w2_bf16,
            topk_w,
            topk_i,
            gemm1_alpha=1.702,
            gemm1_limit=7.0,
            swiglu_limit=5.0,
        )
    with pytest.raises(AssertionError, match="swiglu_limit > 0"):
        fused_experts(x, w1_bf16, w2_bf16, topk_w, topk_i, swiglu_limit=0.0)

    # #8: Unaligned ld_b strided Layout-B view is rejected by C++ kernel
    raw_bad = torch.empty(
        (e_dim, hidden, 2 * inter + 4), dtype=torch.float8_e4m3fn, device="xpu"
    )
    w1_bad_pitch = raw_bad[:, :, : 2 * inter].transpose(
        1, 2
    )  # stride(1)==1, ld_b = 132 (% 16 != 0)
    out_bad = torch.empty((8, 2 * inter), dtype=torch.bfloat16, device="xpu")
    rows = torch.full((e_dim,), 2, dtype=torch.int32, device="xpu")
    with pytest.raises(RuntimeError, match="16-byte pitch alignment"):
        torch.ops.sgl_kernel.moe_grouped_mm_nt_xe20_w8a16(
            out_bad, x, w1_bad_pitch, s1, None, rows, e_dim
        )

    # Corner 1: BF16 fused gated path with inter=48 (N=96, N % 64 != 0) runs safely via unfused 64B-aligned fallback
    w1_bf16_48 = (
        torch.randn((e_dim, 2 * 48, hidden), dtype=torch.bfloat16, device="xpu") * 0.1
    )
    w2_bf16_48 = (
        torch.randn((e_dim, hidden, 48), dtype=torch.bfloat16, device="xpu") * 0.1
    )
    ref_bf16_48 = _reference_moe_general(
        x, w1_bf16_48.clone(), w2_bf16_48.clone(), topk_w, topk_i
    )
    out_bf16_48 = fused_experts(x, w1_bf16_48, w2_bf16_48, topk_w, topk_i)
    torch.testing.assert_close(
        out_bf16_48, ref_bf16_48, rtol=_XE2_MOE_BF16_RTOL, atol=_XE2_MOE_BF16_ATOL
    )

    # Corner 1b: GPT-OSS with bias and N % 64 != 0 (inter=48) matches exact FP32 GPT-OSS reference
    w1_gpt_48 = (
        torch.randn((e_dim, 2 * 48, hidden), dtype=torch.bfloat16, device="xpu") * 0.1
    )
    w2_gpt_48 = (
        torch.randn((e_dim, hidden, 48), dtype=torch.bfloat16, device="xpu") * 0.1
    )
    b1_48 = torch.randn((e_dim, 2 * 48), dtype=torch.float32, device="xpu") * 0.05
    b2_48 = torch.randn((e_dim, hidden), dtype=torch.float32, device="xpu") * 0.05
    acc_48 = torch.zeros((x.shape[0], hidden), dtype=torch.float32, device="xpu")
    for slot in range(topk_i.shape[1]):
        for e in range(e_dim):
            mask = topk_i[:, slot] == e
            if not mask.any():
                continue
            g1 = x[mask].float() @ w1_gpt_48[e].float().t() + b1_48[e]
            gate = g1[:, 0::2].clamp(max=7.0)
            up = g1[:, 1::2].clamp(-7.0, 7.0)
            act_48 = (
                (gate * torch.sigmoid(1.702 * gate) * (up + 1.0))
                .to(torch.bfloat16)
                .float()
            )
            acc_48[mask] += (act_48 @ w2_gpt_48[e].float().t() + b2_48[e]) * topk_w[
                mask, slot : slot + 1
            ]
    ref_gpt_48 = acc_48.to(torch.bfloat16)

    w1_gpt_48_prep = torch.nn.Parameter(w1_gpt_48.clone(), requires_grad=False)
    w2_gpt_48_prep = torch.nn.Parameter(w2_gpt_48.clone(), requires_grad=False)
    prepare_moe_weights(
        w1_gpt_48_prep,
        w2_gpt_48_prep,
        b1=b1_48,
        b2=b2_48,
        gemm1_alpha=1.702,
        gemm1_limit=7.0,
    )
    out_gpt_48_lazy = fused_experts(
        x,
        w1_gpt_48,
        w2_gpt_48,
        topk_w,
        topk_i,
        b1=b1_48,
        b2=b2_48,
        gemm1_alpha=1.702,
        gemm1_limit=7.0,
    )
    out_gpt_48_prep = fused_experts(
        x,
        w1_gpt_48_prep,
        w2_gpt_48_prep,
        topk_w,
        topk_i,
        b1=b1_48,
        b2=b2_48,
        gemm1_alpha=1.702,
        gemm1_limit=7.0,
    )
    torch.testing.assert_close(
        out_gpt_48_lazy, ref_gpt_48, rtol=_XE2_MOE_BF16_RTOL, atol=_XE2_MOE_BF16_ATOL
    )
    torch.testing.assert_close(out_gpt_48_prep, out_gpt_48_lazy, rtol=0, atol=0)

    # FP8 prepare_moe_weights: no-op on Xe3, Layout-B in-place on Xe2
    w1_fp8_p = torch.nn.Parameter(w1_fp8.clone(), requires_grad=False)
    w2_fp8_p = torch.nn.Parameter(w2_fp8.clone(), requires_grad=False)
    orig_fp8_ptr = w1_fp8_p.data_ptr()
    with patch.object(moe_mod, "_query_xpu_device_arch", return_value=(False, True)):
        prepare_moe_weights(
            w1_fp8_p, w2_fp8_p, use_fp8_w8a8=True, w1_scale=s1, w2_scale=s2
        )
        assert w1_fp8_p.is_contiguous() and w1_fp8_p.data_ptr() == orig_fp8_ptr
    prepare_moe_weights(w1_fp8_p, w2_fp8_p, use_fp8_w8a8=True, w1_scale=s1, w2_scale=s2)
    assert w1_fp8_p.stride(1) == 1 and w1_fp8_p.data_ptr() == orig_fp8_ptr

    # SO-6: 64-bit expert_stride_b / expert_stride_s must not wrap past 2^31
    wide_stride = (1 << 31) + 128
    rows_e1 = torch.tensor([8], dtype=torch.int32, device=device)
    act_e1 = torch.randn(8, 128, dtype=torch.bfloat16, device=device)
    w_bf16_e1 = w1_bf16[:1].transpose(1, 2).contiguous().transpose(1, 2)
    w_bf16_wide = torch.as_strided(
        w_bf16_e1, w_bf16_e1.shape, (wide_stride, 1, w_bf16_e1.shape[1])
    )
    out_bf16_ref = torch.empty(
        (8, w_bf16_e1.shape[1]), dtype=torch.bfloat16, device=device
    )
    out_bf16_wide = torch.empty_like(out_bf16_ref)
    torch.ops.sgl_kernel.moe_grouped_mm_nt_xe20(
        out_bf16_ref, act_e1, w_bf16_e1, None, rows_e1, 1, 0, False
    )
    torch.ops.sgl_kernel.moe_grouped_mm_nt_xe20(
        out_bf16_wide, act_e1, w_bf16_wide, None, rows_e1, 1, 0, False
    )
    torch.testing.assert_close(out_bf16_wide, out_bf16_ref, rtol=0, atol=0)

    w_fp8_e1 = w1_fp8[:1].transpose(1, 2).contiguous().transpose(1, 2)
    w_fp8_wide = torch.as_strided(
        w_fp8_e1, w_fp8_e1.shape, (wide_stride, 1, w_fp8_e1.shape[1])
    )
    s_fp8_e1 = torch.full((1, 1, 1), 0.125, dtype=torch.float32, device=device)
    s_fp8_wide = torch.as_strided(s_fp8_e1, (1, 1, 1), (wide_stride, 1, 1))
    out_fp8_ref = torch.empty(
        (8, w_fp8_e1.shape[1]), dtype=torch.bfloat16, device=device
    )
    out_fp8_wide = torch.empty_like(out_fp8_ref)
    torch.ops.sgl_kernel.moe_grouped_mm_nt_xe20_w8a16(
        out_fp8_ref, act_e1, w_fp8_e1, s_fp8_e1, None, rows_e1, 1
    )
    torch.ops.sgl_kernel.moe_grouped_mm_nt_xe20_w8a16(
        out_fp8_wide, act_e1, w_fp8_wide, s_fp8_wide, None, rows_e1, 1
    )
    torch.testing.assert_close(out_fp8_wide, out_fp8_ref, rtol=0, atol=0)

    # SO-5: Xe2 24-bit 2D block-surface height limit (2^24 rows) must be rejected
    # on BF16 and W8A16 siblings (N=1, K=1 allocates only ~64 MiB total).
    over_rows = (1 << 24) + 1
    over_rows_t = torch.tensor([over_rows], dtype=torch.int32, device=device)
    over_bf16 = torch.empty((over_rows, 1), dtype=torch.bfloat16, device=device)
    with pytest.raises(RuntimeError, match="2\\^24"):
        torch.ops.sgl_kernel.moe_grouped_mm_nt_xe20(
            over_bf16, over_bf16, w_bf16_e1, None, over_rows_t, 1, 0, False
        )
    with pytest.raises(RuntimeError, match="2\\^24"):
        torch.ops.sgl_kernel.moe_grouped_mm_nt_xe20_w8a16(
            over_bf16, over_bf16, w_fp8_e1, s_fp8_e1, None, over_rows_t, 1
        )
    del over_bf16
    torch.xpu.empty_cache()

    # prepare_moe_weights normalizes non-contiguous FP8 scales at load time.
    s1_strided = torch.nn.Parameter(
        torch.ones((w1_fp8.shape[0] * 2, 1), dtype=torch.float32, device=device)[::2],
        requires_grad=False,
    )
    s2_strided = torch.nn.Parameter(
        torch.ones((w2_fp8.shape[0] * 2, 1), dtype=torch.float32, device=device)[::2],
        requires_grad=False,
    )
    assert not s1_strided.is_contiguous() and not s2_strided.is_contiguous()
    prepare_moe_weights(
        w1_fp8_p, w2_fp8_p, use_fp8_w8a8=True, w1_scale=s1_strided, w2_scale=s2_strided
    )
    assert s1_strided.is_contiguous() and s2_strided.is_contiguous()


# Derived tolerance for Xe2 BF16/W8A16 MoE outputs vs FP32 reference:
# BF16 has 7 mantissa bits (1 ULP = 2^-7 = 7.8125e-3); two chained GEMMs +
# intermediate BF16 rounding bound relative/absolute error within ~2 ULP (1.5e-2).
_XE2_MOE_BF16_RTOL = 2 * float(torch.finfo(torch.bfloat16).eps)  # 1.5625e-2
_XE2_MOE_BF16_ATOL = 2 * float(torch.finfo(torch.bfloat16).eps)


@pytest.mark.skipif(not utils.is_xe2_device(), reason="Xe2 Layout-B tests require Xe2")
def test_moe_layout_b_review_regressions_and_opaque_prepare():
    """Verify O(1/E) in-place set_(), alias safety, opaque Xe2/Xe3 prepare_moe_weights, 64B base check, contiguity, N=0/K=0 guards, extreme-scale unscaled fallback, and BF16 swiglu_limit=10."""
    from unittest.mock import patch

    import sgl_kernel.moe as moe_mod

    device = "xpu"
    torch.manual_seed(4242)
    torch.xpu.manual_seed_all(4242)

    # 1. P0-1 + Opaque prepare_moe_weights: exclusive-storage O(1/E) peak temp memory, storage preservation, idempotence, and Xe2<->Xe3 round-trip
    e_big, inter_big, hidden_big = 32, 256, 512  # w1 = 32 * 512 * 512 * 2B = 16 MiB
    w1_raw = (
        torch.randn(
            (e_big, 2 * inter_big, hidden_big), dtype=torch.bfloat16, device=device
        )
        * 0.1
    )
    w2_raw = (
        torch.randn((e_big, hidden_big, inter_big), dtype=torch.bfloat16, device=device)
        * 0.1
    )
    w1_ref_copy = w1_raw.clone()
    w2_ref_copy = w2_raw.clone()
    b1_big = (
        torch.randn((e_big, 2 * inter_big), dtype=torch.float32, device=device) * 0.05
    )
    b2_big = torch.randn((e_big, hidden_big), dtype=torch.float32, device=device) * 0.05
    x_big = torch.randn((8, hidden_big), dtype=torch.bfloat16, device=device)
    scores = torch.softmax(
        torch.randn((8, e_big), dtype=torch.float32, device=device), dim=-1
    )
    tw_big, ti_big = torch.topk(scores, 2, dim=-1)

    ref_gpt_big = fused_experts(
        x_big,
        w1_ref_copy.clone(),
        w2_ref_copy.clone(),
        tw_big,
        ti_big,
        b1=b1_big,
        b2=b2_big,
        gemm1_alpha=1.702,
        gemm1_limit=7.0,
    )

    w1_param = torch.nn.Parameter(w1_raw, requires_grad=False)
    w2_param = torch.nn.Parameter(w2_raw, requires_grad=False)
    del w1_raw, w2_raw  # Exclusive storage ownership (StorageImpl use_count == 1)
    b1_param = torch.nn.Parameter(b1_big.to(torch.bfloat16), requires_grad=False)
    b2_param = torch.nn.Parameter(b2_big.to(torch.bfloat16), requires_grad=False)
    orig_w1_ptr = w1_param.data_ptr()
    orig_w2_ptr = w2_param.data_ptr()

    # Cap chunk size to 2 experts (1 MiB) so peak delta is provably << sizeof(w1_param) (16 MiB)
    torch.xpu.synchronize()
    base_alloc = torch.xpu.memory_allocated()
    torch.xpu.reset_peak_memory_stats()
    with patch.object(moe_mod, "_MAX_INPLACE_TRANSPOSE_BYTES", 1 << 20):
        prepare_moe_weights(
            w1_param,
            w2_param,
            b1=b1_param,
            b2=b2_param,
            activation="silu",
            gemm1_alpha=1.702,
            gemm1_limit=7.0,
        )
    torch.xpu.synchronize()
    peak_delta = torch.xpu.max_memory_allocated() - base_alloc
    assert w1_param.data_ptr() == orig_w1_ptr and w2_param.data_ptr() == orig_w2_ptr
    assert w1_param.stride(1) == 1 and w2_param.stride(1) == 1
    assert b1_param.dtype == torch.float32 and b2_param.dtype == torch.float32
    assert peak_delta < (
        4 << 20
    ), f"Expected O(1/E) temp memory < 4 MiB, got {peak_delta}"

    # Calling prepare_moe_weights a second time must be 100% idempotent (must NOT double-deinterleave!)
    prepare_moe_weights(
        w1_param,
        w2_param,
        b1=b1_param,
        b2=b2_param,
        activation="silu",
        gemm1_alpha=1.702,
        gemm1_limit=7.0,
    )
    out_opaque = fused_experts(
        x_big,
        w1_param,
        w2_param,
        tw_big,
        ti_big,
        b1=b1_param,
        b2=b2_param,
        gemm1_alpha=1.702,
        gemm1_limit=7.0,
    )
    torch.testing.assert_close(
        out_opaque, ref_gpt_big, rtol=_XE2_MOE_BF16_RTOL, atol=_XE2_MOE_BF16_ATOL
    )

    # Xe3 prepare_moe_weights is a clean no-op (preserves origin/main Xe3 behavior
    # including ld_b-padded BF16 weights and uint8 MXFP4 scales untouched)
    with patch.object(moe_mod, "_query_xpu_device_arch", return_value=(False, True)):
        w1_xe3_ptr = w1_ref_copy.data_ptr()
        prepare_moe_weights(
            w1_ref_copy, w2_ref_copy, activation="silu", gemm1_alpha=1.702
        )
        assert w1_ref_copy.data_ptr() == w1_xe3_ptr and w1_ref_copy.is_contiguous()

        w1_mxfp4 = torch.randint(0, 255, (8, 128, 64), dtype=torch.uint8, device=device)
        w2_mxfp4 = torch.randint(0, 255, (8, 128, 32), dtype=torch.uint8, device=device)
        s1_e8m0 = torch.nn.Parameter(
            torch.full((8, 128, 4), 127, dtype=torch.uint8, device=device),
            requires_grad=False,
        )
        s2_e8m0 = torch.nn.Parameter(
            torch.full((8, 128, 2), 127, dtype=torch.uint8, device=device),
            requires_grad=False,
        )
        prepare_moe_weights(
            w1_mxfp4,
            w2_mxfp4,
            w1_scale=s1_e8m0,
            w2_scale=s2_e8m0,
            use_mxfp4_w4a16=True,
        )
        assert s1_e8m0.dtype == torch.uint8 and s2_e8m0.dtype == torch.uint8

    # 2. P1-4: 64B base-address alignment check in C++ & zero-regression odd BF16 shapes in fused_experts
    raw_unaligned = torch.empty(
        (8 * 128 * 128 + 16,), dtype=torch.float8_e4m3fn, device=device
    )
    w_bad_base = (
        raw_unaligned[16 : 16 + 8 * 128 * 128].view(8, 128, 128).transpose(1, 2)
    )
    out_tmp = torch.empty((8, 128), dtype=torch.bfloat16, device=device)
    rows_8 = torch.ones((8,), dtype=torch.int32, device=device)
    s_ones = torch.ones((8,), dtype=torch.float32, device=device)
    with pytest.raises(RuntimeError, match="64-byte base alignment"):
        torch.ops.sgl_kernel.moe_grouped_mm_nt_xe20_w8a16(
            out_tmp, x_big[:, :128].contiguous(), w_bad_base, s_ones, None, rows_8, 8
        )

    # Non-64-aligned BF16 shapes (24, 40, 56 — multiples of 8 BF16 = 16B) and unaligned slice auto-materialization
    for hidden_odd, inter_odd in ((24, 24), (40, 24)):
        x_odd = torch.randn((6, hidden_odd), dtype=torch.bfloat16, device=device)
        tw_odd, ti_odd = torch.topk(
            torch.softmax(
                torch.randn((6, 8), dtype=torch.float32, device=device), dim=-1
            ),
            2,
            dim=-1,
        )
        raw_bf16_slice = (
            torch.randn(
                (8 * 2 * inter_odd * hidden_odd + 8,),
                dtype=torch.bfloat16,
                device=device,
            )
            * 0.1
        )
        # Offset by 8 BF16 (16B, so % 64 != 0): fused_experts auto-materializes an aligned Layout-B buffer
        w1_t = raw_bf16_slice[8 : 8 + 8 * 2 * inter_odd * hidden_odd].view(
            8, 2 * inter_odd, hidden_odd
        )
        w2_t = (
            torch.randn((8, hidden_odd, inter_odd), dtype=torch.bfloat16, device=device)
            * 0.1
        )
        ref_odd = _reference_moe_general(
            x_odd, w1_t.clone(), w2_t.clone(), tw_odd, ti_odd
        )
        out_odd = fused_experts(x_odd, w1_t, w2_t, tw_odd, ti_odd)
        torch.testing.assert_close(
            out_odd, ref_odd, rtol=_XE2_MOE_BF16_RTOL, atol=_XE2_MOE_BF16_ATOL
        )

    # 3. P1-5: E == 1 with stride(0) == 0 (.expand)
    w_e1_base = (
        torch.randn((1, 128, 128), dtype=torch.bfloat16, device=device)
        .to(torch.float8_e4m3fn)
        .transpose(1, 2)
        .contiguous()
        .transpose(1, 2)
    )
    w_e1_exp = torch.as_strided(w_e1_base, (1, 128, 128), (0, 1, 128))
    assert (
        moe_mod._normalize_col_major_view(w_e1_exp, require_hw_alignment=True)
        is not None
    )
    s_e1_exp = torch.as_strided(
        torch.full((1, 1, 1), 0.25, dtype=torch.float32, device=device),
        (1, 1, 1),
        (0, 1, 1),
    )
    rows_e1 = torch.tensor([8], dtype=torch.int32, device=device)
    act_128 = torch.randn((8, 128), dtype=torch.bfloat16, device=device)
    out_e1_a = torch.empty((8, 128), dtype=torch.bfloat16, device=device)
    out_e1_b = torch.empty((8, 128), dtype=torch.bfloat16, device=device)
    torch.ops.sgl_kernel.moe_grouped_mm_nt_xe20_w8a16(
        out_e1_a, act_128, w_e1_base, s_e1_exp.contiguous(), None, rows_e1, 1
    )
    torch.ops.sgl_kernel.moe_grouped_mm_nt_xe20_w8a16(
        out_e1_b, act_128, w_e1_exp, s_e1_exp, None, rows_e1, 1
    )
    torch.testing.assert_close(out_e1_b, out_e1_a, rtol=0, atol=0)

    # 4. P2-1: N-major 3D weight_scales pass through fused_experts zero-copy (without .contiguous())
    w1_fp8 = torch.randn((8, 256, 256), dtype=torch.bfloat16, device=device).to(
        torch.float8_e4m3fn
    )
    w2_fp8 = torch.randn((8, 256, 128), dtype=torch.bfloat16, device=device).to(
        torch.float8_e4m3fn
    )
    s1_nmaj = (
        torch.rand((8, 2, 2), dtype=torch.float32, device=device)
        .transpose(1, 2)
        .contiguous()
        .transpose(1, 2)
    )
    s2_nmaj = (
        torch.rand((8, 1, 2), dtype=torch.float32, device=device)
        .contiguous()
        .transpose(1, 2)
    )  # [8, 2, 1] with stride(1)==1
    assert not s1_nmaj.is_contiguous() and s1_nmaj.stride(1) == 1
    seen_s_ptrs = []
    orig_w8a16 = torch.ops.sgl_kernel.moe_grouped_mm_nt_xe20_w8a16

    def spy_w8a16(output, activations, weights, weight_scales, *args, **kwargs):
        seen_s_ptrs.append(weight_scales.data_ptr())
        return orig_w8a16(output, activations, weights, weight_scales, *args, **kwargs)

    x_256 = torch.randn((8, 256), dtype=torch.bfloat16, device=device)
    with patch.object(
        torch.ops.sgl_kernel, "moe_grouped_mm_nt_xe20_w8a16", side_effect=spy_w8a16
    ):
        out_nmaj = fused_experts(
            x_256,
            w1_fp8,
            w2_fp8,
            (
                tw_odd[:8]
                if tw_odd.shape[0] >= 8
                else torch.full((8, 2), 0.5, device=device)
            ),
            torch.zeros((8, 2), dtype=torch.int32, device=device),
            use_fp8_w8a8=True,
            w1_scale=s1_nmaj,
            w2_scale=s2_nmaj,
            block_shape=[128, 128],
        )
    assert seen_s_ptrs[0] == s1_nmaj.data_ptr()
    out_kmaj = fused_experts(
        x_256,
        w1_fp8,
        w2_fp8,
        torch.full((8, 2), 0.5, device=device),
        torch.zeros((8, 2), dtype=torch.int32, device=device),
        use_fp8_w8a8=True,
        w1_scale=s1_nmaj.contiguous(),
        w2_scale=s2_nmaj.contiguous(),
        block_shape=[128, 128],
    )
    torch.testing.assert_close(out_nmaj, out_kmaj, rtol=0, atol=0)

    # 5. Q2: Verify all 254 non-NaN E4M3 normal & subnormal bytes (0x01..0x07, 0x81..0x87) are preserved (no FTZ)
    valid_bytes = [b for b in range(256) if (b & 0x7F) != 0x7F]
    raw_u8 = torch.zeros((8, 256, 128), dtype=torch.uint8, device=device)
    for idx, b in enumerate(valid_bytes):
        raw_u8[0, idx, 0] = b
    w_sub = (
        raw_u8.view(torch.float8_e4m3fn).transpose(1, 2).contiguous().transpose(1, 2)
    )
    a_sub = torch.zeros((8, 128), dtype=torch.bfloat16, device=device)
    a_sub[:, 0] = 1.0
    rows_sub = torch.tensor([8, 0, 0, 0, 0, 0, 0, 0], dtype=torch.int32, device=device)
    ws_sub = torch.full((8, 2, 1), 0.125, dtype=torch.float32, device=device)
    out_sub = torch.empty((8, 256), dtype=torch.bfloat16, device=device)
    torch.ops.sgl_kernel.moe_grouped_mm_nt_xe20_w8a16(
        out_sub, a_sub, w_sub, ws_sub, None, rows_sub, 8
    )
    ref_sub = (w_sub[0, : len(valid_bytes), 0].float() * 0.125).to(torch.bfloat16)
    torch.testing.assert_close(out_sub[0, : len(valid_bytes)], ref_sub, rtol=0, atol=0)

    # 6. Per-device-index arch cache does not return stale device-0 result across heterogeneous XPU indices
    import sgl_kernel.utils as utils_mod

    utils_mod._query_device.cache_clear()
    try:
        with patch.object(
            torch.ops.sgl_kernel.query_device,
            "default",
            side_effect=lambda idx: (2, 0) if idx == 0 else (3, 5),
        ):
            assert moe_mod._query_xpu_device_arch(0) == (True, False)
            assert moe_mod._query_xpu_device_arch(1) == (False, True)
    finally:
        utils_mod._query_device.cache_clear()

    # 6b. Oversized single expert (> _MAX_INPLACE_TRANSPOSE_BYTES budget) falls back to 1-expert
    #     staging (`max(budget, 1 expert)`) on both Xe2 Layout-B and Xe3 K-major restore
    w1_over_raw = (
        torch.randn((4, 512, 512), dtype=torch.bfloat16, device=device) * 0.1
    )  # 512 KiB/expert
    w2_over_raw = (
        torch.randn((4, 512, 256), dtype=torch.bfloat16, device=device) * 0.1
    )  # 256 KiB/expert
    w1_over_ref = w1_over_raw.clone()
    w1_over = torch.nn.Parameter(w1_over_raw, requires_grad=False)
    w2_over = torch.nn.Parameter(w2_over_raw, requires_grad=False)
    del w1_over_raw, w2_over_raw  # Exclusive storage ownership
    orig_over_ptr = w1_over.data_ptr()
    # Set budget to 128 KiB (< 512 KiB single expert)
    with patch.object(moe_mod, "_MAX_INPLACE_TRANSPOSE_BYTES", 128 * 1024):
        prepare_moe_weights(
            w1_over, w2_over, activation="silu", gemm1_alpha=1.702, gemm1_limit=7.0
        )
        assert w1_over.stride(1) == 1 and w1_over.data_ptr() == orig_over_ptr
        half_over = w1_over.shape[1] // 2
        torch.testing.assert_close(
            w1_over[:, :half_over, :], w1_over_ref[:, 0::2, :], rtol=0, atol=0
        )
        torch.testing.assert_close(
            w1_over[:, half_over:, :], w1_over_ref[:, 1::2, :], rtol=0, atol=0
        )

    # 7. C++ moe_grouped_mm_nt_xe20 rejects mixed CPU activations + XPU output/weights via CHECK_INPUT
    cpu_act = torch.zeros((4, 64), dtype=torch.bfloat16)
    xpu_w = torch.zeros((8, 64, 64), dtype=torch.bfloat16, device=device)
    xpu_out = torch.zeros((4, 64), dtype=torch.bfloat16, device=device)
    xpu_rows = torch.zeros((8,), dtype=torch.int32, device=device)
    with pytest.raises(RuntimeError, match="activations must be on XPU"):
        torch.ops.sgl_kernel.moe_grouped_mm_nt_xe20(
            xpu_out, cpu_act, xpu_w, None, xpu_rows, 8, 0, False
        )

    # 8. Fast-path shift=0 preserves tiny normal BF16 activation contributions (no 2^-64 premature underflow)
    #    K=32, w=1.0, MXFP8 scale byte=127 (s=1.0), act=2^-100 -> exact sum = 32 * 2^-100 = 2^-95
    w_one = (
        torch.ones((8, 64, 32), dtype=torch.bfloat16, device=device)
        .to(torch.float8_e4m3fn)
        .transpose(1, 2)
        .contiguous()
        .transpose(1, 2)
    )
    a_tiny_norm = torch.full((8, 32), 2.0**-100, dtype=torch.bfloat16, device=device)
    s_mx_127 = torch.full((8, 64, 1), 127, dtype=torch.uint8, device=device)
    out_tiny_norm = torch.empty((8, 64), dtype=torch.bfloat16, device=device)
    torch.ops.sgl_kernel.moe_grouped_mm_nt_xe20_w8a16(
        out_tiny_norm, a_tiny_norm, w_one, s_mx_127, None, rows_sub, 8
    )
    expected_tiny = torch.full((8, 64), 2.0**-95, dtype=torch.bfloat16, device=device)
    torch.testing.assert_close(out_tiny_norm, expected_tiny, rtol=0, atol=0)

    # 9. Extreme-scale bucket transitions preserve both [tiny, huge] ([0, 207]) and
    #    reverse-order [huge, tiny] ([207, 0]) block contributions without BF16 underflow
    w_k64 = (
        torch.ones((8, 64, 64), dtype=torch.bfloat16, device=device)
        .to(torch.float8_e4m3fn)
        .transpose(1, 2)
        .contiguous()
        .transpose(1, 2)
    )
    expected_half = torch.full((8, 64), 0.5, dtype=torch.bfloat16, device=device)

    # 9a. [0, 207] with A[:, 0] = 2^126 -> 0.5
    a_bucket_fwd = torch.zeros((8, 64), dtype=torch.bfloat16, device=device)
    a_bucket_fwd[:, 0] = 2.0**126
    s_bucket_fwd = torch.zeros((8, 64, 2), dtype=torch.uint8, device=device)
    s_bucket_fwd[:, :, 0] = 0
    s_bucket_fwd[:, :, 1] = 207
    out_bucket_fwd = torch.empty((8, 64), dtype=torch.bfloat16, device=device)
    torch.ops.sgl_kernel.moe_grouped_mm_nt_xe20_w8a16(
        out_bucket_fwd, a_bucket_fwd, w_k64, s_bucket_fwd, None, rows_sub, 8
    )
    torch.testing.assert_close(out_bucket_fwd, expected_half, rtol=0, atol=0)

    # 9b. Reverse-order [207, 0] with A[:, 32] = 2^126 -> 0.5 (not underflowed to 0.0!)
    a_bucket_rev = torch.zeros((8, 64), dtype=torch.bfloat16, device=device)
    a_bucket_rev[:, 32] = 2.0**126
    s_bucket_rev = torch.zeros((8, 64, 2), dtype=torch.uint8, device=device)
    s_bucket_rev[:, :, 0] = 207
    s_bucket_rev[:, :, 1] = 0
    out_bucket_rev = torch.empty((8, 64), dtype=torch.bfloat16, device=device)
    torch.ops.sgl_kernel.moe_grouped_mm_nt_xe20_w8a16(
        out_bucket_rev, a_bucket_rev, w_k64, s_bucket_rev, None, rows_sub, 8
    )
    torch.testing.assert_close(out_bucket_rev, expected_half, rtol=0, atol=0)

    # 10. End-to-end BF16 clamped-SwiGLU (swiglu_limit=10) crossing both +10 and -10 clamp boundaries
    e_cl, h_cl, i_cl = 8, 64, 64
    x_cl = torch.randn((12, h_cl), dtype=torch.bfloat16, device=device) * 2.0
    w1_cl = (
        torch.randn((e_cl, 2 * i_cl, h_cl), dtype=torch.bfloat16, device=device) * 0.5
    )
    w2_cl = torch.randn((e_cl, h_cl, i_cl), dtype=torch.bfloat16, device=device) * 0.015
    b1_cl = torch.empty((e_cl, 2 * i_cl), dtype=torch.float32, device=device)
    b1_cl[:, : i_cl // 2] = 15.0  # force gate > +10
    b1_cl[:, i_cl // 2 : i_cl] = -4.0  # un-clamped negative gate
    b1_cl[:, i_cl : i_cl + i_cl // 2] = 15.0  # force up > +10
    b1_cl[:, i_cl + i_cl // 2 :] = -15.0  # force up < -10
    tw_cl, ti_cl = torch.topk(
        torch.softmax(
            torch.randn((12, e_cl), dtype=torch.float32, device=device), dim=-1
        ),
        2,
        dim=-1,
    )
    acc_cl = torch.zeros((12, h_cl), dtype=torch.float32, device=device)
    for slot in range(2):
        for e in range(e_cl):
            m = ti_cl[:, slot] == e
            if not m.any():
                continue
            g1 = (
                (x_cl[m].float() @ w1_cl[e].float().t() + b1_cl[e])
                .to(torch.bfloat16)
                .float()
            )
            gate_c = g1[:, :i_cl].clamp(max=10.0)
            up_c = g1[:, i_cl:].clamp(-10.0, 10.0)
            act_c = (F.silu(gate_c) * up_c).to(torch.bfloat16).float()
            acc_cl[m] += (act_c @ w2_cl[e].float().t()).to(
                torch.bfloat16
            ).float() * tw_cl[m, slot : slot + 1]
    ref_cl = acc_cl.to(torch.bfloat16)
    out_unclamped = fused_experts(
        x_cl, w1_cl.clone(), w2_cl.clone(), tw_cl, ti_cl, b1=b1_cl
    )
    out_cl = fused_experts(
        x_cl, w1_cl, w2_cl, tw_cl, ti_cl, b1=b1_cl, swiglu_limit=10.0
    )
    assert (out_cl.float() - out_unclamped.float()).abs().max().item() > 0.5
    torch.testing.assert_close(
        out_cl, ref_cl, rtol=_XE2_MOE_BF16_RTOL, atol=_XE2_MOE_BF16_ATOL
    )

    # 11. Blocking #1: All 4 extreme-scale cases (MXFP8 & BlockFP32 x shift=64 & shift=120)
    #     must not underflow small activations to 0.0
    for k_ex, a_val, is_mx, s_val, exp_val in (
        (32, 2.0**-110, True, 199, 2.0**-33),
        (32, 2.0**-100, True, 135, 2.0**-87),
        (128, 2.0**-110, False, 2.0**72, 2.0**-31),
        (128, 2.0**-100, False, 2.0**8, 2.0**-85),
    ):
        a_ex = torch.full((8, k_ex), a_val, dtype=torch.bfloat16, device=device)
        w_ex = (
            torch.ones((8, 128, k_ex), dtype=torch.bfloat16, device=device)
            .to(torch.float8_e4m3fn)
            .transpose(1, 2)
            .contiguous()
            .transpose(1, 2)
        )
        ws_ex = (
            torch.full((8, 128, k_ex // 32), s_val, dtype=torch.uint8, device=device)
            if is_mx
            else torch.full(
                (8, 1, k_ex // 128), s_val, dtype=torch.float32, device=device
            )
        )
        out_ex = torch.empty((8, 128), dtype=torch.bfloat16, device=device)
        torch.ops.sgl_kernel.moe_grouped_mm_nt_xe20_w8a16(
            out_ex, a_ex, w_ex, ws_ex, None, rows_sub, 8
        )
        expected_ex = torch.full((8, 128), exp_val, dtype=torch.bfloat16, device=device)
        torch.testing.assert_close(out_ex, expected_ex, rtol=0, atol=0)

    # 11b. Tiny scale + large A*B product (K=128, A[:,0]=2^126, B[:,:,0]=8.0, scale=2^-118 -> 2048.0, not inf!)
    a_ovf = torch.zeros((8, 128), dtype=torch.bfloat16, device=device)
    a_ovf[:, 0] = 2.0**126
    w_ovf = torch.zeros((8, 128, 128), dtype=torch.bfloat16, device=device)
    w_ovf[:, :, 0] = 8.0
    w_ovf_fp8 = (
        w_ovf.to(torch.float8_e4m3fn).transpose(1, 2).contiguous().transpose(1, 2)
    )
    ws_ovf_blk = torch.full((8, 1, 1), 2.0**-118, dtype=torch.float32, device=device)
    out_ovf_blk = torch.empty((8, 128), dtype=torch.bfloat16, device=device)
    torch.ops.sgl_kernel.moe_grouped_mm_nt_xe20_w8a16(
        out_ovf_blk, a_ovf, w_ovf_fp8, ws_ovf_blk, None, rows_sub, 8
    )
    torch.testing.assert_close(
        out_ovf_blk,
        torch.full((8, 128), 2048.0, dtype=torch.bfloat16, device=device),
        rtol=0,
        atol=0,
    )
    # Same check on MXFP8 (e8m0=0 -> 2^-127, A[:,0]=2^126, B[:,:,0]=8.0 -> 4.0, not inf!)
    ws_ovf_mx = torch.zeros((8, 128, 4), dtype=torch.uint8, device=device)
    out_ovf_mx = torch.empty((8, 128), dtype=torch.bfloat16, device=device)
    torch.ops.sgl_kernel.moe_grouped_mm_nt_xe20_w8a16(
        out_ovf_mx, a_ovf, w_ovf_fp8, ws_ovf_mx, None, rows_sub, 8
    )
    torch.testing.assert_close(
        out_ovf_mx,
        torch.full((8, 128), 4.0, dtype=torch.bfloat16, device=device),
        rtol=0,
        atol=0,
    )
    # Mixed-regime fallback check (K=256 BlockFP32): group 0 triggers fallback via s=2^20
    # with zero activations while group 1 has a normal small scale (2^-100) + huge A*B
    # (2^126 * 8 = 2^129) -> must fold s into B and return 2^29, not inf.
    a_mix = torch.zeros((8, 256), dtype=torch.bfloat16, device=device)
    a_mix[:, 128] = 2.0**126
    w_mix = torch.zeros((8, 128, 256), dtype=torch.bfloat16, device=device)
    w_mix[:, :, 128] = 8.0
    w_mix_fp8 = (
        w_mix.to(torch.float8_e4m3fn).transpose(1, 2).contiguous().transpose(1, 2)
    )
    ws_mix = torch.empty((8, 1, 2), dtype=torch.float32, device=device)
    ws_mix[:, :, 0] = 2.0**20
    ws_mix[:, :, 1] = 2.0**-100
    out_mix = torch.empty((8, 128), dtype=torch.bfloat16, device=device)
    torch.ops.sgl_kernel.moe_grouped_mm_nt_xe20_w8a16(
        out_mix, a_mix, w_mix_fp8, ws_mix, None, rows_sub, 8
    )
    torch.testing.assert_close(
        out_mix,
        torch.full((8, 128), 2.0**29, dtype=torch.bfloat16, device=device),
        rtol=0,
        atol=0,
    )
    # Mixed-regime zero-scale check (K=256 BlockFP32): group 0 triggers fallback via s=256
    # with zero activations while group 1 has s=0.0 + overflowing A*B (2^126 * 8 = 2^129)
    # -> must fold 0.0 into B and return exact 0.0, not inf * 0 = NaN.
    ws_mix_zero = torch.empty((8, 1, 2), dtype=torch.float32, device=device)
    ws_mix_zero[:, :, 0] = 256.0
    ws_mix_zero[:, :, 1] = 0.0
    out_mix_zero = torch.empty((8, 128), dtype=torch.bfloat16, device=device)
    torch.ops.sgl_kernel.moe_grouped_mm_nt_xe20_w8a16(
        out_mix_zero, a_mix, w_mix_fp8, ws_mix_zero, None, rows_sub, 8
    )
    torch.testing.assert_close(
        out_mix_zero,
        torch.zeros((8, 128), dtype=torch.bfloat16, device=device),
        rtol=0,
        atol=0,
    )

    # 12. Blocking #2: Shared storage aliases (detach() / nn.Parameter(w_raw)) are never
    #     corrupted by destructive set_(), and invalid dtypes (float16) fail before mutating w1
    w1_al_src = torch.randn((8, 128, 64), dtype=torch.bfloat16, device=device) * 0.1
    w2_al_src = torch.randn((8, 64, 64), dtype=torch.bfloat16, device=device) * 0.1
    w1_al_ref = w1_al_src.clone()
    w1_alias = w1_al_src.detach()
    x_al = torch.randn((6, 64), dtype=torch.bfloat16, device=device)
    tw_al, ti_al = torch.topk(
        torch.softmax(torch.randn((6, 8), dtype=torch.float32, device=device), dim=-1),
        2,
        dim=-1,
    )
    out_al_1 = fused_experts(x_al, w1_al_src, w2_al_src, tw_al, ti_al)
    # w1_alias must stay untouched K-major with exact original values
    assert w1_alias.is_contiguous()
    torch.testing.assert_close(w1_alias, w1_al_ref, rtol=0, atol=0)
    # Subsequent call on w1_alias must NOT double-transpose
    out_al_2 = fused_experts(x_al, w1_alias, w2_al_src.clone(), tw_al, ti_al)
    torch.testing.assert_close(out_al_2, out_al_1, rtol=0, atol=0)

    # nn.Parameter(w_raw) while w_raw is still alive leaves w_raw untouched under prepare_moe_weights
    w1_raw_alive = torch.randn((8, 128, 64), dtype=torch.bfloat16, device=device) * 0.1
    w2_raw_alive = torch.randn((8, 64, 64), dtype=torch.bfloat16, device=device) * 0.1
    w1_raw_snap = w1_raw_alive.clone()
    p1_shared = torch.nn.Parameter(w1_raw_alive, requires_grad=False)
    p2_shared = torch.nn.Parameter(w2_raw_alive, requires_grad=False)
    prepare_moe_weights(p1_shared, p2_shared, activation="silu", gemm1_alpha=1.702)
    assert w1_raw_alive.is_contiguous()
    torch.testing.assert_close(w1_raw_alive, w1_raw_snap, rtol=0, atol=0)

    # Unsupported float16 fails before any layout mutation
    x_fp16 = torch.randn((4, 64), dtype=torch.float16, device=device)
    w1_fp16 = torch.randn((8, 128, 64), dtype=torch.float16, device=device)
    w2_fp16 = torch.randn((8, 64, 64), dtype=torch.float16, device=device)
    w1_fp16_ptr = w1_fp16.data_ptr()
    with pytest.raises(AssertionError, match="requires bfloat16"):
        fused_experts(x_fp16, w1_fp16, w2_fp16, tw_al[:4], ti_al[:4])
    assert w1_fp16.is_contiguous() and w1_fp16.data_ptr() == w1_fp16_ptr

    # 13. Blocking #3: Non-contiguous output and non-contiguous bias rejected by moe_grouped_mm_nt_xe20
    out_big = torch.full((8, 128), -99.0, dtype=torch.bfloat16, device=device)
    out_nc = out_big[:, :64]
    act_64 = torch.randn((8, 64), dtype=torch.bfloat16, device=device)
    w_64 = torch.randn((8, 64, 64), dtype=torch.bfloat16, device=device)
    with pytest.raises(RuntimeError, match="output must be contiguous"):
        torch.ops.sgl_kernel.moe_grouped_mm_nt_xe20(
            out_nc, act_64, w_64, None, rows_sub, 8, 0, False
        )
    assert torch.all(out_big[:, 64:] == -99.0)

    bias_big = torch.randn((8, 128), dtype=torch.float32, device=device)
    bias_nc = bias_big[:, :64]
    out_64 = torch.empty((8, 64), dtype=torch.bfloat16, device=device)
    with pytest.raises(RuntimeError, match="bias_tensor must be contiguous"):
        torch.ops.sgl_kernel.moe_grouped_mm_nt_xe20(
            out_64, act_64, w_64, bias_nc, rows_sub, 8, 0, False
        )

    # 14. Blocking #4: N=0 and K=0 rejected cleanly without GPU hang, and total_m=0 returns cleanly
    with pytest.raises(RuntimeError, match="positive N and K"):
        torch.ops.sgl_kernel.moe_grouped_mm_nt_xe20(
            torch.empty((8, 0), dtype=torch.bfloat16, device=device),
            act_64,
            torch.empty((8, 0, 64), dtype=torch.bfloat16, device=device),
            None,
            rows_sub,
            8,
            0,
            False,
        )
    with pytest.raises(RuntimeError, match="positive N and K"):
        torch.ops.sgl_kernel.moe_grouped_mm_nt_xe20(
            out_64,
            torch.empty((8, 0), dtype=torch.bfloat16, device=device),
            torch.empty((8, 64, 0), dtype=torch.bfloat16, device=device),
            None,
            rows_sub,
            8,
            0,
            False,
        )
    with pytest.raises(RuntimeError, match="positive N and K"):
        torch.ops.sgl_kernel.moe_grouped_mm_nt_xe20_w8a16(
            torch.empty((8, 0), dtype=torch.bfloat16, device=device),
            act_64,
            torch.empty((8, 0, 64), dtype=torch.float8_e4m3fn, device=device),
            torch.ones((8,), dtype=torch.float32, device=device),
            None,
            rows_sub,
            8,
        )
    with pytest.raises(RuntimeError, match="positive N and K"):
        torch.ops.sgl_kernel.moe_grouped_mm_nt_xe20_w8a16(
            out_64,
            torch.empty((8, 0), dtype=torch.bfloat16, device=device),
            torch.empty((8, 64, 0), dtype=torch.float8_e4m3fn, device=device),
            torch.ones((8,), dtype=torch.float32, device=device),
            None,
            rows_sub,
            8,
        )
    # total_m == 0 returns cleanly
    rows_zero = torch.zeros((8,), dtype=torch.int32, device=device)
    torch.ops.sgl_kernel.moe_grouped_mm_nt_xe20(
        torch.empty((0, 64), dtype=torch.bfloat16, device=device),
        torch.empty((0, 64), dtype=torch.bfloat16, device=device),
        w_64,
        None,
        rows_zero,
        8,
        0,
        False,
    )
    torch.ops.sgl_kernel.moe_grouped_mm_nt_xe20_w8a16(
        torch.empty((0, 64), dtype=torch.bfloat16, device=device),
        torch.empty((0, 64), dtype=torch.bfloat16, device=device),
        w_64.to(torch.float8_e4m3fn),
        torch.ones((8,), dtype=torch.float32, device=device),
        None,
        rows_zero,
        8,
    )

    # 15. Async GPU MXFP8 zero-weight e8m0 == 0 canonicalization (stays on fast path, zero host sync)
    w1_mx_raw = (
        torch.randn((8, 128, 64), dtype=torch.bfloat16, device=device) * 0.1
    ).to(torch.float8_e4m3fn)
    w2_mx_raw = (
        torch.randn((8, 64, 64), dtype=torch.bfloat16, device=device) * 0.1
    ).to(torch.float8_e4m3fn)
    # Set expert 0 row 0 first 32 weights to +0.0 and -0.0 with e8m0 = 0 (OCP MX zero block)
    w1_mx_raw[0, 0, :16] = 0.0
    w1_mx_raw[0, 0, 16:32] = -0.0
    s1_mx_raw = torch.full((8, 128, 2), 125, dtype=torch.uint8, device=device)
    s2_mx_raw = torch.full((8, 64, 2), 125, dtype=torch.uint8, device=device)
    s1_mx_raw[0, 0, 0] = 0
    w1_mx_p = torch.nn.Parameter(w1_mx_raw, requires_grad=False)
    w2_mx_p = torch.nn.Parameter(w2_mx_raw, requires_grad=False)
    s1_mx_p = torch.nn.Parameter(s1_mx_raw, requires_grad=False)
    s2_mx_p = torch.nn.Parameter(s2_mx_raw, requires_grad=False)
    del w1_mx_raw, w2_mx_raw, s1_mx_raw, s2_mx_raw
    orig_s1_ptr = s1_mx_p.data_ptr()
    prepare_moe_weights(
        w1_mx_p,
        w2_mx_p,
        use_fp8_w8a8=True,
        w1_scale=s1_mx_p,
        w2_scale=s2_mx_p,
    )
    assert int(s1_mx_p[0, 0, 0].item()) == 127
    assert s1_mx_p.data_ptr() == orig_s1_ptr
    # Idempotent on already-prepared Layout-B weights
    prepare_moe_weights(
        w1_mx_p,
        w2_mx_p,
        use_fp8_w8a8=True,
        w1_scale=s1_mx_p,
        w2_scale=s2_mx_p,
    )
    assert int(s1_mx_p[0, 0, 0].item()) == 127

    # Shared-storage alias on float8_e8m0fnu scale is never mutated in place
    w1_e8 = torch.zeros((8, 128, 64), dtype=torch.float8_e4m3fn, device=device)
    w2_e8 = torch.zeros((8, 64, 64), dtype=torch.float8_e4m3fn, device=device)
    s1_e8 = torch.full((8, 128, 2), 125, dtype=torch.uint8, device=device).view(
        torch.float8_e8m0fnu
    )
    s2_e8 = torch.full((8, 64, 2), 125, dtype=torch.uint8, device=device).view(
        torch.float8_e8m0fnu
    )
    s1_e8.view(torch.uint8)[0, 0, 0] = 0
    s1_e8_alias = s1_e8.detach()
    prepare_moe_weights(w1_e8, w2_e8, use_fp8_w8a8=True, w1_scale=s1_e8, w2_scale=s2_e8)
    assert int(s1_e8.view(torch.uint8)[0, 0, 0].item()) == 127
    assert int(s1_e8_alias.view(torch.uint8)[0, 0, 0].item()) == 0

    # Non-zero weight block with e8m0 == 0 is NOT modified (stays 0 for exact slow-path fallback)
    w1_nz = torch.zeros((8, 128, 64), dtype=torch.float8_e4m3fn, device=device)
    w2_nz = torch.zeros((8, 64, 64), dtype=torch.float8_e4m3fn, device=device)
    w1_nz[0, 0, 0] = 8.0
    s1_nz = torch.full((8, 128, 2), 125, dtype=torch.uint8, device=device)
    s2_nz = torch.full((8, 64, 2), 125, dtype=torch.uint8, device=device)
    s1_nz[0, 0, 0] = 0
    prepare_moe_weights(w1_nz, w2_nz, use_fp8_w8a8=True, w1_scale=s1_nz, w2_scale=s2_nz)
    assert int(s1_nz[0, 0, 0].item()) == 0

    # Peak temporary memory bound check for MXFP8 canonicalization + Layout-B conversion
    # on both initial K-major weights and idempotent Layout-B weights ([128, 512, 512] = 32 MiB)
    w1_mx_big = torch.zeros((128, 512, 512), dtype=torch.float8_e4m3fn, device=device)
    w2_mx_big = torch.zeros((128, 512, 256), dtype=torch.float8_e4m3fn, device=device)
    s1_mx_big = torch.zeros((128, 512, 16), dtype=torch.uint8, device=device)
    s2_mx_big = torch.zeros((128, 512, 8), dtype=torch.uint8, device=device)
    w1_mx_big_p = torch.nn.Parameter(w1_mx_big, requires_grad=False)
    w2_mx_big_p = torch.nn.Parameter(w2_mx_big, requires_grad=False)
    s1_mx_big_p = torch.nn.Parameter(s1_mx_big, requires_grad=False)
    s2_mx_big_p = torch.nn.Parameter(s2_mx_big, requires_grad=False)
    del w1_mx_big, w2_mx_big, s1_mx_big, s2_mx_big
    for pass_name in ("initial K-major", "idempotent Layout-B"):
        torch.xpu.synchronize()
        base_mx_alloc = torch.xpu.memory_allocated()
        torch.xpu.reset_peak_memory_stats()
        prepare_moe_weights(
            w1_mx_big_p,
            w2_mx_big_p,
            use_fp8_w8a8=True,
            w1_scale=s1_mx_big_p,
            w2_scale=s2_mx_big_p,
        )
        torch.xpu.synchronize()
        peak_mx_delta = torch.xpu.max_memory_allocated() - base_mx_alloc
        assert peak_mx_delta <= moe_mod._MAX_INPLACE_TRANSPOSE_BYTES, (
            f"MXFP8 {pass_name} peak temp memory {peak_mx_delta} exceeded "
            f"{moe_mod._MAX_INPLACE_TRANSPOSE_BYTES} B"
        )
    assert (s1_mx_big_p == 127).all() and (s2_mx_big_p == 127).all()

    # 16. Vectorized 4x-K K-major MXFP8 (K=128) + M-inner multi-M-tile (avg_m=256)
    #     accuracy and isolated 0xFF NaN propagation via deferred min/max fallback
    e_v4, m_v4, n_v4, k_v4 = 4, 256, 256, 128
    rows_v4 = torch.full((e_v4,), m_v4, dtype=torch.int32, device=device)
    a_v4 = torch.randn((e_v4 * m_v4, k_v4), dtype=torch.bfloat16, device=device) * 0.2
    w_v4 = (
        torch.randn((e_v4, n_v4, k_v4), dtype=torch.bfloat16, device=device) * 0.2
    ).to(torch.float8_e4m3fn)
    w_v4_b = w_v4.transpose(1, 2).contiguous().transpose(1, 2)
    s_v4 = torch.randint(
        120, 130, (e_v4, n_v4, k_v4 // 32), dtype=torch.uint8, device=device
    )
    out_v4 = torch.empty((e_v4 * m_v4, n_v4), dtype=torch.bfloat16, device=device)
    torch.ops.sgl_kernel.moe_grouped_mm_nt_xe20_w8a16(
        out_v4, a_v4, w_v4_b, s_v4, None, rows_v4, e_v4
    )
    s_v4_f = torch.ldexp(
        torch.ones_like(s_v4, dtype=torch.float32), s_v4.to(torch.int32) - 127
    )
    w_v4_ref = (
        w_v4.float().view(e_v4, n_v4, k_v4 // 32, 32) * s_v4_f.unsqueeze(-1)
    ).view(e_v4, n_v4, k_v4)
    ref_v4 = torch.cat(
        [
            a_v4[e * m_v4 : (e + 1) * m_v4].float() @ w_v4_ref[e].t()
            for e in range(e_v4)
        ],
        dim=0,
    ).to(torch.bfloat16)
    torch.testing.assert_close(
        out_v4, ref_v4, rtol=_XE2_MOE_BF16_RTOL, atol=_XE2_MOE_BF16_ATOL
    )
    s_v4_nan = s_v4.clone()
    s_v4_nan[1, :, 2] = 255
    out_v4_nan = torch.empty_like(out_v4)
    torch.ops.sgl_kernel.moe_grouped_mm_nt_xe20_w8a16(
        out_v4_nan, a_v4, w_v4_b, s_v4_nan, None, rows_v4, e_v4
    )
    assert torch.isnan(out_v4_nan[m_v4 : 2 * m_v4]).all()
    assert (
        torch.isfinite(out_v4_nan[:m_v4]).all()
        and torch.isfinite(out_v4_nan[2 * m_v4 :]).all()
    )

    # 17. GPT-OSS Layout-B flag-mismatch protection (prepare without gemm1_alpha then call
    #     fused_experts with gemm1_alpha, and vice versa, must raise ValueError instead of
    #     silently mis-reading interleaved vs block-split rows)
    w1_mm = torch.randn((8, 128, 64), dtype=torch.bfloat16, device=device) * 0.1
    w2_mm = torch.randn((8, 64, 64), dtype=torch.bfloat16, device=device) * 0.1
    prepare_moe_weights(w1_mm, w2_mm, activation="silu")
    with pytest.raises(ValueError, match="Layout-B mode"):
        fused_experts(
            x_al, w1_mm, w2_mm, tw_al, ti_al, gemm1_alpha=1.702, gemm1_limit=7.0
        )
    w1_mm2 = torch.randn((8, 128, 64), dtype=torch.bfloat16, device=device) * 0.1
    w2_mm2 = torch.randn((8, 64, 64), dtype=torch.bfloat16, device=device) * 0.1
    prepare_moe_weights(
        w1_mm2, w2_mm2, activation="silu", gemm1_alpha=1.702, gemm1_limit=7.0
    )
    with pytest.raises(ValueError, match="Layout-B mode"):
        fused_experts(x_al, w1_mm2, w2_mm2, tw_al, ti_al, activation="silu")


@pytest.mark.skipif(
    not utils.is_xe2_device(), reason="Xe2 INT8 W8A8 DPAS tests require Xe2"
)
@pytest.mark.parametrize("scale_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize(
    "scale_layout",
    ["scalar", "gate_up", "channel", "block128", "group32", "group64"],
)
def test_moe_grouped_mm_int8_w8a8_dpas_all_scale_modes(scale_dtype, scale_layout):
    """Verify native Xe2 dpas.s8.s8 W8A8 grouped GEMM across ragged experts and all scale modes."""
    torch.manual_seed(808)
    torch.xpu.manual_seed_all(808)
    rows_per_expert = [5, 0, 39, 17, 131]
    num_experts = len(rows_per_expert)
    total_m = sum(rows_per_expert)
    gemm_n = 256
    gemm_k = 256

    q_act = torch.randint(-127, 128, (total_m, gemm_k), dtype=torch.int8, device="xpu")
    w_i8 = torch.randint(
        -127, 128, (num_experts, gemm_n, gemm_k), dtype=torch.int8, device="xpu"
    )
    bias = torch.randn((num_experts, gemm_n), dtype=torch.float32, device="xpu") * 0.05

    if scale_layout in ("scalar", "gate_up", "channel"):
        s_act = (
            torch.rand((total_m, 1), dtype=torch.float32, device="xpu") * 0.03 + 0.005
        )
        a_dq = q_act.float() * s_act
        if scale_layout == "scalar":
            s_w = (
                torch.rand((num_experts, 1), dtype=torch.float32, device="xpu") * 0.02
                + 0.005
            ).to(scale_dtype)
            w_dq = w_i8.float() * s_w.float().unsqueeze(-1)
        elif scale_layout == "gate_up":
            s_w = (
                torch.rand((num_experts, 2), dtype=torch.float32, device="xpu") * 0.02
                + 0.005
            ).to(scale_dtype)
            w_dq = w_i8.float() * s_w.float().repeat_interleave(
                gemm_n // 2, dim=1
            ).unsqueeze(-1)
        else:
            s_w = (
                torch.rand((num_experts, gemm_n), dtype=torch.float32, device="xpu")
                * 0.02
                + 0.005
            ).to(scale_dtype)
            w_dq = w_i8.float() * s_w.float().unsqueeze(-1)
    else:
        group_k = (
            128
            if scale_layout == "block128"
            else (32 if scale_layout == "group32" else 64)
        )
        block_n = 128 if scale_layout == "block128" else 1
        s_act = (
            torch.rand((total_m, gemm_k // group_k), dtype=torch.float32, device="xpu")
            * 0.03
            + 0.005
        )
        a_dq = q_act.float() * s_act.repeat_interleave(group_k, dim=1)
        s_w = (
            torch.rand(
                (num_experts, gemm_n // block_n, gemm_k // group_k),
                dtype=torch.float32,
                device="xpu",
            )
            * 0.02
            + 0.005
        ).to(scale_dtype)
        w_dq = w_i8.float() * (
            s_w.float()
            .repeat_interleave(block_n, dim=1)
            .repeat_interleave(group_k, dim=2)
        )

    ref = torch.empty((total_m, gemm_n), dtype=torch.bfloat16, device="xpu")
    start = 0
    for e, m in enumerate(rows_per_expert):
        if m > 0:
            sl = slice(start, start + m)
            ref[sl] = (a_dq[sl] @ w_dq[e].t() + bias[e]).to(torch.bfloat16)
        start += m

    w_col = w_i8.transpose(1, 2).contiguous().transpose(1, 2)
    out = torch.empty_like(ref)
    rows_t = torch.tensor(rows_per_expert, dtype=torch.int32, device="xpu")
    torch.ops.sgl_kernel.moe_grouped_mm_nt_xe20_int8_w8a8(
        out, q_act, s_act, w_col, s_w, bias, rows_t, num_experts
    )
    torch.testing.assert_close(
        out, ref, rtol=_XE2_MOE_BF16_RTOL, atol=_XE2_MOE_BF16_ATOL
    )


@pytest.mark.skipif(
    not utils.is_xe2_device(), reason="Xe2 INT8 W8A8 MoE tests require Xe2"
)
@pytest.mark.parametrize("activation", ["silu", "gelu_tanh", "gelu_erf", "relu2"])
def test_fused_experts_int8_w8a8_dynamic_static_and_blockwise(activation):
    """Verify fused_experts(use_int8_w8a8=True) across per-channel, blockwise_int8, static scales, prepare_moe_weights, XPU Graph, boundaries, and SO-6."""
    torch.manual_seed(909)
    torch.xpu.manual_seed_all(909)
    num_experts, num_tokens, topk = 6, 21, 2
    hidden, inter = 256, 128
    w1_rows = inter if activation == "relu2" else 2 * inter

    x = torch.randn((num_tokens, hidden), dtype=torch.bfloat16, device="xpu") * 0.35
    scores = torch.softmax(
        torch.randn((num_tokens, num_experts), dtype=torch.float32, device="xpu"),
        dim=-1,
    )
    topk_w, topk_i = torch.topk(scores, topk, dim=-1)

    w1_bf16 = (
        torch.randn((num_experts, w1_rows, hidden), dtype=torch.bfloat16, device="xpu")
        * 0.15
    )
    w2_bf16 = (
        torch.randn((num_experts, hidden, inter), dtype=torch.bfloat16, device="xpu")
        * 0.15
    )

    def quant_per_channel(w):
        s = w.float().abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / 127.0
        q = (w.float() / s).round().clamp(-127, 127).to(torch.int8)
        return q, s

    def quant_act_ref(a, group_size, static_s=None):
        orig_shape = a.shape
        if static_s is not None:
            q = (a.float() / static_s).round().clamp(-128, 127).to(torch.int8)
            return q.float() * static_s
        ag = a.float().view(-1, group_size)
        s = ag.abs().amax(dim=-1, keepdim=True).clamp_min(1e-10) / 127.0
        q = (ag / s).round().clamp(-127, 127).to(torch.int8)
        return (q.float() * s).view(orig_shape)

    def ref_moe_w8a8(w1_dq_fp32, w2_dq_fp32, g1_size, g2_size, a1_s=None, a2_s=None):
        acc = torch.zeros((num_tokens, hidden), dtype=torch.float32, device="xpu")
        for slot in range(topk):
            for e in range(num_experts):
                mask = topk_i[:, slot] == e
                if not mask.any():
                    continue
                s1_e = (
                    None if a1_s is None else (a1_s[e] if a1_s.numel() > 1 else a1_s[0])
                )
                s2_e = (
                    None if a2_s is None else (a2_s[e] if a2_s.numel() > 1 else a2_s[0])
                )
                xq_e = quant_act_ref(x[mask], g1_size, s1_e)
                g1 = (xq_e @ w1_dq_fp32[e].t()).to(torch.bfloat16).float()
                if activation == "relu2":
                    inter_bf16 = torch.relu(g1).square().to(torch.bfloat16)
                elif activation == "silu":
                    inter_bf16 = (
                        torch.nn.functional.silu(g1[:, :inter]) * g1[:, inter:]
                    ).to(torch.bfloat16)
                elif activation == "gelu_tanh":
                    inter_bf16 = (
                        torch.nn.functional.gelu(g1[:, :inter], approximate="tanh")
                        * g1[:, inter:]
                    ).to(torch.bfloat16)
                else:
                    inter_bf16 = (
                        torch.nn.functional.gelu(g1[:, :inter], approximate="none")
                        * g1[:, inter:]
                    ).to(torch.bfloat16)
                iq_e = quant_act_ref(inter_bf16, g2_size, s2_e)
                g2 = (iq_e @ w2_dq_fp32[e].t()).to(torch.bfloat16).float()
                acc[mask] += g2 * topk_w[mask, slot : slot + 1]
        return acc.to(torch.bfloat16)

    # 1. Dynamic per-token x per-channel + prepare_moe_weights(use_int8_w8a8=True)
    w1_q, w1_s = quant_per_channel(w1_bf16)
    w2_q, w2_s = quant_per_channel(w2_bf16)
    prepare_moe_weights(w1_q, w2_q, use_int8_w8a8=True, w1_scale=w1_s, w2_scale=w2_s)
    assert w1_q.stride(1) == 1 and w2_q.stride(1) == 1
    out_dyn = fused_experts(
        x,
        w1_q,
        w2_q,
        topk_w,
        topk_i,
        activation=activation,
        use_int8_w8a8=True,
        w1_scale=w1_s,
        w2_scale=w2_s,
    )
    w1_dq_fp32 = w1_q.float() * w1_s
    w2_dq_fp32 = w2_q.float() * w2_s
    ref_w8a8_dyn = ref_moe_w8a8(w1_dq_fp32, w2_dq_fp32, hidden, inter)
    torch.testing.assert_close(
        out_dyn, ref_w8a8_dyn, rtol=_XE2_MOE_BF16_RTOL, atol=_XE2_MOE_BF16_ATOL
    )

    w1_dq = w1_dq_fp32.to(torch.bfloat16)
    w2_dq = w2_dq_fp32.to(torch.bfloat16)
    if activation == "relu2":
        ref_bf16 = torch_naive_moe(
            x.cpu(),
            w1_dq.cpu(),
            w2_dq.cpu(),
            topk_i.cpu(),
            topk_w.cpu(),
            topk,
            None,
            None,
            activations="relu2",
        ).to("xpu")
    else:
        ref_bf16 = _reference_moe_general(
            x, w1_dq, w2_dq, topk_w, topk_i, activation=activation
        )
    cos_dyn = torch.nn.functional.cosine_similarity(
        out_dyn.float().flatten(), ref_bf16.float().flatten(), dim=0
    ).item()
    assert cos_dyn > 0.999, f"Expected cosine similarity > 0.999 vs BF16, got {cos_dyn}"

    if activation != "silu":
        return

    # 2. Blockwise INT8 [128, 128], TP-split [64, 128] / [128, 64], and GroupNK [1, 64]
    for b1_shape, b2_shape in (
        ([128, 128], [128, 128]),
        ([64, 128], [128, 64]),
        ([1, 64], [1, 64]),
    ):
        bn1, bk1 = b1_shape
        bn2, bk2 = b2_shape
        w1_grp = w1_bf16.float().view(
            num_experts, w1_rows // bn1, bn1, hidden // bk1, bk1
        )
        s1_blk = w1_grp.abs().amax(dim=(2, 4)).clamp_min(1e-8) / 127.0
        q1_blk = (
            (
                w1_bf16.float()
                / s1_blk.repeat_interleave(bn1, dim=1).repeat_interleave(bk1, dim=2)
            )
            .round()
            .clamp(-127, 127)
            .to(torch.int8)
        )
        w2_grp = w2_bf16.float().view(
            num_experts, hidden // bn2, bn2, inter // bk2, bk2
        )
        s2_blk = w2_grp.abs().amax(dim=(2, 4)).clamp_min(1e-8) / 127.0
        q2_blk = (
            (
                w2_bf16.float()
                / s2_blk.repeat_interleave(bn2, dim=1).repeat_interleave(bk2, dim=2)
            )
            .round()
            .clamp(-127, 127)
            .to(torch.int8)
        )
        out_blk = fused_experts(
            x,
            q1_blk,
            q2_blk,
            topk_w,
            topk_i,
            use_int8_w8a8=True,
            w1_scale=s1_blk,
            w2_scale=s2_blk,
            block_shape=b1_shape,
            w2_block_shape=b2_shape,
        )
        w1_blk_dq_fp32 = q1_blk.float() * s1_blk.repeat_interleave(
            bn1, dim=1
        ).repeat_interleave(bk1, dim=2)
        w2_blk_dq_fp32 = q2_blk.float() * s2_blk.repeat_interleave(
            bn2, dim=1
        ).repeat_interleave(bk2, dim=2)
        ref_w8a8_blk = ref_moe_w8a8(w1_blk_dq_fp32, w2_blk_dq_fp32, bk1, bk2)
        torch.testing.assert_close(
            out_blk, ref_w8a8_blk, rtol=_XE2_MOE_BF16_RTOL, atol=_XE2_MOE_BF16_ATOL
        )
        ref_blk_bf16 = _reference_moe_general(
            x,
            w1_blk_dq_fp32.to(torch.bfloat16),
            w2_blk_dq_fp32.to(torch.bfloat16),
            topk_w,
            topk_i,
        )
        cos_blk = torch.nn.functional.cosine_similarity(
            out_blk.float().flatten(), ref_blk_bf16.float().flatten(), dim=0
        ).item()
        assert (
            cos_blk > 0.9995
        ), f"Expected blockwise cosine similarity > 0.9995, got {cos_blk}"

    # 3. Static scalar [1] and per-expert [E] activation scales (including total_m == E decode) + XPU Graph replay
    a1_s = torch.full((1,), x.float().abs().max().item() / 127.0, device="xpu")
    a2_s = torch.linspace(0.01, 0.03, num_experts, dtype=torch.float32, device="xpu")
    out_static = fused_experts(
        x,
        w1_q,
        w2_q,
        topk_w,
        topk_i,
        use_int8_w8a8=True,
        w1_scale=w1_s.squeeze(-1),
        w2_scale=w2_s.squeeze(-1),
        a1_scale=a1_s,
        a2_scale=a2_s,
    )
    ref_w8a8_static = ref_moe_w8a8(
        w1_dq_fp32, w2_dq_fp32, hidden, inter, a1_s=a1_s, a2_s=a2_s
    )
    torch.testing.assert_close(
        out_static, ref_w8a8_static, rtol=_XE2_MOE_BF16_RTOL, atol=_XE2_MOE_BF16_ATOL
    )
    # Edge case: total_m == num_experts (3 tokens * topk=2 == 6 experts) with per-expert static a1_scale
    x_eq = x[:3]
    tw_eq = topk_w[:3]
    ti_eq = torch.tensor([[0, 0], [0, 3], [5, 5]], dtype=torch.int32, device="xpu")
    a1_eq = torch.linspace(0.005, 0.025, num_experts, dtype=torch.float32, device="xpu")
    out_eq = fused_experts(
        x_eq,
        w1_q,
        w2_q,
        tw_eq,
        ti_eq,
        use_int8_w8a8=True,
        w1_scale=w1_s.squeeze(-1),
        w2_scale=w2_s.squeeze(-1),
        a1_scale=a1_eq,
        a2_scale=a2_s,
    )
    acc_eq = torch.zeros((3, hidden), dtype=torch.float32, device="xpu")
    for slot in range(topk):
        for e in range(num_experts):
            mask = ti_eq[:, slot] == e
            if not mask.any():
                continue
            xq_e = quant_act_ref(x_eq[mask], hidden, a1_eq[e])
            g1 = (xq_e @ w1_dq_fp32[e].t()).to(torch.bfloat16).float()
            inter_bf16 = (torch.nn.functional.silu(g1[:, :inter]) * g1[:, inter:]).to(
                torch.bfloat16
            )
            iq_e = quant_act_ref(inter_bf16, inter, a2_s[e])
            g2 = (iq_e @ w2_dq_fp32[e].t()).to(torch.bfloat16).float()
            acc_eq[mask] += g2 * tw_eq[mask, slot : slot + 1]
    torch.testing.assert_close(
        out_eq,
        acc_eq.to(torch.bfloat16),
        rtol=_XE2_MOE_BF16_RTOL,
        atol=_XE2_MOE_BF16_ATOL,
    )

    g = torch.xpu.XPUGraph()
    out_g = torch.empty_like(out_dyn)
    torch.xpu.synchronize()
    with torch.xpu.graph(g):
        out_g.copy_(
            fused_experts(
                x,
                w1_q,
                w2_q,
                topk_w,
                topk_i,
                use_int8_w8a8=True,
                w1_scale=w1_s,
                w2_scale=w2_s,
            )
        )
    g.replay()
    torch.xpu.synchronize()
    torch.testing.assert_close(out_g, out_dyn, rtol=0, atol=0)

    # 4. Numerics & boundary guards:
    #    - 0 * (2^80 * 2^80) must return exact 0.0 (not NaN) via sequential (acc * s_a) * s_b
    #    - N=80 (N % 32 == 16), K=96 (Tile_32_64_32), avg_m=64 (Tile_64_128_64), [E, 1, 2]
    #    - Rejected N=48, N=68, K=16, N=0, K=0; total_m=0 early return; SO-6 > 2^31 stride
    rows4 = torch.ones((4,), dtype=torch.int32, device="xpu")
    qa_zero = torch.zeros((4, 128), dtype=torch.int8, device="xpu")
    wb_zero = (
        torch.ones((4, 128, 128), dtype=torch.int8, device="xpu")
        .transpose(1, 2)
        .contiguous()
        .transpose(1, 2)
    )
    sa_huge = torch.full((4, 1), 2.0**80, dtype=torch.float32, device="xpu")
    sw_huge = torch.full((4, 128), 2.0**80, dtype=torch.float32, device="xpu")
    out_zero = torch.empty((4, 128), dtype=torch.bfloat16, device="xpu")
    torch.ops.sgl_kernel.moe_grouped_mm_nt_xe20_int8_w8a8(
        out_zero, qa_zero, sa_huge, wb_zero, sw_huge, None, rows4, 4
    )
    torch.testing.assert_close(
        out_zero,
        torch.zeros((4, 128), dtype=torch.bfloat16, device="xpu"),
        rtol=0,
        atol=0,
    )

    # Cover Tile_32_64_32 (K=96, N=80), Tile_64_128_64 (avg_m=64), Tile_128_128_64 (avg_m=128),
    # Tile_256_128_64 (avg_m=384), N=96 tail, and blocked Tile_64_128_64 ([E, 1, 2])
    for e_c, m_c, n_c, k_c, s_shape in (
        (4, 1, 80, 96, (4, 80)),
        (2, 64, 96, 128, (2, 96)),
        (2, 64, 256, 128, (2, 256)),
        (2, 128, 256, 128, (2, 256)),
        (2, 384, 256, 128, (2, 256)),
        (4, 64, 256, 128, (4, 1, 2)),
    ):
        r_c = torch.full((e_c,), m_c, dtype=torch.int32, device="xpu")
        qa_c = torch.randint(
            -100, 100, (e_c * m_c, k_c), dtype=torch.int8, device="xpu"
        )
        sa_c = (
            torch.rand(
                (e_c * m_c, 1 if len(s_shape) == 2 else s_shape[2]),
                dtype=torch.float32,
                device="xpu",
            )
            * 0.02
            + 0.005
        )
        wb_c = torch.randint(-100, 100, (e_c, n_c, k_c), dtype=torch.int8, device="xpu")
        sw_c = torch.rand(s_shape, dtype=torch.float32, device="xpu") * 0.02 + 0.005
        out_c = torch.empty((e_c * m_c, n_c), dtype=torch.bfloat16, device="xpu")
        torch.ops.sgl_kernel.moe_grouped_mm_nt_xe20_int8_w8a8(
            out_c,
            qa_c,
            sa_c,
            wb_c.transpose(1, 2).contiguous().transpose(1, 2),
            sw_c,
            None,
            r_c,
            e_c,
        )
        if len(s_shape) == 2:
            a_dq_c = qa_c.float() * sa_c
            w_dq_c = wb_c.float() * sw_c.unsqueeze(-1)
        else:
            a_dq_c = qa_c.float() * sa_c.repeat_interleave(k_c // s_shape[2], dim=1)
            w_dq_c = wb_c.float() * sw_c.repeat_interleave(
                n_c, dim=1
            ).repeat_interleave(k_c // s_shape[2], dim=2)
        ref_c = torch.cat(
            [a_dq_c[e * m_c : (e + 1) * m_c] @ w_dq_c[e].t() for e in range(e_c)],
            dim=0,
        ).to(torch.bfloat16)
        torch.testing.assert_close(
            out_c, ref_c, rtol=_XE2_MOE_BF16_RTOL, atol=_XE2_MOE_BF16_ATOL
        )

    for bad_n, bad_k in ((48, 128), (68, 128), (128, 16), (0, 128), (128, 0)):
        with pytest.raises(RuntimeError):
            torch.ops.sgl_kernel.moe_grouped_mm_nt_xe20_int8_w8a8(
                torch.empty((4, bad_n), dtype=torch.bfloat16, device="xpu"),
                torch.zeros((4, bad_k), dtype=torch.int8, device="xpu"),
                torch.ones((4, 1), dtype=torch.float32, device="xpu"),
                torch.zeros((4, bad_n, bad_k), dtype=torch.int8, device="xpu"),
                torch.ones((4, 1), dtype=torch.float32, device="xpu"),
                None,
                rows4,
                4,
            )

    # Odd expert prefix (rows=[1, 1, 3]) with K=32 and N=80 (misaligned expert A and D offsets)
    # plus an unaligned output slice view (out_big[1:])
    r_odd = torch.tensor([1, 1, 3], dtype=torch.int32, device="xpu")
    qa_odd = torch.randint(-100, 100, (5, 32), dtype=torch.int8, device="xpu")
    sa_odd = torch.rand((5, 1), dtype=torch.float32, device="xpu") * 0.02 + 0.005
    wb_odd = torch.randint(-100, 100, (3, 80, 32), dtype=torch.int8, device="xpu")
    sw_odd = torch.rand((3, 80), dtype=torch.float32, device="xpu") * 0.02 + 0.005
    out_odd_big = torch.empty((6, 80), dtype=torch.bfloat16, device="xpu")
    out_odd = out_odd_big[1:]  # base offset 160B (not 64B aligned)
    torch.ops.sgl_kernel.moe_grouped_mm_nt_xe20_int8_w8a8(
        out_odd,
        qa_odd,
        sa_odd,
        wb_odd.transpose(1, 2).contiguous().transpose(1, 2),
        sw_odd,
        None,
        r_odd,
        3,
    )
    a_dq_odd = qa_odd.float() * sa_odd
    w_dq_odd = wb_odd.float() * sw_odd.unsqueeze(-1)
    ref_odd = torch.cat(
        [
            a_dq_odd[0:1] @ w_dq_odd[0].t(),
            a_dq_odd[1:2] @ w_dq_odd[1].t(),
            a_dq_odd[2:5] @ w_dq_odd[2].t(),
        ],
        dim=0,
    ).to(torch.bfloat16)
    torch.testing.assert_close(
        out_odd, ref_odd, rtol=_XE2_MOE_BF16_RTOL, atol=_XE2_MOE_BF16_ATOL
    )

    # Tiny positive static scale (1e-12 < 1e-10) must NOT be clamped differently in quantize vs GEMM
    x_tiny = torch.full((4, 64), 1e-11, dtype=torch.bfloat16, device="xpu")
    q_tiny = torch.empty((4, 64), dtype=torch.int8, device="xpu")
    s_tiny = torch.full((1,), 1e-12, dtype=torch.float32, device="xpu")
    torch.ops.sgl_kernel.moe_quantize_int8_rows(x_tiny, q_tiny, None, s_tiny, None)
    assert (
        q_tiny == 10
    ).all(), f"Expected exact 1e-11 / 1e-12 = 10, got {q_tiny[0, :4]}"

    # Static scale shape validation: [E, 1] accepted, [1, E] and wrong length rejected
    rpe_s = torch.tensor([2, 2], dtype=torch.int32, device="xpu")
    torch.ops.sgl_kernel.moe_quantize_int8_rows(
        x_tiny,
        q_tiny,
        None,
        torch.tensor([[1e-12], [1e-12]], dtype=torch.float32, device="xpu"),
        rpe_s,
    )
    for bad_shape in ((1, 2), (3,), (0,), (1, 1, 1)):
        with pytest.raises(RuntimeError, match="static_scale must be scalar"):
            torch.ops.sgl_kernel.moe_quantize_int8_rows(
                x_tiny,
                q_tiny,
                None,
                torch.ones(bad_shape, dtype=torch.float32, device="xpu"),
                rpe_s,
            )

    # Large-K INT32 accumulator overflow guard (K=131072 * 128 * 128 > INT32_MAX)
    with pytest.raises(RuntimeError, match="int32 accumulation"):
        torch.ops.sgl_kernel.moe_grouped_mm_nt_xe20_int8_w8a8(
            torch.empty((1, 64), dtype=torch.bfloat16, device="xpu"),
            torch.zeros((1, 131072), dtype=torch.int8, device="xpu"),
            torch.ones((1, 1), dtype=torch.float32, device="xpu"),
            torch.zeros((1, 64, 131072), dtype=torch.int8, device="xpu")
            .transpose(1, 2)
            .contiguous()
            .transpose(1, 2),
            torch.ones((1, 1), dtype=torch.float32, device="xpu"),
            None,
            torch.tensor([1], dtype=torch.int32, device="xpu"),
            1,
        )
    torch.ops.sgl_kernel.moe_grouped_mm_nt_xe20_int8_w8a8(
        torch.empty((0, 128), dtype=torch.bfloat16, device="xpu"),
        torch.empty((0, 128), dtype=torch.int8, device="xpu"),
        torch.empty((0, 1), dtype=torch.float32, device="xpu"),
        wb_zero,
        torch.ones((4, 1), dtype=torch.float32, device="xpu"),
        None,
        torch.zeros((4,), dtype=torch.int32, device="xpu"),
        4,
    )

    # 1D act_scales of length E is unambiguously per-expert even when total_m == E,
    # while non-per-tensor, non-per-expert 1D act_scales (e.g. [M_total] != E) are rejected.
    rows_pe = torch.tensor([2, 0, 1, 1], dtype=torch.int32, device="xpu")
    qa_pe = torch.randint(-64, 64, (4, 64), dtype=torch.int8, device="xpu")
    wb_pe = (
        torch.randint(-64, 64, (4, 64, 64), dtype=torch.int8, device="xpu")
        .transpose(1, 2)
        .contiguous()
        .transpose(1, 2)
    )
    sa_pe = torch.tensor([0.01, 0.05, 0.02, 0.03], dtype=torch.float32, device="xpu")
    sw_pe = torch.full((4, 64), 0.02, dtype=torch.float32, device="xpu")
    out_pe = torch.empty((4, 64), dtype=torch.bfloat16, device="xpu")
    torch.ops.sgl_kernel.moe_grouped_mm_nt_xe20_int8_w8a8(
        out_pe, qa_pe, sa_pe, wb_pe, sw_pe, None, rows_pe, 4
    )
    sa_pe_2d = torch.tensor(
        [[0.01], [0.01], [0.02], [0.03]], dtype=torch.float32, device="xpu"
    )
    out_pe_ref = torch.empty_like(out_pe)
    torch.ops.sgl_kernel.moe_grouped_mm_nt_xe20_int8_w8a8(
        out_pe_ref, qa_pe, sa_pe_2d, wb_pe, sw_pe, None, rows_pe, 4
    )
    torch.testing.assert_close(out_pe, out_pe_ref, rtol=0.0, atol=0.0)
    with pytest.raises(RuntimeError, match="Unsupported act_scales shape"):
        torch.ops.sgl_kernel.moe_grouped_mm_nt_xe20_int8_w8a8(
            out_pe,
            qa_pe,
            torch.ones((4,), dtype=torch.float32, device="xpu"),
            wb_pe[:2],
            sw_pe[:2],
            None,
            torch.tensor([2, 2], dtype=torch.int32, device="xpu"),
            2,
        )

    # SO-5: Xe2 2D block-surface height limit (2^24 rows) must be rejected before launch
    # (uses N=1, K=1 so this per-commit guard check allocates only ~48 MiB).
    with pytest.raises(RuntimeError, match="2\\^24"):
        torch.ops.sgl_kernel.moe_grouped_mm_nt_xe20_int8_w8a8(
            torch.empty(((1 << 24) + 1, 1), dtype=torch.bfloat16, device="xpu"),
            torch.empty(((1 << 24) + 1, 1), dtype=torch.int8, device="xpu"),
            torch.ones((1,), dtype=torch.float32, device="xpu"),
            wb_pe[:1],
            sw_pe[:1],
            None,
            torch.tensor([(1 << 24) + 1], dtype=torch.int32, device="xpu"),
            1,
        )
    torch.xpu.empty_cache()

    # SO-6 (per-commit, cheap): unused wide stride > 2^31 catches launcher int32 truncation
    # without allocating a >2 GiB buffer (real E=2 crossing lives in the large-memory test below).
    wide_stride_b = (1 << 31) + 128
    rows_e1_cheap = torch.tensor([4], dtype=torch.int32, device="xpu")
    qa_e1 = torch.randint(-100, 100, (4, 128), dtype=torch.int8, device="xpu")
    sa_e1 = torch.full((4, 1), 0.02, dtype=torch.float32, device="xpu")
    wb_e1 = (
        torch.randint(-100, 100, (1, 128, 128), dtype=torch.int8, device="xpu")
        .transpose(1, 2)
        .contiguous()
        .transpose(1, 2)
    )
    sw_e1 = torch.full((1, 1, 1), 0.02, dtype=torch.float32, device="xpu")
    out_i8_ref = torch.empty((4, 128), dtype=torch.bfloat16, device="xpu")
    out_i8_wide = torch.empty_like(out_i8_ref)
    torch.ops.sgl_kernel.moe_grouped_mm_nt_xe20_int8_w8a8(
        out_i8_ref, qa_e1, sa_e1, wb_e1, sw_e1, None, rows_e1_cheap, 1
    )
    wb_wide = torch.as_strided(wb_e1, (1, 128, 128), (wide_stride_b, 1, 128))
    sw_wide = torch.as_strided(sw_e1, (1, 1, 1), (wide_stride_b, 1, 1))
    torch.ops.sgl_kernel.moe_grouped_mm_nt_xe20_int8_w8a8(
        out_i8_wide, qa_e1, sa_e1, wb_wide, sw_wide, None, rows_e1_cheap, 1
    )
    torch.testing.assert_close(out_i8_wide, out_i8_ref, rtol=0, atol=0)


@pytest.mark.skipif(
    not utils.is_xe2_device() or not os.environ.get("SGL_RUN_LARGE_MEM_TESTS"),
    reason="Set SGL_RUN_LARGE_MEM_TESTS=1 on Xe2 to run >2 GiB SO-5/SO-6 tests",
)
def test_moe_grouped_mm_int8_w8a8_large_memory_bounds():
    # Real E=2 >2^31 SO-6 crossing (~2 GiB backing buffer)
    wide_stride_b = (1 << 31) + 128
    rows_e2 = torch.tensor([4, 4], dtype=torch.int32, device="xpu")
    qa_e2 = torch.randint(-100, 100, (8, 128), dtype=torch.int8, device="xpu")
    sa_e2 = torch.full((8, 1), 0.02, dtype=torch.float32, device="xpu")
    wb_e2 = (
        torch.randint(-100, 100, (2, 128, 128), dtype=torch.int8, device="xpu")
        .transpose(1, 2)
        .contiguous()
        .transpose(1, 2)
    )
    sw_e2 = torch.full((2, 1, 1), 0.02, dtype=torch.float32, device="xpu")
    out_ref = torch.empty((8, 128), dtype=torch.bfloat16, device="xpu")
    out_wide = torch.empty_like(out_ref)
    torch.ops.sgl_kernel.moe_grouped_mm_nt_xe20_int8_w8a8(
        out_ref, qa_e2, sa_e2, wb_e2, sw_e2, None, rows_e2, 2
    )
    backing_b = torch.empty(
        (wide_stride_b + 128 * 128,), dtype=torch.int8, device="xpu"
    )
    wb_wide = torch.as_strided(backing_b, (2, 128, 128), (wide_stride_b, 1, 128))
    wb_wide.copy_(wb_e2)
    torch.ops.sgl_kernel.moe_grouped_mm_nt_xe20_int8_w8a8(
        out_wide, qa_e2, sa_e2, wb_wide, sw_e2, None, rows_e2, 2
    )
    del wb_wide, backing_b
    torch.xpu.empty_cache()
    torch.testing.assert_close(out_wide, out_ref, rtol=0, atol=0)

    # Real N=64, K=32, M=2^24+1 SO-5 D-surface height guard (~2.5 GiB)
    over_rows = (1 << 24) + 1
    out_big = torch.empty((over_rows, 64), dtype=torch.bfloat16, device="xpu")
    qa_big = torch.empty((over_rows, 32), dtype=torch.int8, device="xpu")
    wb_64x32 = (
        torch.zeros((1, 64, 32), dtype=torch.int8, device="xpu")
        .transpose(1, 2)
        .contiguous()
        .transpose(1, 2)
    )
    with pytest.raises(RuntimeError, match="2\\^24"):
        torch.ops.sgl_kernel.moe_grouped_mm_nt_xe20_int8_w8a8(
            out_big,
            qa_big,
            torch.ones((1,), dtype=torch.float32, device="xpu"),
            wb_64x32,
            torch.ones((1, 1), dtype=torch.float32, device="xpu"),
            None,
            torch.tensor([over_rows], dtype=torch.int32, device="xpu"),
            1,
        )
    del out_big, qa_big
    torch.xpu.empty_cache()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
