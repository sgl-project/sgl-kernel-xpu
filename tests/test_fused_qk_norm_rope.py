# Test for fused QK normalization and RoPE
# Adapted from the CUDA implementation in sglang

import math
import sys

import pytest
import sgl_kernel
import torch
import utils
from test_rope_utils import create_cos_sin_cache

precision = {
    torch.bfloat16: 1e-2,
    torch.float16: 1e-3,
    torch.float32: 1e-5,
}
device = utils.get_device()
ref_device = utils.get_reference_device()


def llama_rms_norm(x, w, eps=1e-6):
    """PyTorch reference implementation of RMS normalization."""
    orig_dtype = x.dtype
    x = x.float()
    variance = x.pow(2).mean(dim=-1, keepdim=True)
    x = x * torch.rsqrt(variance + eps)
    x = x * w.float()
    x = x.to(orig_dtype)
    return x


def apply_rotary_emb_native(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    is_neox_style: bool,
) -> torch.Tensor:
    """
    Native PyTorch rotary embedding implementation.
    Args:
        x: [num_tokens, num_heads, head_size]
        cos: [num_tokens, rotary_dim // 2]
        sin: [num_tokens, rotary_dim // 2]
        is_neox_style: Whether to use Neox-style or interleaved style
    """
    cos = cos.unsqueeze(-2).to(x.dtype)
    sin = sin.unsqueeze(-2).to(x.dtype)

    if is_neox_style:
        # Neox style: split in half along head dimension
        x1, x2 = torch.chunk(x, 2, dim=-1)
    else:
        # Interleaved style: even and odd indices
        x1 = x[..., ::2]
        x2 = x[..., 1::2]

    o1 = x1 * cos - x2 * sin
    o2 = x2 * cos + x1 * sin

    if is_neox_style:
        return torch.cat((o1, o2), dim=-1)
    else:
        return torch.stack((o1, o2), dim=-1).flatten(-2)


def compute_inv_freq_yarn(
    head_dim: int,
    rotary_dim: int,
    base: float,
    factor: float,
    low_freq_factor: float,
    high_freq_factor: float,
):
    """Compute inverse frequencies for YARN RoPE."""
    inv_freq = 1.0 / (
        base
        ** (
            torch.arange(0, rotary_dim, 2, dtype=torch.float32, device=ref_device)
            / rotary_dim
        )
    )

    if factor != 1.0:
        # YARN scaling
        dim_range = torch.arange(
            0, rotary_dim, 2, dtype=torch.float32, device=ref_device
        )

        # Compute linear interpolation factor
        linear_func = (dim_range - low_freq_factor) / (
            high_freq_factor - low_freq_factor
        )
        ramp_func = torch.clamp(linear_func, 0.0, 1.0)

        inv_freq_extrapolation = inv_freq
        inv_freq_interpolation = inv_freq / factor

        inv_freq = (
            inv_freq_interpolation * (1.0 - ramp_func)
            + inv_freq_extrapolation * ramp_func
        )

    return inv_freq


def fused_qk_norm_rope_reference(
    qkv: torch.Tensor,
    num_heads_q: int,
    num_heads_k: int,
    num_heads_v: int,
    head_dim: int,
    eps: float,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    base: float,
    is_neox: bool,
    position_ids: torch.Tensor,
    factor: float = 1.0,
    low: float = 1.0,
    high: float = 1.0,
    attention_factor: float = 1.0,
    rotary_dim: int = None,
) -> torch.Tensor:
    """
    Reference implementation in PyTorch for testing.

    Args:
        qkv: [num_tokens, (num_heads_q + num_heads_k + num_heads_v) * head_dim]
        Other args match the kernel interface
    """
    if rotary_dim is None:
        rotary_dim = head_dim

    num_tokens = qkv.shape[0]
    total_heads = num_heads_q + num_heads_k + num_heads_v

    # Reshape QKV to separate Q, K, V
    qkv_reshaped = qkv.view(num_tokens, total_heads, head_dim)

    q = qkv_reshaped[:, :num_heads_q, :]
    k = qkv_reshaped[:, num_heads_q : num_heads_q + num_heads_k, :]
    v = qkv_reshaped[:, num_heads_q + num_heads_k :, :]

    # Apply RMSNorm to Q and K
    q_normalized = llama_rms_norm(q, q_weight, eps)
    k_normalized = llama_rms_norm(k, k_weight, eps)

    # Compute RoPE frequencies
    inv_freq = compute_inv_freq_yarn(head_dim, rotary_dim, base, factor, low, high)

    # Compute cos and sin for each position. Ensure both tensors are on the
    # same device to avoid cross-device ops (tests sometimes pass CPU tensors
    # as reference while inv_freq is constructed on `device`).
    positions = position_ids.to(torch.float32)
    inv_freq = inv_freq.to(positions.device)
    freqs = torch.outer(positions, inv_freq)
    cos = freqs.cos()
    sin = freqs.sin()

    # Apply attention factor
    cos = cos * attention_factor
    sin = sin * attention_factor

    # Apply RoPE to Q and K (only to rotary_dim portion)
    q_rot = q_normalized[..., :rotary_dim]
    q_pass = q_normalized[..., rotary_dim:]
    q_rot = apply_rotary_emb_native(q_rot, cos, sin, is_neox)
    q_final = torch.cat([q_rot, q_pass], dim=-1)

    k_rot = k_normalized[..., :rotary_dim]
    k_pass = k_normalized[..., rotary_dim:]
    k_rot = apply_rotary_emb_native(k_rot, cos, sin, is_neox)
    k_final = torch.cat([k_rot, k_pass], dim=-1)

    # Concatenate Q, K, V back together
    result = torch.cat([q_final, k_final, v], dim=1)
    result = result.view(num_tokens, total_heads * head_dim)

    return result


def fused_qk_norm_rope_with_cache_reference(
    q: torch.Tensor,
    k: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    is_neox: bool,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference implementation for the cache-based fused QK norm + RoPE path."""
    head_dim = q.shape[-1]
    rope_dim = cos_sin_cache.shape[-1]
    positions = positions.flatten()
    flat_tokens = positions.numel()

    assert rope_dim % 2 == 0
    assert rope_dim <= head_dim

    cos_cache, sin_cache = cos_sin_cache.chunk(2, dim=-1)
    cos = cos_cache[positions].to(q.dtype)
    sin = sin_cache[positions].to(q.dtype)

    q_view = q.reshape(flat_tokens, -1, head_dim)
    k_view = k.reshape(flat_tokens, -1, head_dim)

    q_norm = llama_rms_norm(q_view, q_weight, eps)
    k_norm = llama_rms_norm(k_view, k_weight, eps)

    q_rot = q_norm[..., :rope_dim]
    q_pass = q_norm[..., rope_dim:]
    q_rot = apply_rotary_emb_native(q_rot, cos, sin, is_neox)
    q_out = torch.cat((q_rot, q_pass), dim=-1).reshape(q.shape)

    k_rot = k_norm[..., :rope_dim]
    k_pass = k_norm[..., rope_dim:]
    k_rot = apply_rotary_emb_native(k_rot, cos, sin, is_neox)
    k_out = torch.cat((k_rot, k_pass), dim=-1).reshape(k.shape)

    return q_out, k_out


@pytest.mark.parametrize("num_tokens", [1, 7, 32, 128])
@pytest.mark.parametrize("num_heads_q", [8, 32, 64])
@pytest.mark.parametrize("num_heads_k", [4, 8])
@pytest.mark.parametrize("num_heads_v", [4, 8])
@pytest.mark.parametrize("head_dim", [64, 96, 128])
@pytest.mark.parametrize("is_neox", [True, False])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_fused_qk_norm_rope_basic(
    num_tokens, num_heads_q, num_heads_k, num_heads_v, head_dim, is_neox, dtype
):
    """Test basic fused QK norm + RoPE without YARN."""
    torch.random.manual_seed(42)
    eps = 1e-6
    base = 10000.0
    factor = 1.0
    low = 1.0
    high = 1.0
    attention_factor = 1.0
    rotary_dim = head_dim

    total_heads = num_heads_q + num_heads_k + num_heads_v

    # Create input tensors
    qkv = torch.randn(num_tokens, total_heads * head_dim, dtype=dtype, device=device)
    q_weight = torch.randn(head_dim, dtype=dtype, device=device)
    k_weight = torch.randn(head_dim, dtype=dtype, device=device)
    position_ids = torch.arange(num_tokens, dtype=torch.int32, device=device)

    # Create a copy for reference
    qkv_ref = qkv.clone().float().to(ref_device)
    q_weight_ref = q_weight.clone().float().to(ref_device)
    k_weight_ref = k_weight.clone().float().to(ref_device)
    position_ids_ref = position_ids.clone().to(ref_device)

    # Compute reference output
    output_ref = fused_qk_norm_rope_reference(
        qkv_ref,
        num_heads_q,
        num_heads_k,
        num_heads_v,
        head_dim,
        eps,
        q_weight_ref,
        k_weight_ref,
        base,
        is_neox,
        position_ids_ref,
        factor,
        low,
        high,
        attention_factor,
        rotary_dim,
    ).to(dtype)

    # Run kernel (in-place operation)
    sgl_kernel.fused_qk_norm_rope(
        qkv,
        num_heads_q,
        num_heads_k,
        num_heads_v,
        head_dim,
        eps,
        q_weight,
        k_weight,
        base,
        is_neox,
        position_ids,
        factor,
        low,
        high,
        attention_factor,
        rotary_dim,
    )

    # Compare results
    torch.testing.assert_close(
        qkv.cpu(), output_ref.cpu(), rtol=precision[dtype], atol=precision[dtype]
    )


@pytest.mark.parametrize("num_tokens", [32, 128])
@pytest.mark.parametrize("head_dim", [96, 128, 256])
@pytest.mark.parametrize("is_neox", [True, False])
@pytest.mark.parametrize("dtype", [torch.bfloat16])
def test_fused_qk_norm_rope_yarn(num_tokens, head_dim, is_neox, dtype):
    """Test fused QK norm + RoPE with YARN scaling."""
    torch.random.manual_seed(42)
    num_heads_q = 32
    num_heads_k = 8
    num_heads_v = 8
    eps = 1e-6
    base = 10000.0
    factor = 2.0  # YARN factor
    low = 8.0
    high = 1024.0
    attention_factor = 0.707  # sqrt(0.5)
    rotary_dim = head_dim

    total_heads = num_heads_q + num_heads_k + num_heads_v

    # Create input tensors
    qkv = torch.randn(num_tokens, total_heads * head_dim, dtype=dtype, device=device)
    q_weight = torch.randn(head_dim, dtype=dtype, device=device)
    k_weight = torch.randn(head_dim, dtype=dtype, device=device)
    position_ids = torch.arange(num_tokens, dtype=torch.int32, device=device)

    # Create a copy for reference
    qkv_ref = qkv.clone().float().to(ref_device)
    q_weight_ref = q_weight.clone().float().to(ref_device)
    k_weight_ref = k_weight.clone().float().to(ref_device)
    position_ids_ref = position_ids.clone().to(ref_device)

    # Compute reference output
    output_ref = fused_qk_norm_rope_reference(
        qkv_ref,
        num_heads_q,
        num_heads_k,
        num_heads_v,
        head_dim,
        eps,
        q_weight_ref,
        k_weight_ref,
        base,
        is_neox,
        position_ids_ref,
        factor,
        low,
        high,
        attention_factor,
        rotary_dim,
    ).to(dtype)

    # Run kernel (in-place operation)
    sgl_kernel.fused_qk_norm_rope(
        qkv,
        num_heads_q,
        num_heads_k,
        num_heads_v,
        head_dim,
        eps,
        q_weight,
        k_weight,
        base,
        is_neox,
        position_ids,
        factor,
        low,
        high,
        attention_factor,
        rotary_dim,
    )

    # Compare results - use slightly relaxed tolerance for YARN
    torch.testing.assert_close(
        qkv.cpu(),
        output_ref.cpu(),
        rtol=precision[dtype] * 2,
        atol=precision[dtype] * 2,
    )


@pytest.mark.parametrize("num_tokens", [64])
@pytest.mark.parametrize("head_dim", [128])
@pytest.mark.parametrize("rotary_dim", [32, 64])
@pytest.mark.parametrize("dtype", [torch.bfloat16])
def test_fused_qk_norm_rope_partial_rotary(num_tokens, head_dim, rotary_dim, dtype):
    """Test with partial rotary dimensions (rotary_dim < head_dim)."""
    torch.random.manual_seed(42)
    num_heads_q = 16
    num_heads_k = 4
    num_heads_v = 4
    eps = 1e-6
    base = 10000.0
    is_neox = True
    factor = 1.0
    low = 1.0
    high = 1.0
    attention_factor = 1.0

    total_heads = num_heads_q + num_heads_k + num_heads_v

    # Create input tensors
    qkv = torch.randn(num_tokens, total_heads * head_dim, dtype=dtype, device=device)
    q_weight = torch.randn(head_dim, dtype=dtype, device=device)
    k_weight = torch.randn(head_dim, dtype=dtype, device=device)
    position_ids = torch.arange(num_tokens, dtype=torch.int32, device=device)

    # Create a copy for reference
    qkv_ref = qkv.clone().float().to(ref_device)
    q_weight_ref = q_weight.clone().float().to(ref_device)
    k_weight_ref = k_weight.clone().float().to(ref_device)
    position_ids_ref = position_ids.clone().to(ref_device)

    # Compute reference output
    output_ref = fused_qk_norm_rope_reference(
        qkv_ref,
        num_heads_q,
        num_heads_k,
        num_heads_v,
        head_dim,
        eps,
        q_weight_ref,
        k_weight_ref,
        base,
        is_neox,
        position_ids_ref,
        factor,
        low,
        high,
        attention_factor,
        rotary_dim,
    ).to(dtype)

    # Run kernel (in-place operation)
    sgl_kernel.fused_qk_norm_rope(
        qkv,
        num_heads_q,
        num_heads_k,
        num_heads_v,
        head_dim,
        eps,
        q_weight,
        k_weight,
        base,
        is_neox,
        position_ids,
        factor,
        low,
        high,
        attention_factor,
        rotary_dim,
    )

    # Compare results
    torch.testing.assert_close(
        qkv.cpu(), output_ref.cpu(), rtol=precision[dtype], atol=precision[dtype]
    )


@pytest.mark.parametrize("num_tokens", [1, 2, 4, 8])
@pytest.mark.parametrize(
    "num_heads_q,num_heads_k,num_heads_v",
    [
        (2, 2, 2),
        (1, 1, 1),
        (4, 2, 2),
        (8, 4, 2),
    ],
)
@pytest.mark.parametrize("head_dim", [64, 96, 128, 256])
@pytest.mark.parametrize("is_neox", [True, False])
def test_fused_qk_norm_rope_fp8_e4m3(
    num_tokens, num_heads_q, num_heads_k, num_heads_v, head_dim, is_neox
):
    """Test fused QK norm + RoPE with FP8_E4M3 dtype."""
    torch.random.manual_seed(42)
    dtype = torch.float8_e4m3fn
    eps = 1e-6
    base = 10000.0
    factor = 1.0
    low = 1.0
    high = 1.0
    attention_factor = 1.0
    rotary_dim = head_dim

    total_heads = num_heads_q + num_heads_k + num_heads_v

    # Create input tensors in float32 first, then convert to FP8
    qkv_f32 = torch.randn(
        num_tokens, total_heads * head_dim, dtype=torch.float32, device=device
    )
    # Clamp to FP8 representable range to avoid infinities/NaNs on conversion
    qkv_f32 = qkv_f32.clamp(-448.0, 448.0)
    qkv = qkv_f32.to(dtype)

    q_weight_f32 = torch.randn(head_dim, dtype=torch.float32, device=device)
    q_weight_f32 = q_weight_f32.clamp(-448.0, 448.0)
    q_weight = q_weight_f32.to(dtype)

    k_weight_f32 = torch.randn(head_dim, dtype=torch.float32, device=device)
    k_weight_f32 = k_weight_f32.clamp(-448.0, 448.0)
    k_weight = k_weight_f32.to(dtype)

    position_ids = torch.arange(num_tokens, dtype=torch.int32, device=device)

    # Create a copy for reference from FP8-dequantized values
    qkv_ref = qkv.to(torch.float32).clone().cpu()
    q_weight_ref = q_weight.to(torch.float32).clone().cpu()
    k_weight_ref = k_weight.to(torch.float32).clone().cpu()
    position_ids_ref = position_ids.clone().cpu()

    # Compute reference output on CPU
    output_ref = fused_qk_norm_rope_reference(
        qkv_ref,
        num_heads_q,
        num_heads_k,
        num_heads_v,
        head_dim,
        eps,
        q_weight_ref,
        k_weight_ref,
        base,
        is_neox,
        position_ids_ref,
        factor,
        low,
        high,
        attention_factor,
        rotary_dim,
    ).to(device)

    # Run kernel (in-place operation)
    sgl_kernel.fused_qk_norm_rope(
        qkv,
        num_heads_q,
        num_heads_k,
        num_heads_v,
        head_dim,
        eps,
        q_weight,
        k_weight,
        base,
        is_neox,
        position_ids,
        factor,
        low,
        high,
        attention_factor,
        rotary_dim,
    )

    # Compare results - use relaxed tolerance for FP8
    # FP8 has limited precision, so we need higher tolerance
    torch.testing.assert_close(qkv.to(torch.float32), output_ref, rtol=5e-2, atol=5e-2)


@pytest.mark.parametrize(
    "use_4d,batch_size,seq_len,num_qo_heads,num_kv_heads,head_dim,rope_dim,is_neox,dtype,position_dtype,cache_dtype",
    [
        (
            False,
            3,
            None,
            4,
            2,
            64,
            32,
            False,
            torch.bfloat16,
            torch.int32,
            torch.float32,
        ),
        (
            False,
            4,
            None,
            6,
            2,
            96,
            96,
            True,
            torch.bfloat16,
            torch.int32,
            torch.float32,
        ),
        # not lane-aligned cases take the CTA fallback path.
        (
            False,
            4,
            None,
            6,
            2,
            96,
            32,
            True,
            torch.bfloat16,
            torch.int32,
            torch.float32,
        ),
        (
            False,
            4,
            None,
            6,
            2,
            96,
            32,
            False,
            torch.bfloat16,
            torch.int32,
            torch.float32,
        ),
        # rope_dim=36 is lane-aligned but rotary_lanes=6 is not a power of
        # two, fallback to CTA path.
        (
            False,
            4,
            None,
            6,
            2,
            96,
            36,
            True,
            torch.bfloat16,
            torch.int32,
            torch.float32,
        ),
        (
            False,
            5,
            None,
            8,
            4,
            128,
            64,
            True,
            torch.float16,
            torch.int64,
            torch.float32,
        ),
        (
            True,
            2,
            4,
            16,
            4,
            128,
            128,
            False,
            torch.bfloat16,
            torch.int32,
            torch.float32,
        ),
        (True, 1, 8, 32, 8, 256, 128, True, torch.float16, torch.int64, torch.float32),
        # bf16 cos_sin_cache coverage (fused_inplace_qknorm_rope-only feature):
        # one neox + 3D case, one non-neox + 4D case.
        (
            False,
            4,
            None,
            6,
            2,
            96,
            96,
            True,
            torch.bfloat16,
            torch.int32,
            torch.bfloat16,
        ),
        (
            True,
            2,
            4,
            16,
            4,
            128,
            128,
            False,
            torch.bfloat16,
            torch.int32,
            torch.bfloat16,
        ),
    ],
)
def test_fused_qk_norm_rope_with_cache(
    use_4d,
    batch_size,
    seq_len,
    num_qo_heads,
    num_kv_heads,
    head_dim,
    rope_dim,
    is_neox,
    dtype,
    position_dtype,
    cache_dtype,
):
    """Test fused QK norm + RoPE with a precomputed cos/sin cache."""
    torch.random.manual_seed(42)

    assert rope_dim <= head_dim

    if use_4d:
        assert seq_len is not None
        q = torch.randn(
            batch_size, seq_len, num_qo_heads, head_dim, dtype=dtype, device=device
        )
        k = torch.randn(
            batch_size, seq_len, num_kv_heads, head_dim, dtype=dtype, device=device
        )
        num_tokens = batch_size * seq_len
    else:
        q = torch.randn(batch_size, num_qo_heads, head_dim, dtype=dtype, device=device)
        k = torch.randn(batch_size, num_kv_heads, head_dim, dtype=dtype, device=device)
        num_tokens = batch_size

    q_weight = torch.randn(head_dim, dtype=dtype, device=device)
    k_weight = torch.randn(head_dim, dtype=dtype, device=device)
    positions = torch.arange(num_tokens, dtype=position_dtype, device=device)
    cos_sin_cache = create_cos_sin_cache(
        rope_dim, max_position=num_tokens + 1, dtype=cache_dtype
    )

    q_ref, k_ref = fused_qk_norm_rope_with_cache_reference(
        q.clone().float(),
        k.clone().float(),
        q_weight.clone().float(),
        k_weight.clone().float(),
        cos_sin_cache,
        positions,
        is_neox,
    )

    q_test = q.clone()
    k_test = k.clone()
    sgl_kernel.fused_inplace_qknorm_rope(
        q_test,
        k_test,
        q_weight,
        k_weight,
        cos_sin_cache,
        positions,
        is_neox,
    )

    torch.testing.assert_close(
        q_test, q_ref.to(dtype), rtol=precision[dtype], atol=precision[dtype]
    )
    torch.testing.assert_close(
        k_test, k_ref.to(dtype), rtol=precision[dtype], atol=precision[dtype]
    )


@pytest.mark.parametrize(
    "use_4d,batch_size,seq_len,num_qo_heads,num_kv_heads,head_dim,rope_dim,is_neox,dtype,position_dtype,cache_dtype,last_dim_padding",
    [
        (
            False,
            3,
            None,
            4,
            2,
            64,
            32,
            False,
            torch.bfloat16,
            torch.int32,
            torch.float32,
            16,
        ),
        (
            False,
            4,
            None,
            6,
            2,
            96,
            96,
            True,
            torch.bfloat16,
            torch.int32,
            torch.float32,
            16,
        ),
        # Non-lane-aligned rope_dim with strided rows: exercises
        # the CTA fallback together with non-contiguous q/k views.
        (
            False,
            4,
            None,
            6,
            2,
            96,
            32,
            True,
            torch.bfloat16,
            torch.int32,
            torch.float32,
            16,
        ),
        (
            False,
            4,
            None,
            6,
            2,
            96,
            32,
            False,
            torch.bfloat16,
            torch.int32,
            torch.float32,
            16,
        ),
        (
            False,
            4,
            None,
            6,
            2,
            128,
            96,
            True,
            torch.bfloat16,
            torch.int32,
            torch.float32,
            16,
        ),
        (
            False,
            4,
            None,
            6,
            2,
            128,
            96,
            False,
            torch.bfloat16,
            torch.int32,
            torch.float32,
            16,
        ),
        (
            True,
            2,
            4,
            16,
            4,
            128,
            128,
            True,
            torch.float16,
            torch.int64,
            torch.float32,
            32,
        ),
        # bf16 cos_sin_cache + strided-view coverage (fused_inplace_qknorm_rope-only feature).
        (
            True,
            2,
            4,
            16,
            4,
            128,
            128,
            True,
            torch.float16,
            torch.int64,
            torch.bfloat16,
            32,
        ),
    ],
)
def test_fused_qk_norm_rope_with_cache_last_dim_strided(
    use_4d,
    batch_size,
    seq_len,
    num_qo_heads,
    num_kv_heads,
    head_dim,
    rope_dim,
    is_neox,
    dtype,
    position_dtype,
    cache_dtype,
    last_dim_padding,
):
    """Test fused QK norm + RoPE with non-contiguous Q/K views."""
    torch.random.manual_seed(42)

    assert rope_dim <= head_dim

    if use_4d:
        assert seq_len is not None
        q_storage = torch.randn(
            batch_size,
            seq_len,
            num_qo_heads,
            head_dim + last_dim_padding,
            dtype=dtype,
            device=device,
        )
        k_storage = torch.randn(
            batch_size,
            seq_len,
            num_kv_heads,
            head_dim + last_dim_padding,
            dtype=dtype,
            device=device,
        )
        num_tokens = batch_size * seq_len
    else:
        q_storage = torch.randn(
            batch_size,
            num_qo_heads,
            head_dim + last_dim_padding,
            dtype=dtype,
            device=device,
        )
        k_storage = torch.randn(
            batch_size,
            num_kv_heads,
            head_dim + last_dim_padding,
            dtype=dtype,
            device=device,
        )
        num_tokens = batch_size

    q = q_storage[..., :head_dim]
    k = k_storage[..., :head_dim]
    assert q.stride(-1) == 1
    assert k.stride(-1) == 1
    assert not q.is_contiguous()
    assert not k.is_contiguous()

    q_weight = torch.randn(head_dim, dtype=dtype, device=device)
    k_weight = torch.randn(head_dim, dtype=dtype, device=device)
    positions = torch.arange(num_tokens, dtype=position_dtype, device=device)
    cos_sin_cache = create_cos_sin_cache(
        rope_dim, max_position=num_tokens + 1, dtype=cache_dtype
    )

    q_ref, k_ref = fused_qk_norm_rope_with_cache_reference(
        q.clone().float(),
        k.clone().float(),
        q_weight.clone().float(),
        k_weight.clone().float(),
        cos_sin_cache,
        positions,
        is_neox,
    )

    sgl_kernel.fused_inplace_qknorm_rope(
        q,
        k,
        q_weight,
        k_weight,
        cos_sin_cache,
        positions,
        is_neox,
    )

    torch.testing.assert_close(
        q, q_ref.to(dtype), rtol=precision[dtype], atol=precision[dtype]
    )
    torch.testing.assert_close(
        k, k_ref.to(dtype), rtol=precision[dtype], atol=precision[dtype]
    )


def fused_q_norm_rope_reference(
    q_input: torch.Tensor,
    freqs_cis: torch.Tensor,
    positions: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """Pure-PyTorch reference for the DeepSeek-V4 Q path: unweighted
    RMSNorm-self over the full head_dim, then RoPE on the last `rope_dim`
    elements (interleaved re/im), matching the XPU implementation in
    `src/sycl/FusedQKNormRope.cpp` (`fused_q_norm_rope`).

    Args:
        q_input: (B, H, head_dim), any float dtype.
        freqs_cis: (max_pos, rope_dim) fp32, interleaved
            [re0, im0, re1, im1, ...].
        positions: (B,) int32 or int64.
        eps: RMSNorm epsilon.

    Returns:
        (B, H, head_dim) tensor with q_input's dtype.
    """
    B, H, head_dim = q_input.shape
    rope_dim = freqs_cis.shape[-1]
    nope_dim = head_dim - rope_dim

    assert rope_dim % 2 == 0, "rope_dim must be even (interleaved re/im)"
    assert nope_dim >= 0

    # part 1: RMSNorm-self (no learned weight).
    x = q_input.float()
    rms = x.pow(2).mean(dim=-1, keepdim=True)
    norm_factor = torch.rsqrt(rms + eps)
    x = x * norm_factor

    # part 2: RoPE on the last rope_dim elements.
    freq_rows = freqs_cis[positions.long()].unsqueeze(1)  # (B, 1, rope_dim)
    freq_re = freq_rows[..., 0::2]
    freq_im = freq_rows[..., 1::2]

    x_rope = x[..., nope_dim:]
    x_re = x_rope[..., 0::2]
    x_im = x_rope[..., 1::2]

    rotated_re = x_re * freq_re - x_im * freq_im
    rotated_im = x_re * freq_im + x_im * freq_re
    rotated = torch.stack([rotated_re, rotated_im], dim=-1).flatten(-2)

    out = torch.cat([x[..., :nope_dim], rotated], dim=-1)
    return out.to(q_input.dtype)


@pytest.mark.parametrize("batch_size", [1, 4, 16, 32])
@pytest.mark.parametrize("num_heads", [1, 8, 64])
@pytest.mark.parametrize(
    "head_dim,rope_dim",
    [
        (64, 64),  # warp path, exact fit (nope_dim=0)
        (128, 64),  # warp path
        (192, 84),  # warp path, different rope_dim to meet warp
        (192, 12),  # warp path, rotary_lanes=1 (minimal rope, corner case)
        (256, 64),  # warp path
        (320, 64),  # head_dim not in {64,128,192,256} -> CTA path
        (320, 320),  # CTA path, nope_dim=0 (full rope, corner case)
        (512, 64),  # DeepSeek-V4 production shape -> CTA path
    ],
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_fused_q_norm_rope(batch_size, num_heads, head_dim, rope_dim, dtype):
    """Test the Q-only fused RMSNorm-self + RoPE kernel (warp and CTA paths)."""
    torch.random.manual_seed(42)
    max_pos = 512
    eps = 1e-6

    q_input = torch.randn(batch_size, num_heads, head_dim, dtype=dtype, device=device)
    q_output = torch.empty_like(q_input)
    freqs_cis = torch.randn(
        max_pos, rope_dim // 2, dtype=torch.complex64, device=device
    )
    freqs_real = torch.view_as_real(freqs_cis).flatten(-2)
    positions = torch.randint(
        0, max_pos, (batch_size,), dtype=torch.int32, device=device
    )

    sgl_kernel.fused_q_norm_rope(q_input, q_output, freqs_real, positions, eps)

    expected = fused_q_norm_rope_reference(q_input, freqs_real, positions, eps)

    torch.testing.assert_close(
        q_output.float(), expected.float(), rtol=precision[dtype], atol=precision[dtype]
    )


@pytest.mark.parametrize("head_dim,rope_dim", [(128, 64), (192, 84), (512, 64)])
@pytest.mark.parametrize("position_dtype", [torch.int32, torch.int64])
def test_fused_q_norm_rope_position_dtype(head_dim, rope_dim, position_dtype):
    """Test both supported `positions` dtypes for warp (128) and CTA (512) paths."""
    torch.random.manual_seed(0)
    batch_size, num_heads, max_pos, eps = 8, 4, 512, 1e-6
    dtype = torch.bfloat16

    q_input = torch.randn(batch_size, num_heads, head_dim, dtype=dtype, device=device)
    q_output = torch.empty_like(q_input)
    freqs_cis = torch.randn(
        max_pos, rope_dim // 2, dtype=torch.complex64, device=device
    )
    freqs_real = torch.view_as_real(freqs_cis).flatten(-2)
    positions = torch.randint(
        0, max_pos, (batch_size,), dtype=position_dtype, device=device
    )

    sgl_kernel.fused_q_norm_rope(q_input, q_output, freqs_real, positions, eps)
    expected = fused_q_norm_rope_reference(q_input, freqs_real, positions, eps)

    torch.testing.assert_close(
        q_output.float(), expected.float(), rtol=precision[dtype], atol=precision[dtype]
    )


def test_fused_q_norm_rope_zero_batch():
    """Empty batch should not crash, for both warp and CTA head_dims."""
    for head_dim in (128, 192, 512):
        q_input = torch.empty(0, 8, head_dim, dtype=torch.bfloat16, device=device)
        q_output = torch.empty(0, 8, head_dim, dtype=torch.bfloat16, device=device)
        freqs_cis = torch.randn(512, 32, dtype=torch.complex64, device=device)
        freqs_real = torch.view_as_real(freqs_cis).flatten(-2)
        positions = torch.empty(0, dtype=torch.int32, device=device)
        sgl_kernel.fused_q_norm_rope(q_input, q_output, freqs_real, positions, 1e-6)
        assert q_output.shape == q_input.shape


def _random_freqs_real(max_pos, rope_dim):
    angles = torch.rand(max_pos, rope_dim // 2, device=device) * 6.28
    return torch.view_as_real(torch.polar(torch.ones_like(angles), angles)).flatten(-2)


def _assert_q_rope_close(out, q_input, freqs_real, positions):
    """apply_norm=False (sglang's `rope_tail`): the NoPE dims are a copy; the last
    rope_dim (interleaved re/im) are rotated in fp32, with or without fused
    multiply-adds, and rounded once, so each lies within half an output ulp plus
    the fp32 error of the exact rotation."""
    rope_dim = freqs_real.shape[-1]
    assert torch.equal(out[..., :-rope_dim], q_input[..., :-rope_dim])
    x = q_input[..., -rope_dim:].cpu().double().unflatten(-1, (-1, 2))
    f = freqs_real[positions.long()].cpu().double().view(-1, 1, rope_dim // 2, 2)
    terms = torch.stack(
        (
            x[..., 0] * f[..., 0],
            -x[..., 1] * f[..., 1],
            x[..., 0] * f[..., 1],
            x[..., 1] * f[..., 0],
        ),
        dim=-1,
    ).unflatten(-1, (2, 2))
    exact = terms.sum(-1).flatten(-2)
    # Two rounded products and a rounded sum: at most 3 fp32 half-ulps of |a| + |b|.
    fp32_error = 1.5 * torch.finfo(torch.float32).eps * terms.abs().sum(-1).flatten(-2)
    info = torch.finfo(out.dtype)
    reach = exact.abs() + fp32_error
    _, exponent = torch.frexp(reach)
    binade = torch.where(
        reach > 0, torch.ldexp(torch.ones_like(reach), exponent - 1), 0
    )
    half_ulp = info.eps / 2 * binade.clamp_min(info.tiny)
    excess = (out[..., -rope_dim:].cpu().double() - exact).abs() - half_ulp - fp32_error
    assert (excess <= 0).all(), f"exceeds the rounding bound by up to {excess.max()}"


@pytest.mark.parametrize("batch_size", [1, 7, 130, 1024])
@pytest.mark.parametrize("num_heads", [1, 16, 64])
@pytest.mark.parametrize("head_dim,rope_dim", [(512, 64), (128, 64), (192, 64)])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("position_dtype", [torch.int32, torch.int64])
def test_fused_q_norm_rope_no_norm(
    batch_size, num_heads, head_dim, rope_dim, dtype, position_dtype
):
    """apply_norm=False (DeepSeek-V4.1 query): RoPE only, out of place and in place."""
    torch.random.manual_seed(batch_size * num_heads + head_dim)
    freqs_real = _random_freqs_real(4096, rope_dim)
    q = torch.randn(batch_size, num_heads, head_dim, dtype=dtype, device=device)
    positions = torch.randint(
        0, 4096, (batch_size,), dtype=position_dtype, device=device
    )
    q_before = q.clone()

    out = torch.empty_like(q)
    sgl_kernel.fused_q_norm_rope(q, out, freqs_real, positions, 1e-6, apply_norm=False)
    torch.xpu.synchronize()
    assert torch.equal(q, q_before)
    _assert_q_rope_close(out, q_before, freqs_real, positions)

    sgl_kernel.fused_q_norm_rope(q, q, freqs_real, positions, 1e-6, apply_norm=False)
    torch.xpu.synchronize()
    _assert_q_rope_close(q, q_before, freqs_real, positions)


def test_fused_q_norm_rope_no_norm_strided_and_unaligned():
    """Head-padded output buffer, strided input, and a 2-element-aligned row."""
    torch.random.manual_seed(0)
    freqs_real = _random_freqs_real(64, 64)
    positions = torch.randint(0, 64, (9,), device=device)
    q = torch.randn(9, 2, 16, 512, device=device, dtype=torch.bfloat16)[:, 1]
    padded = torch.zeros(9, 32, 512, device=device, dtype=torch.bfloat16)
    sgl_kernel.fused_q_norm_rope(
        q, padded[:, :16], freqs_real, positions, 1e-6, apply_norm=False
    )
    torch.xpu.synchronize()
    _assert_q_rope_close(padded[:, :16], q, freqs_real, positions)
    assert not padded[:, 16:].any()

    flat = torch.randn(9 * 4 * 512 + 2, device=device, dtype=torch.bfloat16)
    q = flat[2:].view(9, 4, 512)  # 4-byte aligned only
    out = torch.empty_like(q)
    sgl_kernel.fused_q_norm_rope(q, out, freqs_real, positions, 1e-6, apply_norm=False)
    torch.xpu.synchronize()
    _assert_q_rope_close(out, q, freqs_real, positions)


def test_fused_q_norm_rope_no_norm_rejects_partial_overlap():
    """q_output may be q_input itself, but not a shifted view of the same memory."""
    freqs_real = _random_freqs_real(64, 64)
    positions = torch.zeros(1, dtype=torch.int64, device=device)
    buf = torch.randn(1024, device=device, dtype=torch.bfloat16)
    q, shifted = buf[:512].view(1, 1, 512), buf[2:514].view(1, 1, 512)
    with pytest.raises(RuntimeError, match="overlap"):
        sgl_kernel.fused_q_norm_rope(
            q, shifted, freqs_real, positions, 1e-6, apply_norm=False
        )
    before = buf.clone()
    with pytest.raises(RuntimeError, match="overlap"):
        sgl_kernel.fused_q_norm_rope(
            shifted, q, freqs_real, positions, 1e-6, apply_norm=False
        )
    assert torch.equal(buf, before)

    # Padded (non-dense) rows shifted by one pair: torch cannot classify the overlap,
    # the kernel must still refuse it.
    positions2 = torch.zeros(2, dtype=torch.int64, device=device)
    padded = torch.randn(2 * 1024 + 2, device=device, dtype=torch.bfloat16)
    rows = [padded.as_strided((2, 1, 512), (1024, 512, 1), off) for off in (0, 2)]
    with pytest.raises(RuntimeError, match="overlap"):
        sgl_kernel.fused_q_norm_rope(
            rows[0], rows[1], freqs_real, positions2, 1e-6, apply_norm=False
        )

    # Separately wrapped tensors have their own storage but share the bytes.
    q_ext, shifted_ext = (torch.from_dlpack(t) for t in (q, shifted))
    assert (
        q_ext.untyped_storage().data_ptr() != shifted_ext.untyped_storage().data_ptr()
    )
    with pytest.raises(RuntimeError, match="overlap"):
        sgl_kernel.fused_q_norm_rope(
            q_ext, shifted_ext, freqs_real, positions, 1e-6, apply_norm=False
        )
    assert torch.equal(buf, before)


@pytest.mark.parametrize("apply_norm", [True, False])
def test_fused_q_norm_rope_rejects_overlapping_output_rows(apply_norm):
    """Output rows that share elements (expanded, or strided closer than a row) would
    have several subgroups write the same values, in both modes; padded rows are fine.
    """
    freqs_real = _random_freqs_real(64, 64)
    positions = torch.tensor([0, 1], dtype=torch.int64, device=device)
    q = torch.randn(2, 1, 512, device=device, dtype=torch.bfloat16)
    buf = torch.randn(2048, device=device, dtype=torch.bfloat16)
    overlapping = {
        "expanded": buf[:512].view(1, 1, 512).expand(2, 1, 512),
        "token stride 2": buf.as_strided((2, 1, 512), (2, 512, 1)),
        "head stride 2": buf.as_strided((1, 2, 512), (1024, 2, 1)),
    }
    for name, out in overlapping.items():
        before = buf.clone()
        with pytest.raises(RuntimeError, match="overlapping rows"):
            sgl_kernel.fused_q_norm_rope(
                torch.randn(out.shape, device=device, dtype=out.dtype),
                out,
                freqs_real,
                positions[: out.shape[0]],
                1e-6,
                apply_norm,
            )
        with pytest.raises(RuntimeError, match="overlapping rows"):
            sgl_kernel.fused_q_norm_rope(
                out, out, freqs_real, positions[: out.shape[0]], 1e-6, apply_norm
            )
        assert torch.equal(buf, before), name

    padded = torch.zeros(2, 4, 512, device=device, dtype=torch.bfloat16)
    sgl_kernel.fused_q_norm_rope(
        q, padded[:, :1], freqs_real, positions, 1e-6, apply_norm
    )
    torch.xpu.synchronize()
    assert padded[:, :1].any() and not padded[:, 1:].any()


@pytest.mark.skipif(torch.xpu.device_count() < 2, reason="needs two XPUs")
def test_fused_q_k_norm_rope_non_current_device():
    """Tensors on xpu:1 while xpu:0 is current: both ops run on the tensors' device."""
    dev = torch.device("xpu", 1)
    assert torch.xpu.current_device() != 1
    torch.random.manual_seed(0)
    angles = torch.rand(64, 32, device=dev) * 6.28
    freqs_real = torch.view_as_real(
        torch.polar(torch.ones_like(angles), angles)
    ).flatten(-2)
    positions = torch.randint(0, 64, (9,), device=dev)
    q = torch.randn(9, 4, 512, device=dev, dtype=torch.bfloat16)
    out = torch.empty_like(q)
    sgl_kernel.fused_q_norm_rope(q, out, freqs_real, positions, 1e-6, apply_norm=False)
    torch.xpu.synchronize(dev)
    _assert_q_rope_close(out, q, freqs_real, positions)
    with pytest.raises(RuntimeError, match="same device"):
        sgl_kernel.fused_q_norm_rope(
            q, out.to("xpu:0"), freqs_real, positions, 1e-6, apply_norm=False
        )

    page_size = 64
    kv = torch.randn(9, 512, device=dev, dtype=torch.bfloat16)
    weight = torch.ones(512, device=dev, dtype=torch.bfloat16)
    out_loc = torch.arange(9, device=dev, dtype=torch.int32)
    cache = torch.zeros(1, _v41_page_bytes(page_size), dtype=torch.uint8, device=dev)
    ref = cache.clone()
    sgl_kernel.fused_k_norm_rope_flashmla(
        kv, weight, freqs_real, positions, out_loc, cache, 1e-6, page_size, "v41"
    )
    fused_k_norm_rope_flashmla_v41_reference(
        kv, weight, freqs_real, positions, out_loc, ref, 1e-6, page_size
    )
    torch.xpu.synchronize(dev)
    torch.testing.assert_close(
        _dequant_v41(cache, out_loc, page_size),
        _dequant_v41(ref, out_loc, page_size),
        rtol=0.13,
        atol=1e-6,
    )
    with pytest.raises(RuntimeError, match="same device"):
        sgl_kernel.fused_k_norm_rope_flashmla(
            kv,
            weight,
            freqs_real,
            positions,
            out_loc,
            cache.to("xpu:0"),
            1e-6,
            page_size,
            "v41",
        )


@pytest.mark.parametrize(
    "head_dim,rope_dim,last_dim_padding",
    [
        (128, 64, 32),  # warp path
        (512, 64, 64),  # CTA path
    ],
)
def test_fused_q_norm_rope_non_flattenable(head_dim, rope_dim, last_dim_padding):
    """Test fused Q norm + RoPE with non-contiguous input/output views where
    stride(0) != size(1) * stride(1), i.e. the leading dimensions are not
    flattenable. Mirrors real production usage where q is sliced from a packed
    QKV buffer and unflattened to (tokens, heads, head_dim)."""
    torch.random.manual_seed(42)
    batch_size, num_heads, max_pos, eps = 4, 8, 512, 1e-6
    dtype = torch.bfloat16

    total_heads = num_heads + last_dim_padding
    q_storage = torch.randn(
        batch_size, total_heads * head_dim, dtype=dtype, device=device
    )
    out_storage = torch.randn(
        batch_size, total_heads * head_dim, dtype=dtype, device=device
    )

    q_flat = q_storage[:, : num_heads * head_dim]
    # Unflatten to 3D – strides become (total_heads*head_dim, head_dim, 1)
    q_input = q_flat.unflatten(-1, (num_heads, head_dim))

    out_flat = out_storage[:, : num_heads * head_dim]
    # Unflatten to 3D – strides become (total_heads*head_dim, head_dim, 1)
    q_output = out_flat.unflatten(-1, (num_heads, head_dim))

    assert q_input.stride(-1) == 1
    assert q_output.stride(-1) == 1
    assert not q_input.is_contiguous()
    assert not q_output.is_contiguous()
    assert q_input.stride(0) != q_input.size(1) * q_input.stride(1)
    assert q_output.stride(0) != q_output.size(1) * q_output.stride(1)

    freqs_cis = torch.randn(
        max_pos, rope_dim // 2, dtype=torch.complex64, device=device
    )
    freqs_real = torch.view_as_real(freqs_cis).flatten(-2)
    positions = torch.randint(
        0, max_pos, (batch_size,), dtype=torch.int32, device=device
    )

    sgl_kernel.fused_q_norm_rope(q_input, q_output, freqs_real, positions, eps)
    expected = fused_q_norm_rope_reference(q_input, freqs_real, positions, eps)

    torch.testing.assert_close(
        q_output.float(), expected.float(), rtol=precision[dtype], atol=precision[dtype]
    )


def fused_k_norm_rope_flashmla_reference(
    kv: torch.Tensor,  # (B, 512) input dtype (bf16/fp16/fp32)
    kv_weight: torch.Tensor,  # (512,) same dtype as kv
    freqs_cis: torch.Tensor,  # (max_pos, 64) fp32 interleaved [re0,im0,re1,im1,...]
    positions: torch.Tensor,  # (B,) int32 or int64
    out_loc: torch.Tensor,  # (B,) int32 cache-slot indices
    kvcache: torch.Tensor,  # (npages, kPageBytes) uint8
    eps: float,
    page_size: int,  # must be a power of 2
) -> None:
    """Pure-PyTorch reference for fused K-norm + RoPE + FlashMLA paged cache
    store. Fixed FlashMLA cache layout (head_dim=512, rope_dim=64,
    nope_dim=448): value slot (576 bytes) = [0..447] FP8 E4M3 nope (7 warps x
    64 elems) + [448..575] BF16 rope (64 elems); scale slot (8 bytes) =
    [0..6] UE8M0 exponent per nope warp + [7] padding. Vectorized (no
    per-token Python loop), stays on the input device.
    """
    fp8_max = 448.0
    head_dim, rope_dim = 512, 64
    nope_dim = head_dim - rope_dim  # 448
    nope_warps = 7  # 64 elems each
    epw = nope_dim // nope_warps  # 64
    value_bytes = 576

    assert kv.shape[-1] == head_dim, f"head_dim must be {head_dim}"
    assert freqs_cis.shape[-1] == rope_dim, f"rope_dim must be {rope_dim}"
    assert (page_size & (page_size - 1)) == 0, "page_size must be a power of 2"

    B = kv.shape[0]
    if B == 0:
        return

    device = kv.device
    page_bits = int(math.log2(page_size))
    page_bytes = kvcache.shape[1]

    def cast_to_ue8m0(x: torch.Tensor) -> torch.Tensor:
        bits = x.float().clamp(min=1e-38).view(torch.int32)
        exp = (bits >> 23) & 0xFF
        round_up = (bits & 0x7FFFFF) != 0
        return exp + round_up.to(torch.int32)

    def inv_scale_ue8m0(ue8m0: torch.Tensor) -> torch.Tensor:
        inv_exp = (254 - ue8m0).clamp(min=0)
        inv_bits = (inv_exp << 23).to(torch.int32)
        inv_f = inv_bits.view(torch.float32)
        return torch.where(ue8m0 >= 254, torch.zeros_like(inv_f), inv_f)

    # Step 1: block-wide RMSNorm with kv_weight.
    x = kv.float()
    rms = x.pow(2).mean(dim=-1, keepdim=True)
    norm_factor = torch.rsqrt(rms + eps)
    x = x * norm_factor * kv_weight.float().unsqueeze(0)

    # Step 2: RoPE on the last rope_dim=64 elements.
    freq = freqs_cis[positions.long()]
    freq_re = freq[:, 0::2]
    freq_im = freq[:, 1::2]

    x_nope = x[:, :nope_dim]
    x_rope = x[:, nope_dim:]
    xr = x_rope[:, 0::2]
    xi = x_rope[:, 1::2]

    rotated_re = xr * freq_re - xi * freq_im
    rotated_im = xr * freq_im + xi * freq_re
    rope_out = torch.stack([rotated_re, rotated_im], dim=-1).flatten(-2)

    # Step 3: per-warp FP8 E4M3 quantization of the nope region.
    x_warps = x_nope.reshape(B, nope_warps, epw)
    abs_max = x_warps.abs().amax(dim=-1)
    scale_raw = abs_max.clamp(min=1e-4) / fp8_max
    ue8m0 = cast_to_ue8m0(scale_raw)
    inv_scale = inv_scale_ue8m0(ue8m0)
    fp8_nope = (
        (x_warps * inv_scale.unsqueeze(-1))
        .clamp(-fp8_max, fp8_max)
        .to(torch.float8_e4m3fn)
    )

    # Step 4: flat byte addresses for all scatter writes.
    valid = out_loc >= 0
    if not valid.any():
        return

    pages = out_loc[valid].long() >> page_bits
    offsets = out_loc[valid].long() & (page_size - 1)

    value_base = pages * page_bytes + offsets * value_bytes
    scale_base = pages * page_bytes + page_size * value_bytes + offsets * 8

    flat_cache = kvcache.view(-1)

    # Step 5a: scatter FP8 nope bytes.
    fp8_bytes = fp8_nope[valid].reshape(-1, nope_dim).view(torch.uint8)
    nope_cols = torch.arange(nope_dim, device=device)
    nope_idx = value_base.unsqueeze(1) + nope_cols.unsqueeze(0)
    flat_cache.index_put_((nope_idx.reshape(-1),), fp8_bytes.reshape(-1))

    # Step 5b: scatter BF16 rope bytes.
    rope_bf16 = rope_out[valid].to(torch.bfloat16)
    rope_bytes = rope_bf16.view(torch.uint8)
    rope_cols = torch.arange(128, device=device)
    rope_idx = (value_base + nope_dim).unsqueeze(1) + rope_cols.unsqueeze(0)
    flat_cache.index_put_((rope_idx.reshape(-1),), rope_bytes.reshape(-1))

    # Step 5c: scatter UE8M0 scale bytes.
    ue8m0_bytes = ue8m0[valid].to(torch.uint8)
    scale_cols = torch.arange(nope_warps, device=device)
    scale_idx = scale_base.unsqueeze(1) + scale_cols.unsqueeze(0)
    flat_cache.index_put_((scale_idx.reshape(-1),), ue8m0_bytes.reshape(-1))


@pytest.mark.parametrize("batch_size", [1, 7, 32, 128])
@pytest.mark.parametrize("page_size", [1, 16, 256])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_fused_k_norm_rope_flashmla(batch_size, page_size, dtype):
    """Test fused K norm + RoPE + FlashMLA paged cache store kernel against reference."""
    torch.random.manual_seed(42)
    max_pos = 512
    head_dim = 512
    rope_dim = 64
    eps = 1e-6

    kv = torch.randn(batch_size, head_dim, dtype=dtype, device=device)
    kv_weight = torch.randn(head_dim, dtype=dtype, device=device)
    freqs_cis = torch.randn(
        max_pos, rope_dim // 2, dtype=torch.complex64, device=device
    )
    freqs_real = torch.view_as_real(freqs_cis).flatten(-2)
    positions = torch.randint(
        0, max_pos, (batch_size,), dtype=torch.int32, device=device
    )

    out_loc = torch.randperm(batch_size, dtype=torch.int32, device=device)
    if batch_size > 2:
        out_loc[0] = -1

    npages = (batch_size + page_size - 1) // page_size + 2
    k_page_bytes = page_size * 584
    kvcache_test = torch.zeros((npages, k_page_bytes), dtype=torch.uint8, device=device)
    kvcache_ref = torch.zeros_like(kvcache_test)

    sgl_kernel.fused_k_norm_rope_flashmla(
        kv, kv_weight, freqs_real, positions, out_loc, kvcache_test, eps, page_size
    )

    fused_k_norm_rope_flashmla_reference(
        kv, kv_weight, freqs_real, positions, out_loc, kvcache_ref, eps, page_size
    )

    # Note on tolerances for uint8 quantized byte comparisons:
    # kvcache stores FP8 quantized bytes and UE8M0 scale bytes.
    # Minor floating-point rounding differences between XPU C++ kernel and
    # PyTorch reference near quantization boundary thresholds can produce
    # 1-LSB uint8 integer offsets (e.g., 62 vs 63, delta = 1.0).
    torch.testing.assert_close(
        kvcache_test.float(),
        kvcache_ref.float(),
        rtol=1e-2,
        atol=1.0,
    )


@pytest.mark.parametrize("position_dtype", [torch.int32, torch.int64])
def test_fused_k_norm_rope_flashmla_position_dtype(position_dtype):
    """Test position tensor dtypes int32 and int64 for fused_k_norm_rope_flashmla."""
    torch.random.manual_seed(42)
    batch_size = 16
    page_size = 128
    max_pos = 512
    head_dim = 512
    rope_dim = 64
    eps = 1e-6
    dtype = torch.bfloat16

    kv = torch.randn(batch_size, head_dim, dtype=dtype, device=device)
    kv_weight = torch.randn(head_dim, dtype=dtype, device=device)
    freqs_cis = torch.randn(
        max_pos, rope_dim // 2, dtype=torch.complex64, device=device
    )
    freqs_real = torch.view_as_real(freqs_cis).flatten(-2)
    positions = torch.randint(
        0, max_pos, (batch_size,), dtype=position_dtype, device=device
    )

    out_loc = torch.randperm(batch_size, dtype=torch.int32, device=device)

    npages = (batch_size + page_size - 1) // page_size + 2
    k_page_bytes = page_size * 584
    kvcache_test = torch.zeros((npages, k_page_bytes), dtype=torch.uint8, device=device)
    kvcache_ref = torch.zeros_like(kvcache_test)

    sgl_kernel.fused_k_norm_rope_flashmla(
        kv, kv_weight, freqs_real, positions, out_loc, kvcache_test, eps, page_size
    )

    fused_k_norm_rope_flashmla_reference(
        kv, kv_weight, freqs_real, positions, out_loc, kvcache_ref, eps, page_size
    )

    # Note on tolerances for uint8 quantized byte comparisons:
    # kvcache stores FP8 quantized bytes and UE8M0 scale bytes.
    # Minor floating-point rounding differences between XPU C++ kernel and
    # PyTorch reference near quantization boundary thresholds can produce
    # 1-LSB uint8 integer offsets (e.g., 62 vs 63, delta = 1.0).
    torch.testing.assert_close(
        kvcache_test.float(),
        kvcache_ref.float(),
        rtol=1e-2,
        atol=1.0,
    )


def test_fused_k_norm_rope_flashmla_zero_batch():
    """Empty batch for fused_k_norm_rope_flashmla should not crash."""
    kv = torch.empty(0, 512, dtype=torch.bfloat16, device=device)
    kv_weight = torch.randn(512, dtype=torch.bfloat16, device=device)
    freqs_cis = torch.randn(512, 32, dtype=torch.complex64, device=device)
    freqs_real = torch.view_as_real(freqs_cis).flatten(-2)
    positions = torch.empty(0, dtype=torch.int32, device=device)
    out_loc = torch.empty(0, dtype=torch.int32, device=device)
    kvcache = torch.zeros((10, 584 * 16), dtype=torch.uint8, device=device)

    sgl_kernel.fused_k_norm_rope_flashmla(
        kv, kv_weight, freqs_real, positions, out_loc, kvcache, 1e-6, 16
    )


@pytest.mark.parametrize("head_dim,rope_dim", [(256, 64), (512, 32), (128, 64)])
def test_fused_k_norm_rope_flashmla_rejects_unsupported_dims(head_dim, rope_dim):
    """fused_k_norm_rope_flashmla only supports FlashMLA's fixed (head_dim=512, rope_dim=64) layout."""
    kv = torch.randn(4, head_dim, dtype=torch.bfloat16, device=device)
    kv_weight = torch.randn(head_dim, dtype=torch.bfloat16, device=device)
    freqs_real = torch.randn(16, rope_dim, dtype=torch.float32, device=device)
    positions = torch.arange(4, dtype=torch.int32, device=device)
    out_loc = torch.arange(4, dtype=torch.int32, device=device)
    kvcache = torch.zeros((4, 584 * 16), dtype=torch.uint8, device=device)

    with pytest.raises(
        RuntimeError,
        match="fused_k_norm_rope_flashmla expects head_dim=512, rope_dim=64",
    ):
        sgl_kernel.fused_k_norm_rope_flashmla(
            kv, kv_weight, freqs_real, positions, out_loc, kvcache, 1e-6, 16
        )


def test_fused_qk_norm_rope_rejects_odd_rotary_lanes():
    """NeoX rotary_dim=24 with head_dim=256 has 3 rotary lanes (odd) and must be rejected."""
    num_tokens = 4
    num_heads_q, num_heads_k, num_heads_v = 4, 2, 2
    head_dim = 256
    total_heads = num_heads_q + num_heads_k + num_heads_v
    qkv = torch.randn(
        num_tokens, total_heads * head_dim, dtype=torch.bfloat16, device=device
    )
    q_weight = torch.randn(head_dim, dtype=torch.bfloat16, device=device)
    k_weight = torch.randn(head_dim, dtype=torch.bfloat16, device=device)
    position_ids = torch.arange(num_tokens, dtype=torch.int32, device=device)
    with pytest.raises(RuntimeError, match="2 \\* numElemsPerThread"):
        sgl_kernel.fused_qk_norm_rope(
            qkv,
            num_heads_q,
            num_heads_k,
            num_heads_v,
            head_dim,
            1e-6,
            q_weight,
            k_weight,
            10000.0,
            True,
            position_ids,
            1.0,
            1.0,
            1.0,
            1.0,
            24,
        )


@pytest.mark.parametrize("rotary_dim,is_neox", [(8, False), (24, False), (16, True)])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_fused_qk_norm_rope_hd256_partial_rotary(rotary_dim, is_neox, dtype):
    """head_dim=256 uses SG=32 (8 elems/lane), supporting rd=8/24 non-NeoX and rd=16 NeoX."""
    torch.random.manual_seed(42)
    num_tokens = 16
    num_heads_q, num_heads_k, num_heads_v = 4, 2, 2
    head_dim = 256
    total_heads = num_heads_q + num_heads_k + num_heads_v
    qkv = torch.randn(num_tokens, total_heads * head_dim, dtype=dtype, device=device)
    q_weight = torch.randn(head_dim, dtype=dtype, device=device)
    k_weight = torch.randn(head_dim, dtype=dtype, device=device)
    position_ids = torch.arange(num_tokens, dtype=torch.int32, device=device)

    output_ref = fused_qk_norm_rope_reference(
        qkv.clone().float().to(ref_device),
        num_heads_q,
        num_heads_k,
        num_heads_v,
        head_dim,
        1e-6,
        q_weight.clone().float().to(ref_device),
        k_weight.clone().float().to(ref_device),
        10000.0,
        is_neox,
        position_ids.clone().to(ref_device),
        1.0,
        1.0,
        1.0,
        1.0,
        rotary_dim,
    ).to(dtype)

    sgl_kernel.fused_qk_norm_rope(
        qkv,
        num_heads_q,
        num_heads_k,
        num_heads_v,
        head_dim,
        1e-6,
        q_weight,
        k_weight,
        10000.0,
        is_neox,
        position_ids,
        1.0,
        1.0,
        1.0,
        1.0,
        rotary_dim,
    )
    atol = rtol = precision[dtype]
    torch.testing.assert_close(qkv.to(ref_device), output_ref, atol=atol, rtol=rtol)


def test_fused_k_norm_rope_flashmla_offset_cache():
    """page_size=1 and 1-byte offset kvcache views must stay alignment-safe."""
    torch.random.manual_seed(42)
    batch_size, page_size, max_pos = 8, 1, 64
    head_dim, rope_dim, eps = 512, 64, 1e-6
    kv = torch.randn(batch_size, head_dim, dtype=torch.bfloat16, device=device)
    kv_weight = torch.randn(head_dim, dtype=torch.bfloat16, device=device)
    freqs_cis = torch.randn(
        max_pos, rope_dim // 2, dtype=torch.complex64, device=device
    )
    freqs_real = torch.view_as_real(freqs_cis).flatten(-2)
    positions = torch.randint(
        0, max_pos, (batch_size,), dtype=torch.int32, device=device
    )
    out_loc = torch.arange(batch_size, dtype=torch.int32, device=device)

    k_page_bytes = page_size * 584
    raw = torch.zeros(batch_size * k_page_bytes + 1, dtype=torch.uint8, device=device)
    kvcache_test = raw[1:].view(batch_size, k_page_bytes)
    kvcache_ref = torch.zeros(
        (batch_size, k_page_bytes), dtype=torch.uint8, device=device
    )

    sgl_kernel.fused_k_norm_rope_flashmla(
        kv, kv_weight, freqs_real, positions, out_loc, kvcache_test, eps, page_size
    )
    fused_k_norm_rope_flashmla_reference(
        kv, kv_weight, freqs_real, positions, out_loc, kvcache_ref, eps, page_size
    )
    torch.testing.assert_close(
        kvcache_test.float(), kvcache_ref.float(), rtol=1e-2, atol=1.0
    )


def test_fused_k_norm_rope_flashmla_skips_oob_position_and_negative_loc():
    """fused_k_norm_rope_flashmla skips rows with out-of-range positions or negative out_loc."""
    torch.random.manual_seed(42)
    page_size, max_pos = 16, 64
    head_dim, rope_dim, eps = 512, 64, 1e-6
    value_bytes, scale_stride = 576, 8
    positions = torch.tensor(
        [0, max_pos, -1, 5, 100, 10], dtype=torch.int32, device=device
    )
    out_loc = torch.tensor([0, 1, 2, 3, 4, -1], dtype=torch.int32, device=device)
    batch_size = positions.numel()

    kv = torch.randn(batch_size, head_dim, dtype=torch.bfloat16, device=device)
    kv_weight = torch.randn(head_dim, dtype=torch.bfloat16, device=device)
    freqs_real = torch.ones(max_pos, rope_dim, dtype=torch.float32, device=device)
    kvcache = torch.zeros(
        (1, page_size * (value_bytes + scale_stride)), dtype=torch.uint8, device=device
    )

    sgl_kernel.fused_k_norm_rope_flashmla(
        kv, kv_weight, freqs_real, positions, out_loc, kvcache, eps, page_size
    )
    torch.xpu.synchronize()

    scale_base = page_size * value_bytes
    for slot in (0, 3):
        assert kvcache[0, slot * value_bytes : (slot + 1) * value_bytes].any()
        assert kvcache[
            0, scale_base + slot * scale_stride : scale_base + (slot + 1) * scale_stride
        ].any()
    for slot in (1, 2, 4, 5):
        assert not kvcache[0, slot * value_bytes : (slot + 1) * value_bytes].any()
        assert not kvcache[
            0, scale_base + slot * scale_stride : scale_base + (slot + 1) * scale_stride
        ].any()


def _eager_rope(x, cos_sin_cache, rope_dim, is_neox):
    """PyTorch eager RoPE in the activation dtype, every op rounding."""
    half = rope_dim // 2
    cos, sin = cos_sin_cache.split(half, dim=-1)
    cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)
    x_rot, x_pass = x[..., :rope_dim], x[..., rope_dim:]
    if is_neox:
        x1, x2 = torch.chunk(x_rot, 2, dim=-1)
        cos, sin = torch.cat((cos, cos), dim=-1), torch.cat((sin, sin), dim=-1)
        x_rot = x_rot * cos + torch.cat((-x2, x1), dim=-1) * sin
    else:
        re, im = x_rot[..., 0::2], x_rot[..., 1::2]
        x_rot = torch.stack((re * cos - im * sin, re * sin + im * cos), dim=-1).flatten(
            -2
        )
    return torch.cat((x_rot, x_pass), dim=-1)


# head_dim 64 and 128 are where torch-xpu's RMSNorm summation order is reproduced; NeoX
# rope_dims include MiniMax-H3's 96 of 128 (a non-power-of-2 rotary lane count). Q and K
# are GQA views of one packed qkv buffer; scales cover unit and large activations.
# Measured on B60: other fp32 summation orders (sequential, reversed, pairwise, 16 lanes x 8)
# change 26-39 bf16 outputs per 10M elements; the 32768- and 18880-token cases hold 34M-68M
# Q+K elements each, so a reorder in torch-xpu's nn.RMSNorm fails them. The last rows are
# MiniMax-H3's DiT attention (MHA, 56 heads split over TP, head_dim 128, rope_dim 96) with
# positions 0..N-1 as the model passes them. The variant rows cover 4D q/k, int32 positions
# and padded rows, whose odd token stride forces the scalar (vec_size 1) path.
@pytest.mark.parametrize(
    "num_tokens,num_qo_heads,num_kv_heads,head_dim,is_neox,rope_dim,shuffle_positions,variant",
    [
        (32768, 14, 2, 64, True, 32, True, "3d"),
        (32768, 14, 2, 64, True, 64, True, "3d"),
        (32768, 14, 2, 128, True, 96, True, "3d"),
        (32768, 14, 2, 128, True, 128, True, "3d"),
        (32768, 14, 2, 64, False, 40, True, "3d"),
        (32768, 14, 2, 64, False, 64, True, "3d"),
        (32768, 14, 2, 128, False, 96, True, "3d"),
        (32768, 14, 2, 128, False, 128, True, "3d"),
        (18880, 14, 14, 128, True, 96, False, "3d"),  # MiniMax-H3, TP 4 (5 s at 768p)
        (18880, 7, 7, 128, True, 96, False, "3d"),  # MiniMax-H3, TP 8: odd head count
        (37, 56, 56, 128, True, 96, False, "3d"),  # MiniMax-H3, TP 1: odd token count
        (4096, 14, 14, 128, True, 96, False, "4d"),
        (4096, 14, 2, 64, False, 40, True, "int32_positions"),
        (4096, 14, 14, 128, True, 96, True, "padded_rows"),
        (4096, 14, 2, 64, True, 32, True, "padded_rows"),
    ],
)
@pytest.mark.parametrize("scale", [1.0, 30.0])
@pytest.mark.parametrize("cache_dtype", [torch.float32, torch.bfloat16])
@torch.no_grad()
def test_fused_inplace_qknorm_rope_round_norm_before_rope_matches_eager(
    num_tokens,
    num_qo_heads,
    num_kv_heads,
    head_dim,
    is_neox,
    rope_dim,
    shuffle_positions,
    variant,
    scale,
    cache_dtype,
):
    dtype = torch.bfloat16
    heads = num_qo_heads + 2 * num_kv_heads
    g = torch.Generator(device=device).manual_seed(head_dim * rope_dim)
    pad = 1 if variant == "padded_rows" else 0
    padded = (
        scale
        * torch.randn(num_tokens, heads * head_dim + pad, device=device, generator=g)
    ).to(dtype)
    qkv = padded[:, : heads * head_dim]
    norms = []
    for _ in range(2):
        norm = torch.nn.RMSNorm(head_dim, eps=1e-5, device=device, dtype=dtype)
        norm.weight.copy_(1 + 0.2 * torch.randn(head_dim, device=device, generator=g))
        norms.append(norm)
    angles = (
        torch.randn(num_tokens, rope_dim // 2, device=device, generator=g).cumsum(0)
        * 0.01
    )
    # a genuine float32 cache (not bf16 values widened), or the bf16 cache eager uses
    cache = torch.cat((angles.cos(), angles.sin()), dim=-1).to(cache_dtype)
    if shuffle_positions:
        positions = torch.randperm(num_tokens, device=device, generator=g)
    else:
        positions = torch.arange(num_tokens, device=device)
    if variant == "int32_positions":
        positions = positions.to(torch.int32)

    def split(buf):
        rows = buf.view(num_tokens, heads, head_dim)
        return (
            rows[:, :num_qo_heads],
            rows[:, num_qo_heads : num_qo_heads + num_kv_heads],
        )

    q, k = split(qkv)
    # eager type promotion: bf16 * fp32 RoPE stays in fp32 and rounds once in .to(dtype)
    ref_q = _eager_rope(norms[0](q), cache[positions], rope_dim, is_neox).to(dtype)
    ref_k = _eager_rope(norms[1](k), cache[positions], rope_dim, is_neox).to(dtype)

    out_padded = padded.clone()
    out = out_padded[:, : heads * head_dim]
    q, k = split(out)
    # 4D: [batch, seq, heads, head_dim] views of the same rows
    kq, kk = (t.unflatten(0, (2, -1)) for t in (q, k)) if variant == "4d" else (q, k)
    sgl_kernel.fused_inplace_qknorm_rope(
        kq,
        kk,
        norms[0].weight,
        norms[1].weight,
        cache,
        positions,
        is_neox,
        eps=1e-5,
        head_dim=head_dim,
        rope_dim=rope_dim,
        round_norm_before_rope=True,
    )
    assert torch.equal(q, ref_q)
    assert torch.equal(k, ref_k)
    v_cols = slice((num_qo_heads + num_kv_heads) * head_dim, None)
    assert torch.equal(out[:, v_cols], qkv[:, v_cols])
    assert torch.equal(out_padded[:, heads * head_dim :], padded[:, heads * head_dim :])


@pytest.mark.parametrize(
    "head_dim,is_neox,rope_dim,dtype",
    [
        (256, True, 128, torch.bfloat16),  # summation order not reproduced
        (96, True, 96, torch.bfloat16),  # 6 elements per lane: not whole torch lanes
        (128, True, 96, torch.float32),  # fp32 order not verified
        (128, True, 96, torch.float16),  # per-op fp16 rounding not implemented
        (128, True, 40, torch.bfloat16),  # rotary halves split a lane
        (64, True, 12, torch.bfloat16),  # rotary halves split a lane at head_dim 64
        (128, True, 0, torch.bfloat16),  # no rotary dims
    ],
)
def test_fused_inplace_qknorm_rope_round_norm_before_rope_rejects_unsupported(
    head_dim, is_neox, rope_dim, dtype
):
    q = torch.randn(4, 2, head_dim, dtype=dtype, device=device)
    k = torch.randn(4, 2, head_dim, dtype=dtype, device=device)
    w = torch.ones(head_dim, dtype=dtype, device=device)
    cache = torch.zeros(4, rope_dim, dtype=torch.float32, device=device)
    positions = torch.arange(4, device=device)
    assert not sgl_kernel.can_use_fused_inplace_qknorm_rope(
        head_dim, rope_dim, is_neox, dtype, round_norm_before_rope=True
    )
    with pytest.raises(RuntimeError, match="round_norm_before_rope"):
        sgl_kernel.fused_inplace_qknorm_rope(
            q, k, w, w, cache, positions, is_neox, round_norm_before_rope=True
        )


@pytest.mark.parametrize("round_norm_before_rope", [False, True])
@pytest.mark.parametrize("cache_dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("is_neox", [True, False])
@pytest.mark.parametrize("head_dim", [48, 64, 96, 128, 256])
def test_can_use_fused_inplace_qknorm_rope_matches_the_op(
    head_dim, is_neox, dtype, cache_dtype, round_norm_before_rope
):
    for rope_dim in (0, 12, 16, 32, 36, 40, 64, 96, 128, 256, 512):
        q = torch.randn(3, 2, head_dim, dtype=dtype, device=device)
        k = torch.randn(3, 2, head_dim, dtype=dtype, device=device)
        w = torch.ones(head_dim, dtype=dtype, device=device)
        cache = torch.zeros(3, rope_dim, dtype=cache_dtype, device=device)
        positions = torch.arange(3, device=device)
        try:
            sgl_kernel.fused_inplace_qknorm_rope(
                q,
                k,
                w,
                w,
                cache,
                positions,
                is_neox,
                round_norm_before_rope=round_norm_before_rope,
            )
            accepted = True
        except RuntimeError:
            accepted = False
        assert accepted == sgl_kernel.can_use_fused_inplace_qknorm_rope(
            head_dim, rope_dim, is_neox, dtype, cache_dtype, round_norm_before_rope
        ), f"rope_dim={rope_dim}"


def _v41_page_bytes(page_size: int) -> int:
    return -(-(page_size * 528) // 512) * 512


def fused_k_norm_rope_flashmla_v41_reference(
    kv, kv_weight, freqs_real, positions, out_loc, kvcache, eps, page_size
):
    """Torch mirror of the V41 branch of sglang's CUDA `fused_k_norm_rope_flashmla`:
    fp32 rmsnorm with weight, round to the input dtype, GPT-J RoPE on the last 64
    dims and round again, then 512 e4m3 values + 16 ue8m0 scales (one per 32 values,
    scale = 2^ceil(log2(max(amax / 448, 1e-4)))) into the paged cache."""
    x = kv.float()
    x = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps) * kv_weight.float()
    x = x.to(kv.dtype).float()
    freq = freqs_real[positions.long()].view(-1, 32, 2)
    tail = x[:, 448:].view(-1, 32, 2)
    re = tail[..., 0] * freq[..., 0] - tail[..., 1] * freq[..., 1]
    im = tail[..., 0] * freq[..., 1] + tail[..., 1] * freq[..., 0]
    x[:, 448:] = torch.stack([re, im], dim=-1).flatten(1).to(kv.dtype).float()

    tiles = x.view(-1, 16, 32)
    scale = (tiles.abs().amax(-1) / 448.0).clamp_min(1e-4)
    bits = scale.view(torch.int32)
    exponent = ((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0).to(torch.int32)
    scale = (exponent << 23).view(torch.float32)
    data = (tiles / scale.unsqueeze(-1)).to(torch.float8_e4m3fn).view(torch.uint8)
    scale_u8 = scale.to(torch.float8_e8m0fnu).view(torch.uint8)

    valid = out_loc >= 0
    loc = out_loc[valid].long()
    page, slot = loc // page_size, loc % page_size
    cols = torch.arange(512, device=kv.device)
    kvcache[page.unsqueeze(1), (slot * 512).unsqueeze(1) + cols] = data[valid].flatten(
        1
    )
    scols = torch.arange(16, device=kv.device)
    base = page_size * 512 + slot * 16
    kvcache[page.unsqueeze(1), base.unsqueeze(1) + scols] = scale_u8[valid]


def _dequant_v41(kvcache, out_loc, page_size):
    loc = out_loc[out_loc >= 0].long()
    page, slot = loc // page_size, loc % page_size
    cols = torch.arange(512, device=kvcache.device)
    data = kvcache[page.unsqueeze(1), (slot * 512).unsqueeze(1) + cols]
    scols = torch.arange(16, device=kvcache.device)
    scale = kvcache[
        page.unsqueeze(1), (page_size * 512 + slot * 16).unsqueeze(1) + scols
    ]
    values = data.view(torch.float8_e4m3fn).float().view(-1, 16, 32)
    return (values * scale.view(torch.float8_e8m0fnu).float().unsqueeze(-1)).flatten(1)


def _v41_written_mask(kvcache, out_loc, page_size):
    """The bytes of the data and scale rows of the tokens with a valid out_loc."""
    mask = torch.zeros_like(kvcache, dtype=torch.bool)
    loc = out_loc[out_loc >= 0].long()
    page, slot = loc // page_size, loc % page_size
    cols = torch.arange(512, device=kvcache.device)
    mask[page.unsqueeze(1), (slot * 512).unsqueeze(1) + cols] = True
    scols = torch.arange(16, device=kvcache.device)
    mask[page.unsqueeze(1), (page_size * 512 + slot * 16).unsqueeze(1) + scols] = True
    return mask


@pytest.mark.parametrize("batch_size", [1, 7, 33, 512])
@pytest.mark.parametrize("page_size", [1, 64, 256])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("position_dtype", [torch.int32, torch.int64])
def test_fused_k_norm_rope_flashmla_v41(batch_size, page_size, dtype, position_dtype):
    """V41 (528 B/token) layout of fused_k_norm_rope_flashmla against the torch mirror."""
    torch.random.manual_seed(batch_size + page_size)
    max_pos, eps = 4096, 1e-6
    # A strided kv row, as sglang passes `qkv_a[..., q_lora_rank:]`.
    kv = torch.randn(batch_size, 1024 + 512, dtype=dtype, device=device)[:, 1024:]
    kv_weight = (1.0 + 0.2 * torch.randn(512, device=device)).to(dtype)
    angles = torch.rand(max_pos, 32, device=device) * 6.28
    freqs_real = torch.view_as_real(
        torch.polar(torch.ones_like(angles), angles)
    ).flatten(-2)
    positions = torch.randint(
        0, max_pos, (batch_size,), dtype=position_dtype, device=device
    )
    npages = (batch_size + page_size - 1) // page_size + 2
    out_loc = torch.randperm(npages * page_size, device=device)[:batch_size].int()
    out_loc[1::3] = -1  # skipped slots; a single token still gets stored

    kvcache_test = torch.full(
        (npages, _v41_page_bytes(page_size)), 0xA5, dtype=torch.uint8, device=device
    )
    kvcache_ref = kvcache_test.clone()
    sgl_kernel.fused_k_norm_rope_flashmla(
        kv,
        kv_weight,
        freqs_real,
        positions,
        out_loc,
        kvcache_test,
        eps,
        page_size,
        "v41",
    )
    fused_k_norm_rope_flashmla_v41_reference(
        kv, kv_weight, freqs_real, positions, out_loc, kvcache_ref, eps, page_size
    )

    # Bytes outside the written rows (skipped slots, page padding) keep their fill
    # exactly. Inside them, rsqrt and the sum order differ from torch, so a value on a
    # dtype / e4m3 rounding boundary may move by one code.
    written = _v41_written_mask(kvcache_test, out_loc, page_size)
    assert torch.equal(kvcache_test[~written], kvcache_ref[~written])
    diff = (kvcache_test != kvcache_ref)[written]
    assert diff.float().mean().item() < 2e-3, f"{int(diff.sum())} differing bytes"
    test_vals = _dequant_v41(kvcache_test, out_loc, page_size)
    ref_vals = _dequant_v41(kvcache_ref, out_loc, page_size)
    torch.testing.assert_close(test_vals, ref_vals, rtol=0.13, atol=1e-6)


def test_fused_k_norm_rope_flashmla_v41_skips_slots_past_cache():
    """out_loc entries past the last page are skipped, like negative ones."""
    page_size, npages = 64, 2
    kv = torch.randn(3, 512, dtype=torch.bfloat16, device=device)
    weight = torch.ones(512, dtype=torch.bfloat16, device=device)
    angles = torch.rand(16, 32, device=device) * 6.28
    freqs = torch.view_as_real(torch.polar(torch.ones_like(angles), angles)).flatten(-2)
    positions = torch.arange(3, device=device)
    # One page past the cache stays untouched; the first and last entries are past it.
    storage = torch.full(
        (npages + 1, _v41_page_bytes(page_size)), 0xA5, dtype=torch.uint8, device=device
    )
    cache = storage[:npages]
    out_loc = torch.tensor(
        [npages * page_size, 5, (npages + 7) * page_size + 3],
        dtype=torch.int32,
        device=device,
    )
    sgl_kernel.fused_k_norm_rope_flashmla(
        kv, weight, freqs, positions, out_loc, cache, 1e-6, page_size, "v41"
    )
    ref = torch.full_like(cache, 0xA5)
    kept = torch.tensor([-1, 5, -1], dtype=torch.int32, device=device)
    fused_k_norm_rope_flashmla_v41_reference(
        kv, weight, freqs, positions, kept, ref, 1e-6, page_size
    )
    torch.xpu.synchronize()
    assert bool((storage[npages] == 0xA5).all())
    written = _v41_written_mask(cache, kept, page_size)
    assert torch.equal(cache[~written], ref[~written])
    torch.testing.assert_close(
        _dequant_v41(cache, kept, page_size),
        _dequant_v41(ref, kept, page_size),
        rtol=0.13,
        atol=1e-6,
    )


def test_fused_k_norm_rope_flashmla_v41_errors():
    kv = torch.randn(2, 512, dtype=torch.bfloat16, device=device)
    weight = torch.ones(512, dtype=torch.bfloat16, device=device)
    freqs = torch.zeros(16, 64, device=device)
    pos = torch.zeros(2, dtype=torch.int32, device=device)
    loc = torch.zeros(2, dtype=torch.int32, device=device)
    v4_cache = torch.zeros((2, 584 * 64), dtype=torch.uint8, device=device)
    with pytest.raises(RuntimeError, match="stride"):
        sgl_kernel.fused_k_norm_rope_flashmla(
            kv, weight, freqs, pos, loc, v4_cache, 1e-6, 64, "v41"
        )
    # The right page stride, but rows too short for a 1024-byte page.
    short = torch.empty_strided((1, 512), (1024, 1), dtype=torch.uint8, device=device)
    with pytest.raises(RuntimeError, match="rows must hold"):
        sgl_kernel.fused_k_norm_rope_flashmla(
            kv, weight, freqs, pos, loc, short, 1e-6, 1, "v41"
        )
    with pytest.raises(RuntimeError, match="layout"):
        sgl_kernel.fused_k_norm_rope_flashmla(
            kv, weight, freqs, pos, loc, v4_cache, 1e-6, 64, "v41_fp4"
        )
    # The right page stride, but logical pages that overlap in memory.
    page_bytes = _v41_page_bytes(64)
    storage = torch.zeros(3 * page_bytes, dtype=torch.uint8, device=device)
    overlapping = storage.as_strided((2, 2 * page_bytes), (page_bytes, 1))
    with pytest.raises(RuntimeError, match="kvcache must be contiguous"):
        sgl_kernel.fused_k_norm_rope_flashmla(
            kv, weight, freqs, pos, loc, overlapping, 1e-6, 64, "v41"
        )
    assert int(storage.sum()) == 0


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
