"""
Tests for SYCL JIT kernel accuracy against AOT kernels.

These tests validate that JIT-compiled kernels produce the same results as
their AOT counterparts or PyTorch reference implementations.
"""

import pytest
import torch

try:
    import sgl_kernel

    HAS_SGL_KERNEL = True
except ImportError:
    HAS_SGL_KERNEL = False

try:
    from sgl_kernel.jit import apply_rope_inplace as jit_rope
    from sgl_kernel.jit import fused_inplace_qknorm as jit_qknorm
    from sgl_kernel.jit import gelu_and_mul as jit_gelu_and_mul
    from sgl_kernel.jit import gelu_tanh_and_mul as jit_gelu_tanh_and_mul
    from sgl_kernel.jit import moe_align_block_size as jit_moe_align_block_size
    from sgl_kernel.jit import moe_fused_gate as jit_moe_fused_gate
    from sgl_kernel.jit import per_tensor_quant_fp8 as jit_per_tensor_quant_fp8
    from sgl_kernel.jit import (
        per_token_group_quant_8bit as jit_per_token_group_quant_8bit,
    )
    from sgl_kernel.jit import (
        per_token_group_quant_8bit_v2 as jit_per_token_group_quant_8bit_v2,
    )
    from sgl_kernel.jit import rmsnorm as jit_rmsnorm
    from sgl_kernel.jit import silu_and_mul as jit_silu_and_mul
    from sgl_kernel.jit import timestep_embedding as jit_timestep_embedding
    from sgl_kernel.jit import topk_sigmoid as jit_topk_sigmoid

    HAS_SGLANG_JIT = True
except ImportError:
    HAS_SGLANG_JIT = False

HAS_XPU = hasattr(torch, "xpu") and torch.xpu.is_available()


# PyTorch reference implementations


def reference_qknorm(q, k, q_weight, k_weight, eps=1e-6):
    """PyTorch reference implementation of QKNorm."""
    q_rms = torch.sqrt(torch.mean(q**2, dim=-1, keepdim=True) + eps)
    k_rms = torch.sqrt(torch.mean(k**2, dim=-1, keepdim=True) + eps)
    q_out = (q / q_rms) * q_weight
    k_out = (k / k_rms) * k_weight
    return q_out, k_out


def reference_timestep_embedding(
    t: torch.Tensor,
    dim: int,
    flip_sin_to_cos: bool = False,
    downscale_freq_shift: float = 0.0,
    scale: float = 1.0,
    max_period: int = 10000,
) -> torch.Tensor:
    """PyTorch reference implementation of Timestep Embedding."""
    half_dim = dim // 2

    # Compute frequency schedule
    freqs = torch.exp(
        -torch.log(torch.tensor(max_period, dtype=torch.float32, device=t.device))
        * torch.arange(0, half_dim, dtype=torch.float32, device=t.device)
        / (half_dim - downscale_freq_shift)
    )

    # Compute angles
    t_float = t.float().view(-1, 1)
    args = scale * t_float * freqs.view(1, -1)

    # Compute embeddings
    cos_emb = torch.cos(args)
    sin_emb = torch.sin(args)

    if flip_sin_to_cos:
        output = torch.cat([cos_emb, sin_emb], dim=-1)
    else:
        output = torch.cat([sin_emb, cos_emb], dim=-1)

    return output


@pytest.mark.skipif(not HAS_SGLANG_JIT, reason="Requires SGLang for JIT compilation")
@pytest.mark.skipif(not HAS_SGL_KERNEL, reason="Requires sgl_kernel for AOT comparison")
@pytest.mark.skipif(not HAS_XPU, reason="Requires XPU device")
def test_rmsnorm_jit_vs_aot():
    """Test RMSNorm JIT accuracy vs AOT for hidden_size=4096, dtype=float16."""
    device = "xpu"
    dtype = torch.float16
    hidden_size = 4096
    batch_size = 32
    eps = 1e-6

    x = torch.randn(batch_size, hidden_size, dtype=dtype, device=device)
    weight = torch.randn(hidden_size, dtype=dtype, device=device)

    # AOT kernel: sgl_kernel.rmsnorm(input, weight, eps, out=None) -> Tensor
    y_aot = sgl_kernel.rmsnorm(x.clone(), weight, eps)

    # JIT kernel (in-place operation, modifies out parameter)
    y_jit = torch.empty_like(x)
    jit_rmsnorm(x.clone(), weight, out=y_jit, eps=eps)

    # Compare accuracy
    torch.testing.assert_close(y_jit, y_aot, rtol=1e-2, atol=1e-2)


@pytest.mark.skipif(not HAS_SGLANG_JIT, reason="Requires SGLang for JIT compilation")
@pytest.mark.skipif(not HAS_XPU, reason="Requires XPU device")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize(
    "num_tokens, num_qo_heads, num_kv_heads, head_dim",
    # (64, 16, 16, 512) is symmetric (num_qo_heads == num_kv_heads), exercising
    # the CTA path. (2048, 8, 2, 128) and (1, 32, 4, 128) are asymmetric GQA
    # shapes on the warp path: (1, 32, 4, 128) matches sglang's Qwen3-MoE/Beam
    # XPU decode callers (num_qo_heads=32, num_kv_heads=4, head_dim=128) with
    # num_tokens=1, the small-total_work regime where the persistent launch's
    # grid can collapse to very few work-groups.
    [(2048, 8, 2, 128), (64, 16, 16, 512), (32, 8, 8, 1024), (1, 32, 4, 128)],
)
@pytest.mark.parametrize("packed_qkv", [False, True])
def test_qknorm_jit_vs_reference(
    dtype, packed_qkv, num_tokens, num_qo_heads, num_kv_heads, head_dim
):
    """Test QKNorm JIT accuracy vs PyTorch reference for head_dim=128.

    With ``packed_qkv`` the q/k inputs are slices of a fused QKV projection, so
    they are not contiguous: only the per-token row stride differs, which the
    kernel takes as a parameter. V must then stay untouched.
    """
    device = "xpu"
    eps = 1e-6

    qkv = torch.randn(
        num_tokens,
        (num_qo_heads + 2 * num_kv_heads) * head_dim,
        dtype=dtype,
        device=device,
    )
    q_size, kv_size = num_qo_heads * head_dim, num_kv_heads * head_dim
    q, k, v = qkv.split([q_size, kv_size, kv_size], dim=-1)
    q = q.view(num_tokens, num_qo_heads, head_dim)
    k = k.view(num_tokens, num_kv_heads, head_dim)
    if not packed_qkv:
        q, k = q.contiguous(), k.contiguous()
    if num_tokens > 1:
        assert q.is_contiguous() is not packed_qkv

    q_weight = torch.randn(head_dim, dtype=dtype, device=device)
    k_weight = torch.randn(head_dim, dtype=dtype, device=device)

    # The kernel accumulates in fp32 and rounds once on write-back, so fp32 is the
    # ground truth; a dtype-native reference is a coarser approximation than the kernel.
    q_ref, k_ref = reference_qknorm(
        q.float(), k.float(), q_weight.float(), k_weight.float(), eps
    )
    v_ref = v.clone()

    # JIT kernel (in-place operation)
    jit_qknorm(q, k, q_weight, k_weight, eps, head_dim=head_dim)

    # Compare accuracy
    torch.testing.assert_close(q.float(), q_ref, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(k.float(), k_ref, rtol=1e-2, atol=1e-2)
    assert torch.equal(v, v_ref)


@pytest.mark.skipif(not HAS_SGLANG_JIT, reason="Requires SGLang for JIT compilation")
@pytest.mark.skipif(not HAS_XPU, reason="Requires XPU device")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("pad_elems", [1, 2, 4])
def test_qknorm_jit_padded_stride(dtype, pad_elems):
    """QKNorm JIT accuracy under padded packed-QKV layouts.

    head_dim=128 gives elems_per_thread=8, so the kernel's vec_size candidates
    are {8, 4, 2, 1}. Shifting both the packed-QKV base pointer and the
    per-token row stride by ``pad_elems`` elements caps the achievable vector
    width at gcd(pad_elems, 8): pad_elems=4 forces vec_size<=4, pad_elems=2
    forces vec_size<=2, and the odd pad_elems=1 forces the fully scalar
    vec_size=1 path. This exercises `qknorm_pick_aligned_vec_size`'s pointer
    and stride alignment checks without relying on a specific device's
    preferred vector width.
    """
    device = "xpu"
    num_tokens = 256
    num_qo_heads, num_kv_heads, head_dim = 8, 2, 128
    eps = 1e-6

    row_elems = (num_qo_heads + 2 * num_kv_heads) * head_dim
    stride = row_elems + pad_elems

    # The leading `pad_elems` offset shifts q/k's base pointer by pad_elems
    # dtype elements; the extra `pad_elems` gap per row shifts the row stride
    # by the same amount, so both the pointer and stride checks are exercised
    # together, as they would be for a slice of a larger padded buffer.
    buf = torch.randn(num_tokens * stride + pad_elems, dtype=dtype, device=device)
    qkv = buf[pad_elems:].as_strided((num_tokens, row_elems), (stride, 1))

    q_size, kv_size = num_qo_heads * head_dim, num_kv_heads * head_dim
    q = qkv[:, :q_size].unflatten(1, (num_qo_heads, head_dim))
    k = qkv[:, q_size : q_size + kv_size].unflatten(1, (num_kv_heads, head_dim))
    v = qkv[:, q_size + kv_size :]

    q_weight = torch.randn(head_dim, dtype=dtype, device=device)
    k_weight = torch.randn(head_dim, dtype=dtype, device=device)

    q_ref, k_ref = reference_qknorm(
        q.float(), k.float(), q_weight.float(), k_weight.float(), eps
    )
    v_ref = v.clone()
    before = buf.clone()

    # JIT kernel (in-place operation)
    jit_qknorm(q, k, q_weight, k_weight, eps, head_dim=head_dim)

    # Compare accuracy
    torch.testing.assert_close(q.float(), q_ref, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(k.float(), k_ref, rtol=1e-2, atol=1e-2)
    assert torch.equal(v, v_ref)

    # Bytes outside the packed-QKV view (the leading pad plus the per-row
    # gaps) must be untouched regardless of which vector width was chosen.
    in_view = torch.zeros_like(buf, dtype=torch.bool)
    in_view[pad_elems:].as_strided((num_tokens, row_elems), (stride, 1)).fill_(True)
    assert torch.equal(buf[~in_view], before[~in_view])


@pytest.mark.skipif(not HAS_SGLANG_JIT, reason="Requires SGLang for JIT compilation")
@pytest.mark.skipif(not HAS_XPU, reason="Requires XPU device")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_qknorm_jit_misaligned_weight_pointer(dtype):
    """A misaligned q_weight/k_weight pointer alone must force the fully
    scalar vec_size=1 fallback, even when q/k are contiguous and aligned.

    `qknorm_pick_aligned_vec_size` requires every one of q/k/q_weight/k_weight
    to satisfy the elem_size * vec_size byte-alignment check, so a single
    misaligned weight pointer should degrade the whole launch to vec_size=1.
    """
    device = "xpu"
    num_tokens = 256
    num_qo_heads, num_kv_heads, head_dim = 8, 2, 128
    eps = 1e-6

    q = torch.randn(num_tokens, num_qo_heads, head_dim, dtype=dtype, device=device)
    k = torch.randn(num_tokens, num_kv_heads, head_dim, dtype=dtype, device=device)

    # Slice the weight out of a buffer with 1 leading padding element so its
    # data_ptr() sits at an odd multiple of the dtype size: no vec_size > 1
    # can satisfy the byte-alignment check below.
    q_weight = torch.randn(head_dim + 1, dtype=dtype, device=device)[1:]
    k_weight = torch.randn(head_dim + 1, dtype=dtype, device=device)[1:]
    assert q_weight.is_contiguous() and k_weight.is_contiguous()
    assert q_weight.data_ptr() % (2 * q_weight.element_size()) != 0
    assert k_weight.data_ptr() % (2 * k_weight.element_size()) != 0

    q_ref, k_ref = reference_qknorm(
        q.float(), k.float(), q_weight.float(), k_weight.float(), eps
    )

    # JIT kernel (in-place operation)
    jit_qknorm(q, k, q_weight, k_weight, eps, head_dim=head_dim)

    # Compare accuracy
    torch.testing.assert_close(q.float(), q_ref, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(k.float(), k_ref, rtol=1e-2, atol=1e-2)


def reference_rope(q, k, cos_sin_cache, positions, is_neox, rope_dim):
    """PyTorch reference implementation of RoPE (both neox and GPT-J styles).

    cos_sin_cache: [max_pos, rope_dim] float32, first half cos, second half sin.
    q/k: [batch, num_heads, head_dim] - head_dim >= rope_dim.
    positions: [batch] int64.
    """
    half = rope_dim // 2
    cos = cos_sin_cache[positions, :half].float()  # [batch, half]
    sin = cos_sin_cache[positions, half:rope_dim].float()  # [batch, half]

    def apply(x):
        x_rot = x[..., :rope_dim].float()
        if is_neox:
            x1 = x_rot[..., :half]
            x2 = x_rot[..., half:]
            rotated = torch.cat([-x2, x1], dim=-1)
        else:
            x1 = x_rot[..., 0::2]
            x2 = x_rot[..., 1::2]
            rotated = torch.stack([-x2, x1], dim=-1).flatten(-2)
        cos_b = cos[:, None, :]  # [batch, 1, half]
        sin_b = sin[:, None, :]
        if is_neox:
            out = x_rot * torch.cat([cos_b, cos_b], dim=-1) + rotated * torch.cat(
                [sin_b, sin_b], dim=-1
            )
        else:
            cos_full = torch.stack([cos_b, cos_b], dim=-1).flatten(-2)
            sin_full = torch.stack([sin_b, sin_b], dim=-1).flatten(-2)
            out = x_rot * cos_full + rotated * sin_full
        return torch.cat([out.to(x.dtype), x[..., rope_dim:]], dim=-1)

    return apply(q), apply(k)


@pytest.mark.parametrize("is_neox", [True, False])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.skipif(not HAS_SGLANG_JIT, reason="Requires SGLang for JIT compilation")
@pytest.mark.skipif(not HAS_XPU, reason="Requires XPU device")
def test_rope_jit_vs_reference(is_neox, dtype):
    """Test JIT RoPE accuracy vs PyTorch reference for both neox/GPT-J styles."""
    device = "xpu"
    batch_size = 16
    num_heads = 8
    head_dim = 128
    rope_dim = 128
    max_pos = 4096

    torch.manual_seed(42)
    q = torch.randn(batch_size, num_heads, head_dim, dtype=dtype, device=device)
    k = torch.randn(batch_size, num_heads, head_dim, dtype=dtype, device=device)
    positions = torch.arange(batch_size, dtype=torch.int64, device=device)
    cos_sin_cache = torch.randn(max_pos, rope_dim, dtype=torch.float32, device=device)

    q_ref, k_ref = reference_rope(
        q.cpu().float(),
        k.cpu().float(),
        cos_sin_cache.cpu(),
        positions.cpu(),
        is_neox,
        rope_dim,
    )
    q_ref = q_ref.to(dtype=dtype, device=device)
    k_ref = k_ref.to(dtype=dtype, device=device)

    q_jit = q.clone()
    k_jit = k.clone()
    jit_rope(q_jit, k_jit, cos_sin_cache, positions, is_neox=is_neox, rope_dim=rope_dim)

    torch.testing.assert_close(q_jit, q_ref, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(k_jit, k_ref, rtol=1e-2, atol=1e-2)


@pytest.mark.skipif(not HAS_SGLANG_JIT, reason="Requires SGLang for JIT compilation")
@pytest.mark.skipif(not HAS_XPU, reason="Requires XPU device")
def test_timestep_embedding_jit_vs_reference():
    """Test Timestep Embedding JIT accuracy vs PyTorch reference for dim=256, dtype=float32."""
    device = "xpu"
    dtype = torch.float32
    batch_size = 128
    dim = 256

    timesteps = torch.randn(batch_size, dtype=dtype, device=device)

    # PyTorch reference with default parameters
    y_ref = reference_timestep_embedding(
        timesteps.clone(),
        dim,
        flip_sin_to_cos=False,
        downscale_freq_shift=0.0,
        scale=1.0,
        max_period=10000,
    )

    # JIT kernel with default parameters
    y_jit = jit_timestep_embedding(
        timesteps.clone(),
        dim,
        flip_sin_to_cos=False,
        downscale_freq_shift=0.0,
        scale=1.0,
        max_period=10000,
        dtype=dtype,
    )

    # Compare accuracy
    torch.testing.assert_close(y_jit, y_ref, rtol=1e-3, atol=1e-3)


@pytest.mark.parametrize(
    "num_tokens,hidden_dim,group_size",
    [
        (128, 1024, 128),
        (64, 512, 64),
        (256, 4096, 256),
        (5120, 7168, 128),  # prefill-ish shape
    ],
)
@pytest.mark.parametrize("dst_dtype", [torch.float8_e4m3fn, torch.int8])
@pytest.mark.parametrize("src_dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.skipif(not HAS_SGL_KERNEL, reason="Requires AOT sgl_kernel")
@pytest.mark.skipif(not HAS_SGLANG_JIT, reason="Requires SGLang for JIT compilation")
@pytest.mark.skipif(not HAS_XPU, reason="Requires XPU device")
def test_per_token_group_quant_8bit_jit_vs_aot(
    num_tokens, hidden_dim, group_size, dst_dtype, src_dtype
):
    """JIT vs AOT per-token-group 8-bit quantization (row-major scales).

    Scales match closely; quant codes agree with AOT to within one ULP (int8)
    or one e4m3 step (fp8) -- both kernels do a reciprocal-multiply-then-clamp,
    so results only differ at quantization boundaries, exactly as the AOT kernel
    differs from a pure-division reference.
    """
    device = "xpu"
    eps = 1e-10
    fp8_max = float(torch.finfo(dst_dtype).max) if dst_dtype != torch.int8 else 127.0
    fp8_min = -fp8_max

    torch.manual_seed(0)
    x = torch.randn(num_tokens, hidden_dim, dtype=src_dtype, device=device)
    num_groups = hidden_dim // group_size

    def _empty_outputs():
        q = torch.empty(num_tokens, hidden_dim, dtype=dst_dtype, device=device)
        s = torch.empty(num_tokens, num_groups, dtype=torch.float32, device=device)
        return q, s

    q_aot, s_aot = _empty_outputs()
    torch.ops.sgl_kernel.sgl_per_token_group_quant_8bit.default(
        x, q_aot, s_aot, group_size, eps, fp8_min, fp8_max, False
    )

    q_jit, s_jit = _empty_outputs()
    jit_per_token_group_quant_8bit(
        x, q_jit, s_jit, group_size, eps, fp8_min, fp8_max, scale_ue8m0=False
    )

    # Scales match tightly.
    torch.testing.assert_close(s_jit, s_aot, rtol=1e-3, atol=1e-5)

    # Quant codes: bounded difference (boundary rounding only).
    if dst_dtype == torch.int8:
        max_ulp = (q_jit.to(torch.int32) - q_aot.to(torch.int32)).abs().max().item()
        assert max_ulp <= 1, f"int8 quant differs from AOT by {max_ulp} > 1 ULP"
    else:
        # Compare dequantized magnitudes (fp8 codes aren't ordered as raw bytes).
        dq = lambda q, s: (
            q.view(num_tokens, num_groups, group_size).to(torch.float32)
            * s.unsqueeze(2)
        )
        torch.testing.assert_close(
            dq(q_jit, s_jit), dq(q_aot, s_aot), rtol=1e-1, atol=1e-1
        )


@pytest.mark.parametrize(
    "num_experts",
    [8, 32, 128, 256, 5, 100],  # power-of-2 fast path + general fallback (5, 100)
)
@pytest.mark.parametrize("with_bias", [False, True])
@pytest.mark.parametrize("num_fused_shared_experts", [0, 1])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.skipif(not HAS_SGL_KERNEL, reason="Requires AOT sgl_kernel")
@pytest.mark.skipif(not HAS_SGLANG_JIT, reason="Requires SGLang for JIT compilation")
@pytest.mark.skipif(not HAS_XPU, reason="Requires XPU device")
def test_topk_sigmoid_jit_vs_aot(
    num_experts, with_bias, num_fused_shared_experts, dtype
):
    """Test JIT fused sigmoid top-k gate vs the AOT sgl_kernel.topk_sigmoid op.

    Covers both AOT code paths: the power-of-2 optimized kernel (8/32/128/256)
    and the general fallback (5/100), plus bias-aware ranking, renormalization,
    and the fused shared expert.
    """
    device = "xpu"
    num_tokens = 64
    routed_scaling_factor = 2.5
    renormalize = True
    topk = min(num_experts, 6)
    if topk <= num_fused_shared_experts:
        pytest.skip("topk must be > num_fused_shared_experts")

    torch.manual_seed(0)
    gating = torch.randn(num_tokens, num_experts, dtype=dtype, device=device)
    bias = (
        torch.randn(num_experts, dtype=torch.float32, device=device)
        if with_bias
        else None
    )

    def _run(use_aot):
        w = torch.empty(num_tokens, topk, dtype=torch.float32, device=device)
        idx = torch.empty(num_tokens, topk, dtype=torch.int32, device=device)
        if use_aot:
            torch.ops.sgl_kernel.topk_sigmoid.default(
                w,
                idx,
                gating,
                renormalize,
                bias,
                routed_scaling_factor,
                num_fused_shared_experts,
            )
        else:
            jit_topk_sigmoid(
                w,
                idx,
                gating,
                renormalize,
                bias,
                routed_scaling_factor,
                num_fused_shared_experts,
            )
        return w, idx

    w_aot, idx_aot = _run(True)
    w_jit, idx_jit = _run(False)

    # Selected experts (as a per-row set) and their weights must match AOT.
    assert torch.equal(
        idx_jit.sort(dim=-1).values, idx_aot.sort(dim=-1).values
    ), "JIT and AOT selected different experts"
    torch.testing.assert_close(
        w_jit.sort(dim=-1).values,
        w_aot.sort(dim=-1).values,
        rtol=1e-2,
        atol=1e-2,
    )


def reference_moe_fused_gate(scores, bias, num_expert_group, topk_group, topk):
    """PyTorch reference for the hierarchical grouped-topk MoE gate.

    Mirrors biased_grouped_topk (renormalize=True, no fused shared experts) and
    serves as ground truth for the JIT kernel. The reference computes in fp32.

    Note: the AOT *dynamic* fallback kernel groups by topk_group instead of
    num_expert_group, so it disagrees with this reference (and with the JIT
    kernel) whenever topk_group != num_expert_group; the JIT kernel
    intentionally follows this reference.
    """
    s = scores.float().sigmoid()
    n, e = s.shape
    scores_for_choice = s + bias.float().unsqueeze(0)
    group_scores = (
        scores_for_choice.view(n, num_expert_group, -1).topk(2, dim=-1)[0].sum(dim=-1)
    )
    group_idx = torch.topk(group_scores, k=topk_group, dim=-1, sorted=False)[1]
    group_mask = torch.zeros_like(group_scores)
    group_mask.scatter_(1, group_idx, 1)
    score_mask = (
        group_mask.unsqueeze(-1)
        .expand(n, num_expert_group, e // num_expert_group)
        .reshape(n, -1)
    )
    tmp_scores = scores_for_choice.masked_fill(~score_mask.bool(), float("-inf"))
    _, topk_ids = torch.topk(tmp_scores, k=topk, dim=-1, sorted=False)
    topk_weights = s.gather(1, topk_ids)
    topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True)
    return topk_weights.to(torch.float32), topk_ids.to(torch.int32)


@pytest.mark.parametrize(
    "num_experts,num_expert_group,topk_group,topk",
    [
        (256, 8, 4, 8),  # DeepSeek-V3  (AOT templated path)
        (128, 4, 2, 4),  # AOT templated path
    ],
)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.skipif(not HAS_SGL_KERNEL, reason="Requires AOT sgl_kernel")
@pytest.mark.skipif(not HAS_SGLANG_JIT, reason="Requires SGLang for JIT compilation")
@pytest.mark.skipif(not HAS_XPU, reason="Requires XPU device")
def test_moe_fused_gate_jit_vs_aot(
    num_experts, num_expert_group, topk_group, topk, dtype
):
    """JIT vs AOT for configs AOT handles via its (correct) templated path.

    The native-dtype compute paths are bit-identical, so this is an exact match
    even in bf16. (The AOT dynamic fallback is not exercised here — it groups by
    topk_group rather than num_expert_group; see test below.)
    """
    device = "xpu"
    num_rows = 64
    routed_scaling_factor = 2.5

    torch.manual_seed(0)
    x = torch.randn(num_rows, num_experts, dtype=dtype, device=device)
    bias = torch.randn(num_experts, dtype=dtype, device=device)

    out_aot, idx_aot = sgl_kernel.moe_fused_gate(
        x.clone(),
        bias.clone(),
        num_expert_group,
        topk_group,
        topk,
        num_fused_shared_experts=0,
        routed_scaling_factor=routed_scaling_factor,
        apply_routed_scaling_factor_on_output=False,
    )
    out_jit, idx_jit = jit_moe_fused_gate(
        x.clone(),
        bias.clone(),
        num_expert_group,
        topk_group,
        topk,
        num_fused_shared_experts=0,
        routed_scaling_factor=routed_scaling_factor,
        apply_routed_scaling_factor_on_output=False,
    )

    assert torch.equal(
        idx_jit.sort(dim=-1).values, idx_aot.sort(dim=-1).values
    ), "JIT and AOT selected different experts"
    torch.testing.assert_close(
        out_jit.sort(dim=-1).values,
        out_aot.sort(dim=-1).values,
        rtol=1e-2,
        atol=1e-2,
    )


@pytest.mark.parametrize(
    "num_experts,num_expert_group,topk_group,topk",
    [
        (256, 8, 4, 8),  # DeepSeek-V3
        (128, 4, 2, 4),
        (64, 8, 4, 6),  # dynamic config, topk_group != num_expert_group
    ],
)
@pytest.mark.skipif(not HAS_SGLANG_JIT, reason="Requires SGLang for JIT compilation")
@pytest.mark.skipif(not HAS_XPU, reason="Requires XPU device")
def test_moe_fused_gate_jit_vs_reference(
    num_experts, num_expert_group, topk_group, topk
):
    """JIT vs PyTorch grouped-topk ground truth (covers the dynamic-only config).

    Uses fp16. In bf16 the sigmoid scores carry only ~2-3 significant digits, so
    many group/expert scores collide to identical values; the kernel's
    shuffle-argmax tie-break and torch.topk's tie-break then legitimately pick
    different (equal-scoring) experts. bf16 correctness is covered instead by
    test_moe_fused_gate_jit_vs_aot, which is bit-exact against the AOT kernel.
    """
    device = "xpu"
    num_rows = 64
    dtype = torch.float16

    torch.manual_seed(0)
    x = torch.randn(num_rows, num_experts, dtype=dtype, device=device)
    bias = torch.randn(num_experts, dtype=dtype, device=device)

    out_ref, idx_ref = reference_moe_fused_gate(
        x, bias, num_expert_group, topk_group, topk
    )
    out_jit, idx_jit = jit_moe_fused_gate(
        x.clone(),
        bias.clone(),
        num_expert_group,
        topk_group,
        topk,
        num_fused_shared_experts=0,
        routed_scaling_factor=1.0,
        apply_routed_scaling_factor_on_output=False,
    )

    assert torch.equal(
        idx_jit.sort(dim=-1).values, idx_ref.sort(dim=-1).values
    ), "JIT and reference selected different experts"
    torch.testing.assert_close(
        out_jit.sort(dim=-1).values,
        out_ref.sort(dim=-1).values,
        rtol=1e-2,
        atol=1e-2,
    )


@pytest.mark.parametrize(
    "seq_length",
    list(range(1, 10))
    + [16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536],
)
@pytest.mark.parametrize(
    "params",
    [
        (128, 4, 2, 4),
        (256, 8, 4, 8),  # deepseek v3
        (512, 16, 8, 16),
    ],
)
# @pytest.mark.parametrize("num_fused_shared_experts", [0, 1, 2])
@pytest.mark.parametrize("num_fused_shared_experts", [0])
@pytest.mark.parametrize("apply_routed_scaling_factor_on_output", [False, True])
@pytest.mark.skipif(not HAS_SGL_KERNEL, reason="Requires AOT sgl_kernel")
@pytest.mark.skipif(not HAS_SGLANG_JIT, reason="Requires SGLang for JIT compilation")
@pytest.mark.skipif(not HAS_XPU, reason="Requires XPU device")
def test_moe_fused_gate_jit_vs_aot_combined(
    seq_length, params, num_fused_shared_experts, apply_routed_scaling_factor_on_output
):
    """Sweep JIT vs AOT across the full AOT test matrix (fp32).

    fp32 avoids the bf16 tie-break ambiguity, and all three configs route
    through AOT's (correct) templated path, so JIT must match AOT exactly.
    """
    num_experts, num_expert_group, topk_group, topk = params
    dtype = torch.float32
    routed_scaling_factor = 2.5

    torch.manual_seed(seq_length)
    tensor = torch.rand((seq_length, num_experts), dtype=dtype, device="xpu")
    bias = torch.rand(num_experts, dtype=dtype, device="xpu")
    topk = topk + num_fused_shared_experts

    out_aot, idx_aot = sgl_kernel.moe_fused_gate(
        tensor.clone(),
        bias.clone(),
        num_expert_group=num_expert_group,
        topk_group=topk_group,
        topk=topk,
        num_fused_shared_experts=num_fused_shared_experts,
        routed_scaling_factor=routed_scaling_factor,
        apply_routed_scaling_factor_on_output=apply_routed_scaling_factor_on_output,
    )
    out_jit, idx_jit = jit_moe_fused_gate(
        tensor.clone(),
        bias.clone(),
        num_expert_group,
        topk_group,
        topk,
        num_fused_shared_experts=num_fused_shared_experts,
        routed_scaling_factor=routed_scaling_factor,
        apply_routed_scaling_factor_on_output=apply_routed_scaling_factor_on_output,
    )

    # When num_fused_shared_experts > 0, the last topk slots are shared experts;
    # only validate that both place them in [num_experts, num_experts + n).
    if num_fused_shared_experts > 0:
        valid_min = num_experts
        valid_max = num_experts + num_fused_shared_experts
        for tag, ids in (("JIT", idx_jit), ("AOT", idx_aot)):
            shared = ids[:, -num_fused_shared_experts:]
            assert torch.all(
                (shared >= valid_min) & (shared < valid_max)
            ), f"{tag} shared expert indices out of [{valid_min}, {valid_max})"
        idx_jit = idx_jit[:, :-num_fused_shared_experts]
        idx_aot = idx_aot[:, :-num_fused_shared_experts]
        out_jit = out_jit[:, :-num_fused_shared_experts]
        out_aot = out_aot[:, :-num_fused_shared_experts]

    idx_check = torch.allclose(
        idx_jit.sort(dim=-1)[0].to(torch.int32),
        idx_aot.sort(dim=-1)[0].to(torch.int32),
        rtol=1e-04,
        atol=1e-05,
    )
    output_check = torch.allclose(
        out_jit.sort(dim=-1)[0].to(torch.float32),
        out_aot.sort(dim=-1)[0].to(torch.float32),
        rtol=1e-02,
        atol=1e-03,
    )

    assert idx_check, (
        f"JIT/AOT indices mismatch at seq_length {seq_length}, dtype {dtype}, "
        f"params {params}, num_fused_shared_experts {num_fused_shared_experts}"
    )
    assert output_check, (
        f"JIT/AOT output mismatch at seq_length {seq_length}, dtype {dtype}, "
        f"params {params}, num_fused_shared_experts {num_fused_shared_experts}"
    )


@pytest.mark.parametrize(
    "shape",
    [(128, 1024), (1, 4096), (5120, 7168), (3, 17)],  # last one exercises scalar tail
)
@pytest.mark.parametrize("is_static", [False, True])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.skipif(not HAS_SGL_KERNEL, reason="Requires AOT sgl_kernel")
@pytest.mark.skipif(not HAS_SGLANG_JIT, reason="Requires SGLang for JIT compilation")
@pytest.mark.skipif(not HAS_XPU, reason="Requires XPU device")
def test_per_tensor_quant_fp8_jit_vs_aot(shape, is_static, dtype):
    """Test JIT per-tensor FP8 quant vs the AOT op (dynamic and static paths).

    The compute is a plain scale-clip-cast, so JIT matches AOT bit-exactly:
    scales agree and the fp8 quant codes are byte-identical.
    """
    device = "xpu"
    torch.manual_seed(0)
    x = torch.randn(*shape, dtype=dtype, device=device)

    def _run(use_aot, scale=None):
        xq = torch.empty_like(x, dtype=torch.float8_e4m3fn)
        xs = torch.empty(1, dtype=torch.float32, device=device)
        if is_static:
            xs.copy_(scale)
        else:
            xs.zero_()
        if use_aot:
            torch.ops.sgl_kernel.sgl_per_tensor_quant_fp8.default(x, xq, xs, is_static)
        else:
            jit_per_tensor_quant_fp8(x, xq, xs, is_static)
        return xq, xs

    if is_static:
        # Precompute a scale with the AOT dynamic path, then feed it to both.
        scale = torch.zeros(1, dtype=torch.float32, device=device)
        tmp_q = torch.empty_like(x, dtype=torch.float8_e4m3fn)
        torch.ops.sgl_kernel.sgl_per_tensor_quant_fp8.default(x, tmp_q, scale, False)
        q_aot, _ = _run(True, scale)
        q_jit, _ = _run(False, scale)
    else:
        q_aot, s_aot = _run(True)
        q_jit, s_jit = _run(False)
        torch.testing.assert_close(s_jit, s_aot, rtol=1e-4, atol=1e-6)

    # fp8 quant codes must be byte-identical.
    assert torch.equal(
        q_jit.view(torch.uint8), q_aot.view(torch.uint8)
    ), "JIT and AOT produced different fp8 codes"


def _run_moe_align(use_aot, topk_ids, num_experts, block_size, pad):
    """Allocate outputs and run the AOT or JIT moe_align_block_size op.

    num_experts here is the real expert count; callers pass num_experts + 1 to
    the op (the +1 offset bucket convention).
    """
    ne1 = num_experts + 1
    numel = topk_ids.numel()
    max_pad = numel + ne1 * (block_size - 1)
    sorted_ids = torch.empty(max_pad, dtype=torch.int32, device=topk_ids.device)
    if not pad:
        sorted_ids.fill_(numel)
    expert_ids = torch.zeros(
        max_pad // block_size, dtype=torch.int32, device=topk_ids.device
    )
    num_tokens_post_pad = torch.empty(1, dtype=torch.int32, device=topk_ids.device)
    cumsum = torch.zeros(ne1 + 1, dtype=torch.int32, device=topk_ids.device)

    if use_aot:
        sgl_kernel.moe_align_block_size(
            topk_ids,
            ne1,
            block_size,
            sorted_ids,
            expert_ids,
            num_tokens_post_pad,
            cumsum,
            pad,
        )
    else:
        jit_moe_align_block_size(
            topk_ids,
            ne1,
            block_size,
            sorted_ids,
            expert_ids,
            num_tokens_post_pad,
            cumsum,
            pad,
        )
    return sorted_ids, expert_ids, num_tokens_post_pad, cumsum


@pytest.mark.parametrize("block_size", [32, 128])
@pytest.mark.parametrize(
    "num_tokens,num_experts",
    [
        (8, 64),  # small-batch path (numel < 1024, experts <= 64)
        (64, 64),  # small-batch path
        (512, 160),  # general Blelloch-scan path
        (2048, 256),  # general path, larger
    ],
)
@pytest.mark.parametrize("topk", [2, 8])
@pytest.mark.parametrize("pad_sorted_token_ids", [False, True])
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.skipif(not HAS_SGL_KERNEL, reason="Requires AOT sgl_kernel")
@pytest.mark.skipif(not HAS_SGLANG_JIT, reason="Requires SGLang for JIT compilation")
@pytest.mark.skipif(not HAS_XPU, reason="Requires XPU device")
def test_moe_align_block_size_jit_vs_aot(
    block_size, num_tokens, num_experts, topk, pad_sorted_token_ids, dtype
):
    """Test JIT moe_align_block_size vs the AOT op across both code paths.

    expert_ids / num_tokens_post_pad / cumsum must match bit-exactly; the
    sorted_token_ids order within an expert bucket is nondeterministic (atomic
    scatter), so it is compared as the set of placed token ids.
    """
    device = "xpu"
    torch.manual_seed(num_tokens + num_experts + topk)
    topk_ids = (
        torch.argsort(torch.rand(num_tokens, num_experts, device=device), dim=1)[
            :, :topk
        ]
        .to(dtype)
        .contiguous()
    )
    numel = topk_ids.numel()

    s_aot, e_aot, n_aot, c_aot = _run_moe_align(
        True, topk_ids, num_experts, block_size, pad_sorted_token_ids
    )
    s_jit, e_jit, n_jit, c_jit = _run_moe_align(
        False, topk_ids, num_experts, block_size, pad_sorted_token_ids
    )

    assert torch.equal(e_jit, e_aot), "expert_ids mismatch"
    assert torch.equal(n_jit, n_aot), "num_tokens_post_pad mismatch"
    assert torch.equal(c_jit, c_aot), "cumsum mismatch"

    # Compare placed token ids as a set (order within a bucket is racy).
    def _placed(sorted_ids, ntpp):
        v = sorted_ids[: int(ntpp.item())]
        return torch.sort(v[v != numel]).values

    assert torch.equal(
        _placed(s_jit, n_jit), _placed(s_aot, n_aot)
    ), "sorted_token_ids placed-set mismatch"


def _make_ptgq_v2_scale(out_shape, group_size, column_major, device):
    ng = out_shape[-1] // group_size
    if column_major:
        return torch.empty(
            (ng,) + out_shape[:-1], device=device, dtype=torch.float32
        ).permute(-1, -2)
    return torch.empty(out_shape[:-1] + (ng,), device=device, dtype=torch.float32)


@pytest.mark.parametrize("group_size", [64, 128])
@pytest.mark.parametrize("column_major", [False, True])
@pytest.mark.parametrize("fuse_silu_and_mul", [False, True])
@pytest.mark.parametrize("out_dtype", [torch.float8_e4m3fn, torch.int8])
@pytest.mark.parametrize("in_dtype", [torch.bfloat16, torch.float16])
@pytest.mark.skipif(not HAS_SGL_KERNEL, reason="Requires AOT sgl_kernel")
@pytest.mark.skipif(not HAS_SGLANG_JIT, reason="Requires SGLang for JIT compilation")
@pytest.mark.skipif(not HAS_XPU, reason="Requires XPU device")
def test_per_token_group_quant_8bit_v2_jit_vs_aot(
    group_size, column_major, fuse_silu_and_mul, out_dtype, in_dtype
):
    """JIT vs AOT per-token-group 8-bit v2 (vanilla / column-major / fused silu).

    Scales match closely; quant codes agree with AOT to within one ULP (int8) or
    one e4m3 step (fp8) -- both do the same reciprocal-multiply-then-clamp, so
    they differ only at quantization boundaries, as the AOT kernel differs from
    a pure-division reference.
    """
    # int8 output uses a row-major scale layout in this op.
    if column_major and out_dtype == torch.int8:
        pytest.skip("int8 path uses row-major scales")

    device = "xpu"
    hidden = 512
    num_tokens = 128
    eps = 1e-10
    min_8bit, max_8bit = (-128.0, 127.0) if out_dtype == torch.int8 else (-448.0, 448.0)

    torch.manual_seed(0)
    x = torch.randn(
        num_tokens,
        hidden * (2 if fuse_silu_and_mul else 1),
        dtype=in_dtype,
        device=device,
    )
    out_shape = (num_tokens, hidden)

    def _run(use_aot):
        q = torch.empty(out_shape, device=device, dtype=out_dtype)
        s = _make_ptgq_v2_scale(out_shape, group_size, column_major, device)
        if use_aot:
            torch.ops.sgl_kernel.sgl_per_token_group_quant_8bit_v2.default(
                x,
                q,
                s,
                group_size,
                eps,
                min_8bit,
                max_8bit,
                False,
                fuse_silu_and_mul,
                None,
            )
        else:
            jit_per_token_group_quant_8bit_v2(
                x,
                q,
                s,
                group_size,
                eps,
                min_8bit,
                max_8bit,
                scale_ue8m0=False,
                fuse_silu_and_mul=fuse_silu_and_mul,
                masked_m=None,
            )
        return q, s

    q_aot, s_aot = _run(True)
    q_jit, s_jit = _run(False)

    # Scales match tightly.
    torch.testing.assert_close(
        s_jit.float().cpu(), s_aot.float().cpu(), rtol=1e-3, atol=1e-5
    )

    # Quant codes: bounded by one ULP (int8) / one e4m3 step (fp8).
    if out_dtype == torch.int8:
        max_ulp = (q_jit.to(torch.int32) - q_aot.to(torch.int32)).abs().max().item()
        assert max_ulp <= 1, f"int8 quant differs from AOT by {max_ulp} > 1 ULP"
    else:
        ng = hidden // group_size
        dq = lambda q, s: (
            q.cpu().view(num_tokens, ng, group_size).to(torch.float32)
            * s.float().cpu().reshape(num_tokens, ng, 1)
        )
        torch.testing.assert_close(
            dq(q_jit, s_jit), dq(q_aot, s_aot), rtol=1e-1, atol=1e-1
        )


@pytest.mark.skipif(not HAS_SGL_KERNEL, reason="Requires AOT sgl_kernel")
@pytest.mark.skipif(not HAS_SGLANG_JIT, reason="Requires SGLang for JIT compilation")
@pytest.mark.skipif(not HAS_XPU, reason="Requires XPU device")
def test_per_token_group_quant_8bit_v2_jit_vs_aot_negative_gate():
    """Fused SiLU JIT helper must avoid tanh cancellation on large negative gates."""
    device = "xpu"
    group_size = 128
    gate = torch.full((1, group_size), -20.0, dtype=torch.bfloat16, device=device)
    up = torch.full((1, group_size), float(2**24), dtype=torch.bfloat16, device=device)
    x = torch.cat([gate, up], dim=-1)

    q_aot = torch.empty((1, group_size), dtype=torch.float8_e4m3fn, device=device)
    s_aot = torch.empty((1, 1), dtype=torch.float32, device=device)
    torch.ops.sgl_kernel.sgl_per_token_group_quant_8bit_v2.default(
        x, q_aot, s_aot, group_size, 1e-10, -448.0, 448.0, False, True, None
    )

    q_jit = torch.empty((1, group_size), dtype=torch.float8_e4m3fn, device=device)
    s_jit = torch.empty((1, 1), dtype=torch.float32, device=device)
    jit_per_token_group_quant_8bit_v2(
        x,
        q_jit,
        s_jit,
        group_size,
        1e-10,
        -448.0,
        448.0,
        scale_ue8m0=False,
        fuse_silu_and_mul=True,
        masked_m=None,
    )

    torch.testing.assert_close(s_jit.cpu(), s_aot.cpu(), rtol=1e-4, atol=1e-6)
    torch.testing.assert_close(
        q_jit.view(torch.uint8).cpu(), q_aot.view(torch.uint8).cpu(), rtol=0, atol=0
    )


def _reference_act_and_mul(op_name: str, x: torch.Tensor) -> torch.Tensor:
    """PyTorch reference for the fused gated activations (fp32 compute)."""
    import torch.nn.functional as F

    d = x.shape[-1] // 2
    gate, up = x[..., :d].float(), x[..., d:].float()
    if op_name == "silu":
        act = F.silu(gate)
    elif op_name == "gelu":
        act = F.gelu(gate)  # erf / exact
    elif op_name == "gelu_tanh":
        act = F.gelu(gate, approximate="tanh")
    else:
        raise ValueError(op_name)
    return (act * up).to(x.dtype)


@pytest.mark.parametrize(
    "op_name",
    ["silu", "gelu", "gelu_tanh"],
)
@pytest.mark.parametrize(
    "num_tokens,dim",
    [(128, 1024), (37, 512), (256, 4096), (5, 14336)],
)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.skipif(not HAS_SGLANG_JIT, reason="Requires SGLang for JIT compilation")
@pytest.mark.skipif(not HAS_XPU, reason="Requires XPU device")
def test_activation_and_mul_jit_vs_reference(op_name, num_tokens, dim, dtype):
    """Test JIT silu/gelu/gelu_tanh + mul against the PyTorch reference.

    Input is [num_tokens, 2*dim] (gate|up split); output is [num_tokens, dim].
    """
    device = "xpu"
    jit_fn = {
        "silu": jit_silu_and_mul,
        "gelu": jit_gelu_and_mul,
        "gelu_tanh": jit_gelu_tanh_and_mul,
    }[op_name]

    torch.manual_seed(0)
    x = torch.randn(num_tokens, 2 * dim, dtype=dtype, device=device)

    y_ref = _reference_act_and_mul(op_name, x)
    y_jit = jit_fn(x.clone())

    assert y_jit.shape == (num_tokens, dim)
    torch.testing.assert_close(y_jit, y_ref, rtol=1e-2, atol=1e-2)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
