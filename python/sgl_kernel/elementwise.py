from typing import List, Optional, Tuple

import torch
from sgl_kernel.utils import get_xpu_stream


def rmsnorm(
    input: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    out: Optional[torch.Tensor] = None,
    enable_pdl: Optional[bool] = None,
) -> torch.Tensor:
    r"""Root mean square normalization.

    ``out[i] = (input[i] / RMS(input)) * weight[i]``

    Parameters
    ----------
    input: torch.Tensor
        Input tensor, shape ``(batch_size, hidden_size)`` or
        ``(batch_size, seq_len, hidden_size)``.
    weight: torch.Tensor
        Weight tensor, shape (hidden_size,).
    eps: float
        Epsilon for numerical stability.
    out: Optional[torch.Tensor]
        The output tensor, if specified, the kernel will update this tensor inplace.
    enable_pdl: Optional[bool]
        Not Used on XPU.

    Returns
    -------
    output: torch.Tensor
        Normalized tensor, same shape as input.
    """
    if out is None:
        out = torch.empty_like(input)
    torch.ops.sgl_kernel.rmsnorm(out, input, weight, eps)
    return out


def rmsnorm_indexed_scale_shift(
    x: torch.Tensor,
    weight: torch.Tensor,
    shift: torch.Tensor,
    scale: torch.Tensor,
    indices: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    r"""RMSNorm followed by indexed BF16 scale/shift, returning a new tensor.

    Computes ``rms_norm(x, weight, eps) * (1 + scale[indices]) +
    shift[indices]`` with the BF16 rounding of the eager XPU operations.
    Inputs are two-dimensional BF16 XPU tensors with a positive hidden size;
    ``x`` and ``weight`` must be contiguous, and the tables must have contiguous
    last dimensions. ``indices`` must be int32/int64 with stride one, have one
    entry per row, and contain values in ``[0, shift.shape[0])`` when rows exist.
    Empty batches return a new empty tensor. This function never modifies ``x``.
    """
    return torch.ops.sgl_kernel.rmsnorm_indexed_scale_shift(
        x, weight, shift, scale, indices, eps
    )


def rmsnorm_scale(
    x: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor,
    eps: float = 1e-5,
    fp32_norm: bool = False,
) -> torch.Tensor:
    r"""BF16-native RMSNorm times ``scale``, returning a new tensor.

    Computes ``rms_norm(x) * scale`` with ``rms_norm(x) = x * rsqrt(mean(x^2) + eps) * weight``,
    rounding to BF16 after every step like the eager BF16 chain (no FP32 upcast of ``x``). With
    ``fp32_norm=True`` the norm instead runs in FP32 and rounds once to BF16, which is what the same
    eager chain does under ``torch.autocast`` (``pow`` and ``rsqrt`` upcast, the rest promotes); the
    ``* scale`` stays a BF16 product.

    The sum of squares follows torch-xpu's reduction order, so the result equals the eager chain
    element for element when ``hidden`` is a multiple of 256 (BF16 chain) or 128 (``fp32_norm``)
    and there are at least 32 rows. Other shapes use the same arithmetic in their own sum order.

    ``x`` is a contiguous BF16 XPU tensor ``[..., hidden]`` (``hidden <= 8192``, at most 2**31 - 1
    rows), ``weight`` is ``[hidden]`` and ``scale`` is a contiguous BF16 tensor that broadcasts
    against ``x`` as in PyTorch, restricted to ``[batch, 1, hidden]`` style layouts: its leading dims
    equal ``x``'s and then are 1 (``[batch, 1, hidden]``, ``[1, 1, hidden]``, ``[hidden]`` for ``x`` of
    ``[batch, seq_len, hidden]``). Others, e.g. ``[1, seq_len, hidden]``, raise.
    """
    return torch.ops.sgl_kernel.rmsnorm_scale(x, weight, scale, eps, fp32_norm)


def rmsnorm_tanh_gate_residual(
    x: torch.Tensor,
    gate: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-5,
    fp32_norm: bool = False,
) -> torch.Tensor:
    r"""BF16-native ``residual + tanh(gate) * rms_norm(x)``, returning a new tensor.

    ``rms_norm`` and the operand layouts are those of :func:`rmsnorm_scale`; ``gate`` is laid out
    like ``scale`` there and ``residual`` has the shape of ``x``. Every step rounds to BF16 (``fp32_norm``: see
    :func:`rmsnorm_scale`).
    """
    return torch.ops.sgl_kernel.rmsnorm_tanh_gate_residual(
        x, gate, residual, weight, eps, fp32_norm
    )


def rmsnorm_tanh_gate_residual_rmsnorm_scale(
    x: torch.Tensor,
    gate: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    next_weight: torch.Tensor,
    next_scale: torch.Tensor,
    eps: float = 1e-5,
    fp32_norm: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    r"""``y = rmsnorm_tanh_gate_residual(...)`` followed by ``z = rmsnorm_scale(y, next_weight, next_scale)``.

    Returns ``(y, z)`` from one launch; the layouts are those of the two ops above.
    """
    return torch.ops.sgl_kernel.rmsnorm_tanh_gate_residual_rmsnorm_scale(
        x, gate, residual, weight, next_weight, next_scale, eps, fp32_norm
    )


def fused_add_rmsnorm(
    input: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    enable_pdl: Optional[bool] = None,
) -> None:
    r"""Fused add root mean square normalization.

    Step 1:
    ``residual[i] += input[i]``

    Step 2:
    ``input[i] = (residual[i] / RMS(residual)) * weight[i]``

    Parameters
    ----------
    input: torch.Tensor
        Input tensor, shape ``(batch_size, hidden_size)`` or
        ``(batch_size, seq_len, hidden_size)``.
    residual: torch.Tensor
        Residual tensor, same shape as input.
    weight: torch.Tensor
        Weight tensor, shape (hidden_size,).
    eps: float
        Epsilon for numerical stability.
    enable_pdl: Optional[bool]
        Not Used on XPU.
    """
    torch.ops.sgl_kernel.fused_add_rmsnorm(input, residual, weight, eps)


def gemma_rmsnorm(
    input: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    out: Optional[torch.Tensor] = None,
    enable_pdl: Optional[bool] = None,
) -> torch.Tensor:
    r"""Gemma-style root mean square normalization.

    ``out[i] = (input[i] / RMS(input)) * (weight[i] + 1)``

    Parameters
    ----------
    input: torch.Tensor
        Input tensor, shape ``(batch_size, hidden_size)`` or
        ``(batch_size, seq_len, hidden_size)``.
    weight: torch.Tensor
        Weight tensor, shape (hidden_size,).
    eps: float
        Epsilon for numerical stability.
    out: Optional[torch.Tensor]
        The output tensor, if specified, the kernel will update this tensor inplace.
    enable_pdl: Optional[bool]
        Not Used on XPU.

    Returns
    -------
    output: torch.Tensor
        Gemma Normalized tensor, same shape as input.
    """
    if out is None:
        out = torch.empty_like(input)
    torch.ops.sgl_kernel.gemma_rmsnorm(out, input, weight, eps)
    return out


def grouped_gemma_rmsnorm(
    input: torch.Tensor,
    weight: torch.Tensor,
    group_size: int,
    eps: float = 1e-6,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    r"""Grouped Gemma-style RMSNorm.

    The last dim is split into slices of ``group_size`` elements; each slice is
    normalized independently: ``out = x * rsqrt(mean(x^2) + eps) * (1 + weight)``,
    with ``weight`` indexed over the full hidden size.

    Parameters
    ----------
    input: torch.Tensor
        BF16/FP16 contiguous tensor, shape ``(..., hidden_size)``. Unlike the
        SGLang CUDA wrapper, non-contiguous inputs are rejected; callers must
        call ``.contiguous()`` first.
    weight: torch.Tensor
        Same dtype as ``input``, shape ``(hidden_size,)``.
    group_size: int
        Elements per group. Must divide ``hidden_size`` and be a multiple of 8.
    eps: float
        Epsilon for numerical stability.
    out: Optional[torch.Tensor]
        Pre-allocated contiguous output, same shape and dtype as ``input``.
        May alias ``input`` exactly (same data pointer) for an in-place update;
        partial overlap with ``input`` or any overlap with ``weight`` is rejected.
    """
    if out is None:
        out = torch.empty_like(input)
    torch.ops.sgl_kernel.grouped_gemma_rmsnorm(out, input, weight, eps, group_size)
    return out


def gemma_fused_add_rmsnorm(
    input: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    enable_pdl: Optional[bool] = None,
) -> None:
    r"""Gemma-style fused add root mean square normalization.

    Step 1:
    ``residual[i] += input[i]``

    Step 2:
    ``input[i] = (residual[i] / RMS(residual)) * (weight + 1)``

    Parameters
    ----------
    input: torch.Tensor
        Input tensor, shape ``(batch_size, hidden_size)`` or
        ``(batch_size, seq_len, hidden_size)``.
    residual: torch.Tensor
        Residual tensor, same shape as input.
    weight: torch.Tensor
        Weight tensor, shape (hidden_size,).
    eps: float
        Epsilon for numerical stability.
    enable_pdl: Optional[bool]
        Not Used on XPU.
    """
    torch.ops.sgl_kernel.gemma_fused_add_rmsnorm(input, residual, weight, eps)


def qwen4_gate_value(
    gate: torch.Tensor,
    value: torch.Tensor,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    r"""Qwen3.8 PLE gate activation followed by the value broadcast.

    ``out[t, s, :] = sigmoid(sign(g) * sqrt(max(|g|, 1e-6))) * value[t, :]`` with
    ``g = gate[t, s, 0]``, rounding to bf16 after each step like the eager ops.

    Parameters
    ----------
    gate: torch.Tensor
        BF16 contiguous, shape ``(N, HC, 1)``.
    value: torch.Tensor
        BF16 contiguous, shape ``(N, H)``; ``H`` must be a multiple of 8.
    out: Optional[torch.Tensor]
        Pre-allocated BF16 contiguous output of shape ``(N, HC, H)``; must not
        overlap ``gate`` or ``value``.
    """
    if out is None:
        out = torch.empty(
            (gate.shape[0], gate.shape[1], value.shape[-1]),
            dtype=value.dtype,
            device=value.device,
        )
    torch.ops.sgl_kernel.qwen4_gate_value(out, gate, value)
    return out


def qwen4_gate_reduce(
    key: torch.Tensor,
    query: torch.Tensor,
    value: torch.Tensor,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    r"""Qwen3.8 PLE key/query dot-product gate followed by the value broadcast.

    ``g = bf16(sum_h bf16(key[t, s, h] * query[t, s, h]))``, then
    ``out[t, s, :] = gate_activation(g / sqrt(H)) * value[t, :]`` where
    ``gate_activation`` is the one used by :func:`qwen4_gate_value`.

    Parameters
    ----------
    key, query: torch.Tensor
        BF16 contiguous, shape ``(N, HC, H)``; ``H`` must be a multiple of 8.
    value: torch.Tensor
        BF16 contiguous, shape ``(N, H)``.
    out: Optional[torch.Tensor]
        Pre-allocated BF16 contiguous output with the shape of ``key``; must
        not overlap ``value``. It may be the exact same tensor region as
        ``key`` or ``query`` (in-place), but partial overlap with either is
        rejected.
    """
    if out is None:
        out = torch.empty_like(key)
    torch.ops.sgl_kernel.qwen4_gate_reduce(out, key, query, value)
    return out


def qwen4_ngram_hash(
    contexts: torch.Tensor,
    multipliers: torch.Tensor,
    vocab_sizes: torch.Tensor,
    offsets: torch.Tensor,
    eos_token_id: int,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    r"""Qwen3.8 PLE n-gram ids for the last position of each 3-token context window.

    With ``t0, t1, t2 = contexts[n]`` (``t2`` is the current token), the previous
    tokens are masked by EOS so that n-grams never cross a sequence boundary:
    ``p1 = t1`` and ``p2 = eos`` if ``t0`` or ``t1`` is EOS, else ``t0``.
    Heads 0-7 use ``(t2 * m0) ^ (p1 * m1)`` and heads 8-15 additionally xor
    ``p2 * m2``. The id of head ``h`` is ``floor_mod(mix, vocab_sizes[h]) + offsets[h]``.
    Multiplication wraps modulo 2**64 like torch int64.

    Parameters
    ----------
    contexts: torch.Tensor
        int64 contiguous, shape ``(N, 3)``.
    multipliers: torch.Tensor
        int64 contiguous, 3 elements.
    vocab_sizes, offsets: torch.Tensor
        int64 contiguous, 16 elements each; ``vocab_sizes`` must be positive.
    eos_token_id: int
        EOS token id.
    out: Optional[torch.Tensor]
        Pre-allocated int64 contiguous output of shape ``(N, 16)``.
    """
    if out is None:
        out = torch.empty(
            (contexts.shape[0], 16), dtype=torch.int64, device=contexts.device
        )
    torch.ops.sgl_kernel.qwen4_ngram_hash(
        out, contexts, multipliers, vocab_sizes, offsets, eos_token_id
    )
    return out


def fused_sigmoid_mul(
    input: torch.Tensor,
    gate: torch.Tensor,
    inplace: bool = False,
) -> torch.Tensor:
    r"""Attention output gating: ``input * sigmoid(gate)``.

    The sigmoid is rounded to the input dtype before the multiply, matching the
    eager ``input * torch.sigmoid(gate)``.

    Parameters
    ----------
    input: torch.Tensor
        BF16/FP16 contiguous, shape ``(N, H)``.
    gate: torch.Tensor
        Same dtype, shape ``(N, H)`` or ``(N, heads, head_dim)`` with
        ``heads * head_dim == H``. May be strided (e.g. a chunk of the q/gate
        projection) but must be contiguous in the last dim.
    inplace: bool
        Write the result into ``input`` and return it.
    """
    out = input if inplace else torch.empty_like(input)
    torch.ops.sgl_kernel.fused_sigmoid_mul(out, input, gate)
    return out


_QKNORM_ROPE_HEAD_DIMS = (64, 96, 128, 256)
_QKNORM_ROPE_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
_QKNORM_ROPE_CACHE_DTYPES = (torch.float32, torch.bfloat16)


def can_use_fused_inplace_qknorm_rope(
    head_dim: int,
    rope_dim: int,
    is_neox: bool,
    dtype: torch.dtype,
    cache_dtype: torch.dtype = torch.float32,
    round_norm_before_rope: bool = False,
) -> bool:
    r"""Whether :func:`fused_inplace_qknorm_rope` accepts this configuration.

    Mirrors the op's shape and dtype checks without launching it, so callers can choose
    the fused path up front (as sglang's CUDA ``can_use_fused_inplace_qknorm_rope``).
    """
    if (
        head_dim not in _QKNORM_ROPE_HEAD_DIMS
        or cache_dtype not in _QKNORM_ROPE_CACHE_DTYPES
    ):
        return False
    if not 0 < rope_dim <= head_dim or rope_dim % 2:
        return False
    if not round_norm_before_rope:
        return dtype in _QKNORM_ROPE_DTYPES
    if dtype != torch.bfloat16 or head_dim not in (64, 128):
        return False
    # NeoX: each rotary half must cover whole lanes of head_dim // 16 elements
    return not is_neox or rope_dim % (head_dim // 8) == 0


def fused_inplace_qknorm_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    is_neox: bool,
    eps: float = 1e-6,
    head_dim: int = 0,
    rope_dim: int = 0,
    round_norm_before_rope: bool = False,
) -> None:
    r"""Apply fused RMSNorm + RoPE to Q/K using a precomputed cos/sin cache.

    Step 1:
    ``q = RMSNorm(q, q_weight)`` and ``k = RMSNorm(k, k_weight)``

    Step 2:
    ``q`` and ``k`` are rotated in-place using the cached cosine/sine values
    indexed by ``positions``.

    Parameters
    ----------
    q: torch.Tensor
        Query tensor updated in-place.
    k: torch.Tensor
        Key tensor updated in-place.
    q_weight: torch.Tensor
        RMSNorm weights for query, shape ``(head_dim,)``.
    k_weight: torch.Tensor
        RMSNorm weights for key, shape ``(head_dim,)``.
    cos_sin_cache: torch.Tensor
        Precomputed RoPE cosine/sine cache, shape ``(max_pos, rope_dim)``.
    positions: torch.Tensor
        Position indices used to select rows from ``cos_sin_cache``.
    is_neox: bool
        Whether to apply NeoX-style rotary layout.
    eps: float
        Epsilon for RMS normalization.
    head_dim: int
        Optional explicit head dimension. Defaults to ``q.size(-1)`` when set to 0.
    rope_dim: int
        Optional explicit rotary dimension. Defaults to ``cos_sin_cache.size(-1)`` when set to 0.
    round_norm_before_rope: bool
        Match PyTorch eager ``nn.RMSNorm`` followed by RoPE bit for bit: round the norm output
        to the activation dtype before RoPE, then apply RoPE with eager's type promotion. A
        cache in the activation dtype rounds each RoPE product and sum; a float32 cache keeps
        the products and sum in float32 and rounds once, as ``x * cos_fp32`` does in eager.
        Supported for ``head_dim`` 64 and 128 in bfloat16. With ``is_neox``, ``rope_dim // 2``
        must be a multiple of ``head_dim // 16`` (e.g. 96 of 128, or 32 of 64).

    Note
    ----
    This is an in-place operation that modifies ``q`` and ``k`` directly.
    """
    torch.ops.sgl_kernel.fused_inplace_qknorm_rope(
        q,
        k,
        q_weight,
        k_weight,
        cos_sin_cache,
        positions,
        is_neox,
        eps,
        head_dim,
        rope_dim,
        round_norm_before_rope,
    )


def _check_shape(input: torch.Tensor, output: torch.Tensor) -> None:
    assert input.ndim == output.ndim, f"{input.ndim} != {output.ndim}"
    assert (
        input.shape[:-1] == output.shape[:-1]
    ), f"{input.shape[:-1]} != {output.shape[:-1]}"
    assert (
        input.shape[-1] == 2 * output.shape[-1]
    ), f"{input.shape[-1]} != {2 * output.shape[-1]}"


def silu_and_mul(input: torch.Tensor, out: torch.Tensor = None) -> torch.Tensor:
    if input.shape[-1] * input.dtype.itemsize % 16 != 0:
        raise ValueError("The pointers must be multiple of 16 bytes.")
    if out is not None:
        _check_shape(input, out)
    else:
        out = torch.empty(
            input.shape[:-1] + (input.shape[-1] // 2,),
            device=input.device,
            dtype=input.dtype,
        )
    torch.ops.sgl_kernel.silu_and_mul(out, input)
    return out


def silu_and_mul_clamp(
    input: torch.Tensor,
    out: torch.Tensor,
    swiglu_limit: float,
) -> None:
    """Fused SiLU-and-Mul with BF16 clamping (DeepSeek-V4 / DeepGEMM style).

    Writes result into *output* in-place; returns nothing.

    Parameters
    ----------
    input : torch.Tensor
        Shape ``(M, 2*H)``, dtype bf16 or fp16.  Gate and up halves are
        concatenated on the last dimension (split layout, not interleaved).
    output : torch.Tensor
        Shape ``(M, H)``, same dtype as *input*, pre-allocated output buffer.
    swiglu_limit : float
        Positive clamping bound.  Applied in BF16 precision to match the
        DeepGEMM ``__hmin2`` / ``__hmax2`` semantics:
          - gate is upper-clamped:  gate  = min(gate, limit)
          - up is two-sided-clamped: up   = clamp(up, -limit, limit)
    """
    if input.shape[-1] * input.dtype.itemsize % 16 != 0:
        raise ValueError("The pointers must be multiple of 16 bytes.")
    _check_shape(input, out)
    torch.ops.sgl_kernel.silu_and_mul_clamp(out, input, swiglu_limit)


def gelu_tanh_and_mul(input: torch.Tensor, out: torch.Tensor = None) -> torch.Tensor:
    if input.shape[-1] * input.dtype.itemsize % 16 != 0:
        raise ValueError("The pointers must be multiple of 16 bytes.")
    if out is not None:
        _check_shape(input, out)
    else:
        out = torch.empty(
            input.shape[:-1] + (input.shape[-1] // 2,),
            device=input.device,
            dtype=input.dtype,
        )
    torch.ops.sgl_kernel.gelu_tanh_and_mul(out, input)
    return out


def gelu_and_mul(input: torch.Tensor, out: torch.Tensor = None) -> torch.Tensor:
    if input.shape[-1] * input.dtype.itemsize % 16 != 0:
        raise ValueError("The pointers must be multiple of 16 bytes.")
    if out is not None:
        _check_shape(input, out)
    else:
        out = torch.empty(
            input.shape[:-1] + (input.shape[-1] // 2,),
            device=input.device,
            dtype=input.dtype,
        )
    torch.ops.sgl_kernel.gelu_and_mul(out, input)
    return out


def store_cache_xpu(
    k: torch.Tensor,
    v: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    indices: torch.Tensor,
) -> None:
    r"""Fused KV-cache store for XPU.

    Writes K and V into the flat KV-cache at the given slot indices in a
    single SYCL kernel launch (replacing 2x aten::_index_put_impl_).

    Parameters
    ----------
    k : torch.Tensor
        Key tensor, shape: ``(num_tokens, row_dim)``. Rows may be strided
        (e.g. a per-head slice of a wider tensor); only the inner row must be
        contiguous (``k.stride(1) == 1``). Supported dtypes: fp16, bf16,
        uint8.
    v : torch.Tensor
        Value tensor, shape: ``(num_tokens, row_dim)``. Same row-contiguity
        rule as ``k``.
    k_cache : torch.Tensor
        Key cache buffer, shape: ``(cache_size, row_dim)``.
    v_cache : torch.Tensor
        Value cache buffer, shape: ``(cache_size, row_dim)``.
    indices : torch.Tensor
        Flat cache slot indices, shape: ``(num_tokens,)``, dtype int64.
        Use -1 to skip a token.
    """
    torch.ops.sgl_kernel.store_cache(k, v, k_cache, v_cache, indices.long())


def apply_rope_with_cos_sin_cache_inplace(
    positions: torch.Tensor,
    query: torch.Tensor,
    key: torch.Tensor,
    head_size: int,
    cos_sin_cache: torch.Tensor,
    is_neox: bool = True,
) -> None:
    r"""
    Apply rotary embedding to keys and queries with precomputed cos/sin values.
    This is designed to be compatible with the SGL/vLLM implementation.
    The result is inplace applied to the input tensors.

    Parameters
    ----------
    positions : torch.Tensor
        Position indices, shape: ``(nnz)``.
    query : torch.Tensor
        Query tensor, shape: ``(nnz, num_q_heads * head_size)``.
    key : torch.Tensor
        Key tensor, shape: ``(nnz, num_k_heads * head_size)``.
    cos_sin_cache : torch.Tensor
        Cosine and Sine cache tensor, shape: ``(max_seq_len, rotary_dim)``.
        Cosine is the first half and Sine is the second half on rotary_dim.
    is_neox : bool
        Whether to use Neox style RoPE, default: ``True``.

        * If ``True``, the last dimension of the query/key tensor is not interleaved, i.e.,
          we rotate the first half dimensions ``([..., :head_dim//2])`` and the second half
          dimensions ``([..., head_dim//2:])``.

        * If ``False``, the last dimension of the query/key tensor is interleaved, i.e.,
          we rotate the even dimensions ``([..., ::2])`` and odd dimensions ``([..., 1::2])``.
    Note
    ----
    The rotary dimension is determined by the cosine cache and sine cache.
    """
    if cos_sin_cache.dtype != torch.float32:
        raise ValueError("cos_sin_cache should be float32")

    torch.ops.sgl_kernel.apply_rope_pos_ids_cos_sin_cache.default(
        query.view(query.shape[0], -1, head_size),
        key.view(key.shape[0], -1, head_size),
        query.view(query.shape[0], -1, head_size),
        key.view(key.shape[0], -1, head_size),
        cos_sin_cache,
        positions.long(),
        (not is_neox),
        get_xpu_stream(),
    )


def fused_qk_norm_rope(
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
) -> None:
    r"""Fused QK RMS normalization and RoPE application.

    This operator applies RMS normalization and RoPE (Rotary Position Embedding)
    to Q and K tensors in a single CUDA/SYCL kernel. The operation is performed
    in-place on the input qkv tensor.

    Parameters
    ----------
    qkv : torch.Tensor
        Combined QKV tensor, shape: ``(num_tokens, (num_heads_q + num_heads_k + num_heads_v) * head_dim)``.
        The tensor is modified in-place.
    num_heads_q : int
        Number of query heads.
    num_heads_k : int
        Number of key heads.
    num_heads_v : int
        Number of value heads.
    head_dim : int
        Dimension per head.
    eps : float
        Epsilon for RMS normalization.
    q_weight : torch.Tensor
        RMSNorm weights for query, shape: ``(head_dim,)``.
    k_weight : torch.Tensor
        RMSNorm weights for key, shape: ``(head_dim,)``.
    base : float
        Base for RoPE computation.
    is_neox : bool
        Whether RoPE is applied in Neox style.

        * If ``True``, the last dimension of the query/key tensor is not interleaved.
        * If ``False``, the last dimension of the query/key tensor is interleaved.
    position_ids : torch.Tensor
        Position IDs for RoPE, shape: ``(num_tokens,)``.
    factor : float, optional
        Scaling factor for YARN (YaRN: Yet another RoPE extensioN method).
        When it is not 1.0, the model is using YARN. Default: 1.0.
    low : float, optional
        YARN low frequency threshold. Default: 1.0.
    high : float, optional
        YARN high frequency threshold. Default: 1.0.
    attention_factor : float, optional
        Attention factor applied on cos and sin values. Default: 1.0.
    rotary_dim : int, optional
        Rotary dimension. If None, defaults to head_dim.

    Note
    ----
    This is an in-place operation that modifies the qkv tensor directly.
    Only the Q and K portions of the tensor are modified; V remains unchanged.
    """
    if rotary_dim is None:
        rotary_dim = head_dim

    torch.ops.sgl_kernel.fused_qk_norm_rope(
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


def fused_qk_rope(
    qkv: torch.Tensor,
    num_heads_q: int,
    num_heads_k: int,
    num_heads_v: int,
    head_dim: int,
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
) -> None:
    r"""Fused QK per-dimension weight scaling and RoPE application (no RMSNorm).

    Unlike :func:`fused_qk_norm_rope`, no RMS normalization is performed.
    The operator applies per-dimension weight scaling followed by RoPE
    (Rotary Position Embedding) to Q and K tensors in a single SYCL kernel.
    The operation is performed in-place on the input qkv tensor.

    Parameters
    ----------
    qkv : torch.Tensor
        Combined QKV tensor, shape: ``(num_tokens, (num_heads_q + num_heads_k + num_heads_v) * head_dim)``.
        The tensor is modified in-place.
    num_heads_q : int
        Number of query heads.
    num_heads_k : int
        Number of key heads.
    num_heads_v : int
        Number of value heads.
    head_dim : int
        Dimension per head.
    q_weight : torch.Tensor
        Per-dimension weights for query, shape: ``(head_dim,)``.
    k_weight : torch.Tensor
        Per-dimension weights for key, shape: ``(head_dim,)``.
    base : float
        Base for RoPE computation.
    is_neox : bool
        Whether RoPE is applied in Neox style.

        * If ``True``, the last dimension of the query/key tensor is not interleaved.
        * If ``False``, the last dimension of the query/key tensor is interleaved.
    position_ids : torch.Tensor
        Position IDs for RoPE, dtype: ``torch.int32`` (``torch.int``), shape: ``(num_tokens,)``.
    factor : float, optional
        Scaling factor for YARN. Default: 1.0.
    low : float, optional
        YARN low frequency threshold. Default: 1.0.
    high : float, optional
        YARN high frequency threshold. Default: 1.0.
    attention_factor : float, optional
        Attention factor applied on cos and sin values. Default: 1.0.
    rotary_dim : int, optional
        Rotary dimension. If None, defaults to head_dim.

    Note
    ----
    This is an in-place operation that modifies the qkv tensor directly.
    Only the Q and K portions of the tensor are modified; V remains unchanged.
    """
    if rotary_dim is None:
        rotary_dim = head_dim

    torch.ops.sgl_kernel.fused_qk_rope(
        qkv,
        num_heads_q,
        num_heads_k,
        num_heads_v,
        head_dim,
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


def fused_qk_rope_with_cos_sin_cache_inplace(
    q: torch.Tensor,
    k: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    rope_dim: int,
    is_neox: bool,
) -> None:
    r"""Apply RoPE to Q/K using precomputed cos/sin cache.

    Parameters
    ----------
    q: torch.Tensor
        Query tensor updated in-place.
    k: torch.Tensor
        Key tensor updated in-place.
    cos_sin_cache: torch.Tensor
        Precomputed RoPE cos/sin cache.
    positions: torch.Tensor
        Position indices used to index the cache.
    rope_dim: int
        Rotary/RoPE dimension represented by ``cos_sin_cache`` (that is,
        the size of the cached cos/sin concatenation), not the full attention
        head dimension.
    is_neox: bool
        Whether to apply NeoX-style rotary layout.
    """
    torch.ops.sgl_kernel.fused_qk_rope_with_cos_sin_cache_inplace(
        q,
        k,
        cos_sin_cache,
        positions,
        rope_dim,
        is_neox,
    )


def multimodal_rotary_embedding(
    query: torch.Tensor,
    key: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    mrope_section: List[int],
    head_size: int,
    rotary_dim: int,
    mrope_interleaved: bool,
    mrope_interleaved_glm: bool,
    is_neox: bool,
    axis_map: Optional[torch.Tensor],
) -> None:
    r"""Apply multimodal RoPE to Q/K using precomputed cos/sin cache.

    Parameters
    ----------
    query: torch.Tensor
        Query tensor updated in-place.
    key: torch.Tensor
        Key tensor updated in-place.
    cos_sin_cache: torch.Tensor
        Precomputed RoPE cos/sin cache, float32 or the query dtype.
    positions: torch.Tensor
        Position indices used to index the cache.
    mrope_section: List[int]
        Per-axis section sizes for multimodal RoPE.
    head_size: int
        Full attention head size for Q/K.
    rotary_dim: int
        Rotary/RoPE dimension represented by ``cos_sin_cache``.
    mrope_interleaved: bool
        Whether multimodal rotary dimensions are interleaved.
    mrope_interleaved_glm: bool
        Whether to use GLM-style interleaving behavior.
    is_neox: bool
        Whether to apply NeoX-style rotary layout.
    axis_map: Optional[torch.Tensor]
        Optional axis remapping tensor for multimodal position handling.
    """
    torch.ops.sgl_kernel.multimodal_rotary_embedding(
        query,
        key,
        cos_sin_cache,
        positions,
        mrope_section,
        head_size,
        rotary_dim,
        mrope_interleaved,
        mrope_interleaved_glm,
        is_neox,
        axis_map,
    )


def fused_q_norm_rope(
    q_input: torch.Tensor,  # (B, num_q_heads, head_dim)  any float dtype
    q_output: torch.Tensor,  # (B, num_q_heads, head_dim)  same dtype, pre-allocated
    freqs_cis: torch.Tensor,  # (max_pos, rope_dim) fp32, interleaved re/im
    positions: torch.Tensor,  # (B,) int32 or int64
    eps: float,
    apply_norm: bool = True,
) -> None:
    r"""Fused unweighted RMSNorm-self + RoPE for the DeepSeek-V4 Q path.

    Writes the result into ``q_output`` (same shape/dtype as ``q_input``).
    Dispatches to a sub-group ("warp") kernel for ``head_dim`` in
    ``{64, 128, 192, 256}`` when ``rope_dim`` aligns with a lane boundary
    (i.e. ``rope_dim % (head_dim // 16) == 0``), and to a work-group ("CTA")
    kernel otherwise (including all ``head_dim > 256``, e.g. DeepSeek-V4's ``512``).

    Algorithm (per token, per head):
      1. RMSNorm-self  -- normalize the full head_dim vector (no learned weight).
      2. NoPE region   -- first ``(head_dim - rope_dim)`` elements written as-is.
      3. RoPE region   -- last ``rope_dim`` elements rotated with ``freqs_cis``.

    Parameters
    ----------
    q_input: torch.Tensor
        Shape ``(B, num_q_heads, head_dim)``.
    q_output: torch.Tensor
        Pre-allocated output, same shape/dtype as ``q_input``.
    freqs_cis: torch.Tensor
        Shape ``(max_pos, rope_dim)`` fp32, interleaved
        ``[re0, im0, re1, im1, ...]`` (i.e.
        ``torch.view_as_real(freqs_cis_complex).flatten(-2)``).
    positions: torch.Tensor
        Shape ``(B,)``, int32 or int64.
    eps: float
        RMSNorm epsilon.
    apply_norm: bool
        ``False`` skips step 1 (DeepSeek-V4.1, whose query has no per-head norm):
        the NoPE dims are copied and the RoPE dims rotated. ``q_output`` may then
        be ``q_input`` itself, in which case only the RoPE dims are written.

    Note
    ----
    This is an in-place operation that writes into ``q_output`` directly.
    """
    torch.ops.sgl_kernel.fused_q_norm_rope(
        q_input, q_output, freqs_cis, positions, eps, apply_norm
    )


def fused_k_norm_rope_flashmla(
    kv: torch.Tensor,
    kv_weight: torch.Tensor,
    freqs_cis: torch.Tensor,
    positions: torch.Tensor,
    out_loc: torch.Tensor,
    kvcache: torch.Tensor,
    eps: float,
    page_size: int,
    layout="v4",
) -> None:
    r"""Fused K-norm + RoPE + FlashMLA paged cache store for DeepSeek-V4.

    Parameters
    ----------
    kv: torch.Tensor
        Shape ``(B, 512)``, bf16/fp16/fp32.
    kv_weight: torch.Tensor
        Shape ``(512,)``, same dtype as ``kv``.
    freqs_cis: torch.Tensor
        Shape ``(max_pos, 64)`` fp32, interleaved ``[re0, im0, re1, im1, ...]``.
    positions: torch.Tensor
        Shape ``(B,)``, int32 or int64.
    out_loc: torch.Tensor
        Shape ``(B,)``, int32 cache slot indices. Negative values skip store.
    kvcache: torch.Tensor
        Shape ``(npages, kPageBytes)``, uint8 tensor.
    eps: float
        RMSNorm epsilon.
    page_size: int
        Page size (must be a power of 2).
    layout: str or KVLayout
        ``"v4"`` (584 B/token: 448 e4m3 + 64 bf16, 7 ue8m0 scales per 64 values) or
        ``"v41"`` (528 B/token: 512 e4m3, 16 ue8m0 scales per 32 values; needs
        ``(B, 512)`` kv, rope dim 64 and a ``ceil(528 * page_size / 512) * 512``
        byte page stride) or ``"v41_new"`` (the same 528 B records, each token's
        16 scales right after its 512 e4m3 bytes; bf16 kv only).
    """
    layout = str(getattr(layout, "value", layout)).lower()
    if layout == "v41_new":
        _k_norm_rope_store_v41_new(
            kv, kv_weight, freqs_cis, positions, out_loc, kvcache, eps, page_size
        )
        return
    torch.ops.sgl_kernel.fused_k_norm_rope_flashmla(
        kv, kv_weight, freqs_cis, positions, out_loc, kvcache, eps, page_size, layout
    )


def _freqs_cis_to_cos_sin(freqs_cis: torch.Tensor) -> torch.Tensor:
    """``[max_pos, 32]`` complex or ``[max_pos, 64]`` interleaved fp32 freqs as a
    ``[max_pos, cos(32) | sin(32)]`` fp32 table."""
    freqs = torch.view_as_real(freqs_cis) if freqs_cis.is_complex() else freqs_cis
    freqs = freqs.reshape(freqs.shape[0], -1)
    assert freqs.shape[1] == 64 and freqs.dtype == torch.float32, (
        freqs.shape,
        freqs.dtype,
    )
    return freqs.view(-1, 32, 2).transpose(1, 2).reshape(-1, 64).contiguous()


def _k_norm_rope_store_v41_new(
    kv: torch.Tensor,
    kv_weight: torch.Tensor,
    freqs_cis: torch.Tensor,
    positions: torch.Tensor,
    out_loc: torch.Tensor,
    kvcache: torch.Tensor,
    eps: float,
    page_size: int,
) -> None:
    """``v41_new`` branch of :func:`fused_k_norm_rope_flashmla`: RMSNorm (rounded
    to ``kv.dtype``), then RoPE + MXFP8 quant + store with zero query heads."""
    if kv.dtype != torch.bfloat16:
        raise TypeError(
            f'fused_k_norm_rope_flashmla(layout="v41_new") needs bf16 kv, got {kv.dtype}'
        )
    num_tokens = kv.shape[0]
    if num_tokens == 0:
        return
    if kv.dim() != 2 or kv.shape[1] != 512 or kv.stride(1) != 1:
        raise ValueError(
            f'fused_k_norm_rope_flashmla(layout="v41_new") needs [T, 512] kv with a '
            f"contiguous last dim, got shape {tuple(kv.shape)} strides {kv.stride()}"
        )
    # Row i of kv pairs with positions[i] and out_loc[i]; longer (padded) index
    # tensors are fine.
    if positions.shape[0] < num_tokens or out_loc.shape[0] < num_tokens:
        raise ValueError(
            f"positions ({positions.shape[0]}) and out_loc ({out_loc.shape[0]}) "
            f"must cover all {num_tokens} kv rows"
        )
    normed = rmsnorm(
        kv,
        kv_weight,
        eps,
        out=torch.empty(kv.shape, dtype=kv.dtype, device=kv.device),
    )
    fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert(
        normed.new_empty((num_tokens, 0, 512)),  # no query heads
        normed,
        kvcache.view(kvcache.shape[0], -1).view(torch.uint8),
        out_loc[:num_tokens].long(),
        positions[:num_tokens].long(),
        _freqs_cis_to_cos_sin(freqs_cis),
        0,  # q_head_padded
        eps,
        page_size,
        False,  # apply_q_norm
        True,  # kv_mxfp8: interleaved V4.1 records
        False,  # apply_q_rope
        False,  # is_q_interleaved
    )


_DSV4_HEAD_DIM = 512
_DSV4_ROPE_DIM = 64
_DSV4_MXFP8_BLOCK = 32
_FP8_E4M3_MAX = 448.0


def _rope_gptj_cos_sin(
    x: torch.Tensor, pos: torch.Tensor, cos_sin: torch.Tensor
) -> torch.Tensor:
    """GPT-J RoPE of ``x`` ``[T, ..., 64]`` with a ``[max_pos, cos | sin]`` table,
    in fp32 and rounded to bf16."""
    v = x.float()
    v0, v1 = v[..., 0::2], v[..., 1::2]
    half = _DSV4_ROPE_DIM // 2
    c = cos_sin[pos, :half]
    s = cos_sin[pos, half:]
    for _ in range(v.dim() - 2):
        c, s = c.unsqueeze(1), s.unsqueeze(1)
    r0 = v0 * c - v1 * s
    r1 = v0 * s + v1 * c
    return torch.stack((r0, r1), dim=-1).flatten(-2).to(torch.bfloat16)


def _mxfp8_records(x: torch.Tensor) -> torch.Tensor:
    """``[T, 512]`` bf16 rows as V4.1 records ``[T, 528]`` uint8: 512 e4m3 bytes
    followed by 16 ue8m0 scale exponents (one per 32 values, rounded up to a
    power of two, floor 1e-4)."""
    num_blocks = _DSV4_HEAD_DIM // _DSV4_MXFP8_BLOCK
    v = x.float().view(-1, num_blocks, _DSV4_MXFP8_BLOCK)
    amax = v.abs().amax(-1).clamp_min(1e-4)
    bits = (amax * (1.0 / _FP8_E4M3_MAX)).view(torch.int32)
    bits = torch.where((bits & 0x7FFFFF) != 0, (bits + 0x800000) & ~0x7FFFFF, bits)
    exp = bits >> 23
    inv_scale = ((254 - exp) << 23).view(torch.float32)
    q = (v * inv_scale[..., None]).clamp(-_FP8_E4M3_MAX, _FP8_E4M3_MAX)
    q = q.half().to(torch.float8_e4m3fn).view(torch.uint8)
    return torch.cat((q.view(-1, _DSV4_HEAD_DIM), exp.to(torch.uint8)), dim=1)


def fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert(
    q_in: torch.Tensor,
    kv: torch.Tensor,
    k_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    position_ids: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    q_head_padded: int,
    eps: float,
    cache_block_size: int,
    apply_q_norm: bool,
    kv_mxfp8: bool,
    apply_q_rope: bool,
    is_q_interleaved: bool,
) -> torch.Tensor:
    r"""DeepSeek-V4 / V4.1 Q preparation + KV RoPE + quant + paged cache insert.

    Q side: optional per-head RMSNorm (no weight), optional GPT-J RoPE of the
    last 64 dims, zero-padded to ``q_head_padded`` heads; returned as a new
    ``(T, q_head_padded, 512)`` bf16 tensor. KV side (the KV row is expected to be
    normed already): GPT-J RoPE of the last 64 dims, then with ``kv_mxfp8`` a
    V4.1 record per token (512 e4m3 bytes followed by its 16 ue8m0 scales, one
    per 32 values); otherwise the V4 584 B layout. Slots ``< 0`` are skipped.

    Parameters
    ----------
    q_in : ``(T, H, 512)`` bf16, contiguous; ``H`` may be 0 for a KV-only insert.
    kv : ``(T_kv, 512)`` bf16, contiguous, ``T_kv <= T``.
    k_cache : ``(num_blocks, block_bytes)`` uint8; each block holds
        ``cache_block_size`` records.
    slot_mapping : ``(T_kv,)`` int64 cache slots.
    position_ids : ``(T,)`` int64 rows of ``cos_sin_cache``.
    cos_sin_cache : ``(max_pos, 64)`` fp32, 32 cosines followed by 32 sines.
    """
    # TODO: torch reference implementation, to be replaced by a fused kernel.
    if is_q_interleaved:
        raise NotImplementedError(
            "fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert: is_q_interleaved "
            "is not supported by the torch implementation"
        )
    nope_dim = _DSV4_HEAD_DIM - _DSV4_ROPE_DIM
    num_tokens, num_heads, _ = q_in.shape
    assert q_head_padded >= num_heads, (q_head_padded, num_heads)
    q_out = q_in.new_zeros((num_tokens, q_head_padded, _DSV4_HEAD_DIM))
    if num_heads:
        q = q_in
        if apply_q_norm:
            qf = q.float()
            q = (qf * torch.rsqrt(qf.square().mean(-1, keepdim=True) + eps)).to(
                q_in.dtype
            )
        q_out[:, :num_heads] = q
        if apply_q_rope:
            q_out[:, :num_heads, nope_dim:] = _rope_gptj_cos_sin(
                q[..., nope_dim:], position_ids, cos_sin_cache
            )

    num_kv = slot_mapping.shape[0]
    if num_kv == 0:
        return q_out
    kv_r = kv[:num_kv].clone()
    kv_r[:, nope_dim:] = _rope_gptj_cos_sin(
        kv_r[:, nope_dim:], position_ids[:num_kv], cos_sin_cache
    )
    if not kv_mxfp8:
        fused_store_cache_flashmla(
            kv_r, k_cache, slot_mapping, cache_block_size, layout="v4"
        )
        return q_out
    record_bytes = _DSV4_HEAD_DIM + _DSV4_HEAD_DIM // _DSV4_MXFP8_BLOCK
    records = _mxfp8_records(kv_r)
    valid = slot_mapping >= 0
    slots = slot_mapping[valid].long()
    block, offset = slots // cache_block_size, slots % cache_block_size
    cols = offset[:, None] * record_bytes + torch.arange(
        record_bytes, device=slots.device
    )
    k_cache[block[:, None], cols] = records[valid]
    return q_out


def fused_q_indexer_rope_hadamard_fp4_quant(
    q_input: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: float,
    freqs_cis: torch.Tensor,
    positions: torch.Tensor,
) -> tuple[tuple[torch.Tensor, torch.Tensor], torch.Tensor]:
    r"""Fused Q-indexer RoPE + Hadamard + MXFP4 quant for DeepSeek-V4.

    Same interface as the CUDA op in
    ``sglang.kernels.ops.attention.dsv4.norm_rope``. The C++ op allocates the
    outputs, accepts the complex64 ``freqs_cis`` cache (or its real float32
    view), and packs the four ue8m0 scale bytes per head into one int32;
    this shim only nests the returned tensors the way the CUDA op does.

    Returns ``((q_fp4, q_sf), weights_out)``: int8 packed payload
    ``(B, H, 64)``, int32 packed scales ``(B, H)``, float32 ``(B, H, 1)``.
    """
    q_fp4, q_sf, weights_out = (
        torch.ops.sgl_kernel.fused_q_indexer_rope_hadamard_fp4_quant(
            q_input, weight, float(weight_scale), freqs_cis, positions
        )
    )
    return (q_fp4, q_sf), weights_out


def indexed_scale_shift_bf16_(
    x: torch.Tensor,
    shift: torch.Tensor,
    scale: torch.Tensor,
    indices: torch.Tensor,
) -> torch.Tensor:
    r"""In-place per-row scale-and-shift of ``x``, gathering ``shift``/``scale`` by ``indices``.

    ``x[i] = x[i] * (1 + scale[indices[i]]) + shift[indices[i]]``, rounding to
    bf16 after each step.

    Parameters
    ----------
    x: torch.Tensor
        BF16 contiguous (in last dim) tensor, shape ``(rows, hidden)``; updated in-place.
    shift: torch.Tensor
        BF16 contiguous (in last dim) tensor, shape ``(num_indices, hidden)``.
    scale: torch.Tensor
        BF16 contiguous (in last dim) tensor, same shape as ``shift``.
    indices: torch.Tensor
        int32 or int64 contiguous tensor, shape ``(rows,)``.
    """
    torch.ops.sgl_kernel.indexed_scale_shift_bf16_(x, shift, scale, indices)
    return x


def indexed_gate_bf16_(
    x: torch.Tensor,
    gate: torch.Tensor,
    other: torch.Tensor,
    indices: torch.Tensor,
) -> torch.Tensor:
    r"""In-place gated add on ``x``, gathering ``gate`` by ``indices``.

    ``x[i] += gate[indices[i]] * other[i]``, rounding to bf16 after each step.

    Parameters
    ----------
    x: torch.Tensor
        BF16 contiguous (in last dim) tensor, shape ``(rows, hidden)``; updated in-place.
    gate: torch.Tensor
        BF16 contiguous (in last dim) tensor, shape ``(num_indices, hidden)``.
    other: torch.Tensor
        BF16 contiguous (in last dim) tensor, shape ``(rows, hidden)``.
    indices: torch.Tensor
        int32 or int64 contiguous tensor, shape ``(rows,)``.
    """
    torch.ops.sgl_kernel.indexed_gate_bf16_(x, gate, other, indices)
    return x


def fused_store_cache_flashmla(
    input: torch.Tensor,
    cache: torch.Tensor,
    indices: torch.Tensor,
    page_size: int,
    layout="v4",
) -> None:
    r"""Quantize already normed and rotated K rows into a DeepSeek-V4 FlashMLA paged cache.

    Counterpart of sglang's ``fused_store_cache(..., type="flashmla")``; the
    norm + RoPE + store variant is :func:`fused_k_norm_rope_flashmla`.

    Parameters
    ----------
    input : torch.Tensor
        ``(num_tokens, 512)`` bf16 / fp16 / fp32; rows may be strided, the last
        dimension must be contiguous.
    cache : torch.Tensor
        ``(num_pages, page_bytes)`` byte tensor (uint8 / int8 / fp8), written in place.
        ``page_bytes`` is ``ceil(584 * page_size / 576) * 576`` for ``"v4"`` and
        ``ceil(528 * page_size / 512) * 512`` for ``"v41"``.
    indices : torch.Tensor
        ``(num_tokens,)`` int32 / int64 cache slots; negative slots and slots past
        the cache are skipped.
    page_size : int
        Tokens per page, a power of two.
    layout : str or KVLayout
        ``"v4"`` (584 B/token: 448 e4m3 + 64 bf16, 7 ue8m0 scales per 64 values) or
        ``"v41"`` (528 B/token: 512 e4m3, 16 ue8m0 scales per 32 values).
    """
    layout = str(getattr(layout, "value", layout)).lower()
    torch.ops.sgl_kernel.fused_store_cache_flashmla.default(
        input, cache, indices, page_size, layout
    )
