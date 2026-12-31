# Adapted from https://github.com/Dao-AILab/flash-attention/blob/main/hopper/test_flash_attn.py
import itertools
import math
import os
import re
import sys

import pytest
import sgl_kernel  # noqa: F401 - required to register torch.ops.sgl_kernel.* custom ops
import torch
import torch.nn.functional as F
import utils
from einops import rearrange, repeat

device = utils.get_device()

apply_rotary_emb = None


def is_cri_device() -> bool:
    if device.type != "xpu" or not torch.xpu.is_available():
        return False
    from sgl_kernel.utils import is_xe3_arch

    return is_xe3_arch()


def _is_supported_attention_case(
    head_dim, paged, dtype=torch.bfloat16, full_fp8=False
) -> bool:
    if is_cri_device():
        supported_dims = (64, 128, 256) if paged else (64, 72, 96, 128)
        if head_dim not in supported_dims or dtype == torch.float16:
            return False
        if dtype in (torch.float8_e4m3fn, torch.float8_e5m2) and not full_fp8:
            return False
    elif full_fp8:
        return False
    return True


def skip_unsupported_attention_case(
    head_dim, paged, dtype=torch.bfloat16, full_fp8=False
):
    if is_cri_device():
        supported_dims = (64, 128, 256) if paged else (64, 72, 96, 128)
        if head_dim not in supported_dims or dtype == torch.float16:
            pytest.skip("Xe35 attention does not compile this head dimension or dtype")
        if dtype in (torch.float8_e4m3fn, torch.float8_e5m2) and not full_fp8:
            pytest.skip("Xe35 requires full-QKV FP8 on the paged path")
    elif full_fp8:
        pytest.skip("full-QKV FP8 attention requires Xe35")


def is_hopper():
    #  Only Hopper supports different V headdim
    if torch.cuda.is_available():
        return torch.cuda.get_device_properties(0).major >= 9
    else:
        return False


def is_fa3_supported(device=None) -> bool:
    #  There some fa3 FYI
    #  FA3 can fail without a enough shared memory for a some shapes, such as higher
    #  hidden_dim or some special cases.
    #  Right now, fa3 is supported for sm80/sm87 and sm86/sm89. The main different
    #  Between sm80/sm87 and sm86/sm89 is the shared memory size. you can follow the link below for more information
    #  https://docs.nvidia.com/cuda/cuda-c-programming-guide/#shared-memory-8-x
    #  And for sgl-kernel right now, we can build fa3 on sm80/sm86/sm89/sm90a.
    #  That means if you use A100/A*0/L20/L40/L40s/4090 you can use fa3.
    if torch.cuda.is_available():
        return (
            torch.cuda.get_device_capability(device)[0] == 9
            or torch.cuda.get_device_capability(device)[0] == 8
        ) and (torch.version.cuda >= "12.3")
    elif torch.xpu.is_available():
        return is_cri_device() or torch.xpu.get_device_properties().has_fp64
    else:
        return False


DISABLE_BACKWARD = True
# For CI test, we close them to True.
# DISABLE_SPLIT = os.getenv("FLASH_ATTENTION_DISABLE_SPLIT", "FALSE") == "TRUE"
# DISABLE_PAGEDKV = os.getenv("FLASH_ATTENTION_DISABLE_PAGEDKV", "FALSE") == "TRUE"
# DISABLE_APPENDKV = os.getenv("FLASH_ATTENTION_DISABLE_APPENDKV", "FALSE") == "TRUE"
# DISABLE_LOCAL = os.getenv("FLASH_ATTENTION_DISABLE_LOCAL", "FALSE") == "TRUE"
# DISABLE_SOFTCAP = os.getenv("FLASH_ATTENTION_DISABLE_SOFTCAP", "FALSE") == "TRUE"
# DISABLE_PACKGQA = os.getenv("FLASH_ATTENTION_DISABLE_PACKGQA", "FALSE") == "TRUE"
# DISABLE_FP16 = os.getenv("FLASH_ATTENTION_DISABLE_FP16", "FALSE") == "TRUE"
# DISABLE_FP8 = (
#     os.getenv("FLASH_ATTENTION_DISABLE_FP8", "FALSE") == "TRUE"
#     or torch.cuda.get_device_capability("cuda")[0] < 9
# )

DISABLE_SPLIT = True
DISABLE_PAGEDKV = False
DISABLE_APPENDKV = True
DISABLE_LOCAL = True
DISABLE_SOFTCAP = False  # XPU flash-attn now applies softcap; exercise it (incl. causal/local masked cases)
DISABLE_PACKGQA = True
DISABLE_FP16 = True
DISABLE_FP8 = True

EXTENDED_KVCACHE_TESTS = os.getenv("FLASH_ATTENTION_KVCACHE_EXTENDED_TESTS") == "1"
KVCACHE_BATCH_SIZES = [5]
KVCACHE_HEAD_CONFIGS = [(16, 16), (16, 4), (8, 1)]
KVCACHE_SEQLEN_CONFIGS = [
    (3, 1024),
    (64, 800),
    (64, 256),
    (3, 799),
    (64, 2048),
    (128, 128),
    (256, 512),  # To test appending KV with more than 1 block
    (512, 512),  # HD512 paged GQA resource regression
    (2048, 3577),  # Enough tile to test persistent scheduler
]

KVCACHE_CROSS_MATRIX_CASES = []
VARLEN_CROSS_MATRIX_CASES = []
FP8_KVCACHE_CROSS_MATRIX_CASES = []
if EXTENDED_KVCACHE_TESTS:
    cross_matrix_seqlens = [
        # (query length, cache capacity, actual cache length)
        (33, 128, 33),
        (63, 128, 63),
        (65, 128, 65),
        (97, 128, 97),
        (65, 256, 65),
        (127, 256, 127),
        (129, 256, 129),
        (193, 256, 193),
        (255, 512, 255),
        (257, 512, 257),
        (385, 512, 385),
        (257, 1024, 257),
        (511, 1024, 511),
        (513, 1024, 513),
        (769, 1024, 769),
    ]
    cross_matrix_heads = [(16, 16)] + [(ratio, 1) for ratio in range(2, 17)]
    cross_matrix_common = itertools.product(
        [1, 5],
        cross_matrix_heads,
        cross_matrix_seqlens,
        [64, 96, 128, 192, 256, 512],
        [(False, False), (True, False)],
    )
    for batch_size, heads, seqlens, d, mask in cross_matrix_common:
        for page_size in (64, 128):
            for dtype_name in ("bf16", "fp16"):
                KVCACHE_CROSS_MATRIX_CASES.append(
                    (batch_size, *heads, *seqlens, d, page_size, *mask, dtype_name)
                )
    for cache_seqlen in (639, 640, 641, 767, 768):
        KVCACHE_CROSS_MATRIX_CASES.append(
            (5, 8, 1, 513, 1024, cache_seqlen, 512, 128, True, False, "bf16")
        )
    varlen_cross_matrix_seqlens = [
        (seqlen_q, seqlen_k) for seqlen_q, seqlen_k, _ in cross_matrix_seqlens[::2]
    ] + [
        # Varlen has no page-size requirement. Exercise K tails explicitly.
        (33, 127),
        (65, 129),
        (129, 255),
        (257, 511),
        (513, 1023),
        (769, 1001),
    ]
    for heads, seqlens, d, mask, dtype_name in itertools.product(
        [(16, 16), (2, 1), (8, 1), (16, 1)],
        varlen_cross_matrix_seqlens,
        [64, 128, 256, 512],
        [(False, False), (True, False)],
        ["bf16", "fp16"],
    ):
        VARLEN_CROSS_MATRIX_CASES.append((*heads, *seqlens, d, *mask, dtype_name))
    fp8_seqlens = [
        (1, 128, 1),
        (33, 128, 33),
        (63, 128, 63),
        (65, 128, 65),
        (97, 128, 97),
        (127, 256, 127),
        (129, 256, 129),
        (193, 256, 193),
        (255, 512, 255),
        (257, 512, 257),
        (385, 512, 385),
        (511, 1024, 511),
        (513, 1024, 513),
        (769, 1024, 769),
    ]
    fp8_common = itertools.product(
        [1, 5],
        [(16, 16), (2, 1), (4, 1), (8, 1), (16, 1)],
        fp8_seqlens,
        [64, 128, 256, 512],
        [64, 128],
        [False],
        ["e4m3", "e5m2"],
        ["scalar", "expanded"],
    )
    for (
        batch_size,
        heads,
        seqlens,
        d,
        page_size,
        causal,
        dtype_name,
        layout,
    ) in fp8_common:
        FP8_KVCACHE_CROSS_MATRIX_CASES.append(
            (
                batch_size,
                *heads,
                *seqlens,
                d,
                page_size,
                causal,
                dtype_name,
                layout,
            )
        )
    fp8_causal_smoke = itertools.product(
        # Cover the separate causal decode and prefill kernel paths without
        # duplicating the full FP8 quantization/descale matrix.
        [(1, 128, 1), (129, 256, 129)],
        [256, 512],
        [64, 128],
        ["e4m3", "e5m2"],
        ["scalar", "expanded"],
    )
    for seqlens, d, page_size, dtype_name, layout in fp8_causal_smoke:
        FP8_KVCACHE_CROSS_MATRIX_CASES.append(
            (1, 8, 1, *seqlens, d, page_size, True, dtype_name, layout)
        )
    for cache_seqlen in (639, 640, 641, 767, 768):
        FP8_KVCACHE_CROSS_MATRIX_CASES.append(
            (
                5,
                8,
                1,
                513,
                1024,
                cache_seqlen,
                512,
                128,
                True,
                "e4m3",
                "expanded",
            )
        )


# Adapted from https://github.com/Dao-AILab/flash-attention/blob/main/hopper/padding.py
def unpad_input(hidden_states, attention_mask, unused_mask=None):
    """
    Arguments:
        hidden_states: (batch, seqlen, ...)
        attention_mask: (batch, seqlen), bool / int, 1 means valid and 0 means not valid.
        unused_mask: (batch, seqlen), bool / int, 1 means the element is allocated but unused.
    Return:
        hidden_states: (total_nnz, ...), where total_nnz = number of tokens selected in attention_mask + unused_mask.
        indices: (total_nnz), the indices of masked tokens from the flattened input sequence.
        cu_seqlens: (batch + 1), the cumulative sequence lengths, used to index into hidden_states.
        max_seqlen_in_batch: int
        seqused: (batch), returns the number of tokens selected in attention_mask + unused_mask.
    """
    all_masks = (
        (attention_mask + unused_mask) if unused_mask is not None else attention_mask
    )
    seqlens_in_batch = all_masks.sum(dim=-1, dtype=torch.int32)
    used_seqlens_in_batch = attention_mask.sum(dim=-1, dtype=torch.int32)
    indices = torch.nonzero(all_masks.flatten(), as_tuple=False).flatten()
    max_seqlen_in_batch = seqlens_in_batch.max().item()
    cu_seqlens = F.pad(torch.cumsum(seqlens_in_batch, dim=0, dtype=torch.int32), (1, 0))
    # TD [2022-03-04] We don't want to index with a bool mask, because Pytorch will expand the
    # bool mask, then call nonzero to get the indices, then index with those. The indices is @dim
    # times larger than it needs to be, wasting memory. It's faster and more memory-efficient to
    # index with integer indices.
    return (
        rearrange(hidden_states, "b s ... -> (b s) ...")[indices],
        indices,
        cu_seqlens,
        max_seqlen_in_batch,
        used_seqlens_in_batch,
    )


def generate_random_padding_mask(
    max_seqlen, batch_size, device, mode="random", zero_lengths=False
):
    assert mode in ["full", "random", "third"]
    if mode == "full":
        lengths = torch.full(
            (batch_size, 1), max_seqlen, device=device, dtype=torch.int32
        )
    elif mode == "random":
        lengths = torch.randint(
            max(0 if zero_lengths else 1, max_seqlen - 20),
            max_seqlen + 1,
            (batch_size, 1),
            device=device,
        )
    elif mode == "third":
        lengths = torch.randint(
            max_seqlen // 3, max_seqlen + 1, (batch_size, 1), device=device
        )

    if zero_lengths:
        # Generate zero-lengths every 5 batches and the last batch.
        for i in range(batch_size):
            if i % 5 == 0:
                lengths[i] = 0
        lengths[-1] = 0
    padding_mask = (
        repeat(torch.arange(max_seqlen, device=device), "s -> b s", b=batch_size)
        < lengths
    )
    return padding_mask


def pad_input(hidden_states, indices, batch, seqlen):
    """
    Arguments:
        hidden_states: (total_nnz, ...), where total_nnz = number of tokens in selected in attention_mask.
        indices: (total_nnz), the indices that represent the non-masked tokens of the original padded input sequence.
        batch: int, batch size for the padded sequence.
        seqlen: int, maximum sequence length for the padded sequence.
    Return:
        hidden_states: (batch, seqlen, ...)
    """
    dim = hidden_states.shape[1:]
    output = torch.zeros(
        (batch * seqlen), *dim, device=hidden_states.device, dtype=hidden_states.dtype
    )
    output[indices] = hidden_states
    return rearrange(output, "(b s) ... -> b s ...", b=batch)


def construct_local_mask(
    seqlen_q,
    seqlen_k,
    window_size=(-1, -1),  # -1 means infinite window size
    sink_token_length=0,
    query_padding_mask=None,
    key_padding_mask=None,
    key_leftpad=None,
    device=None,
):
    row_idx = rearrange(
        torch.arange(seqlen_q, device=device, dtype=torch.long), "s -> s 1"
    )
    col_idx = torch.arange(seqlen_k, device=device, dtype=torch.long)
    if key_leftpad is not None:
        key_leftpad = rearrange(key_leftpad, "b -> b 1 1 1")
        col_idx = repeat(col_idx, "s -> b 1 1 s", b=key_leftpad.shape[0])
        col_idx = torch.where(col_idx >= key_leftpad, col_idx - key_leftpad, 2**32)
    sk = (
        seqlen_k
        if key_padding_mask is None
        else rearrange(key_padding_mask.sum(-1), "b -> b 1 1 1")
    )
    sq = (
        seqlen_q
        if query_padding_mask is None
        else rearrange(query_padding_mask.sum(-1), "b -> b 1 1 1")
    )
    if window_size[0] < 0:
        return col_idx > row_idx + sk - sq + window_size[1]
    else:
        sk = torch.full_like(col_idx, seqlen_k) if key_padding_mask is None else sk
        return torch.logical_or(
            col_idx > torch.minimum(row_idx + sk - sq + window_size[1], sk),
            torch.logical_and(
                col_idx < row_idx + sk - sq - window_size[0],
                col_idx >= sink_token_length,
            ),
        )


def attention_ref(
    q,
    k,
    v,
    softmax_scale,
    sink=None,
    query_padding_mask=None,
    key_padding_mask=None,
    key_leftpad=None,
    attn_bias=None,
    dropout_p=0.0,
    dropout_mask=None,
    causal=False,
    qv=None,
    q_descale=None,
    k_descale=None,
    v_descale=None,
    window_size=(-1, -1),  # -1 means infinite window size
    sink_token_length=0,
    softcap=0.0,
    upcast=True,
    reorder_ops=False,
    intermediate_dtype=None,
    return_lse=False,
):
    """
    Arguments:
        q: (batch_size, seqlen_q, nheads, head_dim)
        k: (batch_size, seqlen_k, nheads, head_dim)
        v: (batch_size, seqlen_k, nheads, head_dim_v)
        qv: (batch_size, seqlen_q, nheads, head_dim_v)
        query_padding_mask: (batch_size, seqlen_q)
        key_padding_mask: (batch_size, seqlen_k)
        attn_bias: broadcastable to (batch_size, nheads, seqlen_q, seqlen_k)
        dropout_p: float
        dropout_mask: (batch_size, nheads, seqlen_q, seqlen_k)
        causal: whether to apply causal masking
        upcast: whether to cast all inputs to fp32, do all computation in fp32, then cast
            output back to fp16/bf16.
        reorder_ops: whether to change the order of operations (scaling k instead of scaling k, etc.)
            without changing the math. This is to estimate the numerical error from operation
            reordering.
    Output:
        output: (batch_size, seqlen_q, nheads, head_dim_v)
        attention: (batch_size, nheads, seqlen_q, seqlen_k), softmax after dropout
    """
    if causal:
        window_size = (window_size[0], 0)
    dtype_og = q.dtype
    if upcast:
        q, k, v = q.float(), k.float(), v.float()
        qv = qv.float() if qv is not None else None
    if q_descale is not None:
        q_descale = repeat(q_descale, "b h -> b 1 (h g) 1", g=q.shape[2] // k.shape[2])
        q = (q.float() * q_descale).to(q.dtype)
        qv = (qv.float() * q_descale).to(qv.dtype) if qv is not None else None
    if k_descale is not None:
        k = (k.float() * rearrange(k_descale, "b h -> b 1 h 1")).to(dtype=k.dtype)
    if v_descale is not None:
        v = (v.float() * rearrange(v_descale, "b h -> b 1 h 1")).to(dtype=v.dtype)
    seqlen_q, seqlen_k = q.shape[1], k.shape[1]
    k = repeat(k, "b s h d -> b s (h g) d", g=q.shape[2] // k.shape[2])
    v = repeat(v, "b s h d -> b s (h g) d", g=q.shape[2] // v.shape[2])
    d = q.shape[-1]
    dv = v.shape[-1]

    if not reorder_ops:
        scores = torch.einsum("bthd,bshd->bhts", q * softmax_scale, k)
    else:
        scores = torch.einsum("bthd,bshd->bhts", q, k * softmax_scale)
    if qv is not None:
        scores = scores + torch.einsum("bthd,bshd->bhts", qv * softmax_scale, v)
    if softcap > 0:
        scores = torch.tanh(scores / softcap) * softcap
    if key_padding_mask is not None:
        scores.masked_fill_(
            rearrange(~key_padding_mask, "b s -> b 1 1 s"), float("-inf")
        )
    if window_size[0] >= 0 or window_size[1] >= 0:
        local_mask = construct_local_mask(
            seqlen_q,
            seqlen_k,
            window_size,
            sink_token_length,
            query_padding_mask,
            key_padding_mask,
            key_leftpad=key_leftpad,
            device=q.device,
        )
        scores.masked_fill_(local_mask, float("-inf"))
    if attn_bias is not None:
        scores = scores + attn_bias
    if sink is not None:
        sink_expanded = sink.view(1, sink.size()[0], 1, 1).expand(
            scores.size()[0], scores.size()[1], scores.size()[2], 1
        )
        scores = torch.cat([scores, sink_expanded], dim=-1)
    # Log-sum-exp over the key dimension (includes the sink column when present
    # and excludes -inf masked entries): matches the kernel's softmax_lse.
    softmax_lse_ref = torch.logsumexp(scores.float(), dim=-1)
    attention = torch.softmax(scores, dim=-1).to(v.dtype)
    if sink is not None:
        attention = attention[..., :-1]
    # We want to mask here so that the attention matrix doesn't have any NaNs
    # Otherwise we'll get NaN in dV
    if query_padding_mask is not None:
        attention = attention.masked_fill(
            rearrange(~query_padding_mask, "b s -> b 1 s 1"), 0.0
        )
    # Without this we might get NaN in dv
    if key_padding_mask is not None:
        attention = attention.masked_fill(
            rearrange(~key_padding_mask, "b s -> b 1 1 s"), 0.0
        )
    # Some rows might be completely masked out so we fill them with zero instead of NaN
    if window_size[0] >= 0 or window_size[1] >= 0:
        attention = attention.masked_fill(
            torch.all(local_mask, dim=-1, keepdim=True), 0.0
        )
    dropout_scaling = 1.0 / (1 - dropout_p)
    # attention_drop = attention.masked_fill(~dropout_mask, 0.0) * dropout_scaling
    # output = torch.einsum('bhts,bshd->bthd', attention_drop , v)
    if dropout_mask is not None:
        attention_drop = attention.masked_fill(~dropout_mask, 0.0)
    else:
        attention_drop = attention
    if intermediate_dtype is not None:
        attention_drop = attention_drop.to(intermediate_dtype).to(attention_drop.dtype)
    output = torch.einsum("bhts,bshd->bthd", attention_drop, v * dropout_scaling)
    if query_padding_mask is not None:
        output.masked_fill_(rearrange(~query_padding_mask, "b s -> b s 1 1"), 0.0)
    if return_lse:
        return (
            output.to(dtype=dtype_og),
            attention.to(dtype=dtype_og),
            softmax_lse_ref,
        )
    return output.to(dtype=dtype_og), attention.to(dtype=dtype_og)


def _check_softmax_lse(lse, nheads_q, total_q, ref_lse_hq=None, atol=1e-1, rtol=1e-1):
    """Validate a returned softmax_lse tensor.

    Guards against the regression where the XPU chunkprefill path returned an
    empty / mis-shaped placeholder instead of a real (nheads, total_q) LSE.
    When ``ref_lse_hq`` (shape (nheads_q, total_q)) is given, the values are also
    compared: finite rows numerically, and fully-masked rows (causal / local
    masking can leave a row with no visible key) must come back as -inf.
    """
    assert lse is not None, "softmax_lse must not be None when return_softmax_lse=True"
    assert isinstance(
        lse, torch.Tensor
    ), f"softmax_lse must be a tensor, got {type(lse)}"
    assert (
        lse.dim() == 2
    ), f"softmax_lse must be 2D (nheads, total_q), got shape {tuple(lse.shape)}"
    assert tuple(lse.shape) == (
        nheads_q,
        total_q,
    ), f"softmax_lse shape {tuple(lse.shape)} != expected {(nheads_q, total_q)}"
    assert lse.dtype == torch.float32, f"softmax_lse dtype {lse.dtype} != float32"
    lse_f = lse.float()
    assert not torch.isnan(lse_f).any(), "softmax_lse contains NaN"
    assert not torch.isposinf(lse_f).any(), "softmax_lse contains +inf"
    if ref_lse_hq is not None:
        expected_neginf = torch.isneginf(ref_lse_hq)
        assert torch.isneginf(
            lse_f[expected_neginf]
        ).all(), "softmax_lse must be -inf on rows whose mask hides every key"
        finite = torch.isfinite(ref_lse_hq)
        if finite.any():
            diff = (lse_f[finite] - ref_lse_hq[finite].to(lse_f.dtype)).abs()
            tol = atol + rtol * ref_lse_hq[finite].abs()
            max_diff = diff.max().item()
            assert (diff <= tol).all(), (
                f"softmax_lse numeric mismatch: max diff {max_diff} exceeds "
                f"tolerance (atol={atol}, rtol={rtol})"
            )


def generate_qkv(
    q,
    k,
    v,
    query_padding_mask=None,
    key_padding_mask=None,
    kvpacked=False,
    qkvpacked=False,
    add_unused_qkv=False,
    query_unused_mask=None,
    key_unused_mask=None,
):
    """
    Arguments:
        q: (batch_size, seqlen_q, nheads, d)
        k: (batch_size, seqlen_k, nheads_k, d)
        v: (batch_size, seqlen_k, nheads_k, dv), where dv may differ from d
        query_padding_mask: (batch_size, seqlen), bool
        key_padding_mask: (batch_size, seqlen), bool
    """
    assert not (kvpacked and qkvpacked)
    batch_size, seqlen_q, nheads, d = q.shape
    _, seqlen_k, nheads_k, _ = k.shape
    dv = v.shape[-1]
    assert k.shape == (batch_size, seqlen_k, nheads_k, d)
    assert v.shape == (batch_size, seqlen_k, nheads_k, dv)
    if query_unused_mask is not None or key_unused_mask is not None:
        assert not kvpacked
        assert not qkvpacked

    if query_padding_mask is not None:
        q_unpad, indices_q, cu_seqlens_q, max_seqlen_q, seqused_q = unpad_input(
            q,
            query_padding_mask,
            query_unused_mask,
        )
        output_pad_fn = lambda output_unpad: pad_input(
            output_unpad, indices_q, batch_size, seqlen_q
        )
    else:
        q_unpad = rearrange(q, "b s h d -> (b s) h d")
        cu_seqlens_q = torch.arange(
            0,
            (batch_size + 1) * seqlen_q,
            step=seqlen_q,
            dtype=torch.int32,
            device=q_unpad.device,
        )
        seqused_q = None
        max_seqlen_q = seqlen_q
        output_pad_fn = lambda output_unpad: rearrange(
            output_unpad, "(b s) h d -> b s h d", b=batch_size
        )

    if key_padding_mask is not None:
        k_unpad, indices_k, cu_seqlens_k, max_seqlen_k, seqused_k = unpad_input(
            k, key_padding_mask, key_unused_mask
        )
        v_unpad, _, _, _, _ = unpad_input(v, key_padding_mask, key_unused_mask)
    else:
        k_unpad = rearrange(k, "b s h d -> (b s) h d")
        v_unpad = rearrange(v, "b s h d -> (b s) h d")
        cu_seqlens_k = torch.arange(
            0,
            (batch_size + 1) * seqlen_k,
            step=seqlen_k,
            dtype=torch.int32,
            device=k_unpad.device,
        )
        seqused_k = None
        max_seqlen_k = seqlen_k

    if qkvpacked:
        assert (query_padding_mask == key_padding_mask).all()
        assert nheads == nheads_k
        qkv_unpad = torch.stack([q_unpad, k_unpad, v_unpad], dim=1)
        qkv = torch.stack([q, k, v], dim=2)
        if query_padding_mask is not None:
            dqkv_pad_fn = lambda dqkv_unpad: pad_input(
                dqkv_unpad, indices_q, batch_size, seqlen_q
            )
        else:
            dqkv_pad_fn = lambda dqkv_unpad: rearrange(
                dqkv_unpad, "(b s) t h d -> b s t h d", b=batch_size
            )
        return (
            qkv_unpad.detach().requires_grad_(),
            cu_seqlens_q,
            max_seqlen_q,
            qkv.detach().requires_grad_(),
            output_pad_fn,
            dqkv_pad_fn,
        )
    elif kvpacked:
        kv_unpad = torch.stack([k_unpad, v_unpad], dim=1)
        kv = torch.stack([k, v], dim=2)
        dq_pad_fn = output_pad_fn
        if key_padding_mask is not None:
            dkv_pad_fn = lambda dkv_unpad: pad_input(
                dkv_unpad, indices_k, batch_size, seqlen_k
            )
        else:
            dkv_pad_fn = lambda dkv_unpad: rearrange(
                dkv_unpad, "(b s) t h d -> b s t h d", b=batch_size
            )
        return (
            q_unpad.detach().requires_grad_(),
            kv_unpad.detach().requires_grad_(),
            cu_seqlens_q,
            cu_seqlens_k,
            max_seqlen_q,
            max_seqlen_k,
            q.detach().requires_grad_(),
            kv.detach().requires_grad_(),
            output_pad_fn,
            dq_pad_fn,
            dkv_pad_fn,
        )
    else:
        dq_pad_fn = output_pad_fn
        if key_padding_mask is not None:
            dk_pad_fn = lambda dk_unpad: pad_input(
                dk_unpad, indices_k, batch_size, seqlen_k
            )
        else:
            dk_pad_fn = lambda dk_unpad: rearrange(
                dk_unpad, "(b s) h d -> b s h d", b=batch_size
            )
        return (
            q_unpad.detach().requires_grad_(),
            k_unpad.detach().requires_grad_(),
            v_unpad.detach().requires_grad_(),
            cu_seqlens_q,
            cu_seqlens_k,
            seqused_q,
            seqused_k,
            max_seqlen_q,
            max_seqlen_k,
            q.detach().requires_grad_(),
            k.detach().requires_grad_(),
            v.detach().requires_grad_(),
            output_pad_fn,
            dq_pad_fn,
            dk_pad_fn,
        )


def _kvcache_dtype_dim_cases():
    dtypes = [torch.bfloat16, torch.float16] + (
        [torch.float8_e4m3fn] if not DISABLE_FP8 else []
    )
    softcaps = [0.0] + ([15.0] if not DISABLE_SOFTCAP else [])
    cases = []
    for dtype, d, softcap, use_sinks in itertools.product(
        dtypes, [64, 80, 128, 256, 512], softcaps, [True, False]
    ):
        if not _is_supported_attention_case(d, True, dtype):
            continue
        if is_cri_device() and softcap > 0:
            continue
        if use_sinks and d != 64:
            continue
        if softcap > 0.0 and (d not in (128, 256) or dtype == torch.float8_e4m3fn):
            continue
        cases.append((dtype, d, softcap, use_sinks))
    return cases


def _kvcache_page_seqlen_cases():
    return [
        (page_size, seqlen_q, seqlen_k)
        for page_size in [64, 128]
        for seqlen_q, seqlen_k in KVCACHE_SEQLEN_CONFIGS
        if seqlen_k % page_size == 0
    ]


@pytest.mark.skipif(
    not is_fa3_supported(),
    reason="flash_attn at sgl-kernel is only supported on sm90 and above",
)
@pytest.mark.parametrize("dtype,d,softcap,use_sinks", _kvcache_dtype_dim_cases())
@pytest.mark.parametrize("batch_size", KVCACHE_BATCH_SIZES)
@pytest.mark.parametrize("nheads_q,nheads_kv", KVCACHE_HEAD_CONFIGS)
@pytest.mark.parametrize("new_kv", [False])
@pytest.mark.parametrize("causal,local", [(False, True), (False, False), (True, False)])
@pytest.mark.parametrize("seqlen_new_eq_seqlen_q", [True])
@pytest.mark.parametrize("has_rotary_seqlens", [False])
@pytest.mark.parametrize(
    "rotary_interleaved", [False, True] if not DISABLE_APPENDKV else [False]
)
@pytest.mark.parametrize(
    "rotary_fraction",
    (
        [0.0, 0.5, 1.0]
        if (not DISABLE_APPENDKV) and (apply_rotary_emb is not None)
        else [0.0]
    ),
)
@pytest.mark.parametrize("has_leftpad", [False])
@pytest.mark.parametrize("has_batch_idx", [False])
@pytest.mark.parametrize("varlen_q", [True])
@pytest.mark.parametrize("page_size,seqlen_q,seqlen_k", _kvcache_page_seqlen_cases())
def test_flash_attn_kvcache(
    seqlen_q,
    seqlen_k,
    d,
    varlen_q,
    has_batch_idx,
    has_leftpad,
    page_size,
    rotary_fraction,
    rotary_interleaved,
    has_rotary_seqlens,
    seqlen_new_eq_seqlen_q,
    causal,
    local,
    softcap,
    use_sinks,
    new_kv,
    batch_size,
    nheads_q,
    nheads_kv,
    dtype,
    cache_seqlen=None,
):
    from sgl_kernel.flash_attn import flash_attn_with_kvcache

    skip_unsupported_attention_case(d, page_size is not None, dtype)
    if is_cri_device() and softcap > 0:
        pytest.skip("Xe35 does not support softcap")
    if page_size is not None and seqlen_k % page_size != 0:
        pytest.skip("page_size must divide seqlen_k")
    if seqlen_q > seqlen_k and new_kv:
        pytest.skip("new_kv requires seqlen_q <= seqlen_k")
    if not new_kv and rotary_fraction > 0.0:
        pytest.skip("rotary_fraction > 0 requires new_kv")
    if rotary_fraction == 0.0 and has_rotary_seqlens:
        pytest.skip("has_rotary_seqlens requires rotary_fraction > 0")
    if nheads_kv > nheads_q:
        pytest.skip("Require nheads_kv <= nheads_q")
    # sink is only supported for head_size == 64
    if use_sinks and d != 64:
        pytest.skip("use_sinks is only supported when d == 64")
    # softcap is only compiled on the non-fp8 path at head_dim 128/256
    if softcap > 0.0 and (d not in (128, 256) or dtype == torch.float8_e4m3fn):
        pytest.skip("softcap is only compiled for head_dim 128/256 on the non-fp8 path")
    # set seed
    torch.random.manual_seed(0)
    batch_size_cache = batch_size if not has_batch_idx else batch_size * 2
    assert nheads_q % nheads_kv == 0

    if seqlen_k <= seqlen_q:
        seqlen_k += seqlen_q
    # rotary_dim must be a multiple of 16, and must be <= d
    rotary_dim = math.floor(int(rotary_fraction * d) / 16) * 16
    dtype_ref = torch.bfloat16 if dtype == torch.float8_e4m3fn else dtype
    dv_vals = [128, d] if d > 128 and d <= 192 else ([256, 512, d] if d <= 64 else [d])
    if use_sinks:
        sinks = torch.randn(nheads_q, device=device, dtype=dtype_ref)
    if dtype == torch.float8_e4m3fn or not is_hopper():
        # for fp8 and ampere arch, we not support v head dim != qk head dim
        dv_vals = [d]
    for dv in dv_vals:
        has_qv = d == 64 and dv >= 256
        softmax_scale = 1.0 / math.sqrt(d if has_qv is None else d + dv)
        q = (
            torch.randn(
                batch_size, seqlen_q, nheads_q, d, device=device, dtype=dtype_ref
            )
            .to(dtype)
            .to(dtype_ref)
        )
        if has_qv:
            qv = (
                torch.randn(
                    batch_size, seqlen_q, nheads_q, dv, device=device, dtype=dtype_ref
                )
                .to(dtype)
                .to(dtype_ref)
            )
        else:
            qv = None
        if varlen_q:
            query_padding_mask = generate_random_padding_mask(
                seqlen_q, batch_size, device, mode="random"
            )
            q_unpad, indices_q, cu_seqlens_q, max_seqlen_q, *rest = unpad_input(
                q, query_padding_mask
            )
            output_pad_fn = lambda output_unpad: pad_input(
                output_unpad, indices_q, batch_size, seqlen_q
            )
            qv_unpad = (
                rearrange(qv, "b s ... -> (b s) ...")[indices_q] if has_qv else None
            )
        else:
            query_padding_mask = None
            q_unpad = q
            qv_unpad = qv
            cu_seqlens_q, max_seqlen_q = None, None
        # Put window_size after QKV randn so that window_size changes from test to test
        window_size = (-1, -1) if not local else torch.randint(0, seqlen_k, (2,))

        seqlen_new = (
            seqlen_q
            if seqlen_new_eq_seqlen_q
            else torch.randint(1, seqlen_q + 1, (1,)).item()
        )
        cu_seqlens_k_new = None
        key_new_padding_mask = None
        max_seqlen_k = seqlen_k
        if new_kv:
            k = (
                torch.randn(
                    batch_size, seqlen_new, nheads_kv, d, device=device, dtype=dtype_ref
                )
                .to(dtype)
                .to(dtype_ref)
            )
            v = (
                torch.randn(
                    batch_size,
                    seqlen_new,
                    nheads_kv,
                    dv,
                    device=device,
                    dtype=dtype_ref,
                )
                .to(dtype)
                .to(dtype_ref)
            )
            if varlen_q:  # k & v are also varlen
                key_new_padding_mask = generate_random_padding_mask(
                    seqlen_new, batch_size, device, mode="random"
                )
                k_unpad, indices_k, cu_seqlens_k_new, *rest = unpad_input(
                    k, key_new_padding_mask
                )
                v_unpad, *rest = unpad_input(v, key_new_padding_mask)
            else:
                k_unpad, v_unpad = k, v
        else:
            k, v, k_unpad, v_unpad = None, None, None, None
        if page_size is None:
            k_cache = (
                torch.randn(
                    batch_size_cache,
                    seqlen_k,
                    nheads_kv,
                    d,
                    device=device,
                    dtype=dtype_ref,
                )
                .to(dtype)
                .to(dtype_ref)
            )
            v_cache = (
                torch.randn(
                    batch_size_cache,
                    seqlen_k,
                    nheads_kv,
                    dv,
                    device=device,
                    dtype=dtype_ref,
                )
                .to(dtype)
                .to(dtype_ref)
            )
            page_table = None
        else:
            (
                k_cache,
                v_cache,
                page_table,
                k_cache_paged,
                v_cache_paged,
                num_blocks,
            ) = _generate_block_kvcache(
                seqlen_k,
                page_size,
                batch_size_cache,
                nheads_kv,
                d,
                dv,
                device,
                dtype,
                dtype_ref,
            )
        if cache_seqlen is not None:
            assert seqlen_q <= cache_seqlen < seqlen_k
            cache_seqlens = torch.full(
                (batch_size,),
                cache_seqlen,
                dtype=torch.int32,
                device=device,
            )
        else:
            cache_seqlens = torch.randint(
                seqlen_q,
                # If we don't use seqlen_q in the case of causal and rotary, cos/sin won't be long enough
                seqlen_k,
                (batch_size,),
                dtype=torch.int32,
                device=device,
            )
        if has_leftpad:
            cache_leftpad = torch.cat(
                [
                    (
                        torch.randint(
                            0,
                            cache_seqlens[i].item(),
                            (1,),
                            dtype=torch.int32,
                            device=device,
                        )
                        if cache_seqlens[i].item() > 0
                        else torch.zeros(1, dtype=torch.int32, device=device)
                    )
                    for i in range(batch_size)
                ]
            )
        else:
            cache_leftpad = None
        if has_batch_idx:
            cache_batch_idx = torch.randperm(
                batch_size_cache, dtype=torch.int32, device=device
            )[:batch_size]
        else:
            cache_batch_idx = None
        arange = rearrange(torch.arange(seqlen_k, device=device), "s -> 1 s")
        cache_seqlens_expanded = rearrange(cache_seqlens, "b -> b 1")
        if not new_kv:
            key_padding_mask = arange < cache_seqlens_expanded
        else:
            k_new_seqlens = (
                key_new_padding_mask.sum(-1, keepdims=True) if varlen_q else seqlen_new
            )
            key_padding_mask = arange < cache_seqlens_expanded + k_new_seqlens
        if has_leftpad:
            key_padding_mask = torch.logical_and(
                key_padding_mask,
                arange >= cache_leftpad.unsqueeze(-1).expand(-1, seqlen_k),
            )
        rotary_seqlens = (
            None
            if is_cri_device() and rotary_dim == 0
            else (cache_seqlens if not has_rotary_seqlens else cache_seqlens // 2)
        )
        if rotary_dim > 0:
            angle = (
                torch.rand(
                    seqlen_k if page_size is None else num_blocks * page_size,
                    rotary_dim // 2,
                    device=device,
                )
                * 2
                * math.pi
            )
            cos = torch.cos(angle).to(dtype=dtype_ref).to(dtype).to(dtype_ref)
            sin = torch.sin(angle).to(dtype=dtype_ref).to(dtype).to(dtype_ref)
            if causal or local:
                q_ro = apply_rotary_emb(
                    q,
                    cos,
                    sin,
                    seqlen_offsets=rotary_seqlens,
                    interleaved=rotary_interleaved,
                )
            else:
                q_ro = rearrange(
                    apply_rotary_emb(
                        rearrange(q, "b s h d -> b 1 (s h) d"),
                        cos,
                        sin,
                        seqlen_offsets=rotary_seqlens,
                        interleaved=rotary_interleaved,
                    ),
                    "b 1 (s h) d -> b s h d",
                    s=seqlen_q,
                )
            k_ro = apply_rotary_emb(
                k,
                cos,
                sin,
                seqlen_offsets=rotary_seqlens,
                interleaved=rotary_interleaved,
            )
        else:
            cos, sin = None, None
            q_ro, k_ro = q, k
        k_cache_ref = (
            k_cache if not has_batch_idx else k_cache[cache_batch_idx]
        ).clone()
        v_cache_ref = (
            v_cache if not has_batch_idx else v_cache[cache_batch_idx]
        ).clone()
        if new_kv:
            update_mask = torch.logical_and(
                cache_seqlens_expanded <= arange,
                arange < cache_seqlens_expanded + k_new_seqlens,
            )
            k_to_update = rearrange(k_ro, "b s ... -> (b s) ...")
            v_to_update = rearrange(v, "b s ... -> (b s) ...")
            if varlen_q:
                k_to_update = k_to_update[indices_k]
                v_to_update = v_to_update[indices_k]
            k_cache_ref[update_mask] = k_to_update
            v_cache_ref[update_mask] = v_to_update
        k_cache_rep = repeat(
            k_cache_ref, "b s h d -> b s (h g) d", g=nheads_q // nheads_kv
        )
        v_cache_rep = repeat(
            v_cache_ref, "b s h d -> b s (h g) d", g=nheads_q // nheads_kv
        )
        out_ref, _, lse_ref = attention_ref(
            q_ro,
            k_cache_rep,
            v_cache_rep,
            softmax_scale,
            sinks if use_sinks else None,
            query_padding_mask,
            key_padding_mask,
            causal=causal,
            qv=qv,
            window_size=window_size,
            softcap=softcap,
            key_leftpad=cache_leftpad,
            return_lse=True,
        )
        out_pt, _ = attention_ref(
            q_ro,
            k_cache_rep,
            v_cache_rep,
            softmax_scale,
            sinks if use_sinks else None,
            query_padding_mask,
            key_padding_mask,
            causal=causal,
            qv=qv,
            window_size=window_size,
            softcap=softcap,
            upcast=False,
            reorder_ops=True,
            key_leftpad=cache_leftpad,
            intermediate_dtype=dtype if dtype == torch.float8_e4m3fn else None,
        )
        q = q.to(dtype)
        q_unpad = q_unpad.to(dtype) if varlen_q else None
        k_cache = k_cache.to(dtype)
        v_cache = v_cache.to(dtype)
        k_cache_paged = k_cache_paged.to(dtype) if page_size is not None else None
        v_cache_paged = v_cache_paged.to(dtype) if page_size is not None else None
        k = k.to(dtype) if k is not None else None
        v = v.to(dtype) if v is not None else None
        k_unpad = k_unpad.to(dtype) if k_unpad is not None else None
        v_unpad = v_unpad.to(dtype) if v_unpad is not None else None
        qv = qv.to(dtype) if qv is not None else None
        qv_unpad = qv_unpad.to(dtype) if (varlen_q and qv is not None) else None
        cos = cos.to(dtype) if cos is not None else None
        sin = sin.to(dtype) if sin is not None else None
        k_cache_saved = k_cache.clone() if page_size is None else k_cache_paged.clone()
        v_cache_saved = v_cache.clone() if page_size is None else v_cache_paged.clone()
        num_splits_vals = [1, 0] if not DISABLE_SPLIT else [1]
        precompute_metadata_vals = [False]
        for num_splits, precompute_metadata in itertools.product(
            num_splits_vals, precompute_metadata_vals
        ):
            scheduler_metadata = None
            # Repeat to test metadata reuse
            for _ in range(1 if not precompute_metadata else 2):
                if page_size is None:
                    k_cache.copy_(k_cache_saved)
                    v_cache.copy_(v_cache_saved)
                else:
                    k_cache_paged.copy_(k_cache_saved)
                    v_cache_paged.copy_(v_cache_saved)
                # softmax_lse is supported alongside causal / local masking; it
                # is only unavailable with sink logits (no LSE kernel
                # instantiation exists for the sink path).
                return_lse = not use_sinks and not is_cri_device()
                result = flash_attn_with_kvcache(
                    q if not varlen_q else q_unpad,
                    k_cache if page_size is None else k_cache_paged,
                    v_cache if page_size is None else v_cache_paged,
                    k if not new_kv or not varlen_q else k_unpad,
                    v if not new_kv or not varlen_q else v_unpad,
                    qv=qv if not varlen_q else qv_unpad,
                    rotary_cos=cos,
                    rotary_sin=sin,
                    cache_seqlens=cache_seqlens,
                    cache_batch_idx=cache_batch_idx,
                    cache_leftpad=cache_leftpad,
                    page_table=page_table,
                    cu_seqlens_q=cu_seqlens_q,
                    cu_seqlens_k_new=cu_seqlens_k_new,
                    max_seqlen_q=max_seqlen_q,
                    rotary_seqlens=rotary_seqlens,
                    causal=causal,
                    window_size=window_size,
                    softcap=softcap,
                    softmax_scale=softmax_scale,
                    sinks=sinks if use_sinks else None,
                    rotary_interleaved=rotary_interleaved,
                    scheduler_metadata=scheduler_metadata,
                    num_splits=num_splits,
                    return_softmax_lse=return_lse,
                )
                if return_lse:
                    out, lse, *rest = result
                else:
                    out = result
                # --- softmax_lse validation (regression guard for the empty /
                # mis-shaped LSE that the old chunkprefill path returned). The
                # kernel's LSE for sink cases is sink-exclusive while the
                # reference is sink-inclusive, so numeric LSE is only validated
                # for non-sink cases. lse_ref is reused from the out_ref call. ---
                if return_lse:
                    ref_lse_flat = rearrange(lse_ref, "b h s -> (b s) h")
                    if varlen_q:
                        ref_lse_flat = ref_lse_flat[indices_q]
                    ref_lse_hq = ref_lse_flat.transpose(0, 1).contiguous()
                    _check_softmax_lse(lse, nheads_q, ref_lse_hq.shape[1], ref_lse_hq)
                if varlen_q:
                    out = output_pad_fn(out)
                torch.xpu.synchronize()
                out = out.flatten()
                out_ref = out_ref.flatten()
                out_pt = out_pt.flatten()
                print(f"Output max diff: {(out - out_ref).abs().max().item()}")
                print(f"Output mean diff: {(out - out_ref).abs().mean().item()}")
                print(f"Pytorch max diff: {(out_pt - out_ref).abs().max().item()}")
                print(f"Pytorch mean diff: {(out_pt - out_ref).abs().mean().item()}")

                # Check that FlashAttention's numerical error is at most twice the numerical error
                # of a Pytorch implementation.
                if new_kv:
                    if page_size is None:
                        k_cache_select = (
                            k_cache.to(dtype_ref)
                            if not has_batch_idx
                            else k_cache.to(dtype_ref)[cache_batch_idx]
                        )
                        v_cache_select = (
                            v_cache.to(dtype_ref)
                            if not has_batch_idx
                            else v_cache.to(dtype_ref)[cache_batch_idx]
                        )
                    else:
                        k_cache_select = rearrange(
                            k_cache_paged.to(dtype_ref)[
                                (
                                    page_table
                                    if not has_batch_idx
                                    else page_table[cache_batch_idx]
                                ).flatten()
                            ],
                            "(b nblocks) block_size ... -> b (nblocks block_size) ...",
                            b=batch_size,
                        )[:, :seqlen_k].to(dtype_ref)
                        v_cache_select = rearrange(
                            v_cache_paged.to(dtype_ref)[
                                (
                                    page_table
                                    if not has_batch_idx
                                    else page_table[cache_batch_idx]
                                ).flatten()
                            ],
                            "(b nblocks) block_size ... -> b (nblocks block_size) ...",
                            b=batch_size,
                        )[:, :seqlen_k].to(dtype_ref)
                    k_cache_ref = k_cache_ref.to(dtype).to(dtype_ref)
                    v_cache_ref = v_cache_ref.to(dtype).to(dtype_ref)
                    if dtype is not torch.float8_e4m3fn:
                        assert torch.equal(v_cache_select, v_cache_ref)
                    else:
                        assert torch.allclose(
                            v_cache_select, v_cache_ref, rtol=1e-3, atol=1e-3
                        )
                    if rotary_dim == 0:
                        assert torch.equal(k_cache_select, k_cache_ref)
                    else:
                        if dtype is not torch.float8_e4m3fn:
                            assert torch.allclose(
                                k_cache_select, k_cache_ref, rtol=1e-3, atol=1e-3
                            )
                        else:
                            assert torch.allclose(
                                k_cache_select, k_cache_ref, rtol=1e-1, atol=1e-1
                            )
                mult = 4 if dtype == torch.float8_e4m3fn else 2
                assert (out - out_ref).abs().max().item() <= mult * (
                    out_pt - out_ref
                ).abs().max().item() + 1e-5
                mult_mean = 3 if dtype == torch.float8_e4m3fn else 1.5
                assert (out - out_ref).abs().mean().item() <= mult_mean * (
                    out_pt - out_ref
                ).abs().mean().item()


if EXTENDED_KVCACHE_TESTS:

    @pytest.mark.parametrize(
        (
            "batch_size,nheads_q,nheads_kv,seqlen_q,seqlen_k,cache_seqlen,d,"
            "page_size,causal,local,dtype_name"
        ),
        KVCACHE_CROSS_MATRIX_CASES,
    )
    def test_flash_attn_kvcache_cross_matrix(
        batch_size,
        nheads_q,
        nheads_kv,
        seqlen_q,
        seqlen_k,
        cache_seqlen,
        d,
        page_size,
        causal,
        local,
        dtype_name,
    ):
        dtype = {
            "bf16": torch.bfloat16,
            "fp16": torch.float16,
        }[dtype_name]
        test_flash_attn_kvcache(
            seqlen_q=seqlen_q,
            seqlen_k=seqlen_k,
            d=d,
            varlen_q=page_size is not None,
            has_batch_idx=False,
            has_leftpad=False,
            page_size=page_size,
            rotary_fraction=0.0,
            rotary_interleaved=False,
            has_rotary_seqlens=False,
            seqlen_new_eq_seqlen_q=True,
            causal=causal,
            local=local,
            softcap=0.0,
            use_sinks=False,
            new_kv=False,
            batch_size=batch_size,
            nheads_q=nheads_q,
            nheads_kv=nheads_kv,
            dtype=dtype,
            cache_seqlen=cache_seqlen,
        )


def _decode_kvcache_config_cases():
    dtypes = [torch.bfloat16, torch.float16] + (
        [torch.float8_e4m3fn] if not DISABLE_FP8 else []
    )
    softcaps = [0.0] + ([15.0] if not DISABLE_SOFTCAP else [])
    cases = []
    for (
        dtype,
        (nheads_q, nheads_kv),
        softcap,
        use_sinks,
        page_size,
        d,
        batch_size,
    ) in itertools.product(
        dtypes,
        [(16, 16), (16, 4), (16, 1), (8, 1)],
        softcaps,
        [True, False],
        [64, 128],
        [64, 80, 128, 256, 512],
        [1, 4],
    ):
        if not _is_supported_attention_case(d, True, dtype):
            continue
        if is_cri_device() and softcap > 0:
            continue
        if (nheads_q, nheads_kv) == (8, 1) and (
            batch_size != 1 or d != 512 or page_size != 64
        ):
            continue
        if use_sinks and d != 64:
            continue
        if softcap > 0.0 and (d not in (128, 256) or dtype == torch.float8_e4m3fn):
            continue
        cases.append(
            (dtype, nheads_q, nheads_kv, softcap, use_sinks, page_size, d, batch_size)
        )
    return cases


@pytest.mark.skipif(
    not is_fa3_supported(),
    reason="flash_attn at sgl-kernel is only supported on sm90 and above",
)
@pytest.mark.parametrize(
    "dtype,nheads_q,nheads_kv,softcap,use_sinks,page_size,d,batch_size",
    _decode_kvcache_config_cases(),
)
@pytest.mark.parametrize("new_kv", [False])
@pytest.mark.parametrize("causal", [False])
@pytest.mark.parametrize("local", [True, False])
@pytest.mark.parametrize("seqlen_new_eq_seqlen_q", [True])
@pytest.mark.parametrize("has_rotary_seqlens", [False])
@pytest.mark.parametrize(
    "rotary_interleaved", [False, True] if not DISABLE_APPENDKV else [False]
)
@pytest.mark.parametrize(
    "rotary_fraction",
    (
        [0.0, 0.5, 1.0]
        if (not DISABLE_APPENDKV) and (apply_rotary_emb is not None)
        else [0.0]
    ),
)
@pytest.mark.parametrize("has_leftpad", [False])
@pytest.mark.parametrize("has_batch_idx", [False])
@pytest.mark.parametrize("varlen_q", [True])
@pytest.mark.parametrize("seqlen_q", [1])
@pytest.mark.parametrize(
    "seqlen_k",
    [
        1,
        63,
        64,
        65,
        129,
        512,
        1024,
        4033,
        4096,
        4097,
        4608,
        5120,
        8192,
    ],
)
def test_flash_attn_decode_kvcache(
    batch_size,
    seqlen_q,
    seqlen_k,
    d,
    varlen_q,
    has_batch_idx,
    has_leftpad,
    page_size,
    rotary_fraction,
    rotary_interleaved,
    has_rotary_seqlens,
    seqlen_new_eq_seqlen_q,
    causal,
    local,
    softcap,
    use_sinks,
    new_kv,
    nheads_q,
    nheads_kv,
    dtype,
):
    from sgl_kernel.flash_attn import flash_attn_with_kvcache

    skip_unsupported_attention_case(d, page_size is not None, dtype)
    if is_cri_device() and softcap > 0:
        pytest.skip("Xe35 does not support softcap")
    if (nheads_q, nheads_kv) == (8, 1) and (
        batch_size != 1 or d != 512 or page_size != 64
    ):
        pytest.skip("Gemma4 Split-K coverage only targets B=1, D=512, page_size=64")
    if seqlen_q > seqlen_k and new_kv:
        pytest.skip("new_kv requires seqlen_q <= seqlen_k")
    if not new_kv and rotary_fraction > 0.0:
        pytest.skip("rotary_fraction > 0 requires new_kv")
    if rotary_fraction == 0.0 and has_rotary_seqlens:
        pytest.skip("has_rotary_seqlens requires rotary_fraction > 0")
    if nheads_kv > nheads_q:
        pytest.skip("Require nheads_kv <= nheads_q")
    # sink is only supported for head_size == 64
    if use_sinks and d != 64:
        pytest.skip("use_sinks is only supported when d == 64")
    # softcap is only compiled on the non-fp8 path at head_dim 128/256
    if softcap > 0.0 and (d not in (128, 256) or dtype == torch.float8_e4m3fn):
        pytest.skip("softcap is only compiled for head_dim 128/256 on the non-fp8 path")
    # set seed
    torch.random.manual_seed(0)
    batch_size_cache = batch_size if not has_batch_idx else batch_size * 2
    assert nheads_q % nheads_kv == 0

    if seqlen_k <= seqlen_q:
        seqlen_k += seqlen_q
    # rotary_dim must be a multiple of 16, and must be <= d
    rotary_dim = math.floor(int(rotary_fraction * d) / 16) * 16
    dtype_ref = torch.bfloat16 if dtype == torch.float8_e4m3fn else dtype
    dv_vals = [128, d] if d > 128 and d <= 192 else ([256, 512, d] if d <= 64 else [d])
    if use_sinks:
        sinks = torch.randn(nheads_q, device=device, dtype=dtype_ref)
    if dtype == torch.float8_e4m3fn or not is_hopper():
        # for fp8 and ampere arch, we not support v head dim != qk head dim
        dv_vals = [d]
    for dv in dv_vals:
        has_qv = d == 64 and dv >= 256
        softmax_scale = 1.0 / math.sqrt(d if has_qv is None else d + dv)
        q = (
            torch.randn(
                batch_size, seqlen_q, nheads_q, d, device=device, dtype=dtype_ref
            )
            .to(dtype)
            .to(dtype_ref)
        )
        if has_qv:
            qv = (
                torch.randn(
                    batch_size, seqlen_q, nheads_q, dv, device=device, dtype=dtype_ref
                )
                .to(dtype)
                .to(dtype_ref)
            )
        else:
            qv = None
        if varlen_q:
            query_padding_mask = generate_random_padding_mask(
                seqlen_q, batch_size, device, mode="random"
            )
            q_unpad, indices_q, cu_seqlens_q, max_seqlen_q, *rest = unpad_input(
                q, query_padding_mask
            )
            output_pad_fn = lambda output_unpad: pad_input(
                output_unpad, indices_q, batch_size, seqlen_q
            )
            qv_unpad = (
                rearrange(qv, "b s ... -> (b s) ...")[indices_q] if has_qv else None
            )
        else:
            query_padding_mask = None
            q_unpad = q
            qv_unpad = qv
            cu_seqlens_q, max_seqlen_q = None, None
        # Put window_size after QKV randn so that window_size changes from test to test
        window_size = (-1, -1) if not local else torch.randint(0, seqlen_k, (2,))

        seqlen_new = (
            seqlen_q
            if seqlen_new_eq_seqlen_q
            else torch.randint(1, seqlen_q + 1, (1,)).item()
        )
        cu_seqlens_k_new = None
        key_new_padding_mask = None
        max_seqlen_k = seqlen_k
        if new_kv:
            k = (
                torch.randn(
                    batch_size, seqlen_new, nheads_kv, d, device=device, dtype=dtype_ref
                )
                .to(dtype)
                .to(dtype_ref)
            )
            v = (
                torch.randn(
                    batch_size,
                    seqlen_new,
                    nheads_kv,
                    dv,
                    device=device,
                    dtype=dtype_ref,
                )
                .to(dtype)
                .to(dtype_ref)
            )
            if varlen_q:  # k & v are also varlen
                key_new_padding_mask = generate_random_padding_mask(
                    seqlen_new, batch_size, device, mode="random"
                )
                k_unpad, indices_k, cu_seqlens_k_new, *rest = unpad_input(
                    k, key_new_padding_mask
                )
                v_unpad, *rest = unpad_input(v, key_new_padding_mask)
            else:
                k_unpad, v_unpad = k, v
        else:
            k, v, k_unpad, v_unpad = None, None, None, None
        if page_size is None:
            k_cache = (
                torch.randn(
                    batch_size_cache,
                    seqlen_k,
                    nheads_kv,
                    d,
                    device=device,
                    dtype=dtype_ref,
                )
                .to(dtype)
                .to(dtype_ref)
            )
            v_cache = (
                torch.randn(
                    batch_size_cache,
                    seqlen_k,
                    nheads_kv,
                    dv,
                    device=device,
                    dtype=dtype_ref,
                )
                .to(dtype)
                .to(dtype_ref)
            )
            page_table = None
        else:
            (
                k_cache,
                v_cache,
                page_table,
                k_cache_paged,
                v_cache_paged,
                num_blocks,
            ) = _generate_block_kvcache(
                seqlen_k,
                page_size,
                batch_size_cache,
                nheads_kv,
                d,
                dv,
                device,
                dtype,
                dtype_ref,
            )
        cache_seqlens = torch.randint(
            seqlen_q,
            # If we don't use seqlen_q in the case of causal and rotary, cos/sin won't be long enough
            seqlen_k + 1,
            (batch_size,),
            dtype=torch.int32,
            device=device,
        )
        if has_leftpad:
            cache_leftpad = torch.cat(
                [
                    (
                        torch.randint(
                            0,
                            cache_seqlens[i].item(),
                            (1,),
                            dtype=torch.int32,
                            device=device,
                        )
                        if cache_seqlens[i].item() > 0
                        else torch.zeros(1, dtype=torch.int32, device=device)
                    )
                    for i in range(batch_size)
                ]
            )
        else:
            cache_leftpad = None
        if has_batch_idx:
            cache_batch_idx = torch.randperm(
                batch_size_cache, dtype=torch.int32, device=device
            )[:batch_size]
        else:
            cache_batch_idx = None
        arange = rearrange(torch.arange(seqlen_k, device=device), "s -> 1 s")
        cache_seqlens_expanded = rearrange(cache_seqlens, "b -> b 1")
        if not new_kv:
            key_padding_mask = arange < cache_seqlens_expanded
        else:
            k_new_seqlens = (
                key_new_padding_mask.sum(-1, keepdims=True) if varlen_q else seqlen_new
            )
            key_padding_mask = arange < cache_seqlens_expanded + k_new_seqlens
        if has_leftpad:
            key_padding_mask = torch.logical_and(
                key_padding_mask,
                arange >= cache_leftpad.unsqueeze(-1).expand(-1, seqlen_k),
            )
        rotary_seqlens = (
            None
            if is_cri_device() and rotary_dim == 0
            else (cache_seqlens if not has_rotary_seqlens else cache_seqlens // 2)
        )
        if rotary_dim > 0:
            angle = (
                torch.rand(
                    seqlen_k if page_size is None else num_blocks * page_size,
                    rotary_dim // 2,
                    device=device,
                )
                * 2
                * math.pi
            )
            cos = torch.cos(angle).to(dtype=dtype_ref).to(dtype).to(dtype_ref)
            sin = torch.sin(angle).to(dtype=dtype_ref).to(dtype).to(dtype_ref)
            if causal or local:
                q_ro = apply_rotary_emb(
                    q,
                    cos,
                    sin,
                    seqlen_offsets=rotary_seqlens,
                    interleaved=rotary_interleaved,
                )
            else:
                q_ro = rearrange(
                    apply_rotary_emb(
                        rearrange(q, "b s h d -> b 1 (s h) d"),
                        cos,
                        sin,
                        seqlen_offsets=rotary_seqlens,
                        interleaved=rotary_interleaved,
                    ),
                    "b 1 (s h) d -> b s h d",
                    s=seqlen_q,
                )
            k_ro = apply_rotary_emb(
                k,
                cos,
                sin,
                seqlen_offsets=rotary_seqlens,
                interleaved=rotary_interleaved,
            )
        else:
            cos, sin = None, None
            q_ro, k_ro = q, k
        k_cache_ref = (
            k_cache if not has_batch_idx else k_cache[cache_batch_idx]
        ).clone()
        v_cache_ref = (
            v_cache if not has_batch_idx else v_cache[cache_batch_idx]
        ).clone()
        if new_kv:
            update_mask = torch.logical_and(
                cache_seqlens_expanded <= arange,
                arange < cache_seqlens_expanded + k_new_seqlens,
            )
            k_to_update = rearrange(k_ro, "b s ... -> (b s) ...")
            v_to_update = rearrange(v, "b s ... -> (b s) ...")
            if varlen_q:
                k_to_update = k_to_update[indices_k]
                v_to_update = v_to_update[indices_k]
            k_cache_ref[update_mask] = k_to_update
            v_cache_ref[update_mask] = v_to_update
        k_cache_rep = repeat(
            k_cache_ref, "b s h d -> b s (h g) d", g=nheads_q // nheads_kv
        )
        v_cache_rep = repeat(
            v_cache_ref, "b s h d -> b s (h g) d", g=nheads_q // nheads_kv
        )
        out_ref, _, lse_ref = attention_ref(
            q_ro,
            k_cache_rep,
            v_cache_rep,
            softmax_scale,
            sinks if use_sinks else None,
            query_padding_mask,
            key_padding_mask,
            causal=causal,
            qv=qv,
            window_size=window_size,
            softcap=softcap,
            key_leftpad=cache_leftpad,
            return_lse=True,
        )
        out_pt, _ = attention_ref(
            q_ro,
            k_cache_rep,
            v_cache_rep,
            softmax_scale,
            sinks if use_sinks else None,
            query_padding_mask,
            key_padding_mask,
            causal=causal,
            qv=qv,
            window_size=window_size,
            softcap=softcap,
            upcast=False,
            reorder_ops=True,
            key_leftpad=cache_leftpad,
            intermediate_dtype=dtype if dtype == torch.float8_e4m3fn else None,
        )
        q = q.to(dtype)
        q_unpad = q_unpad.to(dtype) if varlen_q else None
        k_cache = k_cache.to(dtype)
        v_cache = v_cache.to(dtype)
        k_cache_paged = k_cache_paged.to(dtype) if page_size is not None else None
        v_cache_paged = v_cache_paged.to(dtype) if page_size is not None else None
        k = k.to(dtype) if k is not None else None
        v = v.to(dtype) if v is not None else None
        k_unpad = k_unpad.to(dtype) if k_unpad is not None else None
        v_unpad = v_unpad.to(dtype) if v_unpad is not None else None
        qv = qv.to(dtype) if qv is not None else None
        qv_unpad = qv_unpad.to(dtype) if (varlen_q and qv is not None) else None
        cos = cos.to(dtype) if cos is not None else None
        sin = sin.to(dtype) if sin is not None else None
        k_cache_saved = k_cache.clone() if page_size is None else k_cache_paged.clone()
        v_cache_saved = v_cache.clone() if page_size is None else v_cache_paged.clone()
        num_splits_vals = (
            [1, 0]
            if batch_size == 1
            and nheads_q == 8
            and nheads_kv == 1
            and d == 512
            and page_size == 64
            else [1]
        )
        precompute_metadata_vals = [False]
        for num_splits, precompute_metadata in itertools.product(
            num_splits_vals, precompute_metadata_vals
        ):
            scheduler_metadata = None
            # Repeat to test metadata reuse
            for _ in range(1 if not precompute_metadata else 2):
                if page_size is None:
                    k_cache.copy_(k_cache_saved)
                    v_cache.copy_(v_cache_saved)
                else:
                    k_cache_paged.copy_(k_cache_saved)
                    v_cache_paged.copy_(v_cache_saved)
                # softmax_lse is supported alongside causal / local masking; it
                # is only unavailable with sink logits (no LSE kernel
                # instantiation exists for the sink path).
                return_lse = not use_sinks and not is_cri_device()
                result = flash_attn_with_kvcache(
                    q if not varlen_q else q_unpad,
                    k_cache if page_size is None else k_cache_paged,
                    v_cache if page_size is None else v_cache_paged,
                    k if not new_kv or not varlen_q else k_unpad,
                    v if not new_kv or not varlen_q else v_unpad,
                    qv=qv if not varlen_q else qv_unpad,
                    rotary_cos=cos,
                    rotary_sin=sin,
                    cache_seqlens=cache_seqlens,
                    cache_batch_idx=cache_batch_idx,
                    cache_leftpad=cache_leftpad,
                    page_table=page_table,
                    cu_seqlens_q=cu_seqlens_q,
                    cu_seqlens_k_new=cu_seqlens_k_new,
                    max_seqlen_q=max_seqlen_q,
                    max_seqlen_k=max_seqlen_k,
                    rotary_seqlens=rotary_seqlens,
                    causal=causal,
                    window_size=window_size,
                    softcap=softcap,
                    softmax_scale=softmax_scale,
                    sinks=sinks if use_sinks else None,
                    rotary_interleaved=rotary_interleaved,
                    scheduler_metadata=scheduler_metadata,
                    num_splits=num_splits,
                    return_softmax_lse=return_lse,
                )
                if return_lse:
                    out, lse, *rest = result
                else:
                    out = result
                # --- softmax_lse validation (regression guard for the empty /
                # mis-shaped LSE that the old chunkprefill path returned). The
                # kernel's LSE for sink cases is sink-exclusive while the
                # reference is sink-inclusive, so numeric LSE is only validated
                # for non-sink cases. lse_ref is reused from the out_ref call. ---
                if return_lse:
                    ref_lse_flat = rearrange(lse_ref, "b h s -> (b s) h")
                    if varlen_q:
                        ref_lse_flat = ref_lse_flat[indices_q]
                    ref_lse_hq = ref_lse_flat.transpose(0, 1).contiguous()
                    _check_softmax_lse(lse, nheads_q, ref_lse_hq.shape[1], ref_lse_hq)
                if varlen_q:
                    out = output_pad_fn(out)
                torch.xpu.synchronize()
                out = out.flatten()
                out_ref = out_ref.flatten()
                out_pt = out_pt.flatten()
                print(f"Output max diff: {(out - out_ref).abs().max().item()}")
                print(f"Output mean diff: {(out - out_ref).abs().mean().item()}")
                print(f"Pytorch max diff: {(out_pt - out_ref).abs().max().item()}")
                print(f"Pytorch mean diff: {(out_pt - out_ref).abs().mean().item()}")

                # Check that FlashAttention's numerical error is at most twice the numerical error
                # of a Pytorch implementation.
                if new_kv:
                    if page_size is None:
                        k_cache_select = (
                            k_cache.to(dtype_ref)
                            if not has_batch_idx
                            else k_cache.to(dtype_ref)[cache_batch_idx]
                        )
                        v_cache_select = (
                            v_cache.to(dtype_ref)
                            if not has_batch_idx
                            else v_cache.to(dtype_ref)[cache_batch_idx]
                        )
                    else:
                        k_cache_select = rearrange(
                            k_cache_paged.to(dtype_ref)[
                                (
                                    page_table
                                    if not has_batch_idx
                                    else page_table[cache_batch_idx]
                                ).flatten()
                            ],
                            "(b nblocks) block_size ... -> b (nblocks block_size) ...",
                            b=batch_size,
                        )[:, :seqlen_k].to(dtype_ref)
                        v_cache_select = rearrange(
                            v_cache_paged.to(dtype_ref)[
                                (
                                    page_table
                                    if not has_batch_idx
                                    else page_table[cache_batch_idx]
                                ).flatten()
                            ],
                            "(b nblocks) block_size ... -> b (nblocks block_size) ...",
                            b=batch_size,
                        )[:, :seqlen_k].to(dtype_ref)
                    k_cache_ref = k_cache_ref.to(dtype).to(dtype_ref)
                    v_cache_ref = v_cache_ref.to(dtype).to(dtype_ref)
                    if dtype is not torch.float8_e4m3fn:
                        assert torch.equal(v_cache_select, v_cache_ref)
                    else:
                        assert torch.allclose(
                            v_cache_select, v_cache_ref, rtol=1e-3, atol=1e-3
                        )
                    if rotary_dim == 0:
                        assert torch.equal(k_cache_select, k_cache_ref)
                    else:
                        if dtype is not torch.float8_e4m3fn:
                            assert torch.allclose(
                                k_cache_select, k_cache_ref, rtol=1e-3, atol=1e-3
                            )
                        else:
                            assert torch.allclose(
                                k_cache_select, k_cache_ref, rtol=1e-1, atol=1e-1
                            )
                mult = 4 if dtype == torch.float8_e4m3fn else 2
                assert (out - out_ref).abs().max().item() <= mult * (
                    out_pt - out_ref
                ).abs().max().item() + 1e-5
                mult_mean = 3 if dtype == torch.float8_e4m3fn else 1.5
                assert (out - out_ref).abs().mean().item() <= mult_mean * (
                    out_pt - out_ref
                ).abs().mean().item()
    torch.xpu.empty_cache()


@pytest.mark.skipif(
    not torch.xpu.is_available(),
    reason="soft-cap head-dim gating is an XPU (sgl-kernel-xpu) feature",
)
@pytest.mark.skipif(DISABLE_SOFTCAP, reason="soft-cap disabled")
@pytest.mark.skipif(is_cri_device(), reason="Xe35 does not support softcap")
def test_softcap_unsupported_head_dim_rejected():
    """Soft-cap is only compiled for head_dim 128/256; other head dims must reject
    softcap>0 with a clear error instead of silently dropping the cap."""
    from sgl_kernel.flash_attn import flash_attn_varlen_func

    torch.manual_seed(0)
    d = 64  # outside the compiled soft-cap set {128, 256}
    seqlen, nheads = 64, 8
    q = torch.randn(seqlen, nheads, d, device=device, dtype=torch.bfloat16)
    k = torch.randn(seqlen, nheads, d, device=device, dtype=torch.bfloat16)
    v = torch.randn(seqlen, nheads, d, device=device, dtype=torch.bfloat16)
    cu_seqlens = torch.tensor([0, seqlen], device=device, dtype=torch.int32)
    with pytest.raises(Exception, match="head_dim 128 and 256"):
        flash_attn_varlen_func(
            q, k, v, cu_seqlens, cu_seqlens, seqlen, seqlen, causal=True, softcap=50.0
        )
        torch.xpu.synchronize()


@pytest.mark.skipif(
    not torch.xpu.is_available(),
    reason="fp8 KV cache attention is an XPU (sgl-kernel-xpu) feature",
)
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("softcap", [0.0] + ([15.0] if not DISABLE_SOFTCAP else []))
@pytest.mark.parametrize("q_dtype", [torch.bfloat16])
@pytest.mark.parametrize("fp8_dtype", [torch.float8_e4m3fn, torch.float8_e5m2])
@pytest.mark.parametrize("nheads_q,nheads_kv", [(8, 8), (8, 2)])
@pytest.mark.parametrize("d", [128, 256])
@pytest.mark.parametrize("page_size", [64, 128])
@pytest.mark.parametrize("seqlen_q", [1, 32, 64])
@pytest.mark.parametrize("seqlen_k", [256, 512])
@pytest.mark.parametrize("descale_layout", ["scalar", "expanded"])
@pytest.mark.parametrize("batch_size", [3])
def test_flash_attn_fp8_kvcache(
    batch_size,
    seqlen_k,
    seqlen_q,
    page_size,
    d,
    nheads_q,
    nheads_kv,
    fp8_dtype,
    q_dtype,
    causal,
    softcap,
    descale_layout,
    cache_seqlen=None,
):
    """Attention with an fp8 (e4m3 or e5m2) paged KV cache.

    Q is bf16 while the K/V cache is stored in fp8 (float8_e4m3fn or
    float8_e5m2) and dequantized inside the kernel using a single per-tensor
    k_descale / v_descale scalar. The result is compared against a dequantized
    fp32 reference. seqlen_q == 1 exercises the decode kernel; seqlen_q > 1
    exercises the (chunk)prefill kernel.
    """
    from sgl_kernel.flash_attn import flash_attn_with_kvcache

    if is_cri_device():
        pytest.skip("Xe35 requires full-QKV FP8 rather than BF16-Q/FP8-KV")
    if seqlen_k % page_size != 0:
        pytest.skip("page_size must divide seqlen_k")
    assert nheads_q % nheads_kv == 0

    torch.manual_seed(0)
    softmax_scale = d**-0.5
    # Largest finite magnitude representable by each fp8 format.
    fp8_max = 448.0 if fp8_dtype == torch.float8_e4m3fn else 57344.0

    # Reference (fp32) K/V, then per-tensor quantize to fp8.
    k_ref_f = torch.randn(batch_size, seqlen_k, nheads_kv, d, device=device)
    v_ref_f = torch.randn(batch_size, seqlen_k, nheads_kv, d, device=device)
    k_descale_val = k_ref_f.abs().max().item() / fp8_max
    v_descale_val = v_ref_f.abs().max().item() / fp8_max

    k_cache = (k_ref_f / k_descale_val).to(fp8_dtype)
    v_cache = (v_ref_f / v_descale_val).to(fp8_dtype)

    # The kernel consumes one float for the whole K/V cache. Cover both a true
    # scalar tensor and a single-element view expanded to (batch, h_kv).
    k_descale_scalar = torch.tensor([k_descale_val], dtype=torch.float32, device=device)
    v_descale_scalar = torch.tensor([v_descale_val], dtype=torch.float32, device=device)
    if descale_layout == "scalar":
        k_descale = k_descale_scalar
        v_descale = v_descale_scalar
    else:
        k_descale = k_descale_scalar.expand(batch_size, nheads_kv)
        v_descale = v_descale_scalar.expand(batch_size, nheads_kv)

    # attention_ref applies the descale per (b, h_kv); broadcast the scalar.
    k_descale_ref = k_descale_scalar.expand(batch_size, nheads_kv).contiguous()
    v_descale_ref = v_descale_scalar.expand(batch_size, nheads_kv).contiguous()

    # Build a paged KV cache: one contiguous run of blocks per sequence.
    num_blocks_per_seq = seqlen_k // page_size
    k_cache_paged = k_cache.reshape(
        batch_size * num_blocks_per_seq, page_size, nheads_kv, d
    )
    v_cache_paged = v_cache.reshape(
        batch_size * num_blocks_per_seq, page_size, nheads_kv, d
    )
    page_table = torch.arange(
        batch_size * num_blocks_per_seq, dtype=torch.int32, device=device
    ).reshape(batch_size, num_blocks_per_seq)

    if cache_seqlen is None:
        cache_seqlen = seqlen_k
    assert seqlen_q <= cache_seqlen <= seqlen_k
    cache_seqlens = torch.full(
        (batch_size,), cache_seqlen, dtype=torch.int32, device=device
    )

    q = torch.randn(batch_size, seqlen_q, nheads_q, d, device=device, dtype=q_dtype)

    # The fp8 KV-cache kernels have no LSE instantiation, so softmax_lse cannot
    # be requested here (the kernel rejects it rather than returning garbage).
    # fp8 KV path compiles no softcap variant; softcap>0 must be rejected, not
    # silently dropped.
    if softcap > 0.0:
        with pytest.raises(Exception, match="fp8 KV cache"):
            flash_attn_with_kvcache(
                q,
                k_cache_paged,
                v_cache_paged,
                cache_seqlens=cache_seqlens,
                page_table=page_table,
                k_descale=k_descale,
                v_descale=v_descale,
                softmax_scale=softmax_scale,
                causal=causal,
                softcap=softcap,
            )
            torch.xpu.synchronize()
        return

    out = flash_attn_with_kvcache(
        q,
        k_cache_paged,
        v_cache_paged,
        cache_seqlens=cache_seqlens,
        page_table=page_table,
        k_descale=k_descale,
        v_descale=v_descale,
        softmax_scale=softmax_scale,
        causal=causal,
        softcap=softcap,
    )
    out = out.reshape(batch_size, seqlen_q, nheads_q, d)
    torch.xpu.synchronize()

    # Dequantized fp32 reference. attention_ref applies k_descale/v_descale to the
    # fp8 cache internally (k.float() * descale), matching the kernel math.
    out_ref, _ = attention_ref(
        q,
        k_cache,
        v_cache,
        softmax_scale,
        key_padding_mask=(
            rearrange(torch.arange(seqlen_k, device=device), "s -> 1 s")
            < rearrange(cache_seqlens, "b -> b 1")
        ),
        causal=causal,
        softcap=softcap,
        k_descale=k_descale_ref,
        v_descale=v_descale_ref,
        upcast=True,
    )

    out = out.float()
    out_ref = out_ref.float()
    max_diff = (out - out_ref).abs().max().item()
    mean_diff = (out - out_ref).abs().mean().item()
    print(
        f"fp8 kvcache (dtype={fp8_dtype}, seqlen_q={seqlen_q}, descale_layout={descale_layout}) max diff: {max_diff}"
    )
    print(
        f"fp8 kvcache (dtype={fp8_dtype}, seqlen_q={seqlen_q}, descale_layout={descale_layout}) mean diff: {mean_diff}"
    )
    # e5m2 has fewer mantissa bits (2 vs 3) than e4m3, so allow larger error.
    if fp8_dtype == torch.float8_e5m2:
        assert max_diff <= 4e-1
        assert mean_diff <= 8e-2
    else:
        assert max_diff <= 1e-1
        assert mean_diff <= 2e-2


if EXTENDED_KVCACHE_TESTS:

    @pytest.mark.parametrize(
        (
            "batch_size,nheads_q,nheads_kv,seqlen_q,seqlen_k,cache_seqlen,d,"
            "page_size,causal,dtype_name,"
            "descale_layout"
        ),
        FP8_KVCACHE_CROSS_MATRIX_CASES,
    )
    def test_flash_attn_fp8_kvcache_cross_matrix(
        batch_size,
        nheads_q,
        nheads_kv,
        seqlen_q,
        seqlen_k,
        cache_seqlen,
        d,
        page_size,
        causal,
        dtype_name,
        descale_layout,
    ):
        fp8_dtype = {
            "e4m3": torch.float8_e4m3fn,
            "e5m2": torch.float8_e5m2,
        }[dtype_name]
        test_flash_attn_fp8_kvcache(
            batch_size=batch_size,
            seqlen_k=seqlen_k,
            seqlen_q=seqlen_q,
            page_size=page_size,
            d=d,
            nheads_q=nheads_q,
            nheads_kv=nheads_kv,
            fp8_dtype=fp8_dtype,
            q_dtype=torch.bfloat16,
            causal=causal,
            softcap=0.0,
            descale_layout=descale_layout,
            cache_seqlen=cache_seqlen,
        )


def _generate_block_kvcache(
    seqlen_k, page_size, batch_size, nheads_k, d, dv, device, dtype, dtype_ref
):
    num_blocks = math.ceil(seqlen_k / page_size) * batch_size
    k_cache_paged = (
        torch.randn(num_blocks, page_size, nheads_k, d, device=device, dtype=dtype_ref)
        .to(dtype)
        .to(dtype_ref)
    )
    v_cache_paged = (
        torch.randn(num_blocks, page_size, nheads_k, dv, device=device, dtype=dtype_ref)
        .to(dtype)
        .to(dtype_ref)
    )
    page_table = rearrange(
        torch.randperm(num_blocks, dtype=torch.int32, device=device),
        "(b nblocks) -> b nblocks",
        b=batch_size,
    )
    k_cache = rearrange(
        k_cache_paged[page_table.flatten()],
        "(b nblocks) block_size ... -> b (nblocks block_size) ...",
        b=batch_size,
    )[:, :seqlen_k]
    v_cache = rearrange(
        v_cache_paged[page_table.flatten()],
        "(b nblocks) block_size ... -> b (nblocks block_size) ...",
        b=batch_size,
    )[:, :seqlen_k]
    return k_cache, v_cache, page_table, k_cache_paged, v_cache_paged, num_blocks


def _varlen_dtype_dim_cases():
    dtypes = [torch.bfloat16, torch.float16] + (
        [torch.float8_e4m3fn] if not DISABLE_FP8 else []
    )
    softcaps = [0.0] + ([15.0] if not DISABLE_SOFTCAP else [])
    cases = []
    for dtype, d, softcap in itertools.product(
        dtypes, [72, 80, 96, 128, 192, 256, 512], softcaps
    ):
        if not _is_supported_attention_case(d, False, dtype):
            continue
        if is_cri_device() and softcap > 0:
            continue
        if softcap > 0.0 and (d not in (128, 256) or dtype == torch.float8_e4m3fn):
            continue
        cases.append((dtype, d, softcap))
    return cases


@pytest.mark.skipif(
    not is_fa3_supported(),
    reason="flash_attn at sgl-kernel is only supported on sm90 and above",
)
@pytest.mark.parametrize("dtype,d,softcap", _varlen_dtype_dim_cases())
@pytest.mark.parametrize("nheads_q,nheads_kv", [(16, 16), (16, 4), (16, 1)])
@pytest.mark.parametrize("has_qv", [False])
@pytest.mark.parametrize("deterministic", [False])
@pytest.mark.parametrize(
    "causal,local",
    [
        (causal, local)
        for causal, local in [(False, True), (False, False), (True, False)]
        if not (is_cri_device() and causal)
    ],
)
@pytest.mark.parametrize("add_unused_qkv", [False])
@pytest.mark.parametrize(
    "seqlen_q,seqlen_k",
    [
        (1, 1),
        (1, 3),
        (2, 1),
        (511, 1),
        (3, 513),
        (64, 128),
        (128, 128),
        (256, 256),
        (113, 203),
        (128, 217),
        (113, 211),
        (108, 256),
        (256, 512),
        (307, 256),
        (640, 128),
        (512, 256),
        (1024, 1024),
        (1023, 1024),
        (1024, 1023),
        (2048, 2048),
    ],
)
def test_flash_attn_varlen_output(
    seqlen_q,
    seqlen_k,
    d,
    add_unused_qkv,
    causal,
    local,
    softcap,
    deterministic,
    has_qv,
    nheads_q,
    nheads_kv,
    dtype,
):
    from sgl_kernel.flash_attn import flash_attn_varlen_func

    skip_unsupported_attention_case(d, False, dtype)
    if is_cri_device() and causal:
        pytest.skip("Xe35 non-paged batched causal varlen is not supported")
    if is_cri_device() and (softcap > 0 or has_qv or add_unused_qkv):
        pytest.skip("Xe35 does not support softcap, QV, or unused QKV rows")
    # set seed
    torch.random.manual_seed(seqlen_q + seqlen_k + d + int(causal) * 2 + int(local))
    batch_size = 9 if seqlen_q <= 1024 else 2
    if nheads_kv > nheads_q:
        pytest.skip("Require nheads_kv <= nheads_q")
    assert nheads_q % nheads_kv == 0
    # softcap is only compiled on the non-fp8 path at head_dim 128/256
    if softcap > 0.0 and (d not in (128, 256) or dtype == torch.float8_e4m3fn):
        pytest.skip("softcap is only compiled for head_dim 128/256 on the non-fp8 path")

    dtype_ref = torch.bfloat16 if dtype == torch.float8_e4m3fn else dtype
    dv_vals = [128, d] if d > 128 and d <= 192 else ([256, 512, d] if d <= 64 else [d])
    sinks = None
    if dtype == torch.float8_e4m3fn:
        dv_vals = [d]
    for dv in dv_vals:
        if is_cri_device() and dv != d:
            continue
        softmax_scale = 1.0 / math.sqrt(d if not has_qv else d + dv)
        q_ref = torch.randn(
            batch_size, seqlen_q, nheads_q, d, device=device, dtype=dtype_ref
        )
        if softcap > 0.0:
            # Ensure the values of qk are at least within softcap range.
            q_ref = (q_ref * softcap / 4).detach().requires_grad_()
        q_ref = q_ref.to(dtype).to(dtype_ref).requires_grad_()
        k_ref = (
            torch.randn(
                batch_size, seqlen_k, nheads_kv, d, device=device, dtype=dtype_ref
            )
            .to(dtype)
            .to(dtype_ref)
            .requires_grad_()
        )
        v_ref = (
            torch.randn(
                batch_size, seqlen_k, nheads_kv, dv, device=device, dtype=dtype_ref
            )
            .to(dtype)
            .to(dtype_ref)
            .requires_grad_()
        )
        if has_qv:
            qv_ref = (
                torch.randn(
                    batch_size, seqlen_q, nheads_q, dv, device=device, dtype=dtype_ref
                )
                .to(dtype)
                .to(dtype_ref)
            )
        else:
            qv_ref = None
        # Put window_size after QKV randn so that window_size changes from test to test
        window_size = (-1, -1) if not local else torch.randint(0, seqlen_k, (2,))
        if dtype == torch.float8_e4m3fn:
            q_descale, k_descale, v_descale = [
                torch.rand(batch_size, nheads_kv, device=device, dtype=torch.float32)
                * 2
                for _ in range(3)
            ]
        else:
            q_descale, k_descale, v_descale = None, None, None
        q, k, v = [x.detach().requires_grad_() for x in (q_ref, k_ref, v_ref)]
        qv = qv_ref.detach() if has_qv else None
        query_padding_mask = generate_random_padding_mask(
            seqlen_q, batch_size, device, mode="random", zero_lengths=False
        )
        key_padding_mask = generate_random_padding_mask(
            seqlen_k, batch_size, device, mode="random", zero_lengths=False
        )

        def _gen_unused_masks(padding_mask, add_unused, max_seq_len, bs, device):
            if add_unused:
                another_mask = generate_random_padding_mask(max_seq_len, bs, device)
                attn_mask = torch.logical_and(padding_mask, another_mask)
                unused_mask = torch.logical_xor(
                    torch.logical_or(padding_mask, another_mask), attn_mask
                )
            else:
                attn_mask = padding_mask
                unused_mask = None
            return attn_mask, unused_mask

        query_padding_mask, query_unused_mask = _gen_unused_masks(
            query_padding_mask, add_unused_qkv, seqlen_q, batch_size, q.device
        )
        key_padding_mask, key_unused_mask = _gen_unused_masks(
            key_padding_mask, add_unused_qkv, seqlen_k, batch_size, k.device
        )

        (
            q_unpad,
            k_unpad,
            v_unpad,
            cu_seqlens_q,
            cu_seqlens_k,
            seqused_q,
            seqused_k,
            max_seqlen_q,
            max_seqlen_k,
            q,
            k,
            v,
            output_pad_fn,
            dq_pad_fn,
            dk_pad_fn,
        ) = generate_qkv(
            q,
            k,
            v,
            query_padding_mask,
            key_padding_mask,
            kvpacked=False,
            query_unused_mask=query_unused_mask,
            key_unused_mask=key_unused_mask,
        )
        q_unpad, k_unpad, v_unpad = [
            x.detach().to(dtype).requires_grad_() for x in (q_unpad, k_unpad, v_unpad)
        ]
        out_ref, _, lse_ref = attention_ref(
            q_ref,
            k_ref,
            v_ref,
            softmax_scale,
            sinks,
            query_padding_mask=query_padding_mask,
            key_padding_mask=key_padding_mask,
            causal=causal,
            qv=qv_ref,
            q_descale=q_descale,
            k_descale=k_descale,
            v_descale=v_descale,
            window_size=window_size,
            softcap=softcap,
            return_lse=True,
        )
        out_pt, _ = attention_ref(
            q_ref,
            k_ref,
            v_ref,
            softmax_scale,
            sinks,
            query_padding_mask=query_padding_mask,
            key_padding_mask=key_padding_mask,
            causal=causal,
            qv=qv_ref,
            q_descale=q_descale,
            k_descale=k_descale,
            v_descale=v_descale,
            window_size=window_size,
            softcap=softcap,
            upcast=False,
            reorder_ops=True,
            intermediate_dtype=dtype if dtype == torch.float8_e4m3fn else None,
        )

        print(f"Pytorch max diff: {(out_pt - out_ref).abs().max().item()}")
        print(f"Pytorch mean diff: {(out_pt - out_ref).abs().mean().item()}")

        if query_unused_mask is not None:
            q_zero_masking = rearrange(query_unused_mask, "b s -> b s 1 1")

        # Numerical error if we just do any arithmetic on out_ref
        fwd_atol = 2 * (out_ref + 0.3 - 0.3 - out_ref).abs().max().item()
        rtol = 2 if softcap == 0.0 else 3

        # softmax_lse is supported alongside causal / local masking on the
        # non-paged prefill path; it is only unavailable with sink logits (none
        # here) or an fp8 KV cache.
        return_lse = dtype != torch.float8_e4m3fn and not is_cri_device()
        # Reference LSE in the unpadded (nheads, total_q) layout the kernel
        # writes. unpad_input selects the used (+ unused) query rows in flattened
        # (b s) order, so mirror that indexing here.
        ref_lse_hq = None
        if return_lse and query_unused_mask is None:
            indices_q = torch.nonzero(
                query_padding_mask.flatten(), as_tuple=False
            ).flatten()
            ref_lse_hq = (
                rearrange(lse_ref, "b h s -> (b s) h")[indices_q]
                .transpose(0, 1)
                .contiguous()
            )

        pack_gqa_vals = [False, True] if not DISABLE_PACKGQA else [False]
        num_splits_vals = [1, 3] if not DISABLE_SPLIT else [1]
        for pack_gqa, num_splits in itertools.product(pack_gqa_vals, num_splits_vals):
            result = flash_attn_varlen_func(
                q_unpad,
                k_unpad,
                v_unpad,
                cu_seqlens_q,
                cu_seqlens_k,
                max_seqlen_q,
                max_seqlen_k,
                qv=qv,
                # Without unused rows seqused equals the cu_seqlens lengths; Xe35 rejects seqused.
                seqused_q=seqused_q if add_unused_qkv else None,
                seqused_k=seqused_k if add_unused_qkv else None,
                causal=causal,
                q_descale=q_descale,
                k_descale=k_descale,
                v_descale=v_descale,
                window_size=window_size,
                softmax_scale=softmax_scale,
                sinks=sinks,
                softcap=softcap,
                return_softmax_lse=return_lse,
            )
            if return_lse:
                out_unpad, lse = result
                _check_softmax_lse(lse, nheads_q, q_unpad.shape[0], ref_lse_hq)
            else:
                out_unpad = result
            out = output_pad_fn(out_unpad)
            if query_unused_mask is not None:
                out.masked_fill_(q_zero_masking, 0.0)
            print(f"Output max diff: {(out - out_ref).abs().max().item()}")
            print(f"Output mean diff: {(out - out_ref).abs().mean().item()}")

            # Check that FlashAttention's numerical error is at most 3x the numerical error
            # of a Pytorch implementation.
            assert (out - out_ref).abs().max().item() <= rtol * (
                out_pt - out_ref
            ).abs().max().item() + fwd_atol

    if not DISABLE_BACKWARD and dtype != torch.float8_e4m3fn and not has_qv:
        g_unpad = torch.randn_like(out_unpad)
        dq_unpad, dk_unpad, dv_unpad = torch.autograd.grad(
            out_unpad, (q_unpad, k_unpad, v_unpad), g_unpad
        )
        dq = dq_pad_fn(dq_unpad)
        dk = dk_pad_fn(dk_unpad)
        dv = dk_pad_fn(dv_unpad)
        if key_unused_mask is not None:
            k_zero_masking = rearrange(key_unused_mask, "b s -> b s 1 1")
            dk.masked_fill_(k_zero_masking, 0.0)
            dv.masked_fill_(k_zero_masking, 0.0)
        if query_unused_mask is not None:
            dq.masked_fill_(q_zero_masking, 0.0)
        g = output_pad_fn(g_unpad)

        dq_ref, dk_ref, dv_ref = torch.autograd.grad(out_ref, (q_ref, k_ref, v_ref), g)
        dq_pt, dk_pt, dv_pt = torch.autograd.grad(out_pt, (q_ref, k_ref, v_ref), g)
        print(f"dQ max diff: {(dq - dq_ref).abs().max().item()}")
        print(f"dK max diff: {(dk - dk_ref).abs().max().item()}")
        print(f"dV max diff: {(dv - dv_ref).abs().max().item()}")
        print(f"dQ mean diff: {(dq - dq_ref).abs().mean().item()}")
        print(f"dK mean diff: {(dk - dk_ref).abs().mean().item()}")
        print(f"dV mean diff: {(dv - dv_ref).abs().mean().item()}")
        print(f"dQ Pytorch max diff: {(dq_pt - dq_ref).abs().max().item()}")
        print(f"dK Pytorch max diff: {(dk_pt - dk_ref).abs().max().item()}")
        print(f"dV Pytorch max diff: {(dv_pt - dv_ref).abs().max().item()}")
        print(f"dQ Pytorch mean diff: {(dq_pt - dq_ref).abs().mean().item()}")
        print(f"dK Pytorch mean diff: {(dk_pt - dk_ref).abs().mean().item()}")
        print(f"dV Pytorch mean diff: {(dv_pt - dv_ref).abs().mean().item()}")

    if not DISABLE_BACKWARD and dtype != torch.float8_e4m3fn and not has_qv:
        dq_atol = 2 * (dq_ref + 0.3 - 0.3 - dq_ref).abs().max().item() + (
            0 if softcap == 0 else 3e-4
        )
        assert (dq - dq_ref).abs().max().item() <= rtol * (
            dq_pt - dq_ref
        ).abs().max().item() + dq_atol
        dk_atol = 2 * (dk_ref + 0.3 - 0.3 - dk_ref).abs().max().item() + (
            0 if softcap == 0 else 3e-4
        )
        assert (dk - dk_ref).abs().max().item() <= rtol * (
            dk_pt - dk_ref
        ).abs().max().item() + dk_atol
        dv_atol = 2 * (dv_ref + 0.3 - 0.3 - dv_ref).abs().max().item() + (
            0 if softcap == 0 else 3e-4
        )
        assert (dv - dv_ref).abs().max().item() <= rtol * (
            dv_pt - dv_ref
        ).abs().max().item() + dv_atol


if EXTENDED_KVCACHE_TESTS:

    @pytest.mark.parametrize(
        ("nheads_q,nheads_kv,seqlen_q,seqlen_k,d," "causal,local,dtype_name"),
        VARLEN_CROSS_MATRIX_CASES,
    )
    def test_flash_attn_varlen_cross_matrix(
        nheads_q,
        nheads_kv,
        seqlen_q,
        seqlen_k,
        d,
        causal,
        local,
        dtype_name,
    ):
        dtype = {
            "bf16": torch.bfloat16,
            "fp16": torch.float16,
        }[dtype_name]
        test_flash_attn_varlen_output(
            seqlen_q=seqlen_q,
            seqlen_k=seqlen_k,
            d=d,
            add_unused_qkv=False,
            causal=causal,
            local=local,
            softcap=0.0,
            deterministic=False,
            has_qv=False,
            nheads_q=nheads_q,
            nheads_kv=nheads_kv,
            dtype=dtype,
        )

    @pytest.mark.skipif(
        device.type != "xpu" or not is_fa3_supported() or is_cri_device(),
        reason="large ScoreBlock2D workspace coverage is only supported on BMG XPU",
    )
    @pytest.mark.parametrize(
        "batch_size,nheads_q,nheads_kv,seqlen_q,seqlen_k",
        [
            (1, 16, 2, 32768, 32768),
            # These all require the 1 GiB score workspace cap to slice a
            # 32K x 32K HD512 problem.
            (4, 16, 2, 32768, 32768),
            (1, 32, 4, 32768, 32768),
            (8, 8, 1, 32768, 32768),
            (32, 4, 1, 32768, 32768),
            (4, 8, 2, 32768, 32768),
            # Non-paged HD512 uses 32 Q tiles per head. Q-tile chunking keeps
            # one query head sufficient to cover BMG (20 Xe-cores) without a
            # 4 GiB score buffer.
            (1, 16, 2, 4096, 32768),
            # A low-head, high-batch case must accumulate Q tiles across batch
            # slices instead of allocating all eight score matrices at once.
            (8, 1, 1, 4096, 32768),
            # Exercises nested batch and GQA-head slicing: one unsliced batch
            # needs 2 GiB and the complete problem needs 8 GiB.
            (4, 8, 1, 4096, 32768),
        ],
    )
    def test_flash_attn_varlen_hd512_large_score_workspace(
        batch_size, nheads_q, nheads_kv, seqlen_q, seqlen_k, monkeypatch, capfd
    ):
        """Large ScoreBlock2D cases that require batch, GQA-head, and Q-tile slicing."""
        from sgl_kernel.flash_attn import flash_attn_varlen_func

        head_dim = 512
        torch.manual_seed(0)
        monkeypatch.setenv("FMHA_SCORE_WS_VERBOSE", "1")

        total_q = batch_size * seqlen_q
        total_k = batch_size * seqlen_k
        q = torch.randn(
            total_q, nheads_q, head_dim, device=device, dtype=torch.bfloat16
        )
        k = torch.randn(
            total_k, nheads_kv, head_dim, device=device, dtype=torch.bfloat16
        )
        v = torch.randn(
            total_k, nheads_kv, head_dim, device=device, dtype=torch.bfloat16
        )
        cu_seqlens_q = torch.arange(
            0, total_q + 1, seqlen_q, device=device, dtype=torch.int32
        )
        cu_seqlens_k = torch.arange(
            0, total_k + 1, seqlen_k, device=device, dtype=torch.int32
        )

        out = flash_attn_varlen_func(
            q,
            k,
            v,
            cu_seqlens_q,
            cu_seqlens_k,
            seqlen_q,
            seqlen_k,
            causal=True,
        )
        torch.xpu.synchronize()
        assert out.shape == (total_q, nheads_q, head_dim)
        assert out.dtype == torch.bfloat16
        assert torch.isfinite(out).all()
        _, stderr = capfd.readouterr()
        match = re.search(
            r"query_tile_slice=(\d+) q_tile_rows=(\d+) bytes=(\d+)", stderr
        )
        assert match, f"missing ScoreBlock2D workspace report: {stderr}"
        q_tile_slice, q_tile_rows, workspace_bytes = map(int, match.groups())
        total_q_tiles = math.ceil(seqlen_q / q_tile_rows)
        assert 1 <= q_tile_slice <= total_q_tiles
        assert workspace_bytes <= 1024 * 1024 * 1024

    @pytest.mark.skipif(
        device.type != "xpu" or not is_fa3_supported() or is_cri_device(),
        reason="ScoreBlock2D LSE coverage is only supported on BMG XPU",
    )
    def test_flash_attn_varlen_hd512_score_workspace_lse_head_slicing(
        monkeypatch, capfd
    ):
        """LSE rows remain globally indexed when ScoreBlock2D slices Q heads."""
        from sgl_kernel.flash_attn import flash_attn_varlen_func

        batch_size = 1
        nheads_q = 4
        nheads_kv = 1
        seqlen_q = 256
        seqlen_k = 4096
        head_dim = 512
        torch.manual_seed(0)
        # A Q tile stores 128 * 4096 fp16 scores (1 MiB) per Q head. The
        # 2 MiB cap forces the four Q heads to launch as two head slices.
        monkeypatch.setenv("FMHA_SCORE_WS_CAP_MB", "2")
        monkeypatch.setenv("FMHA_SCORE_WS_VERBOSE", "1")

        q = torch.randn(
            batch_size * seqlen_q,
            nheads_q,
            head_dim,
            device=device,
            dtype=torch.bfloat16,
        )
        k = torch.randn(
            batch_size * seqlen_k,
            nheads_kv,
            head_dim,
            device=device,
            dtype=torch.bfloat16,
        )
        v = torch.randn(
            batch_size * seqlen_k,
            nheads_kv,
            head_dim,
            device=device,
            dtype=torch.bfloat16,
        )
        cu_seqlens_q = torch.tensor([0, seqlen_q], device=device, dtype=torch.int32)
        cu_seqlens_k = torch.tensor([0, seqlen_k], device=device, dtype=torch.int32)

        out, lse = flash_attn_varlen_func(
            q,
            k,
            v,
            cu_seqlens_q,
            cu_seqlens_k,
            seqlen_q,
            seqlen_k,
            return_softmax_lse=True,
        )
        torch.xpu.synchronize()

        _, _, lse_ref = attention_ref(
            q.unsqueeze(0),
            k.unsqueeze(0),
            v.unsqueeze(0),
            softmax_scale=head_dim**-0.5,
            return_lse=True,
        )
        _check_softmax_lse(
            lse,
            nheads_q,
            batch_size * seqlen_q,
            lse_ref.squeeze(0),
        )
        assert out.shape == (batch_size * seqlen_q, nheads_q, head_dim)
        _, stderr = capfd.readouterr()
        match = re.search(r"query_head_slice=(\d+)", stderr)
        assert match, f"missing ScoreBlock2D workspace report: {stderr}"
        assert int(match.group(1)) < nheads_q

    @pytest.mark.parametrize(
        "batch_size,nheads_q,nheads_kv",
        [
            (1, 16, 2),
            (8, 1, 1),
        ],
    )
    def test_flash_attn_paged_hd512_large_score_workspace(
        batch_size, nheads_q, nheads_kv
    ):
        """Paged ScoreBlock2D cases that previously required a 4 GiB workspace."""
        if is_cri_device():
            pytest.skip("Xe35 does not support head_dim 512")
        from sgl_kernel.flash_attn import flash_attn_with_kvcache

        seqlen_q = 4096
        seqlen_k = 32768
        page_size = 128
        head_dim = 512
        pages_per_seq = seqlen_k // page_size
        num_pages = batch_size * pages_per_seq
        torch.manual_seed(0)

        q = torch.randn(
            batch_size * seqlen_q,
            nheads_q,
            head_dim,
            device=device,
            dtype=torch.bfloat16,
        )
        k_cache = torch.randn(
            num_pages,
            page_size,
            nheads_kv,
            head_dim,
            device=device,
            dtype=torch.bfloat16,
        )
        v_cache = torch.randn_like(k_cache)
        page_table = torch.arange(num_pages, device=device, dtype=torch.int32).reshape(
            batch_size, pages_per_seq
        )
        cache_seqlens = torch.full(
            (batch_size,), seqlen_k, device=device, dtype=torch.int32
        )
        cu_seqlens_q = torch.arange(
            0,
            batch_size * seqlen_q + 1,
            seqlen_q,
            device=device,
            dtype=torch.int32,
        )

        out = flash_attn_with_kvcache(
            q,
            k_cache,
            v_cache,
            cache_seqlens=cache_seqlens,
            page_table=page_table,
            cu_seqlens_q=cu_seqlens_q,
            max_seqlen_q=seqlen_q,
            causal=True,
        )
        torch.xpu.synchronize()
        assert out.shape == (batch_size * seqlen_q, nheads_q, head_dim)
        assert out.dtype == torch.bfloat16
        assert torch.isfinite(out).all()


@pytest.mark.skipif(device.type != "xpu", reason="XPU not available")
def test_flash_attn_with_kvcache_out_buffer():
    """Test that a preallocated out buffer is reused and the result is correct."""
    if is_cri_device():
        pytest.skip("Xe35 does not support LSE")
    from sgl_kernel.flash_attn import flash_attn_with_kvcache

    torch.random.manual_seed(42)
    batch_size, seqlen_q, seqlen_k, nheads, nheads_kv, d = 2, 1, 64, 8, 2, 64
    dtype = torch.bfloat16
    page_size = 64
    num_blocks_per_seq = (seqlen_k + page_size - 1) // page_size
    num_blocks = num_blocks_per_seq * batch_size

    q = torch.randn(batch_size, seqlen_q, nheads, d, device=device, dtype=dtype)
    k_cache = torch.randn(
        num_blocks, page_size, nheads_kv, d, device=device, dtype=dtype
    )
    v_cache = torch.randn(
        num_blocks, page_size, nheads_kv, d, device=device, dtype=dtype
    )
    page_table = torch.arange(num_blocks, dtype=torch.int32, device=device).view(
        batch_size, num_blocks_per_seq
    )
    cache_seqlens = torch.full(
        (batch_size,), seqlen_k, dtype=torch.int32, device=device
    )

    # Run without out buffer to get reference output
    ref_out = flash_attn_with_kvcache(
        q, k_cache, v_cache, cache_seqlens=cache_seqlens, page_table=page_table
    )

    # Preallocate out buffer: shape [total_q, nheads, d] = [batch*seqlen_q, nheads, d]
    total_q = batch_size * seqlen_q
    out_buf = torch.empty(total_q, nheads, d, device=device, dtype=dtype)
    result, lse, *rest = flash_attn_with_kvcache(
        q,
        k_cache,
        v_cache,
        cache_seqlens=cache_seqlens,
        page_table=page_table,
        out=out_buf,
        return_softmax_lse=True,
    )
    # --- softmax_lse validation (structural) ---
    _check_softmax_lse(lse, nheads, total_q)

    # The returned tensor must alias the provided buffer (same storage)
    assert (
        result.data_ptr() == out_buf.data_ptr()
    ), "result should alias the provided out buffer"

    # Numerical correctness: values must match the reference
    torch.xpu.synchronize()
    assert torch.allclose(
        result.reshape(ref_out.shape), ref_out, atol=1e-2
    ), "out-buffer result differs from reference"


def _with_gaps(x, axis):
    """x as a view that skips every other index of ``axis``, plus its backing."""
    shape = list(x.shape)
    shape[axis] *= 2
    backing = torch.full(shape, 5.0, dtype=x.dtype, device=device)
    view = backing[(slice(None),) * axis + (slice(None, None, 2),)]
    view.copy_(x)
    return view, backing


@pytest.mark.skipif(is_cri_device(), reason="covers the Xe2 decode kernels")
@pytest.mark.parametrize("path", ["varlen", "paged", "paged_split"])
@pytest.mark.parametrize("nheads,nheads_kv,d", [(8, 8, 64), (8, 2, 64), (8, 1, 128)])
@pytest.mark.parametrize("name", ["q", "k", "v", "out"])
@pytest.mark.parametrize("axis", ["row", "head"])
def test_flash_attn_decode_strided(path, nheads, nheads_kv, d, name, axis):
    """Single-token decode honours the row and head strides of q, k, v and out."""
    from sgl_kernel.flash_attn import flash_attn_varlen_func, flash_attn_with_kvcache

    torch.manual_seed(0)
    batch, page_size, pages = 3, 64, 4
    seqlen_k = page_size * pages
    dtype = torch.bfloat16
    q = torch.randn(batch, nheads, d, device=device, dtype=dtype)
    k = torch.randn(batch * seqlen_k, nheads_kv, d, device=device, dtype=dtype)
    v = torch.randn_like(k)

    group = nheads // nheads_kv
    k_ref, v_ref = (
        x.cpu().double().view(batch, seqlen_k, nheads_kv, d).repeat_interleave(group, 2)
        for x in (k, v)
    )
    scores = torch.einsum("bhd,bkhd->bhk", q.cpu().double(), k_ref) / math.sqrt(d)
    want = torch.einsum("bhk,bkhd->bhd", scores.softmax(-1), v_ref)

    tensors = {"q": q, "k": k, "v": v, "out": torch.zeros_like(q)}
    if path != "varlen":
        for key in ("k", "v"):
            tensors[key] = tensors[key].view(-1, page_size, nheads_kv, d)
    dim = tensors[name].ndim - (3 if axis == "row" else 2)
    tensors[name], backing = _with_gaps(tensors[name], dim)
    q, k, v, out = tensors.values()

    cu_seqlens_q = torch.arange(batch + 1, dtype=torch.int32, device=device)
    if path == "varlen":
        flash_attn_varlen_func(
            q, k, v, cu_seqlens_q, cu_seqlens_q * seqlen_k, 1, seqlen_k, out=out
        )
    else:
        flash_attn_with_kvcache(
            q,
            k,
            v,
            cache_seqlens=torch.full(
                (batch,), seqlen_k, dtype=torch.int32, device=device
            ),
            page_table=torch.arange(
                batch * pages, dtype=torch.int32, device=device
            ).view(batch, pages),
            cu_seqlens_q=cu_seqlens_q,
            max_seqlen_q=1,
            num_splits=3 if path == "paged_split" else 1,
            out=out,
        )
    torch.testing.assert_close(out.cpu().double(), want, rtol=0, atol=1e-2)
    skipped = backing[(slice(None),) * dim + (slice(1, None, 2),)]
    assert (skipped == 5.0).all()


@pytest.mark.skipif(is_cri_device(), reason="covers the Xe2 decode kernels")
@pytest.mark.parametrize("num_splits", [1, 3])
@pytest.mark.parametrize("name", ["q", "out"])
def test_flash_attn_decode_offset_past_int32(num_splits, name):
    """The third row of q or out starts 2**31 elements into its buffer."""
    from sgl_kernel.flash_attn import flash_attn_with_kvcache

    batch, nheads, d, page_size, pages = 3, 8, 64, 64, 4
    row_stride = 2**30
    if torch.xpu.mem_get_info()[0] < 6 * 2**30:
        pytest.skip("needs 6 GiB of free device memory")
    torch.manual_seed(0)
    q = torch.randn(batch, nheads, d, device=device, dtype=torch.bfloat16)
    k = torch.randn(
        batch * pages, page_size, nheads, d, device=device, dtype=torch.bfloat16
    )
    v = torch.randn_like(k)
    cu_seqlens_q = torch.arange(batch + 1, dtype=torch.int32, device=device)
    kwargs = dict(
        cache_seqlens=torch.full(
            (batch,), page_size * pages, dtype=torch.int32, device=device
        ),
        page_table=torch.arange(batch * pages, dtype=torch.int32, device=device).view(
            batch, pages
        ),
        cu_seqlens_q=cu_seqlens_q,
        max_seqlen_q=1,
        num_splits=num_splits,
    )
    want = flash_attn_with_kvcache(q, k, v, **kwargs)

    backing = torch.empty(
        2 * row_stride + nheads * d, device=device, dtype=torch.bfloat16
    )
    far = backing.as_strided((batch, nheads, d), (row_stride, d, 1))
    far.copy_(q)
    if name == "q":
        got = flash_attn_with_kvcache(far, k, v, **kwargs)
    else:
        flash_attn_with_kvcache(q, k, v, out=far, **kwargs)
        got = far
    torch.testing.assert_close(got.clone(), want, rtol=0, atol=1e-3)


@pytest.mark.skipif(is_cri_device(), reason="covers the Xe2 decode kernels")
@pytest.mark.parametrize("paged", [False, True])
@pytest.mark.parametrize(
    "name,axis,stride",
    [
        ("q", 1, 2**23),
        ("out", 1, 2**23),
        ("k", 0, 2**23),
        ("v", 0, 2**23),
        ("k", 1, 2**30),
        ("v", 1, 2**30),
    ],
)
def test_flash_attn_decode_rejects_large_strides(paged, name, axis, stride):
    """Strides the block loads cannot address raise instead of misreading."""
    from sgl_kernel.flash_attn import flash_attn_varlen_func, flash_attn_with_kvcache

    nheads, nheads_kv, d, seqlen_k = 8, 2, 64, 64
    tensors = {}
    for key in ("q", "k", "v", "out"):
        shape = (1, nheads, d) if key in ("q", "out") else (seqlen_k, nheads_kv, d)
        strides = [shape[1] * d, d, 1]
        if key == name:
            strides[axis] = stride
        size = 1 + sum((n - 1) * s for n, s in zip(shape, strides))
        backing = torch.empty(size, device=device, dtype=torch.bfloat16)
        tensors[key] = backing.as_strided(shape, strides)
    q, k, v, out = tensors.values()

    cu_seqlens_q = torch.arange(2, dtype=torch.int32, device=device)
    with pytest.raises(RuntimeError, match="stride"):
        if paged:
            flash_attn_with_kvcache(
                q,
                k[None],
                v[None],
                cache_seqlens=cu_seqlens_q[1:] * seqlen_k,
                page_table=cu_seqlens_q[:1].view(1, 1),
                cu_seqlens_q=cu_seqlens_q,
                max_seqlen_q=1,
                out=out,
            )
        else:
            flash_attn_varlen_func(
                q, k, v, cu_seqlens_q, cu_seqlens_q * seqlen_k, 1, seqlen_k, out=out
            )


@pytest.mark.skipif(
    device.type != "xpu", reason="relative attention requires an XPU device"
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("page_size", [64, 128])
@pytest.mark.parametrize(
    "causal,seqlens_q,seqlens_k,extent,num_heads,num_heads_k",
    [
        (False, [1], [1], 1, 8, 8),
        (True, [1], [31], 1, 8, 2),
        (False, [31], [33], 8, 8, 2),
        (False, [30], [62], 30, 8, 2),
        (True, [31], [63], 31, 8, 2),
        (False, [32], [64], 32, 8, 2),
        (True, [33], [65], 33, 8, 2),
        (True, [34], [66], 34, 8, 2),
        (True, [32], [128], 31, 8, 2),
        (False, [33], [129], 33, 8, 2),
        (True, [63], [127], 63, 8, 2),
        (False, [64], [128], 64, 8, 2),
        (True, [65], [129], 65, 8, 2),
        (False, [127], [191], 127, 8, 2),
        (True, [128], [192], 128, 8, 2),
        (False, [129], [193], 129, 8, 2),
        (True, [126], [254], 126, 8, 2),
        (False, [130], [258], 130, 8, 2),
        (True, [254], [510], 254, 8, 2),
        (True, [127], [255], 32, 8, 2),
        (False, [128], [256], 255, 8, 8),
        (True, [129], [257], 256, 8, 2),
        (False, [258], [514], 258, 8, 2),
        (False, [255], [511], 256, 16, 2),
        (True, [256], [512], 257, 16, 1),
        (False, [257], [513], 511, 8, 2),
        (False, [35, 17], [129, 97], 33, 8, 2),
        (True, [1, 33], [65, 191], 96, 8, 2),
        (True, [31, 257], [127, 513], 257, 8, 2),
        (False, [257, 513], [1025, 2049], 512, 8, 2),
    ],
)
@pytest.mark.skipif(is_cri_device(), reason="Xe35 does not support relative bias")
def test_relative_attention(
    dtype, page_size, causal, seqlens_q, seqlens_k, extent, num_heads, num_heads_k
):
    from sgl_kernel.flash_attn import flash_attn_with_kvcache

    torch.manual_seed(17)
    head_dim = 128
    q = torch.randn(sum(seqlens_q), num_heads, head_dim, dtype=torch.float32).to(dtype)
    k = [
        torch.randn(seqlen_k, num_heads_k, head_dim, dtype=torch.float32).to(dtype)
        for seqlen_k in seqlens_k
    ]
    v = [torch.randn_like(k_seq) for k_seq in k]
    pages_per_seq = [math.ceil(seqlen_k / page_size) for seqlen_k in seqlens_k]
    page_table = torch.empty(
        (len(k), max(pages_per_seq)), dtype=torch.int32, device=device
    )
    k_cache = torch.zeros(
        (sum(pages_per_seq), page_size, num_heads_k, head_dim),
        dtype=dtype,
        device=device,
    )
    v_cache = torch.zeros_like(k_cache)
    page = 0
    for batch, (k_seq, v_seq, page_count) in enumerate(zip(k, v, pages_per_seq)):
        page_table[batch, :page_count] = torch.arange(
            page, page + page_count, dtype=torch.int32, device=device
        )
        k_cache[page : page + page_count].flatten(0, 1)[: k_seq.size(0)].copy_(
            k_seq.to(device)
        )
        v_cache[page : page + page_count].flatten(0, 1)[: v_seq.size(0)].copy_(
            v_seq.to(device)
        )
        page += page_count

    dense_rel_bias = torch.zeros(
        sum(seqlens_q),
        num_heads,
        max(pages_per_seq) * page_size,
        dtype=torch.bfloat16,
        device=device,
    )
    distance = torch.arange(extent, dtype=torch.float32)
    table = (
        0.02
        * torch.arange(1, num_heads + 1, dtype=torch.float32).unsqueeze(1)
        * torch.cos(distance.unsqueeze(0) / 7.0)
    )
    q_start = 0
    for q_len, k_len in zip(seqlens_q, seqlens_k):
        for q_idx in range(q_len):
            row_kv = k_len - q_len + q_idx
            columns = torch.arange(max(0, row_kv - extent + 1), row_kv + 1)
            dense_rel_bias[q_start + q_idx, :, columns] = (
                table[:, row_kv - columns].to(torch.bfloat16).to(device)
            )
        q_start += q_len

    reference = torch.empty_like(q, device="cpu")
    q_start = 0
    for q_len, k_len, k_seq, v_seq in zip(seqlens_q, seqlens_k, k, v):
        q_seq = q[q_start : q_start + q_len].float()
        k_seq = repeat(k_seq.float(), "s h d -> s (h g) d", g=num_heads // num_heads_k)
        v_seq = repeat(v_seq.float(), "s h d -> s (h g) d", g=num_heads // num_heads_k)
        scores = torch.einsum("qhd,khd->hqk", q_seq, k_seq) * head_dim**-0.5
        scores += (
            dense_rel_bias[q_start : q_start + q_len, :, :k_len]
            .float()
            .permute(1, 0, 2)
            .cpu()
        )
        if causal:
            q_rows = torch.arange(q_len).unsqueeze(1) + k_len - q_len
            scores.masked_fill_(
                torch.arange(k_len).unsqueeze(0) > q_rows, float("-inf")
            )
        reference[q_start : q_start + q_len] = torch.einsum(
            "hqk,khd->qhd", torch.softmax(scores, dim=-1), v_seq
        ).to(dtype)
        q_start += q_len

    cu_seqlens_q = torch.tensor(
        [0, *torch.tensor(seqlens_q).cumsum(0).tolist()],
        dtype=torch.int32,
        device=device,
    )
    out = flash_attn_with_kvcache(
        q.to(device),
        k_cache,
        v_cache,
        cache_seqlens=torch.tensor(seqlens_k, dtype=torch.int32, device=device),
        page_table=page_table,
        cu_seqlens_q=cu_seqlens_q,
        max_seqlen_q=max(seqlens_q),
        max_seqlen_k=max(seqlens_k),
        causal=causal,
        rel_bias=table.to(dtype).to(device).unsqueeze(0).repeat(sum(seqlens_q), 1, 1),
    )
    torch.xpu.synchronize()
    torch.testing.assert_close(
        out.cpu().float(),
        reference.float(),
        rtol=0,
        atol=1e-2 if dtype == torch.bfloat16 else 1e-3,
    )


@pytest.mark.skipif(is_cri_device(), reason="Xe35 does not support ALiBi slopes")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("page_size", [64, 128])
@pytest.mark.parametrize(
    "causal,seqlens_q,seqlens_k,num_heads,num_heads_k,num_splits",
    [
        (False, [31], [33], 8, 2, 0),
        (True, [33], [65], 8, 2, 0),
        (True, [128], [128], 8, 8, 0),
        (True, [257], [513], 16, 2, 0),
        (True, [35, 17], [129, 97], 8, 2, 0),
        (True, [1, 33], [65, 191], 8, 2, 0),
        (True, [1, 1], [65, 300], 8, 2, 1),
        (True, [1, 1], [65, 300], 8, 8, 1),
        (True, [1, 1], [65, 300], 10, 2, 1),
        (True, [1, 1], [65, 300], 12, 4, 1),
        (True, [1, 1], [4097, 2050], 8, 2, 4),
        (True, [1], [4097], 8, 8, 4),
    ],
)
def test_alibi_attention(
    dtype, page_size, causal, seqlens_q, seqlens_k, num_heads, num_heads_k, num_splits
):
    from sgl_kernel.flash_attn import flash_attn_with_kvcache

    torch.manual_seed(31)
    head_dim = 128
    slopes = 2.0 ** (-8.0 * torch.arange(1, num_heads + 1) / num_heads)
    q = torch.randn(sum(seqlens_q), num_heads, head_dim, dtype=torch.float32).to(dtype)
    k = [
        torch.randn(seqlen_k, num_heads_k, head_dim, dtype=torch.float32).to(dtype)
        for seqlen_k in seqlens_k
    ]
    v = [torch.randn_like(k_seq) for k_seq in k]
    pages_per_seq = [math.ceil(seqlen_k / page_size) for seqlen_k in seqlens_k]
    page_table = torch.empty(
        (len(k), max(pages_per_seq)), dtype=torch.int32, device=device
    )
    k_cache = torch.zeros(
        (sum(pages_per_seq), page_size, num_heads_k, head_dim),
        dtype=dtype,
        device=device,
    )
    v_cache = torch.zeros_like(k_cache)
    page = 0
    for batch, (k_seq, v_seq, page_count) in enumerate(zip(k, v, pages_per_seq)):
        page_table[batch, :page_count] = torch.arange(
            page, page + page_count, dtype=torch.int32, device=device
        )
        k_cache[page : page + page_count].flatten(0, 1)[: k_seq.size(0)].copy_(
            k_seq.to(device)
        )
        v_cache[page : page + page_count].flatten(0, 1)[: v_seq.size(0)].copy_(
            v_seq.to(device)
        )
        page += page_count

    reference = torch.empty_like(q, device="cpu")
    q_start = 0
    for q_len, k_len, k_seq, v_seq in zip(seqlens_q, seqlens_k, k, v):
        q_seq = q[q_start : q_start + q_len].float()
        k_seq = repeat(k_seq.float(), "s h d -> s (h g) d", g=num_heads // num_heads_k)
        v_seq = repeat(v_seq.float(), "s h d -> s (h g) d", g=num_heads // num_heads_k)
        scores = torch.einsum("qhd,khd->hqk", q_seq, k_seq) * head_dim**-0.5
        q_rows = torch.arange(q_len).unsqueeze(1) + k_len - q_len
        distance = (q_rows - torch.arange(k_len).unsqueeze(0)).float()
        scores -= slopes.view(-1, 1, 1) * distance.abs()
        if causal:
            scores.masked_fill_(distance < 0, float("-inf"))
        reference[q_start : q_start + q_len] = torch.einsum(
            "hqk,khd->qhd", torch.softmax(scores, dim=-1), v_seq
        ).to(dtype)
        q_start += q_len

    cu_seqlens_q = torch.tensor(
        [0, *torch.tensor(seqlens_q).cumsum(0).tolist()],
        dtype=torch.int32,
        device=device,
    )
    out = flash_attn_with_kvcache(
        q.to(device),
        k_cache,
        v_cache,
        cache_seqlens=torch.tensor(seqlens_k, dtype=torch.int32, device=device),
        page_table=page_table,
        cu_seqlens_q=cu_seqlens_q,
        max_seqlen_q=max(seqlens_q),
        max_seqlen_k=max(seqlens_k),
        causal=causal,
        num_splits=num_splits,
        alibi_slopes=slopes.to(device),
    )
    torch.xpu.synchronize()
    torch.testing.assert_close(
        out.cpu().float(),
        reference.float(),
        rtol=1.6e-2 if dtype == torch.bfloat16 else 1e-3,
        atol=1e-2 if dtype == torch.bfloat16 else 1e-3,
    )


@pytest.mark.skipif(
    device.type != "xpu", reason="relative attention requires an XPU device"
)
@pytest.mark.skipif(is_cri_device(), reason="Xe35 does not support relative bias")
def test_relative_attention_zero_bias_matches_prefill():
    from sgl_kernel.flash_attn import flash_attn_with_kvcache

    torch.manual_seed(23)
    batch, seqlen_q, seqlen_k, num_heads, head_dim, page_size = 2, 129, 256, 8, 128, 128
    q = torch.randn(
        batch * seqlen_q, num_heads, head_dim, dtype=torch.bfloat16, device=device
    )
    k_cache = torch.randn(
        batch * (seqlen_k // page_size),
        page_size,
        num_heads,
        head_dim,
        dtype=torch.bfloat16,
        device=device,
    )
    v_cache = torch.randn_like(k_cache)
    common = dict(
        cache_seqlens=torch.full((batch,), seqlen_k, dtype=torch.int32, device=device),
        page_table=torch.arange(
            batch * (seqlen_k // page_size), dtype=torch.int32, device=device
        ).view(batch, -1),
        cu_seqlens_q=torch.arange(
            0, batch * seqlen_q + 1, seqlen_q, dtype=torch.int32, device=device
        ),
        max_seqlen_q=seqlen_q,
        max_seqlen_k=seqlen_k,
        causal=True,
    )
    baseline = flash_attn_with_kvcache(q, k_cache, v_cache, **common)
    relative = flash_attn_with_kvcache(
        q,
        k_cache,
        v_cache,
        rel_bias=torch.zeros(
            batch * seqlen_q, num_heads, 64, dtype=q.dtype, device=device
        ),
        **common,
    )
    torch.xpu.synchronize()
    torch.testing.assert_close(relative.float(), baseline.float(), rtol=0, atol=1e-3)


@pytest.mark.skipif(
    device.type != "xpu", reason="relative attention requires an XPU device"
)
@pytest.mark.skipif(is_cri_device(), reason="Xe35 does not support relative bias")
def test_relative_attention_decode_pre_sheared_matches_raw():
    from sgl_kernel.flash_attn import flash_attn_with_kvcache

    torch.manual_seed(29)
    batch, seqlen_k, num_heads, num_heads_k, head_dim, page_size, extent = (
        1,
        65,
        8,
        1,
        128,
        64,
        128,
    )
    pages = math.ceil(seqlen_k / page_size)
    q = torch.randn(batch, num_heads, head_dim, dtype=torch.bfloat16, device=device)
    k_cache = torch.randn(
        batch * pages,
        page_size,
        num_heads_k,
        head_dim,
        dtype=torch.bfloat16,
        device=device,
    )
    v_cache = torch.randn_like(k_cache)
    raw_bias = torch.randn(
        batch, num_heads, extent, dtype=torch.bfloat16, device=device
    )
    cols = math.ceil(extent / page_size) * page_size + page_size
    sheared_bias = torch.zeros(
        batch, num_heads, cols, dtype=torch.bfloat16, device=device
    )
    row_kv = seqlen_k - 1
    origin = (
        (row_kv - math.ceil(extent / page_size) * page_size + 1) // page_size
    ) * page_size
    for col in range(cols):
        rel = row_kv - (origin + col)
        if 0 <= rel < extent:
            sheared_bias[:, :, col] = raw_bias[:, :, rel]

    common = dict(
        cache_seqlens=torch.tensor([seqlen_k], dtype=torch.int32, device=device),
        page_table=torch.arange(batch * pages, dtype=torch.int32, device=device).view(
            batch, pages
        ),
        cu_seqlens_q=torch.tensor([0, 1], dtype=torch.int32, device=device),
        max_seqlen_q=1,
        max_seqlen_k=seqlen_k,
        causal=False,
    )
    raw = flash_attn_with_kvcache(q, k_cache, v_cache, rel_bias=raw_bias, **common)
    sheared = flash_attn_with_kvcache(
        q,
        k_cache,
        v_cache,
        rel_bias=sheared_bias,
        rel_bias_is_sheared=True,
        **common,
    )
    torch.xpu.synchronize()
    torch.testing.assert_close(sheared.float(), raw.float(), rtol=0, atol=1e-3)


@pytest.mark.skipif(
    device.type != "xpu", reason="relative attention requires an XPU device"
)
@pytest.mark.parametrize(
    "seqlen_k,extent",
    [(1, 1), (63, 64), (64, 64), (65, 64), (4097, 128), (4097, 4097), (5120, 192)],
)
@pytest.mark.skipif(is_cri_device(), reason="Xe35 does not support relative bias")
def test_relative_attention_decode_d512_bias_only_matches_reference_and_pre_sheared(
    seqlen_k, extent
):
    """Cover the Gemma4 D=512 decode specialization from the reference commit."""
    from sgl_kernel.flash_attn import flash_attn_with_kvcache

    torch.manual_seed(43 + seqlen_k + extent)
    batch, num_heads, num_heads_k, head_dim, page_size = 1, 8, 1, 512, 64
    pages = math.ceil(seqlen_k / page_size)
    q = torch.zeros(batch, num_heads, head_dim, dtype=torch.bfloat16, device=device)
    k_cache = torch.zeros(
        batch * pages,
        page_size,
        num_heads_k,
        head_dim,
        dtype=torch.bfloat16,
        device=device,
    )
    v_cache = torch.randn_like(k_cache)
    table = (
        torch.arange(1, num_heads + 1, dtype=torch.float32).unsqueeze(1)
        * torch.linspace(-8.0, 8.0, extent, dtype=torch.float32).unsqueeze(0)
        / num_heads
    )
    raw_bias = table.to(torch.bfloat16).to(device).unsqueeze(0)

    cols = math.ceil(extent / page_size) * page_size + page_size
    sheared_bias = torch.zeros(
        batch, num_heads, cols, dtype=torch.bfloat16, device=device
    )
    row_kv = seqlen_k - 1
    origin = (
        (row_kv - math.ceil(extent / page_size) * page_size + 1) // page_size
    ) * page_size
    for col in range(cols):
        rel = row_kv - (origin + col)
        if 0 <= rel < extent:
            sheared_bias[:, :, col] = raw_bias[:, :, rel]

    common = dict(
        cache_seqlens=torch.tensor([seqlen_k], dtype=torch.int32, device=device),
        page_table=torch.arange(batch * pages, dtype=torch.int32, device=device).view(
            batch, pages
        ),
        cu_seqlens_q=torch.tensor([0, 1], dtype=torch.int32, device=device),
        max_seqlen_q=1,
        max_seqlen_k=seqlen_k,
        # Gemma4's production decode scale. Keep Q/K zero so the expected
        # result is determined by relative bias without relying on the
        # existing D=512 zero-scale edge case in the plain decode kernel.
        softmax_scale=1.0,
        causal=False,
    )
    raw = flash_attn_with_kvcache(q, k_cache, v_cache, rel_bias=raw_bias, **common)
    sheared = flash_attn_with_kvcache(
        q,
        k_cache,
        v_cache,
        rel_bias=sheared_bias,
        rel_bias_is_sheared=True,
        **common,
    )
    v_logical = v_cache.flatten(0, 1)[:seqlen_k, 0].float().cpu()
    rel = row_kv - torch.arange(seqlen_k)
    logits = torch.zeros(num_heads, seqlen_k, dtype=torch.float32)
    in_band = rel < extent
    logits[:, in_band] = table[:, rel[in_band]]
    weights = torch.softmax(logits, dim=-1)
    reference = torch.einsum("hk,kd->hd", weights, v_logical).to(torch.bfloat16)

    torch.xpu.synchronize()
    torch.testing.assert_close(
        raw.cpu().float()[0], reference.float(), rtol=0, atol=2e-2
    )
    torch.testing.assert_close(sheared.float(), raw.float(), rtol=0, atol=2e-2)


@pytest.mark.skipif(device.type != "xpu", reason="XPU not available")
def test_flash_attn_with_kvcache_page_size_1():
    from sgl_kernel.flash_attn import flash_attn_with_kvcache

    if is_cri_device():
        pytest.skip("Xe35 does not support LSE in the page_size=1 fallback")
    torch.random.manual_seed(42)
    batch_size, nheads_q, nheads_kv, d = 2, 4, 2, 64
    dtype = torch.bfloat16
    cache_seqlens = torch.tensor([3, 5], dtype=torch.int32, device=device)
    page_table = torch.tensor(
        [[7, 2, 9, 0, 0], [4, 1, 8, 3, 6]],
        dtype=torch.int32,
        device=device,
    )
    q = torch.randn(batch_size, 1, nheads_q, d, device=device, dtype=dtype)
    k_cache = torch.randn(10, 1, nheads_kv, d, device=device, dtype=dtype)
    v_cache = torch.randn(10, 1, nheads_kv, d, device=device, dtype=dtype)
    out_buf = torch.empty(batch_size, nheads_q, d, device=device, dtype=dtype)

    out, lse = flash_attn_with_kvcache(
        q,
        k_cache,
        v_cache,
        cache_seqlens=cache_seqlens,
        page_table=page_table,
        out=out_buf,
        return_softmax_lse=True,
    )

    scale = d**-0.5
    out_ref = torch.empty_like(out)
    lse_ref = torch.empty(nheads_q, batch_size, device=device, dtype=torch.float32)
    for batch_idx, seqlen_k in enumerate(cache_seqlens.tolist()):
        slots = page_table[batch_idx, :seqlen_k].long()
        k = k_cache[slots, 0].repeat_interleave(nheads_q // nheads_kv, dim=1)
        v = v_cache[slots, 0].repeat_interleave(nheads_q // nheads_kv, dim=1)
        scores = torch.einsum("hd,shd->hs", q[batch_idx, 0].float(), k.float()) * scale
        out_ref[batch_idx] = torch.einsum(
            "hs,shd->hd", torch.softmax(scores, dim=-1), v.float()
        ).to(dtype)
        lse_ref[:, batch_idx] = torch.logsumexp(scores, dim=-1)

    torch.xpu.synchronize()
    assert out.data_ptr() == out_buf.data_ptr()
    torch.testing.assert_close(out, out_ref, atol=3e-2, rtol=3e-2)
    torch.testing.assert_close(lse, lse_ref, atol=3e-2, rtol=3e-2)


@pytest.mark.skipif(device.type != "xpu", reason="XPU not available")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("d", [72, 128])
def test_flash_attn_varlen_output_noncontiguous(d, causal, dtype):
    """q/k/v sliced out of a fused qkv-projection-like buffer (last dim
    contiguous, but row_stride > num_heads * head_size) must produce the same
    output as the .contiguous() copy of the same data, without the caller
    having to pay for that copy."""
    from sgl_kernel.flash_attn import flash_attn_varlen_func

    if is_cri_device():
        pytest.skip("Xe35 requires contiguous Q head and row strides")
    torch.random.manual_seed(d + int(causal))
    batch_size, seqlen_q, seqlen_k, nheads = 4, 96, 128, 8

    def sliced_qkv(total, nheads):
        # Emulates a fused qkv_proj output of width 2 * nheads * d, split along
        # the last dim into two (nheads, d) chunks: last dim stays contiguous,
        # but row_stride == 2 * nheads * d != nheads * d.
        fused = torch.randn(total, 2 * nheads * d, device=device, dtype=dtype)
        a, b = fused.split(nheads * d, dim=-1)
        return a.view(total, nheads, d), b.view(total, nheads, d)

    q, _ = sliced_qkv(batch_size * seqlen_q, nheads)
    k, v = sliced_qkv(batch_size * seqlen_k, nheads)
    for t in (q, k, v):
        assert t.stride(-1) == 1 and t.stride(-3) != nheads * d

    cu_seqlens_q = torch.arange(
        0, (batch_size + 1) * seqlen_q, step=seqlen_q, dtype=torch.int32, device=device
    )
    cu_seqlens_k = torch.arange(
        0, (batch_size + 1) * seqlen_k, step=seqlen_k, dtype=torch.int32, device=device
    )
    softmax_scale = 1.0 / math.sqrt(d)

    kwargs = dict(
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_k=cu_seqlens_k,
        max_seqlen_q=seqlen_q,
        max_seqlen_k=seqlen_k,
        causal=causal,
        softmax_scale=softmax_scale,
    )

    out = flash_attn_varlen_func(q, k, v, **kwargs)
    out_contig = flash_attn_varlen_func(
        q.contiguous(), k.contiguous(), v.contiguous(), **kwargs
    )
    torch.testing.assert_close(out, out_contig, atol=3e-2, rtol=3e-2)
    # attention_ref expects batched (batch, seqlen, nheads, d) tensors, not the
    # ragged (total, nheads, d) layout flash_attn_varlen_func takes. Every batch
    # here has the same seqlen (evenly-spaced cu_seqlens), so splitting the
    # leading "total" dim into (batch, seqlen) is a pure view (single uniform
    # stride), which works even though q/k/v are non-contiguous.
    out_ref, _ = attention_ref(
        q.view(batch_size, seqlen_q, nheads, d),
        k.view(batch_size, seqlen_k, nheads, d),
        v.view(batch_size, seqlen_k, nheads, d),
        softmax_scale,
        causal=causal,
    )
    out_pt, _ = attention_ref(
        q.view(batch_size, seqlen_q, nheads, d),
        k.view(batch_size, seqlen_k, nheads, d),
        v.view(batch_size, seqlen_k, nheads, d),
        softmax_scale,
        causal=causal,
        upcast=False,
        reorder_ops=True,
    )
    out_ref = out_ref.reshape(batch_size * seqlen_q, nheads, d)
    out_pt = out_pt.reshape(batch_size * seqlen_q, nheads, d)
    torch.xpu.synchronize()
    # Numerical error if we just do any arithmetic on out_ref
    fwd_atol = 2 * (out_ref + 0.3 - 0.3 - out_ref).abs().max().item()
    assert (out - out_ref).abs().max().item() <= 2 * (
        out_pt - out_ref
    ).abs().max().item() + fwd_atol, "non-contiguous q/k/v must match golden result"


def _assert_within_ref_error(out, out_ref, out_pt, what):
    """FA bound: at most twice the error of a low-precision reference
    (upcast=False, reorder_ops=True) against the fp32 reference, plus the fp32
    rounding of the reference itself."""
    out, out_ref, out_pt = out.float(), out_ref.float(), out_pt.float()
    fwd_atol = 2 * (out_ref + 0.3 - 0.3 - out_ref).abs().max().item()
    err = (out - out_ref).abs().max().item()
    pt_err = (out_pt - out_ref).abs().max().item()
    assert err <= 2 * pt_err + fwd_atol, f"{what}: {err} > 2 * {pt_err} + {fwd_atol}"


def _seqused_ref(q, k, v, seqlens_q, seqlens_k, causal, window):
    """Independent fp32 and low-precision references on the padded layout:
    q (b * max_q, h, d), k / v (b * max_k, h_k, d). Returns (out, lse) pairs
    with out as (b * max_q, h, d) and lse as (h, b * max_q)."""
    b, max_q, max_k = (
        len(seqlens_q),
        q.shape[0] // len(seqlens_q),
        k.shape[0] // len(seqlens_k),
    )
    qb, kb, vb = (
        q.view(b, max_q, *q.shape[1:]),
        k.view(b, max_k, *k.shape[1:]),
        v.view(b, max_k, *v.shape[1:]),
    )
    q_mask = (
        torch.arange(max_q, device=q.device)[None]
        < torch.tensor(seqlens_q, device=q.device)[:, None]
    )
    k_mask = (
        torch.arange(max_k, device=q.device)[None]
        < torch.tensor(seqlens_k, device=q.device)[:, None]
    )
    refs = []
    for upcast, reorder in ((True, False), (False, True)):
        out, _, lse = attention_ref(
            qb,
            kb,
            vb,
            q.shape[-1] ** -0.5,
            query_padding_mask=q_mask,
            key_padding_mask=k_mask,
            causal=causal,
            window_size=window,
            upcast=upcast,
            reorder_ops=reorder,
            return_lse=True,
        )
        refs.append(
            (
                out.reshape(q.shape[0], q.shape[1], -1),
                rearrange(lse, "b h s -> h (b s)"),
            )
        )
    return refs


@pytest.mark.skipif(device.type != "xpu", reason="XPU not available")
@pytest.mark.parametrize("return_lse", [False, True])
@pytest.mark.parametrize("window", [(-1, -1), (16, 0)])
@pytest.mark.parametrize("padded", ["qk", "q", "k"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("d", [72, 128])
def test_flash_attn_varlen_seqused(d, causal, dtype, padded, window, return_lse):
    """With seqused_q/seqused_k, cu_seqlens only give each sequence's offset. A
    batch padded per sequence (NaN in the unused slots) must give exactly the
    packed result, row for row and in its LSE, also under a sliding window, and
    stay within the derived bound of an independent fp32 reference. Padding rows
    and a sequence with no keys come back zero, with the no-key LSE of -inf.
    `padded` picks the side(s) passed padded with seqused; the other side stays
    packed."""
    from sgl_kernel.flash_attn import flash_attn_varlen_func

    if is_cri_device():
        pytest.skip("Xe35 does not support seqused_q / seqused_k")
    torch.random.manual_seed(d + int(causal))
    seqlens_q, seqlens_k = [96, 17, 128, 1, 33], [128, 40, 128, 9, 0]
    max_q, max_k, nheads, nheads_kv = max(seqlens_q), max(seqlens_k), 8, 2
    batch_size = len(seqlens_q)
    pad_q, pad_k = "q" in padded, "k" in padded

    def cu(lens):
        return torch.tensor(
            [0, *itertools.accumulate(lens)], dtype=torch.int32, device=device
        )

    def padded_rows(lens, max_len):
        return torch.cat(
            [torch.arange(b * max_len, b * max_len + n) for b, n in enumerate(lens)]
        ).to(device)

    q = torch.randn(batch_size * max_q, nheads, d, device=device, dtype=dtype)
    k, v = (
        torch.randn(batch_size * max_k, nheads_kv, d, device=device, dtype=dtype)
        for _ in range(2)
    )
    rows_q, rows_k = padded_rows(seqlens_q, max_q), padded_rows(seqlens_k, max_k)
    # The kernel must never read the unused slots of a padded input.
    q_nan, k_nan, v_nan = (torch.full_like(x, float("nan")) for x in (q, k, v))
    q_nan[rows_q], k_nan[rows_k], v_nan[rows_k] = q[rows_q], k[rows_k], v[rows_k]

    out = flash_attn_varlen_func(
        q_nan if pad_q else q[rows_q],
        k_nan if pad_k else k[rows_k],
        v_nan if pad_k else v[rows_k],
        cu_seqlens_q=cu([max_q] * batch_size if pad_q else seqlens_q),
        cu_seqlens_k=cu([max_k] * batch_size if pad_k else seqlens_k),
        max_seqlen_q=max_q,
        max_seqlen_k=max_k,
        seqused_q=(
            torch.tensor(seqlens_q, dtype=torch.int32, device=device) if pad_q else None
        ),
        seqused_k=(
            torch.tensor(seqlens_k, dtype=torch.int32, device=device) if pad_k else None
        ),
        causal=causal,
        window_size=window,
        return_softmax_lse=return_lse,
    )
    out_packed = flash_attn_varlen_func(
        q[rows_q],
        k[rows_k],
        v[rows_k],
        cu_seqlens_q=cu(seqlens_q),
        cu_seqlens_k=cu(seqlens_k),
        max_seqlen_q=max_q,
        max_seqlen_k=max_k,
        causal=causal,
        window_size=window,
        return_softmax_lse=return_lse,
    )
    if return_lse:
        (out, lse), (out_packed, lse_packed) = out, out_packed
    out_rows = out[rows_q] if pad_q else out
    # Same tiles and same arithmetic as the packed call: bitwise equal.
    torch.testing.assert_close(out_rows, out_packed, atol=0, rtol=0)

    (out_ref, lse_ref), (out_pt, lse_pt) = _seqused_ref(
        q, k, v, seqlens_q, seqlens_k, causal, window
    )
    _assert_within_ref_error(out_rows, out_ref[rows_q], out_pt[rows_q], "out")
    no_keys = slice(sum(seqlens_q[:-1]), sum(seqlens_q))
    assert (out_rows[no_keys] == 0).all(), "a sequence with seqused_k == 0 must be zero"
    if return_lse:
        lse_rows = lse[:, rows_q] if pad_q else lse
        torch.testing.assert_close(lse_rows, lse_packed, atol=0, rtol=0)
        with_keys = slice(0, no_keys.start)
        _assert_within_ref_error(
            lse_rows[:, with_keys],
            lse_ref[:, rows_q][:, with_keys],
            lse_pt[:, rows_q][:, with_keys],
            "lse",
        )
        assert (lse_rows[:, no_keys] == -float("inf")).all(), "no keys: LSE is -inf"
    if pad_q:
        padding = torch.ones(out.shape[0], dtype=torch.bool, device=device)
        padding[rows_q] = False
        assert (out[padding] == 0).all(), "rows past seqused_q must be zero"
        if return_lse:
            assert (lse[:, padding] == -float("inf")).all(), "padding rows: LSE is -inf"


@pytest.mark.skipif(device.type != "xpu", reason="XPU not available")
@pytest.mark.parametrize("out_buffer", [False, True])
@pytest.mark.parametrize("return_lse", [False, True])
@pytest.mark.parametrize("d", [72, 128])
def test_flash_attn_varlen_seqused_decode(d, return_lse, out_buffer):
    """Padded decode with seqused_q/seqused_k (max_seqlen_q == 1, which runs the
    non-split prefill kernel), with NaN in the unused KV slots: each real row stays
    within the derived bound of an independent fp32 reference (and its LSE), and a
    real query with no keys or a sequence with no query comes back zero with an
    LSE of -inf, also in a caller-supplied out."""
    from sgl_kernel.flash_attn import flash_attn_varlen_func

    if is_cri_device():
        pytest.skip("Xe35 does not support seqused_q / seqused_k")
    torch.random.manual_seed(d)
    seqlens_q, seqlens_k = [1, 1, 0, 1, 1], [4500, 40, 2100, 5100, 0]
    max_k, nheads, nheads_kv = max(seqlens_k), 8, 2
    batch_size = len(seqlens_q)

    def cu(step):
        return torch.arange(
            0, (batch_size + 1) * step, step, dtype=torch.int32, device=device
        )

    q = torch.randn(batch_size, nheads, d, device=device, dtype=torch.bfloat16)
    k, v = (
        torch.randn(
            batch_size * max_k, nheads_kv, d, device=device, dtype=torch.bfloat16
        )
        for _ in range(2)
    )
    rows_k = torch.cat(
        [torch.arange(b * max_k, b * max_k + n) for b, n in enumerate(seqlens_k)]
    ).to(device)
    # The kernel must never read the unused KV slots past seqused_k.
    k_nan, v_nan = (torch.full_like(x, float("nan")) for x in (k, v))
    k_nan[rows_k], v_nan[rows_k] = k[rows_k], v[rows_k]
    out = flash_attn_varlen_func(
        q,
        k_nan,
        v_nan,
        cu_seqlens_q=cu(1),
        cu_seqlens_k=cu(max_k),
        max_seqlen_q=1,
        max_seqlen_k=max_k,
        seqused_q=torch.tensor(seqlens_q, dtype=torch.int32, device=device),
        seqused_k=torch.tensor(seqlens_k, dtype=torch.int32, device=device),
        return_softmax_lse=return_lse,
        out=torch.full_like(q, float("nan")) if out_buffer else None,
    )
    out, lse = out if return_lse else (out, None)

    (out_ref, lse_ref), (out_pt, lse_pt) = _seqused_ref(
        q, k, v, seqlens_q, seqlens_k, False, (-1, -1)
    )
    pairs = list(zip(seqlens_q, seqlens_k))
    real = [b for b, (len_q, len_k) in enumerate(pairs) if len_q and len_k]
    empty = [b for b, (len_q, len_k) in enumerate(pairs) if not (len_q and len_k)]
    _assert_within_ref_error(out[real], out_ref[real], out_pt[real], "out")
    assert (out[empty] == 0).all(), "a sequence with no query or no keys must be zero"
    if return_lse:
        _assert_within_ref_error(lse[:, real], lse_ref[:, real], lse_pt[:, real], "lse")
        assert (lse[:, empty] == -float("inf")).all(), "no query or keys: LSE"


@pytest.mark.skipif(device.type != "xpu", reason="XPU not available")
@pytest.mark.parametrize("return_lse", [False, True])
@pytest.mark.parametrize("padded", ["qk", "k"])
@pytest.mark.parametrize("window", [(-1, -1), (0, 0), (8, 0)])
@pytest.mark.parametrize("causal", [False, True])
def test_flash_attn_varlen_seqused_empty_keys(causal, window, padded, return_lse):
    """A real query whose sequence has no keys (seqused_k == 0) must come back
    zero, with an LSE of -inf, also under a local window; the rows of a
    caller-supplied (NaN-filled) out past seqused_q come back zero too."""
    from sgl_kernel.flash_attn import flash_attn_varlen_func

    if is_cri_device():
        pytest.skip("Xe35 does not support seqused_q / seqused_k")
    torch.random.manual_seed(window[0] + 2 * int(causal))
    seqlens_q, seqlens_k = [48, 17, 32], [64, 40, 0]
    max_q, max_k, nheads, nheads_kv, d = max(seqlens_q), max(seqlens_k), 8, 2, 128
    batch_size = len(seqlens_q)
    pad_q = padded == "qk"

    def cu(lens):
        return torch.tensor(
            [0, *itertools.accumulate(lens)], dtype=torch.int32, device=device
        )

    def padded_rows(lens, max_len):
        return torch.cat(
            [torch.arange(b * max_len, b * max_len + n) for b, n in enumerate(lens)]
        ).to(device)

    dtype = torch.bfloat16
    q = torch.randn(batch_size * max_q, nheads, d, device=device, dtype=dtype)
    k, v = (
        torch.randn(batch_size * max_k, nheads_kv, d, device=device, dtype=dtype)
        for _ in range(2)
    )
    rows_q, rows_k = padded_rows(seqlens_q, max_q), padded_rows(seqlens_k, max_k)
    q_in = q if pad_q else q[rows_q]

    out = flash_attn_varlen_func(
        q_in,
        k,
        v,
        cu_seqlens_q=cu([max_q] * batch_size if pad_q else seqlens_q),
        cu_seqlens_k=cu([max_k] * batch_size),
        max_seqlen_q=max_q,
        max_seqlen_k=max_k,
        seqused_q=(
            torch.tensor(seqlens_q, dtype=torch.int32, device=device) if pad_q else None
        ),
        seqused_k=torch.tensor(seqlens_k, dtype=torch.int32, device=device),
        causal=causal,
        window_size=window,
        return_softmax_lse=return_lse,
        out=torch.full_like(q_in, float("nan")),
    )
    out_packed = flash_attn_varlen_func(
        q[rows_q],
        k[rows_k],
        v[rows_k],
        cu_seqlens_q=cu(seqlens_q),
        cu_seqlens_k=cu(seqlens_k),
        max_seqlen_q=max_q,
        max_seqlen_k=max_k,
        causal=causal,
        window_size=window,
        return_softmax_lse=return_lse,
    )
    if return_lse:
        (out, lse), (out_packed, lse_packed) = out, out_packed

    with_keys = sum(seqlens_q[:-1])
    out_rows = out[rows_q] if pad_q else out
    torch.testing.assert_close(out_rows, out_packed, atol=0, rtol=0)
    (out_ref, lse_ref), (out_pt, lse_pt) = _seqused_ref(
        q, k, v, seqlens_q, seqlens_k, causal, window
    )
    ref_rows = rows_q[:with_keys]
    _assert_within_ref_error(
        out_rows[:with_keys], out_ref[ref_rows], out_pt[ref_rows], "out"
    )
    assert (out_rows[with_keys:] == 0).all(), "a query with no keys must be zero"
    if return_lse:
        lse_rows = lse[:, rows_q] if pad_q else lse
        torch.testing.assert_close(lse_rows, lse_packed, atol=0, rtol=0)
        _assert_within_ref_error(
            lse_rows[:, :with_keys], lse_ref[:, ref_rows], lse_pt[:, ref_rows], "lse"
        )
        assert (lse_rows[:, with_keys:] == -float("inf")).all(), "no keys: LSE"
    if pad_q:
        padding = torch.ones(out.shape[0], dtype=torch.bool, device=device)
        padding[rows_q] = False
        assert (out[padding] == 0).all(), "rows past seqused_q of out are zeroed"
        if return_lse:
            assert (lse[:, padding] == -float("inf")).all(), "padding rows: LSE"


@pytest.mark.skipif(device.type != "xpu", reason="XPU not available")
def test_flash_attn_varlen_seqused_xpu_graph():
    """A captured padded call reads seqused from device memory at replay: new
    lengths copied into the same tensors change the result without a recapture,
    and each replay matches an eager call on the same lengths."""
    from sgl_kernel.flash_attn import flash_attn_varlen_func

    if is_cri_device():
        pytest.skip("Xe35 does not support seqused_q / seqused_k")
    torch.random.manual_seed(0)
    batch_size, max_q, max_k, nheads, nheads_kv, d = 3, 64, 96, 8, 2, 128
    q = torch.randn(batch_size * max_q, nheads, d, device=device, dtype=torch.bfloat16)
    k, v = (
        torch.randn(
            batch_size * max_k, nheads_kv, d, device=device, dtype=torch.bfloat16
        )
        for _ in range(2)
    )

    def cu(step):
        return torch.arange(
            0, (batch_size + 1) * step, step, dtype=torch.int32, device=device
        )

    cu_q, cu_k = cu(max_q), cu(max_k)
    seqused_q = torch.zeros(batch_size, dtype=torch.int32, device=device)
    seqused_k = torch.zeros(batch_size, dtype=torch.int32, device=device)

    def run():
        return flash_attn_varlen_func(
            q,
            k,
            v,
            cu_seqlens_q=cu_q,
            cu_seqlens_k=cu_k,
            max_seqlen_q=max_q,
            max_seqlen_k=max_k,
            seqused_q=seqused_q,
            seqused_k=seqused_k,
            causal=True,
        )

    lengths = [([64, 10, 33], [96, 0, 50]), ([1, 64, 0], [7, 96, 96])]
    seqused_q.copy_(torch.tensor(lengths[0][0], dtype=torch.int32))
    seqused_k.copy_(torch.tensor(lengths[0][1], dtype=torch.int32))
    run()
    torch.xpu.synchronize()
    graph = torch.xpu.XPUGraph()
    with torch.xpu.graph(graph):
        captured = run()
    for lens_q, lens_k in lengths:
        seqused_q.copy_(torch.tensor(lens_q, dtype=torch.int32))
        seqused_k.copy_(torch.tensor(lens_k, dtype=torch.int32))
        graph.replay()
        torch.xpu.synchronize()
        torch.testing.assert_close(captured, run(), atol=0, rtol=0)


@pytest.mark.skipif(device.type != "xpu", reason="XPU not available")
@pytest.mark.parametrize("bad", ["dtype", "shape", "device", "noncontiguous", "sinks"])
def test_flash_attn_varlen_seqused_rejects_bad_input(bad):
    """seqused must be a contiguous int32 (batch_size,) tensor on q's device, the
    non-paged path rejects sink logits, and a rejected call leaves a
    caller-supplied out untouched. Xe35 rejects any seqused, so the same calls
    raise there too."""
    from sgl_kernel.flash_attn import flash_attn_varlen_func

    # head_dim 64 is the one the old sinks check let through to the runner.
    batch_size, max_len, nheads, d = 2, 16, 4, 64 if bad == "sinks" else 128
    q = torch.randn(
        batch_size * max_len, nheads, d, device=device, dtype=torch.bfloat16
    )
    cu = torch.arange(
        0, (batch_size + 1) * max_len, max_len, dtype=torch.int32, device=device
    )
    seqused = {
        "dtype": torch.tensor([3, 5], dtype=torch.int64, device=device),
        "shape": torch.tensor([3, 5, 7], dtype=torch.int32, device=device),
        "device": torch.tensor([3, 5], dtype=torch.int32),
        "noncontiguous": torch.tensor([3, 0, 5, 0], dtype=torch.int32, device=device)[
            ::2
        ],
        "sinks": torch.tensor([3, 5], dtype=torch.int32, device=device),
    }[bad]
    sinks = torch.zeros(nheads, device=device) if bad == "sinks" else None
    out = torch.full_like(q, 77.0)
    with pytest.raises(RuntimeError, match="seqused|sink"):
        flash_attn_varlen_func(
            q,
            q,
            q,
            cu_seqlens_q=cu,
            cu_seqlens_k=cu,
            max_seqlen_q=max_len,
            max_seqlen_k=max_len,
            seqused_q=seqused,
            sinks=sinks,
            out=out,
        )
    assert (out == 77.0).all(), "a rejected call must leave out untouched"


@pytest.mark.skipif(device.type != "xpu", reason="XPU not available")
def test_flash_attn_seqused_rejects_paged_kv():
    """seqused is a non-paged varlen feature: a page table with it is rejected."""
    batch_size, page_size, nheads, nheads_kv, d = 2, 64, 4, 2, 128
    q = torch.randn(batch_size * 2, nheads, d, device=device, dtype=torch.bfloat16)
    k_cache, v_cache = (
        torch.randn(
            batch_size, page_size, nheads_kv, d, device=device, dtype=torch.bfloat16
        )
        for _ in range(2)
    )
    page_table = torch.arange(batch_size, dtype=torch.int32, device=device)[:, None]
    cu_seqlens_q = torch.tensor([0, 2, 4], dtype=torch.int32, device=device)
    cache_seqlens = torch.tensor([10, 20], dtype=torch.int32, device=device)
    with pytest.raises(RuntimeError, match="seqused"):
        torch.ops.sgl_kernel.fwd.default(
            q,
            k_cache,
            v_cache,
            None,
            cu_seqlens_q,
            cache_seqlens,
            2,
            20,
            page_table,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            d**-0.5,
            None,
            False,
            -1,
            -1,
            0.0,
            False,
            None,
            0,
            None,
            0,
            None,
            False,
            seqused_q=torch.tensor([2, 2], dtype=torch.int32, device=device),
        )


@pytest.mark.skipif(device.type != "xpu", reason="XPU not available")
def test_flash_attn_varlen_rejects_empty_batch():
    """cu_seqlens_q == [0] (no sequences) raises instead of dividing by zero on the host."""
    from sgl_kernel.flash_attn import flash_attn_varlen_func

    q = torch.randn(0, 4, 128, device=device, dtype=torch.bfloat16)
    cu = torch.zeros(1, dtype=torch.int32, device=device)
    with pytest.raises(RuntimeError, match="empty batch"):
        flash_attn_varlen_func(
            q, q, q, cu_seqlens_q=cu, cu_seqlens_k=cu, max_seqlen_q=16, max_seqlen_k=16
        )


@pytest.mark.skipif(device.type != "xpu", reason="XPU not available")
@pytest.mark.parametrize("which", ["q", "k"])
def test_flash_attn_varlen_seqused_negative_is_empty(which):
    """A negative seqused counts as an empty sequence: its rows come back zero
    and nothing past out is written (an unclamped negative length wraps the 2D
    block extents and overruns out)."""
    from sgl_kernel.flash_attn import flash_attn_varlen_func

    if is_cri_device():
        pytest.skip("Xe35 does not support seqused_q / seqused_k")
    batch_size, max_len, nheads, nheads_kv, d = 2, 16, 4, 2, 128
    q = torch.randn(
        batch_size * max_len, nheads, d, device=device, dtype=torch.bfloat16
    )
    k, v = (
        torch.randn(
            batch_size * max_len, nheads_kv, d, device=device, dtype=torch.bfloat16
        )
        for _ in range(2)
    )
    cu = torch.arange(
        0, (batch_size + 1) * max_len, max_len, dtype=torch.int32, device=device
    )
    storage = torch.full(
        (batch_size * max_len + 112, nheads, d), 77.0, device=device, dtype=q.dtype
    )
    out = storage[: batch_size * max_len]
    lens = torch.tensor([-5, max_len], dtype=torch.int32, device=device)
    flash_attn_varlen_func(
        q,
        k,
        v,
        cu_seqlens_q=cu,
        cu_seqlens_k=cu,
        max_seqlen_q=max_len,
        max_seqlen_k=max_len,
        out=out,
        **{f"seqused_{which}": lens},
    )
    torch.xpu.synchronize()
    assert (storage[batch_size * max_len :] == 77.0).all(), "wrote past out"
    assert (out[:max_len] == 0).all(), "a negative length is an empty sequence"


@pytest.mark.skipif(device.type != "xpu", reason="XPU not available")
@pytest.mark.parametrize(
    "causal,local,seqlen_q",
    [
        (causal, local, seqlen_q)
        for (causal, local), seqlen_q in itertools.product(
            [(False, False), (False, True), (True, False)], [1, 128]
        )
        if not (local and seqlen_q == 1)
    ],
)
@pytest.mark.parametrize(
    "head_dim,use_sinks",
    [
        (head_dim, use_sinks)
        for head_dim, use_sinks in itertools.product([64, 128, 256], [False, True])
        if _is_supported_attention_case(head_dim, True)
        and not (use_sinks and head_dim != 64)
    ],
)
@pytest.mark.parametrize("page_size", [64, 128])
def test_flash_attention_paged_smoke(
    causal, local, use_sinks, head_dim, seqlen_q, page_size
):
    from sgl_kernel.flash_attn import flash_attn_with_kvcache

    skip_unsupported_attention_case(head_dim, True)
    if use_sinks and head_dim != 64:
        pytest.skip("sinks require head_dim 64")
    if local and seqlen_q == 1:
        pytest.skip("local-window coverage uses seqlen_q > 1")

    batch, seqlen_k, nheads_q, nheads_kv = 2, 128, 4, 2
    num_pages_per_seq = seqlen_k // page_size
    torch.manual_seed(0)
    q = torch.randn(
        batch, seqlen_q, nheads_q, head_dim, device=device, dtype=torch.bfloat16
    )
    k_cache = torch.randn(
        batch * num_pages_per_seq,
        page_size,
        nheads_kv,
        head_dim,
        device=device,
        dtype=torch.bfloat16,
    )
    v_cache = torch.randn_like(k_cache)
    page_table = torch.arange(
        batch * num_pages_per_seq, dtype=torch.int32, device=device
    ).view(batch, num_pages_per_seq)
    cache_seqlens = torch.full((batch,), seqlen_k, dtype=torch.int32, device=device)
    cu_seqlens_q = torch.arange(batch + 1, dtype=torch.int32, device=device) * seqlen_q
    sinks = torch.randn(nheads_q, device=device, dtype=q.dtype) if use_sinks else None
    window_size = (1, 0) if local else (-1, -1)
    out = flash_attn_with_kvcache(
        q.view(batch * seqlen_q, nheads_q, head_dim),
        k_cache,
        v_cache,
        cache_seqlens=cache_seqlens,
        page_table=page_table,
        cu_seqlens_q=cu_seqlens_q,
        max_seqlen_q=seqlen_q,
        max_seqlen_k=seqlen_k,
        softmax_scale=head_dim**-0.5,
        causal=causal,
        window_size=window_size,
        sinks=sinks,
        rotary_interleaved=False,
    )
    torch.xpu.synchronize()
    k_ref = k_cache.cpu()[page_table.cpu().long()].flatten(1, 2)
    v_ref = v_cache.cpu()[page_table.cpu().long()].flatten(1, 2)
    reference, _ = attention_ref(
        q.cpu(),
        k_ref,
        v_ref,
        head_dim**-0.5,
        sink=sinks.cpu() if sinks is not None else None,
        causal=causal,
        window_size=window_size,
        upcast=True,
    )
    baseline, _ = attention_ref(
        q.cpu(),
        k_ref,
        v_ref,
        head_dim**-0.5,
        sink=sinks.cpu() if sinks is not None else None,
        causal=causal,
        window_size=window_size,
        upcast=False,
    )
    kernel_diff = (
        (out.view_as(reference).cpu().float() - reference.float()).abs().max().item()
    )
    baseline_diff = (baseline.float() - reference.float()).abs().max().item()
    assert kernel_diff <= 2 * baseline_diff + 1e-5


@pytest.mark.skipif(device.type != "xpu", reason="XPU not available")
@pytest.mark.parametrize("fp8_dtype", [torch.float8_e4m3fn, torch.float8_e5m2])
@pytest.mark.parametrize("head_dim", [64, 128, 256])
@pytest.mark.parametrize("seqlen_q", [1, 16])
@pytest.mark.parametrize("capture_graph", [False, True])
def test_flash_attention_fp8_full_qkv(fp8_dtype, head_dim, seqlen_q, capture_graph):
    from sgl_kernel.flash_attn import flash_attn_with_kvcache

    skip_unsupported_attention_case(head_dim, True, fp8_dtype, full_fp8=True)
    batch, seqlen_k, page_size, nheads_q, nheads_kv = 1, 96, 64, 2, 1
    torch.manual_seed(1)

    def quantize(tensor):
        info = torch.finfo(fp8_dtype)
        scale = (tensor.abs().amax().float() / info.max).clamp_min(
            torch.finfo(torch.float32).tiny
        )
        return (tensor.float() / scale).clamp(info.min, info.max).to(fp8_dtype), (
            scale if capture_graph else scale.cpu()
        )

    q_bf16 = torch.randn(
        batch, seqlen_q, nheads_q, head_dim, device=device, dtype=torch.bfloat16
    )
    k_bf16 = torch.randn(
        2, page_size, nheads_kv, head_dim, device=device, dtype=torch.bfloat16
    )
    v_bf16 = torch.randn_like(k_bf16)
    q_fp8, q_descale = quantize(q_bf16)
    k_cache, k_descale = quantize(k_bf16)
    v_cache, v_descale = quantize(v_bf16)
    page_table = torch.tensor([[1, 0]], dtype=torch.int32, device=device)
    cache_seqlens = torch.tensor([seqlen_k], dtype=torch.int32, device=device)
    cu_seqlens_q = torch.tensor([0, seqlen_q], dtype=torch.int32, device=device)

    out = flash_attn_with_kvcache(
        q_fp8.view(batch * seqlen_q, nheads_q, head_dim),
        k_cache,
        v_cache,
        cache_seqlens=cache_seqlens,
        page_table=page_table,
        cu_seqlens_q=cu_seqlens_q,
        max_seqlen_q=seqlen_q,
        max_seqlen_k=seqlen_k,
        q_descale=q_descale,
        k_descale=k_descale,
        v_descale=v_descale,
        softmax_scale=head_dim**-0.5,
        rotary_interleaved=False,
    )
    torch.xpu.synchronize()

    if capture_graph:
        graph = torch.xpu.XPUGraph()
        with torch.xpu.graph(graph):
            captured_out = flash_attn_with_kvcache(
                q_fp8.view(batch * seqlen_q, nheads_q, head_dim),
                k_cache,
                v_cache,
                cache_seqlens=cache_seqlens,
                page_table=page_table,
                cu_seqlens_q=cu_seqlens_q,
                max_seqlen_q=seqlen_q,
                max_seqlen_k=seqlen_k,
                q_descale=q_descale,
                k_descale=k_descale,
                v_descale=v_descale,
                softmax_scale=head_dim**-0.5,
                rotary_interleaved=False,
            )
        graph.replay()
        torch.xpu.synchronize()
        torch.testing.assert_close(captured_out.float(), out.float())

    q_ref = (q_fp8.float().cpu() * q_descale.cpu()).to(torch.bfloat16)
    k_ref = (
        (k_cache.float().cpu() * k_descale.cpu())[page_table.cpu().long()]
        .flatten(1, 2)[:, :seqlen_k]
        .to(torch.bfloat16)
    )
    v_ref = (
        (v_cache.float().cpu() * v_descale.cpu())[page_table.cpu().long()]
        .flatten(1, 2)[:, :seqlen_k]
        .to(torch.bfloat16)
    )
    expected, _ = attention_ref(q_ref, k_ref, v_ref, head_dim**-0.5, upcast=True)
    assert out.dtype == fp8_dtype
    torch.testing.assert_close(
        out.view_as(expected).float().cpu(),
        expected.float(),
        atol=0.25 if fp8_dtype == torch.float8_e5m2 else 0.06,
        rtol=0.08,
    )


def _paged_varlen_fp32_ref(
    q_ragged: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    page_table: torch.Tensor,
    q_lens: list[int],
    k_lens: list[int],
    softmax_scale: float,
    causal: bool,
    window_size=(-1, -1),
) -> tuple[torch.Tensor, torch.Tensor]:
    """Independent FP32 PyTorch reference for paged varlen attention."""
    total_q, nheads_q, head_dim = q_ragged.shape
    page_size = k_cache.shape[1]
    nheads_kv = k_cache.shape[2]
    head_dim_v = v_cache.shape[-1]
    gqa_group = nheads_q // nheads_kv

    out_ref = torch.empty(
        (total_q, nheads_q, head_dim_v), dtype=torch.float32, device="cpu"
    )
    lse_ref = torch.empty((nheads_q, total_q), dtype=torch.float32, device="cpu")
    q_cpu = q_ragged.detach().cpu().float()
    k_cpu = k_cache.detach().cpu().float()
    v_cpu = v_cache.detach().cpu().float()
    pt_cpu = page_table.detach().cpu().long()

    q_offset = 0
    for b, (ql, kl) in enumerate(zip(q_lens, k_lens)):
        if ql <= 0:
            continue
        num_pages = (kl + page_size - 1) // page_size
        pages = pt_cpu[b, :num_pages]
        k_seq = k_cpu[pages].reshape(-1, nheads_kv, head_dim)[:kl]
        v_seq = v_cpu[pages].reshape(-1, nheads_kv, head_dim_v)[:kl]
        k_seq = k_seq.repeat_interleave(gqa_group, dim=1)
        v_seq = v_seq.repeat_interleave(gqa_group, dim=1)
        q_seq = q_cpu[q_offset : q_offset + ql]

        scores = torch.einsum("qhd,khd->hqk", q_seq, k_seq) * softmax_scale
        window_left, window_right = window_size
        if causal:
            window_right = 0
        if window_left >= 0 or window_right >= 0:
            row_idx = torch.arange(ql).unsqueeze(1) + (kl - ql)
            col_idx = torch.arange(kl).unsqueeze(0)
            if window_left >= 0:
                scores = scores.masked_fill(
                    col_idx < row_idx - window_left, float("-inf")
                )
            if window_right >= 0:
                scores = scores.masked_fill(
                    col_idx > row_idx + window_right, float("-inf")
                )
        lse_ref[:, q_offset : q_offset + ql] = torch.logsumexp(scores, dim=-1)
        probs = torch.softmax(scores, dim=-1)
        out_ref[q_offset : q_offset + ql] = torch.einsum("hqk,khd->qhd", probs, v_seq)
        q_offset += ql

    return out_ref.to(device=q_ragged.device, dtype=q_ragged.dtype), lse_ref.to(
        device=q_ragged.device
    )


def _zero_slot_tolerances(dtype, *, is_lse=False):
    if is_lse:
        assert dtype == torch.float32
        # The measured FP32 LSE max error is 9.54e-07.
        return {"atol": 1e-5, "rtol": 1e-5}
    assert dtype == torch.bfloat16
    # BMG measured BF16 causal max error 1.5625e-2 (~2 ULPs) and
    # FP8 e4m3 dequantized-reference max error 7.8125e-3.
    return {"atol": 2e-2, "rtol": 1.5e-2}


@pytest.mark.skipif(device.type != "xpu", reason="XPU not available")
@pytest.mark.parametrize("causal", [True, False])
@pytest.mark.parametrize("max_seqlen_k", [1024, 4096])
@pytest.mark.parametrize("layout_case", ["partial_bucket", "full_bucket", "mixed_q1"])
@pytest.mark.parametrize("return_lse", [False, True])
def test_flash_attn_with_kvcache_zero_seqlen_q_sentinel_slots(
    causal, max_seqlen_k, layout_case, return_lse
):
    """Ensure zero-length sentinel request slots (seqlen_q == 0) in full prefill
    graphs do not trigger NaN writes or out-of-bounds memory corruption."""
    if return_lse and is_cri_device():
        pytest.skip("Xe35 does not support LSE")
    from sgl_kernel.flash_attn import flash_attn_with_kvcache

    torch.manual_seed(7)
    bucket_tokens = 64
    canary_rows = 16
    page_size = 64
    num_pages = 64
    nheads_q, nheads_kv, head_dim = 8, 2, 128
    max_pages_per_seq = max_seqlen_k // page_size

    q_bucket = torch.randn(
        bucket_tokens, nheads_q, head_dim, device=device, dtype=torch.bfloat16
    )
    k_cache = torch.randn(
        num_pages, page_size, nheads_kv, head_dim, device=device, dtype=torch.bfloat16
    )
    v_cache = torch.randn_like(k_cache)

    if layout_case == "partial_bucket":
        active_q_lens = [40]
        active_k_lens = [40]
    elif layout_case == "full_bucket":
        active_q_lens = [64]
        active_k_lens = [64]
    else:
        active_q_lens = [1, 24]
        active_k_lens = [37, 56]

    req_slots = 4
    raw_q = sum(active_q_lens)
    padded_q_lens = active_q_lens + [0] * (req_slots - len(active_q_lens))
    padded_k_lens = active_k_lens + [0] * (req_slots - len(active_k_lens))

    cu_seqlens_q = torch.zeros(req_slots + 1, dtype=torch.int32, device=device)
    cu_seqlens_q[1:] = torch.tensor(
        padded_q_lens, dtype=torch.int32, device=device
    ).cumsum(0)
    cache_seqlens = torch.tensor(padded_k_lens, dtype=torch.int32, device=device)
    page_table = torch.zeros(
        (req_slots, max_pages_per_seq), dtype=torch.int32, device=device
    )
    for i in range(len(active_q_lens)):
        page_table[i, 0] = i + 1

    canary_val = 7.0
    out_backing = torch.full(
        (bucket_tokens + canary_rows, nheads_q, head_dim),
        canary_val,
        device=device,
        dtype=torch.bfloat16,
    )
    out_view = out_backing[:bucket_tokens]

    ret = flash_attn_with_kvcache(
        q=q_bucket,
        k_cache=k_cache,
        v_cache=v_cache,
        page_table=page_table,
        cache_seqlens=cache_seqlens,
        cu_seqlens_q=cu_seqlens_q,
        max_seqlen_q=bucket_tokens,
        max_seqlen_k=max_seqlen_k,
        softmax_scale=head_dim**-0.5,
        causal=causal,
        out=out_view,
        return_softmax_lse=return_lse,
    )
    if return_lse:
        _, lse, *_ = ret
        assert torch.isfinite(lse[:, :raw_q]).all()

    pt_ref, lse_pt_ref = _paged_varlen_fp32_ref(
        q_bucket[:raw_q],
        k_cache,
        v_cache,
        page_table[: len(active_q_lens)],
        active_q_lens,
        active_k_lens,
        head_dim**-0.5,
        causal,
    )
    active_cu_q = cu_seqlens_q[: len(active_q_lens) + 1].contiguous()
    active_sk = cache_seqlens[: len(active_q_lens)].contiguous()
    active_pt = page_table[: len(active_q_lens)].contiguous()
    ref = flash_attn_with_kvcache(
        q=q_bucket[:raw_q],
        k_cache=k_cache,
        v_cache=v_cache,
        page_table=active_pt,
        cache_seqlens=active_sk,
        cu_seqlens_q=active_cu_q,
        max_seqlen_q=max(active_q_lens),
        max_seqlen_k=max_seqlen_k,
        softmax_scale=head_dim**-0.5,
        causal=causal,
    )
    torch.xpu.synchronize()
    torch.testing.assert_close(
        out_view[:raw_q], pt_ref, **_zero_slot_tolerances(out_view.dtype)
    )
    torch.testing.assert_close(
        out_view[:raw_q], ref, **_zero_slot_tolerances(out_view.dtype)
    )
    if return_lse:
        torch.testing.assert_close(
            lse[:, :raw_q], lse_pt_ref, **_zero_slot_tolerances(lse.dtype, is_lse=True)
        )
    if raw_q < bucket_tokens:
        assert torch.all(out_view[raw_q:] == canary_val).item()
    assert torch.all(out_backing[bucket_tokens:] == canary_val).item()


@pytest.mark.skipif(device.type != "xpu", reason="XPU not available")
def test_flash_attn_fp8_zero_seqlen_q_sentinel_slots():
    if is_cri_device():
        pytest.skip("Xe35 supports full-QKV FP8 rather than BF16-Q/FP8-KV")
    from sgl_kernel.flash_attn import flash_attn_with_kvcache

    torch.manual_seed(29)
    fp8_dtype = torch.float8_e4m3fn
    fp8_info = torch.finfo(fp8_dtype)
    page_size = 64
    nheads_q, nheads_kv, head_dim = 8, 2, 128
    num_pages = 8
    softmax_scale = head_dim**-0.5

    k_ref = torch.randn(
        num_pages, page_size, nheads_kv, head_dim, device=device, dtype=torch.float32
    )
    v_ref = torch.randn_like(k_ref)

    def quantize(tensor):
        scale = (tensor.abs().amax() / fp8_info.max).clamp_min(
            torch.finfo(torch.float32).tiny
        )
        quantized = (tensor / scale).clamp(fp8_info.min, fp8_info.max).to(fp8_dtype)
        return quantized, scale.reshape(1).contiguous()

    k_cache, k_descale = quantize(k_ref)
    v_cache, v_descale = quantize(v_ref)
    k_deq = k_cache.float() * k_descale
    v_deq = v_cache.float() * v_descale
    page_table = torch.tensor(
        [[0, 1], [2, 3], [4, 5], [6, 7]], dtype=torch.int32, device=device
    )
    canary_val = 7.0

    # Mix decode and prefill requests with two zero-length slots. This reaches
    # the paged chunkprefill path and checks that FP8 K/V descales are forwarded
    # while empty batches remain untouched.
    q_prefill = torch.randn(25, nheads_q, head_dim, device=device, dtype=torch.bfloat16)
    cu_q_prefill = torch.tensor([0, 1, 25, 25, 25], dtype=torch.int32, device=device)
    cache_seqlens_prefill = torch.tensor(
        [37, 56, 0, 0], dtype=torch.int32, device=device
    )
    prefill_backing = torch.full(
        (25 + 8, nheads_q, head_dim),
        canary_val,
        device=device,
        dtype=torch.bfloat16,
    )
    prefill_out = prefill_backing[:25]
    flash_attn_with_kvcache(
        q=q_prefill,
        k_cache=k_cache,
        v_cache=v_cache,
        page_table=page_table,
        cache_seqlens=cache_seqlens_prefill,
        cu_seqlens_q=cu_q_prefill,
        max_seqlen_q=24,
        max_seqlen_k=2 * page_size,
        softmax_scale=softmax_scale,
        causal=True,
        k_descale=k_descale,
        v_descale=v_descale,
        out=prefill_out,
    )
    prefill_ref, _ = _paged_varlen_fp32_ref(
        q_prefill,
        k_deq,
        v_deq,
        page_table[:2],
        [1, 24],
        [37, 56],
        softmax_scale,
        True,
    )
    prefill_baseline = flash_attn_with_kvcache(
        q=q_prefill,
        k_cache=k_cache,
        v_cache=v_cache,
        page_table=page_table[:2].contiguous(),
        cache_seqlens=cache_seqlens_prefill[:2].contiguous(),
        cu_seqlens_q=torch.tensor([0, 1, 25], dtype=torch.int32, device=device),
        max_seqlen_q=24,
        max_seqlen_k=2 * page_size,
        softmax_scale=softmax_scale,
        causal=True,
        k_descale=k_descale,
        v_descale=v_descale,
    )
    torch.xpu.synchronize()
    assert torch.isfinite(prefill_out).all().item()
    torch.testing.assert_close(
        prefill_out,
        prefill_ref,
        **_zero_slot_tolerances(prefill_out.dtype),
    )
    torch.testing.assert_close(
        prefill_out,
        prefill_baseline,
        **_zero_slot_tolerances(prefill_out.dtype),
    )
    assert torch.all(prefill_backing[25:] == canary_val).item()

    q_decode = torch.randn(2, nheads_q, head_dim, device=device, dtype=torch.bfloat16)
    cu_q_decode = torch.tensor([0, 1, 1, 2, 2], dtype=torch.int32, device=device)
    cache_seqlens_decode = torch.tensor(
        [33, 0, 75, 0], dtype=torch.int32, device=device
    )
    decode_ref, _ = _paged_varlen_fp32_ref(
        q_decode,
        k_deq,
        v_deq,
        page_table[[0, 2]],
        [1, 1],
        [33, 75],
        softmax_scale,
        True,
    )
    decode_baseline = flash_attn_with_kvcache(
        q=q_decode,
        k_cache=k_cache,
        v_cache=v_cache,
        page_table=page_table[[0, 2]].contiguous(),
        cache_seqlens=cache_seqlens_decode[[0, 2]].contiguous(),
        cu_seqlens_q=torch.tensor([0, 1, 2], dtype=torch.int32, device=device),
        max_seqlen_q=1,
        max_seqlen_k=2 * page_size,
        softmax_scale=softmax_scale,
        causal=True,
        num_splits=1,
        k_descale=k_descale,
        v_descale=v_descale,
    )
    decode_backing = torch.full(
        (2 + 8, nheads_q, head_dim),
        canary_val,
        device=device,
        dtype=torch.bfloat16,
    )
    decode_out = decode_backing[:2]
    for num_splits in (0, 1):
        decode_backing.fill_(canary_val)
        flash_attn_with_kvcache(
            q=q_decode,
            k_cache=k_cache,
            v_cache=v_cache,
            page_table=page_table,
            cache_seqlens=cache_seqlens_decode,
            cu_seqlens_q=cu_q_decode,
            max_seqlen_q=1,
            max_seqlen_k=2 * page_size,
            softmax_scale=softmax_scale,
            causal=True,
            num_splits=num_splits,
            k_descale=k_descale,
            v_descale=v_descale,
            out=decode_out,
        )
        torch.xpu.synchronize()
        assert torch.isfinite(decode_out).all().item()
        torch.testing.assert_close(
            decode_out,
            decode_ref,
            **_zero_slot_tolerances(decode_out.dtype),
        )
        torch.testing.assert_close(
            decode_out,
            decode_baseline,
            **_zero_slot_tolerances(decode_out.dtype),
        )
        assert torch.all(decode_backing[2:] == canary_val).item()


@pytest.mark.skipif(device.type != "xpu", reason="XPU not available")
@pytest.mark.parametrize("causal", [True, False])
@pytest.mark.parametrize("max_seqlen_k", [1024, 4096])
@pytest.mark.parametrize(
    "window_size",
    [
        (-1, -1),
        (255, 0),
        (2**31 - 1, 0),
    ],
)
def test_flash_attn_decode_and_xpu_graph_zero_seqlen_q_slots(
    causal, max_seqlen_k, window_size
):
    """Test direct decode (max_seqlen_q == 1) and XPUGraph capture/replay when
    some batch slots have seqlen_q == 0."""
    from sgl_kernel.flash_attn import flash_attn_with_kvcache

    torch.manual_seed(11)
    page_size = 64
    num_pages = max(32, max_seqlen_k // page_size + 4)
    nheads_q, nheads_kv, head_dim = 8, 2, 128
    max_pages_per_seq = max_seqlen_k // page_size

    k_cache = torch.randn(
        num_pages, page_size, nheads_kv, head_dim, device=device, dtype=torch.bfloat16
    )
    v_cache = torch.randn_like(k_cache)

    # 1. Direct decode (max_seqlen_q == 1) with interleaved & trailing zero-len slots.
    # When max_seqlen_k == 4096 (> 32 * 64 = 2048), slot 2 has sk=2100 (> 2048)
    # so num_splits=0 actually exercises the two-stage SplitKV + ReduceSplitK path.
    long_sk = 2100 if max_seqlen_k >= 2112 else 75
    long_pages = (long_sk + page_size - 1) // page_size
    q_decode = torch.randn(2, nheads_q, head_dim, device=device, dtype=torch.bfloat16)
    cu_q_decode = torch.tensor([0, 1, 1, 2, 2], dtype=torch.int32, device=device)
    sk_decode = torch.tensor([33, 0, long_sk, 0], dtype=torch.int32, device=device)
    pt_decode = torch.zeros((4, max_pages_per_seq), dtype=torch.int32, device=device)
    pt_decode[0, 0] = 1
    pt_decode[2, :long_pages] = torch.arange(
        2, 2 + long_pages, dtype=torch.int32, device=device
    )

    canary_val = -3.5
    decode_backing = torch.full(
        (6, nheads_q, head_dim), canary_val, device=device, dtype=torch.bfloat16
    )
    decode_out = decode_backing[:2]
    pt_ref_decode, lse_pt_ref = _paged_varlen_fp32_ref(
        q_decode,
        k_cache,
        v_cache,
        pt_decode[[0, 2]],
        [1, 1],
        [33, long_sk],
        head_dim**-0.5,
        causal,
        window_size,
    )
    for num_splits in (0, 1, 4):
        decode_backing.fill_(canary_val)
        flash_attn_with_kvcache(
            q=q_decode,
            k_cache=k_cache,
            v_cache=v_cache,
            page_table=pt_decode,
            cache_seqlens=sk_decode,
            cu_seqlens_q=cu_q_decode,
            max_seqlen_q=1,
            max_seqlen_k=max_seqlen_k,
            softmax_scale=head_dim**-0.5,
            causal=causal,
            window_size=window_size,
            num_splits=num_splits,
            out=decode_out,
        )
        ref_decode = flash_attn_with_kvcache(
            q=q_decode,
            k_cache=k_cache,
            v_cache=v_cache,
            page_table=pt_decode[[0, 2]].contiguous(),
            cache_seqlens=sk_decode[[0, 2]].contiguous(),
            cu_seqlens_q=torch.tensor([0, 1, 2], dtype=torch.int32, device=device),
            max_seqlen_q=1,
            max_seqlen_k=max_seqlen_k,
            softmax_scale=head_dim**-0.5,
            causal=causal,
            window_size=window_size,
            num_splits=num_splits,
        )
        torch.xpu.synchronize()
        torch.testing.assert_close(
            decode_out, pt_ref_decode, **_zero_slot_tolerances(decode_out.dtype)
        )
        torch.testing.assert_close(
            decode_out, ref_decode, **_zero_slot_tolerances(decode_out.dtype)
        )
        assert torch.all(decode_backing[2:] == canary_val).item()
        if window_size == (-1, -1) and not is_cri_device():
            decode_backing.fill_(canary_val)
            _, decode_lse = flash_attn_with_kvcache(
                q=q_decode,
                k_cache=k_cache,
                v_cache=v_cache,
                page_table=pt_decode,
                cache_seqlens=sk_decode,
                cu_seqlens_q=cu_q_decode,
                max_seqlen_q=1,
                max_seqlen_k=max_seqlen_k,
                softmax_scale=head_dim**-0.5,
                causal=causal,
                window_size=window_size,
                num_splits=num_splits,
                out=decode_out,
                return_softmax_lse=True,
            )
            torch.xpu.synchronize()
            assert torch.isfinite(decode_lse).all().item()
            torch.testing.assert_close(
                decode_lse,
                lse_pt_ref,
                **_zero_slot_tolerances(decode_lse.dtype, is_lse=True),
            )
            torch.testing.assert_close(
                decode_out, pt_ref_decode, **_zero_slot_tolerances(decode_out.dtype)
            )
            assert torch.all(decode_backing[2:] == canary_val).item()

    # 2. XPUGraph capture at full bucket [64, 0, 0, 0] and replay at [1, 24, 0, 0]
    bucket_tokens = 64
    q_graph = torch.randn(
        bucket_tokens, nheads_q, head_dim, device=device, dtype=torch.bfloat16
    )
    cu_q_graph = torch.tensor([0, 64, 64, 64, 64], dtype=torch.int32, device=device)
    sk_graph = torch.tensor([64, 0, 0, 0], dtype=torch.int32, device=device)
    pt_graph = torch.zeros((4, max_pages_per_seq), dtype=torch.int32, device=device)
    pt_graph[0, 0] = 4
    graph_backing = torch.full(
        (bucket_tokens + 8, nheads_q, head_dim),
        canary_val,
        device=device,
        dtype=torch.bfloat16,
    )
    graph_out = graph_backing[:bucket_tokens]

    # Warmup before XPUGraph capture
    for _ in range(2):
        flash_attn_with_kvcache(
            q=q_graph,
            k_cache=k_cache,
            v_cache=v_cache,
            page_table=pt_graph,
            cache_seqlens=sk_graph,
            cu_seqlens_q=cu_q_graph,
            max_seqlen_q=bucket_tokens,
            max_seqlen_k=max_seqlen_k,
            softmax_scale=head_dim**-0.5,
            causal=causal,
            window_size=window_size,
            out=graph_out,
        )
    torch.xpu.synchronize()

    graph = torch.xpu.XPUGraph()
    with torch.xpu.graph(graph):
        flash_attn_with_kvcache(
            q=q_graph,
            k_cache=k_cache,
            v_cache=v_cache,
            page_table=pt_graph,
            cache_seqlens=sk_graph,
            cu_seqlens_q=cu_q_graph,
            max_seqlen_q=bucket_tokens,
            max_seqlen_k=max_seqlen_k,
            softmax_scale=head_dim**-0.5,
            causal=causal,
            window_size=window_size,
            out=graph_out,
        )

    # Mutate metadata in-place for replay: 1 decode-len request + 1 prefill request + 2 empty slots
    graph_backing.fill_(canary_val)
    cu_q_graph.copy_(torch.tensor([0, 1, 25, 25, 25], dtype=torch.int32, device=device))
    sk_graph.copy_(torch.tensor([29, 48, 0, 0], dtype=torch.int32, device=device))
    pt_graph.zero_()
    pt_graph[0, 0] = 5
    pt_graph[1, 0] = 6

    graph.replay()
    ref_replay = flash_attn_with_kvcache(
        q=q_graph[:25],
        k_cache=k_cache,
        v_cache=v_cache,
        page_table=pt_graph[:2].contiguous(),
        cache_seqlens=sk_graph[:2].contiguous(),
        cu_seqlens_q=cu_q_graph[:3].contiguous(),
        max_seqlen_q=24,
        max_seqlen_k=max_seqlen_k,
        softmax_scale=head_dim**-0.5,
        causal=causal,
        window_size=window_size,
    )
    pt_ref_replay, _ = _paged_varlen_fp32_ref(
        q_graph[:25],
        k_cache,
        v_cache,
        pt_graph[:2],
        [1, 24],
        [29, 48],
        head_dim**-0.5,
        causal,
        window_size,
    )
    torch.xpu.synchronize()
    torch.testing.assert_close(
        graph_out[:25], pt_ref_replay, **_zero_slot_tolerances(graph_out.dtype)
    )
    torch.testing.assert_close(
        graph_out[:25], ref_replay, **_zero_slot_tolerances(graph_out.dtype)
    )
    assert torch.all(graph_out[25:] == canary_val).item()
    assert torch.all(graph_backing[bucket_tokens:] == canary_val).item()


@pytest.mark.skipif(device.type != "xpu", reason="XPU not available")
def test_flash_attn_chunkprefill_negative_seqlens_q_are_skipped():
    if is_cri_device():
        pytest.skip("Negative seqlen_q skip masks are specific to Xe20 chunkprefill")
    from sgl_kernel.flash_attn import flash_attn_with_kvcache

    torch.manual_seed(31)
    page_size = 64
    nheads_q, nheads_kv, head_dim = 8, 2, 128
    q = torch.randn(4, nheads_q, head_dim, device=device, dtype=torch.bfloat16)
    k_cache = torch.randn(
        3, page_size, nheads_kv, head_dim, device=device, dtype=torch.bfloat16
    )
    v_cache = torch.randn_like(k_cache)
    page_table = torch.tensor([[0], [1], [2]], dtype=torch.int32, device=device)
    cache_seqlens = torch.tensor([37, 48, 0], dtype=torch.int32, device=device)
    # Deliberately unsupported metadata: this locks down skip-mask defense for
    # negative/zero lengths without corrupting valid rows or the canary tail.
    cu_seqlens_q = torch.tensor([0, 4, 2, 2], dtype=torch.int32, device=device)
    canary_val = 7.0
    out_backing = torch.full(
        (4 + 8, nheads_q, head_dim), canary_val, device=device, dtype=torch.bfloat16
    )
    out = out_backing[:4]

    flash_attn_with_kvcache(
        q=q,
        k_cache=k_cache,
        v_cache=v_cache,
        page_table=page_table,
        cache_seqlens=cache_seqlens,
        cu_seqlens_q=cu_seqlens_q,
        max_seqlen_q=4,
        max_seqlen_k=page_size,
        softmax_scale=head_dim**-0.5,
        causal=True,
        out=out,
    )
    reference, _ = _paged_varlen_fp32_ref(
        q,
        k_cache,
        v_cache,
        page_table[:1],
        [4],
        [37],
        head_dim**-0.5,
        True,
    )
    baseline = flash_attn_with_kvcache(
        q=q,
        k_cache=k_cache,
        v_cache=v_cache,
        page_table=page_table[:1].contiguous(),
        cache_seqlens=cache_seqlens[:1].contiguous(),
        cu_seqlens_q=torch.tensor([0, 4], dtype=torch.int32, device=device),
        max_seqlen_q=4,
        max_seqlen_k=page_size,
        softmax_scale=head_dim**-0.5,
        causal=True,
    )
    torch.xpu.synchronize()
    assert torch.isfinite(out).all().item()
    torch.testing.assert_close(out, reference, **_zero_slot_tolerances(out.dtype))
    torch.testing.assert_close(out, baseline, **_zero_slot_tolerances(out.dtype))
    assert torch.all(out_backing[4:] == canary_val).item()


@pytest.mark.skipif(device.type != "xpu", reason="XPU not available")
@pytest.mark.parametrize("max_seqlen_q", [1, 64])
@pytest.mark.parametrize("num_splits", [0, 1])
def test_flash_attn_paged_empty_batch_rejected(max_seqlen_q, num_splits):
    """A paged empty batch must raise before split-KV can divide by batch size."""
    from sgl_kernel.flash_attn import flash_attn_with_kvcache

    page_size = 64
    q = torch.empty((0, 8, 128), dtype=torch.bfloat16, device=device)
    k_cache = torch.empty((0, page_size, 2, 128), dtype=torch.bfloat16, device=device)
    v_cache = torch.empty_like(k_cache)
    cu_seqlens_q = torch.zeros(1, dtype=torch.int32, device=device)
    cache_seqlens = torch.empty((0,), dtype=torch.int32, device=device)
    page_table = torch.empty((0, 1), dtype=torch.int32, device=device)

    if is_cri_device():
        error_pattern = r"^flash_attentionXe35: empty batch is not supported$"
    else:
        error_pattern = r"^flash_attentionXe20: empty batch is not supported$"

    with pytest.raises(RuntimeError, match=error_pattern):
        flash_attn_with_kvcache(
            q=q,
            k_cache=k_cache,
            v_cache=v_cache,
            page_table=page_table,
            cache_seqlens=cache_seqlens,
            cu_seqlens_q=cu_seqlens_q,
            max_seqlen_q=max_seqlen_q,
            max_seqlen_k=page_size,
            softmax_scale=128**-0.5,
            causal=True,
            num_splits=num_splits,
        )


@pytest.mark.skipif(device.type != "xpu", reason="XPU not available")
@pytest.mark.parametrize("max_seqlen_q", [1, 2])
def test_flash_attn_zero_kv_heads_rejected(max_seqlen_q):
    from sgl_kernel.flash_attn import flash_attn_with_kvcache

    q = torch.empty((max_seqlen_q, 8, 128), dtype=torch.bfloat16, device=device)
    k_cache = torch.empty((1, 64, 0, 128), dtype=torch.bfloat16, device=device)
    v_cache = torch.empty_like(k_cache)
    page_table = torch.zeros((1, 1), dtype=torch.int32, device=device)
    cache_seqlens = torch.ones((1,), dtype=torch.int32, device=device)
    cu_seqlens_q = torch.tensor([0, max_seqlen_q], dtype=torch.int32, device=device)

    with pytest.raises(RuntimeError, match="num_heads_k must be positive"):
        flash_attn_with_kvcache(
            q=q,
            k_cache=k_cache,
            v_cache=v_cache,
            page_table=page_table,
            cache_seqlens=cache_seqlens,
            cu_seqlens_q=cu_seqlens_q,
            max_seqlen_q=max_seqlen_q,
            max_seqlen_k=64,
            softmax_scale=128**-0.5,
            causal=True,
        )


@pytest.mark.skipif(device.type != "xpu", reason="XPU not available")
def test_flash_attn_decode_context_tier_limits():
    """Verify per-architecture decode non-split threshold queries and context
    tier derivations match the compiled XPU target (Xe20 vs Xe35)."""
    from sgl_kernel.flash_attn import (
        flash_attn_with_kvcache,
        get_decode_context_tier_limits,
        get_decode_max_nosplit_seqlen_k,
    )

    with pytest.raises(RuntimeError, match="page_size"):
        get_decode_max_nosplit_seqlen_k(0, 128)
    assert get_decode_context_tier_limits(32768, 64, ()) == ()

    if is_cri_device():
        # Xe35 uses the length heuristic even for non-paged decode; sinks never split.
        assert get_decode_max_nosplit_seqlen_k(1, 128, False) == 1023
        assert get_decode_max_nosplit_seqlen_k(1, 128, True) == -1
        assert get_decode_max_nosplit_seqlen_k(64, 128, False) == 1023
        assert get_decode_max_nosplit_seqlen_k(128, 128, False) == 1023
        assert get_decode_max_nosplit_seqlen_k(64, 64, True) == -1

        assert get_decode_context_tier_limits(32768, 128, ((128, -1, False),)) == (
            ("short", 1023),
        )
        assert get_decode_context_tier_limits(1023, 128, ((128, -1, False),)) == ()
        assert get_decode_context_tier_limits(32768, 64, ((64, -1, True),)) == ()
        assert get_decode_context_tier_limits(32768, 128, ((128, 511, False),)) == ()
    else:
        # Xe20's non-paged varlen decode path never uses split-KV.
        assert get_decode_max_nosplit_seqlen_k(1, 128, False) == -1
        # Paged decode stays non-split for <= 32 blocks when head_size_v < 512;
        # head_size_v >= 512 may split even at short lengths (0).
        assert get_decode_max_nosplit_seqlen_k(64, 128, False) == 2048
        assert get_decode_max_nosplit_seqlen_k(128, 128, False) == 4096
        assert get_decode_max_nosplit_seqlen_k(64, 64, True) == 2048
        assert get_decode_max_nosplit_seqlen_k(128, 512, False) == 0

        assert get_decode_context_tier_limits(32768, 128, ((128, -1),)) == (
            ("short", 4096),
        )
        assert get_decode_context_tier_limits(4096, 128, ((128, -1),)) == ()
        assert (
            get_decode_context_tier_limits(262144, 128, ((512, -1), (256, 1023))) == ()
        )
        assert get_decode_context_tier_limits(
            262144, 128, ((256, -1), (256, 1023))
        ) == (("short", 4096),)

    # Verify paged decode across the non-split / split-KV transition boundary
    threshold = get_decode_max_nosplit_seqlen_k(64, 128, False)
    assert threshold > 0
    page_size = 64
    max_seqlen_k = threshold + page_size
    num_pages = max_seqlen_k // page_size
    torch.manual_seed(19)
    q = torch.randn(1, 8, 128, device=device, dtype=torch.bfloat16)
    k_cache = torch.randn(
        num_pages, page_size, 2, 128, device=device, dtype=torch.bfloat16
    )
    v_cache = torch.randn_like(k_cache)
    page_table = torch.arange(num_pages, dtype=torch.int32, device=device).view(1, -1)
    cu_q = torch.tensor([0, 1], dtype=torch.int32, device=device)

    for sk in (threshold, threshold + 1):
        cache_seqlens = torch.tensor([sk], dtype=torch.int32, device=device)
        out_auto = flash_attn_with_kvcache(
            q=q,
            k_cache=k_cache,
            v_cache=v_cache,
            page_table=page_table,
            cache_seqlens=cache_seqlens,
            cu_seqlens_q=cu_q,
            max_seqlen_q=1,
            max_seqlen_k=sk,
            softmax_scale=128**-0.5,
            causal=True,
            num_splits=0,
        )
        out_nosplit = flash_attn_with_kvcache(
            q=q,
            k_cache=k_cache,
            v_cache=v_cache,
            page_table=page_table,
            cache_seqlens=cache_seqlens,
            cu_seqlens_q=cu_q,
            max_seqlen_q=1,
            max_seqlen_k=sk,
            softmax_scale=128**-0.5,
            causal=True,
            num_splits=1,
        )
        pt_ref_boundary, _ = _paged_varlen_fp32_ref(
            q,
            k_cache,
            v_cache,
            page_table,
            [1],
            [sk],
            128**-0.5,
            True,
        )
        torch.xpu.synchronize()
        torch.testing.assert_close(
            out_auto, pt_ref_boundary, **_zero_slot_tolerances(out_auto.dtype)
        )
        if sk == threshold:
            # Below/at threshold, auto (num_splits=0) must pick the exact non-split path
            assert torch.equal(out_auto, out_nosplit)
        else:
            torch.testing.assert_close(
                out_auto, out_nosplit, **_zero_slot_tolerances(out_auto.dtype)
            )

    # A finite left window clamps the effective sequence length to 512, so
    # both Xe20 (threshold 2048) and Xe35 (threshold 1023) must remain non-split.
    window_size = (511, 0)
    max_seqlen_k = 4096
    num_pages = max_seqlen_k // page_size
    q_window = torch.randn(1, 8, 128, device=device, dtype=torch.bfloat16)
    k_window = torch.randn(
        num_pages, page_size, 2, 128, device=device, dtype=torch.bfloat16
    )
    v_window = torch.randn_like(k_window)
    page_table_window = torch.arange(num_pages, dtype=torch.int32, device=device).view(
        1, -1
    )
    cu_q_window = torch.tensor([0, 1], dtype=torch.int32, device=device)
    cache_seqlens_window = torch.tensor(
        [max_seqlen_k], dtype=torch.int32, device=device
    )
    out_auto_window = flash_attn_with_kvcache(
        q=q_window,
        k_cache=k_window,
        v_cache=v_window,
        page_table=page_table_window,
        cache_seqlens=cache_seqlens_window,
        cu_seqlens_q=cu_q_window,
        max_seqlen_q=1,
        max_seqlen_k=max_seqlen_k,
        softmax_scale=128**-0.5,
        causal=True,
        window_size=window_size,
        num_splits=0,
    )
    out_nosplit_window = flash_attn_with_kvcache(
        q=q_window,
        k_cache=k_window,
        v_cache=v_window,
        page_table=page_table_window,
        cache_seqlens=cache_seqlens_window,
        cu_seqlens_q=cu_q_window,
        max_seqlen_q=1,
        max_seqlen_k=max_seqlen_k,
        softmax_scale=128**-0.5,
        causal=True,
        window_size=window_size,
        num_splits=1,
    )
    pt_ref_window, _ = _paged_varlen_fp32_ref(
        q_window,
        k_window,
        v_window,
        page_table_window,
        [1],
        [max_seqlen_k],
        128**-0.5,
        True,
        window_size,
    )
    torch.xpu.synchronize()
    assert torch.equal(out_auto_window, out_nosplit_window)
    torch.testing.assert_close(
        out_auto_window,
        pt_ref_window,
        **_zero_slot_tolerances(out_auto_window.dtype),
    )


@pytest.mark.skipif(device.type != "xpu", reason="XPU not available")
@pytest.mark.parametrize(
    ("page_size", "head_size_v"),
    [(0, 128), (3, 128), (2**58, 128), (64, 0), (64, -8)],
)
def test_mha_decode_max_nosplit_rejects_invalid_inputs(page_size, head_size_v):
    from sgl_kernel.flash_attn import get_decode_max_nosplit_seqlen_k

    with pytest.raises(RuntimeError):
        get_decode_max_nosplit_seqlen_k(page_size, head_size_v)


def test_decode_nosplit_python_fallback_is_conservative(monkeypatch):
    import sgl_kernel.flash_attn as flash_attn_module

    monkeypatch.setattr(
        torch.ops.sgl_kernel,
        "mha_decode_max_nosplit_seqlen_k",
        None,
        raising=False,
    )
    assert flash_attn_module.get_decode_max_nosplit_seqlen_k(64, 128) == 0
    assert flash_attn_module.get_decode_max_nosplit_seqlen_k(1, 128) == 0
    assert (
        flash_attn_module.get_decode_context_tier_limits(32768, 64, ((128, -1),)) == ()
    )
    assert flash_attn_module.get_decode_context_tier_limits(32768, 64, ()) == ()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
