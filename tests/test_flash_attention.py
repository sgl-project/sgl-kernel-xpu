# Adapted from https://github.com/Dao-AILab/flash-attention/blob/main/hopper/test_flash_attn.py
import itertools
import math
import os
import sys

import pytest
import sgl_kernel  # noqa: F401 - required to register torch.ops.sgl_kernel.* custom ops
import torch
import torch.nn.functional as F
import utils
from _xpu import current_arch
from einops import rearrange, repeat

device = utils.get_device()

# Only the flash kernel runs on XPU; all data prep runs on CPU so the XPU
# simulator stays fast. _to_xpu moves the kernel inputs to XPU at call time.
_XPU_DEVICE = device


def _to_xpu(x):
    return x.to(_XPU_DEVICE) if isinstance(x, torch.Tensor) else x


apply_rotary_emb = None


def is_hopper():
    #  Only Hopper supports different V headdim
    if torch.cuda.is_available():
        return torch.cuda.get_device_properties(0).major >= 9
    else:
        return False


def is_xpu_available() -> bool:
    return hasattr(torch, "xpu") and torch.xpu.is_available()


def is_cri_device() -> bool:
    if not is_xpu_available():
        return False
    try:
        from sgl_kernel import is_xe3_arch

        return is_xe3_arch()
    except ImportError:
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
        return torch.xpu.get_device_properties().has_fp64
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
DISABLE_SOFTCAP = True
DISABLE_PACKGQA = True
DISABLE_FP16 = True
DISABLE_FP8 = True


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

    # Move all tensor inputs to CPU to run the reference on CPU (XPU simulator is slow).
    def _cpu(x):
        return x.cpu() if isinstance(x, torch.Tensor) else x

    q, k, v = _cpu(q), _cpu(k), _cpu(v)
    qv = _cpu(qv)
    sink = _cpu(sink)
    query_padding_mask = _cpu(query_padding_mask)
    key_padding_mask = _cpu(key_padding_mask)
    key_leftpad = _cpu(key_leftpad)
    attn_bias = _cpu(attn_bias)
    dropout_mask = _cpu(dropout_mask)
    q_descale, k_descale, v_descale = _cpu(q_descale), _cpu(k_descale), _cpu(v_descale)
    if isinstance(window_size, torch.Tensor):
        window_size = tuple(int(w) for w in window_size)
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
    return output.to(dtype=dtype_og), attention.to(dtype=dtype_og)


def unpack_paged_kv(k_cache, v_cache, page_table, cache_seqlens):
    """Convert physical paged KV storage to padded logical sequences on CPU."""
    k_cache = k_cache.cpu()
    v_cache = v_cache.cpu()
    page_table = page_table.cpu()
    cache_seqlens = cache_seqlens.cpu()

    batch = page_table.shape[0]
    page_size = k_cache.shape[1]
    max_seqlen = int(cache_seqlens.max().item())
    output_shape = (batch, max_seqlen, *k_cache.shape[2:])
    k = torch.zeros(output_shape, dtype=k_cache.dtype)
    v = torch.zeros(output_shape, dtype=v_cache.dtype)
    key_padding_mask = torch.zeros((batch, max_seqlen), dtype=torch.bool)

    for batch_idx in range(batch):
        seqlen = int(cache_seqlens[batch_idx].item())
        num_pages = (seqlen + page_size - 1) // page_size
        page_indices = page_table[batch_idx, :num_pages].long()
        k[batch_idx, :seqlen] = k_cache[page_indices].flatten(0, 1)[:seqlen]
        v[batch_idx, :seqlen] = v_cache[page_indices].flatten(0, 1)[:seqlen]
        key_padding_mask[batch_idx, :seqlen] = True

    return k, v, key_padding_mask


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


@pytest.mark.skipif(
    not is_fa3_supported(),
    reason="flash_attn at sgl-kernel is only supported on sm90 and above",
)
@pytest.mark.parametrize(
    "dtype", [torch.bfloat16] + ([torch.float8_e4m3fn] if not DISABLE_FP8 else [])
)
@pytest.mark.parametrize("nheads_q,nheads_kv", [(1, 1), (16, 16), (16, 4)])
@pytest.mark.parametrize("new_kv", [False])
@pytest.mark.parametrize(
    "causal,local", [(False, False), (False, True), (True, False), (True, True)]
)
@pytest.mark.parametrize("use_sinks", [False, True])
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
@pytest.mark.parametrize("page_size", [64, 128])
@pytest.mark.parametrize("has_leftpad", [False])
@pytest.mark.parametrize("has_batch_idx", [False])
@pytest.mark.parametrize("varlen_q", [True])
@pytest.mark.parametrize("d", [64, 128, 256])
@pytest.mark.parametrize(
    "seqlen_q,seqlen_k",
    [
        # (4096, 4096),
        (64, 1024),
        (64, 4096),
        (128, 128),
        (64, 300),  # Non-tile-aligned K with Q < K (exercises causal block pruning)
        (100, 500),  # Ragged Q and K with uneven tiles
    ],
)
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
    use_sinks,
    new_kv,
    nheads_q,
    nheads_kv,
    dtype,
):
    from sgl_kernel.flash_attn import flash_attn_with_kvcache

    if page_size is not None and seqlen_k % page_size != 0 and not is_cri_device():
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
    # set seed
    torch.random.manual_seed(0)
    # Data prep on CPU (fast on simulator); only the flash kernel runs on XPU.
    device = "cpu"
    # Keep batch small so the XPU simulator stays fast (matches test_flash_attention_xe3).
    batch_size = 1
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
        rotary_seqlens = cache_seqlens if not has_rotary_seqlens else cache_seqlens // 2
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
        out_ref, _ = attention_ref(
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
            key_leftpad=cache_leftpad,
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
            upcast=False,
            reorder_ops=True,
            key_leftpad=cache_leftpad,
            intermediate_dtype=dtype if dtype == torch.float8_e4m3fn else None,
        )
        fwd_atol = max(2 * (out_ref + 0.3 - 0.3 - out_ref).abs().max().item(), 1e-5)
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
                out, lse, *rest = flash_attn_with_kvcache(
                    _to_xpu(q) if not varlen_q else _to_xpu(q_unpad),
                    _to_xpu(k_cache) if page_size is None else _to_xpu(k_cache_paged),
                    _to_xpu(v_cache) if page_size is None else _to_xpu(v_cache_paged),
                    _to_xpu(k) if not new_kv or not varlen_q else _to_xpu(k_unpad),
                    _to_xpu(v) if not new_kv or not varlen_q else _to_xpu(v_unpad),
                    qv=_to_xpu(qv) if not varlen_q else _to_xpu(qv_unpad),
                    rotary_cos=_to_xpu(cos),
                    rotary_sin=_to_xpu(sin),
                    cache_seqlens=_to_xpu(cache_seqlens),
                    cache_batch_idx=_to_xpu(cache_batch_idx),
                    cache_leftpad=_to_xpu(cache_leftpad),
                    page_table=_to_xpu(page_table),
                    cu_seqlens_q=_to_xpu(cu_seqlens_q),
                    cu_seqlens_k_new=_to_xpu(cu_seqlens_k_new),
                    max_seqlen_q=max_seqlen_q,
                    rotary_seqlens=_to_xpu(rotary_seqlens) if rotary_dim > 0 else None,
                    causal=causal,
                    window_size=window_size,
                    softmax_scale=softmax_scale,
                    sinks=_to_xpu(sinks) if use_sinks else None,
                    rotary_interleaved=rotary_interleaved,
                    scheduler_metadata=_to_xpu(scheduler_metadata),
                    num_splits=num_splits,
                    return_softmax_lse=True,
                )
                torch.xpu.synchronize()
                # Move kernel output to CPU; the rest (pad/compare) runs on CPU.
                out = out.cpu()
                if varlen_q:
                    out = output_pad_fn(out)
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
                ).abs().max().item() + fwd_atol
                mult_mean = 3 if dtype == torch.float8_e4m3fn else 1.5
                assert (out - out_ref).abs().mean().item() <= mult_mean * (
                    out_pt - out_ref
                ).abs().mean().item()


@pytest.mark.skipif(
    not is_fa3_supported(),
    reason="flash_attn at sgl-kernel is only supported on sm90 and above",
)
@pytest.mark.parametrize(
    "dtype", [torch.bfloat16] + ([torch.float8_e4m3fn] if not DISABLE_FP8 else [])
)
@pytest.mark.parametrize("nheads_q,nheads_kv", [(1, 1), (16, 16), (16, 4)])
@pytest.mark.parametrize("new_kv", [False])
@pytest.mark.parametrize("causal,local", [(False, False), (False, True)])
@pytest.mark.parametrize("use_sinks", [False])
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
@pytest.mark.parametrize("page_size", [64, 128])
@pytest.mark.parametrize("has_leftpad", [False])
@pytest.mark.parametrize("has_batch_idx", [False])
@pytest.mark.parametrize("varlen_q", [True])
@pytest.mark.parametrize("d", [128])
@pytest.mark.parametrize("seqlen_q", [1])
@pytest.mark.parametrize("batch_size", [1, 4])
@pytest.mark.parametrize(
    "seqlen_k",
    [
        128,
        256,
        1024,
        4096,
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
    use_sinks,
    new_kv,
    nheads_q,
    nheads_kv,
    dtype,
):
    from sgl_kernel.flash_attn import flash_attn_with_kvcache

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
    # set seed
    torch.random.manual_seed(0)
    # Data prep on CPU (fast on simulator); only the flash kernel runs on XPU.
    device = "cpu"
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
        rotary_seqlens = cache_seqlens if not has_rotary_seqlens else cache_seqlens // 2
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
        out_ref, _ = attention_ref(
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
            key_leftpad=cache_leftpad,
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
            upcast=False,
            reorder_ops=True,
            key_leftpad=cache_leftpad,
            intermediate_dtype=dtype if dtype == torch.float8_e4m3fn else None,
        )
        fwd_atol = max(2 * (out_ref + 0.3 - 0.3 - out_ref).abs().max().item(), 1e-5)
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
        # Keep auto split-KV covered even when explicit split testing is disabled.
        num_splits_vals = [2, 1, 0]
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
                out, lse, *rest = flash_attn_with_kvcache(
                    _to_xpu(q) if not varlen_q else _to_xpu(q_unpad),
                    _to_xpu(k_cache) if page_size is None else _to_xpu(k_cache_paged),
                    _to_xpu(v_cache) if page_size is None else _to_xpu(v_cache_paged),
                    _to_xpu(k) if not new_kv or not varlen_q else _to_xpu(k_unpad),
                    _to_xpu(v) if not new_kv or not varlen_q else _to_xpu(v_unpad),
                    qv=_to_xpu(qv) if not varlen_q else _to_xpu(qv_unpad),
                    rotary_cos=_to_xpu(cos),
                    rotary_sin=_to_xpu(sin),
                    cache_seqlens=_to_xpu(cache_seqlens),
                    cache_batch_idx=_to_xpu(cache_batch_idx),
                    cache_leftpad=_to_xpu(cache_leftpad),
                    page_table=_to_xpu(page_table),
                    cu_seqlens_q=_to_xpu(cu_seqlens_q),
                    cu_seqlens_k_new=_to_xpu(cu_seqlens_k_new),
                    max_seqlen_q=max_seqlen_q,
                    max_seqlen_k=max_seqlen_k,
                    rotary_seqlens=_to_xpu(rotary_seqlens) if rotary_dim > 0 else None,
                    causal=causal,
                    window_size=window_size,
                    softmax_scale=softmax_scale,
                    sinks=_to_xpu(sinks) if use_sinks else None,
                    rotary_interleaved=rotary_interleaved,
                    scheduler_metadata=_to_xpu(scheduler_metadata),
                    num_splits=num_splits,
                    return_softmax_lse=True,
                )
                torch.xpu.synchronize()
                # Move kernel output to CPU; the rest (pad/compare) runs on CPU.
                out = out.cpu()
                if varlen_q:
                    out = output_pad_fn(out)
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
                ).abs().max().item() + fwd_atol
                mult_mean = 3 if dtype == torch.float8_e4m3fn else 1.5
                assert (out - out_ref).abs().mean().item() <= mult_mean * (
                    out_pt - out_ref
                ).abs().mean().item()
    torch.xpu.empty_cache()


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


@pytest.mark.skipif(
    not is_fa3_supported(),
    reason="flash_attn at sgl-kernel is only supported on sm90 and above",
)
@pytest.mark.parametrize(
    "dtype", [torch.bfloat16] + ([torch.float8_e4m3fn] if not DISABLE_FP8 else [])
)
@pytest.mark.parametrize("nheads_q,nheads_kv", [(16, 16), (16, 4)])
@pytest.mark.parametrize("has_qv", [False])
@pytest.mark.parametrize("deterministic", [False])
@pytest.mark.parametrize("softcap", [0.0] + ([15.0] if not DISABLE_SOFTCAP else []))
@pytest.mark.parametrize("causal,local", [(False, True), (False, False), (True, False)])
@pytest.mark.parametrize("add_unused_qkv", [False])
@pytest.mark.parametrize("d", [72, 96, 128])
@pytest.mark.parametrize(
    "seqlen_q,seqlen_k",
    [
        (1, 1),
        (1, 4096),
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

    # set seed
    torch.random.manual_seed(seqlen_q + seqlen_k + d + int(causal) * 2 + int(local))
    batch_size = 9 if seqlen_q <= 1024 else 2
    if nheads_kv > nheads_q:
        pytest.skip("Require nheads_kv <= nheads_q")
    # Xe35 non-paged FMHA implements head_dim 64, 72, 96, and 128.
    if d not in (64, 72, 96, 128):
        pytest.skip("head_dim must be 64, 72, 96, or 128")
    # Xe35 non-paged batched causal varlen is not yet supported (scheduler/reduction
    # bug for batch >= ~4); non-causal and local windows are supported.
    if causal:
        pytest.skip("causal is not yet supported on Xe35 non-paged varlen")
    assert nheads_q % nheads_kv == 0

    dtype_ref = torch.bfloat16 if dtype == torch.float8_e4m3fn else dtype
    dv_vals = [128, d] if d > 128 and d <= 192 else ([256, 512, d] if d <= 64 else [d])
    sinks = None
    if dtype == torch.float8_e4m3fn:
        dv_vals = [d]
    for dv in dv_vals:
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
        out_ref, _ = attention_ref(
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

        pack_gqa_vals = [False, True] if not DISABLE_PACKGQA else [False]
        num_splits_vals = [1, 3] if not DISABLE_SPLIT else [1]
        for pack_gqa, num_splits in itertools.product(pack_gqa_vals, num_splits_vals):
            out_unpad, lse, *rest = flash_attn_varlen_func(
                q_unpad,
                k_unpad,
                v_unpad,
                cu_seqlens_q,
                cu_seqlens_k,
                max_seqlen_q,
                max_seqlen_k,
                qv=qv,
                seqused_q=seqused_q,
                seqused_k=seqused_k,
                causal=causal,
                q_descale=q_descale,
                k_descale=k_descale,
                v_descale=v_descale,
                window_size=window_size,
                softmax_scale=softmax_scale,
                sinks=sinks,
                softcap=softcap,
                return_softmax_lse=True,
            )
            out = output_pad_fn(out_unpad)
            if query_unused_mask is not None:
                out.masked_fill_(q_zero_masking, 0.0)
            # attention_ref runs on CPU, so bring the kernel output back to compare.
            out = out.cpu()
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


@pytest.mark.skipif(device.type != "xpu", reason="XPU not available")
def test_flash_attn_with_kvcache_out_buffer():
    """Test that a preallocated out buffer is reused and the result is correct."""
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
    result = flash_attn_with_kvcache(
        q,
        k_cache,
        v_cache,
        cache_seqlens=cache_seqlens,
        page_table=page_table,
        out=out_buf,
    )

    # The returned tensor must alias the provided buffer (same storage)
    assert (
        result.data_ptr() == out_buf.data_ptr()
    ), "result should alias the provided out buffer"

    # Numerical correctness: values must match the reference
    torch.xpu.synchronize()
    assert torch.allclose(
        result.reshape(ref_out.shape), ref_out, atol=1e-2
    ), "out-buffer result differs from reference"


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
    not is_fa3_supported(),
    reason="flash_attn at sgl-kernel is only supported on sm90 and above",
)
@pytest.mark.skipif(not is_cri_device(), reason="Requires a CRI (Xe3P) device")
@pytest.mark.parametrize("fp8_dtype", [torch.float8_e4m3fn, torch.float8_e5m2])
@pytest.mark.parametrize("head_dim", [64, 128, 256])
@pytest.mark.parametrize("seqlen_q", [1, 16, 128, 2048])
@pytest.mark.parametrize("bf16_q_input", [False, True])
def test_flash_attention_xe3_fp8_full_qkv(fp8_dtype, head_dim, seqlen_q, bf16_q_input):
    from sgl_kernel.flash_attn import flash_attn_with_kvcache
    from sgl_kernel.utils import quantize_per_tensor_fp8

    batch = 1
    seqlen_k = 96
    page_size = 64
    num_pages = 2
    nheads_q = 2
    nheads_kv = 1
    device = torch.device("xpu")

    torch.manual_seed(1)
    q_bf16 = torch.randn(
        batch, seqlen_q, nheads_q, head_dim, device=device, dtype=torch.bfloat16
    )
    k_bf16 = torch.randn(
        num_pages,
        page_size,
        nheads_kv,
        head_dim,
        device=device,
        dtype=torch.bfloat16,
    )
    v_bf16 = torch.randn(
        num_pages,
        page_size,
        nheads_kv,
        head_dim,
        device=device,
        dtype=torch.bfloat16,
    )
    q_fp8, q_descale = quantize_per_tensor_fp8(q_bf16, fp8_dtype)
    k_cache, k_descale = quantize_per_tensor_fp8(k_bf16, fp8_dtype)
    v_cache, v_descale = quantize_per_tensor_fp8(v_bf16, fp8_dtype)
    q = q_bf16 if bf16_q_input else q_fp8
    input_q_descale = None if bf16_q_input else q_descale

    page_table = torch.tensor([[1, 0]], dtype=torch.int32, device=device)
    cache_seqlens = torch.full((batch,), seqlen_k, dtype=torch.int32, device=device)
    cu_seqlens_q = torch.arange(
        0, (batch + 1) * seqlen_q, seqlen_q, dtype=torch.int32, device=device
    )
    softmax_scale = head_dim**-0.5

    out, *_ = flash_attn_with_kvcache(
        q.view(batch * seqlen_q, nheads_q, head_dim),
        k_cache,
        v_cache,
        cache_seqlens=cache_seqlens,
        page_table=page_table,
        cu_seqlens_q=cu_seqlens_q,
        max_seqlen_q=seqlen_q,
        max_seqlen_k=seqlen_k,
        q_descale=input_q_descale,
        k_descale=k_descale,
        v_descale=v_descale,
        softmax_scale=softmax_scale,
        rotary_interleaved=False,
        return_softmax_lse=True,
    )
    torch.xpu.synchronize()

    q_ref = (q_fp8.float().cpu() * q_descale.cpu()).to(torch.bfloat16)
    k_dequant = (k_cache.float().cpu() * k_descale.cpu()).to(torch.bfloat16)
    v_dequant = (v_cache.float().cpu() * v_descale.cpu()).to(torch.bfloat16)
    k_ref, v_ref, key_padding_mask = unpack_paged_kv(
        k_dequant, v_dequant, page_table, cache_seqlens
    )
    out_ref, _ = attention_ref(
        q_ref,
        k_ref,
        v_ref,
        softmax_scale,
        key_padding_mask=key_padding_mask,
        upcast=True,
    )

    assert out.dtype == torch.bfloat16
    atol = 5e-2 if (fp8_dtype == torch.float8_e5m2 or seqlen_q >= 128) else 2e-2
    torch.testing.assert_close(
        out.view_as(out_ref).cpu(),
        out_ref,
        atol=atol,
        rtol=5e-2 if seqlen_q >= 128 else 2e-2,
    )


@pytest.mark.skipif(not is_cri_device(), reason="Requires a CRI (Xe3P) device")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float8_e4m3fn])
@pytest.mark.parametrize("head_dim", [128, 256])
@pytest.mark.parametrize(
    "seqlen_q,seqlen_k,num_splits",
    [
        (1, 96, 1),  # decode, single split kernel without reduce
        (
            1,
            96,
            4,
        ),  # decode, too short to split -> single-split sentinel through reduce
        (1, 2048, 1),
        (1, 2048, 4),  # decode, split-KV + reduce
        (128, 640, 0),  # causal prefill with cached prefix
    ],
)
def test_flash_attention_xe3_softmax_lse(
    dtype, head_dim, seqlen_q, seqlen_k, num_splits
):
    from sgl_kernel.flash_attn import flash_attn_with_kvcache
    from sgl_kernel.utils import quantize_per_tensor_fp8

    batch, nheads_q, nheads_kv, page_size = 2, 8, 2, 64
    device = torch.device("xpu")
    torch.manual_seed(0)
    pages_per_seq = math.ceil(seqlen_k / page_size)
    q = torch.randn(
        batch * seqlen_q, nheads_q, head_dim, device=device, dtype=torch.bfloat16
    )
    k = torch.randn(
        batch * pages_per_seq,
        page_size,
        nheads_kv,
        head_dim,
        device=device,
        dtype=torch.bfloat16,
    )
    v = torch.randn_like(k)
    kwargs = {}
    if dtype != torch.bfloat16:
        q, kwargs["q_descale"] = quantize_per_tensor_fp8(q, dtype)
        k, kwargs["k_descale"] = quantize_per_tensor_fp8(k, dtype)
        v, kwargs["v_descale"] = quantize_per_tensor_fp8(v, dtype)
    page_table = torch.arange(
        batch * pages_per_seq, dtype=torch.int32, device=device
    ).view(batch, pages_per_seq)
    cache_seqlens = torch.full((batch,), seqlen_k, dtype=torch.int32, device=device)
    cu_seqlens_q = (
        torch.arange(0, batch + 1, dtype=torch.int32, device=device) * seqlen_q
    )
    softmax_scale = head_dim**-0.5
    causal = seqlen_q > 1

    _, lse, *_ = flash_attn_with_kvcache(
        q,
        k,
        v,
        cache_seqlens=cache_seqlens,
        page_table=page_table,
        cu_seqlens_q=cu_seqlens_q,
        max_seqlen_q=seqlen_q,
        softmax_scale=softmax_scale,
        causal=causal,
        num_splits=num_splits,
        return_softmax_lse=True,
        **kwargs,
    )
    torch.xpu.synchronize()

    def dequant(x, name):
        x = x.float().cpu()
        return x * kwargs[name].float().cpu() if name in kwargs else x

    q_ref = dequant(q, "q_descale").view(batch, seqlen_q, nheads_q, head_dim)
    k_ref = dequant(k, "k_descale").view(
        batch, pages_per_seq * page_size, nheads_kv, head_dim
    )
    k_ref = k_ref[:, :seqlen_k]
    k_ref = k_ref.repeat_interleave(nheads_q // nheads_kv, dim=2)
    scores = torch.einsum("bqhd,bkhd->bhqk", q_ref, k_ref) * softmax_scale
    if causal:
        q_pos = torch.arange(seqlen_q).view(-1, 1) + (seqlen_k - seqlen_q)
        scores.masked_fill_(torch.arange(seqlen_k).view(1, -1) > q_pos, float("-inf"))
    lse_ref = torch.logsumexp(scores, dim=-1).permute(1, 0, 2).reshape(nheads_q, -1)

    assert lse.shape == (nheads_q, batch * seqlen_q)
    torch.testing.assert_close(lse.cpu(), lse_ref, atol=2e-2, rtol=1e-3)


@pytest.mark.skipif(not is_cri_device(), reason="Requires a CRI (Xe3P) device")
@pytest.mark.parametrize("head_dim", [128, 256])
@pytest.mark.parametrize(
    "seqlen_q,seqlen_k,num_splits",
    [(1, 2048, 1), (1, 2048, 4), (128, 640, 0)],
)
def test_flash_attention_xe3_fp8_device_descale(
    head_dim, seqlen_q, seqlen_k, num_splits
):
    from sgl_kernel.flash_attn import flash_attn_with_kvcache
    from sgl_kernel.utils import quantize_per_tensor_fp8

    batch, nheads_q, nheads_kv, page_size = 2, 8, 2, 64
    fp8 = torch.float8_e4m3fn
    device = torch.device("xpu")
    torch.manual_seed(0)
    pages_per_seq = math.ceil(seqlen_k / page_size)
    q = torch.randn(
        batch * seqlen_q, nheads_q, head_dim, device=device, dtype=torch.bfloat16
    )
    k = torch.randn(
        batch * pages_per_seq,
        page_size,
        nheads_kv,
        head_dim,
        device=device,
        dtype=torch.bfloat16,
    )
    v = torch.randn_like(k)
    q8, q_s = quantize_per_tensor_fp8(q, fp8)
    k8, k_s = quantize_per_tensor_fp8(k, fp8)
    v8, v_s = quantize_per_tensor_fp8(v, fp8)
    common = dict(
        cache_seqlens=torch.full((batch,), seqlen_k, dtype=torch.int32, device=device),
        page_table=torch.arange(
            batch * pages_per_seq, dtype=torch.int32, device=device
        ).view(batch, pages_per_seq),
        cu_seqlens_q=torch.arange(0, batch + 1, dtype=torch.int32, device=device)
        * seqlen_q,
        max_seqlen_q=seqlen_q,
        causal=seqlen_q > 1,
        num_splits=num_splits,
        return_softmax_lse=True,
    )

    out_cpu, lse_cpu, *_ = flash_attn_with_kvcache(
        q8, k8, v8, q_descale=q_s, k_descale=k_s, v_descale=v_s, **common
    )
    out_dev, lse_dev, *_ = flash_attn_with_kvcache(
        q8,
        k8,
        v8,
        q_descale=q_s.to(device),
        k_descale=k_s.to(device),
        v_descale=v_s.to(device),
        **common,
    )
    torch.testing.assert_close(out_dev, out_cpu, atol=0, rtol=0)
    torch.testing.assert_close(lse_dev, lse_cpu, atol=0, rtol=0)

    # bf16 q with fp8 KV: the wrapper quantizes q with a device-resident scale.
    out_auto = flash_attn_with_kvcache(
        q, k8, v8, k_descale=k_s.to(device), v_descale=v_s.to(device), **common
    )[0]
    torch.testing.assert_close(out_auto, out_cpu, atol=0, rtol=0)


@pytest.mark.skipif(not is_cri_device(), reason="Requires a CRI (Xe3P) device")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float8_e4m3fn])
@pytest.mark.parametrize(
    "nheads_q,nheads_kv",
    [(8, 1), (9, 1), (16, 1), (32, 1), (64, 1), (72, 8), (128, 1)],
)
@pytest.mark.parametrize("num_splits", [0, 1, 4])
def test_flash_attention_xe3_decode_hd256_gqa_groups(
    dtype, nheads_q, nheads_kv, num_splits
):
    from sgl_kernel.flash_attn import flash_attn_with_kvcache
    from sgl_kernel.utils import quantize_per_tensor_fp8

    batch, head_dim, seqlen_k, page_size = 2, 256, 4096, 128
    device = torch.device("xpu")
    torch.manual_seed(0)
    pages_per_seq = seqlen_k // page_size
    q = torch.randn(batch, nheads_q, head_dim, device=device, dtype=torch.bfloat16)
    k = torch.randn(
        batch * pages_per_seq,
        page_size,
        nheads_kv,
        head_dim,
        device=device,
        dtype=torch.bfloat16,
    )
    v = torch.randn_like(k)
    kwargs = {}
    if dtype != torch.bfloat16:
        q, kwargs["q_descale"] = quantize_per_tensor_fp8(q, dtype)
        k, kwargs["k_descale"] = quantize_per_tensor_fp8(k, dtype)
        v, kwargs["v_descale"] = quantize_per_tensor_fp8(v, dtype)

    out, lse, *_ = flash_attn_with_kvcache(
        q,
        k,
        v,
        cache_seqlens=torch.full((batch,), seqlen_k, dtype=torch.int32, device=device),
        page_table=torch.arange(
            batch * pages_per_seq, dtype=torch.int32, device=device
        ).view(batch, pages_per_seq),
        cu_seqlens_q=torch.arange(0, batch + 1, dtype=torch.int32, device=device),
        max_seqlen_q=1,
        softmax_scale=head_dim**-0.5,
        num_splits=num_splits,
        return_softmax_lse=True,
        **kwargs,
    )

    def dequant(x, name):
        x = x.float()
        return x * kwargs[name].to(device) if name in kwargs else x

    group = nheads_q // nheads_kv
    q_ref = dequant(q, "q_descale")
    k_ref = dequant(k, "k_descale").view(batch, seqlen_k, nheads_kv, head_dim)
    v_ref = dequant(v, "v_descale").view(batch, seqlen_k, nheads_kv, head_dim)
    k_ref = k_ref.repeat_interleave(group, dim=2)
    v_ref = v_ref.repeat_interleave(group, dim=2)
    scores = torch.einsum("bhd,bkhd->bhk", q_ref, k_ref) * head_dim**-0.5
    out_ref = torch.einsum("bhk,bkhd->bhd", scores.softmax(-1), v_ref)
    lse_ref = torch.logsumexp(scores, dim=-1).transpose(0, 1)

    torch.testing.assert_close(out.float(), out_ref, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(lse, lse_ref, atol=2e-2, rtol=1e-3)


def _varlen_ref(q, k, v, cu_q, cu_k, causal, softmax_scale):
    """fp32 per-sequence reference; causal is bottom-right aligned (flash-attention convention)."""
    out = torch.empty(q.shape, dtype=torch.float32)
    g = q.shape[1] // k.shape[1]
    for b in range(len(cu_q) - 1):
        qb = q[cu_q[b] : cu_q[b + 1]].float()
        kb = k[cu_k[b] : cu_k[b + 1]].float().repeat_interleave(g, dim=1)
        vb = v[cu_k[b] : cu_k[b + 1]].float().repeat_interleave(g, dim=1)
        s = torch.einsum("qhd,khd->hqk", qb, kb) * softmax_scale
        if causal:
            sq, sk = qb.shape[0], kb.shape[0]
            q_pos = torch.arange(sq).view(-1, 1) + (sk - sq)
            s.masked_fill_(torch.arange(sk).view(1, -1) > q_pos, float("-inf"))
        out[cu_q[b] : cu_q[b + 1]] = torch.einsum("hqk,khd->qhd", s.softmax(-1), vb)
    return out


@pytest.mark.skipif(device.type != "xpu", reason="XPU not available")
@pytest.mark.parametrize("nheads_q,nheads_kv", [(8, 8), (32, 8)])
@pytest.mark.parametrize(
    "strided,seqlens_q,seqlens_k,num_splits,causal,head_dim",
    [
        ("qkv", [17, 23, 12, 131], [17, 23, 12, 131], 1, False, 128),  # prefill
        ("qkv", [1, 1, 1], [40, 97, 300], 1, False, 128),  # decode, split-KV kernel
        ("qkv", [1, 1, 1], [700, 2048, 1500], 4, False, 128),  # split-KV + reduce
        ("out", [17, 23, 12, 131], [17, 23, 12, 131], 1, False, 128),  # into out=
        # q 96 / k 128 per sequence, as upstream test_flash_attn_varlen_output_noncontiguous
        ("qkv", [96] * 4, [128] * 4, 1, False, 72),
        ("qkv", [96] * 4, [128] * 4, 1, True, 72),
        ("qkv", [96] * 4, [128] * 4, 1, False, 128),
        ("qkv", [96] * 4, [128] * 4, 1, True, 128),
    ],
)
def test_flash_attention_varlen_strided(
    request,
    nheads_q,
    nheads_kv,
    strided,
    seqlens_q,
    seqlens_k,
    num_splits,
    causal,
    head_dim,
):
    """Varlen, batch > 1, with row-strided tensors as sglang passes them: q / k / v as
    views of a fused qkv projection ("qkv"), or out= as a column slice of a wider
    buffer ("out"). Each sequence must start at cu_seqlens[b] * that tensor's row
    stride, not at the packed offset."""
    if strided == "qkv" and max(seqlens_q) == 1 and current_arch() == "xe20":
        # Xe20 non-paged decode output is wrong vs the fp32 reference with row-strided
        # K / V (contiguous K / V pass). Only the asserts below may raise AssertionError.
        request.applymarker(
            pytest.mark.xfail(
                reason="Xe20 non-paged decode: wrong output with row-strided K/V",
                raises=AssertionError,
                strict=True,
            )
        )
    from sgl_kernel.flash_attn import flash_attn_varlen_func

    sentinel = 7.0
    torch.manual_seed(0)
    cu_q = [0] + list(itertools.accumulate(seqlens_q))
    cu_k = [0] + list(itertools.accumulate(seqlens_k))
    width = (nheads_q + 2 * nheads_kv) * head_dim
    # q rows and k/v rows come from fused buffers of their own lengths (equal for prefill)
    fused_q = torch.randn(cu_q[-1], width, dtype=torch.bfloat16)
    fused_kv = (
        fused_q
        if seqlens_q == seqlens_k
        else torch.randn(cu_k[-1], width, dtype=torch.bfloat16)
    )
    fused_q, fused_kv = fused_q.to(device), fused_kv.to(device)
    q = fused_q[:, : nheads_q * head_dim].view(-1, nheads_q, head_dim)
    k = fused_kv[:, nheads_q * head_dim : (nheads_q + nheads_kv) * head_dim].view(
        -1, nheads_kv, head_dim
    )
    v = fused_kv[:, (nheads_q + nheads_kv) * head_dim :].view(-1, nheads_kv, head_dim)
    out_buf = out_view = None
    if strided == "qkv":
        if q.stride(0) != width or v.stride(0) != width:
            pytest.fail("setup: q / v must be row-strided views, not packed")
    elif strided == "out":
        q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
        # one head_dim of sentinel padding on each side of the out columns
        out_width = (nheads_q + 2) * head_dim
        out_buf = torch.full(
            (cu_q[-1], out_width), sentinel, dtype=torch.bfloat16, device=device
        )
        out_view = out_buf[:, head_dim : (nheads_q + 1) * head_dim].view(
            -1, nheads_q, head_dim
        )
        if out_view.stride(0) != out_width:
            pytest.fail("setup: out must be a row-strided view, not packed")
    else:  # setup error, not a kernel assert
        pytest.fail(f"setup: unknown strided={strided!r}")
    kwargs = dict(
        cu_seqlens_q=torch.tensor(cu_q, dtype=torch.int32, device=device),
        cu_seqlens_k=torch.tensor(cu_k, dtype=torch.int32, device=device),
        max_seqlen_q=max(seqlens_q),
        max_seqlen_k=max(seqlens_k),
        softmax_scale=head_dim**-0.5,
        causal=causal,
        num_splits=num_splits,
    )
    out = flash_attn_varlen_func(q, k, v, out=out_view, **kwargs)
    out_packed = flash_attn_varlen_func(
        q.contiguous(), k.contiguous(), v.contiguous(), **kwargs
    )
    torch.xpu.synchronize()

    if out_view is not None:
        assert out.data_ptr() == out_view.data_ptr(), "result must alias the out= view"
    ref = _varlen_ref(q.cpu(), k.cpu(), v.cpu(), cu_q, cu_k, causal, head_dim**-0.5)
    got = out.float().cpu()
    # per sequence, so a wrong later-batch offset is named
    for b in range(len(seqlens_q)):
        rows = slice(cu_q[b], cu_q[b + 1])
        torch.testing.assert_close(
            got[rows], ref[rows], atol=2e-2, rtol=2e-2, msg=f"sequence {b}"
        )
    # same inputs, packed layout: exact for out=, within bf16 noise for strided q / k / v
    tol = 0 if strided == "out" else 2e-2
    torch.testing.assert_close(got, out_packed.float().cpu(), atol=tol, rtol=tol)
    if out_buf is not None:
        pad = torch.cat(
            [out_buf[:, :head_dim], out_buf[:, (nheads_q + 1) * head_dim :]], 1
        )
        assert bool((pad == sentinel).all()), "out= padding columns were overwritten"


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
