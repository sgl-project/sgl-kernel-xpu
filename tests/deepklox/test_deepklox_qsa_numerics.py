"""Numerics of the deepklox backends of the native QSA ops.

With USE_DEEPKLOX on, qsa_sparse_attention, qsa_mqa_prefill and
qsa_mqa_decode keep their native API and run deepklox's kernels. This checks
their results against torch references on an Xe3P device. Shapes and
tolerances follow deepklox's tests/test_qsa.py and
tests/test_qsa_mqa_paged_fp8.py.
"""

import math
import sys

import pytest
import torch
import utils
from sgl_kernel import (
    is_xe3_arch,
    qsa_mqa_decode,
    qsa_mqa_prefill,
    qsa_sparse_attention,
)
from sgl_kernel.deepklox_flag import set_deepklox_api, use_deepklox_api

device = utils.get_device()

ATTN_HEAD_DIM = 256
# Only Qwen3.8-Flash-Next's indexer shape is built: 4 heads x 128.
INDEXER_HEADS = 4
INDEXER_HEAD_DIM = 128


def _deepklox_installed() -> bool:
    try:
        import deepklox  # noqa: F401
    except ImportError:
        return False
    return True


pytestmark = pytest.mark.skipif(
    not (torch.xpu.is_available() and is_xe3_arch() and _deepklox_installed()),
    reason="needs an Xe3P device and the deepklox package",
)


@pytest.fixture(autouse=True)
def deepklox_api_on():
    orig = use_deepklox_api()
    set_deepklox_api(True)
    yield
    set_deepklox_api(orig)


def _rand_bf16(gen, *shape):
    return torch.randn(*shape, generator=gen).to(torch.bfloat16)


# ---------------------------------------------------------------------------
# qsa_sparse_attention
# ---------------------------------------------------------------------------


def _sparse_attention_reference(q, k_cache, v_cache, token_slots, scale):
    rows, num_heads, head_dim = q.shape
    num_kv_heads = k_cache.shape[1]
    group = num_heads // num_kv_heads
    out = torch.zeros(rows, num_heads, head_dim)
    for row in range(rows):
        slots = token_slots[row]
        slots = slots[slots >= 0].long()
        if slots.numel() == 0:
            continue  # no selected token: zeros, not NaN
        query = q[row].float().view(num_kv_heads, group, head_dim)
        logits = torch.einsum("kgd,tkd->kgt", query, k_cache[slots].float()) * scale
        out[row] = torch.einsum(
            "kgt,tkd->kgd", torch.softmax(logits, dim=-1), v_cache[slots].float()
        ).reshape(num_heads, head_dim)
    return out


# (num_heads, num_kv_heads): Qwen3.8-Flash-Next at TP1 and TP4.
@pytest.mark.parametrize("num_heads,num_kv_heads", [(24, 2), (6, 1)])
@pytest.mark.parametrize("softmax_scale", [None, 0.05])
def test_qsa_sparse_attention(num_heads, num_kv_heads, softmax_scale):
    gen = torch.Generator().manual_seed(0)
    rows, num_slots, width = 6, 4096, 259
    q = _rand_bf16(gen, rows, num_heads, ATTN_HEAD_DIM)
    k_cache = _rand_bf16(gen, num_slots, num_kv_heads, ATTN_HEAD_DIM)
    v_cache = _rand_bf16(gen, num_slots, num_kv_heads, ATTN_HEAD_DIM)
    # Physical slots padded with -1; row 1 selects a few, row 2 none.
    token_slots = torch.full((rows, width), -1, dtype=torch.int32)
    for row in range(rows):
        count = {1: width // 3, 2: 0}.get(row, width)
        token_slots[row, :count] = torch.randperm(num_slots, generator=gen)[:count].to(
            torch.int32
        )

    out = qsa_sparse_attention(
        q.to(device),
        k_cache.to(device),
        v_cache.to(device),
        token_slots.to(device),
        softmax_scale,
    )

    scale = softmax_scale or ATTN_HEAD_DIM**-0.5
    expected = _sparse_attention_reference(q, k_cache, v_cache, token_slots, scale)
    torch.testing.assert_close(out.float().cpu(), expected, atol=2e-2, rtol=2e-2)


# ---------------------------------------------------------------------------
# qsa_mqa_prefill / qsa_mqa_decode
# ---------------------------------------------------------------------------


def _mqa_scores(q, keys, divisor):
    """sum over heads of relu(q_h . k), / divisor: [rows, columns]."""
    scores = torch.einsum("rhd,cd->rhc", q.double(), keys.double())
    return torch.relu(scores).sum(1) / divisor


def _tolerance(dtype):
    if dtype == torch.float8_e4m3fn:
        return dict(atol=2e-3, rtol=2e-4)
    return dict(atol=2e-2, rtol=2e-2)


def _make_qk(gen, dtype, rows, *k_shape):
    q = torch.randn(rows, INDEXER_HEADS, INDEXER_HEAD_DIM, generator=gen).to(dtype)
    k = torch.randn(*k_shape, generator=gen).to(dtype)
    return q, k


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float8_e4m3fn])
@pytest.mark.parametrize("score_scale", [None, 2.0])
def test_qsa_mqa_decode(dtype, score_scale):
    gen = torch.Generator().manual_seed(1)
    rows, page_size, pages_per_row = 5, 64, 4
    num_pages = rows * pages_per_row
    max_model_len = pages_per_row * page_size
    q, k_cache = _make_qk(gen, dtype, rows, num_pages, page_size, 1, INDEXER_HEAD_DIM)
    # Shuffled page table: a kernel that ignores it still passes with identity.
    page_table = torch.randperm(num_pages, generator=gen).to(torch.int32).view(rows, -1)
    context_lens = torch.tensor([0, 1, 63, 130, max_model_len], dtype=torch.int32)

    logits = qsa_mqa_decode(
        q.to(device),
        k_cache.to(device),
        page_table.to(device),
        context_lens.to(device),
        max_model_len,
        score_scale,
    )

    divisor = score_scale or math.sqrt(INDEXER_HEAD_DIM)
    expected = torch.full((rows, max_model_len), float("-inf"), dtype=torch.float64)
    flat_k = k_cache.float().reshape(-1, INDEXER_HEAD_DIM)
    for row in range(rows):
        n = int(context_lens[row])
        cols = torch.arange(n)
        physical = (
            page_table[row, cols // page_size].long() * page_size + cols % page_size
        )
        expected[row, :n] = _mqa_scores(
            q[row : row + 1].float(), flat_k[physical], divisor
        )[0]
    assert logits.shape == (rows, max_model_len)
    torch.testing.assert_close(logits.double().cpu(), expected, **_tolerance(dtype))


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float8_e4m3fn])
def test_qsa_mqa_prefill(dtype):
    gen = torch.Generator().manual_seed(2)
    rows, columns = 8, 300
    q, k = _make_qk(gen, dtype, rows, columns, 1, INDEXER_HEAD_DIM)
    # Ragged windows, some starting past column 0 and one empty.
    row_starts = torch.tensor([0, 0, 5, 64, 100, 0, 200, 7], dtype=torch.int32)
    row_ends = torch.tensor([300, 1, 70, 200, 100, 129, 299, 260], dtype=torch.int32)

    logits = qsa_mqa_prefill(
        q.to(device), k.to(device), row_starts.to(device), row_ends.to(device)
    )

    scores = _mqa_scores(q.float(), k.float()[:, 0], math.sqrt(INDEXER_HEAD_DIM))
    column = torch.arange(columns)
    visible = (column >= row_starts[:, None]) & (column < row_ends[:, None])
    expected = scores.masked_fill(~visible, float("-inf"))
    assert logits.shape == (rows, columns)
    torch.testing.assert_close(logits.double().cpu(), expected, **_tolerance(dtype))


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
