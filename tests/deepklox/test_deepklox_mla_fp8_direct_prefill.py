"""Sparse MLA prefill straight from DeepSeek-V4.1 MXFP8 paged caches.

`flash_mla_with_kvcache(..., is_prefill=True)` routes to deepklox's fused
prefill, which dequantizes the 528-byte rows while gathering them. sglang uses
it in place of dequantizing the rows into a bf16 workspace first, so it must
match attention over the exactly dequantized rows.
"""

import pytest
import torch

if not torch.xpu.is_available():
    pytest.skip("requires an XPU device", allow_module_level=True)
pytest.importorskip("deepklox")

import inspect

from deepklox import flash_mla_interface

# The fused FP8 prefill entry landed in deepklox 335d61eb.
if (
    "is_prefill"
    not in inspect.signature(flash_mla_interface.flash_mla_with_kvcache).parameters
):
    pytest.skip("deepklox without the FP8 direct prefill", allow_module_level=True)

from sgl_kernel import flash_mla_with_kvcache
from sgl_kernel.deepklox_flag import set_deepklox_api, use_deepklox_api

DEVICE = torch.device("xpu")
D = 512
GROUP = 32
NUM_SCALES = D // GROUP
ROW_BYTES = D + NUM_SCALES  # 528
SWA = 128
TOPK = 512


@pytest.fixture(autouse=True)
def deepklox_api():
    saved = use_deepklox_api()
    set_deepklox_api(True)
    yield
    set_deepklox_api(saved)


def pack_v41(kv: torch.Tensor):
    """bf16 (blocks, page, 512) -> the V4.1 paged cache (blocks, page, 1, 528),
    one contiguous [512 e4m3][16 ue8m0] record per token (as deepklox's own
    tests and sglang's cache writes lay it out), and the exactly dequantized
    rows."""
    blocks, page, _ = kv.shape
    tiles = kv.float().view(blocks, page, NUM_SCALES, GROUP)
    scale = tiles.abs().amax(-1) / 448.0
    scale = torch.pow(2, scale.clamp_min(1e-4).log2().ceil())
    q8 = (tiles / scale.unsqueeze(-1)).to(torch.float8_e4m3fn)
    records = torch.empty(blocks, page, ROW_BYTES, dtype=torch.uint8, device=kv.device)
    records[..., :D].copy_(q8.view(blocks, page, D).view(torch.uint8))
    records[..., D:].copy_(scale.to(torch.float8_e8m0fnu).view(torch.uint8))
    deq = (q8.float() * scale.unsqueeze(-1)).view(blocks * page, D)
    cache = records.view(blocks, page, 1, ROW_BYTES).view(torch.float8_e4m3fn)
    return cache, deq


def slot_indices(num_tokens, width, num_slots, lengths):
    """Distinct slots per token; entries at or past the length are -1."""
    idx = torch.stack(
        [torch.randperm(num_slots, device=DEVICE)[:width] for _ in range(num_tokens)]
    ).to(torch.int32)
    pos = torch.arange(width, device=DEVICE)
    return torch.where(pos < lengths.unsqueeze(1), idx, -1)


def reference(
    q, swa_rows, swa_idx, swa_len, extra_rows, extra_idx, extra_len, sink, scale
):
    """fp32 attention of each token over its valid rows, with the attention sink
    in the softmax denominator. MLA's V is its K row."""
    rows, valid = [], []
    for table, idx, length in (
        (swa_rows, swa_idx, swa_len),
        (extra_rows, extra_idx, extra_len),
    ):
        if table is None:
            continue
        rows.append(table[idx.clamp_min(0).long()])
        valid.append(torch.arange(idx.shape[1], device=DEVICE) < length.unsqueeze(1))
    k = torch.cat(rows, 1)  # (T, L, D)
    mask = torch.cat(valid, 1)  # (T, L)
    s = torch.einsum("thd,tld->thl", q.float(), k) * scale
    s = s.masked_fill(~mask.unsqueeze(1), float("-inf"))
    lse = torch.logsumexp(s, -1, keepdim=True)
    p = torch.exp(s - lse)
    out = torch.einsum("thl,tld->thd", p, k)
    keep = torch.exp(lse) / (torch.exp(lse) + torch.exp(sink.view(1, -1, 1)))
    return out * keep


@pytest.mark.parametrize("num_heads", [16, 64])
@pytest.mark.parametrize("with_extra", [True, False])
def test_direct_prefill_matches_dequantized_attention(num_heads, with_extra):
    torch.manual_seed(0)
    tokens, page, blocks = 96, 64, 24
    num_slots = page * blocks
    scale = D**-0.5

    swa_cache, swa_rows = pack_v41(
        torch.randn(blocks, page, D, device=DEVICE, dtype=torch.bfloat16)
    )
    swa_len = torch.randint(1, SWA + 1, (tokens,), device=DEVICE, dtype=torch.int32)
    swa_idx = slot_indices(tokens, SWA, num_slots, swa_len)

    extra_cache = extra_rows = extra_idx = extra_len = None
    if with_extra:
        extra_cache, extra_rows = pack_v41(
            torch.randn(blocks, page, D, device=DEVICE, dtype=torch.bfloat16)
        )
        extra_len = torch.randint(
            1, TOPK + 1, (tokens,), device=DEVICE, dtype=torch.int32
        )
        extra_idx = slot_indices(tokens, TOPK, num_slots, extra_len)

    q = torch.randn(tokens, num_heads, D, device=DEVICE, dtype=torch.bfloat16)
    sink = torch.randn(num_heads, device=DEVICE, dtype=torch.float32)

    out, _ = flash_mla_with_kvcache(
        q=q.unsqueeze(1),
        k_cache=swa_cache,
        head_dim_v=D,
        block_table=None,
        cache_seqlens=None,
        softmax_scale=scale,
        is_fp8_kvcache=True,
        indices=swa_idx.unsqueeze(1),
        topk_length=swa_len,
        attn_sink=sink,
        extra_k_cache=extra_cache,
        extra_indices_in_kvcache=(
            extra_idx.unsqueeze(1) if extra_idx is not None else None
        ),
        extra_topk_length=extra_len,
        is_prefill=True,
    )
    ref = reference(
        q, swa_rows, swa_idx, swa_len, extra_rows, extra_idx, extra_len, sink, scale
    )
    torch.testing.assert_close(out.squeeze(1).float(), ref, atol=2e-2, rtol=2e-2)


def test_legacy_rejects_prefill():
    set_deepklox_api(False)
    with pytest.raises(NotImplementedError, match="deepklox"):
        flash_mla_with_kvcache(
            q=torch.zeros(1, 1, 16, D, device=DEVICE, dtype=torch.bfloat16),
            k_cache=torch.zeros(1, 64, 1, ROW_BYTES, device=DEVICE, dtype=torch.uint8),
            is_prefill=True,
        )
