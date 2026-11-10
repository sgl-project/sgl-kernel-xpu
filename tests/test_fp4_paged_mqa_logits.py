import pytest
import torch
from sgl_kernel import fp4_paged_mqa_logits

pytestmark = pytest.mark.skipif(
    not torch.xpu.is_available(), reason="XPU not available"
)


HEAD_DIM = 128
PACKED_DIM = 64
GROUPS = 4
PAGE_SIZE = 64

# Quantization error limit against original BF16 inputs.
FP4_DIFF_TOL = 0.02


def _quantize_mxfp4(values):
    groups = values.float().reshape(*values.shape[:-1], GROUPS, 32)
    exponent = torch.ceil(torch.log2(groups.abs().amax(-1).clamp_min(1e-4) / 6))
    exponent = exponent.clamp(-126, 127)
    scales = (exponent + 127).to(torch.uint8)
    normalized = (groups / torch.exp2(exponent).unsqueeze(-1)).reshape(values.shape)
    magnitude = normalized.abs()
    codes = torch.zeros_like(normalized, dtype=torch.uint8)
    for midpoint in (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0):
        # E2M1 round-to-nearest-even, including midpoint ties.
        upper = (
            magnitude >= midpoint
            if midpoint in (0.75, 1.75, 3.5)
            else magnitude > midpoint
        )
        codes += upper.to(torch.uint8)
    codes |= ((normalized < 0) & (codes != 0)).to(torch.uint8) << 3
    packed = codes[..., 0::2] | (codes[..., 1::2] << 4)
    restored = _decode_fp4(packed) * _decode_scale(scales).repeat_interleave(32, -1)
    return packed.contiguous(), scales, restored.to(torch.bfloat16)


def _calc_diff(actual, expected):
    # Symmetric normalized squared error. Accumulate in CPU FP64
    # so this check also works on XPUs without native FP64.
    actual = actual.cpu().double()
    expected = expected.cpu().double()
    denominator = (actual.square() + expected.square()).sum()
    if denominator.item() == 0:
        return 0.0
    return (1 - 2 * (actual * expected).sum() / denominator).item()


def _float_paged_reference(q, keys, weights, lengths, block_tables, max_seq_len):
    page_size = keys.shape[1]
    q = q.float()
    output = torch.empty(
        (q.shape[0], max_seq_len), device=q.device, dtype=torch.float32
    )
    # Bound reference memory independently of context length and head count.
    for start in range(0, max_seq_len, 1024):
        positions = torch.arange(start, min(start + 1024, max_seq_len), device=q.device)
        pages = block_tables[:, positions // page_size].long()
        gathered = keys[pages, positions % page_size].float()
        dots = torch.bmm(q, gathered.transpose(1, 2))
        scores = (dots.relu() * weights.unsqueeze(-1)).sum(1)
        output[:, start : start + positions.numel()] = scores.masked_fill(
            positions.unsqueeze(0) >= lengths.reshape(-1, 1), 0
        )
    return output


def _decode_fp4(code: torch.Tensor) -> torch.Tensor:
    code = code.to(torch.int16)
    code = torch.stack((code & 0xF, (code >> 4) & 0xF), dim=-1).flatten(-2)
    magnitudes = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0],
        device=code.device,
        dtype=torch.float32,
    )
    value = magnitudes[(code & 0x7).long()]
    return torch.where((code & 0x8) != 0, -value, value)


def _decode_scale(scale: torch.Tensor) -> torch.Tensor:
    return torch.pow(2.0, scale.to(torch.float32) - 127.0)


def _reference(q, q_scale, cache, weights, seq_lens, block_tables, max_seq_len):
    page_size = cache.shape[1]
    cache_flat = cache.reshape(cache.shape[0], -1)
    packed = cache_flat[:, : page_size * PACKED_DIM].reshape(-1, page_size, PACKED_DIM)
    scales = cache_flat[:, page_size * PACKED_DIM :].reshape(-1, page_size, GROUPS)
    queries = _decode_fp4(q) * _decode_scale(q_scale).repeat_interleave(32, -1)
    keys = _decode_fp4(packed) * _decode_scale(scales).repeat_interleave(32, -1)
    return _float_paged_reference(
        queries, keys, weights, seq_lens, block_tables, max_seq_len
    )


def _make_inputs(batch, heads, max_seq_len, page_size=PAGE_SIZE):
    device = torch.device("xpu")
    torch.manual_seed(batch * 1000 + heads * 10 + max_seq_len)
    pages_per_batch = (max_seq_len + page_size - 1) // page_size
    num_pages = max(1, batch * pages_per_batch)
    q = torch.randint(
        0, 256, (batch, heads, PACKED_DIM), device=device, dtype=torch.uint8
    )
    q_scale = torch.randint(
        126, 129, (batch, heads, GROUPS), device=device, dtype=torch.uint8
    )
    cache = torch.randint(
        0,
        256,
        (num_pages, page_size, 1, PACKED_DIM + GROUPS),
        device=device,
        dtype=torch.uint8,
    )
    # The cache stores all packed payloads before per-token group scales.
    cache.view(num_pages, -1)[:, page_size * PACKED_DIM :] = torch.randint(
        126,
        129,
        (num_pages, page_size * GROUPS),
        device=device,
        dtype=torch.uint8,
    )
    weights = torch.randint(-8, 9, (batch, heads), device=device).to(torch.float32) / 8
    lengths = [0, 1, 63, 64, 65, max_seq_len - 1, max_seq_len]
    seq_lens = torch.tensor(
        [min(max_seq_len, lengths[i % len(lengths)]) for i in range(batch)],
        device=device,
        dtype=torch.int32,
    )
    if batch:
        seq_lens[-1] = max_seq_len
    page_order = torch.randperm(
        batch * pages_per_batch, device=device, dtype=torch.int32
    )
    block_tables = page_order.view(batch, pages_per_batch)
    return q, q_scale, cache, weights, seq_lens, block_tables


@pytest.mark.parametrize(
    "batch,heads,max_seq_len,page_size",
    [(1, 1, 1, 64), (7, 33, 65, 64), (7, 65, 129, 128)],
)
def test_fp4_paged_mqa_logits_boundaries(batch, heads, max_seq_len, page_size):
    q, q_scale, cache, weights, seq_lens, block_tables = _make_inputs(
        batch, heads, max_seq_len, page_size
    )
    ref = _reference(q, q_scale, cache, weights, seq_lens, block_tables, max_seq_len)
    # Entire masked pages must not dereference unused page-table entries.
    block_tables[seq_lens == 0] = -1
    got = fp4_paged_mqa_logits(
        (q, q_scale),
        cache,
        weights,
        seq_lens,
        block_tables,
        None,
        max_seq_len,
        clean_logits=page_size == 128,
    )
    torch.testing.assert_close(got, ref, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("packed_scales", [False, True])
@pytest.mark.parametrize("query_dtype", [torch.uint8, torch.int8])
def test_fp4_paged_mqa_logits_query_layout(packed_scales, query_dtype):
    max_seq_len = 129
    q, q_scale, cache, weights, seq_lens, block_tables = _make_inputs(
        7, 33, max_seq_len
    )
    ref = _reference(q, q_scale, cache, weights, seq_lens, block_tables, max_seq_len)
    q = q.view(query_dtype)
    if packed_scales:
        q_scale = q_scale.view(torch.int32).squeeze(-1)
        q = q.unsqueeze(1)
        q_scale = q_scale.unsqueeze(1)
    seq_lens = seq_lens.unsqueeze(1)
    metadata = torch.empty((0,), device=q.device, dtype=torch.int32)
    got = fp4_paged_mqa_logits(
        (q, q_scale), cache, weights, seq_lens, block_tables, metadata, max_seq_len
    )
    torch.testing.assert_close(got, ref, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize(
    "heads,page_size,num_sequences,avg_kv,max_queries",
    [
        (12, 64, 64, 257, 1),
        (16, 128, 64, 257, 1),
        (20, 64, 64, 1024, 3),
        (32, 128, 64, 1024, 3),
        (64, 64, 64, 8192, 1),
        (32, 64, 256, 1024, 1),
        (32, 64, 1, 65536, 1),
    ],
)
def test_fp4_paged_mqa_logits(heads, page_size, num_sequences, avg_kv, max_queries):
    # Expand shared page tables into query rows with growing context lengths.
    device = torch.device("xpu")
    torch.manual_seed(heads * 10000 + page_size * 100 + num_sequences + avg_kv)
    counts = torch.randint(1, max_queries + 1, (num_sequences,), device=device)
    counts[-1] = max_queries
    indices = torch.arange(num_sequences, device=device).repeat_interleave(counts)
    context_lens = torch.randint(
        int(0.7 * avg_kv),
        int(1.3 * avg_kv) + 1,
        (num_sequences,),
        device=device,
        dtype=torch.int32,
    )
    offsets = torch.cat([torch.arange(n, device=device) for n in counts.tolist()])
    lengths = (context_lens[indices] + offsets).to(torch.int32)
    blocks_per_sequence = (context_lens + counts - 1 + page_size - 1) // page_size
    max_blocks = int(blocks_per_sequence.max().item())
    num_pages = int(blocks_per_sequence.sum().item())
    max_seq_len = max_blocks * page_size
    page_order = torch.randperm(num_pages, device=device, dtype=torch.int32)
    tables = torch.zeros((num_sequences, max_blocks), device=device, dtype=torch.int32)
    offset = 0
    for row, blocks in enumerate(blocks_per_sequence.tolist()):
        tables[row, :blocks] = page_order[offset : offset + blocks]
        offset += blocks
    tables = tables[indices].contiguous()
    batch = indices.numel()
    q = torch.randn(batch, heads, HEAD_DIM, device=device, dtype=torch.bfloat16)
    keys = torch.randn(
        num_pages, page_size, HEAD_DIM, device=device, dtype=torch.bfloat16
    )
    weights = torch.randn(batch, heads, device=device, dtype=torch.float32)
    reference = _float_paged_reference(q, keys, weights, lengths, tables, max_seq_len)
    q_packed, q_scales, q_restored = _quantize_mxfp4(q)
    k_packed, k_scales, k_restored = _quantize_mxfp4(keys)
    simulated = _float_paged_reference(
        q_restored, k_restored, weights, lengths, tables, max_seq_len
    )
    cache = torch.empty(
        (num_pages, page_size, 1, PACKED_DIM + GROUPS), device=device, dtype=torch.uint8
    )
    cache_flat = cache.view(num_pages, -1)
    cache_flat[:, : page_size * PACKED_DIM] = k_packed.reshape(num_pages, -1)
    cache_flat[:, page_size * PACKED_DIM :] = k_scales.reshape(num_pages, -1)
    packed_scales = q_scales.contiguous().view(torch.int32).squeeze(-1).unsqueeze(1)

    def run():
        return fp4_paged_mqa_logits(
            (q_packed.unsqueeze(1), packed_scales),
            cache,
            weights,
            lengths.unsqueeze(1),
            tables,
            None,
            max_seq_len,
        )

    actual = run()
    assert actual.shape == (batch, max_seq_len)
    assert actual.dtype == torch.float32
    assert actual.device == q.device
    valid = torch.arange(max_seq_len, device=device).unsqueeze(0) < lengths.unsqueeze(1)
    assert torch.isfinite(actual).all().item()
    assert torch.count_nonzero(actual.masked_select(~valid)).item() == 0
    masked = actual.masked_fill(~valid, 0)
    diff = _calc_diff(masked, reference)
    assert diff < FP4_DIFF_TOL, f"Original-input diff: {diff}"
    torch.testing.assert_close(masked, simulated, rtol=1e-4, atol=1e-4)
