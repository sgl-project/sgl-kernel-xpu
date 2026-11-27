import types

import pytest
import sgl_kernel.nsa as nsa
import torch


@pytest.mark.parametrize("clean_logits", [False, True])
@pytest.mark.parametrize("query_dtype", [torch.uint8, torch.int8])
@pytest.mark.parametrize("packed_scales", [False, True])
def test_fp4_deepklox_arguments(monkeypatch, clean_logits, query_dtype, packed_scales):
    q = torch.empty((2, 1, 4, 64), dtype=query_dtype)
    scales = torch.empty(
        (2, 1, 4) if packed_scales else (2, 1, 4, 4),
        dtype=torch.int32 if packed_scales else torch.uint8,
    )
    cache = torch.empty((2, 64, 1, 68), dtype=torch.uint8)
    weights = torch.ones((2, 4), dtype=torch.bfloat16)
    lengths = torch.tensor([[63], [64]], dtype=torch.int64)
    tables = torch.tensor([[0], [1]], dtype=torch.int64)
    expected = torch.empty((2, 64), dtype=torch.float32)

    def kernel(query, kv, w, lens, pages, metadata, max_len, **kwargs):
        q_arg, scales_arg = query
        # int8 payloads are reinterpreted as uint8, bit-exactly and zero-copy.
        assert q_arg.dtype == torch.uint8
        assert q_arg.data_ptr() == q.data_ptr()
        assert torch.equal(q_arg, q.view(torch.uint8))
        assert scales_arg is scales
        assert kv is cache
        assert w.dtype == torch.float32 and torch.equal(w, weights.float())
        assert lens.dtype == torch.int32 and lens.tolist() == [63, 64]
        assert pages.dtype == torch.int32 and torch.equal(pages, tables.int())
        assert metadata is None and max_len == 64
        assert kwargs == {"clean_logits": False, "logits_dtype": torch.float32}
        return expected

    monkeypatch.setattr(nsa, "use_deepklox_api", lambda: True)
    monkeypatch.setattr(
        nsa,
        "import_deepklox",
        lambda: types.SimpleNamespace(fp8_fp4_paged_mqa_logits=kernel),
    )
    result = nsa.fp4_paged_mqa_logits(
        (q, scales), cache, weights, lengths, tables, object(), 64, clean_logits
    )
    assert result is expected


@pytest.mark.parametrize("clean_logits", [False, True])
def test_fp4_native_arguments_unchanged(monkeypatch, clean_logits):
    query = (object(), object())
    cache, weights, lengths, tables, metadata = (object() for _ in range(5))
    expected = object()

    def kernel(*args):
        assert args == (
            *query,
            cache,
            weights,
            lengths,
            tables,
            metadata,
            64,
            clean_logits,
        )
        return expected

    def unexpected_import():
        pytest.fail("Native dispatch must not import DeepKloX")

    monkeypatch.setattr(nsa, "use_deepklox_api", lambda: False)
    monkeypatch.setattr(nsa, "import_deepklox", unexpected_import)
    monkeypatch.setattr(
        nsa.torch.ops.sgl_kernel,
        "fp4_paged_mqa_logits",
        types.SimpleNamespace(default=kernel),
    )
    result = nsa.fp4_paged_mqa_logits(
        query, cache, weights, lengths, tables, metadata, 64, clean_logits
    )
    assert result is expected


@pytest.mark.parametrize("precision", ["fp4", "fp8"])
@pytest.mark.parametrize("clean_logits", [False, True])
@pytest.mark.parametrize("tail_value", [1234.0, float("nan")], ids=["nonzero", "nan"])
@pytest.mark.parametrize(
    "next_n,limits",
    [
        (1, [0, 1, 2, 5, 8]),
        (3, [-2, -1, 0, -1, 0, 1, 0, 1, 2, 3, 4, 5, 6, 7, 8]),
    ],
)
def test_deepklox_masks_invalid_logits(
    monkeypatch, precision, clean_logits, tail_value, next_n, limits
):
    batch, heads, max_len = 5, 2, 8
    original = torch.arange(
        1, batch * next_n * max_len + 1, dtype=torch.float32
    ).reshape(batch * next_n, max_len)
    logits = original.clone()
    expected = original.clone()
    for row, limit in enumerate(limits):
        logits[row, max(0, limit) :] = tail_value
        expected[row, max(0, limit) :] = 0

    def kernel(query, *args, **kwargs):
        assert query[0].shape[:2] == (batch, next_n)
        assert kwargs["clean_logits"] is False
        return logits

    monkeypatch.setattr(nsa, "use_deepklox_api", lambda: True)
    monkeypatch.setattr(
        nsa,
        "import_deepklox",
        lambda: types.SimpleNamespace(fp8_fp4_paged_mqa_logits=kernel),
    )
    query_dim = 64 if precision == "fp4" else 128
    query = torch.empty((batch, next_n, heads, query_dim), dtype=torch.uint8)
    if precision == "fp4":
        query = (
            query,
            torch.empty((batch, next_n, heads, 4), dtype=torch.uint8),
        )
    op = getattr(nsa, f"{precision}_paged_mqa_logits")
    result = op(
        query,
        torch.empty((batch, 64, 1, query_dim + 4), dtype=torch.uint8),
        torch.ones((batch * next_n, heads), dtype=torch.float32),
        torch.tensor([[0], [1], [2], [5], [8]], dtype=torch.int64),
        torch.zeros((batch, 1), dtype=torch.int32),
        None,
        max_len,
        clean_logits=clean_logits,
    )
    assert result is logits
    torch.testing.assert_close(result, expected, rtol=0, atol=0)


def test_fp4_deepklox_keeps_invalid_logits_when_asked(monkeypatch):
    """zero_invalid_logits=False returns DeepKloX's logits as is: no pass over
    the positions >= seq_len, which length-aware top-k consumers never read."""
    logits = torch.full((2, 8), float("nan"))
    logits[:, :3] = 1.0
    original = logits.clone()
    monkeypatch.setattr(nsa, "use_deepklox_api", lambda: True)
    monkeypatch.setattr(
        nsa,
        "import_deepklox",
        lambda: types.SimpleNamespace(
            fp8_fp4_paged_mqa_logits=lambda *args, **kwargs: logits
        ),
    )
    monkeypatch.setattr(
        nsa,
        "_zero_invalid_logits",
        lambda *a: pytest.fail("must not touch the invalid positions"),
    )
    result = nsa.fp4_paged_mqa_logits(
        (
            torch.empty((2, 1, 4, 64), dtype=torch.uint8),
            torch.empty((2, 1, 4, 4), dtype=torch.uint8),
        ),
        torch.empty((2, 64, 1, 68), dtype=torch.uint8),
        torch.ones((2, 4)),
        torch.tensor([3, 3], dtype=torch.int32),
        torch.zeros((2, 1), dtype=torch.int32),
        None,
        8,
        zero_invalid_logits=False,
    )
    assert result is logits
    torch.testing.assert_close(result, original, equal_nan=True, rtol=0, atol=0)


@pytest.mark.parametrize("precision", ["fp4", "fp8"])
@pytest.mark.parametrize("shape", [(), (2, 2), (2, 1, 1)])
def test_deepklox_rejects_invalid_lengths(monkeypatch, precision, shape):
    monkeypatch.setattr(nsa, "use_deepklox_api", lambda: True)
    op = getattr(nsa, f"{precision}_paged_mqa_logits")
    with pytest.raises(ValueError, match="seq_lens must have shape"):
        op(
            torch.empty((2, 4, 128), dtype=torch.uint8),
            None,
            None,
            torch.empty(shape),
            None,
            None,
            64,
        )


@pytest.mark.parametrize("precision", ["fp4", "fp8"])
def test_deepklox_import_error_propagates(monkeypatch, precision):
    def missing_package():
        raise ImportError("DeepKloX unavailable")

    monkeypatch.setattr(nsa, "use_deepklox_api", lambda: True)
    monkeypatch.setattr(nsa, "import_deepklox", missing_package)
    op = getattr(nsa, f"{precision}_paged_mqa_logits")
    with pytest.raises(ImportError, match="DeepKloX unavailable"):
        op(
            torch.empty((2, 4, 128), dtype=torch.uint8),
            None,
            None,
            torch.tensor([1, 1]),
            None,
            None,
            64,
        )


@pytest.mark.parametrize("query_dtype", [torch.uint8, torch.int8])
@pytest.mark.parametrize("query_rank", [3, 4])
def test_fp4_sparse_deepklox_arguments(monkeypatch, query_dtype, query_rank):
    rows, heads = 3, 32
    q = torch.empty(
        (rows, heads, 64) if query_rank == 3 else (rows, 1, heads, 64),
        dtype=query_dtype,
    )
    scales = torch.empty(q.shape[:-1], dtype=torch.int32)
    cache = torch.empty((2, 128, 1, 68), dtype=torch.uint8)
    weights = torch.ones((rows, heads), dtype=torch.float32)
    lengths = torch.tensor([5, 64, 200], dtype=torch.int64)
    tables = torch.tensor([[0, 1], [1, 0], [0, 1]], dtype=torch.int64)
    ids = torch.zeros((rows, 4), dtype=torch.int32)
    metadata, expected = object(), object()

    def get_metadata(lens, table, indices, page_kv, block_ids, qk_dtype, size):
        assert lens.dtype == torch.int32 and lens.tolist() == [5, 64, 200]
        assert table.dtype == torch.int32 and torch.equal(table, tables.int())
        assert indices.dtype == torch.int32 and indices.shape == (rows,)
        assert page_kv == 128 and block_ids is ids and size == 8
        assert qk_dtype == torch.uint8
        return metadata

    def logits(query, kv, w, meta, num_blocks, size):
        q_arg, scales_arg = query
        assert q_arg.dtype == torch.uint8 and q_arg.shape == (rows, 1, heads, 64)
        assert q_arg.data_ptr() == q.data_ptr()
        assert scales_arg.shape == (rows, 1, heads)
        assert kv is cache and meta is metadata
        assert w.dtype == torch.bfloat16 and torch.equal(w.float(), weights)
        assert num_blocks == 4 and size == 8
        return expected

    monkeypatch.setattr(nsa, "use_deepklox_api", lambda: True)
    monkeypatch.setattr(
        nsa,
        "import_deepklox",
        lambda: types.SimpleNamespace(
            get_paged_sparse_mqa_logits_metadata=get_metadata,
            fp8_fp4_paged_sparse_mqa_logits=logits,
        ),
    )
    result = nsa.fp4_paged_sparse_mqa_logits(
        (q, scales), cache, weights, lengths, tables, ids, 8
    )
    assert result is expected


def test_fp4_sparse_requires_deepklox(monkeypatch):
    monkeypatch.setattr(nsa, "use_deepklox_api", lambda: False)
    with pytest.raises(RuntimeError, match="USE_DEEPKLOX"):
        nsa.fp4_paged_sparse_mqa_logits(*([None] * 6), 8)


def _xe3p_with_deepklox() -> bool:
    if not torch.xpu.is_available():
        return False
    try:
        import deepklox
    except ImportError:
        return False
    return bool(deepklox._C.is_xe3p())


@pytest.mark.skipif(
    not _xe3p_with_deepklox(), reason="needs an Xe3P XPU with deepklox installed"
)
@pytest.mark.parametrize("block_size", [8, 16])
def test_fp4_sparse_matches_dense_logits(monkeypatch, block_size):
    """Each valid sparse column scores the same token as the dense paged logits,
    for unordered block ids spread over non-contiguous pages."""
    monkeypatch.setattr(nsa, "use_deepklox_api", lambda: True)
    g = torch.Generator().manual_seed(0)
    rows, heads, page_size, pages, num_blocks = 4, 32, 128, 6, 8
    lengths = torch.tensor([1, 100, 300, 700], dtype=torch.int32)
    payload = torch.randint(0, 256, (pages, page_size * 64), generator=g)
    # UE8M0 scales of 2^-2 .. 2^1; 0xFF would be NaN.
    scale_bytes = torch.randint(125, 129, (pages, page_size * 4), generator=g)
    cache = (
        torch.cat([payload, scale_bytes], 1)
        .to(torch.uint8)
        .view(pages, page_size, 1, 68)
        .xpu()
    )
    q = torch.randint(-128, 128, (rows, heads, 64), generator=g, dtype=torch.int8)
    scales = torch.full((rows, heads), 0x7F7F7F7F, dtype=torch.int32)
    # bf16-exact weights: the sparse kernel scores with bf16 weights.
    weights = torch.randn(rows, heads, generator=g).bfloat16().float()
    tables = torch.stack([torch.randperm(pages, generator=g) for _ in range(rows)])
    ids = torch.full((rows, num_blocks), -1, dtype=torch.int32)
    for row, length in enumerate(lengths.tolist()):
        count = min(num_blocks, -(-length // block_size))
        last = (length - 1) // block_size
        others = torch.randperm(last, generator=g)[: count - 1]
        picked = torch.cat([others, torch.tensor([last])])
        ids[row, :count] = picked[torch.randperm(count, generator=g)].int()

    q, scales, weights = q.xpu(), scales.xpu(), weights.xpu()
    lengths, tables, ids = lengths.xpu(), tables.int().xpu(), ids.xpu()
    dense = nsa.fp4_paged_mqa_logits(
        (q, scales),
        cache,
        weights,
        lengths,
        tables,
        None,
        pages * page_size,
        zero_invalid_logits=False,
    )
    sparse = nsa.fp4_paged_sparse_mqa_logits(
        (q, scales), cache, weights, lengths, tables, ids, block_size
    )
    assert sparse.dtype == torch.bfloat16
    assert sparse.shape == (rows, num_blocks * block_size)
    for row, length in enumerate(lengths.tolist()):
        for slot, block in enumerate(ids[row].tolist()):
            if block < 0:
                continue
            tokens = torch.arange(block * block_size, (block + 1) * block_size)
            live = tokens < length
            got = sparse[row, slot * block_size : (slot + 1) * block_size][live.xpu()]
            want = dense[row, tokens[live].xpu()]
            torch.testing.assert_close(got.float(), want, rtol=1e-2, atol=1e-2)
