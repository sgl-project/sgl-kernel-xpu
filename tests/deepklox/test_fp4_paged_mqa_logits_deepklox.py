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
