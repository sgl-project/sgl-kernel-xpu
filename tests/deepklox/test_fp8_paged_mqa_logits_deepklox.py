import sys
import types

import pytest
import sgl_kernel.nsa as fp8_mqa
import torch
from sgl_kernel.nsa import fp8_paged_mqa_logits


@pytest.mark.parametrize("clean_logits", [False, True])
@pytest.mark.parametrize("query_dim", [3, 4])
def test_fp8_paged_mqa_logits_delegates_to_deepklox(
    monkeypatch, clean_logits, query_dim
):
    calls = {}
    expected = torch.zeros((2, 256), dtype=torch.float32)

    def fake_kernel(*args, **kwargs):
        calls["args"] = args
        calls["kwargs"] = kwargs
        return expected

    fake_deepklox = types.ModuleType("deepklox")
    fake_deepklox.fp8_fp4_paged_mqa_logits = fake_kernel
    monkeypatch.setitem(sys.modules, "deepklox", fake_deepklox)
    monkeypatch.setattr(fp8_mqa, "use_deepklox_api", lambda: True)

    q = torch.empty((2, 32, 128), dtype=torch.uint8)
    if query_dim == 4:
        q = q.unsqueeze(1)
    k_cache = torch.empty((4, 64, 1, 132), dtype=torch.uint8)
    weights = torch.empty((2, 32), dtype=torch.bfloat16)
    seq_lens = torch.tensor([[128], [256]], dtype=torch.int64)
    page_table = torch.empty((2, 4), dtype=torch.int64)
    metadata = torch.empty((0, 2), dtype=torch.int32)

    result = fp8_paged_mqa_logits(
        q,
        k_cache,
        weights,
        seq_lens,
        page_table,
        metadata,
        256,
        clean_logits=clean_logits,
    )

    assert result is expected
    args = calls["args"]
    q_arg, scales_arg = args[0]
    assert q_arg.shape == (2, 1, 32, 128)
    assert q_arg.dtype == torch.float8_e4m3fn
    assert q_arg.data_ptr() == q.data_ptr()
    assert scales_arg is None
    assert args[1] is k_cache
    assert args[2].dtype == torch.float32
    assert args[3].dtype == torch.int32
    assert args[3].shape == (2,)
    assert args[4].dtype == torch.int32
    assert args[5] is None
    assert args[6] == 256
    assert calls["kwargs"] == {
        "clean_logits": False,
        "logits_dtype": torch.float32,
    }


@pytest.mark.parametrize("clean_logits", [False, True])
def test_fp8_paged_mqa_logits_uses_native_fallback_when_disabled(
    monkeypatch, clean_logits
):
    calls = []
    expected = torch.empty((1, 16), dtype=torch.float32)
    monkeypatch.setattr(fp8_mqa, "use_deepklox_api", lambda: False)
    # cri (Xe3P) builds never register the native kernel; pretend it exists
    # so the native branch is reachable on any build.
    monkeypatch.setattr(fp8_mqa, "_native_fp8_paged_mqa_logits_available", lambda: True)
    monkeypatch.setattr(
        fp8_mqa.torch.ops.sgl_kernel,
        "fp8_paged_mqa_logits",
        types.SimpleNamespace(default=lambda *args: calls.append(args) or expected),
        raising=False,
    )
    q = torch.empty((1, 2, 128), dtype=torch.uint8)
    cache, weights, lengths, tables, metadata = (object() for _ in range(5))

    result = fp8_paged_mqa_logits(
        q, cache, weights, lengths, tables, metadata, 16, clean_logits
    )

    assert result is expected
    assert len(calls) == 1
    assert calls[0][0].shape == (1, 1, 2, 128)
    assert calls[0][1:] == (cache, weights, lengths, tables, metadata, 16, clean_logits)


def test_fp8_paged_mqa_logits_defaults_to_deepklox_without_native_kernel(
    monkeypatch,
):
    """On builds without the native kernel (Xe3P/cri), the flag is ignored."""
    expected = torch.zeros((1, 16), dtype=torch.float32)
    fake_deepklox = types.ModuleType("deepklox")
    fake_deepklox.fp8_fp4_paged_mqa_logits = lambda *args, **kwargs: expected
    monkeypatch.setitem(sys.modules, "deepklox", fake_deepklox)
    monkeypatch.setattr(fp8_mqa, "use_deepklox_api", lambda: False)
    monkeypatch.setattr(
        fp8_mqa, "_native_fp8_paged_mqa_logits_available", lambda: False
    )

    result = fp8_paged_mqa_logits(
        torch.empty((1, 2, 128), dtype=torch.uint8),
        object(),
        torch.empty((1, 2), dtype=torch.bfloat16),
        torch.tensor([16]),
        torch.empty((1, 1), dtype=torch.int64),
        None,
        16,
    )
    assert result is expected
