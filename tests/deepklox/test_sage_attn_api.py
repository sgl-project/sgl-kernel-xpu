import inspect
import sys
import types

import pytest
import sgl_kernel.sage_attn as sage_attn_mod

OPS = ["sageattn_v3", "sageattn_v3_hybrid"]


class _Sentinel:
    def __init__(self, label):
        self.label = label

    def __repr__(self):
        return f"<{self.label}>"


def _fake_deepklox(monkeypatch, name):
    calls = []
    result = _Sentinel(f"{name} result")

    def fake_op(*args, **kwargs):
        calls.append((args, kwargs))
        return result

    fake = types.SimpleNamespace(**{name: fake_op})
    monkeypatch.setattr(sage_attn_mod, "import_deepklox", lambda: fake)
    return calls, result


@pytest.mark.parametrize("name", OPS)
def test_wrapper_forwards_every_argument(monkeypatch, name):
    calls, result = _fake_deepklox(monkeypatch, name)
    params = inspect.signature(getattr(sage_attn_mod, name)).parameters
    kwargs = {p: _Sentinel(p) for p in params}
    assert getattr(sage_attn_mod, name)(**kwargs) is result
    assert calls == [((), kwargs)]


@pytest.mark.parametrize("name", OPS)
def test_default_layout_is_nhd(monkeypatch, name):
    calls, _ = _fake_deepklox(monkeypatch, name)
    q, k, v = _Sentinel("q"), _Sentinel("k"), _Sentinel("v")
    getattr(sage_attn_mod, name)(q, k, v)
    assert calls[0][1]["tensor_layout"] == "NHD"


@pytest.mark.parametrize("name", OPS)
def test_device_check_is_left_to_deepklox(monkeypatch, name):
    # deepklox rejects non-CRI devices per input tensor; the wrapper must not
    # add a process-wide check of its own in front of it.
    def not_cri(*args, **kwargs):
        raise RuntimeError(f"{name} is supported on CRI (Xe3P) only")

    monkeypatch.setattr(
        sage_attn_mod,
        "import_deepklox",
        lambda: types.SimpleNamespace(**{name: not_cri}),
    )
    with pytest.raises(RuntimeError, match="CRI"):
        getattr(sage_attn_mod, name)(None, None, None)


@pytest.mark.parametrize("name", OPS)
def test_missing_deepklox_raises_import_error(monkeypatch, name):
    # A None entry in sys.modules makes `import deepklox` raise ImportError.
    monkeypatch.setitem(sys.modules, "deepklox", None)
    with pytest.raises(ImportError, match="deepklox"):
        getattr(sage_attn_mod, name)(None, None, None)


def _parameter_contract(fn):
    return [
        (p.name, p.kind, p.default) for p in inspect.signature(fn).parameters.values()
    ]


@pytest.mark.parametrize("name", OPS)
def test_signature_matches_deepklox_except_layout_default(name):
    deepklox = pytest.importorskip("deepklox")

    def without_layout_default(fn):
        return [
            (n, kind, None if n == "tensor_layout" else default)
            for n, kind, default in _parameter_contract(fn)
        ]

    ours = getattr(sage_attn_mod, name)
    assert without_layout_default(ours) == without_layout_default(
        getattr(deepklox, name)
    )
    assert inspect.signature(ours).parameters["tensor_layout"].default == "NHD"


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
