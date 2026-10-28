"""Contract tests for the sgl_kernel ops that only deepklox implements today
(the DeepSeek V4.1 delayed mHC ops and the Qwen3.8 HC ops).

These ops take deepklox's API as their own and always call deepklox. The tests
check that contract without needing an XPU:

1. every wrapper forwards each of its arguments, unchanged, to the deepklox
   function of the same name and returns that function's result;
2. a missing `deepklox` package gives an ImportError that names it;
3. with `deepklox` installed, every wrapper's parameters (names, kinds,
   defaults) match deepklox's, so the two cannot drift apart silently.

The results are checked on Xe3P by test_deepklox_mhc_numerics.py and
test_deepklox_hc_numerics.py.
"""

import inspect
import sys
import types

import pytest
import sgl_kernel.hc as hc_mod
import sgl_kernel.mhc as mhc_mod

# fused_hc_head and mhc_fused_post_pre have native kernels, so they keep the
# native API with a deepklox backend (see test_deepklox_api_parity.py).
DEEPKLOX_ONLY_OPS = [
    (mhc_mod, "mhc_pre_delayed"),
    (mhc_mod, "mhc_fused_post_pre_delayed"),
    (hc_mod, "hc_silu"),
    (hc_mod, "hc_gate_mix"),
    (hc_mod, "hc_combine"),
]

OP_IDS = [name for _, name in DEEPKLOX_ONLY_OPS]


class _Sentinel:
    def __init__(self, label):
        self.label = label

    def __repr__(self):
        return f"<{self.label}>"


def _fake_deepklox(name, calls):
    result = _Sentinel(f"{name} result")

    def fake_op(*args, **kwargs):
        calls.append((args, kwargs))
        return result

    return types.SimpleNamespace(**{name: fake_op}), result


@pytest.mark.parametrize("module, name", DEEPKLOX_ONLY_OPS, ids=OP_IDS)
def test_wrapper_forwards_every_argument(monkeypatch, module, name):
    calls = []
    fake, result = _fake_deepklox(name, calls)
    monkeypatch.setattr(module, "import_deepklox", lambda: fake)
    wrapper = getattr(module, name)

    params = inspect.signature(wrapper).parameters.values()
    if any(p.kind is inspect.Parameter.VAR_POSITIONAL for p in params):
        args = tuple(_Sentinel(f"arg{i}") for i in range(3))
        assert wrapper(*args) is result
        assert calls == [(args, {})]
        return

    kwargs = {p.name: _Sentinel(p.name) for p in params}
    assert wrapper(**kwargs) is result
    assert calls == [((), kwargs)]


@pytest.mark.parametrize("module, name", DEEPKLOX_ONLY_OPS, ids=OP_IDS)
def test_missing_deepklox_raises_import_error(monkeypatch, module, name):
    # A None entry in sys.modules makes `import deepklox` raise ImportError.
    monkeypatch.setitem(sys.modules, "deepklox", None)
    wrapper = getattr(module, name)
    params = inspect.signature(wrapper).parameters.values()
    if any(p.kind is inspect.Parameter.VAR_POSITIONAL for p in params):
        kwargs = {}
    else:
        kwargs = {p.name: None for p in params}

    with pytest.raises(ImportError, match="deepklox"):
        wrapper(**kwargs)


def _parameter_contract(fn):
    return [
        (p.name, p.kind, p.default) for p in inspect.signature(fn).parameters.values()
    ]


@pytest.mark.parametrize("module, name", DEEPKLOX_ONLY_OPS, ids=OP_IDS)
def test_signature_matches_deepklox(module, name):
    deepklox = pytest.importorskip("deepklox")
    assert _parameter_contract(getattr(module, name)) == _parameter_contract(
        getattr(deepklox, name)
    )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
