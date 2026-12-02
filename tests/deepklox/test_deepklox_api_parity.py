"""The deepklox implementations behind USE_DEEPKLOX must keep the native
sgl-kernel-xpu API: the same parameters (names, kinds, order, defaults) and
the same return shape. Otherwise turning the flag on changes how a caller's
arguments bind, or breaks how it unpacks the result.

These tests need neither an XPU nor deepklox.
"""

import importlib
import inspect
import sys
import types

import pytest
import sgl_kernel.attention as attention_mod
import sgl_kernel.flash_attn as flash_attn_mod
import sgl_kernel.gdn_attn as gdn_mod
import sgl_kernel.hc as hc_mod
import sgl_kernel.mamba as mamba_mod
import sgl_kernel.mhc as mhc_mod
import sgl_kernel.qsa_mqa as qsa_mqa_mod
import torch

# The package exports a function of the same name, which shadows the module
# attribute, so `import sgl_kernel.qsa_sparse_attention as ...` would bind it.
qsa_attn_mod = importlib.import_module("sgl_kernel.qsa_sparse_attention")

PAIRS = [
    (
        flash_attn_mod,
        "_flash_attn_with_kvcache_legacy",
        "_flash_attn_with_kvcache_deepklox",
    ),
    (
        flash_attn_mod,
        "_flash_attn_varlen_func_legacy",
        "_flash_attn_varlen_func_deepklox",
    ),
    (
        attention_mod,
        "_flash_mla_with_kvcache_legacy",
        "_flash_mla_with_kvcache_deepklox",
    ),
    (attention_mod, "_flash_mla_sparse_fwd_legacy", "_flash_mla_sparse_fwd_deepklox"),
    (mhc_mod, "_mhc_pre_legacy", "_mhc_pre_deepklox"),
    (mhc_mod, "_mhc_post_legacy", "_mhc_post_deepklox"),
    (mhc_mod, "_fused_hc_head_legacy", "_fused_hc_head_deepklox"),
    (mhc_mod, "_mhc_fused_post_pre_legacy", "_mhc_fused_post_pre_deepklox"),
    (gdn_mod, "_gated_delta_rule_legacy", "_gated_delta_rule_deepklox"),
    (gdn_mod, "_gated_delta_rule_verify_legacy", "_gated_delta_rule_verify_deepklox"),
    (mamba_mod, "_causal_conv1d_fn_xpu_legacy", "_causal_conv1d_fn_xpu_deepklox"),
    (
        mamba_mod,
        "_causal_conv1d_update_xpu_legacy",
        "_causal_conv1d_update_xpu_deepklox",
    ),
    (hc_mod, "_hc_silu_legacy", "_hc_silu_deepklox"),
    (hc_mod, "_hc_gate_mix_legacy", "_hc_gate_mix_deepklox"),
    (hc_mod, "_hc_combine_legacy", "_hc_combine_deepklox"),
    (hc_mod, "_hc_combine_norm_legacy", "_hc_combine_norm_deepklox"),
    (qsa_attn_mod, "_qsa_sparse_attention_legacy", "_qsa_sparse_attention_deepklox"),
    (qsa_mqa_mod, "_qsa_mqa_prefill_legacy", "_qsa_mqa_prefill_deepklox"),
    (qsa_mqa_mod, "_qsa_mqa_decode_legacy", "_qsa_mqa_decode_deepklox"),
]


def _parameter_contract(fn):
    return [
        (p.name, p.kind, p.default) for p in inspect.signature(fn).parameters.values()
    ]


@pytest.mark.parametrize(
    "module, native, deepklox", PAIRS, ids=[native for _, native, _ in PAIRS]
)
def test_deepklox_impl_takes_native_parameters(module, native, deepklox):
    assert _parameter_contract(getattr(module, deepklox)) == _parameter_contract(
        getattr(module, native)
    )


def test_fa_result_has_native_shape():
    out, lse = object(), object()
    assert flash_attn_mod._legacy_fa_result(out, False) is out
    assert flash_attn_mod._legacy_fa_result((out, lse), True) == (out, lse)


def test_flash_mla_with_kvcache_sparse_call_without_block_table(monkeypatch):
    # Sparse decode callers pass neither block_table nor cache_seqlens; the
    # deepklox path must accept that and always return the lse, like legacy.
    calls = []

    def fake_flash_mla_with_kvcache(*args, **kwargs):
        calls.append((args, kwargs))
        # deepklox's lse is (batch, seq_len_q, num_heads).
        return "out", torch.zeros(2, 1, 16)

    monkeypatch.setattr(
        attention_mod,
        "_import_deepklox_flash_mla",
        lambda: (fake_flash_mla_with_kvcache, None),
    )
    q, k_cache, indices = object(), object(), object()
    result = attention_mod._flash_mla_with_kvcache_deepklox(
        q=q, k_cache=k_cache, indices=indices, is_fp8_kvcache=True
    )

    assert result[0] == "out"
    assert result[1].shape == (2, 16, 1)  # native: (batch, num_heads, seq_len_q)
    (args, kwargs) = calls[0]
    assert args == (q, k_cache, None, None, 512)
    assert kwargs["indices"] is indices and kwargs["return_softmax_lse"] is True
    # deepklox before the FP8 direct prefill has no is_prefill keyword; decode
    # calls must not pass it.
    assert "is_prefill" not in kwargs
    attention_mod._flash_mla_with_kvcache_deepklox(
        q=q, k_cache=k_cache, indices=indices, is_fp8_kvcache=True, is_prefill=True
    )
    assert calls[1][1]["is_prefill"] is True


def test_mhc_post_native_keyword_names(monkeypatch):
    calls = []
    monkeypatch.setattr(
        mhc_mod,
        "_import_deepklox_mhc",
        lambda: (None, lambda *args: calls.append(args) or "residual"),
    )
    monkeypatch.setattr(mhc_mod, "use_deepklox_api", lambda: True)
    x, residual, post, comb = object(), object(), object(), object()

    assert (
        mhc_mod.mhc_post(x=x, residual=residual, post_layer_mix=post, comb_res_mix=comb)
        == "residual"
    )
    assert calls == [(x, residual, post, comb)]


def test_fused_hc_head_deepklox_allocates_output(monkeypatch):
    # deepklox's hc_head_fused writes into `out`; the native op returns it.
    calls = []

    def fake_hc_head_fused(x, hc_fn, hc_scale, hc_base, out, rms_eps, hc_eps):
        calls.append((x, hc_fn, hc_scale, hc_base, out.shape, rms_eps, hc_eps))
        out.fill_(1.0)

    monkeypatch.setattr(
        mhc_mod,
        "import_deepklox",
        lambda: types.SimpleNamespace(hc_head_fused=fake_hc_head_fused),
    )
    x = torch.zeros(3, 4, 8, dtype=torch.bfloat16)
    fn, scale, base = object(), object(), object()

    out = mhc_mod._fused_hc_head_deepklox(x, fn, scale, base, 1e-5, 1e-6)

    assert out.shape == (3, 8) and out.dtype == torch.bfloat16
    assert torch.all(out == 1.0)
    assert calls == [(x, fn, scale, base, (3, 8), 1e-5, 1e-6)]


def test_mhc_fused_post_pre_deepklox_results(monkeypatch):
    # deepklox and the native op both return post_mix as [T, HC, 1].
    residual, comb, layer_input = object(), object(), object()
    post = torch.zeros(5, 4, 1)
    monkeypatch.setattr(
        mhc_mod,
        "import_deepklox",
        lambda: types.SimpleNamespace(
            mhc_fused_post_pre=lambda *a, **k: (residual, post, comb, layer_input)
        ),
    )
    args = [object()] * 7

    result = mhc_mod._mhc_fused_post_pre_deepklox(*args)

    assert result == (residual, post, comb, layer_input)
    with pytest.raises(NotImplementedError, match="n_splits"):
        mhc_mod._mhc_fused_post_pre_deepklox(*args, n_splits=2)


@pytest.mark.parametrize(
    "name", ["hc_silu", "hc_gate_mix", "hc_combine", "hc_combine_norm"]
)
@pytest.mark.parametrize("enabled", [False, True])
def test_hc_dispatch(monkeypatch, name, enabled):
    calls = []
    monkeypatch.setattr(hc_mod, "use_deepklox_api", lambda: enabled)
    monkeypatch.setattr(hc_mod, f"_{name}_legacy", lambda *a: calls.append("legacy"))
    monkeypatch.setattr(
        hc_mod, f"_{name}_deepklox", lambda *a: calls.append("deepklox")
    )
    getattr(hc_mod, name)(1, 2)
    assert calls == ["deepklox" if enabled else "legacy"]


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
