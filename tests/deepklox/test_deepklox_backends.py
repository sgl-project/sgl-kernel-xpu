"""How the deepklox backends of native ops map their arguments onto deepklox.

GDN (gated_delta_rule, gated_delta_rule_verify), causal conv1d
(causal_conv1d_fn_xpu, causal_conv1d_update_xpu) and QSA (qsa_sparse_attention,
qsa_mqa_prefill, qsa_mqa_decode) keep their native API; with USE_DEEPKLOX they
translate the call into deepklox's API. These tests replace deepklox with a
recording fake and check that translation -- token and sequence splits, state
pool reads and writes, masks and scales -- so they need neither an XPU nor
deepklox. The results on device are in test_deepklox_gdn_numerics.py and
test_deepklox_qsa_numerics.py.
"""

import importlib
import math
import sys
import types
from types import SimpleNamespace

import pytest
import sgl_kernel.gdn_attn as gdn_mod
import sgl_kernel.mamba as mamba_mod
import sgl_kernel.qsa_mqa as qsa_mqa_mod
import torch

# The package exports a function of the same name, which shadows the module
# attribute, so `import sgl_kernel.qsa_sparse_attention as ...` would bind it.
qsa_attn_mod = importlib.import_module("sgl_kernel.qsa_sparse_attention")


def _fake_deepklox(monkeypatch, module, **ops):
    calls = {name: [] for name in ops}

    def recorder(name, op):
        def record(*args, **kwargs):
            calls[name].append((args, kwargs))
            return op(*args, **kwargs)

        return record

    fake = types.SimpleNamespace(
        **{name: recorder(name, op) for name, op in ops.items()}
    )
    monkeypatch.setattr(module, "import_deepklox", lambda: fake)
    return calls


# ---------------------------------------------------------------------------
# gated_delta_rule
# ---------------------------------------------------------------------------

H, HV, K, V = 2, 4, 32, 32


def _gdn_inputs(num_tokens):
    q = torch.randn(num_tokens, H, K)
    return dict(
        q=q,
        k=torch.randn(num_tokens, H, K),
        v=torch.randn(num_tokens, HV, V),
        b=torch.randn(num_tokens, HV),
        a=torch.randn(num_tokens, HV),
        A_log=torch.randn(HV),
        dt_bias=torch.randn(HV),
    )


def test_gated_delta_rule_splits_prefill_and_decode(monkeypatch):
    # Two prefill sequences (3 and 2 tokens), then two decode tokens.
    pool = torch.randn(6, HV, V, K)
    pool_before = pool.clone()
    cache_indices = torch.tensor([4, 1, 5, 2], dtype=torch.int32)
    has_initial_state = torch.tensor([True, False, True, True])
    query_start_loc = torch.tensor([0, 3, 5, 6, 7], dtype=torch.int32)
    inputs = _gdn_inputs(7)
    end_state = torch.full((2, HV, V, K), 7.0)

    def chunk(q, k, v, g, beta, initial_state, cu_seqlens, output, output_state, **kw):
        output.fill_(1.0)
        output_state.copy_(end_state)
        return output, output_state

    def decode(q, k, v, output, initial_state, **kw):
        # Returns its own tensor without touching `output`, as some deepklox
        # versions do; the backend must copy it into core_attn_out.
        return torch.full_like(output, 2.0), initial_state

    calls = _fake_deepklox(
        monkeypatch,
        gdn_mod,
        chunk_gated_delta_rule=chunk,
        gated_delta_rule_decode=decode,
    )
    out = torch.zeros(7, HV, V)
    gdn_mod._gated_delta_rule_deepklox(
        out,
        ssm_state=pool,
        query_start_loc=query_start_loc,
        cache_indices=cache_indices,
        num_prefills=2,
        num_decodes=2,
        has_initial_state=has_initial_state,
        **inputs,
    )

    ((_, chunk_kw),) = calls["chunk_gated_delta_rule"]
    assert chunk_kw["use_fused_gdn_gating"] and chunk_kw["use_qk_l2norm_in_kernel"]
    assert torch.equal(chunk_kw["g"], inputs["a"][:5])
    assert torch.equal(chunk_kw["beta"], inputs["b"][:5])
    assert chunk_kw["cu_seqlens"].tolist() == [0, 3, 5]
    assert chunk_kw["cu_seqlens"].dtype == torch.int64
    # Sequence 0 starts from slot 4; sequence 1 has no initial state.
    initial = chunk_kw["initial_state"]
    assert initial.dtype == torch.float32
    assert torch.equal(initial[0], pool_before[4])
    assert not initial[1].any()
    # End states land back in the sequences' slots.
    assert torch.equal(pool[4], end_state[0]) and torch.equal(pool[1], end_state[1])

    ((_, decode_kw),) = calls["gated_delta_rule_decode"]
    assert decode_kw["q"].shape == (2, 1, H, K)
    assert torch.equal(decode_kw["q"][:, 0], inputs["q"][5:])
    assert decode_kw["initial_state"] is pool
    assert decode_kw["initial_state_indices"].tolist() == [5, 2]
    assert decode_kw["output_state_indices"].tolist() == [5, 2]
    assert decode_kw["use_qk_l2norm"]

    assert torch.all(out[:5] == 1.0) and torch.all(out[5:] == 2.0)


def test_gated_delta_rule_decode_without_history_zeroes_slot(monkeypatch):
    # deepklox's decode reads a negative slot as padding, so a decode sequence
    # without history must read its own slot, zeroed first.
    pool = torch.ones(4, HV, V, K)
    seen = {}

    def decode(q, k, v, output, initial_state, initial_state_indices, **kw):
        seen["indices"] = initial_state_indices.tolist()
        seen["out_indices"] = kw["output_state_indices"].tolist()
        seen["slots"] = initial_state[[3, 1]].clone()
        return output, initial_state

    _fake_deepklox(monkeypatch, gdn_mod, gated_delta_rule_decode=decode)
    gdn_mod._gated_delta_rule_deepklox(
        torch.zeros(2, HV, V),
        ssm_state=pool,
        query_start_loc=torch.tensor([0, 1, 2], dtype=torch.int32),
        cache_indices=torch.tensor([3, 1], dtype=torch.int32),
        num_prefills=0,
        num_decodes=2,
        has_initial_state=torch.tensor([True, False]),
        **_gdn_inputs(2),
    )

    assert seen["indices"] == [3, 1] and seen["out_indices"] == [3, 1]
    assert torch.all(seen["slots"][0] == 1.0)  # slot 3 keeps its history
    assert not seen["slots"][1].any()  # slot 1 starts from zero
    assert torch.all(pool[[0, 2]] == 1.0)  # other slots untouched


def test_gated_delta_rule_token_indx_remaps_output(monkeypatch):
    def decode(q, k, v, output, initial_state, **kw):
        output.copy_(torch.arange(2.0).view(2, 1, 1, 1).expand_as(output))
        return output, initial_state

    _fake_deepklox(monkeypatch, gdn_mod, gated_delta_rule_decode=decode)
    out = torch.full((2, HV, V), -1.0)
    gdn_mod._gated_delta_rule_deepklox(
        out,
        ssm_state=torch.zeros(2, HV, V, K),
        query_start_loc=torch.tensor([0, 1, 2], dtype=torch.int32),
        cache_indices=torch.tensor([0, 1], dtype=torch.int32),
        num_prefills=0,
        num_decodes=2,
        token_indx=torch.tensor([1, 0], dtype=torch.int32),
        **_gdn_inputs(2),
    )
    # Local token i goes to row token_indx[i].
    assert torch.all(out[1] == 0.0) and torch.all(out[0] == 1.0)


def test_gated_delta_rule_verify_copies_steps(monkeypatch):
    num_seqs, num_steps = 2, 3

    def mtp(intermediate_states_buffer, output, **kw):
        assert kw["disable_state_update"] and kw["use_qk_l2norm"]
        for seq in range(num_seqs):
            intermediate_states_buffer[seq].fill_(seq + 1.0)
        output.fill_(3.0)
        return output, kw["initial_state"]

    calls = _fake_deepklox(monkeypatch, gdn_mod, gated_delta_rule_mtp=mtp)
    pool = torch.zeros(4, HV, V, K)
    scratch = torch.zeros(5, 4, HV, V, K)
    out = torch.zeros(num_seqs * num_steps, HV, V)
    gdn_mod._gated_delta_rule_verify_deepklox(
        out,
        ssm_state=pool,
        cache_indices=torch.tensor([3, 0], dtype=torch.int32),
        intermediate_states_buffer=scratch,
        intermediate_state_indices=torch.tensor([4, 1], dtype=torch.int32),
        cache_steps=4,
        **_gdn_inputs(num_seqs * num_steps),
    )

    ((_, mtp_kw),) = calls["gated_delta_rule_mtp"]
    assert mtp_kw["q"].shape == (num_seqs, num_steps, H, K)
    assert mtp_kw["initial_state_indices"].tolist() == [3, 0]
    # Sequence s's steps go to scratch row intermediate_state_indices[s].
    assert torch.all(scratch[4, :num_steps] == 1.0)
    assert torch.all(scratch[1, :num_steps] == 2.0)
    assert not scratch[4, num_steps:].any() and not scratch[0].any()
    assert torch.all(out == 3.0)


def test_gated_delta_rule_verify_rejects_tree():
    with pytest.raises(NotImplementedError, match="tree verify"):
        gdn_mod._gated_delta_rule_verify_deepklox(
            None,
            ssm_state=None,
            cache_indices=None,
            intermediate_states_buffer=None,
            intermediate_state_indices=None,
            cache_steps=1,
            retrieve_parent_token=torch.zeros(1, 1, dtype=torch.int32),
            **_gdn_inputs(1),
        )


# ---------------------------------------------------------------------------
# causal conv1d
# ---------------------------------------------------------------------------

DIM = 160  # q, k: 32 channels each; v: 96


def _split_identity(x, *args, num_q_heads, head_q_dim, head_k_dim, head_v_dim, **kw):
    """A conv that returns its input, split per head as deepklox does."""
    tokens = x.t()
    q = tokens[:, :head_q_dim].reshape(-1, num_q_heads, head_q_dim)
    k = tokens[:, head_q_dim : head_q_dim + head_k_dim].reshape(-1, 1, head_k_dim)
    v = tokens[:, head_q_dim + head_k_dim :].reshape(-1, 1, head_v_dim)
    return q + 1, k + 1, v + 1


def test_prepack_causal_conv1d_weight_is_deepklox(monkeypatch):
    calls = _fake_deepklox(
        monkeypatch,
        mamba_mod,
        prepack_causal_conv1d_weight=lambda w: w.t().contiguous(),
    )
    weight = torch.randn(DIM, 4)
    assert torch.equal(mamba_mod.prepack_causal_conv1d_weight(weight), weight.t())
    assert len(calls["prepack_causal_conv1d_weight"]) == 1


@pytest.mark.parametrize(
    ("architecture", "enabled", "prepack", "layout"),
    [
        (20 << 30, True, False, mamba_mod.ConvStateLayout.STANDARD),
        (30 << 30, False, False, mamba_mod.ConvStateLayout.STANDARD),
        (30 << 30, True, True, mamba_mod.ConvStateLayout.CHANNEL_CONTIGUOUS),
    ],
)
def test_causal_conv1d_kernel_plan(monkeypatch, architecture, enabled, prepack, layout):
    monkeypatch.setattr(mamba_mod, "use_deepklox_api", lambda: enabled)
    monkeypatch.setattr(torch.xpu, "is_available", lambda: True)
    monkeypatch.setattr(
        torch.xpu,
        "get_device_properties",
        lambda device: SimpleNamespace(architecture=architecture),
    )

    plan = mamba_mod.get_causal_conv1d_kernel_plan(torch.device("xpu:0"))

    assert plan.prepack_weights is prepack
    assert plan.state_layout is layout


def test_maybe_prepack_causal_conv1d_weight_is_noop_without_plan(monkeypatch):
    weight = torch.randn(4, 3)

    def prepack(_):
        pytest.fail("disabled plan must not prepack")

    monkeypatch.setattr(mamba_mod, "prepack_causal_conv1d_weight", prepack)
    plan = mamba_mod.CausalConv1dKernelPlan(
        prepack_weights=False,
        state_layout=mamba_mod.ConvStateLayout.STANDARD,
    )

    assert mamba_mod.maybe_prepack_causal_conv1d_weight(weight, plan=plan) is None


def test_maybe_prepack_causal_conv1d_weight_uses_plan(monkeypatch):
    weight = torch.randn(4, 3)
    packed = torch.randn(3, 4)

    def prepack(actual):
        return packed if actual is weight else None

    monkeypatch.setattr(mamba_mod, "prepack_causal_conv1d_weight", prepack)
    plan = mamba_mod.CausalConv1dKernelPlan(
        prepack_weights=True,
        state_layout=mamba_mod.ConvStateLayout.CHANNEL_CONTIGUOUS,
    )

    assert mamba_mod.maybe_prepack_causal_conv1d_weight(weight, plan=plan) is packed


@pytest.mark.parametrize("weight_tap_major", [None, torch.randn(4, DIM)])
def test_causal_conv1d_passes_weight_tap_major(monkeypatch, weight_tap_major):
    # The conv ops never pack the weight; they forward what the caller packed.
    calls = _fake_deepklox(
        monkeypatch,
        mamba_mod,
        causal_conv1d_fn=_split_identity,
        causal_conv1d_update=lambda x, *a, **kw: x,
    )
    mamba_mod._causal_conv1d_fn_xpu_deepklox(
        torch.randn(DIM, 3),
        torch.randn(DIM, 4),
        query_start_loc=torch.tensor([0, 3], dtype=torch.int32),
        weight_tap_major=weight_tap_major,
    )
    mamba_mod._causal_conv1d_update_xpu_deepklox(
        torch.zeros(1, DIM),
        torch.zeros(1, DIM, 3),
        torch.randn(DIM, 4),
        weight_tap_major=weight_tap_major,
    )
    for op in ("causal_conv1d_fn", "causal_conv1d_update"):
        ((_, kw),) = calls[op]
        assert kw["weight_tap_major"] is weight_tap_major


def test_causal_conv1d_fn_writes_result_into_x(monkeypatch):
    calls = _fake_deepklox(monkeypatch, mamba_mod, causal_conv1d_fn=_split_identity)
    x = torch.randn(DIM, 5)  # channel-major: the backend makes a token-major copy
    expected = x + 1
    query_start_loc = torch.tensor([0, 2, 5], dtype=torch.int32)

    result = mamba_mod._causal_conv1d_fn_xpu_deepklox(
        x, torch.randn(DIM, 4), query_start_loc=query_start_loc
    )

    assert result is x and torch.equal(x, expected)
    ((args, kw),) = calls["causal_conv1d_fn"]
    assert args[0].stride(0) == 1  # token-major input
    assert kw["apply_qkv_split"]
    assert (kw["head_q_dim"], kw["head_k_dim"], kw["head_v_dim"]) == (32, 32, 96)


@pytest.mark.parametrize(
    "kwargs, message",
    [
        (dict(), "query_start_loc"),
        (dict(query_start_loc=torch.tensor([0, 1]), pad_slot_id=7), "pad_slot_id"),
    ],
)
def test_causal_conv1d_fn_rejects(kwargs, message):
    with pytest.raises(NotImplementedError, match=message):
        mamba_mod._causal_conv1d_fn_xpu_deepklox(
            torch.zeros(DIM, 1), torch.zeros(DIM, 4), **kwargs
        )


def test_causal_conv1d_rejects_dim():
    with pytest.raises(NotImplementedError, match="multiple of 32"):
        mamba_mod._deepklox_conv_heads(100)


@pytest.mark.parametrize("shape", [(3, DIM), (3, DIM, 2)])
def test_causal_conv1d_update_writes_result_into_x(monkeypatch, shape):
    calls = _fake_deepklox(
        monkeypatch, mamba_mod, causal_conv1d_update=lambda x, *a, **kw: x * 2
    )
    x = torch.randn(shape)
    expected = x * 2

    result = mamba_mod._causal_conv1d_update_xpu_deepklox(
        x, torch.zeros(3, DIM, 3), torch.zeros(DIM, 4)
    )

    assert result is x and torch.equal(x, expected)
    ((args, _),) = calls["causal_conv1d_update"]
    # [batch, dim, seqlen] goes to deepklox token-major.
    assert args[0].shape == (shape if len(shape) == 2 else (3, 2, DIM))


def test_causal_conv1d_update_rejects_cache_seqlens():
    with pytest.raises(NotImplementedError, match="cache_seqlens"):
        mamba_mod._causal_conv1d_update_xpu_deepklox(
            torch.zeros(1, DIM),
            torch.zeros(1, DIM, 3),
            torch.zeros(DIM, 4),
            cache_seqlens=torch.zeros(1, dtype=torch.int32),
        )


# ---------------------------------------------------------------------------
# QSA
# ---------------------------------------------------------------------------


def test_qsa_sparse_attention_addresses_slots_directly(monkeypatch):
    calls = _fake_deepklox(
        monkeypatch, qsa_attn_mod, qsa_sparse_paged_attention=lambda q, *a, **kw: q
    )
    q = torch.randn(3, 4, 256)
    k_cache = torch.randn(10, 2, 256)
    slots = torch.tensor([[1, 9, -1]] * 3, dtype=torch.int32)

    qsa_attn_mod._qsa_sparse_attention_deepklox(q, k_cache, k_cache, slots, 0.0)

    ((args, kw),) = calls["qsa_sparse_paged_attention"]
    assert args[1].shape == (1, 10, 2, 256)  # the whole cache as one page
    assert args[3] is slots
    assert args[4].tolist() == [[0]]
    assert args[5].tolist() == [0, 0, 0]
    assert kw["sm_scale"] is None  # 0.0 selects the default, as natively


def test_qsa_sparse_attention_without_selected_tokens():
    q = torch.randn(2, 4, 256)
    out = qsa_attn_mod._qsa_sparse_attention_deepklox(
        q, None, None, torch.zeros(2, 0, dtype=torch.int32)
    )
    assert torch.equal(out, torch.zeros_like(q))


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float8_e4m3fn])
def test_qsa_mqa_decode_masks_and_scale(monkeypatch, dtype):
    calls = _fake_deepklox(
        monkeypatch,
        qsa_mqa_mod,
        qsa_mqa_paged=lambda q, k, pt, req, vis, cols, scale: torch.ones(
            q.shape[0], cols
        ),
        qsa_mqa_paged_fp8=lambda q, k, pt, qsl, vis, mql, cols, scale: torch.ones(
            q.shape[0], cols
        ),
    )
    q = torch.zeros(3, 4, 128).to(dtype)
    context_lens = torch.tensor([0, 2, 5], dtype=torch.int32)

    logits = qsa_mqa_mod._qsa_mqa_decode_deepklox(
        q,
        torch.zeros(2, 4, 1, 128),
        torch.zeros(3, 2, dtype=torch.int32),
        context_lens,
        5,
    )

    assert logits.shape == (3, 5)
    assert torch.isinf(logits[0]).all()
    assert torch.equal(torch.isfinite(logits[1]), torch.tensor([1, 1, 0, 0, 0]).bool())
    assert torch.isfinite(logits[2]).all()
    if dtype == torch.float8_e4m3fn:
        ((args, _),) = calls["qsa_mqa_paged_fp8"]
        assert args[3].tolist() == [0, 1, 2, 3]  # one row per request
    else:
        ((args, _),) = calls["qsa_mqa_paged"]
        assert args[3].tolist() == [0, 1, 2]
    assert args[-1] == pytest.approx(math.sqrt(128))  # the native default divisor


def test_qsa_mqa_prefill_masks_row_window(monkeypatch):
    calls = _fake_deepklox(
        monkeypatch,
        qsa_mqa_mod,
        qsa_mqa_paged=lambda q, k, pt, req, vis, cols, scale: torch.ones(
            q.shape[0], cols
        ),
    )
    q = torch.zeros(2, 4, 128, dtype=torch.bfloat16)
    k = torch.zeros(6, 1, 128, dtype=torch.bfloat16)
    starts = torch.tensor([0, 2], dtype=torch.int32)
    ends = torch.tensor([3, 5], dtype=torch.int32)

    logits = qsa_mqa_mod._qsa_mqa_prefill_deepklox(q, k, starts, ends, 2.0)

    finite = torch.isfinite(logits)
    assert finite[0].tolist() == [True, True, True, False, False, False]
    assert finite[1].tolist() == [False, False, True, True, True, False]
    ((args, _),) = calls["qsa_mqa_paged"]
    assert args[1].shape == (1, 6, 1, 128)  # the keys as one page
    assert args[-1] == 2.0


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
