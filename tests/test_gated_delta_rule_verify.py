"""Tests for ``torch.ops.sgl_kernel.gated_delta_rule_verify``: the standalone
GDN recurrent ``target_verify`` (speculative-decode) op that uses SGLang's
native verify convention (matches the Triton/KDA recurrent verify kernels in
``fused_sigmoid_gating_delta_rule_update``), as opposed to the
vLLM-style 2D ``spec_state_indices_tensor`` + ``num_accepted_tokens``
convention still used internally by the fused ``gdn_attention`` op's own
(unused/untested) spec branch.

Contract under test:
  - ``cache_indices`` (1D) seeds this round's initial state from the
    COMMITTED ``ssm_state`` pool; that pool must be left byte-identical
    afterwards (the op never writes back to it).
  - Every draft position's post-update state is snapshotted into
    ``intermediate_states_buffer`` at row ``intermediate_state_indices``,
    step ``t_local``.
  - ``retrieve_parent_token`` (optional) makes each step re-seed from its
    parent's own snapshot (EAGLE tree) instead of the previous step
    (linear chain).

The reference implementation below is a direct transcription of the
sequential gated delta-rule recurrence (independently re-derived, matching
``gdn_reference.py``'s decode-path reference and cross-checked against the
kernel's algebraic form: the kernel decays state before the readout/output
matmuls, which is equivalent to decaying the readout itself, as used here).
"""

import pytest
import sgl_kernel  # noqa: F401  registers torch.ops.sgl_kernel.gated_delta_rule_verify
import torch
import torch.nn.functional as F
from sgl_kernel import causal_conv1d_update_verify_xpu

pytestmark = pytest.mark.skipif(
    not torch.xpu.is_available()
    or not hasattr(torch.ops.sgl_kernel, "gated_delta_rule_verify"),
    reason="Requires Intel XPU build with gated_delta_rule_verify op",
)

NUM_K_HEADS = 16
NUM_V_HEADS = 32
HEAD_K_DIM = 128
HEAD_V_DIM = 128
L2NORM_EPS = 1e-6


def _reference_verify(
    q,
    k,
    v,
    b,
    a,
    A_log,
    dt_bias,
    ssm_state,
    cache_indices,
    num_spec_tokens,
    retrieve_parent_token=None,
):
    """Sequential reference matching the kernel's per-step recurrence.

    Returns ``(core_attn_out, snapshots)`` where ``snapshots`` has shape
    ``[num_spec_decodes, num_spec_tokens, num_v_heads, head_v_dim, head_k_dim]``
    -- one entry per draft position, indexed by (request, local step).
    """
    device = q.device
    dtype = torch.float32
    num_spec_decodes = cache_indices.numel()
    total, nk, hk = q.shape
    nv, hv = v.shape[1], v.shape[2]
    kv_ratio = nv // nk

    q32, k32, v32 = q.to(dtype), k.to(dtype), v.to(dtype)
    b32, a32 = b.to(dtype), a.to(dtype)

    q_norm = (
        q32 * torch.rsqrt(q32.pow(2).sum(-1, keepdim=True) + L2NORM_EPS) * (hk**-0.5)
    )
    k_norm = k32 * torch.rsqrt(k32.pow(2).sum(-1, keepdim=True) + L2NORM_EPS)
    q_exp = q_norm.repeat_interleave(kv_ratio, dim=1)  # [total, nv, hk]
    k_exp = k_norm.repeat_interleave(kv_ratio, dim=1)  # [total, nv, hk]

    beta = torch.sigmoid(b32)  # [total, nv]
    decay = torch.exp(
        -torch.exp(A_log.to(dtype)) * F.softplus(a32 + dt_bias.to(dtype))
    )  # [total, nv]

    core_attn_out = torch.zeros(total, nv, hv, dtype=dtype, device=device)
    snapshots = torch.zeros(
        num_spec_decodes, num_spec_tokens, nv, hv, hk, dtype=dtype, device=device
    )

    for n in range(num_spec_decodes):
        seed_idx = int(cache_indices[n])
        S = ssm_state[seed_idx].to(dtype).clone()  # [nv, hv, hk]
        for t_local in range(num_spec_tokens):
            if retrieve_parent_token is not None and t_local != 0:
                parent = int(retrieve_parent_token[n, t_local])
                if parent >= 0:
                    S = snapshots[n, parent].clone()
            t = n * num_spec_tokens + t_local
            k_t, q_t, v_t = k_exp[t], q_exp[t], v32[t]
            beta_t, decay_t = beta[t], decay[t]

            readout = torch.matmul(S, k_t.unsqueeze(-1)).squeeze(-1)  # [nv, hv]
            delta = beta_t.unsqueeze(-1) * (v_t - decay_t.unsqueeze(-1) * readout)
            S = decay_t.unsqueeze(-1).unsqueeze(-1) * S + delta.unsqueeze(
                -1
            ) * k_t.unsqueeze(-2)
            core_attn_out[t] = torch.matmul(S, q_t.unsqueeze(-1)).squeeze(-1)
            snapshots[n, t_local] = S

    return core_attn_out, snapshots


def _make_inputs(
    num_spec_decodes, num_spec_tokens, dtype, device, nk=NUM_K_HEADS, nv=NUM_V_HEADS
):
    hk, hv = HEAD_K_DIM, HEAD_V_DIM
    total = num_spec_decodes * num_spec_tokens
    cache_bs = max(64, num_spec_decodes * 2)
    scratch_rows = max(64, num_spec_decodes * 2)

    g = torch.Generator(device=device).manual_seed(0)
    rnd = lambda *s: torch.randn(*s, dtype=dtype, device=device, generator=g)

    q = rnd(total, nk, hk)
    k = rnd(total, nk, hk)
    v = rnd(total, nv, hv)
    b = rnd(total, nv)
    a = rnd(total, nv)
    A_log = torch.randn(nv, dtype=torch.float32, device=device, generator=g)
    dt_bias = rnd(nv)
    ssm_state = rnd(cache_bs, nv, hv, hk)

    # Distinct rows so committed-pool/scratch aliasing bugs surface as
    # mismatches rather than silently canceling out. randperm requires a CPU
    # generator; move the result to `device` afterwards.
    cpu_g = torch.Generator(device="cpu").manual_seed(0)
    cache_indices = (
        torch.randperm(cache_bs, generator=cpu_g)[:num_spec_decodes]
        .to(torch.int32)
        .to(device)
    )
    intermediate_state_indices = (
        torch.randperm(scratch_rows, generator=cpu_g)[:num_spec_decodes]
        .to(torch.int32)
        .to(device)
    )

    core_attn_out = torch.zeros(total, nv, hv, dtype=dtype, device=device)
    intermediate_states_buffer = torch.zeros(
        scratch_rows, num_spec_tokens, nv, hv, hk, dtype=dtype, device=device
    )

    return dict(
        q=q,
        k=k,
        v=v,
        b=b,
        a=a,
        A_log=A_log,
        dt_bias=dt_bias,
        ssm_state=ssm_state,
        cache_indices=cache_indices,
        intermediate_states_buffer=intermediate_states_buffer,
        intermediate_state_indices=intermediate_state_indices,
        core_attn_out=core_attn_out,
    )


@pytest.mark.parametrize(
    "num_spec_decodes,num_spec_tokens", [(1, 1), (1, 4), (4, 3), (8, 5)]
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_gated_delta_rule_verify_chain(num_spec_decodes, num_spec_tokens, dtype):
    device = torch.device("xpu")
    i = _make_inputs(num_spec_decodes, num_spec_tokens, dtype, device)
    ssm_state_before = i["ssm_state"].clone()

    torch.ops.sgl_kernel.gated_delta_rule_verify(
        i["core_attn_out"],
        i["q"],
        i["k"],
        i["v"],
        i["b"],
        i["a"],
        i["A_log"],
        i["dt_bias"],
        i["ssm_state"],
        i["cache_indices"],
        i["intermediate_states_buffer"],
        i["intermediate_state_indices"],
        num_spec_tokens,
        None,
        None,
    )
    torch.xpu.synchronize()

    # The committed pool must be untouched: acceptance isn't known yet.
    torch.testing.assert_close(i["ssm_state"], ssm_state_before, rtol=0, atol=0)

    ref_out, ref_snapshots = _reference_verify(
        i["q"],
        i["k"],
        i["v"],
        i["b"],
        i["a"],
        i["A_log"],
        i["dt_bias"],
        ssm_state_before,
        i["cache_indices"],
        num_spec_tokens,
    )

    rtol, atol = (3e-2, 5e-2) if dtype == torch.bfloat16 else (1e-2, 1e-2)
    torch.testing.assert_close(
        i["core_attn_out"].float(), ref_out, rtol=rtol, atol=atol
    )

    got_snapshots = torch.stack(
        [
            i["intermediate_states_buffer"][int(row)]
            for row in i["intermediate_state_indices"]
        ]
    )
    torch.testing.assert_close(
        got_snapshots.float(), ref_snapshots, rtol=rtol, atol=atol
    )


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_gated_delta_rule_verify_strided_inputs(dtype):
    assert sgl_kernel.GDN_VERIFY_STRIDED_QKV_BA_SUPPORTED
    device = torch.device("xpu")
    num_spec_decodes, num_spec_tokens = 3, 4
    inputs = _make_inputs(num_spec_decodes, num_spec_tokens, dtype, device)

    q_dim = NUM_K_HEADS * HEAD_K_DIM
    v_dim = NUM_V_HEADS * HEAD_V_DIM
    packed_qkv = torch.empty(
        num_spec_decodes * num_spec_tokens,
        2 * q_dim + v_dim,
        dtype=dtype,
        device=device,
    )
    packed_qkv[:, :q_dim].copy_(inputs["q"].reshape(-1, q_dim))
    packed_qkv[:, q_dim : 2 * q_dim].copy_(inputs["k"].reshape(-1, q_dim))
    packed_qkv[:, 2 * q_dim :].copy_(inputs["v"].reshape(-1, v_dim))
    inputs["q"] = packed_qkv[:, :q_dim].view(-1, NUM_K_HEADS, HEAD_K_DIM)
    inputs["k"] = packed_qkv[:, q_dim : 2 * q_dim].view(-1, NUM_K_HEADS, HEAD_K_DIM)
    inputs["v"] = packed_qkv[:, 2 * q_dim :].view(-1, NUM_V_HEADS, HEAD_V_DIM)

    packed_ba = torch.empty(
        num_spec_decodes * num_spec_tokens,
        2 * NUM_V_HEADS,
        dtype=dtype,
        device=device,
    )
    packed_ba[:, :NUM_V_HEADS].copy_(inputs["b"])
    packed_ba[:, NUM_V_HEADS:].copy_(inputs["a"])
    inputs["b"] = packed_ba[:, :NUM_V_HEADS]
    inputs["a"] = packed_ba[:, NUM_V_HEADS:]

    assert not inputs["q"].is_contiguous()
    assert inputs["q"].stride(0) == 2 * q_dim + v_dim
    assert inputs["b"].stride(0) == 2 * NUM_V_HEADS

    ssm_state_before = inputs["ssm_state"].clone()
    torch.ops.sgl_kernel.gated_delta_rule_verify(
        inputs["core_attn_out"],
        inputs["q"],
        inputs["k"],
        inputs["v"],
        inputs["b"],
        inputs["a"],
        inputs["A_log"],
        inputs["dt_bias"],
        inputs["ssm_state"],
        inputs["cache_indices"],
        inputs["intermediate_states_buffer"],
        inputs["intermediate_state_indices"],
        num_spec_tokens,
        None,
        None,
    )
    torch.xpu.synchronize()

    reference, reference_snapshots = _reference_verify(
        inputs["q"],
        inputs["k"],
        inputs["v"],
        inputs["b"],
        inputs["a"],
        inputs["A_log"],
        inputs["dt_bias"],
        ssm_state_before,
        inputs["cache_indices"],
        num_spec_tokens,
    )
    rtol, atol = (3e-2, 5e-2) if dtype == torch.bfloat16 else (1e-2, 1e-2)
    torch.testing.assert_close(
        inputs["core_attn_out"].float(), reference, rtol=rtol, atol=atol
    )
    snapshots = torch.stack(
        [
            inputs["intermediate_states_buffer"][int(row)]
            for row in inputs["intermediate_state_indices"]
        ]
    )
    torch.testing.assert_close(
        snapshots.float(), reference_snapshots, rtol=rtol, atol=atol
    )
    torch.testing.assert_close(inputs["ssm_state"], ssm_state_before, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64])
def test_gated_delta_rule_verify_tree(dtype, index_dtype):
    """EAGLE-style tree draft: request 0 is a depth-3 binary tree (7 nodes),
    request 1 is a plain linear chain (parent == t_local - 1), exercised
    together to make sure per-request ``retrieve_parent_token`` rows don't
    interfere with each other. Pass the parent output of the conv verify op
    directly to the recurrent verify op."""
    device = torch.device("xpu")
    num_spec_decodes, num_spec_tokens = 2, 7
    i = _make_inputs(num_spec_decodes, num_spec_tokens, dtype, device)
    ssm_state_before = i["ssm_state"].clone()

    tree_parents = [0, 0, 0, 1, 1, 2, 2]
    chain_parents = [0] + list(range(num_spec_tokens - 1))
    next_token = torch.tensor(
        [[1, 3, 5, -1, -1, -1, -1], list(range(1, num_spec_tokens)) + [-1]],
        dtype=index_dtype,
        device=device,
    )
    next_sibling = torch.full_like(next_token, -1)
    next_sibling[0, 1] = 2
    next_sibling[0, 3] = 4
    next_sibling[0, 5] = 6
    retrieve_parent_token = torch.empty_like(next_token)
    conv_dim, conv_width = 32, 3
    causal_conv1d_update_verify_xpu(
        torch.zeros(
            num_spec_decodes, conv_dim, num_spec_tokens, dtype=dtype, device=device
        ),
        torch.zeros(
            num_spec_decodes, conv_dim, conv_width - 1, dtype=dtype, device=device
        ),
        torch.zeros(conv_dim, conv_width, dtype=dtype, device=device),
        torch.empty(
            num_spec_decodes,
            num_spec_tokens,
            conv_dim,
            conv_width - 1,
            dtype=dtype,
            device=device,
        ),
        torch.arange(num_spec_decodes, dtype=torch.int32, device=device),
        next_token,
        next_sibling,
        retrieve_parent_token,
    )
    torch.testing.assert_close(
        retrieve_parent_token,
        torch.tensor([tree_parents, chain_parents], dtype=index_dtype, device=device),
    )

    torch.ops.sgl_kernel.gated_delta_rule_verify(
        i["core_attn_out"],
        i["q"],
        i["k"],
        i["v"],
        i["b"],
        i["a"],
        i["A_log"],
        i["dt_bias"],
        i["ssm_state"],
        i["cache_indices"],
        i["intermediate_states_buffer"],
        i["intermediate_state_indices"],
        num_spec_tokens,
        None,
        retrieve_parent_token,
    )
    torch.xpu.synchronize()

    torch.testing.assert_close(i["ssm_state"], ssm_state_before, rtol=0, atol=0)

    ref_out, ref_snapshots = _reference_verify(
        i["q"],
        i["k"],
        i["v"],
        i["b"],
        i["a"],
        i["A_log"],
        i["dt_bias"],
        ssm_state_before,
        i["cache_indices"],
        num_spec_tokens,
        retrieve_parent_token=retrieve_parent_token,
    )

    rtol, atol = (3e-2, 5e-2) if dtype == torch.bfloat16 else (1e-2, 1e-2)
    torch.testing.assert_close(
        i["core_attn_out"].float(), ref_out, rtol=rtol, atol=atol
    )

    got_snapshots = torch.stack(
        [
            i["intermediate_states_buffer"][int(row)]
            for row in i["intermediate_state_indices"]
        ]
    )
    torch.testing.assert_close(
        got_snapshots.float(), ref_snapshots, rtol=rtol, atol=atol
    )


@pytest.mark.parametrize("dtype", [torch.bfloat16])
def test_gated_delta_rule_verify_token_indx_remap(dtype):
    """``core_attn_out`` may be laid out by a global token order different
    from the local (request, step) order; ``token_indx`` remaps writes."""
    device = torch.device("xpu")
    num_spec_decodes, num_spec_tokens = 3, 2
    i = _make_inputs(num_spec_decodes, num_spec_tokens, dtype, device)
    total = num_spec_decodes * num_spec_tokens

    # Reverse global order: local token t writes to global position
    # (total - 1 - t).
    token_indx = torch.arange(total - 1, -1, -1, dtype=torch.int32, device=device)
    core_attn_out = torch.zeros_like(i["core_attn_out"])

    torch.ops.sgl_kernel.gated_delta_rule_verify(
        core_attn_out,
        i["q"],
        i["k"],
        i["v"],
        i["b"],
        i["a"],
        i["A_log"],
        i["dt_bias"],
        i["ssm_state"],
        i["cache_indices"],
        i["intermediate_states_buffer"],
        i["intermediate_state_indices"],
        num_spec_tokens,
        token_indx,
        None,
    )
    torch.xpu.synchronize()

    ref_out, _ = _reference_verify(
        i["q"],
        i["k"],
        i["v"],
        i["b"],
        i["a"],
        i["A_log"],
        i["dt_bias"],
        i["ssm_state"],
        i["cache_indices"],
        num_spec_tokens,
    )
    rtol, atol = 3e-2, 5e-2
    torch.testing.assert_close(
        core_attn_out.float(), ref_out.flip(0), rtol=rtol, atol=atol
    )


@pytest.mark.parametrize("accepted_len", [1, 2, 4])
@pytest.mark.parametrize("dtype", [torch.bfloat16])
def test_gated_delta_rule_verify_commit_matches_decode(accepted_len, dtype):
    """The snapshot at step ``accepted_len - 1`` (what a caller would commit
    into the committed pool after sampling decides ``accepted_len`` tokens
    were accepted) must equal the state produced by running the plain
    (non-verify) recurrence for exactly ``accepted_len`` tokens from the same
    seed -- i.e. the snapshot IS the correct post-accept committed state,
    with no additional bookkeeping required."""
    device = torch.device("xpu")
    num_spec_decodes, num_spec_tokens = 2, 4
    i = _make_inputs(num_spec_decodes, num_spec_tokens, dtype, device)
    ssm_state_before = i["ssm_state"].clone()

    torch.ops.sgl_kernel.gated_delta_rule_verify(
        i["core_attn_out"],
        i["q"],
        i["k"],
        i["v"],
        i["b"],
        i["a"],
        i["A_log"],
        i["dt_bias"],
        i["ssm_state"],
        i["cache_indices"],
        i["intermediate_states_buffer"],
        i["intermediate_state_indices"],
        num_spec_tokens,
        None,
        None,
    )
    torch.xpu.synchronize()

    _, ref_snapshots = _reference_verify(
        i["q"],
        i["k"],
        i["v"],
        i["b"],
        i["a"],
        i["A_log"],
        i["dt_bias"],
        ssm_state_before,
        i["cache_indices"],
        num_spec_tokens,
    )

    for n in range(num_spec_decodes):
        row = int(i["intermediate_state_indices"][n])
        got = i["intermediate_states_buffer"][row, accepted_len - 1].float()
        expected = ref_snapshots[n, accepted_len - 1]
        torch.testing.assert_close(got, expected, rtol=3e-2, atol=5e-2)


def _run_verify(i, num_spec_tokens, token_indx=None):
    torch.ops.sgl_kernel.gated_delta_rule_verify(
        i["core_attn_out"],
        i["q"],
        i["k"],
        i["v"],
        i["b"],
        i["a"],
        i["A_log"],
        i["dt_bias"],
        i["ssm_state"],
        i["cache_indices"],
        i["intermediate_states_buffer"],
        i["intermediate_state_indices"],
        num_spec_tokens,
        token_indx,
        None,
    )
    torch.xpu.synchronize()


def test_gated_delta_rule_verify_strided_inputs_match_contiguous():
    """Non-contiguous q/b/a views must give bit-identical results."""
    num_spec_decodes, num_spec_tokens = 4, 3
    i = _make_inputs(
        num_spec_decodes, num_spec_tokens, torch.bfloat16, torch.device("xpu")
    )
    expected = {key: value.clone() for key, value in i.items()}
    i["b"], i["a"] = torch.cat((i["b"], i["a"]), dim=1).chunk(2, dim=1)
    packed_q = torch.cat((i["q"], i["k"]), dim=1)
    i["q"] = packed_q[:, : i["k"].size(1)]
    assert not (
        i["b"].is_contiguous() or i["a"].is_contiguous() or i["q"].is_contiguous()
    )
    _run_verify(expected, num_spec_tokens)
    _run_verify(i, num_spec_tokens)
    torch.testing.assert_close(
        i["core_attn_out"], expected["core_attn_out"], rtol=0, atol=0
    )
    torch.testing.assert_close(
        i["intermediate_states_buffer"],
        expected["intermediate_states_buffer"],
        rtol=0,
        atol=0,
    )


@pytest.mark.parametrize("head_v_dim", [0, 6])
def test_gated_delta_rule_verify_invalid_head_v_dim_rejected(head_v_dim):
    i = _make_inputs(2, 2, torch.bfloat16, torch.device("xpu"))
    for key in ("v", "core_attn_out", "ssm_state"):
        i[key] = i[key][:, :, :head_v_dim].contiguous()
    i["intermediate_states_buffer"] = i["intermediate_states_buffer"][
        :, :, :, :head_v_dim
    ].contiguous()
    with pytest.raises(RuntimeError, match="head_v_dim"):
        _run_verify(i, 2)


@pytest.mark.parametrize("field", ["q", "b"])
def test_gated_delta_rule_verify_mismatched_dtype_rejected(field):
    i = _make_inputs(2, 2, torch.bfloat16, torch.device("xpu"))
    i[field] = i[field].float()
    with pytest.raises(RuntimeError, match="must match core_attn_out dtype"):
        _run_verify(i, 2)


def test_gated_delta_rule_verify_bad_token_indx_and_output_rejected():
    i = _make_inputs(2, 2, torch.bfloat16, torch.device("xpu"))
    short_indx = torch.arange(3, dtype=torch.int32, device="xpu")
    with pytest.raises(RuntimeError, match="token_indx"):
        _run_verify(i, 2, token_indx=short_indx)
    i["core_attn_out"] = i["core_attn_out"][:3].contiguous()
    with pytest.raises(RuntimeError, match="core_attn_out must hold every token"):
        _run_verify(i, 2)
