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

import os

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

    _assert_close(i["core_attn_out"], ref_out, dtype, "out", "chain")

    got_snapshots = torch.stack(
        [
            i["intermediate_states_buffer"][int(row)]
            for row in i["intermediate_state_indices"]
        ]
    )
    _assert_close(got_snapshots, ref_snapshots, dtype, "snap", "chain")


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_gated_delta_rule_verify_strided_inputs(dtype):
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
    _assert_close(inputs["core_attn_out"], reference, dtype, "out", "strided")
    snapshots = torch.stack(
        [
            inputs["intermediate_states_buffer"][int(row)]
            for row in inputs["intermediate_state_indices"]
        ]
    )
    _assert_close(snapshots, reference_snapshots, dtype, "snap", "strided")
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

    _assert_close(i["core_attn_out"], ref_out, dtype, "out", "tree")

    got_snapshots = torch.stack(
        [
            i["intermediate_states_buffer"][int(row)]
            for row in i["intermediate_state_indices"]
        ]
    )
    _assert_close(got_snapshots, ref_snapshots, dtype, "snap_tree", "tree")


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
    _assert_close(core_attn_out, ref_out.flip(0), dtype, "out", "token_indx")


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
        _assert_close(got, expected, dtype, "snap", "commit")


def _run_verify(i, num_spec_tokens, token_indx=None, parents=None):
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
        parents,
    )
    torch.xpu.synchronize()


# Per-dtype tolerances, derived from the kernel-vs-reference error measured on
# BMG (Xe2) instead of being copied between dtypes. "out" is the attention
# output; "snap" is the per-step state snapshot, which runs the recurrence
# forward over `num_spec_tokens` steps and therefore accumulates more error
# than the output does; "snap_tree" is the EAGLE-tree variant, where every step
# additionally re-seeds from a state already rounded to the buffer's dtype, so
# it accumulates more still.
#
# Each `atol` is 1.7-3.2x the largest error observed across this file's shapes
# (re-measure with GDN_VERIFY_REPORT_MAXERR=1):
#   bf16 out 1.14e-3, bf16 snap 8.45e-3, bf16 snap_tree 4.12e-2
#   fp16 out 1.27e-4, fp16 snap 1.83e-3, fp16 snap_tree 5.40e-3
# `rtol` is left per dtype so the bound stays proportional to the output
# magnitude at each shape.
_TOL = {
    torch.bfloat16: {
        "out": (1e-2, 2e-3),
        "snap": (1e-2, 2e-2),
        "snap_tree": (1e-2, 8e-2),
    },
    torch.float16: {
        "out": (5e-3, 4e-4),
        "snap": (5e-3, 4e-3),
        "snap_tree": (5e-3, 1e-2),
    },
    torch.float32: {
        "out": (1e-5, 1e-6),
        "snap": (1e-5, 5e-6),
        "snap_tree": (1e-5, 5e-6),
    },
}
_REPORT_MAXERR = bool(os.environ.get("GDN_VERIFY_REPORT_MAXERR"))


def _assert_close(actual, expected, dtype, kind="out", label=""):
    """Compare against the reference with the shared per-dtype tolerance.

    `actual`/`expected` are compared in float32 so the bound is stated in the
    activation dtype's own error scale.
    """
    rtol, atol = _TOL[dtype][kind]
    a, e = actual.float(), expected.float()
    if _REPORT_MAXERR:
        err = (a - e).abs().max().item()
        print(
            f"[maxerr] {label or kind:24s} {str(dtype):16s} {err:.3e} (atol {atol:g})"
        )
    torch.testing.assert_close(a, e, rtol=rtol, atol=atol)


def _pack_qkv_ba(i, dtype, device, total):
    """Replace q/k/v/b/a with strided views into packed buffers, the layout
    SGLang produces for target-verify (one fused qkv+ba output per step)."""
    q_dim = NUM_K_HEADS * HEAD_K_DIM
    v_dim = NUM_V_HEADS * HEAD_V_DIM
    packed_qkv = torch.empty(total, 2 * q_dim + v_dim, dtype=dtype, device=device)
    packed_qkv[:, :q_dim].copy_(i["q"].reshape(-1, q_dim))
    packed_qkv[:, q_dim : 2 * q_dim].copy_(i["k"].reshape(-1, q_dim))
    packed_qkv[:, 2 * q_dim :].copy_(i["v"].reshape(-1, v_dim))
    i["q"] = packed_qkv[:, :q_dim].view(-1, NUM_K_HEADS, HEAD_K_DIM)
    i["k"] = packed_qkv[:, q_dim : 2 * q_dim].view(-1, NUM_K_HEADS, HEAD_K_DIM)
    i["v"] = packed_qkv[:, 2 * q_dim :].view(-1, NUM_V_HEADS, HEAD_V_DIM)

    packed_ba = torch.empty(total, 2 * NUM_V_HEADS, dtype=dtype, device=device)
    packed_ba[:, :NUM_V_HEADS].copy_(i["b"])
    packed_ba[:, NUM_V_HEADS:].copy_(i["a"])
    i["b"] = packed_ba[:, :NUM_V_HEADS]
    i["a"] = packed_ba[:, NUM_V_HEADS:]
    return i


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


@pytest.mark.parametrize("case", ["extra_dim", "short_rows"])
def test_gated_delta_rule_verify_bad_retrieve_parent_token_rejected(case):
    """The parent-index tensor is read as a flat 2D ``[decodes, steps]`` table
    by the kernel, so a tensor that only matches on its first two dims must be
    rejected at the entry instead of being flattened into out-of-range reads.
    """
    i = _make_inputs(2, 2, torch.bfloat16, torch.device("xpu"))
    parents = torch.tensor([[-1, 0], [-1, 0]], dtype=torch.int32, device="xpu")
    bad = parents.unsqueeze(-1) if case == "extra_dim" else parents[:1]
    with pytest.raises(RuntimeError, match="retrieve_parent_token must be"):
        _run_verify(i, 2, parents=bad)


# ---------------------------------------------------------------------------
# Strided-view coverage: each input individually, inner-stride fallback,
# padded / unaligned layouts, transposed and broadcast views.
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("which", ["q", "k", "v", "b", "a"])
def test_gated_delta_rule_verify_strided_single_tensor(which):
    """Only one input is a strided view per case, so all five per-tensor
    pointer paths are covered individually instead of only the packed case."""
    device = torch.device("xpu")
    num_spec_decodes, num_spec_tokens = 3, 3
    i = _make_inputs(num_spec_decodes, num_spec_tokens, torch.bfloat16, device)
    expected = {key: value.clone() for key, value in i.items()}

    t = i[which]
    packed = torch.cat((t, t), dim=1)
    i[which] = packed[:, : t.size(1)]
    assert not i[which].is_contiguous(), f"{which} must be a strided view"

    _run_verify(expected, num_spec_tokens)
    _run_verify(i, num_spec_tokens)
    assert torch.equal(i["core_attn_out"], expected["core_attn_out"])
    assert torch.equal(
        i["intermediate_states_buffer"], expected["intermediate_states_buffer"]
    )


def test_gated_delta_rule_verify_inner_stride_falls_back_to_contiguous():
    """``stride(2) != 1`` is outside the kernel contract; the entry point makes
    such inputs contiguous, so the result must equal the contiguous call."""
    device = torch.device("xpu")
    num_spec_decodes, num_spec_tokens = 3, 2
    i = _make_inputs(num_spec_decodes, num_spec_tokens, torch.bfloat16, device)
    expected = {key: value.clone() for key, value in i.items()}

    total = num_spec_decodes * num_spec_tokens
    base = torch.empty(
        total, NUM_K_HEADS, 3 * HEAD_K_DIM, dtype=torch.bfloat16, device=device
    )
    base[:, :, ::3] = i["q"]
    i["q"] = base[:, :, ::3]
    assert i["q"].stride(2) == 3

    _run_verify(expected, num_spec_tokens)
    _run_verify(i, num_spec_tokens)
    assert torch.equal(i["core_attn_out"], expected["core_attn_out"])


@pytest.mark.parametrize("pad,offset", [(8, 0), (1, 1)])
def test_gated_delta_rule_verify_strided_padded_and_unaligned(pad, offset):
    """``stride(1)`` padded past ``head_k_dim`` (and a data pointer that is not
    16-byte aligned) must still read the same values: the kernel only requires
    unit inner stride, so padding in the row stride is legal."""
    device = torch.device("xpu")
    num_spec_decodes, num_spec_tokens = 3, 2
    i = _make_inputs(num_spec_decodes, num_spec_tokens, torch.bfloat16, device)
    expected = {key: value.clone() for key, value in i.items()}

    total = num_spec_decodes * num_spec_tokens
    width = HEAD_K_DIM + pad
    base = torch.empty(total, NUM_K_HEADS, width, dtype=torch.bfloat16, device=device)
    base[:, :, offset : offset + HEAD_K_DIM] = i["q"]
    i["q"] = base[:, :, offset : offset + HEAD_K_DIM]
    assert i["q"].stride(1) == width and i["q"].stride(2) == 1
    assert not i["q"].is_contiguous()
    if offset:
        assert i["q"].data_ptr() % 16 != 0

    _run_verify(expected, num_spec_tokens)
    _run_verify(i, num_spec_tokens)
    assert torch.equal(i["core_attn_out"], expected["core_attn_out"])


@pytest.mark.parametrize("case", ["transposed_q", "broadcast_b"])
def test_gated_delta_rule_verify_strided_transposed_and_broadcast(case):
    """``stride(0) < stride(1)`` (transposed view) and a zero token stride
    (broadcast view) are both legal reads of the token axis."""
    device = torch.device("xpu")
    num_spec_decodes, num_spec_tokens = 3, 2
    i = _make_inputs(num_spec_decodes, num_spec_tokens, torch.bfloat16, device)
    total = num_spec_decodes * num_spec_tokens

    if case == "transposed_q":
        holder = torch.empty(
            NUM_K_HEADS, total, HEAD_K_DIM, dtype=torch.bfloat16, device=device
        )
        holder.copy_(i["q"].transpose(0, 1))
        i["q"] = holder.transpose(0, 1)
        assert i["q"].stride(0) < i["q"].stride(1)
    else:
        row = i["b"][:1]
        i["b"] = row.expand(total, NUM_V_HEADS)
        assert i["b"].stride(0) == 0

    # The reference must see the same *values*, which for a broadcast view are
    # the repeated rows -- so compare against a materialised copy of the very
    # same view rather than the pre-view inputs.
    expected = {key: value.clone() for key, value in i.items()}
    for key in ("q", "k", "v", "b", "a"):
        expected[key] = expected[key].contiguous()

    _run_verify(expected, num_spec_tokens)
    _run_verify(i, num_spec_tokens)
    assert torch.equal(i["core_attn_out"], expected["core_attn_out"])
    assert torch.equal(
        i["intermediate_states_buffer"], expected["intermediate_states_buffer"]
    )


def test_gated_delta_rule_verify_strided_tree_with_token_indx():
    """Tree parent lookup and the ``token_indx`` remap must compose with
    strided inputs (SGLang uses both together on the verify step)."""
    device = torch.device("xpu")
    num_spec_decodes, num_spec_tokens = 2, 4
    i = _make_inputs(num_spec_decodes, num_spec_tokens, torch.bfloat16, device)
    expected = {key: value.clone() for key, value in i.items()}

    # Request 0 is a binary tree, request 1 a linear chain.
    parents = torch.tensor(
        [[-1, 0, 1, 1], [-1, 0, 1, 2]], dtype=torch.int32, device=device
    )
    total = num_spec_decodes * num_spec_tokens
    token_indx = torch.arange(total - 1, -1, -1, dtype=torch.int32, device=device)

    _pack_qkv_ba(i, torch.bfloat16, device, total)
    assert not i["q"].is_contiguous()

    def run(inputs, out):
        torch.ops.sgl_kernel.gated_delta_rule_verify(
            out,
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
            token_indx,
            parents,
        )
        torch.xpu.synchronize()

    run(expected, expected["core_attn_out"])
    run(i, i["core_attn_out"])
    assert torch.equal(i["core_attn_out"], expected["core_attn_out"])
    assert torch.equal(
        i["intermediate_states_buffer"], expected["intermediate_states_buffer"]
    )


# ---------------------------------------------------------------------------
# Shapes: every k_bucket_size specialization and a non-power-of-two head_v_dim.
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("head_k_dim", [32, 64, 128, 256])
@pytest.mark.parametrize("head_v_dim", [12, 128])
def test_gated_delta_rule_verify_head_dim_coverage(head_k_dim, head_v_dim):
    """Covers the ``k_bucket_size`` dispatch branches (``head_k_dim / 32`` =
    1, 2, 4, 8) and a non-power-of-two ``head_v_dim``."""
    device = torch.device("xpu")
    num_spec_decodes, num_spec_tokens = 2, 3
    nk, nv = 4, 8
    total = num_spec_decodes * num_spec_tokens
    rows = max(16, num_spec_decodes * 2)
    g = torch.Generator(device=device).manual_seed(7)
    rnd = lambda *s: torch.randn(*s, dtype=torch.bfloat16, device=device, generator=g)

    cpu_g = torch.Generator(device="cpu").manual_seed(7)
    inputs = dict(
        q=rnd(total, nk, head_k_dim),
        k=rnd(total, nk, head_k_dim),
        v=rnd(total, nv, head_v_dim),
        b=rnd(total, nv),
        a=rnd(total, nv),
        A_log=torch.randn(nv, dtype=torch.float32, device=device, generator=g),
        dt_bias=rnd(nv),
        ssm_state=rnd(rows, nv, head_v_dim, head_k_dim),
        cache_indices=torch.randperm(rows, generator=cpu_g)[:num_spec_decodes]
        .to(torch.int32)
        .to(device),
        intermediate_states_buffer=torch.zeros(
            rows,
            num_spec_tokens,
            nv,
            head_v_dim,
            head_k_dim,
            dtype=torch.bfloat16,
            device=device,
        ),
        intermediate_state_indices=torch.randperm(rows, generator=cpu_g)[
            :num_spec_decodes
        ]
        .to(torch.int32)
        .to(device),
        core_attn_out=torch.zeros(
            total, nv, head_v_dim, dtype=torch.bfloat16, device=device
        ),
    )
    ssm_before = inputs["ssm_state"].clone()
    _run_verify(inputs, num_spec_tokens)

    ref_out, ref_snap = _reference_verify(
        inputs["q"],
        inputs["k"],
        inputs["v"],
        inputs["b"],
        inputs["a"],
        inputs["A_log"],
        inputs["dt_bias"],
        ssm_before,
        inputs["cache_indices"],
        num_spec_tokens,
    )
    _assert_close(
        inputs["core_attn_out"],
        ref_out,
        torch.bfloat16,
        "out",
        f"hk{head_k_dim}/hv{head_v_dim}",
    )
    snaps = torch.stack(
        [
            inputs["intermediate_states_buffer"][int(row)]
            for row in inputs["intermediate_state_indices"]
        ]
    )
    _assert_close(
        snaps, ref_snap, torch.bfloat16, "snap", f"hk{head_k_dim}/hv{head_v_dim}"
    )
    assert torch.equal(inputs["ssm_state"], ssm_before)


@pytest.mark.parametrize("dtype", [torch.float32])
def test_gated_delta_rule_verify_fp32_activation(dtype):
    device = torch.device("xpu")
    num_spec_decodes, num_spec_tokens = 3, 3
    i = _make_inputs(num_spec_decodes, num_spec_tokens, dtype, device)
    ssm_before = i["ssm_state"].clone()
    _run_verify(i, num_spec_tokens)
    ref_out, ref_snap = _reference_verify(
        i["q"],
        i["k"],
        i["v"],
        i["b"],
        i["a"],
        i["A_log"],
        i["dt_bias"],
        ssm_before,
        i["cache_indices"],
        num_spec_tokens,
    )
    _assert_close(i["core_attn_out"], ref_out, dtype, "out", "fp32")
    snaps = torch.stack(
        [
            i["intermediate_states_buffer"][int(row)]
            for row in i["intermediate_state_indices"]
        ]
    )
    _assert_close(snaps, ref_snap, dtype, "snap", "fp32")


# ---------------------------------------------------------------------------
# int64 stride safety (SO-6): strides at / above 2^31 must not be narrowed.
# ---------------------------------------------------------------------------
def test_gated_delta_rule_verify_wide_stride_not_truncated():
    """A stride above ``2**31`` on a *singleton* token axis is never
    dereferenced, so the buffer stays tiny, but the value still has to travel
    through the launcher as ``int64_t`` without an overflow assertion."""
    device = torch.device("xpu")
    num_spec_decodes, num_spec_tokens = 1, 1
    i = _make_inputs(num_spec_decodes, num_spec_tokens, torch.bfloat16, device)
    expected = {key: value.clone() for key, value in i.items()}

    wide = 2**31 + 128
    flat = torch.empty(wide, dtype=torch.bfloat16, device=device)
    i["q"] = torch.as_strided(flat, (1, NUM_K_HEADS, HEAD_K_DIM), (wide, HEAD_K_DIM, 1))
    i["q"].copy_(expected["q"])
    assert i["q"].stride(0) > 2**31

    _run_verify(expected, num_spec_tokens)
    _run_verify(i, num_spec_tokens)
    assert torch.equal(i["core_attn_out"], expected["core_attn_out"])


@pytest.mark.skipif(
    not os.environ.get("GDN_VERIFY_BIG_STRIDE"),
    reason="allocates an ~4 GiB buffer; set GDN_VERIFY_BIG_STRIDE=1 to run",
)
def test_gated_delta_rule_verify_stride_crossing_2gb():
    """Opt-in: a *dereferenced* token stride above ``2**31`` elements. An
    ``int32`` narrowing anywhere in the path would read the wrong row (or wrap
    to a negative offset) instead of reproducing the reference.

    Covers both ``t_base * stride_0`` (``num_spec_decodes=2, num_spec_tokens=1``)
    and token-loop pointer increments ``ptr += stride_0`` (``num_spec_decodes=1,
    num_spec_tokens=2``) across ``q`` and ``k``, checking both outputs and
    recurrence state snapshots (since ``q`` only enters the readout while ``k``
    updates ``state_local``).
    """
    device = torch.device("xpu")
    wide = 2**31 + 128
    hk_elems = NUM_K_HEADS * HEAD_K_DIM
    flat = torch.empty(wide + 2 * hk_elems, dtype=torch.bfloat16, device=device)

    try:
        for num_spec_decodes, num_spec_tokens in ((2, 1), (1, 2)):
            i = _make_inputs(num_spec_decodes, num_spec_tokens, torch.bfloat16, device)
            expected = {key: value.clone() for key, value in i.items()}
            ssm_before = i["ssm_state"].clone()

            q_flat = flat[: wide + hk_elems]
            k_flat = flat[hk_elems : wide + 2 * hk_elems]
            i["q"] = torch.as_strided(
                q_flat, (2, NUM_K_HEADS, HEAD_K_DIM), (wide, HEAD_K_DIM, 1)
            )
            i["k"] = torch.as_strided(
                k_flat, (2, NUM_K_HEADS, HEAD_K_DIM), (wide, HEAD_K_DIM, 1)
            )
            i["q"][0].copy_(expected["q"][0])
            i["q"][1].fill_(0.5)
            i["k"][0].copy_(expected["k"][0])
            i["k"][1].fill_(-0.25)
            assert i["q"].stride(0) > 2**31 and i["k"].stride(0) > 2**31

            _run_verify(i, num_spec_tokens)
            ref_out, ref_snap = _reference_verify(
                i["q"],
                i["k"],
                i["v"],
                i["b"],
                i["a"],
                i["A_log"],
                i["dt_bias"],
                ssm_before,
                i["cache_indices"],
                num_spec_tokens,
            )
            tag = f"wide_B{num_spec_decodes}_T{num_spec_tokens}"
            _assert_close(i["core_attn_out"], ref_out, torch.bfloat16, "out", tag)
            snaps = torch.stack(
                [
                    i["intermediate_states_buffer"][int(row)]
                    for row in i["intermediate_state_indices"]
                ]
            )
            _assert_close(snaps, ref_snap, torch.bfloat16, "snap", tag)
            assert torch.equal(i["ssm_state"], ssm_before)
    finally:
        del flat


# ---------------------------------------------------------------------------
# Graph capture and rejected inputs.
# ---------------------------------------------------------------------------
def test_gated_delta_rule_verify_xpu_graph_capture_replay():
    """The op selects kernels from host-side shape/stride metadata and runs
    under XPU graph capture in SGLang, so replay with mutated strided views
    must reproduce eager results."""
    device = torch.device("xpu")
    num_spec_decodes, num_spec_tokens = 3, 4
    total = num_spec_decodes * num_spec_tokens
    i = _make_inputs(num_spec_decodes, num_spec_tokens, torch.bfloat16, device)

    # Static strided buffers whose *values* change between replay calls.
    q_dim = NUM_K_HEADS * HEAD_K_DIM
    v_dim = NUM_V_HEADS * HEAD_V_DIM
    static_qkv = torch.empty(
        total, 2 * q_dim + v_dim, dtype=torch.bfloat16, device=device
    )
    static_qkv[:, :q_dim].copy_(i["q"].reshape(-1, q_dim))
    static_qkv[:, q_dim : 2 * q_dim].copy_(i["k"].reshape(-1, q_dim))
    static_qkv[:, 2 * q_dim :].copy_(i["v"].reshape(-1, v_dim))
    q = static_qkv[:, :q_dim].view(-1, NUM_K_HEADS, HEAD_K_DIM)
    k = static_qkv[:, q_dim : 2 * q_dim].view(-1, NUM_K_HEADS, HEAD_K_DIM)
    v = static_qkv[:, 2 * q_dim :].view(-1, NUM_V_HEADS, HEAD_V_DIM)
    static_ba = torch.cat((i["b"], i["a"]), dim=1)
    b = static_ba[:, :NUM_V_HEADS]
    a = static_ba[:, NUM_V_HEADS:]

    out = torch.zeros(
        total, NUM_V_HEADS, HEAD_V_DIM, dtype=torch.bfloat16, device=device
    )

    def call():
        torch.ops.sgl_kernel.gated_delta_rule_verify(
            out,
            q,
            k,
            v,
            b,
            a,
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

    call()  # warm up allocations before capture
    torch.xpu.synchronize()
    graph = torch.xpu.XPUGraph()
    with torch.xpu.graph(graph):
        call()
    torch.xpu.synchronize()

    # Mutate every strided input in place, then replay and compare to eager.
    gen = torch.Generator(device=device).manual_seed(11)
    static_qkv.copy_(torch.randn_like(static_qkv, generator=gen))
    static_ba.copy_(torch.randn_like(static_ba, generator=gen))
    torch.xpu.synchronize()
    graph.replay()
    torch.xpu.synchronize()
    replayed = out.clone()

    out.zero_()
    call()
    torch.xpu.synchronize()
    assert torch.equal(replayed, out), "graph replay diverged from eager"


@pytest.mark.parametrize("bad_dtype", [torch.float64, torch.int32])
def test_gated_delta_rule_verify_unsupported_activation_dtype_rejected(bad_dtype):
    """Unsupported activation dtypes must be rejected instead of being
    silently reinterpreted through the float kernel."""
    device = torch.device("xpu")
    i = _make_inputs(2, 2, torch.bfloat16, device)
    for key in ("q", "k", "v", "b", "a", "dt_bias", "core_attn_out"):
        i[key] = i[key].to(bad_dtype)
    with pytest.raises(RuntimeError, match="core_attn_out dtype must be"):
        _run_verify(i, 2)


def test_gated_delta_rule_verify_unsupported_head_k_dim_rejected():
    device = torch.device("xpu")
    i = _make_inputs(2, 2, torch.bfloat16, device)
    bad = 96  # 96 / 32 = 3, not a dispatch branch
    i["q"] = torch.nn.functional.pad(i["q"], (0, bad - HEAD_K_DIM))
    i["k"] = torch.nn.functional.pad(i["k"], (0, bad - HEAD_K_DIM))
    i["ssm_state"] = torch.nn.functional.pad(i["ssm_state"], (0, bad - HEAD_K_DIM))
    i["intermediate_states_buffer"] = torch.nn.functional.pad(
        i["intermediate_states_buffer"], (0, bad - HEAD_K_DIM)
    )
    with pytest.raises(RuntimeError, match="bucket size"):
        _run_verify(i, 2)


def test_gated_delta_rule_verify_empty_tokens_noop():
    """An empty token batch (``q.size(0) == 0``) with positive
    ``num_spec_decodes`` must return cleanly without mutating outputs or state."""
    device = torch.device("xpu")
    num_spec_decodes, cache_steps = 2, 4
    i = _make_inputs(num_spec_decodes, 0, torch.bfloat16, device)
    i["core_attn_out"] = torch.zeros(
        1, NUM_V_HEADS, HEAD_V_DIM, dtype=torch.bfloat16, device=device
    )
    i["intermediate_states_buffer"] = torch.zeros(
        64,
        cache_steps,
        NUM_V_HEADS,
        HEAD_V_DIM,
        HEAD_K_DIM,
        dtype=torch.bfloat16,
        device=device,
    )
    out_before = i["core_attn_out"].clone()
    ssm_before = i["ssm_state"].clone()
    snap_before = i["intermediate_states_buffer"].clone()

    _run_verify(i, cache_steps)

    assert torch.equal(i["core_attn_out"], out_before)
    assert torch.equal(i["ssm_state"], ssm_before)
    assert torch.equal(i["intermediate_states_buffer"], snap_before)
