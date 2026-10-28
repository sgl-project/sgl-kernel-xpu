"""Numerics of the deepklox backends of the native GDN and conv1d ops.

With USE_DEEPKLOX on, gated_delta_rule, gated_delta_rule_verify,
causal_conv1d_fn_xpu and causal_conv1d_update_xpu keep their native API and
run deepklox's kernels. This checks their in-place results against torch
references on an Xe3P device. Shapes, layouts and tolerances follow
deepklox's tests/gdn, restricted to what its Xe3P kernels serve (bf16, head
size 128, vLLM's conv-state layout).
"""

import itertools
import sys

import pytest
import torch
import torch.nn.functional as F
import utils
from sgl_kernel import (
    causal_conv1d_fn_xpu,
    causal_conv1d_update_xpu,
    gated_delta_rule,
    gated_delta_rule_verify,
    is_xe3_arch,
    prepack_causal_conv1d_weight,
)
from sgl_kernel.deepklox_flag import set_deepklox_api, use_deepklox_api

device = utils.get_device()

HEAD_SIZE = 128
# Qwen3-Next geometry: 16 q/k heads, 32 v heads.
NUM_QK_HEADS, NUM_V_HEADS = 16, 32


def _deepklox_installed() -> bool:
    try:
        import deepklox  # noqa: F401
    except ImportError:
        return False
    return True


pytestmark = pytest.mark.skipif(
    not (torch.xpu.is_available() and is_xe3_arch() and _deepklox_installed()),
    reason="needs an Xe3P device and the deepklox package",
)


@pytest.fixture(autouse=True)
def deepklox_api_on():
    orig = use_deepklox_api()
    set_deepklox_api(True)
    yield
    set_deepklox_api(orig)


# ---------------------------------------------------------------------------
# references
# ---------------------------------------------------------------------------


def _gdn_gates(A_log, a, dt_bias, b, softplus_beta=1.0, softplus_threshold=20.0):
    """(decay, beta) in exp/sigmoid space, as fused_gdn_gating returns them."""
    softplus = F.softplus(
        a.float() + dt_bias.float(), beta=softplus_beta, threshold=softplus_threshold
    )
    decay = torch.exp(-torch.exp(A_log.float()) * softplus)
    return decay, torch.sigmoid(b.float())


def _delta_rule(q, k, v, state, decay, beta, scale, use_l2norm):
    """Token-by-token gated delta rule in fp32.

    q, k: [B, T, Hqk, K]; v: [B, T, H, V]; state: [B, H, K, V] (K-major);
    decay, beta: [B, T, H]. q and k heads are repeated up to the v heads.
    Returns the output [B, T, H, V], the final state and every intermediate
    state [B, T, H, K, V].
    """
    num_heads = v.shape[2]
    q = q.float().repeat_interleave(num_heads // q.shape[2], dim=2)
    k = k.float().repeat_interleave(num_heads // k.shape[2], dim=2)
    if use_l2norm:
        q = F.normalize(q, p=2.0, dim=-1)
        k = F.normalize(k, p=2.0, dim=-1)
    q = q * scale
    v = v.float()
    h = state.float().clone()
    outputs, states = [], []
    for t in range(q.shape[1]):
        h = h * decay[:, t, :, None, None]
        v_new = v[:, t] - torch.einsum("bhk,bhkv->bhv", k[:, t], h)
        v_new = v_new * beta[:, t, :, None]
        h = h + k[:, t, :, :, None] * v_new[:, :, None, :]
        outputs.append(torch.einsum("bhk,bhkv->bhv", q[:, t], h))
        states.append(h)
    return torch.stack(outputs, dim=1), h, torch.stack(states, dim=1)


def _conv_sequence(x, state, weight, bias, silu):
    """x: [T, D]; state: [D, W - 1]. Returns y [T, D] and the new state."""
    history = torch.cat([state.float(), x.float().transpose(0, 1)], dim=1)
    width = weight.shape[1]
    values = []
    for token in range(x.shape[0]):
        value = (history[:, token : token + width] * weight.float()).sum(-1)
        value = value + bias.float()
        values.append(F.silu(value) if silu else value)
    output = torch.stack(values) if values else history.new_empty((0, x.shape[1]))
    return output, history[:, -(width - 1) :]


def _assert_close(actual, expected, atol, rtol):
    torch.testing.assert_close(
        actual.float().cpu(), expected.float().cpu(), atol=atol, rtol=rtol
    )


# ---------------------------------------------------------------------------
# gated_delta_rule / gated_delta_rule_verify
# ---------------------------------------------------------------------------


def _gdn_inputs(num_tokens, qkv_scale=1.0):
    def randn(*shape):
        return torch.randn(*shape, dtype=torch.bfloat16, device=device) * qkv_scale

    return dict(
        q=randn(num_tokens, NUM_QK_HEADS, HEAD_SIZE),
        k=randn(num_tokens, NUM_QK_HEADS, HEAD_SIZE),
        v=randn(num_tokens, NUM_V_HEADS, HEAD_SIZE),
        b=torch.randn(num_tokens, NUM_V_HEADS, dtype=torch.bfloat16, device=device),
        a=torch.randn(num_tokens, NUM_V_HEADS, dtype=torch.bfloat16, device=device)
        * 0.1,
        # exp(A_log) near 0.6 keeps each token's decay above e^-1, inside the
        # span the Xe3P prefill kernel supports.
        A_log=-0.5 + 0.1 * torch.randn(NUM_V_HEADS, device=device),
        dt_bias=0.1 * torch.randn(NUM_V_HEADS, device=device),
    )


def _reference(inputs, tokens, state_v_major):
    """Delta rule over `tokens` of one sequence from a V-major state; returns
    the output [T, HV, V], the final and every step's V-major state."""
    decay, beta = _gdn_gates(
        inputs["A_log"].cpu(),
        inputs["a"][tokens].cpu()[None],
        inputs["dt_bias"].cpu(),
        inputs["b"][tokens].cpu()[None],
    )
    out, final, steps = _delta_rule(
        inputs["q"][tokens].cpu()[None],
        inputs["k"][tokens].cpu()[None],
        inputs["v"][tokens].cpu()[None],
        state_v_major.cpu().transpose(-2, -1)[None],
        decay,
        beta,
        HEAD_SIZE**-0.5,
        use_l2norm=True,
    )
    return out[0], final[0].transpose(-2, -1), steps[0].transpose(-2, -1)


@pytest.mark.parametrize("prefill_lens", [[], [64], [37, 100]])
@pytest.mark.parametrize("num_decodes", [0, 3])
def test_gated_delta_rule(prefill_lens, num_decodes):
    if not prefill_lens and not num_decodes:
        pytest.skip("empty batch")
    torch.manual_seed(0)
    seq_lens = prefill_lens + [1] * num_decodes
    num_seqs = len(seq_lens)
    bounds = [0, *itertools.accumulate(seq_lens)]
    inputs = _gdn_inputs(bounds[-1])
    pool = torch.randn(8, NUM_V_HEADS, HEAD_SIZE, HEAD_SIZE, device=device)
    pool_before = pool.clone()
    slots = [5, 1, 7, 0, 3][:num_seqs]
    has_initial_state = [True, False, True, True, False][:num_seqs]
    out = torch.empty(
        bounds[-1], NUM_V_HEADS, HEAD_SIZE, dtype=torch.bfloat16, device=device
    )

    gated_delta_rule(
        out,
        inputs["q"],
        inputs["k"],
        inputs["v"],
        inputs["b"],
        inputs["a"],
        inputs["A_log"],
        inputs["dt_bias"],
        pool,
        torch.tensor(bounds, dtype=torch.int32, device=device),
        torch.tensor(slots, dtype=torch.int32, device=device),
        len(prefill_lens),
        num_decodes,
        has_initial_state=torch.tensor(has_initial_state, device=device),
    )

    for seq, slot in enumerate(slots):
        tokens = slice(bounds[seq], bounds[seq + 1])
        initial = (
            pool_before[slot]
            if has_initial_state[seq]
            else torch.zeros_like(pool_before[slot])
        )
        expected_out, expected_state, _ = _reference(inputs, tokens, initial)
        tol = 3e-2 if seq < len(prefill_lens) else 5e-3
        _assert_close(out[tokens], expected_out.to(torch.bfloat16), atol=tol, rtol=2e-2)
        _assert_close(pool[slot], expected_state, atol=1e-2, rtol=1e-2)
    for slot in set(range(8)) - set(slots):
        assert torch.equal(pool[slot], pool_before[slot])


@pytest.mark.parametrize("num_steps", [2, 4])
def test_gated_delta_rule_verify(num_steps):
    torch.manual_seed(0)
    num_seqs = 2
    inputs = _gdn_inputs(num_seqs * num_steps, qkv_scale=0.1)
    pool = torch.randn(4, NUM_V_HEADS, HEAD_SIZE, HEAD_SIZE, device=device) * 0.01
    pool_before = pool.clone()
    cache_indices = [3, 0]
    scratch_rows = [4, 1]
    scratch = torch.zeros(5, 4, NUM_V_HEADS, HEAD_SIZE, HEAD_SIZE, device=device)
    out = torch.empty(
        num_seqs * num_steps,
        NUM_V_HEADS,
        HEAD_SIZE,
        dtype=torch.bfloat16,
        device=device,
    )

    gated_delta_rule_verify(
        out,
        inputs["q"],
        inputs["k"],
        inputs["v"],
        inputs["b"],
        inputs["a"],
        inputs["A_log"],
        inputs["dt_bias"],
        pool,
        torch.tensor(cache_indices, dtype=torch.int32, device=device),
        scratch,
        torch.tensor(scratch_rows, dtype=torch.int32, device=device),
        4,
    )

    for seq in range(num_seqs):
        tokens = slice(seq * num_steps, (seq + 1) * num_steps)
        expected_out, _, expected_steps = _reference(
            inputs, tokens, pool_before[cache_indices[seq]]
        )
        _assert_close(out[tokens], expected_out, atol=1e-2, rtol=1e-2)
        _assert_close(
            scratch[scratch_rows[seq], :num_steps], expected_steps, atol=1e-2, rtol=1e-2
        )
    assert torch.equal(pool, pool_before)  # verify never commits


# ---------------------------------------------------------------------------
# causal_conv1d_fn_xpu / causal_conv1d_update_xpu
# ---------------------------------------------------------------------------

# Qwen3.8 per card: q/k 2 heads of 128, v 6 heads of 128.
CONV_DIM = 2 * 128 + 2 * 128 + 6 * 128
CONV_WIDTH = 4
CONV_POOL = 5
CONV_TOL = dict(atol=1.5e-2, rtol=1.5e-2)


def _conv_weights():
    weight = (
        torch.randn(CONV_DIM, CONV_WIDTH, dtype=torch.bfloat16, device=device) * 0.2
    )
    bias = torch.randn(CONV_DIM, dtype=torch.bfloat16, device=device) * 0.1
    # vLLM's conv state: the transpose of a [pool, W - 1, dim] buffer.
    states = torch.randn(
        CONV_POOL, CONV_WIDTH - 1, CONV_DIM, dtype=torch.bfloat16, device=device
    ).transpose(1, 2)
    return weight, bias, states


# prepacked: weight_tap_major from prepack_causal_conv1d_weight, as SGLang
# passes it after loading the weights.
@pytest.mark.parametrize("prepacked", [False, True])
@pytest.mark.parametrize("x_layout", ["token_major", "channel_major"])
@pytest.mark.parametrize("lengths", [[61, 128, 200], [1, 1, 1], [64, 0, 91]])
def test_causal_conv1d_fn_xpu(lengths, x_layout, prepacked):
    torch.manual_seed(7)
    total = sum(lengths)
    if x_layout == "token_major":
        # mixed_qkv.transpose(0, 1), a view of a wider in_proj row.
        x = torch.randn(total, CONV_DIM + 256, dtype=torch.bfloat16, device=device)[
            :, :CONV_DIM
        ].transpose(0, 1)
    else:
        x = torch.randn(CONV_DIM, total, dtype=torch.bfloat16, device=device)
    x_before = x.cpu().clone()  # a copy even when x is already on the host
    weight, bias, states = _conv_weights()
    states_before = states.float().cpu()
    cache_indices = [4, 0, 2]
    has_initial_state = [True, False, True]

    result = causal_conv1d_fn_xpu(
        x,
        weight,
        bias,
        conv_states=states,
        query_start_loc=torch.tensor(
            [0, *itertools.accumulate(lengths)], dtype=torch.int32, device=device
        ),
        cache_indices=torch.tensor(cache_indices, dtype=torch.int32, device=device),
        has_initial_state=torch.tensor(has_initial_state, device=device),
        activation="silu",
        weight_tap_major=prepack_causal_conv1d_weight(weight) if prepacked else None,
    )

    assert result is x
    expected_states = states_before.clone()
    expected_y, offset = [], 0
    for seq, length in enumerate(lengths):
        slot = cache_indices[seq]
        initial = (
            states_before[slot]
            if has_initial_state[seq]
            else torch.zeros_like(states_before[slot])
        )
        y, final_state = _conv_sequence(
            x_before[:, offset : offset + length].transpose(0, 1),
            initial,
            weight.cpu(),
            bias.cpu(),
            silu=True,
        )
        expected_y.append(y)
        if length:
            expected_states[slot] = final_state
        offset += length
    _assert_close(x, torch.cat(expected_y).transpose(0, 1), **CONV_TOL)
    _assert_close(states, expected_states, **CONV_TOL)


@pytest.mark.parametrize("prepacked", [False, True])
@pytest.mark.parametrize("activation", [None, "silu"])
def test_causal_conv1d_update_xpu(activation, prepacked):
    torch.manual_seed(5)
    batch = 3
    x = torch.randn(batch, CONV_DIM, dtype=torch.bfloat16, device=device)
    x_before = x.cpu().clone()  # a copy even when x is already on the host
    weight, bias, states = _conv_weights()
    states_before = states.float().cpu()
    indices = [4, 1, 3]

    result = causal_conv1d_update_xpu(
        x,
        states,
        weight,
        bias,
        activation,
        conv_state_indices=torch.tensor(indices, dtype=torch.int32, device=device),
        weight_tap_major=prepack_causal_conv1d_weight(weight) if prepacked else None,
    )

    assert result is x
    expected_states = states_before.clone()
    for row, slot in enumerate(indices):
        y, final_state = _conv_sequence(
            x_before[row : row + 1],
            states_before[slot],
            weight.cpu(),
            bias.cpu(),
            silu=activation is not None,
        )
        _assert_close(x[row], y[0], **CONV_TOL)
        expected_states[slot] = final_state
    _assert_close(states, expected_states, **CONV_TOL)
    for slot in (0, 2):  # not in indices
        assert torch.equal(states[slot].cpu(), states_before[slot].to(torch.bfloat16))


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
