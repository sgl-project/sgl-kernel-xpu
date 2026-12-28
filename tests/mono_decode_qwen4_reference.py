"""A plain-torch reference of one decode step of a Qwen4 MoE decoder layer, the QSA
full-attention layer and the gated-delta linear-attention layer, for 1 to 8 rows.

The reference takes the tensors the mono decode kernels take (the names of
``ops.FULL_INPUT_NAMES`` / ``ops.LINEAR_INPUT_NAMES``), one dict for each of the two
tensor-parallel ranks, and returns what the kernels write: the hyper-connection
streams (``out``, which is also the residual the kernel leaves in ``state.residual``)
and, per rank, the caches or states the step updates in place.

It computes on the CPU in float32 with the roundings the model applies to its tensors:
bf16 activations, dynamic per-token fp8 (e4m3) activations against the per-channel
fp8 projection weights, routed experts on bf16 activations against the fp8 expert
weights times the per-expert scale, and the fp4 (e2m1, one e4m3 scale per 16 values)
round trip of K and V. Each rank's shard is computed on its own and the partial
outputs are summed where the model all-reduces. Nothing of the kernels, of
torch.distributed or of SGLang is used. The model shapes are the literals of the
spec (``TEXT_CONFIG``), read from spec.py without importing it.

Decode rows are independent requests: each row's K/V, its pending-ring key and its
compressed key (when the step completes a group) are stored first, then every row
reads the caches as they are after the step's stores."""

import ast
import math
from pathlib import Path
from typing import Dict, List, Sequence

import torch
import torch.nn.functional as F

_SPEC = (
    Path(__file__).resolve().parents[1]
    / "python"
    / "sgl_kernel"
    / "monokernel"
    / "qwen4"
    / "spec.py"
)


def spec_literal(name: str):
    """A module-level literal of spec.py, read without importing the module (which
    needs SGLang)."""
    for node in ast.parse(_SPEC.read_text()).body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == name for t in node.targets
        ):
            return ast.literal_eval(node.value)
    raise KeyError(f"spec.py has no {name}")


CFG = spec_literal("TEXT_CONFIG")
ROPE_THETA = spec_literal("ROPE_THETA")
TP = 2

HIDDEN = CFG["hidden_size"]
HC = CFG["hc_count"]
HC_LOWRANK = CFG["hc_lowrank"]
STREAMS = HC * HIDDEN
EPS = CFG["rms_norm_eps"]
NUM_EXPERTS = CFG["num_experts"]
TOP_K = CFG["num_experts_per_tok"]
EXPERT_INTER = CFG["moe_intermediate_size"] // TP
SHARED_INTER = CFG["shared_expert_intermediate_size"] // TP

# full attention: per rank 8 query heads (each with its output gate) and 1 KV head
HEAD_DIM = CFG["head_dim"]
HEADS = CFG["num_attention_heads"] // TP
KV_HEADS = CFG["num_key_value_heads"] // TP
ROTARY_DIM = int(HEAD_DIM * CFG["partial_rotary_factor"])
# the interleaved multimodal RoPE: rotary pair i turns with position axis
# (0 temporal, 1 height, 2 width) MROPE_AXES[i]; a text token has the same position
# on all three axes
MROPE_SECTION = (11, 11, 10)
# the QSA indexer: the index heads score compressed keys (one per group of
# COMPRESS_RATIO tokens); the budget is in tokens, so a row attends to at most
# BLOCK_TOPK whole groups plus the tokens of its group in progress
INDEX_HEADS = CFG["indexer_n_heads"]
INDEX_DIM = CFG["indexer_head_dim"]
COMPRESS_RATIO = CFG["indexer_compress_ratio"]
BLOCK_TOPK = CFG["indexer_budget"] // COMPRESS_RATIO
# the KV pool's page of tokens and the compressed keys of one page
FULL_PAGE = 64
COMPRESSED_PAGE = FULL_PAGE // COMPRESS_RATIO
# the per-request pending ring holds the raw index keys of the group in progress
RING = COMPRESS_RATIO

# linear attention: per rank 8 key heads, 16 value heads
KEY_DIM = CFG["linear_key_head_dim"]
VALUE_DIM = CFG["linear_value_head_dim"]
KEY_HEADS = CFG["linear_num_key_heads"] // TP
VALUE_HEADS = CFG["linear_num_value_heads"] // TP
CONV_TAPS = CFG["linear_conv_kernel_dim"]
CONV_DIM = 2 * KEY_HEADS * KEY_DIM + VALUE_HEADS * VALUE_DIM
L2_EPS = 1e-6

FP8_MAX = 448.0
FP8_AMAX_FLOOR = 1e-10
FP4_BLOCK = 16
FP4_MAX = 6.0

FULL_CACHES = (
    "cache.k_cache",
    "cache.v_cache",
    "cache.qsa_key_state",
    "cache.qsa_rope_position",
    "cache.qsa_compressed_k",
)
LINEAR_CACHES = ("cache.conv_state", "cache.ssm_state")
_IDX = "meta.attn.indexer_metadata."


def mrope_axes() -> torch.Tensor:
    """The position axis of each rotary pair (the kernel's ``w.rotary_emb.axis_map``)."""
    half = ROTARY_DIM // 2
    axes = torch.zeros(half, dtype=torch.int64)
    for axis in (1, 2):
        for lane in range(axis, min(3 * MROPE_SECTION[axis], half), 3):
            axes[lane] = axis
    return axes


def rope_table(positions: int) -> torch.Tensor:
    """The float32 cos | sin table of ``positions`` positions, [positions, ROTARY_DIM],
    as the model's rotary embedding builds it."""
    inv_freq = 1.0 / (
        ROPE_THETA ** (torch.arange(0, ROTARY_DIM, 2, dtype=torch.float32) / ROTARY_DIM)
    )
    angles = torch.outer(torch.arange(positions, dtype=torch.float32), inv_freq)
    return torch.cat([angles.cos(), angles.sin()], dim=-1)


def bf(x: torch.Tensor) -> torch.Tensor:
    return x.to(torch.bfloat16)


def fp8_linear(
    x: torch.Tensor, weight: torch.Tensor, scale: torch.Tensor
) -> torch.Tensor:
    """Dynamic per-token fp8 activation (one scale a row, amax / 448) against the
    per-channel fp8 weight ([K, N], as the model holds it) with its [N, 1] scale."""
    xf = x.float()
    xs = xf.abs().amax(dim=-1, keepdim=True).clamp(min=FP8_AMAX_FLOOR) / FP8_MAX
    xq = (xf * (1.0 / xs)).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn).float()
    return bf((xq @ weight.float()) * xs * scale.float().reshape(1, -1))


def _linear(w: dict, x: torch.Tensor, name: str) -> torch.Tensor:
    return fp8_linear(x, w[f"{name}.weight"], w[f"{name}.weight_scale"])


def gemma_rmsnorm(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    xf = x.float()
    return bf(
        xf
        * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + EPS)
        * (1.0 + weight.float())
    )


def all_reduce(parts: Sequence[torch.Tensor]) -> torch.Tensor:
    return bf(sum(p.float() for p in parts))


# ---- hyper-connection streams ------------------------------------------------------


def hc_norm(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    grouped = x.float().reshape(*x.shape[:-1], HC, HIDDEN)
    grouped = grouped * torch.rsqrt(grouped.pow(2).mean(dim=-1, keepdim=True) + EPS)
    return bf(grouped.flatten(-2) * (1.0 + weight.float()))


def hc_mix(streams: torch.Tensor, w: dict, prefix: str):
    """The block input (the streams mixed to one hidden vector) and the normed
    streams the combine reuses."""
    normed = hc_norm(streams, w[f"{prefix}.hc_norm.weight"])
    down = bf(
        F.linear(normed.float(), w[f"{prefix}.input_mix_weight_down.weight"].float())
    )
    gate = bf(F.silu(down.float() / HC))
    up = bf(F.linear(gate.float(), w[f"{prefix}.input_mix_weight_up.weight"].float()))
    gate = bf(torch.sigmoid(up.float()))
    weighted = bf(
        gate.float().unflatten(-1, (HC, HIDDEN))
        * normed.float().unflatten(-1, (HC, HIDDEN))
    )
    return bf(weighted.float().mean(dim=-2)), normed


def hc_combine(block_out, streams, normed, w: dict, prefix: str) -> torch.Tensor:
    logits = bf(
        F.linear(normed.float(), w[f"{prefix}.block_inject_weight.weight"].float())
    )
    gate = bf(2 * bf(torch.sigmoid(bf(logits.float() / HC).float())).float())
    injection = bf(block_out.float().unsqueeze(-2) * gate.float().unsqueeze(-1))
    return bf(streams.float().unflatten(-1, (HC, HIDDEN)) + injection.float()).flatten(
        -2
    )


# ---- MoE ---------------------------------------------------------------------------


def router_logits(hidden: torch.Tensor, w: dict) -> torch.Tensor:
    """The router's bf16 logits [rows, experts] (replicated on the ranks)."""
    return bf(hidden.float() @ w["w.mlp.gate.weight"].float().t())


def routed_experts(hidden: torch.Tensor, w: dict) -> torch.Tensor:
    probs = torch.softmax(router_logits(hidden, w).float(), dim=-1)
    # top-k with ties to the lower expert id
    order = torch.sort(probs, dim=-1, descending=True, stable=True).indices[:, :TOP_K]
    weights = probs.gather(-1, order)
    weights = weights / weights.sum(dim=-1, keepdim=True)
    out = torch.zeros(hidden.shape[0], HIDDEN)
    w13_all, w2_all = w["w.mlp.experts.w13_weight"], w["w.mlp.experts.w2_weight"]
    s13, s2 = w["w.mlp.experts.w13_weight_scale"], w["w.mlp.experts.w2_weight_scale"]
    for row in range(hidden.shape[0]):
        x = hidden[row : row + 1].float()
        for weight, expert in zip(weights[row], order[row].tolist()):
            w13 = w13_all[expert].float() * s13[expert].float()
            w2 = w2_all[expert].float() * s2[expert].float()
            gate, up = bf(x @ w13.t()).float().chunk(2, dim=-1)
            out[row] += weight * bf(bf(F.silu(gate) * up).float() @ w2.t()).float()[0]
    return bf(out)


def shared_expert(hidden: torch.Tensor, w: dict) -> torch.Tensor:
    gate_up = _linear(w, hidden, "w.mlp.shared_expert.gate_up_proj")
    gate, up = gate_up.float().chunk(2, dim=-1)
    return _linear(w, bf(F.silu(gate) * up), "w.mlp.shared_expert.down_proj")


def moe_partial(hidden: torch.Tensor, w: dict) -> torch.Tensor:
    """One rank's partial MoE output: its slice of the routed experts plus its slice
    of the sigmoid-gated shared expert."""
    gate = torch.sigmoid(
        hidden.float() @ w["w.mlp.shared_expert_gate.weight"].float().t()
    )
    return bf(
        routed_experts(hidden, w).float() + gate * shared_expert(hidden, w).float()
    )


# ---- full attention (QSA) ----------------------------------------------------------


def rope_cos_sin(w: dict, positions: torch.Tensor):
    """cos, sin [rows, ROTARY_DIM / 2] of ``positions`` [3, rows] from the layer's
    cos | sin table, rounded to bf16 like the table the attention reads."""
    table = w["w.rotary_emb.cos_sin_cache"]
    axes = w["w.rotary_emb.axis_map"].long()
    half = ROTARY_DIM // 2
    pos = positions.long()[axes].t()  # [rows, half]
    lanes = torch.arange(half).expand_as(pos)
    cos = table[pos, lanes].float()
    sin = table[pos, lanes + half].float()
    return bf(cos), bf(sin)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Neox rotation of the first ROTARY_DIM lanes of the bf16 x [rows, heads, dim],
    one bf16 rounding per operation."""
    half = ROTARY_DIM // 2
    c, s = cos.unsqueeze(1), sin.unsqueeze(1)
    x1, x2 = x[..., :half], x[..., half:ROTARY_DIM]
    return torch.cat([x1 * c - x2 * s, x2 * c + x1 * s, x[..., ROTARY_DIM:]], dim=-1)


def round_e2m1(x: torch.Tensor) -> torch.Tensor:
    """The nearest e2m1 value {0, .5, 1, 1.5, 2, 3, 4, 6} (ties to the even code), |x| <= 6."""
    magnitude = x.abs()
    step = torch.where(magnitude < 2.0, 0.5, torch.where(magnitude < 4.0, 1.0, 2.0))
    return torch.round(magnitude / step) * step * torch.sign(x)


def kv_fp4_round_trip(x: torch.Tensor) -> torch.Tensor:
    """fp4 quantization and back: one e4m3 scale (amax / 6, within [2**-9, 448]) for
    every 16 values of the last axis."""
    blocks = x.float().unflatten(-1, (-1, FP4_BLOCK))
    scale = (blocks.abs().amax(dim=-1, keepdim=True) / FP4_MAX).clamp(
        min=2.0**-9, max=FP8_MAX
    )
    scale = scale.to(torch.float8_e4m3fn).float()
    return bf(
        (round_e2m1((blocks / scale).clamp(-FP4_MAX, FP4_MAX)) * scale).flatten(-2)
    )


def index_query_and_key(mixed: torch.Tensor, w: dict, positions: torch.Tensor):
    """The index queries [rows, INDEX_HEADS, INDEX_DIM] (normed, rotated) and the raw
    index keys [rows, 1, INDEX_DIM] of the step's tokens."""
    rows = mixed.shape[0]
    q_width = INDEX_HEADS * INDEX_DIM
    qk = _linear(w, mixed, "w.indexer.index_qk_proj")
    cos, sin = rope_cos_sin(w, positions)
    q = gemma_rmsnorm(
        qk[:, :q_width].reshape(rows, INDEX_HEADS, INDEX_DIM),
        w["w.indexer.q_layernorm.weight"],
    )
    return apply_rope(q, cos, sin), qk[:, q_width:].reshape(rows, 1, INDEX_DIM)


def store_index_keys(
    w: dict, cache: dict, token_k: torch.Tensor, positions: torch.Tensor
) -> None:
    """Every row's raw index key and rope position enter its pending ring; then every
    planned group (``write_locs`` / ``compress_group_ring_locs``, one entry a row, or a
    compacted list padded with the reserved slot 0) is pooled, normed, rotated at
    its first member's position and stored as a compressed key."""
    rows = token_k.shape[0]
    ring_slots = w[_IDX + "pending_ring_slots"][:rows].long()
    cache["cache.qsa_key_state"][ring_slots] = token_k
    cache["cache.qsa_rope_position"][ring_slots] = positions.long().t()
    write_locs = w[_IDX + "write_locs"].long()
    if not write_locs.numel():
        return
    group = (
        w[_IDX + "compress_group_ring_locs"]
        .long()
        .reshape(-1, RING)[: write_locs.numel()]
    )
    pooled = bf(cache["cache.qsa_key_state"][group].float().mean(dim=1))
    normed = gemma_rmsnorm(pooled, w["w.indexer.k_layernorm.weight"])
    group_cos, group_sin = rope_cos_sin(
        w, cache["cache.qsa_rope_position"][group[:, 0]].t()
    )
    cache["cache.qsa_compressed_k"][write_locs] = apply_rope(
        normed, group_cos, group_sin
    )


def block_scores(w: dict, cache: dict, q_index: torch.Tensor, row: int) -> torch.Tensor:
    """The indexer's score of each of the row's compressed keys (relu of the head
    dots, summed over the heads, over sqrt(INDEX_DIM))."""
    length = int(w[_IDX + "decode_lengths"][row])
    page_table = w[_IDX + "decode_page_table"][row].long()
    blocks = torch.arange(length)
    slots = (
        page_table[blocks // COMPRESSED_PAGE] * COMPRESSED_PAGE
        + blocks % COMPRESSED_PAGE
    )
    keys = cache["cache.qsa_compressed_k"][slots, 0].float()
    return torch.relu(q_index[row].float() @ keys.t()).sum(dim=0) / math.sqrt(INDEX_DIM)


def select_blocks(scores: torch.Tensor) -> torch.Tensor:
    """The top BLOCK_TOPK blocks (ties to the lower block index)."""
    order = torch.sort(scores, descending=True, stable=True).indices
    return order[: min(scores.numel(), BLOCK_TOPK)]


def selected_slots(w: dict, blocks: torch.Tensor, row: int) -> torch.Tensor:
    """The KV slots a row attends to: the tokens of its selected blocks and the
    tokens of its group in progress, within its sequence."""
    sequence_length = int(w[_IDX + "sequence_lengths"][row])
    visible = int(w[_IDX + "decode_logical_positions"][row]) + 1
    tokens = (blocks[:, None] * COMPRESS_RATIO + torch.arange(COMPRESS_RATIO)).reshape(
        -1
    )
    tail = torch.arange(visible // COMPRESS_RATIO * COMPRESS_RATIO, visible)
    tokens = torch.cat([tokens[tokens < sequence_length], tail[tail < sequence_length]])
    sequence = int(w["meta.attn.token_to_batch_idx"][row])
    tokens = tokens[tokens < int(w["meta.attn.sequence_lengths"][sequence])]
    return w["meta.attn.token_slot_table"][sequence, tokens].long()


def attention_partial(
    w: dict, mixed: torch.Tensor, cache: dict, trace: dict
) -> torch.Tensor:
    """One rank's partial attention output (its heads through o_proj, before the
    all-reduce). Updates the rank's caches in place."""
    rows = mixed.shape[0]
    positions = w["in.positions"].long()[:, :rows]
    q_size, kv_size = HEADS * HEAD_DIM, KV_HEADS * HEAD_DIM

    qkv = _linear(w, mixed, "w.qkv_proj")
    # per head the projection holds the query lanes, then the gate lanes; then k, v
    q_gate = qkv[:, : 2 * q_size].reshape(rows, HEADS, 2 * HEAD_DIM)
    q = gemma_rmsnorm(q_gate[..., :HEAD_DIM], w["w.q_norm.weight"])
    gate = q_gate[..., HEAD_DIM:].reshape(rows, q_size)
    k = gemma_rmsnorm(
        qkv[:, 2 * q_size : 2 * q_size + kv_size].reshape(rows, KV_HEADS, HEAD_DIM),
        w["w.k_norm.weight"],
    )
    v = qkv[:, 2 * q_size + kv_size :].reshape(rows, KV_HEADS, HEAD_DIM)
    cos, sin = rope_cos_sin(w, positions)
    q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
    k, v = kv_fp4_round_trip(k), kv_fp4_round_trip(v)

    q_index, token_k = index_query_and_key(mixed, w, positions)
    store_index_keys(w, cache, token_k, positions)
    out_loc = w["meta.out_loc"][:rows].long()
    cache["cache.k_cache"][out_loc] = k
    cache["cache.v_cache"][out_loc] = v

    attended = []
    for row in range(rows):
        scores = block_scores(w, cache, q_index, row)
        blocks = select_blocks(scores)
        trace.setdefault("block_scores", []).append(scores)
        slots = selected_slots(w, blocks, row)
        keys = cache["cache.k_cache"][slots, 0].float()
        values = cache["cache.v_cache"][slots, 0].float()
        probs = torch.softmax((q[row].float() @ keys.t()) * HEAD_DIM**-0.5, dim=-1)
        attended.append(bf(probs @ values).reshape(q_size))
    gated = bf(torch.stack(attended).float() * torch.sigmoid(gate.float()))
    return _linear(w, gated, "w.o_proj")


# ---- linear attention (gated delta rule) -------------------------------------------


def _l2norm(x: torch.Tensor) -> torch.Tensor:
    xf = x.float()
    return xf * torch.rsqrt(xf.pow(2).sum(dim=-1, keepdim=True) + L2_EPS)


def gdn_partial(w: dict, mixed: torch.Tensor, cache: dict) -> torch.Tensor:
    """One rank's partial linear-attention output (its heads through out_proj, before
    the all-reduce). Updates the rank's conv and ssm states in place."""
    rows = mixed.shape[0]
    group = VALUE_HEADS // KEY_HEADS
    key_size, value_size = KEY_HEADS * KEY_DIM, VALUE_HEADS * VALUE_DIM

    # in_proj_qkvz columns: q, k, v, z; in_proj_ba columns: b, a
    qkvz = _linear(w, mixed, "w.linear_attn.in_proj_qkvz")
    ba = _linear(w, mixed, "w.linear_attn.in_proj_ba")
    mixed_qkv, z = qkvz[:, :CONV_DIM], qkvz[:, CONV_DIM:]
    b, a = ba[:, :VALUE_HEADS], ba[:, VALUE_HEADS:]
    taps = w["w.linear_attn.conv1d.weight"].float().reshape(CONV_DIM, CONV_TAPS)
    beta = torch.sigmoid(b.float())
    decay = torch.exp(
        -torch.exp(w["w.linear_attn.A_log"].float())
        * F.softplus(a.float() + w["w.linear_attn.dt_bias"].float())
    )

    core = []
    for row in range(rows):
        slot = int(w["meta.state_idx"][row])
        # causal depthwise conv over the cached window (oldest first) and the new
        # token, then silu; the window moves on by one token
        window = torch.cat(
            [cache["cache.conv_state"][slot].float(), mixed_qkv[row].float()[:, None]],
            dim=-1,
        )
        cache["cache.conv_state"][slot] = bf(window[:, 1:])
        conv = bf(F.silu((window * taps).sum(dim=-1)))
        q, k, v = conv.split([key_size, key_size, value_size])
        q = _l2norm(q.reshape(KEY_HEADS, KEY_DIM)) * KEY_DIM**-0.5
        k = _l2norm(k.reshape(KEY_HEADS, KEY_DIM))
        q, k = q.repeat_interleave(group, dim=0), k.repeat_interleave(group, dim=0)
        v = v.float().reshape(VALUE_HEADS, VALUE_DIM)
        # the gated delta rule on the fp32 state [value head, value dim, key dim]
        state = cache["cache.ssm_state"][slot].float()
        readout = torch.einsum("hdk,hk->hd", state, k)
        delta = beta[row][:, None] * (v - decay[row][:, None] * readout)
        state = decay[row][:, None, None] * state + delta[:, :, None] * k[:, None, :]
        cache["cache.ssm_state"][slot] = state
        core.append(bf(torch.einsum("hdk,hk->hd", state, q)))

    # gated rmsnorm (plain weight) with the sigmoid output gate of z
    core = torch.stack(core).float()
    normed = (
        core
        * torch.rsqrt(core.pow(2).mean(dim=-1, keepdim=True) + EPS)
        * w["w.linear_attn.norm.weight"].float()
    )
    gated = bf(normed * torch.sigmoid(z.float().reshape(rows, VALUE_HEADS, VALUE_DIM)))
    return _linear(w, gated.reshape(rows, value_size), "w.linear_attn.out_proj")


# ---- one decoder layer's step ------------------------------------------------------


def _layer_step(inputs_by_rank, cache_names, mixer, moe=True) -> dict:
    assert len(inputs_by_rank) == TP
    ranks = [{n: t.detach().cpu() for n, t in r.items()} for r in inputs_by_rank]
    caches = [{n: r[n].clone() for n in cache_names} for r in ranks]
    shared = ranks[0]
    streams = shared["in.hidden_states"]
    trace: dict = {}

    mixed, normed = hc_mix(streams, shared, "w.attn_hyper_connection")
    block = all_reduce([mixer(r, mixed, c, trace) for r, c in zip(ranks, caches)])
    streams = hc_combine(block, streams, normed, shared, "w.attn_hyper_connection")

    mixed, normed = hc_mix(streams, shared, "w.mlp_hyper_connection")
    trace["moe_input"] = mixed
    trace["router_logits"] = router_logits(mixed, shared)
    result = {"caches": caches, "trace": trace}
    if not moe:
        return result
    moe_out = all_reduce([moe_partial(mixed, r) for r in ranks])
    out = hc_combine(moe_out, streams, normed, shared, "w.mlp_hyper_connection")
    result["out"] = out
    result["state.residual"] = out
    return result


@torch.no_grad()
def full_layer_step(
    inputs_by_rank: List[Dict[str, torch.Tensor]], moe: bool = True
) -> dict:
    """One decode step of a QSA full-attention decoder layer.

    ``inputs_by_rank``: per rank, the tensors of ``ops.FULL_INPUT_NAMES`` (the cos |
    sin table in fp32 or bf16; the rows are the rows of ``in.hidden_states``).
    Returns ``out`` and ``state.residual`` (bf16 [rows, STREAMS]), ``caches`` (per
    rank, the five caches after the step) and ``trace`` (``block_scores``: per rank
    and row the indexer's scores; ``moe_input``, ``router_logits``). ``moe=False`` stops after the
    router (no ``out``)."""

    def mixer(r, mixed, cache, trace):
        return attention_partial(r, mixed, cache, trace)

    return _layer_step(inputs_by_rank, FULL_CACHES, mixer, moe)


@torch.no_grad()
def linear_layer_step(
    inputs_by_rank: List[Dict[str, torch.Tensor]], moe: bool = True
) -> dict:
    """One decode step of a gated-delta linear-attention decoder layer.

    ``inputs_by_rank``: per rank, the tensors of ``ops.LINEAR_INPUT_NAMES``; the
    states are pools indexed by ``meta.state_idx``. Returns ``out`` and
    ``state.residual``, ``caches`` (per rank, the conv and ssm states after the step)
    and ``trace`` (``moe_input``, ``router_logits``)."""

    def mixer(r, mixed, cache, trace):
        return gdn_partial(r, mixed, cache)

    return _layer_step(inputs_by_rank, LINEAR_CACHES, mixer, moe)


def route_gap(logits: torch.Tensor) -> torch.Tensor:
    """Per row: the gap between the TOP_K-th and the next router logit."""
    top = logits.float().topk(TOP_K + 1, dim=-1).values
    return top[:, TOP_K - 1] - top[:, TOP_K]


def bf16_ulp(x: torch.Tensor) -> torch.Tensor:
    """The spacing of bf16 values at |x| (8 significant bits)."""
    e = torch.floor(torch.log2(x.float().abs().clamp_min(2.0**-126)))
    return torch.pow(2.0, e - 7)
