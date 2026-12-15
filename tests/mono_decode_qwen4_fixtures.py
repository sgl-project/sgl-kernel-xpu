"""Synthetic inputs of the Qwen4 MoE mono decode kernels: seeded random decoder
layers at one tensor-parallel rank's shapes (TP2) and decode steps of 1 to 8 rows
whose caches and attention metadata are laid out as SGLang lays them out.

Weights: the fp8 (e4m3) projections are the model's [N, K] storage handed over as
the framework's transposed [K, N] view, with one float32 scale per output channel
(per expert for the routed experts) in the range of a real checkpoint; norms, the
hyper-connection mixes and the router are bf16; the rotary table is the float32
cos | sin table of the model's RoPE. Tensors that the model replicates on the two
ranks are equal on both; the shards differ.

A full-attention step: every row is a request of its own with a context of a few
thousand tokens (more than the indexer's budget of BLOCK_TOPK compressed blocks, so
the block selection keeps a strict subset), its tokens in KV pages of 64 slots that
the page-aligned allocator hands out in any order (page 0, the padding page, is
never handed out), its pending ring of index keys at ``request * 4``, and the step
metadata SGLang's decode graph writes for it (``qwen_sparse_attn_backend``):

* ``sequence_lengths = L`` (the cached tokens and the one decoded), the decoded
  token at position ``L - 1`` (all three RoPE axes, a text token), its KV slot
  ``out_loc = slots[L - 1]``;
* ``decode_lengths = L // 4`` compressed blocks, ``decode_logical_positions = L - 1``,
  the compressed page table = the KV page of every 64th token;
* ``pending_ring_slots = request * 4 + (L - 1) % 4``; the group of the decoded
  token's ring slots ``compress_group_ring_locs`` (oldest first); ``write_locs`` the
  compressed slot ``slots[L - 1] // 4`` when the step completes a group
  (``L % 4 == 0``), else the inert reserved slot 0. With ``compact_writes`` the
  write plan is the eager one instead: the completed groups first, padded with
  slot 0 and the first row's group;
* the slot and page tables are padded with zeros to the widths the kernels are
  initialised with.

The caches hold random prior content: K / V already through the fp4 round trip as
the model stores them, compressed keys, the ring's raw keys and their positions.

Near ties are removed so that a kernel and the reference cannot pick differently
by rounding: the compressed keys a row scores are rescaled (the indexer score is
positively homogeneous in a key) so that the selected blocks score at least 1.2 x
and the others at most 0.8 x a cut (the step's own new compressed key is not
touched: the cut is placed away from it), and the router's weight is nudged so that
every row's 8th and 9th router logits are at least ROUTE_MARGIN apart. The margin is
not a few bf16 steps of the logit: the router's input is the streams after the
attention (or linear-attention) block, and a kernel that rounds that block a little
differently (other fp8 activation codes, other bf16 intermediates) moves the gap.
Without the fp8 activation quant in that block at all (a larger change than a
kernel's rounding) the gap moved by up to about 0.08 on these cases; the margin is
three times that, and with a few bf16 steps the kernels picked another 8th expert.
The router weight of a step is therefore part of the step (``w.mlp.gate.weight``).

A linear-attention step: every row is a request with its own conv / ssm state slot
of a pool (random slots, random prior states).

No pytest here; everything is CPU torch and deterministic for a seed."""

import hashlib
from typing import Dict, List, Optional, Sequence

import mono_decode_qwen4_reference as ref
import torch

# the token-slot table stride the cases use (a context of up to 4096 tokens and the
# one decoded) and the compressed page-table width that covers it
SLOT_WIDTH = 4097
PAGE_TABLE_WIDTH = -(-SLOT_WIDTH // ref.FULL_PAGE)
# the contexts of the rows: above BLOCK_TOPK groups, below SLOT_WIDTH
CONTEXT_RANGE = (2304, 3328)
# requests of the pool (request 0 is never allocated)
MAX_REQUESTS = 24
# linear-attention state slots of the pool
STATE_SLOTS = 12
# margins against ties
BLOCK_CUT_HIGH, BLOCK_CUT_LOW = 1.2, 0.8
ROUTE_MARGIN = 0.25
# the block-inject logit of the shared stream component
INJECT_LOGIT = -12.0

_REPLICATED_COMMON = (
    "w.mlp.gate.weight",
    "w.mlp.shared_expert_gate.weight",
    "w.attn_hyper_connection.",
    "w.mlp_hyper_connection.",
)
_REPLICATED_FULL = _REPLICATED_COMMON + (
    "w.attn.k_scale",
    "w.attn.v_scale",
    "w.q_norm.",
    "w.k_norm.",
    "w.indexer.",
    "w.rotary_emb.",
)
_REPLICATED_LINEAR = _REPLICATED_COMMON + ("w.linear_attn.norm.",)


def _generator(seed: int, *key) -> torch.Generator:
    digest = hashlib.sha256(repr((seed,) + key).encode()).digest()
    return torch.Generator().manual_seed(
        int.from_bytes(digest[:8], "little") & ((1 << 63) - 1)
    )


def _uniform(gen, shape, lo, hi) -> torch.Tensor:
    return torch.rand(shape, generator=gen) * (hi - lo) + lo


def _normal(gen, shape, mean=0.0, std=1.0) -> torch.Tensor:
    return torch.randn(shape, generator=gen) * std + mean


# the e4m3 codes of 256 equally likely Gaussian quantiles (std 1 / 4.5 of the
# e4m3 maximum, the spread of a per-channel quantized checkpoint): drawing an index
# draws a Gaussian-like fp8 weight, fast enough for the 400 MB of routed experts
_FP8_CODES = (
    (
        torch.erfinv(torch.linspace(-1, 1, 258)[1:-1].double())
        * (2**0.5)
        * (ref.FP8_MAX / 4.5)
    )
    .clamp(-ref.FP8_MAX, ref.FP8_MAX)
    .float()
    .to(torch.float8_e4m3fn)
    .view(torch.uint8)
)


def _fp8(gen, shape) -> torch.Tensor:
    index = torch.randint(0, 256, shape, generator=gen, dtype=torch.int64)
    return _FP8_CODES[index].view(torch.float8_e4m3fn)


def _log_uniform(gen, shape, lo, hi) -> torch.Tensor:
    return torch.exp(
        _uniform(
            gen, shape, float(torch.tensor(lo).log()), float(torch.tensor(hi).log())
        )
    )


def _projection(gen, n: int, k: int, scale_range=(1.2e-4, 1.2e-3)):
    """An fp8 projection: the [N, K] storage as its [K, N] view and the [N, 1] scale."""
    storage = _fp8(gen, (n, k))
    return storage.t(), _log_uniform(gen, (n, 1), *scale_range)


def _bf16(gen, shape, mean=0.0, std=1.0) -> torch.Tensor:
    return _normal(gen, shape, mean, std).to(torch.bfloat16)


def stream_mean() -> torch.Tensor:
    """The component every case's streams share (a model's residual streams carry
    one), float32 [STREAMS]."""
    return _normal(_generator(0, "stream mean"), (ref.STREAMS,), std=0.03)


def _inject_weight(gen, norm_weight: torch.Tensor) -> torch.Tensor:
    """A block-inject weight whose logits are about INJECT_LOGIT on streams along
    the shared component, so that a block adds a small update to the streams, as
    in a trained model (the gate is 2 sigmoid(logit / 4))."""
    weight = _normal(gen, (ref.HC, ref.STREAMS), std=0.04)
    direction = ref.hc_norm(stream_mean().to(torch.bfloat16)[None], norm_weight)[
        0
    ].float()
    weight += INJECT_LOGIT * direction / direction.dot(direction)
    return weight.to(torch.bfloat16)


def _common_weights(w: dict, make) -> None:
    """MoE and hyper-connection weights (both layer kinds)."""
    w["w.mlp.experts.w13_weight"] = make(
        "w13", lambda g: _fp8(g, (ref.NUM_EXPERTS, 2 * ref.EXPERT_INTER, ref.HIDDEN))
    )
    w["w.mlp.experts.w2_weight"] = make(
        "w2", lambda g: _fp8(g, (ref.NUM_EXPERTS, ref.HIDDEN, ref.EXPERT_INTER))
    )
    w["w.mlp.experts.w13_weight_scale"] = make(
        "s13", lambda g: _log_uniform(g, (ref.NUM_EXPERTS,), 2e-4, 5e-4)
    )
    w["w.mlp.experts.w2_weight_scale"] = make(
        "s2", lambda g: _log_uniform(g, (ref.NUM_EXPERTS,), 1.5e-4, 4e-4)
    )
    w["w.mlp.gate.weight"] = make(
        "w.mlp.gate.weight",
        lambda g: _bf16(g, (ref.NUM_EXPERTS, ref.HIDDEN), std=0.045),
    )
    gu, gu_s = make(
        "sgu",
        lambda g: _projection(g, 2 * ref.SHARED_INTER, ref.HIDDEN, (1.2e-4, 6e-4)),
    )
    dn, dn_s = make(
        "sdn", lambda g: _projection(g, ref.HIDDEN, ref.SHARED_INTER, (6e-5, 4e-4))
    )
    (
        w["w.mlp.shared_expert.gate_up_proj.weight"],
        w["w.mlp.shared_expert.gate_up_proj.weight_scale"],
    ) = (gu, gu_s)
    (
        w["w.mlp.shared_expert.down_proj.weight"],
        w["w.mlp.shared_expert.down_proj.weight_scale"],
    ) = (dn, dn_s)
    w["w.mlp.shared_expert_gate.weight"] = make(
        "w.mlp.shared_expert_gate.weight",
        lambda g: _bf16(g, (1, ref.HIDDEN), std=0.015),
    )
    for prefix in ("w.attn_hyper_connection", "w.mlp_hyper_connection"):
        w[f"{prefix}.hc_norm.weight"] = make(
            f"{prefix}.hc_norm", lambda g: _bf16(g, (ref.STREAMS,), mean=-0.35, std=0.3)
        )
        w[f"{prefix}.input_mix_weight_down.weight"] = make(
            f"{prefix}.down",
            lambda g: _bf16(g, (ref.HC_LOWRANK, ref.STREAMS), std=0.08),
        )
        w[f"{prefix}.input_mix_weight_up.weight"] = make(
            f"{prefix}.up", lambda g: _bf16(g, (ref.STREAMS, ref.HC_LOWRANK), std=0.1)
        )
        w[f"{prefix}.block_inject_weight.weight"] = make(
            f"{prefix}.inject",
            lambda g: _inject_weight(g, w[f"{prefix}.hc_norm.weight"]),
        )


def _maker(seed: int, rank: int, replicated: Sequence[str]):
    def make(name, fn):
        shared = any(name.startswith(p) for p in replicated)
        return fn(_generator(seed, name) if shared else _generator(seed, name, rank))

    return make


def full_weights(rank: int, seed: int = 0) -> Dict[str, torch.Tensor]:
    """The ``w.`` inputs of a QSA full-attention layer's rank (CPU)."""
    make = _maker(seed, rank, _REPLICATED_FULL)
    w: Dict[str, torch.Tensor] = {}
    q_rows = (2 * ref.HEADS + 2 * ref.KV_HEADS) * ref.HEAD_DIM
    w["w.qkv_proj.weight"], w["w.qkv_proj.weight_scale"] = make(
        "qkv", lambda g: _projection(g, q_rows, ref.HIDDEN)
    )
    w["w.o_proj.weight"], w["w.o_proj.weight_scale"] = make(
        "o", lambda g: _projection(g, ref.HIDDEN, ref.HEADS * ref.HEAD_DIM)
    )
    w["w.attn.k_scale"] = torch.tensor(1.0)
    w["w.attn.v_scale"] = torch.tensor(1.0)
    _common_weights(w, make)
    w["w.q_norm.weight"] = make(
        "w.q_norm.weight", lambda g: _bf16(g, (ref.HEAD_DIM,), mean=0.3, std=0.1)
    )
    w["w.k_norm.weight"] = make(
        "w.k_norm.weight", lambda g: _bf16(g, (ref.HEAD_DIM,), mean=0.3, std=0.2)
    )
    idx_rows = (ref.INDEX_HEADS + 1) * ref.INDEX_DIM
    w["w.indexer.index_qk_proj.weight"], w["w.indexer.index_qk_proj.weight_scale"] = (
        make("w.indexer.index_qk_proj", lambda g: _projection(g, idx_rows, ref.HIDDEN))
    )
    w["w.indexer.q_layernorm.weight"] = make(
        "w.indexer.q_layernorm", lambda g: _bf16(g, (ref.INDEX_DIM,), mean=0.1, std=0.2)
    )
    w["w.indexer.k_layernorm.weight"] = make(
        "w.indexer.k_layernorm", lambda g: _bf16(g, (ref.INDEX_DIM,), mean=0.1, std=0.2)
    )
    w["w.rotary_emb.cos_sin_cache"] = ref.rope_table(SLOT_WIDTH)
    w["w.rotary_emb.axis_map"] = ref.mrope_axes()
    for name in (
        "w.q_norm",
        "w.k_norm",
        "w.indexer.q_layernorm",
        "w.indexer.k_layernorm",
    ):
        # the gemma form (1 + weight) the model keeps next to the weight
        w[f"{name}.gemma_weight"] = (1.0 + w[f"{name}.weight"].float()).to(
            torch.bfloat16
        )
    return w


def linear_weights(rank: int, seed: int = 0) -> Dict[str, torch.Tensor]:
    """The ``w.`` inputs of a gated-delta linear-attention layer's rank (CPU)."""
    make = _maker(seed, rank, _REPLICATED_LINEAR)
    w: Dict[str, torch.Tensor] = {}
    w["w.linear_attn.dt_bias"] = make(
        "dt", lambda g: _uniform(g, (ref.VALUE_HEADS,), -6.0, 3.0).to(torch.bfloat16)
    )
    w["w.linear_attn.A_log"] = make(
        "a_log", lambda g: _uniform(g, (ref.VALUE_HEADS,), -2.7, 2.7)
    )
    w["w.linear_attn.conv1d.weight"] = make(
        "conv", lambda g: _bf16(g, (ref.CONV_DIM, 1, ref.CONV_TAPS), std=0.1)
    )
    qkvz_rows = ref.CONV_DIM + ref.VALUE_HEADS * ref.VALUE_DIM
    (
        w["w.linear_attn.in_proj_qkvz.weight"],
        w["w.linear_attn.in_proj_qkvz.weight_scale"],
    ) = make("qkvz", lambda g: _projection(g, qkvz_rows, ref.HIDDEN))
    w["w.linear_attn.in_proj_ba.weight"], w["w.linear_attn.in_proj_ba.weight_scale"] = (
        make("ba", lambda g: _projection(g, 2 * ref.VALUE_HEADS, ref.HIDDEN))
    )
    w["w.linear_attn.norm.weight"] = make(
        "w.linear_attn.norm.weight",
        lambda g: _bf16(g, (ref.VALUE_DIM,), mean=1.0, std=0.03),
    )
    w["w.linear_attn.out_proj.weight"], w["w.linear_attn.out_proj.weight_scale"] = make(
        "out",
        lambda g: _projection(
            g, ref.HIDDEN, ref.VALUE_HEADS * ref.VALUE_DIM, (2e-5, 3e-4)
        ),
    )
    _common_weights(w, make)
    return w


def _streams(gen, rows: int) -> torch.Tensor:
    """The hyper-connection streams a layer reads [rows, STREAMS]: the shared
    component and a row's own part."""
    return (stream_mean() + _normal(gen, (rows, ref.STREAMS), std=0.02)).to(
        torch.bfloat16
    )


def _positions(lengths: Sequence[int]) -> torch.Tensor:
    """The decoded tokens' positions on the three RoPE axes, int64 [3, rows]."""
    return (
        torch.tensor([length - 1 for length in lengths], dtype=torch.int64)
        .expand(3, -1)
        .contiguous()
    )


def _lengths(gen, rows: int, boundary: Optional[Sequence[bool]]) -> List[int]:
    """Contexts in CONTEXT_RANGE; row r completes a compression group when
    ``boundary[r]`` (default: every other row from the first)."""
    if boundary is None:
        boundary = [r % 2 == 0 for r in range(rows)]
    lengths = []
    for r in range(rows):
        length = int(torch.randint(*CONTEXT_RANGE, (1,), generator=gen))
        rest = length % ref.COMPRESS_RATIO
        if boundary[r]:
            length -= rest
        elif rest == 0:
            length += 1 + int(
                torch.randint(0, ref.COMPRESS_RATIO - 1, (1,), generator=gen)
            )
        lengths.append(length)
    return lengths


def _merged(weights: dict, step: dict) -> dict:
    return {**weights, **step}


def _tune_router(
    step_by_rank: List[dict], weights_by_rank: List[dict], layer_step
) -> None:
    """Nudges the (replicated) router weight until every row's 8th and 9th router
    logits are at least ROUTE_MARGIN apart (in float32, before the
    bf16 rounding of the logits). The router input does not depend on the router
    weight: one pass of the layer up to the router gives it."""
    res = layer_step(
        [_merged(w, s) for w, s in zip(weights_by_rank, step_by_rank)], moe=False
    )
    mixed = res["trace"]["moe_input"].float()
    gate = weights_by_rank[0]["w.mlp.gate.weight"].clone()
    for _ in range(64):
        logits = mixed @ gate.float().t()
        top = logits.topk(ref.TOP_K + 1, dim=-1)
        gap = top.values[:, ref.TOP_K - 1] - top.values[:, ref.TOP_K]
        bad = torch.nonzero(gap < ROUTE_MARGIN).flatten().tolist()
        if not bad:
            for step in step_by_rank:
                step["w.mlp.gate.weight"] = gate.clone()
            return
        for row in bad:
            # lower every expert outside the row's top 8 that is within the margin of
            # the 8th (the change reaches the other rows' logits only through their
            # small correlation with this row)
            x = mixed[row]
            floor = float(top.values[row, ref.TOP_K - 1]) - ROUTE_MARGIN
            rest = logits[row].clone()
            rest[top.indices[row, : ref.TOP_K]] = -float("inf")
            for expert in torch.nonzero(rest > floor).flatten().tolist():
                shift = (
                    float(rest[expert]) - floor + 2 * float(ref.bf16_ulp(rest[expert]))
                )
                gate[expert] = (gate[expert].float() - shift * x / x.dot(x)).to(
                    torch.bfloat16
                )
    raise RuntimeError("could not separate the router's 8th and 9th experts")


# ---- full attention ----------------------------------------------------------------


def _scores_after_store(step_by_rank, weights_by_rank, rows):
    """Per row the indexer's block scores as the step computes them (after its
    ring and compressed-key stores), and the step's index queries."""
    w = _merged(weights_by_rank[0], step_by_rank[0])
    mixed, _ = ref.hc_mix(w["in.hidden_states"], w, "w.attn_hyper_connection")
    positions = w["in.positions"].long()
    q_index, token_k = ref.index_query_and_key(mixed, w, positions)
    cache = {n: w[n].clone() for n in ref.FULL_CACHES}
    ref.store_index_keys(w, cache, token_k, positions)
    return q_index, cache, [ref.block_scores(w, cache, q_index, r) for r in range(rows)]


def _separate_blocks(
    gen, step_by_rank, weights_by_rank, rows: int, lengths: Sequence[int]
) -> None:
    """Rescales the compressed keys the rows score so that the selected blocks and
    the others are BLOCK_CUT_HIGH / BLOCK_CUT_LOW apart around a cut."""
    w = _merged(weights_by_rank[0], step_by_rank[0])
    compressed = step_by_rank[0]["cache.qsa_compressed_k"]
    q_index, _, scores = _scores_after_store(step_by_rank, weights_by_rank, rows)
    for row in range(rows):
        length = int(w["meta.attn.indexer_metadata.decode_lengths"][row])
        page_table = w["meta.attn.indexer_metadata.decode_page_table"][row].long()
        blocks = torch.arange(length)
        slots = (
            page_table[blocks // ref.COMPRESSED_PAGE] * ref.COMPRESSED_PAGE
            + blocks % ref.COMPRESSED_PAGE
        )
        fixed = (
            length - 1 if lengths[row] % ref.COMPRESS_RATIO == 0 else None
        )  # written by the step
        q = q_index[row].float()
        s = scores[row].clone()
        free = [b for b in range(length) if b != fixed]
        # keys that score (almost) nothing are redrawn until they score
        floor = 0.05 * float(s[free].median())
        for b in free:
            for attempt in range(64):
                if float(s[b]) > floor:
                    break
                key = _bf16(gen, (ref.INDEX_DIM,), std=1.1)
                if attempt % 2:
                    key = -key
                compressed[slots[b], 0] = key
                s[b] = torch.relu(q @ key.float()).sum() / ref.INDEX_DIM**0.5
            else:
                raise RuntimeError("could not draw a scoring compressed key")
        if fixed is not None and float(s[fixed]) > 0:
            cut = (
                float(s[fixed]) / 2
            )  # the step's own block scores 2 x the cut: selected
            high = ref.BLOCK_TOPK - 1
        else:
            cut = float(s[free].median())
            high = ref.BLOCK_TOPK
        order = torch.randperm(len(free), generator=gen).tolist()
        for i, j in enumerate(order):
            b = free[j]
            lo, hi = (
                (BLOCK_CUT_HIGH + 0.05, 2.0)
                if i < high
                else (0.1, BLOCK_CUT_LOW - 0.05)
            )
            target = cut * float(_uniform(gen, (1,), lo, hi))
            key = compressed[slots[b], 0].float() * (target / float(s[b]))
            compressed[slots[b], 0] = key.to(torch.bfloat16)
    step_by_rank[1]["cache.qsa_compressed_k"] = compressed.clone()


def check_block_margins(inputs_by_rank: List[dict]) -> List[float]:
    """Per row the relative gap between the BLOCK_TOPK-th and the next block score
    (inf when the row has at most BLOCK_TOPK blocks)."""
    res = ref.full_layer_step(inputs_by_rank, moe=False)
    rows = inputs_by_rank[0]["in.hidden_states"].shape[0]
    gaps = []
    for s in res["trace"]["block_scores"][:rows]:
        if s.numel() <= ref.BLOCK_TOPK:
            gaps.append(float("inf"))
            continue
        top = s.sort(descending=True).values
        k = ref.BLOCK_TOPK
        gaps.append(float((top[k - 1] - top[k]) / top[k - 1]))
    return gaps


def full_step(
    rows: int,
    seed: int,
    weights_by_rank: List[dict],
    boundary: Optional[Sequence[bool]] = None,
    compact_writes: bool = False,
) -> List[Dict[str, torch.Tensor]]:
    """The step inputs (``in.``, ``state.``, ``cache.``, ``meta.`` and the step's
    router weight) of a QSA full-attention layer, one dict a rank (CPU)."""
    gen = _generator(seed, "full step", rows, tuple(boundary or ()), compact_writes)
    lengths = _lengths(gen, rows, boundary)
    requests = (torch.randperm(MAX_REQUESTS - 1, generator=gen)[:rows] + 1).tolist()
    pages_of = [-(-length // ref.FULL_PAGE) for length in lengths]
    pool_pages = 1 + sum(pages_of) + 8
    free_pages = (torch.randperm(pool_pages - 1, generator=gen) + 1).tolist()
    slots = torch.zeros(rows, SLOT_WIDTH, dtype=torch.int32)
    page_table = torch.zeros(rows, PAGE_TABLE_WIDTH, dtype=torch.int32)
    for r, length in enumerate(lengths):
        pages = torch.tensor(
            [free_pages.pop() for _ in range(pages_of[r])], dtype=torch.int64
        )
        tokens = torch.arange(length)
        slots[r, :length] = (
            pages[tokens // ref.FULL_PAGE] * ref.FULL_PAGE + tokens % ref.FULL_PAGE
        ).to(torch.int32)
        page_table[r, : pages_of[r]] = pages.to(torch.int32)
    current = torch.tensor(lengths, dtype=torch.int64) - 1
    req = torch.tensor(requests, dtype=torch.int64)
    out_loc = slots[torch.arange(rows), current].to(torch.int64)
    ring_slots = req * ref.RING + current % ref.RING
    members = (
        current[:, None] - torch.arange(ref.COMPRESS_RATIO - 1, -1, -1)
    ).clamp_min(0)
    group_locs = req[:, None] * ref.RING + members % ref.RING
    boundary_rows = torch.tensor(
        [length % ref.COMPRESS_RATIO == 0 for length in lengths]
    )
    write_locs = torch.where(boundary_rows, out_loc // ref.COMPRESS_RATIO, 0).to(
        torch.int32
    )
    if compact_writes:
        # the eager write plan: the groups completed this step first, then padding
        # entries (slot 0, the first row's group ending at position 3)
        done = torch.nonzero(boundary_rows).flatten()
        pad = rows - done.numel()
        pad_group = req[0] * ref.RING + torch.arange(ref.COMPRESS_RATIO)
        write_locs = torch.cat([write_locs[done], torch.zeros(pad, dtype=torch.int32)])
        group_locs = torch.cat([group_locs[done], pad_group.expand(pad, -1)])

    lengths_t = torch.tensor(lengths, dtype=torch.int32)
    rows_t = torch.arange(rows, dtype=torch.int32)
    meta = {
        "meta.attn.sequence_lengths": lengths_t,
        "meta.attn.token_to_batch_idx": rows_t,
        "meta.attn.token_slot_table": slots,
        "meta.attn.indexer_metadata.sequence_lengths": lengths_t.clone(),
        "meta.attn.indexer_metadata.token_to_batch_idx": rows_t.clone(),
        "meta.attn.indexer_metadata.token_slot_table": slots,
        "meta.attn.indexer_metadata.out_cache_loc": out_loc,
        "meta.attn.indexer_metadata.req_pool_indices": req,
        "meta.attn.indexer_metadata.write_locs": write_locs.contiguous(),
        # not read by the kernels
        "meta.attn.indexer_metadata.compress_group_positions": torch.zeros(
            1, dtype=torch.int64
        ),
        "meta.attn.indexer_metadata.compress_sequence_ids": torch.zeros(
            1, dtype=torch.int64
        ),
        "meta.attn.indexer_metadata.decode_page_table": page_table,
        "meta.attn.indexer_metadata.decode_lengths": (
            lengths_t // ref.COMPRESS_RATIO
        ).to(torch.int32),
        "meta.attn.indexer_metadata.decode_logical_positions": current.to(torch.int32),
        "meta.attn.indexer_metadata.pending_ring_slots": ring_slots,
        "meta.attn.indexer_metadata.compress_group_ring_locs": group_locs.contiguous(),
        "meta.attn.row_req_pool_indices": req.clone(),
        "meta.token_table": slots,
        "meta.seq_lens": lengths_t.to(torch.int64),
        "meta.out_loc": out_loc.clone(),
    }

    kv_slots = pool_pages * ref.FULL_PAGE
    ring_rows = (MAX_REQUESTS + 1) * ref.RING
    # the ring's raw keys and their positions: the members of a request's group in
    # progress hold its earlier tokens, the others the previous group's
    rope_position = torch.randint(
        0, SLOT_WIDTH, (ring_rows, 3), generator=gen, dtype=torch.int64
    )
    for r in range(rows):
        start = int(current[r]) // ref.COMPRESS_RATIO * ref.COMPRESS_RATIO
        for j in range(ref.RING):
            position = (
                start + j
                if start + j < int(current[r])
                else max(start + j - ref.RING, 0)
            )
            rope_position[int(req[r]) * ref.RING + j] = position
    shared = {
        "in.positions": _positions(lengths),
        "cache.qsa_key_state": _bf16(gen, (ring_rows, 1, ref.INDEX_DIM), std=1.0),
        "cache.qsa_rope_position": rope_position,
        "cache.qsa_compressed_k": _bf16(
            gen, (kv_slots // ref.COMPRESS_RATIO, 1, ref.INDEX_DIM), std=1.1
        ),
    }
    streams = _streams(gen, rows)
    step_by_rank = []
    for rank in range(ref.TP):
        g = _generator(seed, "full kv", rows, rank)
        step = {n: t.clone() for n, t in shared.items()}
        step.update(meta)
        step["in.hidden_states"] = streams
        step["state.residual"] = streams.clone()
        step["cache.k_cache"] = ref.kv_fp4_round_trip(
            _normal(g, (kv_slots, ref.KV_HEADS, ref.HEAD_DIM), std=1.3)
        )
        step["cache.v_cache"] = ref.kv_fp4_round_trip(
            _normal(g, (kv_slots, ref.KV_HEADS, ref.HEAD_DIM), std=0.6)
        )
        step_by_rank.append(step)
    _separate_blocks(gen, step_by_rank, weights_by_rank, rows, lengths)
    _tune_router(step_by_rank, weights_by_rank, ref.full_layer_step)
    return step_by_rank


# ---- linear attention --------------------------------------------------------------


def linear_step(
    rows: int, seed: int, weights_by_rank: List[dict]
) -> List[Dict[str, torch.Tensor]]:
    """The step inputs of a gated-delta linear-attention layer, one dict a rank (CPU)."""
    gen = _generator(seed, "linear step", rows)
    lengths = _lengths(gen, rows, None)
    state_idx = (torch.randperm(STATE_SLOTS - 1, generator=gen)[:rows] + 1).to(
        torch.int32
    )
    streams = _streams(gen, rows)
    step_by_rank = []
    for rank in range(ref.TP):
        g = _generator(seed, "linear states", rows, rank)
        step_by_rank.append(
            {
                "in.hidden_states": streams,
                "in.positions": _positions(lengths),
                "state.residual": streams.clone(),
                "cache.conv_state": _bf16(
                    g, (STATE_SLOTS, ref.CONV_DIM, ref.CONV_TAPS - 1), std=1.0
                ),
                "cache.ssm_state": _normal(
                    g,
                    (STATE_SLOTS, ref.VALUE_HEADS, ref.VALUE_DIM, ref.KEY_DIM),
                    std=0.005,
                ),
                "meta.state_idx": state_idx,
            }
        )
    _tune_router(step_by_rank, weights_by_rank, ref.linear_layer_step)
    return step_by_rank


def inputs(weights_by_rank: List[dict], step_by_rank: List[dict]) -> List[dict]:
    """Per rank the kernel's named inputs (weights and step)."""
    return [_merged(w, s) for w, s in zip(weights_by_rank, step_by_rank)]


# ---- views of a step ---------------------------------------------------------------

_ROW_META = (
    "meta.attn.sequence_lengths",
    "meta.attn.token_slot_table",
    "meta.attn.indexer_metadata.sequence_lengths",
    "meta.attn.indexer_metadata.token_slot_table",
    "meta.attn.indexer_metadata.out_cache_loc",
    "meta.attn.indexer_metadata.req_pool_indices",
    "meta.attn.indexer_metadata.write_locs",
    "meta.attn.indexer_metadata.decode_page_table",
    "meta.attn.indexer_metadata.decode_lengths",
    "meta.attn.indexer_metadata.decode_logical_positions",
    "meta.attn.indexer_metadata.pending_ring_slots",
    "meta.attn.indexer_metadata.compress_group_ring_locs",
    "meta.attn.row_req_pool_indices",
    "meta.token_table",
    "meta.seq_lens",
    "meta.out_loc",
    "meta.state_idx",
)


def _per_row_write_plan(step: dict) -> bool:
    """Whether a full-attention step's write plan has one entry per row (the
    decode graph's layout) rather than the eager, compacted one."""
    lengths = step["meta.attn.sequence_lengths"].long()
    out_loc = step["meta.attn.indexer_metadata.out_cache_loc"].long()
    want = torch.where(
        lengths % ref.COMPRESS_RATIO == 0, out_loc // ref.COMPRESS_RATIO, 0
    )
    return torch.equal(step["meta.attn.indexer_metadata.write_locs"].long(), want)


def row_of(step: dict, row: int) -> dict:
    """Row ``row`` of a step as a one-row step of its own, with the same caches or
    state pools (whole) and the same router weight. A full-attention step needs the
    per-row write plan."""
    one = dict(step)
    one["in.hidden_states"] = step["in.hidden_states"][row : row + 1].clone()
    one["state.residual"] = step["state.residual"][row : row + 1].clone()
    one["in.positions"] = step["in.positions"][:, row : row + 1].contiguous()
    if "meta.attn.sequence_lengths" in step and not _per_row_write_plan(step):
        raise ValueError("the step's write plan is the compacted one")
    for name in _ROW_META:
        if name in step:
            one[name] = step[name][row : row + 1].clone()
    for name in (
        "meta.attn.token_to_batch_idx",
        "meta.attn.indexer_metadata.token_to_batch_idx",
    ):
        if name in step:
            one[name] = torch.zeros(1, dtype=step[name].dtype)
    return one


def written_slots(step: dict) -> Dict[str, torch.Tensor]:
    """Per cache (or state pool) the rows of its first dimension the step writes:
    the decoded tokens' K / V slots, their ring slots (raw index key and its
    positions), the compressed slots of the groups the step completes (the reserved
    slot 0 that padding entries write is not among them) and the linear-attention
    state slots."""
    if "meta.state_idx" in step:
        idx = step["meta.state_idx"].long()
        return {"cache.conv_state": idx, "cache.ssm_state": idx}
    out_loc = step["meta.attn.indexer_metadata.out_cache_loc"].long()
    ring = step["meta.attn.indexer_metadata.pending_ring_slots"].long()
    writes = step["meta.attn.indexer_metadata.write_locs"].long()
    return {
        "cache.k_cache": out_loc,
        "cache.v_cache": out_loc,
        "cache.qsa_key_state": ring,
        "cache.qsa_rope_position": ring,
        "cache.qsa_compressed_k": torch.unique(writes[writes != 0]),
    }
