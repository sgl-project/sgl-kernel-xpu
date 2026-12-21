"""Tests for sgl_kernel.fused_moe_lora (per-expert MoE LoRA delta, in place).

The reference mirrors sglang's Triton fused_moe_lora: fp32 GEMMs, h rounded to the output dtype
after the shrink, the delta rounded to the output dtype before an fp32 add into the output.
"""

import sys
from typing import List, Optional

import pytest
import torch
from sgl_kernel import fused_moe_lora

if not torch.xpu.is_available():
    pytest.skip(
        reason="fused_moe_lora requires an XPU device.", allow_module_level=True
    )

DEVICE = "xpu"
BLOCK = 64  # alignment block size (sglang's moe_lora_align_block_size)


def _tolerances(dtype: torch.dtype):
    if dtype == torch.float16:
        return 1e-2, 1e-2
    return 2e-2, 2e-2


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------


def _align(
    topk_ids: torch.Tensor,
    token_lora: torch.Tensor,
    max_loras: int,
    num_experts: int,
):
    """CPU port of sglang's _naive_moe_lora_align_block_size (lora_moe_runners.py).

    token_lora[t] is the adapter of token t (-1 = no adapter). Every adapter is listed, so the
    kernel itself must skip disabled adapters and lora_ids == -1. Returns sorted_token_ids
    (max_loras, EM), expert_ids (max_loras, EM // 64), num_tokens_post_padded (max_loras,).
    """
    M, top_k = topk_ids.shape
    num_valid = M * top_k
    em = topk_ids.numel() + num_experts * (BLOCK - 1)
    em = (em + BLOCK - 1) // BLOCK * BLOCK
    num_blocks = em // BLOCK
    sorted_ids = torch.full((max_loras, em), num_valid, dtype=torch.int32)
    expert_ids = torch.full((max_loras, num_blocks), -1, dtype=torch.int32)
    ntpp = torch.zeros(max_loras, dtype=torch.int32)
    ids = topk_ids.cpu().tolist()
    lora = token_lora.cpu().tolist()
    for l in range(max_loras):
        pairs = sorted(
            (ids[t][k], t * top_k + k)
            for t in range(M)
            if lora[t] == l
            for k in range(top_k)
        )
        pos = blk = i = 0
        while i < len(pairs):
            e = pairs[i][0]
            start = pos
            while i < len(pairs) and pairs[i][0] == e:
                sorted_ids[l, pos] = pairs[i][1]
                pos += 1
                i += 1
            padded = (pos - start + BLOCK - 1) // BLOCK * BLOCK
            for b in range(padded // BLOCK):
                expert_ids[l, blk + b] = e
            blk += padded // BLOCK
            pos = start + padded
        ntpp[l] = pos
    return sorted_ids.to(DEVICE), expert_ids.to(DEVICE), ntpp.to(DEVICE)


def _make_weights(
    *,
    launch: str,
    dtype: torch.dtype,
    rank: int,
    K: int,
    N: int,
    num_experts: int,
    max_loras: int,
    init: str = "randn",
    shared_outer: bool = False,
    misaligned_weights: bool = False,
):
    """LoRA weights laid out like sglang's memory pool: the gate/up slices are views into one
    fused buffer. ``init="rand"`` uses the unscaled value range of sglang's kernel test.
    ``shared_outer`` expands the outer weight (A for gate_up, B for down) with expert stride 0.
    ``misaligned_weights`` adds one column so no matrix is aligned for a 2D block load.
    """
    num_slices = 2 if launch == "gate_up" else 1
    a_experts = 1 if shared_outer and launch == "gate_up" else num_experts
    b_experts = 1 if shared_outer and launch == "down" else num_experts
    pad = 1 if misaligned_weights else 0

    def make(experts, rows, cols, fan_in):
        t = (torch.randn if init == "randn" else torch.rand)(
            max_loras,
            experts,
            num_slices * rows,
            cols + pad,
            dtype=dtype,
            device=DEVICE,
        )
        if init == "randn":
            t = t / fan_in**0.5
        t = t[..., pad:]  # slice after scaling so the offset view is what the op sees
        if experts != num_experts:
            t = t.expand(-1, num_experts, -1, -1)
        return [t[:, :, s * rows : (s + 1) * rows] for s in range(num_slices)]

    return make(a_experts, rank, K, K), make(b_experts, N, rank, rank)


def _make_routing(
    *,
    M: int,
    top_k: int,
    num_experts: int,
    max_loras: int,
    drop: float = 0.0,
    group_rows: Optional[int] = None,
):
    """topk_ids / topk_weights (M, top_k) and token_lora (M,).

    Default: random experts, adapters mixed with "no adapter" (-1). ``drop`` marks routes as
    dropped (expert -1, as with expert parallelism). ``group_rows`` gives adapter 0 / expert 1
    exactly that many routes (every fill level of a 64-row block) and adapter 1 the rest.
    """
    if M == 0:
        ids = torch.empty(0, top_k, dtype=torch.int32)
    else:
        ids = torch.stack([torch.randperm(num_experts)[:top_k] for _ in range(M)])
        ids = ids.to(torch.int32)
    if drop > 0:
        ids[torch.rand(ids.shape) < drop] = -1
    w = torch.rand(M, top_k, dtype=torch.float32)
    w = w / w.sum(dim=1, keepdim=True)
    if group_rows is None:
        token_lora = torch.randint(-1, max_loras, (M,), dtype=torch.int32)
    else:
        token_lora = torch.ones(M, dtype=torch.int32)
        token_lora[:group_rows] = 0
        ids[:group_rows, 0] = 1
        rest = ids[:group_rows, 1:]
        rest[rest == 1] = 2
    return ids, w, token_lora


def _reference(
    output: torch.Tensor,
    x: torch.Tensor,
    lora_a: List[torch.Tensor],
    lora_b: List[torch.Tensor],
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    token_lora: torch.Tensor,
    adapter_enabled: torch.Tensor,
    lora_ids: torch.Tensor,
    mul_routed_weight: bool,
    offset: int,
) -> torch.Tensor:
    """Applies the delta to a clone of output, rounding exactly where the Triton kernel does."""
    out = output.clone()
    M, top_k = topk_ids.shape
    N = lora_b[0].shape[2]
    expanded = x.shape[0] == M * top_k
    ids = topk_ids.cpu()
    lora = token_lora.cpu()
    enabled = adapter_enabled.cpu()
    active = set(int(l) for l in lora_ids.cpu().tolist() if l >= 0)
    groups = {}
    for t in range(M):
        l = int(lora[t])
        if l < 0 or l not in active or not enabled[l]:
            continue
        for k in range(top_k):
            e = int(ids[t, k])
            if e >= 0:
                groups.setdefault((l, e), []).append(t * top_k + k)
    w_flat = topk_weights.reshape(-1).to(DEVICE)
    for (l, e), routes in groups.items():
        p = torch.tensor(routes, device=DEVICE)
        t_idx, k_idx = p // top_k, p % top_k
        rows = x[p if expanded else t_idx].float()
        for s in range(len(lora_a)):
            h = (rows @ lora_a[s][l, e].float().T).to(out.dtype).float()
            d = h @ lora_b[s][l, e].float().T
            if mul_routed_weight:
                d = d * w_flat[p, None]
            d = d.to(out.dtype).float()
            c0 = offset + s * N
            out[t_idx, k_idx, c0 : c0 + N] = (
                out[t_idx, k_idx, c0 : c0 + N].float() + d
            ).to(out.dtype)
    return out


def _skipped_routes(topk_ids, token_lora, adapter_enabled, lora_ids):
    """(M, top_k) mask of routes that must get no delta (output bit-identical)."""
    enabled = adapter_enabled.cpu().tolist()
    active = set(int(l) for l in lora_ids.cpu().tolist() if l >= 0)
    tok = torch.tensor(
        [l < 0 or l not in active or not enabled[l] for l in token_lora.tolist()],
        dtype=torch.bool,
    )
    return (tok[:, None] | (topk_ids < 0)).to(DEVICE)


def _run_and_compare(
    *,
    launch: str,
    dtype: torch.dtype,
    M: int,
    top_k: int,
    rank: int,
    K: int,
    N: int,
    num_experts: int,
    max_loras: int,
    init: str = "randn",
    shared_outer: bool = False,
    misaligned_weights: bool = False,
    drop: float = 0.0,
    group_rows: Optional[int] = None,
    adapter_enabled: Optional[List[int]] = None,
    lora_ids: Optional[List[int]] = None,
    enabled_dtype: torch.dtype = torch.int32,
    offset: int = 0,
    out_pad: tuple = (0, 0),
    graph: bool = False,
    seed: int = 0,
):
    torch.manual_seed(seed)
    mul = launch == "down"
    lora_a, lora_b = _make_weights(
        launch=launch,
        dtype=dtype,
        rank=rank,
        K=K,
        N=N,
        num_experts=num_experts,
        max_loras=max_loras,
        init=init,
        shared_outer=shared_outer,
        misaligned_weights=misaligned_weights,
    )
    x_rows = M * top_k if launch == "down" else M
    x = (torch.randn if init == "randn" else torch.rand)(
        x_rows, K, dtype=dtype, device=DEVICE
    )

    def route():
        return _make_routing(
            M=M,
            top_k=top_k,
            num_experts=num_experts,
            max_loras=max_loras,
            drop=drop,
            group_rows=group_rows,
        )

    topk_ids, topk_weights, token_lora = route()
    enabled = torch.tensor(
        [1] * max_loras if adapter_enabled is None else adapter_enabled,
        dtype=enabled_dtype,
        device=DEVICE,
    )
    lora_id_t = torch.tensor(
        list(range(max_loras)) if lora_ids is None else lora_ids,
        dtype=torch.int32,
        device=DEVICE,
    )

    # A wider buffer than written (rows past M, columns around [offset, offset + S*N)) checks
    # that the op touches nothing outside its slice of a strided output.
    cols = offset + len(lora_b) * N
    big = torch.randn(
        M + out_pad[0], top_k, cols + out_pad[1], dtype=dtype, device=DEVICE
    )
    output = big[:M]
    base = big.clone()
    ref = _reference(
        output,
        x,
        lora_a,
        lora_b,
        topk_ids,
        topk_weights,
        token_lora,
        enabled,
        lora_id_t,
        mul,
        offset,
    )

    sorted_ids, expert_ids, ntpp = _align(topk_ids, token_lora, max_loras, num_experts)
    weights = topk_weights.to(DEVICE)
    if graph:
        # Capture with other routing, then replay with this case's routing copied in.
        torch.manual_seed(seed + 1)
        cap_ids, cap_w, cap_lora = route()
        new = (sorted_ids, expert_ids, ntpp, weights)
        sorted_ids, expert_ids, ntpp = _align(cap_ids, cap_lora, max_loras, num_experts)
        weights = cap_w.to(DEVICE)

    def call():
        fused_moe_lora(
            output,
            x,
            lora_a,
            lora_b,
            weights,
            sorted_ids,
            expert_ids,
            ntpp,
            rank,
            top_k,
            lora_id_t,
            enabled,
            mul_routed_weight=mul,
            offset=offset,
        )

    if graph:
        call()  # warm-up outside the graph
        torch.xpu.synchronize()
        g = torch.xpu.XPUGraph()
        with torch.xpu.graph(g):
            call()
        for dst, src in zip((sorted_ids, expert_ids, ntpp, weights), new):
            dst.copy_(src)
        big.copy_(base)
        g.replay()
        torch.xpu.synchronize()
    else:
        call()

    rtol, atol = _tolerances(dtype)
    torch.testing.assert_close(output, ref, rtol=rtol, atol=atol)
    # Routes without a delta, rows past M and columns outside the slices: bit-identical.
    skipped = _skipped_routes(topk_ids, token_lora, enabled, lora_id_t)
    assert torch.equal(output[skipped], ref[skipped])
    assert torch.equal(big[M:], base[M:])
    assert torch.equal(big[:, :, :offset], base[:, :, :offset])
    assert torch.equal(big[:, :, cols:], base[:, :, cols:])


# ----------------------------------------------------------------------------
# Tests
# ----------------------------------------------------------------------------

# One data-driven test over named scenarios, run for both launches (gate_up: 2 slices,
# hidden_states per token; down: 1 slice, per route, mul_routed_weight). Each scenario
# overrides only the params it exercises; everything else falls back to _DEFAULT_SCENARIO.
# adapter_enabled / lora_ids None means every adapter enabled and listed.
_DEFAULT_SCENARIO = {
    "M": 37,
    "top_k": 4,
    "rank": 16,
    "K": 512,
    "N": 384,
    "num_experts": 16,
    "max_loras": 3,
    "init": "randn",
    "shared_outer": False,
    "misaligned_weights": False,
    "drop": 0.0,
    "group_rows": None,
    "adapter_enabled": None,
    "lora_ids": None,
    "enabled_dtype": torch.int32,
    "offset": 0,
    "out_pad": (0, 0),
    "graph": False,
    "seed": 0,
}

_SCENARIOS = [
    # Every rank tile (16 / 32 / 64 / 128), with rank tails inside a tile.
    *[pytest.param({"rank": r}, id=f"rank{r}") for r in (8, 16, 24, 32, 64, 128)],
    # Decode to small prefill, top_k 1..8.
    *[
        pytest.param({"M": m, "top_k": k, "num_experts": 32}, id=f"M{m}-topk{k}")
        for m, k in ((1, 1), (1, 8), (5, 2), (64, 8), (300, 6))
    ],
    # Model dims; (1000, 700) puts K and N off every tile multiple.
    *[
        pytest.param(
            {
                "M": 24,
                "top_k": 8,
                "rank": 32,
                "K": k,
                "N": n,
                "num_experts": 64,
                "max_loras": 2,
            },
            id=f"K{k}-N{n}",
        )
        for k, n in ((2048, 1408), (4096, 1536), (1536, 4096), (1000, 700))
    ],
    pytest.param(
        {
            "M": 2048,
            "top_k": 8,
            "K": 1024,
            "N": 768,
            "num_experts": 64,
            "max_loras": 2,
        },
        id="prefill-M2048",
    ),
    # Every fill level of a 64-row alignment block (1, 2, 3 or 4 busy row groups) and spill
    # into further blocks, for the rank tiles with different split-K.
    *[
        pytest.param(
            {
                "M": 160,
                "top_k": 2,
                "rank": r,
                "N": 640,
                "num_experts": 8,
                "max_loras": 2,
                "group_rows": g,
                "seed": g,
            },
            id=f"fill{g}-r{r}",
        )
        for r in (16, 64, 128)
        for g in (1, 15, 16, 17, 32, 33, 48, 49, 64, 65, 130)
    ],
    # Shared-outer LoRA: outer weight expanded with expert stride 0.
    pytest.param({"M": 40, "shared_outer": True}, id="shared-outer"),
    # Dropped routes (expert -1).
    pytest.param({"M": 50, "drop": 0.3}, id="dropped-experts"),
    # Value range of sglang's test_fused_moe_lora_kernel.py (torch.rand, K = 2048).
    pytest.param(
        {
            "M": 100,
            "top_k": 6,
            "K": 2048,
            "N": 1408,
            "num_experts": 64,
            "max_loras": 4,
            "init": "rand",
            "seed": 42,
        },
        id="upstream-magnitudes",
    ),
    # Adapter 1 disabled, adapter 3 not in lora_ids; the alignment still lists their routes.
    # int64 adapter_enabled is what sglang passes (lora_ranks).
    *[
        pytest.param(
            {
                "M": 60,
                "max_loras": 4,
                "adapter_enabled": [16, 0, 8, 16],
                "lora_ids": [0, 1, 2, -1],
                "enabled_dtype": t,
                "seed": 1,
            },
            id=f"skip-rules-{name}",
        )
        for t, name in ((torch.int32, "int32"), (torch.int64, "int64"))
    ],
    # Output wider than written (rows past M, columns around the slices), nonzero offset.
    pytest.param(
        {
            "M": 33,
            "top_k": 2,
            "N": 256,
            "num_experts": 8,
            "max_loras": 2,
            "offset": 40,
            "out_pad": (3, 24),
            "seed": 2,
        },
        id="strided-output-offset",
    ),
    # Weights a 2D block load cannot read: the per-element weight path.
    pytest.param(
        {
            "M": 30,
            "N": 256,
            "num_experts": 8,
            "max_loras": 2,
            "misaligned_weights": True,
            "seed": 3,
        },
        id="misaligned-weights",
    ),
    pytest.param({"M": 0, "top_k": 2}, id="empty-batch"),
    # Captured once, replayed with new routing of the same shapes.
    pytest.param({"M": 48, "rank": 32, "graph": True, "seed": 4}, id="graph-replay"),
]


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=["fp16", "bf16"])
@pytest.mark.parametrize("launch", ["gate_up", "down"])
@pytest.mark.parametrize("scenario", _SCENARIOS)
def test_fused_moe_lora(dtype, launch, scenario):
    cfg = {**_DEFAULT_SCENARIO, **scenario}
    _run_and_compare(launch=launch, dtype=dtype, **cfg)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=["fp16", "bf16"])
@pytest.mark.parametrize("launch", ["gate_up", "down"])
def test_fused_moe_lora_matches_sglang_triton(dtype, launch):
    """Same inputs through sglang's Triton fused_moe_lora (skipped when sglang is absent)."""
    triton_mod = pytest.importorskip(
        "sglang.kernels.ops.lora.moe.fused_moe_lora_kernel"
    )
    torch.manual_seed(5)
    M, top_k, E, L, r, K, N = 64, 8, 64, 4, 16, 2048, 1408
    lora_a, lora_b = _make_weights(
        launch=launch, dtype=dtype, rank=r, K=K, N=N, num_experts=E, max_loras=L
    )
    x = torch.randn(M * top_k if launch == "down" else M, K, dtype=dtype, device=DEVICE)
    topk_ids, topk_weights, token_lora = _make_routing(
        M=M, top_k=top_k, num_experts=E, max_loras=L
    )
    enabled = torch.ones(L, dtype=torch.int32, device=DEVICE)
    lora_ids = torch.arange(L, dtype=torch.int32, device=DEVICE)
    align = _align(topk_ids, token_lora, L, E)
    base = torch.randn(M, top_k, len(lora_b) * N, dtype=dtype, device=DEVICE)
    # Triton tuning knobs (shrink then expand): block m/n/k, group m, warps, stages, split k.
    knobs = (64, 16, 64, 8, 4, 2, 1, 64, 64, 16, 8, 4, 2, 1)
    outs = []
    for fn in (triton_mod._fused_moe_lora, fused_moe_lora):
        out = base.clone()
        fn(
            out,
            x,
            lora_a,
            lora_b,
            topk_weights.to(DEVICE),
            *align,
            r,
            top_k,
            lora_ids,
            enabled,
            *knobs,
            launch == "down",
            offset=0,
        )
        outs.append(out)
    rtol, atol = _tolerances(dtype)
    torch.testing.assert_close(outs[1], outs[0], rtol=rtol, atol=atol)


def _make_valid_kwargs():
    M, top_k, E, L, r = 4, 2, 16, 3, 16
    lora_a, lora_b = _make_weights(
        launch="gate_up",
        dtype=torch.bfloat16,
        rank=r,
        K=512,
        N=384,
        num_experts=E,
        max_loras=L,
    )
    topk_ids, topk_weights, token_lora = _make_routing(
        M=M, top_k=top_k, num_experts=E, max_loras=L
    )
    sorted_ids, expert_ids, ntpp = _align(topk_ids, token_lora, L, E)
    return dict(
        output=torch.zeros(M, top_k, 2 * 384, dtype=torch.bfloat16, device=DEVICE),
        qcurr_hidden_states=torch.randn(M, 512, dtype=torch.bfloat16, device=DEVICE),
        lora_a_stacked=lora_a,
        lora_b_stacked=lora_b,
        topk_weights=topk_weights.to(DEVICE),
        sorted_token_ids=sorted_ids,
        expert_ids=expert_ids,
        num_tokens_post_padded=ntpp,
        max_lora_rank=r,
        top_k_num=top_k,
        lora_ids=torch.arange(L, dtype=torch.int32, device=DEVICE),
        adapter_enabled=torch.ones(L, dtype=torch.int32, device=DEVICE),
    )


@pytest.mark.parametrize(
    "bad_case, error, expected_msg",
    [
        pytest.param(
            "slices", RuntimeError, "same number of slices", id="slices_mismatch"
        ),
        pytest.param(
            "dtype",
            RuntimeError,
            "hidden_states dtype must match output",
            id="dtype_mismatch",
        ),
        pytest.param(
            "offset",
            RuntimeError,
            "offset \\+ num_slices \\* N exceeds output.size\\(2\\)",
            id="offset_out_of_range",
        ),
        pytest.param(
            "rank",
            RuntimeError,
            "weight rank dims must equal max_lora_rank",
            id="rank_mismatch",
        ),
        pytest.param(
            "output_top_k",
            RuntimeError,
            "output must be \\(>= M, top_k, W\\)",
            id="output_top_k",
        ),
        pytest.param(
            "topk_weights_dtype",
            RuntimeError,
            "topk_weights must be float32 when mul_routed_weight is set",
            id="topk_weights_dtype",
        ),
        pytest.param(
            "index_dtype",
            RuntimeError,
            "alignment tensors and lora_ids must be int32 on XPU",
            id="index_dtype",
        ),
        pytest.param(
            "adapter_enabled_dtype",
            RuntimeError,
            "adapter_enabled must be a 1D contiguous int32 / int64 XPU tensor",
            id="adapter_enabled_dtype",
        ),
        pytest.param(
            "block_size_m", ValueError, "block_size_m", id="block_size_m_mismatch"
        ),
    ],
)
def test_fused_moe_lora_input_validation(bad_case, error, expected_msg):
    kwargs = _make_valid_kwargs()

    if bad_case == "slices":
        kwargs["lora_b_stacked"] = kwargs["lora_b_stacked"][:1]
    elif bad_case == "dtype":
        kwargs["qcurr_hidden_states"] = kwargs["qcurr_hidden_states"].half()
    elif bad_case == "offset":
        kwargs["offset"] = 8
    elif bad_case == "rank":
        kwargs["max_lora_rank"] = 8
    elif bad_case == "output_top_k":
        kwargs["output"] = kwargs["output"][:, :1]
    elif bad_case == "topk_weights_dtype":
        kwargs["topk_weights"] = kwargs["topk_weights"].bfloat16()
        kwargs["mul_routed_weight"] = True
    elif bad_case == "index_dtype":
        kwargs["sorted_token_ids"] = kwargs["sorted_token_ids"].long()
    elif bad_case == "adapter_enabled_dtype":
        kwargs["adapter_enabled"] = kwargs["adapter_enabled"].float()
    elif bad_case == "block_size_m":
        kwargs["expand_block_size_m"] = 32

    with pytest.raises(error, match=expected_msg):
        fused_moe_lora(**kwargs)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
