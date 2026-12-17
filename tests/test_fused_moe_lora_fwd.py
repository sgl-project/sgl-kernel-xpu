"""Tests for sgl_kernel.fused_moe_lora (per-expert MoE LoRA delta, in place).

The reference mirrors sglang's Triton fused_moe_lora: fp32 GEMMs, h rounded to the output dtype
after the shrink, the delta rounded to the output dtype before an fp32 add into the output.
"""

import random
import sys
from typing import List, Optional

import pytest
import torch
from sgl_kernel import fused_moe_lora

if not torch.xpu.is_available():
    pytest.skip(reason="fused_moe_lora requires an XPU device.", allow_module_level=True)

DEVICE = "xpu"
BLOCK = 64  # alignment block size (sglang's moe_lora_align_block_size)


def _tolerances(dtype: torch.dtype):
    if dtype == torch.float16:
        return 1e-2, 1e-2
    return 2e-2, 2e-2


# ----------------------------------------------------------------------------
# Inputs
# ----------------------------------------------------------------------------


def _align(
    topk_ids: torch.Tensor,
    token_lora: torch.Tensor,
    max_loras: int,
    num_experts: int,
    adapter_enabled: torch.Tensor,
):
    """CPU port of sglang's _naive_moe_lora_align_block_size (lora_moe_runners.py).

    token_lora[t] is the adapter of token t (-1 = no adapter). Returns sorted_token_ids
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
    enabled = adapter_enabled.cpu().tolist()
    for l in range(max_loras):
        if not enabled[l]:
            continue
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


def _route_experts(M: int, top_k: int, num_experts: int, drop: float = 0.0):
    ids = torch.stack([torch.randperm(num_experts)[:top_k] for _ in range(M)]).to(
        torch.int32
    )
    if drop > 0:
        ids[torch.rand(ids.shape) < drop] = -1  # dropped routes (EP)
    w = torch.rand(M, top_k, dtype=torch.float32)
    w = w / w.sum(dim=1, keepdim=True)
    return ids, w


def _make_case(
    launch: str,
    M: int,
    top_k: int,
    rank: int,
    dtype: torch.dtype,
    num_experts: int = 16,
    max_loras: int = 3,
    K: int = 512,
    N: int = 384,
    shared_outer: bool = False,
    scale: float = 1.0,
):
    """Weights laid out like sglang's memory pool: gate/up are views into one fused buffer."""
    a_experts = 1 if shared_outer and launch == "gate_up" else num_experts
    b_experts = 1 if shared_outer and launch == "down" else num_experts
    if launch == "gate_up":
        ga = torch.randn(max_loras, a_experts, 2 * rank, K, dtype=dtype, device=DEVICE)
        gb = torch.randn(max_loras, b_experts, 2 * N, rank, dtype=dtype, device=DEVICE)
        ga = ga * (scale / K**0.5)
        gb = gb * (scale / rank**0.5)
        if shared_outer:
            ga = ga.expand(-1, num_experts, -1, -1)
        lora_a = [ga[:, :, :rank], ga[:, :, rank:]]
        lora_b = [gb[:, :, :N], gb[:, :, N:]]
        x = torch.randn(M, K, dtype=dtype, device=DEVICE)
        mul = False
    else:
        da = torch.randn(max_loras, a_experts, rank, K, dtype=dtype, device=DEVICE)
        db = torch.randn(max_loras, b_experts, N, rank, dtype=dtype, device=DEVICE)
        da = da * (scale / K**0.5)
        db = db * (scale / rank**0.5)
        if shared_outer:
            db = db.expand(-1, num_experts, -1, -1)
        lora_a, lora_b = [da], [db]
        x = torch.randn(M * top_k, K, dtype=dtype, device=DEVICE)
        mul = True
    return x, lora_a, lora_b, mul


# ----------------------------------------------------------------------------
# Reference
# ----------------------------------------------------------------------------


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
    offset: int = 0,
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
            out[t_idx, k_idx, c0 : c0 + N] = (out[t_idx, k_idx, c0 : c0 + N].float() + d).to(out.dtype)
    return out


def _run(
    output,
    x,
    lora_a,
    lora_b,
    topk_ids,
    topk_weights,
    token_lora,
    adapter_enabled,
    lora_ids,
    mul,
    num_experts,
    offset=0,
    align_enabled: Optional[torch.Tensor] = None,
):
    max_loras = lora_a[0].shape[0]
    sorted_ids, expert_ids, ntpp = _align(
        topk_ids,
        token_lora,
        max_loras,
        num_experts,
        adapter_enabled if align_enabled is None else align_enabled,
    )
    fused_moe_lora(
        output,
        x,
        lora_a,
        lora_b,
        topk_weights.to(DEVICE),
        sorted_ids,
        expert_ids,
        ntpp,
        lora_a[0].shape[2],
        topk_ids.shape[1],
        lora_ids,
        adapter_enabled,
        mul_routed_weight=mul,
        offset=offset,
    )


def _check(launch, M, top_k, rank, dtype, **kw):
    seed = kw.pop("seed", 0)
    torch.manual_seed(seed)
    random.seed(seed)
    num_experts = kw.get("num_experts", 16)
    max_loras = kw.get("max_loras", 3)
    drop = kw.pop("drop", 0.0)
    x, lora_a, lora_b, mul = _make_case(launch, M, top_k, rank, dtype, **kw)
    N = lora_b[0].shape[2]
    topk_ids, topk_weights = _route_experts(M, top_k, num_experts, drop)
    # Token adapters: a mix of every adapter and "no adapter".
    token_lora = torch.randint(-1, max_loras, (M,), dtype=torch.int32)
    adapter_enabled = torch.ones(max_loras, dtype=torch.int32, device=DEVICE)
    lora_ids = torch.arange(max_loras, dtype=torch.int32, device=DEVICE)
    output = torch.randn(M, top_k, len(lora_b) * N, dtype=dtype, device=DEVICE)
    ref = _reference(
        output, x, lora_a, lora_b, topk_ids, topk_weights, token_lora, adapter_enabled, lora_ids, mul
    )
    _run(output, x, lora_a, lora_b, topk_ids, topk_weights, token_lora, adapter_enabled, lora_ids, mul, num_experts)
    rtol, atol = _tolerances(dtype)
    torch.testing.assert_close(output, ref, rtol=rtol, atol=atol)
    # Routes without a LoRA delta must be bit-identical.
    no_lora = (token_lora < 0).to(DEVICE)
    assert torch.equal(output[no_lora], ref[no_lora])


# ----------------------------------------------------------------------------
# Tests
# ----------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("launch", ["gate_up", "down"])
@pytest.mark.parametrize("rank", [8, 16, 24, 32, 64, 128])
def test_ranks(launch, rank, dtype):
    _check(launch, M=37, top_k=4, rank=rank, dtype=dtype)


@pytest.mark.parametrize("launch", ["gate_up", "down"])
@pytest.mark.parametrize("M,top_k", [(1, 1), (1, 8), (5, 2), (64, 8), (300, 6)])
def test_shapes(launch, M, top_k):
    _check(launch, M=M, top_k=top_k, rank=16, dtype=torch.bfloat16, num_experts=32)


@pytest.mark.parametrize("launch", ["gate_up", "down"])
@pytest.mark.parametrize("K,N", [(2048, 1408), (4096, 1536), (1536, 4096), (1000, 700)])
def test_model_dims(launch, K, N):
    # (1000, 700): K and N off every tile multiple, K not 16-byte row aligned in A.
    _check(launch, M=24, top_k=8, rank=32, dtype=torch.bfloat16, K=K, N=N, num_experts=64, max_loras=2)


@pytest.mark.parametrize("launch", ["gate_up", "down"])
def test_large_prefill(launch):
    _check(launch, M=2048, top_k=8, rank=16, dtype=torch.bfloat16, K=1024, N=768, num_experts=64, max_loras=2)


@pytest.mark.parametrize("launch", ["gate_up", "down"])
@pytest.mark.parametrize("rank", [16, 64, 128])
@pytest.mark.parametrize("group_rows", [1, 15, 16, 17, 32, 33, 48, 49, 64, 65, 130])
def test_block_fill(launch, rank, group_rows):
    """Every fill level of a 64-row alignment block: 1, 2, 3 or 4 busy row groups, and spill
    into further blocks. Adapter 0 / expert 1 gets group_rows routes, the other routes spread."""
    torch.manual_seed(group_rows)
    M, top_k, E, L = 160, 2, 8, 2
    x, lora_a, lora_b, mul = _make_case(launch, M, top_k, rank, torch.bfloat16, num_experts=E, max_loras=L, N=640)
    N = lora_b[0].shape[2]
    topk_ids, topk_weights = _route_experts(M, top_k, E)
    token_lora = torch.ones(M, dtype=torch.int32)
    # Tokens 0..group_rows-1 use adapter 0 with expert 1 in slot 0 (and never in slot 1).
    token_lora[:group_rows] = 0
    topk_ids[:group_rows, 0] = 1
    topk_ids[:group_rows, 1] = torch.where(topk_ids[:group_rows, 1] == 1, 2, topk_ids[:group_rows, 1])
    adapter_enabled = torch.ones(L, dtype=torch.int32, device=DEVICE)
    lora_ids = torch.arange(L, dtype=torch.int32, device=DEVICE)
    output = torch.randn(M, top_k, len(lora_b) * N, dtype=torch.bfloat16, device=DEVICE)
    ref = _reference(output, x, lora_a, lora_b, topk_ids, topk_weights, token_lora, adapter_enabled, lora_ids, mul)
    _run(output, x, lora_a, lora_b, topk_ids, topk_weights, token_lora, adapter_enabled, lora_ids, mul, E)
    rtol, atol = _tolerances(torch.bfloat16)
    torch.testing.assert_close(output, ref, rtol=rtol, atol=atol)


@pytest.mark.parametrize("launch", ["gate_up", "down"])
def test_shared_outer(launch):
    # Shared-outer LoRA: an expand-ed weight with expert stride 0 (A for gate_up, B for down).
    _check(launch, M=40, top_k=4, rank=16, dtype=torch.bfloat16, shared_outer=True)


@pytest.mark.parametrize("launch", ["gate_up", "down"])
def test_dropped_experts(launch):
    _check(launch, M=50, top_k=4, rank=16, dtype=torch.bfloat16, drop=0.3)


def test_upstream_magnitudes():
    # Same value ranges as sglang's test_fused_moe_lora_kernel.py (torch.rand inputs, K = 2048).
    torch.manual_seed(42)
    M, top_k, E, L, r, K, N = 100, 6, 64, 4, 16, 2048, 1408
    ga = torch.rand(L, E, 2 * r, K, dtype=torch.bfloat16, device=DEVICE)
    gb = torch.rand(L, E, 2 * N, r, dtype=torch.bfloat16, device=DEVICE)
    lora_a, lora_b = [ga[:, :, :r], ga[:, :, r:]], [gb[:, :, :N], gb[:, :, N:]]
    x = torch.rand(M, K, dtype=torch.bfloat16, device=DEVICE)
    topk_ids, topk_weights = _route_experts(M, top_k, E)
    token_lora = torch.randint(0, L, (M,), dtype=torch.int32)
    enabled = torch.ones(L, dtype=torch.int32, device=DEVICE)
    lora_ids = torch.arange(L, dtype=torch.int32, device=DEVICE)
    output = torch.zeros(M, top_k, 2 * N, dtype=torch.bfloat16, device=DEVICE)
    ref = _reference(output, x, lora_a, lora_b, topk_ids, topk_weights, token_lora, enabled, lora_ids, False)
    _run(output, x, lora_a, lora_b, topk_ids, topk_weights, token_lora, enabled, lora_ids, False, E)
    torch.testing.assert_close(output, ref, rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize("enabled_dtype", [torch.int32, torch.int64])
def test_skip_rules(enabled_dtype):
    """Disabled adapters, lora_ids == -1 and int64 adapter_enabled (sglang's lora_ranks)."""
    torch.manual_seed(1)
    M, top_k, E, L, r = 60, 4, 16, 4, 16
    x, lora_a, lora_b, mul = _make_case("down", M, top_k, r, torch.bfloat16, num_experts=E, max_loras=L)
    topk_ids, topk_weights = _route_experts(M, top_k, E)
    token_lora = torch.randint(0, L, (M,), dtype=torch.int32)
    # Adapter 1 disabled; adapter 3 not in lora_ids; alignment still lists their routes.
    adapter_enabled = torch.tensor([16, 0, 8, 16], dtype=enabled_dtype, device=DEVICE)
    lora_ids = torch.tensor([0, 1, 2, -1], dtype=torch.int32, device=DEVICE)
    output = torch.randn(M, top_k, lora_b[0].shape[2], dtype=torch.bfloat16, device=DEVICE)
    ref = _reference(output, x, lora_a, lora_b, topk_ids, topk_weights, token_lora, adapter_enabled, lora_ids, mul)
    _run(
        output, x, lora_a, lora_b, topk_ids, topk_weights, token_lora, adapter_enabled, lora_ids, mul, E,
        align_enabled=torch.ones(L, dtype=torch.int32),
    )
    torch.testing.assert_close(output, ref, rtol=2e-2, atol=2e-2)
    skipped = torch.isin(token_lora, torch.tensor([1, 3], dtype=torch.int32)).to(DEVICE)
    assert torch.equal(output[skipped], ref[skipped])


def test_strided_output_and_offset():
    """A wider output row (stride(1) > columns written) and a nonzero column offset."""
    torch.manual_seed(2)
    M, top_k, E, L, r, N, off = 33, 2, 8, 2, 16, 256, 40
    x, lora_a, lora_b, mul = _make_case("gate_up", M, top_k, r, torch.bfloat16, num_experts=E, max_loras=L, N=N)
    topk_ids, topk_weights = _route_experts(M, top_k, E)
    token_lora = torch.randint(0, L, (M,), dtype=torch.int32)
    enabled = torch.ones(L, dtype=torch.int32, device=DEVICE)
    lora_ids = torch.arange(L, dtype=torch.int32, device=DEVICE)
    big = torch.randn(M + 3, top_k, off + 2 * N + 24, dtype=torch.bfloat16, device=DEVICE)
    output = big[:M]
    ref = _reference(output, x, lora_a, lora_b, topk_ids, topk_weights, token_lora, enabled, lora_ids, mul, off)
    untouched = big[M:].clone()
    _run(output, x, lora_a, lora_b, topk_ids, topk_weights, token_lora, enabled, lora_ids, mul, E, offset=off)
    torch.testing.assert_close(output, ref, rtol=2e-2, atol=2e-2)
    assert torch.equal(big[M:], untouched)
    assert torch.equal(output[:, :, :off], ref[:, :, :off])


def test_unaligned_weights():
    """Weights a 2D block load cannot read: the per-element weight path."""
    torch.manual_seed(3)
    M, top_k, E, L, r, K, N = 30, 4, 8, 2, 16, 512, 256
    # One extra column shifts every matrix off its 64-byte alignment.
    da = torch.randn(L, E, r, K + 1, dtype=torch.bfloat16, device=DEVICE)[..., 1:] / K**0.5
    db = torch.randn(L, E, N, r + 1, dtype=torch.bfloat16, device=DEVICE)[..., 1:] / r**0.5
    lora_a, lora_b = [da], [db]
    x = torch.randn(M * top_k, K, dtype=torch.bfloat16, device=DEVICE)
    topk_ids, topk_weights = _route_experts(M, top_k, E)
    token_lora = torch.randint(0, L, (M,), dtype=torch.int32)
    enabled = torch.ones(L, dtype=torch.int32, device=DEVICE)
    lora_ids = torch.arange(L, dtype=torch.int32, device=DEVICE)
    output = torch.randn(M, top_k, N, dtype=torch.bfloat16, device=DEVICE)
    ref = _reference(output, x, lora_a, lora_b, topk_ids, topk_weights, token_lora, enabled, lora_ids, True)
    _run(output, x, lora_a, lora_b, topk_ids, topk_weights, token_lora, enabled, lora_ids, True, E)
    torch.testing.assert_close(output, ref, rtol=2e-2, atol=2e-2)


def test_empty_batch():
    x, lora_a, lora_b, mul = _make_case("gate_up", 0, 2, 16, torch.bfloat16)
    output = torch.empty(0, 2, 2 * lora_b[0].shape[2], dtype=torch.bfloat16, device=DEVICE)
    topk_ids = torch.empty(0, 2, dtype=torch.int32)
    _run(
        output, x, lora_a, lora_b, topk_ids, torch.empty(0, 2), torch.empty(0, dtype=torch.int32),
        torch.ones(3, dtype=torch.int32, device=DEVICE), torch.arange(3, dtype=torch.int32, device=DEVICE),
        mul, 16,
    )


def test_invalid_inputs():
    x, lora_a, lora_b, mul = _make_case("gate_up", 4, 2, 16, torch.bfloat16)
    topk_ids, topk_weights = _route_experts(4, 2, 16)
    token_lora = torch.zeros(4, dtype=torch.int32)
    enabled = torch.ones(3, dtype=torch.int32, device=DEVICE)
    lora_ids = torch.arange(3, dtype=torch.int32, device=DEVICE)
    output = torch.zeros(4, 2, 2 * lora_b[0].shape[2], dtype=torch.bfloat16, device=DEVICE)
    with pytest.raises(RuntimeError, match="slices"):
        _run(output, x, lora_a, lora_b[:1], topk_ids, topk_weights, token_lora, enabled, lora_ids, mul, 16)
    with pytest.raises(RuntimeError, match="dtype"):
        _run(output, x.half(), lora_a, lora_b, topk_ids, topk_weights, token_lora, enabled, lora_ids, mul, 16)
    with pytest.raises(RuntimeError, match="offset"):
        _run(output, x, lora_a, lora_b, topk_ids, topk_weights, token_lora, enabled, lora_ids, mul, 16, offset=8)
    with pytest.raises(ValueError, match="block_size_m"):
        fused_moe_lora(
            output, x, lora_a, lora_b, topk_weights.to(DEVICE), *_align(topk_ids, token_lora, 3, 16, enabled),
            16, 2, lora_ids, enabled, 64, expand_block_size_m=32,
        )


def test_graph_capture_replay():
    """Captured once, replayed with new routing / adapters of the same shapes."""
    torch.manual_seed(4)
    M, top_k, E, L, r = 48, 4, 16, 3, 32
    x, lora_a, lora_b, mul = _make_case("down", M, top_k, r, torch.bfloat16, num_experts=E, max_loras=L)
    N = lora_b[0].shape[2]

    def inputs(seed):
        torch.manual_seed(seed)
        ids, w = _route_experts(M, top_k, E)
        tl = torch.randint(-1, L, (M,), dtype=torch.int32)
        en = torch.ones(L, dtype=torch.int32, device=DEVICE)
        return ids, w, tl, en

    ids, w, tl, en = inputs(10)
    s_sorted, s_experts, s_ntpp = _align(ids, tl, L, E, en)
    s_w = w.to(DEVICE)
    s_out = torch.zeros(M, top_k, N, dtype=torch.bfloat16, device=DEVICE)
    lora_ids = torch.arange(L, dtype=torch.int32, device=DEVICE)

    def call():
        fused_moe_lora(
            s_out, x, lora_a, lora_b, s_w, s_sorted, s_experts, s_ntpp, r, top_k, lora_ids, en,
            mul_routed_weight=mul,
        )

    call()  # warm-up outside the graph
    torch.xpu.synchronize()
    graph = torch.xpu.XPUGraph()
    with torch.xpu.graph(graph):
        call()

    for seed in (11, 12):
        ids, w, tl, en_new = inputs(seed)
        a_sorted, a_experts, a_ntpp = _align(ids, tl, L, E, en_new)
        s_sorted.copy_(a_sorted)
        s_experts.copy_(a_experts)
        s_ntpp.copy_(a_ntpp)
        s_w.copy_(w.to(DEVICE))
        s_out.zero_()
        graph.replay()
        torch.xpu.synchronize()
        ref = _reference(torch.zeros_like(s_out), x, lora_a, lora_b, ids, w, tl, en, lora_ids, mul)
        torch.testing.assert_close(s_out, ref, rtol=2e-2, atol=2e-2)


@pytest.mark.parametrize("launch", ["gate_up", "down"])
def test_matches_sglang_triton(launch):
    """Same inputs through sglang's Triton fused_moe_lora (skipped when sglang is absent)."""
    triton_mod = pytest.importorskip("sglang.kernels.ops.lora.moe.fused_moe_lora_kernel")
    torch.manual_seed(5)
    M, top_k, E, L, r, K, N = 64, 8, 64, 4, 16, 2048, 1408
    x, lora_a, lora_b, mul = _make_case(launch, M, top_k, r, torch.bfloat16, num_experts=E, max_loras=L, K=K, N=N)
    topk_ids, topk_weights = _route_experts(M, top_k, E)
    token_lora = torch.randint(0, L, (M,), dtype=torch.int32)
    enabled = torch.ones(L, dtype=torch.int32, device=DEVICE)
    lora_ids = torch.arange(L, dtype=torch.int32, device=DEVICE)
    sorted_ids, expert_ids, ntpp = _align(topk_ids, token_lora, L, E, enabled)
    base = torch.randn(M, top_k, len(lora_b) * N, dtype=torch.bfloat16, device=DEVICE)
    outs = []
    for fn in (triton_mod._fused_moe_lora, fused_moe_lora):
        out = base.clone()
        fn(
            out, x, lora_a, lora_b, topk_weights.to(DEVICE), sorted_ids, expert_ids, ntpp, r, top_k,
            lora_ids, enabled, 64, 16, 64, 8, 4, 2, 1, 64, 64, 16, 8, 4, 2, 1, mul, offset=0,
        )
        outs.append(out)
    torch.testing.assert_close(outs[1], outs[0], rtol=2e-2, atol=2e-2)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
