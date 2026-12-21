"""gather_mxfp4_quant_grouped / swiglu_mxfp4_quant_grouped: the grouped
MoE GEMM's MXFP4 A operands (packed rows + padded per-expert scale surface) in one
launch each.

Runs on XPU, or on CPU under TRITON_INTERPRET=1."""

import os

import pytest
import sgl_kernel.grouped_scale_layout as layout_mod
import torch
from sgl_kernel.mxfp4_act_quant import (
    gather_mxfp4_quant_grouped,
    gather_prequant_mxfp4_grouped,
    grouped_scale_surface_elems,
    quantize_mxfp4_rows,
    swiglu_mxfp4_quant_grouped,
)

if torch.xpu.is_available():
    DEVICE = "xpu"
elif os.environ.get("TRITON_INTERPRET") == "1":
    DEVICE = "cpu"
else:
    pytest.skip("needs XPU or TRITON_INTERPRET=1", allow_module_level=True)


def _producers_supported() -> bool:
    if DEVICE != "xpu":
        return True  # the Triton interpreter runs them anywhere
    from sgl_kernel.utils import is_xe3_arch

    return is_xe3_arch()


_xe3_only = pytest.mark.skipif(
    not _producers_supported(),
    reason="the grouped MXFP4 producers are supported on Xe3 only",
)


# A gate this large saturates the sigmoid to exactly 1.0 in fp32 on any
# backend, so silu(gate) * up is gate * up and the exact tests below do not
# depend on how exp2 is computed.
SATURATED_GATE = 60.0


def _activation(gate_up, limit):
    """silu_and_mul(_clamp): clamp bf16 operands at bf16(limit), fp32 product,
    rounded once."""
    hidden = gate_up.shape[1] // 2
    gate, up = gate_up[:, :hidden].float(), gate_up[:, hidden:].float()
    if limit is not None:
        gate, up = gate.bfloat16().float(), up.bfloat16().float()
        lim = torch.tensor(limit, dtype=torch.bfloat16).float()
        gate = torch.minimum(gate, lim)
        up = torch.clamp(up, -lim, lim)
    return (gate * torch.sigmoid(gate) * up).to(gate_up.dtype)


def _saturated(rows, hidden, scale, dtype=torch.bfloat16):
    gate_up = torch.empty(rows, 2 * hidden)
    gate_up[:, :hidden] = SATURATED_GATE
    gate_up[:, hidden:] = torch.randn(rows, hidden) * scale
    return gate_up.to(dtype)


def _quantize(act):
    """Exact MXFP4: exponent floor(log2(absmax)) - 2 from frexp, E2M1 ladder."""
    rows, hidden = act.shape
    blocks = act.float().reshape(rows, hidden // 32, 32)
    absmax = blocks.abs().amax(-1).clamp(min=1e-10)
    _, e = torch.frexp(absmax)
    exp = (e - 1 - 2).clamp(-127, 127)
    scaled = blocks * torch.ldexp(torch.ones_like(absmax), -exp).unsqueeze(-1)
    a = scaled.abs()
    code = sum((a > t) if strict else (a >= t) for t, strict in _LADDER)
    code = code.to(torch.int32) | ((scaled < 0).to(torch.int32) << 3)
    code = code.reshape(rows, hidden)
    packed = (code[:, 0::2] | (code[:, 1::2] << 4)).to(torch.uint8)
    return packed, (exp + 127).to(torch.uint8)


_LADDER = [
    (0.25, True),
    (0.75, False),
    (1.25, True),
    (1.75, False),
    (2.5, True),
    (3.5, False),
    (5.0, True),
]


def _surface(scales, counts):
    """Grouped A-scale surface, entry by entry: expert e's block holds
    G * padded_e entries (padded_e = c_e rounded up to the row alignment), rounded
    up to the block alignment; (j, k) sits at j + k * padded_e; everything else
    is zero."""
    layout = layout_mod.a_scale_layout()
    rows, groups = scales.shape
    out = torch.zeros(
        grouped_scale_surface_elems(rows, len(counts), groups), dtype=torch.uint8
    )
    align = layout.align_elems(1)
    row, start = 0, 0
    for c in counts:
        padded = -(-c // layout.row_align) * layout.row_align
        for j in range(c):
            for k in range(groups):
                out[start + k * padded + j] = scales[row + j, k]
        row, start = row + c, start + -(-groups * padded // align) * align
    return out


def _unsurface(surface, counts, groups):
    """Inverse of _surface: the [rows, groups] scale bytes."""
    layout = layout_mod.a_scale_layout()
    align = layout.align_elems(1)
    surface = surface.view(torch.uint8).reshape(-1).cpu()
    blocks, start = [], 0
    for c in counts:
        padded = -(-c // layout.row_align) * layout.row_align
        block = surface[start : start + groups * padded].reshape(groups, padded)
        blocks.append(block[:, :c].t())
        start += -(-groups * padded // align) * align
    return torch.cat(blocks)


_E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])


def _dequant(packed, exp):
    """[rows, hidden // 2] packed E2M1 and [rows, hidden // 32] E8M0 bytes ->
    (fp32 [rows, hidden] values, fp32 [rows, hidden] block scales)."""
    packed = packed.cpu().to(torch.int32)
    codes = torch.stack([packed & 0xF, packed >> 4], dim=-1).reshape(
        packed.shape[0], -1
    )
    values = _E2M1[codes & 7] * (1 - 2 * (codes >> 3)).float()
    scale = torch.ldexp(torch.ones(exp.shape), exp.cpu().to(torch.int32) - 127)
    scale = scale.repeat_interleave(32, dim=1)
    return values * scale, scale


def _assert_close_to_reference(q, s_rows, q_ref, s_ref):
    """Block exponents differ by at most one, and each value by at most one
    E2M1 step (2 at the larger block scale) from the reference."""
    s_rows, s_ref = s_rows.cpu(), s_ref.cpu()
    assert bool(((s_rows.int() - s_ref.int()).abs() <= 1).all())
    deq, scale = _dequant(q, s_rows)
    deq_ref, scale_ref = _dequant(q_ref, s_ref)
    err = (deq - deq_ref).abs()
    assert bool((err <= 2 * torch.maximum(scale, scale_ref)).all()), err.max().item()


def _run(gate_up, counts, limit):
    m_counts = torch.tensor(counts, dtype=torch.int32, device=DEVICE)
    q, s = swiglu_mxfp4_quant_grouped(gate_up.to(DEVICE), m_counts, limit)
    return q.cpu(), s.view(torch.uint8).reshape(-1).cpu()


# limit 100 clamps up (|up| reaches ~300) but not the saturated gate.
@_xe3_only
@pytest.mark.parametrize("limit", [None, 100.0])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("hidden", [64, 96, 576])
@pytest.mark.parametrize("counts", [[5], [0, 70, 0, 3], [64, 1, 0, 130, 2], [0, 0, 0]])
def test_matches_reference(counts, hidden, dtype, limit):
    torch.manual_seed(len(counts) * hidden)
    gate_up = _saturated(sum(counts), hidden, 80.0, dtype)
    q, s = _run(gate_up, counts, limit)
    q_ref, s_ref = _quantize(_activation(gate_up, limit))
    assert torch.equal(s, _surface(s_ref, counts))
    assert torch.equal(q, q_ref)


@_xe3_only
@pytest.mark.skipif(DEVICE != "xpu", reason="captures an XPU graph")
def test_swiglu_captures_with_xpu_default_device():
    torch.manual_seed(0)
    gate_up = _saturated(70, 576, 80.0).to(DEVICE)
    m_counts = torch.tensor([64, 6], dtype=torch.int32, device=DEVICE)
    q_ref, s_ref = swiglu_mxfp4_quant_grouped(gate_up, m_counts, 100.0)
    graph = torch.xpu.XPUGraph()
    torch.xpu.synchronize()
    with torch.device("xpu"), torch.xpu.graph(graph):
        q, s = swiglu_mxfp4_quant_grouped(gate_up, m_counts, 100.0)
    graph.replay()
    torch.xpu.synchronize()
    assert torch.equal(q, q_ref)
    assert torch.equal(s.view(torch.uint8), s_ref.view(torch.uint8))


@_xe3_only
def test_rows_past_the_routed_ones_are_not_written():
    """Expert parallelism leaves rows past sum(m_counts) unused: they are not
    quantized and their scales land nowhere."""
    counts, hidden, extra = [3, 0, 9], 64, 11
    rows = sum(counts)
    gate_up = _saturated(rows + extra, hidden, 1.0)
    q, s = _run(gate_up, counts, None)
    q_ref, s_ref = _quantize(_activation(gate_up[:rows], None))
    assert torch.equal(q[:rows], q_ref)
    # Surface sized for rows + extra, filled only from the routed rows.
    full = _surface(s_ref, counts)
    assert torch.equal(s[: full.numel()], full)
    assert torch.count_nonzero(s[full.numel() :]) == 0


@_xe3_only
def test_scale_edges():
    """Group absmax just below / at a power of two, an all-zero group (eps
    floor), and E2M1 ties: the exponent comes from the fp32 bits, ties go even."""
    hidden = 128
    gate_up = torch.zeros(4, 2 * hidden, dtype=torch.bfloat16)
    # With a saturated gate the product is gate * up: drive it through up.
    gate_up[:, :hidden] = 1.0
    gate_up[:, :hidden] *= SATURATED_GATE
    up = gate_up[:, hidden:]

    # Values are given as products and divided by the gate; 60 * (x / 60)
    # rounds back to x for these.
    def put(row, cols, values):
        up[row, cols] = (torch.as_tensor(values) / SATURATED_GATE).bfloat16()

    put(0, slice(0, 32), torch.linspace(-1, 1, 32))
    put(0, 0, 7.96875)  # the bf16 just below 8: exponent from the bits, 0
    put(1, slice(0, 32), 8.0)  # exponent 1
    put(3, slice(0, 8), [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, -2.5])
    put(3, 8, 6.0)  # absmax 6: exponent 0, so the ties stay ties
    # row 2 keeps zeros: the 1e-10 absmax floor sets its exponent
    q, s = _run(gate_up, [4], None)
    act = _activation(gate_up, None)
    assert act[3, 6].item() == 5.0 and act[0, 0].item() == 7.96875
    q_ref, s_ref = _quantize(act)
    assert torch.equal(s, _surface(s_ref, [4]))
    assert torch.equal(q, q_ref)


@_xe3_only
@pytest.mark.parametrize("limit", [None, 7.0])
def test_unsaturated_sigmoid_is_close(limit):
    """Only exp2 is backend-defined: a product moves by at most one ulp, which
    rarely moves a code across an E2M1 bound or a block across a power of two."""
    counts, hidden = [40, 0, 77, 9], 576
    torch.manual_seed(1)
    gate_up = (torch.randn(sum(counts), 2 * hidden) * 4).bfloat16()
    q, s = _run(gate_up, counts, limit)
    q_ref, s_ref = _quantize(_activation(gate_up, limit))
    assert (s == _surface(s_ref, counts)).float().mean().item() > 0.999
    assert (q == q_ref).float().mean().item() > 0.99
    _assert_close_to_reference(q, _unsurface(s, counts, hidden // 32), q_ref, s_ref)


@_xe3_only
@pytest.mark.skipif(DEVICE != "xpu", reason="compares with the SYCL kernels")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("limit", [None, 10.0])
def test_against_unfused_path(limit, dtype):
    """Against silu_and_mul(_clamp) + sgl_per_token_group_quant_fp4 +
    pack_grouped_a_scales. With the clamp (the DeepSeek-V4.1 path) the bytes
    are identical, also for fp16 operands that bf16 cannot represent (both round
    them to bf16 before clamping). Without it, the SYCL silu_and_mul rounds
    differently from the fp32 product rounded once, so a few codes and block
    scales move."""
    from sgl_kernel import (
        sgl_per_token_group_quant_fp4,
        silu_and_mul,
        silu_and_mul_clamp,
    )
    from sgl_kernel.grouped_scale_layout import pack_grouped_a_scales

    counts, hidden = [100, 0, 37, 300, 1], 576
    torch.manual_seed(0)
    gate_up = (torch.randn(sum(counts), 2 * hidden) * 3).to(dtype).xpu()
    if dtype == torch.float16:
        assert not torch.equal(gate_up, gate_up.bfloat16().half())
    m_counts = torch.tensor(counts, dtype=torch.int32, device="xpu")
    act = gate_up.new_empty(gate_up.shape[0], hidden)
    if limit is None:
        silu_and_mul(gate_up, act)
    else:
        silu_and_mul_clamp(gate_up, act, limit)
    q_ref, s_ref = sgl_per_token_group_quant_fp4(act, group_size=32)
    surface_ref = pack_grouped_a_scales(s_ref.view(torch.float8_e8m0fnu), m_counts)
    q, surface = swiglu_mxfp4_quant_grouped(gate_up, m_counts, limit)
    same_scale = surface.view(torch.uint8) == surface_ref.view(torch.uint8)
    same_byte = q == q_ref
    if limit is not None:
        assert bool(same_scale.all()) and bool(same_byte.all())
    else:
        assert same_scale.float().mean().item() > 0.99
        assert same_byte.float().mean().item() > 0.99
        _assert_close_to_reference(
            q, _unsurface(surface, counts, hidden // 32), q_ref, s_ref.view(torch.uint8)
        )


def _routing(tokens, topk, num_experts, local_experts, seed):
    """prepare_moe_input's outputs for random routing: per-expert counts of the
    local experts and the token of each expert-grouped row; ids of other ranks'
    experts (>= local_experts) are dropped, as expert parallelism marks them -1."""
    g = torch.Generator().manual_seed(seed)
    ids = torch.stack(
        [torch.randperm(num_experts, generator=g)[:topk] for _ in range(tokens)]
    )
    ids = torch.where(ids < local_experts, ids, -1).reshape(-1)
    slots = torch.arange(ids.numel())
    kept = ids >= 0
    order = torch.argsort(ids[kept], stable=True)
    row_token = (slots[kept][order] // topk).to(torch.int32)
    counts = torch.bincount(ids[kept], minlength=local_experts).tolist()
    return counts, row_token


@_xe3_only
@pytest.mark.parametrize("hidden", [64, 160, 5120])
@pytest.mark.parametrize("ep", [False, True])
def test_gather_matches_reference(hidden, ep):
    """Exact: the rows scatter_tokens_to_experts would copy, quantized."""
    tokens, topk, num_experts = 37, 6, 16
    counts, row_token = _routing(tokens, topk, num_experts, 4 if ep else 16, hidden)
    torch.manual_seed(hidden)
    x = torch.randn(tokens, hidden) * torch.logspace(-3, 3, tokens)[:, None]
    x = x.bfloat16()
    # The map has room for every (token, slot); only the routed prefix is valid.
    row_map = torch.full((tokens * topk,), 1 << 30, dtype=torch.int32)
    row_map[: row_token.numel()] = row_token
    m_counts = torch.tensor(counts, dtype=torch.int32, device=DEVICE)
    q, s = gather_mxfp4_quant_grouped(x.to(DEVICE), row_map.to(DEVICE), m_counts)
    q, s = q.cpu(), s.view(torch.uint8).reshape(-1).cpu()
    q_ref, s_ref = _quantize(x[row_token.long()])
    full = _surface(s_ref, counts)
    assert torch.equal(q[: row_token.numel()], q_ref)
    assert torch.equal(s[: full.numel()], full)
    assert torch.count_nonzero(s[full.numel() :]) == 0


@_xe3_only
@pytest.mark.skipif(DEVICE != "xpu", reason="compares with the SYCL kernels")
@pytest.mark.parametrize("ep", [False, True])
def test_gather_against_unfused_path(ep):
    """Bit-exact with prepare_moe_input + scatter_tokens_to_experts +
    sgl_per_token_group_quant_fp4 + pack_grouped_a_scales."""
    from sgl_kernel import moe as moe_mod
    from sgl_kernel import sgl_per_token_group_quant_fp4
    from sgl_kernel.grouped_scale_layout import pack_grouped_a_scales

    tokens, topk, num_experts, hidden = 300, 6, 32, 5120
    torch.manual_seed(0)
    x = (torch.randn(tokens, hidden) * 2).bfloat16().xpu()
    ids = torch.stack([torch.randperm(num_experts)[:topk] for _ in range(tokens)])
    if ep:
        ids = torch.where(ids < num_experts // 4, ids, -1)
    ids = ids.int().xpu()
    a_map = torch.empty(ids.numel(), dtype=torch.int32, device="xpu")
    c_map = torch.empty_like(a_map)
    counts = torch.zeros(num_experts, dtype=torch.int32, device="xpu")
    sizes = torch.zeros((num_experts, 3), dtype=torch.int32, device="xpu")
    moe_mod.prepare_moe_input(
        ids, counts, sizes, sizes.clone(), a_map, c_map, num_experts, 256, hidden
    )
    routed = int(counts.sum())
    rep_a = torch.empty(ids.numel(), hidden, dtype=x.dtype, device="xpu")
    moe_mod.scatter_tokens_to_experts(x, c_map, rep_a)
    q_ref, s_ref = sgl_per_token_group_quant_fp4(rep_a[:routed], group_size=32)
    surface_ref = pack_grouped_a_scales(s_ref.view(torch.float8_e8m0fnu), counts)
    q, surface = gather_mxfp4_quant_grouped(x, a_map, counts)
    assert torch.equal(q[:routed], q_ref)
    n = surface_ref.numel()
    assert torch.equal(
        surface.view(torch.uint8)[0, :n], surface_ref.view(torch.uint8).reshape(-1)
    )
    assert torch.count_nonzero(surface.view(torch.uint8)[0, n:]) == 0


@pytest.mark.parametrize("hidden", [64, 160, 5120])
def test_quantize_rows_matches_reference(hidden):
    """Exact: row-major E2M1 rows and biased E8M0 exponents of every token."""
    tokens = 37
    torch.manual_seed(hidden)
    x = torch.randn(tokens, hidden) * torch.logspace(-3, 3, tokens)[:, None]
    x = x.bfloat16()
    x[3] = 0
    q, s = quantize_mxfp4_rows(x.to(DEVICE))
    q_ref, s_ref = _quantize(x)
    assert torch.equal(q.cpu(), q_ref)
    assert torch.equal(s.cpu().reshape(-1), s_ref.reshape(-1))


@_xe3_only
@pytest.mark.parametrize("hidden", [64, 5120])
@pytest.mark.parametrize("ep", [False, True])
def test_prequant_gather_equals_fused_gather(hidden, ep):
    """Quantizing before a token all-gather is bit-exact with gathering bf16
    tokens and quantizing after, also from a strided packed row buffer."""
    tokens, topk, num_experts = 37, 6, 16
    counts, row_token = _routing(tokens, topk, num_experts, 4 if ep else 16, hidden)
    torch.manual_seed(hidden)
    x = torch.randn(tokens, hidden) * torch.logspace(-3, 3, tokens)[:, None]
    x = x.bfloat16().to(DEVICE)
    row_map = torch.full((tokens * topk,), 1 << 30, dtype=torch.int32)
    row_map[: row_token.numel()] = row_token
    row_map = row_map.to(DEVICE)
    m_counts = torch.tensor(counts, dtype=torch.int32, device=DEVICE)
    q_ref, s_ref = gather_mxfp4_quant_grouped(x, row_map, m_counts)
    q_rows, s_rows = quantize_mxfp4_rows(x)
    # Rows inside a wider buffer, like the packed all-gather output.
    packed = torch.cat(
        [q_rows, s_rows, torch.zeros(tokens, 48, dtype=torch.uint8, device=DEVICE)], 1
    )
    q_bytes = hidden // 2
    q, s = gather_prequant_mxfp4_grouped(
        packed[:, :q_bytes],
        packed[:, q_bytes : q_bytes + hidden // 32].contiguous(),
        row_map,
        m_counts,
    )
    routed = row_token.numel()
    assert torch.equal(q[:routed], q_ref[:routed])
    assert torch.equal(s.view(torch.uint8), s_ref.view(torch.uint8))


@_xe3_only
@pytest.mark.parametrize("producer", ["gather", "prequant", "swiglu"])
@pytest.mark.parametrize("ep", [False, True])
def test_upper_bound_launch_equals_trimmed(producer, ep):
    """set_moe_no_host_sync launches every (token, slot) row
    instead of the routed count: whole blocks past the routed rows return early,
    and the routed rows and their scales equal a launch over the routed rows."""
    tokens, topk, num_experts, hidden = 40, 6, 16, 128
    counts, row_token = _routing(tokens, topk, num_experts, 4 if ep else 16, 11)
    routed, bound = row_token.numel(), tokens * topk
    torch.manual_seed(11)
    x = (torch.randn(tokens, hidden) * 3).bfloat16().to(DEVICE)
    gate_up = (torch.randn(bound, 2 * hidden) * 3).bfloat16().to(DEVICE)
    m_counts = torch.tensor(counts, dtype=torch.int32, device=DEVICE)
    # Past the routed prefix the map holds whatever prepare_moe_input left there.
    row_map = torch.full((bound,), 1 << 30, dtype=torch.int32)
    row_map[:routed] = row_token
    row_map = row_map.to(DEVICE)

    def launch(rows):
        if producer == "gather":
            return gather_mxfp4_quant_grouped(x, row_map[:rows], m_counts)
        if producer == "prequant":
            x_q, x_s = quantize_mxfp4_rows(x)
            return gather_prequant_mxfp4_grouped(x_q, x_s, row_map[:rows], m_counts)
        return swiglu_mxfp4_quant_grouped(gate_up[:rows], m_counts, 10.0)

    q_ref, s_ref = launch(routed)
    q, s = launch(bound)
    assert q.shape[0] == bound
    assert torch.equal(q[:routed].cpu(), q_ref.cpu())
    s, s_ref = (
        s.view(torch.uint8).reshape(-1).cpu(),
        s_ref.view(torch.uint8).reshape(-1).cpu(),
    )
    # The bound's surface is longer (more worst-case padding); the routed
    # experts' blocks are a prefix and the rest stays zero.
    assert torch.equal(s[: s_ref.numel()], s_ref)
    assert torch.count_nonzero(s[s_ref.numel() :]) == 0


@_xe3_only
@pytest.mark.parametrize("producer", ["gather", "prequant", "swiglu"])
@pytest.mark.parametrize("programs", [1, 3])
def test_capped_row_programs_equal_one_per_block(monkeypatch, producer, programs):
    """set_moe_no_host_sync(surface_programs=...) caps an upper-bound launch's row
    programs; each strides over the routed blocks and writes the same rows."""
    import sgl_kernel.mxfp4_act_quant as mod

    tokens, topk, num_experts, hidden = 40, 6, 16, 128
    counts, row_token = _routing(tokens, topk, num_experts, 4, 13)
    routed, bound = row_token.numel(), tokens * topk
    torch.manual_seed(13)
    x = (torch.randn(tokens, hidden) * 3).bfloat16().to(DEVICE)
    gate_up = (torch.randn(bound, 2 * hidden) * 3).bfloat16().to(DEVICE)
    m_counts = torch.tensor(counts, dtype=torch.int32, device=DEVICE)
    row_map = torch.full((bound,), 1 << 30, dtype=torch.int32)
    row_map[:routed] = row_token
    row_map = row_map.to(DEVICE)

    def launch():
        if producer == "gather":
            return gather_mxfp4_quant_grouped(x, row_map, m_counts)
        if producer == "prequant":
            x_q, x_s = quantize_mxfp4_rows(x)
            return gather_prequant_mxfp4_grouped(x_q, x_s, row_map, m_counts)
        return swiglu_mxfp4_quant_grouped(gate_up, m_counts, 10.0)

    monkeypatch.setattr(mod, "_no_host_sync", True)
    q_ref, s_ref = launch()
    monkeypatch.setattr(mod, "_surface_programs", programs)
    q, s = launch()
    assert torch.equal(q[:routed].cpu(), q_ref[:routed].cpu())
    assert torch.equal(s.view(torch.uint8).cpu(), s_ref.view(torch.uint8).cpu())


@_xe3_only
def test_rejects_strided_surface():
    """A caller surface is indexed as a dense byte array."""
    counts, hidden = [1], 64
    gate_up = _saturated(1, hidden, 1.0).to(DEVICE)
    m_counts = torch.tensor(counts, dtype=torch.int32, device=DEVICE)
    elems = 4096  # far more than one row needs
    storage = torch.zeros(2 * elems, dtype=torch.uint8, device=DEVICE)
    with pytest.raises(ValueError, match="contiguous 1-D uint8 surface"):
        swiglu_mxfp4_quant_grouped(gate_up, m_counts, None, surface=storage[::2])
    with pytest.raises(ValueError, match="contiguous 1-D uint8 surface"):
        swiglu_mxfp4_quant_grouped(
            gate_up, m_counts, None, surface=storage.view(2, elems)
        )


@_xe3_only
@pytest.mark.parametrize("producer", ["swiglu", "gather"])
@pytest.mark.parametrize("counts", [[1000, 1], [-5, 1], [1, 1 << 30]])
def test_malformed_counts_stay_in_bounds(producer, counts):
    """Counts that are negative or sum past the rows launched must not write past
    the scale surface or the packed rows."""
    rows, hidden, guard = 1, 64, 256
    m_counts = torch.tensor(counts, dtype=torch.int32, device=DEVICE)
    elems = grouped_scale_surface_elems(rows, len(counts), hidden // 32)
    storage = torch.zeros(elems + guard, dtype=torch.uint8, device=DEVICE)
    storage[elems:] = 0x5A
    if producer == "swiglu":
        gate_up = _saturated(rows, hidden, 1.0).to(DEVICE)
        q, _ = swiglu_mxfp4_quant_grouped(
            gate_up, m_counts, None, surface=storage[:elems]
        )
    else:
        x = torch.randn(rows, hidden, device=DEVICE).bfloat16()
        row_map = torch.zeros(rows, dtype=torch.int32, device=DEVICE)
        q, _ = gather_mxfp4_quant_grouped(x, row_map, m_counts, surface=storage[:elems])
    assert q.shape == (rows, hidden // 2)
    assert torch.all(storage[elems:].cpu() == 0x5A)


def test_set_flags():
    """Off by default (other models keep the unfused path); set_* turns them on."""
    from sgl_kernel import moe_combine_triton
    from sgl_kernel import mxfp4_act_quant as act_quant

    assert not act_quant.use_fused_act_quant()
    assert not act_quant.use_fused_gather_quant()
    assert not act_quant.use_moe_no_host_sync()
    assert act_quant._max_row_programs() is None
    assert not moe_combine_triton.use_triton_combine()
    try:
        act_quant.set_moe_fused_quant(True)
        act_quant.set_moe_no_host_sync(True)
        moe_combine_triton.set_triton_combine(True)
        assert act_quant.use_fused_act_quant() and act_quant.use_fused_gather_quant()
        assert act_quant._max_row_programs() == act_quant.DEFAULT_SURFACE_PROGRAMS
        assert moe_combine_triton.use_triton_combine()
        with pytest.raises(ValueError):
            act_quant.set_moe_no_host_sync(True, surface_programs=-1)
    finally:
        act_quant.set_moe_fused_quant(False)
        act_quant.set_moe_no_host_sync(False, surface_programs=0)
        moe_combine_triton.set_triton_combine(False)


@_xe3_only
def test_rejects_strided_counts():
    counts = torch.tensor([1, 99, 1, 99], dtype=torch.int32, device=DEVICE)[::2]
    gate_up = torch.randn(2, 128, device=DEVICE).bfloat16()
    with pytest.raises(ValueError, match="is_contiguous"):
        swiglu_mxfp4_quant_grouped(gate_up, counts, None)


@pytest.mark.skipif(
    DEVICE != "xpu" or _producers_supported(),
    reason="checks that other XPUs reject the Xe3-only producers",
)
def test_grouped_producers_reject_non_xe3():
    m_counts = torch.tensor([2], dtype=torch.int32, device=DEVICE)
    x = torch.randn(2, 64, device=DEVICE).bfloat16()
    row_map = torch.zeros(2, dtype=torch.int32, device=DEVICE)
    with pytest.raises(RuntimeError, match="Xe3 only"):
        swiglu_mxfp4_quant_grouped(_saturated(2, 64, 1.0).to(DEVICE), m_counts, None)
    with pytest.raises(RuntimeError, match="Xe3 only"):
        gather_mxfp4_quant_grouped(x, row_map, m_counts)
