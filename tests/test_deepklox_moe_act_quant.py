"""gather_mxfp4_quant_deepklox / swiglu_mxfp4_quant_deepklox: the deepklox
MoE's MXFP4 A operands (packed rows + padded per-expert scale surface) in one
launch each.

Runs on XPU, or on CPU under TRITON_INTERPRET=1."""

import os

import pytest
import torch
from sgl_kernel.deepklox_moe_act_quant import (
    deepklox_surface_rows,
    gather_mxfp4_quant_deepklox,
    gather_prequant_mxfp4_deepklox,
    quantize_mxfp4_rows,
    swiglu_mxfp4_quant_deepklox,
)

if torch.xpu.is_available():
    DEVICE = "xpu"
elif os.environ.get("TRITON_INTERPRET") == "1":
    DEVICE = "cpu"
else:
    pytest.skip("needs XPU or TRITON_INTERPRET=1", allow_module_level=True)

# A gate this large saturates the sigmoid to exactly 1.0 in fp32 on any
# backend, so silu(gate) * up is gate * up and the exact tests below do not
# depend on how exp2 is computed.
SATURATED_GATE = 60.0


def _activation(gate_up, limit):
    """silu_and_mul(_clamp): clamp at bf16(limit), fp32 product, rounded once."""
    hidden = gate_up.shape[1] // 2
    gate, up = gate_up[:, :hidden].float(), gate_up[:, hidden:].float()
    if limit is not None:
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
    """deepklox A-scale surface, entry by entry: expert e's block of
    G * padded_e entries starts at G * (padded rows before e); (j, k) sits at
    j + k * padded_e; everything else is zero."""
    rows, groups = scales.shape
    out = torch.zeros(
        groups * deepklox_surface_rows(rows, len(counts)), dtype=torch.uint8
    )
    row, block = 0, 0
    for c in counts:
        padded = (c + 63) // 64 * 64
        for j in range(c):
            for k in range(groups):
                out[groups * block + k * padded + j] = scales[row + j, k]
        row, block = row + c, block + padded
    return out


def _run(gate_up, counts, limit):
    m_counts = torch.tensor(counts, dtype=torch.int32, device=DEVICE)
    q, s = swiglu_mxfp4_quant_deepklox(gate_up.to(DEVICE), m_counts, limit)
    return q.cpu(), s.view(torch.uint8).reshape(-1).cpu()


# limit 100 clamps up (|up| reaches ~300) but not the saturated gate.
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


@pytest.mark.skipif(DEVICE != "xpu", reason="compares with the SYCL kernels")
@pytest.mark.parametrize("limit", [None, 10.0])
def test_against_unfused_path(limit):
    """Against silu_and_mul(_clamp) + sgl_per_token_group_quant_fp4 +
    deepklox_pack_a_scales. With the clamp (the DeepSeek-V4.1 path) the bytes
    are identical. Without it, the SYCL silu_and_mul rounds differently from
    the fp32 product rounded once, so a few codes and block scales move."""
    from sgl_kernel import moe as moe_mod
    from sgl_kernel import sgl_per_token_group_quant_fp4

    counts, hidden = [100, 0, 37, 300, 1], 576
    torch.manual_seed(0)
    gate_up = (torch.randn(sum(counts), 2 * hidden) * 3).bfloat16().xpu()
    m_counts = torch.tensor(counts, dtype=torch.int32, device="xpu")
    act = moe_mod._moe_unfused_activation(gate_up, "silu", None, None, limit)
    q_ref, s_ref = sgl_per_token_group_quant_fp4(act, group_size=32)
    surface_ref = moe_mod._deepklox_pack_a_scales(
        s_ref.view(torch.float8_e8m0fnu), m_counts
    )
    q, surface = swiglu_mxfp4_quant_deepklox(gate_up, m_counts, limit)
    same_scale = surface.view(torch.uint8) == surface_ref.view(torch.uint8)
    same_byte = q == q_ref
    if limit is not None:
        assert bool(same_scale.all()) and bool(same_byte.all())
    else:
        assert same_scale.float().mean().item() > 0.99
        assert same_byte.float().mean().item() > 0.99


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
    q, s = gather_mxfp4_quant_deepklox(x.to(DEVICE), row_map.to(DEVICE), m_counts)
    q, s = q.cpu(), s.view(torch.uint8).reshape(-1).cpu()
    q_ref, s_ref = _quantize(x[row_token.long()])
    full = _surface(s_ref, counts)
    assert torch.equal(q[: row_token.numel()], q_ref)
    assert torch.equal(s[: full.numel()], full)
    assert torch.count_nonzero(s[full.numel() :]) == 0


@pytest.mark.skipif(DEVICE != "xpu", reason="compares with the SYCL kernels")
@pytest.mark.parametrize("ep", [False, True])
def test_gather_against_unfused_path(ep):
    """Bit-exact with prepare_moe_input + scatter_tokens_to_experts +
    sgl_per_token_group_quant_fp4 + deepklox_pack_a_scales."""
    from sgl_kernel import moe as moe_mod
    from sgl_kernel import sgl_per_token_group_quant_fp4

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
    surface_ref = moe_mod._deepklox_pack_a_scales(
        s_ref.view(torch.float8_e8m0fnu), counts
    )
    q, surface = gather_mxfp4_quant_deepklox(x, a_map, counts)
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
    q_ref, s_ref = gather_mxfp4_quant_deepklox(x, row_map, m_counts)
    q_rows, s_rows = quantize_mxfp4_rows(x)
    # Rows inside a wider buffer, like the packed all-gather output.
    packed = torch.cat(
        [q_rows, s_rows, torch.zeros(tokens, 48, dtype=torch.uint8, device=DEVICE)], 1
    )
    q_bytes = hidden // 2
    q, s = gather_prequant_mxfp4_deepklox(
        packed[:, :q_bytes],
        packed[:, q_bytes : q_bytes + hidden // 32].contiguous(),
        row_map,
        m_counts,
    )
    routed = row_token.numel()
    assert torch.equal(q[:routed], q_ref[:routed])
    assert torch.equal(s.view(torch.uint8), s_ref.view(torch.uint8))


@pytest.mark.parametrize("ep", [False, True])
def test_caller_surface_equals_own_surface(ep):
    """Scales written into a slice of a shared zeroed scratch buffer (as
    cutlass_fused_experts_mxfp4 passes them) equal the self-allocated surface."""
    from sgl_kernel.moe import _zeroed_moe_scratch

    tokens, topk, num_experts, hidden, inter = 16, 6, 16, 512, 256
    counts, row_token = _routing(tokens, topk, num_experts, 4 if ep else 16, 7)
    torch.manual_seed(7)
    x = (torch.randn(tokens, hidden) * 2).bfloat16().to(DEVICE)
    gate_up = (torch.randn(tokens * topk, 2 * inter) * 3).bfloat16().to(DEVICE)
    row_map = torch.full((tokens * topk,), 1 << 30, dtype=torch.int32)
    row_map[: row_token.numel()] = row_token
    row_map = row_map.to(DEVICE)
    m_counts = torch.tensor(counts, dtype=torch.int32, device=DEVICE)
    counts_buf, ps1, ps2, a_surface, act_surface = _zeroed_moe_scratch(
        num_experts=num_experts,
        num_rows=tokens * topk,
        k=hidden,
        n=inter,
        with_surfaces=True,
        device=torch.device(DEVICE),
    )
    pieces = [counts_buf, ps1, ps2, a_surface, act_surface]
    assert all(int(t.count_nonzero()) == 0 for t in pieces)
    assert counts_buf.dtype == ps1.dtype == torch.int32
    assert ps1.shape == ps2.shape == (num_experts, 3) and ps1.is_contiguous()
    assert a_surface.data_ptr() % 256 == 0 and act_surface.data_ptr() % 256 == 0
    assert a_surface.data_ptr() + a_surface.numel() <= act_surface.data_ptr()

    # Rows past the routed ones are never written, so only the routed rows compare.
    routed = row_token.numel()
    q_ref, s_ref = gather_mxfp4_quant_deepklox(x, row_map, m_counts)
    q, s = gather_mxfp4_quant_deepklox(x, row_map, m_counts, surface=a_surface)
    assert torch.equal(q[:routed], q_ref[:routed])
    assert torch.equal(s.view(torch.uint8), s_ref.view(torch.uint8))
    q_ref, s_ref = swiglu_mxfp4_quant_deepklox(gate_up, m_counts, 10.0)
    q, s = swiglu_mxfp4_quant_deepklox(gate_up, m_counts, 10.0, surface=act_surface)
    assert torch.equal(q[:routed], q_ref[:routed])
    assert torch.equal(s.view(torch.uint8), s_ref.view(torch.uint8))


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
            return gather_mxfp4_quant_deepklox(x, row_map[:rows], m_counts)
        if producer == "prequant":
            x_q, x_s = quantize_mxfp4_rows(x)
            return gather_prequant_mxfp4_deepklox(x_q, x_s, row_map[:rows], m_counts)
        return swiglu_mxfp4_quant_deepklox(gate_up[:rows], m_counts, 10.0)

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


@pytest.mark.parametrize("producer", ["gather", "prequant", "swiglu"])
@pytest.mark.parametrize("programs", [1, 3])
def test_capped_row_programs_equal_one_per_block(monkeypatch, producer, programs):
    """set_moe_no_host_sync(surface_programs=...) caps an upper-bound launch's row
    programs; each strides over the routed blocks and writes the same rows."""
    import sgl_kernel.deepklox_moe_act_quant as mod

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
            return gather_mxfp4_quant_deepklox(x, row_map, m_counts)
        if producer == "prequant":
            x_q, x_s = quantize_mxfp4_rows(x)
            return gather_prequant_mxfp4_deepklox(x_q, x_s, row_map, m_counts)
        return swiglu_mxfp4_quant_deepklox(gate_up, m_counts, 10.0)

    monkeypatch.setattr(mod, "_no_host_sync", True)
    q_ref, s_ref = launch()
    monkeypatch.setattr(mod, "_surface_programs", programs)
    q, s = launch()
    assert torch.equal(q[:routed].cpu(), q_ref[:routed].cpu())
    assert torch.equal(s.view(torch.uint8).cpu(), s_ref.view(torch.uint8).cpu())


def test_no_host_sync_keeps_all_rows(monkeypatch):
    """With the switch, large eager calls neither read the routed count back nor
    trim the scratch: _routed_rows keeps every row and the zeroed scratch carries
    the A-scale surfaces sized for all of them, as under graph capture."""
    import sgl_kernel.deepklox_moe_act_quant as act_quant
    from sgl_kernel.moe import (
        _DEEPKLOX_TRIM_MIN_ROWS,
        _routed_rows,
        _zeroed_moe_scratch,
    )

    num_rows = _DEEPKLOX_TRIM_MIN_ROWS * 2
    m_counts = torch.tensor([3, 0, 5], dtype=torch.int32, device=DEVICE)

    def scratch():
        return _zeroed_moe_scratch(
            num_experts=3,
            num_rows=num_rows,
            k=64,
            n=32,
            with_surfaces=True,
            device=torch.device(DEVICE),
        )

    monkeypatch.setattr(act_quant, "_no_host_sync", False)
    assert _routed_rows(m_counts, num_rows) == 8
    assert scratch()[3] is None
    monkeypatch.setattr(act_quant, "_no_host_sync", True)
    assert _routed_rows(m_counts, num_rows) == num_rows
    a_surface, act_surface = scratch()[3:]
    assert a_surface.numel() == 64 // 32 * deepklox_surface_rows(num_rows, 3)
    assert act_surface.numel() == 32 // 32 * deepklox_surface_rows(num_rows, 3)


def test_set_flags():
    """Off by default (other models keep the unfused path); set_* turns them on."""
    from sgl_kernel import deepklox_moe_act_quant as act_quant
    from sgl_kernel import moe_combine_triton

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
