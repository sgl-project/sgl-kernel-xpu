"""MXFP4 grouped-GEMM MoE permutation maps against a torch reference.

``reference_permutation`` / ``reference_scale_map`` are the torch path that
SGLang's XPU MXFP4 W4A4 MoE uses for prefill; the Triton kernels must agree
with it exactly.
"""

import math

import pytest
import torch
from sgl_kernel.mxfp4_moe_permutation import (
    mxfp4_moe_padded_rows_bound,
    mxfp4_moe_small_permutation,
    mxfp4_moe_small_permutation_supported,
    mxfp4_moe_small_permutation_with_expert,
    mxfp4_moe_write_permutation_maps,
)

pytestmark = pytest.mark.arch("xe35")

DEVICE = "xpu"


def row_alignment(hidden_size: int, intermediate_size: int) -> int:
    """Per-expert row multiple keeping both GEMMs' base pointers 64-byte aligned
    and every A-scale tile DWord-wide (SGLang's alignment rule)."""
    alignment = 4
    for elems_per_row in (
        hidden_size // 2,
        hidden_size // 32,
        intermediate_size // 2,
        intermediate_size // 32,
    ):
        alignment = math.lcm(alignment, 64 // math.gcd(64, elems_per_row))
    return alignment


def reference_permutation(topk_ids, num_experts, alignment, drop_negative_ids):
    """Torch padded permutation: ``(counts, padded_counts, dst_rows, order)``.

    Negative ids sort into a trailing bin that is neither padded nor counted,
    so their ``dst_rows`` land in the slack after the last expert block.
    """
    flat = topk_ids.flatten().long()
    num_bins = num_experts
    if drop_negative_ids:
        flat = torch.where(flat < 0, num_experts, flat)
        num_bins = num_experts + 1
    bin_counts = torch.zeros(num_bins, dtype=torch.int32, device=flat.device)
    bin_counts.scatter_add_(0, flat, torch.ones_like(flat, dtype=torch.int32))
    counts = bin_counts[:num_experts]
    padded = (counts + alignment - 1) // alignment * alignment
    block_starts = torch.cumsum(padded, 0, dtype=torch.int32) - padded
    token_starts = torch.cumsum(bin_counts, 0, dtype=torch.int32) - bin_counts
    bin_starts = block_starts
    if drop_negative_ids:
        bin_starts = torch.cat(
            (block_starts, padded.sum(0, keepdim=True, dtype=torch.int32))
        )
    order = torch.argsort(flat, stable=True)
    sorted_experts = flat[order]
    rank = (
        torch.arange(flat.numel(), dtype=torch.int32, device=flat.device)
        - token_starts[sorted_experts]
    )
    dst_rows = (bin_starts[sorted_experts] + rank).long()
    return counts, padded, dst_rows, order


def reference_scale_map(counts, padded, num_rows):
    num_experts = counts.numel()
    ends = torch.cumsum(padded, 0, dtype=torch.int32)
    starts = ends - padded
    rows = torch.arange(num_rows, dtype=torch.int32, device=counts.device)
    expert = torch.searchsorted(ends, rows, right=True)
    in_block = expert < num_experts
    expert = expert.clamp_(max=num_experts - 1)
    start = starts[expert]
    block_rows = padded[expert]
    block_rows = torch.where(rows - start >= counts[expert], -block_rows, block_rows)
    return torch.stack(
        (
            torch.where(in_block, start, rows),
            torch.where(in_block, block_rows, torch.zeros_like(block_rows)),
        ),
        dim=1,
    )


def reference_row_expert(counts, padded, num_rows):
    """``row_expert[r]``: the expert owning padded row ``r`` (pad rows take
    their block's expert; slack past the last block takes expert 0) -- same
    block-membership logic as ``reference_scale_map``, just returning the
    expert id itself instead of ``(start, rows)``.
    """
    num_experts = counts.numel()
    ends = torch.cumsum(padded, 0, dtype=torch.int32)
    rows = torch.arange(num_rows, dtype=torch.int32, device=counts.device)
    expert = torch.searchsorted(ends, rows, right=True)
    in_block = expert < num_experts
    expert = expert.clamp_(max=num_experts - 1)
    return torch.where(in_block, expert, torch.zeros_like(expert)).to(torch.int32)


def make_routing(tokens, topk, num_experts, ep_size, seed):
    """Distinct experts per token; with ``ep_size > 1`` the ids are rank 1's
    local view (other ranks' experts set to -1)."""
    torch.manual_seed(seed)
    global_ids = torch.stack(
        [torch.randperm(num_experts, device=DEVICE)[:topk] for _ in range(tokens)]
    ).to(torch.int32)
    num_local = num_experts // ep_size
    if ep_size == 1:
        return global_ids, num_local
    local = global_ids - num_local
    local = torch.where((local >= 0) & (local < num_local), local, -1)
    return local.to(torch.int32), num_local


def num_padded_rows(routed_rows, num_experts, alignment):
    return mxfp4_moe_padded_rows_bound(routed_rows, num_experts, alignment)


@pytest.mark.parametrize("ep_size", [1, 2, 4])
@pytest.mark.parametrize("tokens", [8, 24, 300])
def test_write_permutation_maps_matches_reference(tokens, ep_size):
    topk = 4
    ids, num_local = make_routing(tokens, topk, 16, ep_size, seed=3)
    alignment = row_alignment(512, 256)
    routed_rows = tokens * topk
    num_rows = num_padded_rows(routed_rows, num_local, alignment)
    flat = ids.flatten().long()
    dropped = flat < 0

    counts, padded, dst_rows, order = reference_permutation(
        ids, num_local, alignment, drop_negative_ids=ep_size > 1
    )
    perm_src = torch.zeros(num_rows, dtype=torch.int32, device=DEVICE)
    e2p = torch.empty(routed_rows, dtype=torch.int32, device=DEVICE)
    mxfp4_moe_write_permutation_maps(order, dst_rows, perm_src, e2p, topk)

    # expanded_to_permuted is the inverse of (order -> dst_rows).
    want_e2p = torch.empty_like(e2p).scatter_(0, order, dst_rows.to(torch.int32))
    assert torch.equal(e2p, want_e2p)
    # Each routed pair owns a unique row inside its expert's real-token range.
    routed = e2p[~dropped].long()
    assert routed.unique().numel() == routed.numel()
    starts = torch.cumsum(padded.long(), 0) - padded.long()
    expert = flat[~dropped]
    assert bool((routed >= starts[expert]).all())
    assert bool((routed < starts[expert] + counts.long()[expert]).all())
    token = torch.arange(routed_rows, device=DEVICE)[~dropped] // topk
    assert torch.equal(perm_src.long()[routed], token)
    assert bool((dst_rows < num_rows).all())

    # Without the inverse map only perm_src is written.
    perm_src_only = torch.zeros_like(perm_src)
    mxfp4_moe_write_permutation_maps(order, dst_rows, perm_src_only, None, topk)
    assert torch.equal(perm_src_only, perm_src)


@pytest.mark.parametrize("ep_size", [1, 2, 4])
@pytest.mark.parametrize("num_experts,tokens", [(8, 24), (16, 8), (16, 24), (64, 24)])
def test_small_permutation_matches_reference(num_experts, tokens, ep_size):
    topk = 4
    ids, num_local = make_routing(tokens, topk, num_experts, ep_size, seed=1)
    alignment = row_alignment(512, 256)
    routed_rows = tokens * topk
    assert mxfp4_moe_small_permutation_supported(routed_rows, num_local)
    num_rows = num_padded_rows(routed_rows, num_local, alignment)
    dropped = ids.flatten() < 0

    counts, padded, dst_rows, order = reference_permutation(
        ids, num_local, alignment, drop_negative_ids=ep_size > 1
    )
    want_e2p = torch.empty(routed_rows, dtype=torch.int32, device=DEVICE)
    want_e2p.scatter_(0, order, dst_rows.to(torch.int32))
    want_e2p.masked_fill_(dropped, -1)
    want_src = torch.zeros(num_rows, dtype=torch.int32, device=DEVICE)
    mxfp4_moe_write_permutation_maps(order, dst_rows, want_src, None, topk)
    want_src[dst_rows[dropped[order]]] = 0  # dropped slots take no row

    got_padded, got_src, got_e2p, got_map = mxfp4_moe_small_permutation(
        ids, num_local, alignment, num_rows
    )
    assert torch.equal(got_padded, padded)
    assert torch.equal(got_e2p, want_e2p)
    assert torch.equal(got_src, want_src)
    assert torch.equal(got_map, reference_scale_map(counts, padded, num_rows))


@pytest.mark.parametrize("ep_size", [1, 2, 4])
@pytest.mark.parametrize("num_experts,tokens", [(8, 24), (16, 8), (16, 24), (64, 24)])
def test_small_permutation_with_expert_matches_reference(num_experts, tokens, ep_size):
    """``mxfp4_moe_small_permutation_with_expert`` must agree with
    ``mxfp4_moe_small_permutation`` on every shared output, and its extra
    ``row_expert`` output must match the torch reference block-membership
    computation.
    """
    topk = 4
    ids, num_local = make_routing(tokens, topk, num_experts, ep_size, seed=1)
    alignment = row_alignment(512, 256)
    routed_rows = tokens * topk
    assert mxfp4_moe_small_permutation_supported(routed_rows, num_local)
    num_rows = num_padded_rows(routed_rows, num_local, alignment)

    counts, padded, _, _ = reference_permutation(
        ids, num_local, alignment, drop_negative_ids=ep_size > 1
    )

    base_padded, base_src, base_e2p, base_map = mxfp4_moe_small_permutation(
        ids, num_local, alignment, num_rows
    )
    got_padded, got_src, got_e2p, got_map, got_row_expert = (
        mxfp4_moe_small_permutation_with_expert(ids, num_local, alignment, num_rows)
    )
    # The shared outputs must be byte for byte identical to the plain
    # variant -- WRITE_ROW_EXPERT must not perturb anything else.
    assert torch.equal(got_padded, base_padded)
    assert torch.equal(got_src, base_src)
    assert torch.equal(got_e2p, base_e2p)
    assert torch.equal(got_map, base_map)
    assert torch.equal(got_row_expert, reference_row_expert(counts, padded, num_rows))


def test_small_permutation_supported_bounds():
    assert mxfp4_moe_small_permutation_supported(256, 1024)
    assert not mxfp4_moe_small_permutation_supported(257, 64)
    assert not mxfp4_moe_small_permutation_supported(8, 2048)
    assert not mxfp4_moe_small_permutation_supported(8, 48)  # not a power of two
    assert not mxfp4_moe_small_permutation_supported(8, 0)
    assert not mxfp4_moe_small_permutation_supported(-1, 8)
    ids = torch.zeros(8, 4, dtype=torch.int32, device=DEVICE)
    with pytest.raises(ValueError, match="unsupported small permutation"):
        mxfp4_moe_small_permutation(ids, 48, 4, 64)
    with pytest.raises(ValueError, match="unsupported small permutation"):
        mxfp4_moe_small_permutation(ids, 0, 4, 64)


def test_small_permutation_rejects_short_row_capacity():
    # One routed pair padded to 4 rows must not fit in a 1-row allocation.
    assert mxfp4_moe_padded_rows_bound(1, 1, 4) == 4
    ids = torch.zeros(1, 1, dtype=torch.int32, device=DEVICE)
    with pytest.raises(ValueError, match="below the padded row bound"):
        mxfp4_moe_small_permutation(ids, 1, 4, 1)
    for alignment in (0, 1, 2, 6):
        with pytest.raises(
            ValueError, match="alignment must be a positive multiple of 4"
        ):
            mxfp4_moe_small_permutation(ids, 1, alignment, 64)
    padded, perm_src, e2p, scale_map = mxfp4_moe_small_permutation(ids, 1, 4, 4)
    assert padded.tolist() == [4]
    assert perm_src.tolist() == [0, 0, 0, 0]
    assert e2p.tolist() == [0]
    assert scale_map.tolist() == [[0, 4], [0, -4], [0, -4], [0, -4]]


def test_write_permutation_maps_rejects_bad_inputs():
    order = torch.arange(8, dtype=torch.int64, device=DEVICE)
    perm_src = torch.zeros(8, dtype=torch.int32, device=DEVICE)
    with pytest.raises(ValueError, match="invalid MXFP4 MoE permutation map"):
        mxfp4_moe_write_permutation_maps(order.int(), order, perm_src, None, 4)
    with pytest.raises(ValueError, match="invalid MXFP4 MoE permutation map"):
        mxfp4_moe_write_permutation_maps(order, order, perm_src, None, 3)
