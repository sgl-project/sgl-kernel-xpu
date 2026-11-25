"""Benchmark the MXFP4 grouped-GEMM MoE permutation maps on Muse-Spark-Open shapes.

Muse-Spark-Open routes each token to 8 of 256 experts (expert hidden 4096,
intermediate 4096). At TP4 the experts are either split by intermediate (EP1:
256 local experts, intermediate 1024) or by expert (EP4: 64 local experts, the
other ranks' slots dropped as -1). Both give a 4-row per-expert alignment.

- decode (B <= 32, <= 256 pairs): ``mxfp4_moe_small_permutation`` (one launch)
  against the torch path it replaces (padded permutation + the map scatters +
  the scale map).
- prefill (B tokens of an 8192-token prompt): ``mxfp4_moe_write_permutation_maps``
  against the two equivalent torch index scatters, both into outputs
  initialized outside the timed call.

Every case checks the kernel's maps against torch before timing. Requires XPU.
"""

import argparse

import torch
from sgl_kernel.mxfp4_moe_permutation import (
    mxfp4_moe_padded_rows_bound,
    mxfp4_moe_small_permutation,
    mxfp4_moe_small_permutation_supported,
    mxfp4_moe_write_permutation_maps,
)
from triton.testing import do_bench

TOPK = 8
NUM_EXPERTS = 256
ALIGNMENT = 4
# ep size -> (local experts, ids dropped as -1 for the other ranks' experts)
EP = {1: NUM_EXPERTS, 4: NUM_EXPERTS // 4}
DECODE_TOKENS = [1, 8, 16, 32]
PREFILL_TOKENS = [4096, 8192]


QUANTILES = [0.5, 0.2, 0.8]


def measure(fn):
    """Median, p20 and p80 milliseconds from ``triton.testing.do_bench``."""
    return do_bench(fn, quantiles=QUANTILES)


def fmt(times):
    median, p20, p80 = (t * 1e3 for t in times)
    return f"{median:.1f} us [{p20:.1f}, {p80:.1f}]"


def routing(tokens, ep_size):
    """Rank 1's local view of a distinct-expert top-8 routing."""
    scores = torch.rand(tokens, NUM_EXPERTS, device="xpu")
    ids = scores.topk(TOPK, dim=1).indices.to(torch.int32)
    num_local = EP[ep_size]
    if ep_size == 1:
        return ids, num_local
    local = ids - num_local
    return torch.where((local >= 0) & (local < num_local), local, -1), num_local


def torch_permutation(topk_ids, num_experts, drop):
    """The torch padded permutation SGLang uses for prefill."""
    flat = topk_ids.flatten().long()
    num_bins = num_experts
    if drop:
        flat = torch.where(flat < 0, num_experts, flat)
        num_bins += 1
    bin_counts = torch.zeros(num_bins, dtype=torch.int32, device=flat.device)
    bin_counts.scatter_add_(0, flat, torch.ones_like(flat, dtype=torch.int32))
    counts = bin_counts[:num_experts]
    padded = (counts + ALIGNMENT - 1) // ALIGNMENT * ALIGNMENT
    block_starts = torch.cumsum(padded, 0, dtype=torch.int32) - padded
    token_starts = torch.cumsum(bin_counts, 0, dtype=torch.int32) - bin_counts
    bin_starts = block_starts
    if drop:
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


def torch_scale_map(counts, padded, num_rows):
    ends = torch.cumsum(padded, 0, dtype=torch.int32)
    starts = ends - padded
    rows = torch.arange(num_rows, dtype=torch.int32, device=counts.device)
    expert = torch.searchsorted(ends, rows, right=True)
    in_block = expert < counts.numel()
    expert = expert.clamp_(max=counts.numel() - 1)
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


def torch_maps(order, dst_rows, num_rows, topk):
    perm_src = torch.zeros(num_rows, dtype=torch.int32, device=order.device)
    perm_src[dst_rows] = (order // topk).to(torch.int32)
    e2p = torch.empty(order.numel(), dtype=torch.int32, device=order.device)
    e2p.scatter_(0, order, dst_rows.to(torch.int32))
    return perm_src, e2p


def torch_scatter_into(order, dst_rows, perm_src, e2p, topk):
    """The torch scatters ``mxfp4_moe_write_permutation_maps`` replaces, into
    caller-initialized outputs as the kernel writes them."""
    perm_src[dst_rows] = (order // topk).to(torch.int32)
    e2p.scatter_(0, order, dst_rows.to(torch.int32))


def torch_decode_path(ids, num_local, drop, num_rows):
    counts, padded, dst_rows, order = torch_permutation(ids, num_local, drop)
    perm_src, e2p = torch_maps(order, dst_rows, num_rows, TOPK)
    if drop:
        e2p.masked_fill_(ids.flatten() < 0, -1)
    return padded, perm_src, e2p, torch_scale_map(counts, padded, num_rows)


def run_decode(ep_sizes):
    for ep_size in ep_sizes:
        for tokens in DECODE_TOKENS:
            ids, num_local = routing(tokens, ep_size)
            pairs = ids.numel()
            assert mxfp4_moe_small_permutation_supported(pairs, num_local)
            num_rows = mxfp4_moe_padded_rows_bound(pairs, num_local, ALIGNMENT)
            drop = ep_size > 1
            want = torch_decode_path(ids, num_local, drop, num_rows)
            got = mxfp4_moe_small_permutation(ids, num_local, ALIGNMENT, num_rows)
            assert torch.equal(got[0], want[0]) and torch.equal(got[2], want[2])
            assert torch.equal(got[3], want[3])
            routed = got[2][got[2] >= 0].long()
            assert torch.equal(got[1][routed], want[1][routed])
            torch_t = measure(lambda: torch_decode_path(ids, num_local, drop, num_rows))
            kernel_t = measure(
                lambda: mxfp4_moe_small_permutation(ids, num_local, ALIGNMENT, num_rows)
            )
            print(
                f"decode EP{ep_size} B={tokens} pairs={pairs} experts={num_local}: "
                f"torch={fmt(torch_t)}, small_permutation={fmt(kernel_t)} "
                f"({torch_t[0] / kernel_t[0]:.1f}x)"
            )


def run_prefill(ep_sizes):
    for ep_size in ep_sizes:
        for tokens in PREFILL_TOKENS:
            ids, num_local = routing(tokens, ep_size)
            pairs = ids.numel()
            num_rows = mxfp4_moe_padded_rows_bound(pairs, num_local, ALIGNMENT)
            _, _, dst_rows, order = torch_permutation(ids, num_local, ep_size > 1)
            want_src, want_e2p = torch_maps(order, dst_rows, num_rows, TOPK)
            perm_src = torch.zeros(num_rows, dtype=torch.int32, device="xpu")
            e2p = torch.empty(pairs, dtype=torch.int32, device="xpu")
            mxfp4_moe_write_permutation_maps(order, dst_rows, perm_src, e2p, TOPK)
            assert torch.equal(perm_src, want_src) and torch.equal(e2p, want_e2p)
            # Both sides write into outputs initialized outside the timed call.
            torch_src = torch.zeros_like(perm_src)
            torch_e2p = torch.empty_like(e2p)
            torch_t = measure(
                lambda: torch_scatter_into(order, dst_rows, torch_src, torch_e2p, TOPK)
            )
            kernel_t = measure(
                lambda: mxfp4_moe_write_permutation_maps(
                    order, dst_rows, perm_src, e2p, TOPK
                )
            )
            print(
                f"prefill EP{ep_size} tokens={tokens} pairs={pairs} "
                f"experts={num_local}: torch_scatter={fmt(torch_t)}, "
                f"write_permutation_maps={fmt(kernel_t)} "
                f"({torch_t[0] / kernel_t[0]:.1f}x)"
            )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=["decode", "prefill", "all"], default="all")
    parser.add_argument("--ep", type=int, choices=sorted(EP), nargs="+", default=[1, 4])
    args = parser.parse_args()
    torch.manual_seed(42)
    if args.phase in ("decode", "all"):
        run_decode(args.ep)
    if args.phase in ("prefill", "all"):
        run_prefill(args.ep)


if __name__ == "__main__":
    main()
