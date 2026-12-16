from itertools import product

import pandas as pd
import torch
import triton
from sgl_kernel import (
    fast_topk_transform_fused,
    fast_topk_transform_ragged_fused,
    fast_topk_v2,
    topk_among_blocks,
    topk_transform,
    topk_transform_paged,
    topk_transform_ragged,
)

# Sweep configuration (skip bs=1 per request).
batch_size_range = [132, 256, 4096]
topk_range = [512, 2048]
fused_topk_range = [2048]
seq_len_range = [2048, 4096, 16384, 65536]
has_row_starts_range = [True, False]
transform_topk_range = [512, 1024]
transform_seq_len_range = [4096, 16384, 65536]
page_size_range = [64, 256]
ragged_topk_range = [512, 1024, 2048]
AMONG_BLOCK_DTYPES = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
}
# DSv4.1: index_topk=512, candidate_topk_blocks=2048, candidate_block_size=8.
among_batch_size_range = [32, 132]
among_width_range = [16384, 65536]
among_block_count_range = [64, 512, 2048]
among_block_size_range = [8]
among_topk_range = [512]
# Candidate source: block maxima of a row, block_size=1, top candidate_topk_blocks.
among_source_topk = 2048
among_dtype_range = ["float32"]
AMONG_INDEX_DTYPES = {"int32": torch.int32, "int64": torch.int64}
among_index_dtype_range = ["int32", "int64"]


def _torch_topk_among_blocks(
    scores: torch.Tensor,
    blocks: torch.Tensor,
    topk: int,
    block_size: int,
) -> torch.Tensor:
    batch_size = scores.shape[0]
    offsets = torch.arange(block_size, device=scores.device)
    positions = (blocks.unsqueeze(-1) * block_size + offsets).reshape(batch_size, -1)
    candidate_scores = scores.float().gather(1, positions)
    selected = torch.topk(candidate_scores, topk, dim=-1, sorted=False).indices
    return positions.gather(1, selected)


def build_configs(
    batch_size_range=batch_size_range,
    topk_range=topk_range,
    fused_topk_range=fused_topk_range,
    seq_len_range=seq_len_range,
    transform_topk_range=transform_topk_range,
    transform_seq_len_range=transform_seq_len_range,
    page_size_range=page_size_range,
    ragged_topk_range=ragged_topk_range,
    among_batch_size_range=among_batch_size_range,
    among_width_range=among_width_range,
    among_block_count_range=among_block_count_range,
    among_block_size_range=among_block_size_range,
    among_topk_range=among_topk_range,
    among_dtype_range=among_dtype_range,
    among_index_dtype_range=among_index_dtype_range,
):
    topk_configs = [
        (bs, topk, seq_len, has_row_starts)
        for bs, topk, seq_len, has_row_starts in product(
            batch_size_range, topk_range, seq_len_range, has_row_starts_range
        )
    ]
    fused_configs = [
        (bs, k, seq_len, mode)
        for bs, k, seq_len, mode in product(
            batch_size_range,
            fused_topk_range,
            seq_len_range,
            ["extend", "decode", "target_verify"],
        )
    ]
    topk_transform_configs = [
        (bs, topk, seq_len, page_size)
        for bs, topk, seq_len, page_size in product(
            batch_size_range,
            transform_topk_range,
            transform_seq_len_range,
            page_size_range,
        )
    ]
    topk_transform_ragged_configs = [
        (bs, topk, seq_len, has_row_starts)
        for bs, topk, seq_len, has_row_starts in product(
            batch_size_range,
            ragged_topk_range,
            seq_len_range,
            has_row_starts_range,
        )
    ]
    topk_transform_ragged_fused_configs = [
        (bs, topk, seq_len, has_row_starts)
        for bs, topk, seq_len, has_row_starts in product(
            batch_size_range, fused_topk_range, seq_len_range, has_row_starts_range
        )
    ]
    topk_among_blocks_configs = [
        (bs, width, block_count, block_size, topk, dtype, index_dtype)
        for bs, width, block_count, block_size, topk, dtype, index_dtype in product(
            among_batch_size_range,
            among_width_range,
            among_block_count_range,
            among_block_size_range,
            among_topk_range,
            among_dtype_range,
            among_index_dtype_range,
        )
        if width % block_size == 0
        and block_count <= width // block_size
        and topk <= block_count * block_size
    ]
    topk_among_blocks_configs += [
        (bs, width // 8, width // 8, 1, among_source_topk, dtype, index_dtype)
        for bs, width, dtype, index_dtype in product(
            among_batch_size_range,
            among_width_range,
            among_dtype_range,
            among_index_dtype_range,
        )
        if among_source_topk <= width // 8
    ]

    return (
        topk_configs,
        fused_configs,
        topk_transform_configs,
        topk_transform_ragged_configs,
        topk_transform_ragged_fused_configs,
        topk_among_blocks_configs,
    )


(
    topk_configs,
    fused_configs,
    topk_transform_configs,
    topk_transform_ragged_configs,
    topk_transform_ragged_fused_configs,
    topk_among_blocks_configs,
) = build_configs()

all_results = []


@triton.testing.perf_report(
    triton.testing.Benchmark(
        x_names=[
            "bs",
            "width",
            "block_count",
            "block_size",
            "topk",
            "dtype",
            "index_dtype",
        ],
        x_vals=topk_among_blocks_configs,
        line_arg="provider",
        line_vals=["sgl_kernel", "torch"],
        line_names=["SGL Kernel", "PyTorch"],
        styles=[("blue", "-"), ("green", "--")],
        ylabel="Time (ms)",
        plot_name="topk-among-blocks-performance",
        args={},
    )
)
def benchmark_topk_among_blocks(
    bs, width, block_count, block_size, topk, dtype, index_dtype, provider
):
    torch.manual_seed(42)
    torch.xpu.manual_seed_all(42)
    total_blocks = width // block_size
    meta_dtype = AMONG_INDEX_DTYPES[index_dtype]
    scores = torch.randn(bs, width, dtype=AMONG_BLOCK_DTYPES[dtype], device="xpu")
    blocks = torch.stack(
        [torch.randperm(total_blocks)[:block_count] for _ in range(bs)]
    ).to(device="xpu", dtype=meta_dtype)
    lengths = torch.full((bs,), width, dtype=meta_dtype, device="xpu")

    if provider == "sgl_kernel":
        fn = lambda: topk_among_blocks(scores, lengths, blocks, topk, block_size)
        expected = _torch_topk_among_blocks(scores, blocks, topk, block_size)
        actual = fn()
        assert actual.shape == expected.shape
        assert actual.dtype == expected.dtype
        assert actual.device == expected.device
        assert ((actual >= 0) & (actual < width)).all()
        assert (actual < lengths.unsqueeze(1)).all()
        assert (
            (actual.unsqueeze(-1) // block_size == blocks.unsqueeze(1))
            .any(dim=-1)
            .all()
        )
        sorted_indices = torch.sort(actual, dim=-1).values
        assert (sorted_indices[:, 1:] != sorted_indices[:, :-1]).all()
        actual_scores = scores.float().gather(1, actual)
        expected_scores = scores.float().gather(1, expected)
        torch.testing.assert_close(
            torch.sort(actual_scores, dim=-1).values,
            torch.sort(expected_scores, dim=-1).values,
            rtol=0,
            atol=0,
        )
    else:
        fn = lambda: _torch_topk_among_blocks(scores, blocks, topk, block_size)

    for _ in range(5):
        fn()
    torch.xpu.synchronize()
    ms, _, _ = triton.testing.do_bench(
        fn, quantiles=[0.5, 0.25, 0.75], return_mode="median"
    )
    torch.xpu.empty_cache()
    all_results.append(
        {
            "op": "topk_among_blocks",
            "bs": bs,
            "width": width,
            "block_count": block_count,
            "block_size": block_size,
            "topk": topk,
            "dtype": dtype,
            "index_dtype": index_dtype,
            "provider": provider,
            "ms": ms,
        }
    )
    return ms


@triton.testing.perf_report(
    triton.testing.Benchmark(
        x_names=["bs", "topk", "seq_len", "has_row_starts"],
        x_vals=topk_configs,
        line_arg="provider",
        line_vals=["sgl_kernel"],
        line_names=["SGL Kernel"],
        styles=[("blue", "-")],
        ylabel="Time (ms)",
        plot_name="fast-topk-v2-performance",
        args={},
    )
)
def benchmark_fast_topk_v2(bs, topk, seq_len, has_row_starts, provider):
    print(
        f"benchmark fast_topk_v2 {provider} bs={bs} topk={topk} seq_len={seq_len} "
        f"has_row_starts={has_row_starts}"
    )
    torch.xpu.manual_seed_all(42)

    score = torch.randn(
        bs,
        seq_len + (2048 if has_row_starts else 0),
        dtype=torch.float32,
        device="xpu",
    )
    lengths = torch.full((bs,), seq_len, dtype=torch.int32, device="xpu")
    if has_row_starts:
        row_starts = torch.randint(0, 2048, (bs,), dtype=torch.int32, device="xpu")
    else:
        row_starts = None

    fn = lambda: fast_topk_v2(score, lengths, topk, row_starts=row_starts)

    # Warmup
    for _ in range(5):
        fn()
    torch.xpu.synchronize()

    quantiles = [0.5, 0.25, 0.75]
    ms, _, _ = triton.testing.do_bench(fn, quantiles=quantiles, return_mode="median")

    torch.xpu.empty_cache()

    total_bytes = score.numel() * score.element_size()
    bandwidth_gb_s = total_bytes / (ms / 1e3) / 1e9

    all_results.append(
        {
            "op": "fast_topk_v2",
            "bs": bs,
            "topk": topk,
            "seq_len": seq_len,
            "has_row_starts": has_row_starts,
            "provider": provider,
            "bandwidth_gb_s": bandwidth_gb_s,
            "ms": ms,
        }
    )
    return ms


@triton.testing.perf_report(
    triton.testing.Benchmark(
        x_names=["bs", "k", "seq_len", "mode"],
        x_vals=fused_configs,
        line_arg="provider",
        line_vals=["sgl_kernel"],
        line_names=["SGL Kernel"],
        styles=[("blue", "-")],
        ylabel="Time (ms)",
        plot_name="fast-topk-transform-fused-performance",
        args={},
    )
)
def benchmark_fast_topk_transform_fused(bs, k, seq_len, mode, provider):
    print(
        f"benchmark fast_topk_transform_fused {provider} bs={bs} k={k} "
        f"seq_len={seq_len} mode={mode}"
    )
    torch.xpu.manual_seed_all(42)

    if mode == "decode":
        step = 1
    else:
        step = 4 if bs % 4 == 0 else 1
    num_tokens = bs
    bs_eff = bs // step

    if mode == "extend":
        row_starts = torch.randint(0, 2048, (bs_eff,), dtype=torch.int32, device="xpu")
    else:
        row_starts = None

    score = torch.randn(
        bs_eff,
        seq_len + (2048 if row_starts is not None else 0),
        dtype=torch.float32,
        device="xpu",
    )
    lengths = torch.full((bs_eff,), seq_len, dtype=torch.int32, device="xpu")
    cu_seqlens_q = torch.arange(
        0, num_tokens + 1, step=step, dtype=torch.int32, device="xpu"
    )
    src_page_table = torch.arange(0, seq_len, dtype=torch.int32, device="xpu")
    src_page_table = src_page_table.unsqueeze(0).expand(bs_eff, -1).contiguous()

    fn = lambda: fast_topk_transform_fused(
        score=score,
        lengths=lengths,
        page_table_size_1=src_page_table,
        cu_seqlens_q=cu_seqlens_q,
        topk=k,
        row_starts=row_starts,
    )

    for _ in range(5):
        fn()
    torch.xpu.synchronize()

    quantiles = [0.5, 0.25, 0.75]
    ms, _, _ = triton.testing.do_bench(fn, quantiles=quantiles, return_mode="median")

    torch.xpu.empty_cache()

    total_bytes = score.numel() * score.element_size()
    bandwidth_gb_s = total_bytes / (ms / 1e3) / 1e9

    all_results.append(
        {
            "op": "fast_topk_transform_fused",
            "bs": bs,
            "k": k,
            "seq_len": seq_len,
            "mode": mode,
            "provider": provider,
            "bandwidth_gb_s": bandwidth_gb_s,
            "ms": ms,
        }
    )
    return ms


@triton.testing.perf_report(
    triton.testing.Benchmark(
        x_names=["bs", "k", "seq_len", "has_row_starts"],
        x_vals=topk_transform_ragged_fused_configs,
        line_arg="provider",
        line_vals=["sgl_kernel"],
        line_names=["SGL Kernel"],
        styles=[("blue", "-")],
        ylabel="Time (ms)",
        plot_name="fast-topk-transform-ragged-fused-performance",
        args={},
    )
)
def benchmark_fast_topk_transform_ragged_fused(
    bs, k, seq_len, has_row_starts, provider
):
    print(
        f"benchmark fast_topk_transform_ragged_fused {provider} bs={bs} k={k} "
        f"seq_len={seq_len} has_row_starts={has_row_starts}"
    )
    torch.xpu.manual_seed_all(42)

    score = torch.randn(
        bs,
        seq_len + (2048 if has_row_starts else 0),
        dtype=torch.float32,
        device="xpu",
    )
    if has_row_starts:
        row_starts = torch.randint(0, 2048, (bs,), dtype=torch.int32, device="xpu")
    else:
        row_starts = None
    lengths = torch.full((bs,), seq_len, dtype=torch.int32, device="xpu")
    topk_indices_offset = torch.randint(0, 1024, (bs,), dtype=torch.int32, device="xpu")

    fn = lambda: fast_topk_transform_ragged_fused(
        score=score,
        lengths=lengths,
        topk_indices_offset=topk_indices_offset,
        topk=k,
        row_starts=row_starts,
    )

    for _ in range(5):
        fn()
    torch.xpu.synchronize()

    quantiles = [0.5, 0.25, 0.75]
    ms, _, _ = triton.testing.do_bench(fn, quantiles=quantiles, return_mode="median")

    torch.xpu.empty_cache()

    total_bytes = score.numel() * score.element_size()
    bandwidth_gb_s = total_bytes / (ms / 1e3) / 1e9

    all_results.append(
        {
            "op": "fast_topk_transform_ragged_fused",
            "bs": bs,
            "k": k,
            "seq_len": seq_len,
            "has_row_starts": has_row_starts,
            "provider": provider,
            "bandwidth_gb_s": bandwidth_gb_s,
            "ms": ms,
        }
    )
    return ms


@triton.testing.perf_report(
    triton.testing.Benchmark(
        x_names=["bs", "topk", "seq_len", "page_size"],
        x_vals=topk_transform_configs,
        line_arg="provider",
        line_vals=["sgl_kernel"],
        line_names=["SGL Kernel"],
        styles=[("blue", "-")],
        ylabel="Time (ms)",
        plot_name="topk-transform-performance",
        args={},
    )
)
def benchmark_topk_transform(bs, topk, seq_len, page_size, provider):
    print(
        f"benchmark topk_transform {provider} bs={bs} topk={topk} "
        f"seq_len={seq_len} page_size={page_size}"
    )
    torch.xpu.manual_seed_all(42)

    score = torch.randn(bs, seq_len, dtype=torch.float32, device="xpu")
    lengths = torch.full((bs,), seq_len, dtype=torch.int32, device="xpu")
    num_pages = (seq_len + page_size - 1) // page_size
    page_table = (
        torch.arange(0, num_pages, dtype=torch.int32, device="xpu")
        .unsqueeze(0)
        .expand(bs, -1)
        .contiguous()
    )
    out_page = torch.full((bs, topk), -1, dtype=torch.int32, device="xpu")

    fn = lambda: topk_transform(score, lengths, page_table, out_page, page_size, None)

    for _ in range(5):
        fn()
    torch.xpu.synchronize()

    quantiles = [0.5, 0.25, 0.75]
    ms, _, _ = triton.testing.do_bench(fn, quantiles=quantiles, return_mode="median")

    torch.xpu.empty_cache()

    total_bytes = score.numel() * score.element_size()
    bandwidth_gb_s = total_bytes / (ms / 1e3) / 1e9

    all_results.append(
        {
            "op": "topk_transform",
            "bs": bs,
            "topk": topk,
            "seq_len": seq_len,
            "page_size": page_size,
            "provider": provider,
            "bandwidth_gb_s": bandwidth_gb_s,
            "ms": ms,
        }
    )
    return ms


@triton.testing.perf_report(
    triton.testing.Benchmark(
        x_names=["bs", "topk", "seq_len", "page_size"],
        x_vals=topk_transform_configs,
        line_arg="provider",
        line_vals=["sgl_kernel"],
        line_names=["SGL Kernel"],
        styles=[("blue", "-")],
        ylabel="Time (ms)",
        plot_name="topk-transform-paged-performance",
        args={},
    )
)
def benchmark_topk_transform_paged(bs, topk, seq_len, page_size, provider):
    print(
        f"benchmark topk_transform_paged {provider} bs={bs} topk={topk} "
        f"seq_len={seq_len} page_size={page_size}"
    )
    torch.xpu.manual_seed_all(42)

    score = torch.randn(bs, seq_len, dtype=torch.float32, device="xpu")
    lengths = torch.full((bs,), seq_len, dtype=torch.int32, device="xpu")
    num_pages = (seq_len + page_size - 1) // page_size
    page_table = (
        torch.arange(0, num_pages, dtype=torch.int32, device="xpu")
        .unsqueeze(0)
        .expand(bs, -1)
        .contiguous()
    )
    out_page = torch.full((bs, topk), -1, dtype=torch.int32, device="xpu")
    metadata = torch.empty((0,), dtype=torch.int32, device="cpu")

    fn = lambda: topk_transform_paged(
        score, lengths, page_table, out_page, page_size, metadata
    )

    for _ in range(5):
        fn()
    torch.xpu.synchronize()

    quantiles = [0.5, 0.25, 0.75]
    ms, _, _ = triton.testing.do_bench(fn, quantiles=quantiles, return_mode="median")

    torch.xpu.empty_cache()

    total_bytes = score.numel() * score.element_size()
    bandwidth_gb_s = total_bytes / (ms / 1e3) / 1e9

    all_results.append(
        {
            "op": "topk_transform_paged",
            "bs": bs,
            "topk": topk,
            "seq_len": seq_len,
            "page_size": page_size,
            "provider": provider,
            "bandwidth_gb_s": bandwidth_gb_s,
            "ms": ms,
        }
    )
    return ms


@triton.testing.perf_report(
    triton.testing.Benchmark(
        x_names=["bs", "topk", "seq_len", "has_row_starts"],
        x_vals=topk_transform_ragged_configs,
        line_arg="provider",
        line_vals=["sgl_kernel"],
        line_names=["SGL Kernel"],
        styles=[("blue", "-")],
        ylabel="Time (ms)",
        plot_name="topk-transform-ragged-performance",
        args={},
    )
)
def benchmark_topk_transform_ragged(bs, topk, seq_len, has_row_starts, provider):
    print(
        f"benchmark topk_transform_ragged {provider} bs={bs} topk={topk} "
        f"seq_len={seq_len} has_row_starts={has_row_starts}"
    )
    torch.xpu.manual_seed_all(42)

    score = torch.randn(
        bs,
        seq_len + (2048 if has_row_starts else 0),
        dtype=torch.float32,
        device="xpu",
    )
    if has_row_starts:
        row_starts = torch.randint(0, 2048, (bs,), dtype=torch.int32, device="xpu")
    else:
        row_starts = None
    lengths = torch.full((bs,), seq_len, dtype=torch.int32, device="xpu")
    out_offsets = torch.randint(0, 1024, (bs,), dtype=torch.int32, device="xpu")
    out_indices = torch.full((bs, topk), -1, dtype=torch.int32, device="xpu")

    fn = lambda: topk_transform_ragged(
        score, lengths, out_indices, out_offsets, row_starts
    )

    for _ in range(5):
        fn()
    torch.xpu.synchronize()

    quantiles = [0.5, 0.25, 0.75]
    ms, _, _ = triton.testing.do_bench(fn, quantiles=quantiles, return_mode="median")

    torch.xpu.empty_cache()

    total_bytes = score.numel() * score.element_size()
    bandwidth_gb_s = total_bytes / (ms / 1e3) / 1e9

    all_results.append(
        {
            "op": "topk_transform_ragged",
            "bs": bs,
            "topk": topk,
            "seq_len": seq_len,
            "has_row_starts": has_row_starts,
            "provider": provider,
            "bandwidth_gb_s": bandwidth_gb_s,
            "ms": ms,
        }
    )
    return ms


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-sizes", nargs="+", type=int, default=batch_size_range)
    parser.add_argument(
        "--topks",
        nargs="+",
        type=int,
        default=topk_range,
        help="topk range for fast_topk ops",
    )
    parser.add_argument(
        "--fused-topks",
        nargs="+",
        type=int,
        default=fused_topk_range,
        help="topk range for fast_fused_topk ops",
    )
    parser.add_argument(
        "--seq-lens",
        nargs="+",
        type=int,
        default=seq_len_range,
        help="seq_len for fast_topk and ragged ops",
    )
    parser.add_argument(
        "--transform-topks",
        nargs="+",
        type=int,
        default=transform_topk_range,
        help="topk for topk_transform(_paged)",
    )
    parser.add_argument(
        "--transform-seq-lens",
        nargs="+",
        type=int,
        default=transform_seq_len_range,
        help="seq_len for topk_transform(_paged)",
    )
    parser.add_argument("--page-sizes", nargs="+", type=int, default=page_size_range)
    parser.add_argument(
        "--ragged-topks",
        nargs="+",
        type=int,
        default=ragged_topk_range,
        help="topk for topk_transform_ragged",
    )
    parser.add_argument(
        "--among-batch-sizes", nargs="+", type=int, default=among_batch_size_range
    )
    parser.add_argument(
        "--among-widths", nargs="+", type=int, default=among_width_range
    )
    parser.add_argument(
        "--among-block-counts", nargs="+", type=int, default=among_block_count_range
    )
    parser.add_argument(
        "--among-block-sizes", nargs="+", type=int, default=among_block_size_range
    )
    parser.add_argument("--among-topks", nargs="+", type=int, default=among_topk_range)
    parser.add_argument(
        "--among-dtypes",
        nargs="+",
        choices=AMONG_BLOCK_DTYPES,
        default=among_dtype_range,
    )
    parser.add_argument(
        "--among-index-dtypes",
        nargs="+",
        choices=AMONG_INDEX_DTYPES,
        default=among_index_dtype_range,
        help="dtype of lengths/blocks for topk_among_blocks",
    )
    args = parser.parse_args()
    (
        cfgs,
        fused_cfgs,
        transform_cfgs,
        ragged_cfgs,
        transform_ragged_fused_cfgs,
        among_blocks_cfgs,
    ) = build_configs(
        args.batch_sizes,
        args.topks,
        args.fused_topks,
        args.seq_lens,
        args.transform_topks,
        args.transform_seq_lens,
        args.page_sizes,
        args.ragged_topks,
        args.among_batch_sizes,
        args.among_widths,
        args.among_block_counts,
        args.among_block_sizes,
        args.among_topks,
        args.among_dtypes,
        args.among_index_dtypes,
    )
    benchmark_fast_topk_v2.benchmarks.x_vals = cfgs
    benchmark_fast_topk_transform_fused.benchmarks.x_vals = fused_cfgs
    benchmark_fast_topk_transform_ragged_fused.benchmarks.x_vals = (
        transform_ragged_fused_cfgs
    )
    benchmark_topk_transform.benchmarks.x_vals = transform_cfgs
    benchmark_topk_transform_paged.benchmarks.x_vals = transform_cfgs
    benchmark_topk_transform_ragged.benchmarks.x_vals = ragged_cfgs
    benchmark_topk_among_blocks.benchmarks.x_vals = among_blocks_cfgs

    benchmark_fast_topk_v2.run(print_data=False)
    benchmark_fast_topk_transform_fused.run(print_data=False)
    benchmark_fast_topk_transform_ragged_fused.run(print_data=False)
    benchmark_topk_transform.run(print_data=False)
    benchmark_topk_transform_paged.run(print_data=False)
    benchmark_topk_transform_ragged.run(print_data=False)
    benchmark_topk_among_blocks.run(print_data=False)
    print("Benchmark finished!")

    print(f"Device: {torch.xpu.get_device_name()}")
    df = pd.DataFrame(all_results)
    for op, sub in df.groupby("op", sort=False):
        sub = sub.dropna(axis=1, how="all").reset_index(drop=True)
        print(f"\n### {op}\n")
        if op == "topk_among_blocks":
            keys = [c for c in sub.columns if c not in ("op", "provider", "ms")]
            sub = sub.pivot_table(
                index=keys, columns="provider", values="ms"
            ).reset_index()
            sub.columns.name = None
            sub = sub.rename(columns={"torch": "torch_ms", "sgl_kernel": "sycl_ms"})
            sub["speedup"] = sub["torch_ms"] / sub["sycl_ms"]
        print(sub.to_markdown(index=False))
