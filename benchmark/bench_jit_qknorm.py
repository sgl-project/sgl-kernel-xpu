"""Benchmark JIT QKNorm kernel vs PyTorch eager implementation."""

import argparse
import itertools

import pandas as pd
import torch
import triton

# Storage for bandwidth/performance results
all_results = []


def pytorch_qknorm(
    q: torch.Tensor,
    k: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    eps: float = 1e-6,
):
    """PyTorch reference implementation of QKNorm."""
    # q, k: [batch_size, num_heads, head_dim]
    orig_dtype = q.dtype

    # Normalize q
    q_float = q.float()
    q_var = q_float.pow(2).mean(dim=-1, keepdim=True)
    q_norm = q_float * torch.rsqrt(q_var + eps) * q_weight.float()
    q[:] = q_norm.to(orig_dtype)

    # Normalize k
    k_float = k.float()
    k_var = k_float.pow(2).mean(dim=-1, keepdim=True)
    k_norm = k_float * torch.rsqrt(k_var + eps) * k_weight.float()
    k[:] = k_norm.to(orig_dtype)


def calculate_effective_bandwidth(
    batch_size, num_qo_heads, num_kv_heads, head_dim, time_ms
):
    """Calculate memory bandwidth metrics."""
    # Bytes: q (read+write) + k (read+write) + q_weight (read) + k_weight (read)
    bytes_per_element = 2  # bfloat16
    total_bytes = (
        batch_size
        * (num_qo_heads + num_kv_heads)
        * head_dim
        * bytes_per_element
        * 2  # q, k read+write
        + head_dim * bytes_per_element * 2  # weights
    )

    bandwidth_gbs = (total_bytes / 1e9) / (time_ms / 1000.0)

    # FLOPs: 2 * (variance + rsqrt + multiply) for q and k
    # variance: ~2*head_dim ops per token
    # rsqrt + multiply: 2 ops per element
    total_elements = batch_size * (num_qo_heads + num_kv_heads) * head_dim
    total_flops = 2 * total_elements * 4  # 4 ops per element, for both q and k
    gflops = (total_flops / 1e9) / (time_ms / 1000.0)

    return {
        "total_bytes": total_bytes,
        "bandwidth_gbs": bandwidth_gbs,
        "total_flops": total_flops,
        "gflops": gflops,
    }


# Test configurations
# Symmetric sweep (num_qo_heads == num_kv_heads): covers no-GQA callers, e.g.
# the vision-encoder QK norm in sglang/srt/layers/attention/vision.py, where
# "batch_size" is really the (large) patch/token count.
batch_size_range = [1, 8, 16, 32, 64, 128]
num_heads_range = [8, 16, 32]
head_dim_range = [64, 128, 256, 512, 1024]
symmetric_configs = [
    (batch_size, num_heads, num_heads, head_dim)
    for batch_size, num_heads, head_dim in itertools.product(
        batch_size_range, num_heads_range, head_dim_range
    )
]

# Real GQA decode shapes (num_qo_heads != num_kv_heads), matching
# sglang's Qwen3-MoE/Beam XPU callers (python/sglang/srt/models/qwen3_moe.py,
# python/sglang/srt/models/beam.py): num_qo_heads=32, num_kv_heads=4,
# head_dim=128, with "batch_size" standing in for num_tokens, which for
# decode is small (often 1) -- this is the regime where total_work
# (num_qo_heads + num_kv_heads) * num_tokens can be too small to fill all
# Xe-cores with one sub-group per row.
gqa_num_tokens_range = [1, 8, 32, 128]
gqa_configs = [(num_tokens, 32, 4, 128) for num_tokens in gqa_num_tokens_range]
configs = symmetric_configs + gqa_configs


@triton.testing.perf_report(
    triton.testing.Benchmark(
        x_names=["batch_size", "num_qo_heads", "num_kv_heads", "head_dim"],
        x_vals=configs,
        line_arg="provider",
        line_vals=["torch_ref", "jit"],
        line_names=["PyTorch Reference", "JIT (sglang)"],
        styles=[("blue", "-"), ("green", "-")],
        ylabel="us",
        plot_name="jit-qknorm-performance",
        args={},
    )
)
def benchmark(batch_size, num_qo_heads, num_kv_heads, head_dim, provider):
    device = torch.device("xpu")
    dtype = torch.bfloat16
    eps = 1e-6

    q = torch.randn(batch_size, num_qo_heads, head_dim, device=device, dtype=dtype)
    k = torch.randn(batch_size, num_kv_heads, head_dim, device=device, dtype=dtype)
    q_weight = torch.randn(head_dim, device=device, dtype=dtype)
    k_weight = torch.randn(head_dim, device=device, dtype=dtype)

    quantiles = [0.5, 0.2, 0.8]

    if provider == "torch_ref":

        def fn():
            q_clone = q.clone()
            k_clone = k.clone()
            pytorch_qknorm(q_clone, k_clone, q_weight, k_weight, eps)
            return q_clone, k_clone

    elif provider == "jit":
        # Import here to allow optional dependency
        try:
            from sgl_kernel.jit import fused_inplace_qknorm as jit_qknorm

            def fn():
                q_clone = q.clone()
                k_clone = k.clone()
                jit_qknorm(q_clone, k_clone, q_weight, k_weight, eps, head_dim=head_dim)
                return q_clone, k_clone

        except ImportError:
            print("Warning: sgl_kernel JIT module not available, skipping")
            return 0, 0, 0

    ms, min_ms, max_ms = triton.testing.do_bench(fn, quantiles=quantiles)

    # Calculate metrics
    bw_metrics = calculate_effective_bandwidth(
        batch_size, num_qo_heads, num_kv_heads, head_dim, ms
    )

    all_results.append(
        {
            "batch_size": batch_size,
            "num_qo_heads": num_qo_heads,
            "num_kv_heads": num_kv_heads,
            "head_dim": head_dim,
            "provider": provider,
            "time_us": 1000 * ms,
            "bandwidth_gbs": bw_metrics["bandwidth_gbs"],
            "total_bytes_mb": bw_metrics["total_bytes"] / 1e6,
            "total_flops_m": bw_metrics["total_flops"] / 1e6,
            "gflops": bw_metrics["gflops"],
        }
    )

    return 1000 * ms, 1000 * min_ms, 1000 * max_ms


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-sizes", nargs="+", type=int, default=batch_size_range)
    parser.add_argument("--num-heads", nargs="+", type=int, default=num_heads_range)
    parser.add_argument("--head-dims", nargs="+", type=int, default=head_dim_range)
    args = parser.parse_args()

    print("Running QKNorm benchmarks...")
    print("Reference: PyTorch eager implementation")
    print("JIT: sgl_kernel.jit.fused_inplace_qknorm (runtime JIT compilation)")
    print(
        "Note: No standalone AOT QKNorm available; comparing against PyTorch reference"
    )
    print("\n" + "=" * 80 + "\n")
    benchmark.run(print_data=True)

    # Print bandwidth results
    print("\n" + "=" * 80)
    print("Effective Bandwidth Results")
    print("=" * 80)

    df = pd.DataFrame(all_results)
    print(df.to_markdown(index=False))
