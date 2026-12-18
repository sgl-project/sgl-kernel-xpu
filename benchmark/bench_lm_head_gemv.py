"""Benchmark lm_head_gemv against F.linear (oneDNN) on XPU.

lm_head_gemv exists for the decode case (M=1) and small-batch verify
(M=2..8), where the weight matrix is streamed once per call. This
benchmark reports median latency and effective weight bandwidth for
both paths across realistic vocabulary shapes so the comparison is
reproducible.

Usage: python benchmark/bench_lm_head_gemv.py
"""

import statistics

import torch
import torch.nn.functional as F
from sgl_kernel import lm_head_gemv

SHAPES = [  # (vocab N, hidden K)
    (32000, 2048),
    (128256, 4096),
    (151936, 5120),
    (248320, 7168),
]
BATCHES = (1, 2, 4, 8, 16)


def bench(fn, warmup=20, iters=100):
    for _ in range(warmup):
        fn()
    torch.xpu.synchronize()
    times = []
    for _ in range(iters):
        start = torch.xpu.Event(enable_timing=True)
        end = torch.xpu.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.xpu.synchronize()
        times.append(start.elapsed_time(end))
    return statistics.median(times)  # ms


def main():
    print(
        f"{'shape':>16} {'M':>3} {'gemv_us':>9} {'linear_us':>10} "
        f"{'ratio':>6} {'gemv_GB/s':>10} {'linear_GB/s':>11}"
    )
    for n, k in SHAPES:
        for m in BATCHES:
            hidden = torch.randn(m, k, device="xpu", dtype=torch.bfloat16)
            weight = torch.randn(n, k, device="xpu", dtype=torch.bfloat16)
            t_gemv = bench(lambda: lm_head_gemv(hidden, weight))
            t_linear = bench(lambda: F.linear(hidden, weight))
            weight_bytes = n * k * 2
            print(
                f"N={n},K={k:>5} {m:>3} {t_gemv * 1000:>9.1f} "
                f"{t_linear * 1000:>10.1f} {t_linear / t_gemv:>6.2f} "
                f"{weight_bytes / t_gemv / 1e6:>10.0f} "
                f"{weight_bytes / t_linear / 1e6:>11.0f}",
                flush=True,
            )


if __name__ == "__main__":
    main()
