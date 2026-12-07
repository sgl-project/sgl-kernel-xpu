"""
Copyright (C) 2026 Intel Corporation, All rights reserved.
SPDX-License-Identifier: BSD-3-Clause

Benchmark for the dense MXFP4 GEMM ``sgl_kernel.cutlass_scaled_fp4_mm`` (Xe3/CRI).

For every (M, N, K) it reports, in microseconds per call:
  wrapper  full-wrapper latency of ``cutlass_scaled_fp4_mm(...)``: XPU-event time
           around the call, so it includes the per-call scale transposes and the
           launch; median of --iters calls, each after an L2 flush.
  gemm     device time of the GEMM kernel alone (profiler trace, kernels whose
           name contains "gemm"), per call; median of --repeats profiles.
  other    device time of the other kernels the op launches (the scale
           transposes), per call.
  vllm     (with --vllm) device time of vLLM ``torch.ops._xpu_C.fp4_gemm`` on the
           same operands, for reference.

The default sweep covers K from 128 to 4096 and, for each N, the M values on both
sides of every boundary where the tile pick in ``mxfp4_scaled_mm.cpp`` changes
for N = 4096 on a 32-Xe-core CRI. Operands are pre-quantized: random E2M1 weights
with UE8M0 scales in [118, 126) and activations quantized by
``sgl_per_token_group_quant_fp4``; the seeds are fixed.

  python benchmark/bench_fp4_scaled_mm.py
  python benchmark/bench_fp4_scaled_mm.py --m 4096 --n 4096 --k 128 256 --vllm
"""

import argparse
import csv
import itertools
import json
import os
import statistics
import tempfile

import torch
from sgl_kernel import cutlass_scaled_fp4_mm, sgl_per_token_group_quant_fp4

# M on both sides of each tile-pick boundary for N = 4096 (32 Xe-cores), plus the
# served decode (10) and prefill (4096) sizes of the Qwen3-235B o_proj.
M_DEFAULT = [
    1,
    4,
    5,
    10,
    16,
    17,
    32,
    33,
    64,
    65,
    128,
    129,
    256,
    257,
    512,
    1024,
    1025,
    4096,
]
N_DEFAULT = [4096]
K_DEFAULT = [128, 256, 512, 1024, 2048, 4096]

DTYPES = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}
DEVICE = torch.device("xpu")


def make_operands(m: int, n: int, k: int):
    """Pre-quantized operands: (a_q, a_s, b_q, b_s), the layouts the op takes."""
    g = torch.Generator().manual_seed(51 + n + k)
    b_q = torch.randint(0, 256, (n, k // 2), generator=g, dtype=torch.int32).to(
        torch.uint8
    )
    b_s = torch.randint(118, 126, (n, k // 32), generator=g, dtype=torch.int32).to(
        torch.uint8
    )
    x = torch.randn((m, k), generator=torch.Generator().manual_seed(53 + m)).to(
        torch.bfloat16
    )
    a_q, a_s = sgl_per_token_group_quant_fp4(x.to(DEVICE), 32)
    return a_q, a_s, b_q.to(DEVICE), b_s.to(DEVICE)


class L2Flush:
    """Reads a buffer larger than the L2 cache, so every timed call starts cold."""

    def __init__(self, mib: int = 256):
        self.buf = torch.ones((mib << 20) // 4, dtype=torch.int32, device=DEVICE)

    def __call__(self):
        self.buf.max()


def wrapper_us(fn, flush: L2Flush, iters: int, warmup: int) -> float:
    for _ in range(warmup):
        fn()
    torch.xpu.synchronize()
    times = []
    for _ in range(iters):
        flush()
        start = torch.xpu.Event(enable_timing=True)
        end = torch.xpu.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end) * 1e3)
    return statistics.median(times)


def trace_kernels(loop) -> dict:
    """{kernel name: total device microseconds} for the kernels `loop()` launches."""
    acts = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.XPU]
    with torch.profiler.profile(activities=acts) as prof:
        loop()
        torch.xpu.synchronize()
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
        path = f.name
    prof.export_chrome_trace(path)
    with open(path) as f:
        events = json.load(f)["traceEvents"]
    os.remove(path)
    totals: dict = {}
    for e in events:
        if e.get("ph") == "X" and e.get("cat") in (
            "kernel",
            "gpu_memcpy",
            "gpu_memset",
        ):
            totals[e["name"]] = totals.get(e["name"], 0.0) + e["dur"]
    return totals


def kernel_us(
    fn, flush: L2Flush, flush_names: set, iters: int, repeats: int
) -> tuple[float, float]:
    """(gemm, other) device microseconds per call, median over `repeats` profiles."""

    def loop():
        for _ in range(iters):
            flush()
            fn()

    gemm, other = [], []
    for _ in range(repeats):
        totals = {n: t for n, t in trace_kernels(loop).items() if n not in flush_names}
        gemm.append(sum(t for n, t in totals.items() if "gemm" in n.lower()) / iters)
        other.append(
            sum(t for n, t in totals.items() if "gemm" not in n.lower()) / iters
        )
    return statistics.median(gemm), statistics.median(other)


def flush_kernel_names(flush: L2Flush) -> set:
    return set(trace_kernels(lambda: [flush() for _ in range(3)]))


def check_correctness(out_dtype: torch.dtype) -> None:
    """Smoke check against an fp32 reference before timing."""
    e2m1 = torch.tensor(
        [
            0.0,
            0.5,
            1.0,
            1.5,
            2.0,
            3.0,
            4.0,
            6.0,
            -0.0,
            -0.5,
            -1.0,
            -1.5,
            -2.0,
            -3.0,
            -4.0,
            -6.0,
        ]
    )

    def dequant(q, s):
        q = q.cpu().to(torch.int64)
        v = torch.stack((e2m1[q & 0xF], e2m1[(q >> 4) & 0xF]), dim=-1).reshape(
            q.shape[0], -1
        )
        sc = torch.exp2(s.cpu().to(torch.float32) - 127.0)
        return (v.view(q.shape[0], -1, 32) * sc.unsqueeze(-1)).reshape(q.shape[0], -1)

    a_q, a_s, b_q, b_s = make_operands(33, 640, 544)
    out = cutlass_scaled_fp4_mm(a_q, b_q, a_s, b_s, None, out_dtype).float().cpu()
    ref = dequant(a_q, a_s) @ dequant(b_q, b_s).t()
    err = float((out - ref).abs().max() / ref.abs().max())
    assert err < 0.02, f"cutlass_scaled_fp4_mm smoke check failed: rel err {err:.4f}"


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--m", nargs="+", type=int, default=M_DEFAULT)
    p.add_argument("--n", nargs="+", type=int, default=N_DEFAULT)
    p.add_argument("--k", nargs="+", type=int, default=K_DEFAULT)
    p.add_argument("--out-dtype", choices=list(DTYPES), default="bfloat16")
    p.add_argument("--iters", type=int, default=100, help="calls per measurement")
    p.add_argument(
        "--repeats", type=int, default=5, help="profiles per shape (kernel time)"
    )
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument(
        "--vllm",
        action="store_true",
        help="also time vLLM fp4_gemm (needs vllm_xpu_kernels)",
    )
    p.add_argument("--csv", default=None, help="write the results to this CSV file")
    args = p.parse_args()

    out_dtype = DTYPES[args.out_dtype]
    for k in args.k:
        assert k % 32 == 0, f"K must be a multiple of 32, got {k}"
    if args.vllm:
        import vllm_xpu_kernels._xpu_C  # noqa: F401

    check_correctness(out_dtype)
    flush = L2Flush()
    flush_names = flush_kernel_names(flush)
    print(f"device: {torch.xpu.get_device_name(0)} | out dtype: {args.out_dtype}")

    header = ["M", "N", "K", "wrapper_us", "gemm_us", "other_us", "gemm_tflops"]
    if args.vllm:
        header += ["vllm_gemm_us", "gemm/vllm"]
    print(" ".join(f"{h:>12}" for h in header))
    rows = []
    for n, k, m in itertools.product(args.n, args.k, args.m):
        a_q, a_s, b_q, b_s = make_operands(m, n, k)
        fn = lambda: cutlass_scaled_fp4_mm(
            a_q, b_q, a_s, b_s, None, out_dtype
        )  # noqa: E731
        w = wrapper_us(fn, flush, args.iters, args.warmup)
        g, o = kernel_us(fn, flush, flush_names, args.iters, args.repeats)
        row = {
            "M": m,
            "N": n,
            "K": k,
            "wrapper_us": w,
            "gemm_us": g,
            "other_us": o,
            "gemm_tflops": 2 * m * n * k / (g * 1e-6) / 1e12,
        }
        if args.vllm:
            wst = b_q.view(torch.float4_e2m1fn_x2).t()
            wss = b_s.view(torch.float8_e8m0fnu).t().contiguous()
            vfn = lambda: torch.ops._xpu_C.fp4_gemm(  # noqa: E731
                a_q.view(torch.float4_e2m1fn_x2),
                wst,
                a_s.view(torch.float8_e8m0fnu),
                wss,
                out_dtype,
                None,
            )
            for _ in range(args.warmup):
                vfn()
            vg, _ = kernel_us(vfn, flush, flush_names, args.iters, args.repeats)
            row["vllm_gemm_us"] = vg
            row["gemm/vllm"] = g / vg
        rows.append(row)
        print(
            " ".join(
                f"{row[h]:>12.2f}" if isinstance(row[h], float) else f"{row[h]:>12}"
                for h in header
            ),
            flush=True,
        )

    if args.csv:
        with open(args.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=header)
            w.writeheader()
            w.writerows(rows)
        print(f"results: {os.path.abspath(args.csv)}")


if __name__ == "__main__":
    main()
