"""Benchmark sgl_kernel.bf16_gemm_nt on Muse-Spark-Open TP4 projections.

B=8 only: decode runs M=8 rows, prefill runs M=8*4096 rows. Both phases pack
the weight once with ``pack_bf16_gemm_weight`` and call ``bf16_gemm_nt``, check
the result against an FP32 CPU reference and compare against ``torch.mm`` on
the model-native and the packed weight. Requires a Xe35 (CRI) build.
"""

import argparse
import statistics

import torch
from sgl_kernel import bf16_gemm_nt, pack_bf16_gemm_weight

BATCH = 8
ISL = 4096
# phase -> serving rows (B=8 decode step, B=8 x ISL=4096 prefill).
PHASE_ROWS = {"decode": BATCH, "prefill": BATCH * ISL}
# name: (N, K) per TP4 rank.
PROJECTIONS = {
    "qkv_gate": (4608, 8192),
    "pre_expert_proj": (4096, 8192),
    "post_expert_proj": (8192, 4096),
    "o_proj": (8192, 2048),
}
CHECK_ROWS = 256


def measure(fn, warmup, repeat):
    for _ in range(warmup):
        fn()
    samples = []
    for _ in range(repeat):
        start = torch.xpu.Event(enable_timing=True)
        end = torch.xpu.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end))
    return statistics.median(samples)


def run_phase(phase, names, warmup, repeat):
    m = PHASE_ROWS[phase]
    for name in names:
        n, k = PROJECTIONS[name]
        b = torch.randn((n, k), dtype=torch.bfloat16, device="xpu")
        packed = pack_bf16_gemm_weight(b)
        a = torch.randn((m, k), dtype=torch.bfloat16, device="xpu")
        actual = bf16_gemm_nt(a, packed, output_n=n)
        # A strided row sample keeps the host reference short at prefill M.
        rows = torch.linspace(0, m - 1, min(m, CHECK_ROWS), device="xpu").long()
        expected = torch.mm(a[rows].cpu().float(), b.cpu().float().T)
        torch.testing.assert_close(
            actual[rows].cpu().float(), expected, rtol=5e-3, atol=5e-3
        )
        torch_ms = measure(lambda: torch.mm(a, b.T), warmup, repeat)
        onednn_ms = measure(lambda: torch.mm(a, packed[:, :n]), warmup, repeat)
        gemm_ms = measure(
            lambda: bf16_gemm_nt(a, packed, output_n=n),
            warmup,
            repeat,
        )
        tflops = 2 * m * n * k / (gemm_ms * 1e-3) / 1e12
        print(
            f"{phase} {name} M={m} N={n} K={k}: torch={torch_ms * 1e3:.1f} us, "
            f"packed_onednn={onednn_ms * 1e3:.1f} us, "
            f"bf16_gemm_nt={gemm_ms * 1e3:.1f} us ({torch_ms / gemm_ms:.2f}x, "
            f"{tflops:.1f} TFLOPS)"
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=["decode", "prefill", "all"], default="all")
    parser.add_argument(
        "--m",
        type=int,
        default=None,
        help="must equal the B=8 rows of the selected phase (decode 8, prefill 32768)",
    )
    parser.add_argument("--cases", default=",".join(PROJECTIONS))
    parser.add_argument("--warmup", type=int, default=None)
    parser.add_argument("--repeat", type=int, default=None)
    args = parser.parse_args()
    phases = list(PHASE_ROWS) if args.phase == "all" else [args.phase]
    if args.m is not None and any(args.m != PHASE_ROWS[p] for p in phases):
        parser.error(
            "only the B=8 shapes are supported: --m 8 (decode) or --m 32768 "
            "(prefill) with the matching --phase"
        )
    names = args.cases.split(",")
    unknown = [name for name in names if name not in PROJECTIONS]
    if unknown:
        parser.error(f"unknown cases {unknown}; choose from {list(PROJECTIONS)}")

    torch.manual_seed(42)
    for phase in phases:
        # Prefill GEMMs take ~0.1-1 ms per row-block of 32768 rows; fewer reps.
        warmup = (
            args.warmup if args.warmup is not None else (10 if phase == "decode" else 5)
        )
        repeat = (
            args.repeat
            if args.repeat is not None
            else (50 if phase == "decode" else 20)
        )
        run_phase(phase, names, warmup, repeat)


if __name__ == "__main__":
    main()
