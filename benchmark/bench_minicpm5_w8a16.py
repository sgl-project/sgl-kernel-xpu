# SPDX-License-Identifier: Apache-2.0
"""Time the standard FP8 grouped GEMMs for MiniCPM5's routed experts."""

import argparse

import sgl_kernel  # noqa: F401
import torch
import triton.testing
from _bench import BenchSpec, ProblemShape, format_tables, make_row, require_arch

EXPERTS = 160
TOP_K = 16
HIDDEN = 2048
SPEC = BenchSpec(
    "moe_grouped_mm_nt_xe20_w8a16",
    ProblemShape(("tokens", "E", "top_k", "N", "K"), "Layout-B [E,N,K] weights"),
)


def benchmark(tokens, n, k, weights, scales, generator):
    # Each token routes to distinct experts. The activation rows below are
    # already gathered in expert order, as required by the GEMM op.
    routes = torch.rand((tokens, EXPERTS), generator=generator).topk(TOP_K).indices
    rows = torch.bincount(routes.flatten(), minlength=EXPERTS).to("xpu", torch.int32)
    acts = torch.randn((tokens * TOP_K, k), device="xpu", dtype=torch.bfloat16)
    out = acts.new_empty((tokens * TOP_K, n))

    def run():
        torch.ops.sgl_kernel.moe_grouped_mm_nt_xe20_w8a16(
            out, acts, weights, scales, None, rows, EXPERTS
        )

    run()
    torch.xpu.synchronize()
    ms = triton.testing.do_bench(run, warmup=50, rep=200, return_mode="median")
    return make_row(
        SPEC,
        dtype="fp8/bf16",
        size=(tokens, EXPERTS, TOP_K, n, k),
        time_us=ms * 1000,
        tflops=2 * tokens * TOP_K * n * k / (ms * 1e9),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tp", type=int, choices=(1, 2), default=1)
    parser.add_argument(
        "--tokens", type=int, nargs="+", default=[*range(1, 9), 256, 2048]
    )
    args = parser.parse_args()
    require_arch("xe20")
    torch.manual_seed(42)
    generator = torch.Generator().manual_seed(42)
    rows = []
    inter = 512 // args.tp
    for n, k in ((2 * inter, HIDDEN), (HIDDEN, inter)):
        weights = (
            torch.randn((EXPERTS, k, n), device="xpu", dtype=torch.bfloat16)
            .to(torch.float8_e4m3fn)
            .transpose(1, 2)
        )
        scales = torch.full((EXPERTS,), 0.01, device="xpu", dtype=torch.float32)
        for tokens in args.tokens:
            rows.append(benchmark(tokens, n, k, weights, scales, generator))
    print(format_tables(rows))


if __name__ == "__main__":
    main()
