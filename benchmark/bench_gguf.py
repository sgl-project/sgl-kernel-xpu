# Op-level benchmark for the GGUF kernels on Xe2: the single-row GEMVs, the
# grouped GEMM (E = 1, as dense layers use it) and the dequantize op, on
# prepared Q4_K / Q5_K / Q6_K / Q8_0 weights (as large as the GGUF ones). The
# reference provider is a dense torch.matmul on the same weights dequantized to
# the activation dtype.
#
# Run:
#   python benchmark/bench_gguf.py [--types q4_k q8_0] [--m 1 64 1024]

import argparse

import numpy as np
import sgl_kernel
import torch
from _bench import BenchSpec, ProblemShape, format_tables, make_row, require_arch
from gguf import GGML_QUANT_SIZES, GGMLQuantizationType

# GGML type, byte offsets of the FP16 block fields
FORMATS = {
    "q4_k": (GGMLQuantizationType.Q4_K, (0, 2)),
    "q5_k": (GGMLQuantizationType.Q5_K, (0, 2)),
    "q6_k": (GGMLQuantizationType.Q6_K, (208,)),
    "q8_0": (GGMLQuantizationType.Q8_0, (0,)),
}
# (N, K) of Qwen3.6-27B dense projections at TP=1.
SHAPES = [(17408, 5120), (5120, 17408), (5120, 6144)]
M_VALUES = [1, 4, 16, 64, 256, 1024]

SPEC = BenchSpec(
    kernel="gguf_linear",
    shape=ProblemShape(("type", "M", "N", "K"), "Y[M, N] = X[M, K] @ W[N, K]^T"),
)
DEQUANT_SPEC = BenchSpec(
    kernel="gguf_dequantize",
    shape=ProblemShape(("type", "N", "K"), "prepared W[N, K] -> dense W[N, K]"),
    metrics=("time_us", "bandwidth_gbs"),
)


def make_raw(qtype, offsets, n, k):
    block, block_bytes = GGML_QUANT_SIZES[qtype]
    rng = np.random.default_rng(int(qtype))
    raw = rng.integers(0, 256, size=(n, k // block, block_bytes), dtype=np.uint8)
    for offset in offsets:
        scales = rng.uniform(0.002, 0.02, size=(n, k // block)).astype(np.float16)
        raw[..., offset : offset + 2] = scales.view(np.uint8).reshape(n, k // block, 2)
    return torch.from_numpy(raw.reshape(n, -1)).to("xpu")


def time_us(fn, iters=100, repeats=5):
    # Back-to-back launches keep the GPU clocked up; report the median of the
    # per-launch averages over a few batches.
    for _ in range(10):
        fn()
    torch.xpu.synchronize()
    times = []
    for _ in range(repeats):
        start = torch.xpu.Event(enable_timing=True)
        end = torch.xpu.Event(enable_timing=True)
        start.record()
        for _ in range(iters):
            fn()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end) * 1000 / iters)
    return float(np.median(times))


def bench(name, n, k, m_values, dtype):
    qtype, offsets = FORMATS[name]
    kernel = lambda op: getattr(sgl_kernel, f"gguf_{name}_{op}")
    planes = kernel("prepare")(make_raw(qtype, offsets, n, k))
    weight_bytes = sum(p.numel() * p.element_size() for p in planes)
    dequant = lambda: kernel("dequantize")(*planes, dtype=dtype)
    dense = dequant()
    rows = []
    t = time_us(dequant)
    rows.append(
        make_row(
            DEQUANT_SPEC,
            dtype=dtype,
            size=(name, n, k),
            time_us=t,
            bandwidth_gbs=(weight_bytes + dense.numel() * dense.element_size())
            / t
            / 1e3,
        )
    )

    stacked = [p.unsqueeze(0) for p in planes]
    for m in m_values:
        x = torch.randn(m, k, dtype=dtype, device="xpu") * 0.1
        rows_per_expert = torch.tensor([m], dtype=torch.int32, device="xpu")
        providers = [
            ("grouped_mm", lambda: kernel("grouped_mm")(x, *stacked, rows_per_expert))
        ]
        if m == 1:
            providers.insert(0, ("gemv", lambda: kernel("gemv")(x, *planes)))
        ref = (x @ dense.t()).float()
        t_ref = time_us(lambda: x @ dense.t())
        for provider, fn in providers:
            err = (fn().float() - ref).abs().max().item()
            assert (
                err <= 0.02 * ref.abs().max().item()
            ), f"{name} {provider} M={m}: max error {err}"
            t = time_us(fn)
            moved = weight_bytes + (m * k + m * n) * x.element_size()
            rows.append(
                make_row(
                    SPEC,
                    dtype=dtype,
                    size=(name, m, n, k),
                    time_us=t,
                    bandwidth_gbs=moved / t / 1e3,
                    tflops=2 * m * n * k / t / 1e6,
                    provider=provider,
                    reference_provider="dense_matmul",
                    reference_time_us=t_ref,
                )
            )
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--types", nargs="+", default=list(FORMATS), choices=list(FORMATS)
    )
    parser.add_argument("--m", nargs="+", type=int, default=M_VALUES)
    parser.add_argument("--dtype", choices=["bf16", "fp16"], default="bf16")
    args = parser.parse_args()
    require_arch("xe20")
    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float16
    rows = []
    for name in args.types:
        for n, k in SHAPES:
            rows += bench(name, n, k, args.m, dtype)
    print(format_tables(rows))


if __name__ == "__main__":
    main()
