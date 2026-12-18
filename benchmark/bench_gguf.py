# Op-level benchmark for the GGUF prepare and dequantize ops, on
# Q4_K / Q5_K / Q6_K / Q8_0 weights (prepared planes are as large as the GGUF ones).
#
# Run:
#   python benchmark/bench_gguf.py [--types q4_k q8_0]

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

PREPARE_SPEC = BenchSpec(
    kernel="gguf_prepare",
    shape=ProblemShape(("type", "N", "K"), "raw GGUF blocks -> prepared planes"),
    metrics=("time_us", "bandwidth_gbs"),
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


def bench(name, n, k, dtype):
    qtype, offsets = FORMATS[name]
    kernel = lambda op: getattr(sgl_kernel, f"gguf_{name}_{op}")
    raw = make_raw(qtype, offsets, n, k)
    weight = kernel("prepare")(raw)
    weight_bytes = sum(p.numel() * p.element_size() for p in weight.planes)
    dense = kernel("dequantize")(weight, dtype=dtype)
    # Time the ops into the tensors allocated above, without the Python wrappers'
    # torch.empty and checks.
    ops = torch.ops.sgl_kernel
    prepare = lambda: getattr(ops, f"gguf_{name}_prepare")(raw, *weight.planes)
    dequant = lambda: getattr(ops, f"gguf_{name}_dequantize")(dense, *weight.planes)
    rows = []
    # prepare runs once at model load: it reads the raw blocks and writes the planes.
    t = time_us(prepare)
    rows.append(
        make_row(
            PREPARE_SPEC,
            dtype=torch.uint8,  # prepare reads uint8 blocks whatever the dense dtype
            size=(name, n, k),
            time_us=t,
            bandwidth_gbs=(raw.numel() + weight_bytes) / t / 1e3,
        )
    )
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
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--types", nargs="+", default=list(FORMATS), choices=list(FORMATS)
    )
    parser.add_argument("--dtype", choices=["bf16", "fp16"], default="bf16")
    args = parser.parse_args()
    require_arch("xe20", "xe35")
    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float16
    rows = []
    for name in args.types:
        for n, k in SHAPES:
            rows += bench(name, n, k, dtype)
    print(format_tables(rows))


if __name__ == "__main__":
    main()
