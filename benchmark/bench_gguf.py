# Op-level benchmark for the GGUF prepare, dequantize and gemv ops, on
# Q4_K / Q5_K / Q6_K / Q8_0 weights (prepared planes are as large as the GGUF ones).
#
# Run:
#   python benchmark/bench_gguf.py [--types q4_k q8_0]

import argparse
import itertools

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
GEMV_SPEC = BenchSpec(
    kernel="gguf_gemv",
    shape=ProblemShape(("type", "N", "K"), "x[1, K] @ W[N, K].T, W prepared"),
    metrics=("time_us", "bandwidth_gbs"),
)
# The GEMV rows cycle through copies of the weights totalling at least this many
# bytes, so that they are read from memory rather than from the L2 cache.
ROTATION_BYTES = 256 << 20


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
    rows += bench_gemv(name, weight, dense, dtype)
    return rows


def cycling(fn, copies):
    # A function that calls fn on the next of copies each time.
    nxt = itertools.cycle(copies).__next__
    return lambda: fn(nxt())


def bench_gemv(name, weight, dense, dtype):
    # Decode: one activation row. The gemv reads the prepared weight once; the
    # references are a dense GEMM on the dense weight (1.9x to 3.6x the bytes)
    # and what a prepared weight takes without the gemv, dequantize plus that GEMM.
    n, k = weight.n, weight.k
    weight_bytes = sum(p.numel() * p.element_size() for p in weight.planes)
    dense_bytes = dense.numel() * dense.element_size()
    ops = torch.ops.sgl_kernel
    gemv_op = getattr(ops, f"gguf_{name}_gemv")
    dequant_op = getattr(ops, f"gguf_{name}_dequantize")
    x = torch.randn((1, k), dtype=dtype, device="xpu")
    y = torch.empty((1, n), dtype=dtype, device="xpu")
    planes = [weight.planes] + [
        tuple(p.clone() for p in weight.planes)
        for _ in range(-(-ROTATION_BYTES // weight_bytes) - 1)
    ]
    denses = [dense] + [
        dense.clone() for _ in range(-(-ROTATION_BYTES // dense_bytes) - 1)
    ]

    def dequant_matmul(p):
        dequant_op(dense, *p)
        torch.matmul(x, dense.T, out=y)

    t_gemv = time_us(cycling(lambda p: gemv_op(y, x, *p), planes))
    t_dense = time_us(cycling(lambda w: torch.matmul(x, w.T, out=y), denses))
    t_dequant_matmul = time_us(cycling(dequant_matmul, planes))
    activation_bytes = (k + n) * x.element_size()

    def row(provider, t, nbytes):
        return make_row(
            GEMV_SPEC,
            dtype=dtype,
            size=(name, n, k),
            time_us=t,
            bandwidth_gbs=(nbytes + activation_bytes) / t / 1e3,
            provider=provider,
            reference_provider="dense_matmul",
            reference_time_us=t_dense,
        )

    return [
        row("gemv", t_gemv, weight_bytes),
        row("dequantize+matmul", t_dequant_matmul, weight_bytes + 2 * dense_bytes),
    ]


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
