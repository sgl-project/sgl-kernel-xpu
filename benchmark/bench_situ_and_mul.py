"""Benchmark: situ_and_mul (Kimi-K3 SiTU) next to the other gated activations.

All kernels here read an [M, 2H] gate|up tensor and write [M, H], so they move the
same bytes and differ only in the math per element:

    situ_and_mul          out = beta*tanh(g/beta)*sigmoid(g) * (lb*tanh(u/lb) or u)
    silu_and_mul          out = g*sigmoid(g) * u
    silu_and_mul_clamp    out = silu(min(g, L)) * clamp(u, -L, L)        (DeepSeek-V4)
    gelu_and_mul          out = gelu_erf(g) * u
    gelu_tanh_and_mul     out = gelu_tanh(g) * u
    swiglu_gpt_oss        out = g*sigmoid(alpha*g) * (u + 1), clamped    (GPT-OSS; allocates its output)

Reported per shape:
    time_us      median of triton.testing.do_bench
    GB/s         bytes moved (read M*2H + write M*H) / time
    %copy        GB/s as a share of a device-to-device copy measured on the same card
                 (read + write of a large buffer): the practical bandwidth ceiling
    Gop/s, op/B  an op-count model per output element (each tanh, sigmoid, erf, exp or
                 divide counted as 1 op, see OPS_PER_ELEM); op/B is the arithmetic
                 intensity. These elementwise kernels sit near 1-4 op/B, far below the
                 ridge point of any GPU, so they are bandwidth bound: %copy is the
                 utilization figure that matters, Gop/s only shows the relative math cost.

Run:
    python benchmark/bench_situ_and_mul.py               # full sweep, bf16
    python benchmark/bench_situ_and_mul.py --quick       # CI-sized sweep
    python benchmark/bench_situ_and_mul.py --dtype fp16 --csv out.csv
"""

import argparse
import itertools
from typing import Callable, Dict, Optional

import pandas as pd
import torch
import triton.testing
from sgl_kernel import (
    gelu_and_mul,
    gelu_tanh_and_mul,
    silu_and_mul,
    silu_and_mul_clamp,
    situ_and_mul,
    swiglu_gpt_oss_sigmoid_alpha,
)

DEVICE = torch.device("xpu")
SITU_BETA, SITU_LINEAR_BETA = 4.0, 25.0  # Kimi-K3 activation_situ_beta / _linear_beta
SWIGLU_LIMIT = 10.0  # DeepSeek-V4
GPT_OSS_ALPHA, GPT_OSS_LIMIT = 1.702, 7.0

# Ops per output element (model, see module docstring).
OPS_PER_ELEM = {
    # g/beta, tanh, *beta, sigmoid, *, u/lb, tanh, *lb, final *
    "situ (linear_beta)": 9,
    # g/beta, tanh, *beta, sigmoid, *, final *
    "situ (no linear_beta)": 6,
    # sigmoid, *, *
    "silu_and_mul": 3,
    # min, max, min, sigmoid, *, *
    "silu_and_mul_clamp": 6,
    # g/sqrt2, erf, +1, *0.5, *g, *u
    "gelu_and_mul": 6,
    # g^3 (2), *c, +g, *k, tanh, +1, *0.5, *g, *u
    "gelu_tanh_and_mul": 10,
    # 2 clamps, *alpha, sigmoid, *g, u+1, *
    "swiglu_gpt_oss": 7,
    "situ torch reference": 9,
}


def situ_ref(
    x: torch.Tensor, beta: float, linear_beta: Optional[float]
) -> torch.Tensor:
    # Same math as tests/test_situ_and_mul.py.
    d = x.shape[-1] // 2
    gate, up = x[..., :d].float(), x[..., d:].float()
    gate = beta * torch.tanh(gate / beta) * torch.sigmoid(gate)
    if linear_beta is not None:
        up = linear_beta * torch.tanh(up / linear_beta)
    return (gate * up).to(x.dtype)


def kernels(x: torch.Tensor, out: torch.Tensor) -> Dict[str, Callable[[], object]]:
    return {
        "situ (linear_beta)": lambda: situ_and_mul(
            x, out, beta=SITU_BETA, linear_beta=SITU_LINEAR_BETA
        ),
        "situ (no linear_beta)": lambda: situ_and_mul(
            x, out, beta=SITU_BETA, linear_beta=None
        ),
        "silu_and_mul": lambda: silu_and_mul(x, out),
        "silu_and_mul_clamp": lambda: silu_and_mul_clamp(x, out, SWIGLU_LIMIT),
        "gelu_and_mul": lambda: gelu_and_mul(x, out),
        "gelu_tanh_and_mul": lambda: gelu_tanh_and_mul(x, out),
        "swiglu_gpt_oss": lambda: swiglu_gpt_oss_sigmoid_alpha(
            x, GPT_OSS_ALPHA, GPT_OSS_LIMIT
        ),
        "situ torch reference": lambda: out.copy_(
            situ_ref(x, SITU_BETA, SITU_LINEAR_BETA)
        ),
    }


def measure_copy_gbs(dtype: torch.dtype) -> float:
    """Device-to-device copy of a 1 GiB buffer: read + write bytes / time."""
    n = (1 << 30) // dtype.itemsize
    src = torch.empty(n, dtype=dtype, device=DEVICE).normal_()
    dst = torch.empty_like(src)
    ms = triton.testing.do_bench(lambda: dst.copy_(src), quantiles=[0.5])
    ms = ms[0] if isinstance(ms, (list, tuple)) else ms
    del src, dst
    torch.xpu.empty_cache()
    return 2 * n * dtype.itemsize / (ms / 1e3) / 1e9


def check_correctness(dtype: torch.dtype) -> None:
    tol = {torch.bfloat16: 1.6e-2, torch.float16: 2e-3}[dtype]
    for M, H in [(16, 512), (256, 1024), (1024, 7168)]:
        x = (torch.randn(M, 2 * H, device=DEVICE, dtype=torch.float32) * 8).to(dtype)
        for lb in (SITU_LINEAR_BETA, None):
            got = situ_and_mul(x, beta=SITU_BETA, linear_beta=lb)
            ref = situ_ref(x, SITU_BETA, lb)
            ok = torch.allclose(got.float(), ref.float(), rtol=tol, atol=tol)
            print(f"  situ M={M} H={H} linear_beta={lb}: {'OK' if ok else 'MISMATCH'}")
            assert ok, "situ_and_mul does not match the reference"


def run(dtype: torch.dtype, M_range, H_range, copy_gbs: float) -> pd.DataFrame:
    rows = []
    for M, H in itertools.product(M_range, H_range):
        x = torch.randn(M, 2 * H, device=DEVICE, dtype=dtype)
        out = torch.empty(M, H, device=DEVICE, dtype=dtype)
        nbytes = 3 * M * H * dtype.itemsize
        for name, fn in kernels(x, out).items():
            ms = triton.testing.do_bench(fn, quantiles=[0.5])
            ms = ms[0] if isinstance(ms, (list, tuple)) else ms
            s = ms / 1e3
            ops = OPS_PER_ELEM[name] * M * H
            rows.append(
                {
                    "M": M,
                    "H": H,
                    "kernel": name,
                    "time_us": round(ms * 1e3, 2),
                    "GB/s": round(nbytes / s / 1e9, 1),
                    "%copy": round(100 * nbytes / s / 1e9 / copy_gbs, 1),
                    "Gop/s": round(ops / s / 1e9, 1),
                    "op/B": round(ops / nbytes, 2),
                }
            )
    return pd.DataFrame(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--dtype", choices=["bf16", "fp16"], default="bf16")
    p.add_argument("--quick", action="store_true", help="CI-sized sweep")
    p.add_argument("--csv", help="also write the full table to this CSV file")
    args = p.parse_args()
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}[args.dtype]

    if args.quick:
        M_range, H_range = [1, 256, 4096], [512, 2048]
    else:
        # M: decode to large prefill chunks (tokens x top-k rows in a MoE).
        # H: 512 reduced Kimi-K3 MoE, 1024 Kimi-K3 MoE, 2048, 7168, 18432 dense MLP.
        M_range = [1, 16, 64, 256, 1024, 4096, 16384]
        H_range = [512, 1024, 2048, 7168, 18432]

    print(f"device: {torch.xpu.get_device_name(0)}  dtype: {dtype}")
    print("correctness (situ_and_mul vs reference):")
    check_correctness(dtype)
    copy_gbs = measure_copy_gbs(dtype)
    print(f"device-to-device copy bandwidth (1 GiB, read+write): {copy_gbs:.1f} GB/s\n")

    df = run(dtype, M_range, H_range, copy_gbs)
    if args.csv:
        df.to_csv(args.csv, index=False)

    print("Full results")
    print(df.to_markdown(index=False))

    names = list(OPS_PER_ELEM)
    print("\nTime (us) by shape, one column per kernel")
    t = df.pivot_table(index=["M", "H"], columns="kernel", values="time_us")[names]
    print(t.to_markdown())

    print("\n%copy bandwidth by shape (bandwidth utilization)")
    u = df.pivot_table(index=["M", "H"], columns="kernel", values="%copy")[names]
    print(u.to_markdown())

    big = df[df["M"] * df["H"] >= 4096 * 2048]
    if not big.empty:
        print("\nLarge shapes (M*H >= 4096*2048): mean per kernel")
        s = (
            big.groupby("kernel")[["time_us", "GB/s", "%copy", "Gop/s", "op/B"]]
            .mean()
            .round(2)
            .reindex(names)
        )
        print(s.to_markdown())


if __name__ == "__main__":
    main()
