"""Compare the fused BF16-native RMSNorm scale / tanh-gate residual ops with the eager BF16 chain.

Example: python benchmark/bench_rmsnorm_scale_gate.py --case 1024,3840
         python benchmark/bench_rmsnorm_scale_gate.py --case 1024,3840 --fp32-norm   (vs the chain under torch.autocast)
"""

import argparse
import importlib.metadata
import json

import torch
import triton
from _bench import require_arch
from sgl_kernel import (
    rmsnorm_scale,
    rmsnorm_tanh_gate_residual,
    rmsnorm_tanh_gate_residual_rmsnorm_scale,
)

EPS = 1e-5
# (seq_len with batch 1, hidden): small, medium and large Z-Image blocks, then few rows with a large hidden
# (the row-parallel launch must not collapse there) and the Z-Image shapes (3600 image tokens + text, hidden 3840).
DEFAULT_CASES = [
    (1, 3840),
    (32, 3840),
    (256, 3840),
    (1024, 3840),
    (3600, 3840),
    (3632, 3840),
    (8192, 3840),
    (1, 8192),
    (4, 6144),
    (32, 8192),
    (64, 8192),
    (2048, 8192),
    (4096, 1024),
]


def parse_case(text):
    try:
        seq_len, hidden = map(int, text.split(","))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("case must be seq_len,hidden") from exc
    if seq_len <= 0 or not 0 < hidden <= 8192:
        raise argparse.ArgumentTypeError(
            "seq_len must be positive and hidden must be in 1..8192"
        )
    return seq_len, hidden


def eager_norm(x, weight):
    return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + EPS) * weight


def autocast_norm(x, weight):
    """The model's RMSNorm under torch.autocast: pow / rsqrt upcast, one rounding back to BF16 (fp32_norm=True)."""
    out = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + EPS)
    return (out * weight).to(x.dtype)


def exact_expected(seq_len, hidden, fp32_norm=False):
    """Rows the kernel reproduces eager on bit for bit (reduction order of torch-xpu), see rmsnorm_scale_gate.cpp."""
    if fp32_norm:
        return hidden % 128 == 0 and hidden >= 256 and seq_len >= 32
    return hidden % 256 == 0 and seq_len >= 32


def measure_ms(fn, warmup, rep):
    median_ms, _, _ = triton.testing.do_bench(
        fn, warmup=warmup, rep=rep, quantiles=[0.5, 0.2, 0.8]
    )
    return median_ms


def run_case(seq_len, hidden, warmup, rep, check, fp32_norm):
    x = torch.randn(1, seq_len, hidden, device="xpu", dtype=torch.bfloat16)
    residual = torch.randn_like(x)
    weight = torch.randn(hidden, device="xpu", dtype=torch.bfloat16)
    next_weight = torch.randn_like(weight)
    gate = torch.randn(1, 1, hidden, device="xpu", dtype=torch.bfloat16)
    scale = torch.randn_like(gate)

    norm = autocast_norm if fp32_norm else eager_norm
    ops = {
        "rmsnorm_scale": (
            lambda: rmsnorm_scale(x, weight, scale, EPS, fp32_norm),
            lambda: norm(x, weight) * scale,
            1,
        ),
        "rmsnorm_tanh_gate_residual": (
            lambda: rmsnorm_tanh_gate_residual(
                x, gate, residual, weight, EPS, fp32_norm
            ),
            lambda: residual + torch.tanh(gate) * norm(x, weight),
            1,
        ),
        "rmsnorm_tanh_gate_residual_rmsnorm_scale": (
            lambda: rmsnorm_tanh_gate_residual_rmsnorm_scale(
                x, gate, residual, weight, next_weight, scale, EPS, fp32_norm
            ),
            lambda: (lambda y: (y, norm(y, next_weight) * scale))(
                residual + torch.tanh(gate) * norm(x, weight)
            ),
            2,
        ),
    }
    exact = check == "auto" and exact_expected(seq_len, hidden, fp32_norm)
    rows = []
    for name, (fused, eager, outputs) in ops.items():
        # Same numeric check as tests/test_rmsnorm_scale_gate.py before timing: zero tolerance where the kernel
        # reproduces eager's reduction order, BF16 tolerance elsewhere (or everywhere with --check tolerance).
        tol = 0.0 if exact else 2.0**-5
        with torch.autocast("xpu", dtype=torch.bfloat16, enabled=fp32_norm):
            for a, b in zip(
                (fused(),) if outputs == 1 else fused(),
                (eager(),) if outputs == 1 else eager(),
            ):
                torch.testing.assert_close(a, b, atol=tol, rtol=tol)
            fused_ms = measure_ms(fused, warmup, rep)
            eager_ms = measure_ms(eager, warmup, rep)
        rows.append(
            {
                "op": name,
                "seq_len": seq_len,
                "hidden": hidden,
                "dtype": "bf16",
                "fp32_norm": fp32_norm,
                "exact_checked": exact,
                "device": torch.xpu.get_device_name(0),
                "torch": torch.__version__,
                "sglang_kernel_xpu": importlib.metadata.version("sglang-kernel-xpu"),
                "warmup_ms": warmup,
                "rep_ms": rep,
                "fused_ms": round(fused_ms, 5),
                "eager_ms": round(eager_ms, 5),
                "speedup_vs_eager": round(eager_ms / fused_ms, 4),
            }
        )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", action="append", type=parse_case)
    parser.add_argument("--warmup", type=int, default=25, help="warmup time in ms")
    parser.add_argument("--rep", type=int, default=100, help="measurement time in ms")
    parser.add_argument("--seed", type=int, default=1201)
    parser.add_argument(
        "--fp32-norm",
        action="store_true",
        help="fp32_norm=True, compared with the eager chain under torch.autocast (hidden must be a multiple of 128)",
    )
    parser.add_argument(
        "--check",
        choices=["auto", "tolerance"],
        default="auto",
        help="auto: zero tolerance where the op reproduces eager exactly; tolerance: 2^-5 (4 BF16 steps) everywhere",
    )
    args = parser.parse_args()
    if args.warmup < 1 or args.rep < 1:
        parser.error("warmup and rep must be positive")
    if not torch.xpu.is_available():
        parser.error("XPU is required")
    require_arch("xe20")
    torch.manual_seed(args.seed)
    for seq_len, hidden in args.case or DEFAULT_CASES:
        for row in run_case(
            seq_len, hidden, args.warmup, args.rep, args.check, args.fp32_norm
        ):
            print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
