# SPDX-License-Identifier: Apache-2.0
"""One MoE layer end to end, sgl-kernel's native kernels vs deepklox.

Per format, the same activations, routing and quantized weights go through the
public entry point twice:

  native    USE_DEEPKLOX off, natural-layout weights
  deepklox  USE_DEEPKLOX on, weights and scales prepacked at "load time"
            (outside the timed region, as in production)

plus deepklox's two grouped GEMMs alone (deepklox.moe_gemm with operands
prepared outside the timed region). pipeline - gemms is what the integration
costs per call on top of deepklox's kernels: routing, scatter, activation
quantization, A-scale packing, the activation and the combine.

The two backends' outputs must agree (cosine >= --min-cosine); a format whose
deepklox pipeline is slower than native exits non-zero.

Entry points: MXFP8 and 128x128-block FP8 through cutlass_fused_experts_fp8,
MXFP4 through cutlass_fused_experts_mxfp4, bf16 through fused_experts.
Per-tensor FP8 has no native Xe3 path, so it is timed on deepklox only.
"""

import argparse
import itertools
import statistics
import time
from typing import Callable, Dict

import torch
import torch.nn.functional as F

# Qwen3-30B-A3B, unsharded, E=8 as in the grouped-GEMM bake-off.
_HIDDEN, _INTER, _EXPERTS = 2048, 768, 8
# tokens, topk: every token routes to every expert, so each expert sees
# `tokens` rows (decode = 1, step = 32), the bake-off's M profiles.
_PROFILES = {"decode": (1, _EXPERTS), "step": (32, _EXPERTS)}
_KINDS = ("mxfp8", "fp8_block", "mxfp4", "bf16", "fp8_tensor")
_FP8_MAX = 448.0
_E2M1 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]


def _quantize(kind: str, w: torch.Tensor):
    """fp32 [E, N, K] (CPU) -> (weights, logical scales) in the entry points' layout."""
    E, N, K = w.shape
    if kind == "bf16":
        return w.to(torch.bfloat16), None
    if kind == "fp8_tensor":
        exp = torch.ceil(
            torch.log2(w.abs().amax(dim=(1, 2)).clamp(min=1e-12) / _FP8_MAX)
        )
        q = (w / torch.pow(2.0, exp)[:, None, None]).to(torch.float8_e4m3fn)
        return q, (exp + 127).to(torch.uint8)
    if kind == "fp8_block":
        blocks = w.reshape(E, N // 128, 128, K // 128, 128)
        scale = blocks.abs().amax(dim=(2, 4)).clamp(min=1e-12) / _FP8_MAX
        q = (blocks / scale[:, :, None, :, None]).reshape(E, N, K)
        return q.to(torch.float8_e4m3fn), scale
    blocks = w.reshape(E, N, K // 32, 32)
    amax = blocks.abs().amax(dim=-1).clamp(min=1e-12)
    if kind == "mxfp8":
        exp = torch.ceil(torch.log2(amax / _FP8_MAX))
        q = (blocks / torch.pow(2.0, exp)[..., None]).reshape(E, N, K)
        return q.to(torch.float8_e4m3fn), (exp + 127).to(torch.uint8)
    exp = torch.ceil(torch.log2(amax / 6.0))
    scaled = (blocks / torch.pow(2.0, exp)[..., None]).reshape(E, N, K)
    idx = (
        (scaled.abs().clamp(max=6.0).unsqueeze(-1) - torch.tensor(_E2M1))
        .abs()
        .argmin(-1)
    )
    nib = ((scaled < 0).to(torch.uint8) << 3) | idx.to(torch.uint8)
    pairs = nib.reshape(E, N, K // 2, 2)
    return (pairs[..., 0] | (pairs[..., 1] << 4)).to(torch.uint8), (exp + 127).to(
        torch.uint8
    )


def _time(call: Callable[[], torch.Tensor], warmup: int, runs: int) -> float:
    """Median device time of one call, in us. Each call gets its own event
    pair: CRI cards stall for milliseconds at random, and one stall would
    dominate the mean of a back-to-back loop."""
    for _ in range(warmup):
        call()
    torch.xpu.synchronize()
    times = []
    for _ in range(runs):
        start, end = (torch.xpu.Event(enable_timing=True) for _ in range(2))
        start.record()
        call()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end) * 1000)  # ms -> us
    return statistics.median(times)


def _call(moe, kind, x, w1, w2, s1, s2, topk_w, topk_ids):
    if kind == "mxfp4":
        return lambda: moe.cutlass_fused_experts_mxfp4(
            x, w1, w2, s1, s2, topk_w, topk_ids
        )
    if kind in ("mxfp8", "fp8_block"):
        E, dev = w1.shape[0], x.device
        unused = torch.empty((0,), dtype=torch.int64, device=dev)
        workspace = torch.zeros((64 * 1024 * 1024,), dtype=torch.uint8, device=dev)
        bufs = [torch.empty((E,), dtype=torch.int32, device=dev)] + [
            torch.empty((E, 3), dtype=torch.int32, device=dev) for _ in range(2)
        ]
        return lambda: moe.cutlass_fused_experts_fp8(
            x,
            w1,
            w2,
            s1,
            s2,
            topk_w,
            topk_ids,
            *([unused] * 4),
            workspace,
            *([unused] * 5),
            *bufs,
            use_mxfp8=kind == "mxfp8",
        )
    return lambda: moe.fused_experts(
        x,
        w1,
        w2,
        topk_w,
        topk_ids,
        use_fp8_w8a8=kind == "fp8_tensor",
        w1_scale=s1,
        w2_scale=s2,
    )


def run_case(moe, deepklox, kind, profile, args) -> Dict:
    tokens, topk = _PROFILES[profile]
    dev = "xpu"
    torch.manual_seed(0)
    x = (torch.randn(tokens, _HIDDEN) * 0.5).to(torch.bfloat16).to(dev)
    topk_ids = torch.arange(topk, dtype=torch.int32).repeat(tokens, 1).to(dev)
    topk_w = torch.softmax(torch.randn(tokens, topk), -1).to(dev)
    w1, s1 = _quantize(kind, torch.randn(_EXPERTS, 2 * _INTER, _HIDDEN) * 0.05)
    w2, s2 = _quantize(kind, torch.randn(_EXPERTS, _HIDDEN, _INTER) * 0.05)
    row = {"kind": kind, "case": profile, "tokens": tokens, "rows": tokens * topk}

    out_native = None
    if kind != "fp8_tensor":
        moe.use_deepklox_api = lambda: False
        nat = [t.to(dev) if t is not None else None for t in (w1, w2, s1, s2)]
        native = _call(moe, kind, x, *nat, topk_w, topk_ids)
        row["native_us"] = round(_time(native, args.warmup, args.runs), 2)
        out_native = native()

    # Load-time prep, outside the timed region.
    q1, q2 = (moe.prepack_moe_weights_xe3(w.to(dev)) for w in (w1, w2))
    p1, p2 = (
        None if s is None else moe.prepack_moe_weight_scales_xe3(s.to(dev))
        for s in (s1, s2)
    )
    moe.use_deepklox_api = lambda: True
    dk = _call(moe, kind, x, q1, q2, p1, p2, topk_w, topk_ids)
    row["deepklox_us"] = round(_time(dk, args.warmup, args.runs), 2)
    out_dk = dk()

    # deepklox's two GEMMs alone, operands prepared outside the timed region.
    rows = tokens * topk
    counts = torch.full((_EXPERTS,), tokens, dtype=torch.int32, device=dev)
    a1 = (torch.randn(rows, _HIDDEN) * 0.5).to(torch.bfloat16).to(dev)
    a2 = (torch.randn(rows, _INTER) * 0.5).to(torch.bfloat16).to(dev)
    c1 = torch.empty((rows, 2 * _INTER), dtype=torch.bfloat16, device=dev)
    c2 = torch.empty((rows, _HIDDEN), dtype=torch.bfloat16, device=dev)
    gemm_args = []
    for a, w, p, c in ((a1, q1, p1, c1), (a2, q2, p2, c2)):
        if kind == "bf16":
            gemm_args.append(dict(A=a, B=w, out=c))
            continue
        a_q, a_s = moe._deepklox_quantize_a(a, kind)
        b = w.view(torch.uint8) if kind == "mxfp4" else w
        b_s = p if kind == "fp8_block" else p.view(torch.float8_e8m0fnu)
        gemm_args.append(
            dict(
                A=a_q,
                B=b,
                a_scale=moe._deepklox_pack_a_scales(a_s, counts),
                b_scale=b_s,
                out=c,
            )
        )

    def gemms():
        for g in gemm_args:
            g = dict(g)
            deepklox.moe_gemm(g.pop("A"), g.pop("B"), m_counts=counts, **g)

    row["dk_gemms_us"] = round(_time(gemms, args.warmup, args.runs), 2)
    row["dk_overhead_us"] = round(row["deepklox_us"] - row["dk_gemms_us"], 2)

    failures = []
    if out_native is not None:
        row["speedup"] = round(row["native_us"] / row["deepklox_us"], 2)
        cos = F.cosine_similarity(
            out_native.float().flatten(), out_dk.float().flatten(), dim=0
        )
        row["cosine"] = round(cos.item(), 5)
        # NaN compares false against the threshold, so test for it explicitly.
        if not row["cosine"] >= args.min_cosine:
            failures.append(f"cosine {row['cosine']} < {args.min_cosine}")
        if row["deepklox_us"] > row["native_us"]:
            failures.append("deepklox pipeline slower than native")
    row["status"] = "; ".join(failures) or "ok"
    return row


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--kinds", default=",".join(_KINDS))
    ap.add_argument("--profiles", default=",".join(_PROFILES))
    ap.add_argument("--warmup", type=int, default=1)
    # The simulator is deterministic, so one timed call is enough there.
    ap.add_argument("--runs", type=int, default=1)
    ap.add_argument("--min-cosine", type=float, default=0.99)
    args = ap.parse_args()
    if not (hasattr(torch, "xpu") and torch.xpu.is_available()):
        raise SystemExit("no XPU device")
    import deepklox
    from sgl_kernel import moe

    rows = []
    for kind, profile in itertools.product(
        [s.strip() for s in args.kinds.split(",") if s.strip()],
        [s.strip() for s in args.profiles.split(",") if s.strip()],
    ):
        print(f"[{time.strftime('%H:%M:%S')}] {kind} {profile}", flush=True)
        try:
            row = run_case(moe, deepklox, kind, profile, args)
        except Exception as exc:  # one case failing must not sink the sweep
            row = {
                "kind": kind,
                "case": profile,
                "status": f"error: {type(exc).__name__}: {exc}",
            }
        rows.append(row)
        print(row, flush=True)

    print("\n=== MoE layer: native vs deepklox ===")
    try:
        import pandas as pd

        print(pd.DataFrame(rows).to_markdown(index=False))
    except ImportError:
        for row in rows:
            print(row)
    bad = [r for r in rows if r["status"] != "ok"]
    if bad:
        raise SystemExit(f"{len(bad)} case(s) failed")


if __name__ == "__main__":
    main()
