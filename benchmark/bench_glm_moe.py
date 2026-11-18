# SPDX-License-Identifier: Apache-2.0
"""GLM-5.3-Flash routed-expert MoE on deepklox, per rank (288 experts, top-8,
hidden 4096, clamped SwiGLU at 10, routed scaling 2.5).

Cases (spec 2026-11-12), MXFP8 then MXFP4:
  B1-B5  TP4 (expert width 512)   M = 1, 16, 64, 256, 8192
  B6-B7  TP2 (expert width 1024)  M = 64, 8192
plus one skewed-routing run at M = 8192 per deployment.

Per case: the activation stage alone (clamped SwiGLU, then GEMM2's input
quantization and A-scale packing), GEMM1's input quantization and packing
alone, and the whole layer through fused_experts. Decode is weight-bandwidth
bound, so the layer also reports the touched experts' weight bytes and the
achieved GB/s. Times are medians of per-call device times.
"""

import argparse
import statistics
import time

import torch

H, E, TOPK, LIMIT, RSF = 4096, 288, 8, 10.0, 2.5
CASES = [
    ("B1", "tp4", 1),
    ("B2", "tp4", 16),
    ("B3", "tp4", 64),
    ("B4", "tp4", 256),
    ("B5", "tp4", 8192),
    ("B6", "tp2", 64),
    ("B7", "tp2", 8192),
]
WIDTH = {"tp4": 512, "tp2": 1024}


def median_us(call, warmup, runs):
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
        times.append(start.elapsed_time(end) * 1000)
    return statistics.median(times)


def weights(kind, n, dev):
    """Random GLM-sized weights already in the kind's quantized layout, and the
    bytes one expert's w1 + w2 (with scales) occupy."""
    torch.manual_seed(0)
    if kind == "mxfp4":
        w1 = torch.randint(0, 256, (E, 2 * n, H // 2), dtype=torch.uint8, device=dev)
        w2 = torch.randint(0, 256, (E, H, n // 2), dtype=torch.uint8, device=dev)
        s1 = torch.randint(120, 124, (E, 2 * n, H // 32), dtype=torch.uint8, device=dev)
        s2 = torch.randint(120, 124, (E, H, n // 32), dtype=torch.uint8, device=dev)
    else:
        w1 = (torch.randn(E, 2 * n, H, device=dev) * 2).to(torch.float8_e4m3fn)
        w2 = (torch.randn(E, H, n, device=dev) * 2).to(torch.float8_e4m3fn)
        s1 = torch.randint(118, 122, (E, 2 * n, H // 32), dtype=torch.uint8, device=dev)
        s2 = torch.randint(118, 122, (E, H, n // 32), dtype=torch.uint8, device=dev)
    per_expert = sum(t[0].numel() * t.element_size() for t in (w1, w2, s1, s2))
    return w1, w2, s1, s2, per_expert


def routing(tokens, skewed):
    g = torch.Generator().manual_seed(1)
    logits = torch.randn(tokens, E, generator=g)
    if skewed:
        logits[: (tokens + 1) // 2, :8] += 8.0
    w, ids = torch.topk(torch.sigmoid(logits), TOPK)
    return w / w.sum(-1, keepdim=True), ids.to(torch.int32)


def run(moe, kind, label, tp, tokens, skewed, packed, args):
    dev, n = "xpu", WIDTH[tp]
    q1, q2, p1, p2, per_expert = packed
    topk_w, topk_ids = routing(tokens, skewed)
    touched = int(torch.unique(topk_ids).numel())
    counts = (
        torch.bincount(topk_ids.flatten().long(), minlength=E).to(torch.int32).to(dev)
    )
    rows = tokens * TOPK
    x = (torch.randn(tokens, H) * 0.5).to(torch.bfloat16).to(dev)
    a_rows = (torch.randn(rows, H) * 0.5).to(torch.bfloat16).to(dev)
    h = (torch.randn(rows, 2 * n) * 9.0).to(torch.bfloat16).to(dev)
    tw, ti = topk_w.to(dev), topk_ids.to(dev)
    flags = dict(use_mxfp4_w4a16=True) if kind == "mxfp4" else dict(use_fp8_w8a8=True)

    def activation():
        act = moe._moe_unfused_activation(h, "silu", None, None, LIMIT)
        _, s = moe._deepklox_quantize_a(act, kind)
        moe._deepklox_pack_a_scales(s, counts)

    def gemm1_quant():
        _, s = moe._deepklox_quantize_a(a_rows, kind)
        moe._deepklox_pack_a_scales(s, counts)

    def layer():
        moe.fused_experts(
            x,
            q1,
            q2,
            tw,
            ti,
            w1_scale=p1,
            w2_scale=p2,
            swiglu_limit=LIMIT,
            routed_scaling_factor=RSF,
            **flags,
        )

    act_us = median_us(activation, args.warmup, args.runs)
    q_us = median_us(gemm1_quant, args.warmup, args.runs)
    layer_us = median_us(layer, args.warmup, args.runs)
    weight_bytes = touched * per_expert
    return {
        "id": label + (" skewed" if skewed else ""),
        "kind": kind,
        "tp": tp,
        "M": tokens,
        "experts_touched": touched,
        "activation_us": round(act_us, 1),
        "gemm1_quant_us": round(q_us, 1),
        "layer_us": round(layer_us, 1),
        "weights_MiB": round(weight_bytes / 2**20, 1),
        "weight_GBps": round(weight_bytes / (layer_us * 1e-6) / 1e9, 1),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--kinds", default="mxfp8,mxfp4")
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--runs", type=int, default=20)
    args = ap.parse_args()
    if not (hasattr(torch, "xpu") and torch.xpu.is_available()):
        raise SystemExit("no XPU device")
    from sgl_kernel import moe

    moe.use_deepklox_api = lambda: True
    rows_out = []
    for kind in args.kinds.split(","):
        for tp in ("tp4", "tp2"):
            w1, w2, s1, s2, per_expert = weights(kind, WIDTH[tp], "xpu")
            packed = (
                moe.prepack_moe_weights_xe3(w1),
                moe.prepack_moe_weights_xe3(w2),
                moe.prepack_moe_weight_scales_xe3(s1),
                moe.prepack_moe_weight_scales_xe3(s2),
                per_expert,
            )
            del w1, w2, s1, s2
            for label, ctp, tokens in CASES:
                if ctp != tp:
                    continue
                for skewed in (False, True) if tokens == 8192 else (False,):
                    print(
                        f"[{time.strftime('%H:%M:%S')}] {kind} {label} M={tokens} skewed={skewed}",
                        flush=True,
                    )
                    try:
                        row = run(moe, kind, label, tp, tokens, skewed, packed, args)
                    except Exception as exc:  # one case failing must not sink the sweep
                        row = {
                            "id": label,
                            "kind": kind,
                            "tp": tp,
                            "M": tokens,
                            "status": f"error: {type(exc).__name__}: {exc}",
                        }
                    rows_out.append(row)
                    print(row, flush=True)
            del packed
            torch.xpu.empty_cache()
    print("\n=== GLM-5.3-Flash routed-expert MoE on deepklox, per rank ===")
    try:
        import pandas as pd

        print(pd.DataFrame(rows_out).to_markdown(index=False))
    except ImportError:
        for r in rows_out:
            print(r)


if __name__ == "__main__":
    main()
