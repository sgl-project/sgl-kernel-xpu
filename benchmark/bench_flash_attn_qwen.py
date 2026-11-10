"""Benchmark flash_attn_with_kvcache for Qwen production shapes (unified).

Covers three model families in a single file:
  - Qwen3-32B    (head_dim=128, 16/32 Q heads, 2/4 KV heads)
  - Qwen3-235B   (head_dim=128, 16 Q heads, 1 KV head)
  - Qwen3.5-397B (head_dim=256, 8 Q heads, 1 KV head)

Each model has 4 bf16 shapes (2 prefill + 2 decode) and 4 fp8_e4m3 shapes.

Usage:
    source /PATH/TO/ONEAPI/setvars.sh
    python benchmark/bench_flash_attn_qwen.py --model 32b
    python benchmark/bench_flash_attn_qwen.py --model 235b
    python benchmark/bench_flash_attn_qwen.py --model 397b
    python benchmark/bench_flash_attn_qwen.py --model all
    python benchmark/bench_flash_attn_qwen.py --model 32b --device 1
"""

import argparse
import math

import torch
from sgl_kernel.flash_attn import flash_attn_with_kvcache
from sgl_kernel.utils import quantize_per_tensor_fp8

# ---------------------------------------------------------------------------
# Shape definitions:
#   (name, batch, total_q, nheads_q, nheads_kv, head_dim,
#    page_size, kv_seq_length, max_seqlen_q, precision)
# ---------------------------------------------------------------------------

SHAPES_32B = [
    # (name, batch, total_q, nheads_q, nheads_kv, head_dim, page_size, kv_seq_len, max_seqlen_q, precision)
    ("prefill_bf16_b1_q1024", 1, 1024, 16, 2, 128, 128, 1024, 1024, "bf16"),
    ("decode_bf16_b64_kv5120", 64, 64, 16, 2, 128, 128, 5120, 1, "bf16"),
    ("prefill_bf16_b1_q8192", 1, 8192, 32, 4, 128, 128, 8192, 8192, "bf16"),
    ("decode_bf16_b32_kv8704", 32, 32, 32, 4, 128, 128, 8704, 1, "bf16"),
    ("prefill_fp8_b1_q1024", 1, 1024, 16, 2, 128, 128, 1024, 1024, "fp8_e4m3"),
    ("decode_fp8_b128_kv5120", 128, 128, 16, 2, 128, 128, 5120, 1, "fp8_e4m3"),
    ("prefill_fp8_b1_q8192", 1, 8192, 32, 4, 128, 128, 8192, 8192, "fp8_e4m3"),
    ("decode_fp8_b32_kv8704", 32, 32, 32, 4, 128, 128, 8704, 1, "fp8_e4m3"),
]

SHAPES_235B = [
    ("prefill_bf16_b1_q1024", 1, 1024, 16, 1, 128, 128, 1024, 1024, "bf16"),
    ("prefill_bf16_b1_q8192", 1, 8192, 16, 1, 128, 128, 8192, 8192, "bf16"),
    ("decode_bf16_b16_kv8704", 16, 16, 16, 1, 128, 128, 8704, 1, "bf16"),
    ("decode_bf16_b32_kv5120", 32, 32, 16, 1, 128, 128, 5120, 1, "bf16"),
    ("prefill_fp8_b1_q1024", 1, 1024, 16, 1, 128, 128, 1024, 1024, "fp8_e4m3"),
    ("prefill_fp8_b1_q8192", 1, 8192, 16, 1, 128, 128, 8192, 8192, "fp8_e4m3"),
    ("decode_fp8_b16_kv8704", 16, 16, 16, 1, 128, 128, 8704, 1, "fp8_e4m3"),
    ("decode_fp8_b64_kv5120", 64, 64, 16, 1, 128, 128, 5120, 1, "fp8_e4m3"),
]

SHAPES_397B = [
    ("prefill_bf16_b1_q1024", 1, 1024, 8, 1, 256, 128, 1024, 1024, "bf16"),
    ("prefill_bf16_b1_q8192", 1, 8192, 8, 1, 256, 128, 8192, 8192, "bf16"),
    ("decode_bf16_b16_kv5120", 16, 16, 8, 1, 256, 128, 5120, 1, "bf16"),
    ("decode_bf16_b16_kv8704", 16, 16, 8, 1, 256, 128, 8704, 1, "bf16"),
    ("prefill_fp8_b1_q1024", 1, 1024, 8, 1, 256, 128, 1024, 1024, "fp8_e4m3"),
    ("prefill_fp8_b1_q8192", 1, 8192, 8, 1, 256, 128, 8192, 8192, "fp8_e4m3"),
    ("decode_fp8_b16_kv5120", 16, 16, 8, 1, 256, 128, 5120, 1, "fp8_e4m3"),
    ("decode_fp8_b16_kv8704", 16, 16, 8, 1, 256, 128, 8704, 1, "fp8_e4m3"),
]

MODEL_SHAPES = {
    "32b": ("Qwen3-32B", SHAPES_32B),
    "235b": ("Qwen3-235B", SHAPES_235B),
    "397b": ("Qwen3.5-397B", SHAPES_397B),
}

# Decode split candidates (broader list covers all three models)
DECODE_SPLITS = [0, 1, 2, 4, 6, 8, 12, 16, 24, 32]


def do_bench_xpu(fn, warmup=20, rep=50, trials=10):
    """Batched XPU-event timing: each trial times `rep` back-to-back calls, hiding the
    per-event floor and host submit gaps. Returns per-call (median_us, min_us, max_us) over trials.
    """
    for _ in range(warmup):
        fn()
    torch.xpu.synchronize()

    start_events = [torch.xpu.Event(enable_timing=True) for _ in range(trials)]
    end_events = [torch.xpu.Event(enable_timing=True) for _ in range(trials)]

    for i in range(trials):
        start_events[i].record()
        for _ in range(rep):
            fn()
        end_events[i].record()
    torch.xpu.synchronize()

    times = sorted(
        s.elapsed_time(e) * 1000 / rep for s, e in zip(start_events, end_events)
    )
    return times[len(times) // 2], times[0], times[-1]


def build_inputs(
    batch,
    total_q,
    nheads_q,
    nheads_kv,
    head_dim,
    page_size,
    kv_seq_length,
    max_seqlen_q,
    precision,
    device,
):
    """Build all input tensors for one shape."""
    is_fp8 = precision == "fp8_e4m3"
    input_dtype = torch.bfloat16
    kernel_dtype = torch.float8_e4m3fn if is_fp8 else input_dtype

    # --- Q: always bfloat16 input ---
    q = torch.randn(total_q, nheads_q, head_dim, device=device, dtype=input_dtype)

    # --- KV Cache (paged) ---
    max_blocks = math.ceil(kv_seq_length / page_size)
    num_pages = max(513, batch * max_blocks)

    k_cache = torch.randn(
        num_pages, page_size, nheads_kv, head_dim, device=device, dtype=input_dtype
    )
    v_cache = torch.randn(
        num_pages, page_size, nheads_kv, head_dim, device=device, dtype=input_dtype
    )

    # --- Page table: (batch, max_blocks) ---
    page_table = (
        torch.arange(batch * max_blocks, device=device, dtype=torch.int32)
        .reshape(batch, max_blocks)
        .contiguous()
    )

    # --- Cache seqlens ---
    cache_seqlens = torch.full(
        (batch,), kv_seq_length, dtype=torch.int32, device=device
    )

    # --- cu_seqlens_q ---
    is_decode = total_q == batch
    if is_decode:
        cu_seqlens_q = torch.arange(0, batch + 1, 1, dtype=torch.int32, device=device)
        actual_max_seqlen_q = 1
    else:
        q_len_per_seq = total_q // batch
        cu_seqlens_q = torch.arange(
            0,
            (batch + 1) * q_len_per_seq,
            q_len_per_seq,
            dtype=torch.int32,
            device=device,
        )
        actual_max_seqlen_q = q_len_per_seq

    # --- FP8 quantization ---
    q_descale = None
    k_descale = None
    v_descale = None
    if is_fp8:
        q, q_descale = quantize_per_tensor_fp8(q, kernel_dtype)
        k_cache, k_descale = quantize_per_tensor_fp8(k_cache, kernel_dtype)
        v_cache, v_descale = quantize_per_tensor_fp8(v_cache, kernel_dtype)

    # --- Causal: prefill uses causal, decode does not ---
    causal = not is_decode

    return {
        "q": q,
        "k_cache": k_cache,
        "v_cache": v_cache,
        "page_table": page_table,
        "cache_seqlens": cache_seqlens,
        "cu_seqlens_q": cu_seqlens_q,
        "max_seqlen_q": actual_max_seqlen_q,
        "max_seqlen_k": 0,  # 0 indicates kernel automatically computes or uses cache_seqlens
        "q_descale": q_descale,
        "k_descale": k_descale,
        "v_descale": v_descale,
        "causal": causal,
        "kv_seq_length": kv_seq_length,
        "max_blocks": max_blocks,
    }


def run_benchmark(model_key, device_id=0):
    model_name, shapes = MODEL_SHAPES[model_key]
    torch.xpu.set_device(device_id)
    device = torch.device(f"xpu:{device_id}")
    results = []

    print(f"{'='*120}")
    print(f"{model_name} Flash Attention Benchmark (flash_attn_with_kvcache)")
    print(f"Device: {torch.xpu.get_device_name(device_id)} (Device ID: {device_id})")
    print(f"{'='*120}\n")

    for (
        name,
        batch,
        total_q,
        nheads_q,
        nheads_kv,
        head_dim,
        page_size,
        kv_seq_length,
        max_seqlen_q,
        precision,
    ) in shapes:

        softmax_scale = 1.0 / (head_dim**0.5)
        max_blocks = math.ceil(kv_seq_length / page_size)
        print(f"--- {name} ---")
        print(
            f"    q[{total_q},{nheads_q},{head_dim}]:{precision}  "
            f"k_cache[513,{page_size},{nheads_kv},{head_dim}]:{precision}"
        )
        print(
            f"    page_table[{batch},{max_blocks}]:i32  "
            f"cache_seqlens[{batch}]={kv_seq_length}:i32  max_seqlen_q={max_seqlen_q}"
        )

        inputs = build_inputs(
            batch=batch,
            total_q=total_q,
            nheads_q=nheads_q,
            nheads_kv=nheads_kv,
            head_dim=head_dim,
            page_size=page_size,
            kv_seq_length=kv_seq_length,
            max_seqlen_q=max_seqlen_q,
            precision=precision,
            device=device,
        )

        is_decode = total_q == batch
        splits_to_test = DECODE_SPLITS if is_decode else [0]
        best_median_us = float("inf")
        best_min_us = float("inf")
        best_max_us = float("inf")
        best_split = 0

        for splits in splits_to_test:

            def fn_split(s=splits):
                flash_attn_with_kvcache(
                    inputs["q"],
                    inputs["k_cache"],
                    inputs["v_cache"],
                    cache_seqlens=inputs["cache_seqlens"],
                    page_table=inputs["page_table"],
                    cu_seqlens_q=inputs["cu_seqlens_q"],
                    max_seqlen_q=inputs["max_seqlen_q"],
                    max_seqlen_k=inputs["max_seqlen_k"],
                    q_descale=inputs["q_descale"],
                    k_descale=inputs["k_descale"],
                    v_descale=inputs["v_descale"],
                    softmax_scale=softmax_scale,
                    causal=inputs["causal"],
                    window_size=(-1, -1),
                    num_splits=s,
                )

            try:
                cur_median, cur_min, cur_max = do_bench_xpu(fn_split)
                if cur_median < best_median_us:
                    best_median_us = cur_median
                    best_min_us = cur_min
                    best_max_us = cur_max
                    best_split = splits
            except Exception:
                pass

        if best_median_us == float("inf"):
            print(f"    [ERROR] Execution failed\n")
            results.append(
                {
                    "name": name,
                    "batch": batch,
                    "total_q": total_q,
                    "nheads_q": nheads_q,
                    "nheads_kv": nheads_kv,
                    "head_dim": head_dim,
                    "max_seqlen_q": max_seqlen_q,
                    "kv_seq_length": inputs["kv_seq_length"],
                    "precision": precision,
                    "causal": inputs["causal"],
                    "median_ms": -1,
                    "min_ms": -1,
                    "max_ms": -1,
                    "tflops": -1,
                    "bandwidth_gbps": -1,
                    "error": "failed",
                }
            )
            continue

        median_us, min_us, max_us = best_median_us, best_min_us, best_max_us
        median_ms, min_ms, max_ms = median_us / 1000.0, min_us / 1000.0, max_us / 1000.0

        # Compute TFLOPS and Bandwidth
        kv_len = inputs["kv_seq_length"]
        in_elem = 1 if precision == "fp8_e4m3" else 2
        out_elem = 2

        if inputs["causal"]:
            q_len = total_q // batch
            pairs_per_seq = sum((kv_len - q_len) + i + 1 for i in range(q_len))
            flops = batch * nheads_q * pairs_per_seq * 4 * head_dim
            eff_ratio = (
                pairs_per_seq / (q_len * kv_len) if (q_len * kv_len) > 0 else 0.5
            )
            total_bytes = (
                total_q * nheads_q * head_dim * in_elem
                + batch * kv_len * nheads_kv * head_dim * in_elem * eff_ratio * 2
                + total_q * nheads_q * head_dim * out_elem
            )
        else:
            flops = batch * nheads_q * kv_len * 4 * head_dim
            total_bytes = (
                total_q * nheads_q * head_dim * in_elem
                + batch * kv_len * nheads_kv * head_dim * in_elem * 2
                + total_q * nheads_q * head_dim * out_elem
            )

        tflops = flops * 1e-12 / (median_us * 1e-6)
        bandwidth_gbps = total_bytes * 1e-9 / (median_us * 1e-6)

        results.append(
            {
                "name": name,
                "batch": batch,
                "total_q": total_q,
                "nheads_q": nheads_q,
                "nheads_kv": nheads_kv,
                "head_dim": head_dim,
                "max_seqlen_q": max_seqlen_q,
                "kv_seq_length": kv_len,
                "precision": precision,
                "causal": inputs["causal"],
                "median_ms": round(median_ms, 4),
                "min_ms": round(min_ms, 4),
                "max_ms": round(max_ms, 4),
                "tflops": round(tflops, 2),
                "bandwidth_gbps": round(bandwidth_gbps, 2),
            }
        )
        print(
            f"    actual_max_seqlen_q={inputs['max_seqlen_q']}  "
            f"kv_len={kv_len}  causal={inputs['causal']}  split={best_split}"
        )
        print(
            f"    median={median_ms:.4f} ms ({median_us:.2f} us)  min={min_ms:.4f} ms  "
            f"max={max_ms:.4f} ms"
        )
        print(f"    TFLOPS={tflops:.2f}  Bandwidth={bandwidth_gbps:.2f} GB/s\n")

    # Summary table in ms
    print(f"{'='*120}")
    print(
        f"{'Shape':<30} {'Batch':>5} {'Q':>6} {'KV':>6} {'Prec':>8} "
        f"{'Causal':>6} {'Med(ms)':>9} {'Min(ms)':>9} {'Max(ms)':>9} "
        f"{'TFLOPS':>8} {'BW(GB/s)':>9}"
    )
    print(f"{'-'*120}")
    for r in results:
        if r["median_ms"] < 0:
            print(
                f"{r['name']:<30} {r['batch']:>5} {r['total_q']:>6} "
                f"{r['kv_seq_length']:>6} {r['precision']:>8} "
                f"{str(r['causal']):>6} {'ERROR':>9} {'':>9} {'':>9} "
                f"{'':>8} {'':>9}"
            )
        else:
            print(
                f"{r['name']:<30} {r['batch']:>5} {r['total_q']:>6} "
                f"{r['kv_seq_length']:>6} {r['precision']:>8} "
                f"{str(r['causal']):>6} {r['median_ms']:>9.4f} "
                f"{r['min_ms']:>9.4f} {r['max_ms']:>9.4f} "
                f"{r['tflops']:>8.2f} {r['bandwidth_gbps']:>9.2f}"
            )
    print(f"{'='*120}\n")

    # Roofline analysis for prefill shapes
    print("Roofline Analysis for Prefill Shapes:")
    for r in results:
        if r["causal"]:
            tflops_str = f"{r['tflops']} TFLOPS" if r["median_ms"] > 0 else "ERROR"
            print(
                f"  * {r['name']:<30} (q_len={r['max_seqlen_q']}): Achieved {tflops_str}"
            )

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Qwen Flash Attention Benchmark (unified: 32B / 235B / 397B)"
    )
    parser.add_argument(
        "--model",
        type=str,
        default="all",
        choices=["32b", "235b", "397b", "all"],
        help="Model to benchmark (default: all)",
    )
    parser.add_argument(
        "--device", type=int, default=0, help="XPU device index (default: 0)"
    )
    args = parser.parse_args()

    if args.model == "all":
        for key in MODEL_SHAPES:
            run_benchmark(key, device_id=args.device)
    else:
        run_benchmark(args.model, device_id=args.device)
