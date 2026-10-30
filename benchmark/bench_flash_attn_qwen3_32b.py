"""Benchmark flash_attn_with_kvcache for Qwen3-32B production shapes.

Shapes extracted from real Qwen3-32B inference traces:
  - 4 bf16 shapes (2 prefill + 2 decode)
  - 4 fp8_e4m3 shapes (2 prefill + 2 decode)

Usage:
    source /PATH/TO/ONEAPI/setvars.sh
    python benchmark/bench_flash_attn_qwen3_32b.py
"""

import torch
from sgl_kernel.flash_attn import flash_attn_with_kvcache
from sgl_kernel.utils import quantize_per_tensor_fp8

# ---------------------------------------------------------------------------
# Shape definitions: (name, batch, total_q, nheads_q, nheads_kv, head_dim,
#                    page_size, max_blocks_per_seq, max_seqlen_q, precision)
# ---------------------------------------------------------------------------
SHAPES = [
    # (name, batch, total_q, nheads_q, nheads_kv, head_dim, page_size, max_blocks, max_seqlen_q, precision)
    ("prefill_bf16_b1_q1024", 1, 1024, 16, 2, 128, 128, 8, 1024, "bf16"),
    ("decode_bf16_b64_kv5120", 64, 64, 16, 2, 128, 128, 40, 1, "bf16"),
    ("prefill_bf16_b1_q8192", 1, 8192, 32, 4, 128, 128, 64, 8192, "bf16"),
    ("decode_bf16_b32_kv8704", 32, 32, 32, 4, 128, 128, 68, 1, "bf16"),
    ("prefill_fp8_b1_q1024", 1, 1024, 16, 2, 128, 128, 8, 1024, "fp8_e4m3"),
    ("decode_fp8_b128_kv5120", 128, 128, 16, 2, 128, 128, 40, 1, "fp8_e4m3"),
    ("prefill_fp8_b1_q8192", 1, 8192, 32, 4, 128, 128, 64, 8192, "fp8_e4m3"),
    ("decode_fp8_b32_kv8704", 32, 32, 32, 4, 128, 128, 68, 1, "fp8_e4m3"),
]

SOFTMAX_SCALE = 1.0 / (128**0.5)  # 0.088388347648318433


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
    max_blocks,
    max_seqlen_q,
    precision,
    device,
):
    """Build all input tensors for one shape."""
    is_fp8 = precision == "fp8_e4m3"
    input_dtype = torch.bfloat16
    kernel_dtype = torch.float8_e4m3fn if is_fp8 else input_dtype

    # --- Q ---
    q = torch.randn(total_q, nheads_q, head_dim, device=device, dtype=input_dtype)

    # --- KV Cache (paged) ---
    num_pages = batch * max_blocks
    k_cache = torch.randn(
        num_pages, page_size, nheads_kv, head_dim, device=device, dtype=input_dtype
    )
    v_cache = torch.randn(
        num_pages, page_size, nheads_kv, head_dim, device=device, dtype=input_dtype
    )

    # --- Page table: (batch, max_blocks) ---
    # Sequential allocation: each sequence gets contiguous pages,
    # matching real inference where pages are allocated sequentially.
    page_table = (
        torch.arange(num_pages, device=device, dtype=torch.int32)
        .reshape(batch, max_blocks)
        .contiguous()
    )

    # --- Cache seqlens: each sequence uses all its allocated blocks ---
    # Use full page-table capacity so the benchmark exercises the whole
    # page_table the user specified.
    kv_seq_length = max_blocks * page_size
    cache_seqlens = torch.full(
        (batch,), kv_seq_length, dtype=torch.int32, device=device
    )

    # --- cu_seqlens_q ---
    is_decode = total_q == batch
    if is_decode:
        cu_seqlens_q = torch.arange(0, batch + 1, 1, dtype=torch.int32, device=device)
        actual_max_seqlen_q = 1
    else:
        # For multi-sequence prefill batch, each active sequence in the batch
        # processes q_len = total_q // batch tokens.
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
        "max_seqlen_k": kv_seq_length,
        "q_descale": q_descale,
        "k_descale": k_descale,
        "v_descale": v_descale,
        "causal": causal,
        "kv_seq_length": kv_seq_length,
    }


def run_benchmark():
    device = torch.device("xpu")
    results = []

    print(f"{'='*100}")
    print(f"Qwen3-32B Flash Attention Benchmark (flash_attn_with_kvcache)")
    print(f"Device: {torch.xpu.get_device_name(0)}")
    print(f"softmax_scale = {SOFTMAX_SCALE}")
    print(f"{'='*100}\n")

    for (
        name,
        batch,
        total_q,
        nheads_q,
        nheads_kv,
        head_dim,
        page_size,
        max_blocks,
        max_seqlen_q,
        precision,
    ) in SHAPES:

        print(f"--- {name} ---")
        print(
            f"    q[{total_q},{nheads_q},{head_dim}]:{precision}  "
            f"k_cache[{batch*max_blocks},{page_size},{nheads_kv},{head_dim}]:{precision}"
        )
        print(
            f"    page_table[{batch},{max_blocks}]:i32  "
            f"cache_seqlens[{batch}]:i32  profiler_max_seqlen_q={max_seqlen_q}"
        )

        inputs = build_inputs(
            batch=batch,
            total_q=total_q,
            nheads_q=nheads_q,
            nheads_kv=nheads_kv,
            head_dim=head_dim,
            page_size=page_size,
            max_blocks=max_blocks,
            max_seqlen_q=max_seqlen_q,
            precision=precision,
            device=device,
        )

        # Test optimal splits for decode (both BF16 and FP8)
        is_decode = total_q == batch
        splits_to_test = [0, 1, 2, 4, 8] if is_decode else [0]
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
                    softmax_scale=SOFTMAX_SCALE,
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
            except Exception as e:
                pass

        if best_median_us == float("inf"):
            print(f"    [ERROR] Execution failed")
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
                    "median_us": -1,
                    "min_us": -1,
                    "max_us": -1,
                    "tflops": -1,
                    "bandwidth_gbps": -1,
                    "error": "failed",
                }
            )
            print()
            continue

        median_us, min_us, max_us = best_median_us, best_min_us, best_max_us

        # Compute TFLOPS and Bandwidth
        kv_len = inputs["kv_seq_length"]
        in_elem = 1 if precision == "fp8_e4m3" else 2  # fp8=1B, bf16=2B
        out_elem = 2  # output is always bf16

        if inputs["causal"]:
            # Causal prefill with batch sequences:
            # Each sequence has q_len = total_q // batch tokens.
            # Token i in the new block attends to (kv_len - q_len) context + (i + 1) tokens.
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
            # Decode: batch sequences, each 1 query token attending to full kv_len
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
                "median_us": round(median_us, 2),
                "min_us": round(min_us, 2),
                "max_us": round(max_us, 2),
                "tflops": round(tflops, 2),
                "bandwidth_gbps": round(bandwidth_gbps, 2),
            }
        )
        print(
            f"    actual_max_seqlen_q={inputs['max_seqlen_q']}  "
            f"kv_len={kv_len}  causal={inputs['causal']}  split={best_split}"
        )
        print(
            f"    median={median_us:.2f} us  min={min_us:.2f} us  "
            f"max={max_us:.2f} us"
        )
        print(f"    TFLOPS={tflops:.2f}  Bandwidth={bandwidth_gbps:.2f} GB/s")
        print()

    # Summary table
    print(f"{'='*120}")
    print(
        f"{'Shape':<30} {'Batch':>5} {'Q':>6} {'KV':>6} {'Prec':>8} "
        f"{'Causal':>6} {'Med(us)':>9} {'Min(us)':>9} {'Max(us)':>9} "
        f"{'TFLOPS':>8} {'BW(GB/s)':>9}"
    )
    print(f"{'-'*120}")
    for r in results:
        if r["median_us"] < 0:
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
                f"{str(r['causal']):>6} {r['median_us']:>9.2f} "
                f"{r['min_us']:>9.2f} {r['max_us']:>9.2f} "
                f"{r['tflops']:>8.2f} {r['bandwidth_gbps']:>9.2f}"
            )
    print(f"{'='*120}\n")

    # Roofline analysis for prefill shapes
    print(
        "Roofline Analysis for Prefill Shapes (Theoretical Peak Bandwidth = 1.1 TB/s):"
    )
    for r in results:
        if r["causal"]:
            tflops_str = f"{r['tflops']} TFLOPS" if r["median_us"] > 0 else "ERROR"
            print(
                f"  * {r['name']:<30} (q_len={r['max_seqlen_q']}): Achieved {tflops_str}"
            )

    return results


if __name__ == "__main__":
    run_benchmark()
