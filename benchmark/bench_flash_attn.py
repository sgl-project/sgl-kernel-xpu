from itertools import product

import torch
import triton
from sgl_kernel.flash_attn import flash_attn_varlen_func, flash_attn_with_kvcache
from sgl_kernel.utils import is_xe3_arch, quantize_per_tensor_fp8


def flash_attn_baseline(
    q,
    k_cache,
    v_cache,
    q_descale,
    k_descale,
    v_descale,
    causal,
    window_size,
    softmax_scale,
    sinks,
    cache_seqlens,
    page_table,
    cu_seqlens_q,
    cu_seqlens_k,
    max_seqlen_q,
    max_seqlen_k,
):
    """Baseline Flash Attention implementation"""
    if page_table is not None:
        out, lse, *rest = flash_attn_with_kvcache(
            q,
            k_cache,
            v_cache,
            causal=causal,
            sinks=sinks,
            window_size=window_size,
            softmax_scale=softmax_scale,
            page_table=page_table,
            cache_seqlens=cache_seqlens,
            cu_seqlens_q=cu_seqlens_q,
            max_seqlen_q=max_seqlen_q,
            max_seqlen_k=max_seqlen_k,
            q_descale=q_descale,
            k_descale=k_descale,
            v_descale=v_descale,
            num_splits=0,
            return_softmax_lse=True,
        )
        return out, lse
    else:
        out, lse, *rest = flash_attn_varlen_func(
            q,
            k_cache,
            v_cache,
            causal=causal,
            sinks=sinks,
            window_size=window_size,
            softmax_scale=softmax_scale,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_k,
            max_seqlen_q=max_seqlen_q,
            max_seqlen_k=max_seqlen_k,
            num_splits=0,
            return_softmax_lse=True,
        )
        return out, lse


def do_bench_xpu(fn, warmup=10, rep=20, quantiles=None, trials=5):
    """Batched XPU-event timing: each trial times `rep` back-to-back calls, hiding the
    per-event floor and host submit gaps. Returns per-call ms statistics over trials."""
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

    times = sorted(s.elapsed_time(e) / rep for s, e in zip(start_events, end_events))
    if quantiles is not None:
        return [times[int(len(times) * q)] for q in quantiles]
    return times[len(times) // 2], times[0], times[-1]


def get_effective_attention_pairs(
    q_seq_length, kv_seq_length, causal, window_size=(-1, -1)
):
    diagonal_offset = kv_seq_length - q_seq_length
    window_size_left, window_size_right = window_size
    if causal:
        window_size_right = 0

    effective_pairs = 0
    for query_idx in range(q_seq_length):
        visible_kv_start = 0
        if window_size_left >= 0:
            visible_kv_start = max(0, query_idx + diagonal_offset - window_size_left)

        visible_kv_end = kv_seq_length - 1
        if window_size_right >= 0:
            visible_kv_end = min(
                kv_seq_length - 1, query_idx + diagonal_offset + window_size_right
            )

        visible_kv = max(0, visible_kv_end - visible_kv_start + 1)
        effective_pairs += max(0, visible_kv)
    return effective_pairs


# Benchmark configurations
# Testing both no-page (page_size=0) and paged KV (page_size=128):
#   - prefill: q_seq_length > 1, causal and non-causal
#   - decode:  q_seq_length == 1, causal=False
causal = [True, False]
local = [True, False]
use_sinks = [True, False]
batch_size = [1, 4, 8, 16, 32, 64]
# prefill: q_seq_length in [1024, 2048, 4096]; decode: q_seq_length == 1
q_seq_length_range = [1, 1024, 2048, 4096]
head_dim = [128, 256]
num_heads_q = [16]
num_heads_kv = [2, 8]
kv_seq_length_range = [1024, 2048, 4096, 8192]
# Test both no-page (0) and paged (128)
page_size_range = [0, 128]
precision_range = ["bf16"]
if is_xe3_arch():
    precision_range.extend(["fp8_e4m3", "fp8_e5m2"])
configs = list(
    filter(
        lambda cfg: (
            # Condition 1: causal and local cannot both be True
            not (cfg[0] and cfg[1])
            # Condition 2: when q_seq_length=1, causal must be False
            and (cfg[4] != 1 or not cfg[0])
            # Condition 3: num_heads_q must be a multiple of num_heads_kv (GQA requirement)
            and (cfg[6] % cfg[7] == 0)
            # Condition 4: kv_seq_length >= page_size
            and (cfg[8] >= cfg[9])
            # Condition 5: no_page mode (page_size=0) does not support sink logits
            and (cfg[9] != 0 or not cfg[2])
            # Condition 6: sink is only supported for head_size == 64
            and (not cfg[2] or cfg[5] == 64)
            # Condition 7: Xe35 full-QKV FP8 supports paged attention without sinks, with head dims 64/128/256
            and (
                cfg[10] == "bf16"
                or (cfg[9] > 0 and not cfg[2] and cfg[5] in (64, 128, 256))
            )
            # Condition 8: for prefill (q_seq_length > 1), test matching q and kv seqlen and limit batch size <= 16
            and (cfg[4] == 1 or (cfg[4] == cfg[8] and cfg[3] <= 16))
            # Condition 9: head_dim=256 is only supported in paged mode (page_size > 0)
            and (cfg[5] != 256 or cfg[9] > 0)
        ),
        [
            cfg
            for page_size in page_size_range
            for cfg in product(
                causal,
                local,
                use_sinks,
                batch_size,
                q_seq_length_range,
                head_dim,
                num_heads_q,
                num_heads_kv,
                kv_seq_length_range,
                [page_size],
                precision_range,
            )
        ],
    )
)
all_results = []


@triton.testing.perf_report(
    triton.testing.Benchmark(
        x_names=[
            "causal",
            "local",
            "use_sinks",
            "batch_size",
            "q_seq_length",
            "head_dim",
            "num_heads_q",
            "num_heads_kv",
            "kv_seq_length",
            "page_size",
            "precision",
        ],
        x_vals=[list(c) for c in configs],
        line_arg="provider",
        line_vals=["flash_attn"],
        line_names=["Flash Attention"],
        styles=[("blue", "-")],
        ylabel="us",
        plot_name="flash-attention-performance",
        args={},
    )
)
def benchmark(
    causal,
    local,
    use_sinks,
    batch_size,
    head_dim,
    num_heads_q,
    num_heads_kv,
    q_seq_length,
    kv_seq_length,
    page_size,
    precision,
    provider,
):
    input_dtype = torch.bfloat16
    precision_dtypes = {
        "bf16": (input_dtype, input_dtype),
        "fp8_e4m3": (torch.float8_e4m3fn, input_dtype),
        "fp8_e5m2": (torch.float8_e5m2, input_dtype),
    }
    kernel_dtype, output_dtype = precision_dtypes[precision]
    output_element_size = torch.empty((), dtype=output_dtype).element_size()
    device = torch.device("xpu")
    # Create input tensors
    q = torch.randn(
        (batch_size * q_seq_length, num_heads_q, head_dim),
        device=device,
        dtype=input_dtype,
    )
    if page_size > 0:
        num_pages = (batch_size * kv_seq_length + page_size - 1) // page_size
        k_cache = torch.randn(
            (num_pages, page_size, num_heads_kv, head_dim),
            device=device,
            dtype=input_dtype,
        )
        v_cache = torch.randn(
            (num_pages, page_size, num_heads_kv, head_dim),
            device=device,
            dtype=input_dtype,
        )
        page_table = (
            torch.randperm(num_pages, device=device, dtype=torch.int32)
            .reshape(batch_size, -1)
            .contiguous()
        )
    else:
        k_cache = torch.randn(
            (batch_size * kv_seq_length, num_heads_kv, head_dim),
            device=device,
            dtype=input_dtype,
        )
        v_cache = torch.randn(
            (batch_size * kv_seq_length, num_heads_kv, head_dim),
            device=device,
            dtype=input_dtype,
        )
        num_pages = 0
        page_table = None

    q_descale = None
    k_descale = None
    v_descale = None
    if kernel_dtype != input_dtype:
        q, q_descale = quantize_per_tensor_fp8(q, kernel_dtype)
        k_cache, k_descale = quantize_per_tensor_fp8(k_cache, kernel_dtype)
        v_cache, v_descale = quantize_per_tensor_fp8(v_cache, kernel_dtype)

    cache_seqlens = (
        torch.ones(batch_size, device=device, dtype=torch.int32) * kv_seq_length
    )
    cu_seqlens_q = torch.arange(
        0,
        (batch_size + 1) * q_seq_length,
        step=q_seq_length,
        device=device,
        dtype=torch.int32,
    )
    cu_seqlens_k = torch.arange(
        0,
        (batch_size + 1) * kv_seq_length,
        step=kv_seq_length,
        device=device,
        dtype=torch.int32,
    )
    max_seqlen_q = q_seq_length
    max_seqlen_k = kv_seq_length
    if not local:
        window_size = (-1, -1)
    else:
        window_size = tuple(
            int(value) for value in torch.randint(0, kv_seq_length, (2,)).tolist()
        )

    sinks = (
        torch.randn(num_heads_q, device=device, dtype=input_dtype)
        if use_sinks
        else None
    )

    softmax_scale = 1.0 / (head_dim**0.5)

    quantiles = [0.5, 0.2, 0.8]

    if provider == "flash_attn":
        ms, min_ms, max_ms = do_bench_xpu(
            lambda: flash_attn_baseline(
                q,
                k_cache,
                v_cache,
                q_descale=q_descale,
                k_descale=k_descale,
                v_descale=v_descale,
                causal=causal,
                window_size=window_size,
                softmax_scale=softmax_scale,
                sinks=sinks,
                cache_seqlens=cache_seqlens,
                page_table=page_table,
                cu_seqlens_q=cu_seqlens_q,
                cu_seqlens_k=cu_seqlens_k,
                max_seqlen_q=max_seqlen_q,
                max_seqlen_k=max_seqlen_k,
            ),
            quantiles=quantiles,
        )

    total_attention_pairs = q_seq_length * kv_seq_length
    effective_attention_pairs = get_effective_attention_pairs(
        q_seq_length=q_seq_length,
        kv_seq_length=kv_seq_length,
        causal=causal,
        window_size=window_size,
    )
    effective_attention_ratio = (
        effective_attention_pairs / total_attention_pairs
        if total_attention_pairs > 0
        else 0.0
    )

    flops_qk = batch_size * num_heads_q * effective_attention_pairs * head_dim * 2
    flops_pv = batch_size * num_heads_q * effective_attention_pairs * head_dim * 2
    tflops = (flops_qk + flops_pv) * 1e-12 / (ms * 1e-3)
    memory_qk = batch_size * (
        q.element_size() * num_heads_q * q_seq_length * head_dim
        + k_cache.element_size()
        * num_heads_kv
        * kv_seq_length
        * head_dim
        * effective_attention_ratio
    )
    memory_pv = (
        v_cache.element_size()
        * batch_size
        * num_heads_kv
        * kv_seq_length
        * head_dim
        * effective_attention_ratio
        + output_element_size * batch_size * num_heads_q * q_seq_length * head_dim
    )
    bandwidth = (memory_qk + memory_pv) * 1e-9 / (ms * 1e-3)
    all_results.append(
        {
            "batch": batch_size,
            "q_seq_length": q_seq_length,
            "kv_seq_length": kv_seq_length,
            "num_heads_q": num_heads_q,
            "num_heads_kv": num_heads_kv,
            "head_dim": head_dim,
            "causal": causal,
            "local": local,
            "window_size_left": window_size[0],
            "window_size_right": window_size[1],
            "effective_attention_ratio": effective_attention_ratio,
            "use_sinks": use_sinks,
            "page_size": page_size,
            "precision": precision,
            "provider": provider,
            "tflops": tflops,
            "bandwidth": bandwidth,
            "ms": ms,
        }
    )
    return 1000 * ms, 1000 * max_ms, 1000 * min_ms


if __name__ == "__main__":
    benchmark.run(print_data=False)
    print("Benchmark finished!")

    import pandas as pd

    df = pd.DataFrame(all_results)
    print(df.to_markdown())
