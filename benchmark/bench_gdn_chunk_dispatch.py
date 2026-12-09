"""Benchmark standalone ``sgl_kernel.gated_delta_rule`` chunk vs. sequential
dispatch across single- and multi-sequence prefill shapes.

Compares ``natural`` dispatch (chunk when total tokens >= ``gdn::kChunkMinTokens``)
against ``seq_forced`` (passing an identity ``token_indx`` remap to force the
sequential kernel) to validate the dispatch threshold on the target device.

Usage::

    ZE_AFFINITY_MASK=0 python benchmark/bench_gdn_chunk_dispatch.py
    ZE_AFFINITY_MASK=0 python benchmark/bench_gdn_chunk_dispatch.py --iters 100
    ZE_AFFINITY_MASK=0 python benchmark/bench_gdn_chunk_dispatch.py --dtype fp16
    ZE_AFFINITY_MASK=0 python benchmark/bench_gdn_chunk_dispatch.py \\
        --multi-shapes "4096+4096" "2048+2048+2048" "1025+1023"
"""

import argparse
import gc

import sgl_kernel  # noqa: F401  registers torch.ops.sgl_kernel.gated_delta_rule
import torch

DEVICE = "xpu"

# Keep in sync with gdn::kChunkMinTokens in src/sycl/gdn_attn/gdn_attn_utils.h.
# Used for display labels only; the C++ op owns the actual threshold.
K_CHUNK_MIN_TOKENS = 512

HEAD_K_DIM = 128
HEAD_V_DIM = 128

# Head-count geometries. (nk, nv) = (key heads, value heads) after TP split.
#   16/32 -> TP=1 (e.g. Qwen3.5-9B single GPU)
#   4/12  -> TP=4 (e.g. Qwen3.8-27B 4-way tensor parallel)
GEOMETRIES = [
    ("nk16/nv32", 16, 32),
    ("nk4/nv12", 4, 12),
]


def _make_inputs(seq_lens, nk: int, nv: int, dtype: torch.dtype):
    """Build a prefill batch and return ``(call, token_indx_identity)``."""
    if isinstance(seq_lens, int):
        seq_lens = [seq_lens]
    assert len(seq_lens) >= 1 and all(l > 0 for l in seq_lens)
    total = sum(seq_lens)
    num_seqs = len(seq_lens)

    g = torch.Generator(device=DEVICE).manual_seed(0)
    rnd = lambda *s: torch.randn(*s, dtype=dtype, device=DEVICE, generator=g)
    rndf = lambda *s: torch.randn(*s, dtype=torch.float32, device=DEVICE, generator=g)

    q = rnd(total, nk, HEAD_K_DIM)
    k = rnd(total, nk, HEAD_K_DIM)
    v = rnd(total, nv, HEAD_V_DIM)
    b = rnd(total, nv)
    a = rnd(total, nv)
    A_log = rndf(nv)
    dt_bias = rnd(nv)
    # Distinct fp32 state row per sequence (chunk path requires fp32 state).
    cache_bs = max(64, num_seqs)
    ssm_state = rndf(cache_bs, nv, HEAD_V_DIM, HEAD_K_DIM)
    ssm_state_indices = torch.arange(num_seqs, dtype=torch.int32, device=DEVICE)

    query_start_loc = torch.tensor(
        [0] + list(torch.tensor(seq_lens).cumsum(0).tolist()),
        dtype=torch.int32,
        device=DEVICE,
    )
    core_attn_out = torch.zeros(total, nv, HEAD_V_DIM, dtype=dtype, device=DEVICE)

    def call(token_indx=None):
        sgl_kernel.gated_delta_rule(
            core_attn_out,
            q,
            k,
            v,
            b,
            a,
            A_log,
            dt_bias,
            ssm_state,
            query_start_loc,
            ssm_state_indices,
            num_prefills=num_seqs,
            num_decodes=0,
            token_indx=token_indx,
            has_initial_state=None,
        )

    return call, torch.arange(total, dtype=torch.int32, device=DEVICE)


def time_ms(fn, warmup: int, iters: int) -> float:
    """Median wall time in ms using XPU events (mirrors bench_gdn_attention)."""
    for _ in range(warmup):
        fn()
    torch.xpu.synchronize()

    times = []
    for _ in range(iters):
        s = torch.xpu.Event(enable_timing=True)
        e = torch.xpu.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        torch.xpu.synchronize()
        times.append(s.elapsed_time(e))
    times.sort()
    return times[len(times) // 2]


DEFAULT_MULTI_SHAPES = [
    [4096, 4096],  # "two 4096 prefill" -- the shape from the review survey
    [2048, 2048],
    [2048, 2048, 2048],
    [1024, 1024, 1024, 1024],
    [2048, 512, 512],  # ragged, total 3072
    [1025, 1023],  # ragged, straddles the total-token gate direction only
    [8192, 3],  # one long + one very short, total 8195
]


def run_geometry(
    label: str,
    nk: int,
    nv: int,
    shapes,
    dtype: torch.dtype,
    warmup: int,
    iters: int,
) -> None:
    print(
        f"\n=== {label}  ({nk} key / {nv} value heads, "
        f"head_dim {HEAD_K_DIM}/{HEAD_V_DIM}, dtype={dtype}) ==="
    )
    print(
        f"  {'shape':>24} {'expected':>10} {'natural(ms)':>12} "
        f"{'forced-seq(ms)':>15} {'natural/seq':>13}"
    )
    print("  " + "-" * 80)
    for shape in shapes:
        seq_lens = [int(x) for x in (shape if isinstance(shape, list) else [shape])]
        total_tokens = sum(seq_lens)
        call, identity = _make_inputs(seq_lens, nk, nv, dtype)

        t_natural = time_ms(lambda: call(None), warmup=warmup, iters=iters)
        # Force the sequential kernel via an identity token_indx remap.
        t_seq = time_ms(lambda: call(identity), warmup=warmup, iters=iters)

        # Natural dispatch selects chunk iff total_tokens >= kChunkMinTokens (bf16 only).
        expected = (
            "chunk"
            if total_tokens >= K_CHUNK_MIN_TOKENS and dtype == torch.bfloat16
            else "sequential"
        )
        ratio = t_natural / t_seq if t_seq > 0 else float("nan")
        # ratio < 1 means natural (chunk) beats the sequential kernel.
        print(
            f"  {'+'.join(map(str, seq_lens)):>24} {expected:>10} "
            f"{t_natural:>12.4f} {t_seq:>15.4f} {ratio:>13.3f}"
        )

        del call, identity
        torch.xpu.empty_cache()
        gc.collect()


def main():
    ap = argparse.ArgumentParser(
        description="Benchmark standalone gated_delta_rule chunk/sequential dispatch sweep"
    )
    ap.add_argument(
        "--iters", type=int, default=200, help="Timing iterations (default: 200)"
    )
    ap.add_argument(
        "--warmup", type=int, default=20, help="Warmup iterations (default: 20)"
    )
    ap.add_argument(
        "--dtype",
        default="bf16",
        choices=["bf16", "fp16"],
        help="Activation dtype (default: bf16)",
    )
    ap.add_argument(
        "--lengths",
        type=int,
        nargs="*",
        default=[128, 256, 384, 512, 640, 1024, 2048, 4096, 8192],
        help="Single-sequence token lengths to sweep",
    )
    ap.add_argument(
        "--multi-shapes",
        type=str,
        nargs="+",
        default=None,
        help=(
            "Multi-sequence batch shapes as '+'-separated lists, e.g. "
            "'4096+4096' '2048+512+512'. Default: a fixed set covering the "
            "two-4096, balanced, and ragged cases."
        ),
    )
    args = ap.parse_args()

    if args.multi_shapes is None:
        multi_shapes = DEFAULT_MULTI_SHAPES
    else:
        multi_shapes = [
            [int(part) for part in shape.split("+")] for shape in args.multi_shapes
        ]
    shapes = list(args.lengths) + multi_shapes

    if not torch.xpu.is_available():
        raise SystemExit("Intel XPU is not available in this environment.")
    if not hasattr(torch.ops.sgl_kernel, "gated_delta_rule"):
        raise SystemExit("gated_delta_rule op is not registered in this build.")

    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float16

    print("=" * 72)
    print("  sgl_kernel GDN standalone dispatch sweep (chunk vs sequential)")
    print("=" * 72)
    print(f"  kChunkMinTokens (C++ gdn::kChunkMinTokens) = {K_CHUNK_MIN_TOKENS}")
    print(f"  dtype={args.dtype}  warmup={args.warmup}  iters={args.iters}")
    print(
        f"  single-seq lengths={args.lengths}; "
        f"multi-seq shapes={['+'.join(map(str, s)) for s in multi_shapes]}"
    )
    print("  natural/seq < 1.0 => natural (chunk) is faster than sequential.")
    print("  The switch of natural to chunk at kChunkMinTokens reflects the")
    print("  configured dispatch threshold, not necessarily the performance")
    print("  crossover: below it both measurements run the sequential kernel.")
    print("  Use this sweep to validate the current threshold; locating a")
    print("  lower crossover requires forcing chunk execution below it.")

    for label, nk, nv in GEOMETRIES:
        run_geometry(label, nk, nv, shapes, dtype, args.warmup, args.iters)

    print("\nDone.")


if __name__ == "__main__":
    main()
