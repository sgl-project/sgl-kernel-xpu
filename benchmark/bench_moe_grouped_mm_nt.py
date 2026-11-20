"""A/B of the Muse-Spark TP4 BF16 MoE GEMMs through moe_grouped_mm_nt_xe35.

GEMM1 (N=2048, K=4096) fuses silu(gate) * up on 32-row-interleaved gate/up
weights; GEMM2 (N=4096, K=1024) fuses restore_moe_rows on column-permuted
weights. Rows are 8 tokens x top-8 (decode) or 8 x 4096 tokens x top-8 (prefill)
over 256 experts with random top-8 routing.

Implementations (one per process, pick the wheel with PYTHONPATH):
  xe35      moe_grouped_mm_nt_xe35 with gate_up_interleaved / row_dest
  xe35-old  plain moe_grouped_mm_nt_xe35 on K-major weights, plus torch
            silu*mul / row scatter (what the op could do before the extension)

Example:
    python benchmark/bench_moe_grouped_mm_nt.py --impl xe35 \
        --phase decode --digest
"""

from __future__ import annotations

import argparse
import hashlib
import statistics
import time

import torch
import torch.nn.functional as F

DEVICE = "xpu"
EXPERTS = 256
TOP_K = 8
GEMM1 = (2048, 4096)  # N, K
GEMM2 = (4096, 1024)
PHASES = {"decode": 8, "prefill": 8 * 4096}  # tokens (B=8 only)


def routing(tokens: int, seed: int = 42):
    generator = torch.Generator().manual_seed(seed)
    ids = torch.randn(tokens, EXPERTS, generator=generator).topk(TOP_K, dim=-1).indices
    flat = ids.flatten()
    order = torch.argsort(flat, stable=True)
    counts = torch.bincount(flat, minlength=EXPERTS).to(torch.int32)
    return counts.to(DEVICE), order.to(torch.int32).to(DEVICE)


def interleave_gate_up(w):
    e, n2, k = w.shape
    gate, up = w.chunk(2, dim=1)
    return torch.stack(
        (gate.reshape(e, -1, 32, k), up.reshape(e, -1, 32, k)), dim=2
    ).reshape(e, n2, k)


def n_major(w):
    return w.transpose(1, 2).contiguous().transpose(1, 2)


def timed(run, iters, warmup, repeats=5):
    for _ in range(warmup):
        run()
    torch.xpu.synchronize()
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        for _ in range(iters):
            run()
        torch.xpu.synchronize()
        samples.append((time.perf_counter() - start) / iters * 1e3)
    return statistics.median(samples), min(samples)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--impl", choices=("xe35", "xe35-old"), required=True)
    parser.add_argument("--phase", choices=tuple(PHASES), required=True)
    parser.add_argument("--layout", choices=("n_major", "k_major"), default="n_major")
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument(
        "--check", action="store_true", help="max error vs fp32 per-expert reference"
    )
    parser.add_argument(
        "--digest",
        action="store_true",
        help="print a hash of each output (bit-exact check across wheels)",
    )
    args = parser.parse_args()

    import sgl_kernel  # noqa: F401
    from sgl_kernel.moe import restore_gemm_column_permutation

    tokens = PHASES[args.phase]
    rows = tokens * TOP_K
    counts, route_of_row = routing(tokens)
    gen = torch.Generator(device=DEVICE).manual_seed(1)
    dtype = torch.bfloat16
    ops = torch.ops.sgl_kernel
    print(
        f"impl={args.impl} phase={args.phase} rows={rows} sgl_kernel={sgl_kernel.__file__}"
    )

    results = {}
    # ---- GEMM1: fused silu * up ------------------------------------------------
    n, k = GEMM1
    x = torch.randn(rows, k, device=DEVICE, dtype=dtype, generator=gen)
    w = torch.randn(EXPERTS, n, k, device=DEVICE, dtype=dtype, generator=gen) * 0.02
    out = torch.full((rows, n // 2), float("nan"), device=DEVICE, dtype=dtype)
    if args.impl == "xe35-old":
        wk = w
        tmp = torch.empty(rows, n, device=DEVICE, dtype=dtype)

        def run1():
            ops.moe_grouped_mm_nt_xe35.default(
                tmp, x, wk, None, counts, EXPERTS, 0, False, 1.702, 7.0
            )
            g, u = tmp.chunk(2, dim=-1)
            return F.silu(g) * u

        def run1_into():
            out.copy_(run1())

    else:
        wi = interleave_gate_up(w)
        wi = n_major(wi) if args.layout == "n_major" else wi

        def run1_into():
            ops.moe_grouped_mm_nt_xe35.default(
                out, x, wi, None, counts, EXPERTS, 0, True, 1.702, 7.0, True
            )

    run1_into()
    torch.xpu.synchronize()
    results["gemm1"] = out.cpu()
    if args.impl == "xe35-old":
        gemm_only = lambda: ops.moe_grouped_mm_nt_xe35.default(  # noqa: E731
            tmp, x, wk, None, counts, EXPERTS, 0, False, 1.702, 7.0
        )
        med, _ = timed(gemm_only, args.iters, args.warmup)
        print(f"GEMM1 plain GEMM only: median {med:.3f} ms")
    med, best = timed(run1_into, args.iters, args.warmup)
    print(
        f"GEMM1 fused-silu N={n} K={k}: median {med:.3f} ms  min {best:.3f} ms  {2*rows*n*k/(med*1e9):.1f} TFLOPS"
    )
    if args.check:
        starts = counts.cumsum(0).tolist()
        err = 0.0
        for e in (3, 100, 200):
            lo, hi = starts[e] - int(counts[e]), starts[e]
            if hi > lo:
                gu = (x[lo:hi].float() @ w[e].float().T).to(dtype)
                gate, up = gu.chunk(2, dim=-1)
                ref = (F.silu(gate.float()).to(dtype).float() * up.float()).to(dtype)
                err = max(err, (out[lo:hi].float() - ref.float()).abs().max().item())
        print(f"check gemm1 max_abs_err {err:.3e}")
    del w, x, out
    if args.impl != "xe35-old":
        del wi
    torch.xpu.empty_cache()

    # ---- GEMM2: fused restore ---------------------------------------------------
    n, k = GEMM2
    x = torch.randn(rows, k, device=DEVICE, dtype=dtype, generator=gen)
    w = torch.randn(EXPERTS, n, k, device=DEVICE, dtype=dtype, generator=gen) * 0.02
    out = torch.zeros(rows, n, device=DEVICE, dtype=dtype)
    dest = route_of_row
    if args.impl == "xe35-old":
        tmp2 = torch.empty(rows, n, device=DEVICE, dtype=dtype)

        def run2_into():
            ops.moe_grouped_mm_nt_xe35.default(
                tmp2, x, w, None, counts, EXPERTS, 0, False, 1.702, 7.0
            )
            out[dest.long()] = tmp2

    else:
        wp = w[:, restore_gemm_column_permutation(n, DEVICE), :]
        wp = n_major(wp) if args.layout == "n_major" else wp.contiguous()

        def run2_into():
            ops.moe_grouped_mm_nt_xe35.default(
                out, x, wp, None, counts, EXPERTS, 0, False, 1.702, 7.0, False, dest
            )

    run2_into()
    torch.xpu.synchronize()
    if args.check:
        starts = counts.cumsum(0).tolist()
        err = 0.0
        for e in (3, 100, 200):
            lo, hi = starts[e] - int(counts[e]), starts[e]
            if hi > lo:
                ref = (x[lo:hi].float() @ w[e].float().T).to(dtype).float()
                err = max(
                    err, (out[dest[lo:hi].long()].float() - ref).abs().max().item()
                )
        print(f"check gemm2 max_abs_err {err:.3e}")
    results["gemm2"] = out.cpu()
    if args.impl == "xe35-old":
        gemm_only = lambda: ops.moe_grouped_mm_nt_xe35.default(  # noqa: E731
            tmp2, x, w, None, counts, EXPERTS, 0, False, 1.702, 7.0
        )
        med, _ = timed(gemm_only, args.iters, args.warmup)
        print(f"GEMM2 plain GEMM only: median {med:.3f} ms")
    med, best = timed(run2_into, args.iters, args.warmup)
    print(
        f"GEMM2 restore    N={n} K={k}: median {med:.3f} ms  min {best:.3f} ms  {2*rows*n*k/(med*1e9):.1f} TFLOPS"
    )

    if args.digest:
        for key, value in results.items():
            print(
                f"digest {key}: {hashlib.sha256(value.view(torch.int16).numpy().tobytes()).hexdigest()[:16]}"
            )


if __name__ == "__main__":
    main()
