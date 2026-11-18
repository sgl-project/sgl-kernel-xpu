# SPDX-License-Identifier: Apache-2.0
"""Guard that the sgl-kernel integration leaves DeepKlox's grouped GEMM as fast
as calling deepklox.moe_gemm directly.

Per case, the same quantized activations and prepacked weights go through:

  direct        deepklox.moe_gemm with A scales packed by deepklox's own host
                packer (pack_moe_scales_xe3) -- the standalone baseline
  integ_kernel  the same kernel fed the integration's device-packed A scales
  integ_gemm    the integration's whole per-call path from bf16 activations
                (quantize + pack + moe_gemm), what fused_experts pays per GEMM

plus the quantize and pack steps alone. The integration only adds the A-scale
pack: activation quantization is paid by the native path too.

Checks: direct and integ_kernel must produce bit-identical output and select
the same tile (DEEPKLOX_MOE_DEBUG_PRINT), and integ_kernel must stay within
--max-kernel-ratio of direct; any violation exits non-zero. integ_gemm must
match direct bit for bit as well, since it quantizes identically.

There is no uniform_m hint on this path (fused_experts cannot know it without
a host sync), so the baseline is DeepKlox's dynamic per-expert classification.
"""

import argparse
import itertools
import os
import statistics
import sys
import tempfile
import time
from typing import Callable, Dict, List

import torch

_HIDDEN, _INTER, _EXPERTS = 2048, 768, 8
_GEMM_SHAPES = {
    "tiny": (512, 256),
    "gemm1": (2 * _INTER, _HIDDEN),
    "gemm2": (_HIDDEN, _INTER),
}
_M_PROFILES = {
    "decode": [1] * _EXPERTS,
    "step": [32] * _EXPERTS,
    "ragged": [64] + [1] * (_EXPERTS - 1),
}
_KINDS = ("bf16", "fp8_tensor", "mxfp8", "fp8_block", "mxfp4")
_E2M1 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
_FP8_MAX = 448.0


def _quantize_weights(kind: str, w: torch.Tensor):
    """fp32 [E, N, K] on CPU -> (weights, logical scales) as the kernel reads them."""
    E, N, K = w.shape
    if kind == "bf16":
        return w.to(torch.bfloat16), None
    if kind == "fp8_tensor":
        exp = torch.ceil(
            torch.log2(w.abs().amax(dim=(1, 2)).clamp(min=1e-12) / _FP8_MAX)
        )
        q = (w / torch.pow(2.0, exp)[:, None, None]).to(torch.float8_e4m3fn)
        return q, (exp + 127).to(torch.uint8).view(torch.float8_e8m0fnu)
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
        return q.to(torch.float8_e4m3fn), (exp + 127).to(torch.uint8).view(
            torch.float8_e8m0fnu
        )
    exp = torch.ceil(torch.log2(amax / 6.0))
    scaled = (blocks / torch.pow(2.0, exp)[..., None]).reshape(E, N, K)
    table = torch.tensor(_E2M1)
    idx = (scaled.abs().clamp(max=6.0).unsqueeze(-1) - table).abs().argmin(dim=-1)
    nib = ((scaled < 0).to(torch.uint8) << 3) | idx.to(torch.uint8)
    pairs = nib.reshape(E, N, K // 2, 2)
    packed = (pairs[..., 0] | (pairs[..., 1] << 4)).to(torch.uint8)
    return packed, (exp + 127).to(torch.uint8).view(torch.float8_e8m0fnu)


# (is_tensor, group_k, group_n) of deepklox.moe_scales.pack_moe_scales_xe3.
_HOST_PACK = {
    "fp8_tensor": (True, 32, 1),
    "mxfp8": (False, 32, 1),
    "mxfp4": (False, 32, 1),
    "fp8_block": (False, 128, 128),
}


def _time(call: Callable[[], None], warmup: int, runs: int) -> float:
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


def _tile_lines(call: Callable[[], None]) -> List[str]:
    """The [MoE tile-select] lines one call writes to stderr."""
    sys.stderr.flush()
    with tempfile.TemporaryFile(mode="w+") as tmp:
        saved = os.dup(2)
        os.dup2(tmp.fileno(), 2)
        try:
            call()
            torch.xpu.synchronize()
        finally:
            os.dup2(saved, 2)
            os.close(saved)
        tmp.seek(0)
        return [l.strip() for l in tmp if "[MoE tile-select]" in l]


def run_case(moe, deepklox, kind, gemm, profile, args) -> Dict:
    n, k = _GEMM_SHAPES[gemm]
    counts_list = list(_M_PROFILES[profile])
    E, total_m = len(counts_list), sum(counts_list)
    device = "xpu"
    torch.manual_seed(0)
    a = (torch.randn(total_m, k) * 2.0).to(torch.bfloat16).to(device)
    w_q, w_s = _quantize_weights(kind, torch.randn(E, n, k) * 0.05)
    counts_cpu = torch.tensor(counts_list, dtype=torch.int32)
    counts = counts_cpu.to(device)

    # Weight-side packing happens once, on the host (pure gather/scatter, and
    # far cheaper than on the simulator). sgl-kernel's B-scale packer must
    # agree with deepklox's byte for byte.
    b_packed = deepklox.prepack_moe_weights_xe3(w_q).to(device)
    b_scale = None
    if kind != "bf16":
        is_tensor, group_k, group_n = _HOST_PACK[kind]
        b_scale_cpu = moe.prepack_moe_weight_scales_xe3(w_s)
        a_cols = 1 if is_tensor else -(-k // group_k)
        a_dummy = torch.empty((0, a_cols), dtype=w_s.dtype)
        _, ref_b = deepklox.moe_scales.pack_moe_scales_xe3(
            a_dummy,
            w_s,
            torch.zeros(E, dtype=torch.int32),
            n,
            k,
            E,
            is_tensor=is_tensor,
            group_k=group_k,
            group_n=group_n,
        )
        as_bytes = lambda t: (
            t if t.dtype == torch.float32 else t.view(torch.uint8)
        )  # noqa: E731
        assert torch.equal(
            as_bytes(b_scale_cpu), as_bytes(ref_b).reshape(-1)
        ), "sgl-kernel B-scale surface differs from deepklox's"
        b_scale = b_scale_cpu.to(device)

    outs = {
        p: torch.empty((total_m, n), dtype=torch.bfloat16, device=device)
        for p in ("direct", "integ_kernel", "integ_gemm")
    }
    row = {
        "kind": kind,
        "case": f"{gemm}:{profile}",
        "E": E,
        "total_m": total_m,
        "n": n,
        "k": k,
    }

    if kind == "bf16":

        def direct():
            deepklox.moe_gemm(a, b_packed, m_counts=counts, out=outs["direct"])

        integ_kernel = None
    else:
        a_q, a_s = moe._deepklox_quantize_a(a, kind)
        is_tensor, group_k, group_n = _HOST_PACK[kind]
        a_s_direct, _ = deepklox.moe_scales.pack_moe_scales_xe3(
            a_s.cpu(),
            w_s,
            counts_cpu,
            n,
            k,
            E,
            is_tensor=is_tensor,
            group_k=group_k,
            group_n=group_n,
        )
        a_s_direct = a_s_direct.to(device)
        a_s_integ = moe._deepklox_pack_a_scales(a_s, counts)
        b_kernel = (
            b_scale if kind == "fp8_block" else b_scale.view(torch.float8_e8m0fnu)
        )
        w_kernel = b_packed.view(torch.uint8) if kind == "mxfp4" else b_packed

        def direct():
            deepklox.moe_gemm(
                a_q,
                w_kernel,
                a_scale=a_s_direct,
                b_scale=b_kernel,
                m_counts=counts,
                out=outs["direct"],
            )

        def integ_kernel():
            deepklox.moe_gemm(
                a_q,
                w_kernel,
                a_scale=a_s_integ,
                b_scale=b_kernel,
                m_counts=counts,
                out=outs["integ_kernel"],
            )

        row["quant_us"] = round(
            _time(lambda: moe._deepklox_quantize_a(a, kind), args.warmup, args.runs), 2
        )
        row["pack_us"] = round(
            _time(
                lambda: moe._deepklox_pack_a_scales(a_s, counts), args.warmup, args.runs
            ),
            2,
        )

    row["direct_us"] = round(_time(direct, args.warmup, args.runs), 2)
    if integ_kernel is not None:
        row["integ_kernel_us"] = round(_time(integ_kernel, args.warmup, args.runs), 2)
        row["kernel_ratio"] = round(row["integ_kernel_us"] / row["direct_us"], 4)
    row["integ_gemm_us"] = round(
        _time(
            lambda: moe._deepklox_grouped_gemm(
                outs["integ_gemm"], a, b_packed, b_scale, counts, kind
            ),
            args.warmup,
            args.runs,
        ),
        2,
    )
    row["added_us"] = round(
        row["integ_gemm_us"] - row["direct_us"] - row.get("quant_us", 0.0), 2
    )

    torch.xpu.synchronize()
    failures = []
    for p in ("integ_kernel", "integ_gemm"):
        if (p != "integ_kernel" or integ_kernel is not None) and not torch.equal(
            outs[p], outs["direct"]
        ):
            failures.append(f"{p} output differs from direct")
    if args.tile_check and integ_kernel is not None:
        if _tile_lines(direct) != _tile_lines(integ_kernel):
            failures.append("tile selection differs from direct")
    if row.get("kernel_ratio", 1.0) > args.max_kernel_ratio:
        failures.append(f"kernel_ratio {row['kernel_ratio']} > {args.max_kernel_ratio}")
    row["status"] = "; ".join(failures) or "ok"
    return row


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--kinds", default=",".join(_KINDS))
    ap.add_argument("--gemms", default="gemm1,gemm2")
    ap.add_argument("--profiles", default="decode,step,ragged")
    ap.add_argument("--warmup", type=int, default=1)
    # The simulator is deterministic, so one timed call is enough there.
    ap.add_argument("--runs", type=int, default=1)
    ap.add_argument("--max-kernel-ratio", type=float, default=1.02)
    ap.add_argument("--no-tile-check", dest="tile_check", action="store_false")
    args = ap.parse_args()
    if args.tile_check:
        # Read once by deepklox at its first moe_gemm call.
        os.environ["DEEPKLOX_MOE_DEBUG_PRINT"] = "1"

    if not (hasattr(torch, "xpu") and torch.xpu.is_available()):
        raise SystemExit("no XPU device")
    import deepklox
    import deepklox.moe_scales  # noqa: F401
    from sgl_kernel import moe

    def log(msg):
        print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)

    rows = []
    for kind, gemm, profile in itertools.product(
        [s.strip() for s in args.kinds.split(",") if s.strip()],
        [s.strip() for s in args.gemms.split(",") if s.strip()],
        [s.strip() for s in args.profiles.split(",") if s.strip()],
    ):
        log(f"{kind} {gemm}:{profile}")
        try:
            row = run_case(moe, deepklox, kind, gemm, profile, args)
        except Exception as exc:  # one case failing must not sink the sweep
            row = {
                "kind": kind,
                "case": f"{gemm}:{profile}",
                "status": f"error: {type(exc).__name__}: {exc}",
            }
        rows.append(row)
        print(row, flush=True)

    print("\n=== DeepKlox integration guard ===")
    try:
        import pandas as pd

        print(pd.DataFrame(rows).to_markdown(index=False))
    except ImportError:
        for row in rows:
            print(row)
    bad = [r for r in rows if r["status"] != "ok"]
    if bad:
        raise SystemExit(f"{len(bad)} case(s) failed the guard")


if __name__ == "__main__":
    main()
