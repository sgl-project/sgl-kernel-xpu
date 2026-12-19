"""Benchmark the kv-canary plan-entries, verify, write and info kernels on XPU.

Each case builds real canary state the way SGLang does in one forward: write
seeds every request's chain, plan entries turns the prefix into a verify plan,
and verify checks it. Any violation fails the run, so the numbers are for the
no-violation path SGLang runs in production. Info runs once per sampled token,
on a canary buffer larger than the LLC.

Usage:
  python benchmark/bench_kv_canary.py
  python benchmark/bench_kv_canary.py --bs 1 64 --ctx 512 --real-kv none
"""

import argparse
import itertools
import os

import pandas as pd
import torch
import triton
from sgl_kernel import (
    kv_canary_info,
    kv_canary_plan_entries,
    kv_canary_verify,
    kv_canary_write,
)

DEVICE = "xpu"
SEED = 42

SLOT_BYTES = 32
VIOLATION_FIELDS = 8
RING = 1024
KERNEL_KIND = 0
REAL_KV_MODES = {"none": 0, "partial": 1, "all": 2}
REAL_KV_LABELS = {
    "none": "real-kv off",
    "partial": "real-kv partial",
    "all": "real-kv on",
}

BATCH_SIZES = [1, 16, 64]
CTX_LENS = [512, 4096]
KV_ROW_BYTES = 2048
INFO_NUM_SLOTS = 1 << 20
INFO_DRAFT_TOKENS = [1, 4]

# These kernels hash and compare; there is no multiply-accumulate work to count,
# so achieved bandwidth against the device spec sheet is the useful figure. The
# driver reports per-controller bus width and base clock, so peak cannot be
# derived from it.
PEAK_BW_GB_S = {
    "Intel(R) Arc(TM) Pro B60 Graphics": 456.0,
}

all_results = []


def _peak_bw_gb_s():
    """Device peak memory bandwidth in GB/s, or None if unknown."""
    override = os.environ.get("SGL_PEAK_BW_GB_S")
    if override:
        return float(override)
    return PEAK_BW_GB_S.get(torch.xpu.get_device_properties(0).name)


class Case:
    def __init__(self, bs, ctx, real_kv, kv_row_bytes):
        self.bs, self.ctx = bs, ctx
        self.mode = REAL_KV_MODES[real_kv]
        self.label = REAL_KV_LABELS[real_kv]
        # Partial mode hashes only the first 16 bytes of each token's row.
        self.kv_row_bytes = {0: 0, 1: 16, 2: kv_row_bytes}[self.mode]
        # Slot 0 is SGLang's padding slot, which verify skips.
        num_slots = bs * (ctx + 1) + 1
        self.canary_buf = torch.zeros(
            num_slots, SLOT_BYTES, dtype=torch.uint8, device=DEVICE
        )
        slots = torch.randperm(num_slots - 1, device=DEVICE) + 1
        self.req_to_token = slots.view(bs, ctx + 1).to(torch.int32)
        self.tokens = torch.randint(
            0, 150000, (bs, ctx + 1), dtype=torch.int32, device=DEVICE
        )

        self.ring = torch.zeros(
            RING, VIOLATION_FIELDS, dtype=torch.int64, device=DEVICE
        )
        self.ring_index = torch.zeros(1, dtype=torch.int32, device=DEVICE)
        self.slot_runs = torch.zeros(1, dtype=torch.int64, device=DEVICE)
        self.kernel_runs = torch.zeros(1, dtype=torch.int64, device=DEVICE)
        self.chain_assert = torch.ones(1, dtype=torch.int32, device=DEVICE)
        self.enable = torch.ones(1, dtype=torch.int32, device=DEVICE)

        dummy = torch.empty((1, 1), dtype=torch.uint8, device=DEVICE)
        self.kv_params = torch.zeros(4, 3, dtype=torch.int32)
        self.kv_bufs = [dummy] * 4
        self.num_sources = 0
        if self.mode:
            self.kv = torch.randint(
                0, 256, (num_slots, kv_row_bytes), dtype=torch.uint8, device=DEVICE
            )
            self.kv_bufs[0] = self.kv
            self.kv_params[0] = torch.tensor([1, kv_row_bytes, kv_row_bytes])
            self.num_sources = 1

        self.prefill = self._write_inputs(
            torch.full((bs,), -1, dtype=torch.int64, device=DEVICE), 0, ctx
        )
        self.decode = self._write_inputs(
            self.req_to_token[:, ctx - 1].to(torch.int64), ctx, 1
        )
        self.plan = [
            torch.empty(bs * ctx, dtype=torch.int64, device=DEVICE) for _ in range(4)
        ]
        self.req_pool_indices = torch.arange(bs, dtype=torch.int64, device=DEVICE)
        self.prefix_lens = torch.full((bs,), ctx, dtype=torch.int64, device=DEVICE)
        self.verify_offsets = (
            torch.arange(bs + 1, dtype=torch.int64, device=DEVICE) * ctx
        )
        self.valid_lens = torch.full((bs,), ctx + 1, dtype=torch.int64, device=DEVICE)
        self.verify_num_valid = torch.tensor(
            [bs * ctx], dtype=torch.int32, device=DEVICE
        )

    def _write_inputs(self, seeds, first_pos, n):
        cols = slice(first_pos, first_pos + n)
        offsets = torch.arange(self.bs + 1, dtype=torch.int64, device=DEVICE) * n
        return dict(
            new_tokens=n,
            write_offsets=offsets,
            write_seed_slot_indices=seeds.contiguous(),
            write_num_valid_reqs=torch.tensor(
                [self.bs], dtype=torch.int32, device=DEVICE
            ),
            input_ids=self.tokens[:, cols].reshape(-1).to(torch.int64),
            positions=torch.arange(first_pos, first_pos + n, device=DEVICE).repeat(
                self.bs
            ),
            out_cache_loc=self.req_to_token[:, cols].reshape(-1).to(torch.int64),
        )

    def write(self, inputs):
        kv_canary_write(
            self.canary_buf,
            inputs["write_offsets"],
            inputs["write_seed_slot_indices"],
            inputs["write_num_valid_reqs"],
            inputs["input_ids"],
            inputs["positions"],
            inputs["out_cache_loc"],
            KERNEL_KIND,
            False,
            None,
            None,
            self.ring,
            self.ring_index,
            self.slot_runs,
            self.kernel_runs,
            self.chain_assert,
            *self.kv_bufs,
            self.kv_params,
            self.num_sources,
            self.mode,
        )

    def plan_entries(self):
        kv_canary_plan_entries(
            self.req_pool_indices,
            self.prefix_lens,
            self.req_to_token,
            None,
            self.verify_offsets,
            self.enable,
            self.tokens,
            self.valid_lens,
            *self.plan,
            0,
            0,
        )

    def verify(self):
        kv_canary_verify(
            self.canary_buf,
            *self.plan,
            self.verify_num_valid,
            self.enable,
            KERNEL_KIND,
            self.ring,
            self.ring_index,
            self.slot_runs,
            self.kernel_runs,
            *self.kv_bufs,
            self.kv_params,
            self.num_sources,
            self.mode,
            True,
        )

    def assert_clean(self, what):
        torch.xpu.synchronize()
        got = int(self.ring_index.item())
        if got:
            raise RuntimeError(f"{what} reported {got} violations; inputs are wrong")


def _record(kernel, case, bs, tokens, kv_row_bytes, ms, moved):
    gb_s = moved / (ms * 1e-3) / 1e9 if ms > 0 else float("nan")
    peak = _peak_bw_gb_s()
    all_results.append(
        {
            "kernel": kernel,
            "case": case,
            "bs": bs,
            "tokens_per_req": tokens,
            "kv_row_bytes": kv_row_bytes,
            "time_us": 1000 * ms,
            "GB_s": gb_s,
            "pct_peak": 100 * gb_s / peak if peak else float("nan"),
        }
    )


def _bench_ms(fn):
    ms, _, _ = triton.testing.do_bench(fn, quantiles=[0.5, 0.2, 0.8])
    return ms


def run_case(bs, ctx, real_kv, kv_row_bytes, with_decode):
    torch.manual_seed(SEED)
    case = Case(bs, ctx, real_kv, kv_row_bytes)
    kv = case.kv_row_bytes
    real_kv_case = case.label
    case.write(case.prefill)
    case.write(case.decode)
    case.plan_entries()
    case.verify()
    case.assert_clean("setup")
    n = bs * ctx

    if not kv:
        # req_to_token (slot, prev slot) and token pool reads, four int64 plan rows out.
        ms = _bench_ms(case.plan_entries)
        _record("kv_canary_plan_entries", "plan", bs, ctx, 0, ms, n * (4 + 4 + 4 + 32))

    # Four plan rows, the slot and its predecessor, and the hashed KV row.
    ms = _bench_ms(case.verify)
    case.assert_clean("verify")
    _record(
        "kv_canary_verify",
        real_kv_case,
        bs,
        ctx,
        kv,
        ms,
        n * (32 + 2 * SLOT_BYTES + kv),
    )

    writes = [("prefill", case.prefill)]
    if with_decode:
        writes.append(("decode", case.decode))
    for label, inputs in writes:
        new_tokens = inputs["new_tokens"]
        ms = _bench_ms(lambda inputs=inputs: case.write(inputs))
        case.assert_clean("write")
        # Three int64 inputs per token, the stored slot, the seed slot, the KV row.
        moved = bs * new_tokens * (24 + SLOT_BYTES + kv) + bs * SLOT_BYTES
        _record(
            "kv_canary_write",
            f"{label}, {real_kv_case}",
            bs,
            new_tokens,
            kv,
            ms,
            moved,
        )
    del case
    torch.xpu.synchronize()
    torch.xpu.empty_cache()


def run_info(bs, draft_tokens):
    torch.manual_seed(SEED)
    buf = torch.randint(
        0, 256, (INFO_NUM_SLOTS, SLOT_BYTES), dtype=torch.uint8, device=DEVICE
    )
    shape = (bs, draft_tokens)
    loc = torch.randint(1, INFO_NUM_SLOTS, shape, dtype=torch.int64, device=DEVICE)
    tok = torch.randint(0, 150000, shape, dtype=torch.int32, device=DEVICE)
    accept_lens = torch.full((bs,), draft_tokens, dtype=torch.int32, device=DEVICE)
    temps, top_ps, min_ps = (torch.rand(bs, device=DEVICE) for _ in range(3))
    top_ks = torch.randint(1, 50, (bs,), dtype=torch.int32, device=DEVICE)
    out = torch.empty(shape, dtype=torch.int64, device=DEVICE)
    has_accept = int(draft_tokens > 1)
    ms = _bench_ms(
        lambda: kv_canary_info(
            buf, loc, tok, accept_lens, has_accept, temps, top_ps, top_ks, min_ps, out
        )
    )
    # Slot, token and output per sampled token, three canary fields, sampling params per row.
    moved = bs * draft_tokens * (8 + 4 + 8 + 24) + bs * (16 + 4 * has_accept)
    case = "decode" if draft_tokens == 1 else f"spec, {draft_tokens} draft"
    _record("kv_canary_info", case, bs, draft_tokens, 0, ms, moved)
    del buf
    torch.xpu.empty_cache()


def _report_bandwidth(df, title):
    """Print achieved bandwidth against device peak for one kernel."""
    if df.empty:
        return
    peak = _peak_bw_gb_s()
    print("\n" + "=" * 80)
    print(f"Achieved Bandwidth — {title}")
    print("=" * 80)
    if peak:
        # LLC-resident shapes (B60 has 18 MiB) can read above the DRAM peak.
        print(f"\nDevice DRAM peak: {peak:.0f} GB/s")
        print(
            f"Best:    {df['GB_s'].max():.2f} GB/s ({df['pct_peak'].max():.1f}% peak)"
        )
        print(
            f"Median:  {df['GB_s'].median():.2f} GB/s "
            f"({df['pct_peak'].median():.1f}% peak)"
        )
    else:
        print("\nDevice peak unknown; set SGL_PEAK_BW_GB_S to report % of peak.")
        print(f"Best:    {df['GB_s'].max():.2f} GB/s")
        print(f"Median:  {df['GB_s'].median():.2f} GB/s")

    print("\nBy case:")
    for value in dict.fromkeys(df["case"]):
        rows = df[df["case"] == value]
        line = f"  {str(value):>26s}: {rows['GB_s'].median():8.2f} GB/s"
        if peak:
            line += f"  ({rows['pct_peak'].median():5.1f}% peak)"
        print(line)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--bs", nargs="+", type=int, default=BATCH_SIZES, help="Batch sizes to sweep"
    )
    parser.add_argument(
        "--ctx",
        nargs="+",
        type=int,
        default=CTX_LENS,
        help="Prefix length per request to sweep",
    )
    parser.add_argument(
        "--real-kv",
        nargs="+",
        choices=sorted(REAL_KV_MODES),
        default=["none", "all"],
        help="Real-KV hashing modes to sweep",
    )
    parser.add_argument(
        "--kv-row-bytes",
        type=int,
        default=KV_ROW_BYTES,
        help="Bytes hashed per token with --real-kv all, a multiple of 16",
    )
    args = parser.parse_args()
    if args.kv_row_bytes <= 0 or args.kv_row_bytes % 16:
        parser.error("--kv-row-bytes must be a positive multiple of 16")
    return args


if __name__ == "__main__":
    args = parse_args()
    if not (hasattr(torch, "xpu") and torch.xpu.is_available()):
        print("ERROR: no XPU device available.")
        raise SystemExit(1)

    peak = _peak_bw_gb_s()
    print("kv-canary kernels (SYCL)")
    print("Kernels are AOT-built into sgl_kernel; no compile step.")
    print(f"device={torch.xpu.get_device_properties(0).name}")
    print(f"peak bandwidth={f'{peak:.0f} GB/s' if peak else 'unknown'}")
    print(f"kv_row_bytes={args.kv_row_bytes} (with real-kv on)")

    for real_kv, bs in itertools.product(args.real_kv, args.bs):
        for i, ctx in enumerate(args.ctx):
            # Decode write does not depend on ctx, so time it once per bs.
            run_case(bs, ctx, real_kv, args.kv_row_bytes, i == 0)
    for draft_tokens, bs in itertools.product(
        INFO_DRAFT_TOKENS, dict.fromkeys(args.bs + [256])
    ):
        run_info(bs, draft_tokens)

    df = pd.DataFrame(all_results)
    df["time_us"] = df["time_us"].round(2)
    df["GB_s"] = df["GB_s"].round(2)
    df["pct_peak"] = df["pct_peak"].round(1)

    for kernel in dict.fromkeys(df["kernel"]):
        sub = df[df["kernel"] == kernel]
        print("\n" + "=" * 80)
        print(kernel)
        print("=" * 80)
        print(sub.drop(columns=["kernel"]).to_markdown(index=False))
    for kernel in dict.fromkeys(df["kernel"]):
        _report_bandwidth(df[df["kernel"] == kernel], kernel)
