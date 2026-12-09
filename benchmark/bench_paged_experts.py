"""paged_experts_decide / paged_experts_gather device time on SGLang's paged-experts shapes.

decide: E experts, K slots, T routed entries per step, either all resident (nothing to page,
most decode steps) or T missing experts per step. gather: Qwen3-30B-A3B bf16 experts paged from
pinned host memory, against the copy engine moving the same rows (torch copy_), its bound.
Times are the kernels' device time per call (XPU profiler).
"""

import argparse

import torch
from _bench import BenchSpec, ProblemShape, format_tables, make_row
from sgl_kernel import paged_experts_decide, paged_experts_gather
from torch.profiler import ProfilerActivity, profile

DEVICE = "xpu"
I32 = dict(dtype=torch.int32, device=DEVICE)

DECIDE = BenchSpec(
    kernel="paged_experts_decide",
    shape=ProblemShape(
        ("E", "K", "T", "paged"), "experts, slots, entries, experts paged per step"
    ),
    metrics=("time_us",),
)
GATHER = BenchSpec(
    kernel="paged_experts_gather",
    shape=ProblemShape(
        ("experts", "MiB", "blocks"), "experts copied, MiB copied, work-groups"
    ),
    metrics=("time_us", "bandwidth_gbs"),
)


def device_us(fn, calls, names):
    """Device time (us) per call of the kernels whose name contains one of ``names``."""
    for _ in range(10):
        fn()
    torch.xpu.synchronize()
    with profile(activities=[ProfilerActivity.XPU]) as prof:
        for _ in range(calls):
            fn()
        torch.xpu.synchronize()
    total = sum(
        e.device_time
        for e in prof.events()
        if e.device_time > 0 and any(n in e.name for n in names)
    )
    return total / calls


def bench_decide(num_experts, num_slots, num_entries, page):
    step = torch.zeros(1, **I32)
    slot_expert = torch.arange(num_slots, **I32)
    expert_slot = torch.full((num_experts,), -1, **I32)
    expert_slot[:num_slots] = slot_expert
    lastuse = torch.randint(0, 1000, (num_slots,), **I32)
    src = torch.zeros(num_slots, **I32)
    dst = torch.zeros(num_slots, **I32)
    count = torch.zeros(1, **I32)
    run_ids = torch.empty(num_entries, **I32)
    run_w = torch.empty(num_entries, dtype=torch.float32, device=DEVICE)
    weights = torch.rand(num_entries, device=DEVICE)
    experts = torch.arange(num_experts, **I32)
    # Paging: each step routes the next window of T experts, none of them resident.
    windows = [
        torch.roll(experts, -i * num_entries)[:num_entries].contiguous()
        for i in range(num_experts // num_entries if page else 1)
    ]
    state = {"i": 0}

    def run():
        topk = windows[state["i"] % len(windows)]
        state["i"] += 1
        paged_experts_decide(
            topk,
            weights,
            step,
            slot_expert,
            expert_slot,
            lastuse,
            src,
            dst,
            count,
            run_ids,
            run_w,
        )

    us = device_us(run, 200, ["PagedExpertsDecide"])
    assert count.item() == (num_entries if page else 0)
    return us


def bench_gather(num_paged, blocks):
    num_experts, num_slots = 128, 24
    shapes = {"w13": (1536, 2048), "w2": (2048, 768)}
    hosts = {
        n: torch.empty((num_experts, *s), dtype=torch.bfloat16, pin_memory=True)
        for n, s in shapes.items()
    }
    tables = {
        n: torch.empty((num_slots, *s), dtype=torch.bfloat16, device=DEVICE)
        for n, s in shapes.items()
    }

    def int64(address):  # XPU device addresses sit above 2**63
        return address - (1 << 64) if address >= 1 << 63 else address

    i64 = dict(dtype=torch.int64, device=DEVICE)
    addresses = (
        torch.tensor([int64(h.data_ptr()) for h in hosts.values()], **i64),
        torch.tensor([int64(t.data_ptr()) for t in tables.values()], **i64),
        torch.tensor([h[0].numel() * h.element_size() for h in hosts.values()], **i64),
    )
    src = torch.zeros(num_slots, **I32)
    dst = torch.zeros(num_slots, **I32)
    src[:num_paged] = torch.arange(num_paged, **I32) + 40
    dst[:num_paged] = torch.arange(num_paged, **I32)
    count = torch.tensor([num_paged], **I32)
    nbytes = num_paged * sum(h[0].numel() * h.element_size() for h in hosts.values())
    us = device_us(
        lambda: paged_experts_gather(*addresses, src, dst, count, blocks),
        20,
        ["PagedExpertsGather"],
    )

    def copy_engine():
        for i in range(num_paged):
            for n in shapes:
                tables[n][i].copy_(hosts[n][40 + i], non_blocking=True)

    ref_us = device_us(copy_engine, 20, ["Memcpy", "memcpy", "Copy"])
    return us, ref_us, nbytes


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--blocks", type=int, nargs="+", default=[32, 256])
    args = parser.parse_args()
    rows = []
    for num_experts, num_slots, num_entries in [
        (128, 16, 8),
        (128, 24, 8),
        (128, 64, 32),
        (256, 64, 8),
        (512, 400, 80),
    ]:
        for page in (False, True):
            us = bench_decide(num_experts, num_slots, num_entries, page)
            size = (num_experts, num_slots, num_entries, num_entries if page else 0)
            rows.append(make_row(DECIDE, dtype=torch.int32, size=size, time_us=us))
    for num_paged in (1, 8):
        for blocks in args.blocks:
            us, ref_us, nbytes = bench_gather(num_paged, blocks)
            rows.append(
                make_row(
                    GATHER,
                    dtype=torch.bfloat16,
                    size=(num_paged, round(nbytes / 2**20, 1), blocks),
                    time_us=us,
                    bandwidth_gbs=nbytes / us / 1e3,
                    reference_provider="copy_engine",
                    reference_time_us=ref_us,
                )
            )
    print(format_tables(rows))


if __name__ == "__main__":
    main()
