"""Tests for the kv-canary plan-entries, verify, write and info kernels.

The scalar references below mirror SGLang's CUDA kernels in
python/sglang/kernels/jit/csrc/kv_canary/ and its torch references
(plan_ref.py, verify_ref.py, write_ref.py, canary_info_ref.py). Violation rows are appended with
device atomics, so rows are compared as a multiset.
"""

import random
import struct
import subprocess
import sys
import textwrap
from collections import Counter

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.xpu.is_available(), reason="XPU not available"
)

DEV = "xpu"
U64 = (1 << 64) - 1
ANCHOR = 0xC0FFEE1234567890
GARBAGE = -7
NUM_SLOTS = 512
SLOT_STRIDE_BYTES = 32
MODES = (0, 1, 2)  # RealKvHashMode NONE / PARTIAL / ALL

FAIL_CHAIN, FAIL_POS, FAIL_REAL_KV = 1 << 0, 1 << 1, 1 << 2
FAIL_WRITE_TOKEN, FAIL_WRITE_POS, FAIL_TOKEN = 1 << 3, 1 << 4, 1 << 5


def splitmix64(x):
    x &= U64
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & U64
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & U64
    return x ^ (x >> 31)


def mix3(a, b, c):
    h = splitmix64(a)
    h = splitmix64(h ^ (b & U64))
    return splitmix64(h ^ (c & U64))


def s64(x):
    x &= U64
    return x - (1 << 64) if x >= 1 << 63 else x


def slot_hash(fields, slot):
    if slot < 0:
        return splitmix64(ANCHOR)
    token, position, prev_hash = fields[slot][0], fields[slot][1], fields[slot][2]
    return mix3(prev_hash, token, position)


class Source:
    """A real-KV source whose rows are strided wider than they are read."""

    def __init__(self, rng, mode):
        self.page_size = rng.choice([1, 4])
        self.num_bytes_per_token = rng.choice([16, 48])
        self.read_bytes = rng.choice(
            [b for b in (16, 32, 48) if b <= self.num_bytes_per_token]
        )
        rows = NUM_SLOTS // self.page_size
        width = self.page_size * self.num_bytes_per_token
        # SGLang allows a sliced KV view, so the base may sit 4 bytes off an 8-byte boundary.
        self.offset = rng.choice([0, 4])
        full = torch.randint(0, 256, (rows, width + 32), dtype=torch.uint8, device=DEV)
        self.tensor = full[:, self.offset : self.offset + width]
        self.host = full.cpu().tolist()
        self.mode = mode

    def fold(self, slot):
        n = 16 if self.mode == 1 else self.read_bytes
        row = self.host[slot // self.page_size]
        col = self.offset + (slot % self.page_size) * self.num_bytes_per_token
        acc = 0
        for off in range(0, n, 16):
            acc = splitmix64(
                acc ^ int.from_bytes(bytes(row[col + off : col + off + 8]), "little")
            )
            acc = splitmix64(
                acc
                ^ int.from_bytes(bytes(row[col + off + 8 : col + off + 16]), "little")
            )
        return acc


def fold_sources(sources, mode, slot):
    if mode == 0 or not sources:
        return 0
    acc = 0
    for source in sources:
        acc = splitmix64(acc ^ source.fold(slot))
    return acc


def source_abi(sources):
    params = torch.zeros(4, 3, dtype=torch.int32)
    bufs = []
    for i, source in enumerate(sources):
        bufs.append(source.tensor)
        params[i] = torch.tensor(
            [source.page_size, source.num_bytes_per_token, source.read_bytes]
        )
    dummy = torch.empty((1, 1), dtype=torch.uint8, device=DEV)
    bufs += [dummy] * (4 - len(bufs))
    return bufs, params


class Sink:
    def __init__(self, ring_capacity, base_idx):
        self.ring = torch.full(
            (ring_capacity, 8), GARBAGE, dtype=torch.int64, device=DEV
        )
        self.index = torch.full((1,), base_idx, dtype=torch.int32, device=DEV)
        self.slot_runs = torch.zeros(1, dtype=torch.int64, device=DEV)
        self.kernel_runs = torch.zeros(1, dtype=torch.int64, device=DEV)


def random_fields(rng):
    return [[rng.randint(-(2**62), 2**62) for _ in range(4)] for _ in range(NUM_SLOTS)]


def fields_to_buf(fields):
    return (
        torch.tensor(fields, dtype=torch.int64)
        .view(torch.uint8)
        .reshape(NUM_SLOTS, SLOT_STRIDE_BYTES)
        .to(DEV)
    )


def assert_sink(sink, base_idx, ref_rows, ref_slot_runs, ref_kernel_runs):
    ring_capacity = sink.ring.shape[0]
    assert int(sink.index.item()) == base_idx + len(ref_rows)
    assert int(sink.slot_runs.item()) == ref_slot_runs
    assert int(sink.kernel_runs.item()) == ref_kernel_runs
    got = [tuple(r) for r in sink.ring.cpu().tolist()]
    kept = max(0, min(len(ref_rows), ring_capacity - base_idx))
    written = Counter(r for r in got if r != (GARBAGE,) * 8)
    if kept == len(ref_rows):
        assert written == Counter(map(tuple, ref_rows))
    else:
        # Which rows win the ring slots depends on atomic order; check count and membership only.
        assert sum(written.values()) == kept
        assert not (written - Counter(map(tuple, ref_rows)))


# ------------------------------------------------------------------------------------------------
# Verify.


def ref_verify(
    fields,
    slots,
    tokens,
    positions,
    prev_slots,
    num_valid,
    enable,
    check_token,
    sources,
    mode,
    kind,
):
    rows, active = [], 0
    if enable:
        active = max(0, min(num_valid, len(slots)))
        for i in range(active):
            slot = slots[i]
            expected_token = tokens[i] if check_token else -1
            if slot == 0:
                continue
            stored_token, stored_pos, stored_hash, stored_kv = fields[slot]
            prev_ok = prev_slots[i] != 0
            expected_hash = (
                s64(slot_hash(fields, prev_slots[i])) if prev_ok else stored_hash
            )
            bits = 0
            if prev_ok and stored_hash != expected_hash:
                bits |= FAIL_CHAIN
            if check_token and expected_token != -1 and stored_token != expected_token:
                bits |= FAIL_TOKEN
            if stored_pos != positions[i]:
                bits |= FAIL_POS
            if stored_kv != s64(fold_sources(sources, mode, slot)):
                bits |= FAIL_REAL_KV
            if bits:
                rows.append(
                    [
                        kind,
                        slot,
                        stored_pos,
                        stored_token,
                        expected_token,
                        stored_hash,
                        expected_hash,
                        bits,
                    ]
                )
    return rows, active


def make_verify_fields(rng, sources, mode, slots, prev_slots, positions):
    """Mostly-consistent canary state so that only some entries flag a violation."""
    fields = random_fields(rng)
    for slot, prev, pos in zip(slots, prev_slots, positions):
        if slot <= 0 or rng.random() < 0.3:
            continue
        fields[slot][1] = pos
        fields[slot][2] = s64(slot_hash(fields, prev)) if prev != 0 else fields[slot][2]
        fields[slot][3] = s64(fold_sources(sources, mode, slot))
    return fields


@pytest.mark.parametrize("seed", range(30))
def test_verify_matches_reference(seed):
    from sgl_kernel import kv_canary_verify

    rng = random.Random(seed)
    mode = rng.choice(MODES)
    sources = [Source(rng, mode) for _ in range(rng.randint(0, 4))]
    capacity = rng.choice([1, 16, 300])
    n = rng.randint(0, capacity)
    slots = [rng.choice([0, rng.randrange(1, NUM_SLOTS)]) for _ in range(capacity)]
    prev_slots = [
        rng.choice([0, -1, rng.randrange(1, NUM_SLOTS)]) for _ in range(capacity)
    ]
    positions = [rng.randint(0, 100) for _ in range(capacity)]
    tokens = [rng.choice([-1, rng.randint(0, 50000)]) for _ in range(capacity)]
    fields = make_verify_fields(
        rng, sources, mode, slots[:n], prev_slots[:n], positions[:n]
    )
    num_valid = rng.choice([n, n, capacity + 5])
    enable = rng.random() < 0.8
    check_token = rng.random() < 0.5
    ring_capacity, base_idx = rng.choice([(4096, 0), (4096, 3), (8, 0)])

    ref_rows, ref_active = ref_verify(
        fields,
        slots,
        tokens,
        positions,
        prev_slots,
        num_valid,
        enable,
        check_token,
        sources,
        mode,
        kind=11,
    )
    buf = fields_to_buf(fields)
    sink = Sink(ring_capacity, base_idx)
    bufs, params = source_abi(sources)
    as_t = lambda v: torch.tensor(v, dtype=torch.int64, device=DEV)  # noqa: E731
    kv_canary_verify(
        buf,
        as_t(slots),
        as_t(tokens),
        as_t(positions),
        as_t(prev_slots),
        torch.tensor([num_valid], dtype=torch.int32, device=DEV),
        torch.tensor([int(enable)], dtype=torch.int32, device=DEV),
        11,
        sink.ring,
        sink.index,
        sink.slot_runs,
        sink.kernel_runs,
        *bufs,
        params,
        len(sources),
        mode,
        check_token,
    )
    torch.xpu.synchronize()
    assert torch.equal(
        buf.cpu(), fields_to_buf(fields).cpu()
    ), "verify must not touch canary_buf"
    assert_sink(sink, base_idx, ref_rows, ref_active, 1)


# ------------------------------------------------------------------------------------------------
# Write.


def ref_write(
    fields,
    offsets,
    seeds,
    num_valid,
    ids,
    positions,
    locs,
    expected,
    chain_assert,
    sources,
    mode,
    kind,
):
    rows, written = [], 0
    for r in range(max(0, min(num_valid, len(seeds)))):
        start, end = offsets[r], offsets[r + 1]
        if end - start <= 0:
            continue
        seed = seeds[r]
        running = slot_hash(fields, seed)
        do_chain = seed >= 0 and chain_assert
        prev_pos = fields[seed][1] if do_chain else 0
        for e in range(start, end):
            slot = locs[e]
            if slot < 0:
                continue
            written += 1
            token, pos = ids[e], positions[e]
            kv = s64(fold_sources(sources, mode, slot))
            if expected is not None:
                exp_token, exp_pos = expected[0][e], expected[1][e]
                bits = (FAIL_WRITE_TOKEN if token != exp_token else 0) | (
                    FAIL_WRITE_POS if pos != exp_pos else 0
                )
                if bits:
                    rows.append(
                        [kind, slot, pos, token, exp_token, s64(running), exp_pos, bits]
                    )
            if do_chain:
                if pos != prev_pos + 1:
                    rows.append(
                        [
                            kind,
                            slot,
                            pos,
                            token,
                            token,
                            s64(running),
                            prev_pos + 1,
                            FAIL_WRITE_POS,
                        ]
                    )
                prev_pos = pos
            fields[slot] = [token, pos, s64(running), kv]
            running = mix3(running, token, pos)
    return rows, written


@pytest.mark.parametrize("seed", range(30))
def test_write_matches_reference(seed):
    from sgl_kernel import kv_canary_write

    rng = random.Random(seed)
    mode = rng.choice(MODES)
    sources = [Source(rng, mode) for _ in range(rng.randint(0, 4))]
    req_lens = [
        rng.choice([0, 1, rng.randint(2, 30)]) for _ in range(rng.randint(1, 6))
    ]
    total = sum(req_lens)
    # Requests run in parallel, as on CUDA: no request seeds from or writes another's slot.
    distinct = rng.sample(range(1, NUM_SLOTS), total + len(req_lens))
    locs = [s if rng.random() < 0.9 else -1 for s in distinct[:total]]
    seeds = [s if rng.random() < 0.7 else -1 for s in distinct[total:]]
    fields = random_fields(rng)
    positions = []
    for seed_slot, n in zip(seeds, req_lens):
        base = rng.randint(0, 100)
        if seed_slot >= 0:
            fields[seed_slot][1] = base
        positions += [
            base + 1 + i if rng.random() < 0.9 else rng.randint(0, 9) for i in range(n)
        ]
    ids = [rng.randint(0, 50000) for _ in range(total)]
    offsets = [0]
    for n in req_lens:
        offsets.append(offsets[-1] + n)
    capacity = len(req_lens) + rng.choice([0, 2])
    offsets += [offsets[-1]] * (capacity + 1 - len(offsets))
    # Rows past num_valid are garbage in real plans; out-of-range seeds fault if ever read.
    seeds += [NUM_SLOTS * 1024] * (capacity - len(seeds))
    expected = None
    if rng.random() < 0.5:
        expected = (
            [t if rng.random() < 0.8 else t + 1 for t in ids],
            [p if rng.random() < 0.8 else p + 1 for p in positions],
        )
    chain_assert = rng.random() < 0.7
    ring_capacity, base_idx = rng.choice([(4096, 0), (4096, 3), (4, 0)])

    buf = fields_to_buf(fields)
    ref_rows, ref_written = ref_write(
        fields,
        offsets,
        seeds,
        len(req_lens),
        ids,
        positions,
        locs,
        expected,
        chain_assert,
        sources,
        mode,
        kind=3,
    )
    sink = Sink(ring_capacity, base_idx)
    bufs, params = source_abi(sources)
    as_t = lambda v: torch.tensor(v, dtype=torch.int64, device=DEV)  # noqa: E731
    kv_canary_write(
        buf,
        as_t(offsets),
        as_t(seeds),
        torch.tensor([len(req_lens)], dtype=torch.int32, device=DEV),
        as_t(ids),
        as_t(positions),
        as_t(locs),
        3,
        expected is not None,
        as_t(expected[0]) if expected else None,
        as_t(expected[1]) if expected else None,
        sink.ring,
        sink.index,
        sink.slot_runs,
        sink.kernel_runs,
        torch.tensor([int(chain_assert)], dtype=torch.int32, device=DEV),
        *bufs,
        params,
        len(sources),
        mode,
    )
    torch.xpu.synchronize()
    assert torch.equal(buf.cpu(), fields_to_buf(fields).cpu())
    assert_sink(sink, base_idx, ref_rows, ref_written, 1)


@pytest.mark.parametrize("seed", range(10))
def test_write_with_repeated_slots_in_one_request(seed):
    from sgl_kernel import kv_canary_write

    rng = random.Random(seed)
    mode = rng.choice(MODES[1:])
    sources = [Source(rng, mode) for _ in range(rng.randint(1, 4))]
    n = rng.randint(64, 400)
    # Few distinct slots spread over many tokens, so one work-group stores each slot many times.
    pool = rng.sample(range(1, NUM_SLOTS), 4)
    locs = [rng.choice(pool) for _ in range(n)]
    base = rng.randint(0, 100)
    positions = [base + 1 + i for i in range(n)]
    ids = [rng.randint(0, 50000) for _ in range(n)]
    offsets, seeds = [0, n], [-1]
    fields = random_fields(rng)

    buf = fields_to_buf(fields)
    ref_rows, ref_written = ref_write(
        fields,
        offsets,
        seeds,
        1,
        ids,
        positions,
        locs,
        None,
        False,
        sources,
        mode,
        kind=3,
    )
    sink = Sink(4096, 0)
    bufs, params = source_abi(sources)
    as_t = lambda v: torch.tensor(v, dtype=torch.int64, device=DEV)  # noqa: E731
    kv_canary_write(
        buf,
        as_t(offsets),
        as_t(seeds),
        torch.ones(1, dtype=torch.int32, device=DEV),
        as_t(ids),
        as_t(positions),
        as_t(locs),
        3,
        False,
        None,
        None,
        sink.ring,
        sink.index,
        sink.slot_runs,
        sink.kernel_runs,
        torch.zeros(1, dtype=torch.int32, device=DEV),
        *bufs,
        params,
        len(sources),
        mode,
    )
    torch.xpu.synchronize()
    assert torch.equal(buf.cpu(), fields_to_buf(fields).cpu())
    assert_sink(sink, 0, ref_rows, ref_written, 1)


def _misaligned_canary_buf():
    flat = torch.zeros(NUM_SLOTS * SLOT_STRIDE_BYTES + 1, dtype=torch.uint8, device=DEV)
    return flat[1:].view(NUM_SLOTS, SLOT_STRIDE_BYTES)


@pytest.mark.parametrize(
    "case, match",
    [
        ("misaligned_canary_buf", "8-byte aligned"),
        ("read_past_token", "read_bytes must be"),
        ("row_too_narrow", "page_size x num_bytes_per_token"),
        ("too_few_rows", "canary slots need"),
    ],
)
def test_write_rejects_bad_layout(case, match):
    from sgl_kernel import kv_canary_write

    sink = Sink(4, 0)
    bufs, params = source_abi([])
    num_sources, mode = 0, 0
    canary_buf = torch.zeros(
        NUM_SLOTS, SLOT_STRIDE_BYTES, dtype=torch.uint8, device=DEV
    )
    if case == "misaligned_canary_buf":
        canary_buf = _misaligned_canary_buf()
    else:
        bufs[0] = torch.zeros(2, 16, dtype=torch.uint8, device=DEV)
        # (page_size, num_bytes_per_token, read_bytes)
        params[0] = torch.tensor(
            {
                "read_past_token": [1, 16, 32],
                "row_too_narrow": [2, 16, 16],
                "too_few_rows": [1, 16, 16],
            }[case]
        )
        num_sources, mode = 1, 2
    empty = torch.empty(0, dtype=torch.int64, device=DEV)
    with pytest.raises(RuntimeError, match=match):
        kv_canary_write(
            canary_buf,
            torch.zeros(1, dtype=torch.int64, device=DEV),
            empty,
            torch.zeros(1, dtype=torch.int32, device=DEV),
            empty,
            empty,
            empty,
            0,
            False,
            None,
            None,
            sink.ring,
            sink.index,
            sink.slot_runs,
            sink.kernel_runs,
            torch.ones(1, dtype=torch.int32, device=DEV),
            *bufs,
            params,
            num_sources,
            mode,
        )


@pytest.mark.skipif(torch.xpu.device_count() < 2, reason="needs two XPUs")
def test_rejects_tensors_on_another_device():
    from sgl_kernel import kv_canary_write

    sink = Sink(4, 0)
    bufs, params = source_abi([])
    empty = torch.empty(0, dtype=torch.int64, device=DEV)
    with pytest.raises(RuntimeError, match="all tensors must be on"):
        kv_canary_write(
            torch.zeros(NUM_SLOTS, SLOT_STRIDE_BYTES, dtype=torch.uint8, device=DEV),
            torch.zeros(1, dtype=torch.int64, device=DEV),
            empty,
            torch.zeros(1, dtype=torch.int32, device=DEV),
            empty,
            empty,
            empty,
            0,
            False,
            None,
            None,
            sink.ring,
            sink.index,
            sink.slot_runs,
            sink.kernel_runs,
            torch.ones(1, dtype=torch.int32, device=DEV),
            *bufs[:3],
            torch.empty(1, 1, dtype=torch.uint8, device="xpu:1"),
            params,
            0,
            0,
        )


def test_write_with_no_capacity_still_counts_the_launch():
    from sgl_kernel import kv_canary_write

    sink = Sink(4, 0)
    bufs, params = source_abi([])
    empty = torch.empty(0, dtype=torch.int64, device=DEV)
    kv_canary_write(
        torch.zeros(NUM_SLOTS, SLOT_STRIDE_BYTES, dtype=torch.uint8, device=DEV),
        torch.zeros(1, dtype=torch.int64, device=DEV),
        empty,
        torch.zeros(1, dtype=torch.int32, device=DEV),
        empty,
        empty,
        empty,
        0,
        False,
        None,
        None,
        sink.ring,
        sink.index,
        sink.slot_runs,
        sink.kernel_runs,
        torch.ones(1, dtype=torch.int32, device=DEV),
        *bufs,
        params,
        0,
        0,
    )
    torch.xpu.synchronize()
    assert int(sink.kernel_runs.item()) == 1 and int(sink.slot_runs.item()) == 0


# ------------------------------------------------------------------------------------------------
# Plan entries.


def ref_plan_entries(
    rp_list,
    prefix,
    req_to_token,
    lut,
    pool,
    valid,
    offsets,
    enable,
    offset,
    window,
    capacity,
):
    out = [[GARBAGE] * capacity for _ in range(4)]
    total = offsets[len(rp_list)]
    if total <= 0 or not enable or total > capacity:
        return out

    def translate(raw):
        if lut is None or raw < 0:
            return raw
        return lut[min(raw, len(lut) - 1)]

    for r, rp in enumerate(rp_list):
        start = max(0, prefix[r] - window) if window > 0 else 0
        for i in range(offsets[r + 1] - offsets[r]):
            pos = start + i
            tid = offsets[r] + i
            out[0][tid] = translate(req_to_token[rp][pos])
            out[1][tid] = -1
            if pool is not None and 0 <= pos + offset < valid[r]:
                out[1][tid] = pool[rp][pos + offset]
            out[2][tid] = pos
            out[3][tid] = translate(req_to_token[rp][pos - 1]) if pos > 0 else -1
    return out


@pytest.mark.parametrize("seed", range(30))
def test_plan_entries_matches_reference(seed):
    from sgl_kernel import kv_canary_plan_entries

    rng = random.Random(seed)
    pool_rows, max_len, kv_slots = 9, 96, 4096
    bs = rng.randint(1, 8)
    window = rng.choice([0, 0, 7, 40])
    req_to_token = torch.randint(0, kv_slots, (pool_rows, max_len), dtype=torch.int32)
    req_to_token[:, rng.randint(0, max_len - 1) :] = 0
    rp = [rng.randrange(pool_rows) for _ in range(bs)]
    prefix = [rng.randint(0, max_len - 8) for _ in range(bs)]
    lut = (
        torch.randperm(kv_slots, dtype=torch.int64)
        if (window > 0 or rng.random() < 0.3)
        else None
    )
    pool = valid = None
    if rng.random() < 0.5:
        pool = torch.randint(0, 1000, (pool_rows, max_len + 4), dtype=torch.int32)
        valid = [rng.randint(0, max_len) for _ in range(bs)]
    capacity = rng.choice([16, 256, 4096])
    offset = rng.choice([0, 1])
    # verify_offsets as the plan offsets kernel writes them: padding rows (rp == 0) get no entries.
    offsets = [0]
    for r in range(bs):
        start = max(0, prefix[r] - window) if window > 0 else 0
        offsets.append(offsets[-1] + (prefix[r] - start if rp[r] != 0 else 0))
    enable = offsets[-1] <= capacity

    expected = ref_plan_entries(
        rp,
        prefix,
        req_to_token.tolist(),
        lut.tolist() if lut is not None else None,
        pool.tolist() if pool is not None else None,
        valid,
        offsets,
        enable,
        offset,
        window,
        capacity,
    )
    outs = [
        torch.full((capacity,), GARBAGE, dtype=torch.int64, device=DEV)
        for _ in range(4)
    ]
    as_t = lambda v: torch.tensor(v, dtype=torch.int64, device=DEV)  # noqa: E731
    kv_canary_plan_entries(
        as_t(rp),
        as_t(prefix),
        req_to_token.to(DEV),
        lut.to(DEV) if lut is not None else None,
        as_t(offsets + [GARBAGE] * 3),
        torch.tensor([int(enable)], dtype=torch.int32, device=DEV),
        pool.to(DEV) if pool is not None else None,
        as_t(valid) if valid is not None else None,
        *outs,
        offset,
        window,
    )
    torch.xpu.synchronize()
    for got, want in zip(outs, expected):
        assert got.cpu().tolist() == want


def test_plan_entries_aborts_when_plan_exceeds_capacity():
    # CUDA traps on this contract break, so it must abort here too, not skip silently. The abort
    # kills the process, so run it in a child.
    script = textwrap.dedent(
        """
        import torch
        from sgl_kernel import kv_canary_plan_entries

        i64 = lambda v: torch.tensor(v, dtype=torch.int64, device="xpu")
        outs = [torch.zeros(4, dtype=torch.int64, device="xpu") for _ in range(4)]
        kv_canary_plan_entries(
            i64([1]),
            i64([8]),
            torch.ones((2, 16), dtype=torch.int32, device="xpu"),
            None,
            i64([0, 8]),
            torch.ones(1, dtype=torch.int32, device="xpu"),
            None,
            None,
            *outs,
            0,
            0,
        )
        torch.xpu.synchronize()
        assert all(int(o.abs().sum()) == 0 for o in outs), "wrote past the plan"
        """
    )
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, timeout=300
    )
    assert result.returncode != 0
    assert "total_verify exceeds verify_capacity" in result.stderr + result.stdout


_CHILD_PRELUDE = """
import torch
from sgl_kernel import kv_canary_info, kv_canary_plan_entries, kv_canary_verify, kv_canary_write

DEV = "xpu"
i64 = lambda v: torch.tensor(v, dtype=torch.int64, device=DEV)
i32 = lambda v: torch.tensor(v, dtype=torch.int32, device=DEV)
canary = torch.zeros(64, 32, dtype=torch.uint8, device=DEV)
sink = (
    torch.zeros(4, 8, dtype=torch.int64, device=DEV),
    i32([0]),
    i64([0]),
    i64([0]),
)
params = torch.zeros(4, 3, dtype=torch.int32)
dummy = torch.empty(1, 1, dtype=torch.uint8, device=DEV)


def write(locs, offsets=None, seed=-1):
    n = len(locs)
    kv_canary_write(
        canary, i64(offsets or [0, n]), i64([seed]), i32([1]), i64(list(range(n))),
        i64(list(range(1, n + 1))), i64(locs), 3, False, None, None, *sink, i32([0]),
        *(dummy,) * 4, params, 0, 0,
    )
"""


@pytest.mark.parametrize(
    "case, body, message",
    [
        ("write_slot", "write([67])", "out_cache_loc slot is outside canary_buf"),
        (
            "write_offsets",
            "write([3], offsets=[0, 5])",
            "write_offsets run past input_ids",
        ),
        (
            "write_offsets_overflow",
            "write([3], offsets=[-10, (1 << 63) - 1])",
            "write_offsets run past input_ids",
        ),
        ("write_seed", "write([3], seed=67)", "seed slot is outside canary_buf"),
        (
            "verify_slot",
            "kv_canary_verify(canary, i64([67]), i64([-1]), i64([1]), i64([-1]), "
            "i32([1]), i32([1]), 3, *sink, *(dummy,) * 4, params, 0, 0, False)",
            "slot index is outside canary_buf",
        ),
        (
            "plan_position",
            "outs = [torch.zeros(32, dtype=torch.int64, device=DEV) for _ in range(4)]\n"
            "kv_canary_plan_entries(i64([0]), i64([24]), "
            "torch.ones((1, 16), dtype=torch.int32, device=DEV), None, i64([0, 24]), "
            "i32([1]), None, None, *outs, 0, 0)",
            "request row or position is outside req_to_token",
        ),
        (
            "plan_negative_position",
            "outs = [torch.zeros(8, dtype=torch.int64, device=DEV) for _ in range(4)]\n"
            "kv_canary_plan_entries(i64([1]), i64([8]), "
            "torch.ones((2, 16), dtype=torch.int32, device=DEV), None, i64([4, 8]), "
            "i32([1]), None, None, *outs, 0, 0)",
            "request row or position is outside req_to_token",
        ),
        (
            "info_slot",
            "p = torch.zeros(1, device=DEV)\n"
            "kv_canary_info(canary, i64([[67]]), i32([[5]]), i32([1]), 0, p, p, i32([1]), p, "
            "torch.zeros(1, 1, dtype=torch.int64, device=DEV))",
            "out_cache_loc slot is outside canary_buf",
        ),
    ],
)
def test_out_of_range_device_index_aborts(case, body, message):
    # The host cannot read these indices without a sync, so the kernel aborts. The abort kills the
    # process, so run it in a child.
    script = _CHILD_PRELUDE + body + "\ntorch.xpu.synchronize()\n"
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, timeout=300
    )
    assert result.returncode != 0, result.stdout + result.stderr
    assert message in result.stderr + result.stdout


def _plan_args(**overrides):
    i64 = lambda v: torch.tensor(v, dtype=torch.int64, device=DEV)  # noqa: E731
    args = dict(
        req_pool_indices=i64([1]),
        prefix_lens=i64([4]),
        req_to_token=torch.ones((2, 16), dtype=torch.int32, device=DEV),
        full_to_swa_index_mapping=None,
        verify_offsets_scratch=i64([0, 4]),
        verify_enable=torch.ones(1, dtype=torch.int32, device=DEV),
        req_to_verify_expected_tokens=None,
        req_to_verify_expected_tokens_valid_lens=None,
        outs=[torch.zeros(4, dtype=torch.int64, device=DEV) for _ in range(4)],
        kv_token_id_vs_position_offset=0,
        swa_window_size=0,
    )
    args.update(overrides)
    outs = args.pop("outs")
    values = list(args.values())
    return values[:8] + outs + values[8:]


@pytest.mark.parametrize(
    "overrides, match",
    [
        (
            dict(
                full_to_swa_index_mapping=torch.empty(0, dtype=torch.int64, device=DEV)
            ),
            "full_to_swa_index_mapping must not be empty",
        ),
        (dict(swa_window_size=1 << 31), "swa_window_size must fit in int32"),
        (
            dict(kv_token_id_vs_position_offset=-(1 << 31) - 1),
            "kv_token_id_vs_position_offset must fit in int32",
        ),
    ],
)
@pytest.mark.parametrize("empty_batch", [False, True])
def test_plan_entries_rejects_bad_arguments(overrides, match, empty_batch):
    from sgl_kernel import kv_canary_plan_entries

    if empty_batch:
        # An empty batch launches nothing, but its arguments are still checked.
        empty = torch.empty(0, dtype=torch.int64, device=DEV)
        overrides = dict(
            overrides,
            req_pool_indices=empty,
            prefix_lens=empty,
            verify_offsets_scratch=torch.zeros(1, dtype=torch.int64, device=DEV),
        )
    with pytest.raises(RuntimeError, match=match):
        kv_canary_plan_entries(*_plan_args(**overrides))


def _write_one(sink, kernel_kind=3, slot_runs=None):
    from sgl_kernel import kv_canary_write

    as_t = lambda v: torch.tensor(v, dtype=torch.int64, device=DEV)  # noqa: E731
    bufs, params = source_abi([])
    # The expected-input check flags the one token, so this records exactly one violation.
    kv_canary_write(
        torch.zeros(NUM_SLOTS, SLOT_STRIDE_BYTES, dtype=torch.uint8, device=DEV),
        as_t([0, 1]),
        as_t([-1]),
        torch.ones(1, dtype=torch.int32, device=DEV),
        as_t([7]),
        as_t([1]),
        as_t([3]),
        kernel_kind,
        True,
        as_t([8]),
        as_t([1]),
        sink.ring,
        sink.index,
        sink.slot_runs if slot_runs is None else slot_runs,
        sink.kernel_runs,
        torch.zeros(1, dtype=torch.int32, device=DEV),
        *bufs,
        params,
        0,
        0,
    )


def test_write_rejects_kernel_kind_past_int32():
    with pytest.raises(RuntimeError, match="kernel_kind must fit in int32"):
        _write_one(Sink(4, 0), kernel_kind=1 << 31)


def test_rejects_cpu_tensor_for_device_argument():
    # Runs on one card, unlike the cross-card test below.
    with pytest.raises(RuntimeError, match="must be on XPU"):
        _write_one(Sink(4, 0), slot_runs=torch.zeros(1, dtype=torch.int64))


def test_negative_violation_index_never_writes_below_the_ring():
    guard = torch.full((16 * 8,), -7, dtype=torch.int64, device=DEV)
    sink = Sink(4, 0)
    sink.ring = guard[8 * 8 : 12 * 8].view(4, 8)
    sink.index.fill_(-1)
    _write_one(sink)
    torch.xpu.synchronize()
    assert int(sink.index.item()) == 0
    assert bool((guard == -7).all()), "a violation row was written outside the ring"


# ------------------------------------------------------------------------------------------------
# Info: per sampled token, hash the slot's chain hash with the token and the sampling params.


def f32_bits(x):
    return struct.unpack("<I", struct.pack("<f", x))[0]


def ref_info(fields, locs, tokens, accept_lens, temps, top_ps, top_ks, min_ps):
    out = []
    for row, (loc_row, tok_row) in enumerate(zip(locs, tokens)):
        sampling = splitmix64(ANCHOR ^ 1)
        for v in (
            f32_bits(temps[row]),
            f32_bits(top_ps[row]),
            top_ks[row],
            f32_bits(min_ps[row]),
        ):
            sampling = splitmix64(sampling ^ (v & U64))
        out.append(
            [
                (
                    s64(mix3(slot_hash(fields, slot), tok, sampling))
                    if (accept_lens is None or col < accept_lens[row]) and slot >= 0
                    else 0
                )
                for col, (slot, tok) in enumerate(zip(loc_row, tok_row))
            ]
        )
    return out


def _info_inputs(rng, rows, cols):
    locs = [[rng.randint(-2, NUM_SLOTS - 1) for _ in range(cols)] for _ in range(rows)]
    tokens = [[rng.randint(-5, 200000) for _ in range(cols)] for _ in range(rows)]
    # Round through float32 so the reference hashes the bits the kernel reads.
    f32 = lambda: struct.unpack("<f", struct.pack("<f", rng.random()))[0]  # noqa: E731
    temps = [0.0 if r % 4 == 0 else f32() * 2 for r in range(rows)]
    top_ps = [f32() for _ in range(rows)]
    top_ks = [rng.randint(-1, 100) for _ in range(rows)]
    min_ps = [f32() for _ in range(rows)]
    return locs, tokens, temps, top_ps, top_ks, min_ps


def _run_info(buf, locs, tokens, accept_lens, temps, top_ps, top_ks, min_ps):
    from sgl_kernel import kv_canary_info

    shape = (len(locs), len(locs[0]) if locs else 1)
    loc_t = torch.tensor(locs, dtype=torch.int64, device=DEV).view(shape)
    tok_t = torch.tensor(tokens, dtype=torch.int32, device=DEV).view(shape)
    out = torch.full_like(loc_t, GARBAGE)
    acc_t = (
        torch.tensor(accept_lens, dtype=torch.int32, device=DEV)
        if accept_lens is not None
        else tok_t
    )
    kv_canary_info(
        buf,
        loc_t,
        tok_t,
        acc_t,
        int(accept_lens is not None),
        torch.tensor(temps, dtype=torch.float32, device=DEV),
        torch.tensor(top_ps, dtype=torch.float32, device=DEV),
        torch.tensor(top_ks, dtype=torch.int32, device=DEV),
        torch.tensor(min_ps, dtype=torch.float32, device=DEV),
        out,
    )
    torch.xpu.synchronize()
    return out.tolist()


@pytest.mark.parametrize("seed", range(20))
def test_info_matches_reference(seed):
    rng = random.Random(seed)
    fields = random_fields(rng)
    rows, cols = rng.randint(1, 300), rng.randint(1, 5)
    locs, tokens, temps, top_ps, top_ks, min_ps = _info_inputs(rng, rows, cols)
    accept_lens = [rng.randint(0, cols) for _ in range(rows)] if seed % 2 else None
    want = ref_info(fields, locs, tokens, accept_lens, temps, top_ps, top_ks, min_ps)
    got = _run_info(
        fields_to_buf(fields), locs, tokens, accept_lens, temps, top_ps, top_ks, min_ps
    )
    assert got == want


def test_info_with_no_rows_is_a_no_op():
    buf = fields_to_buf(random_fields(random.Random(0)))
    assert _run_info(buf, [], [], None, [], [], [], []) == []


@pytest.mark.parametrize(
    "case, match",
    [
        ("shape", "same shape"),
        ("token_dtype", "next_token_ids must be int32"),
        ("sampling_rows", "sampling params must have num_rows entries"),
        ("accept_lens_rows", "accept_lens must have num_rows entries"),
    ],
)
def test_info_rejects_bad_arguments(case, match):
    from sgl_kernel import kv_canary_info

    buf = torch.zeros(8, 32, dtype=torch.uint8, device=DEV)
    loc = torch.zeros(2, 3, dtype=torch.int64, device=DEV)
    tok = torch.zeros(2, 3, dtype=torch.int32, device=DEV)
    out = torch.zeros(2, 3, dtype=torch.int64, device=DEV)
    acc = torch.zeros(2, dtype=torch.int32, device=DEV)
    f = torch.zeros(2, device=DEV)
    k = torch.zeros(2, dtype=torch.int32, device=DEV)
    if case == "shape":
        out = torch.zeros(2, 2, dtype=torch.int64, device=DEV)
    elif case == "token_dtype":
        tok = tok.long()
    elif case == "sampling_rows":
        f = torch.zeros(3, device=DEV)
    else:
        acc = torch.zeros(3, dtype=torch.int32, device=DEV)
    with pytest.raises(RuntimeError, match=match):
        kv_canary_info(buf, loc, tok, acc, 1, f, f, k, f, out)


# Produced by SGLang's own torch references (write_ref.py, verify_ref.py) rather than by the
# transcription above, so a hash or field-order slip shared by both sides still fails here.
GOLDEN_ANCHOR_HASH = -2414019407054260458
GOLDEN_MIX3_1_2_3 = -6531381404024494923
GOLDEN_WRITE_ROWS = [
    [11, 5, -2414019407054260458, -1353794123255166205],
    [12, 6, -453996543071616193, 7884025106681739074],
    [13, 7, -8076345805669484235, 8987733504769999745],
]
GOLDEN_WRITE_RING = [[3, 4, 6, 12, 99, -453996543071616193, 6, 8]]
GOLDEN_INFO = [
    [6570070385642789909, -1210344053439319445],
    [5328008794746078339, 0],
    [9025204507243656768, 0],
]
GOLDEN_VERIFY_RING = [
    [3, 4, 42, 12, 12, -453996543071616193, -453996543071616193, 2],
    [3, 5, 7, 13, 13, -8076345805669484235, -6795198605661553023, 1],
]


def test_matches_sglang_golden_vectors():
    from sgl_kernel import kv_canary_verify, kv_canary_write

    assert s64(splitmix64(ANCHOR)) == GOLDEN_ANCHOR_HASH
    assert s64(mix3(1, 2, 3)) == GOLDEN_MIX3_1_2_3

    i64 = lambda v: torch.tensor(v, dtype=torch.int64, device=DEV)  # noqa: E731
    i32 = lambda v: torch.tensor(v, dtype=torch.int32, device=DEV)  # noqa: E731
    kv = (torch.arange(8 * 32, dtype=torch.int64) * 37 % 251).to(torch.uint8)
    kv = kv.view(8, 32).to(DEV)
    params = torch.zeros(4, 3, dtype=torch.int32)
    params[0] = torch.tensor([1, 32, 32])
    bufs = [kv] + [torch.empty(1, 1, dtype=torch.uint8, device=DEV)] * 3
    buf = torch.zeros(8, 32, dtype=torch.uint8, device=DEV)

    sink = Sink(8, 0)
    kv_canary_write(
        buf,
        i64([0, 3]),
        i64([-1]),
        i32([1]),
        i64([11, 12, 13]),
        i64([5, 6, 7]),
        i64([3, 4, 5]),
        3,
        True,
        i64([11, 99, 13]),
        i64([5, 6, 7]),
        sink.ring,
        sink.index,
        sink.slot_runs,
        sink.kernel_runs,
        i32([1]),
        *bufs,
        params,
        1,
        2,
    )
    torch.xpu.synchronize()
    assert buf.view(torch.int64)[3:6].tolist() == GOLDEN_WRITE_ROWS
    assert sink.ring[: int(sink.index.item())].tolist() == GOLDEN_WRITE_RING

    buf.view(torch.int64)[4, 1] = 42
    sink = Sink(8, 0)
    kv_canary_verify(
        buf,
        i64([3, 4, 5]),
        i64([11, 12, 13]),
        i64([5, 6, 7]),
        i64([-1, 3, 4]),
        i32([3]),
        i32([1]),
        3,
        sink.ring,
        sink.index,
        sink.slot_runs,
        sink.kernel_runs,
        *bufs,
        params,
        1,
        2,
        True,
    )
    torch.xpu.synchronize()
    assert sorted(sink.ring[: int(sink.index.item())].tolist()) == GOLDEN_VERIFY_RING


def test_info_matches_sglang_golden_vector():
    fields = torch.zeros(8, 4, dtype=torch.int64)
    fields[3:6] = torch.tensor(GOLDEN_WRITE_ROWS)
    buf = fields.view(torch.uint8).reshape(8, 32).to(DEV)
    got = _run_info(
        buf,
        [[3, 4], [5, -1], [4, 3]],
        [[100, 101], [102, 103], [104, 105]],
        [2, 2, 1],
        [0.7, 0.0, 1.3],
        [0.9, 1.0, 0.5],
        [20, -1, 3],
        [0.0, 0.05, 0.1],
    )
    assert got == GOLDEN_INFO


# ------------------------------------------------------------------------------------------------
# Graph capture: none of the ops reads device memory on the host.


def test_verify_and_write_replay_in_xpu_graph():
    from sgl_kernel import kv_canary_verify, kv_canary_write

    rng = random.Random(0)
    source = Source(rng, 2)
    bufs, params = source_abi([source])
    cap, tokens = 8, 32
    i64 = lambda *shape: torch.zeros(
        *shape, dtype=torch.int64, device=DEV
    )  # noqa: E731
    i32 = lambda v: torch.full((1,), v, dtype=torch.int32, device=DEV)  # noqa: E731
    offsets, seeds, num_reqs = (
        i64(cap + 1),
        torch.full((cap,), -1, dtype=torch.int64, device=DEV),
        i32(0),
    )
    ids, positions, locs = (
        i64(tokens),
        i64(tokens),
        torch.full((tokens,), -1, dtype=torch.int64, device=DEV),
    )
    v_slots, v_tokens, v_positions, v_prev = (
        i64(tokens),
        i64(tokens),
        i64(tokens),
        i64(tokens),
    )
    v_num, enable, chain = i32(0), i32(1), i32(1)

    def fill(r):
        lens = [r.randint(0, tokens // cap) for _ in range(r.randint(1, cap))]
        slots = r.sample(range(1, NUM_SLOTS), sum(lens))
        o = [0]
        for n in lens:
            o.append(o[-1] + n)
        offsets.zero_()
        offsets[: len(o)] = torch.tensor(o)
        num_reqs.fill_(len(lens))
        locs.fill_(-1)
        locs[: len(slots)] = torch.tensor(slots)
        ids.random_(0, 50000)
        positions.copy_(torch.arange(1, tokens + 1))
        v_num.fill_(r.randint(0, tokens))
        v_slots.copy_(torch.tensor([r.randrange(NUM_SLOTS) for _ in range(tokens)]))
        v_prev.copy_(torch.tensor([r.randrange(NUM_SLOTS) for _ in range(tokens)]))
        v_positions.random_(0, 40)
        v_tokens.fill_(-1)

    def step(buf, sink):
        kv_canary_write(buf, offsets, seeds, num_reqs, ids, positions, locs, 0, False, None, None,
                        sink.ring, sink.index, sink.slot_runs, sink.kernel_runs, chain, *bufs, params, 1, 2)  # fmt: skip
        kv_canary_verify(buf, v_slots, v_tokens, v_positions, v_prev, v_num, enable, 1,
                         sink.ring, sink.index, sink.slot_runs, sink.kernel_runs, *bufs, params, 1, 2, True)  # fmt: skip

    graph_buf = torch.zeros(NUM_SLOTS, SLOT_STRIDE_BYTES, dtype=torch.uint8, device=DEV)
    graph_sink = Sink(1024, 0)
    fill(random.Random(1))
    graph = torch.xpu.XPUGraph()
    with torch.xpu.graph(graph):
        step(graph_buf, graph_sink)
    graph_buf.zero_()
    for t in (graph_sink.index, graph_sink.slot_runs, graph_sink.kernel_runs):
        t.zero_()
    graph_sink.ring.fill_(GARBAGE)

    eager_buf = torch.zeros_like(graph_buf)
    eager_sink = Sink(1024, 0)
    for seed in range(2, 12):
        fill(random.Random(seed))
        graph.replay()
        step(eager_buf, eager_sink)
    torch.xpu.synchronize()
    assert torch.equal(graph_buf.cpu(), eager_buf.cpu())
    for a, b in ((graph_sink.index, eager_sink.index), (graph_sink.slot_runs, eager_sink.slot_runs),
                 (graph_sink.kernel_runs, eager_sink.kernel_runs)):  # fmt: skip
        assert torch.equal(a.cpu(), b.cpu())
    assert int(eager_sink.kernel_runs.item()) == 20
    rows = lambda s: Counter(map(tuple, s.ring.cpu().tolist()))  # noqa: E731
    assert rows(graph_sink) == rows(eager_sink)


def test_info_replays_in_xpu_graph():
    from sgl_kernel import kv_canary_info

    rng = random.Random(0)
    fields = random_fields(rng)
    buf = fields_to_buf(fields)
    rows, cols = 16, 3
    loc = torch.zeros(rows, cols, dtype=torch.int64, device=DEV)
    tok = torch.zeros(rows, cols, dtype=torch.int32, device=DEV)
    acc = torch.zeros(rows, dtype=torch.int32, device=DEV)
    temps, top_ps, min_ps = (torch.zeros(rows, device=DEV) for _ in range(3))
    top_ks = torch.zeros(rows, dtype=torch.int32, device=DEV)
    out = torch.zeros(rows, cols, dtype=torch.int64, device=DEV)

    graph = torch.xpu.XPUGraph()
    with torch.xpu.graph(graph):
        kv_canary_info(buf, loc, tok, acc, 1, temps, top_ps, top_ks, min_ps, out)
    for seed in range(1, 6):
        r = random.Random(seed)
        locs, tokens, t, p, k, m = _info_inputs(r, rows, cols)
        lens = [r.randint(0, cols) for _ in range(rows)]
        loc.copy_(torch.tensor(locs))
        tok.copy_(torch.tensor(tokens, dtype=torch.int32))
        acc.copy_(torch.tensor(lens, dtype=torch.int32))
        temps.copy_(torch.tensor(t))
        top_ps.copy_(torch.tensor(p))
        top_ks.copy_(torch.tensor(k, dtype=torch.int32))
        min_ps.copy_(torch.tensor(m))
        out.fill_(GARBAGE)
        graph.replay()
        torch.xpu.synchronize()
        assert out.tolist() == ref_info(fields, locs, tokens, lens, t, p, k, m)


def test_plan_entries_replays_in_xpu_graph():
    from sgl_kernel import kv_canary_plan_entries

    bs, pool_rows, max_len, capacity = 4, 6, 64, 256
    rp = torch.zeros(bs, dtype=torch.int64, device=DEV)
    prefix = torch.zeros(bs, dtype=torch.int64, device=DEV)
    req_to_token = torch.zeros(pool_rows, max_len, dtype=torch.int32, device=DEV)
    offsets = torch.zeros(bs + 1, dtype=torch.int64, device=DEV)
    enable = torch.ones(1, dtype=torch.int32, device=DEV)
    outs = [torch.zeros(capacity, dtype=torch.int64, device=DEV) for _ in range(4)]

    graph = torch.xpu.XPUGraph()
    with torch.xpu.graph(graph):
        kv_canary_plan_entries(
            rp, prefix, req_to_token, None, offsets, enable, None, None, *outs, 0, 0
        )
    for seed in range(1, 6):
        r = random.Random(seed)
        rp_list = [r.randrange(pool_rows) for _ in range(bs)]
        prefix_list = [r.randint(0, max_len - 1) for _ in range(bs)]
        table = torch.randint(1, 4096, (pool_rows, max_len), dtype=torch.int32)
        o = [0]
        for i in range(bs):
            o.append(o[-1] + (prefix_list[i] if rp_list[i] != 0 else 0))
        rp.copy_(torch.tensor(rp_list))
        prefix.copy_(torch.tensor(prefix_list))
        req_to_token.copy_(table)
        offsets.copy_(torch.tensor(o))
        for t in outs:
            t.fill_(GARBAGE)
        graph.replay()
        torch.xpu.synchronize()
        want = ref_plan_entries(
            rp_list,
            prefix_list,
            table.tolist(),
            None,
            None,
            None,
            o,
            True,
            0,
            0,
            capacity,
        )
        assert [t.tolist() for t in outs] == want
