"""paged_experts_decide / paged_experts_gather against a serial LRU reference in plain Python.

The decide must make exactly the plan of the serial definition (SGLang's CUDA kernels make the same
one), the residency it leaves and the runner inputs it writes; the gather must copy the planned
rows byte for byte and nothing else, also replayed in a graph, where the plan comes from the decide.
"""

import pytest
import torch
from sgl_kernel import paged_experts_decide, paged_experts_gather

DEVICE = "xpu"
I32 = dict(dtype=torch.int32, device=DEVICE)


class LruReference:
    """The residency the decide keeps, one routed entry at a time."""

    def __init__(self, num_experts, slot_expert, slot_lastuse, step):
        self.num_experts = num_experts
        self.slot_expert = list(slot_expert)
        self.slot_lastuse = list(slot_lastuse)
        self.step = step

    def expert_slot(self):
        table = [-1] * self.num_experts
        for s, e in enumerate(self.slot_expert):
            if e >= 0:
                table[e] = s
        return table

    def decide(self, topk, weights):
        now = self.step + 1
        valid = [0 <= e < self.num_experts for e in topk]
        where = self.expert_slot()
        for e, ok in zip(topk, valid):
            if ok and where[e] >= 0:
                self.slot_lastuse[where[e]] = now
        plan = []
        for e, ok in zip(topk, valid):
            if not ok or where[e] >= 0:
                continue
            free = [s for s, u in enumerate(self.slot_lastuse) if u != now]
            victim = min(free, key=lambda s: (self.slot_lastuse[s], s))
            if self.slot_expert[victim] >= 0:
                where[self.slot_expert[victim]] = -1
            self.slot_expert[victim] = e
            self.slot_lastuse[victim] = now
            where[e] = victim
            plan.append((e, victim))
        self.step = now
        run_ids = [where[e] if ok else 0 for e, ok in zip(topk, valid)]
        run_w = [w if ok else 0.0 for w, ok in zip(weights, valid)]
        return plan, run_ids, run_w


class DeviceState:
    """The residency tensors and the decide's outputs on the device."""

    def __init__(self, num_experts, slot_expert, slot_lastuse, step, num_entries):
        num_slots = len(slot_expert)
        self.step = torch.tensor([step], **I32)
        self.slot_expert = torch.tensor(slot_expert, **I32)
        self.expert_slot = torch.tensor(
            LruReference(num_experts, slot_expert, [], 0).expert_slot(), **I32
        )
        self.slot_lastuse = torch.tensor(slot_lastuse, **I32)
        self.src = torch.full((num_slots,), -7, **I32)
        self.dst = torch.full((num_slots,), -7, **I32)
        self.count = torch.zeros(1, **I32)
        self.run_ids = torch.empty(num_entries, **I32)
        self.run_w = torch.empty(num_entries, dtype=torch.float32, device=DEVICE)

    def decide(self, topk, weights):
        paged_experts_decide(
            topk,
            weights,
            self.step,
            self.slot_expert,
            self.expert_slot,
            self.slot_lastuse,
            self.src,
            self.dst,
            self.count,
            self.run_ids,
            self.run_w,
        )

    def plan(self):
        n = self.count.item()
        return list(zip(self.src[:n].tolist(), self.dst[:n].tolist()))


def _check(state, ref, plan, run_ids, run_w, t=0):
    """The device made the reference's plan and left its residency and runner inputs."""
    assert state.plan() == plan, t
    assert state.slot_expert.tolist() == ref.slot_expert, t
    assert state.expert_slot.tolist() == ref.expert_slot(), t
    assert state.slot_lastuse.tolist() == ref.slot_lastuse, t
    assert state.step.item() == ref.step, t
    assert state.run_ids.tolist() == run_ids, t
    assert state.run_w.cpu().tolist() == run_w, t


def _initial_state(num_experts, num_slots, generator, spread):
    """Slots holding distinct experts, a few empty; last uses with ties, up to ``spread`` apart."""
    experts = torch.randperm(num_experts, generator=generator)[:num_slots].tolist()
    for s in range(0, num_slots, 7):
        experts[s] = -1
    lastuse = torch.randint(0, spread + 1, (num_slots,), generator=generator)
    lastuse[: num_slots // 3] = lastuse[: num_slots // 3] // max(spread // 4, 1)
    return experts, lastuse.tolist(), int(lastuse.max()) if num_slots else 0


def _routing(generator, num_entries, num_experts, t):
    """Routed ids with repeats; every few steps some padding, negative or past the experts."""
    topk = torch.randint(0, num_experts, (num_entries,), generator=generator)
    if num_entries and t % 5 == 2:
        topk[0] = -1
        topk[-1] = num_experts + 3
    return topk.to(torch.int32)


@pytest.mark.parametrize(
    "num_experts,num_slots,num_entries",
    [
        (64, 16, 0),
        (64, 16, 1),
        (64, 16, 16),
        (8, 8, 8),
        (100, 37, 23),
        (128, 48, 40),
        (512, 400, 80),
        (1024, 1000, 1000),
        (4096, 2048, 2048),
    ],
)
@pytest.mark.parametrize("spread", [10, 50_000_000])
def test_decide_matches_the_lru_reference(num_experts, num_slots, num_entries, spread):
    """Plan, residency and runner inputs, step after step from one state: sizes below and past one
    sub-group and work-group, repeats, padding, empty slots, ties, last uses 2**25 steps apart.
    """
    generator = torch.Generator().manual_seed(num_experts + num_slots + spread)
    experts, lastuse, step = _initial_state(num_experts, num_slots, generator, spread)
    ref = LruReference(num_experts, experts, lastuse, step)
    state = DeviceState(num_experts, experts, lastuse, step, num_entries)
    paged = 0
    for t in range(12):
        topk = _routing(generator, num_entries, num_experts, t)
        weights = torch.rand(num_entries, generator=generator)
        plan, run_ids, run_w = ref.decide(topk.tolist(), weights.tolist())
        paged += len(plan)
        state.decide(topk.to(DEVICE), weights.to(DEVICE))
        _check(state, ref, plan, run_ids, run_w, t)
    assert paged > 0 or num_entries == 0


def test_decide_on_the_last_step_before_the_counter_wraps():
    """The new step is INT32_MAX: a slot it stamps must not tie with a candidate last used one step
    earlier, or the page-in loses its slot."""
    step = 2**31 - 2
    experts, lastuse = [0, 1], [step, step]
    ref = LruReference(3, experts, lastuse, step)
    state = DeviceState(3, experts, lastuse, step, 2)
    topk, weights = [0, 2], [0.25, 0.75]
    plan, run_ids, run_w = ref.decide(topk, weights)
    assert plan == [(2, 1)] and ref.step == 2**31 - 1
    state.decide(torch.tensor(topk, **I32), torch.tensor(weights, device=DEVICE))
    _check(state, ref, plan, run_ids, run_w)


def _decide_args(num_experts=64, num_slots=16, num_entries=8):
    state = DeviceState(
        num_experts, list(range(num_slots)), [0] * num_slots, 0, num_entries
    )
    topk = torch.zeros(num_entries, **I32)
    weights = torch.ones(num_entries, device=DEVICE)
    return [
        topk,
        weights,
        state.step,
        state.slot_expert,
        state.expert_slot,
        state.slot_lastuse,
        state.src,
        state.dst,
        state.count,
        state.run_ids,
        state.run_w,
    ]


def test_decide_rejects_inputs_outside_its_preconditions():
    with pytest.raises(RuntimeError, match="at most K=16 routed entries"):
        paged_experts_decide(*_decide_args(num_entries=17))
    with pytest.raises(RuntimeError, match="local memory"):
        paged_experts_decide(*_decide_args(num_experts=1 << 20))
    args = _decide_args()
    args[0] = args[0].long()
    with pytest.raises(RuntimeError, match="topk must have dtype"):
        paged_experts_decide(*args)
    args = _decide_args()
    args[6] = torch.zeros(15, **I32)
    with pytest.raises(RuntimeError, match="src must have shape"):
        paged_experts_decide(*args)
    args = _decide_args()
    args[1] = torch.ones(16, device=DEVICE)[::2]
    with pytest.raises(RuntimeError, match="weights must be contiguous"):
        paged_experts_decide(*args)
    args = _decide_args()
    args[4] = args[4].cpu()
    with pytest.raises(RuntimeError, match="expert_slot must be on XPU"):
        paged_experts_decide(*args)
    args = _decide_args()
    args[3] = args[3].view(4, 4)
    with pytest.raises(RuntimeError, match="slot_expert must be a 1D tensor"):
        paged_experts_decide(*args)


def _store(num_experts, row_bytes, generator):
    """A pinned host store of random bytes, ``row_bytes`` per expert."""
    store = torch.empty(num_experts * row_bytes, dtype=torch.uint8, pin_memory=True)
    store.copy_(torch.randint(0, 256, store.shape, generator=generator).to(torch.uint8))
    return store.view(num_experts, row_bytes)


def _int64(address):
    """An address as int64: XPU device addresses sit above 2**63."""
    return address - (1 << 64) if address >= 1 << 63 else address


def _tables(stores, tables, offsets=None):
    """The gather's address and size tables, built once (as SGLang binds them, not per step)."""
    offsets = offsets or [0] * len(tables)
    i64 = dict(dtype=torch.int64, device=DEVICE)
    return (
        torch.tensor([_int64(s.data_ptr()) for s in stores], **i64),
        torch.tensor(
            [_int64(t.data_ptr() + o) for t, o in zip(tables, offsets)], **i64
        ),
        torch.tensor([s.shape[1] for s in stores], **i64),
    )


def _gather(stores, tables, src, dst, count, blocks=256, offsets=None):
    paged_experts_gather(*_tables(stores, tables, offsets), src, dst, count, blocks)


# Row sizes for each copy unit: 16, 8, 4, 2 and 1 bytes.
ROW_BYTES = [16 * 4099, 8 * 513, 4 * 7, 2 * 33, 129]


@pytest.mark.parametrize("blocks", [1, 7, 256, 4096])
def test_gather_copies_the_plan_byte_for_byte(blocks):
    """Every unit width in one launch; the slots outside the plan keep their bytes."""
    generator = torch.Generator().manual_seed(blocks)
    num_experts, num_slots = 20, 8
    stores = [_store(num_experts, b, generator) for b in ROW_BYTES]
    tables = [
        torch.randint(0, 256, (num_slots, b), dtype=torch.uint8, device=DEVICE)
        for b in ROW_BYTES
    ]
    before = [t.cpu() for t in tables]
    plan = [(4, 0), (19, 7), (2, 3)]
    src = torch.tensor([e for e, _ in plan] + [0] * 5, **I32)
    dst = torch.tensor([s for _, s in plan] + [0] * 5, **I32)
    _gather(stores, tables, src, dst, torch.tensor([len(plan)], **I32), blocks)
    into = {s: e for e, s in plan}
    for store, table, old in zip(stores, tables, before):
        got = table.cpu()
        for slot in range(num_slots):
            want = store[into[slot]] if slot in into else old[slot]
            assert torch.equal(got[slot], want), (store.shape, slot)


def test_gather_takes_a_narrower_unit_for_a_misaligned_table():
    """A table address that is not a multiple of the row's unit is copied in narrower units."""
    generator = torch.Generator().manual_seed(1)
    store = _store(6, 64, generator)
    backing = torch.zeros(4 * 64 + 1, dtype=torch.uint8, device=DEVICE)
    src = torch.tensor([5, 1, 0, 0], **I32)
    dst = torch.tensor([2, 0, 0, 0], **I32)
    _gather([store], [backing], src, dst, torch.tensor([2], **I32), offsets=[1])
    got = backing.cpu()[1:].view(4, 64)
    assert torch.equal(got[2], store[5]) and torch.equal(got[0], store[1])
    assert not got[1].any() and not got[3].any() and backing[0].item() == 0


def test_gather_with_an_empty_plan_touches_nothing():
    generator = torch.Generator().manual_seed(2)
    stores = [_store(20, b, generator) for b in ROW_BYTES]
    tables = [torch.zeros(8, b, dtype=torch.uint8, device=DEVICE) for b in ROW_BYTES]
    index = torch.arange(8, **I32)
    _gather(stores, tables, index, index, torch.zeros(1, **I32))
    assert not any(t.any() for t in tables)


def test_gather_rejects_inputs_outside_its_preconditions():
    i64 = dict(dtype=torch.int64, device=DEVICE)
    table = torch.zeros(3, **i64)
    src = torch.zeros(4, **I32)
    count = torch.zeros(1, **I32)
    for blocks in (0, 4097):
        with pytest.raises(RuntimeError, match="blocks out of range"):
            paged_experts_gather(table, table, table, src, src, count, blocks)
    with pytest.raises(RuntimeError, match="gpus must have shape"):
        paged_experts_gather(table, table[:2], table, src, src, count)
    with pytest.raises(RuntimeError, match="src must have dtype"):
        paged_experts_gather(table, table, table, src.long(), src, count)
    with pytest.raises(RuntimeError, match="hosts must be a 1D tensor"):
        paged_experts_gather(table.view(1, 3), table, table, src, src, count)


def test_decide_and_gather_replayed_in_a_graph():
    """Decide and gather captured once and replayed over chained routings, as a decode step runs
    them: the replay must page by the state the previous replay left."""
    num_experts, num_slots, num_entries = 64, 16, 8
    generator = torch.Generator().manual_seed(4)
    store = _store(num_experts, 4 * 1024, generator)
    table = torch.empty(num_slots, 4 * 1024, dtype=torch.uint8, device=DEVICE)
    experts, lastuse = list(range(num_slots)), [0] * num_slots
    state = DeviceState(num_experts, experts, lastuse, 0, num_entries)
    topk = torch.zeros(num_entries, **I32)
    weights = torch.ones(num_entries, device=DEVICE)

    addresses = _tables([store], [table])

    def step():
        state.decide(topk, weights)
        paged_experts_gather(*addresses, state.src, state.dst, state.count)

    step()  # warm up outside the capture, then start over
    torch.xpu.synchronize()
    state = DeviceState(num_experts, experts, lastuse, 0, num_entries)
    table.copy_(store[:num_slots])
    ref = LruReference(num_experts, experts, lastuse, 0)
    graph = torch.xpu.XPUGraph()
    with torch.xpu.graph(graph):
        step()
    paged = 0
    for t in range(30):
        routing = torch.randint(0, num_experts, (num_entries,), generator=generator)
        topk.copy_(routing.to(torch.int32))
        plan, run_ids, _ = ref.decide(routing.tolist(), [1.0] * num_entries)
        paged += len(plan)
        graph.replay()
        torch.xpu.synchronize()
        assert state.plan() == plan, t
        assert state.run_ids.tolist() == run_ids, t
        rows = table.cpu()
        for s, e in enumerate(ref.slot_expert):
            assert torch.equal(rows[s], store[e]), (t, s, e)
    assert paged > 0


def _late(tensor, values, device):
    """Writes ``values`` into ``tensor`` after ~50 ms of work on ``device``'s current stream, so an
    op launched on another device's queue reads it before the write."""
    x = torch.ones(1 << 26, device=device)
    for _ in range(50):
        x.mul_(1.0)
    tensor.copy_(values.to(device) + (x[0] - 1).to(tensor.dtype))


@pytest.mark.skipif(torch.xpu.device_count() < 2, reason="needs two XPU devices")
def test_ops_run_on_the_stream_of_their_inputs_device():
    """Inputs on xpu:1 while xpu:0 is current: each op runs on xpu:1's current stream, after the
    work there that produced its inputs. Inputs on both devices are rejected."""
    num_experts, num_slots, num_entries = 64, 16, 8
    generator = torch.Generator().manual_seed(5)
    experts, lastuse = list(range(num_slots)), [0] * num_slots
    routing = torch.arange(num_slots, num_slots + num_entries, dtype=torch.int32)
    with torch.xpu.device(1):
        state = DeviceState(num_experts, experts, lastuse, 0, num_entries)
        store = _store(num_experts, 4 * 1024, generator)
        table = torch.zeros(num_slots, 4 * 1024, dtype=torch.uint8, device=DEVICE)
        addresses = _tables([store], [table])
        topk = torch.full((num_entries,), -1, **I32)
        weights = torch.ones(num_entries, device=DEVICE)
        torch.xpu.synchronize()
        _late(topk, routing, DEVICE)
    with torch.xpu.device(0):
        state.decide(topk, weights)
    with torch.xpu.device(1):
        count = state.count.clone()
        state.count.zero_()
        _late(state.count, count, DEVICE)
    with torch.xpu.device(0):
        paged_experts_gather(*addresses, state.src, state.dst, state.count)
    for d in range(2):
        torch.xpu.synchronize(d)
    ref = LruReference(num_experts, experts, lastuse, 0)
    plan, run_ids, run_w = ref.decide(routing.tolist(), [1.0] * num_entries)
    assert len(plan) == num_entries
    _check(state, ref, plan, run_ids, run_w)
    rows = table.cpu()
    for e, s in plan:
        assert torch.equal(rows[s], store[e]), (e, s)
    with pytest.raises(RuntimeError, match="every tensor must be on xpu:1"):
        state.decide(topk, weights.to("xpu:0"))
    with pytest.raises(RuntimeError, match="every tensor must be on xpu:1"):
        paged_experts_gather(*addresses, state.src, state.dst, state.count.to("xpu:0"))


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
