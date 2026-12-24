"""Checks of the Qwen4 MoE mono decode kernels and their plugin entry.

Layer steps on two cards (TP2, one process per card, the mailboxes through Level
Zero IPC as in SGLang): the QSA full-attention layer and the linear-attention
layer each take one decode step of one row, as one kernel instance each (own
scratch, own mailbox of one pool). The inputs are synthetic
(mono_decode_qwen4_fixtures: seeded random layers at one rank's shapes, caches and
step metadata laid out as SGLang lays them out); rank r takes rank r's shards. The
expected outputs come from the plain-torch CPU reference of the layer step
(mono_decode_qwen4_reference), which sums the two ranks' partial outputs where the
model all-reduces. (The multi-row kernels, 2 to 8 rows, are checked by
test_mono_decode_qwen4_rows.py.) Without two Xe2 GPUs with 32 Xe cores and the
decode ops these checks are skipped.

* the streams the layer writes (``out`` and the residual the kernel leaves in its
  state) are within the gate below of the reference, and so is every cache or state
  row the step writes; every other row of the caches and states is left bitwise
  as it was (except the reserved compressed slot 0 that padding entries of the
  write plan target);
* the two ranks' streams are bitwise equal (the all-reduces add the same two
  partial sums), a launch repeated on the same inputs gives bitwise the same
  result, and no bounded wait expires (fail code 0, health word 0).

The gate. The kernels and the reference round at different points (the order of
the float32 sums, bf16 intermediates, the codes of the dynamic fp8 activations, and
the one-row kernel quantizes the routed experts' down-projection input to fp8),
and a near tie in the router's top-k or the indexer's block top-k would let them
pick differently. The fixtures remove the near ties, so what is left is rounding,
which is small against what the layer adds to its streams. For every row:

* cosine(streams, reference) >= STREAM_COSINE, the spec's ``layer.hidden.cosine``;
* ||streams - reference|| <= CONTRIBUTION_REL * ||reference - input streams||: the
  error is measured against the layer's own contribution, not against the streams
  it is added to (which would hide a wrong contribution). Rounding alone stays
  well below it (about 0.03 to 0.04 between this reference and the model's own
  forward on a real checkpoint's layer, about 0.01 more from the fp8 down input);
* every element within ELEMENT_RMS x rms(reference - input streams) plus two bf16
  steps of the reference value: a wrong head or a wrong slice of the streams shows
  here even when the norm above still passes.

A written cache or state row is within CACHE_REL of the reference row (relative L2):
K and V are stored through the fp4 round trip, where an input that rounds a little
differently can move an element by a whole fp4 step; the indexer keys, the
compressed keys and the states are one rounding step of their inputs; the rope
positions are exact.

The plugin entry's own checks need no card: the spec's max context is a literal
of at least 131072 and no server context length disables the kernels, the env
SGLANG_XPU_MONO_MAX_CONTEXT lowers the runtime's max context and never raises it,
and a step above it is refused (``can_run_graph``), so that the model's own forward
serves it, also where a decode graph would be replayed. Every decoder layer has a
kernel (layer 0 takes the widened embedding and the PLE layer the embedding added to
the streams before its kernel) except a layer whose output is captured; every layer
has a mailbox of its own in the pool.
"""

import ast
import io
import os
import tempfile
import threading
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import mono_decode_qwen4_fixtures as fixtures
import mono_decode_qwen4_reference as reference
import pytest
import torch
import torch.multiprocessing as mp
from mono_decode_utils import recv_from

# the gate of a layer step against the reference (see the module docstring)
STREAM_COSINE = 0.999
CONTRIBUTION_REL = 0.15
ELEMENT_RMS = 2.0
ELEMENT_ULPS = 2
CACHE_REL = {
    "cache.k_cache": 0.15,
    "cache.v_cache": 0.15,
    "cache.qsa_key_state": 0.05,
    "cache.qsa_compressed_k": 0.05,
    "cache.conv_state": 0.05,
    "cache.ssm_state": 0.05,
}
EXACT_CACHES = frozenset({"cache.qsa_rope_position"})
# the compressed slot that padding entries of a write plan target (never read)
RESERVED = {"cache.qsa_compressed_k": 0}
# launches of the same step after the first one
REPEATS = 8
WEIGHT_SEED = 0

# the longest context the kernels are built for, and a lower limit a server may set
SPEC_MAX_CONTEXT = 131072
LOWER_CONTEXT = 33280
# the model: 40 decoder layers, the full-attention layers every fourth one (3, 7, ...,
# 39), the PLE layer at index 1 (ple_layer_ids [2])
MODEL_LAYERS = 40
FULL_ATTENTION_INTERVAL = 4
PLE_LAYER = 1

SPEC_FILE = (
    Path(__file__).resolve().parents[1]
    / "python"
    / "sgl_kernel"
    / "monokernel"
    / "qwen4"
    / "spec.py"
)


def _cards_ok() -> bool:
    try:
        from sgl_kernel.monokernel.qwen4 import ops

        return (
            torch.xpu.is_available()
            and torch.xpu.device_count() >= 2
            and all(ops.is_supported(torch.device("xpu", i)) for i in (0, 1))
        )
    except Exception:
        return False


def _ops_available() -> bool:
    try:
        from sgl_kernel.monokernel.qwen4 import ops

        return ops.is_available()
    except Exception:
        return False


requires_cards = pytest.mark.skipif(
    not _cards_ok(),
    reason="needs two Xe2 GPUs with 32 Xe cores and the decode ops",
)
requires_ops = pytest.mark.skipif(not _ops_available(), reason="needs the decode ops")


# ---- the synthetic cases and their reference -----------------------------------------


@lru_cache(maxsize=None)
def layer_weights(kind):
    """Both ranks' weights of a layer kind (CPU)."""
    make = fixtures.full_weights if kind == "full" else fixtures.linear_weights
    return tuple(make(rank, WEIGHT_SEED) for rank in range(reference.TP))


def make_step(kind, rows, seed, **options):
    """Both ranks' inputs of one step of ``rows`` rows (CPU)."""
    weights = list(layer_weights(kind))
    if kind == "full":
        return fixtures.full_step(rows, seed, weights, **options)
    return fixtures.linear_step(rows, seed, weights)


def reference_step(kind, step_by_rank):
    inputs = fixtures.inputs(list(layer_weights(kind)), step_by_rank)
    if kind == "full":
        return reference.full_layer_step(inputs)
    return reference.linear_layer_step(inputs)


def stream_failures(got, want, before):
    """The rows of ``got`` [rows, STREAMS] outside the gate around ``want``, the
    layer's contribution being ``want - before``."""
    failures = []
    for row in range(want.shape[0]):
        g, w, b = got[row].float(), want[row].float(), before[row].float()
        if not bool(torch.isfinite(g).all()):
            failures.append(f"row {row}: not finite")
            continue
        contribution, err = w - b, g - w
        cosine = float(g.dot(w) / (g.norm() * w.norm()).clamp_min(1e-30))
        rel = float(err.norm() / contribution.norm().clamp_min(1e-30))
        bound = ELEMENT_RMS * contribution.pow(
            2
        ).mean().sqrt() + ELEMENT_ULPS * reference.bf16_ulp(w)
        outside = int((err.abs() > bound).sum())
        if cosine < STREAM_COSINE or rel > CONTRIBUTION_REL or outside:
            failures.append(
                f"row {row}: cosine {cosine:.6f}, contribution error {rel:.4f}, "
                f"{outside} elements outside"
            )
    return failures


def _row_failures(name, slot, got, want):
    if name in EXACT_CACHES:
        return [] if torch.equal(got, want) else [f"{name} slot {slot}: not equal"]
    g, w = got.float(), want.float()
    rel = float((g - w).norm() / w.norm().clamp_min(1e-30))
    if not bool(torch.isfinite(g).all()) or rel > CACHE_REL[name]:
        return [f"{name} slot {slot}: relative error {rel:.4f}"]
    return []


def cache_failures(report, step, want):
    """The caches (or states) of a kernel's ``report`` that changed a row the step
    does not write, or whose written rows are outside the gate around ``want`` (the
    reference's caches of the same rank)."""
    failures = []
    slots = fixtures.written_slots(step)
    for name, idx in slots.items():
        got = report[name]
        allowed = set(idx.tolist())
        if name in RESERVED:
            allowed.add(RESERVED[name])
        stray = sorted(set(got["changed"].tolist()) - allowed)
        if stray:
            failures.append(f"{name}: rows {stray[:8]} changed")
        for i, slot in enumerate(idx.tolist()):
            failures += _row_failures(name, slot, got["written"][i], want[name][slot])
    return failures


def written_by_slot(report, name):
    """{slot: row} of the written rows of one cache in a kernel's ``report``."""
    got = report[name]
    return dict(zip(got["slots"].tolist(), got["written"]))


# ---- two processes, one card each ----------------------------------------------------


def _to(t, dev):
    """``t`` on ``dev`` with the same strides (the fp8 projections stay the
    transposed views the model holds)."""
    held = torch.empty_strided(tuple(t.shape), t.stride(), dtype=t.dtype, device=dev)
    held.copy_(t)
    return held


def _layer_of(tensors):
    """The ``w.`` tensors as the attributes of a layer (w.q_norm.weight ->
    layer.q_norm.weight)."""
    root = SimpleNamespace()
    for name, t in tensors.items():
        if not name.startswith("w."):
            continue
        *path, leaf = name[2:].split(".")
        node = root
        for part in path:
            if not hasattr(node, part):
                setattr(node, part, SimpleNamespace())
            node = getattr(node, part)
        setattr(node, leaf, t)
    return root


def _kernel_weights(ops, kind, kernel, weights, step, dev):
    """The weight list of a launch: the layer's weights with the step's router
    weight; the full-attention kernels take the cos / sin table as the runtime
    hands it (bf16 for the one-row kernel, that table widened to fp32 for the
    multi-row kernel)."""
    held = dict(weights)
    if step is not None:
        held["w.mlp.gate.weight"] = _to(step["w.mlp.gate.weight"], dev)
    if kind == "full":
        narrow = weights["w.rotary_emb.cos_sin_cache"].to(torch.bfloat16)
        held["w.rotary_emb.cos_sin_cache"] = (
            narrow if kernel == "one" else narrow.float()
        )
        return ops.layer_weights(_layer_of(held), ops.FULL_INPUT_NAMES, dev)
    return ops.layer_weights(
        _layer_of(held), ops.LINEAR_INPUT_NAMES, dev, ops.LINEAR_VIEW_WEIGHTS
    )


def _make_layer(ops, kind, kernel, weights, rank, dev, mailbox):
    from sgl_kernel.monokernel.qwen4.linear_decoder_layer import LinearDecoderLayerTP2

    if kind == "full" and kernel == "one":
        return ops.FullLayer(
            weights, dev, rank, mailbox, fixtures.SLOT_WIDTH, fixtures.PAGE_TABLE_WIDTH
        )
    if kind == "full":
        return ops.FullRowsLayer(weights, dev, rank, mailbox, fixtures.PAGE_TABLE_WIDTH)
    if kernel == "one":
        return ops.LinearLayer(weights, dev, mailbox)
    return LinearDecoderLayerTP2(weights, dev, mailbox)


def _changed_rows(before, after):
    n = before.shape[0]
    a = before.reshape(n, -1).view(torch.uint8)
    b = after.reshape(n, -1).view(torch.uint8)
    return torch.nonzero((a != b).any(dim=1)).flatten().cpu()


def _report(names, before, after, step):
    slots = fixtures.written_slots(step)
    return {
        name: {
            "changed": _changed_rows(b, a),
            "slots": slots[name],
            "written": a[slots[name].to(a.device)].cpu(),
        }
        for name, b, a in zip(names, before, after)
    }


def _equal_but_reserved(name, a, b):
    if name in RESERVED:
        keep = torch.ones(a.shape[0], dtype=torch.bool, device=a.device)
        keep[RESERVED[name]] = False
        return torch.equal(a[keep], b[keep])
    return torch.equal(a, b)


def _launch_full(ops, layer, step, dev, group, repeat):
    import torch.distributed as dist

    names = ops.FULL_INPUT_NAMES
    caches_names = names[ops.FULL_CACHE_INPUT : ops.FULL_META_INPUT]
    caches = [_to(step[n], dev) for n in caches_names]
    before = [c.clone() for c in caches]
    meta = [_to(step[n], dev) for n in names[ops.FULL_META_INPUT :]]
    hidden = _to(step["in.hidden_states"], dev)
    positions = _to(step["in.positions"], dev)
    rows = hidden.shape[0]
    out = torch.empty(rows, ops.STREAMS, dtype=torch.bfloat16, device=dev)
    layer.bind_caches(caches)
    torch.xpu.synchronize(dev)
    dist.barrier(group)  # the peer's inputs are in place before the launch
    layer(hidden, positions, meta, out)
    torch.xpu.synchronize(dev)
    res = {
        "out": out.cpu(),
        "state": layer.state[:rows].cpu(),
        "caches": _report(caches_names, before, caches, step),
    }
    if repeat:
        first, after = out.clone(), [c.clone() for c in caches]
        for _ in range(REPEATS):
            layer(hidden, positions, meta, out)
        torch.xpu.synchronize(dev)
        res["repeat_identical"] = bool(torch.equal(out, first)) and all(
            _equal_but_reserved(n, c, a) for n, c, a in zip(caches_names, caches, after)
        )
    res["fail_code"] = int(layer.status()[2])
    return res


def _launch_linear(ops, layer, step, dev, group, repeat):
    import torch.distributed as dist

    names = ("cache.conv_state", "cache.ssm_state")
    states = [_to(step[n], dev) for n in names]
    before = [s.clone() for s in states]
    hidden = _to(step["in.hidden_states"], dev)
    positions = _to(step["in.positions"], dev)
    state_idx = _to(step["meta.state_idx"], dev)
    rows = hidden.shape[0]
    out = torch.empty(rows, ops.STREAMS, dtype=torch.bfloat16, device=dev)
    layer.bind_states(*states)
    torch.xpu.synchronize(dev)
    dist.barrier(group)  # the peer's inputs are in place before the launch
    layer(hidden, positions, state_idx, out)
    torch.xpu.synchronize(dev)
    res = {
        "out": out.cpu(),
        "state": layer.state[:rows].cpu(),
        "caches": _report(names, before, states, step),
    }
    if repeat:
        first = [out.clone(), layer.state[:rows].clone(), *[s.clone() for s in states]]
        same = True
        for _ in range(REPEATS):
            # the states advance with every launch: each repeat starts from the same ones
            for s, b in zip(states, before):
                s.copy_(b)
            layer(hidden, positions, state_idx, out)
            torch.xpu.synchronize(dev)
            now = [out, layer.state[:rows], *states]
            same = same and all(torch.equal(a, b) for a, b in zip(now, first))
        res["repeat_identical"] = same
    res["health"] = int(layer.health())
    return res


KERNELS = (("full", "one"), ("full", "many"), ("linear", "one"), ("linear", "many"))


def _weight_index(ops, kind, name):
    names = ops.FULL_INPUT_NAMES if kind == "full" else ops.LINEAR_INPUT_NAMES
    return [n for n in names if n.startswith("w.")].index(name)


def _launch_refused(ops, layer, step, dev, group, kind, name, old):
    """A launch with the routed expert ``name`` in its [N][K] storage ``old``: the
    message the kernel's entry point refuses it with ("" if it runs)."""
    launch = _launch_full if kind == "full" else _launch_linear
    good = layer.weights
    bad = list(good)
    bad[_weight_index(ops, kind, name)] = _to(old, dev)
    layer.weights = bad
    try:
        launch(ops, layer, step, dev, group, False)
        return {"refused": ""}
    except RuntimeError as e:
        return {"refused": str(e)}
    finally:
        layer.weights = good


def _launch_wrong_dtype(ops, layer, step, dev, group, kind):
    """A launch with the first weight in float64 (no input of the kernels is): the
    message the entry point refuses it with ("" if it runs)."""
    launch = _launch_full if kind == "full" else _launch_linear
    good = layer.weights
    layer.weights = [good[0].to(torch.float64), *good[1:]]
    try:
        launch(ops, layer, step, dev, group, False)
        return {"refused": ""}
    except RuntimeError as e:
        return {"refused": str(e)}
    finally:
        layer.weights = good


# the wait deadline of the fault-injection launches
ALONE_DEADLINE_S = 1.0


def _launch_alone(ops, layer, step, dev, group, kind, rank, alone):
    """Only rank ``alone`` launches the step, so its waits for the peer give up at the
    deadline. The launcher's result: the code its host copy shows (as the fail-stop
    watch reads it, no device sync) and the kernel's own fail word, the watch's
    message, and the seconds from the launch to the watch's stop and to the end of
    the kernel. The instance stays failed (sticky): a job of its own, the last one."""
    import time

    import torch.distributed as dist
    from sgl_kernel.monokernel.qwen4 import runtime

    host = torch.zeros(1, dtype=torch.int32).pin_memory()
    layer.link_fail_host(host, 0, ALONE_DEADLINE_S)
    if rank != alone:
        dist.barrier(group)  # the launcher's barrier before its launch
        return {}
    stopped = {}
    watch = runtime.FailWatch(
        host,
        rank,
        ALONE_DEADLINE_S,
        lambda _: "the layer",
        on_failure=lambda: stopped.setdefault("at", time.monotonic()),
        poll_s=0.01,
    )
    start = time.monotonic()
    try:
        launch = _launch_full if kind == "full" else _launch_linear
        res = launch(ops, layer, step, dev, group, False)
    finally:
        end = time.monotonic()
        # the kernel may end within one poll period of its host store: give the watch
        # a few periods to see it before closing (stop_s still counts from the launch)
        grace = end + 2.0
        while "at" not in stopped and time.monotonic() < grace:
            time.sleep(0.01)
        watch.close()
    return {
        "host": int(host[0]),
        "code": res.get("fail_code", res.get("health", 0)),
        "stop_s": stopped["at"] - start if stopped else -1.0,
        "end_s": end - start,
        "message": watch.message or "",
    }


def _worker(rank, init_path, jobs_path, conn):
    import torch.distributed as dist
    from sgl_kernel.monokernel.qwen4 import ops

    torch.xpu.set_device(rank)
    dev = torch.device("xpu", rank)
    dist.init_process_group(
        "gloo", init_method=f"file://{init_path}", rank=rank, world_size=2
    )
    group = dist.group.WORLD
    jobs = torch.load(jobs_path, weights_only=True)
    kinds = sorted({job["kind"] for job in jobs})
    # the same seeded weights the parent's reference reads, this rank's shards
    weights, held = {}, {}
    for kind in kinds:
        make = fixtures.full_weights if kind == "full" else fixtures.linear_weights
        held[kind] = make(rank, WEIGHT_SEED)  # the [N][K] storage of the routed experts
        weights[kind] = {n: _to(t, dev) for n, t in held[kind].items()}
    # one kernel instance (and one mailbox of the pool) for each kernel the jobs use
    pool = ops.MailboxPool(len(KERNELS), ops.mailbox_stride(), rank, group, dev)
    layers = {}
    for i, (kind, kernel) in enumerate(KERNELS):
        if kind in weights and any(
            job["kind"] == kind and job["kernel"] == kernel for job in jobs
        ):
            w = _kernel_weights(ops, kind, kernel, weights[kind], None, dev)
            layers[kind, kernel] = _make_layer(
                ops, kind, kernel, w, rank, dev, pool.mailbox(i)
            )
    results = []
    for job in jobs:
        step = job.get("step")
        if step is None:  # one row of an earlier job's step
            step = fixtures.row_of(jobs[job["of"]]["step"], job["row"])
        kind, kernel = job["kind"], job["kernel"]
        layer = layers[kind, kernel]
        layer.weights = _kernel_weights(ops, kind, kernel, weights[kind], step, dev)
        if "alone" in job:
            results.append(
                _launch_alone(ops, layer, step, dev, group, kind, rank, job["alone"])
            )
            continue
        if job.get("wrong_dtype"):
            results.append(_launch_wrong_dtype(ops, layer, step, dev, group, kind))
            continue
        if "old_layout" in job:
            name = job["old_layout"]
            results.append(
                _launch_refused(
                    ops, layer, step, dev, group, kind, name, held[kind][name]
                )
            )
            continue
        launch = _launch_full if kind == "full" else _launch_linear
        results.append(launch(ops, layer, step, dev, group, job.get("repeat", False)))
    buf = io.BytesIO()  # bytes: the process may exit before the tensors are
    torch.save(results, buf)  # read back from shared memory
    conn.send(buf.getvalue())
    conn.close()
    dist.barrier(group)  # no rank frees its mailbox while the peer may still write
    for layer in layers.values():
        layer.close()
    pool.close()
    dist.destroy_process_group()


def launch_pair(jobs):
    """Launches ``jobs`` on two cards, one process per rank, and returns the results of
    each rank. A job is ``{"kind": "full" | "linear", "kernel": "one" | "many",
    "step": both ranks' inputs, "repeat": bool}``, or ``{"kind", "kernel", "of": an
    earlier job's index, "row": r}`` for row r of that job's step; either form with
    ``"old_layout": name`` launches with that routed expert in its [N][K] storage,
    with ``"wrong_dtype": True`` with its first weight in float64, with ``"alone": r``
    on rank r only (``_launch_alone``)."""
    ctx = mp.get_context("spawn")
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "mono_qwen4.pg")
        files = []
        for rank in range(reference.TP):
            rank_jobs = [
                {
                    **{k: v for k, v in job.items() if k != "step"},
                    **({"step": job["step"][rank]} if "step" in job else {}),
                }
                for job in jobs
            ]
            files.append(os.path.join(tmp, f"jobs{rank}.pt"))
            torch.save(rank_jobs, files[-1])
        # the two-process harness of test_mono_decode_tp2.py: start, EOF on a dead
        # worker, join, cleanup
        c0, c1 = ctx.Pipe(), ctx.Pipe()
        procs = [
            ctx.Process(target=_worker, args=(0, path, files[0], c0[1])),
            ctx.Process(target=_worker, args=(1, path, files[1], c1[1])),
        ]
        try:
            for p in procs:
                p.start()
            c0[1].close()  # the parent's copies: a worker that dies is an EOF
            c1[1].close()
            r0, r1 = (
                torch.load(io.BytesIO(recv_from(c, p)), weights_only=True)
                for c, p in ((c0[0], procs[0]), (c1[0], procs[1]))
            )
            for p in procs:
                p.join(timeout=300)
                assert p.exitcode == 0
        finally:  # a failed worker must not leave the other one blocked
            for p in procs:
                if p.is_alive():
                    p.terminate()
                p.join(timeout=10)
    return r0, r1


# ---- one-row layer steps ---------------------------------------------------------------

# a full-attention step whose row completes a compression group (the step writes a
# compressed key), one whose row does not, and a linear-attention step
ONE_ROW_CASES = {
    "full_completes_a_group": ("full", 1, 11, {"boundary": [True]}),
    "full_within_a_group": ("full", 1, 12, {"boundary": [False]}),
    "linear": ("linear", 1, 13, {}),
}


@pytest.fixture(scope="module")
def one_row():
    cases = {
        name: make_step(kind, rows, seed, **options)
        for name, (kind, rows, seed, options) in ONE_ROW_CASES.items()
    }
    names = list(cases)
    jobs = [
        {"kind": ONE_ROW_CASES[n][0], "kernel": "one", "step": cases[n], "repeat": True}
        for n in names
    ]
    r0, r1 = launch_pair(jobs)
    return {
        n: {
            "step": cases[n],
            "reference": reference_step(ONE_ROW_CASES[n][0], cases[n]),
            "ranks": (r0[i], r1[i]),
        }
        for i, n in enumerate(names)
    }


@requires_cards
@pytest.mark.parametrize("rank", [0, 1])
@pytest.mark.parametrize("case", list(ONE_ROW_CASES))
def test_a_one_row_layer_step_matches_the_reference(one_row, case, rank):
    c = one_row[case]
    got, want = c["ranks"][rank], c["reference"]
    before = c["step"][rank]["in.hidden_states"]
    failures = stream_failures(got["out"], want["out"], before)
    failures += [
        f"residual {f}"
        for f in stream_failures(got["state"], want["state.residual"], before)
    ]
    failures += cache_failures(got["caches"], c["step"][rank], want["caches"][rank])
    assert not failures, failures


@requires_cards
@pytest.mark.parametrize("case", list(ONE_ROW_CASES))
def test_a_one_row_layer_step_is_bitwise_equal_on_the_two_ranks(one_row, case):
    a, b = one_row[case]["ranks"]
    assert torch.equal(a["out"], b["out"])
    assert torch.equal(a["state"], b["state"])


@requires_cards
@pytest.mark.parametrize("rank", [0, 1])
@pytest.mark.parametrize("case", list(ONE_ROW_CASES))
def test_a_one_row_layer_step_repeats_and_never_times_out(one_row, case, rank):
    r = one_row[case]["ranks"][rank]
    assert r["repeat_identical"]
    assert r.get("fail_code", 0) == 0
    assert r.get("health", 0) == 0


# ---- the routed experts' layout --------------------------------------------------------


@requires_cards
def test_layer_weights_convert_the_routed_experts_to_layout_b_in_place():
    """layer_weights converts the routed experts in place to the Layout-B of
    sgl_kernel.prepare_moe_weights (the storage the Xe2 MoE GEMMs read, so the
    kernels and the standard path share one copy): the same values, and a second
    call leaves the storage as it is."""
    from sgl_kernel.monokernel.qwen4 import ops

    dev = torch.device("xpu", 0)
    w = {n: _to(t, dev) for n, t in fixtures.full_weights(0, WEIGHT_SEED).items()}
    before = [w[n].clone() for n in ops.ROUTED_EXPERTS]
    layer = _layer_of(w)
    got = ops.layer_weights(layer, ops.FULL_INPUT_NAMES, dev)
    experts = [got[_weight_index(ops, "full", n)] for n in ops.ROUTED_EXPERTS]
    for t, old in zip(experts, before):
        e, n, k = old.shape
        assert t.shape == old.shape and t.stride() == (n * k, 1, n)
        assert torch.equal(t.view(torch.uint8).cpu(), old.view(torch.uint8).cpu())
    ptrs = [t.data_ptr() for t in experts]
    again = ops.layer_weights(layer, ops.FULL_INPUT_NAMES, dev)
    assert [
        again[_weight_index(ops, "full", n)].data_ptr() for n in ops.ROUTED_EXPERTS
    ] == ptrs


@requires_cards
def test_every_kernel_refuses_routed_experts_not_in_layout_b():
    """Each of the four kernels' entry points refuses a routed expert in its [N][K]
    storage, naming the conversion, before anything is launched."""
    from sgl_kernel.monokernel.qwen4 import ops

    steps = {
        (kind, kernel): make_step(kind, 1 if kernel == "one" else 2, 31)
        for kind, kernel in KERNELS
    }
    jobs = [
        {"kind": kind, "kernel": kernel, "step": steps[kind, kernel], "old_layout": n}
        for kind, kernel in KERNELS
        for n in ops.ROUTED_EXPERTS
    ]
    for ranks in launch_pair(jobs):
        for job, r in zip(jobs, ranks):
            assert "Layout-B" in r["refused"], (
                job["kind"],
                job["kernel"],
                job["old_layout"],
            )
            assert "prepare_moe_weights" in r["refused"]


@requires_cards
def test_the_full_kernels_refuse_an_input_of_another_dtype():
    """The full-attention kernels' entry points check every input's dtype (the
    multi-row kernel's rope table is fp32, the one-row kernel's bf16)."""
    jobs = [
        {
            "kind": "full",
            "kernel": k,
            "step": make_step("full", 1 if k == "one" else 2, 33),
            "wrong_dtype": True,
        }
        for k in ("one", "many")
    ]
    for ranks in launch_pair(jobs):
        for job, r in zip(jobs, ranks):
            assert "input 0 dtype Double expected" in r["refused"], (job["kernel"], r)


@requires_cards
def test_a_kernel_whose_peer_never_launches_fails_stop_within_the_deadline():
    """Fault injection: rank 0 launches a step of each kernel alone. Its first wait
    for the peer gives up at the deadline and every later wait at once, so the kernel
    ends well before the driver's job timeout (5 s); the code reaches the pinned host
    copy without a device sync and the fail-stop watch stops with an error that
    names the deadline."""
    pytest.importorskip("sglang.kernels.plugin_kernels.xpu.spec")
    jobs = [
        {
            "kind": kind,
            "kernel": kernel,
            "step": make_step(kind, 1 if kernel == "one" else 2, 41),
            "alone": 0,
        }
        for kind, kernel in KERNELS
    ]
    r0, _ = launch_pair(jobs)
    for (kind, kernel), r in zip(KERNELS, r0):
        name = f"{kind}/{kernel}"
        assert r["host"] != 0 and r["host"] == r["code"], (name, r)
        assert 0.0 < r["stop_s"] < 4.0, (name, r)
        assert r["end_s"] < 4.0, (name, r)
        assert "gave up after 1 s" in r["message"], (name, r)


# ---- the plugin entry: no card needed ------------------------------------------------


def _literal_max_context() -> int:
    """MAX_CONTEXT as the spec file writes it (an integer literal, not computed)."""
    for node in ast.parse(SPEC_FILE.read_text()).body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "MAX_CONTEXT" for t in node.targets
        ):
            assert isinstance(node.value, ast.Constant) and isinstance(
                node.value.value, int
            )
            return node.value.value
    raise AssertionError("spec.py has no MAX_CONTEXT")


def test_spec_max_context_is_a_literal_of_at_least_131072():
    assert _literal_max_context() >= SPEC_MAX_CONTEXT
    assert _literal_max_context() >= LOWER_CONTEXT


def test_the_reference_reads_the_spec_literals():
    assert reference.CFG == reference.spec_literal("TEXT_CONFIG")
    assert reference.STREAMS == reference.HC * reference.HIDDEN
    assert (
        reference.BLOCK_TOPK * reference.COMPRESS_RATIO
        == reference.CFG["indexer_budget"]
    )


def test_spec_names_the_two_tp2_xe2_limits():
    pytest.importorskip("sglang.kernels.plugin_kernels.xpu.spec")
    from sgl_kernel.monokernel.qwen4 import spec

    limits = spec.SPEC.devices[spec.ISA]
    assert spec.MAX_CONTEXT == _literal_max_context()
    assert 2 in limits.tp_sizes
    assert 1 in limits.widths
    assert spec.SPEC.requires.attention_backends == frozenset({"qsa"})
    # the gate's cosine is the spec's own bound
    assert spec.SPEC.numerics.bounds["layer.hidden.cosine"] == STREAM_COSINE


def test_server_context_length_above_the_max_does_not_disable_the_kernels():
    pytest.importorskip("sglang.kernels.plugin_kernels.xpu.spec")
    from sgl_kernel.monokernel.qwen4 import spec

    hf_config = SimpleNamespace(
        **spec.TEXT_CONFIG,
        source_model_type="qwen4_moe",
        num_hidden_layers=MODEL_LAYERS,
        rope_theta=spec.ROPE_THETA,
        rope_parameters=None,
        rope_scaling=None,
        dtype="bfloat16",
    )
    cfg = SimpleNamespace(
        context_length=4 * spec.MAX_CONTEXT,
        speculative_algorithm=None,
        dtype="bfloat16",
        kv_cache_dtype="auto",
    )
    assert spec.config_disable_reasons(cfg, hf_config) == []


def test_env_lowers_the_runtime_max_context_and_never_raises_it():
    pytest.importorskip("sglang.kernels.plugin_kernels.xpu.spec")
    from sgl_kernel.monokernel.qwen4 import runtime, spec

    env = runtime.MAX_CONTEXT_ENV
    assert env == "SGLANG_XPU_MONO_MAX_CONTEXT"
    assert runtime.max_context({}) == spec.MAX_CONTEXT
    assert runtime.max_context({env: ""}) == spec.MAX_CONTEXT
    assert runtime.max_context({env: str(LOWER_CONTEXT)}) == LOWER_CONTEXT
    assert runtime.max_context({env: str(spec.MAX_CONTEXT)}) == spec.MAX_CONTEXT
    assert runtime.max_context({env: str(2 * spec.MAX_CONTEXT)}) == spec.MAX_CONTEXT
    for bad in ("many", "0", "-5"):
        with pytest.raises(ValueError):
            runtime.max_context({env: bad})


def test_kernel_shapes_hold_the_longest_context():
    pytest.importorskip("sglang.kernels.plugin_kernels.xpu.spec")
    from sgl_kernel.monokernel.qwen4 import runtime, spec

    # the table stride holds the cached tokens and the one being decoded, and the
    # page table one entry for every full page of them
    assert runtime.SLOT_WIDTH == spec.MAX_CONTEXT + 1
    assert runtime.PAGE_TABLE_WIDTH * runtime.FULL_PAGE >= runtime.SLOT_WIDTH
    assert (runtime.PAGE_TABLE_WIDTH - 1) * runtime.FULL_PAGE < runtime.SLOT_WIDTH


def _step(*, lengths, batch_size=1, decode=True):
    return SimpleNamespace(
        forward_mode=SimpleNamespace(is_decode=lambda: decode),
        batch_size=batch_size,
        seq_lens_cpu=(
            None if lengths is None else torch.tensor(lengths, dtype=torch.int64)
        ),
    )


def _runtime_with_max(limit):
    from sgl_kernel.monokernel.qwen4 import runtime

    mono = object.__new__(runtime.MonoQwen4)  # no model: only the step decision is read
    mono.max_context = limit
    return mono


def test_a_step_above_the_max_context_is_refused_per_step():
    pytest.importorskip("sglang.kernels.plugin_kernels.xpu.spec")
    mono = _runtime_with_max(LOWER_CONTEXT)
    assert mono.can_run_graph(_step(lengths=[1]))
    assert mono.can_run_graph(_step(lengths=[LOWER_CONTEXT]))
    assert not mono.can_run_graph(_step(lengths=[LOWER_CONTEXT + 1]))
    assert not mono.can_run_graph(_step(lengths=[SPEC_MAX_CONTEXT + 1]))
    # the same runtime serves the next, shorter step again
    assert mono.can_run_graph(_step(lengths=[LOWER_CONTEXT]))


def test_a_step_the_kernels_do_not_serve_is_refused():
    pytest.importorskip("sglang.kernels.plugin_kernels.xpu.spec")
    from sgl_kernel.monokernel.qwen4 import spec

    mono = _runtime_with_max(SPEC_MAX_CONTEXT)
    # one row more than the spec's widest
    rows = max(spec.WIDTHS) + 1
    assert not mono.can_run_graph(_step(lengths=[8] * rows, batch_size=rows))
    assert not mono.can_run_graph(_step(lengths=[8], decode=False))


def test_only_a_graph_capture_may_come_without_host_sequence_lengths(monkeypatch):
    """A capture's batch is not a request and has no host sequence lengths; a real
    step without them is refused (its context could not be checked)."""
    pytest.importorskip("sglang.kernels.plugin_kernels.xpu.spec")
    from sglang.srt.model_executor.runner_utils import capture_mode

    mono = _runtime_with_max(SPEC_MAX_CONTEXT)
    monkeypatch.setattr(capture_mode, "is_capture_mode", False)
    assert not mono.can_run_graph(_step(lengths=None))
    monkeypatch.setattr(capture_mode, "is_capture_mode", True)
    assert mono.can_run_graph(_step(lengths=None))


def test_the_fail_watch_stops_on_any_instance_fail_word_and_names_it():
    """The watch polls the host copy of the instances' fail words (as the kernels
    write it, no device sync): any non-zero word stops the server and the error
    names the instance and the code; ``check`` raises in the caller's thread."""
    pytest.importorskip("sglang.kernels.plugin_kernels.xpu.spec")
    from sgl_kernel.monokernel.qwen4 import runtime

    words = torch.zeros(6, dtype=torch.int32)
    stopped = threading.Event()
    watch = runtime.FailWatch(
        words, 1, 2.0, lambda s: f"instance {s}", on_failure=stopped.set, poll_s=0.01
    )
    try:
        watch.check()
        assert not stopped.wait(0.1)
        words[4] = 120
        assert stopped.wait(5.0)
        with pytest.raises(
            RuntimeError, match=r"rank 1: .* after 2 s: instance 4 \(code 120\)"
        ):
            watch.check()
    finally:
        watch.close()


def test_the_graph_choice_asks_the_built_monokernel():
    pytest.importorskip("sglang.kernels.plugin_kernels.xpu.spec")
    binding = pytest.importorskip("sglang.srt.kernel_plugins.amd.binding")
    if not hasattr(binding, "monokernel_can_run_graph"):
        pytest.skip(
            "the installed SGLang binding has no monokernel_can_run_graph "
            "(it comes with SGLang's Qwen4 monokernel support)"
        )
    mono = _runtime_with_max(LOWER_CONTEXT)
    model = torch.nn.Module()
    # a model without a monokernel forward never refuses a graph
    assert binding.monokernel_can_run_graph(model, _step(lengths=[LOWER_CONTEXT + 1]))
    model._monokernel_can_run_step = mono.can_run_step
    assert binding.monokernel_can_run_graph(model, _step(lengths=[LOWER_CONTEXT]))
    assert not binding.monokernel_can_run_graph(
        model, _step(lengths=[LOWER_CONTEXT + 1])
    )


# ---- every decoder layer has a kernel --------------------------------------------------


def _model_layers():
    """The layers of the model by what ``kernel_kinds`` reads of them."""
    full = SimpleNamespace(qkv_proj=None, indexer=None)
    linear = SimpleNamespace(linear_attn=None)
    return [
        full if (i + 1) % FULL_ATTENTION_INTERVAL == 0 else linear
        for i in range(MODEL_LAYERS)
    ]


def test_every_layer_has_a_kernel_but_a_captured_one():
    pytest.importorskip("sglang.kernels.plugin_kernels.xpu.spec")
    from sgl_kernel.monokernel.qwen4 import runtime

    layers = _model_layers()
    kinds = runtime.kernel_kinds(layers)
    assert len(kinds) == MODEL_LAYERS
    assert all(kinds)
    assert kinds[0] == "linear" and kinds[PLE_LAYER] == "linear" and kinds[-1] == "full"
    assert kinds.count("full") == MODEL_LAYERS // FULL_ATTENTION_INTERVAL
    # a layer whose output is captured stays with the model
    layers[2] = SimpleNamespace(linear_attn=None, _is_layer_to_capture=True)
    assert runtime.kernel_kinds(layers)[2] is None


def test_a_model_without_a_kernel_layer_is_a_reason_to_disable(monkeypatch):
    pytest.importorskip("sglang.kernels.plugin_kernels.xpu.spec")
    from sgl_kernel.monokernel.qwen4 import runtime, spec

    monkeypatch.setattr(spec.ops, "is_available", lambda: True)
    monkeypatch.setattr(spec.ops, "is_supported", lambda device: True)
    model = torch.nn.Module()
    model.register_parameter("p", torch.nn.Parameter(torch.zeros(1)))
    captured = [
        SimpleNamespace(linear_attn=None, _is_layer_to_capture=True)
        for _ in range(MODEL_LAYERS)
    ]
    monkeypatch.setattr(runtime, "layer_modules", lambda m: captured)
    reasons = spec.model_disable_reasons(model, None, {})
    assert len(reasons) == 1 and "no decoder layer has a kernel" in reasons[0]


def test_the_mailbox_pool_gives_each_layer_its_own_region():
    pytest.importorskip("sglang.kernels.plugin_kernels.xpu.spec")
    from sgl_kernel.monokernel.qwen4 import ops

    stride = 16384
    pool = object.__new__(ops.MailboxPool)  # no card: only the addresses are read
    pool.count, pool.stride, pool.own, pool.peer = (
        MODEL_LAYERS,
        stride,
        1 << 40,
        1 << 41,
    )
    regions = [pool.mailbox(i) for i in range(MODEL_LAYERS)]
    assert len({own for own, _ in regions}) == MODEL_LAYERS
    assert len({peer for _, peer in regions}) == MODEL_LAYERS
    for i, (own, peer) in enumerate(regions):
        assert own == pool.own + i * stride and peer == pool.peer + i * stride
    for bad in (-1, MODEL_LAYERS):
        with pytest.raises(IndexError):
            pool.mailbox(bad)


@requires_ops
def test_the_input_lists_are_the_kernels_inputs():
    from sgl_kernel.monokernel.qwen4 import ops

    assert len(ops.FULL_INPUT_NAMES) == ops.full_sizes()["num_inputs"]
    assert len(ops.LINEAR_INPUT_NAMES) == ops.linear_sizes()["num_inputs"]
    assert len(ops.FULL_INPUT_NAMES) == ops.full_rows_sizes()["num_inputs"]
    assert ops.mailbox_stride() >= max(
        ops.full_sizes()["mailbox_bytes"],
        ops.linear_sizes()["mailbox_bytes"],
        ops.full_rows_sizes()["mailbox_bytes"],
        ops.linear_rows_sizes()["mailbox_bytes"],
    )


def _input_names(name):
    """A list of input names of ops.py, read without importing it."""
    source = (SPEC_FILE.parent / "ops.py").read_text()
    for node in ast.parse(source).body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == name for t in node.targets
        ):
            return ast.literal_eval(node.value)
    raise AssertionError(f"ops.py has no {name}")


@pytest.mark.parametrize("kind", ["full", "linear"])
def test_the_synthetic_inputs_are_the_kernels_inputs(kind):
    names = _input_names("FULL_INPUT_NAMES" if kind == "full" else "LINEAR_INPUT_NAMES")
    step = make_step(kind, 2, 1)
    for inputs in fixtures.inputs(list(layer_weights(kind)), step):
        assert set(inputs) == set(names)
        # the fp8 projections are the transposed views the model holds, everything
        # else is contiguous
        for name in names:
            t = inputs[name]
            if t.dtype == torch.float8_e4m3fn and t.dim() == 2:
                assert t.t().is_contiguous(), name
            else:
                assert t.is_contiguous(), name


def test_layer_0_takes_the_widened_embedding_and_the_ple_layer_the_added_embedding(
    monkeypatch,
):
    pytest.importorskip("sglang.kernels.plugin_kernels.xpu.spec")
    residual_batch = pytest.importorskip(
        "sglang.srt.layers.layer_boundary.residual.batch"
    )
    from sgl_kernel.monokernel.qwen4 import ops, runtime

    seen = {}

    def add_ple(streams):
        # the model's own _add_ple_embedding reads the batch the layer holds for the call
        seen["held"] = (ple_layer._ple_forward_batch, ple_layer._ple_batch)
        return streams + 1

    def widen(embedding):
        return torch.cat([embedding for _ in range(4)], dim=-1)

    first = SimpleNamespace(ple=None, _widen_streams=widen)
    ple_layer = SimpleNamespace(
        ple=object(),
        _ple_forward_batch=None,
        _ple_batch=None,
        _add_ple_embedding=add_ple,
    )
    mono = object.__new__(runtime.MonoQwen4)
    mono.layers = [first, ple_layer]
    monkeypatch.setattr(residual_batch, "complete_output", lambda hidden, batch: hidden)
    embedding = torch.arange(ops.STREAMS // 4, dtype=torch.float32).view(1, -1)

    streams = mono._kernel_input(0, embedding, "forward batch", "ple batch")
    assert streams.shape == (1, ops.STREAMS)
    assert torch.equal(streams, torch.cat([embedding] * 4, dim=-1))
    assert "held" not in seen  # layer 0 has no PLE embedding

    after = mono._kernel_input(PLE_LAYER, streams, "forward batch", "ple batch")
    assert torch.equal(after, streams + 1)
    assert seen["held"] == ("forward batch", "ple batch")
    assert ple_layer._ple_forward_batch is None and ple_layer._ple_batch is None
