"""Benchmark the Qwen4 MoE decode layer kernels (TP2) on two Intel GPUs: device
time per layer launch of each of the four kernels (full-attention and
linear-attention, the one-row kernel and the multi-row kernel), one process per
card, the mailboxes in the plugin's pool as in SGLang.

Each case makes NCP instances of a kernel with distinct random weights (so the
weights stream from memory as in a 40-layer step rather than from L2), captures
ITERS back-to-back launches over the instances in an XPU graph (no host time in
the measurement) and replays it ROUNDS times between XPU events. The inputs are
the tests' synthetic steps (contexts of 2304 to 3328 tokens).

Run (two cards with 32 Xe cores):
  ZE_AFFINITY_MASK=0,1 python benchmark/bench_mono_decode_qwen4.py
  ZE_AFFINITY_MASK=0,1 python benchmark/bench_mono_decode_qwen4.py --rows 1 4 --ncp 4
"""

import argparse
import importlib.util
import os
import sys
import tempfile

import torch
import torch.multiprocessing as mp

TESTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tests")
KERNELS = (("full", "one"), ("full", "many"), ("linear", "one"), ("linear", "many"))


def _tests():
    """The tests' helpers (synthetic weights and steps, the kernel instances),
    loaded by path; the fixtures import their reference by name."""
    sys.path.insert(0, TESTS)
    path = os.path.join(TESTS, "test_mono_decode_qwen4.py")
    spec = importlib.util.spec_from_file_location("test_mono_decode_qwen4", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _worker(rank, path, conn, args):
    import torch.distributed as dist
    from sgl_kernel.monokernel.qwen4 import ops

    t = _tests()
    fx = t.fixtures
    torch.xpu.set_device(rank)
    dev = torch.device("xpu", rank)
    dist.init_process_group(
        "gloo", init_method=f"file://{path}", rank=rank, world_size=2
    )
    group = dist.group.WORLD
    cases = [
        (kind, kernel, rows)
        for kind, kernel in KERNELS
        if kind in args.kinds
        for rows in ([1] if kernel == "one" else [r for r in args.rows if r > 1])
        if rows in args.rows
    ]
    pool = ops.MailboxPool(
        len(cases) * args.ncp, ops.mailbox_stride(), rank, group, dev
    )
    weights = {}  # kind -> NCP weight sets on the device, shared by the cases
    out, made = [], []
    for n, (kind, kernel, rows) in enumerate(cases):
        if kind not in weights:
            make = fx.full_weights if kind == "full" else fx.linear_weights
            weights[kind] = [
                {k: t._to(v, dev) for k, v in make(rank, 100 + c).items()}
                for c in range(args.ncp)
            ]
        step = {k: t._to(v, dev) for k, v in t.make_step(kind, rows, 7)[rank].items()}
        launches = []
        for c in range(args.ncp):
            w = t._kernel_weights(ops, kind, kernel, weights[kind][c], step, dev)
            layer = t._make_layer(
                ops, kind, kernel, w, rank, dev, pool.mailbox(n * args.ncp + c)
            )
            made.append(layer)
            names = ops.FULL_INPUT_NAMES if kind == "full" else ops.LINEAR_INPUT_NAMES
            hidden = step["in.hidden_states"].clone()
            positions = step["in.positions"]
            res = torch.empty(rows, ops.STREAMS, dtype=torch.bfloat16, device=dev)
            if kind == "full":
                layer.bind_caches(
                    [
                        step[x].clone()
                        for x in names[ops.FULL_CACHE_INPUT : ops.FULL_META_INPUT]
                    ]
                )
                meta = [step[x] for x in names[ops.FULL_META_INPUT :]]
                launches.append(
                    lambda l=layer, h=hidden, p=positions, m=meta, o=res: l(h, p, m, o)
                )
            else:
                layer.bind_states(
                    step["cache.conv_state"].clone(), step["cache.ssm_state"].clone()
                )
                si = step["meta.state_idx"]
                launches.append(
                    lambda l=layer, h=hidden, p=positions, s=si, o=res: l(h, p, s, o)
                )

        def run(k):
            for i in range(k):
                launches[i % args.ncp]()

        # both ranks enter the first launch together (the waits have a deadline)
        torch.xpu.synchronize()
        dist.barrier(group)
        run(2 * args.ncp)  # warm-up, eager
        torch.xpu.synchronize()
        graph = torch.xpu.XPUGraph()
        dist.barrier(group)
        with torch.xpu.graph(graph):
            run(args.iters)
        torch.xpu.synchronize()
        times = []
        for _ in range(args.rounds):
            dist.barrier(group)
            e0 = torch.xpu.Event(enable_timing=True)
            e1 = torch.xpu.Event(enable_timing=True)
            e0.record()
            graph.replay()
            e1.record()
            torch.xpu.synchronize()
            times.append(e0.elapsed_time(e1) * 1000.0 / args.iters)
        # a wait that gave up makes the later launches fast: never report that
        for layer in made[-args.ncp :]:
            code = layer.status()[2] if kind == "full" else layer.health()
            if code != 0:
                raise RuntimeError(
                    f"{kind}/{kernel} rows {rows}: a wait gave up (code {code})"
                )
        del graph
        times.sort()
        out.append((kind, kernel, rows, times[len(times) // 2], times[0]))
    conn.send(out)
    conn.close()
    dist.barrier(group)  # no rank frees its mailboxes while the peer may still write
    for layer in made:
        layer.close()
    pool.close()
    dist.destroy_process_group()


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--kinds", nargs="+", choices=["full", "linear"], default=["full", "linear"]
    )
    p.add_argument("--rows", type=int, nargs="+", default=[1, 2, 4, 8])
    p.add_argument("--ncp", type=int, default=4, help="kernel instances (cold weights)")
    p.add_argument("--iters", type=int, default=100)
    p.add_argument("--rounds", type=int, default=5)
    args = p.parse_args()
    ctx = mp.get_context("spawn")
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "mono_qwen4_bench.pg")
        c0, c1 = ctx.Pipe(), ctx.Pipe()
        procs = [
            ctx.Process(target=_worker, args=(r, path, c[1], args))
            for r, c in ((0, c0), (1, c1))
        ]
        for pr in procs:
            pr.start()
        c0[1].close()  # the parent's copies: a worker that dies is an EOF
        c1[1].close()
        try:
            recv_from = _tests().recv_from
            r0, r1 = (recv_from(c[0], pr) for c, pr in ((c0, procs[0]), (c1, procs[1])))
            for pr in procs:
                pr.join(timeout=120)
        finally:  # a failed worker must not leave the other one blocked
            for pr in procs:
                if pr.is_alive():
                    pr.terminate()
                pr.join(timeout=10)
    print(
        f"Qwen4 MoE decode layer, device us per launch "
        f"(median / min of {args.rounds} rounds), rank0 | rank1"
    )
    for a, b in zip(r0, r1):
        kind, kernel, rows, med, mn = a
        print(
            f"{kind:6s} {kernel:4s} rows {rows}: {med:8.1f} / {mn:8.1f} | {b[3]:8.1f} / {b[4]:8.1f}"
        )


if __name__ == "__main__":
    main()
