# SPDX-License-Identifier: Apache-2.0
"""Measure per-layer device time of the MiniCPM5 native decode op.

Run with one XPU, or use torchrun --standalone --nproc-per-node=2 with two
XPUs. The test fixtures use synthetic BF16/FP8 inputs. A graph streams
distinct layer weights and one event pair measures its replay time.
"""

import argparse
import os
import statistics
import sys
from pathlib import Path

import torch
import torch.distributed as dist
from sgl_kernel import minicpm5_decode as mono


def measure(args, tp, rank, dense, rows):
    # Reuse the checkpoint-free inputs from the native decode tests.
    from decode_inputs import DecodeInputs, set_long_shared_history

    data = [
        DecodeInputs(
            tp,
            rank,
            dense=dense,
            channelwise=True,
            rows=rows,
            verify=args.verify_context is not None,
            shard_rank=tp * i + rank,
        )
        for i in range(args.copies)
    ]
    if args.verify_context is not None:
        for layer in data:
            set_long_shared_history(layer, args.verify_context)
    tables = [mono.LayerTable([layer.weights], [dense], tp) for layer in data]
    workspaces = [
        mono.Workspace(
            device=layer.device,
            dtype=layer.dtype,
            layers=1,
            tp=tp,
            group=dist.group.WORLD if tp == 2 else None,
            groups=args.groups,
        )
        for layer in data
    ]
    torch.xpu.synchronize()
    if tp == 2:
        dist.barrier()
    graph = torch.xpu.XPUGraph()
    outputs = []
    with torch.xpu.graph(graph):
        for layer, workspace, table in zip(data, workspaces, tables, strict=True):
            outputs.extend(layer.step(workspace, table))
    for _ in range(10):
        graph.replay()
    torch.xpu.synchronize()
    samples = []
    start = torch.xpu.Event(enable_timing=True)
    stop = torch.xpu.Event(enable_timing=True)
    for _ in range(5):
        if tp == 2:
            dist.barrier()
        start.record()
        for _ in range(args.replays):
            graph.replay()
        stop.record()
        stop.synchronize()
        layer_us = start.elapsed_time(stop) * 1000 / (args.replays * args.copies)
        if tp == 2:
            value = torch.tensor(layer_us, dtype=torch.float64)
            dist.all_reduce(value, op=dist.ReduceOp.MAX)
            layer_us = value.item()
        samples.append(layer_us)
    for workspace in workspaces:
        workspace.check_health()
    if not all(torch.isfinite(output).all().item() for output in outputs):
        raise RuntimeError("MiniCPM5 benchmark produced non-finite outputs")
    return statistics.median(samples)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--rows", nargs="+", type=int, choices=range(1, 9), default=(1, 2, 4, 8)
    )
    parser.add_argument("--groups", type=int, choices=(20, 32))
    parser.add_argument("--copies", type=int, default=4)
    parser.add_argument("--replays", type=int, default=20)
    parser.add_argument(
        "--verify-context", type=int, help="Length of the shared prefix"
    )
    args = parser.parse_args()
    if args.copies < 1 or args.replays < 1:
        parser.error("--copies and --replays must be positive")
    if (
        args.verify_context is not None
        and not 0 <= args.verify_context <= 512 * 1024 - max(args.rows)
    ):
        parser.error("--verify-context plus the widest query must fit in 512K tokens")

    tp = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("LOCAL_RANK", "0"))
    if tp not in (1, 2):
        parser.error("use one process or torchrun with two processes on one host")
    if not torch.xpu.is_available() or not mono.is_available():
        parser.error("requires an Xe2 XPU and USE_MONO_DECODE=ON")
    device = torch.device("xpu", rank)
    torch.xpu.set_device(device)
    groups = mono.work_groups(device)
    if groups == 0 or (args.groups is not None and groups < args.groups):
        parser.error("the selected device does not support the requested Xe2 grid")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests" / "minicpm5"))
    if tp == 2:
        dist.init_process_group("gloo")
    try:
        for dense in (True, False):
            for rows in args.rows:
                result = measure(args, tp, rank, dense, rows)
                if rank == 0:
                    kind = "dense" if dense else "moe"
                    mode = "decode" if args.verify_context is None else "verify"
                    context = (
                        ""
                        if args.verify_context is None
                        else f" context={args.verify_context}"
                    )
                    print(
                        f"TP{tp} {args.groups or groups}-WG {kind} {mode} "
                        f"rows={rows}{context}: {result:.2f} us/layer"
                    )
    finally:
        if tp == 2:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
