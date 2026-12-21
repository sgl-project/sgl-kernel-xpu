import importlib.util
import multiprocessing as mp
import os
import socket
import sys

import pytest
import torch
import torch.distributed as dist

_HAS_DEEPSYMM = importlib.util.find_spec("deep_symm") is not None


def _rs_supported() -> bool:
    from sgl_kernel import ccl

    return ccl.push_reduce_scatter_supported()


_RS_SUPPORTED = _HAS_DEEPSYMM and _rs_supported()

# oneCCL opens the cards through /dev/dri/by-path, which `docker run --device
# /dev/dri` does not create; without it XCCL cannot start a process group.
_needs_xccl = pytest.mark.skipif(
    not os.path.isdir("/dev/dri/by-path"),
    reason="XCCL needs /dev/dri/by-path (mount -v /dev/dri/by-path:/dev/dri/by-path)",
)


def _open_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _rank_input(rank: int, numel: int, dtype: torch.dtype, device) -> torch.Tensor:
    # Small integers sum exactly in every supported dtype.
    generator = torch.Generator().manual_seed(1234 + rank)
    values = torch.randint(-8, 8, (numel,), generator=generator)
    return values.to(device=device, dtype=dtype)


def _world_sizes():
    count = torch.xpu.device_count() if torch.xpu.is_available() else 0
    return [n for n in (2, 4) if n <= count]


@pytest.mark.skipif(not torch.xpu.is_available(), reason="needs an XPU")
def test_push_reduce_scatter_rejects_mismatched_output(monkeypatch):
    """An output on another device or in another dtype stays on XCCL."""
    from sgl_kernel import ccl

    monkeypatch.setattr(ccl, "_use_rs", True)
    monkeypatch.setattr(ccl.dist, "get_world_size", lambda group=None: 2)
    x = torch.zeros(4, 128, dtype=torch.bfloat16, device="xpu")
    other_dtype = torch.empty(2, 128, dtype=torch.float16, device="xpu")
    on_cpu = torch.empty(2, 128, dtype=torch.bfloat16)
    assert not ccl.uses_push_reduce_scatter(other_dtype, x)
    assert not ccl.uses_push_reduce_scatter(on_cpu, x)


def _rs_worker(world_size: int, rank: int, port: int, enabled: bool) -> None:
    from sgl_kernel import ccl

    device = torch.device("xpu", rank)
    torch.xpu.set_device(device)
    dist.init_process_group(
        backend=dist.get_default_backend_for_device(device),
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world_size,
    )
    try:
        ccl.set_push_reduce_scatter(enabled)
        for rows, cols, dtype in [
            (world_size * 8, 256, torch.bfloat16),
            (world_size * 3, 96, torch.float32),
        ]:
            x = _rank_input(rank, rows * cols, dtype, device).view(rows, cols)
            expected = sum(
                _rank_input(r, rows * cols, dtype, device) for r in range(world_size)
            ).view(world_size, rows // world_size, cols)[rank]
            out = torch.empty(rows // world_size, cols, dtype=dtype, device=device)
            assert ccl.uses_push_reduce_scatter(out, x) == enabled
            assert ccl.reduce_scatter(out, x) is out
            torch.testing.assert_close(out, expected, rtol=0, atol=0)
        # Rows that do not split evenly stay on XCCL's path checks.
        odd = torch.empty(world_size * 2 + 1, 8, dtype=torch.bfloat16, device=device)
        assert not ccl.uses_push_reduce_scatter(odd[:1], odd)
    finally:
        dist.barrier()
        dist.destroy_process_group()


@_needs_xccl
@pytest.mark.parametrize(
    "world_size",
    _world_sizes() or [pytest.param(2, marks=pytest.mark.skip(reason="needs 2 XPUs"))],
)
@pytest.mark.parametrize(
    "enabled",
    [
        False,
        pytest.param(
            True,
            marks=pytest.mark.skipif(
                not _RS_SUPPORTED,
                reason="DeepSymm symmetric memory needs deep_symm and a SYS_PTRACE "
                "container",
            ),
        ),
    ],
)
def test_reduce_scatter(world_size, enabled):
    """reduce_scatter equals the summed rows of this rank's block, on XCCL and on
    DeepSymm's push reduce-scatter (set_push_reduce_scatter)."""
    ctx = mp.get_context("spawn")
    port = _open_port()
    procs = [
        ctx.Process(target=_rs_worker, args=(world_size, rank, port, enabled))
        for rank in range(world_size)
    ]
    for proc in procs:
        proc.start()
    for proc in procs:
        proc.join()
    assert all(proc.exitcode == 0 for proc in procs), [p.exitcode for p in procs]


def _rs_fp8_worker(world_size: int, rank: int, port: int) -> None:
    from sgl_kernel import ccl
    from sgl_kernel.fp8_reduce_scatter import (
        dequant_sum,
        fp8_push_reduce_scatter_quantized,
        quantize_blocks,
    )

    device = torch.device("xpu", rank)
    torch.xpu.set_device(device)
    dist.init_process_group(
        backend=dist.get_default_backend_for_device(device),
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world_size,
    )
    try:
        ccl.set_push_reduce_scatter(True, fp8=True)
        rows, cols = 8, 256
        # New data every call: the peer slots and scales of the reused workspace
        # must be the current call's.
        for it in range(3):
            xs = [
                _rank_input(
                    r + 16 * it, world_size * rows * cols, torch.bfloat16, device
                )
                .view(world_size * rows, cols)
                .mul_(it + 1)
                for r in range(world_size)
            ]
            blocks = [quantize_blocks(x) for x in xs]
            # Independent of the transport: every source's block for this rank,
            # quantized here and summed by the same dequant kernel.
            q = torch.stack([b[0].view(world_size, rows, cols)[rank] for b in blocks])
            s = torch.stack(
                [b[1].view(world_size, rows, cols // 128)[rank] for b in blocks]
            )
            own = xs[rank].view(world_size, rows, cols)[rank]
            expected = dequant_sum(own, q, s, rank, torch.empty_like(own))
            # Each source's e4m3 block is within half an e4m3 ulp (3 mantissa
            # bits, subnormal step 2^-9 of the scale) of its bf16 rows.
            for src in range(world_size):
                if src == rank:
                    continue
                scale = s[src].repeat_interleave(128, dim=1)
                ref = xs[src].view(world_size, rows, cols)[rank].float()
                err = (q[src].float() * scale - ref).abs()
                assert (err <= ref.abs() / 16 + scale / 2**9).all(), err.max()

            out = torch.empty_like(own)
            assert ccl.uses_push_reduce_scatter(out, xs[rank])
            assert ccl.reduce_scatter(out, xs[rank]) is out
            torch.testing.assert_close(out, expected, rtol=0, atol=0)
            # Rows already in e4m3 blocks (as the MoE combine writes them).
            pre = torch.empty_like(own)
            fp8_push_reduce_scatter_quantized(
                blocks[rank][0], blocks[rank][1], own, dist.group.WORLD, pre
            )
            torch.testing.assert_close(pre, expected, rtol=0, atol=0)
    finally:
        ccl.set_push_reduce_scatter(False, fp8=False)
        dist.barrier()
        dist.destroy_process_group()


@_needs_xccl
@pytest.mark.skipif(
    not _RS_SUPPORTED,
    reason="DeepSymm symmetric memory needs deep_symm and a SYS_PTRACE container",
)
@pytest.mark.parametrize(
    "world_size",
    _world_sizes() or [pytest.param(2, marks=pytest.mark.skip(reason="needs 2 XPUs"))],
)
def test_reduce_scatter_fp8(world_size):
    """The FP8 push reduce-scatter, plain and prequantized, gives every rank the
    dequantized sum of the other ranks' e4m3 blocks plus its own rows."""
    ctx = mp.get_context("spawn")
    port = _open_port()
    procs = [
        ctx.Process(target=_rs_fp8_worker, args=(world_size, rank, port))
        for rank in range(world_size)
    ]
    for proc in procs:
        proc.start()
    for proc in procs:
        proc.join()
    assert all(proc.exitcode == 0 for proc in procs), [p.exitcode for p in procs]


def test_reduce_scatter_supported(monkeypatch):
    from sgl_kernel import ccl

    # Off until a framework turns it on.
    assert not ccl._use_rs and not ccl._use_rs_fp8
    monkeypatch.setattr(ccl, "_has_cap_sys_ptrace", lambda: False)
    assert not ccl.push_reduce_scatter_supported()
    monkeypatch.setattr(ccl, "_has_cap_sys_ptrace", lambda: True)
    monkeypatch.setitem(sys.modules, "deep_symm", None)
    monkeypatch.setitem(sys.modules, "deep_symm.collectives", None)
    assert not ccl.push_reduce_scatter_supported()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
