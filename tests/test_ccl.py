import importlib.util
import multiprocessing as mp
import socket
import sys

import pytest
import torch
import torch.distributed as dist

_MIN_BYTES = 1 << 20
_HAS_DEEPSYMM = importlib.util.find_spec("deep_symm") is not None


def _open_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _rank_input(rank: int, numel: int, dtype: torch.dtype, device) -> torch.Tensor:
    # Small integers sum exactly in every supported dtype.
    generator = torch.Generator().manual_seed(1234 + rank)
    values = torch.randint(-8, 8, (numel,), generator=generator)
    return values.to(device=device, dtype=dtype)


def _worker(world_size: int, rank: int, port: int, mode, cases) -> None:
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
        ccl.set_deepsymm(mode, min_bytes=_MIN_BYTES)
        assert ccl.deepsymm_available() == (mode is not False and _HAS_DEEPSYMM)
        for numel, dtype, expect_deepsymm in cases:
            x = _rank_input(rank, numel, dtype, device)
            expected = sum(
                _rank_input(r, numel, dtype, device) for r in range(world_size)
            )
            assert ccl.uses_deepsymm(x) == expect_deepsymm, (numel, dtype)
            out = ccl.all_reduce(x)
            assert out is x
            torch.testing.assert_close(x, expected, rtol=0, atol=0)
        _check_graph_capture(ccl, world_size, mode, device)
    finally:
        dist.barrier()
        dist.destroy_process_group()


def _check_graph_capture(ccl, world_size: int, mode, device) -> None:
    # A DeepSymm-eligible tensor captured into an XPU graph must use XCCL, and
    # every replay must reduce the current input.
    x = torch.ones(_MIN_BYTES, dtype=torch.bfloat16, device=device)
    assert ccl.uses_deepsymm(x) == (mode is None and _HAS_DEEPSYMM)
    stream = torch.xpu.Stream()
    with torch.xpu.stream(stream):
        ccl.all_reduce(x)
    torch.xpu.synchronize()
    graph = torch.xpu.XPUGraph()
    with torch.xpu.graph(graph, stream=stream):
        captured_uses_deepsymm = ccl.uses_deepsymm(x)
        ccl.all_reduce(x)
    assert not captured_uses_deepsymm
    for value in range(1, 4):
        x.fill_(value)
        graph.replay()
        torch.xpu.synchronize()
        torch.testing.assert_close(
            x, torch.full_like(x, value * world_size), rtol=0, atol=0
        )


def _run(world_size: int, mode, cases) -> None:
    ctx = mp.get_context("spawn")
    port = _open_port()
    procs = [
        ctx.Process(target=_worker, args=(world_size, rank, port, mode, cases))
        for rank in range(world_size)
    ]
    for proc in procs:
        proc.start()
    for proc in procs:
        proc.join()
    assert all(proc.exitcode == 0 for proc in procs), [p.exitcode for p in procs]


def _world_sizes():
    count = torch.xpu.device_count() if torch.xpu.is_available() else 0
    return [n for n in (2, 4) if n <= count]


_DTYPES = (torch.bfloat16, torch.float16, torch.float32)


@pytest.mark.parametrize(
    "world_size",
    _world_sizes() or [pytest.param(2, marks=pytest.mark.skip(reason="needs 2 XPUs"))],
)
@pytest.mark.parametrize("mode", [None, False])
def test_all_reduce(world_size, mode):
    use_deepsymm = mode is None and _HAS_DEEPSYMM
    cases = []
    for dtype in _DTYPES:
        itemsize = torch.empty((), dtype=dtype).element_size()
        threshold = _MIN_BYTES // itemsize
        # Below the threshold, and a numel the ring cannot split, stay on XCCL.
        cases.append((world_size * 64, dtype, False))
        cases.append((threshold + 1, dtype, False))
        # Exactly at the threshold (routing is inclusive) and well above it.
        cases.append((threshold, dtype, use_deepsymm))
        cases.append((threshold * 2, dtype, use_deepsymm))
    _run(world_size, mode, cases)


def test_deepsymm_missing(monkeypatch):
    from sgl_kernel import ccl

    # A None entry makes `import deep_symm...` raise ImportError.
    monkeypatch.setitem(sys.modules, "deep_symm", None)
    monkeypatch.setitem(sys.modules, "deep_symm.collectives", None)
    try:
        # Required: every call keeps failing; none falls back to XCCL.
        ccl.set_deepsymm(True)
        for _ in range(2):
            with pytest.raises(ImportError, match="USE_DEEPSYMM=1"):
                ccl.deepsymm_available()
        # Auto: falls back to XCCL.
        ccl.set_deepsymm(None)
        assert not ccl.deepsymm_available()
    finally:
        ccl.set_deepsymm(None)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
