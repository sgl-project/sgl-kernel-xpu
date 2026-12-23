import numpy as np
import pytest
import torch
from gguf_utils import (
    BLOCK_BYTES,
    FORMATS,
    at_byte_offset,
    op,
    random_raw,
    reference_planes,
)

pytestmark = pytest.mark.skipif(not torch.xpu.is_available(), reason="XPU required")


# Q8_0 blocks are 32 values, so Q8_0 also runs widths below one 256-value block.
@pytest.mark.parametrize(
    "fmt, n, k",
    [(f, n, k) for f in FORMATS for n, k in [(1, 256), (3, 768), (16, 2048)]]
    + [("q8_0", 1, 32), ("q8_0", 3, 96), ("q8_0", 2, 160)],
)
def test_prepare_matches_block_layout(fmt, n, k):
    raw = random_raw(fmt, n, k, seed=n * 1000 + k)
    weight = op(fmt, "prepare")(torch.from_numpy(raw).to("xpu"))
    torch.xpu.synchronize()
    assert (weight.fmt, weight.n, weight.k) == (fmt, n, k)
    planes = weight.planes
    expected = reference_planes(fmt, raw)
    assert len(planes) == len(expected)
    for actual, want in zip(planes, expected):
        got = actual.cpu().numpy()
        assert got.shape == want.shape and got.dtype == want.dtype
        np.testing.assert_array_equal(got.view(np.uint8), want.view(np.uint8))


# raw has no alignment requirement: the kernels read it byte by byte. raw sits
# between canary bytes, or ends its buffer, so a read outside it changes a plane;
# the second width spans more than one work-group of 256 work-items.
@pytest.mark.parametrize("tail", [64, 0])
@pytest.mark.parametrize("offset", [1, 2, 3, 5, 34])
@pytest.mark.parametrize("wide", [False, True])
@pytest.mark.parametrize("fmt", FORMATS)
def test_prepare_reads_raw_at_any_byte_offset(fmt, wide, offset, tail):
    n, k = (1, 4128 if fmt == "q8_0" else 8448) if wide else (3, 768)
    raw = random_raw(fmt, n, k, seed=offset)
    buffer = torch.full((offset + raw.size + tail,), 0xA5, dtype=torch.uint8)
    buffer[offset : offset + raw.size] = torch.from_numpy(raw).flatten()
    moved = buffer.to("xpu")[offset : offset + raw.size].view(raw.shape)
    planes = op(fmt, "prepare")(moved).planes
    for actual, want in zip(planes, reference_planes(fmt, raw)):
        np.testing.assert_array_equal(
            actual.cpu().numpy().view(np.uint8), want.view(np.uint8)
        )


@pytest.mark.parametrize("fmt", FORMATS)
def test_prepare_keeps_the_gguf_size(fmt):
    raw = random_raw(fmt, 4, 1024, seed=7)
    planes = op(fmt, "prepare")(torch.from_numpy(raw).to("xpu")).planes
    assert sum(p.numel() * p.element_size() for p in planes) == raw.size


@pytest.mark.parametrize("fmt", FORMATS)
def test_prepare_rejects_bad_input(fmt):
    good = torch.zeros((2, BLOCK_BYTES[fmt]), dtype=torch.uint8, device="xpu")
    with pytest.raises(TypeError):
        op(fmt, "prepare")(good.to(torch.int8))
    with pytest.raises(ValueError):
        op(fmt, "prepare")(good[:, :-1])
    with pytest.raises(ValueError):
        op(fmt, "prepare")(good.flatten())
    with pytest.raises(ValueError, match="non-empty"):
        op(fmt, "prepare")(good[:0])
    # The op itself checks the output dtypes and shapes.
    prepare = getattr(torch.ops.sgl_kernel, f"gguf_{fmt}_prepare")
    planes = list(op(fmt, "prepare")(good).planes)
    last = planes[-1]
    with pytest.raises(RuntimeError, match="must be (Byte|Half)"):
        prepare(good, *planes[:-1], last.to(torch.float32))
    wider = torch.empty((2, last.shape[1] + 1), dtype=last.dtype, device="xpu")
    with pytest.raises(RuntimeError, match="shape must be"):
        prepare(good, *planes[:-1], wider)


@pytest.mark.parametrize("fmt", FORMATS)
def test_prepare_op_rejects_bad_raw(fmt):
    # The op checks raw_qweight itself, without the Python wrapper in front.
    raw = torch.from_numpy(random_raw(fmt, 2, 256, seed=3)).to("xpu")
    planes = op(fmt, "prepare")(raw).planes
    prepare = getattr(torch.ops.sgl_kernel, f"gguf_{fmt}_prepare")
    wide = torch.zeros((2, 2 * raw.shape[1]), dtype=torch.uint8, device="xpu")
    for bad, match in [
        (raw.cpu(), "on XPU"),
        (wide[:, ::2], "contiguous"),
        (raw.view(torch.int8), "uint8"),
        (raw.flatten(), "rank-2"),
        (raw[:0], "non-empty"),
        (raw[:, :-1].contiguous(), "multiple of"),
    ]:
        with pytest.raises(RuntimeError, match=match):
            prepare(bad, *planes)


@pytest.mark.parametrize("fmt", FORMATS)
def test_prepare_rejects_an_output_aliasing_raw(fmt):
    raw = torch.from_numpy(random_raw(fmt, 2, 256, seed=3)).to("xpu")
    prepare = getattr(torch.ops.sgl_kernel, f"gguf_{fmt}_prepare")
    planes = list(op(fmt, "prepare")(raw).planes)
    aliased = list(planes)
    nbytes = planes[0].numel() * planes[0].element_size()
    aliased[0] = raw.flatten()[:nbytes].view(planes[0].dtype).view(planes[0].shape)
    with pytest.raises(RuntimeError, match="alias"):
        prepare(raw, *aliased)


@pytest.mark.parametrize("fmt", FORMATS)
def test_prepare_rejects_a_plane_not_aligned_to_64_bytes(fmt):
    raw = torch.from_numpy(random_raw(fmt, 2, 256, seed=3)).to("xpu")
    prepare = getattr(torch.ops.sgl_kernel, f"gguf_{fmt}_prepare")
    planes = list(op(fmt, "prepare")(raw).planes)
    # The same number the readers of the planes check, so what prepare writes can be read.
    for i in range(len(planes)):
        for offset in (planes[i].element_size(), 4, 16, 32, 48):
            moved = list(planes)
            moved[i] = at_byte_offset(planes[i], offset)
            with pytest.raises(RuntimeError, match="64-byte aligned"):
                prepare(raw, *moved)
        prepare(raw, *planes[:i], at_byte_offset(planes[i], 64), *planes[i + 1 :])


@pytest.mark.parametrize("fmt", FORMATS)
def test_prepare_rejects_outputs_aliasing_each_other(fmt):
    raw = torch.from_numpy(random_raw(fmt, 2, 256, seed=3)).to("xpu")
    prepare = getattr(torch.ops.sgl_kernel, f"gguf_{fmt}_prepare")
    planes = list(op(fmt, "prepare")(raw).planes)
    # The first two outputs share a storage.
    storage = torch.zeros(1 << 14, dtype=torch.uint8, device="xpu")
    for i in (0, 1):
        nbytes = planes[i].numel() * planes[i].element_size()
        planes[i] = storage[:nbytes].view(planes[i].dtype).view(planes[i].shape)
    with pytest.raises(RuntimeError, match="alias"):
        prepare(raw, *planes)


@pytest.mark.parametrize("fmt", FORMATS)
def test_prepare_rejects_a_plane_on_another_device_or_not_contiguous(fmt):
    raw = torch.from_numpy(random_raw(fmt, 2, 512, seed=3)).to("xpu")
    prepare = getattr(torch.ops.sgl_kernel, f"gguf_{fmt}_prepare")
    planes = list(op(fmt, "prepare")(raw).planes)
    for i in range(len(planes)):
        moved = list(planes)
        moved[i] = planes[i].cpu()
        with pytest.raises(RuntimeError, match="on XPU"):
            prepare(raw, *moved)
        rows, cols = planes[i].shape
        wide = torch.zeros((rows, 2 * cols), dtype=planes[i].dtype, device="xpu")
        moved[i] = wide[:, ::2]
        with pytest.raises(RuntimeError, match="contiguous"):
            prepare(raw, *moved)


@pytest.mark.skipif(torch.xpu.device_count() < 2, reason="needs two XPU devices")
@pytest.mark.parametrize("fmt", FORMATS)
def test_prepare_rejects_a_plane_on_another_xpu(fmt):
    raw = torch.from_numpy(random_raw(fmt, 2, 256, seed=3)).to("xpu:0")
    planes = list(op(fmt, "prepare")(raw).planes)
    planes[-1] = planes[-1].to("xpu:1")
    prepare = getattr(torch.ops.sgl_kernel, f"gguf_{fmt}_prepare")
    with pytest.raises(RuntimeError, match="same device as raw_qweight"):
        prepare(raw, *planes)
