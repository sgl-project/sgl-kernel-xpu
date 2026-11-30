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


@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize("n, k", [(1, 256), (3, 768), (16, 2048)])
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
    # The op itself checks the output shapes.
    planes = list(op(fmt, "prepare")(good).planes)
    planes[-1] = planes[-1].to(torch.float32)
    with pytest.raises(RuntimeError):
        getattr(torch.ops.sgl_kernel, f"gguf_{fmt}_prepare")(good, *planes)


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
