import numpy as np
import pytest
import torch
from gguf_utils import BLOCK_BYTES, FORMATS, op, random_raw, reference_planes

pytestmark = pytest.mark.skipif(not torch.xpu.is_available(), reason="XPU required")


@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize("n, k", [(1, 256), (3, 768), (16, 2048)])
def test_prepare_matches_block_layout(fmt, n, k):
    raw = random_raw(fmt, n, k, seed=n * 1000 + k)
    planes = op(fmt, "prepare")(torch.from_numpy(raw).to("xpu"))
    torch.xpu.synchronize()
    expected = reference_planes(fmt, raw)
    assert len(planes) == len(expected)
    for actual, want in zip(planes, expected):
        got = actual.cpu().numpy()
        assert got.shape == want.shape and got.dtype == want.dtype
        np.testing.assert_array_equal(got.view(np.uint8), want.view(np.uint8))


@pytest.mark.parametrize("fmt", FORMATS)
def test_prepare_keeps_the_gguf_size(fmt):
    raw = random_raw(fmt, 4, 1024, seed=7)
    planes = op(fmt, "prepare")(torch.from_numpy(raw).to("xpu"))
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
    # The op itself checks the output shapes.
    planes = list(op(fmt, "prepare")(good))
    planes[-1] = planes[-1].to(torch.float32)
    with pytest.raises(RuntimeError):
        getattr(torch.ops.sgl_kernel, f"gguf_{fmt}_prepare")(good, *planes)


@pytest.mark.parametrize("fmt", ["q4_k", "q5_k", "q6_k"])
def test_prepare_rejects_aliased_or_misaligned_outputs(fmt):
    raw = torch.from_numpy(random_raw(fmt, 2, 256, seed=3)).to("xpu")
    prepare = getattr(torch.ops.sgl_kernel, f"gguf_{fmt}_prepare")
    planes = list(op(fmt, "prepare")(raw))
    aliased = list(planes)
    aliased[0] = raw.flatten()[: planes[0].numel()].view(planes[0].shape)
    with pytest.raises(RuntimeError, match="alias"):
        prepare(raw, *aliased)
    if fmt != "q4_k":
        # The high bits are stored as 16-bit (Q5_K) or 32-bit (Q6_K) words.
        high = 2
        flat = torch.empty(planes[high].numel() + 1, dtype=torch.uint8, device="xpu")
        misaligned = list(planes)
        misaligned[high] = flat[1:].view(planes[high].shape)
        with pytest.raises(RuntimeError, match="aligned"):
            prepare(raw, *misaligned)
