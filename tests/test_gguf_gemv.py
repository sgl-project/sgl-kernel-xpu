import pytest
import torch
from gguf_utils import (
    FORMATS,
    assert_matmul_close,
    op,
    prepare,
    random_raw,
    reference_weight,
    split_k,
)

pytestmark = [
    pytest.mark.skipif(not torch.xpu.is_available(), reason="XPU required"),
    pytest.mark.arch("xe20"),
]


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize("n, k", [(1, 256), (70, 1280), (64, 4096)])
def test_gemv_matches_reference(fmt, dtype, n, k):
    raw = random_raw(fmt, n, k, seed=3 * n + k)
    weight = reference_weight(fmt, raw)
    x = torch.randn((1, k), dtype=dtype, generator=torch.Generator().manual_seed(k))
    actual = op(fmt, "gemv")(x.to("xpu"), *prepare(fmt, raw))
    torch.xpu.synchronize()
    assert_matmul_close(actual.cpu(), x, weight)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize("slices", [2, 5])
def test_gemv_split_k_matches_plain(fmt, slices, dtype):
    raw = random_raw(fmt, 48, 2560, seed=slices)
    planes = prepare(fmt, raw)
    x = torch.randn((1, 2560), dtype=dtype, device="xpu")
    plain = op(fmt, "gemv")(x, *planes)
    sliced = op(fmt, "gemv")(x, *(split_k(p, slices) for p in planes))
    torch.testing.assert_close(sliced, plain, rtol=0, atol=0)


@pytest.mark.parametrize("fmt", FORMATS)
def test_gemv_rejects_bad_input(fmt):
    planes = prepare(fmt, random_raw(fmt, 8, 512, seed=2))
    gemv = getattr(torch.ops.sgl_kernel, f"gguf_{fmt}_gemv")
    x = torch.zeros((1, 512), dtype=torch.float16, device="xpu")
    out = torch.empty((1, 8), dtype=torch.float16, device="xpu")
    with pytest.raises(ValueError):
        op(fmt, "gemv")(
            torch.zeros((2, 512), dtype=torch.float16, device="xpu"), *planes
        )
    with pytest.raises(RuntimeError):
        gemv(
            torch.empty((2, 8), dtype=torch.float16, device="xpu"),
            torch.zeros((2, 512), dtype=torch.float16, device="xpu"),
            *planes,
        )
    with pytest.raises(RuntimeError):
        gemv(out, x[:, :256], *planes)  # K does not match the planes
    with pytest.raises(RuntimeError):
        gemv(out, x.float(), *planes)  # input dtype
    with pytest.raises(RuntimeError):
        gemv(out, x, *planes[:-1], planes[-1].float())  # plane dtype
