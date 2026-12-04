import pytest
import torch
from gguf_utils import FORMATS, op, prepare, random_raw, reference_weight, split_k

pytestmark = pytest.mark.skipif(not torch.xpu.is_available(), reason="XPU required")


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize("n, k", [(1, 256), (5, 1024), (64, 2048)])
def test_dequantize_matches_reference(fmt, dtype, n, k):
    raw = random_raw(fmt, n, k, seed=n + k)
    actual = op(fmt, "dequantize")(*prepare(fmt, raw), dtype=dtype)
    torch.xpu.synchronize()
    # Bit-exact: every product of the decode has at most 24 significant bits (e.g.
    # Q6_K: fp16 d * int8 scale * 6-bit code), so it is exact in fp32 whether or
    # not it is fused, and the only roundings are the Q4_K/Q5_K subtraction and
    # the cast to dtype, the same as the reference's.
    expected = reference_weight(fmt, raw).to(dtype)
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize("slices", [2, 4])
def test_dequantize_split_k_matches_plain(fmt, slices, dtype):
    raw = random_raw(fmt, 12, 2048, seed=slices)
    planes = prepare(fmt, raw)
    plain = op(fmt, "dequantize")(*planes, dtype=dtype)
    sliced = op(fmt, "dequantize")(*(split_k(p, slices) for p in planes), dtype=dtype)
    torch.testing.assert_close(sliced, plain, rtol=0, atol=0)


@pytest.mark.parametrize("fmt", FORMATS)
def test_dequantize_rejects_bad_input(fmt):
    planes = prepare(fmt, random_raw(fmt, 4, 512, seed=1))
    out = torch.empty((4, 512), dtype=torch.float16, device="xpu")
    dequantize = getattr(torch.ops.sgl_kernel, f"gguf_{fmt}_dequantize")
    with pytest.raises(RuntimeError):
        dequantize(out.float(), *planes)  # output dtype
    with pytest.raises(RuntimeError):
        dequantize(out[:, :256], *planes)  # K does not match the planes
    with pytest.raises(RuntimeError):
        dequantize(out, *planes[:-1], planes[-1].float())  # plane dtype
