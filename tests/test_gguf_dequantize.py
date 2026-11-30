import pytest
import torch
from gguf_utils import (
    FORMATS,
    at_byte_offset,
    op,
    prepare,
    random_raw,
    reference_weight,
    split_k,
)

pytestmark = pytest.mark.skipif(not torch.xpu.is_available(), reason="XPU required")


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize("n, k", [(1, 256), (5, 1024), (64, 2048)])
def test_dequantize_matches_reference(fmt, dtype, n, k):
    raw = random_raw(fmt, n, k, seed=n + k)
    actual = op(fmt, "dequantize")(prepare(fmt, raw), dtype=dtype)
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
    weight = prepare(fmt, raw)
    plain = op(fmt, "dequantize")(weight, dtype=dtype)
    split = weight._replace(planes=tuple(split_k(p, slices) for p in weight.planes))
    sliced = op(fmt, "dequantize")(split, dtype=dtype)
    torch.testing.assert_close(sliced, plain, rtol=0, atol=0)


@pytest.mark.parametrize("fmt", FORMATS)
def test_dequantize_requires_the_output_dtype(fmt):
    weight = prepare(fmt, random_raw(fmt, 4, 256, seed=1))
    with pytest.raises(TypeError, match="dtype"):
        op(fmt, "dequantize")(weight)


@pytest.mark.parametrize("fmt", FORMATS)
def test_dequantize_rejects_a_weight_that_does_not_match(fmt):
    weight = prepare(fmt, random_raw(fmt, 4, 512, seed=1))
    dequantize = op(fmt, "dequantize")
    with pytest.raises(TypeError, match="PreparedWeight"):
        dequantize(weight.planes, dtype=torch.float16)
    other = next(f for f in FORMATS if f != fmt)
    with pytest.raises(ValueError, match="expected a"):
        dequantize(weight._replace(fmt=other), dtype=torch.float16)
    with pytest.raises(ValueError, match="not"):
        dequantize(weight._replace(n=3), dtype=torch.float16)
    with pytest.raises(ValueError, match="not"):
        dequantize(weight._replace(k=weight.k * 2), dtype=torch.float16)
    with pytest.raises(ValueError, match="planes"):
        dequantize(weight._replace(planes=weight.planes[:-1]), dtype=torch.float16)


@pytest.mark.parametrize("fmt", FORMATS)
def test_dequantize_rejects_bad_input(fmt):
    planes = prepare(fmt, random_raw(fmt, 4, 512, seed=1)).planes
    out = torch.empty((4, 512), dtype=torch.float16, device="xpu")
    dequantize = getattr(torch.ops.sgl_kernel, f"gguf_{fmt}_dequantize")
    with pytest.raises(RuntimeError):
        dequantize(out.float(), *planes)  # output dtype
    with pytest.raises(RuntimeError):
        dequantize(out[:, :256], *planes)  # K does not match the planes
    with pytest.raises(RuntimeError):
        dequantize(out, *planes[:-1], planes[-1].float())  # plane dtype
    with pytest.raises(RuntimeError, match="16-byte aligned"):
        dequantize(at_byte_offset(out, 4), *planes)  # output alignment


@pytest.mark.parametrize("fmt", FORMATS)
def test_dequantize_rejects_a_slice_without_whole_blocks(fmt):
    planes = prepare(fmt, random_raw(fmt, 4, 512, seed=1)).planes
    out = torch.empty((4, 512), dtype=torch.float16, device="xpu")
    # 64 slices of 8 values: no format's block fits. The slice count is read
    # from the first plane, and the block check comes before the plane shapes.
    sliced = torch.zeros((64, 4, 1), dtype=planes[0].dtype, device="xpu")
    dequantize = getattr(torch.ops.sgl_kernel, f"gguf_{fmt}_dequantize")
    with pytest.raises(RuntimeError, match="whole"):
        dequantize(out, sliced, *planes[1:])


@pytest.mark.parametrize("fmt", FORMATS)
def test_dequantize_rejects_a_plane_not_aligned_to_64_bytes(fmt):
    planes = prepare(fmt, random_raw(fmt, 4, 512, seed=1)).planes
    out = torch.empty((4, 512), dtype=torch.float16, device="xpu")
    dequantize = getattr(torch.ops.sgl_kernel, f"gguf_{fmt}_dequantize")
    for i in range(len(planes)):
        moved = list(planes)
        for offset in (4, 16, 48):
            moved[i] = at_byte_offset(planes[i], offset)
            with pytest.raises(RuntimeError, match="64-byte aligned"):
                dequantize(out, *moved)


@pytest.mark.parametrize("fmt", FORMATS)
def test_dequantize_reads_planes_prepared_at_a_64_byte_offset(fmt):
    # Both ops check the same plane alignment, so what prepare accepts dequantize
    # reads: prepare into planes 64 bytes past an aligned base, then dequantize.
    raw = random_raw(fmt, 4, 512, seed=5)
    weight = prepare(fmt, raw)
    moved = tuple(at_byte_offset(torch.zeros_like(p), 64) for p in weight.planes)
    getattr(torch.ops.sgl_kernel, f"gguf_{fmt}_prepare")(
        torch.from_numpy(raw).to("xpu"), *moved
    )
    actual = op(fmt, "dequantize")(weight._replace(planes=moved), dtype=torch.bfloat16)
    expected = reference_weight(fmt, raw).to(torch.bfloat16)
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)


@pytest.mark.parametrize("fmt", FORMATS)
def test_dequantize_rejects_output_aliasing_a_plane(fmt):
    planes = prepare(fmt, random_raw(fmt, 4, 512, seed=1)).planes
    # One plane and the output share a storage.
    storage = torch.zeros(8192, dtype=torch.uint8, device="xpu")
    first = planes[0]
    nbytes = first.numel() * first.element_size()
    aliased = storage[:nbytes].view(first.dtype).view(first.shape)
    aliased.copy_(first)
    out = storage.view(torch.float16)[: 4 * 512].view(4, 512)
    dequantize = getattr(torch.ops.sgl_kernel, f"gguf_{fmt}_dequantize")
    with pytest.raises(RuntimeError, match="alias"):
        dequantize(out, aliased, *planes[1:])
