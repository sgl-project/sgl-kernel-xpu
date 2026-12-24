import pytest
import torch
from gguf_utils import (
    BLOCK_VALUES,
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
# Q8_0 blocks are 32 values, so Q8_0 also runs widths below one 256-value block.
@pytest.mark.parametrize(
    "fmt, n, k",
    [(f, n, k) for f in FORMATS for n, k in [(1, 256), (5, 1024), (64, 2048)]]
    + [("q8_0", 1, 32), ("q8_0", 3, 96), ("q8_0", 2, 160)],
)
def test_dequantize_matches_reference(fmt, dtype, n, k):
    raw = random_raw(fmt, n, k, seed=n + k)
    actual = op(fmt, "dequantize")(prepare(fmt, raw), dtype=dtype)
    torch.xpu.synchronize()
    # Bit-exact: every product of the decode fits in fp32's 24 significant bits:
    # fp16 d (11 bits) * 6-bit scale * 4/5-bit code for Q4_K/Q5_K (at most 22),
    # d * int8 scale (7) * (code - 32) (5) for Q6_K (at most 23), d * int8 for Q8_0
    # (at most 18). So it is exact whether or not it is fused, and the only
    # roundings are the Q4_K/Q5_K subtraction and the cast to dtype, the same as
    # the reference's.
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
    narrow = torch.empty((4, 256), dtype=torch.float16, device="xpu")
    with pytest.raises(RuntimeError, match=r"must be \[N, K/"):
        dequantize(narrow, *planes)  # K does not match the planes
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
def test_dequantize_rejects_a_slice_count_that_overflows_with_the_block(fmt):
    # S * block = 2^64 wraps to 0 in int64: the check must reject S, not divide
    # by zero. An expanded first plane carries the S without memory.
    planes = prepare(fmt, random_raw(fmt, 1, 256, seed=1)).planes
    out = torch.empty((1, 256), dtype=torch.float16, device="xpu")
    huge = planes[0][:1, :1][None].expand(2**64 // BLOCK_VALUES[fmt], 1, 1)
    dequantize = getattr(torch.ops.sgl_kernel, f"gguf_{fmt}_dequantize")
    with pytest.raises(RuntimeError, match="whole"):
        dequantize(out, huge, *planes[1:])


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
def test_dequantize_rejects_a_plane_on_another_device_or_not_contiguous(fmt):
    planes = prepare(fmt, random_raw(fmt, 4, 512, seed=1)).planes
    out = torch.empty((4, 512), dtype=torch.float16, device="xpu")
    dequantize = getattr(torch.ops.sgl_kernel, f"gguf_{fmt}_dequantize")
    for i in range(len(planes)):
        moved = list(planes)
        moved[i] = planes[i].cpu()
        with pytest.raises(RuntimeError, match="output device"):
            dequantize(out, *moved)
        rows, cols = planes[i].shape
        wide = torch.zeros((rows, 2 * cols), dtype=planes[i].dtype, device="xpu")
        moved[i] = wide[:, ::2]
        with pytest.raises(RuntimeError, match="contiguous"):
            dequantize(out, *moved)


@pytest.mark.parametrize("fmt", FORMATS)
def test_dequantize_op_rejects_a_bad_output_or_plane_rank(fmt):
    planes = prepare(fmt, random_raw(fmt, 4, 512, seed=1)).planes
    out = torch.empty((4, 512), dtype=torch.float16, device="xpu")
    dequantize = getattr(torch.ops.sgl_kernel, f"gguf_{fmt}_dequantize")
    with pytest.raises(RuntimeError, match="contiguous XPU"):
        dequantize(out.cpu(), *planes)
    with pytest.raises(RuntimeError, match="contiguous XPU"):
        dequantize(out.view(4, 2, 256), *planes)
    with pytest.raises(RuntimeError, match="or split-K"):
        dequantize(out, planes[0][None, None], *planes[1:])  # rank 4
    with pytest.raises(RuntimeError, match=r"must be \[N, K/"):
        dequantize(out, *planes[:-1], planes[-1][None])  # ranks 2 and 3 mixed


@pytest.mark.skipif(torch.xpu.device_count() < 2, reason="needs two XPU devices")
@pytest.mark.parametrize("fmt", FORMATS)
def test_dequantize_rejects_a_plane_on_another_xpu(fmt):
    planes = list(prepare(fmt, random_raw(fmt, 4, 512, seed=1), device="xpu:0").planes)
    planes[-1] = planes[-1].to("xpu:1")
    out = torch.empty((4, 512), dtype=torch.float16, device="xpu:0")
    dequantize = getattr(torch.ops.sgl_kernel, f"gguf_{fmt}_dequantize")
    with pytest.raises(RuntimeError, match="output device"):
        dequantize(out, *planes)


@pytest.mark.skipif(
    not torch.xpu.is_available()
    or torch.xpu.get_device_properties(0).total_memory < 16 * 2**30,
    reason="needs a 4 GiB output",
)
def test_dequantize_rejects_k_above_int32_max():
    # The bound is checked before the plane shapes, so small planes suffice.
    planes = prepare("q4_k", random_raw("q4_k", 1, 256, seed=1)).planes
    out = torch.empty((1, 2**31), dtype=torch.float16, device="xpu")
    with pytest.raises(RuntimeError, match="fit in 32 bits"):
        torch.ops.sgl_kernel.gguf_q4_k_dequantize(out, *planes)
    del out
    torch.xpu.empty_cache()  # give the 4 GiB back to the device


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


@pytest.mark.parametrize("fmt", FORMATS)
def test_prepare_and_dequantize_replay_in_an_xpu_graph(fmt):
    # Neither op allocates or synchronizes, so both can be captured; a replay reads
    # what the captured raw tensor holds then.
    first, second = (random_raw(fmt, 8, 1024, seed=s) for s in (1, 2))
    raw = torch.from_numpy(first).to("xpu")
    weight = prepare(fmt, first)  # warm up outside the capture
    output = op(fmt, "dequantize")(weight, dtype=torch.bfloat16)
    torch.xpu.synchronize()
    graph = torch.xpu.XPUGraph()
    with torch.xpu.graph(graph):
        getattr(torch.ops.sgl_kernel, f"gguf_{fmt}_prepare")(raw, *weight.planes)
        getattr(torch.ops.sgl_kernel, f"gguf_{fmt}_dequantize")(output, *weight.planes)
    raw.copy_(torch.from_numpy(second))
    graph.replay()
    torch.xpu.synchronize()
    expected = reference_weight(fmt, second).to(torch.bfloat16)
    torch.testing.assert_close(output.cpu(), expected, rtol=0, atol=0)
