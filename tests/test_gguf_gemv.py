import numpy as np
import pytest
import torch
from gguf_utils import (
    BLOCK_VALUES,
    FORMATS,
    assert_matmul_close,
    at_byte_offset,
    op,
    prepare,
    random_raw,
    split_k,
)

pytestmark = pytest.mark.skipif(not torch.xpu.is_available(), reason="XPU required")


LAST_PLANE = {"q8_0": "scales", "q4_k": "meta", "q5_k": "high", "q6_k": "d"}


def gemv_op(fmt):
    return getattr(torch.ops.sgl_kernel, f"gguf_{fmt}_gemv")


def activations(k, dtype, seed, device="xpu"):
    gen = torch.Generator().manual_seed(seed)
    return torch.randn((1, k), dtype=torch.float32, generator=gen).to(dtype).to(device)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
# K up to the 1024 values of one subgroup step (two rows per subgroup, odd N
# leaves a row past N) and above it, with N tails of the 4 subgroups of a
# work-group; Q8_0 widths that are not whole 256-value blocks, one with a
# partial last step.
@pytest.mark.parametrize(
    "fmt, n, k",
    [
        (f, n, k)
        for f in FORMATS
        for n, k in [(1, 256), (7, 1024), (70, 1280), (13, 3072), (64, 4096)]
    ]
    + [("q8_0", 1, 32), ("q8_0", 3, 96), ("q8_0", 5, 160), ("q8_0", 9, 1056)],
)
def test_gemv_matches_reference(fmt, dtype, n, k):
    raw = random_raw(fmt, n, k, seed=3 * n + k)
    x = activations(k, dtype, seed=k)
    actual = op(fmt, "gemv")(x, prepare(fmt, raw))
    assert actual.shape == (1, n) and actual.dtype == dtype
    assert_matmul_close(actual.cpu(), x.cpu(), fmt, raw)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize("k, slices", [(2560, 2), (2560, 5), (1024, 4)])
def test_gemv_split_k_matches_plain(fmt, k, slices, dtype):
    # Bit-exact: a lane decodes and adds the same values in the same order
    # whether the planes are split or not; only their addresses differ.
    raw = random_raw(fmt, 13, k, seed=slices)
    weight = prepare(fmt, raw)
    x = activations(k, dtype, seed=slices)
    plain = op(fmt, "gemv")(x, weight)
    split = weight._replace(planes=tuple(split_k(p, slices) for p in weight.planes))
    torch.testing.assert_close(op(fmt, "gemv")(x, split), plain, rtol=0, atol=0)


@pytest.mark.parametrize("fmt", FORMATS)
def test_gemv_rejects_a_weight_that_does_not_match(fmt):
    weight = prepare(fmt, random_raw(fmt, 4, 512, seed=1))
    x = activations(512, torch.float16, seed=1)
    gemv = op(fmt, "gemv")
    with pytest.raises(TypeError, match="PreparedWeight"):
        gemv(x, weight.planes)
    other = next(f for f in FORMATS if f != fmt)
    with pytest.raises(ValueError, match="expected a"):
        gemv(x, weight._replace(fmt=other))
    with pytest.raises(ValueError, match=r"not \[3, 512\]"):
        gemv(x, weight._replace(n=3))
    with pytest.raises(ValueError, match=r"not \[4, 1024\]"):
        gemv(x, weight._replace(k=weight.k * 2))
    with pytest.raises(ValueError, match="planes"):
        gemv(x, weight._replace(planes=weight.planes[:-1]))


@pytest.mark.parametrize("fmt", FORMATS)
def test_gemv_op_rejects_bad_input(fmt):
    planes = prepare(fmt, random_raw(fmt, 4, 512, seed=1)).planes
    x = activations(512, torch.float16, seed=1)
    out = torch.empty((1, 4), dtype=torch.float16, device="xpu")
    gemv = gemv_op(fmt)
    with pytest.raises(RuntimeError, match="contiguous XPU"):
        gemv(out, x.cpu(), *planes)
    with pytest.raises(RuntimeError, match="contiguous XPU"):
        gemv(out, x.view(1, 2, 256), *planes)
    with pytest.raises(RuntimeError, match="contiguous XPU"):
        gemv(out, torch.zeros((1, 1024), dtype=x.dtype, device="xpu")[:, ::2], *planes)
    with pytest.raises(RuntimeError, match="FP16 or BF16"):
        gemv(out, x.float(), *planes)
    with pytest.raises(RuntimeError, match="one row"):
        gemv(out, x.expand(2, 512).contiguous(), *planes)
    with pytest.raises(RuntimeError, match="16-byte aligned"):
        gemv(out, at_byte_offset(x, 2), *planes)
    with pytest.raises(RuntimeError, match=r"must be \[N, K/"):
        gemv(out, x[:, :256].contiguous(), *planes)  # K does not match the planes
    with pytest.raises(RuntimeError, match="input device"):
        gemv(out.cpu(), x, *planes)
    with pytest.raises(RuntimeError, match="contiguous"):
        gemv(torch.empty((4, 2), dtype=x.dtype, device="xpu").t(), x, *planes)
    with pytest.raises(RuntimeError, match="input dtype"):
        gemv(torch.empty((1, 3), dtype=x.dtype, device="xpu"), x, *planes)
    with pytest.raises(RuntimeError, match="input dtype"):
        gemv(out.bfloat16(), x, *planes)
    with pytest.raises(RuntimeError, match=f"{LAST_PLANE[fmt]} must be contiguous"):
        gemv(out, x, *planes[:-1], planes[-1].float())  # plane dtype
    with pytest.raises(RuntimeError, match="or split-K"):
        gemv(out, x, planes[0][None, None], *planes[1:])  # rank 4
    with pytest.raises(RuntimeError, match=r"must be \[N, K/"):
        gemv(out, x, *planes[:-1], planes[-1][None])  # ranks 2 and 3 mixed


def test_gemv_accepts_input_at_a_16_byte_offset():
    raw = random_raw("q4_k", 8, 512, seed=4)
    x = at_byte_offset(activations(512, torch.bfloat16, seed=4), 16)
    actual = op("q4_k", "gemv")(x, prepare("q4_k", raw))
    assert_matmul_close(actual.cpu(), x.cpu(), "q4_k", raw)


@pytest.mark.parametrize("fmt", FORMATS)
def test_gemv_rejects_a_slice_without_whole_blocks(fmt):
    planes = prepare(fmt, random_raw(fmt, 4, 512, seed=1)).planes
    x = activations(512, torch.float16, seed=1)
    out = torch.empty((1, 4), dtype=torch.float16, device="xpu")
    # 64 slices of 8 values: no format's block fits. The slice count is read
    # from the first plane, and the block check comes before the plane shapes.
    sliced = torch.zeros((64, 4, 1), dtype=planes[0].dtype, device="xpu")
    with pytest.raises(RuntimeError, match="whole"):
        gemv_op(fmt)(out, x, sliced, *planes[1:])


@pytest.mark.parametrize("fmt", FORMATS)
def test_gemv_rejects_a_slice_count_that_overflows_with_the_block(fmt):
    # S * block = 2^64 wraps to 0 in int64: the check must reject S, not divide
    # by zero. An expanded first plane carries the S without memory.
    planes = prepare(fmt, random_raw(fmt, 1, 256, seed=1)).planes
    x = activations(256, torch.float16, seed=1)
    out = torch.empty((1, 1), dtype=torch.float16, device="xpu")
    huge = planes[0][:1, :1][None].expand(2**64 // BLOCK_VALUES[fmt], 1, 1)
    with pytest.raises(RuntimeError, match="whole"):
        gemv_op(fmt)(out, x, huge, *planes[1:])


@pytest.mark.parametrize("fmt", FORMATS)
def test_gemv_rejects_a_plane_not_aligned_to_64_bytes(fmt):
    planes = prepare(fmt, random_raw(fmt, 4, 512, seed=1)).planes
    x = activations(512, torch.float16, seed=1)
    out = torch.empty((1, 4), dtype=torch.float16, device="xpu")
    for i in range(len(planes)):
        moved = list(planes)
        for offset in (planes[i].element_size(), 4, 16, 32, 48):
            moved[i] = at_byte_offset(planes[i], offset)
            with pytest.raises(RuntimeError, match="64-byte aligned"):
                gemv_op(fmt)(out, x, *moved)


@pytest.mark.parametrize("fmt", FORMATS)
def test_gemv_rejects_a_plane_on_another_device_or_not_contiguous(fmt):
    planes = prepare(fmt, random_raw(fmt, 4, 512, seed=1)).planes
    x = activations(512, torch.float16, seed=1)
    out = torch.empty((1, 4), dtype=torch.float16, device="xpu")
    for i in range(len(planes)):
        moved = list(planes)
        moved[i] = planes[i].cpu()
        with pytest.raises(RuntimeError, match="input device"):
            gemv_op(fmt)(out, x, *moved)
        rows, cols = planes[i].shape
        wide = torch.zeros((rows, 2 * cols), dtype=planes[i].dtype, device="xpu")
        moved[i] = wide[:, ::2]
        with pytest.raises(RuntimeError, match="contiguous"):
            gemv_op(fmt)(out, x, *moved)


@pytest.mark.skipif(torch.xpu.device_count() < 2, reason="needs two XPU devices")
@pytest.mark.parametrize("fmt", FORMATS)
def test_gemv_rejects_a_tensor_on_another_xpu(fmt):
    planes = prepare(fmt, random_raw(fmt, 4, 512, seed=1), device="xpu:0").planes
    x = activations(512, torch.float16, seed=1, device="xpu:0")
    out = torch.empty((1, 4), dtype=torch.float16, device="xpu:0")
    with pytest.raises(RuntimeError, match="input device"):
        gemv_op(fmt)(out.to("xpu:1"), x, *planes)
    for i in range(len(planes)):
        moved = list(planes)
        moved[i] = planes[i].to("xpu:1")
        with pytest.raises(RuntimeError, match="input device"):
            gemv_op(fmt)(out, x, *moved)


@pytest.mark.parametrize("fmt", FORMATS)
def test_gemv_rejects_output_aliasing_input_or_a_plane(fmt):
    planes = prepare(fmt, random_raw(fmt, 4, 512, seed=1)).planes
    x = activations(512, torch.float16, seed=1)
    with pytest.raises(RuntimeError, match="must not alias input"):
        gemv_op(fmt)(x[:, :4], x, *planes)
    # The last plane and the output share a storage.
    storage = torch.zeros(8192, dtype=torch.uint8, device="xpu")
    last = planes[-1]
    aliased = (
        storage[: last.numel() * last.element_size()].view(last.dtype).view(last.shape)
    )
    aliased.copy_(last)
    out = storage[4096:].view(torch.float16)[:4].view(1, 4)
    with pytest.raises(RuntimeError, match="must not alias output"):
        gemv_op(fmt)(out, x, *planes[:-1], aliased)


@pytest.mark.skipif(
    not torch.xpu.is_available()
    or torch.xpu.get_device_properties(0).total_memory < 16 * 2**30,
    reason="needs a 4 GiB input",
)
def test_gemv_rejects_k_near_int32_max():
    # K = 2^31 - 256 fits in 32 bits but not with the one subgroup step (1024
    # values) the kernel's position along K moves past it. The bound is checked
    # before the plane shapes, so small planes suffice.
    planes = prepare("q4_k", random_raw("q4_k", 1, 256, seed=1)).planes
    x = torch.empty((1, 2**31 - 256), dtype=torch.float16, device="xpu")
    out = torch.empty((1, 1), dtype=torch.float16, device="xpu")
    with pytest.raises(RuntimeError, match="32-bit indexing"):
        torch.ops.sgl_kernel.gguf_q4_k_gemv(out, x, *planes)
    del x
    torch.xpu.empty_cache()  # give the 4 GiB back to the device


def test_gemv_rejects_n_whose_launch_range_exceeds_int32():
    # The launch has 32 work-items per row, rounded up to work-groups of 4 rows,
    # and the range must fit in int (SYCL's default id range): N <= 2^26 - 4.
    # The bound is checked before the plane contiguity, so an expanded
    # (non-contiguous) plane carries the N.
    planes = prepare("q4_k", random_raw("q4_k", 1, 256, seed=1)).planes
    x = activations(256, torch.float16, seed=1)
    out = torch.empty((1, 1), dtype=torch.float16, device="xpu")
    tall = tuple(p.expand(2**26 - 3, p.shape[1]) for p in planes)
    with pytest.raises(RuntimeError, match="32-bit indexing"):
        torch.ops.sgl_kernel.gguf_q4_k_gemv(out, x, *tall)


@pytest.mark.parametrize("fmt", FORMATS)
def test_gemv_rejects_empty_weights(fmt):
    planes = prepare(fmt, random_raw(fmt, 4, 512, seed=1)).planes
    x = activations(512, torch.float16, seed=1)
    out = torch.empty((1, 0), dtype=torch.float16, device="xpu")
    with pytest.raises(RuntimeError, match="empty weights"):
        gemv_op(fmt)(out, x, *(p[:0] for p in planes))


def cancelling_raw(fmt: str, n: int, k: int) -> np.ndarray:
    """Raw K-quant blocks whose every value is code * scale - offset = 0 with
    nonzero terms: Q4_K/Q5_K code 5, d = dmin = 0.01, scale code 1, minimum
    code 5; Q6_K code 32 (low nibble 0, high bits 2), d = 0.01, scale 1."""
    block = np.zeros({"q4_k": 144, "q5_k": 176, "q6_k": 210}[fmt], dtype=np.uint8)
    d = np.array([0.01], dtype=np.float16).view(np.uint8)
    if fmt == "q6_k":
        block[128:192] = 0xAA  # every 2-bit high field 2
        block[192:208] = 1
        block[208:210] = d
    else:
        block[0:2] = block[2:4] = d
        block[4:8], block[8:12], block[12:16] = 1, 5, 0x51
        block[{"q4_k": 16, "q5_k": 48}[fmt] :] = 0x55  # both nibbles 5
    return np.tile(block, (n, k // 256))


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("fmt", ["q4_k", "q5_k", "q6_k"])
def test_gemv_bounds_rows_whose_terms_cancel(fmt, dtype):
    # The kernel adds the offset once per group (sum(x) * minimum, 32 * sum(x)),
    # so a zero weight from nonzero terms leaves an fp32 residual the size of
    # those terms, which the bound must cover.
    raw = cancelling_raw(fmt, 3, 1024)
    x = activations(1024, dtype, seed=6)
    actual = op(fmt, "gemv")(x, prepare(fmt, raw))
    assert_matmul_close(actual.cpu(), x.cpu(), fmt, raw)


@pytest.mark.parametrize("fmt", FORMATS)
def test_gemv_reads_planes_prepared_at_a_64_byte_offset(fmt):
    # prepare and gemv check the same plane alignment, so what prepare accepts
    # gemv reads: prepare into planes 64 bytes past an aligned base, then gemv.
    raw = random_raw(fmt, 6, 512, seed=5)
    weight = prepare(fmt, raw)
    moved = tuple(at_byte_offset(torch.zeros_like(p), 64) for p in weight.planes)
    getattr(torch.ops.sgl_kernel, f"gguf_{fmt}_prepare")(
        torch.from_numpy(raw).to("xpu"), *moved
    )
    x = activations(512, torch.bfloat16, seed=5)
    actual = op(fmt, "gemv")(x, weight._replace(planes=moved))
    assert_matmul_close(actual.cpu(), x.cpu(), fmt, raw)


@pytest.mark.parametrize("k", [1024, 1536])  # two rows per subgroup, and one
@pytest.mark.parametrize("fmt", FORMATS)
def test_gemv_replays_in_an_xpu_graph(fmt, k):
    # The op neither allocates nor synchronizes, so it can be captured; each replay
    # reads what the captured input and planes hold then.
    n = 21
    raws = [random_raw(fmt, n, k, seed=s) for s in (1, 2, 3)]
    weight = prepare(fmt, raws[0])
    x = activations(k, torch.bfloat16, seed=0)
    out = op(fmt, "gemv")(x, weight)  # warm up outside the capture
    torch.xpu.synchronize()
    graph = torch.xpu.XPUGraph()
    with torch.xpu.graph(graph):
        gemv_op(fmt)(out, x, *weight.planes)
    for step, raw in enumerate(raws[1:] + raws[:1]):
        getattr(torch.ops.sgl_kernel, f"gguf_{fmt}_prepare")(
            torch.from_numpy(raw).to("xpu"), *weight.planes
        )
        x.copy_(activations(k, torch.bfloat16, seed=10 + step))
        graph.replay()
        eager = op(fmt, "gemv")(x, weight)
        torch.testing.assert_close(out, eager, rtol=0, atol=0)
        assert_matmul_close(out.cpu(), x.cpu(), fmt, raw)
