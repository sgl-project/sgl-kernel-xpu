"""Tests for the fused MoE row-gather of quantized values and scales."""

import pytest
import torch
from sgl_kernel import shuffle_rows_with_scales


@pytest.mark.skipif(not torch.xpu.is_available(), reason="Intel XPU not available")
@pytest.mark.parametrize("num_src_rows", [1, 32])
@pytest.mark.parametrize("num_dst_rows", [0, 1, 21])
@pytest.mark.parametrize("q_cols", [64, 768])
@pytest.mark.parametrize("num_groups", [1, 24])
@pytest.mark.parametrize("map_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("scale_dtype", [torch.uint8, torch.float32])
def test_shuffle_rows_with_scales_matches_reference(
    num_src_rows,
    num_dst_rows,
    q_cols,
    num_groups,
    map_dtype,
    scale_dtype,
):
    device = "xpu"
    torch.manual_seed(41)

    q = torch.randint(0, 256, (num_src_rows, q_cols), dtype=torch.uint8, device=device)
    if scale_dtype == torch.uint8:
        scale = torch.randint(
            0,
            256,
            (num_src_rows, num_groups),
            dtype=torch.uint8,
            device=device,
        )
    else:
        scale = torch.randn(
            (num_src_rows, num_groups), dtype=scale_dtype, device=device
        )

    # Keep a few extra entries to exercise the num_dst_rows slicing contract.
    map_len = max(num_dst_rows + 3, 3)
    dst2src = torch.randint(
        0,
        num_src_rows,
        (map_len,),
        dtype=map_dtype,
        device=device,
    )

    q_out, scale_out = shuffle_rows_with_scales(q, scale, dst2src, num_dst_rows)

    ref_rows = dst2src[:num_dst_rows].to(torch.int64).cpu()
    q_ref = q.cpu().index_select(0, ref_rows)
    scale_ref = scale.cpu().index_select(0, ref_rows)

    assert q_out.shape == (num_dst_rows, q_cols)
    assert scale_out.shape == (num_dst_rows, num_groups)
    assert q_out.dtype == q.dtype
    assert scale_out.dtype == scale.dtype
    assert torch.equal(q_out.cpu(), q_ref)
    if scale_dtype == torch.uint8:
        assert torch.equal(scale_out.cpu(), scale_ref)
    else:
        torch.testing.assert_close(scale_out.cpu(), scale_ref, rtol=0, atol=0)


@pytest.mark.skipif(not torch.xpu.is_available(), reason="Intel XPU not available")
@pytest.mark.parametrize(
    "q_cols,num_groups,q_offset,scale_offset",
    [
        (17, 5, 0, 0),
        (1040, 1040, 0, 0),
        (273, 273, 0, 0),
        (64, 16, 1, 0),
        (64, 16, 0, 1),
        (64, 16, 1, 1),
    ],
    ids=[
        "byte-copy",
        "multiple-vector-iterations",
        "multiple-byte-iterations",
        "misaligned-q",
        "misaligned-scale",
        "misaligned-both",
    ],
)
@pytest.mark.parametrize("scale_dtype", [torch.uint8, torch.float32])
@pytest.mark.parametrize("map_dtype", [torch.int32, torch.int64])
def test_shuffle_rows_with_scales_copy_paths(
    q_cols, num_groups, q_offset, scale_offset, scale_dtype, map_dtype
):
    torch.manual_seed(41)
    num_src_rows = 3
    q = torch.randint(
        1, 256, (num_src_rows * q_cols + q_offset,), dtype=torch.uint8, device="xpu"
    )[q_offset:].view(num_src_rows, q_cols)
    scale = (
        torch.randint(1, 256, (num_src_rows * num_groups + scale_offset,), device="xpu")
        .to(scale_dtype)[scale_offset:]
        .view(num_src_rows, num_groups)
    )
    assert q.is_contiguous() and scale.is_contiguous()
    assert q.data_ptr() % 16 == q_offset
    assert scale.data_ptr() % 16 == scale_offset * scale.element_size()
    dst2src = torch.tensor([2, 0, 2, 1], dtype=map_dtype, device="xpu")

    q_out, scale_out = shuffle_rows_with_scales(q, scale, dst2src)

    rows = dst2src.long().cpu()
    assert torch.equal(q_out.cpu(), q.cpu().index_select(0, rows))
    assert torch.equal(scale_out.cpu(), scale.cpu().index_select(0, rows))


@pytest.mark.skipif(not torch.xpu.is_available(), reason="Intel XPU not available")
@pytest.mark.parametrize("q_cols", [16, 17])
@pytest.mark.parametrize("num_groups", [4, 5])
@pytest.mark.parametrize("map_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("scale_dtype", [torch.uint8, torch.float32])
def test_shuffle_rows_with_scales_zero_fills_invalid_entries(
    q_cols, num_groups, map_dtype, scale_dtype
):
    num_src_rows = 3
    q = torch.arange(1, num_src_rows * q_cols + 1, dtype=torch.uint8).reshape(
        num_src_rows, q_cols
    )
    scale = (
        torch.arange(1, num_src_rows * num_groups + 1)
        .reshape(num_src_rows, num_groups)
        .to(scale_dtype)
    )
    dst2src = torch.tensor(
        [2, -1, num_src_rows, 0, torch.iinfo(map_dtype).max, 1], dtype=map_dtype
    )
    valid = (dst2src >= 0) & (dst2src < num_src_rows)
    q_ref = torch.zeros((dst2src.numel(), q_cols), dtype=q.dtype)
    scale_ref = torch.zeros((dst2src.numel(), num_groups), dtype=scale.dtype)
    rows = dst2src[valid].long()
    q_ref[valid] = q.index_select(0, rows)
    scale_ref[valid] = scale.index_select(0, rows)

    q_out, scale_out = shuffle_rows_with_scales(q.xpu(), scale.xpu(), dst2src.xpu())

    assert torch.equal(q_out.cpu(), q_ref)
    assert torch.equal(scale_out.cpu(), scale_ref)


@pytest.mark.skipif(not torch.xpu.is_available(), reason="Intel XPU not available")
def test_shuffle_rows_with_scales_rejects_short_map():
    q = torch.zeros((4, 16), dtype=torch.uint8, device="xpu")
    scale = torch.zeros((4, 4), dtype=torch.uint8, device="xpu")
    dst2src = torch.tensor([0, 1], dtype=torch.int32, device="xpu")

    with pytest.raises(RuntimeError, match="need"):
        shuffle_rows_with_scales(q, scale, dst2src, 3)
