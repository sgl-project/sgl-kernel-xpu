"""MXFP4 dense scaled GEMM (`cutlass_scaled_fp4_mm`) on Intel XPU.

The op implements the MX flavour of FP4 — E2M1 data with UE8M0 scales over
blocks of 32 — because NVFP4 (block 16, E4M3 scales) has no Xe equivalent.
"""

import sys

import pytest
import torch
import utils
from mxfp4_utils import MXFP4_BLOCK_SIZE, dequantize_mxfp4_2d, quantize_mxfp4_2d
from sgl_kernel import cutlass_scaled_fp4_mm, sgl_per_token_group_quant_fp4

device = utils.get_device()

DTYPES = [torch.float16, torch.bfloat16, torch.float32]
# m, n, k
SHAPES = [
    (128, 128, 128),
    (128, 256, 192),
    (256, 128, 128),
    (256, 256, 256),
]
# Shapes the tile dispatch and the scale padding have to survive: M not a
# multiple of the 4-element scale alignment, K not a multiple of the 64-wide
# K tile, and a decode-sized M.
PAD_SHAPES = [(150, 128, 128), (128, 128, 96), (1, 256, 128), (33, 128, 160)]
SHAPES.extend(PAD_SHAPES)


def is_cri_device() -> bool:
    try:
        from sgl_kernel import is_xe3_arch

        return is_xe3_arch()
    except ImportError:
        return False


pytestmark = pytest.mark.skipif(
    not (device.type == "xpu" and is_cri_device()),
    reason="cutlass_scaled_fp4_mm requires an Xe3 (CRI) XPU",
)


def dtype_id(dtype: torch.dtype) -> str:
    return str(dtype).rsplit(".", 1)[-1]


def quantize(x: torch.Tensor):
    """Quantize to MXFP4 on CPU with the reference implementation."""
    packed, scales = quantize_mxfp4_2d(x.float().cpu(), MXFP4_BLOCK_SIZE)
    return packed.to(x.device), scales.to(x.device)


# Unit roundoff of the output dtype (half an ulp at 1.0).
UNIT_ROUNDOFF = {
    torch.float32: 2.0**-24,
    torch.bfloat16: 2.0**-8,
    torch.float16: 2.0**-11,
}
FP32_U = 2.0**-24


def fp4_mm_error_ratio(out, a_packed, a_scales, b_packed, b_scales, alpha=1.0) -> float:
    """max |out - ref| / bound over all elements; <= 1 means within tolerance.

    Reference: FP32 matmul of the operands dequantized with the same scales, so
    input quantization cancels: E2M1 x 2^e is exact in FP32, as are the
    products, and the kernel and the reference only differ by
      - FP32 accumulation order over K (and the alpha multiply): each side is
        within gamma_{K+1} * (|A| |B|^T) of the exact sum, with
        gamma_n = n u / (1 - n u), u = 2^-24 (Higham, Thm 3.1); and
      - rounding to the output dtype: <= u_out * |ref|, u_out = 2^-8 (bf16),
        2^-11 (fp16), 2^-24 (fp32).
    So bound = u_out * |ref| + 2 * gamma_{K+1} * |alpha| * (|A| |B|^T): the
    worst case, with no margin factor on top.
    """
    a = dequantize_mxfp4_2d(
        a_packed.cpu(), a_scales.cpu(), torch.float32, MXFP4_BLOCK_SIZE
    )
    b = dequantize_mxfp4_2d(
        b_packed.cpu(), b_scales.cpu(), torch.float32, MXFP4_BLOCK_SIZE
    )
    ref = alpha * (a @ b.t())
    abs_sum = abs(alpha) * (a.abs() @ b.abs().t())
    n = a.shape[1] + 1
    gamma = n * FP32_U / (1 - n * FP32_U)
    bound = UNIT_ROUNDOFF[out.dtype] * ref.abs() + 2 * gamma * abs_sum
    err = (out.float().cpu() - ref).abs()
    # Exact zeros (all-zero rows/columns) must come out exactly zero.
    assert torch.equal(err[bound == 0], torch.zeros_like(err[bound == 0]))
    nz = bound > 0
    return float((err[nz] / bound[nz]).max()) if nz.any() else 0.0


def assert_fp4_mm_close(out, a_packed, a_scales, b_packed, b_scales, alpha=1.0) -> None:
    ratio = fp4_mm_error_ratio(out, a_packed, a_scales, b_packed, b_scales, alpha)
    assert ratio <= 1.0, f"max |out - ref| is {ratio:.3f}x the derived bound"


@pytest.mark.parametrize("dtype", DTYPES, ids=dtype_id)
@pytest.mark.parametrize("shape", SHAPES, ids=lambda s: "x".join(map(str, s)))
@torch.inference_mode()
def test_mxfp4_gemm(dtype: torch.dtype, shape: tuple[int, int, int]) -> None:
    torch.manual_seed(42)
    m, n, k = shape

    a_packed, a_scales = quantize(torch.randn((m, k), dtype=dtype, device=device))
    b_packed, b_scales = quantize(torch.randn((n, k), dtype=dtype, device=device))

    out = cutlass_scaled_fp4_mm(
        a_packed, b_packed, a_scales, b_scales, None, out_dtype=dtype
    )
    assert_fp4_mm_close(out, a_packed, a_scales, b_packed, b_scales)


@pytest.mark.parametrize("dtype", [torch.bfloat16], ids=dtype_id)
@torch.inference_mode()
def test_mxfp4_gemm_alpha(dtype: torch.dtype) -> None:
    torch.manual_seed(42)
    m, n, k = 256, 256, 128

    a_packed, a_scales = quantize(torch.randn((m, k), dtype=dtype, device=device))
    b_packed, b_scales = quantize(torch.randn((n, k), dtype=dtype, device=device))

    alpha_value = 0.375
    alpha = torch.tensor([alpha_value], dtype=torch.float32, device=device)
    out = cutlass_scaled_fp4_mm(
        a_packed, b_packed, a_scales, b_scales, alpha, out_dtype=dtype
    )
    assert_fp4_mm_close(out, a_packed, a_scales, b_packed, b_scales, alpha_value)


@pytest.mark.parametrize("dtype", [torch.bfloat16], ids=dtype_id)
@torch.inference_mode()
def test_mxfp4_gemm_with_xpu_quant(dtype: torch.dtype) -> None:
    """The XPU quantizer's outputs feed the GEMM as-is, with no relayout."""
    torch.manual_seed(42)
    m, n, k = 150, 128, 128

    a_packed, a_scales = sgl_per_token_group_quant_fp4(
        torch.randn((m, k), dtype=dtype, device=device)
    )
    b_packed, b_scales = sgl_per_token_group_quant_fp4(
        torch.randn((n, k), dtype=dtype, device=device)
    )

    out = cutlass_scaled_fp4_mm(
        a_packed, b_packed, a_scales, b_scales, None, out_dtype=dtype
    )
    assert_fp4_mm_close(out, a_packed, a_scales, b_packed, b_scales)


def mn_major_view(scales: torch.Tensor) -> torch.Tensor:
    """An (mn, k / 32) view with strides (1, round_up(mn, 4)) of a
    (k / 32, pitch) buffer: the layout the kernel reads in place."""
    mn, groups = scales.shape
    pitch = (mn + 3) // 4 * 4
    buf = torch.zeros((groups, pitch), device=scales.device, dtype=scales.dtype)
    buf[:, :mn].copy_(scales.t())
    return buf[:, :mn].t()


@pytest.mark.parametrize("dtype", DTYPES, ids=dtype_id)
@pytest.mark.parametrize(
    "shape",
    [(1, 256, 128), (10, 512, 1024), (33, 128, 160), (150, 256, 256)],
    ids=lambda s: "x".join(map(str, s)),
)
@torch.inference_mode()
def test_mxfp4_gemm_mn_major_scales(
    dtype: torch.dtype, shape: tuple[int, int, int]
) -> None:
    """Scales passed as MN-major views are read in place and give the same
    result as row-major scales."""
    torch.manual_seed(42)
    m, n, k = shape
    a_packed, a_scales = sgl_per_token_group_quant_fp4(
        torch.randn((m, k), dtype=dtype, device=device)
    )
    b_packed, b_scales = quantize(torch.randn((n, k), dtype=dtype, device=device))
    a_scales_mn, b_scales_mn = mn_major_view(a_scales), mn_major_view(b_scales)
    assert a_scales_mn.stride(0) == 1 and torch.equal(a_scales_mn, a_scales)

    out_rm = cutlass_scaled_fp4_mm(
        a_packed, b_packed, a_scales, b_scales, None, out_dtype=dtype
    )
    out_mn = cutlass_scaled_fp4_mm(
        a_packed, b_packed, a_scales_mn, b_scales_mn, None, out_dtype=dtype
    )
    torch.testing.assert_close(out_mn, out_rm, atol=0, rtol=0)

    assert_fp4_mm_close(out_mn, a_packed, a_scales, b_packed, b_scales)


@pytest.mark.parametrize("dtype", [torch.bfloat16], ids=dtype_id)
@torch.inference_mode()
def test_mxfp4_gemm_mn_major_scales_unaligned(dtype: torch.dtype) -> None:
    """An MN-major view whose base is not 64-byte aligned cannot be read in
    place by the block-2D scale load; the op must fall back to the transpose
    and still give the row-major result."""
    torch.manual_seed(42)
    m, n, k = 10, 512, 1024
    a_packed, a_scales = sgl_per_token_group_quant_fp4(
        torch.randn((m, k), dtype=dtype, device=device)
    )
    b_packed, b_scales = quantize(torch.randn((n, k), dtype=dtype, device=device))

    def unaligned_mn_major(scales: torch.Tensor) -> torch.Tensor:
        # MN-major view one group-row into a (groups + 1, pitch) buffer: the base
        # sits pitch bytes in, which is not a multiple of 64 for these pitches.
        mn, groups = scales.shape
        pitch = (mn + 3) // 4 * 4 + 4
        buf = torch.zeros((groups + 1, pitch), device=scales.device, dtype=scales.dtype)
        buf[1:, :mn].copy_(scales.t())
        view = buf[1:, :mn].t()
        assert view.stride() == (1, pitch) and view.data_ptr() % 64 != 0
        return view

    expected = cutlass_scaled_fp4_mm(
        a_packed, b_packed, a_scales, b_scales, None, out_dtype=dtype
    )
    out = cutlass_scaled_fp4_mm(
        a_packed,
        b_packed,
        unaligned_mn_major(a_scales),
        unaligned_mn_major(b_scales),
        None,
        out_dtype=dtype,
    )
    torch.testing.assert_close(out, expected, atol=0, rtol=0)


# One shape per compiled tile, as `pick_mxfp4_tile` selects them on a 32-Xe-core
# CRI (other core counts can select other tiles; the result is checked against the
# reference either way). k = WG_K + 32, so the K loop runs twice and its second
# step is partial (32 of WG_K).
TILE_SHAPES = [
    (1, 4096, 1056),  # 4x128x1024
    (1, 128, 1056),  # 4x32x1024
    (5, 4096, 1056),  # 16x128x1024
    (5, 640, 1056),  # 16x32x1024
    (24, 2304, 288),  # 32x128x256
    (24, 1152, 544),  # 64x64x512
    (96, 2304, 288),  # 128x128x256
    (33, 8192, 288),  # 128x256x256
    (150, 4608, 160),  # 256x256x128
    (1100, 2048, 160),  # 512x256x128
]


@pytest.mark.parametrize("dtype", DTYPES, ids=dtype_id)
@pytest.mark.parametrize("shape", TILE_SHAPES, ids=lambda s: "x".join(map(str, s)))
@torch.inference_mode()
def test_mxfp4_gemm_tiles_multi_k(
    dtype: torch.dtype, shape: tuple[int, int, int]
) -> None:
    """Every compiled tile, with a multi-step K loop ending on a partial step."""
    torch.manual_seed(42)
    m, n, k = shape
    a_packed, a_scales = quantize(torch.randn((m, k), dtype=dtype, device=device))
    b_packed, b_scales = quantize(torch.randn((n, k), dtype=dtype, device=device))

    out = cutlass_scaled_fp4_mm(
        a_packed, b_packed, a_scales, b_scales, None, out_dtype=dtype
    )
    assert_fp4_mm_close(out, a_packed, a_scales, b_packed, b_scales)


@torch.inference_mode()
def test_mxfp4_gemm_tolerance_catches_wrong_scale() -> None:
    """Sensitivity of the derived bound: one UE8M0 weight scale off by one
    exponent (a 2x error in a single 32-wide K group of a single output column)
    must fail it, for the least precise output dtype."""
    torch.manual_seed(42)
    m, n, k = 10, 512, 1024
    a_packed, a_scales = quantize(
        torch.randn((m, k), dtype=torch.bfloat16, device=device)
    )
    b_packed, b_scales = quantize(
        torch.randn((n, k), dtype=torch.bfloat16, device=device)
    )
    out = cutlass_scaled_fp4_mm(
        a_packed, b_packed, a_scales, b_scales, None, out_dtype=torch.bfloat16
    )
    assert fp4_mm_error_ratio(out, a_packed, a_scales, b_packed, b_scales) <= 1.0

    wrong = b_scales.clone()
    wrong[7, 3] += 1  # column 7, K group 3: scale doubled
    out_wrong = cutlass_scaled_fp4_mm(
        a_packed, b_packed, a_scales, wrong, None, out_dtype=torch.bfloat16
    )
    assert fp4_mm_error_ratio(out_wrong, a_packed, a_scales, b_packed, b_scales) > 1.0


# (m, n, k) for graph capture: a decode shape (16x128x1024 tile) and a prefill
# shape (512x256x128 tile, K loop of two steps), as picked on a 32-Xe-core CRI.
GRAPH_SHAPES = [(10, 4096, 1024), (1100, 2048, 160)]


@pytest.mark.parametrize("layout", ["row_major", "mn_major"])
@pytest.mark.parametrize("shape", GRAPH_SHAPES, ids=lambda s: "x".join(map(str, s)))
@torch.inference_mode()
def test_mxfp4_gemm_graph_capture_replay(
    shape: tuple[int, int, int], layout: str
) -> None:
    """The op captured in an XPU graph and replayed with new inputs and scales
    written in place: the shape-picked tile, the per-call scale transposes
    (row-major) and the in-place scale surfaces (MN-major) must all follow the
    new data, checked against the reference after every replay."""
    torch.manual_seed(42)
    m, n, k = shape
    dtype = torch.bfloat16

    def operands():
        a_q, a_s = quantize(torch.randn((m, k), dtype=dtype, device=device))
        b_q, b_s = quantize(torch.randn((n, k), dtype=dtype, device=device))
        return a_q, a_s, b_q, b_s

    a_q, a_s, b_q, b_s = operands()
    if layout == "mn_major":
        a_s, b_s = mn_major_view(a_s), mn_major_view(b_s)

    def call():
        return cutlass_scaled_fp4_mm(a_q, b_q, a_s, b_s, None, out_dtype=dtype)

    call()  # eager warm-up outside the capture
    torch.xpu.synchronize()
    graph = torch.xpu.XPUGraph()
    with torch.xpu.graph(graph):
        out = call()

    for _ in range(2):
        new_a_q, new_a_s, new_b_q, new_b_s = operands()
        a_q.copy_(new_a_q)
        a_s.copy_(new_a_s)  # into the MN-major view's buffer for "mn_major"
        b_q.copy_(new_b_q)
        b_s.copy_(new_b_s)
        graph.replay()
        torch.xpu.synchronize()
        assert_fp4_mm_close(out, new_a_q, new_a_s, new_b_q, new_b_s)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
