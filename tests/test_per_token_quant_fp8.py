import itertools
import sys
from typing import Optional, Tuple

import pytest
import torch
import utils
from sgl_kernel import sgl_per_tensor_quant_fp8, sgl_per_token_quant_fp8

device = utils.get_device()
# XPU is never HIP/ROCm, so the fp8 dtype is always e4m3fn (matches the sibling
# test_per_tensor_quant_fp8.py, and avoids importing sglang which isn't
# installed in the kernel CI image).
fp8_type_ = torch.float8_e4m3fn


def torch_per_token_quant_fp8(tensor, inv_scale):
    # The reference implementation that fully aligns to
    # the kernel being tested.
    finfo = torch.finfo(torch.float8_e4m3fn)
    inv_scale = inv_scale.view(-1, 1)
    scale = inv_scale.reciprocal()
    qweight = (tensor.to(torch.float32) * scale).clamp(min=finfo.min, max=finfo.max)
    qweight = qweight.to(torch.float8_e4m3fn)
    return qweight


def sglang_per_token_quant_fp8(
    input: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    scale = torch.zeros(input.size(0), device=input.device, dtype=torch.float32)
    output = torch.empty_like(input, device=input.device, dtype=fp8_type_)

    sgl_per_token_quant_fp8(input, output, scale)
    scale = scale.reshape(-1, 1)

    return output, scale


# num_tokens sweep spans both kernels: small batches (<=512) take the
# work-group-per-token path; large batches (8192) take the sub-group-per-token
# warp path. hidden_dims include non-16-divisible sizes to exercise the
# vec-width fallback.
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize(
    "num_tokens,hidden_dim",
    list(
        itertools.product(
            [1, 128, 256, 512, 8192],
            [512, 1076, 1368, 2048, 4096, 5120, 8192],
        )
    ),
)
def test_per_token_quant_compare_implementations(
    dtype: torch.dtype,
    num_tokens: int,
    hidden_dim: int,
):
    torch.manual_seed(42)
    x = torch.rand((num_tokens, hidden_dim), dtype=dtype, device=device)

    sglang_out, sglang_scale = sglang_per_token_quant_fp8(x)
    torch_out = torch_per_token_quant_fp8(x, sglang_scale)

    torch.testing.assert_close(
        sglang_out.float(), torch_out.float(), rtol=1e-3, atol=1e-3
    )


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize(
    "num_tokens,hidden_dim",
    [
        (4, 1),
        (4, 3),
        (4, 7),
        (4, 1023),
        (8192, 1),
        (8192, 7),
        (8192, 1023),
    ],
)
@pytest.mark.parametrize("offset_elems", [0, 1])
def test_per_token_quant_odd_and_unaligned(
    dtype: torch.dtype,
    num_tokens: int,
    hidden_dim: int,
    offset_elems: int,
):
    """Exercise VEC_SIZE=1 fallback on odd widths and nonzero storage offsets."""
    torch.manual_seed(123)
    total = num_tokens * hidden_dim
    x_buf = torch.randn(total + offset_elems + 1, dtype=dtype, device=device)
    x = x_buf[offset_elems : offset_elems + total].view(num_tokens, hidden_dim)
    q_buf = torch.empty(total + offset_elems + 1, dtype=fp8_type_, device=device)
    q = q_buf[offset_elems : offset_elems + total].view(num_tokens, hidden_dim)
    s = torch.zeros(num_tokens, dtype=torch.float32, device=device)

    sgl_per_token_quant_fp8(x, q, s)

    finfo = torch.finfo(fp8_type_)
    ref_scale = x.float().abs().amax(dim=-1) / finfo.max
    torch.testing.assert_close(s, ref_scale, rtol=1e-5, atol=1e-6)

    ref_q = torch_per_token_quant_fp8(x, s)
    torch.testing.assert_close(
        q.view(torch.uint8), ref_q.view(torch.uint8), rtol=0, atol=0
    )


def test_fp8_e4m3_exact_byte_boundaries_and_no_double_rounding():
    """Verify bit-exact E4M3FN RTNE boundaries (zeros, subnormals, normals, ties, +-448)
    and no FP32->FP16->E4M3 double rounding on per-token and per-tensor paths."""
    # All E4M3FN values and midpoints (down to 2^-10) are exact in float16.
    # Anchor the row absmax at 448.0 so scale == 1.0f exactly.
    vals = [
        448.0,
        -448.0,
        0.0,
        -0.0,
        # Subnormal midpoints (step 2^-9 = 1/512; midpoints at odd * 2^-10)
        1.0 / 1024.0,  # tie -> even (0.0)
        3.0 / 1024.0,  # tie -> even (2/512)
        5.0 / 1024.0,  # tie -> even (4/512)
        7.0 / 1024.0,  # tie -> even (6/512)
        13.0 / 1024.0,  # tie -> even (12/512)
        15.0 / 1024.0,  # tie -> even (2^-6 = min normal)
        -1.0 / 1024.0,
        -15.0 / 1024.0,
        # 2^-6 normal boundary and adjacent values
        1.0 / 64.0,
        (1.0 / 64.0) - (1.0 / 2048.0),
        (1.0 / 64.0) + (1.0 / 2048.0),
        # Normal midpoints
        1.0625,  # midpoint between 1.0 and 1.125 -> 1.0 (even)
        1.1875,  # midpoint between 1.125 and 1.25 -> 1.25 (even)
        1.3125,  # midpoint between 1.25 and 1.375 -> 1.25 (even)
        -1.0625,
        -1.1875,
        432.0,  # midpoint between 416 and 448 -> 448 (wait: 416=1.625*2^8 m=5, 448=1.75*2^8 m=6 even)
        -432.0,
        # Adjacent to normal midpoint
        1.0625 + 1.0 / 1024.0,
        1.0625 - 1.0 / 1024.0,
    ]
    x = torch.tensor([vals], dtype=torch.float16, device=device)
    q, s = sglang_per_token_quant_fp8(x)
    assert s.item() == 1.0
    ref_bytes = x.float().to(fp8_type_).view(torch.uint8)
    torch.testing.assert_close(q.view(torch.uint8), ref_bytes, rtol=0, atol=0)

    # Double-rounding regression: 1.0625 / 0.9999 = 1.0626062... > 1.0625,
    # which rounds directly to 1.125 in E4M3FN, whereas FP32->FP16->E4M3 rounds
    # through 1.0625 (FP16) to 1.0.
    x_dr = torch.full((16,), 1.0625, dtype=torch.bfloat16, device=device)
    q_dr = torch.empty_like(x_dr, dtype=fp8_type_)
    s_dr = torch.tensor([0.9999], dtype=torch.float32, device=device)
    sgl_per_tensor_quant_fp8(x_dr, q_dr, s_dr, True)
    expected = torch.tensor(1.0625 / (0.9999 + 1e-8), dtype=torch.float32).to(fp8_type_)
    assert (q_dr.view(torch.uint8) == expected.view(torch.uint8).item()).all()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
