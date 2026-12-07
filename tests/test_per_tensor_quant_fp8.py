import itertools
import sys
from typing import Optional, Tuple

import pytest
import torch
import utils
from sgl_kernel import sgl_per_tensor_quant_fp8

device = utils.get_device()
ref_device = utils.get_reference_device()


def sglang_scaled_fp8_quant(
    input: torch.Tensor,
    fp8_dtype: torch.dtype,
    scale: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    output = torch.empty_like(input, device=input.device, dtype=fp8_dtype)
    is_static = True
    if scale is None:
        scale = torch.zeros(1, device=input.device, dtype=torch.float32)
        is_static = False
    sgl_per_tensor_quant_fp8(input, output, scale, is_static)

    return output, scale


def torch_scaled_fp8_quant(tensor, inv_scale, fp8_dtype):
    # The reference implementation that fully aligns to
    # the kernel being tested.
    finfo = torch.finfo(fp8_dtype)
    # Mirrors the kernel's eps; e5m2's tiny scale makes it change rounding.
    scale = 1.0 / (inv_scale + 1e-8)
    qweight = (tensor.to(torch.float32) * scale).clamp(min=finfo.min, max=finfo.max)
    qweight = qweight.to(fp8_dtype)
    return qweight


@pytest.mark.parametrize(
    "num_tokens,hidden_dim",
    list(
        itertools.product(
            [1, 128, 256, 512, 1024],
            [512, 2048, 4096, 5120, 8192],
        )
    ),
)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("fp8_dtype", [torch.float8_e4m3fn, torch.float8_e5m2])
def test_per_tensor_quant_compare_implementations(
    num_tokens: int,
    hidden_dim: int,
    dtype: torch.dtype,
    fp8_dtype: torch.dtype,
):
    torch.manual_seed(42)
    x = torch.rand((num_tokens, hidden_dim), dtype=dtype, device=ref_device)

    sglang_out, sglang_scale = sglang_scaled_fp8_quant(x.to(device), fp8_dtype)
    torch_out = torch_scaled_fp8_quant(x, sglang_scale.to(ref_device), fp8_dtype)

    torch.testing.assert_close(
        sglang_scale.cpu(),
        (x.float().abs().max() / torch.finfo(fp8_dtype).max).reshape(1).cpu(),
    )
    torch.testing.assert_close(
        sglang_out.cpu().float(), torch_out.cpu().float(), rtol=1e-2, atol=1e-2
    )

    scale = torch.rand(1, dtype=torch.float32, device=device)
    sglang_out, sglang_scale = sglang_scaled_fp8_quant(x.to(device), fp8_dtype, scale)
    torch_out = torch_scaled_fp8_quant(x, scale.to(ref_device), fp8_dtype)

    torch.testing.assert_close(
        sglang_out.cpu().float(), torch_out.cpu().float(), rtol=1e-2, atol=1e-2
    )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
