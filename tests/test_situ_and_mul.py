"""Tests for situ_and_mul (Kimi-K3 SiTU activation)."""

import sys
from typing import Optional

import pytest
import sgl_kernel
import torch
import utils

device = utils.get_device()


def situ_and_mul_ref(
    x: torch.Tensor, beta: float, linear_beta: Optional[float]
) -> torch.Tensor:
    # Mirrors SituAndMul.forward_native in python/sglang/srt/layers/activation.py.
    d = x.shape[-1] // 2
    gate = x[..., :d].float()
    up = x[..., d:].float()
    gate = beta * torch.tanh(gate / beta) * torch.sigmoid(gate)
    if linear_beta is not None:
        up = linear_beta * torch.tanh(up / linear_beta)
    return (gate * up).to(x.dtype)


# 512 and 1024 are reduced and full Kimi-K3 MoE intermediate sizes; 100 and 129 hit the
# narrow-vector and scalar fallbacks.
@pytest.mark.parametrize("dim", [100, 129, 512, 1024, 2048, 18432])
@pytest.mark.parametrize("num_tokens", [1, 7, 256])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("beta,linear_beta", [(4.0, 25.0), (4.0, None), (1.0, 2.0)])
def test_situ_and_mul(dim, num_tokens, dtype, beta, linear_beta):
    torch.manual_seed(0)
    # Scale 8 so both tanh softcaps leave their linear region.
    x = (torch.randn(num_tokens, 2 * dim, dtype=torch.float32) * 8).to(dtype)
    ref = situ_and_mul_ref(x, beta, linear_beta)

    out = sgl_kernel.situ_and_mul(x.to(device), beta=beta, linear_beta=linear_beta)

    tol = {torch.float32: 1e-5, torch.float16: 2e-3, torch.bfloat16: 1.6e-2}[dtype]
    torch.testing.assert_close(out.cpu(), ref, rtol=tol, atol=tol)


# Small inputs exercise the fast-tanh series branch used for 2-byte dtypes.
@pytest.mark.parametrize("scale", [1e-4, 1e-2, 0.5])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_situ_and_mul_small_inputs(scale, dtype):
    torch.manual_seed(0)
    x = (torch.randn(64, 2 * 1024, dtype=torch.float32) * scale).to(dtype)
    ref = situ_and_mul_ref(x, 4.0, 25.0)
    out = sgl_kernel.situ_and_mul(x.to(device), beta=4.0, linear_beta=25.0).cpu()
    rtol = {torch.float16: 2e-3, torch.bfloat16: 1.6e-2}[dtype]
    torch.testing.assert_close(out, ref, rtol=rtol, atol=0)


def test_situ_and_mul_3d_with_out():
    x = torch.randn(2, 5, 2 * 256, dtype=torch.bfloat16, device=device) * 8
    out = torch.empty(2, 5, 256, dtype=torch.bfloat16, device=device)
    sgl_kernel.situ_and_mul(x, out=out, beta=4.0, linear_beta=25.0)
    ref = situ_and_mul_ref(x.cpu(), 4.0, 25.0)
    torch.testing.assert_close(out.cpu(), ref, rtol=1.6e-2, atol=1.6e-2)


def _offset_view(numel: int, shape, dtype: torch.dtype) -> torch.Tensor:
    # Contiguous view one element into a fresh buffer: its address is 2 bytes past
    # a 16-byte boundary for 2-byte dtypes, so 16-byte vector accesses would be misaligned.
    return torch.empty(numel + 1, dtype=dtype, device=device)[1:].view(shape)


# 1024 is the Kimi-K3 MoE intermediate size; both dims pick 16-byte vectors when aligned.
@pytest.mark.parametrize("dim", [1024, 8192])
@pytest.mark.parametrize("misaligned", ["input", "out", "both"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("linear_beta", [25.0, None])
def test_situ_and_mul_misaligned(dim, misaligned, dtype, linear_beta):
    torch.manual_seed(0)
    num_tokens = 64
    x_cpu = (torch.randn(num_tokens, 2 * dim, dtype=torch.float32) * 8).to(dtype)
    ref = situ_and_mul_ref(x_cpu, 4.0, linear_beta)

    if misaligned in ("input", "both"):
        x = _offset_view(num_tokens * 2 * dim, (num_tokens, 2 * dim), dtype)
        x.copy_(x_cpu)
    else:
        x = x_cpu.to(device)
    if misaligned in ("out", "both"):
        out = _offset_view(num_tokens * dim, (num_tokens, dim), dtype)
    else:
        out = torch.empty(num_tokens, dim, dtype=dtype, device=device)
    assert x.is_contiguous() and out.is_contiguous()
    if misaligned in ("input", "both"):
        assert x.data_ptr() % 16 != 0
    if misaligned in ("out", "both"):
        assert out.data_ptr() % 16 != 0

    sgl_kernel.situ_and_mul(x, out=out, beta=4.0, linear_beta=linear_beta)

    tol = {torch.float16: 2e-3, torch.bfloat16: 1.6e-2}[dtype]
    torch.testing.assert_close(out.cpu(), ref, rtol=tol, atol=tol)


# No rows, and rows with a zero-width last dim (which once divided by zero on the host).
@pytest.mark.parametrize("shape", [(0, 2 * 512), (4, 0), (2, 5, 0)])
def test_situ_and_mul_empty(shape):
    x = torch.empty(shape, dtype=torch.bfloat16, device=device)
    expected = shape[:-1] + (shape[-1] // 2,)
    assert sgl_kernel.situ_and_mul(x, beta=4.0, linear_beta=25.0).shape == expected
    out = torch.empty(expected, dtype=torch.bfloat16, device=device)
    sgl_kernel.situ_and_mul(x, out=out, beta=4.0, linear_beta=None)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
