import math

import pytest
import torch
import torch.nn.functional as F
from sgl_kernel import hadamard_transform


def _fwht(x: torch.Tensor) -> torch.Tensor:
    """Unnormalized Walsh-Hadamard transform over the last dim (Sylvester order).

    O(n log n) butterfly; avoids materializing the n x n matrix (4 GiB at 32768).
    """
    n = x.shape[-1]
    h = 1
    while h < n:
        x = x.reshape(-1, n // (2 * h), 2, h)
        x = torch.stack((x[:, :, 0] + x[:, :, 1], x[:, :, 0] - x[:, :, 1]), dim=2)
        h *= 2
    return x.reshape(-1, n)


def _ref_torch_impl(x: torch.Tensor, scale: float = 1.0) -> torch.Tensor:
    # min log_dim of 3 matches the kernel, which always pads up to dim >= 8.
    x_shape = x.shape
    dim = x.shape[-1]
    x = x.reshape(-1, dim)
    log_dim = max(3, math.ceil(math.log2(max(dim, 1))))
    dim_padded = 1 << log_dim
    if dim != dim_padded:
        x = F.pad(x, (0, dim_padded - dim))
    out = (_fwht(x.float()) * scale).to(x.dtype)
    if dim_padded != dim:
        out = out[:, :dim]
    return out.reshape(x_shape)


def _setup_inputs(bs: int, dim: int, dtype: torch.dtype) -> torch.Tensor:
    torch.manual_seed(0)
    stream = torch.xpu.Stream()
    torch.xpu.set_stream(stream)
    return torch.randn(bs, dim, device="xpu", dtype=dtype)


def _tol(dtype: torch.dtype) -> tuple[float, float]:
    """Per-dtype tolerances for FP32-accumulated FWHT cast back to `dtype`."""
    if dtype == torch.float32:
        return 3e-4, 3e-3
    if dtype == torch.bfloat16:
        return 1e-2, 5e-2
    return 3e-3, 5e-3


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize(
    "dim",
    [1, 2, 4, 8, 16, 32, 36, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768],
)
@torch.inference_mode()
def test_hadamard_transform(dim: int, dtype: torch.dtype) -> None:
    if not torch.xpu.is_available():
        pytest.skip("XPU is required for SYCL hadamard accuracy comparison")

    rtol, atol = _tol(dtype)

    batch_size = 15
    x = _setup_inputs(batch_size, dim, dtype)

    scale = 1 / math.sqrt(dim)

    out_sycl = hadamard_transform(x, scale=scale)
    out_ref = _ref_torch_impl(x, scale=scale)

    torch.testing.assert_close(
        out_sycl.float(),
        out_ref.float(),
        rtol=rtol,
        atol=atol,
        msg="SYCL hadamard output mismatch vs torch reference",
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("dim", [1000, 17000])
@torch.inference_mode()
def test_hadamard_large_non_pow2(dim: int, dtype: torch.dtype) -> None:
    if not torch.xpu.is_available():
        pytest.skip("XPU is required for SYCL hadamard accuracy comparison")

    rtol, atol = _tol(dtype)
    x = _setup_inputs(5, dim, dtype)
    scale = 1.0 / math.sqrt(dim)
    out_sycl = hadamard_transform(x, scale=scale)
    out_ref = _ref_torch_impl(x, scale=scale)
    torch.testing.assert_close(out_sycl.float(), out_ref.float(), rtol=rtol, atol=atol)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("dim", [256, 1024, 16384])
@torch.inference_mode()
def test_hadamard_unaligned_1d(dim: int, dtype: torch.dtype) -> None:
    if not torch.xpu.is_available():
        pytest.skip("XPU is required for SYCL hadamard accuracy comparison")

    rtol, atol = _tol(dtype)
    torch.manual_seed(0)
    buf = torch.randn(dim + 1, device="xpu", dtype=dtype)
    x = buf[1:]  # contiguous 1D slice offset from 16B base alignment
    scale = 1.0 / math.sqrt(dim)
    out_sycl = hadamard_transform(x, scale=scale)
    out_ref = _ref_torch_impl(x, scale=scale)
    torch.testing.assert_close(out_sycl.float(), out_ref.float(), rtol=rtol, atol=atol)


@torch.inference_mode()
def test_hadamard_shapes_and_empty() -> None:
    if not torch.xpu.is_available():
        pytest.skip("XPU is required for SYCL hadamard tests")

    x_empty = torch.empty((0, 64), device="xpu", dtype=torch.bfloat16)
    out_empty = hadamard_transform(x_empty, scale=0.125)
    assert out_empty.shape == (0, 64)
    assert out_empty.dtype == torch.bfloat16

    x_3d = torch.randn(2, 5, 64, device="xpu", dtype=torch.bfloat16)
    out_3d = hadamard_transform(x_3d, scale=0.125)
    rtol, atol = _tol(torch.bfloat16)
    torch.testing.assert_close(
        out_3d.float(), _ref_torch_impl(x_3d, scale=0.125).float(), rtol=rtol, atol=atol
    )


@torch.inference_mode()
def test_hadamard_invalid_inputs() -> None:
    if not torch.xpu.is_available():
        pytest.skip("XPU is required for SYCL hadamard tests")

    with pytest.raises((RuntimeError, ValueError)):
        hadamard_transform(torch.tensor(1.0, device="xpu", dtype=torch.float32), 1.0)
    with pytest.raises((RuntimeError, ValueError)):
        hadamard_transform(torch.empty((2, 0), device="xpu", dtype=torch.bfloat16), 1.0)
    with pytest.raises((RuntimeError, ValueError)):
        hadamard_transform(
            torch.empty((2, 32769), device="xpu", dtype=torch.bfloat16), 1.0
        )
    with pytest.raises((RuntimeError, ValueError)):
        hadamard_transform(
            torch.randn(4, 65, device="xpu", dtype=torch.bfloat16)[:, :64], 1.0
        )
    with pytest.raises((RuntimeError, ValueError)):
        hadamard_transform(torch.randn(4, 64, device="xpu", dtype=torch.float64), 1.0)


@pytest.mark.parametrize("dim", [4096, 16384])
@torch.inference_mode()
def test_hadamard_graph_capture(dim: int) -> None:
    if not torch.xpu.is_available():
        pytest.skip("XPU is required for SYCL hadamard graph capture test")

    torch.manual_seed(0)
    x = torch.randn(4, dim, device="xpu", dtype=torch.bfloat16)
    scale = 1.0 / math.sqrt(dim)

    # Warmup before capture
    _ = hadamard_transform(x, scale=scale)
    torch.xpu.synchronize()

    g = torch.xpu.XPUGraph()
    with torch.xpu.graph(g):
        out = hadamard_transform(x, scale=scale)

    new_x = torch.randn(4, dim, device="xpu", dtype=torch.bfloat16)
    x.copy_(new_x)
    g.replay()
    torch.xpu.synchronize()

    out_ref = _ref_torch_impl(new_x, scale=scale)
    rtol, atol = _tol(torch.bfloat16)
    torch.testing.assert_close(out.float(), out_ref.float(), rtol=rtol, atol=atol)


@pytest.mark.parametrize("batch,dim", [(1100, 16384), (600, 32768)])
@torch.inference_mode()
def test_hadamard_2pass_chunked_large_batch(batch: int, dim: int) -> None:
    if not torch.xpu.is_available():
        pytest.skip("XPU is required for SYCL hadamard chunked 2-pass test")

    # Exceeds the 64 MiB fp32 workspace cap (1024 rows at dim=16384, 512 rows at dim=32768).
    x = _setup_inputs(batch, dim, torch.bfloat16)
    scale = 1.0 / math.sqrt(dim)
    out_sycl = hadamard_transform(x, scale=scale)
    out_ref = _ref_torch_impl(x, scale=scale)
    rtol, atol = _tol(torch.bfloat16)
    torch.testing.assert_close(out_sycl.float(), out_ref.float(), rtol=rtol, atol=atol)


if __name__ == "__main__":
    pytest.main([__file__])
