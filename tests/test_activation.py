# Adapted from https://github.com/flashinfer-ai/flashinfer/blob/4e8eb1879f9c3ba6d75511e5893183bf8f289a62/tests/test_activation.py

import sys

import pytest
import sgl_kernel
import torch
import utils

device = utils.get_device()
ref_device = utils.get_reference_device()


SILU_MUL_DIMS = [128, 256, 512, 768, 2048, 4096, 11008, 16384, 25600, 28672]
SEQ_LENS = [1, 2, 4, 8, 16, 32, 64, 128, 512]


def _check_fused_silu_mul(dim, batch_size, seq_len):
    x = torch.randn(batch_size, seq_len, 2 * dim).to(ref_device).to(torch.float16)
    y_ref = x[..., dim:] * torch.nn.functional.silu(x[..., :dim])
    y = sgl_kernel.silu_and_mul(x.to(device))
    torch.testing.assert_close(y_ref.cpu(), y.cpu(), rtol=1e-3, atol=1e-3)


@pytest.mark.parametrize("dim", SILU_MUL_DIMS)
@pytest.mark.parametrize("batch_size", [1, 2, 4, 8, 16])
@pytest.mark.parametrize("seq_len", SEQ_LENS)
def test_fused_silu_mul(dim, batch_size, seq_len):
    _check_fused_silu_mul(dim, batch_size, seq_len)


# batch_size=128 puts up to ~7.5 GB in the fp16 input alone (dim=28672,
# seq_len=512), before the reference and kernel outputs.
@utils.cri_only_large_shapes
@pytest.mark.parametrize("dim", SILU_MUL_DIMS)
@pytest.mark.parametrize("batch_size", [128])
@pytest.mark.parametrize("seq_len", SEQ_LENS)
def test_large_fused_silu_mul(dim, batch_size, seq_len):
    _check_fused_silu_mul(dim, batch_size, seq_len)


@pytest.mark.parametrize("dim", [128, 256, 512, 2048, 4096, 11008, 16384])
@pytest.mark.parametrize("batch_size", [1, 2, 4, 8, 16])
@pytest.mark.parametrize("seq_len", [1, 2, 4, 8, 16, 32, 64, 128, 512])
def test_fused_gelu_tanh_mul(dim, batch_size, seq_len):
    x = torch.randn(batch_size, seq_len, 2 * dim).to(ref_device).to(torch.float16)
    y_ref = x[..., dim:] * torch.nn.functional.gelu(x[..., :dim], approximate="tanh")
    y = sgl_kernel.gelu_tanh_and_mul(x.to(device))
    torch.testing.assert_close(y_ref.cpu(), y.cpu(), rtol=1e-3, atol=1e-3)


@pytest.mark.parametrize("dim", [128, 256, 512, 2048, 4096, 11008, 16384])
@pytest.mark.parametrize("batch_size", [1, 2, 4, 8, 16])
@pytest.mark.parametrize("seq_len", [1, 2, 4, 8, 16, 32, 64, 128, 512])
def test_fused_gelu_mul(dim, batch_size, seq_len):
    x = torch.randn(batch_size, seq_len, 2 * dim).to(ref_device).to(torch.float16)
    y_ref = x[..., dim:] * torch.nn.functional.gelu(x[..., :dim], approximate="none")
    y = sgl_kernel.gelu_and_mul(x.to(device))
    torch.testing.assert_close(y_ref.cpu(), y.cpu(), rtol=1e-3, atol=1e-3)


ACTIVATIONS = {
    "silu": (sgl_kernel.silu_and_mul, torch.nn.functional.silu),
    "gelu_tanh": (
        sgl_kernel.gelu_tanh_and_mul,
        lambda g: torch.nn.functional.gelu(g, approximate="tanh"),
    ),
    "gelu": (sgl_kernel.gelu_and_mul, torch.nn.functional.gelu),
}
DTYPE_TOLS = {torch.float16: 2e-3, torch.bfloat16: 2e-2}


def _act_and_mul_ref(x, act):
    dim = x.shape[-1] // 2
    xf = x.float()
    return (act(xf[..., :dim]) * xf[..., dim:]).to(x.dtype)


# (17, 128): last work-group is partially filled; dim 132 forces a narrower vector width.
@pytest.mark.parametrize("tokens,dim", [(17, 128), (17, 132), (3, 132)])
@pytest.mark.parametrize("dtype", list(DTYPE_TOLS))
@pytest.mark.parametrize("act_name", list(ACTIVATIONS))
def test_act_and_mul_row_packing_and_vec_fallback(tokens, dim, dtype, act_name):
    kernel, act = ACTIVATIONS[act_name]
    x = torch.randn(tokens, 2 * dim, dtype=dtype, device=ref_device)
    y = kernel(x.to(device))
    tol = DTYPE_TOLS[dtype]
    torch.testing.assert_close(
        y.cpu(), _act_and_mul_ref(x, act).cpu(), rtol=tol, atol=tol
    )


@pytest.mark.parametrize("tokens,dim", [(17, 128), (17, 132)])
@pytest.mark.parametrize("dtype", list(DTYPE_TOLS))
@pytest.mark.parametrize("act_name", list(ACTIVATIONS))
def test_act_and_mul_storage_offset(tokens, dim, dtype, act_name):
    kernel, act = ACTIVATIONS[act_name]
    # One-element offset leaves the views contiguous but not 16-byte aligned.
    in_buf = torch.randn(1 + tokens * 2 * dim, dtype=dtype, device=device)
    x = in_buf[1:].view(tokens, 2 * dim)
    out_buf = torch.zeros(1 + tokens * dim, dtype=dtype, device=device)
    out = out_buf[1:].view(tokens, dim)
    assert x.is_contiguous() and x.storage_offset() == 1
    assert out.is_contiguous() and out.storage_offset() == 1

    kernel(x, out)

    tol = DTYPE_TOLS[dtype]
    torch.testing.assert_close(
        out.cpu(), _act_and_mul_ref(x.cpu(), act), rtol=tol, atol=tol
    )
    assert out_buf[0].item() == 0


@pytest.mark.parametrize("tokens,dim", [(0, 128), (4, 0)])
@pytest.mark.parametrize("dtype", list(DTYPE_TOLS))
@pytest.mark.parametrize("act_name", list(ACTIVATIONS))
def test_act_and_mul_empty_output(tokens, dim, dtype, act_name):
    kernel, _ = ACTIVATIONS[act_name]
    x = torch.randn(tokens, 2 * dim, dtype=dtype, device=device)
    y = kernel(x)
    assert y.cpu().shape == (tokens, dim)

    out = torch.empty(tokens, dim, dtype=dtype, device=device)
    kernel(x, out)
    assert out.cpu().shape == (tokens, dim)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
