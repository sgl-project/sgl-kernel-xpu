import pytest
import torch
from sgl_kernel import moe_sum, moe_sum_reduce


def _rtol_atol(dtype):
    # FP32 accumulation over topk <= 8, then single cast to output dtype:
    # rtol covers output dtype rounding (2 * ULP); atol covers near-zero cancellation.
    if dtype == torch.float32:
        return 1e-5, 1e-6
    if dtype == torch.float16:
        return 1e-3, 5e-4
    return 1.6e-2, 1e-3


@pytest.mark.parametrize("num_tokens", [1, 5, 16, 128])
@pytest.mark.parametrize("num_experts", [4, 8, 32, 128])
@pytest.mark.parametrize("top_k", [2, 4, 8])
@pytest.mark.parametrize("hidden_dims", [16, 32, 64, 2048])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_moe_sum_reduce(num_tokens, num_experts, top_k, hidden_dims, dtype):
    torch.manual_seed(41)

    def moe_sum_reduce_reference(inp, scaling):
        if inp.dim() == 3:
            out = (inp.float().sum(dim=1) * float(scaling)).to(inp.dtype)
        elif inp.dim() == 2:
            out = (inp.float() * float(scaling)).to(inp.dtype)
        else:
            raise ValueError(f"Unexpected input dim {inp.dim()}")
        return out

    inp = torch.randn((num_tokens, top_k, hidden_dims), dtype=dtype)
    scaling = 1.0 / float(top_k)
    expected = moe_sum_reduce_reference(inp, scaling)

    device = "xpu"
    inp_xpu = inp.clone().to(device)
    output_xpu = torch.empty((num_tokens, hidden_dims), device=device, dtype=dtype)
    moe_sum_reduce(inp_xpu, output_xpu, scaling)
    rtol, atol = _rtol_atol(dtype)
    torch.testing.assert_close(output_xpu.to("cpu"), expected, rtol=rtol, atol=atol)


@pytest.mark.parametrize("num_tokens", [0, 1, 7, 32])
@pytest.mark.parametrize("top_k", [1, 2, 3, 4, 8])
@pytest.mark.parametrize("hidden_dims", [15, 20, 1024, 4096, 8192])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_moe_sum_topk_and_wide_hidden(num_tokens, top_k, hidden_dims, dtype):
    """Cover moe_sum across topk=1,2,3,4,8, wide hidden_size > 1024, odd tails, and empty tensors."""
    torch.manual_seed(42)
    device = "xpu"
    inp = torch.randn((num_tokens, top_k, hidden_dims), device=device, dtype=dtype)
    out = torch.empty((num_tokens, hidden_dims), device=device, dtype=dtype)
    moe_sum(inp, out)
    expected = inp.float().sum(dim=1).to(dtype)
    rtol, atol = _rtol_atol(dtype)
    torch.testing.assert_close(out, expected, rtol=rtol, atol=atol)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("slice_offset", [0, 1, 4])
def test_moe_sum_alignment_tiers(dtype, slice_offset):
    """Exercise 16B, 8B, and scalar VEC=1 alignment tiers via sliced views."""
    torch.manual_seed(43)
    device = "xpu"
    hidden_dims = 64
    base_in = torch.randn(
        (4, 3, hidden_dims + slice_offset), device=device, dtype=dtype
    )
    base_out = torch.empty((4, hidden_dims + slice_offset), device=device, dtype=dtype)
    inp = base_in[:, :, slice_offset:]
    out = base_out[:, slice_offset:]
    moe_sum_reduce(inp, out, 0.5)
    expected = (inp.float().sum(dim=1) * 0.5).to(dtype)
    rtol, atol = _rtol_atol(dtype)
    torch.testing.assert_close(out, expected, rtol=rtol, atol=atol)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_moe_sum_wide_stride(dtype):
    """Unused outer stride > 2^31 must not truncate in launcher or kernel."""
    torch.manual_seed(44)
    device = "xpu"
    hidden_dims = 64
    wide_stride = (1 << 31) + 128

    base_in = torch.randn((3, hidden_dims), device=device, dtype=dtype)
    strided_in = torch.as_strided(
        base_in, size=(1, 3, hidden_dims), stride=(wide_stride, hidden_dims, 1)
    )
    base_out = torch.empty((hidden_dims,), device=device, dtype=dtype)
    strided_out = torch.as_strided(
        base_out, size=(1, hidden_dims), stride=(wide_stride, 1)
    )

    moe_sum_reduce(strided_in, strided_out, 0.25)
    expected = (base_in.float().sum(dim=0, keepdim=True) * 0.25).to(dtype)
    rtol, atol = _rtol_atol(dtype)
    torch.testing.assert_close(strided_out, expected, rtol=rtol, atol=atol)


def test_moe_sum_rejects_invalid_inputs():
    device = "xpu"
    inp = torch.randn((2, 3, 16), device=device, dtype=torch.bfloat16)
    with pytest.raises(RuntimeError):
        moe_sum(inp, torch.empty((2, 16), device=device, dtype=torch.float16))
    with pytest.raises(RuntimeError):
        moe_sum(inp, torch.empty((3, 16), device=device, dtype=torch.bfloat16))
    with pytest.raises(RuntimeError):
        moe_sum(inp, torch.empty((2, 32), device=device, dtype=torch.bfloat16))
    with pytest.raises(RuntimeError):
        moe_sum(
            torch.randn((2, 3, 16), device=device, dtype=torch.float64),
            torch.empty((2, 16), device=device, dtype=torch.float64),
        )
    with pytest.raises(RuntimeError):
        moe_sum(
            inp.transpose(1, 2),
            torch.empty((2, 3), device=device, dtype=torch.bfloat16),
        )
    with pytest.raises(RuntimeError):
        moe_sum(
            torch.randn((2, 16), device=device, dtype=torch.bfloat16),
            torch.empty((2, 16), device=device, dtype=torch.bfloat16),
        )
    with pytest.raises(RuntimeError):
        moe_sum(inp, torch.empty((2, 16), device="cpu", dtype=torch.bfloat16))


def test_moe_sum_xpu_graph():
    device = "xpu"
    torch.manual_seed(13)
    inp = torch.randn((16, 8, 1024), device=device, dtype=torch.bfloat16)

    for op_name in ["moe_sum", "moe_sum_reduce"]:
        eo = torch.empty((16, 1024), device=device, dtype=torch.bfloat16)
        go = torch.empty_like(eo)

        def call(out):
            if op_name == "moe_sum":
                moe_sum(inp, out)
            else:
                moe_sum_reduce(inp, out, 0.5)

        call(eo)
        graph = torch.xpu.XPUGraph()
        with torch.xpu.graph(graph):
            call(go)
        go.zero_()
        graph.replay()
        torch.xpu.synchronize()
        assert torch.equal(go, eo)
