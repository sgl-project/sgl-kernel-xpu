# SPDX-License-Identifier: Apache-2.0
"""
Tests for MXFP4 (E2M1) Block-Scaled Grouped GEMM for MoE on Intel XPU

MXFP4 follows the OpenCompute MX (Microscaling) format specification:
- Data type: E2M1 (4-bit float with 2-bit exponent, 1-bit mantissa)
- Block size: 32 elements per scale factor
- Scale format: UE8M0 (unsigned 8-bit exponent-only, no mantissa)

Matrix Layout Requirements:
- Matrix A: (M, K) RowMajor, quantized along K, scales (M, K//32)
- Matrix B: (N, K) ColumnMajor (CUTLASS convention), quantized along K, scales (N, K//32)

Usage:
    pytest test_mxfp4_blockwise_moe.py -v
"""

import math

import pytest
import torch
from mxfp4_utils import dequantize_mxfp4_2d, quantize_mxfp4_2d
from utils import get_device

MXFP4_BLOCK_SIZE = 32
FLOAT4_E2M1_MAX = 6.0

kE2M1ToFloat = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float32
)

MNK_FACTORS = [
    (64, 64, 64),
    (64, 128, 128),
    (128, 256, 256),
    (256, 512, 512),
    (512, 512, 512),
]


def is_xpu_available() -> bool:
    return hasattr(torch, "xpu") and torch.xpu.is_available()


def is_cri_device() -> bool:
    """Check whether the current XPU device is CRI (Xe3P)."""
    if not is_xpu_available():
        return False
    try:
        from sgl_kernel import is_xe3_arch

        return is_xe3_arch()
    except ImportError:
        return False


def skip_if_no_xpu():
    if not is_xpu_available():
        pytest.skip("Intel XPU not available")


def skip_if_kernel_unavailable():
    try:
        from sgl_kernel import mxfp4_blockwise_scaled_grouped_mm
    except ImportError:
        pytest.skip("mxfp4_blockwise_scaled_grouped_mm kernel not available")


def quantize_to_e2m1(tensor: torch.Tensor) -> torch.Tensor:
    e2m1_values = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0],
        dtype=tensor.dtype,
        device=tensor.device,
    )
    sign = (tensor < 0).to(torch.uint8)
    abs_val = torch.clamp(tensor.abs(), max=6.0)
    abs_val_expanded = abs_val.unsqueeze(-1)
    e2m1_expanded = e2m1_values.view(*([1] * abs_val.dim()), -1)
    distances = (abs_val_expanded - e2m1_expanded).abs()
    indices = distances.argmin(dim=-1).to(torch.uint8)
    quantized = (sign << 3) | indices
    return quantized


def pack_fp4(tensor: torch.Tensor) -> torch.Tensor:
    assert tensor.shape[-1] % 2 == 0
    shape = tensor.shape[:-1] + (tensor.shape[-1] // 2, 2)
    paired = tensor.reshape(shape)
    packed = (paired[..., 0] & 0x0F) | ((paired[..., 1] & 0x0F) << 4)
    return packed.to(torch.uint8)


def unpack_fp4(packed: torch.Tensor) -> torch.Tensor:
    low = packed & 0x0F
    high = (packed >> 4) & 0x0F
    unpacked = torch.stack([low, high], dim=-1).reshape(*packed.shape[:-1], -1)
    return unpacked


def dequantize_e2m1(
    quantized: torch.Tensor, dtype: torch.dtype = torch.float32
) -> torch.Tensor:
    sign = ((quantized >> 3) & 1).to(torch.bool)
    magnitude_idx = (quantized & 0x07).to(torch.long)
    kE2M1 = kE2M1ToFloat.to(device=quantized.device)
    magnitude = kE2M1[magnitude_idx]
    result = torch.where(sign, -magnitude, magnitude)
    return result.to(dtype)


def quantize_to_mxfp4(
    tensor: torch.Tensor, block_size: int = MXFP4_BLOCK_SIZE
) -> tuple:
    assert tensor.dim() == 2
    m, k = tensor.shape
    assert k % block_size == 0
    assert k % 2 == 0

    tensor_fp32 = tensor.float()
    num_blocks = k // block_size
    tensor_blocks = tensor_fp32.reshape(m, num_blocks, block_size)

    block_max = tensor_blocks.abs().max(dim=-1, keepdim=True).values
    block_max = torch.clamp(block_max, min=1e-12)

    log2_max = torch.log2(block_max / FLOAT4_E2M1_MAX)
    exponent = torch.ceil(log2_max).clamp(min=-127, max=127).to(torch.int32)
    scales_ue8m0 = (exponent + 127).to(torch.uint8).squeeze(-1)

    scale_values = torch.pow(2.0, exponent.float())
    scaled_tensor = tensor_blocks / scale_values
    quantized_blocks = quantize_to_e2m1(scaled_tensor)
    quantized = quantized_blocks.reshape(m, k)
    packed = pack_fp4(quantized)

    return packed, scales_ue8m0


def dequantize_mxfp4(
    packed: torch.Tensor,
    scales: torch.Tensor,
    dtype: torch.dtype = torch.float32,
    block_size: int = MXFP4_BLOCK_SIZE,
) -> torch.Tensor:
    m, packed_k = packed.shape
    k = packed_k * 2

    unpacked = unpack_fp4(packed)
    dequantized = dequantize_e2m1(unpacked, dtype)

    num_blocks = k // block_size
    dequantized_blocks = dequantized.reshape(m, num_blocks, block_size)

    scale_exp = scales.to(torch.int32) - 127
    scale_values = torch.pow(2.0, scale_exp.float()).unsqueeze(-1)
    scaled = dequantized_blocks * scale_values

    return scaled.reshape(m, k).to(dtype)


def reference_grouped_gemm(
    a_list: list,
    b_list: list,
    scales_a_list: list,
    scales_b_list: list,
    target_device: str = "cpu",
) -> list:
    outputs = []
    for a_packed, b_packed, scales_a, scales_b in zip(
        a_list, b_list, scales_a_list, scales_b_list
    ):
        a_packed_cpu = a_packed.cpu()
        b_packed_cpu = b_packed.cpu()
        scales_a_cpu = scales_a.cpu()
        scales_b_cpu = scales_b.cpu()

        a_dq = dequantize_mxfp4(a_packed_cpu, scales_a_cpu, torch.float32)
        b_dq_nk = dequantize_mxfp4(b_packed_cpu, scales_b_cpu, torch.float32)
        b_dq = b_dq_nk.t()

        out = torch.matmul(a_dq, b_dq)
        outputs.append(out.to(target_device))

    return outputs


def create_random_mxfp4_data(m: int, k: int, device: str, seed: int = 42):
    torch.manual_seed(seed)
    original = torch.randn(m, k, dtype=torch.float32, device=device) * 2.0
    packed, scales = quantize_to_mxfp4(original)
    packed = packed.to(device)
    scales = scales.to(device)
    return packed, scales, original


def ensure_contiguous_layout(tensor: torch.Tensor) -> torch.Tensor:
    if not tensor.is_contiguous():
        return tensor.contiguous()
    return tensor


def prepare_kernel_inputs(
    a_list: list,
    b_list: list,
    scales_a_list: list,
    scales_b_list: list,
    device: str,
    out_dtype: torch.dtype = torch.float32,
):
    """Flat-2D inputs + empty-ptr sentinels for on-device prep. Uniform m."""
    num_experts = len(a_list)
    m, packed_k = a_list[0].shape
    k = packed_k * 2
    n_b, packed_k_b = b_list[0].shape
    assert k == packed_k_b * 2
    n = n_b
    total_m = num_experts * m

    a_flat = torch.cat(
        [ensure_contiguous_layout(a) for a in a_list], dim=0
    ).contiguous()
    sa_flat = torch.cat(
        [ensure_contiguous_layout(s) for s in scales_a_list], dim=0
    ).contiguous()
    assert a_flat.shape == (total_m, packed_k)
    assert sa_flat.shape == (total_m, k // MXFP4_BLOCK_SIZE)

    b_stack = torch.stack(
        [ensure_contiguous_layout(b) for b in b_list], dim=0
    ).contiguous()
    sb_stack = torch.stack(
        [ensure_contiguous_layout(s) for s in scales_b_list], dim=0
    ).contiguous()

    output = torch.zeros((total_m, n), dtype=out_dtype, device=device)
    expert_offsets = torch.arange(0, total_m, m, dtype=torch.int32, device=device)
    empty_ptrs = torch.empty((0,), dtype=torch.int64, device=device)

    return {
        "output": output,
        "a_ptrs": empty_ptrs,
        "b_ptrs": empty_ptrs,
        "out_ptrs": empty_ptrs,
        "a_scales_ptrs": empty_ptrs,
        "b_scales_ptrs": empty_ptrs,
        "a_stack": a_flat,
        "b_stack": b_stack,
        "scales_a_stack": sa_flat,
        "scales_b_stack": sb_stack,
        "problem_sizes": torch.tensor(
            [[m, n, k]] * num_experts, dtype=torch.int32, device=device
        ),
        "expert_offsets": expert_offsets,
        # 64 MiB sized for these tests; 1 GiB legacy can fragment device pool.
        "workspace": torch.zeros((64 * 1024 * 1024,), dtype=torch.uint8, device=device),
        "_per_expert_m": m,
        "_num_experts": num_experts,
    }


def _expert_slice(inputs, i):
    """Slice expert i's (m, n) output from flat (sum_m_i, n) buffer."""
    m = inputs["_per_expert_m"]
    return inputs["output"][i * m : (i + 1) * m]


@pytest.mark.skipif(not is_xpu_available(), reason="Intel XPU not available")
@pytest.mark.skipif(
    is_xpu_available() and not is_cri_device(),
    reason="MXFP4 blockwise scaled grouped GEMM requires a CRI (Xe3P) device",
)
class TestMXFP4BlockwiseScaledGroupedMM:
    """Tests for the MXFP4 MoE CUTLASS kernel on Intel XPU."""

    @pytest.fixture(autouse=True)
    def check_kernel_available(self):
        skip_if_no_xpu()
        if not is_cri_device():
            pytest.skip(
                "MXFP4 blockwise scaled grouped GEMM requires a CRI (Xe3P) device"
            )
        skip_if_kernel_unavailable()

    @pytest.mark.parametrize("m,n,k", MNK_FACTORS)
    @pytest.mark.parametrize("num_experts", [2, 4, 8])
    @torch.inference_mode()
    def test_kernel_vs_reference(self, m: int, n: int, k: int, num_experts: int):
        from sgl_kernel import mxfp4_blockwise_scaled_grouped_mm

        device = "xpu"

        a_list = []
        b_list = []
        scales_a_list = []
        scales_b_list = []

        for i in range(num_experts):
            a_packed, scales_a, _ = create_random_mxfp4_data(m, k, "cpu", seed=42 + i)
            b_packed, scales_b, _ = create_random_mxfp4_data(n, k, "cpu", seed=100 + i)

            a_list.append(ensure_contiguous_layout(a_packed))
            b_list.append(ensure_contiguous_layout(b_packed))
            scales_a_list.append(ensure_contiguous_layout(scales_a))
            scales_b_list.append(ensure_contiguous_layout(scales_b))

        ref_outputs = reference_grouped_gemm(
            a_list, b_list, scales_a_list, scales_b_list, target_device="cpu"
        )

        a_list = [x.to(device) for x in a_list]
        b_list = [x.to(device) for x in b_list]
        scales_a_list = [x.to(device) for x in scales_a_list]
        scales_b_list = [x.to(device) for x in scales_b_list]

        inputs = prepare_kernel_inputs(
            a_list, b_list, scales_a_list, scales_b_list, device
        )

        mxfp4_blockwise_scaled_grouped_mm(
            inputs["output"],
            inputs["a_ptrs"],
            inputs["b_ptrs"],
            inputs["out_ptrs"],
            inputs["a_scales_ptrs"],
            inputs["b_scales_ptrs"],
            inputs["a_stack"],
            inputs["b_stack"],
            inputs["scales_a_stack"],
            inputs["scales_b_stack"],
            inputs["problem_sizes"],
            inputs["expert_offsets"],
            inputs["workspace"],
        )

        for i in range(num_experts):
            kernel_out = _expert_slice(inputs, i).to("cpu")
            ref_out = ref_outputs[i].to("cpu")

            assert not torch.isnan(kernel_out).any()
            assert not torch.isinf(kernel_out).any()

            torch.testing.assert_close(kernel_out, ref_out, atol=1e-1, rtol=1e-1)

            kernel_magnitude = kernel_out.abs().mean()
            ref_magnitude = ref_out.abs().mean()
            magnitude_ratio = kernel_magnitude / (ref_magnitude + 1e-6)
            assert 0.8 < magnitude_ratio < 1.2

            correlation = torch.corrcoef(
                torch.stack([kernel_out.flatten(), ref_out.flatten()])
            )[0, 1]
            assert correlation > 0.99

    def test_sanity_check_small_values(self):
        from sgl_kernel import mxfp4_blockwise_scaled_grouped_mm

        device = "xpu"
        m, n, k = 64, 64, 64

        a_data = torch.ones(m, k, dtype=torch.float32) * 2.0
        b_data = torch.eye(k, n, dtype=torch.float32) * 3.0

        a_packed, scales_a = quantize_to_mxfp4(a_data)
        b_packed, scales_b = quantize_to_mxfp4(b_data.t().contiguous())

        a_dq = dequantize_mxfp4(a_packed, scales_a, torch.float32)
        b_dq_nk = dequantize_mxfp4(b_packed, scales_b, torch.float32)
        b_dq = b_dq_nk.t()

        actual_ref = torch.matmul(a_dq, b_dq)

        a_list = [ensure_contiguous_layout(a_packed)]
        b_list = [ensure_contiguous_layout(b_packed)]
        scales_a_list = [ensure_contiguous_layout(scales_a)]
        scales_b_list = [ensure_contiguous_layout(scales_b)]

        a_list = [x.to(device) for x in a_list]
        b_list = [x.to(device) for x in b_list]
        scales_a_list = [x.to(device) for x in scales_a_list]
        scales_b_list = [x.to(device) for x in scales_b_list]

        inputs = prepare_kernel_inputs(
            a_list, b_list, scales_a_list, scales_b_list, device
        )

        mxfp4_blockwise_scaled_grouped_mm(
            inputs["output"],
            inputs["a_ptrs"],
            inputs["b_ptrs"],
            inputs["out_ptrs"],
            inputs["a_scales_ptrs"],
            inputs["b_scales_ptrs"],
            inputs["a_stack"],
            inputs["b_stack"],
            inputs["scales_a_stack"],
            inputs["scales_b_stack"],
            inputs["problem_sizes"],
            inputs["expert_offsets"],
            inputs["workspace"],
        )

        kernel_out = _expert_slice(inputs, 0).to("cpu")
        kernel_mean = kernel_out.mean()
        ref_mean = actual_ref.mean()

        assert 4.0 < kernel_mean < 8.0
        assert 4.0 < ref_mean < 8.0
        assert abs(kernel_mean - ref_mean) < 1.0

    @torch.inference_mode()
    def test_bf16_output(self):
        """A bf16 output tensor selects the bf16 epilogue instantiation. Only the
        store conversion differs from fp32, so the two must agree to bf16 precision."""
        from sgl_kernel import mxfp4_blockwise_scaled_grouped_mm

        device = "xpu"
        m, n, k = 128, 128, 128
        num_experts = 2

        a_list, b_list, scales_a_list, scales_b_list = [], [], [], []
        for i in range(num_experts):
            a_packed, scales_a, _ = create_random_mxfp4_data(m, k, "cpu", seed=42 + i)
            b_packed, scales_b, _ = create_random_mxfp4_data(n, k, "cpu", seed=100 + i)
            a_list.append(ensure_contiguous_layout(a_packed).to(device))
            b_list.append(ensure_contiguous_layout(b_packed).to(device))
            scales_a_list.append(ensure_contiguous_layout(scales_a).to(device))
            scales_b_list.append(ensure_contiguous_layout(scales_b).to(device))

        outs = {}
        for dtype in (torch.float32, torch.bfloat16):
            inputs = prepare_kernel_inputs(
                a_list, b_list, scales_a_list, scales_b_list, device, out_dtype=dtype
            )
            mxfp4_blockwise_scaled_grouped_mm(
                inputs["output"],
                inputs["a_ptrs"],
                inputs["b_ptrs"],
                inputs["out_ptrs"],
                inputs["a_scales_ptrs"],
                inputs["b_scales_ptrs"],
                inputs["a_stack"],
                inputs["b_stack"],
                inputs["scales_a_stack"],
                inputs["scales_b_stack"],
                inputs["problem_sizes"],
                inputs["expert_offsets"],
                inputs["workspace"],
            )
            assert inputs["output"].dtype == dtype
            outs[dtype] = inputs["output"].to("cpu")

        assert not torch.isnan(outs[torch.bfloat16]).any()
        torch.testing.assert_close(
            outs[torch.bfloat16].float(), outs[torch.float32], rtol=2**-8, atol=1e-2
        )


# Ragged-M (varying m_i per expert) — flat-2D layout with expert_offsets.
# Catches per-expert A-scale M-stride bug when scale_cols > 1.


@pytest.mark.skipif(not is_xpu_available(), reason="Intel XPU not available")
@pytest.mark.skipif(
    is_xpu_available() and not is_cri_device(),
    reason="MXFP4 blockwise scaled grouped GEMM requires a CRI (Xe3P) device",
)
class TestMXFP4RaggedM:
    """Ragged-M tests: per-expert m_i varies, flat-2D layout."""

    @pytest.fixture(autouse=True)
    def check_kernel_available(self):
        skip_if_no_xpu()
        if not is_cri_device():
            pytest.skip(
                "MXFP4 blockwise scaled grouped GEMM requires a CRI (Xe3P) device"
            )
        skip_if_kernel_unavailable()

    # max_m picks the tile shape: decode <=32, step <=512, prefill >512. The
    # decode case also leaves max_m off a 4-byte boundary, which the u8 A-scale
    # pitch has to round up on its own.
    @pytest.mark.parametrize(
        "m_per_expert",
        [[1, 2, 3], [32, 64, 96, 64], [520, 600]],
        ids=["decode", "step", "prefill"],
    )
    @torch.inference_mode()
    def test_flat_2d_ragged_distribution(self, m_per_expert):
        """k=64 (scale_cols=2) exercises per-expert A-scale M-stride."""
        from sgl_kernel import mxfp4_blockwise_scaled_grouped_mm

        device = "xpu"
        n, k = 64, 64
        num_experts = len(m_per_expert)
        total_m = sum(m_per_expert)
        packed_k = k // 2
        scale_cols = k // MXFP4_BLOCK_SIZE

        a_flat = torch.zeros((total_m, packed_k), dtype=torch.uint8, device=device)
        sa_flat = torch.zeros((total_m, scale_cols), dtype=torch.uint8, device=device)
        b_list, sb_list, ref_outputs = [], [], []

        expert_offsets_h = []
        row = 0
        for e, m_i in enumerate(m_per_expert):
            expert_offsets_h.append(row)
            a_q, sa, _ = create_random_mxfp4_data(m_i, k, "cpu", seed=42 + e)
            b_q, sb, _ = create_random_mxfp4_data(n, k, "cpu", seed=100 + e)

            a_flat[row : row + m_i] = a_q.to(device)
            sa_flat[row : row + m_i] = sa.to(device)
            b_list.append(b_q.to(device).contiguous())
            sb_list.append(sb.to(device).contiguous())

            a_dq = dequantize_mxfp4(a_q.cpu(), sa.cpu(), torch.float32)
            b_dq = dequantize_mxfp4(b_q.cpu(), sb.cpu(), torch.float32)
            ref_outputs.append(torch.matmul(a_dq, b_dq.t()))
            row += m_i

        b_stack = torch.stack(b_list).contiguous()
        sb_stack = torch.stack(sb_list).contiguous()
        output = torch.zeros((total_m, n), dtype=torch.float32, device=device)
        empty_ptrs = torch.empty((0,), dtype=torch.int64, device=device)
        problem_sizes = torch.tensor(
            [[m_i, n, k] for m_i in m_per_expert],
            dtype=torch.int32,
            device=device,
        )
        expert_offsets = torch.tensor(
            expert_offsets_h, dtype=torch.int32, device=device
        )
        workspace = torch.zeros((64 * 1024 * 1024,), dtype=torch.uint8, device=device)

        mxfp4_blockwise_scaled_grouped_mm(
            output,
            empty_ptrs,
            empty_ptrs,
            empty_ptrs,
            empty_ptrs,
            empty_ptrs,
            a_flat,
            b_stack,
            sa_flat,
            sb_stack,
            problem_sizes,
            expert_offsets,
            workspace,
        )

        row = 0
        for e, m_i in enumerate(m_per_expert):
            kernel_out = output[row : row + m_i].cpu()
            ref_out = ref_outputs[e]
            assert not torch.isnan(kernel_out).any(), f"Expert {e}: NaN"
            assert kernel_out.shape == ref_out.shape
            torch.testing.assert_close(kernel_out, ref_out, atol=1e-1, rtol=1e-1)
            row += m_i


# ===========================================================================
# Collective-served modes (bf16 output, rows_per_expert) of mxfp4_blockwise_scaled_grouped_mm
# ===========================================================================

# The flat-2D bf16 mode and the rows_per_expert mode run on the vLLM Xe3 grouped-GEMM
# collective; the Muse-Spark TP4 section below drives it through the rows_per_expert
# call shape (scalar n/k/num_experts, device-side per-expert row counts).


def _require_cri():
    from sgl_kernel import is_xe3_arch

    if not is_xe3_arch():
        pytest.skip("requires CRI (Xe3P)")


def _flat_operands(rows, n, k, seed=0):
    torch.manual_seed(seed)
    e = len(rows)
    total = sum(rows)
    a_q, a_s = quantize_mxfp4_2d(torch.randn(total, k) * 2.0)
    b_qs, b_ss = zip(*(quantize_mxfp4_2d(torch.randn(n, k)) for _ in range(e)))
    b_q = torch.stack(b_qs).contiguous()
    b_s = torch.stack(b_ss).contiguous()  # [E, N, K/32]
    ref = []
    start = 0
    for i, m in enumerate(rows):
        if m:
            a_deq = dequantize_mxfp4_2d(
                a_q[start : start + m], a_s[start : start + m], torch.float32
            )
            ref.append(a_deq @ dequantize_mxfp4_2d(b_qs[i], b_ss[i], torch.float32).T)
        start += m
    return a_q, a_s, b_q, b_s, torch.cat(ref)


def _flat_call(out, a, b, sa, sb, rows, offsets=None, **kw):
    from sgl_kernel import mxfp4_blockwise_scaled_grouped_mm

    dev = out.device
    e = len(rows)
    empty = torch.empty((0,), dtype=torch.int64, device=dev)
    ps = torch.zeros((e, 3), dtype=torch.int32)
    ps[:, 0] = torch.tensor(rows, dtype=torch.int32)
    ps[:, 1] = b.shape[1]
    ps[:, 2] = a.shape[1] * 2
    if offsets is None:
        offsets = torch.tensor([0] + rows[:-1], dtype=torch.int32).cumsum(0).int()
    mxfp4_blockwise_scaled_grouped_mm(
        out,
        empty,
        empty,
        empty,
        empty,
        empty,
        a,
        b,
        sa,
        sb,
        ps.to(dev),
        offsets.to(dev),
        torch.zeros(1 << 20, dtype=torch.uint8, device=dev),
        **kw,
    )


ROWS = [
    [5, 0, 17, 3, 0, 40, 1, 8],
    [1, 1, 1, 1, 1, 1, 1, 1],
    [130, 0, 0, 77, 4, 0, 256, 9],
]


@pytest.mark.parametrize("rows", ROWS)
@pytest.mark.parametrize("n,k", [(256, 256), (2048, 1024)])
def test_collective_flat_bf16_matches_reference(rows, n, k):
    _require_cri()
    a, sa, b, sb, ref = _flat_operands(rows, n, k)
    total = sum(rows)
    dev = "xpu"
    a, sa, b, sb = a.to(dev), sa.to(dev), b.to(dev), sb.to(dev)

    out_bf16 = torch.empty(total, n, dtype=torch.bfloat16, device=dev)
    _flat_call(out_bf16, a, b, sa, sb, rows)
    torch.xpu.synchronize()

    assert not torch.isnan(out_bf16.float()).any()
    torch.testing.assert_close(out_bf16.float().cpu(), ref, rtol=2e-2, atol=2e-2)

    # The N-dense [E, K/32, N] transposed view is consumed without a copy and must give
    # identical bits.
    sb_view = sb.transpose(1, 2).contiguous().transpose(1, 2)
    out_view = torch.empty_like(out_bf16)
    _flat_call(out_view, a, b, sa, sb_view, rows)
    torch.xpu.synchronize()
    assert torch.equal(out_view.cpu(), out_bf16.cpu())


def test_collective_rows_per_expert_mode_matches_flat():
    _require_cri()
    rows = ROWS[0]
    n, k = 256, 256
    a, sa, b, sb, _ = _flat_operands(rows, n, k, seed=1)
    total = sum(rows)
    dev = "xpu"
    a, sa, b, sb = a.to(dev), sa.to(dev), b.to(dev), sb.to(dev)
    flat = torch.empty(total, n, dtype=torch.bfloat16, device=dev)
    _flat_call(flat, a, b, sa, sb, rows)

    # Caller-side MN-major relayout: per expert a [K/32, round_up(M, 4)] block.
    padded = [(m + 3) // 4 * 4 for m in rows]
    sa_mn = torch.zeros(sum(padded), k // 32, dtype=torch.uint8)
    src = dst = 0
    for m, p in zip(rows, padded):
        if m:
            blk = sa_mn.view(-1)[dst * (k // 32) : (dst + p) * (k // 32)]
            blk.view(k // 32, p)[:, :m] = sa.cpu()[src : src + m].T
        src += m
        dst += p
    out = torch.empty(total, n, dtype=torch.bfloat16, device=dev)
    rpe = torch.tensor(rows, dtype=torch.int32, device=dev)
    empty = torch.empty((0,), dtype=torch.int64, device=dev)
    from sgl_kernel import mxfp4_blockwise_scaled_grouped_mm

    mxfp4_blockwise_scaled_grouped_mm(
        out,
        empty,
        empty,
        empty,
        empty,
        empty,
        a,
        b,
        sa_mn.to(dev),
        sb.transpose(1, 2).contiguous().transpose(1, 2),
        torch.empty((0, 3), dtype=torch.int32, device=dev),
        rpe,
        empty,
        rows_per_expert=rpe,
    )
    torch.xpu.synchronize()
    assert torch.equal(out.cpu(), flat.cpu())


def test_collective_bf16_flat_falls_back_for_gapped_offsets():
    _require_cri()
    # Expert 1's tokens start at row 10, not 8: the collective cannot express the gap, so
    # the op runs the pointer-table mainloop and rounds once into the bf16 output.
    rows = [8, 8]
    n, k = 64, 128
    a, sa, b, sb, _ = _flat_operands(
        [10, 8], n, k
    )  # 18 token rows, the first 2 unused by e0
    dev = "xpu"
    offsets = torch.tensor([0, 10], dtype=torch.int32)
    out_bf16 = torch.zeros(18, n, dtype=torch.bfloat16, device=dev)
    out_fp32 = torch.zeros(18, n, dtype=torch.float32, device=dev)
    args = (a.to(dev), b.to(dev), sa.to(dev), sb.to(dev), rows)
    _flat_call(out_bf16, *args, offsets=offsets)
    _flat_call(out_fp32, *args, offsets=offsets)
    torch.xpu.synchronize()
    assert torch.equal(out_bf16.cpu(), out_fp32.bfloat16().cpu())


# ===========================================================================
# Muse-Spark TP4 W4A4 grouped GEMM (rows_per_expert mode)
# ===========================================================================

# Layout contract of rows_per_expert mode:
#   a [total_M, K/2] packed E2M1, rows grouped by expert
#   a_scale [padded_M, K/32] UE8M0; each expert's block MN-major, row count rounded up to 4
#   b [E, N, K/2]; b_scale [E, K/32, N] contiguous, or its [E, N, K/32] transposed view
#   out [total_M, N] bfloat16; rows_per_expert [E] int32 on device

SCALE_ALIGN_ROWS = 4
PTR_ALIGN_BYTES = 64

requires_cri = pytest.mark.skipif(
    not is_xpu_available() or not is_cri_device(),
    reason="the MXFP4 W4A4 MoE grouped GEMM is only built for CRI (Xe3P)",
)


def moe_grouped_mm_nt_xe35_mxfp4_w4a4(
    output, a, a_scale, b, b_scale, rows_per_expert, n, k, num_experts, bias=None
):
    from sgl_kernel import mxfp4_blockwise_scaled_grouped_mm

    # The op derives N, K and the expert count from the operand shapes; the scalars the
    # Muse-Spark call shape carries must agree with them and satisfy the same limits.
    if n % 32:
        raise RuntimeError("N must be a multiple of 32")
    if k % 64:
        raise RuntimeError("K must be a multiple of 64")
    if not (
        output.size(1) == n
        and a.size(1) * 2 == k
        and rows_per_expert.numel() == num_experts
        and b.size(0) == num_experts
    ):
        raise RuntimeError("n, k, num_experts do not match the operand shapes")
    empty = torch.empty((0,), dtype=torch.int64, device=output.device)
    empty_i32 = torch.empty((0, 3), dtype=torch.int32, device=output.device)
    mxfp4_blockwise_scaled_grouped_mm(
        output,
        empty,
        empty,
        empty,
        empty,
        empty,
        a,
        b,
        a_scale,
        b_scale,
        empty_i32,
        rows_per_expert,
        empty,
        rows_per_expert=rows_per_expert,
        bias=bias,
    )


SCALE_ALIGN_ROWS = 4
PTR_ALIGN_BYTES = 64


requires_xpu = pytest.mark.skipif(
    not is_xpu_available(), reason="Intel XPU not available"
)


def row_alignment(k: int) -> int:
    """Smallest per-expert row multiple that keeps every A and A-scale base pointer
    64-byte aligned, mirroring sglang's `_xpu_w4a4_row_alignment`. A row is K/2
    bytes of packed E2M1 and one byte per K/32 scale group.
    """
    alignment = SCALE_ALIGN_ROWS
    for elems_per_row in (k // 2, k // MXFP4_BLOCK_SIZE):
        needed = PTR_ALIGN_BYTES // math.gcd(PTR_ALIGN_BYTES, elems_per_row)
        alignment = math.lcm(alignment, needed)
    return alignment


def padded(rows: int) -> int:
    return (rows + SCALE_ALIGN_ROWS - 1) // SCALE_ALIGN_ROWS * SCALE_ALIGN_ROWS


def has_scale_to_mn_major_op() -> bool:
    import sgl_kernel

    return hasattr(torch.ops.sgl_kernel, "mxfp4_moe_scale_to_mn_major") and hasattr(
        sgl_kernel, "mxfp4_moe_scale_to_mn_major"
    )


def _scale_to_mn_major_torch(out, scales_rm, rows_per_expert):
    """Pure-torch stand-in for mxfp4_moe_scale_to_mn_major (same contract: rows
    past the padded sum and padding rows inside an expert are left untouched)."""
    groups = scales_rm.shape[1]
    src = dst = 0
    flat = out.view(-1)
    for rows in rows_per_expert.tolist():
        pad = padded(rows)
        if rows:
            block = flat[dst * groups : (dst + pad) * groups].view(groups, pad)
            block[:, :rows] = scales_rm[src : src + rows].transpose(0, 1)
        src += rows
        dst += pad
    return out


def scale_to_mn_major_op():
    """The device relayout op when this build has it, else a torch fallback, so
    the W4A4 GEMM tests do not depend on the sibling relayout op."""
    if has_scale_to_mn_major_op():
        from sgl_kernel import mxfp4_moe_scale_to_mn_major

        return mxfp4_moe_scale_to_mn_major
    return _scale_to_mn_major_torch


def mn_major_reference(scales_rm: torch.Tensor, rows_per_expert) -> torch.Tensor:
    """Host reference for mxfp4_moe_scale_to_mn_major.

    Row-major [sum(rows), G] -> [sum(padded(rows)), G], where each expert's block of
    `G * padded(rows_e)` bytes holds that expert's scales MN-major (M fastest) and the
    padding rows are zero.
    """
    groups = scales_rm.shape[1]
    out = torch.zeros(
        sum(padded(r) for r in rows_per_expert), groups, dtype=torch.uint8
    )
    src = dst = 0
    for rows in rows_per_expert:
        block = out.view(-1)[dst * groups : (dst + padded(rows)) * groups].view(
            groups, padded(rows)
        )
        block[:, :rows] = scales_rm[src : src + rows].transpose(0, 1)
        src += rows
        dst += padded(rows)
    return out


def make_expert_operands(rows_per_expert, n: int, k: int, seed: int = 0):
    """Quantize per-expert A and B on the host and return the kernel's operands
    alongside the dequantized fp32 reference output.
    """
    torch.manual_seed(seed)
    a_packed, a_scales_rm, b_packed, b_scales, ref_rows = [], [], [], [], []

    for e, rows in enumerate(rows_per_expert):
        b_q, b_s = quantize_mxfp4_2d(torch.randn(n, k, dtype=torch.float32) * 2.0)
        b_packed.append(b_q)
        # b_scale must be dense along N: [G, N] per expert.
        b_scales.append(b_s.transpose(0, 1).contiguous())
        b_deq = dequantize_mxfp4_2d(b_q, b_s, torch.float32)

        if rows == 0:
            continue
        a_q, a_s = quantize_mxfp4_2d(torch.randn(rows, k, dtype=torch.float32) * 2.0)
        a_packed.append(a_q)
        a_scales_rm.append(a_s)
        ref_rows.append(
            dequantize_mxfp4_2d(a_q, a_s, torch.float32) @ b_deq.transpose(0, 1)
        )

    return {
        "a": torch.cat(a_packed, dim=0),
        "a_scale": mn_major_reference(
            torch.cat(a_scales_rm, dim=0), [r for r in rows_per_expert if r]
        ),
        "b": torch.stack(b_packed, dim=0).contiguous(),
        "b_scale": torch.stack(b_scales, dim=0).contiguous(),
        "reference": torch.cat(ref_rows, dim=0),
    }


def run_grouped_mm(
    operands, rows_per_expert, n, k, *, transposed_b_scale=False, bias=None
):

    device = "xpu"
    total_m = operands["a"].shape[0]
    b_scale = operands["b_scale"].to(device)
    if transposed_b_scale:
        # [E, N, G] view of the same bytes; still N-dense, and accepted as such.
        b_scale = b_scale.transpose(1, 2)

    out = torch.empty(total_m, n, dtype=torch.bfloat16, device=device)
    moe_grouped_mm_nt_xe35_mxfp4_w4a4(
        out,
        operands["a"].to(device),
        operands["a_scale"].to(device),
        operands["b"].to(device),
        b_scale,
        torch.tensor(rows_per_expert, dtype=torch.int32, device=device),
        n,
        k,
        len(rows_per_expert),
        bias=None if bias is None else bias.to(device),
    )
    return out


def assert_moe_close(got: torch.Tensor, want: torch.Tensor):
    got = got.float().cpu()
    want = want.float().cpu()
    assert got.shape == want.shape, f"{got.shape} vs {want.shape}"
    assert not torch.isnan(got).any(), "kernel produced NaN"
    assert not torch.isinf(got).any(), "kernel produced Inf"
    torch.testing.assert_close(got, want, rtol=5e-3, atol=5e-3)
    if want.abs().max() > 0:
        correlation = torch.corrcoef(torch.stack([got.flatten(), want.flatten()]))[0, 1]
        assert correlation > 0.99, f"correlation too low: {correlation}"


# ---------------------------------------------------------------------------
# mxfp4_moe_scale_to_mn_major
# ---------------------------------------------------------------------------


class TestMoeGroupedMmNtXe35Mxfp4W4A4:
    @pytest.mark.parametrize("transposed_b_scale", [False, True])
    @torch.inference_mode()
    def test_kernel_vs_reference(self, transposed_b_scale):
        n, k = 32, 128
        rows_per_expert = [row_alignment(k)] * 2
        operands = make_expert_operands(rows_per_expert, n, k, seed=1)
        got = run_grouped_mm(
            operands, rows_per_expert, n, k, transposed_b_scale=transposed_b_scale
        )
        assert_moe_close(got, operands["reference"])

    @torch.inference_mode()
    def test_ragged_rows_per_expert(self):
        """Per-expert row counts differ, so every expert's A, A-scale and D base
        pointer moves by a different amount.
        """
        n, k = 32, 128
        step = row_alignment(k)
        rows_per_expert = [step, 2 * step, step]
        operands = make_expert_operands(rows_per_expert, n, k, seed=2)
        assert_moe_close(
            run_grouped_mm(operands, rows_per_expert, n, k), operands["reference"]
        )

    @torch.inference_mode()
    def test_unrouted_experts(self):
        """Experts with no rows must be skipped. With 8 experts and 2 routed, the
        average token count also drops to 4, which selects the decode tile policy.
        """
        n, k = 32, 128
        step = row_alignment(k)
        rows_per_expert = [step, 0, 0, step, 0, 0, 0, 0]
        operands = make_expert_operands(rows_per_expert, n, k, seed=3)
        assert_moe_close(
            run_grouped_mm(operands, rows_per_expert, n, k), operands["reference"]
        )

    @torch.inference_mode()
    @pytest.mark.parametrize(
        "n,allocated_rows",
        [(n, rows) for n in (4096, 8192) for rows in (256, 257, 384, 1279, 1280)]
        + [(4096, 2880), (4096, 2881), (8192, 3840), (8192, 3841)],
    )
    def test_small_row_tile_boundary(self, n, allocated_rows):
        """The small-row tile and the mid-row fallback preserve used rows."""
        # Muse compressed projections use E256/K4096 with N8192 gate/up or N4096 down.
        # Allocated row capacities exercise tile boundaries, not serving batch sizes.

        experts, k = 256, 4096
        torch.manual_seed(7)
        a_q, a_s = quantize_mxfp4_2d(torch.randn(4, k))
        b_q, b_s = quantize_mxfp4_2d(torch.randn(n, k))
        expected = (
            dequantize_mxfp4_2d(a_q, a_s, torch.float32)
            @ dequantize_mxfp4_2d(b_q, b_s, torch.float32).T
        )
        a = torch.empty(allocated_rows, k // 2, dtype=torch.uint8, device="xpu")
        a[:4].copy_(a_q.to("xpu"))
        a_scale = torch.empty(allocated_rows, k // 32, dtype=torch.uint8, device="xpu")
        a_scale[:4].view(-1).copy_(a_s.T.contiguous().view(-1).to("xpu"))
        b = torch.empty(experts, n, k // 2, dtype=torch.uint8, device="xpu")
        b[0].copy_(b_q.to("xpu"))
        b_scale = torch.empty(experts, k // 32, n, dtype=torch.uint8, device="xpu")
        b_scale[0].copy_(b_s.T.contiguous().to("xpu"))
        rows = torch.zeros(experts, dtype=torch.int32, device="xpu")
        rows[0] = 4
        out = torch.empty(allocated_rows, n, dtype=torch.bfloat16, device="xpu")
        moe_grouped_mm_nt_xe35_mxfp4_w4a4(
            out, a, a_scale, b, b_scale, rows, n, k, experts
        )
        torch.xpu.synchronize()
        assert_moe_close(out[:4], expected)

    @torch.inference_mode()
    @pytest.mark.parametrize("n,k", [(2048, 4096), (4096, 1024)])
    @pytest.mark.parametrize(
        "histogram", ["uniform", "skewed", "concentrated", "last_experts"]
    )
    def test_tp4_decode_tiles(self, n, k, histogram):
        """Muse TP4 rank decode: gate/up N=2048 K=4096 and down N=4096 K=1024 over
        256 experts, B8 x top-8 routed rows padded to 4 per expert inside the
        256-row allocation. Checks the TP4 decode tiles and the sub-group
        scheduler scans, including experts at the end of the expert range.
        """

        experts, allocated, tokens, top_k = 256, 256, 8, 8
        g = torch.Generator().manual_seed(11)
        if histogram == "uniform":
            ids = torch.stack(
                [torch.randperm(experts, generator=g)[:top_k] for _ in range(tokens)]
            )
        elif histogram == "skewed":
            popularity = 1.0 / torch.arange(1, experts + 1, dtype=torch.float64) ** 1.2
            ids = torch.multinomial(popularity.expand(tokens, -1), top_k, generator=g)
        elif histogram == "concentrated":
            ids = torch.randperm(experts, generator=g)[:top_k].repeat(tokens, 1)
        else:
            ids = torch.arange(experts - top_k, experts).repeat(tokens, 1)
        counts = torch.bincount(ids.flatten(), minlength=experts)
        counts = (counts + SCALE_ALIGN_ROWS - 1) // SCALE_ALIGN_ROWS * SCALE_ALIGN_ROWS
        used = int(counts.sum())
        assert used <= allocated

        torch.manual_seed(12)
        dev = "xpu"
        a = torch.randint(0, 256, (allocated, k // 2), dtype=torch.uint8, device=dev)
        a_scale_rm = torch.randint(
            124, 130, (allocated, k // 32), dtype=torch.uint8, device=dev
        )
        b = torch.randint(0, 256, (experts, n, k // 2), dtype=torch.uint8, device=dev)
        b_scale = torch.randint(
            124, 130, (experts, k // 32, n), dtype=torch.uint8, device=dev
        )
        a_scale = torch.zeros_like(a_scale_rm)
        active = [int(r) for r in counts.tolist() if r]
        a_scale.view(-1)[: used * (k // 32)].copy_(
            mn_major_reference(a_scale_rm[:used].cpu(), active).view(-1).to(dev)
        )
        out = torch.full((allocated, n), float("nan"), dtype=torch.bfloat16, device=dev)
        moe_grouped_mm_nt_xe35_mxfp4_w4a4(
            out, a, a_scale, b, b_scale, counts.to(torch.int32).to(dev), n, k, experts
        )
        torch.xpu.synchronize()

        cols = torch.linspace(0, n - 1, 64).long()
        offset = 0
        for e, rows in enumerate(counts.tolist()):
            if not rows:
                continue
            left = dequantize_mxfp4_2d(
                a[offset : offset + rows].cpu(),
                a_scale_rm[offset : offset + rows].cpu(),
            )
            right = dequantize_mxfp4_2d(
                b[e, cols.to(dev)].cpu(),
                b_scale[e][:, cols.to(dev)].T.contiguous().cpu(),
            )
            assert_moe_close(
                out[offset : offset + rows, cols.to(dev)],
                (left.double() @ right.double().T).float(),
            )
            offset += rows

    @torch.inference_mode()
    def test_sparse_decode_rows(self):
        """Decode preserves results with sparse experts."""
        n, k = 32, 128
        step = row_alignment(k)
        rows_per_expert = [step, 0, 0, step, 0, 0, 0, 0]
        operands = make_expert_operands(rows_per_expert, n, k, seed=7)
        assert_moe_close(
            run_grouped_mm(operands, rows_per_expert, n, k), operands["reference"]
        )

    @torch.inference_mode()
    def test_bias(self):
        """A non-null C turns on the epilogue's beta=1 path; the bias is per row,
        already expanded by the caller.
        """
        n, k = 32, 128
        rows_per_expert = [row_alignment(k)] * 2
        operands = make_expert_operands(rows_per_expert, n, k, seed=4)
        bias = torch.randn(operands["a"].shape[0], n, dtype=torch.float32) * 10.0
        got = run_grouped_mm(operands, rows_per_expert, n, k, bias=bias)
        assert_moe_close(got, operands["reference"] + bias)

    @torch.inference_mode()
    def test_prefill_tile_dispatch(self):
        """avg_tokens_cnt > 32 selects the prefill tile family instead of the
        mid/decode ones.
        """
        n, k = 256, 256
        rows_per_expert = [max(64, row_alignment(k))] * 2
        operands = make_expert_operands(rows_per_expert, n, k, seed=5)
        assert_moe_close(
            run_grouped_mm(operands, rows_per_expert, n, k), operands["reference"]
        )

    @torch.inference_mode()
    def test_end_to_end_quant_relayout_gemm(self):
        """The way sglang drives these two ops: quantize the permuted activations,
        relayout their scales on device, then run the GEMM.
        """
        from sgl_kernel import sgl_per_token_group_quant_fp4

        mxfp4_moe_scale_to_mn_major = scale_to_mn_major_op()

        device = "xpu"
        n, k = 32, 128
        rows_per_expert = [row_alignment(k)] * 2
        total_m = sum(rows_per_expert)
        torch.manual_seed(6)

        activations = torch.randn(total_m, k, dtype=torch.bfloat16, device=device)
        a_q, a_s = sgl_per_token_group_quant_fp4(
            x=activations, group_size=MXFP4_BLOCK_SIZE
        )

        a_scale = torch.zeros_like(a_s)
        rows = torch.tensor(rows_per_expert, dtype=torch.int32, device=device)
        mxfp4_moe_scale_to_mn_major(a_scale, a_s, rows)

        b_packed, b_scales, b_deq = [], [], []
        for _ in rows_per_expert:
            b_q, b_s = quantize_mxfp4_2d(torch.randn(n, k, dtype=torch.float32) * 2.0)
            b_packed.append(b_q)
            b_scales.append(b_s.transpose(0, 1).contiguous())
            b_deq.append(dequantize_mxfp4_2d(b_q, b_s, torch.float32))

        operands = {
            "a": a_q.cpu(),
            "a_scale": a_scale.cpu(),
            "b": torch.stack(b_packed).contiguous(),
            "b_scale": torch.stack(b_scales).contiguous(),
        }
        got = run_grouped_mm(operands, rows_per_expert, n, k)

        # Reference from the same quantized bytes the kernel was given.
        a_deq = dequantize_mxfp4_2d(a_q.cpu(), a_s.cpu(), torch.float32)
        want, row = [], 0
        for e, m_i in enumerate(rows_per_expert):
            want.append(a_deq[row : row + m_i] @ b_deq[e].transpose(0, 1))
            row += m_i
        assert_moe_close(got, torch.cat(want, dim=0))

    def test_argument_validation(self):

        device = "xpu"
        n, k, e = 32, 128, 2
        rows_per_expert = [4, 4]
        total_m = sum(rows_per_expert)
        g = k // MXFP4_BLOCK_SIZE

        def operand(shape, dtype=torch.uint8):
            return torch.zeros(shape, dtype=dtype, device=device)

        rows = torch.tensor(rows_per_expert, dtype=torch.int32, device=device)
        a = operand((total_m, k // 2))
        a_scale = operand((total_m, g))
        b = operand((e, n, k // 2))
        b_scale = operand((e, g, n)).transpose(1, 2)
        out = operand((total_m, n), torch.bfloat16)

        def call(**overrides):
            kwargs = dict(
                output=out,
                a=a,
                a_scale=a_scale,
                b=b,
                b_scale=b_scale,
                rows_per_expert=rows,
                n=n,
                k=k,
                num_experts=e,
            )
            kwargs.update(overrides)
            moe_grouped_mm_nt_xe35_mxfp4_w4a4(**kwargs)

        with pytest.raises(RuntimeError, match="multiple of 32"):
            call(n=n + 16, b=operand((e, n + 16, k // 2)))
        with pytest.raises(RuntimeError, match="multiple of 64"):
            call(k=k + 32)
        with pytest.raises(RuntimeError, match="bfloat16"):
            call(output=operand((total_m, n), torch.float32))
        with pytest.raises(RuntimeError, match="dense along N"):
            call(b_scale=operand((e, n, g)))  # K-dense: neither accepted form
        with pytest.raises(RuntimeError, match="at least as many rows"):
            call(a_scale=operand((total_m - 4, g)))
        # The host-side row-count checks (`round_up`, `sums to N rows`) were removed
        # in b0941f5 to keep the op free of D2H syncs. Row counts that overrun `a`
        # are not rejected any more, and the GEMM does not clamp them, so they are
        # not exercised here.


# ---------------------------------------------------------------------------
# Muse-Spark-Open TP4 rank shapes (B=8 decode, M=4096 prefill)
# ---------------------------------------------------------------------------
#
# Per TP4 rank the routed experts are E=256, hidden 4096 (after pre_expert_proj),
# intermediate 1024:
#   GEMM1 (w13): out [rows, 2048] = A [rows, 4096] x w13 [256, 2048, 4096]
#   GEMM2 (w2):  out [rows, 4096] = A [rows, 1024] x w2  [256, 4096, 1024]
# sglang's cutlass_moe_mxfp4_w4a4_xpu pads every routed expert to 4 rows
# (`_xpu_w4a4_row_alignment(4096, 1024) == 4`) and sizes every buffer from the
# host-side bound routed + 3 * min(E, routed): 256 rows at B8 decode (64 routed
# pairs) and 33536 rows for one 4096-token prefill (32768 routed pairs).

MUSE_EXPERTS, MUSE_TOP_K = 256, 8
MUSE_EXPERT_HIDDEN, MUSE_INTERMEDIATE_TP4 = 4096, 1024
MUSE_DECODE_TOKENS = 8
MUSE_PREFILL_TOKENS = 4096
MUSE_FULL_B8_PREFILL_TOKENS = 8 * 4096
MUSE_GEMMS = {
    # name: (N, K)
    "gemm1_w13": (2 * MUSE_INTERMEDIATE_TP4, MUSE_EXPERT_HIDDEN),
    "gemm2_w2": (MUSE_EXPERT_HIDDEN, MUSE_INTERMEDIATE_TP4),
}


def muse_row_bound(tokens: int) -> int:
    routed = tokens * MUSE_TOP_K
    return routed + (SCALE_ALIGN_ROWS - 1) * min(MUSE_EXPERTS, routed)


MUSE_DECODE_ROWS = muse_row_bound(MUSE_DECODE_TOKENS)  # 256
MUSE_PREFILL_ROWS = muse_row_bound(MUSE_PREFILL_TOKENS)  # 33536
MUSE_FULL_B8_PREFILL_ROWS = muse_row_bound(MUSE_FULL_B8_PREFILL_TOKENS)  # 262912


def muse_raw_histogram(name: str, tokens: int, seed: int = 0) -> torch.Tensor:
    """Unpadded rows per expert ([E] int64) for one routing pattern."""
    g = torch.Generator().manual_seed(seed)
    experts, top_k = MUSE_EXPERTS, MUSE_TOP_K
    if name == "uniform":
        ids = torch.rand(tokens, experts, generator=g).topk(top_k, dim=1).indices
    elif name == "zipf":
        # Router-like skew: a few experts are hit by most tokens.
        bias = -1.2 * torch.log(torch.arange(1, experts + 1, dtype=torch.float32))
        bias = bias[torch.randperm(experts, generator=g)]
        scores = torch.randn(tokens, experts, generator=g) + 2.0 * bias
        ids = scores.topk(top_k, dim=1).indices
    elif name == "concentrated":
        # Every token picks the same top-8 experts.
        ids = torch.randperm(experts, generator=g)[:top_k].repeat(tokens, 1)
    elif name == "hot_expert":
        # Kernel edge case: a single expert holds every routed row.
        counts = torch.zeros(experts, dtype=torch.int64)
        counts[137] = tokens * top_k
        return counts
    elif name == "few_experts":
        # Almost every expert empty; the two routed ones sit at both ends of the range.
        counts = torch.zeros(experts, dtype=torch.int64)
        counts[0] = counts[experts - 1] = 1
        return counts
    elif name == "pad_boundaries":
        # Padded counts 4..40 (around the 8-row decode M tile) on experts at
        # 32/64-expert boundaries; the padded sum fills the 256-row buffer exactly.
        counts = torch.zeros(experts, dtype=torch.int64)
        where = [0, 31, 32, 63, 64, 127, 128, 191, 192, 254, 255]
        sizes = [3, 8, 9, 16, 17, 24, 25, 32, 33, 40, 36]
        for e, rows in zip(where, sizes):
            counts[e] = rows
        return counts
    else:
        raise ValueError(name)
    return torch.bincount(ids.flatten(), minlength=experts)


def pad_counts(counts: torch.Tensor) -> torch.Tensor:
    return (counts + SCALE_ALIGN_ROWS - 1) // SCALE_ALIGN_ROWS * SCALE_ALIGN_ROWS


MUSE_DECODE_HISTOGRAMS = [
    "uniform",
    "zipf",
    "concentrated",
    "hot_expert",
    "few_experts",
    "pad_boundaries",
]


def muse_activations(dist: str, rows: int, k: int, seed: int) -> torch.Tensor:
    """fp32 [rows, k] expert inputs drawn from one data distribution."""
    g = torch.Generator().manual_seed(seed)
    if dist == "normal":
        x = torch.randn(rows, k, generator=g)
    elif dist == "uniform":
        x = torch.rand(rows, k, generator=g) * 2.0 - 1.0
    elif dist == "student_t":
        # Heavy-tailed: Student-t with 3 degrees of freedom (normal / sqrt(chi2/3)).
        z = torch.randn(rows, k, generator=g)
        chi2 = torch.randn(rows, k, 3, generator=g).square().sum(-1)
        x = z / (chi2 / 3.0).sqrt()
    elif dist == "outlier_channels":
        x = torch.randn(rows, k, generator=g)
        x[:, torch.randperm(k, generator=g)[:8]] *= 64.0
    elif dist == "near_zero":
        x = torch.randn(rows, k, generator=g) * 1e-6
    elif dist == "huge":
        x = torch.randn(rows, k, generator=g) * 1e30
    elif dist == "constant":
        x = torch.full((rows, k), 0.75)
    else:
        raise ValueError(dist)
    return x


@pytest.fixture(scope="module")
def muse_random_weights():
    """Random packed E2M1 bytes with random UE8M0 scales, same layout."""
    dev = "xpu"
    sets = {}
    g = torch.Generator().manual_seed(1234)
    for gemm, (n, k) in MUSE_GEMMS.items():
        b = torch.randint(
            0, 256, (MUSE_EXPERTS, n, k // 2), dtype=torch.uint8, generator=g
        )
        # Spread the weight scales over 2^-9..2^8 so every block is weighted
        # differently.
        b_scale = torch.randint(
            118,
            136,
            (MUSE_EXPERTS, k // MXFP4_BLOCK_SIZE, n),
            dtype=torch.uint8,
            generator=g,
        )
        sets[gemm] = (b.to(dev), b_scale.to(dev).transpose(1, 2))
    yield sets
    sets.clear()


def muse_operands(request, kind: str, gemm: str):
    return request.getfixturevalue(f"muse_{kind}_weights")[gemm]


def quantize_activations(x: torch.Tensor, counts: torch.Tensor, allocated: int):
    """Quantize the routed rows with the reference and build the kernel's A
    operands: a [allocated, K/2], a_scale MN-major [allocated, K/32] (zero past
    the used rows), plus the row-major scales the reference dequantizes from.
    """
    dev = "xpu"
    used = int(counts.sum())
    k = x.shape[1]
    a_q, a_s = quantize_mxfp4_2d(x[:used].to(dev))
    a = torch.zeros(allocated, k // 2, dtype=torch.uint8, device=dev)
    a[:used] = a_q
    a_scale = torch.zeros(allocated, k // MXFP4_BLOCK_SIZE, dtype=torch.uint8)
    a_scale[:used] = mn_major_reference(
        a_s.cpu(), [int(r) for r in counts.tolist() if r]
    )
    return a, a_scale.to(dev), a_q, a_s


def grouped_reference(a_q, a_s, b, b_scale, counts) -> torch.Tensor:
    """Dequantized reference for the used rows in fp64, returned on the host.

    The (exact) dequantization and the fp64 matmul run on the inputs' device.
    """
    n = b.shape[1]
    out = torch.zeros(a_q.shape[0], n, dtype=torch.float64)
    offset = 0
    for e, rows in enumerate(counts.tolist()):
        if not rows:
            continue
        left = dequantize_mxfp4_2d(
            a_q[offset : offset + rows], a_s[offset : offset + rows]
        )
        right = dequantize_mxfp4_2d(b[e], b_scale[e].contiguous())
        out[offset : offset + rows] = (left.double() @ right.double().T).cpu()
        offset += rows
    return out


def run_muse_gemm(a, a_scale, b, b_scale, counts, n, k) -> torch.Tensor:

    out = torch.full(
        (a.shape[0], n), float("nan"), dtype=torch.bfloat16, device=a.device
    )
    moe_grouped_mm_nt_xe35_mxfp4_w4a4(
        out,
        a,
        a_scale,
        b,
        b_scale,
        counts.to(device=a.device, dtype=torch.int32),
        n,
        k,
        MUSE_EXPERTS,
    )
    torch.xpu.synchronize()
    return out


def assert_bf16_close(got: torch.Tensor, want: torch.Tensor):
    """bf16 output vs fp32 reference: one bf16 rounding (2^-9 relative) with
    headroom, plus fp32 accumulation-order slack relative to the output range.
    """
    got = got.cpu().double()
    assert got.shape == want.shape, f"{got.shape} vs {want.shape}"
    assert torch.isfinite(
        got
    ).all(), f"{(~torch.isfinite(got)).sum().item()} non-finite outputs"
    peak = want.abs().amax().item()
    err = (got - want).abs()
    bound = want.abs() * 2**-7 + 1e-3 * peak
    bad = err > bound
    assert not bad.any(), (
        f"{bad.sum().item()}/{bad.numel()} outputs out of tolerance, max abs err "
        f"{err.max().item():.4g} (max |ref| {peak:.4g}), first at "
        f"{tuple(bad.nonzero()[0].tolist())}"
    )


@pytest.mark.arch("xe35")
@requires_cri
class TestMuseTp4W4A4GroupedMm:
    """moe_grouped_mm_nt_xe35_mxfp4_w4a4 on the Muse-Spark-Open TP4 rank shapes,
    against the fp32 dequantized reference over every used output element.
    """

    def _check(self, request, kind, gemm, counts, dist, allocated, seed):
        n, k = MUSE_GEMMS[gemm]
        b, b_scale = muse_operands(request, kind, gemm)
        padded_counts = pad_counts(counts)
        used = int(padded_counts.sum())
        assert used <= allocated
        x = muse_activations(dist, used, k, seed)
        a, a_scale, a_q, a_s = quantize_activations(x, padded_counts, allocated)

        got = run_muse_gemm(a, a_scale, b, b_scale, padded_counts, n, k)
        want = grouped_reference(a_q, a_s, b, b_scale, padded_counts)
        assert_bf16_close(got[:used], want)
        # Rows past sum(padded counts) are buffer slack: no expert owns them.
        assert torch.isnan(
            got[used:]
        ).all(), "slack rows past the routed rows were written"

        again = run_muse_gemm(a, a_scale, b, b_scale, padded_counts, n, k)
        assert torch.equal(
            got[:used].view(torch.int16), again[:used].view(torch.int16)
        ), "repeat run is not bitwise identical"

    @torch.inference_mode()
    @pytest.mark.parametrize("histogram", MUSE_DECODE_HISTOGRAMS)
    @pytest.mark.parametrize("kind", ["random"])
    @pytest.mark.parametrize("gemm", list(MUSE_GEMMS))
    def test_b8_decode(self, request, gemm, kind, histogram):
        """B8 decode: 8 tokens x top-8 in the 256-row allocation, which selects
        the TP4 decode tiles."""
        counts = muse_raw_histogram(histogram, MUSE_DECODE_TOKENS, seed=21)
        self._check(request, kind, gemm, counts, "normal", MUSE_DECODE_ROWS, seed=22)

    @torch.inference_mode()
    @pytest.mark.parametrize(
        "dist",
        ["uniform", "student_t", "outlier_channels", "near_zero", "huge", "constant"],
    )
    @pytest.mark.parametrize("kind", ["random"])
    @pytest.mark.parametrize("gemm", list(MUSE_GEMMS))
    def test_b8_decode_distributions(self, request, gemm, kind, dist):
        counts = muse_raw_histogram("uniform", MUSE_DECODE_TOKENS, seed=31)
        self._check(request, kind, gemm, counts, dist, MUSE_DECODE_ROWS, seed=32)

    @torch.inference_mode()
    @pytest.mark.parametrize("gemm", list(MUSE_GEMMS))
    def test_b8_decode_no_routed_rows(self, request, gemm):
        """Every expert empty: nothing may be written."""
        n, k = MUSE_GEMMS[gemm]
        b, b_scale = muse_operands(request, "random", gemm)
        dev = "xpu"
        rows = MUSE_DECODE_ROWS
        a = torch.randint(0, 256, (rows, k // 2), dtype=torch.uint8, device=dev)
        a_scale = torch.full(
            (rows, k // MXFP4_BLOCK_SIZE), 127, dtype=torch.uint8, device=dev
        )
        counts = torch.zeros(MUSE_EXPERTS, dtype=torch.int64)
        got = run_muse_gemm(a, a_scale, b, b_scale, counts, n, k)
        assert torch.isnan(got).all()

    @torch.inference_mode()
    @pytest.mark.parametrize("histogram", ["uniform", "zipf"])
    @pytest.mark.parametrize("kind", ["random"])
    @pytest.mark.parametrize("gemm", list(MUSE_GEMMS))
    def test_m4096_prefill(self, request, gemm, kind, histogram):
        """One 4096-token prefill: 32768 routed rows in the 33536-row allocation,
        which selects the prefill tile families."""
        counts = muse_raw_histogram(histogram, MUSE_PREFILL_TOKENS, seed=41)
        self._check(request, kind, gemm, counts, "normal", MUSE_PREFILL_ROWS, seed=42)

    @torch.inference_mode()
    @pytest.mark.parametrize("gemm", list(MUSE_GEMMS))
    def test_full_b8_prefill_grouped_gemm(self, request, gemm):
        """B8 x ISL4096 for both GEMMs, checking writes and sampled values.

        The M=4096 tests above check every value against the dequantized
        reference. This checks the larger per-expert grid and row offsets
        without doing a full 262144-row CPU matrix multiplication.
        """
        self._check_full_prefill(request, gemm, MUSE_FULL_B8_PREFILL_TOKENS, seed=43)

    @torch.inference_mode()
    @pytest.mark.parametrize("prefill_multiple", [2, 3, 4])
    @pytest.mark.parametrize("gemm", list(MUSE_GEMMS))
    def test_prefill_dispatch_bands_grouped_gemm(self, request, gemm, prefill_multiple):
        """Prefill token counts of 2-4 x 4096 (row counts only; they select the remaining prefill dispatch bands of the
        Muse TP4 shapes (one or two prefetch stages, deferred output stores,
        barrier every 1 or 4 K tiles)."""
        self._check_full_prefill(
            request,
            gemm,
            prefill_multiple * MUSE_PREFILL_TOKENS,
            seed=45 + prefill_multiple,
        )

    def _check_full_prefill(self, request, gemm, tokens, seed):
        mxfp4_moe_scale_to_mn_major = scale_to_mn_major_op()

        n, k = MUSE_GEMMS[gemm]
        b, b_scale = muse_operands(request, "random", gemm)
        counts = pad_counts(muse_raw_histogram("uniform", tokens, seed=seed))
        used = int(counts.sum())
        allocated = muse_row_bound(tokens)
        assert used < allocated
        dev = "xpu"
        torch.manual_seed(seed + 1)
        a = torch.randint(0, 256, (allocated, k // 2), dtype=torch.uint8, device=dev)
        a_scale_rm = torch.randint(
            124, 130, (allocated, k // MXFP4_BLOCK_SIZE), dtype=torch.uint8, device=dev
        )
        a_scale = torch.zeros_like(a_scale_rm)
        mxfp4_moe_scale_to_mn_major(
            a_scale, a_scale_rm, counts.to(dtype=torch.int32, device=dev)
        )
        got = run_muse_gemm(a, a_scale, b, b_scale, counts, n, k)
        assert bool(torch.isfinite(got[:used]).all()), "a routed row was not written"
        assert bool(torch.isnan(got[used:]).all()), "slack rows were written"

        columns = torch.linspace(0, n - 1, 32, device=dev).long()
        starts = torch.cumsum(counts, 0) - counts
        for expert in [0, 31, 32, 63, 64, 127, 128, 191, 192, 254, 255]:
            rows = int(counts[expert])
            assert rows > 2
            # Every row of a few experts (including the padded tail of their
            # last M tile), three rows of the others.
            if expert in (0, 128, 255):
                offsets = torch.arange(rows)
            else:
                offsets = torch.tensor([0, rows // 2, rows - 1])
            row_index = (starts[expert] + offsets).to(dev)
            left = dequantize_mxfp4_2d(
                a[row_index].cpu(), a_scale_rm[row_index].cpu(), torch.float32
            )
            right = dequantize_mxfp4_2d(
                b[expert, columns].cpu(),
                b_scale[expert, columns].contiguous().cpu(),
                torch.float32,
            )
            expected = left.double() @ right.double().T
            assert_bf16_close(got[row_index[:, None], columns], expected)


@pytest.mark.arch("xe35")
@requires_cri
class TestMxfp4W4A4Bf16Rounding:
    """The bf16 output must be the round-to-nearest-even value of the fp32 sum,
    as torch/oneDNN produce it (the Muse slow-reference path runs F.linear).

    W4A4 products carry only a few mantissa bits, so exact bf16 ties are common
    (~6% of Muse gate/up outputs). The Xe float->bf16 epilogue reorder used to
    round them away from zero, biasing every expert GEMM and, through the
    re-quantized SwiGLU activations, moving Muse expert outputs ~1% (rel L2)
    away from the reference. UE8M0 scales are limited to 2^-1..2^1, so every
    product is a multiple of 2^-4 and every partial sum is below
    36 * 4 * 4096 < 2^20: all fp32 partial sums are exact, and the result does
    not depend on accumulation order. Covers the decode, TP4-decode, mid and
    prefill tile families, and the bias (beta=1 fusion) epilogue, whose
    LinearCombination also outputs float before the bf16 reorder.
    """

    @torch.inference_mode()
    @pytest.mark.parametrize("n,k", [(2048, 4096), (4096, 1024)])
    @pytest.mark.parametrize(
        "experts,rows,bias",
        [
            (2, 4, False),  # decode tiles
            (256, 4, False),  # Muse TP4 rank decode: 64 experts x 4 rows of 256
            (8, 16, False),  # mid tiles
            (4, 128, False),  # prefill tiles (avg rows > 32)
            (2, 4, True),  # beta=1 fusion epilogue with a zero bias
        ],
        ids=["decode", "tp4_decode", "mid", "prefill", "bias"],
    )
    def test_ties_round_to_nearest_even(self, n, k, experts, rows, bias):

        dev = "xpu"
        counts = torch.zeros(experts, dtype=torch.int32)
        active = min(experts, 64)
        counts[torch.linspace(0, experts - 1, active).long()] = rows
        total = int(counts.sum())
        g = torch.Generator().manual_seed(n + k + experts + rows)
        a = torch.randint(0, 256, (total, k // 2), dtype=torch.uint8, generator=g)
        a_scale_rm = torch.randint(
            126, 129, (total, k // 32), dtype=torch.uint8, generator=g
        )
        b = torch.randint(0, 256, (experts, n, k // 2), dtype=torch.uint8, generator=g)
        b_scale = torch.randint(
            126, 129, (experts, k // 32, n), dtype=torch.uint8, generator=g
        )
        a_scale = mn_major_reference(a_scale_rm, [rows] * active)
        out = torch.empty(total, n, dtype=torch.bfloat16, device=dev)
        moe_grouped_mm_nt_xe35_mxfp4_w4a4(
            out,
            a.to(dev),
            a_scale.to(dev),
            b.to(dev),
            b_scale.to(dev),
            counts.to(dev),
            n,
            k,
            experts,
            bias=(
                torch.zeros(total, n, dtype=torch.float32, device=dev) if bias else None
            ),
        )
        out = out.cpu()

        cols = torch.linspace(0, n - 1, 128).long()
        offset, ties = 0, 0
        for e in counts.nonzero().flatten().tolist():
            left = dequantize_mxfp4_2d(
                a[offset : offset + rows], a_scale_rm[offset : offset + rows]
            ).double()
            right = dequantize_mxfp4_2d(
                b[e, cols], b_scale[e][:, cols].T.contiguous()
            ).double()
            want = left @ right.T
            assert (want.float().double() == want).all(), "fp32 sum not exact"
            bits = want.float().view(torch.int32)
            ties += int(((bits & 0xFFFF) == 0x8000).sum())
            got = out[offset : offset + rows, cols]
            rne = want.float().to(torch.bfloat16)
            bad = got != rne
            assert not bad.any(), (
                f"expert {e}: {int(bad.sum())} bf16 outputs not RNE, e.g. "
                f"got {got[bad][:4].tolist()} want {rne[bad][:4].tolist()}"
            )
            offset += rows
        assert ties > 0, "operands produced no bf16 ties; the test is vacuous"


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v"]))
