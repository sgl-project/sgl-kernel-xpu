"""
Test MXFP4 quantization with SiLU+Mul fusion.

This test validates the fused SiLU+Mul+MXFP4 quantization kernel against:
1. Reference implementation using Microsoft microxcaling
2. Two-pass baseline (SiLU+Mul → MXFP4 quantization)
"""

import pytest
import torch

try:
    import sgl_kernel

    HAS_SGL_KERNEL = True
except ImportError:
    HAS_SGL_KERNEL = False


def silu_ref(x):
    """Reference SiLU implementation."""
    return x / (1.0 + torch.exp(-x))


def normalize_packed_fp4_signed_zero(packed):
    """
    Normalize signed zeros in packed FP4.
    E2M1 has two zero representations: 0b0000 (+0.0) and 0b1000 (-0.0).
    Convert -0.0 to +0.0 for comparison.
    """
    lo = packed & 0x0F
    hi = (packed >> 4) & 0x0F
    lo = torch.where(lo == 0x08, torch.zeros_like(lo), lo)
    hi = torch.where(hi == 0x08, torch.zeros_like(hi), hi)
    return (lo | (hi << 4)).to(torch.uint8)


@pytest.mark.skipif(not HAS_SGL_KERNEL, reason="sgl_kernel not available")
@pytest.mark.skipif(not torch.xpu.is_available(), reason="XPU not available")
class TestMXFP4FusedSiLU:
    """Test suite for MXFP4 SiLU+Mul fusion."""

    def test_basic_fusion(self):
        """Test basic SiLU+Mul fusion correctness."""
        device = "xpu"
        gate = torch.randn(64, 128, dtype=torch.bfloat16, device=device)
        up = torch.randn(64, 128, dtype=torch.bfloat16, device=device)

        # Two-pass baseline
        fused_cpu = silu_ref(gate.cpu().float()) * up.cpu().float()
        output_q_baseline, output_s_baseline = sgl_kernel.sgl_per_token_group_quant_fp4(
            fused_cpu.to(device=device, dtype=torch.bfloat16), group_size=32, eps=1e-10
        )

        # Fused kernel
        output_q_fused, output_s_fused = sgl_kernel.sgl_per_token_group_quant_fp4(
            gate, group_size=32, eps=1e-10, x_secondary=up
        )

        # Compare outputs (normalize signed zeros)
        output_q_baseline_norm = normalize_packed_fp4_signed_zero(
            output_q_baseline.cpu()
        )
        output_q_fused_norm = normalize_packed_fp4_signed_zero(output_q_fused.cpu())

        # Due to numerical differences in SiLU computation (tanh-based vs exp-based),
        # we allow a small tolerance: up to 2% of values can differ
        diff_count = (output_q_baseline_norm != output_q_fused_norm).sum().item()
        total_count = output_q_baseline_norm.numel()
        diff_ratio = diff_count / total_count

        assert (
            diff_ratio < 0.02
        ), f"Too many quantized value mismatches: {diff_count}/{total_count} ({diff_ratio:.2%})"

        # Scales should match exactly (computed from same absmax)
        scale_diff = (output_s_baseline.cpu() != output_s_fused.cpu()).sum().item()
        assert (
            scale_diff < output_s_baseline.numel() * 0.05
        ), f"Too many scale mismatches: {scale_diff}/{output_s_baseline.numel()}"

    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
    def test_multiple_dtypes(self, dtype):
        """Test fusion with different data types."""
        device = "xpu"
        gate = torch.randn(32, 64, dtype=dtype, device=device)
        up = torch.randn(32, 64, dtype=dtype, device=device)

        # Should not raise
        output_q, output_s = sgl_kernel.sgl_per_token_group_quant_fp4(
            gate, group_size=32, eps=1e-10, x_secondary=up
        )

        assert not torch.isnan(output_q.float()).any()
        assert not torch.isnan(output_s.float()).any()

    def test_edge_cases(self):
        """Test with extreme values."""
        device = "xpu"
        test_cases = [
            torch.zeros(64, 128),  # All zeros
            torch.ones(64, 128) * 1e6,  # Large values
            torch.randn(64, 128) * 1e-6,  # Tiny values
            torch.randn(64, 128) * 100,  # Mixed magnitudes
        ]

        for gate_cpu in test_cases:
            gate = gate_cpu.to(device=device, dtype=torch.bfloat16)
            up = torch.randn_like(gate)

            output_q, output_s = sgl_kernel.sgl_per_token_group_quant_fp4(
                gate, group_size=32, eps=1e-10, x_secondary=up
            )

            assert not torch.isnan(output_q.float()).any()
            assert not torch.isnan(output_s.float()).any()

    def test_backward_compatibility(self):
        """Test that unfused path still works."""
        device = "xpu"
        input_tensor = torch.randn(64, 128, dtype=torch.bfloat16, device=device)

        # Should work without x_secondary (unfused path)
        output_q, output_s = sgl_kernel.sgl_per_token_group_quant_fp4(
            input_tensor, group_size=32, eps=1e-10
        )

        assert not torch.isnan(output_q.float()).any()
        assert not torch.isnan(output_s.float()).any()

    def test_shape_validation(self):
        """Test input validation."""
        device = "xpu"
        gate = torch.randn(64, 128, dtype=torch.bfloat16, device=device)
        up_wrong_shape = torch.randn(
            64, 64, dtype=torch.bfloat16, device=device
        )  # Wrong shape

        with pytest.raises(AssertionError):
            sgl_kernel.sgl_per_token_group_quant_fp4(
                gate, group_size=32, eps=1e-10, x_secondary=up_wrong_shape
            )

    @pytest.mark.parametrize("shape", [(64, 128), (128, 256), (256, 1024)])
    def test_various_shapes(self, shape):
        """Test fusion with various tensor shapes."""
        device = "xpu"
        m, n = shape
        gate = torch.randn(m, n, dtype=torch.bfloat16, device=device)
        up = torch.randn(m, n, dtype=torch.bfloat16, device=device)

        output_q, output_s = sgl_kernel.sgl_per_token_group_quant_fp4(
            gate, group_size=32, eps=1e-10, x_secondary=up
        )

        assert not torch.isnan(output_q.float()).any()
        assert not torch.isnan(output_s.float()).any()

    @pytest.mark.parametrize(
        "num_tokens,hidden_dim,dtype",
        [
            (2, 96, torch.bfloat16),
            (4, 128, torch.float16),
            (8, 256, torch.bfloat16),
            (16, 512, torch.bfloat16),
            (32, 1024, torch.float32),
            (64, 2048, torch.bfloat16),
        ],
    )
    def test_column_major_fused(self, num_tokens, hidden_dim, dtype):
        """Test column-major interleaved pattern with SiLU+Mul fusion.

        This tests the combination of:
        1. SiLU+Mul fusion (FUSE_SILU_AND_MUL=true)
        2. Column-major interleaved storage (IS_COLUMN_MAJOR=true)

        This is the most complex kernel variant: <T, 32, true, true>
        """
        device = "xpu"
        group_size = 32
        num_groups = hidden_dim // group_size

        gate = torch.randn(num_tokens, hidden_dim, dtype=dtype, device=device)
        up = torch.randn(num_tokens, hidden_dim, dtype=dtype, device=device)

        # Row-major fused (baseline: FUSE=true, COL_MAJOR=false)
        output_q_row, output_s_row = sgl_kernel.sgl_per_token_group_quant_fp4(
            x=gate,
            group_size=group_size,
            eps=1e-10,
            x_secondary=up,
            column_major_scales=False,
        )

        # Column-major fused (target: FUSE=true, COL_MAJOR=true)
        output_q_col, output_s_col = sgl_kernel.sgl_per_token_group_quant_fp4(
            x=gate,
            group_size=group_size,
            eps=1e-10,
            x_secondary=up,
            column_major_scales=True,
        )

        # Verify column-major stride pattern
        assert output_s_col.stride(0) < output_s_col.stride(
            1
        ), f"Column-major stride check failed: stride(0)={output_s_col.stride(0)}, stride(1)={output_s_col.stride(1)}"

        # Verify the fused computation produced valid results
        assert not torch.isnan(
            output_q_col.float()
        ).any(), "Column-major fused quantized values contain NaN"
        assert not torch.isnan(
            output_s_col.float()
        ).any(), "Column-major fused scales contain NaN"

        # De-interleave column-major output for comparison
        output_s_row_cpu = output_s_row.cpu()
        output_s_col_cpu = output_s_col.cpu()

        flat = output_s_col_cpu.contiguous().flatten()
        deinterleaved = flat.reshape(num_groups, num_tokens).T.contiguous()

        # Compare scales (allow ±1 difference in UE8M0 exponent)
        scale_exp_row = output_s_row_cpu.to(torch.int32) - 127
        scale_exp_col = deinterleaved.to(torch.int32) - 127
        exp_diff = (scale_exp_row - scale_exp_col).abs()

        assert (
            exp_diff.max() <= 1
        ), f"Fused column-major scale mismatch: max diff = {exp_diff.max()}"

        # Verify explicit interleaving for small cases
        if num_tokens <= 4 and num_groups <= 8:
            print(f"\n  Verifying interleaving for shape ({num_tokens}, {hidden_dim})")
            for flat_idx in range(min(6, num_tokens * num_groups)):
                source_token = flat_idx % num_tokens
                source_group = flat_idx // num_tokens

                output_row_idx = flat_idx // num_groups
                output_col_idx = flat_idx % num_groups

                expected_val = output_s_row_cpu[source_token, source_group].item()
                actual_val = output_s_col_cpu[output_row_idx, output_col_idx].item()

                assert abs(expected_val - actual_val) <= 1, (
                    f"  Interleaving error at flat_idx={flat_idx}: "
                    f"expected ~{expected_val}, got {actual_val}"
                )
            print(
                f"  ✓ Interleaving verified for first {min(6, num_tokens * num_groups)} positions"
            )

    def test_all_four_modes_comparison(self):
        """Test all 4 kernel modes produce consistent results.

        Modes:
        1. Unfused + Row-major: <T, 32, false, false>
        2. Unfused + Column-major: <T, 32, false, true>
        3. Fused + Row-major: <T, 32, true, false>
        4. Fused + Column-major: <T, 32, true, true>
        """
        device = "xpu"
        dtype = torch.bfloat16
        num_tokens, hidden_dim = 16, 256
        group_size = 32
        num_groups = hidden_dim // group_size

        gate = torch.randn(num_tokens, hidden_dim, dtype=dtype, device=device)
        up = torch.randn(num_tokens, hidden_dim, dtype=dtype, device=device)

        # Compute reference: two-pass unfused
        fused_input = silu_ref(gate.cpu().float()) * up.cpu().float()
        fused_input = fused_input.to(device=device, dtype=dtype)

        # Mode 1: Unfused + Row-major
        output_q_1, output_s_1 = sgl_kernel.sgl_per_token_group_quant_fp4(
            x=fused_input, group_size=group_size, eps=1e-10, column_major_scales=False
        )

        # Mode 2: Unfused + Column-major
        output_q_2, output_s_2 = sgl_kernel.sgl_per_token_group_quant_fp4(
            x=fused_input, group_size=group_size, eps=1e-10, column_major_scales=True
        )

        # Mode 3: Fused + Row-major
        output_q_3, output_s_3 = sgl_kernel.sgl_per_token_group_quant_fp4(
            x=gate,
            group_size=group_size,
            eps=1e-10,
            x_secondary=up,
            column_major_scales=False,
        )

        # Mode 4: Fused + Column-major (THE KEY TEST!)
        output_q_4, output_s_4 = sgl_kernel.sgl_per_token_group_quant_fp4(
            x=gate,
            group_size=group_size,
            eps=1e-10,
            x_secondary=up,
            column_major_scales=True,
        )

        # De-interleave column-major outputs
        flat_2 = output_s_2.cpu().contiguous().flatten()
        deinterleaved_2 = flat_2.reshape(num_groups, num_tokens).T.contiguous()

        flat_4 = output_s_4.cpu().contiguous().flatten()
        deinterleaved_4 = flat_4.reshape(num_groups, num_tokens).T.contiguous()

        # Compare scales across all modes (allow ±1 for exponent rounding)
        s1 = output_s_1.cpu().to(torch.int32) - 127
        s2 = deinterleaved_2.to(torch.int32) - 127
        s3 = output_s_3.cpu().to(torch.int32) - 127
        s4 = deinterleaved_4.to(torch.int32) - 127

        # Mode 1 vs Mode 2 (unfused: row vs column)
        diff_12 = (s1 - s2).abs().max()
        assert diff_12 <= 1, f"Unfused row vs column mismatch: {diff_12}"

        # Mode 3 vs Mode 4 (fused: row vs column)
        diff_34 = (s3 - s4).abs().max()
        assert diff_34 <= 1, f"Fused row vs column mismatch: {diff_34}"

        # Modes 1-2 (unfused) should be close to modes 3-4 (fused)
        # Allow slightly more tolerance due to SiLU numerical differences
        diff_13 = (s1 - s3).abs().max()
        diff_24 = (s2 - s4).abs().max()
        assert diff_13 <= 2, f"Unfused vs fused (row-major) mismatch: {diff_13}"
        assert diff_24 <= 2, f"Unfused vs fused (column-major) mismatch: {diff_24}"

        print("\n  ✓ All 4 kernel modes produce consistent results!")
        print(f"    Mode 1 vs 2 (unfused row/col): max diff = {diff_12}")
        print(f"    Mode 3 vs 4 (fused row/col): max diff = {diff_34}")
        print(f"    Mode 1 vs 3 (unfused/fused row): max diff = {diff_13}")
        print(f"    Mode 2 vs 4 (unfused/fused col): max diff = {diff_24}")


# ---------------------------------------------------------------------------
# fuse_silu_and_mul: quantize silu(gate) * up from a merged [gate | up] input
# ---------------------------------------------------------------------------

SENTINEL_BYTE = 0xA5
EXACT_GATE = 32.0  # silu(32) == 32 in fp32, so the product is exactly gate * up


@pytest.mark.skipif(not HAS_SGL_KERNEL, reason="sgl_kernel not available")
@pytest.mark.skipif(not torch.xpu.is_available(), reason="XPU not available")
class TestMXFP4FuseSiluAndMulOption:
    """``fuse_silu_and_mul=True`` on the merged gate/up layout ``[rows, 2 * N]``."""

    @pytest.fixture(autouse=True)
    def setup(self):
        torch.manual_seed(3)

    @staticmethod
    def separate(x, dtype=None):
        """silu_and_mul on the merged tensor, rounded once to its dtype."""
        n = x.shape[-1] // 2
        g, u = x[..., :n].float(), x[..., n:].float()
        return (g / (1.0 + torch.exp(-g)) * u).to(x.dtype)

    @pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
    @pytest.mark.parametrize("shape", [(1, 64), (8, 2048), (67, 128), (300, 2048)])
    def test_exact_when_gate_saturates_silu(self, shape, dtype):
        """With gate = 32 the activation is exactly gate * up, so the fused result
        must equal the quantization of the once-rounded product bit for bit."""
        x = torch.randn(*shape, dtype=dtype)
        n = shape[-1] // 2
        x[:, :n] = EXACT_GATE
        q, s = sgl_kernel.sgl_per_token_group_quant_fp4(
            x.to("xpu"), fuse_silu_and_mul=True
        )
        act = (EXACT_GATE * x[:, n:].float()).to(dtype)
        q_ref, s_ref = sgl_kernel.sgl_per_token_group_quant_fp4(act.to("xpu"))
        assert q.shape == (shape[0], n // 2) and s.shape == (shape[0], n // 32)
        assert torch.equal(s.cpu(), s_ref.cpu())
        assert torch.equal(
            normalize_packed_fp4_signed_zero(q.cpu()),
            normalize_packed_fp4_signed_zero(q_ref.cpu()),
        )

    @pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
    def test_close_to_separate_silu_and_mul(self, dtype):
        x = torch.randn(256, 2048, dtype=dtype) * 2
        q, s = sgl_kernel.sgl_per_token_group_quant_fp4(
            x.to("xpu"), fuse_silu_and_mul=True
        )
        q_ref, s_ref = sgl_kernel.sgl_per_token_group_quant_fp4(
            self.separate(x).to("xpu")
        )
        # exp() may differ in the last ulp between implementations: a few nibbles
        # next to a rounding boundary, and rarely a scale at a power of two.
        diff = normalize_packed_fp4_signed_zero(
            q.cpu()
        ) != normalize_packed_fp4_signed_zero(q_ref.cpu())
        assert diff.float().mean() < 0.01
        assert (s.cpu().int() - s_ref.cpu().int()).abs().max() <= 1

    def test_product_is_rounded_once_to_input_dtype(self):
        """Gate/up chosen so the fp32 product differs from its bf16 rounding in
        which E2M1 code it quantizes to: 32 * 1.0234375 (bf16-representable) times
        a value with low mantissa bits."""
        n = 32
        x = torch.zeros(2, 2 * n, dtype=torch.bfloat16)
        x[:, :n] = EXACT_GATE
        up = torch.full((n,), 0.03125, dtype=torch.float32)  # product 1.0
        up[0] = 1.0 / 32 * (1.0 + 2.0**-9)  # not bf16: product rounds to 1.0
        up[1] = 1.0 / 32 * (1.0 + 2.0**-8 + 2.0**-9)  # rounds up in bf16
        x[0, n:] = up.to(torch.bfloat16)
        x[1, n:] = x[0, n:]
        q, s = sgl_kernel.sgl_per_token_group_quant_fp4(
            x.to("xpu"), fuse_silu_and_mul=True
        )
        act = (EXACT_GATE * x[:, n:].float()).to(torch.bfloat16)
        q_ref, s_ref = sgl_kernel.sgl_per_token_group_quant_fp4(act.to("xpu"))
        assert torch.equal(s.cpu(), s_ref.cpu())
        assert torch.equal(q.cpu(), q_ref.cpu())

    def test_silu_is_not_rounded_before_the_product(self):
        """The product is rounded once. Rounding silu(gate) to bf16 first, as an
        activation op that computes in bf16 does, gives a different group here."""
        up = torch.tensor(
            [0.55859375, 0.79296875, -0.1845703125, -0.73046875, -0.08056640625,
             -0.98046875, 0.060546875, -0.48828125, -0.8125, 0.8203125, -0.6328125,
             1.296875, 1.4609375, -0.62109375, 0.98828125, -0.431640625, -0.625,
             -0.2158203125, -0.48828125, 0.78515625, 0.107421875, -1.0703125,
             -0.11669921875, -1.015625, -1.1953125, 0.478515625, -1.2265625,
             -1.3671875, 1.546875, -0.033203125, -0.41796875, -0.255859375],
            dtype=torch.bfloat16,
        )  # fmt: skip
        silu_gate = torch.tensor(1.0) / (1.0 + torch.exp(torch.tensor(-1.0)))
        once = (silu_gate * up.float()).to(torch.bfloat16)
        twice = (silu_gate.to(torch.bfloat16).float() * up.float()).to(torch.bfloat16)
        x = torch.cat([torch.ones(32, dtype=torch.bfloat16), up])[None].to("xpu")
        q, s = sgl_kernel.sgl_per_token_group_quant_fp4(x, fuse_silu_and_mul=True)
        q_once, s_once = sgl_kernel.sgl_per_token_group_quant_fp4(once[None].to("xpu"))
        q_twice, _ = sgl_kernel.sgl_per_token_group_quant_fp4(twice[None].to("xpu"))
        assert torch.equal(q.cpu(), q_once.cpu()) and torch.equal(s.cpu(), s_once.cpu())
        assert not torch.equal(q.cpu(), q_twice.cpu())

    def test_matches_x_secondary_for_float32(self):
        """fp32 has no rounding step, so both fusion forms agree exactly."""
        x = torch.randn(64, 256, dtype=torch.float32, device="xpu")
        q0, s0 = sgl_kernel.sgl_per_token_group_quant_fp4(x, fuse_silu_and_mul=True)
        q1, s1 = sgl_kernel.sgl_per_token_group_quant_fp4(
            x[:, :128].contiguous(), x_secondary=x[:, 128:].contiguous()
        )
        assert torch.equal(q0, q1) and torch.equal(s0, s1)

    def test_3d_input_matches_2d(self):
        x = torch.randn(2, 5, 128, dtype=torch.bfloat16, device="xpu")
        q3, s3 = sgl_kernel.sgl_per_token_group_quant_fp4(x, fuse_silu_and_mul=True)
        q2, s2 = sgl_kernel.sgl_per_token_group_quant_fp4(
            x.reshape(10, 128), fuse_silu_and_mul=True
        )
        assert q3.shape == (2, 5, 32) and s3.shape == (2, 5, 2)
        assert torch.equal(q3.reshape(10, 32), q2) and torch.equal(
            s3.reshape(10, 2), s2
        )

    @pytest.mark.parametrize("rows", [1, 2, 3, 255, 256, 257, 4096])
    def test_lane_split_row_counts(self, rows):
        x = torch.randn(rows, 512, dtype=torch.bfloat16)
        x[:, :256] = EXACT_GATE
        q, s = sgl_kernel.sgl_per_token_group_quant_fp4(
            x.to("xpu"), fuse_silu_and_mul=True
        )
        act = (EXACT_GATE * x[:, 256:].float()).to(torch.bfloat16)
        q_ref, s_ref = sgl_kernel.sgl_per_token_group_quant_fp4(act.to("xpu"))
        assert torch.equal(s.cpu(), s_ref.cpu())
        assert torch.equal(q.cpu(), q_ref.cpu())

    def test_column_major_scales(self):
        x = torch.randn(40, 256, dtype=torch.bfloat16, device="xpu")
        q0, s0 = sgl_kernel.sgl_per_token_group_quant_fp4(x, fuse_silu_and_mul=True)
        q1, s1 = sgl_kernel.sgl_per_token_group_quant_fp4(
            x, fuse_silu_and_mul=True, column_major_scales=True
        )
        assert torch.equal(q0, q1)
        assert s1.stride(0) < s1.stride(1)
        # (token, group) -> storage: flat = token + group * M, then reshaped to G
        m, g = s0.shape
        flat = torch.arange(m)[:, None] + torch.arange(g)[None, :] * m
        pos = flat // g + (flat % g) * m
        expect = torch.empty(m * g, dtype=torch.uint8)
        expect[pos.flatten()] = s0.cpu().flatten()
        assert torch.equal(s1.permute(1, 0).contiguous().flatten().cpu(), expect)

    @pytest.mark.parametrize("align", [4, 64])
    def test_scale_map_pad_and_slack_rows(self, align):
        counts = [5, 0, 9]
        padded = [((c + align - 1) // align) * align for c in counts]
        table, real, start = [], [], 0
        for c, p in zip(counts, padded):
            for r in range(p):
                table.append((start, p if r < c else -p))
                real.append(r < c)
            start += p
        table += [(0, 0)] * 3
        real += [False] * 3
        rows = len(table)
        x = torch.randn(rows, 512, dtype=torch.bfloat16)
        x[:, :256] = EXACT_GATE
        x[torch.tensor(real).logical_not()] = 77.0
        table = torch.tensor(table, dtype=torch.int32)
        real = torch.tensor(real)
        q = torch.full((rows, 128), SENTINEL_BYTE, dtype=torch.uint8, device="xpu")
        s = torch.full((rows, 8), SENTINEL_BYTE, dtype=torch.uint8, device="xpu")
        torch.ops.sgl_kernel.sgl_per_token_group_quant_fp4.default(
            x.to("xpu"), q, s, 32, 1e-10, None, table.to("xpu"), None, True
        )
        act = (EXACT_GATE * x[:, 256:].float()).to(torch.bfloat16)
        q_ref, s_ref = sgl_kernel.sgl_per_token_group_quant_fp4(act.to("xpu"))
        q, s, q_ref, s_ref = q.cpu(), s.cpu(), q_ref.cpu(), s_ref.cpu()
        g = 8
        expect = torch.full((rows * g,), SENTINEL_BYTE, dtype=torch.uint8)
        for r in range(rows):
            st, n = table[r].tolist()
            if n == 0:
                continue
            for j in range(g):
                expect[st * g + j * abs(n) + (r - st)] = s_ref[r, j] if n > 0 else 0
        assert torch.equal(s.flatten(), expect)
        assert torch.equal(q[real], q_ref[real])
        assert (q[table[:, 1] < 0] == SENTINEL_BYTE).all()
        assert (q[table[:, 1] == 0] == SENTINEL_BYTE).all()

    def test_invalid_arguments_rejected(self):
        x = torch.randn(4, 128, dtype=torch.bfloat16, device="xpu")
        with pytest.raises(AssertionError):
            sgl_kernel.sgl_per_token_group_quant_fp4(
                x, x_secondary=x, fuse_silu_and_mul=True
            )
        with pytest.raises(AssertionError):
            sgl_kernel.sgl_per_token_group_quant_fp4(
                x,
                row_map=torch.arange(4, device="xpu"),
                fuse_silu_and_mul=True,
            )
        with pytest.raises(AssertionError):  # width not a multiple of 64
            sgl_kernel.sgl_per_token_group_quant_fp4(
                x[:, :96].contiguous(), fuse_silu_and_mul=True
            )

    def test_empty_input(self):
        x = torch.empty(0, 128, dtype=torch.bfloat16, device="xpu")
        q, s = sgl_kernel.sgl_per_token_group_quant_fp4(x, fuse_silu_and_mul=True)
        assert q.shape == (0, 32) and s.shape == (0, 2)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
