# SPDX-License-Identifier: Apache-2.0
"""
Tests for ``cutlass_fused_experts_mxfp4``'s bias path (``moe.py``), reached
whenever a caller passes ``bias1``/``bias2``.

GPT-OSS's MoE always carries a real per-expert bias on both its gate_up (w13)
and down (w2) projections, plus clamped-SwiGLU activation params
(``gemm1_alpha``/``gemm1_limit``). Without a bias, ``cutlass_fused_experts_mxfp4``
(see ``test_mxfp4_blockwise_moe.py``) drives ``mxfp4_blockwise_scaled_grouped_mm``
in its bias-less flat-2D mode; with one, it delegates internally to
``_cutlass_fused_experts_mxfp4_w4a4_bias``, which drives the same,
already-merged kernel in its bias-capable ``rows_per_expert`` mode instead
(see ``TestMoeGroupedMmNtXe35Mxfp4W4A4.test_bias`` in that file for the
raw-GEMM level bias check).

Reference values here come from replaying the exact dequantized weights/bias
through plain torch ops (matmul + the same ``swiglu_gpt_oss_sigmoid_alpha``
kernel GPT-OSS itself uses between the two GEMMs), independent of the grouped
GEMM and permutation-map code under test.

This path is correctness-first and is not expert-parallel-aware yet; see
``_cutlass_fused_experts_mxfp4_w4a4_bias``'s docstring in ``moe.py`` for the
known gaps.
"""

import pytest
import torch
from mxfp4_utils import dequantize_mxfp4_2d, quantize_mxfp4_2d
from test_mxfp4_blockwise_moe import is_cri_device, is_xpu_available, requires_cri

MXFP4_BLOCK_SIZE = 32


def _quantize_expert_weights(w: torch.Tensor):
    """w: [E, N, K] fp32 -> (packed uint8 [E, N, K/2], scale uint8 [E, N, K/32],
    dequantized fp32 [E, N, K])."""
    packed, scales, deq = [], [], []
    for e in range(w.shape[0]):
        q, s = quantize_mxfp4_2d(w[e])
        packed.append(q)
        scales.append(s)
        deq.append(dequantize_mxfp4_2d(q, s, torch.float32))
    return torch.stack(packed), torch.stack(scales), torch.stack(deq)


def _make_gpt_oss_layer(num_experts, hidden, inter, seed):
    """A small GPT-OSS-shaped MoE layer: gated (silu) w13/w2, MXFP4-quantized,
    with nonzero fp32 per-expert bias on both projections."""
    g = torch.Generator().manual_seed(seed)
    w13 = torch.randn(num_experts, 2 * inter, hidden, generator=g) * 0.05
    w2 = torch.randn(num_experts, hidden, inter, generator=g) * 0.05
    bias1 = torch.randn(num_experts, 2 * inter, generator=g) * 0.1
    bias2 = torch.randn(num_experts, hidden, generator=g) * 0.1

    w13_q, w13_s, w13_deq = _quantize_expert_weights(w13)
    w2_q, w2_s, w2_deq = _quantize_expert_weights(w2)
    return {
        "w13_q": w13_q,
        "w13_s": w13_s,
        "w13_deq": w13_deq,
        "w2_q": w2_q,
        "w2_s": w2_s,
        "w2_deq": w2_deq,
        "bias1": bias1,
        "bias2": bias2,
    }


def _reference_forward(x, layer, topk_weights, topk_ids, alpha, limit, routed_scaling):
    """Plain-torch MoE forward from the dequantized weights/bias, vectorized
    over every (token, top-k slot) pair. Uses the same clamped-SwiGLU kernel
    GPT-OSS itself calls between the two GEMMs (on XPU, the only device it is
    registered for), so only the two GEMMs and the combine are independently
    reimplemented here.
    """
    tokens, hidden = x.shape
    topk = topk_ids.shape[1]
    flat_ids = topk_ids.reshape(-1)
    flat_weights = topk_weights.reshape(-1).to(torch.float32)

    x_rep = x.float().unsqueeze(1).expand(tokens, topk, hidden).reshape(-1, hidden)
    w13_sel = layer["w13_deq"].index_select(0, flat_ids)
    bias1_sel = layer["bias1"].index_select(0, flat_ids).float()
    gemm1 = torch.einsum("ph,poh->po", x_rep, w13_sel) + bias1_sel

    act = (
        torch.ops.sgl_kernel.swiglu_gpt_oss_sigmoid_alpha(
            gemm1.to(torch.bfloat16).to("xpu"), alpha, limit
        )
        .float()
        .cpu()
    )

    w2_sel = layer["w2_deq"].index_select(0, flat_ids)
    bias2_sel = layer["bias2"].index_select(0, flat_ids).float()
    gemm2 = torch.einsum("pi,phi->ph", act, w2_sel) + bias2_sel

    weighted = gemm2 * flat_weights.unsqueeze(-1)
    token_idx = torch.arange(tokens).repeat_interleave(topk)
    out = torch.zeros(tokens, hidden, dtype=torch.float32)
    out.index_add_(0, token_idx, weighted)
    if routed_scaling is not None:
        out = out * routed_scaling
    return out


def _run_kernel(x, layer, topk_weights, topk_ids, alpha, limit, routed_scaling):
    from sgl_kernel.moe import cutlass_fused_experts_mxfp4

    device = "xpu"
    got = cutlass_fused_experts_mxfp4(
        x.to(device),
        layer["w13_q"].to(device),
        layer["w2_q"].to(device),
        layer["w13_s"].to(device),
        layer["w2_s"].to(device),
        topk_weights.to(device),
        topk_ids.to(device),
        bias1=layer["bias1"].to(device),
        bias2=layer["bias2"].to(device),
        activation="silu",
        gemm1_alpha=alpha,
        gemm1_limit=limit,
        routed_scaling_factor=routed_scaling,
    )
    torch.xpu.synchronize()
    return got.float().cpu()


def _random_routing(tokens, num_experts, topk, seed):
    g = torch.Generator().manual_seed(seed)
    logits = torch.randn(tokens, num_experts, generator=g)
    topk_weights, topk_ids = torch.softmax(logits, dim=-1).topk(topk, dim=-1)
    return topk_weights.to(torch.bfloat16), topk_ids.to(torch.int64)


def _assert_close_to_mxfp4_reference(got: torch.Tensor, ref: torch.Tensor):
    """MXFP4 quantization noise on both GEMM legs plus bf16 rounding: a loose
    but meaningful bound. Matches the magnitude this kernel family's own
    tests use (``assert_moe_close``'s rtol/atol 5e-3) scaled up because the
    GPT-OSS-shaped random weights here are not tuned to be MXFP4-friendly;
    a correlation check catches the more likely failure (routing/bias/layout
    mistakes), which would mostly decorrelate the output rather than just add
    noise.
    """
    assert not torch.isnan(got).any(), "kernel produced NaN"
    assert not torch.isinf(got).any(), "kernel produced Inf"
    assert got.shape == ref.shape
    correlation = torch.corrcoef(torch.stack([got.flatten(), ref.flatten()]))[0, 1]
    assert correlation > 0.98, f"correlation too low: {correlation.item()}"
    rel_err = (got - ref).abs().max().item() / max(ref.abs().max().item(), 1e-6)
    assert rel_err < 0.25, f"relative max error too high: {rel_err}"


@pytest.mark.arch("xe35")
@requires_cri
class TestCutlassFusedExpertsMxfp4Bias:
    """cutlass_fused_experts_mxfp4's bias path vs. a plain-torch,
    dequantized-weight reference, on GPT-OSS-shaped inputs (gate_up + down
    bias, clamped SwiGLU).
    """

    @torch.inference_mode()
    def test_bias_and_clamped_swiglu_matches_reference(self):
        """8 experts, top-2, 37 tokens (not a multiple of anything -- exercises
        the per-expert padding/alignment logic), nonzero bias on both GEMMs,
        GPT-OSS's exact clamped-SwiGLU shape (alpha=1.702, limit=7.0).
        """
        torch.manual_seed(0)
        num_experts, hidden, inter, topk, tokens = 8, 128, 192, 2, 37
        alpha, limit, routed_scaling = 1.702, 7.0, 1.0

        layer = _make_gpt_oss_layer(num_experts, hidden, inter, seed=1)
        x = (torch.randn(tokens, hidden) * 0.3).to(torch.bfloat16)
        topk_weights, topk_ids = _random_routing(tokens, num_experts, topk, seed=2)

        ref = _reference_forward(
            x, layer, topk_weights.float(), topk_ids, alpha, limit, routed_scaling
        )
        got = _run_kernel(
            x, layer, topk_weights, topk_ids, alpha, limit, routed_scaling
        )
        _assert_close_to_mxfp4_reference(got, ref)

    @torch.inference_mode()
    def test_sparse_routing_most_experts_unused(self):
        """Only 2 of 8 experts are ever routed to (the rest take no rows and
        no padded block at all), mirroring
        TestMoeGroupedMmNtXe35Mxfp4W4A4.test_sparse_decode_rows /
        test_unrouted_experts for the bias-less kernel. 13 tokens: also not a
        multiple of the row alignment.
        """
        torch.manual_seed(3)
        num_experts, hidden, inter, topk, tokens = 8, 128, 192, 2, 13
        alpha, limit, routed_scaling = 1.702, 7.0, None

        layer = _make_gpt_oss_layer(num_experts, hidden, inter, seed=4)
        x = (torch.randn(tokens, hidden) * 0.3).to(torch.bfloat16)
        # Every token routes to the same two experts (0 and 5); every other
        # expert has rows_per_expert == 0.
        topk_ids = torch.tensor([[0, 5]] * tokens, dtype=torch.int64)
        topk_weights = torch.softmax(
            torch.randn(tokens, topk, generator=torch.Generator().manual_seed(5)),
            dim=-1,
        ).to(torch.bfloat16)

        ref = _reference_forward(
            x, layer, topk_weights.float(), topk_ids, alpha, limit, routed_scaling
        )
        got = _run_kernel(
            x, layer, topk_weights, topk_ids, alpha, limit, routed_scaling
        )
        _assert_close_to_mxfp4_reference(got, ref)

    @torch.inference_mode()
    def test_no_bias_matches_cutlass_fused_experts_mxfp4(self):
        """With bias=None and plain (unclamped) silu, the bias-mode
        implementation's sync-free rows_per_expert path should agree with
        the existing, well-tested flat-2D cutlass_fused_experts_mxfp4 path on
        the same inputs -- they drive the same underlying grouped GEMM
        kernel through two different calling conventions. (With no bias,
        cutlass_fused_experts_mxfp4 itself always takes the flat-2D path --
        see its docstring -- so this calls the private rows_per_expert-mode
        implementation directly to exercise this comparison at all.)
        """
        from sgl_kernel.moe import (
            _cutlass_fused_experts_mxfp4_w4a4_bias,
            cutlass_fused_experts_mxfp4,
        )

        torch.manual_seed(6)
        num_experts, hidden, inter, topk, tokens = 8, 128, 192, 2, 20
        device = "xpu"

        layer = _make_gpt_oss_layer(num_experts, hidden, inter, seed=7)
        x = (torch.randn(tokens, hidden) * 0.3).to(torch.bfloat16)
        topk_weights, topk_ids = _random_routing(tokens, num_experts, topk, seed=8)

        got_bias_wrapper = _cutlass_fused_experts_mxfp4_w4a4_bias(
            x.to(device),
            layer["w13_q"].to(device),
            layer["w2_q"].to(device),
            layer["w13_s"].to(device),
            layer["w2_s"].to(device),
            topk_weights.to(device),
            topk_ids.to(device),
            bias1=None,
            bias2=None,
            activation="silu",
        )
        got_existing_wrapper = cutlass_fused_experts_mxfp4(
            x.to(device),
            layer["w13_q"].to(device),
            layer["w2_q"].to(device),
            layer["w13_s"].to(device),
            layer["w2_s"].to(device),
            topk_weights.to(device),
            # cutlass_fused_experts_mxfp4's prepare_moe_input requires int32
            # topk_ids; _cutlass_fused_experts_mxfp4_w4a4_bias accepts either.
            topk_ids.to(torch.int32).to(device),
            activation="silu",
        )
        torch.xpu.synchronize()

        got_bias_wrapper = got_bias_wrapper.float().cpu()
        got_existing_wrapper = got_existing_wrapper.float().cpu()
        assert not torch.isnan(got_bias_wrapper).any()
        torch.testing.assert_close(
            got_bias_wrapper, got_existing_wrapper, rtol=5e-2, atol=5e-2
        )


@pytest.mark.arch("xe35")
@requires_cri
class TestSmallPermutationRowLayoutWiring:
    """``_mxfp4_w4a4_row_layout`` calls ``mxfp4_moe_small_permutation_with_expert``
    (one Triton launch) instead of the general torch scatter/cumsum/argsort/
    indexed-write chain whenever the routing is decode-sized
    (``mxfp4_moe_small_permutation_supported``). This compares the two paths
    byte for byte through the whole bias-mode fused-experts call, on
    GPT-OSS-20b/120b's actual expert counts (32, 128; both power-of-two,
    topk 4), by monkeypatching ``mxfp4_moe_small_permutation_supported`` in
    ``sgl_kernel.moe`` to force the general path without otherwise changing
    the call.
    """

    @pytest.mark.parametrize(
        "num_experts", [32, 128], ids=["20b_experts", "120b_experts"]
    )
    @pytest.mark.parametrize("tokens", [1, 2, 4, 8, 16, 32, 64])
    @pytest.mark.parametrize("bias", [False, True])
    @torch.inference_mode()
    def test_small_permutation_matches_general_path(self, num_experts, tokens, bias):
        import sgl_kernel.moe as moe_mod

        hidden, inter, topk = 128, 192, 4
        alpha, limit, routed_scaling = 1.702, 7.0, None
        device = "xpu"

        layer = _make_gpt_oss_layer(num_experts, hidden, inter, seed=100 + tokens)
        x = (torch.randn(tokens, hidden) * 0.3).to(torch.bfloat16)
        topk_weights, topk_ids = _random_routing(
            tokens, num_experts, topk, seed=200 + tokens
        )
        b1 = layer["bias1"].to(device) if bias else None
        b2 = layer["bias2"].to(device) if bias else None

        num_pairs = tokens * topk
        assert moe_mod.mxfp4_moe_small_permutation_supported(num_pairs, num_experts), (
            "this case should hit the small-permutation path; widen the "
            "token counts above or check mxfp4_moe_small_permutation_supported"
        )

        kwargs = dict(
            a=x.to(device),
            w1_q=layer["w13_q"].to(device),
            w2_q=layer["w2_q"].to(device),
            w1_scale=layer["w13_s"].to(device),
            w2_scale=layer["w2_s"].to(device),
            topk_weights=topk_weights.to(device),
            topk_ids=topk_ids.to(device),
            bias1=b1,
            bias2=b2,
            activation="silu",
            gemm1_alpha=alpha,
            gemm1_limit=limit,
            routed_scaling_factor=routed_scaling,
        )

        small_out = moe_mod._cutlass_fused_experts_mxfp4_w4a4_bias(**kwargs)
        torch.xpu.synchronize()

        original = moe_mod.mxfp4_moe_small_permutation_supported
        moe_mod.mxfp4_moe_small_permutation_supported = lambda *a, **kw: False
        try:
            general_out = moe_mod._cutlass_fused_experts_mxfp4_w4a4_bias(**kwargs)
            torch.xpu.synchronize()
        finally:
            moe_mod.mxfp4_moe_small_permutation_supported = original

        assert torch.equal(small_out, general_out)

    @torch.inference_mode()
    def test_falls_back_past_the_shape_limit(self):
        """A routing shape ``mxfp4_moe_small_permutation_supported`` rejects
        (here: more than 256 routed pairs) must still produce a correct,
        finite result through the general torch path, and must agree with
        the general path forced on a small shape (same check as above, at
        a size that would otherwise hit the small-permutation path, to
        confirm the fallback is exercised rather than silently skipped).
        """
        from sgl_kernel.mxfp4_moe_permutation import (
            mxfp4_moe_small_permutation_supported,
        )

        num_experts, hidden, inter, topk, tokens = 32, 128, 192, 4, 256
        alpha, limit, routed_scaling = 1.702, 7.0, 1.0
        assert not mxfp4_moe_small_permutation_supported(tokens * topk, num_experts)

        layer = _make_gpt_oss_layer(num_experts, hidden, inter, seed=9)
        x = (torch.randn(tokens, hidden) * 0.3).to(torch.bfloat16)
        topk_weights, topk_ids = _random_routing(tokens, num_experts, topk, seed=10)

        ref = _reference_forward(
            x, layer, topk_weights.float(), topk_ids, alpha, limit, routed_scaling
        )
        got = _run_kernel(
            x, layer, topk_weights, topk_ids, alpha, limit, routed_scaling
        )
        _assert_close_to_mxfp4_reference(got, ref)


@pytest.mark.arch("xe35")
@requires_cri
class TestInputValidation:
    """Review findings on ``_cutlass_fused_experts_mxfp4_w4a4_bias``: a
    routing/activation row-count mismatch and a caller-supplied ``output``
    of the wrong shape/dtype/device/contiguity must both be rejected before
    they can read or write out of bounds through ``perm_src``/``row_expert``
    or ``apply_shuffle_mul_sum``, not reach the kernel and corrupt memory
    silently.
    """

    @torch.inference_mode()
    def test_rejects_routing_row_count_mismatch(self):
        from sgl_kernel.moe import _cutlass_fused_experts_mxfp4_w4a4_bias

        num_experts, hidden, inter, topk, tokens = 8, 128, 192, 2, 13
        device = "xpu"
        layer = _make_gpt_oss_layer(num_experts, hidden, inter, seed=11)
        x = (torch.randn(tokens, hidden) * 0.3).to(torch.bfloat16)
        # One extra routed token's worth of rows: topk_ids no longer agrees
        # with x's row count.
        topk_weights, topk_ids = _random_routing(tokens + 1, num_experts, topk, seed=12)

        with pytest.raises(AssertionError, match="topk_ids rows"):
            _cutlass_fused_experts_mxfp4_w4a4_bias(
                x.to(device),
                layer["w13_q"].to(device),
                layer["w2_q"].to(device),
                layer["w13_s"].to(device),
                layer["w2_s"].to(device),
                topk_weights.to(device),
                topk_ids.to(device),
                bias1=layer["bias1"].to(device),
                bias2=layer["bias2"].to(device),
                activation="silu",
            )

    @torch.inference_mode()
    def test_accepts_correct_caller_supplied_output_buffer(self):
        """A correctly-shaped/dtyped/contiguous caller-supplied ``output`` is
        written in place and matches the kernel's own freshly-allocated
        output for the same call.
        """
        from sgl_kernel.moe import _cutlass_fused_experts_mxfp4_w4a4_bias

        num_experts, hidden, inter, topk, tokens = 8, 128, 192, 2, 9
        device = "xpu"
        layer = _make_gpt_oss_layer(num_experts, hidden, inter, seed=13)
        x = (torch.randn(tokens, hidden) * 0.3).to(torch.bfloat16)
        topk_weights, topk_ids = _random_routing(tokens, num_experts, topk, seed=14)

        kwargs = dict(
            a=x.to(device),
            w1_q=layer["w13_q"].to(device),
            w2_q=layer["w2_q"].to(device),
            w1_scale=layer["w13_s"].to(device),
            w2_scale=layer["w2_s"].to(device),
            topk_weights=topk_weights.to(device),
            topk_ids=topk_ids.to(device),
            bias1=layer["bias1"].to(device),
            bias2=layer["bias2"].to(device),
            activation="silu",
        )
        fresh = _cutlass_fused_experts_mxfp4_w4a4_bias(**kwargs)
        buf = torch.empty((tokens, hidden), dtype=torch.bfloat16, device=device)
        returned = _cutlass_fused_experts_mxfp4_w4a4_bias(output=buf, **kwargs)
        torch.xpu.synchronize()
        assert returned is buf
        assert torch.equal(buf, fresh)

    @torch.inference_mode()
    @pytest.mark.parametrize(
        "make_bad_output",
        [
            lambda tokens, hidden, device: torch.empty(
                (tokens + 1, hidden), dtype=torch.bfloat16, device=device
            ),
            lambda tokens, hidden, device: torch.empty(
                (tokens, hidden), dtype=torch.float32, device=device
            ),
            lambda tokens, hidden, device: torch.empty(
                (tokens, hidden), dtype=torch.bfloat16, device=device
            ).t(),
        ],
        ids=["wrong_shape", "wrong_dtype", "noncontiguous"],
    )
    def test_rejects_bad_output_buffer(self, make_bad_output):
        from sgl_kernel.moe import _cutlass_fused_experts_mxfp4_w4a4_bias

        num_experts, hidden, inter, topk, tokens = 8, 128, 192, 2, 9
        device = "xpu"
        layer = _make_gpt_oss_layer(num_experts, hidden, inter, seed=15)
        x = (torch.randn(tokens, hidden) * 0.3).to(torch.bfloat16)
        topk_weights, topk_ids = _random_routing(tokens, num_experts, topk, seed=16)
        bad_output = make_bad_output(tokens, hidden, device)

        with pytest.raises(ValueError, match="output must be"):
            with torch.inference_mode():
                _cutlass_fused_experts_mxfp4_w4a4_bias(
                    x.to(device),
                    layer["w13_q"].to(device),
                    layer["w2_q"].to(device),
                    layer["w13_s"].to(device),
                    layer["w2_s"].to(device),
                    topk_weights.to(device),
                    topk_ids.to(device),
                    bias1=layer["bias1"].to(device),
                    bias2=layer["bias2"].to(device),
                    activation="silu",
                    output=bad_output,
                )


@pytest.mark.arch("xe35")
@requires_cri
class TestNdenseScaleCache:
    """``_mxfp4_w4a4_ndense_scale``'s per-weight cache must still speed up
    repeat calls on the same tensor object, must not keep an unreachable
    scale tensor (and its relayout) alive forever, and must not confuse two
    distinct tensor objects for each other.

    It intentionally does *not* detect an in-place update of a cached
    tensor: the natural way to do that, torch's per-tensor version counter,
    raises under ``torch.inference_mode()`` -- the context every real
    caller of this function (including sglang's serving forward pass) uses.
    An in-place update of a cached scale tensor is unsupported by contract:
    expert weight-scale parameters must be treated as immutable for the
    serving process's lifetime; replacing one must use a new tensor object.
    """

    @torch.inference_mode()
    def test_cache_hit_on_same_tensor(self):
        import sgl_kernel.moe as moe_mod

        scale = torch.randint(0, 255, (2, 8, 4), dtype=torch.uint8, device="xpu")
        first = moe_mod._mxfp4_w4a4_ndense_scale(scale)
        second = moe_mod._mxfp4_w4a4_ndense_scale(scale)
        assert first is second, "same tensor, unchanged, should hit the cache"

    @torch.inference_mode()
    def test_distinct_tensors_get_independent_cache_entries(self):
        import sgl_kernel.moe as moe_mod

        scale_a = torch.randint(0, 255, (2, 8, 4), dtype=torch.uint8, device="xpu")
        scale_b = torch.randint(0, 255, (2, 8, 4), dtype=torch.uint8, device="xpu")
        out_a = moe_mod._mxfp4_w4a4_ndense_scale(scale_a)
        out_b = moe_mod._mxfp4_w4a4_ndense_scale(scale_b)
        torch.xpu.synchronize()
        # Replacing a weight's scale (the supported way to "update" it) must
        # use a new tensor object, and must get its own correct relayout,
        # not the other object's cached one.
        assert not torch.equal(out_a, out_b)
        expected_b = scale_b.transpose(1, 2).contiguous().transpose(1, 2)
        assert torch.equal(out_b, expected_b)

    @torch.inference_mode()
    def test_freed_tensor_does_not_leak_its_cache_entry(self):
        import gc

        import sgl_kernel.moe as moe_mod

        scale = torch.zeros((2, 8, 4), dtype=torch.uint8, device="xpu")
        key = id(scale)
        moe_mod._mxfp4_w4a4_ndense_scale(scale)
        assert key in moe_mod._mxfp4_w4a4_ndense_scale_cache

        del scale
        gc.collect()

        assert key not in moe_mod._mxfp4_w4a4_ndense_scale_cache, (
            "the cache must not keep an entry alive once its scale tensor "
            "is unreachable"
        )
