"""Tests for stateless per-call scratch allocation in ``sgl_kernel.fused_experts``
(OP-6 compliance & XPU Graph compatibility, Intel Xe2 / BMG).

These tests cover:
  * Stateless module contract: ``sgl_kernel.moe._XPU_GRAPH_SAFE`` is ``True``
    and no process-global ``_get_moe_ws`` / ``_moe_ws_cache`` state exists,
    so callers such as SGLang's ``xpu_scratchpad_patch`` cleanly bypass patching.
  * ``fused_experts`` correctness across varying token counts (matching the
    pure-torch reference).
  * Output non-aliasing across back-to-back calls without ``.clone()``.
  * Multi-bucket XPU Graph capture and replay interleaved with eager calls
    (no dangling scratch addresses across small -> large -> small shapes).
"""

import sys

import pytest
import sgl_kernel.moe as moe_mod
import torch
import utils
from sgl_kernel import fused_experts
from test_moe_gemm import create_random_xpu_tensor, torch_naive_moe

pytestmark = pytest.mark.skipif(
    not torch.xpu.is_available(), reason="Requires Intel XPU"
)


# ---------------------------------------------------------------------------
# Stateless / SGLang forward-compatibility contract.
# ---------------------------------------------------------------------------


def test_moe_module_is_stateless_and_xpu_graph_safe():
    assert getattr(moe_mod, "_XPU_GRAPH_SAFE", False) is True
    assert not hasattr(moe_mod, "_get_moe_ws")
    assert not hasattr(moe_mod, "_moe_ws_cache")
    assert not hasattr(moe_mod, "_moe_ws_view_cache")


# ---------------------------------------------------------------------------
# `fused_experts` per-call allocation end-to-end correctness & graph safety.
# ---------------------------------------------------------------------------

_E, _HIDDEN, _INTER, _TOPK = 8, 256, 512, 2


def _make_moe_case(num_tokens, seed=0):
    torch.xpu.manual_seed_all(seed)
    a = create_random_xpu_tensor((num_tokens, _HIDDEN), torch.bfloat16)
    w1 = create_random_xpu_tensor((_E, 2 * _INTER, _HIDDEN), torch.bfloat16)
    w2 = create_random_xpu_tensor((_E, _HIDDEN, _INTER), torch.bfloat16)
    score = torch.randn([num_tokens, _E], dtype=torch.bfloat16, device="xpu")
    score = torch.softmax(score, dim=-1, dtype=torch.float32)
    topk_weight, topk_ids = torch.topk(score, _TOPK)
    return a, w1, w2, topk_weight, topk_ids


def test_fused_experts_matches_reference():
    a, w1, w2, topk_weight, topk_ids = _make_moe_case(num_tokens=37, seed=1)

    ref = torch_naive_moe(a, w1, w2, topk_ids, topk_weight, _TOPK, None, None)
    out = fused_experts(a, w1, w2, topk_weight, topk_ids)

    torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-3)


def test_fused_experts_across_varying_token_counts():
    token_counts = [37, 91, 8, 257, 37, 1]
    results = []
    references = []

    for step, num_tokens in enumerate(token_counts):
        a, w1, w2, topk_weight, topk_ids = _make_moe_case(
            num_tokens=num_tokens, seed=100 + step
        )
        ref = torch_naive_moe(a, w1, w2, topk_ids, topk_weight, _TOPK, None, None)
        out = fused_experts(a, w1, w2, topk_weight, topk_ids)
        results.append(out.clone())
        references.append(ref)

    for out, ref in zip(results, references):
        torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-3)


def test_fused_experts_output_not_aliased_across_calls():
    """Two back-to-back calls must return independent storage so the first
    result survives the second call untouched even without `.clone()`."""
    a1, w1_, w2_, tw1, ti1 = _make_moe_case(num_tokens=37, seed=7)
    out1 = fused_experts(a1, w1_, w2_, tw1, ti1)
    out1_snapshot = out1.clone()

    a2, w1_, w2_, tw2, ti2 = _make_moe_case(num_tokens=91, seed=8)
    out2 = fused_experts(a2, w1_, w2_, tw2, ti2)

    torch.testing.assert_close(out1, out1_snapshot, rtol=0, atol=0)
    assert out1.data_ptr() != out2.data_ptr()


def test_fused_experts_xpu_graph_interleaved_with_eager():
    """Capture multiple batch-size graphs sharing a private memory pool, run
    larger eager calls between capture and replay, and verify exact replay."""
    torch.manual_seed(2026)
    torch.xpu.manual_seed_all(2026)
    pool = torch.xpu.graph_pool_handle()
    cases = {}
    graphs = {}

    for m in (8, 128, 16):
        a, w1, w2, tw, ti = _make_moe_case(num_tokens=m, seed=200 + m)
        # Warm up kernels before capture.
        eager_ref = fused_experts(a, w1, w2, tw, ti).clone()
        out = torch.empty_like(a)
        g = torch.xpu.XPUGraph()
        torch.xpu.synchronize()
        with torch.xpu.graph(g, pool=pool):
            out.copy_(fused_experts(a, w1, w2, tw, ti))
        cases[m] = (a, w1, w2, tw, ti, eager_ref, out)
        graphs[m] = g

    # Interleave a larger eager call between capture and replay to confirm
    # graphs do not share or depend on any process-global scratch buffer.
    a_big, w1_big, w2_big, tw_big, ti_big = _make_moe_case(num_tokens=257, seed=999)
    _ = fused_experts(a_big, w1_big, w2_big, tw_big, ti_big)
    torch.xpu.synchronize()

    for m in (8, 128, 16):
        _, _, _, _, _, eager_ref, out = cases[m]
        out.zero_()
        graphs[m].replay()
        torch.xpu.synchronize()
        torch.testing.assert_close(out, eager_ref, rtol=0, atol=0)


@pytest.mark.skipif(
    not utils.is_xe2_device(),
    reason="Requires Intel Xe2 for FP8 W8A16 unfused MoE",
)
@pytest.mark.parametrize(
    "hidden,inter",
    [
        (256, 256),  # 3*I > H -> selects 2-slot ping-pong
        (256, 64),  # H > 3*I -> selects 3-slot layout
    ],
)
def test_fused_experts_unfused_slot_layouts_match_reference(hidden, inter):
    """Cover both static 2-slot ping-pong and 3-slot act_buf layouts on FP8 W8A16."""
    torch.manual_seed(303)
    torch.xpu.manual_seed_all(303)
    e, num_tokens, topk = 4, 17, 2
    x = torch.randn((num_tokens, hidden), dtype=torch.bfloat16, device="xpu") * 0.2
    w1_f = torch.randn((e, 2 * inter, hidden), dtype=torch.bfloat16, device="xpu") * 0.1
    w2_f = torch.randn((e, hidden, inter), dtype=torch.bfloat16, device="xpu") * 0.1
    w1 = w1_f.to(torch.float8_e4m3fn)
    w2 = w2_f.to(torch.float8_e4m3fn)
    s1 = torch.full((e, 1), 1.0, dtype=torch.float32, device="xpu")
    s2 = torch.full((e, 1), 1.0, dtype=torch.float32, device="xpu")
    scores = torch.softmax(torch.randn((num_tokens, e), device="xpu"), dim=-1)
    topk_w, topk_i = torch.topk(scores, topk, dim=-1)

    out = fused_experts(
        x, w1, w2, topk_w, topk_i, use_fp8_w8a8=True, w1_scale=s1, w2_scale=s2
    )
    ref = torch_naive_moe(
        x.cpu(),
        w1.to(torch.bfloat16).cpu(),
        w2.to(torch.bfloat16).cpu(),
        topk_i.cpu(),
        topk_w.cpu(),
        topk,
        None,
        None,
    ).to("xpu")
    torch.testing.assert_close(out, ref, rtol=2e-2, atol=2e-2)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
