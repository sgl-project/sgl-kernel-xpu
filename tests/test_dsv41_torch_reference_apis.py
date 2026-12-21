"""DeepSeek-V4.1 APIs that run torch implementations until native kernels land,
checked here against independent references, and the optional capabilities this
build reports as unsupported."""

import pytest
import torch
from sgl_kernel import (
    flash_mla_features,
    flash_mla_with_kvcache,
    fp4_paged_mqa_logits,
    fp4_paged_sparse_mqa_logits,
    fused_experts,
    fused_experts_features,
    fused_k_norm_rope_flashmla,
    get_moe_weight_plan,
    mhc_fused_post_pre,
    mhc_fused_post_pre_delayed,
    mhc_pre,
    mhc_pre_delayed,
    mxfp8_linear,
    mxfp8_linear_supported,
    prepack_mxfp8_linear_weight,
    prepare_moe_weights,
)
from sgl_kernel.grouped_scale_layout import (
    CURRENT_LAYOUT,
    pack_grouped_a_scales,
    pack_single_expert_a_scales,
)
from sgl_kernel.mxfp8_act_quant import mxfp8_quantize

DEVICE = "xpu"
HC = 4

# fp32 results of the same math in another reduction order (4096-term GEMM / dots).
FP32_REORDER_TOL = dict(atol=2e-3, rtol=2e-3)
# fp32 mixes computed from a bf16-rounded residual on one side only.
FP32_FROM_BF16_TOL = dict(atol=5e-3, rtol=5e-3)
# bf16 values of O(1) after up to two bf16 roundings (eps 2**-7) on one side.
BF16_TOL = dict(atol=2e-2, rtol=2e-2)
# One bf16 rounding of both sides.
BF16_ONE_ROUNDING_TOL = dict(atol=1e-2, rtol=1e-2)
# fp32 logits of 64-wide FP4 dots, summed over heads in another order.
FP32_LOGITS_TOL = dict(atol=1e-3, rtol=1e-3)


def _mhc_inputs(num_tokens, hidden_size, seed=0):
    torch.manual_seed(seed)
    hc3 = HC * 2 + HC * HC
    residual = torch.randn(num_tokens, HC, hidden_size, device=DEVICE).bfloat16()
    fn = torch.randn(hc3, HC * hidden_size, device=DEVICE) * 1e-3
    hc_scale = torch.randn(3, device=DEVICE)
    hc_base = torch.randn(hc3, device=DEVICE)
    return residual, fn, hc_scale, hc_base


def _collapse(residual, pre_mix):
    x = residual.float()
    if pre_mix is None:
        return x[:, 0].bfloat16()
    return (pre_mix.unsqueeze(-1) * x).sum(1).bfloat16()


@pytest.mark.parametrize("carried", [False, True])
@pytest.mark.parametrize("num_tokens", [1, 33])
def test_mhc_pre_delayed(num_tokens, carried):
    hidden = 1024
    residual, fn, hc_scale, hc_base = _mhc_inputs(num_tokens, hidden)
    common = (residual, fn, hc_scale, hc_base, 1e-6, 1e-3, 1e-3, 2.0, 20)
    pre_mix = torch.rand(num_tokens, HC, device=DEVICE) if carried else None
    post, comb, layer_input, next_pre = mhc_pre_delayed(*common, pre_mix)
    ref_post, ref_comb, _ = mhc_pre(*common)
    assert post.shape == (num_tokens, HC, 1) and next_pre.shape == (num_tokens, HC)
    torch.testing.assert_close(post.squeeze(-1), ref_post, **FP32_REORDER_TOL)
    torch.testing.assert_close(comb, ref_comb, **FP32_REORDER_TOL)
    torch.testing.assert_close(layer_input, _collapse(residual, pre_mix))
    # Without the delay, the block's own pre-mix gives mhc_pre's layer input.
    _, _, own_input = mhc_pre(*common)
    torch.testing.assert_close(_collapse(residual, next_pre), own_input, **BF16_TOL)


def test_mhc_fused_post_pre_delayed():
    num_tokens, hidden = 17, 1024
    residual, fn, hc_scale, hc_base = _mhc_inputs(num_tokens, hidden, seed=1)
    x = torch.randn(num_tokens, hidden, device=DEVICE).bfloat16()
    post_layer_mix = torch.rand(num_tokens, HC, 1, device=DEVICE)
    comb_res_mix = torch.rand(num_tokens, HC, HC, device=DEVICE)
    args = (x, residual, post_layer_mix, comb_res_mix, fn, hc_scale, hc_base)
    args += (1e-6, 1e-3, 1e-3, 2.0, 20)
    pre_mix = torch.rand(num_tokens, HC, device=DEVICE)
    res, post, comb, layer_input, _ = mhc_fused_post_pre_delayed(*args, pre_mix)
    ref_res, ref_post, ref_comb, _ = mhc_fused_post_pre(*args, 0, None, None)
    torch.testing.assert_close(res, ref_res, **BF16_TOL)
    torch.testing.assert_close(
        post.reshape(ref_post.shape), ref_post, **FP32_FROM_BF16_TOL
    )
    torch.testing.assert_close(comb, ref_comb, **FP32_FROM_BF16_TOL)
    torch.testing.assert_close(layer_input, _collapse(res, pre_mix))


def _normed_collapse_reference(residual, pre_mix, weight, eps):
    x = residual.double()
    mixed = x[:, 0] if pre_mix is None else (pre_mix.double().unsqueeze(-1) * x).sum(1)
    inv_rms = torch.rsqrt(mixed.square().mean(-1, keepdim=True) + eps)
    return mixed * inv_rms * weight.double()


@pytest.mark.parametrize("carried", [False, True])
@pytest.mark.parametrize("fused_post", [False, True])
def test_mhc_delayed_rms_norm(fused_post, carried):
    """The normed layer input is rounded to bf16 once, after an fp32 collapse."""
    num_tokens, hidden, eps = 33, 1024, 0.25
    residual, fn, hc_scale, hc_base = _mhc_inputs(num_tokens, hidden, seed=2)
    pre_mix = torch.rand(num_tokens, HC, device=DEVICE) if carried else None
    weight = (torch.randn(hidden, device=DEVICE) * 0.5 + 1).bfloat16()
    common = (fn, hc_scale, hc_base, 1e-6, 1e-3, 1e-3, 2.0, 20, pre_mix, weight, eps)
    if fused_post:
        x = torch.randn(num_tokens, hidden, device=DEVICE).bfloat16()
        post_layer_mix = torch.rand(num_tokens, HC, 1, device=DEVICE)
        comb_res_mix = torch.rand(num_tokens, HC, HC, device=DEVICE)
        residual, _, _, layer_input, _ = mhc_fused_post_pre_delayed(
            x, residual, post_layer_mix, comb_res_mix, *common
        )
    else:
        _, _, layer_input, _ = mhc_pre_delayed(residual, *common)
    ref = _normed_collapse_reference(residual, pre_mix, weight, eps)
    assert layer_input.dtype == torch.bfloat16
    # Half a bf16 ulp, plus fp32 accumulation noise.
    torch.testing.assert_close(layer_input.double(), ref, rtol=2**-8 + 1e-5, atol=1e-5)


def _fp4_cache(pages, page_size, seed):
    g = torch.Generator().manual_seed(seed)
    payload = torch.randint(0, 256, (pages, page_size * 64), generator=g)
    scales = torch.randint(125, 129, (pages, page_size * 4), generator=g)
    flat = torch.cat((payload, scales), 1).to(torch.uint8)
    return flat.view(pages, page_size, 1, 68).to(DEVICE)


@pytest.mark.skipif(
    not hasattr(torch.ops.sgl_kernel, "fp4_paged_mqa_logits"),
    reason="compares the torch implementation with the native kernel",
)
def test_fp4_paged_mqa_logits_torch_matches_native(monkeypatch):
    from sgl_kernel import nsa

    batch, heads, page_size, pages = 3, 32, 64, 6
    kv_cache = _fp4_cache(pages, page_size, 1)
    torch.manual_seed(1)
    q = torch.randint(0, 256, (batch, heads, 64), dtype=torch.uint8, device=DEVICE)
    q_scale = torch.randint(125, 129, (batch, heads, 4), dtype=torch.uint8)
    q_scale = q_scale.view(torch.int32).squeeze(-1).to(DEVICE)
    weights = torch.randn(batch, heads, device=DEVICE)
    seq_lens = torch.tensor([100, 64, 384], dtype=torch.int32, device=DEVICE)
    block_tables = torch.randperm(pages, device=DEVICE).int().repeat(batch, 1)
    args = (kv_cache, weights, seq_lens, block_tables, None, pages * page_size)
    native = fp4_paged_mqa_logits((q, q_scale), *args)
    monkeypatch.setattr(nsa, "_native_op_available", lambda name: False)
    torch_impl = fp4_paged_mqa_logits((q, q_scale), *args)
    torch.testing.assert_close(torch_impl, native, **FP32_LOGITS_TOL)


def test_paged_mqa_logits_torch_ignores_unused_pages_and_empty_batch(monkeypatch):
    from sgl_kernel import nsa

    monkeypatch.setattr(nsa, "_native_op_available", lambda name: False)
    batch, heads, page_size, pages = 2, 32, 64, 2
    kv_cache = _fp4_cache(pages, page_size, 2)
    torch.manual_seed(2)
    q = torch.randint(0, 256, (batch, heads, 64), dtype=torch.uint8, device=DEVICE)
    q_scale = torch.randint(125, 129, (batch, heads, 4), dtype=torch.uint8)
    q_scale = q_scale.view(torch.int32).squeeze(-1).to(DEVICE)
    weights = torch.randn(batch, heads, device=DEVICE)
    seq_lens = torch.tensor([64, 100], dtype=torch.int32, device=DEVICE)
    good = torch.tensor([[1, 0], [0, 1]], dtype=torch.int32, device=DEVICE)
    # Row 0 never reaches its second page: a garbage id there must not be read.
    bad = good.clone()
    bad[0, 1] = 1 << 20
    max_len = pages * page_size
    want = fp4_paged_mqa_logits(
        (q, q_scale), kv_cache, weights, seq_lens, good, None, max_len
    )
    got = fp4_paged_mqa_logits(
        (q, q_scale), kv_cache, weights, seq_lens, bad, None, max_len
    )
    torch.testing.assert_close(got, want, atol=0, rtol=0)

    empty = fp4_paged_mqa_logits(
        (q[:0], q_scale[:0]),
        kv_cache,
        weights[:0],
        seq_lens[:0],
        good[:0],
        None,
        max_len,
    )
    assert empty.shape == (0, max_len)


def test_fp4_paged_mqa_logits_torch_rejects_short_block_table(monkeypatch):
    """As the native kernel does, the torch implementation rejects a block table
    that covers fewer than max_seq_len positions instead of reusing its last page."""
    from sgl_kernel import nsa

    monkeypatch.setattr(nsa, "_native_op_available", lambda name: False)
    heads, page_size = 32, 64
    kv_cache = _fp4_cache(1, page_size, 3)
    q = torch.zeros((1, heads, 64), dtype=torch.uint8, device=DEVICE)
    q_scale = torch.full((1, heads), 127 * 0x01010101, dtype=torch.int32, device=DEVICE)
    weights = torch.ones(1, heads, device=DEVICE)
    seq_lens = torch.tensor([2 * page_size], dtype=torch.int32, device=DEVICE)
    table = torch.zeros((1, 1), dtype=torch.int32, device=DEVICE)
    with pytest.raises(ValueError, match="does not cover max_seq_len"):
        fp4_paged_mqa_logits(
            (q, q_scale), kv_cache, weights, seq_lens, table, None, 2 * page_size
        )


def test_fp4_paged_sparse_mqa_logits_matches_dense():
    rows, heads, page_size, pages, block_size, n = 3, 32, 64, 8, 64, 4
    kv_cache = _fp4_cache(pages, page_size, 0)
    torch.manual_seed(0)
    q = torch.randint(0, 256, (rows, heads, 64), dtype=torch.uint8, device=DEVICE)
    q_scale = torch.randint(125, 129, (rows, heads, 4), dtype=torch.uint8)
    q_scale = q_scale.view(torch.int32).squeeze(-1).to(DEVICE)
    weights = torch.randn(rows, heads, device=DEVICE).bfloat16().float()
    seq_lens = torch.tensor([300, 64, 512], dtype=torch.int32, device=DEVICE)
    block_tables = torch.randperm(pages, device=DEVICE).int().repeat(rows, 1)
    max_len = pages * page_size
    dense = fp4_paged_mqa_logits(
        (q, q_scale), kv_cache, weights, seq_lens, block_tables, None, max_len
    )
    ids = torch.tensor([[4, 0, 2, 1], [0, 1, 2, 3], [7, 6, 5, 4]], device=DEVICE)
    sparse = fp4_paged_sparse_mqa_logits(
        (q, q_scale), kv_cache, weights, seq_lens, block_tables, ids.int(), block_size
    )
    assert sparse.dtype == torch.bfloat16 and sparse.shape == (rows, n * block_size)
    for r in range(rows):
        for j in range(n):
            start = int(ids[r, j]) * block_size
            stop = min(start + block_size, int(seq_lens[r]))
            if stop <= start:
                continue
            got = sparse[r, j * block_size : j * block_size + stop - start].float()
            ref = dense[r, start:stop].bfloat16().float()
            torch.testing.assert_close(got, ref, **BF16_ONE_ROUNDING_TOL)


@pytest.mark.parametrize("m", [1, 37])
def test_mxfp8_linear(m):
    n, k = 128, 256
    torch.manual_seed(m)
    x = torch.randn(m, k, device=DEVICE).bfloat16()
    w = (torch.randn(n, k, device=DEVICE) * 0.1).to(torch.float8_e4m3fn)
    w_scale = torch.randint(124, 130, (k // 32, n), dtype=torch.uint8, device=DEVICE)
    w_scale = w_scale.view(torch.float8_e8m0fnu)
    out = mxfp8_linear(x, prepack_mxfp8_linear_weight(w), w_scale)
    w_ref = w.float() * torch.exp2(
        w_scale.view(torch.uint8).float().t() - 127
    ).repeat_interleave(32, 1)
    q, s = mxfp8_quantize(x)
    a_ref = q.float() * torch.exp2(s.view(torch.uint8).float() - 127).repeat_interleave(
        32, 1
    )
    ref = a_ref @ w_ref.t()
    assert out.dtype == torch.bfloat16 and out.shape == (m, n)
    # Same quantized operands: fp32 accumulation over k terms, then one bf16 rounding.
    atol = k * 2**-24 * (a_ref.abs() @ w_ref.abs().t()).max().item()
    torch.testing.assert_close(
        out.float(), ref, rtol=torch.finfo(torch.bfloat16).eps, atol=atol
    )


def test_pack_grouped_a_scales_single_expert():
    s = torch.randint(0, 255, (37, 8), dtype=torch.uint8, device=DEVICE)
    s = s.view(torch.float8_e8m0fnu)
    counts = torch.tensor([37], dtype=torch.int32, device=DEVICE)
    packed = pack_grouped_a_scales(s, counts, CURRENT_LAYOUT)
    single = pack_single_expert_a_scales(s, CURRENT_LAYOUT)
    n = single.numel()
    assert torch.equal(packed.view(torch.uint8)[0, :n], single.view(torch.uint8)[0])
    assert int(packed.view(torch.uint8)[0, n:].count_nonzero()) == 0


def test_pack_grouped_a_scales_rejects_malformed_inputs():
    counts = torch.tensor([2], dtype=torch.int32, device=DEVICE)
    with pytest.raises(ValueError, match="a_scale.dim"):
        pack_grouped_a_scales(torch.zeros(2, 2, 2, dtype=torch.uint8), counts)
    scales = torch.zeros(4, 2, dtype=torch.uint8, device=DEVICE)
    for bad in (
        counts[:0],
        counts.view(1, 1),
        counts.float(),
    ):
        with pytest.raises(ValueError, match="m_counts"):
            pack_grouped_a_scales(scales, bad)


def test_moe_weight_plan_standard_roundtrip():
    w1 = torch.zeros(2, 64, 128, device=DEVICE).to(torch.float8_e4m3fn)
    w2 = torch.zeros(2, 128, 32, device=DEVICE).to(torch.float8_e4m3fn)
    s1 = torch.zeros(2, 64, 4, dtype=torch.uint8, device=DEVICE)
    s2 = torch.zeros(2, 128, 1, dtype=torch.uint8, device=DEVICE)
    plan = get_moe_weight_plan("mxfp8", (w1, w2), (s1, s2))
    weights, scales = prepare_moe_weights(plan, (w1, w2), (s1, s2))
    assert weights[0] is w1 and scales[1] is s2
    with pytest.raises(ValueError):
        get_moe_weight_plan("int4", (w1, w2), (s1, s2))


def test_moe_weight_plan_validates_inputs():
    w1 = torch.zeros(2, 64, 128, device=DEVICE).to(torch.float8_e4m3fn)
    w2 = torch.zeros(2, 128, 32, device=DEVICE).to(torch.float8_e4m3fn)
    s1 = torch.zeros(2, 64, 4, dtype=torch.uint8, device=DEVICE)
    s2 = torch.zeros(2, 128, 1, dtype=torch.uint8, device=DEVICE)
    plan = get_moe_weight_plan("mxfp8", (w1, w2), (s1, s2))
    bad_shape = torch.zeros(2, 64, 3, dtype=torch.uint8, device=DEVICE)
    with pytest.raises(ValueError, match="shape"):
        prepare_moe_weights(plan, (w1, w2), (bad_shape, s2))
    with pytest.raises(ValueError, match="experts"):
        prepare_moe_weights(plan, (w1, w2[:1]), (s1, s2[:1]))


# Optional capabilities: this build reports them unsupported and rejects the
# arguments that need them, so callers keep their default paths.


def test_optional_features_are_off():
    assert flash_mla_features() == (False, False)
    assert not any(flash_mla_features())
    assert fused_experts_features() == (False,)
    assert not mxfp8_linear_supported()
    assert not mxfp8_linear_supported(128, 256)


def test_flash_mla_with_kvcache_rejects_is_prefill():
    q = torch.zeros(1, 1, 64, 576, dtype=torch.bfloat16, device=DEVICE)
    k_cache = torch.zeros(1, 64, 1, 656, dtype=torch.uint8, device=DEVICE)
    indices = torch.zeros(1, 1, 64, dtype=torch.int32, device=DEVICE)
    with pytest.raises(NotImplementedError, match="fp8_paged_prefill"):
        flash_mla_with_kvcache(
            q, k_cache, indices=indices, is_fp8_kvcache=True, is_prefill=True
        )


def test_fused_experts_rejects_a_mxfp4():
    x = torch.zeros(4, 64, dtype=torch.bfloat16, device=DEVICE)
    w1 = torch.zeros(2, 64, 32, dtype=torch.uint8, device=DEVICE)
    w2 = torch.zeros(2, 64, 16, dtype=torch.uint8, device=DEVICE)
    topk_weights = torch.ones(4, 1, device=DEVICE)
    topk_ids = torch.zeros(4, 1, dtype=torch.int32, device=DEVICE)
    a_q = torch.zeros(4, 32, dtype=torch.uint8, device=DEVICE)
    a_s = torch.zeros(4, 2, dtype=torch.uint8, device=DEVICE)
    with pytest.raises(NotImplementedError, match="mxfp4_act_input"):
        fused_experts(
            x, w1, w2, topk_weights, topk_ids, use_mxfp4_w4a16=True, a_mxfp4=(a_q, a_s)
        )


def test_fused_k_norm_rope_flashmla_rejects_v41_new():
    page_size, tokens = 64, 2
    kv = torch.zeros(tokens, 512, dtype=torch.bfloat16, device=DEVICE)
    weight = torch.ones(512, dtype=torch.bfloat16, device=DEVICE)
    freqs = torch.zeros(64, 64, dtype=torch.float32, device=DEVICE)
    positions = torch.zeros(tokens, dtype=torch.int64, device=DEVICE)
    out_loc = torch.arange(tokens, dtype=torch.int32, device=DEVICE)
    page_bytes = (page_size * 528 + 511) // 512 * 512
    cache = torch.zeros(1, page_bytes, dtype=torch.uint8, device=DEVICE)
    with pytest.raises(RuntimeError, match="layout must be"):
        fused_k_norm_rope_flashmla(
            kv, weight, freqs, positions, out_loc, cache, 1e-6, page_size, "v41_new"
        )
