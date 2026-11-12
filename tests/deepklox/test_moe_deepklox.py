"""Tests for fused_experts on the deepklox grouped GEMM (USE_DEEPKLOX=1, Xe3P).

The packing and dispatch tests run anywhere sgl_kernel imports: they check the
scale packing against deepklox's own packer, the eligibility rules, and that
fused_experts takes weights and scales prepacked at load time. The end-to-end
tests need an Xe3P XPU with deepklox installed and compare fused_experts with a
dequantized torch reference.
"""

import sys

import pytest
import sgl_kernel.moe as moe_mod
import torch
import torch.nn.functional as F

SCALE_ALIGN = 64


def _reference_pack_a(a_scale: torch.Tensor, counts) -> torch.Tensor:
    """A surface of deepklox.moe_scales.pack_moe_scales_xe3 (block path)."""
    scale_k = a_scale.shape[1]
    blocks, offset = [], 0
    for count in counts:
        padded = (count + SCALE_ALIGN - 1) // SCALE_ALIGN * SCALE_ALIGN
        block = torch.zeros(scale_k, padded, dtype=a_scale.dtype)
        block[:, :count] = a_scale[offset : offset + count].transpose(0, 1)
        blocks.append(block.reshape(-1))
        offset += count
    return torch.cat(blocks)


def _reference_pack_b(b_scale: torch.Tensor) -> torch.Tensor:
    """B surface of deepklox.moe_scales.pack_moe_scales_xe3 (block path)."""
    num_experts, scale_n, scale_k = b_scale.shape
    padded_n = (scale_n + SCALE_ALIGN - 1) // SCALE_ALIGN * SCALE_ALIGN
    blocks = []
    for expert in range(num_experts):
        block = torch.zeros(scale_k, padded_n, dtype=b_scale.dtype)
        block[:, :scale_n] = b_scale[expert].transpose(0, 1)
        blocks.append(block.reshape(-1))
    return torch.cat(blocks)


@pytest.mark.parametrize(
    "counts", [[0, 5, 64, 1], [130], [0, 0, 0], [63, 64, 65, 0, 1], [7] * 16]
)
@pytest.mark.parametrize("scale_k", [1, 4, 40])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float8_e8m0fnu])
def test_pack_a_scales_matches_deepklox_layout(counts, scale_k, dtype):
    rows = sum(counts)
    a_scale = torch.rand(rows, scale_k).add_(0.5)
    a_scale = a_scale.to(dtype) if dtype != torch.float32 else a_scale
    m_counts = torch.tensor(counts, dtype=torch.int32)

    packed = moe_mod._deepklox_pack_a_scales(a_scale, m_counts)

    expected = _reference_pack_a(
        a_scale.view(torch.uint8) if dtype != torch.float32 else a_scale, counts
    )
    got = packed.reshape(-1)
    got = got.view(torch.uint8) if dtype != torch.float32 else got
    assert packed.dim() == 2 and packed.shape[0] == 1
    # moe_gemm's bounds check: a multiple of 64 * scale_k in
    # [rows * scale_k, (rows + 63 * E) * scale_k].
    assert got.numel() % (SCALE_ALIGN * scale_k) == 0
    assert rows * scale_k <= got.numel() <= (rows + 63 * len(counts)) * scale_k
    assert torch.equal(got[: expected.numel()], expected)
    assert not got[expected.numel() :].any()


@pytest.mark.parametrize("shape", [(1, 1, 1), (4, 24, 32), (3, 100, 7)])
def test_pack_b_scales_matches_deepklox_layout(shape):
    b_scale = torch.rand(shape)
    assert torch.equal(
        moe_mod.prepack_moe_weight_scales_xe3(b_scale), _reference_pack_b(b_scale)
    )


def test_pack_matches_installed_deepklox():
    moe_scales = pytest.importorskip("deepklox.moe_scales")
    counts = [3, 0, 70, 64]
    rows, n, k = sum(counts), 256, 512
    a_scale = torch.rand(rows, k // 128)
    b_scale = torch.rand(len(counts), n // 128, k // 128)
    m_counts = torch.tensor(counts, dtype=torch.int32)
    expected_a, expected_b = moe_scales.pack_moe_scales_xe3(
        a_scale, b_scale, m_counts, n, k, len(counts), False, 128, 128
    )
    got_a = moe_mod._deepklox_pack_a_scales(a_scale, m_counts).reshape(-1)
    assert torch.equal(got_a[: expected_a.numel()], expected_a.reshape(-1))
    assert torch.equal(moe_mod.prepack_moe_weight_scales_xe3(b_scale), expected_b)


def _fp8_weights(E=2, N=256, K=512):
    """Weights and packed scales, as the caller passes them after load."""
    w = torch.zeros(E, N, K, dtype=torch.float8_e4m3fn)
    return w, moe_mod.prepack_moe_weight_scales_xe3(torch.ones(E, N // 128, K // 128))


def _mxfp4_weights(E=2, N=256, K=512):
    # E8M0 byte 127 is a scale of 1.0.
    w = torch.zeros(E, N, K // 2, dtype=torch.int8)
    grid = torch.full((E, N, K // 32), 127, dtype=torch.uint8)
    return w, moe_mod.prepack_moe_weight_scales_xe3(grid)


@pytest.fixture
def deepklox_on(monkeypatch):
    monkeypatch.setattr(moe_mod, "use_deepklox_api", lambda: True)
    monkeypatch.setattr(moe_mod, "is_xe3_arch", lambda: True)


def test_quant_selection_fp8_and_mxfp4(deepklox_on):
    w, s = _fp8_weights()
    assert moe_mod._deepklox_moe_quant(w, w, s, s, True, False, False) == "fp8_block"
    w, s = _mxfp4_weights()
    assert moe_mod._deepklox_moe_quant(w, w, s, s, False, True, False) == "mxfp4"
    e8m0 = s.view(torch.float8_e8m0fnu)
    assert moe_mod._deepklox_moe_quant(w, w, e8m0, e8m0, False, True, False) == "mxfp4"
    # fp8 weights with 1x32 e8m0-style uint8 scales are MXFP8.
    w8, _ = _fp8_weights()
    mxfp8_scale = moe_mod.prepack_moe_weight_scales_xe3(
        torch.full((2, 256, 512 // 32), 127, dtype=torch.uint8)
    )
    assert (
        moe_mod._deepklox_moe_quant(
            w8, w8, mxfp8_scale, mxfp8_scale, True, False, False
        )
        == "mxfp8"
    )


@pytest.mark.parametrize("k", [32, 64, 96, 128, 160, 320])
@pytest.mark.parametrize("dtype", [torch.uint8, torch.float8_e8m0fnu])
def test_mxfp8_quant_selection_accepts_k_multiple_of_32(deepklox_on, k, dtype):
    w = torch.zeros(2, 64, k, dtype=torch.float8_e4m3fn)
    scales = moe_mod.prepack_moe_weight_scales_xe3(
        torch.full((2, 64, k // 32), 127, dtype=torch.uint8).view(dtype)
    )
    assert (
        moe_mod._deepklox_moe_quant(w, w, scales, scales, True, False, False) == "mxfp8"
    )


@pytest.mark.parametrize("k1,k2", [(48, 128), (128, 48)])
def test_mxfp8_quant_selection_rejects_unaligned_k(deepklox_on, k1, k2):
    weights = [torch.zeros(2, 64, k, dtype=torch.float8_e4m3fn) for k in (k1, k2)]
    scales = [
        moe_mod.prepack_moe_weight_scales_xe3(
            torch.full((2, 64, k // 32), 127, dtype=torch.uint8)
        )
        for k in (k1, k2)
    ]
    assert (
        moe_mod._deepklox_moe_quant(
            weights[0], weights[1], scales[0], scales[1], True, False, False
        )
        is None
    )


def test_quant_selection_falls_back(deepklox_on, monkeypatch):
    w, s = _mxfp4_weights()
    # Bias, bf16 weights and shapes moe_gemm rejects stay on the native GEMM.
    assert moe_mod._deepklox_moe_quant(w, w, s, s, False, True, True) is None
    assert moe_mod._deepklox_moe_quant(w, w, None, None, False, False, False) is None
    w_k64, s_k64 = _mxfp4_weights(K=64)
    assert (
        moe_mod._deepklox_moe_quant(w_k64, w_k64, s_k64, s_k64, False, True, False)
        is None
    )
    w8, s8 = _fp8_weights()
    assert moe_mod._deepklox_moe_quant(w8, w8, s8[:-1], s8, True, False, False) is None
    # Float32 MXFP4 scales are not deepklox's format.
    s_f32 = moe_mod.prepack_moe_weight_scales_xe3(torch.ones(2, 256, 512 // 32))
    assert moe_mod._deepklox_moe_quant(w, w, s_f32, s_f32, False, True, False) is None
    monkeypatch.setattr(moe_mod, "use_deepklox_api", lambda: False)
    assert moe_mod._deepklox_moe_quant(w, w, s, s, False, True, False) is None


def test_fp8_on_xe3_requires_deepklox(monkeypatch):
    # Xe3 has no native FP8 MoE; without deepklox the call must say so.
    monkeypatch.setattr(moe_mod, "use_deepklox_api", lambda: False)
    monkeypatch.setattr(moe_mod, "is_xe3_arch", lambda: True)
    monkeypatch.setattr(moe_mod, "is_xe2_arch", lambda: False)
    w, s = _fp8_weights()
    x = torch.zeros(4, 512, dtype=torch.bfloat16)
    topk = torch.zeros(4, 1, dtype=torch.int32)
    with pytest.raises(AssertionError, match="USE_DEEPKLOX"):
        moe_mod.fused_experts(
            x,
            w,
            w[:, :, :128].contiguous(),
            topk.float(),
            topk,
            use_fp8_w8a8=True,
            w1_scale=s,
            w2_scale=s,
        )


def test_unpacked_scales_rejected(deepklox_on):
    # fused_experts never packs: scale grids mean the caller skipped the
    # load-time prepack.
    w = torch.zeros(2, 256, 512, dtype=torch.float8_e4m3fn)
    grid = torch.ones(2, 2, 4)
    with pytest.raises(ValueError, match="prepack_moe_weight_scales_xe3"):
        moe_mod._deepklox_moe_quant(w, w, grid, grid, True, False, False)


@pytest.mark.parametrize("block_shape", [[128, 128]])
def test_mxfp8_rejects_foreign_block_shape(monkeypatch, block_shape):
    monkeypatch.setattr(moe_mod, "is_xe3_arch", lambda: False)
    monkeypatch.setattr(moe_mod, "is_xe2_arch", lambda: True)
    monkeypatch.setattr(moe_mod, "use_deepklox_api", lambda: False)
    h = torch.zeros(1, 256, dtype=torch.bfloat16)
    w = torch.zeros(2, 512, 256, dtype=torch.float8_e4m3fn)
    w2 = torch.zeros(2, 256, 256, dtype=torch.float8_e4m3fn)
    scale = torch.zeros(2, 512, 8, dtype=torch.uint8)
    with pytest.raises(AssertionError, match="MXFP8 scales require"):
        moe_mod.fused_experts(
            h,
            w,
            w2,
            torch.ones(1, 1),
            torch.zeros(1, 1, dtype=torch.int32),
            use_fp8_w8a8=True,
            w1_scale=scale,
            w2_scale=scale,
            block_shape=block_shape,
        )


@pytest.mark.parametrize(
    "dtype, store", [(torch.int8, torch.uint8), (torch.float8_e4m3fn, None)]
)
def test_prepack_moe_weights_xe3_keeps_dtype(monkeypatch, dtype, store):
    seen = []

    def fake_prepack(b):
        seen.append(b.dtype)
        return b.clone()

    fake = type(sys)("deepklox")
    fake.prepack_moe_weights_xe3 = fake_prepack
    monkeypatch.setattr(moe_mod, "import_deepklox", lambda: fake)
    w = torch.zeros(2, 64, 128).to(dtype)

    packed = moe_mod.prepack_moe_weights_xe3(w)

    # MXFP4 int8 weights reach deepklox as uint8 and come back as int8.
    assert seen == [store or dtype]
    assert packed.dtype == dtype and packed.shape == w.shape


# ---------------------------------------------------------------------------
# End to end on an Xe3P XPU with deepklox installed.
# ---------------------------------------------------------------------------


def _xe3p_with_deepklox() -> bool:
    if not torch.xpu.is_available():
        return False
    try:
        import deepklox  # noqa: F401
    except ImportError:
        return False
    return moe_mod.is_xe3_arch()


requires_deepklox = pytest.mark.skipif(
    not _xe3p_with_deepklox(), reason="needs an Xe3P XPU with deepklox installed"
)


def _fp8_group_qdq(x: torch.Tensor, group: int = 128) -> torch.Tensor:
    g = x.float().unflatten(-1, (-1, group))
    scale = g.abs().amax(-1, keepdim=True).clamp_min(1e-10) / 448.0
    q = (g / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return (q.float() * scale).flatten(-2)


def _fp8_block_quant(w: torch.Tensor, block: int = 128):
    E, N, K = w.shape
    b = w.float().reshape(E, N // block, block, K // block, block)
    scale = b.abs().amax((2, 4), keepdim=True).clamp_min(1e-10) / 448.0
    q = (b / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    dq = (q.float() * scale).reshape(E, N, K)
    return q.reshape(E, N, K), scale.reshape(E, N // block, K // block), dq


def _mxfp8_quant_dequant(x: torch.Tensor) -> torch.Tensor:
    groups = x.float().reshape(*x.shape[:-1], -1, 32)
    amax = groups.abs().amax(dim=-1, keepdim=True)
    scale_exp = torch.ceil(torch.log2((amax / 448.0).clamp_min(1e-10)))
    scale_exp = scale_exp.clamp(-127, 127)
    scale = torch.exp2(scale_exp)
    q = (groups / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return (q.float() * scale).reshape(x.shape)


def _mxfp8_weight_quant(w: torch.Tensor):
    E, N, K = w.shape
    groups = w.float().reshape(E, N, K // 32, 32)
    amax = groups.abs().amax(dim=-1)
    scale_exp = torch.ceil(torch.log2((amax / 448.0).clamp_min(1e-10)))
    scale_exp = scale_exp.clamp(-127, 127)
    scale = torch.exp2(scale_exp).unsqueeze(-1)
    q = (groups / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    dq = (q.float() * scale).reshape(E, N, K)
    scale_u8 = (scale_exp + 127).to(torch.uint8).reshape(E, N, K // 32)
    return q.reshape(E, N, K), scale_u8, dq


def _mxfp4_qdq(x: torch.Tensor) -> torch.Tensor:
    from mxfp4_utils import dequantize_mxfp4_2d, quantize_mxfp4_2d

    flat = x.float().reshape(-1, x.shape[-1]).cpu()
    packed, scales = quantize_mxfp4_2d(flat, 32)
    return dequantize_mxfp4_2d(packed, scales, dtype=torch.float32).reshape(x.shape)


def _reference_moe(x, w1_dq, w2_dq, topk_ids, topk_w, act_qdq):
    out = torch.zeros(x.shape, dtype=torch.float32)
    x_q = act_qdq(x)
    for t in range(x.shape[0]):
        for k in range(topk_ids.shape[1]):
            e = int(topk_ids[t, k])
            h = x_q[t] @ w1_dq[e].T
            gate, up = h.chunk(2)
            y = act_qdq((F.silu(gate) * up).unsqueeze(0))[0] @ w2_dq[e].T
            out[t] += topk_w[t, k] * y
    return out


def _prepacked(*weights):
    """The weights as SGLang passes them: packed once at load time."""
    return [moe_mod.prepack_moe_weights_xe3(w.xpu()) for w in weights]


def _cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    return F.cosine_similarity(a.flatten().float(), b.flatten().float(), dim=0).item()


@requires_deepklox
@pytest.mark.parametrize("num_tokens,topk,E", [(1, 1, 4), (37, 2, 8)])
def test_fused_experts_fp8_block(monkeypatch, num_tokens, topk, E):
    monkeypatch.setattr(moe_mod, "use_deepklox_api", lambda: True)
    torch.manual_seed(0)
    H, I = 512, 256
    x = torch.randn(num_tokens, H, dtype=torch.bfloat16) * 0.5
    w1_q, w1_s, w1_dq = _fp8_block_quant(torch.randn(E, 2 * I, H) * 0.05)
    w2_q, w2_s, w2_dq = _fp8_block_quant(torch.randn(E, H, I) * 0.05)
    topk_w, topk_ids = torch.topk(torch.softmax(torch.randn(num_tokens, E), -1), topk)

    out = moe_mod.fused_experts(
        x.xpu(),
        *_prepacked(w1_q, w2_q),
        topk_w.xpu(),
        topk_ids.xpu(),
        use_fp8_w8a8=True,
        w1_scale=moe_mod.prepack_moe_weight_scales_xe3(w1_s.xpu()),
        w2_scale=moe_mod.prepack_moe_weight_scales_xe3(w2_s.xpu()),
    )
    ref = _reference_moe(x, w1_dq, w2_dq, topk_ids, topk_w, _fp8_group_qdq)
    assert _cosine(out.cpu(), ref) > 0.99


@requires_deepklox
@pytest.mark.parametrize("num_tokens", [1, 37, 300])
def test_fused_experts_fp8_block_drops_negative_ids(monkeypatch, num_tokens):
    # Expert parallelism marks experts owned by other ranks with -1.
    monkeypatch.setattr(moe_mod, "use_deepklox_api", lambda: True)
    torch.manual_seed(0)
    E, topk, H, I = 8, 4, 512, 256
    x = torch.randn(num_tokens, H, dtype=torch.bfloat16) * 0.5
    w1_q, w1_s, w1_dq = _fp8_block_quant(torch.randn(E, 2 * I, H) * 0.05)
    w2_q, w2_s, w2_dq = _fp8_block_quant(torch.randn(E, H, I) * 0.05)
    topk_w, topk_ids = torch.topk(torch.softmax(torch.randn(num_tokens, E), -1), topk)
    local = topk_ids < E // 2
    local[0] = False  # a token that has no local expert at all

    out = moe_mod.fused_experts(
        x.xpu(),
        *_prepacked(w1_q, w2_q),
        topk_w.xpu(),
        torch.where(local, topk_ids, -1).int().xpu(),
        use_fp8_w8a8=True,
        w1_scale=moe_mod.prepack_moe_weight_scales_xe3(w1_s.xpu()),
        w2_scale=moe_mod.prepack_moe_weight_scales_xe3(w2_s.xpu()),
    )
    ref = _reference_moe(x, w1_dq, w2_dq, topk_ids, topk_w * local, _fp8_group_qdq)
    assert torch.count_nonzero(out[0]) == 0
    if num_tokens > 1:
        assert _cosine(out.cpu(), ref) > 0.99


@requires_deepklox
def test_fused_experts_mxfp8(monkeypatch):
    monkeypatch.setattr(moe_mod, "use_deepklox_api", lambda: True)
    torch.manual_seed(0)
    num_tokens, topk, E = 37, 2, 8
    H, I = 512, 256
    x = torch.randn(num_tokens, H, dtype=torch.bfloat16) * 0.5
    w1_q, w1_s, w1_dq = _mxfp8_weight_quant(torch.randn(E, 2 * I, H) * 0.05)
    w2_q, w2_s, w2_dq = _mxfp8_weight_quant(torch.randn(E, H, I) * 0.05)
    topk_w, topk_ids = torch.topk(torch.softmax(torch.randn(num_tokens, E), -1), topk)

    out = moe_mod.fused_experts(
        x.xpu(),
        *_prepacked(w1_q, w2_q),
        topk_w.xpu(),
        topk_ids.xpu(),
        use_fp8_w8a8=True,
        w1_scale=moe_mod.prepack_moe_weight_scales_xe3(w1_s.xpu()),
        w2_scale=moe_mod.prepack_moe_weight_scales_xe3(w2_s.xpu()),
        block_shape=[1, 32],
    )
    ref = _reference_moe(x, w1_dq, w2_dq, topk_ids, topk_w, _mxfp8_quant_dequant)
    assert _cosine(out.cpu(), ref) > 0.99


@requires_deepklox
@pytest.mark.parametrize("num_tokens,topk,E", [(1, 1, 4), (37, 2, 8)])
def test_fused_experts_mxfp4(monkeypatch, num_tokens, topk, E):
    from mxfp4_utils import dequantize_mxfp4_2d, quantize_mxfp4_2d

    monkeypatch.setattr(moe_mod, "use_deepklox_api", lambda: True)
    torch.manual_seed(0)
    H, I = 512, 256
    x = torch.randn(num_tokens, H, dtype=torch.bfloat16) * 0.5

    def quant_weight(w):
        E_, N, K = w.shape
        packed, scales = quantize_mxfp4_2d(w.reshape(E_ * N, K), 32)
        dq = dequantize_mxfp4_2d(packed, scales, dtype=torch.float32)
        return (
            packed.reshape(E_, N, K // 2).view(torch.int8),
            scales.reshape(E_, N, K // 32),  # E8M0 bytes, as fused_experts takes
            dq.reshape(E_, N, K),
        )

    w1_q, w1_s, w1_dq = quant_weight(torch.randn(E, 2 * I, H) * 0.05)
    w2_q, w2_s, w2_dq = quant_weight(torch.randn(E, H, I) * 0.05)
    topk_w, topk_ids = torch.topk(torch.softmax(torch.randn(num_tokens, E), -1), topk)

    out = moe_mod.fused_experts(
        x.xpu(),
        *_prepacked(w1_q, w2_q),
        topk_w.xpu(),
        topk_ids.xpu(),
        use_mxfp4_w4a16=True,
        w1_scale=moe_mod.prepack_moe_weight_scales_xe3(w1_s.xpu()),
        w2_scale=moe_mod.prepack_moe_weight_scales_xe3(w2_s.xpu()),
    )
    ref = _reference_moe(x, w1_dq, w2_dq, topk_ids, topk_w, _mxfp4_qdq)
    assert _cosine(out.cpu(), ref) > 0.98


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
