"""Tests for the MoE entry points on the deepklox grouped GEMM (USE_DEEPKLOX=1,
Xe3P): fused_experts (bf16, per-tensor FP8) and cutlass_fused_experts_*
(MXFP8, 128x128-block FP8, MXFP4), which fused_experts forwards to.

The packing and dispatch tests run anywhere sgl_kernel imports: they check the
scale packing against deepklox's own packer, the eligibility rules, that the
entry points take weights and scales prepacked at load time, and the
forwarding. The end-to-end tests need an Xe3P XPU (and deepklox for its
backend) and compare with a dequantized torch reference.
"""

import os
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


def _reference_pack_a_tensor(a_scale: torch.Tensor, counts) -> torch.Tensor:
    """A surface of pack_moe_scales_xe3's tensor path: each row's scale twice."""
    return _reference_pack_a(a_scale.unsqueeze(1).expand(-1, 2), counts)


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


@pytest.mark.parametrize("counts", [[0, 5, 64, 1], [130], [0, 0, 0]])
def test_pack_a_scales_per_tensor(counts):
    rows = sum(counts)
    a_scale = torch.rand(rows).add_(0.5).to(torch.float8_e8m0fnu)
    m_counts = torch.tensor(counts, dtype=torch.int32)

    packed = moe_mod._deepklox_pack_a_scales(a_scale, m_counts)

    # 1-D is the per-tensor tag moe_gemm reads.
    assert packed.dim() == 1 and packed.dtype == torch.float8_e8m0fnu
    expected = _reference_pack_a_tensor(a_scale.view(torch.uint8), counts)
    got = packed.view(torch.uint8)
    assert 2 * rows <= got.numel() <= 2 * (rows + 63 * len(counts))
    assert torch.equal(got[: expected.numel()], expected)
    assert not got[expected.numel() :].any()


def test_pack_b_scales_per_tensor():
    scale = torch.tensor([3, 7], dtype=torch.uint8).view(torch.float8_e8m0fnu)
    packed = moe_mod.prepack_moe_weight_scales_xe3(scale).view(torch.uint8)
    assert packed.shape == (2 * 2 * 64,)
    assert torch.equal(packed, torch.tensor([3, 7]).repeat_interleave(128).byte())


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

    # MXFP8: E8M0 group-32 grids.
    u8 = lambda t: t.view(torch.uint8)  # noqa: E731
    a_mx = torch.randint(100, 140, (rows, k // 32), dtype=torch.uint8).view(
        torch.float8_e8m0fnu
    )
    b_mx = torch.randint(100, 140, (len(counts), n, k // 32), dtype=torch.uint8).view(
        torch.float8_e8m0fnu
    )
    expected_a, expected_b = moe_scales.pack_moe_scales_xe3(
        a_mx, b_mx, m_counts, n, k, len(counts), False
    )
    got_a = u8(moe_mod._deepklox_pack_a_scales(a_mx, m_counts)).reshape(-1)
    assert torch.equal(got_a[: expected_a.numel()], u8(expected_a).reshape(-1))
    assert torch.equal(u8(moe_mod.prepack_moe_weight_scales_xe3(b_mx)), u8(expected_b))

    # Per-tensor: one E8M0 scale per row and per expert.
    a_t = a_mx[:, 0].contiguous()
    b_t = b_mx[:, 0, 0].contiguous()
    expected_a, expected_b = moe_scales.pack_moe_scales_xe3(
        a_t, b_t, m_counts, n, k, len(counts), True
    )
    got_a = u8(moe_mod._deepklox_pack_a_scales(a_t, m_counts))
    assert got_a.dim() == expected_a.dim() == 1
    assert torch.equal(got_a[: expected_a.numel()], u8(expected_a))
    assert torch.equal(u8(moe_mod.prepack_moe_weight_scales_xe3(b_t)), u8(expected_b))


def _fp8_weights(E=2, N=256, K=512):
    """Weights and packed scales, as the caller passes them after load."""
    w = torch.zeros(E, N, K, dtype=torch.float8_e4m3fn)
    return w, moe_mod.prepack_moe_weight_scales_xe3(torch.ones(E, N // 128, K // 128))


def _mxfp8_weights(E=2, N=256, K=512):
    w = torch.zeros(E, N, K, dtype=torch.float8_e4m3fn)
    grid = torch.full((E, N, K // 32), 127, dtype=torch.uint8)
    return w, moe_mod.prepack_moe_weight_scales_xe3(grid)


def _tensor_weights(E=2, N=256, K=512):
    w = torch.zeros(E, N, K, dtype=torch.float8_e4m3fn)
    return w, moe_mod.prepack_moe_weight_scales_xe3(
        torch.full((E,), 127, dtype=torch.uint8)
    )


def _mxfp4_weights(E=2, N=256, K=512):
    # E8M0 byte 127 is a scale of 1.0.
    w = torch.zeros(E, N, K // 2, dtype=torch.int8)
    grid = torch.full((E, N, K // 32), 127, dtype=torch.uint8)
    return w, moe_mod.prepack_moe_weight_scales_xe3(grid)


@pytest.fixture
def deepklox_on(monkeypatch):
    monkeypatch.setattr(moe_mod, "use_deepklox_api", lambda: True)
    monkeypatch.setattr(moe_mod, "is_xe3_arch", lambda: True)


_FP8_KINDS = ("fp8_block", "mxfp8", "fp8_tensor")


def _kind(w, s, kinds, s2=None):
    return moe_mod._deepklox_packed_kind(
        w, w, s, s if s2 is None else s2, kinds, "fused_experts"
    )


def test_quant_selection(deepklox_on):
    w, s = _fp8_weights()
    assert _kind(w, s, _FP8_KINDS) == "fp8_block"
    w, s = _mxfp8_weights()
    assert _kind(w, s, _FP8_KINDS) == "mxfp8"
    assert _kind(w, s.view(torch.float8_e8m0fnu), _FP8_KINDS) == "mxfp8"
    w, s = _tensor_weights()
    assert _kind(w, s, _FP8_KINDS) == "fp8_tensor"
    w, s = _mxfp4_weights()
    assert _kind(w, s, ("mxfp4",)) == "mxfp4"
    assert _kind(w, s.view(torch.float8_e8m0fnu), ("mxfp4",)) == "mxfp4"
    w = torch.zeros(2, 256, 512, dtype=torch.bfloat16)
    setattr(w, moe_mod._DEEPKLOX_PREPACKED_ATTR, True)
    assert _kind(w, None, ("bf16",)) == "bf16"


@pytest.mark.parametrize("k", [32, 64, 96, 128, 160, 320])
@pytest.mark.parametrize("dtype", [torch.uint8, torch.float8_e8m0fnu])
def test_mxfp8_quant_selection_accepts_k_multiple_of_32(deepklox_on, k, dtype):
    w = torch.zeros(2, 64, k, dtype=torch.float8_e4m3fn)
    scales = moe_mod.prepack_moe_weight_scales_xe3(
        torch.full((2, 64, k // 32), 127, dtype=torch.uint8).view(dtype)
    )
    assert _kind(w, scales, _FP8_KINDS) == "mxfp8"


@pytest.mark.parametrize("k1,k2", [(48, 128), (128, 48)])
def test_mxfp8_quant_selection_rejects_unaligned_k(deepklox_on, k1, k2):
    weights = [torch.zeros(2, 64, k, dtype=torch.float8_e4m3fn) for k in (k1, k2)]
    scales = [
        moe_mod.prepack_moe_weight_scales_xe3(
            torch.full((2, 64, k // 32), 127, dtype=torch.uint8)
        )
        for k in (k1, k2)
    ]
    kind = moe_mod._deepklox_packed_kind(*weights, *scales, _FP8_KINDS, "fused_experts")
    assert kind is None


@pytest.mark.parametrize("k", [64, 192, 320, 640])
def test_mxfp4_quant_selection_accepts_k_tails(deepklox_on, k):
    w, scales = _mxfp4_weights(K=k)
    assert _kind(w, scales, ("mxfp4",)) == "mxfp4"


def test_mxfp4_k_tail_dispatch_uses_generic_moe_gemm(monkeypatch):
    a = torch.zeros(3, 320, dtype=torch.bfloat16)
    weights, scales = _mxfp4_weights(E=2, N=64, K=320)
    counts = torch.tensor([1, 2], dtype=torch.int32)
    a_scale = torch.full((3, 10), 127, dtype=torch.uint8)
    a_quant = torch.zeros(3, 160, dtype=torch.uint8)
    out = torch.empty(3, 64, dtype=torch.bfloat16)
    captured = {}
    fake = type(sys)("deepklox")
    fake.moe_gemm = lambda *args, **kwargs: captured.update(args=args, **kwargs)
    monkeypatch.setattr(moe_mod, "import_deepklox", lambda: fake)
    monkeypatch.setattr(
        moe_mod, "sgl_per_token_group_quant_fp4", lambda *a, **k: (a_quant, a_scale)
    )

    moe_mod._deepklox_grouped_gemm(out, a, weights, scales, counts, "mxfp4")

    assert captured["out"] is out and captured["m_counts"] is counts
    assert captured["args"][0] is a_quant
    assert captured["args"][1].dtype == torch.uint8
    assert captured["b_scale"].dtype == torch.float8_e8m0fnu
    expected = _reference_pack_a(a_scale, counts.tolist())
    actual = captured["a_scale"].view(torch.uint8).reshape(-1)
    assert torch.equal(actual[: expected.numel()], expected)


def test_quant_selection_falls_back(deepklox_on, monkeypatch):
    w, s = _mxfp4_weights()
    # Missing scales and shapes moe_gemm rejects stay on the native GEMM.
    assert _kind(w, None, ("mxfp4",)) is None
    w_k32, s_k32 = _mxfp4_weights(K=32)
    assert _kind(w_k32, s_k32, ("mxfp4",)) is None
    w8, s8 = _fp8_weights()
    assert _kind(w8, s8[:-1], _FP8_KINDS, s8) is None
    # float32 MXFP4 scales are not deepklox's format.
    s_f32 = moe_mod.prepack_moe_weight_scales_xe3(torch.ones(2, 256, 512 // 32))
    assert _kind(w, s_f32, ("mxfp4",)) is None
    monkeypatch.setattr(moe_mod, "use_deepklox_api", lambda: False)
    assert _kind(w, s, ("mxfp4",)) is None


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


@pytest.mark.parametrize(
    "w, grid, kinds",
    [
        (
            torch.zeros(2, 256, 512, dtype=torch.float8_e4m3fn),
            torch.ones(2, 2, 4),
            _FP8_KINDS,
        ),
        (
            torch.zeros(2, 256, 512, dtype=torch.float8_e4m3fn),
            torch.full((2, 256, 16), 127, dtype=torch.uint8),
            _FP8_KINDS,
        ),
        (
            torch.zeros(2, 256, 512, dtype=torch.float8_e4m3fn),
            torch.full((2,), 127, dtype=torch.uint8),
            _FP8_KINDS,
        ),
        (
            torch.zeros(2, 256, 256, dtype=torch.int8),
            torch.full((2, 256, 16), 127, dtype=torch.uint8),
            ("mxfp4",),
        ),
    ],
)
def test_unpacked_scales_rejected(deepklox_on, w, grid, kinds):
    # The entry points never pack: scale grids mean the caller skipped the
    # load-time prepack.
    with pytest.raises(ValueError, match="prepack_moe_weight_scales_xe3"):
        _kind(w, grid, kinds)


def test_unmarked_bf16_rejected(deepklox_on):
    # bf16 has no scales to tell packed from natural layout.
    w = torch.zeros(2, 256, 512, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="prepack_moe_weights_xe3"):
        _kind(w, None, ("bf16",))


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
    "make, kwargs, target, use_mxfp8",
    [
        (_fp8_weights, dict(use_fp8_w8a8=True), "cutlass_fused_experts_fp8", False),
        (_mxfp8_weights, dict(use_fp8_w8a8=True), "cutlass_fused_experts_fp8", True),
        (
            _mxfp4_weights,
            dict(use_mxfp4_w4a16=True),
            "cutlass_fused_experts_mxfp4",
            None,
        ),
    ],
)
def test_block_scaled_forwarded_to_cutlass(
    deepklox_on, monkeypatch, make, kwargs, target, use_mxfp8
):
    # fused_experts hands the block-scaled formats, with their activation
    # options, to cutlass_fused_experts_*, which own both backends.
    monkeypatch.setattr(moe_mod, "is_xe2_arch", lambda: False)
    calls = []
    monkeypatch.setattr(
        moe_mod, target, lambda *args, **kw: calls.append((args, kw)) or args[0]
    )
    w1, s1 = make(N=512)
    w2, s2 = make(N=512, K=256)
    x = torch.zeros(4, 512, dtype=torch.bfloat16)
    topk = torch.zeros(4, 1, dtype=torch.int32)

    moe_mod.fused_experts(
        x,
        w1,
        w2,
        topk.float(),
        topk,
        w1_scale=s1,
        w2_scale=s2,
        activation="gelu",
        routed_scaling_factor=2.5,
        **kwargs,
    )

    ((args, kw),) = calls
    assert args[1] is w1 and args[3] is s1
    assert kw["activation"] == "gelu" and kw["routed_scaling_factor"] == 2.5
    if use_mxfp8 is not None:
        assert kw["use_mxfp8"] is use_mxfp8


def test_cutlass_wrappers_check_packing(deepklox_on):
    # With the flag on, bf16 activations and grids: the load-time prepack was
    # skipped. Packed scales with the flag off can run nowhere.
    w1, _ = _mxfp4_weights(N=512)
    w2, _ = _mxfp4_weights(N=512, K=256)
    grid1 = torch.full((2, 512, 16), 127, dtype=torch.uint8)
    grid2 = torch.full((2, 512, 8), 127, dtype=torch.uint8)
    x = torch.zeros(4, 512, dtype=torch.bfloat16)
    topk = torch.zeros(4, 1, dtype=torch.int32)
    with pytest.raises(ValueError, match="prepack_moe_weight_scales_xe3"):
        moe_mod.cutlass_fused_experts_mxfp4(x, w1, w2, grid1, grid2, topk.float(), topk)


def test_cutlass_wrappers_reject_packed_without_deepklox(monkeypatch):
    monkeypatch.setattr(moe_mod, "use_deepklox_api", lambda: False)
    w1, s1 = _mxfp4_weights(N=512)
    w2, s2 = _mxfp4_weights(N=512, K=256)
    x = torch.zeros(4, 512, dtype=torch.bfloat16)
    topk = torch.zeros(4, 1, dtype=torch.int32)
    with pytest.raises(ValueError, match="run only on deepklox"):
        moe_mod.cutlass_fused_experts_mxfp4(x, w1, w2, s1, s2, topk.float(), topk)


@pytest.mark.parametrize("kind", ["fp8_block", "mxfp4"])
def test_cutlass_wrappers_reject_marked_weights_on_native(monkeypatch, kind):
    # Natural scales with prepacked weights would pass every shape check, and
    # the native GEMMs would read the register image as a natural layout.
    monkeypatch.setattr(moe_mod, "use_deepklox_api", lambda: False)
    if kind == "mxfp4":
        hidden = 512
        w1, w2 = (
            torch.zeros(2, n, k, dtype=torch.uint8) for n, k in ((512, 256), (512, 128))
        )
        s1 = torch.full((2, 512, 16), 127, dtype=torch.uint8)
        s2 = torch.full((2, 512, 8), 127, dtype=torch.uint8)
    else:
        hidden = 256
        w1, w2 = (
            torch.zeros(2, n, k, dtype=torch.float8_e4m3fn)
            for n, k in ((256, 256), (256, 128))
        )
        s1, s2 = torch.ones(2, 2, 2), torch.ones(2, 2, 1)
    for w in (w1, w2):
        setattr(w, moe_mod._DEEPKLOX_PREPACKED_ATTR, True)
    x = torch.zeros(4, hidden, dtype=torch.bfloat16)
    topk = torch.zeros(4, 1, dtype=torch.int32)
    with pytest.raises(ValueError, match="prepacked for deepklox"):
        _call_cutlass(kind, x, w1, w2, s1, s2, topk.float(), topk)


def test_ambiguous_mxfp8_and_tensor_scales(deepklox_on):
    # (K/32) * round_up(N, 64) == 128 for both weights: an MXFP8 surface is as
    # long as a per-tensor one. Without block_shape that means per-tensor.
    w1 = torch.zeros(2, 128, 32, dtype=torch.float8_e4m3fn)
    w2 = torch.zeros(2, 32, 64, dtype=torch.float8_e4m3fn)
    s = moe_mod.prepack_moe_weight_scales_xe3(torch.full((2,), 127, dtype=torch.uint8))
    pick = lambda kinds: moe_mod._deepklox_packed_kind(  # noqa: E731
        w1, w2, s, s, kinds, "fused_experts"
    )
    assert pick(moe_mod._DEEPKLOX_FP8_KINDS_UNHINTED) == "fp8_tensor"
    assert pick(("mxfp8",)) == "mxfp8"


@pytest.mark.parametrize(
    "dtype, store",
    [(torch.int8, torch.uint8), (torch.float8_e4m3fn, None), (torch.bfloat16, None)],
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
    assert getattr(packed, moe_mod._DEEPKLOX_PREPACKED_ATTR, False)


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
@pytest.mark.parametrize("intermediate", [256, 320])
@pytest.mark.parametrize("num_tokens,topk,E", [(1, 1, 4), (37, 2, 8), (37, 8, 32)])
def test_fused_experts_mxfp4(monkeypatch, num_tokens, topk, E, intermediate):
    from mxfp4_utils import dequantize_mxfp4_2d, quantize_mxfp4_2d

    monkeypatch.setattr(moe_mod, "use_deepklox_api", lambda: True)
    torch.manual_seed(0)
    H, I = 512, intermediate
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


@requires_deepklox
@pytest.mark.parametrize(
    "num_tokens,topk,E", [(1, 4, 8), (37, 4, 8), (300, 4, 8), (37, 8, 32)]
)
def test_fused_experts_mxfp4_drops_negative_ids(monkeypatch, num_tokens, topk, E):
    monkeypatch.setattr(moe_mod, "use_deepklox_api", lambda: True)
    torch.manual_seed(0)
    H, I = 512, 256
    x = torch.randn(num_tokens, H, dtype=torch.bfloat16) * 0.5
    w1_q, w1_s, w1_dq = _mxfp4_quant(torch.randn(E, 2 * I, H) * 0.05)
    w2_q, w2_s, w2_dq = _mxfp4_quant(torch.randn(E, H, I) * 0.05)
    topk_w, topk_ids = torch.topk(torch.softmax(torch.randn(num_tokens, E), -1), topk)
    local = topk_ids < E // 2
    local[0] = False

    out = moe_mod.fused_experts(
        x.xpu(),
        *_prepacked(w1_q, w2_q),
        topk_w.xpu(),
        torch.where(local, topk_ids, -1).int().xpu(),
        use_mxfp4_w4a16=True,
        w1_scale=moe_mod.prepack_moe_weight_scales_xe3(w1_s.xpu()),
        w2_scale=moe_mod.prepack_moe_weight_scales_xe3(w2_s.xpu()),
    )
    ref = _reference_moe(x, w1_dq, w2_dq, topk_ids, topk_w * local, _mxfp4_qdq)
    assert torch.count_nonzero(out[0]) == 0
    if num_tokens > 1:
        assert _cosine(out.cpu(), ref) > 0.98


@pytest.mark.parametrize("num_rows,expected", [(64, 64), (8192, 3000)])
def test_routed_rows_trims_large_calls_only(num_rows, expected):
    m_counts = torch.tensor([1000, 0, 2000], dtype=torch.int32)
    assert moe_mod._routed_rows(m_counts, num_rows) == expected


def test_deepklox_fused_moe_with_no_local_route_zeroes_output(monkeypatch):
    def no_gemm(*args, **kwargs):
        raise AssertionError("no row is routed here")

    monkeypatch.setattr(moe_mod, "_deepklox_grouped_gemm", no_gemm)
    rows = 2 * moe_mod._DEEPKLOX_TRIM_MIN_ROWS
    out = torch.ones(rows // 4, 64, dtype=torch.bfloat16)
    moe_mod._deepklox_fused_moe(
        torch.empty(rows, 64, dtype=torch.bfloat16),
        None,
        None,
        None,
        None,
        "mxfp4",
        torch.zeros(4, dtype=torch.int32),
        torch.full((rows,), -1, dtype=torch.int32),
        torch.ones(rows // 4, 4),
        out,
        "silu",
        None,
        None,
        None,
        None,
    )
    assert torch.count_nonzero(out) == 0


@requires_deepklox
def test_fused_experts_mxfp4_ep_trims_unrouted_rows(monkeypatch):
    # Expert parallelism: half the experts live on other ranks (-1 ids). The
    # trimmed call must match running every row bit for bit.
    monkeypatch.setattr(moe_mod, "use_deepklox_api", lambda: True)
    torch.manual_seed(0)
    num_tokens, topk, E, intermediate = 2048, 4, 8, 256
    x = torch.randn(num_tokens, H, dtype=torch.bfloat16).xpu() * 0.5
    w1_q, w1_s, _ = _mxfp4_quant(torch.randn(E, 2 * intermediate, H) * 0.05)
    w2_q, w2_s, _ = _mxfp4_quant(torch.randn(E, H, intermediate) * 0.05)
    topk_w, topk_ids = torch.topk(torch.softmax(torch.randn(num_tokens, E), -1), topk)
    local_ids = torch.where(topk_ids < E // 2, topk_ids, -1).int()
    assert num_tokens * topk >= moe_mod._DEEPKLOX_TRIM_MIN_ROWS

    def run():
        return moe_mod.fused_experts(
            x,
            *_prepacked(w1_q, w2_q),
            topk_w.xpu(),
            local_ids.xpu(),
            use_mxfp4_w4a16=True,
            w1_scale=moe_mod.prepack_moe_weight_scales_xe3(w1_s.xpu()),
            w2_scale=moe_mod.prepack_moe_weight_scales_xe3(w2_s.xpu()),
        )

    trimmed = run()
    monkeypatch.setattr(moe_mod, "_DEEPKLOX_TRIM_MIN_ROWS", 1 << 62)
    full = run()
    assert torch.equal(trimmed, full)


@requires_deepklox
@pytest.mark.parametrize("swiglu_limit", [None, 7.0])
@pytest.mark.parametrize("ep", [False, True])
@pytest.mark.parametrize("act,gather", [(True, False), (False, True), (True, True)])
# 2048 tokens x topk 4 = 8192 routes >= _DEEPKLOX_TRIM_MIN_ROWS: under EP the
# gather runs on the routed rows only.
@pytest.mark.parametrize("num_tokens", [300, 2048])
def test_fused_experts_mxfp4_fused_quant(
    monkeypatch, swiglu_limit, ep, act, gather, num_tokens
):
    """SGL_KERNEL_DEEPKLOX_MOE_FUSED_GATHER_QUANT / _FUSED_ACT_QUANT: the first /
    second GEMM's A operands come from one gather (or SwiGLU) + MXFP4 +
    scale-surface launch. The gather is bit-exact; the SwiGLU differs from the
    unfused path only in the sigmoid, within the MXFP4 noise."""
    from sgl_kernel import deepklox_moe_act_quant

    monkeypatch.setattr(moe_mod, "use_deepklox_api", lambda: True)
    torch.manual_seed(0)
    topk, E, intermediate = 4, 8, 256
    x = torch.randn(num_tokens, H, dtype=torch.bfloat16).xpu() * 0.5
    w1_q, w1_s, _ = _mxfp4_quant(torch.randn(E, 2 * intermediate, H) * 0.05)
    w2_q, w2_s, _ = _mxfp4_quant(torch.randn(E, H, intermediate) * 0.05)
    topk_w, topk_ids = torch.topk(torch.softmax(torch.randn(num_tokens, E), -1), topk)
    if ep:  # other ranks' experts are -1
        topk_ids = torch.where(topk_ids < E // 2, topk_ids, -1)

    def run(fused):
        monkeypatch.setattr(deepklox_moe_act_quant, "_fused_act_quant", fused and act)
        monkeypatch.setattr(
            deepklox_moe_act_quant, "_fused_gather_quant", fused and gather
        )
        return moe_mod.fused_experts(
            x,
            *_prepacked(w1_q, w2_q),
            topk_w.xpu(),
            topk_ids.int().xpu(),
            use_mxfp4_w4a16=True,
            w1_scale=moe_mod.prepack_moe_weight_scales_xe3(w1_s.xpu()),
            w2_scale=moe_mod.prepack_moe_weight_scales_xe3(w2_s.xpu()),
            swiglu_limit=swiglu_limit,
        )

    unfused, fused = run(False), run(True)
    if not act:
        assert torch.equal(fused, unfused)
    assert _cosine(fused.cpu(), unfused.cpu().float()) > 0.999


@requires_deepklox
@pytest.mark.parametrize("ep", [False, True])
def test_fused_experts_mxfp4_triton_combine(monkeypatch, ep):
    """SGL_KERNEL_MOE_TRITON_COMBINE: the weighted combine after the second GEMM
    runs as one Triton launch; it matches apply_shuffle_mul_sum, EP drops included."""
    from sgl_kernel import moe_combine_triton

    monkeypatch.setattr(moe_mod, "use_deepklox_api", lambda: True)
    torch.manual_seed(0)
    num_tokens, topk, E, intermediate = 300, 4, 8, 256
    x = torch.randn(num_tokens, H, dtype=torch.bfloat16).xpu() * 0.5
    w1_q, w1_s, _ = _mxfp4_quant(torch.randn(E, 2 * intermediate, H) * 0.05)
    w2_q, w2_s, _ = _mxfp4_quant(torch.randn(E, H, intermediate) * 0.05)
    topk_w, topk_ids = torch.topk(torch.softmax(torch.randn(num_tokens, E), -1), topk)
    if ep:  # other ranks' experts are -1
        topk_ids = torch.where(topk_ids < E // 2, topk_ids, -1)

    def run(triton_combine):
        monkeypatch.setattr(moe_combine_triton, "_triton_combine", triton_combine)
        return moe_mod.fused_experts(
            x,
            *_prepacked(w1_q, w2_q),
            topk_w.xpu(),
            topk_ids.int().xpu(),
            use_mxfp4_w4a16=True,
            w1_scale=moe_mod.prepack_moe_weight_scales_xe3(w1_s.xpu()),
            w2_scale=moe_mod.prepack_moe_weight_scales_xe3(w2_s.xpu()),
            routed_scaling_factor=1.5,
        )

    sycl, triton_out = run(False), run(True)
    torch.testing.assert_close(triton_out.float(), sycl.float(), rtol=2**-7, atol=1e-6)


# ---------------------------------------------------------------------------
# The kinds this file's first end-to-end tests do not cover, the cutlass
# wrappers called directly, and the activations between the GEMMs on both of
# the wrappers' backends.
# ---------------------------------------------------------------------------


def _xe3p() -> bool:
    return torch.xpu.is_available() and moe_mod.is_xe3_arch()


requires_xe3 = pytest.mark.skipif(not _xe3p(), reason="needs an Xe3P XPU")

H, I = 512, 256


def _e8m0_value(exp: torch.Tensor) -> torch.Tensor:
    return torch.pow(2.0, exp.float())


def _mxfp8_quant(w: torch.Tensor):
    """[E, N, K] -> (fp8, E8M0 grid [E, N, K/32] bytes, dequantized)."""
    E, N, K = w.shape
    g = w.float().reshape(E, N, K // 32, 32)
    exp = torch.ceil(torch.log2(g.abs().amax(-1).clamp_min(1e-12) / 448.0))
    q = (g / _e8m0_value(exp)[..., None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    dq = (q.float() * _e8m0_value(exp)[..., None]).reshape(E, N, K)
    return q.reshape(E, N, K), (exp + 127).to(torch.uint8), dq


def _tensor_quant(w: torch.Tensor):
    """[E, N, K] -> (fp8, one E8M0 byte per expert, dequantized)."""
    exp = torch.ceil(torch.log2(w.float().abs().amax((1, 2)).clamp_min(1e-12) / 448.0))
    scale = _e8m0_value(exp)[:, None, None]
    q = (w.float() / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return q, (exp + 127).to(torch.uint8), q.float() * scale


def _mxfp4_quant(w: torch.Tensor):
    from mxfp4_utils import dequantize_mxfp4_2d, quantize_mxfp4_2d

    E, N, K = w.shape
    packed, scales = quantize_mxfp4_2d(w.reshape(E * N, K), 32)
    dq = dequantize_mxfp4_2d(packed, scales, dtype=torch.float32)
    return (
        packed.reshape(E, N, K // 2).view(torch.int8),
        scales.reshape(E, N, K // 32),
        dq.reshape(E, N, K),
    )


def _mxfp8_qdq(x: torch.Tensor) -> torch.Tensor:
    g = x.float().unflatten(-1, (-1, 32))
    exp = torch.ceil(
        torch.log2(g.abs().amax(-1, keepdim=True).clamp_min(1e-12) / 448.0)
    )
    q = (g / _e8m0_value(exp)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return (q.float() * _e8m0_value(exp)).flatten(-2)


def _tensor_qdq(x: torch.Tensor) -> torch.Tensor:
    exp = torch.ceil(
        torch.log2(x.float().abs().amax(-1, keepdim=True).clamp_min(1e-10) / 448.0)
    )
    q = (x.float() / _e8m0_value(exp)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return q.float() * _e8m0_value(exp)


# kind -> (weight quantizer, activation qdq, scale dtype as the entry points take it)
_KINDS = {
    "fp8_block": (lambda w: _fp8_block_quant(w), _fp8_group_qdq),
    "mxfp8": (_mxfp8_quant, _mxfp8_qdq),
    "fp8_tensor": (_tensor_quant, _tensor_qdq),
    "mxfp4": (_mxfp4_quant, _mxfp4_qdq),
    "bf16": (
        lambda w: (w.to(torch.bfloat16), None, w.to(torch.bfloat16).float()),
        lambda x: x.float(),
    ),
}

_ACTIVATIONS = {
    "silu": {},
    "gelu": dict(activation="gelu"),
    "relu2": dict(activation="relu2"),
    "gpt_oss_swiglu": dict(gemm1_alpha=1.702, gemm1_limit=7.0),
    "dsv4_swiglu": dict(swiglu_limit=10.0),
    # GEMM1 outputs here are ~0.5, so only a limit this low actually clamps.
    "dsv4_swiglu_clamped": dict(swiglu_limit=0.25),
}


def _reference_activation(
    h, activation="silu", gemm1_alpha=None, gemm1_limit=None, swiglu_limit=None
):
    if gemm1_alpha is not None:
        # Device-only op, applied to bf16 GEMM1 output like the paths under test.
        out = torch.ops.sgl_kernel.swiglu_gpt_oss_sigmoid_alpha(
            h.to(torch.bfloat16).xpu(), gemm1_alpha, gemm1_limit
        )
        return out.float().cpu()
    if activation == "relu2":
        return F.relu(h) ** 2
    gate, up = h.chunk(2, dim=-1)
    if activation == "gelu":
        return F.gelu(gate, approximate="tanh") * up
    if swiglu_limit is not None:
        gate = gate.clamp(max=swiglu_limit)
        up = up.clamp(-swiglu_limit, swiglu_limit)
    return F.silu(gate) * up


def _reference_moe_act(x, w1_dq, w2_dq, topk_ids, topk_w, act_qdq, rsf=None, **act):
    pairs = [
        (t, k, int(topk_ids[t, k]))
        for t in range(x.shape[0])
        for k in range(topk_ids.shape[1])
    ]
    x_q = act_qdq(x)
    h = torch.stack([x_q[t] @ w1_dq[e].T for t, _, e in pairs])
    h_q = act_qdq(_reference_activation(h, **act))
    out = torch.zeros(x.shape, dtype=torch.float32)
    for i, (t, k, e) in enumerate(pairs):
        out[t] += topk_w[t, k] * (h_q[i] @ w2_dq[e].T)
    return out * (1.0 if rsf is None else rsf)


def _inputs(kind, num_tokens, topk, E, gate=2, seed=0):
    torch.manual_seed(seed)
    quant, act_qdq = _KINDS[kind]
    x = torch.randn(num_tokens, H, dtype=torch.bfloat16) * 0.5
    w1 = quant(torch.randn(E, gate * I, H) * 0.05)
    w2 = quant(torch.randn(E, H, I) * 0.05)
    topk_w, topk_ids = torch.topk(torch.softmax(torch.randn(num_tokens, E), -1), topk)
    return x, w1, w2, topk_w, topk_ids.to(torch.int32), act_qdq


def _packed_inputs(w1, w2):
    """Weights and scales as SGLang passes them on deepklox: packed at load time."""
    (q1, s1, _), (q2, s2, _) = w1, w2
    pack_s = lambda s: (
        None if s is None else moe_mod.prepack_moe_weight_scales_xe3(s.xpu())
    )  # noqa: E731
    return (*_prepacked(q1, q2), pack_s(s1), pack_s(s2))


@requires_deepklox
@pytest.mark.parametrize("num_tokens,topk,E", [(1, 1, 4), (37, 2, 8)])
@pytest.mark.parametrize("kind", ["mxfp8", "fp8_tensor", "bf16"])
def test_fused_experts_more_kinds(monkeypatch, kind, num_tokens, topk, E):
    # mxfp8 is forwarded to cutlass_fused_experts_fp8; per-tensor FP8 and bf16
    # run on deepklox inside fused_experts.
    monkeypatch.setattr(moe_mod, "use_deepklox_api", lambda: True)
    x, w1, w2, topk_w, topk_ids, act_qdq = _inputs(kind, num_tokens, topk, E)
    q1, q2, s1, s2 = _packed_inputs(w1, w2)

    out = moe_mod.fused_experts(
        x.xpu(),
        q1,
        q2,
        topk_w.xpu(),
        topk_ids.xpu(),
        use_fp8_w8a8=kind != "bf16",
        w1_scale=s1,
        w2_scale=s2,
    )
    ref = _reference_moe_act(x, w1[2], w2[2], topk_ids, topk_w, act_qdq)
    assert _cosine(out.cpu(), ref) > 0.99


def _call_cutlass(kind, x, q1, q2, s1, s2, topk_w, topk_ids, **opts):
    if kind == "mxfp4":
        return moe_mod.cutlass_fused_experts_mxfp4(
            x, q1, q2, s1, s2, topk_w, topk_ids, **opts
        )
    E, dev = q1.shape[0], x.device
    unused = torch.empty((0,), dtype=torch.int64, device=dev)
    return moe_mod.cutlass_fused_experts_fp8(
        x,
        q1,
        q2,
        s1,
        s2,
        topk_w,
        topk_ids,
        *([unused] * 4),
        torch.zeros((64 * 1024 * 1024,), dtype=torch.uint8, device=dev),
        *([unused] * 5),
        torch.empty((E,), dtype=torch.int32, device=dev),
        torch.empty((E, 3), dtype=torch.int32, device=dev),
        torch.empty((E, 3), dtype=torch.int32, device=dev),
        use_mxfp8=kind == "mxfp8",
        **opts,
    )


@pytest.fixture(params=["native", "deepklox"])
def backend(request, monkeypatch):
    if not _xe3p():
        pytest.skip("needs an Xe3P XPU")
    if request.param == "deepklox" and not _xe3p_with_deepklox():
        pytest.skip("needs deepklox")
    on = request.param == "deepklox"
    monkeypatch.setattr(moe_mod, "use_deepklox_api", lambda: on)
    return request.param


@pytest.mark.parametrize("act", list(_ACTIVATIONS))
@pytest.mark.parametrize("kind", ["fp8_block", "mxfp8", "mxfp4"])
def test_cutlass_wrappers(backend, kind, act):
    # One reference for both backends of cutlass_fused_experts_*, every
    # activation between the GEMMs, and routed scaling in the combine.
    opts = dict(_ACTIVATIONS[act], routed_scaling_factor=2.5)
    gate = 1 if opts.get("activation") == "relu2" else 2
    x, w1, w2, topk_w, topk_ids, act_qdq = _inputs(kind, 37, 2, 8, gate=gate)
    if backend == "deepklox":
        q1, q2, s1, s2 = _packed_inputs(w1, w2)
    else:
        q1, q2 = w1[0].xpu(), w2[0].xpu()
        s1, s2 = w1[1].xpu(), w2[1].xpu()
        if kind == "mxfp4":
            q1, q2 = q1.view(torch.uint8), q2.view(torch.uint8)

    out = _call_cutlass(
        kind, x.xpu(), q1, q2, s1, s2, topk_w.xpu(), topk_ids.xpu(), **opts
    )
    rsf = opts.pop("routed_scaling_factor")
    ref = _reference_moe_act(
        x, w1[2], w2[2], topk_ids, topk_w, act_qdq, rsf=rsf, **opts
    )
    if act == "dsv4_swiglu_clamped":
        # Most of GEMM1's output must lie past the limit, or the clamp is untested.
        h = act_qdq(x) @ w1[2][0].T
        assert (h.abs() > opts["swiglu_limit"]).float().mean() > 0.3
    assert _cosine(out.cpu(), ref) > (0.98 if kind == "mxfp4" else 0.99)
    # Cosine is blind to a uniform scale, so check the factor was applied.
    unscaled = _call_cutlass(
        kind, x.xpu(), q1, q2, s1, s2, topk_w.xpu(), topk_ids.xpu(), **opts
    )
    torch.testing.assert_close(
        out.float(), unscaled.float() * rsf, rtol=2e-2, atol=1e-2
    )


def _as_bytes(t: torch.Tensor) -> torch.Tensor:
    return t.view(torch.uint8) if t.element_size() == 1 else t


@requires_xe3
@pytest.mark.parametrize(
    "counts",
    [
        [0] * 8,
        [1] * 8,
        [32] * 8,
        [64] + [1] * 7,
        [63, 64, 65, 0, 1, 0, 0, 0],
        [9, 11, 7, 9, 12, 10, 10, 6],
        [40, 0, 3, 0, 70, 0, 0, 0],
        [16] * 64,
        [0] * 120 + [100] * 8,
    ],
)
@pytest.mark.parametrize("kind", ["fp8_block", "mxfp8", "mxfp4", "fp8_tensor"])
def test_pack_kernel_matches_reference(kind, counts):
    # The XPU packer kernel against the CPU packer, which the tests above pin
    # to deepklox's own; torch-op packing gave wrong surfaces this large on CRI.
    torch.manual_seed(0)
    rows = sum(counts)
    m_counts = torch.tensor(counts, dtype=torch.int32)
    if kind == "fp8_block":
        a_scale = torch.rand(rows, 16) + 0.5
    else:
        shape = (rows,) if kind == "fp8_tensor" else (rows, 64)
        a_scale = torch.randint(1, 255, shape, dtype=torch.uint8).view(
            torch.float8_e8m0fnu
        )
    ref = moe_mod._deepklox_pack_a_scales(a_scale, m_counts)
    got = moe_mod._deepklox_pack_a_scales(a_scale.xpu(), m_counts.xpu()).cpu()
    assert got.shape == ref.shape and got.dtype == ref.dtype
    assert torch.equal(_as_bytes(got), _as_bytes(ref))


@requires_xe3
@pytest.mark.parametrize("rows,k", [(1, 768), (74, 2048), (256, 7168)])
def test_quant_fp8_per_token_kernel(rows, k):
    torch.manual_seed(0)
    x = torch.randn(rows, k) * 3.0
    x[0] = 0.0
    x = x.to(torch.bfloat16)
    ref_q, ref_s = moe_mod._per_token_quant_fp8_e8m0(x)
    q, s = moe_mod._per_token_quant_fp8_e8m0(x.xpu())
    assert torch.equal(q.cpu().view(torch.uint8), ref_q.view(torch.uint8))
    assert torch.equal(s.cpu().view(torch.uint8), ref_s.view(torch.uint8))


# ---------------------------------------------------------------------------
# GLM-like MoE shape at scale: 288 experts, top-8. Opt-in (SGL_MOE_LARGE_TESTS=1):
# the weights alone are ~7 GB. Weights are generated already quantized and the
# reference dequantizes one expert at a time, all on the device, with plain
# arithmetic only: x[idx] with a large idx loses the device on CRI.
# ---------------------------------------------------------------------------

_GLM_EXPERTS, _GLM_TOPK = 288, 8
_GLM_HIDDEN = int(os.environ.get("SGL_MOE_GLM_HIDDEN", "4096"))

requires_large = pytest.mark.skipif(
    os.environ.get("SGL_MOE_LARGE_TESTS") != "1",
    reason="large MoE shape; set SGL_MOE_LARGE_TESTS=1",
)


def _e8m0_bytes(shape, lo, hi, dev):
    return torch.randint(lo, hi, shape, dtype=torch.uint8, device=dev)


def _fp4_values(packed: torch.Tensor) -> torch.Tensor:
    """[..., K/2] uint8 e2m1 pairs -> [..., K] fp32, low nibble first."""
    nib = torch.stack([packed & 0xF, packed >> 4], dim=-1).flatten(-2).to(torch.int32)
    sign = 1.0 - 2.0 * (nib >> 3).float()
    exp, man = ((nib >> 1) & 3).float(), (nib & 1).float()
    mag = torch.where(exp == 0, man * 0.5, torch.exp2(exp - 1) * (1.0 + man * 0.5))
    return sign * mag


def _glm_weights(kind, E, N, K, dev):
    """Quantized [E, N, K] weights, their scale grid, and a per-expert dequantizer."""
    if kind == "bf16":
        w = (torch.randn(E, N, K, device=dev) * 0.02).to(torch.bfloat16)
        return w, None, lambda e: w[e].float()
    if kind == "mxfp4":
        w = torch.randint(0, 256, (E, N, K // 2), dtype=torch.uint8, device=dev)
        s = _e8m0_bytes((E, N, K // 32), 120, 124, dev)
        deq = lambda e: _fp4_values(w[e]) * torch.exp2(  # noqa: E731
            s[e].float() - 127
        ).repeat_interleave(32, dim=-1)
        return w, s, deq
    w = (torch.randn(E, N, K, device=dev) * 2.0).to(torch.float8_e4m3fn)
    if kind == "mxfp8":
        s = _e8m0_bytes((E, N, K // 32), 118, 122, dev)
        deq = lambda e: w[e].float() * torch.exp2(  # noqa: E731
            s[e].float() - 127
        ).repeat_interleave(32, dim=-1)
        return w, s, deq
    s = torch.rand(E, N // 128, K // 128, device=dev) * 0.01 + 0.005
    deq = lambda e: w[e].float() * s[e].repeat_interleave(
        128, 0
    ).repeat_interleave(  # noqa: E731
        128, 1
    )
    return w, s, deq


_GLM_LIMIT = 10.0  # GLM-5.3-Flash swiglu_limit


def _swiglu_clamped(h: torch.Tensor, limit) -> torch.Tensor:
    """GLM-5.3-Flash's activation on the bf16 GEMM1 output (sglang
    swiglu_clamped): gate upper-clamped, up clamped to [-limit, limit], both in
    bf16 as silu_and_mul_clamp does, then silu(gate) * up in fp32."""
    gate, up = h.to(torch.bfloat16).chunk(2, dim=-1)
    if limit is not None:
        lim = torch.tensor(limit, dtype=torch.bfloat16).item()
        gate, up = gate.clamp(max=lim), up.clamp(min=-lim, max=lim)
    return F.silu(gate.float()) * up.float()


# --- GLM-5.3-Flash per-rank shapes -------------------------------------------
_GLM_RSF = 2.5  # routed_scaling_factor
_GLM_TP_WIDTH = {"tp4": 512, "tp2": 1024, "tp1": 2048}  # I / TP


# --- PyTorch references with the kernels' rounding ---------------------------
def _ref_quant_8bit(x: torch.Tensor, group: int, ue8m0: bool):
    """sgl_per_token_group_quant_8bit: absmax over each group (at least 1e-10),
    y_s = absmax / 448, with UE8M0 y_s = 2^ceil(log2 y_s); q = clamp(x / y_s)
    computed as x * (1 / y_s), as the kernel does. Returns (q fp8, scales)."""
    g = x.float().unflatten(-1, (-1, group))
    y_s = g.abs().amax(-1).clamp_min(1e-10) / 448.0
    if ue8m0:
        exp = torch.ceil(torch.log2(y_s.clamp_min(1e-10)))
        y_s = torch.exp2(exp)
        scale = (exp + 127).to(torch.uint8)
    else:
        scale = y_s
    q = (g * (1.0 / y_s).unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return q.flatten(-2), scale


def _ref_quant_mxfp4(x: torch.Tensor):
    """sgl_per_token_group_quant_fp4: exp = floor(log2 absmax) - 2 (OCP MX),
    clamped to [-127, 127]; E2M1 round-ties-to-even, saturating at 6.
    Returns (decoded fp32 values, E8M0 bytes) so it compares by value."""
    g = x.float().unflatten(-1, (-1, 32))
    absmax = g.abs().amax(-1).clamp_min(1e-10)
    _, e = torch.frexp(absmax)
    exp = (e - 1 - 2).clamp(-127, 127)
    v = (g * torch.exp2(-exp.float()).unsqueeze(-1)).abs()
    edges = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], device=x.device)
    strict = torch.tensor([1, 0, 1, 0, 1, 0, 1], dtype=torch.bool, device=x.device)
    idx = torch.where(strict, v.unsqueeze(-1) > edges, v.unsqueeze(-1) >= edges).sum(-1)
    mag = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device=x.device)[idx]
    vals = torch.where(g < 0, -mag, mag) * torch.exp2(exp.float()).unsqueeze(-1)
    return vals.flatten(-2), (exp + 127).to(torch.uint8)


def _check_quant(kind, x, q, s):
    """q, s from the kernel against the reference for kind, at the same rounding.
    Scales must match exactly; values must match wherever the scale does (fp32
    log2 at a power-of-two boundary is the only allowed difference, <= 0.1 %)."""
    if kind == "mxfp4":
        ref_v, ref_s = _ref_quant_mxfp4(x)
        got_v = _fp4_values(q.view(torch.uint8)) * torch.exp2(
            s.view(torch.uint8).float() - 127
        ).repeat_interleave(32, -1)
        got_s, groups = s.view(torch.uint8), 32
    else:
        group, ue8m0 = (32, True) if kind == "mxfp8" else (128, False)
        ref_q, ref_s = _ref_quant_8bit(x, group, ue8m0)
        got_s = s.view(torch.uint8) if ue8m0 else s
        deq = lambda qq, ss: qq.float() * (  # noqa: E731
            torch.exp2(ss.float() - 127) if ue8m0 else ss
        ).repeat_interleave(group, -1)
        ref_v, got_v, groups = deq(ref_q, ref_s), deq(q, got_s), group
    same_scale = got_s == ref_s
    assert (
        same_scale.float().mean() >= 0.999
    ), f"{kind}: scales differ in {(~same_scale).sum()} groups"
    row_ok = same_scale.repeat_interleave(groups, -1)
    assert torch.equal(
        got_v[row_ok], ref_v[row_ok]
    ), f"{kind}: values differ at matching scales"
    assert torch.isfinite(got_v).all()


# --- A: activation kernels (clamped SwiGLU, then GEMM2's input quant) --------
def _gemm1_output(rows, width, case, dev):
    """[rows, 2 * width] bf16 GEMM1 output ([gate | up]) for a value case."""
    torch.manual_seed(0)
    h = torch.randn(rows, 2 * width, device=dev)
    if case == "inside":
        h = h * 3.0  # |h| < 10 except a ~0.1 % tail, clamped to 9.9 below
        h = h.clamp(-9.9, 9.9)
    elif case in ("gate_over", "up_over"):
        h = h * 9.0  # 10-30 % of |h| past 10 (P(|z| > 1.11) ~ 27 %)
    elif case == "at_limit":
        h = torch.where(torch.rand_like(h) < 0.5, 10.0, -10.0) * torch.ones_like(h)
    elif case == "zero_rows":
        h = h * 9.0
        h[::2] = 0.0
    if case == "gate_over":
        h[:, width:] = h[:, width:].clamp(-9.9, 9.9)  # only gate exceeds
    if case == "up_over":
        h[:, :width] = h[:, :width].clamp(max=9.9)  # only up exceeds, both signs
    return h.to(torch.bfloat16)


_ACT_CASES = ["inside", "gate_over", "up_over", "at_limit", "zero_rows"]


@requires_xe3
@requires_large
@pytest.mark.parametrize("out", ["bf16", "mxfp8", "mxfp4", "fp8_block"])
@pytest.mark.parametrize("case", _ACT_CASES)
@pytest.mark.parametrize("rows", [1, 8, 31, 2048, 65536])
@pytest.mark.parametrize("tp", ["tp4", "tp2", "tp1"])
def test_glm_activation(tp, rows, case, out):
    # Spec A: GEMM1-output-shaped input through the clamped SwiGLU and GEMM2's
    # input quantization, against swiglu_clamped + the same quantization.
    width = _GLM_TP_WIDTH[tp]
    h = _gemm1_output(rows, width, case, "xpu")
    act = moe_mod._moe_unfused_activation(h, "silu", None, None, _GLM_LIMIT)
    ref = _swiglu_clamped(h, _GLM_LIMIT).to(torch.bfloat16)
    if case != "inside":
        gate, up = h.float().chunk(2, -1)
        frac = ((gate > _GLM_LIMIT) | (up.abs() > _GLM_LIMIT)).float().mean().item()
        assert case in ("zero_rows", "at_limit") or 0.05 < frac < 0.4, frac
    # silu(gate) * up in fp32, one rounding to bf16 on each side.
    assert torch.allclose(act.float(), ref.float(), rtol=2**-7, atol=1e-6)
    if case == "zero_rows":
        assert not act[::2].any()
    if out != "bf16":
        q, s = moe_mod._deepklox_quantize_a(act, out)
        _check_quant(out, act, q, s)
        if case == "zero_rows":  # finite scales (checked above), all-zero values
            assert not q.view(torch.uint8)[::2].any()
    # swiglu_limit=None is today's plain SiLU, bit for bit.
    plain = moe_mod._moe_unfused_activation(h, "silu", None, None, None)
    ref_plain = torch.empty_like(plain)
    torch.ops.sgl_kernel.silu_and_mul(ref_plain, h)
    assert torch.equal(plain, ref_plain)


# --- B: GEMM1 input quantization, grouped by expert --------------------------
def _glm_counts(routing, tokens):
    """Per-expert row counts for tokens x top-8 routed rows over 288 experts."""
    E, topk, rows = _GLM_EXPERTS, _GLM_TOPK, tokens * _GLM_TOPK
    g = torch.Generator().manual_seed(1)
    if routing == "uniform":
        ids = torch.rand(tokens, E, generator=g).topk(topk, -1).indices
        return torch.bincount(ids.flatten(), minlength=E).to(torch.int32)
    counts = torch.zeros(E, dtype=torch.int64)
    if routing == "skewed":  # half the rows to 8 experts, the rest uniform
        hot = rows // 2
        counts[:8] += hot // 8
        counts[:8][: hot % 8] += 1
        rest = torch.randint(0, E, (rows - hot,), generator=g)
        counts += torch.bincount(rest, minlength=E)
    elif routing == "one_expert":
        counts[7] = rows
    else:  # "sparse": 16 experts get every row, 272 get none
        sel = torch.randperm(E, generator=g)[:16]
        counts[sel] = torch.bincount(
            torch.randint(0, 16, (rows,), generator=g), minlength=16
        )
    return counts.to(torch.int32)


@requires_deepklox
@requires_large
@pytest.mark.parametrize("kind", ["mxfp8", "mxfp4", "fp8_block"])
@pytest.mark.parametrize("routing", ["uniform", "skewed", "one_expert", "sparse"])
@pytest.mark.parametrize("tokens", [1, 64, 256, 8192])
def test_glm_gemm1_input_quant(monkeypatch, tokens, routing, kind):
    # Spec B: [8 M, 4096] bf16 rows grouped by expert, quantized and packed as
    # GEMM1's A operand: values and scales against the reference, the surface
    # byte for byte against deepklox's packer, and moe_gemm reading it.
    import deepklox
    from deepklox.moe_scales import pack_moe_scales_xe3

    monkeypatch.setattr(moe_mod, "use_deepklox_api", lambda: True)
    dev, H, E, N = "xpu", _GLM_HIDDEN, _GLM_EXPERTS, 256
    counts = _glm_counts(routing, tokens)
    rows = int(counts.sum())
    torch.manual_seed(2)
    a = (torch.randn(rows, H, device=dev) * 2.0).to(torch.bfloat16)
    a_q, a_s = moe_mod._deepklox_quantize_a(a, kind)
    _check_quant(kind, a, a_q, a_s)

    surface = moe_mod._deepklox_pack_a_scales(a_s, counts.to(dev))
    group = 128 if kind == "fp8_block" else 32
    w, w_s, deq_w = _glm_weights(kind, E, N, H, dev)
    w_s_host = (
        w_s.cpu() if kind == "fp8_block" else w_s.cpu().view(torch.float8_e8m0fnu)
    )
    host, _ = pack_moe_scales_xe3(
        a_s.cpu(),
        w_s_host,
        counts,
        N,
        H,
        E,
        False,
        group_k=group,
        group_n=128 if kind == "fp8_block" else 1,
    )
    as_bytes = lambda t: (
        t.reshape(-1).view(torch.uint8) if t.element_size() == 1 else t.reshape(-1)
    )  # noqa: E731
    got = as_bytes(surface).cpu()
    assert torch.equal(got[: host.numel()], as_bytes(host))
    assert not got[host.numel() :].any()

    # moe_gemm reads the surface: its output against the dequantized operands.
    b = moe_mod.prepack_moe_weights_xe3(w)
    b_s = moe_mod.prepack_moe_weight_scales_xe3(w_s)
    out = torch.empty(rows, N, dtype=torch.bfloat16, device=dev)
    deepklox.moe_gemm(
        a_q,
        b.view(torch.uint8) if kind == "mxfp4" else b,
        a_scale=surface,
        b_scale=b_s if kind == "fp8_block" else b_s.view(torch.float8_e8m0fnu),
        m_counts=counts.to(dev),
        out=out,
    )
    if kind == "mxfp4":
        a_deq = _fp4_values(a_q.view(torch.uint8)) * torch.exp2(
            a_s.view(torch.uint8).float() - 127
        ).repeat_interleave(32, -1)
    elif kind == "mxfp8":
        a_deq = a_q.float() * torch.exp2(
            a_s.view(torch.uint8).float() - 127
        ).repeat_interleave(32, -1)
    else:
        a_deq = a_q.float() * a_s.repeat_interleave(128, -1)
    start = 0
    for e, c in enumerate(counts.tolist()):
        if c:
            ref = a_deq[start : start + c] @ deq_w(e).T
            assert _cosine(out[start : start + c].float(), ref) > 0.999, f"expert {e}"
        start += c


# --- C: one routed-expert MoE layer end to end -------------------------------
_glm_weight_cache = {}


def _glm_layer_weights(kind, n, H, dev):
    """GLM-sized weights for (kind, n), one set cached at a time (several GB)."""
    key = (kind, n, H)
    if key not in _glm_weight_cache:
        _glm_weight_cache.clear()
        torch.xpu.empty_cache()
        torch.manual_seed(0)
        w1, s1, deq1 = _glm_weights(kind, _GLM_EXPERTS, 2 * n, H, dev)
        w2, s2, deq2 = _glm_weights(kind, _GLM_EXPERTS, H, n, dev)
        q1, q2 = moe_mod.prepack_moe_weights_xe3(w1), moe_mod.prepack_moe_weights_xe3(
            w2
        )
        p1, p2 = (
            None if sc is None else moe_mod.prepack_moe_weight_scales_xe3(sc)
            for sc in (s1, s2)
        )
        _glm_weight_cache[key] = (q1, q2, p1, p2, deq1, deq2)
    return _glm_weight_cache[key]


def _run_glm_layer(
    kind,
    tokens,
    n,
    hidden,
    swiglu_limit,
    target_std=None,
    routing="uniform",
    routed_scaling_factor=None,
):
    """One routed-expert MoE layer (288 experts, top-8) through fused_experts on
    deepklox, against a reference with unquantized activations, the clamp on
    the bf16 GEMM1 output, and the routed scaling. With target_std the input
    is scaled so GEMM1's outputs have about that std. Returns the share of
    gate > limit, up > limit and up < -limit."""
    dev, E, topk, H = "xpu", _GLM_EXPERTS, _GLM_TOPK, hidden
    q1, q2, p1, p2, deq1, deq2 = _glm_layer_weights(kind, n, H, dev)
    g = torch.Generator().manual_seed(3)
    x = torch.randn(tokens, H, generator=g)
    if target_std is not None:
        probe = x[:64].to(dev) @ deq1(0).T
        x = x * (target_std / probe.std().item())
    x = x.to(torch.bfloat16)
    logits = torch.randn(tokens, E, generator=g)
    if routing == "skewed":  # half the tokens prefer 8 experts
        logits[: tokens // 2 + tokens % 2, :8] += 8.0
    scores = torch.sigmoid(logits)
    topk_w, topk_ids = torch.topk(scores, topk)
    topk_w = topk_w / topk_w.sum(-1, keepdim=True)  # norm_topk_prob
    topk_ids = topk_ids.to(torch.int32)
    flags = {"mxfp4": dict(use_mxfp4_w4a16=True), "bf16": {}}.get(
        kind, dict(use_fp8_w8a8=True)
    )
    out = (
        moe_mod.fused_experts(
            x.to(dev),
            q1,
            q2,
            topk_w.to(dev),
            topk_ids.to(dev),
            w1_scale=p1,
            w2_scale=p2,
            swiglu_limit=swiglu_limit,
            routed_scaling_factor=routed_scaling_factor,
            **flags,
        )
        .float()
        .cpu()
    )

    pairs = topk_ids.flatten().to(torch.int64)
    order = torch.argsort(pairs, stable=True)
    counts = torch.bincount(pairs, minlength=E).tolist()
    token_of = order // topk
    x_rows = x.to(dev).float().index_select(0, token_of.to(dev))
    contrib = torch.empty(x_rows.shape[0], H, dtype=torch.float32, device=dev)
    beyond = torch.zeros(3)
    start = 0
    for e, c in enumerate(counts):
        if c:
            h = x_rows[start : start + c] @ deq1(e).T
            if swiglu_limit is not None:
                gate, up = h.chunk(2, dim=-1)
                beyond += (
                    torch.stack(
                        [
                            (gate > swiglu_limit).sum(),
                            (up > swiglu_limit).sum(),
                            (up < -swiglu_limit).sum(),
                        ]
                    )
                    .float()
                    .cpu()
                )
            contrib[start : start + c] = _swiglu_clamped(h, swiglu_limit) @ deq2(e).T
        start += c
    weights = topk_w.flatten()[order].unsqueeze(1)
    ref = torch.zeros(tokens, H).index_add_(0, token_of, contrib.cpu() * weights)
    if routed_scaling_factor is not None:
        ref = ref * routed_scaling_factor
    assert torch.isfinite(out).all()
    assert _cosine(out, ref) > (0.95 if kind == "mxfp4" else 0.99)
    return beyond / (x_rows.shape[0] * n)


def _glm_layer_cases():
    # (kind, tp, tokens, routing), weight sets outermost so each is built once.
    cases = []
    for kind in ("mxfp8", "mxfp4", "fp8_block"):
        for tp in ("tp4", "tp2"):
            for tokens in (1, 64, 256, 8192):
                for routing in ("uniform", "skewed"):
                    cases.append((kind, tp, tokens, routing))
    cases += [("mxfp8", "tp1", t, "uniform") for t in (64, 8192)]
    cases += [
        ("bf16", "tp4", t, "uniform") for t in (64, 8192)
    ]  # MXFP4 recipe's MTP layer
    return cases


@requires_deepklox
@requires_large
@pytest.mark.parametrize("kind,tp,tokens,routing", _glm_layer_cases())
def test_glm_moe_layer(monkeypatch, kind, tp, tokens, routing):
    # Spec C: one GLM-5.3-Flash routed-expert layer per rank, clamp firing,
    # top-8 weights normalized and scaled by 2.5.
    monkeypatch.setattr(moe_mod, "use_deepklox_api", lambda: True)
    beyond = _run_glm_layer(
        kind,
        tokens,
        _GLM_TP_WIDTH[tp],
        _GLM_HIDDEN,
        _GLM_LIMIT,
        1.5 * _GLM_LIMIT,
        routing,
        _GLM_RSF,
    )
    assert (beyond > 0.05).all(), f"clamp barely fires: {beyond.tolist()}"


@requires_deepklox
@requires_large
def test_glm_moe_layer_no_clamp(monkeypatch):
    # swiglu_limit=None through the same layer: plain SiLU, unclamped reference.
    monkeypatch.setattr(moe_mod, "use_deepklox_api", lambda: True)
    _run_glm_layer(
        "mxfp8",
        64,
        _GLM_TP_WIDTH["tp4"],
        _GLM_HIDDEN,
        None,
        routed_scaling_factor=_GLM_RSF,
    )


@requires_deepklox
@pytest.mark.parametrize("tokens", [1, 37, 512])
def test_fused_experts_288_experts_fp8_block_clamped(monkeypatch, tokens):
    # The official GLM-5.3-Flash checkpoint's format (128x128-block FP8) at its
    # expert count, top-k and clamp; small enough for the default device run.
    monkeypatch.setattr(moe_mod, "use_deepklox_api", lambda: True)
    beyond = _run_glm_layer("fp8_block", tokens, 256, 512, _GLM_LIMIT, 1.5 * _GLM_LIMIT)
    assert (beyond > 0.05).all(), f"clamp barely fires: {beyond.tolist()}"


@pytest.mark.parametrize("kind", ["fp8_block", "mxfp8", "mxfp4"])
def test_cutlass_wrappers_default_is_plain_silu(backend, kind):
    # Callers that pass no activation keep today's numerics: bit-identical to
    # an explicit plain SiLU without a clamp, on both backends.
    x, w1, w2, topk_w, topk_ids, _ = _inputs(kind, 37, 2, 8)
    if backend == "deepklox":
        q1, q2, s1, s2 = _packed_inputs(w1, w2)
    else:
        q1, q2, s1, s2 = w1[0].xpu(), w2[0].xpu(), w1[1].xpu(), w2[1].xpu()
        if kind == "mxfp4":
            q1, q2 = q1.view(torch.uint8), q2.view(torch.uint8)
    args = (kind, x.xpu(), q1, q2, s1, s2, topk_w.xpu(), topk_ids.xpu())
    default = _call_cutlass(*args)
    explicit = _call_cutlass(
        *args, activation="silu", swiglu_limit=None, routed_scaling_factor=None
    )
    assert torch.equal(default, explicit)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
