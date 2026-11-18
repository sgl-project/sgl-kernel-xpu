from types import SimpleNamespace

import pytest
import sgl_kernel.moe as moe_mod
import torch


def _weights_and_scales(quantization, k=512):
    experts, n = 2, 64
    if quantization == "fp8_block":
        weights = tuple(
            torch.zeros(experts, n, k, dtype=torch.float8_e4m3fn) for _ in range(2)
        )
        scales = tuple(torch.ones(experts, 1, k // 128) for _ in range(2))
    elif quantization == "mxfp8":
        weights = tuple(
            torch.zeros(experts, n, k, dtype=torch.float8_e4m3fn) for _ in range(2)
        )
        scales = tuple(
            torch.full((experts, n, k // 32), 127, dtype=torch.uint8) for _ in range(2)
        )
    else:
        weights = tuple(
            torch.zeros(experts, n, k // 2, dtype=torch.int8) for _ in range(2)
        )
        scales = tuple(
            torch.full((experts, n, k // 32), 127, dtype=torch.uint8) for _ in range(2)
        )
    return weights, scales


@pytest.fixture
def optimized_plan(monkeypatch):
    monkeypatch.setattr(moe_mod, "use_deepklox_api", lambda: True)
    monkeypatch.setattr(moe_mod, "is_xe3_arch", lambda: True)
    fake = SimpleNamespace(prepack_moe_weights_xe3=lambda weight: weight.clone())
    monkeypatch.setattr(moe_mod, "import_deepklox", lambda: fake)


@pytest.mark.parametrize(
    "quantization,k",
    [("fp8_block", 512), ("mxfp8", 512), ("mxfp4", 512), ("mxfp4", 320)],
)
def test_plan_prepares_supported_formats(optimized_plan, quantization, k):
    weights, scales = _weights_and_scales(quantization, k)
    plan = moe_mod.get_moe_weight_plan(quantization, weights, scales)

    assert plan.weight_layout is moe_mod.MoeWeightLayout.PREPACKED
    assert plan.scale_layout is moe_mod.MoeWeightLayout.PREPACKED
    prepared_weights, prepared_scales = moe_mod.prepare_moe_weights(
        plan, weights, scales
    )
    assert all(
        prepared.dtype == original.dtype and prepared.shape == original.shape
        for prepared, original in zip(prepared_weights, weights)
    )
    assert all(scale.ndim == 1 for scale in prepared_scales)
    runtime_quantization = moe_mod._deepklox_packed_kind(
        *prepared_weights,
        *prepared_scales,
        (quantization,),
        "fused_experts",
    )
    assert runtime_quantization == quantization


@pytest.mark.parametrize(
    "enabled,xe3,has_bias,quantization,k,expected_layout",
    [
        (False, True, False, "mxfp4", 512, moe_mod.MoeWeightLayout.STANDARD),
        (True, False, False, "mxfp8", 512, moe_mod.MoeWeightLayout.STANDARD),
        (True, True, True, "fp8_block", 512, moe_mod.MoeWeightLayout.STANDARD),
        (True, True, False, "mxfp4", 288, moe_mod.MoeWeightLayout.STANDARD),
    ],
)
def test_plan_keeps_standard_layout_when_prepacking_is_unavailable(
    monkeypatch, enabled, xe3, has_bias, quantization, k, expected_layout
):
    monkeypatch.setattr(moe_mod, "use_deepklox_api", lambda: enabled)
    monkeypatch.setattr(moe_mod, "is_xe3_arch", lambda: xe3)
    weights, scales = _weights_and_scales(quantization, k)
    plan = moe_mod.get_moe_weight_plan(quantization, weights, scales, has_bias=has_bias)

    assert plan.weight_layout is expected_layout
    prepared_weights, prepared_scales = moe_mod.prepare_moe_weights(
        plan, weights, scales
    )
    assert all(
        prepared is original for prepared, original in zip(prepared_weights, weights)
    )
    assert all(
        prepared is original for prepared, original in zip(prepared_scales, scales)
    )
    if not has_bias:
        assert (
            moe_mod._deepklox_packed_kind(
                *weights, *scales, (quantization,), "fused_experts"
            )
            is None
        )


@pytest.mark.parametrize("reverse", [False, True])
def test_mixed_mxfp4_alignment_falls_back(optimized_plan, reverse):
    weights = (
        torch.zeros(2, 64, 128, dtype=torch.int8),
        torch.zeros(2, 64, 144, dtype=torch.int8),
    )
    scales = (
        torch.full((2, 64, 8), 127, dtype=torch.uint8),
        torch.full((2, 64, 9), 127, dtype=torch.uint8),
    )
    if reverse:
        weights, scales = weights[::-1], scales[::-1]

    plan = moe_mod.get_moe_weight_plan("mxfp4", weights, scales)

    assert plan.weight_layout is moe_mod.MoeWeightLayout.STANDARD
    prepared_weights, prepared_scales = moe_mod.prepare_moe_weights(
        plan, weights, scales
    )
    assert all(
        prepared is original for prepared, original in zip(prepared_weights, weights)
    )
    assert all(
        prepared is original for prepared, original in zip(prepared_scales, scales)
    )
    assert (
        moe_mod._deepklox_packed_kind(*weights, *scales, ("mxfp4",), "fused_experts")
        is None
    )


def test_uint8_mxfp4_weights_keep_bits_when_viewed_as_int8():
    unsigned = torch.tensor([0, 127, 128, 255], dtype=torch.uint8)
    signed = moe_mod._as_int8_mxfp4_weight(unsigned)

    assert signed.dtype is torch.int8
    assert signed.data_ptr() == unsigned.data_ptr()
    assert torch.equal(signed.view(torch.uint8), unsigned)
    already_signed = torch.tensor([-128, -1, 0, 127], dtype=torch.int8)
    assert moe_mod._as_int8_mxfp4_weight(already_signed) is already_signed


@pytest.mark.parametrize("quantization", ["mxfp8", "mxfp4"])
def test_plan_accepts_float8_e8m0_scales(optimized_plan, quantization):
    weights, scales = _weights_and_scales(quantization)
    scales = tuple(scale.view(torch.float8_e8m0fnu) for scale in scales)

    plan = moe_mod.get_moe_weight_plan(quantization, weights, scales)

    assert plan.weight_layout is moe_mod.MoeWeightLayout.PREPACKED


def test_plan_rejects_mismatched_scale_metadata():
    weights, scales = _weights_and_scales("mxfp8")
    bad_scales = (scales[0], torch.ones(2, 64, 15, dtype=torch.uint8))
    with pytest.raises(ValueError, match="must have shape"):
        moe_mod.get_moe_weight_plan("mxfp8", weights, bad_scales)


@pytest.mark.parametrize("quantization", ["fp8_block", "mxfp8", "mxfp4"])
@pytest.mark.parametrize("layout", list(moe_mod.MoeWeightLayout))
def test_plan_and_preparation_reject_mismatched_expert_counts(
    monkeypatch, quantization, layout
):
    weights, scales = _weights_and_scales(quantization)
    weights = (weights[0], weights[1][:1])
    scales = (scales[0], scales[1][:1])

    def unexpected_pack(_):
        pytest.fail("Mismatched expert counts must be rejected before packing")

    monkeypatch.setattr(moe_mod, "prepack_moe_weights_xe3", unexpected_pack)
    monkeypatch.setattr(moe_mod, "prepack_moe_weight_scales_xe3", unexpected_pack)
    with pytest.raises(ValueError, match="same number of experts"):
        moe_mod.get_moe_weight_plan(quantization, weights, scales)

    plan = moe_mod.MoeWeightPlan(
        moe_mod.MoeWeightQuantization(quantization), layout, layout
    )
    with pytest.raises(ValueError, match="same number of experts"):
        moe_mod.prepare_moe_weights(plan, weights, scales)


def test_plan_rejects_unknown_quantization():
    weights, scales = _weights_and_scales("mxfp8")
    with pytest.raises(ValueError, match="Unsupported MoE quantization"):
        moe_mod.get_moe_weight_plan("int8", weights, scales)


def test_preparation_rejects_unknown_quantization():
    weights, scales = _weights_and_scales("mxfp4")
    plan = moe_mod.MoeWeightPlan(
        "int8", moe_mod.MoeWeightLayout.STANDARD, moe_mod.MoeWeightLayout.STANDARD
    )
    with pytest.raises(NotImplementedError, match="Unsupported MOE quantization"):
        moe_mod.prepare_moe_weights(plan, weights, scales)
