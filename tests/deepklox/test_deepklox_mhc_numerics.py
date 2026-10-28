"""Numerics of the deepklox mHC ops beyond mhc_pre / mhc_post, called
through sgl_kernel.

mhc_pre_delayed and mhc_fused_post_pre_delayed are deepklox-only (their API
contract is in test_deepklox_hc_ops.py); fused_hc_head and mhc_fused_post_pre
are native ops whose deepklox backend is checked here with USE_DEEPKLOX on.
Results are compared with torch references on an Xe3P device; references and
tolerances follow deepklox's tests/test_mhc.py.
"""

import contextlib
import sys
from typing import Optional

import pytest
import torch
import utils
from sgl_kernel import (
    fused_hc_head,
    is_xe3_arch,
    mhc_fused_post_pre,
    mhc_fused_post_pre_delayed,
    mhc_pre_delayed,
)
from sgl_kernel.deepklox_flag import set_deepklox_api, use_deepklox_api

device = utils.get_device()

HC = 4
HC3 = HC * 2 + HC * HC
RMS_EPS = 1e-6
HC_PRE_EPS = 1e-3
HC_SINKHORN_EPS = 1e-3
HC_POST_MULT_VALUE = 1.0
SINKHORN_REPEAT = 20
NORM_EPS = 1e-6
# Below this many tokens the fused post-pre kernel feeds Stage 1 with the fp32
# post residual instead of its bf16 rounding.
FUSED_POST_PRE_FP32_THRESHOLD = 24
# deepklox's tests switch to looser tolerances from this many tokens on.
LARGE_NUM_TOKENS = 128

NUM_TOKENS = [1, 33, 256]
HIDDEN_SIZES = [4096, 7168]


def _deepklox_installed() -> bool:
    try:
        import deepklox  # noqa: F401
    except ImportError:
        return False
    return True


pytestmark = pytest.mark.skipif(
    not (torch.xpu.is_available() and is_xe3_arch() and _deepklox_installed()),
    reason="needs an Xe3P device and the deepklox package",
)


@contextlib.contextmanager
def _deepklox_api_on():
    orig = use_deepklox_api()
    set_deepklox_api(True)
    try:
        yield
    finally:
        set_deepklox_api(orig)


def _rmsnorm_bf16(x, weight, eps):
    xf = x.float()
    inv_rms = torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)
    return (xf * inv_rms * weight.float()).to(torch.bfloat16)


def _mhc_pre_reference(
    residual,
    fn,
    hc_scale,
    hc_base,
    layer_input_residual: Optional[torch.Tensor] = None,
    norm_weight: Optional[torch.Tensor] = None,
):
    """Returns post_mix [T, HC, 1], comb_mix, layer_input and pre_mix."""
    hidden_size = residual.shape[-1]
    x = residual.view(-1, HC, hidden_size)
    num_tokens = x.shape[0]
    x2d = x.reshape(num_tokens, HC * hidden_size).float()

    mixes = torch.matmul(x2d, fn.t())
    sqrsum = x2d.square().sum(dim=-1, keepdim=True)
    mixes = mixes * torch.rsqrt(sqrsum / (HC * hidden_size) + RMS_EPS)

    pre_mix = torch.sigmoid(mixes[:, :HC] * hc_scale[0] + hc_base[:HC]) + HC_PRE_EPS
    post_mix = (
        torch.sigmoid(mixes[:, HC : 2 * HC] * hc_scale[1] + hc_base[HC : 2 * HC])
        * HC_POST_MULT_VALUE
    )
    comb_logits = mixes[:, 2 * HC :].view(num_tokens, HC, HC) * hc_scale[2] + hc_base[
        2 * HC : HC3
    ].view(1, HC, HC)
    comb_mix = torch.softmax(comb_logits, dim=-1) + HC_SINKHORN_EPS
    comb_mix = comb_mix / (comb_mix.sum(dim=-2, keepdim=True) + HC_SINKHORN_EPS)
    for _ in range(SINKHORN_REPEAT - 1):
        comb_mix = comb_mix / (comb_mix.sum(dim=-1, keepdim=True) + HC_SINKHORN_EPS)
        comb_mix = comb_mix / (comb_mix.sum(dim=-2, keepdim=True) + HC_SINKHORN_EPS)

    layer_input_x = x if layer_input_residual is None else layer_input_residual
    layer_input = torch.sum(
        pre_mix.unsqueeze(-1) * layer_input_x.view_as(x).float(), dim=1
    ).to(torch.bfloat16)
    if norm_weight is not None:
        layer_input = _rmsnorm_bf16(layer_input, norm_weight, NORM_EPS)
    return post_mix.view(num_tokens, HC, 1), comb_mix, layer_input, pre_mix


def _delayed_collapse_reference(residual, pre_mix, norm_weight):
    """Delayed-mHC layer input: collapse with the carried pre_mix, or take
    residual stream 0 when nothing is carried (model entry)."""
    x = residual.float()
    if pre_mix is None:
        layer_input = x[:, 0].to(torch.bfloat16)
    else:
        layer_input = torch.sum(pre_mix.unsqueeze(-1) * x, dim=1).to(torch.bfloat16)
    if norm_weight is not None:
        layer_input = _rmsnorm_bf16(layer_input, norm_weight, NORM_EPS)
    return layer_input


def _post_residual_fp32(x, residual, post_layer_mix, comb_res_mix):
    return torch.einsum(
        "tij,tih->tjh", comb_res_mix.float(), residual.float()
    ) + post_layer_mix.float() * x.float().unsqueeze(-2)


def _stage1_residual(post_residual_fp32):
    if post_residual_fp32.shape[0] < FUSED_POST_PRE_FP32_THRESHOLD:
        return post_residual_fp32
    return post_residual_fp32.to(torch.bfloat16)


def _make_pre_inputs(num_tokens, hidden_size, fuse_norm, seed=0):
    torch.manual_seed(seed)
    residual = torch.randn(
        num_tokens, HC, hidden_size, dtype=torch.bfloat16, device=device
    )
    fn = torch.randn(HC3, HC * hidden_size, device=device)
    hc_scale = torch.randn(3, device=device)
    hc_base = torch.randn(HC3, device=device)
    norm_weight = None
    if fuse_norm:
        norm_weight = (1.0 + 0.1 * torch.randn(hidden_size, device=device)).to(
            torch.bfloat16
        )
    return residual, fn, hc_scale, hc_base, norm_weight


def _make_post_inputs(num_tokens, hidden_size):
    x = torch.randn(num_tokens, hidden_size, dtype=torch.bfloat16, device=device)
    post_layer_mix = torch.randn(num_tokens, HC, 1, device=device)
    comb_res_mix = torch.randn(num_tokens, HC, HC, device=device)
    return x, post_layer_mix, comb_res_mix


def _make_carried_pre_mix(num_tokens, carried):
    if not carried:
        return None
    return torch.sigmoid(torch.randn(num_tokens, HC, device=device)) + 1e-3


def _cpu(t):
    return None if t is None else t.cpu()


def _assert_mixes_close(post_mix, comb_mix, ref_post_mix, ref_comb_mix, small_tol):
    num_tokens = comb_mix.shape[0]
    tol = small_tol if num_tokens < LARGE_NUM_TOKENS else 6e-2
    torch.testing.assert_close(
        post_mix.cpu().view_as(ref_post_mix), ref_post_mix, atol=tol, rtol=tol
    )
    torch.testing.assert_close(comb_mix.cpu(), ref_comb_mix, atol=tol, rtol=tol)


def _assert_layer_input_close(layer_input, ref_layer_input, small_tol):
    if layer_input.shape[0] < LARGE_NUM_TOKENS:
        torch.testing.assert_close(
            layer_input.cpu(), ref_layer_input, atol=small_tol, rtol=small_tol
        )
    else:
        cos_sim = torch.cosine_similarity(
            layer_input.cpu().float().flatten(),
            ref_layer_input.float().flatten(),
            dim=0,
        )
        assert cos_sim > 0.99, f"cosine similarity {cos_sim.item()}"


@pytest.mark.parametrize("carried", [False, True])
@pytest.mark.parametrize("fuse_norm", [False, True])
@pytest.mark.parametrize("num_tokens", NUM_TOKENS)
@pytest.mark.parametrize("hidden_size", HIDDEN_SIZES)
def test_mhc_pre_delayed(num_tokens, hidden_size, fuse_norm, carried):
    residual, fn, hc_scale, hc_base, norm_weight = _make_pre_inputs(
        num_tokens, hidden_size, fuse_norm
    )
    pre_mix_in = _make_carried_pre_mix(num_tokens, carried)

    post_mix, comb_mix, layer_input, next_pre_mix = mhc_pre_delayed(
        residual,
        fn,
        hc_scale,
        hc_base,
        RMS_EPS,
        HC_PRE_EPS,
        HC_SINKHORN_EPS,
        HC_POST_MULT_VALUE,
        SINKHORN_REPEAT,
        pre_mix=pre_mix_in,
        norm_weight=norm_weight,
        norm_eps=NORM_EPS,
    )

    ref_post_mix, ref_comb_mix, _, ref_pre_mix = _mhc_pre_reference(
        residual.cpu(), fn.cpu(), hc_scale.cpu(), hc_base.cpu()
    )
    _assert_mixes_close(post_mix, comb_mix, ref_post_mix, ref_comb_mix, 1e-4)
    assert next_pre_mix.shape == (num_tokens, HC)
    assert next_pre_mix.dtype == torch.float32
    tol = 1e-4 if num_tokens < LARGE_NUM_TOKENS else 6e-2
    torch.testing.assert_close(next_pre_mix.cpu(), ref_pre_mix, atol=tol, rtol=tol)

    # The layer input is collapsed with the *carried* pre_mix, not this one.
    ref_layer_input = _delayed_collapse_reference(
        residual.cpu(), _cpu(pre_mix_in), _cpu(norm_weight)
    )
    torch.testing.assert_close(layer_input.cpu(), ref_layer_input, atol=1e-2, rtol=1e-2)


@pytest.mark.parametrize("num_tokens", NUM_TOKENS)
@pytest.mark.parametrize("hidden_size", HIDDEN_SIZES)
def test_fused_hc_head_deepklox(num_tokens, hidden_size):
    torch.manual_seed(0)
    hs_flat = torch.randn(
        num_tokens, HC, hidden_size, dtype=torch.bfloat16, device=device
    )
    fn = torch.randn(HC, HC * hidden_size, device=device)
    hc_scale = torch.randn(1, device=device)
    hc_base = torch.randn(HC, device=device)
    hc_eps = 1e-6
    with _deepklox_api_on():
        out = fused_hc_head(hs_flat, fn, hc_scale, hc_base, RMS_EPS, hc_eps)

    x = hs_flat.cpu().reshape(num_tokens, HC * hidden_size).float()
    rsqrt = torch.rsqrt(x.square().sum(dim=-1, keepdim=True) / x.shape[1] + RMS_EPS)
    pre_mix = (
        torch.sigmoid(
            torch.matmul(x, fn.cpu().t()) * rsqrt * hc_scale.cpu()[0] + hc_base.cpu()
        )
        + hc_eps
    )
    expected = torch.sum(pre_mix.unsqueeze(-1) * hs_flat.cpu().float(), dim=1).to(
        torch.bfloat16
    )
    torch.testing.assert_close(out.cpu(), expected, atol=1e-2, rtol=1e-2)


@pytest.mark.parametrize("fuse_norm", [False, True])
@pytest.mark.parametrize("num_tokens", NUM_TOKENS)
@pytest.mark.parametrize("hidden_size", HIDDEN_SIZES)
def test_mhc_fused_post_pre_deepklox(num_tokens, hidden_size, fuse_norm):
    residual, fn, hc_scale, hc_base, norm_weight = _make_pre_inputs(
        num_tokens, hidden_size, fuse_norm
    )
    x, post_layer_mix, comb_res_mix = _make_post_inputs(num_tokens, hidden_size)

    with _deepklox_api_on():
        residual_cur, post_mix, comb_mix, layer_input = mhc_fused_post_pre(
            x,
            residual,
            post_layer_mix,
            comb_res_mix,
            fn,
            hc_scale,
            hc_base,
            RMS_EPS,
            HC_PRE_EPS,
            HC_SINKHORN_EPS,
            HC_POST_MULT_VALUE,
            SINKHORN_REPEAT,
            norm_weight=norm_weight,
            norm_eps=NORM_EPS,
        )
    assert post_mix.shape == (num_tokens, HC, 1)  # the native op's shape

    post_residual = _post_residual_fp32(
        x.cpu(), residual.cpu(), post_layer_mix.cpu(), comb_res_mix.cpu()
    )
    ref_residual = post_residual.to(torch.bfloat16)
    ref_post_mix, ref_comb_mix, ref_layer_input, _ = _mhc_pre_reference(
        _stage1_residual(post_residual),
        fn.cpu(),
        hc_scale.cpu(),
        hc_base.cpu(),
        layer_input_residual=ref_residual,
        norm_weight=_cpu(norm_weight),
    )
    torch.testing.assert_close(residual_cur.cpu(), ref_residual, atol=1e-2, rtol=1e-2)
    _assert_mixes_close(post_mix, comb_mix, ref_post_mix, ref_comb_mix, 5e-3)
    _assert_layer_input_close(layer_input, ref_layer_input, 2e-2)


@pytest.mark.parametrize("carried", [False, True])
@pytest.mark.parametrize("fuse_norm", [False, True])
@pytest.mark.parametrize("num_tokens", NUM_TOKENS)
@pytest.mark.parametrize("hidden_size", HIDDEN_SIZES)
def test_mhc_fused_post_pre_delayed(num_tokens, hidden_size, fuse_norm, carried):
    residual, fn, hc_scale, hc_base, norm_weight = _make_pre_inputs(
        num_tokens, hidden_size, fuse_norm
    )
    x, post_layer_mix, comb_res_mix = _make_post_inputs(num_tokens, hidden_size)
    pre_mix_in = _make_carried_pre_mix(num_tokens, carried)

    residual_cur, post_mix, comb_mix, layer_input, next_pre_mix = (
        mhc_fused_post_pre_delayed(
            x,
            residual,
            post_layer_mix,
            comb_res_mix,
            fn,
            hc_scale,
            hc_base,
            RMS_EPS,
            HC_PRE_EPS,
            HC_SINKHORN_EPS,
            HC_POST_MULT_VALUE,
            SINKHORN_REPEAT,
            pre_mix=pre_mix_in,
            norm_weight=norm_weight,
            norm_eps=NORM_EPS,
        )
    )

    post_residual = _post_residual_fp32(
        x.cpu(), residual.cpu(), post_layer_mix.cpu(), comb_res_mix.cpu()
    )
    ref_residual = post_residual.to(torch.bfloat16)
    ref_post_mix, ref_comb_mix, _, ref_pre_mix = _mhc_pre_reference(
        _stage1_residual(post_residual), fn.cpu(), hc_scale.cpu(), hc_base.cpu()
    )
    torch.testing.assert_close(residual_cur.cpu(), ref_residual, atol=1e-2, rtol=1e-2)
    _assert_mixes_close(post_mix, comb_mix, ref_post_mix, ref_comb_mix, 5e-3)
    assert next_pre_mix.shape == (num_tokens, HC)
    assert next_pre_mix.dtype == torch.float32
    tol = 5e-3 if num_tokens < LARGE_NUM_TOKENS else 6e-2
    torch.testing.assert_close(next_pre_mix.cpu(), ref_pre_mix, atol=tol, rtol=tol)

    # The kernel collapses the bf16 residual it returns, with the carried pre_mix.
    ref_layer_input = _delayed_collapse_reference(
        residual_cur.cpu(), _cpu(pre_mix_in), _cpu(norm_weight)
    )
    torch.testing.assert_close(layer_input.cpu(), ref_layer_input, atol=1e-2, rtol=1e-2)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
