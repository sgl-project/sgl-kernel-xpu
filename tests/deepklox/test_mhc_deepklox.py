"""Numerics of sgl_kernel.mhc_post on the deepklox path (USE_DEEPKLOX=1).

mhc_pre's deepklox path is covered by test_mhc_pre.py run with the flag on;
mhc_post has no existing UT, so this checks both paths against one torch
reference, with post_layer_mix shaped [T, HC] as sgl_kernel.mhc_pre returns it.
"""

import contextlib
import sys

import pytest
import torch
import utils
from sgl_kernel import is_xe3_arch, mhc_post
from sgl_kernel.deepklox_flag import set_deepklox_api, use_deepklox_api

device = utils.get_device()
HC_MULT = 4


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
def deepklox_api_enabled(enabled: bool):
    orig = use_deepklox_api()
    set_deepklox_api(enabled)
    try:
        yield
    finally:
        set_deepklox_api(orig)


def _mhc_post_reference(x, residual, post_layer_mix, comb_res_mix):
    # out[t, j] = post[t, j] * x[t] + sum_i comb[t, i, j] * residual[t, i]
    mixed_residual = torch.einsum(
        "tij,tih->tjh", comb_res_mix.float(), residual.float()
    )
    post_term = post_layer_mix.float().unsqueeze(-1) * x.float().unsqueeze(1)
    return (mixed_residual + post_term).to(torch.bfloat16)


def _make_inputs(num_tokens, hidden_size, seed=0):
    torch.manual_seed(seed)
    x = torch.randn(num_tokens, hidden_size, dtype=torch.bfloat16, device=device)
    residual = torch.randn(
        num_tokens, HC_MULT, hidden_size, dtype=torch.bfloat16, device=device
    )
    post_layer_mix = torch.rand(num_tokens, HC_MULT, device=device) * 2.0
    comb_res_mix = torch.rand(num_tokens, HC_MULT, HC_MULT, device=device)
    comb_res_mix = comb_res_mix / comb_res_mix.sum(dim=-1, keepdim=True)
    return x, residual, post_layer_mix, comb_res_mix


@pytest.mark.parametrize("use_deepklox", [False, True], ids=["native", "deepklox"])
@pytest.mark.parametrize("num_tokens", [1, 33, 256])
@pytest.mark.parametrize("hidden_size", [4096, 7168])
def test_mhc_post_matches_reference(use_deepklox, num_tokens, hidden_size):
    inputs = _make_inputs(num_tokens, hidden_size)
    with deepklox_api_enabled(use_deepklox):
        out = mhc_post(*inputs)

    expected = _mhc_post_reference(*inputs)
    assert out.shape == (num_tokens, HC_MULT, hidden_size)
    assert out.dtype == torch.bfloat16
    torch.testing.assert_close(out, expected, atol=1e-2, rtol=1e-2)


def test_mhc_post_paths_agree():
    inputs = _make_inputs(64, 4096, seed=1)
    with deepklox_api_enabled(False):
        out_native = mhc_post(*inputs)
    with deepklox_api_enabled(True):
        out_deepklox = mhc_post(*inputs)

    torch.testing.assert_close(out_deepklox, out_native, atol=1e-2, rtol=1e-2)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
