"""sgl_kernel.gdn_attention on deepklox against the native fused kernel.

The same inputs go through gdn_attention once with USE_DEEPKLOX off (the
native fused SYCL op) and once with it on (deepklox's conv1d and delta-rule
kernels), and every in-place result is compared: core_attn_out, z, the SSM
state pool and the conv state pool. Covers both projection layouts
(reorder_input), both conv-pool layouts (contiguous and SGLang's dim-major
view), decode, prefill and mixed batches, scattered cache slots and
sequences without an initial state.
"""

import sys

import pytest
import torch
import utils
from sgl_kernel import gdn_attention, is_xe3_arch
from sgl_kernel.deepklox_flag import set_deepklox_api, use_deepklox_api

device = utils.get_device()

HEAD_DIM = 128
CONV_WIDTH = 4
CACHE_SIZE = 64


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


@pytest.fixture(autouse=True)
def restore_deepklox_flag():
    orig = use_deepklox_api()
    yield
    set_deepklox_api(orig)


def _make_inputs(nk, nv, prefill_lens, num_decodes, has_init_mode, dtype):
    """Random GDN inputs. Prefill sequences come first, then decodes."""
    hk = hv = HEAD_DIM
    seq_lens = list(prefill_lens) + [1] * num_decodes
    num_seqs = len(seq_lens)
    num_tokens = sum(seq_lens)
    qkv_dim = 2 * nk * hk + nv * hv

    g = torch.Generator(device=device).manual_seed(0)

    def rnd(*shape, dt=dtype):
        return torch.randn(*shape, dtype=dt, device=device, generator=g)

    qsl = torch.tensor([0] + seq_lens, dtype=torch.int64).cumsum(0)
    if has_init_mode == "all":
        has_init = torch.ones(num_seqs, dtype=torch.bool)
    else:
        has_init = torch.arange(num_seqs) % 2 == 0
    slots = torch.randperm(CACHE_SIZE, generator=torch.Generator().manual_seed(0))
    return dict(
        qkvz=rnd(num_tokens, qkv_dim + nv * hv),
        ba=rnd(num_tokens, 2 * nv),
        conv_state=rnd(CACHE_SIZE, CONV_WIDTH - 1, qkv_dim),
        ssm_state=rnd(CACHE_SIZE, nv, hv, hk) * 0.1,
        conv_w=rnd(qkv_dim, CONV_WIDTH),
        conv_b=rnd(qkv_dim),
        A_log=rnd(nv, dt=torch.float32),
        dt_bias=rnd(nv),
        qsl=qsl.to(torch.int32).to(device),
        has_init=has_init.to(device),
        state_idx=slots[:num_seqs].to(torch.int32).to(device),
        num_prefills=len(prefill_lens),
        num_decodes=num_decodes,
        num_tokens=num_tokens,
    )


def _run(inputs, nk, nv, reorder_input, dim_major_conv, use_deepklox):
    """Run gdn_attention on fresh copies of the state pools; returns
    (core_attn_out, z, ssm_state, conv_state) with conv_state contiguous."""
    set_deepklox_api(use_deepklox)
    i = inputs
    num_tokens = i["num_tokens"]
    out = torch.zeros(num_tokens, nv, HEAD_DIM, dtype=i["qkvz"].dtype, device=device)
    z = torch.zeros_like(out)
    ssm_state = i["ssm_state"].clone()
    if dim_major_conv:
        conv_pool = i["conv_state"].transpose(1, 2).contiguous()
        conv_state = conv_pool.transpose(1, 2)
    else:
        conv_state = i["conv_state"].clone()
    gdn_attention(
        out,
        z,
        i["qkvz"],
        i["ba"],
        nk,
        nv,
        HEAD_DIM,
        HEAD_DIM,
        conv_state,
        ssm_state,
        i["conv_w"],
        i["conv_b"],
        "silu",
        i["A_log"],
        i["dt_bias"],
        i["num_prefills"],
        i["num_decodes"],
        0,
        i["has_init"],
        i["qsl"],
        None,
        i["state_idx"],
        None,
        None,
        None,
        None,
        num_tokens,
        1,
        reorder_input,
    )
    torch.xpu.synchronize()
    return out, z, ssm_state, conv_state.contiguous()


@pytest.mark.parametrize(
    "dim_major_conv", [False, True], ids=["conv_contig", "conv_dim_major"]
)
@pytest.mark.parametrize("reorder_input", [False, True], ids=["interleaved", "flat"])
@pytest.mark.parametrize("has_init_mode", ["all", "mixed"])
@pytest.mark.parametrize(
    "prefill_lens,num_decodes",
    [
        ((), 1),
        ((), 4),
        ((), 16),
        ((256,), 0),
        ((128, 128), 0),
        ((1, 77, 300), 0),
        ((64, 200), 3),
    ],
    ids=["d1", "d4", "d16", "p256", "p128x2", "p_ragged", "mixed"],
)
# Qwen3-Next (16/32) and Qwen3.5 (16/64) head geometry.
@pytest.mark.parametrize("nk,nv", [(16, 32), (16, 64)], ids=["hv32", "hv64"])
def test_gdn_attention_deepklox_matches_native(
    nk, nv, prefill_lens, num_decodes, has_init_mode, reorder_input, dim_major_conv
):
    inputs = _make_inputs(
        nk, nv, prefill_lens, num_decodes, has_init_mode, torch.bfloat16
    )
    ref = _run(inputs, nk, nv, reorder_input, dim_major_conv, use_deepklox=False)
    got = _run(inputs, nk, nv, reorder_input, dim_major_conv, use_deepklox=True)

    ref_out, ref_z, ref_ssm, ref_conv = ref
    out, z, ssm, conv = got
    for t in got:
        assert torch.isfinite(t.float()).all()
    # z and the conv pool hold copies of the projected inputs.
    torch.testing.assert_close(z, ref_z, rtol=0, atol=0)
    torch.testing.assert_close(conv, ref_conv, rtol=0, atol=0)
    # The delta rule differs in chunking and accumulation order.
    torch.testing.assert_close(out.float(), ref_out.float(), rtol=3e-2, atol=5e-2)
    torch.testing.assert_close(ssm.float(), ref_ssm.float(), rtol=3e-2, atol=5e-2)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
