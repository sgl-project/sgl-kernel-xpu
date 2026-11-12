"""Numerics of sageattn_v3 / sageattn_v3_hybrid against fp32 SDPA on Xe3P."""

import math
import sys

import pytest
import torch
import torch.nn.functional as F
from sgl_kernel import is_xe3_arch, sageattn_v3, sageattn_v3_hybrid

# XPU-only suite: tests/utils.get_device() would pick CUDA first on a mixed host.
device = torch.device("xpu")

# Measured on Gaussian inputs over seeds and shapes with deepklox ef782c4
# (MXFP4-bound, hmt or not): cosine ~0.966 pure / ~0.986 hybrid;
# ||out - ref|| / ||ref|| ~0.26 / ~0.17; ||out|| / ||ref|| 1.022-1.028 /
# 0.986-0.991. Cosine is blind to a rescaled output, so the last two bound the
# magnitude (a 2x output has rel L2 1.0).
MIN_COSINE = {"pure": 0.95, "hybrid": 0.975}
MAX_REL_L2 = {"pure": 0.30, "hybrid": 0.20}
NORM_RATIO = {"pure": (0.98, 1.07), "hybrid": (0.95, 1.02)}
# (max, mean) |lse - reference| in log2; measured max ~0.30 pure, ~0.17 hybrid.
MAX_LSE_ERROR = {"pure": (0.4, 0.15), "hybrid": (0.25, 0.08)}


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

# (seq_q, seq_kv, heads, head_dim)
SHAPES = [
    (1024, 1024, 8, 128),
    (1000, 1000, 4, 128),
    (777, 1300, 4, 128),
    (4096, 4096, 40, 128),
]


def _qkv(seq_q, seq_kv, heads, head_dim):
    torch.manual_seed(0)
    q = torch.randn(1, seq_q, heads, head_dim, dtype=torch.bfloat16, device=device)
    k = torch.randn(1, seq_kv, heads, head_dim, dtype=torch.bfloat16, device=device)
    v = torch.randn(1, seq_kv, heads, head_dim, dtype=torch.bfloat16, device=device)
    return q, k, v


def _reference(q, k, v, valid_kv_len=None):
    q, k, v = (t.float().transpose(1, 2) for t in (q, k, v))
    mask = None
    if valid_kv_len is not None:
        mask = torch.arange(k.shape[2], device=k.device) < valid_kv_len
        mask = mask[None, None, None, :]
    return F.scaled_dot_product_attention(q, k, v, attn_mask=mask).transpose(1, 2)


def _cosine(out, ref):
    return F.cosine_similarity(out.float().flatten(), ref.flatten(), dim=0).item()


def _check(out, ref, q, kind):
    assert out.dtype == torch.bfloat16 and out.shape == q.shape
    assert torch.isfinite(out).all()
    out = out.float()
    cosine = _cosine(out, ref)
    rel_l2 = ((out - ref).norm() / ref.norm()).item()
    norm_ratio = (out.norm() / ref.norm()).item()
    low, high = NORM_RATIO[kind]
    assert cosine >= MIN_COSINE[kind], cosine
    assert rel_l2 <= MAX_REL_L2[kind], rel_l2
    assert low <= norm_ratio <= high, norm_ratio


@pytest.mark.parametrize("shape", SHAPES, ids=str)
@pytest.mark.parametrize("layout", ["NHD", "HND"])
@pytest.mark.parametrize("hmt", [False, True])
def test_sageattn_v3(shape, layout, hmt):
    q, k, v = _qkv(*shape)
    ref = _reference(q, k, v)
    if layout == "HND":
        out = sageattn_v3(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), "HND", hmt=hmt
        ).transpose(1, 2)
    else:
        out = sageattn_v3(q, k, v, hmt=hmt)
    _check(out, ref, q, "pure")


@pytest.mark.parametrize("shape", SHAPES + [(1000, 1000, 4, 256)], ids=str)
@pytest.mark.parametrize("hmt", [False, True])
def test_sageattn_v3_hybrid(shape, hmt):
    if hmt and shape[3] != 128:
        pytest.skip("the Hadamard rotation needs head_dim 128")
    q, k, v = _qkv(*shape)
    _check(
        sageattn_v3_hybrid(q, k, v, hmt=hmt), _reference(q, k, v), q, "hybrid"
    )


@pytest.mark.parametrize("shape", SHAPES[:3], ids=str)
def test_sageattn_v3_hybrid_valid_kv_len(shape):
    q, k, v = _qkv(*shape)
    valid = shape[1] * 3 // 4
    out = sageattn_v3_hybrid(q, k, v, valid_kv_len=valid)
    masked_ref, unmasked_ref = _reference(q, k, v, valid), _reference(q, k, v)
    _check(out, masked_ref, q, "hybrid")
    assert _cosine(out, unmasked_ref) < _cosine(out, masked_ref)


@pytest.mark.parametrize("kind", ["pure", "hybrid"])
def test_return_lse(kind):
    seq, heads, head_dim = 1000, 4, 128
    q, k, v = _qkv(seq, seq, heads, head_dim)
    attn = sageattn_v3 if kind == "pure" else sageattn_v3_hybrid
    out, lse = attn(q, k, v, return_lse=True)
    _check(out, _reference(q, k, v), q, kind)
    logits = torch.einsum("bqhd,bkhd->bhqk", q.float(), k.float()) * head_dim**-0.5
    ref_lse = torch.logsumexp(logits, dim=-1) / math.log(2)
    assert lse.dtype == torch.float32 and lse.shape == (1, heads, seq)
    error = (lse - ref_lse).abs()
    max_error, mean_error = MAX_LSE_ERROR[kind]
    assert error.max().item() < max_error
    assert error.mean().item() < mean_error


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
