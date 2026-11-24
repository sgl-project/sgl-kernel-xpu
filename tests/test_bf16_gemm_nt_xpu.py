import functools

import pytest
import torch
from sgl_kernel import bf16_gemm_nt, pack_bf16_gemm_weight

pytestmark = pytest.mark.arch("xe35")

# Muse-Spark-Open TP4 rank projections (N, K): serving packs each weight once
# and calls bf16_gemm_nt; the op picks the small-M or the 256x256 tile by M.
SHAPES = {
    "qkv_gate": (4608, 8192),
    "pre_expert_proj": (4096, 8192),
    "post_expert_proj": (8192, 4096),
    "o_proj": (8192, 2048),
    "off_tile": (1040, 1056),  # N and K off the 256x256x32 tile grid
}
TP4 = ["qkv_gate", "pre_expert_proj", "post_expert_proj", "o_proj"]
# Decode M=8, the 8/16/32-row small-tile boundaries and the switch to the
# 256x256 tile at 33; prefill M around 4096 with a partial M tile.
SMALL_M = [1, 7, 8, 9, 16, 17, 31, 32, 33]
LARGE_M = [4095, 4096, 4100]
DISTS = ["uniform", "student_t", "outlier", "near_zero", "tiny", "large"]
DISTS += ["constant_rows", "zero_rows", "overflow"]
# Distributions that also scale the weight; the rest use 0.02-scale weights.
WEIGHT_DISTS = ("tiny", "large", "overflow")

# (shape, m, activation distribution, output_n); output_n None = full width.
CASES = (
    [(s, m, "normal", None) for s in SHAPES for m in SMALL_M + LARGE_M]
    + [(s, m, d, None) for s in TP4 for d in DISTS for m in (1, 8, 32)]
    # output_n narrower than the packed width: small tiles on a [K, 8192]
    # surface, the 256x256 tile on the off-tile shape (packed to 1280 columns).
    + [("post_expert_proj", m, "normal", 4608) for m in (1, 8, 16)]
    + [("off_tile", 4100, "normal", 1024)]
    # B8 x ISL 4096 prefill in one call.
    + [
        pytest.param(s, 8 * 4096, "normal", None, marks=pytest.mark.long_test)
        for s in TP4
    ]
)


def _bf16(*shape):
    return torch.randn(shape, dtype=torch.bfloat16, device="xpu")


def _activation(dist, m, k):
    x = torch.randn((m, k))
    if dist == "uniform":
        x = torch.rand((m, k)) * 2 - 1
    elif dist == "student_t":
        x = torch.distributions.StudentT(2.0).sample((m, k)).clamp(-1e4, 1e4)
    elif dist == "outlier":  # a few hidden channels ~100x larger
        x[:, torch.randperm(k)[:16]] *= 100.0
    elif dist == "near_zero":
        x *= 1e-6
    elif dist == "tiny":  # products ~2^-80, normal in BF16/FP32
        x *= 2.0**-40
    elif dist == "large":  # sums ~2^122, close to the FP32 max
        x *= 2.0**58
    elif dist == "constant_rows":
        x = x[:, :1].expand(m, k).contiguous()
    elif dist == "zero_rows":
        x[::2] = 0
    elif dist == "overflow":  # all-positive 2^126 products overflow FP32
        x = torch.full((m, k), 2.0**63)
    return x.to(torch.bfloat16).xpu()


@functools.lru_cache(maxsize=1)
def _weight(shape, dist="normal"):
    """(packed weight, FP64 CPU weight); cases are ordered to reuse it."""
    n, k = SHAPES[shape]
    torch.manual_seed(7)
    if dist == "overflow":
        w = torch.full((n, k), 2.0**63)
    else:
        w = torch.randn((n, k)) * {"tiny": 2.0**-40, "large": 2.0**58}.get(dist, 0.02)
    w = w.to(torch.bfloat16).xpu()
    return pack_bf16_gemm_weight(w), w.cpu().double()


def _assert_accurate(actual, a, w64):
    """|actual - ref| <= 2^-8 |ref| + 2^-14 (|A| @ |W|^T) against FP64.

    BF16 output rounding plus FP32 accumulation over K <= 8192, including
    cancelling sums; a zero row of A must give an exact zero.
    """
    a64 = a.cpu().double()
    ref, abs_ref = a64 @ w64.T, a64.abs() @ w64.abs().T
    actual = actual.cpu().double()
    assert torch.isfinite(actual).all(), "non-finite output"
    err = (actual - ref).abs()
    bad = err > ref.abs() * 2.0**-8 + abs_ref * 2.0**-14
    assert not bad.any(), f"{int(bad.sum())} elements out of bound, max {err.max()}"


@pytest.mark.parametrize("shape,m,dist,output_n", CASES)
def test_bf16_gemm_nt(shape, m, dist, output_n):
    torch.manual_seed(42)
    n, k = SHAPES[shape]
    packed, w64 = _weight(shape, dist if dist in WEIGHT_DISTS else "normal")
    a = _activation(dist, m, k)
    out = bf16_gemm_nt(a, packed, output_n=output_n)
    width = packed.shape[1] if output_n is None else output_n
    assert out.shape == (m, width) and out.is_contiguous()
    # Fixed K order: a repeat is bitwise equal.
    repeat = bf16_gemm_nt(a, packed, output_n=output_n)
    assert torch.equal(out, repeat)
    if dist == "overflow":
        assert torch.isposinf(out[:, :n]).all()
        return
    # FP64 on the host: all rows for small M, first/middle/last rows otherwise.
    rows = torch.arange(m)
    if m > 192:
        rows = torch.cat([rows[:64], rows[m // 2 : m // 2 + 64], rows[-64:]])
    cols = min(width, n)
    _assert_accurate(out[rows.xpu(), :cols], a[rows.xpu()], w64[:cols])


@pytest.mark.parametrize("m", [8, 32])
@pytest.mark.parametrize("shape", TP4)
def test_bf16_gemm_nt_row_isolation(shape, m):
    # A NaN/Inf input row poisons only its own output row; the other rows in
    # the same M tile stay bitwise identical to the clean run.
    n, k = SHAPES[shape]
    packed, _ = _weight(shape)
    a = _bf16(m, k)
    clean = bf16_gemm_nt(a, packed, output_n=n)
    a[1, 5], a[m - 1, 7] = float("nan"), float("inf")
    out = bf16_gemm_nt(a, packed, output_n=n)
    assert torch.isnan(out[1]).all()
    assert not torch.isfinite(out[m - 1]).any()
    keep = [i for i in range(m) if i not in (1, m - 1)]
    assert torch.equal(out[keep], clean[keep])


def _op(out, a, w):
    torch.ops.sgl_kernel.bf16_gemm_nt(out, a, w)


# Inputs the kernels cannot run raise: the wrapper has no fallback and the op
# checks its own inputs. w is a [256, 1024] packed weight (N = 1000).
REJECTS = {
    "output_n_not_16": lambda w: bf16_gemm_nt(_bf16(8, 256), w, output_n=999),
    "output_n_too_wide": lambda w: bf16_gemm_nt(_bf16(8, 256), w, output_n=1280),
    "k_mismatch": lambda w: bf16_gemm_nt(_bf16(8, 128), w),
    "dtype": lambda w: bf16_gemm_nt(_bf16(8, 256).float(), w),
    "non_contiguous": lambda w: bf16_gemm_nt(_bf16(8, 512)[:, ::2], w),
    # Column views must start and end on the 256-column packing grid.
    "view_unaligned_start": lambda w: bf16_gemm_nt(_bf16(8, 256), w[:, 16:272]),
    "view_strided_columns": lambda w: bf16_gemm_nt(_bf16(8, 256), w[:, ::2]),
    "op_view_unaligned_start": lambda w: _op(
        _bf16(8, 256), _bf16(8, 256), w[:, 16:272]
    ),
    "not_2d": lambda w: bf16_gemm_nt(_bf16(256), w),
    "op_k_mismatch": lambda w: _op(_bf16(8, 1024), _bf16(8, 128), w),
    "op_out_dtype": lambda w: _op(_bf16(8, 1024).float(), _bf16(8, 256), w),
    "op_out_too_wide": lambda w: _op(_bf16(8, 2048), _bf16(8, 256), w),
    "op_width_not_256": lambda w: _op(
        _bf16(8, 128), _bf16(8, 256), w.new_zeros((256, 300))
    ),
}


@pytest.mark.parametrize("case", list(REJECTS))
def test_bf16_gemm_nt_rejects(case):
    w = pack_bf16_gemm_weight(_bf16(1000, 256))
    exc = RuntimeError if case.startswith("op_") else ValueError
    with pytest.raises(exc):
        REJECTS[case](w)


@pytest.mark.parametrize(
    "n,k", [(4608, 8192), (8192, 2048), (4600, 64), (1040, 1056), (1, 64)]
)
def test_pack_bf16_gemm_weight(n, k):
    # Exact transpose into [K, padded_N]; padding columns are zero.
    w = _bf16(n, k)
    packed = pack_bf16_gemm_weight(w)
    assert packed.shape == (k, (n + 255) // 256 * 256) and packed.is_contiguous()
    assert torch.equal(packed[:, :n], w.T)
    assert (packed[:, n:] == 0).all()


# Column views (wide weight, view N) of a wider packed weight, at the two
# narrow-N small-M tile classes (N <= 1024 and N <= 2048).
COLUMN_VIEWS = {
    "n1024_k8192": ("pre_expert_proj", 1024),
    "n2048_k4096": ("post_expert_proj", 2048),
}


@pytest.mark.parametrize("m", [1, 8, 9, 16, 17, 32, 33])
@pytest.mark.parametrize("view_index", [0, 3])
@pytest.mark.parametrize("view", list(COLUMN_VIEWS))
def test_bf16_gemm_nt_column_view(view, view_index, m):
    # Through M=32 the narrow-N tiles run the view and must match the wide
    # GEMM's columns bitwise; M=33 runs the 256x256 tile on the same view.
    torch.manual_seed(42)
    full, view_n = COLUMN_VIEWS[view]
    packed, w64 = _weight(full)
    n, k = SHAPES[full]
    start = view_index * view_n
    cols = packed[:, start : start + view_n]
    assert not cols.is_contiguous()
    a = _bf16(m, k)
    actual = bf16_gemm_nt(a, cols)
    assert actual.shape == (m, view_n) and actual.is_contiguous()
    _assert_accurate(actual, a, w64[start : start + view_n])
    if m <= 32:
        wide = bf16_gemm_nt(a, packed, output_n=n)
        assert torch.equal(actual, wide[:, start : start + view_n])


@pytest.mark.long_test
@pytest.mark.parametrize(
    "view,m",
    [
        # Large-M row counts on 32 Xe cores, including a partial last tile
        # (5000, 7000 rows) and a single wave.
        ("n1024_k8192", 6144),
        ("n1024_k8192", 8192),
        ("n1024_k8192", 12288),
        ("n1024_k8192", 16384),
        ("n1024_k8192", 5000),
        ("n2048_k4096", 4096),
        ("n2048_k4096", 6144),
        ("n2048_k4096", 8192),
        ("n2048_k4096", 12288),
        ("n2048_k4096", 7000),
        ("n2048_k4096", 2048),
    ],
)
def test_bf16_gemm_nt_column_view_large_m(view, m):
    # A view of a wider packed weight and its contiguous copy run the same
    # 256x256 schedule; both match FP64 on sampled rows plus the (possibly
    # partial) last tile row and repeat bitwise.
    torch.manual_seed(42)
    full, view_n = COLUMN_VIEWS[view]
    packed, w64 = _weight(full)
    n, k = SHAPES[full]
    start = 3 * view_n
    a = _activation("outlier", m, k)
    cols = packed[:, start : start + view_n]
    own = cols.contiguous()
    actual = bf16_gemm_nt(a, cols)
    assert torch.equal(actual, bf16_gemm_nt(a, own))
    assert torch.equal(actual, bf16_gemm_nt(a, cols))
    rows = torch.cat(
        [torch.arange(64), torch.arange(m // 2, m // 2 + 64), torch.arange(m - 64, m)]
    ).xpu()
    _assert_accurate(actual[rows], a[rows], w64[start : start + view_n])
