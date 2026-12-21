# Adapted from https://github.com/flashinfer-ai/flashinfer/blob/4e8eb1879f9c3ba6d75511e5893183bf8f289a62/tests/test_norm.py

import sys

import pytest
import sgl_kernel
import torch
import utils

device = utils.get_device()


def llama_rms_norm(x, w, eps=1e-6):
    orig_dtype = x.dtype
    x = x.float()
    variance = x.pow(2).mean(dim=-1, keepdim=True)
    x = x * torch.rsqrt(variance + eps)
    x = x * w.float()
    x = x.to(orig_dtype)
    return x


def gemma_rms_norm(x, w, eps=1e-6):
    orig_dtype = x.dtype
    x = x.float()
    variance = x.pow(2).mean(dim=-1, keepdim=True)
    x = x * torch.rsqrt(variance + eps)
    x = x * (1.0 + w.float())
    x = x.to(orig_dtype)
    return x


def gemma_fused_add_rms_norm(x, residual, w, eps=1e-6):
    orig_dtype = x.dtype
    x = x + residual
    residual = x
    x = x.float()
    variance = x.pow(2).mean(dim=-1, keepdim=True)
    x = x * torch.rsqrt(variance + eps)
    x = x * (1.0 + w.float())
    x = x.to(orig_dtype)
    return x, residual


def grouped_gemma_rms_norm(x, w, group_size, eps=1e-6):
    orig_dtype = x.dtype
    xf = x.float().reshape(*x.shape[:-1], x.shape[-1] // group_size, group_size)
    xf = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    xf = xf.reshape(x.shape) * (1.0 + w.float())
    return xf.to(orig_dtype)


def norm_tolerances(dtype):
    if dtype == torch.float32:
        return dict(rtol=1e-4, atol=1e-4)
    if dtype == torch.bfloat16:
        return dict(rtol=1e-2, atol=1e-2)
    return dict(rtol=1e-3, atol=1e-3)


def fused_add_rms_norm(x, residual, weight, eps):
    orig_dtype = x.dtype
    x = x.to(torch.float32)
    x = x + residual.to(torch.float32)
    residual = x.to(orig_dtype)

    variance = x.pow(2).mean(dim=-1, keepdim=True)
    x = x * torch.rsqrt(variance + eps)
    x = (x * weight.float()).to(orig_dtype)
    return x, residual


@pytest.mark.parametrize(
    "batch_size, hidden_size, dtype",
    [
        *[
            (batch_size, hidden_size, dtype)
            for batch_size in [1, 19, 99, 128, 989]
            for hidden_size in [
                111,
                500,
                1024,
                2048,
                2880,
                3072,
                3584,
                4096,
                5120,
                8192,
                16384,
            ]
            for dtype in [torch.float16, torch.bfloat16]
        ],
        # gpt-oss: bf16 input + bf16 weight, H = 2880, prefill batch.
        (4096, 2880, torch.bfloat16),
        # fp32 correctness smoke test for rmsnorm. `AT_DISPATCH_FLOATING_TYPES_AND2`
        # instantiates the kernel for Float, so fp32 is a distinct instantiation
        # that the fp16/bf16 sweep above never covers.
        (19, 1024, torch.float32),
    ],
)
@pytest.mark.parametrize("specify_out", [True, False])
def test_norm(batch_size, hidden_size, dtype, specify_out):
    x = torch.randn(batch_size, hidden_size).to(device).to(dtype)
    w = torch.randn(hidden_size).to(device).to(dtype)

    y_ref = llama_rms_norm(x, w)
    if specify_out:
        y = torch.empty_like(x)
        sgl_kernel.rmsnorm(x, w, out=y)
    else:
        y = sgl_kernel.rmsnorm(x, w)

    torch.testing.assert_close(y_ref, y, **norm_tolerances(dtype))


@pytest.mark.parametrize(
    "batch_size, hidden_size, dtype",
    [
        *[
            (batch_size, hidden_size, dtype)
            for batch_size in [1, 19, 99, 128, 989]
            for hidden_size in [
                111,
                500,
                1024,
                2048,
                2880,
                3072,
                3584,
                4096,
                5120,
                8192,
                16384,
            ]
            for dtype in [torch.float16, torch.bfloat16, torch.float32]
        ],
        # gpt-oss: bf16 input + bf16 weight, H = 2880, prefill batch.
        (4096, 2880, torch.bfloat16),
    ],
)
def test_fused_add_rmsnorm(batch_size, hidden_size, dtype):
    eps = 1e-6

    x = torch.randn(batch_size, hidden_size, dtype=dtype, device=device)
    residual = torch.randn_like(x)
    weight = torch.randn(hidden_size, dtype=dtype, device=device)

    x_native, residual_native = fused_add_rms_norm(
        x.clone(), residual.clone(), weight, eps
    )

    x_fused = x.clone()
    residual_fused = residual.clone()
    sgl_kernel.fused_add_rmsnorm(x_fused, residual_fused, weight, eps)

    torch.testing.assert_close(x_fused, x_native, **norm_tolerances(dtype))
    torch.testing.assert_close(
        residual_fused, residual_native, **norm_tolerances(dtype)
    )


_GEMMA_BATCH_SIZES = [1, 2, 19, 99, 128, 989]
_GEMMA_HIDDEN_SIZES = [111, 500, 1024, 2048, 3072, 3584, 4096, 5120, 8192, 16384, 32768]
_GEMMA_DTYPES = [torch.float16, torch.bfloat16, torch.float32]

_GEMMA_CASES = [
    (batch_size, hidden_size, dtype)
    for batch_size in _GEMMA_BATCH_SIZES
    for hidden_size in _GEMMA_HIDDEN_SIZES
    for dtype in _GEMMA_DTYPES
]

# Spell the dtype out in the test id. pytest has no clean repr for a torch
# dtype, so it would otherwise number the whole case as `dtype0`, `dtype1`, ...
# by its position in the list.
_GEMMA_IDS = [
    f"{batch_size}-{hidden_size}-{str(dtype).rsplit('.', 1)[-1]}"
    for batch_size, hidden_size, dtype in _GEMMA_CASES
]


@pytest.mark.parametrize("batch_size, hidden_size, dtype", _GEMMA_CASES, ids=_GEMMA_IDS)
@pytest.mark.parametrize("specify_out", [True, False])
def test_gemma_norm(batch_size, hidden_size, dtype, specify_out):
    x = torch.randn(batch_size, hidden_size).to(device).to(dtype)
    w = torch.randn(hidden_size).to(device).to(dtype)

    y_ref = gemma_rms_norm(x, w)
    if specify_out:
        y = torch.empty_like(x)
        sgl_kernel.gemma_rmsnorm(x, w, out=y)
    else:
        y = sgl_kernel.gemma_rmsnorm(x, w)

    torch.testing.assert_close(y_ref, y, **norm_tolerances(dtype))


@pytest.mark.parametrize("batch_size, hidden_size, dtype", _GEMMA_CASES, ids=_GEMMA_IDS)
def test_gemma_fused_add_rmsnorm(batch_size, hidden_size, dtype):
    eps = 1e-6

    x = torch.randn(batch_size, hidden_size, dtype=dtype, device=device)
    residual = torch.randn_like(x)
    weight = torch.randn(hidden_size, dtype=dtype, device=device)

    x_native, residual_native = gemma_fused_add_rms_norm(
        x.clone(), residual.clone(), weight, eps
    )

    x_fused = x.clone()
    residual_fused = residual.clone()
    sgl_kernel.gemma_fused_add_rmsnorm(x_fused, residual_fused, weight, eps)

    torch.testing.assert_close(x_fused, x_native, **norm_tolerances(dtype))
    torch.testing.assert_close(
        residual_fused, residual_native, **norm_tolerances(dtype)
    )


# Hidden sizes that reach the *non-cached* `update()` fallback.
#
# `dispatch_rmsnorm_no_rstd_iters` keeps the row in registers only while
#
#     iters = ceil(N / (workgroup_size * update_vec_size)) <= 8
#
# `workgroup_size` saturates at 512, and `update_vec_size` is halved until it
# divides N, so it collapses to 1 on odd N. That gives two ways past the bound:
#
#   * odd N > 4096            -> vec 1, iters > 8
#   * N % 8 == 0, N > 32768   -> vec 8 (bf16/fp16) or vec 4 (fp32), iters > 8
#
# Nothing else in this file reaches it: the largest swept hidden size is 16384,
# and the (2, 32768) gemma cases land on iters == 8 exactly -- still cached.
#
# The fallback matters because it is the only path where `AddNoRstdForward`
# re-reads the residual sum from `add_data`; `reduce_combine` writes the sum
# there and leaves `X_data` holding the un-summed x, so sourcing from `X_data`
# would be wrong here and invisible everywhere else.
NON_CACHED_SHAPES = [
    (2, 4097),  # vec 1, iters = 9   -- first shape past the bound
    (2, 6143),  # vec 1, iters = 12
    (2, 40960),  # vec 8 / vec 4, iters = 10 / 20 -- full-width vector fallback
]

# Controls: same code shape, but iters <= 8, so these stay on the cached path.
# They also cover the vec-1 cached instantiations (ITERS >= 2), which the
# power-of-two sweeps above can never reach.
CACHED_CONTROL_SHAPES = [
    (2, 4095),  # vec 1, iters = 8 -- immediately below the bound
    (2, 2881),  # vec 1, iters = 6 -- odd, production-shaped (gpt-oss 2880 + 1)
]


@pytest.mark.parametrize("batch_size, hidden_size", NON_CACHED_SHAPES)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("gemma", [False, True])
def test_fused_add_rmsnorm_non_cached_fallback(batch_size, hidden_size, dtype, gemma):
    """Residual-add norm on shapes that bypass the register cache.

    Both entry points share `AddNoRstdForward`, so both are checked: a wrong
    residual source in the shared fallback would otherwise show up in only one.
    """
    eps = 1e-6

    x = torch.randn(batch_size, hidden_size, dtype=dtype, device=device)
    residual = torch.randn_like(x)
    weight = torch.randn(hidden_size, dtype=dtype, device=device)

    ref = gemma_fused_add_rms_norm if gemma else fused_add_rms_norm
    kernel = (
        sgl_kernel.gemma_fused_add_rmsnorm if gemma else sgl_kernel.fused_add_rmsnorm
    )

    x_native, residual_native = ref(x.clone(), residual.clone(), weight, eps)

    x_fused = x.clone()
    residual_fused = residual.clone()
    kernel(x_fused, residual_fused, weight, eps)

    torch.testing.assert_close(x_fused, x_native, **norm_tolerances(dtype))
    torch.testing.assert_close(
        residual_fused, residual_native, **norm_tolerances(dtype)
    )


@pytest.mark.parametrize("batch_size, hidden_size", CACHED_CONTROL_SHAPES)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_fused_add_rmsnorm_odd_hidden_cached(batch_size, hidden_size, dtype):
    """Control for the test above: odd N that still fits the register cache."""
    eps = 1e-6

    x = torch.randn(batch_size, hidden_size, dtype=dtype, device=device)
    residual = torch.randn_like(x)
    weight = torch.randn(hidden_size, dtype=dtype, device=device)

    x_native, residual_native = fused_add_rms_norm(
        x.clone(), residual.clone(), weight, eps
    )

    x_fused = x.clone()
    residual_fused = residual.clone()
    sgl_kernel.fused_add_rmsnorm(x_fused, residual_fused, weight, eps)

    torch.testing.assert_close(x_fused, x_native, **norm_tolerances(dtype))
    torch.testing.assert_close(
        residual_fused, residual_native, **norm_tolerances(dtype)
    )


@pytest.mark.parametrize("hidden_size", [4097, 40960])
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_rmsnorm_non_cached_fallback(hidden_size, dtype):
    """Plain rmsnorm on the same fallback shapes (no residual source to get
    wrong, but it is a distinct `update()` instantiation)."""
    x = torch.randn(2, hidden_size).to(device).to(dtype)
    w = torch.randn(hidden_size).to(device).to(dtype)

    torch.testing.assert_close(
        sgl_kernel.rmsnorm(x, w), llama_rms_norm(x, w), **norm_tolerances(dtype)
    )


###############################################################################
# Non-contiguous input tests (DeepSeek split pattern: stride[0] != hidden_size)
###############################################################################


def _make_non_contiguous(batch_size, hidden_size, dtype, extra=64):
    """Create a non-contiguous tensor by slicing a larger tensor,
    mimicking latent_cache.split([hidden_size, extra], dim=-1)[0]."""
    full = torch.randn(batch_size, hidden_size + extra, device=device, dtype=dtype)
    view = full[:, :hidden_size]  # stride = (hidden_size + extra, 1)
    # assert not view.is_contiguous()
    assert view.stride(0) == hidden_size + extra
    return view


@pytest.mark.parametrize("batch_size", [1, 19, 99])
@pytest.mark.parametrize("hidden_size", [512, 1024, 3072])
@pytest.mark.parametrize("dtype", [torch.float16])
@pytest.mark.parametrize("fused_add", [False, True])
def test_norm_non_contiguous(batch_size, hidden_size, dtype, fused_add):
    x_nc = _make_non_contiguous(batch_size, hidden_size, dtype)
    w = torch.randn(hidden_size, device=device, dtype=dtype)

    if fused_add:
        r_nc = _make_non_contiguous(batch_size, hidden_size, dtype, extra=128)
        x_ref, r_ref = fused_add_rms_norm(x_nc.clone(), r_nc.clone(), w, 1e-6)
        sgl_kernel.fused_add_rmsnorm(x_nc, r_nc, w, 1e-6)
        torch.testing.assert_close(x_nc, x_ref, rtol=1e-3, atol=1e-3)
        torch.testing.assert_close(r_nc, r_ref, rtol=1e-3, atol=1e-3)
    else:
        y_ref = llama_rms_norm(x_nc.clone(), w)
        y = sgl_kernel.rmsnorm(x_nc, w)
        torch.testing.assert_close(y_ref, y, rtol=1e-3, atol=1e-3)


@pytest.mark.parametrize("batch_size", [1, 19, 99])
@pytest.mark.parametrize("hidden_size", [512, 1024, 3072])
@pytest.mark.parametrize("dtype", [torch.float16])
@pytest.mark.parametrize("fused_add", [False, True])
def test_gemma_norm_non_contiguous(batch_size, hidden_size, dtype, fused_add):
    x_nc = _make_non_contiguous(batch_size, hidden_size, dtype)
    w = torch.randn(hidden_size, device=device, dtype=dtype)

    if fused_add:
        r_nc = _make_non_contiguous(batch_size, hidden_size, dtype, extra=128)
        x_ref, r_ref = gemma_fused_add_rms_norm(x_nc.clone(), r_nc.clone(), w, 1e-6)
        sgl_kernel.gemma_fused_add_rmsnorm(x_nc, r_nc, w, 1e-6)
        torch.testing.assert_close(x_nc, x_ref, rtol=1e-3, atol=1e-3)
        torch.testing.assert_close(r_nc, r_ref, rtol=1e-3, atol=1e-3)
    else:
        y_ref = gemma_rms_norm(x_nc.clone(), w)
        y = sgl_kernel.gemma_rmsnorm(x_nc, w)
        torch.testing.assert_close(y_ref, y, rtol=1e-3, atol=1e-3)


###############################################################################
# 3D tensor input tests (batch_size, seq_len, hidden_size)
###############################################################################


@pytest.mark.parametrize("batch_size", [1, 4, 19])
@pytest.mark.parametrize("seq_len", [1, 7, 32])
@pytest.mark.parametrize("hidden_size", [111, 1024, 4096])
@pytest.mark.parametrize("dtype", [torch.float16])
@pytest.mark.parametrize("specify_out", [True, False])
def test_norm_3d(batch_size, seq_len, hidden_size, dtype, specify_out):
    x = torch.randn(batch_size, seq_len, hidden_size, device=device, dtype=dtype)
    w = torch.randn(hidden_size, device=device, dtype=dtype)

    y_ref = llama_rms_norm(x, w)
    if specify_out:
        y = torch.empty_like(x)
        sgl_kernel.rmsnorm(x, w, out=y)
    else:
        y = sgl_kernel.rmsnorm(x, w)

    torch.testing.assert_close(y_ref, y, rtol=1e-3, atol=1e-3)


@pytest.mark.parametrize("batch_size", [1, 4, 19])
@pytest.mark.parametrize("seq_len", [1, 7, 32])
@pytest.mark.parametrize("hidden_size", [111, 1024, 4096])
@pytest.mark.parametrize("dtype", [torch.float16])
def test_fused_add_rmsnorm_3d(batch_size, seq_len, hidden_size, dtype):
    eps = 1e-6

    x = torch.randn(batch_size, seq_len, hidden_size, dtype=dtype, device=device)
    residual = torch.randn_like(x)
    weight = torch.randn(hidden_size, dtype=dtype, device=device)

    x_native, residual_native = fused_add_rms_norm(
        x.clone(), residual.clone(), weight, eps
    )

    x_fused = x.clone()
    residual_fused = residual.clone()
    sgl_kernel.fused_add_rmsnorm(x_fused, residual_fused, weight, eps)

    torch.testing.assert_close(x_fused, x_native, rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(residual_fused, residual_native, rtol=1e-3, atol=1e-3)


@pytest.mark.parametrize("batch_size", [1, 3])
@pytest.mark.parametrize("seq_len", [1, 7])
@pytest.mark.parametrize("num_groups", [2, 4])
@pytest.mark.parametrize("hidden_size", [1024, 2048, 8192])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_fused_add_rmsnorm_4d(batch_size, seq_len, num_groups, hidden_size, dtype):
    eps = 1e-6

    x = torch.randn(
        batch_size, seq_len, num_groups, hidden_size, dtype=dtype, device=device
    )
    residual = torch.randn_like(x)
    weight = torch.randn(hidden_size, dtype=dtype, device=device)

    x_native, residual_native = fused_add_rms_norm(
        x.clone(), residual.clone(), weight, eps
    )

    x_fused = x.clone()
    residual_fused = residual.clone()
    sgl_kernel.fused_add_rmsnorm(x_fused, residual_fused, weight, eps)

    torch.testing.assert_close(x_fused, x_native, **norm_tolerances(dtype))
    torch.testing.assert_close(
        residual_fused, residual_native, **norm_tolerances(dtype)
    )


@pytest.mark.parametrize("batch_size", [1, 4, 19])
@pytest.mark.parametrize("seq_len", [1, 7, 32])
# hidden_size=1 exercises the "other dim == 1" shape (excluding the leading
# batch dim) that bypasses the flattenable fast-path check but still yields
# a correct result.
@pytest.mark.parametrize("hidden_size", [1, 111, 1024, 4096])
@pytest.mark.parametrize("dtype", [torch.float16])
@pytest.mark.parametrize("specify_out", [True, False])
def test_gemma_norm_3d(batch_size, seq_len, hidden_size, dtype, specify_out):
    x = torch.randn(batch_size, seq_len, hidden_size, device=device, dtype=dtype)
    w = torch.randn(hidden_size, device=device, dtype=dtype)

    y_ref = gemma_rms_norm(x, w)
    if specify_out:
        y = torch.empty_like(x)
        sgl_kernel.gemma_rmsnorm(x, w, out=y)
    else:
        y = sgl_kernel.gemma_rmsnorm(x, w)

    torch.testing.assert_close(y_ref, y, rtol=1e-3, atol=1e-3)


@pytest.mark.parametrize("batch_size", [1, 4, 19])
@pytest.mark.parametrize("seq_len", [1, 7, 32])
@pytest.mark.parametrize("hidden_size", [111, 1024, 4096])
@pytest.mark.parametrize("dtype", [torch.float16])
def test_gemma_fused_add_rmsnorm_3d(batch_size, seq_len, hidden_size, dtype):
    eps = 1e-6

    x = torch.randn(batch_size, seq_len, hidden_size, dtype=dtype, device=device)
    residual = torch.randn_like(x)
    weight = torch.randn(hidden_size, dtype=dtype, device=device)

    x_native, residual_native = gemma_fused_add_rms_norm(
        x.clone(), residual.clone(), weight, eps
    )

    x_fused = x.clone()
    residual_fused = residual.clone()
    sgl_kernel.gemma_fused_add_rmsnorm(x_fused, residual_fused, weight, eps)

    torch.testing.assert_close(x_fused, x_native, rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(residual_fused, residual_native, rtol=1e-3, atol=1e-3)


###############################################################################
# Non-contiguous 3D tensor tests (sliced last-dim, flattenable leading dims)
###############################################################################


def _make_non_contiguous_3d(batch_size, seq_len, hidden_size, dtype, extra=64):
    """Create a last-dim-contiguous but not fully contiguous 3D tensor by
    slicing a larger tensor along the last dimension."""
    full = torch.randn(
        batch_size, seq_len, hidden_size + extra, device=device, dtype=dtype
    )
    view = full[
        :, :, :hidden_size
    ]  # stride = (seq_len*(hidden_size+extra), hidden_size+extra, 1)
    assert view.stride(-1) == 1
    assert view.stride(-2) == hidden_size + extra
    return view


@pytest.mark.parametrize("batch_size", [1, 4])
@pytest.mark.parametrize("seq_len", [1, 7])
@pytest.mark.parametrize("hidden_size", [512, 1024])
@pytest.mark.parametrize("dtype", [torch.float16])
@pytest.mark.parametrize("fused_add", [False, True])
def test_norm_3d_non_contiguous(batch_size, seq_len, hidden_size, dtype, fused_add):
    x_nc = _make_non_contiguous_3d(batch_size, seq_len, hidden_size, dtype)
    w = torch.randn(hidden_size, device=device, dtype=dtype)

    if fused_add:
        r_nc = _make_non_contiguous_3d(
            batch_size, seq_len, hidden_size, dtype, extra=128
        )
        x_ref, r_ref = fused_add_rms_norm(x_nc.clone(), r_nc.clone(), w, 1e-6)
        sgl_kernel.fused_add_rmsnorm(x_nc, r_nc, w, 1e-6)
        torch.testing.assert_close(x_nc, x_ref, rtol=1e-3, atol=1e-3)
        torch.testing.assert_close(r_nc, r_ref, rtol=1e-3, atol=1e-3)
    else:
        y_ref = llama_rms_norm(x_nc.clone(), w)
        y = sgl_kernel.rmsnorm(x_nc, w)
        torch.testing.assert_close(y_ref, y, rtol=1e-3, atol=1e-3)


@pytest.mark.parametrize("batch_size", [1, 4])
@pytest.mark.parametrize("seq_len", [1, 7])
@pytest.mark.parametrize("hidden_size", [512, 1024])
@pytest.mark.parametrize("dtype", [torch.float16])
@pytest.mark.parametrize("fused_add", [False, True])
def test_gemma_norm_3d_non_contiguous(
    batch_size, seq_len, hidden_size, dtype, fused_add
):
    x_nc = _make_non_contiguous_3d(batch_size, seq_len, hidden_size, dtype)
    w = torch.randn(hidden_size, device=device, dtype=dtype)

    if fused_add:
        r_nc = _make_non_contiguous_3d(
            batch_size, seq_len, hidden_size, dtype, extra=128
        )
        x_ref, r_ref = gemma_fused_add_rms_norm(x_nc.clone(), r_nc.clone(), w, 1e-6)
        sgl_kernel.gemma_fused_add_rmsnorm(x_nc, r_nc, w, 1e-6)
        torch.testing.assert_close(x_nc, x_ref, rtol=1e-3, atol=1e-3)
        torch.testing.assert_close(r_nc, r_ref, rtol=1e-3, atol=1e-3)
    else:
        y_ref = gemma_rms_norm(x_nc.clone(), w)
        y = sgl_kernel.gemma_rmsnorm(x_nc, w)
        torch.testing.assert_close(y_ref, y, rtol=1e-3, atol=1e-3)


###############################################################################
# Non-flattenable 3D tensor tests (QKV slice pattern: stride(0) != size(1)*stride(1))
###############################################################################


def _make_non_flattenable_3d(num_tokens, num_heads, head_dim, dtype, extra_heads=4):
    """Create a 3D tensor whose leading dimensions are NOT flattenable.

    This mimics the pattern where q is obtained by slicing a packed QKV
    buffer along dim-1 and then unflattening to (tokens, heads, head_dim).
    The resulting tensor has stride(0) = (num_heads + extra_heads) * head_dim,
    which differs from size(1) * stride(1) = num_heads * head_dim.

    Note: parametrizations should use num_tokens > 1 so the flattenability
    check (which short-circuits when size(0) == 1) is actually exercised.
    """
    assert num_tokens > 1, "use num_tokens > 1 to exercise the non-flattenable path"
    total_heads = num_heads + extra_heads
    full = torch.randn(num_tokens, total_heads * head_dim, device=device, dtype=dtype)
    # Slice the first num_heads*head_dim columns (non-contiguous in dim-0)
    q_flat = full[:, : num_heads * head_dim]
    # Unflatten to 3D – strides become (total_heads*head_dim, head_dim, 1)
    q_3d = q_flat.unflatten(-1, (num_heads, head_dim))
    assert q_3d.stride(0) == total_heads * head_dim
    assert q_3d.stride(0) != q_3d.size(1) * q_3d.stride(1)
    return q_3d


def test_gemma_norm_3d_non_flattenable_row_strides():
    x = _make_non_flattenable_3d(7, 4, 128, torch.float16)
    w = torch.randn(x.size(-1), device=device, dtype=x.dtype)

    assert x.size(1) > 1
    assert x.stride(1) != 0
    assert x.stride(0) != x.size(1) * x.stride(1)

    y = torch.empty_strided(x.shape, x.stride(), device=device, dtype=x.dtype)
    y_ref = gemma_rms_norm(x.clone(), w)
    sgl_kernel.gemma_rmsnorm(x, w, out=y)

    torch.testing.assert_close(y_ref, y, **norm_tolerances(x.dtype))


def test_gemma_norm_3d_non_flattenable_unaligned_row_strides():
    full = torch.randn(7, 8, 130, device=device, dtype=torch.float16)
    x = full[:, :4, :128]
    w = torch.randn(x.size(-1), device=device, dtype=x.dtype)

    assert x.stride(0) != x.size(1) * x.stride(1)
    assert x.size(-1) % 8 == 0
    assert x.stride(1) % 8 != 0

    y = torch.empty_strided(x.shape, x.stride(), device=device, dtype=x.dtype)
    y_ref = gemma_rms_norm(x.clone(), w)
    sgl_kernel.gemma_rmsnorm(x, w, out=y)

    torch.testing.assert_close(y_ref, y, **norm_tolerances(x.dtype))


@pytest.mark.parametrize("num_tokens", [7, 32])
@pytest.mark.parametrize("num_heads", [4, 8])
@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("dtype", [torch.float16])
@pytest.mark.parametrize("specify_out", [True, False])
def test_norm_3d_non_flattenable(num_tokens, num_heads, head_dim, dtype, specify_out):
    x = _make_non_flattenable_3d(num_tokens, num_heads, head_dim, dtype)
    w = torch.randn(head_dim, device=device, dtype=dtype)

    y_ref = llama_rms_norm(x.clone(), w)
    if specify_out:
        y = torch.empty_like(x)
        sgl_kernel.rmsnorm(x, w, out=y)
    else:
        y = sgl_kernel.rmsnorm(x, w)

    torch.testing.assert_close(y_ref, y, rtol=1e-3, atol=1e-3)


@pytest.mark.parametrize("num_tokens", [7, 32])
@pytest.mark.parametrize("num_heads", [4, 8])
@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("dtype", [torch.float16])
@pytest.mark.parametrize("specify_out", [True, False])
def test_gemma_norm_3d_non_flattenable(
    num_tokens, num_heads, head_dim, dtype, specify_out
):
    x = _make_non_flattenable_3d(num_tokens, num_heads, head_dim, dtype)
    w = torch.randn(head_dim, device=device, dtype=dtype)

    y_ref = gemma_rms_norm(x.clone(), w)
    if specify_out:
        y = torch.empty_like(x)
        sgl_kernel.gemma_rmsnorm(x, w, out=y)
    else:
        y = sgl_kernel.gemma_rmsnorm(x, w)

    torch.testing.assert_close(y_ref, y, rtol=1e-3, atol=1e-3)


###############################################################################
# 4D tensor tests for gemma_rmsnorm
###############################################################################


def _make_non_flattenable_4d(
    batch_size,
    num_tokens,
    num_heads,
    head_dim,
    dtype,
    break_d0_d1,
    extra_tokens=3,
    extra_heads=4,
):
    """Build a 4D tensor [batch, tokens, heads, head_dim] that is not flattenable:

      break_d0_d1=False  -> dim0 can be flattened
      break_d0_d1=True  -> fully independent; needs the full 3-level form

    break_d0_d1 allocates extra token rows and slices down to num_tokens, so
    stride(0) != size(1)*stride(1) (requires batch_size > 1, since dim0 of
    size 1 always folds regardless of stride).
    """
    if break_d0_d1:
        assert batch_size > 1, "batch_size must be > 1 to exercise an independent dim0"
        tokens_alloc = num_tokens + extra_tokens
    else:
        tokens_alloc = num_tokens

    full = torch.randn(
        batch_size,
        tokens_alloc,
        (num_heads + extra_heads) * head_dim,
        device=device,
        dtype=dtype,
    )
    x = full[:, :num_tokens, : num_heads * head_dim].unflatten(
        -1, (num_heads, head_dim)
    )

    if break_d0_d1:
        assert x.stride(0) != x.size(1) * x.stride(1)
    else:
        assert x.stride(0) == x.size(1) * x.stride(1)

    return x


@pytest.mark.parametrize("batch_size", [1, 3])
@pytest.mark.parametrize("num_tokens", [1, 7])
# num_heads=1 and head_dim=1 exercise the "other dim == 1" shapes (excluding
# the leading batch/token dims) that bypass the flattenable fast-path check
# but still yield a correct result.
@pytest.mark.parametrize("num_heads", [1, 4, 8])
@pytest.mark.parametrize("head_dim", [1, 64, 128])
@pytest.mark.parametrize("dtype", [torch.float16])
@pytest.mark.parametrize("specify_out", [True, False])
def test_gemma_norm_4d(batch_size, num_tokens, num_heads, head_dim, dtype, specify_out):
    x = torch.randn(
        batch_size, num_tokens, num_heads, head_dim, device=device, dtype=dtype
    )
    w = torch.randn(head_dim, device=device, dtype=dtype)

    y_ref = gemma_rms_norm(x, w)
    if specify_out:
        y = torch.empty_like(x)
        sgl_kernel.gemma_rmsnorm(x, w, out=y)
    else:
        y = sgl_kernel.gemma_rmsnorm(x, w)

    torch.testing.assert_close(y_ref, y, **norm_tolerances(dtype))


###############################################################################
# Non-contiguous 4D tensor tests (sliced last-dim, flattenable leading dims)
###############################################################################


def _make_non_contiguous_4d(
    batch_size, num_tokens, num_heads, head_dim, dtype, extra=64
):
    """Create a last-dim-non-contiguous 4D tensor [batch_size, tokens, heads, head_dim]
    by slicing a larger tensor along the last dimension."""
    full = torch.randn(
        batch_size, num_tokens, num_heads, head_dim + extra, device=device, dtype=dtype
    )
    view = full[..., :head_dim]
    assert view.stride(-1) == 1
    assert view.stride(-2) == head_dim + extra
    return view


@pytest.mark.parametrize("batch_size", [1, 3])
@pytest.mark.parametrize("num_tokens", [1, 7])
@pytest.mark.parametrize("num_heads", [4, 8])
@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("dtype", [torch.float16])
def test_gemma_norm_4d_non_contiguous(
    batch_size, num_tokens, num_heads, head_dim, dtype
):
    x_nc = _make_non_contiguous_4d(batch_size, num_tokens, num_heads, head_dim, dtype)
    w = torch.randn(head_dim, device=device, dtype=dtype)

    y_ref = gemma_rms_norm(x_nc.clone(), w)
    y = sgl_kernel.gemma_rmsnorm(x_nc, w)

    torch.testing.assert_close(y_ref, y, **norm_tolerances(dtype))


def test_gemma_norm_4d_non_flattenable_unaligned_row_strides():
    full = torch.randn(1, 7, 8, 130, device=device, dtype=torch.float16)
    x = full[:, :, :4, :128]
    w = torch.randn(x.size(-1), device=device, dtype=x.dtype)

    assert x.stride(-3) != x.size(-2) * x.stride(-2)
    assert x.size(-1) % 8 == 0
    assert x.stride(-2) % 8 != 0

    y = torch.empty_strided(x.shape, x.stride(), device=device, dtype=x.dtype)
    y_ref = gemma_rms_norm(x.clone(), w)
    sgl_kernel.gemma_rmsnorm(x, w, out=y)

    torch.testing.assert_close(y_ref, y, **norm_tolerances(x.dtype))


@pytest.mark.parametrize("break_d0_d1", [False, True])
@pytest.mark.parametrize("batch_size", [1, 3])
@pytest.mark.parametrize("num_tokens", [7, 32])
@pytest.mark.parametrize("num_heads", [4, 8])
@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("dtype", [torch.float16])
@pytest.mark.parametrize("specify_out", [True, False])
def test_gemma_norm_4d_non_flattenable(
    break_d0_d1,
    batch_size,
    num_tokens,
    num_heads,
    head_dim,
    dtype,
    specify_out,
):
    if break_d0_d1 and batch_size == 1:
        pytest.skip("break_d0_d1 requires batch_size > 1")

    x = _make_non_flattenable_4d(
        batch_size,
        num_tokens,
        num_heads,
        head_dim,
        dtype,
        break_d0_d1=break_d0_d1,
    )
    w = torch.randn(head_dim, device=device, dtype=dtype)

    y_ref = gemma_rms_norm(x.clone(), w)
    if specify_out:
        y = torch.empty_strided(x.shape, x.stride(), device=device, dtype=x.dtype)
        sgl_kernel.gemma_rmsnorm(x, w, out=y)
    else:
        y = sgl_kernel.gemma_rmsnorm(x, w)

    torch.testing.assert_close(y_ref, y, **norm_tolerances(dtype))


@pytest.mark.parametrize(
    "op_name,ref_fn",
    [
        ("fused_add_rmsnorm", fused_add_rms_norm),
        ("gemma_fused_add_rmsnorm", gemma_fused_add_rms_norm),
    ],
)
@pytest.mark.parametrize("pair_mode", ["both_non_flat", "flat_input", "flat_residual"])
def test_fused_add_norm_3d_non_flattenable(op_name, ref_fn, pair_mode):
    dtype = torch.float16
    x = _make_non_flattenable_3d(7, 4, 128, dtype, extra_heads=4)
    r = _make_non_flattenable_3d(7, 4, 128, dtype, extra_heads=2)
    if pair_mode == "flat_input":
        x = x.contiguous()
    elif pair_mode == "flat_residual":
        r = r.contiguous()
    w = torch.randn(128, device=device, dtype=dtype)

    x_ref, r_ref = ref_fn(x.clone(), r.clone(), w, 1e-6)
    getattr(sgl_kernel, op_name)(x, r, w, 1e-6)

    torch.testing.assert_close(x, x_ref, **norm_tolerances(dtype))
    torch.testing.assert_close(r, r_ref, **norm_tolerances(dtype))


@pytest.mark.parametrize(
    "op_name,ref_fn",
    [
        ("fused_add_rmsnorm", fused_add_rms_norm),
        ("gemma_fused_add_rmsnorm", gemma_fused_add_rms_norm),
    ],
)
@pytest.mark.parametrize("break_d0_d1", [False, True])
@pytest.mark.parametrize("pair_mode", ["both_non_flat", "flat_input", "flat_residual"])
def test_fused_add_norm_4d_non_flattenable(op_name, ref_fn, break_d0_d1, pair_mode):
    dtype = torch.float16
    x = _make_non_flattenable_4d(
        3, 7, 4, 128, dtype, break_d0_d1=break_d0_d1, extra_tokens=3, extra_heads=4
    )
    r = _make_non_flattenable_4d(
        3, 7, 4, 128, dtype, break_d0_d1=break_d0_d1, extra_tokens=2, extra_heads=2
    )
    if pair_mode == "flat_input":
        x = x.contiguous()
    elif pair_mode == "flat_residual":
        r = r.contiguous()
    w = torch.randn(128, device=device, dtype=dtype)

    x_ref, r_ref = ref_fn(x.clone(), r.clone(), w, 1e-6)
    getattr(sgl_kernel, op_name)(x, r, w, 1e-6)

    torch.testing.assert_close(x, x_ref, **norm_tolerances(dtype))
    torch.testing.assert_close(r, r_ref, **norm_tolerances(dtype))


###############################################################################
# Mixed input/weight dtype tests
###############################################################################


@pytest.mark.parametrize("batch_size", [1, 19])
@pytest.mark.parametrize("hidden_size", [512, 1024, 4096])
@pytest.mark.parametrize(
    "input_dtype,weight_dtype",
    [
        (torch.float16, torch.float32),
        (torch.bfloat16, torch.float32),
    ],
)
def test_norm_mixed_dtype(batch_size, hidden_size, input_dtype, weight_dtype):
    x = torch.randn(batch_size, hidden_size, device=device, dtype=input_dtype)
    w = torch.randn(hidden_size, device=device, dtype=weight_dtype)

    y_ref = llama_rms_norm(x, w)
    y = sgl_kernel.rmsnorm(x, w)

    tol = 1e-2 if input_dtype == torch.bfloat16 else 1e-3
    torch.testing.assert_close(y_ref, y, rtol=tol, atol=tol)


@pytest.mark.parametrize("batch_size", [1, 19])
@pytest.mark.parametrize("hidden_size", [512, 1024, 4096])
@pytest.mark.parametrize(
    "input_dtype,weight_dtype",
    [
        (torch.float16, torch.float32),
        (torch.bfloat16, torch.float32),
    ],
)
def test_fused_add_rmsnorm_mixed_dtype(
    batch_size, hidden_size, input_dtype, weight_dtype
):
    eps = 1e-6

    x = torch.randn(batch_size, hidden_size, dtype=input_dtype, device=device)
    residual = torch.randn_like(x)
    weight = torch.randn(hidden_size, dtype=weight_dtype, device=device)

    x_native, residual_native = fused_add_rms_norm(
        x.clone(), residual.clone(), weight, eps
    )

    x_fused = x.clone()
    residual_fused = residual.clone()
    sgl_kernel.fused_add_rmsnorm(x_fused, residual_fused, weight, eps)

    tol = 1e-2 if input_dtype == torch.bfloat16 else 1e-3
    torch.testing.assert_close(x_fused, x_native, rtol=tol, atol=tol)
    torch.testing.assert_close(residual_fused, residual_native, rtol=tol, atol=tol)


@pytest.mark.parametrize("batch_size", [1, 19])
@pytest.mark.parametrize("hidden_size", [512, 1024, 4096])
@pytest.mark.parametrize(
    "input_dtype,weight_dtype",
    [
        (torch.float16, torch.float32),
        (torch.bfloat16, torch.float32),
    ],
)
def test_gemma_norm_mixed_dtype(batch_size, hidden_size, input_dtype, weight_dtype):
    x = torch.randn(batch_size, hidden_size, device=device, dtype=input_dtype)
    w = torch.randn(hidden_size, device=device, dtype=weight_dtype)

    y_ref = gemma_rms_norm(x, w)
    y = sgl_kernel.gemma_rmsnorm(x, w)

    tol = 1e-2 if input_dtype == torch.bfloat16 else 1e-3
    torch.testing.assert_close(y_ref, y, rtol=tol, atol=tol)


@pytest.mark.parametrize("batch_size", [1, 19])
@pytest.mark.parametrize("hidden_size", [512, 1024, 4096])
@pytest.mark.parametrize(
    "input_dtype,weight_dtype",
    [
        (torch.float16, torch.float32),
        (torch.bfloat16, torch.float32),
    ],
)
def test_gemma_fused_add_rmsnorm_mixed_dtype(
    batch_size, hidden_size, input_dtype, weight_dtype
):
    eps = 1e-6

    x = torch.randn(batch_size, hidden_size, dtype=input_dtype, device=device)
    residual = torch.randn_like(x)
    weight = torch.randn(hidden_size, dtype=weight_dtype, device=device)

    x_native, residual_native = gemma_fused_add_rms_norm(
        x.clone(), residual.clone(), weight, eps
    )

    x_fused = x.clone()
    residual_fused = residual.clone()
    sgl_kernel.gemma_fused_add_rmsnorm(x_fused, residual_fused, weight, eps)

    tol = 1e-2 if input_dtype == torch.bfloat16 else 1e-3
    torch.testing.assert_close(x_fused, x_native, rtol=tol, atol=tol)
    torch.testing.assert_close(residual_fused, residual_native, rtol=tol, atol=tol)


@pytest.mark.parametrize(
    "op", ["rmsnorm", "fused_add_rmsnorm", "gemma_rmsnorm", "gemma_fused_add_rmsnorm"]
)
@pytest.mark.parametrize(
    "input_dtype,weight_dtype",
    [
        (torch.float16, torch.bfloat16),
        (torch.bfloat16, torch.float16),
        (torch.float32, torch.float16),
        (torch.float32, torch.bfloat16),
    ],
)
def test_norm_rejects_unsupported_weight_dtype(op, input_dtype, weight_dtype):
    x = torch.randn(2, 128, device=device, dtype=input_dtype)
    weight = torch.ones(128, device=device, dtype=weight_dtype)
    with pytest.raises(
        RuntimeError, match="weight dtype must match input dtype or be float32"
    ):
        if "fused_add" in op:
            getattr(sgl_kernel, op)(x, torch.zeros_like(x), weight)
        else:
            getattr(sgl_kernel, op)(x, weight)


@pytest.mark.parametrize(
    "op", ["rmsnorm", "fused_add_rmsnorm", "gemma_rmsnorm", "gemma_fused_add_rmsnorm"]
)
@pytest.mark.parametrize(
    "case",
    [
        "rank_1d",
        "rank_5d",
        "aux_shape_mismatch",
        "aux_dtype_mismatch",
        "x_non_contiguous_last_dim",
        "aux_non_contiguous_last_dim",
        "weight_wrong_shape",
        "weight_non_contiguous",
        "fp64_input",
    ],
)
def test_norm_rejects_invalid_inputs(op, case):
    x = torch.randn(2, 128, device=device, dtype=torch.bfloat16)
    aux = torch.randn(2, 128, device=device, dtype=torch.bfloat16)
    w = torch.randn(128, device=device, dtype=torch.bfloat16)

    if case == "rank_1d":
        x = torch.randn(128, device=device, dtype=torch.bfloat16)
        aux = torch.randn(128, device=device, dtype=torch.bfloat16)
    elif case == "rank_5d":
        x = torch.randn(1, 2, 2, 2, 128, device=device, dtype=torch.bfloat16)
        aux = torch.randn(1, 2, 2, 2, 128, device=device, dtype=torch.bfloat16)
    elif case == "aux_shape_mismatch":
        aux = torch.randn(2, 64, device=device, dtype=torch.bfloat16)
    elif case == "aux_dtype_mismatch":
        aux = torch.randn(2, 128, device=device, dtype=torch.float16)
    elif case == "x_non_contiguous_last_dim":
        x = torch.randn(2, 256, device=device, dtype=torch.bfloat16)[:, ::2]
    elif case == "aux_non_contiguous_last_dim":
        aux = torch.randn(2, 256, device=device, dtype=torch.bfloat16)[:, ::2]
    elif case == "weight_wrong_shape":
        w = torch.randn(64, device=device, dtype=torch.bfloat16)
    elif case == "weight_non_contiguous":
        w = torch.randn(256, device=device, dtype=torch.bfloat16)[::2]
    elif case == "fp64_input":
        x = x.double()
        aux = aux.double()
        w = w.double()

    with pytest.raises(RuntimeError):
        if "fused_add" in op:
            getattr(sgl_kernel, op)(x, aux, w)
        else:
            getattr(sgl_kernel, op)(x, w, out=aux)


@pytest.mark.skipif(device.type != "xpu", reason="XPU not available")
@pytest.mark.parametrize(
    "op", ["rmsnorm", "gemma_rmsnorm", "fused_add_rmsnorm", "gemma_fused_add_rmsnorm"]
)
@pytest.mark.parametrize("mode", ["cached_flat", "non_flattenable_3d", "uncached_wide"])
def test_norm_xpu_graph_capture_replay(op, mode):
    dtype = torch.bfloat16
    eps = 1e-6
    torch.manual_seed(0)

    if mode == "cached_flat":
        x = torch.randn(8, 1024, device=device, dtype=dtype)
        aux = torch.randn(8, 1024, device=device, dtype=dtype)
        hidden = 1024
    elif mode == "non_flattenable_3d":
        x = _make_non_flattenable_3d(4, 3, 128, dtype, extra_heads=2)
        aux = _make_non_flattenable_3d(4, 3, 128, dtype, extra_heads=4)
        hidden = 128
    else:
        # > kMaxNormCachedIters * max_wg * vec = 4 * 512 * 8 = 16384 -> uncached path
        x = torch.randn(4, 24576, device=device, dtype=dtype)
        aux = torch.randn(4, 24576, device=device, dtype=dtype)
        hidden = 24576

    w = torch.randn(hidden, device=device, dtype=dtype)

    def run_op(x_in, aux_in):
        if "fused_add" in op:
            getattr(sgl_kernel, op)(x_in, aux_in, w, eps)
        else:
            getattr(sgl_kernel, op)(x_in, w, eps, out=aux_in)

    # Warm up before graph capture
    run_op(x.clone(), aux.clone())
    torch.xpu.synchronize()

    graph = torch.xpu.XPUGraph()
    with torch.xpu.graph(graph):
        run_op(x, aux)

    for scale in (0.7, 1.3):
        new_x = torch.randn(x.shape, device=device, dtype=dtype) * scale
        new_aux = torch.randn(aux.shape, device=device, dtype=dtype) * scale
        x.copy_(new_x)
        aux.copy_(new_aux)

        ref_x = x.clone()
        ref_aux = aux.clone()
        if op == "rmsnorm":
            ref_aux = llama_rms_norm(ref_x, w, eps)
        elif op == "gemma_rmsnorm":
            ref_aux = gemma_rms_norm(ref_x, w, eps)
        elif op == "fused_add_rmsnorm":
            ref_x, ref_aux = fused_add_rms_norm(ref_x, ref_aux, w, eps)
        else:
            ref_x, ref_aux = gemma_fused_add_rms_norm(ref_x, ref_aux, w, eps)

        graph.replay()
        torch.xpu.synchronize()

        if "fused_add" in op:
            torch.testing.assert_close(x, ref_x, **norm_tolerances(dtype))
        torch.testing.assert_close(aux, ref_aux, **norm_tolerances(dtype))


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize(
    "op", ["rmsnorm", "gemma_rmsnorm", "fused_add_rmsnorm", "gemma_fused_add_rmsnorm"]
)
@pytest.mark.parametrize("w_offset", [1, 2, 4])
def test_norm_mixed_dtype_weight_alignment(dtype, op, w_offset):
    # w_offset=4 floats (16B) exercises VEC=8 input + split 16B float4 weight loads;
    # w_offset=1,2 (4B/8B) exercise the VEC=1 scalar fallback.
    torch.manual_seed(0)
    m, n = 4, 256
    eps = 1e-6
    x = torch.randn(m, n, device=device, dtype=dtype)
    aux = torch.randn(m, n, device=device, dtype=dtype)
    w_buf = torch.randn(n + 8, device=device, dtype=torch.float32)
    w = w_buf[w_offset : w_offset + n]

    ref_x = x.clone()
    ref_aux = aux.clone()
    if op == "rmsnorm":
        ref_aux = llama_rms_norm(ref_x, w, eps)
        getattr(sgl_kernel, op)(x, w, eps, out=aux)
    elif op == "gemma_rmsnorm":
        ref_aux = gemma_rms_norm(ref_x, w, eps)
        getattr(sgl_kernel, op)(x, w, eps, out=aux)
    elif op == "fused_add_rmsnorm":
        ref_x, ref_aux = fused_add_rms_norm(ref_x, ref_aux, w, eps)
        getattr(sgl_kernel, op)(x, aux, w, eps)
        torch.testing.assert_close(x, ref_x, **norm_tolerances(dtype))
    else:
        ref_x, ref_aux = gemma_fused_add_rms_norm(ref_x, ref_aux, w, eps)
        getattr(sgl_kernel, op)(x, aux, w, eps)
        torch.testing.assert_close(x, ref_x, **norm_tolerances(dtype))
    torch.testing.assert_close(aux, ref_aux, **norm_tolerances(dtype))


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize(
    "batch_size, hidden_size, group_size",
    [
        (1, 10240, 2560),  # Qwen3.8 PLE: 4 groups of 2560
        (7, 10240, 2560),
        (64, 10240, 2560),
        (1001, 10240, 2560),
        (5, 2048, 2048),  # single group == plain Gemma RMSNorm
        (5, 4096, 512),
        (3, 1024, 8),  # smallest supported group
        (3, 48, 24),  # work-group smaller than one sub-group of vectors
        (3, 16384, 8192),  # multiple vectors per thread
        (2, 32768, 16384),  # largest supported group
    ],
)
@pytest.mark.parametrize("specify_out", [True, False])
def test_grouped_gemma_rmsnorm(batch_size, hidden_size, group_size, dtype, specify_out):
    torch.manual_seed(0)
    x = torch.randn(batch_size, hidden_size).to(device).to(dtype)
    w = torch.randn(hidden_size).to(device).to(dtype)

    y_ref = grouped_gemma_rms_norm(x, w, group_size)
    if specify_out:
        y = torch.empty_like(x)
        sgl_kernel.grouped_gemma_rmsnorm(x, w, group_size, out=y)
    else:
        y = sgl_kernel.grouped_gemma_rmsnorm(x, w, group_size)

    torch.testing.assert_close(y_ref, y, **norm_tolerances(dtype))


def test_grouped_gemma_rmsnorm_matches_per_group_gemma_rmsnorm():
    torch.manual_seed(0)
    x = torch.randn(37, 4 * 2560).to(device).to(torch.bfloat16)
    w = torch.randn(4 * 2560).to(device).to(torch.bfloat16)
    expected = torch.cat(
        [
            sgl_kernel.gemma_rmsnorm(
                x[:, g * 2560 : (g + 1) * 2560].contiguous(),
                w[g * 2560 : (g + 1) * 2560].contiguous(),
            )
            for g in range(4)
        ],
        dim=-1,
    )
    y = sgl_kernel.grouped_gemma_rmsnorm(x, w, 2560)
    torch.testing.assert_close(y, expected, **norm_tolerances(torch.bfloat16))


@pytest.mark.parametrize(
    "shape", [(0, 10240), (10240,), (2, 3, 10240), (2, 3, 4, 10240)]
)
def test_grouped_gemma_rmsnorm_nd_and_empty(shape):
    torch.manual_seed(0)
    x = torch.randn(*shape).to(device).to(torch.bfloat16)
    w = torch.randn(shape[-1]).to(device).to(torch.bfloat16)
    y = sgl_kernel.grouped_gemma_rmsnorm(x, w, 2560)
    assert y.shape == x.shape
    torch.testing.assert_close(
        y, grouped_gemma_rms_norm(x, w, 2560), **norm_tolerances(torch.bfloat16)
    )


def test_grouped_gemma_rmsnorm_in_place():
    torch.manual_seed(0)
    x = torch.randn(9, 10240).to(device).to(torch.bfloat16)
    w = torch.randn(10240).to(device).to(torch.bfloat16)
    expected = grouped_gemma_rms_norm(x, w, 2560)
    y = sgl_kernel.grouped_gemma_rmsnorm(x, w, 2560, out=x)
    assert y.data_ptr() == x.data_ptr()
    torch.testing.assert_close(x, expected, **norm_tolerances(torch.bfloat16))


def test_grouped_gemma_rmsnorm_rejects_partial_input_overlap():
    base = torch.randn(24).to(device).to(torch.float16)
    w = torch.randn(8).to(device).to(torch.float16)
    with pytest.raises(RuntimeError, match="single memory location"):
        sgl_kernel.grouped_gemma_rmsnorm(
            base[:16].view(2, 8), w, 8, out=base[8:].view(2, 8)
        )


def test_grouped_gemma_rmsnorm_rejects_weight_overlap():
    base = torch.randn(24).to(device).to(torch.float16)
    x = torch.randn(2, 8).to(device).to(torch.float16)
    with pytest.raises(RuntimeError, match="single memory location"):
        sgl_kernel.grouped_gemma_rmsnorm(x, base[8:16], 8, out=base[:16].view(2, 8))


def test_grouped_gemma_rmsnorm_max_group_boundary():
    max_group = 16384  # MAX_ITERS * MAX_WG_SIZE * VEC
    for group_size, should_pass in ((max_group, True), (max_group + 8, False)):
        x = torch.randn(1, group_size).to(device).to(torch.bfloat16)
        w = torch.randn(group_size).to(device).to(torch.bfloat16)
        if should_pass:
            sgl_kernel.grouped_gemma_rmsnorm(x, w, group_size)
        else:
            with pytest.raises(RuntimeError, match="too large"):
                sgl_kernel.grouped_gemma_rmsnorm(x, w, group_size)


def test_grouped_gemma_rmsnorm_small_values_and_eps():
    x = (torch.randn(8, 3 * 512) * 1e-4).to(device).to(torch.float16)
    w = torch.randn(3 * 512).to(device).to(torch.float16)
    for eps in (1e-6, 1e-2):
        y = sgl_kernel.grouped_gemma_rmsnorm(x, w, 512, eps)
        torch.testing.assert_close(
            y,
            grouped_gemma_rms_norm(x, w, 512, eps),
            **norm_tolerances(torch.float16),
        )


@pytest.mark.parametrize(
    "case",
    [
        "hidden_not_divisible",
        "group_not_multiple_of_8",
        "float32",
        "weight_dtype_mismatch",
        "weight_wrong_size",
        "non_contiguous_input",
        "group_too_large",
        "output_wrong_shape",
        "output_non_contiguous",
        "misaligned_input",
    ],
)
def test_grouped_gemma_rmsnorm_rejects_invalid(case):
    torch.manual_seed(0)
    dtype = torch.bfloat16
    x = torch.randn(4, 1024).to(device).to(dtype)
    w = torch.randn(1024).to(device).to(dtype)
    group_size = 256
    if case == "hidden_not_divisible":
        group_size = 384
    elif case == "group_not_multiple_of_8":
        group_size = 4
    elif case == "float32":
        x, w = x.float(), w.float()
    elif case == "weight_dtype_mismatch":
        w = w.to(torch.float16)
    elif case == "weight_wrong_size":
        w = w[:512]
    elif case == "non_contiguous_input":
        x = torch.randn(1024, 4).to(device).to(dtype).t()
    elif case == "group_too_large":
        x = torch.randn(1, 65536 * 2).to(device).to(dtype)
        w = torch.randn(65536 * 2).to(device).to(dtype)
        group_size = 65536 * 2
    out = None
    if case == "output_wrong_shape":
        out = torch.empty(4, 512).to(device).to(dtype)
    elif case == "output_non_contiguous":
        out = torch.empty(1024, 4).to(device).to(dtype).t()
    elif case == "misaligned_input":
        x = (
            torch.randn(4 * 1024 + 8)
            .to(device)
            .to(dtype)[1 : 1 + 4 * 1024]
            .view(4, 1024)
        )
    with pytest.raises(RuntimeError):
        sgl_kernel.grouped_gemma_rmsnorm(x, w, group_size, out=out)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
