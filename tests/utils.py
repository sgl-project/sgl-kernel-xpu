import functools

import pytest
import torch

FP8_E4M3_MAX = float(torch.finfo(torch.float8_e4m3fn).max)
HEAD_DIM = 128  # kernel contracts q_input/q_fp8 as [B, H, 128]
ROPE_DIM = 64  # kernel contracts rope_cache as [max_pos, 64]
NOPE_DIM = HEAD_DIM - ROPE_DIM


def get_device():
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.xpu.is_available():
        device = torch.device("xpu")
    else:
        device = torch.device("cpu")
    return device


@functools.lru_cache(maxsize=1)
def is_xe2_device() -> bool:
    if not torch.xpu.is_available():
        return False
    from sgl_kernel.utils import is_xe2_arch

    return is_xe2_arch()


@functools.lru_cache(maxsize=1)
def is_xe3_device() -> bool:
    if not torch.xpu.is_available():
        return False
    from sgl_kernel.utils import is_xe3_arch

    return is_xe3_arch()


# Marks tests whose shapes are large enough to risk OOM on smaller-memory
# devices; they only run on CRI (Xe3). Keep small shapes in the regular tests so
# they run on every device.
cri_only_large_shapes = pytest.mark.skipif(
    not is_xe3_device(), reason="large shapes only run on CRI (Xe3)"
)


def get_reference_device():
    """Reference device for eager PyTorch baselines."""
    return get_device() if is_xe2_device() else torch.device("cpu")


precision = {
    torch.bfloat16: 1e-2,
    torch.float16: 1e-3,
    torch.float32: 1e-5,
}


# torch 2.16 eager no longer computes the norm references bit for bit as torch <= 2.15 did; the kernels still
# reproduce the old results (bisected on torch XPU nightlies, unchanged across GPU drivers):
#  - F.rms_norm / nn.RMSNorm (aten._fused_rms_norm): intel/torch-xpu-ops #5721 raised the LayerNorm vec_size of
#    2-byte types from 4 to 8, so the FP32 sum of squares is added in a new order (nightly 2026-11-05).
#  - FP32 torch.rsqrt on some small tensors (e.g. 512..3071 elements) is up to 1.5 ulp off instead of < 1 ulp
#    since torch's XPU build moved to oneAPI 2026.2 (nightly 2026-11-18); it moves the autocast FP32 norm's rstd.
# Major/minor ints, not TorchVersion: PEP 440 orders 2.16 nightlies/RCs before "2.16".
EAGER_NORM_ORDER_REPRODUCED = tuple(
    int(p) for p in torch.__version__.split(".")[:2]
) < (2, 16)

# Both causes leave mean and rstd in FP32 and move rstd by 1-2 FP32 ulps. That only changes which way a BF16 rounding
# goes when the value sits next to a tie: each later BF16 rounding (x * rstd, * weight, * scale) can end one BF16
# step (<= 2^-7 of the value) away, so a product chain is within 3 * 2^-7 relative.
NORM_ROUNDING_RTOL = 3 * 2.0**-7
# After an add (+ shift, + residual, the RoPE rotation) such a step belongs to an addend, not to the possibly
# cancelled sum, so bound it by the row's largest value instead: 2 * 2^-7 of max |expected| along the last dim.
NORM_ADD_ROW_TOL = 2 * 2.0**-7


def assert_matches_eager_norm(actual, expected, *, after_add=False, equal_nan=False):
    """Bit-exact where the kernel reproduces eager's norm (torch < 2.16), else the rounding bounds above.

    after_add: the compared value is a sum taken after the norm (see NORM_ADD_ROW_TOL).
    """
    if EAGER_NORM_ORDER_REPRODUCED:
        torch.testing.assert_close(
            actual, expected, rtol=0, atol=0, equal_nan=equal_nan
        )
    elif not after_add:
        torch.testing.assert_close(
            actual, expected, rtol=NORM_ROUNDING_RTOL, atol=0, equal_nan=equal_nan
        )
    else:
        assert actual.shape == expected.shape and actual.dtype == expected.dtype
        a, e = actual.float(), expected.float()
        finite = torch.isfinite(a) & torch.isfinite(e)
        same_special = (a == e) | (equal_nan & a.isnan() & e.isnan())
        row_max = torch.where(finite, e.abs(), 0).amax(dim=-1, keepdim=True)
        err = torch.where(finite, (a - e).abs(), 0)
        bad = (err > NORM_ADD_ROW_TOL * row_max) | (~finite & ~same_special)
        if bool(bad.any()):
            worst = (
                (err / row_max.clamp(min=torch.finfo(torch.float32).tiny)).max().item()
            )
            raise AssertionError(
                f"{int(bad.sum())} of {bad.numel()} elements differ by more than "
                f"{NORM_ADD_ROW_TOL} x row max |expected| (worst {worst:.4g} x row max)"
            )
