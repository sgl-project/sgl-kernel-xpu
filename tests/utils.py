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
#    2-byte types from 4 to 8, so the sum of squares is added in a new order (nightly 2026-11-05).
#  - fp32 torch.rsqrt on some small tensors (e.g. 512..3071 elements) is up to 1.5 ulp off instead of < 1 ulp
#    since torch's XPU build moved to oneAPI 2026.2 (nightly 2026-11-18); it moves the autocast FP32 norm's rstd.
# Either way rstd moves by about one BF16 step in rare rows and the following BF16 roundings add up to 4 steps
# (2^-5), the bound test_rmsnorm_scale_gate.py documents for other summation orders.
EAGER_NORM_ORDER_REPRODUCED = torch.__version__ < "2.16"
NORM_REORDER_TOLERANCE = 4 * 2.0**-7


def assert_matches_eager_norm(actual, expected, equal_nan=False):
    """Bit-exact where the kernel reproduces eager's summation order, else the reorder bound."""
    if EAGER_NORM_ORDER_REPRODUCED:
        torch.testing.assert_close(
            actual, expected, rtol=0, atol=0, equal_nan=equal_nan
        )
    else:
        torch.testing.assert_close(
            actual,
            expected,
            rtol=NORM_REORDER_TOLERANCE,
            atol=NORM_REORDER_TOLERANCE,
            equal_nan=equal_nan,
        )
