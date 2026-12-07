import itertools
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pytest
import torch

_is_hip = False
fp8_type_ = torch.float8_e4m3fnuz if _is_hip else torch.float8_e4m3fn
fp8_dtype = fp8_type_
fp8_max = torch.finfo(fp8_dtype).max
fp8_min = -fp8_max


enable_sgl_per_token_group_quant_8bit = True
import sgl_kernel


def create_per_token_group_quant_test_data(num_tokens, hidden_dim, num_ranks, flags):
    device = torch.device("xpu")
    dtype = torch.bfloat16

    seed = num_tokens * 10000 + hidden_dim
    gen_cpu = torch.Generator(device="cpu")
    gen_cpu.manual_seed(seed)
    gen_xpu = torch.Generator(device="xpu")
    gen_xpu.manual_seed(seed)

    if flags["fuse_silu_and_mul"]:
        effective_hidden_dim = hidden_dim * 2
    else:
        effective_hidden_dim = hidden_dim
    del hidden_dim

    if (masked_layout_mode := flags["masked_layout_mode"]) is not None:
        num_max_dispatch_tokens_per_rank = 768
        num_global_experts = 288
        num_local_experts, remainder = divmod(num_global_experts, num_ranks)
        assert remainder == 0

        # mimic DeepEP low_latency_dispatch output
        x = torch.randn(
            num_local_experts,
            num_max_dispatch_tokens_per_rank * num_ranks,
            effective_hidden_dim,
            device=device,
            dtype=dtype,
            generator=gen_xpu,
        )

        if masked_layout_mode == "balanced":
            masked_m = _compute_balanced_split(num_tokens, num_local_experts)
        elif masked_layout_mode == "imbalanced":
            masked_m = _compute_imbalanced_split(
                num_tokens, num_local_experts, gen_cpu=gen_cpu
            )
        elif masked_layout_mode == "extreme":
            masked_m = torch.tensor(
                [num_tokens] + [0] * (num_local_experts - 1), dtype=torch.int
            )
        else:
            raise NotImplementedError
        print(f"{masked_layout_mode=} {masked_m=} {x.shape=}")

        masked_m = masked_m.to(device)

        return x, masked_m
    else:
        x = torch.randn(
            num_tokens,
            effective_hidden_dim,
            device=device,
            dtype=dtype,
            generator=gen_xpu,
        )
        x[torch.randn(x.shape, device=device, generator=gen_xpu) < 0.001] *= 10
        return x, None


# COPIED FROM DeepGEMM
def ceil_div(x: int, y: int) -> int:
    return (x + y - 1) // y


# COPIED FROM DeepGEMM
def align(x: int, y: int) -> int:
    return ceil_div(x, y) * y


def ceil_to_ue8m0(x: torch.Tensor) -> torch.Tensor:
    """Round scale to nearest power of 2 for UE8M0 format."""
    exp_s = torch.ceil(torch.log2(x.abs().clamp(min=1e-10)))
    y_s_quant = (exp_s.to(torch.int32) + 127).to(torch.int32)
    scale = torch.pow(2.0, torch.ceil(torch.log2(x.abs().clamp(min=1e-10))))
    return y_s_quant, scale
    # return torch.pow(2.0, torch.ceil(torch.log2(x.abs().clamp(min=1e-10))))


def create_per_token_group_quant_fp8_output_scale(
    x_shape,
    device,
    group_size,
    column_major_scales: bool,
    scale_tma_aligned: bool,
    scale_ue8m0: bool,
):
    if scale_ue8m0:
        assert column_major_scales and scale_tma_aligned
        *x_batch, x_q_mn, x_q_k = x_shape
        x_s_mn, x_s_k = x_q_mn, x_q_k // 128
        aligned_mn = align(x_s_mn, 4)
        aligned_k = align(x_s_k, 4)
        # TODO(FIXME): Fix cuda kernel and recover here to empty.
        return torch.empty(
            (*x_batch, aligned_k // 4, aligned_mn),
            device=device,
            dtype=torch.int,
        ).transpose(-1, -2)[..., :x_s_mn, :]
    elif column_major_scales:
        if scale_tma_aligned:
            # TODO extract "align" function
            # aligned to 4 * sizeof(float)
            aligned_size = (x_shape[-2] + 3) // 4 * 4
            return torch.empty(
                x_shape[:-2] + (x_shape[-1] // group_size, aligned_size),
                device=device,
                dtype=torch.float32,
            ).transpose(-1, -2)[: x_shape[-2], :]
        else:
            # Column-major interleaved pattern:
            # Create tensor with transposed strides to trigger column-major mode
            # Shape (num_tokens, num_groups) but stride(tokens) < stride(groups)
            # This allows the kernel to fill in interleaved order:
            #   Logical view: [[t0_g0, t1_g0, t0_g1], [t1_g1, t0_g2, t1_g2]]
            # The kernel detects column-major via: stride(-2) < stride(-1)
            return torch.empty(
                (x_shape[-1] // group_size,) + x_shape[:-1],
                device=device,
                dtype=torch.float32,
            ).permute(-1, -2)
    else:
        return torch.empty(
            x_shape[:-1] + (x_shape[-1] // group_size,),
            device=device,
            dtype=torch.float32,
        )


def sgl_per_token_group_quant_8bit_kernel(
    input: torch.Tensor,
    output_q: torch.Tensor,
    output_s: torch.Tensor,
    group_size: int,
    eps: float,
    fp8_min: float,
    fp8_max: float,
    scale_ue8m0: bool = False,
    fuse_silu_and_mul: bool = False,
    masked_m: Optional[torch.Tensor] = None,
    enable_v2: Optional[bool] = None,
) -> None:
    if enable_v2 is None:
        from sglang.srt.utils import get_bool_env_var

        enable_v2 = get_bool_env_var("SGLANG_PER_TOKEN_GROUP_QUANT_8BIT_V2")

    if enable_v2:
        return torch.ops.sgl_kernel.sgl_per_token_group_quant_8bit_v2.default(
            input,
            output_q,
            output_s,
            group_size,
            eps,
            fp8_min,
            fp8_max,
            scale_ue8m0,
            fuse_silu_and_mul,
            masked_m,
        )

    assert not fuse_silu_and_mul, "only v2 support fuse_silu_and_mul"
    assert masked_m is None, "only v2 support masked_m"
    torch.ops.sgl_kernel.sgl_per_token_group_quant_8bit.default(
        input, output_q, output_s, group_size, eps, fp8_min, fp8_max, scale_ue8m0
    )


# For legacy usage
sgl_per_token_group_quant_fp8_kernel = sgl_per_token_group_quant_8bit_kernel
sgl_per_token_group_quant_int8_kernel = sgl_per_token_group_quant_8bit_kernel


def sglang_per_token_group_quant_int8_layer(
    x: torch.Tensor,
    group_size: int,
    eps: float = 1e-10,
    dtype: torch.dtype = torch.int8,
    enable_v2: Optional[bool] = None,
):
    assert (
        x.shape[-1] % group_size == 0
    ), "the last dimension of `x` cannot be divisible by `group_size`"
    assert x.is_contiguous(), "`x` is not contiguous"

    iinfo = torch.iinfo(dtype)
    int8_max = iinfo.max
    int8_min = iinfo.min

    x_q = torch.empty_like(x, device=x.device, dtype=dtype)
    x_s = torch.empty(
        x.shape[:-1] + (x.shape[-1] // group_size,),
        device=x.device,
        dtype=torch.float32,
    )

    # Temporary
    if enable_sgl_per_token_group_quant_8bit:
        sgl_per_token_group_quant_8bit_kernel(
            x, x_q, x_s, group_size, eps, int8_min, int8_max, enable_v2=enable_v2
        )
    else:
        assert not enable_v2
        sgl_per_token_group_quant_int8_kernel(
            x, x_q, x_s, group_size, eps, int8_min, int8_max
        )

    return x_q, x_s


def sglang_per_token_group_quant_fp8_layer(
    x: torch.Tensor,
    group_size: int,
    eps: float = 1e-10,
    column_major_scales: bool = False,
    scale_tma_aligned: bool = False,
    scale_ue8m0: bool = False,
    fuse_silu_and_mul: bool = False,
    masked_m: Optional[torch.Tensor] = None,
    enable_v2: Optional[bool] = None,
):
    assert (
        x.shape[-1] % group_size == 0
    ), "the last dimension of `x` cannot be divisible by `group_size`"
    assert x.is_contiguous(), "`x` is not contiguous"

    out_shape = (*x.shape[:-1], x.shape[-1] // (2 if fuse_silu_and_mul else 1))

    x_q = torch.empty(out_shape, device=x.device, dtype=fp8_dtype)
    x_s = create_per_token_group_quant_fp8_output_scale(
        x_shape=out_shape,
        device=x.device,
        group_size=group_size,
        column_major_scales=column_major_scales,
        scale_tma_aligned=scale_tma_aligned,
        scale_ue8m0=scale_ue8m0,
    )

    if x.shape[0] > 0:
        # Temporary
        if enable_sgl_per_token_group_quant_8bit:
            sgl_per_token_group_quant_8bit_kernel(
                x,
                x_q,
                x_s,
                group_size,
                eps,
                fp8_min,
                fp8_max,
                scale_ue8m0,
                fuse_silu_and_mul,
                masked_m,
                enable_v2=enable_v2,
            )
        else:
            assert not enable_v2
            sgl_per_token_group_quant_fp8_kernel(
                x, x_q, x_s, group_size, eps, fp8_min, fp8_max, scale_ue8m0
            )

    return x_q, x_s


# TODO maybe unify int8 and fp8 code later
def sglang_per_token_group_quant_8bit_layer(
    x: torch.Tensor,
    group_size: int,
    dst_dtype: torch.dtype,
    eps: float = 1e-10,
    column_major_scales: bool = False,
    scale_tma_aligned: bool = False,
    scale_ue8m0: bool = False,
    fuse_silu_and_mul: bool = False,
    masked_m: Optional[torch.Tensor] = None,
    enable_v2: Optional[bool] = None,
):

    if dst_dtype == torch.int8:
        assert not column_major_scales
        assert not scale_tma_aligned
        assert not fuse_silu_and_mul
        assert masked_m is None
        return sglang_per_token_group_quant_int8_layer(
            x=x,
            group_size=group_size,
            eps=eps,
            dtype=dst_dtype,
            enable_v2=enable_v2,
        )

    return sglang_per_token_group_quant_fp8_layer(
        x=x,
        group_size=group_size,
        eps=eps,
        column_major_scales=column_major_scales,
        scale_tma_aligned=scale_tma_aligned,
        scale_ue8m0=scale_ue8m0,
        fuse_silu_and_mul=fuse_silu_and_mul,
        masked_m=masked_m,
        enable_v2=enable_v2,
    )


configs = list(
    itertools.product(
        [1, 4, 16, 64, 127, 128, 512, 1024, 4096, 8192],  # num_tokens
        # hidden_dim
        [128, 256, 384, 512, 1024, 1536, 1664, 2048, 4096, 5120, 7168, 8192, 16384],
        [16, 32, 64, 128],  # group_size
        [None],  # num_ranks
        [fp8_type_, torch.int8],  # dtype
        [
            dict(
                column_major_scales=False,
                scale_tma_aligned=False,
                scale_ue8m0=False,
                fuse_silu_and_mul=False,
                masked_layout_mode=None,
            ),
            dict(
                column_major_scales=True,
                scale_tma_aligned=False,
                scale_ue8m0=False,
                fuse_silu_and_mul=False,
                masked_layout_mode=None,
            ),
            dict(
                column_major_scales=True,
                scale_tma_aligned=True,
                scale_ue8m0=False,
                fuse_silu_and_mul=False,
                masked_layout_mode=None,
            ),
            dict(
                column_major_scales=True,
                scale_tma_aligned=True,
                scale_ue8m0=True,
                fuse_silu_and_mul=False,
                masked_layout_mode=None,
            ),
        ],
    )
) + list(
    itertools.product(
        [1, 4, 1 * 8, 4 * 8, 64 * 8, 256 * 8, 768 * 8],
        # TODO support more
        [2048],
        [128],
        [8, 16, 32, 48],
        [fp8_type_],
        [
            dict(
                column_major_scales=True,
                scale_tma_aligned=True,
                scale_ue8m0=True,
                fuse_silu_and_mul=True,
                masked_layout_mode=None,
            ),
            # masked layput disabled used in case of EP
            # dict(
            #     column_major_scales=True,
            #     scale_tma_aligned=True,
            #     scale_ue8m0=True,
            #     fuse_silu_and_mul=True,
            #     masked_layout_mode="balanced",
            # ),
            # dict(
            #     column_major_scales=True,
            #     scale_tma_aligned=True,
            #     scale_ue8m0=True,
            #     fuse_silu_and_mul=True,
            #     masked_layout_mode="imbalanced",
            # ),
            # dict(
            #     column_major_scales=True,
            #     scale_tma_aligned=True,
            #     scale_ue8m0=True,
            #     fuse_silu_and_mul=True,
            #     masked_layout_mode="extreme",
            # ),
        ],
    )
)


# Stable IDs for parametrized configs: dtype/flags are indexed by their position
# in a canonical list rather than by their row index in `configs` (which is what
# pytest does by default when values have no clean repr, giving names like
# `dst_dtype760`/`flags760`).
_DST_DTYPE_ORDER = [fp8_type_, torch.int8]
_FLAG_DICT_ORDER: list[dict] = []


def _flag_index(f: dict) -> int:
    for i, existing in enumerate(_FLAG_DICT_ORDER):
        if f == existing:
            return i
    _FLAG_DICT_ORDER.append(f)
    return len(_FLAG_DICT_ORDER) - 1


def _config_id(config) -> str:
    num_tokens, hidden_dim, group_size, num_ranks, dst_dtype, flags = config
    return (
        f"{num_tokens}-{hidden_dim}-{group_size}-{num_ranks}"
        f"-dst_dtype{_DST_DTYPE_ORDER.index(dst_dtype)}"
        f"-flags{_flag_index(flags)}"
    )


_config_ids = [_config_id(c) for c in configs]


# Pure PyTorch reference implementations
def per_token_group_quant_fp8_ref(
    x: torch.Tensor,
    group_size: int = 128,
    eps: float = 1e-10,
    scale_ue8m0: bool = False,
    fuse_silu_mul: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """PyTorch reference for per-token group FP8 quantization."""
    assert x.dim() == 2 and x.size(1) % group_size == 0
    num_tokens, hidden_dim = x.shape
    if fuse_silu_mul:
        assert hidden_dim % 2 == 0, "hidden_dim must be even for fused silu_mul"
        half = hidden_dim // 2
        x_primary = x[:, :half]
        x_secondary = x[:, half:]

        # reshape into groups
        x_primary = x_primary.view(num_tokens, -1, group_size)
        x_secondary = x_secondary.view(num_tokens, -1, group_size)

        # --- fused op (matches CUDA) ---
        x_view = torch.nn.functional.silu(x_primary) * x_secondary
    else:
        x_view = x.view(num_tokens, -1, group_size)
    x_amax = x_view.abs().float().amax(dim=2).clamp(min=eps)
    scales = x_amax / 448.0  # FP8 E4M3 max
    quant_scales = scales

    if scale_ue8m0:
        quant_scales, scales = ceil_to_ue8m0(scales)

    x_quantized = (x_view / scales.unsqueeze(2)).to(torch.float8_e4m3fn)
    # return x_quantized.view(num_tokens, hidden_dim), quant_scales
    if fuse_silu_mul:
        return x_quantized.reshape(num_tokens, -1), quant_scales
    else:
        return x_quantized.view(num_tokens, hidden_dim), quant_scales


def per_token_group_quant_fp8_ref_xxx(
    x: torch.Tensor,
    group_size: int = 128,
    eps: float = 1e-10,
    scale_ue8m0: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """PyTorch reference for per-token group FP8 quantization."""
    assert x.dim() == 2 and x.size(1) % group_size == 0
    num_tokens, hidden_dim = x.shape
    x_view = x.view(num_tokens, -1, group_size)
    x_amax = x_view.abs().float().amax(dim=2).clamp(min=eps)
    scales = x_amax / 448.0  # FP8 E4M3 max
    quant_scales = scales

    if scale_ue8m0:
        quant_scales, scales = ceil_to_ue8m0(scales)

    x_quantized = (x_view / scales.unsqueeze(2)).to(torch.float8_e4m3fn)
    return x_quantized.view(num_tokens, hidden_dim), quant_scales


def per_token_group_quant_int8_ref(
    x: torch.Tensor, group_size: int = 128, eps: float = 1e-10
) -> Tuple[torch.Tensor, torch.Tensor]:
    """PyTorch reference for per-token group INT8 quantization."""
    assert x.dim() == 2 and x.size(1) % group_size == 0
    num_tokens, hidden_dim = x.shape
    x_view = x.view(num_tokens, -1, group_size)
    x_amax = x_view.abs().float().amax(dim=2).clamp(min=eps)
    scales = x_amax / 127.0  # INT8 max
    x_scaled = (x_view / scales.unsqueeze(2)).clamp(-127.0, 127.0)
    x_quantized = x_scaled.to(torch.int8)
    return x_quantized.view(num_tokens, hidden_dim), scales


def sglang_per_token_group_quant_fp8_layer_ref(
    x: torch.Tensor,
    group_size: int,
    eps: float = 1e-10,
    column_major_scales: bool = False,
    scale_tma_aligned: bool = False,
    scale_ue8m0: bool = False,
    fuse_silu_and_mul: bool = False,
    masked_m: Optional[torch.Tensor] = None,
    enable_v2: Optional[bool] = None,
):
    assert (
        x.shape[-1] % group_size == 0
    ), "the last dimension of `x` cannot be divisible by `group_size`"
    assert x.is_contiguous(), "`x` is not contiguous"

    out_shape = (*x.shape[:-1], x.shape[-1] // (2 if fuse_silu_and_mul else 1))

    x_q = torch.empty(out_shape, device=x.device, dtype=fp8_dtype)
    x_s = create_per_token_group_quant_fp8_output_scale(
        x_shape=out_shape,
        device=x.device,
        group_size=group_size,
        column_major_scales=column_major_scales,
        scale_tma_aligned=scale_tma_aligned,
        scale_ue8m0=scale_ue8m0,
    )

    if x.shape[0] > 0:
        # Temporary
        if enable_sgl_per_token_group_quant_8bit:
            x_q, x_s = per_token_group_quant_fp8_ref(
                x, group_size, eps, scale_ue8m0, fuse_silu_and_mul
            )
        else:
            # assert not enable_v2
            x_q, x_s = per_token_group_quant_fp8_ref(x, group_size, eps, scale_ue8m0)

    return x_q, x_s


def sglang_per_token_group_quant_int8_layer_ref(
    x: torch.Tensor,
    group_size: int,
    eps: float = 1e-10,
    dtype: torch.dtype = torch.int8,
    enable_v2: Optional[bool] = None,
):
    assert (
        x.shape[-1] % group_size == 0
    ), "the last dimension of `x` cannot be divisible by `group_size`"
    assert x.is_contiguous(), "`x` is not contiguous"

    iinfo = torch.iinfo(dtype)
    int8_max = iinfo.max
    int8_min = iinfo.min

    x_q = torch.empty_like(x, device=x.device, dtype=dtype)
    x_s = torch.empty(
        x.shape[:-1] + (x.shape[-1] // group_size,),
        device=x.device,
        dtype=torch.float32,
    )

    # Temporary
    if enable_sgl_per_token_group_quant_8bit:
        # sgl_per_token_group_quant_8bit(
        #     x, x_q, x_s, group_size, eps, int8_min, int8_max, enable_v2=enable_v2
        # )
        x_q, x_s = per_token_group_quant_int8_ref(x, group_size, eps)
    else:
        assert not enable_v2
        # sgl_per_token_group_quant_int8(x, x_q, x_s, group_size, eps, int8_min, int8_max)
        x_q, x_s = per_token_group_quant_int8_ref(x, group_size, eps)

    return x_q, x_s


def per_token_group_quant_8bit_ref(
    x: torch.Tensor,
    group_size: int,
    dst_dtype: torch.dtype,
    eps: float = 1e-10,
    column_major_scales: bool = False,
    scale_tma_aligned: bool = False,
    scale_ue8m0: bool = False,
    fuse_silu_and_mul: bool = False,
    masked_m: Optional[torch.Tensor] = None,
    enable_v2: Optional[bool] = None,
):

    if dst_dtype == torch.int8:
        assert not column_major_scales
        assert not scale_tma_aligned
        assert not fuse_silu_and_mul
        assert masked_m is None
        return sglang_per_token_group_quant_int8_layer_ref(
            x=x,
            group_size=group_size,
            eps=eps,
            dtype=dst_dtype,
            enable_v2=enable_v2,
        )

    return sglang_per_token_group_quant_fp8_layer_ref(
        x=x,
        group_size=group_size,
        eps=eps,
        column_major_scales=column_major_scales,
        scale_tma_aligned=scale_tma_aligned,
        scale_ue8m0=scale_ue8m0,
        fuse_silu_and_mul=fuse_silu_and_mul,
        masked_m=masked_m,
        enable_v2=enable_v2,
    )


def assert_all_close_or_tiny_diff(a: torch.Tensor, b: torch.Tensor):
    assert (a.shape == b.shape) and (
        a.dtype == b.dtype
    ), f"{a.shape=} {b.shape=} {a.dtype=} {b.dtype=}"
    numel = a.numel()

    if a.dtype == torch.float8_e4m3fn:
        a_u8 = a.view(torch.uint8)
        b_u8 = b.view(torch.uint8)
        diff_u8 = (a_u8.to(torch.int16) - b_u8.to(torch.int16)).abs()

        count_diff_sign = ((a_u8 >= 0) & (b_u8 < 0)).sum().item()
        count_tiny_diff = (diff_u8 == 1).sum().item()
        count_large_diff = (diff_u8 >= 2).sum().item()
    elif a.dtype == torch.int8:
        diff = (a.to(torch.int16) - a.to(torch.int16)).abs()
        count_diff_sign = ((a >= 0) & (b < 0)).sum().item()
        count_tiny_diff = (diff == 1).sum().item()
        count_large_diff = (diff >= 2).sum().item()
    else:
        raise NotImplementedError

    assert (
        (count_diff_sign == 0)
        and (count_large_diff == 0)
        and (
            (count_tiny_diff / numel < 0.005)
            or ((count_tiny_diff / numel < 0.04) and (numel <= 4096))
        )
    ), f"{count_diff_sign=} {count_tiny_diff=} {count_large_diff=} {numel=} {a=} {b=}"


def unpack_match_ref(x_s_sglang: torch.Tensor, x_s_ref: torch.Tensor):
    """
    Universal unpack:
    - works for ANY shape
    - no stride/view issues
    - no assumption about number of packed values
    - extracts bytes via bit ops
    """

    # Case 1: already same shape → no unpack
    if x_s_sglang.shape == x_s_ref.shape:
        return x_s_sglang

    # flatten input
    x_flat = x_s_sglang.reshape(-1).to(torch.int32)

    T, K_packed = x_s_sglang.shape
    target_K = x_s_ref.shape[1]

    full_groups = target_K // 4
    remainder = target_K % 4

    if remainder:

        x = x_s_sglang.to(torch.int32)

        # extract bytes
        shifts = torch.tensor([0, 8, 16, 24], device=x.device, dtype=torch.int32)
        x_bytes = (x.unsqueeze(-1) >> shifts) & 0xFF  # [T, K_packed, 4]

        full_groups = target_K // 4
        remainder = target_K % 4

        # take full groups
        parts = []

        if full_groups > 0:
            full = x_bytes[:, :full_groups, :].reshape(T, full_groups * 4)
            parts.append(full)

        # take remainder from next packed element
        if remainder > 0:
            tail = x_bytes[:, full_groups, :remainder]
            parts.append(tail)

        # concatenate
        x_unpacked = torch.cat(parts, dim=1)

        return x_unpacked.to(torch.int32)

    # extract bytes (little-endian)
    pakced_shapes = (x_s_ref.shape[-1] / x_s_sglang.shape[-1]) * 8
    # shifts = torch.arange(0, 32, 8, device=x_flat.device, dtype=torch.int32)  # [0,8,16,24]
    shifts = torch.arange(
        0, pakced_shapes, 8, device=x_flat.device, dtype=torch.int32
    )  # [0,8,16,24]

    # shape: [N, 4]
    bytes_per_elem = (x_flat.unsqueeze(1) >> shifts) & 0xFF

    # flatten all bytes
    x_bytes = bytes_per_elem.reshape(-1)

    # take only required number of values
    needed = x_s_ref.numel()

    if x_bytes.numel() < needed:
        raise RuntimeError(
            f"Not enough unpacked values: got {x_bytes.numel()}, need {needed}"
        )

    x_unpacked = x_bytes[:needed]

    return x_unpacked.view_as(x_s_ref)


def process_scales(
    x_s: torch.Tensor,
    num_tokens: int,
    column_major_scales: bool,
    scale_ue8m0: bool,
    fuse_silu_and_mul: bool,
) -> torch.Tensor:

    T = num_tokens

    if scale_ue8m0:
        # FIX: ensure contiguous before reinterpret
        x_bytes = x_s.contiguous().reshape(-1).view(torch.uint8)

        x_bytes = x_bytes.view(T, -1, 4)

        if column_major_scales:
            # column-major unpack
            x_bytes = x_bytes.permute(1, 2, 0)  # [G/4, 4, T]
            x_unpacked = x_bytes.reshape(-1, T)  # [G, T]
            x_unpacked = x_unpacked.transpose(0, 1)
        else:
            # row-major unpack
            x_unpacked = x_bytes.reshape(T, -1)

        return x_unpacked.to(torch.int32)
    return x_s
    # Disable now if special handling needed will fix it later
    # else:
    #     if column_major_scales:
    #         return x_s.transpose(0, 1).contiguous().to(torch.int32)
    #     else:
    #         return x_s.to(torch.int32)


import torch.nn.functional as F


def pad_to_match(x, target_last_dim):
    pad_size = target_last_dim - x.shape[1]
    assert pad_size >= 0, "target must be >= current size"

    # pad on the right (last dimension)
    return F.pad(x, (0, pad_size), value=0)


@pytest.mark.parametrize(
    "num_tokens, hidden_dim, group_size, num_ranks, dst_dtype, flags",
    configs,
    ids=_config_ids,
)
def test_per_token_group_quant_with_column_major(
    num_tokens,
    hidden_dim,
    group_size,
    num_ranks,
    dst_dtype,
    flags,
):
    print(
        f"{num_tokens=} {hidden_dim=} {group_size=} {num_ranks=} {dst_dtype=} {flags=}"
    )

    if (flags["scale_ue8m0"] and (group_size != 128)) or (
        (dst_dtype == torch.int8) and flags["column_major_scales"]
    ):
        pytest.skip()
        return

    x, masked_m = create_per_token_group_quant_test_data(
        num_tokens=num_tokens, hidden_dim=hidden_dim, num_ranks=num_ranks, flags=flags
    )

    # print("hack data!!!")
    # x = torch.full_like(x, fill_value=100)

    execute_kwargs = dict(
        x=x,
        masked_m=masked_m,
        group_size=group_size,
        eps=1e-10,
        dst_dtype=dst_dtype,
        **{k: v for k, v in flags.items() if k not in ["masked_layout_mode"]},
    )

    def _postprocess(x_q, x_s):
        if masked_m is not None:
            print(f"Mask tokens after {masked_m} to be zero")
            for i in range(len(masked_m)):
                x_q[i, masked_m[i] :, :] = 0
                x_s[i, masked_m[i] :, :] = 0
        return x_q, x_s

    x_q_ref, x_s_ref = _postprocess(*per_token_group_quant_8bit_ref(**execute_kwargs))

    x_q_sglang, x_s_sglang_orig = _postprocess(
        *sglang_per_token_group_quant_8bit_layer(**execute_kwargs, enable_v2=True)
    )

    # unpack any unaligned bytes to match with Ref
    x_s_sglang = unpack_match_ref(x_s_sglang_orig, x_s_ref)

    # De-interleave column-major scales for comparison with reference
    # The kernel produces interleaved output: [[t0_g0, t1_g0, t0_g1], [t1_g1, t0_g2, t1_g2]]
    # But reference produces row-major: [[t0_g0, t0_g1, t0_g2], [t1_g0, t1_g1, t1_g2]]
    # Transform SGLang output to row-major for comparison
    if flags.get("column_major_scales", False) and masked_m is None:
        # Only de-interleave for non-masked layouts
        num_tokens_val, num_groups_val = x_s_sglang.shape
        # Flatten the interleaved output
        flat = x_s_sglang.contiguous().flatten()
        # Reshape to (num_groups, num_tokens) then transpose to (num_tokens, num_groups)
        x_s_sglang = flat.reshape(num_groups_val, num_tokens_val).T.contiguous()

    try:
        assert_all_close_or_tiny_diff(x_q_ref, x_q_sglang)
        torch.testing.assert_close(
            x_s_ref.contiguous(),
            x_s_sglang.contiguous(),
            rtol=1e-3,
            atol=1e-5,
            msg=lambda message: message + f" {x_s_ref=} {x_s_sglang=}",
        )
    except AssertionError:
        print(
            f"{x.shape=} {x_q_ref.shape=} {x_s_ref.shape=} {x_q_sglang.shape=} {x_s_sglang.shape=}"
        )
        print(f"{x=}")
        print(f"{masked_m=}")
        print(f"{x_q_ref=}")
        print(f"{x_s_ref=}")
        print(f"{x_q_sglang=}")
        print(f"{x_s_sglang=}")

        raise


@pytest.mark.parametrize(
    "num_tokens, hidden_dim, group_size",
    [
        (128, 1024, 128),
        (64, 512, 128),
        (32, 512, 64),
        (5, 2048, 128),
        (256, 2048, 128),
        (128, 1024, 32),
        (5, 2048, 32),
        (3, 160, 32),
        (256, 5120, 32),
    ],
)
def test_plain_row_major_ue8m0_v2(num_tokens, hidden_dim, group_size):
    """Plain row-major UE8M0 scale output for the v2 kernel.

    scale_ue8m0=True with a plain, contiguous [tokens, hidden/group] uint8
    scale tensor (row-major, non column-major, no fuse_silu_and_mul, no
    masked layout). The kernel writes one float8_e8m0fnu byte (exponent + 127)
    per block, the layout consumed directly by torch._scaled_mm BlockWise1x32,
    instead of the column-major uint32-packed layout used by the fused path.
    """
    device = torch.device("xpu")
    torch.manual_seed(0)
    x = torch.randn(num_tokens, hidden_dim, device=device, dtype=torch.bfloat16)

    num_groups = hidden_dim // group_size
    fp8_max_ = torch.finfo(fp8_dtype).max
    eps = 1e-10

    # row-major uint8 scale -> stride(-2) > stride(-1): non column-major path
    x_s = torch.empty((num_tokens, num_groups), device=device, dtype=torch.uint8)
    x_q = torch.empty((num_tokens, hidden_dim), device=device, dtype=fp8_dtype)

    torch.ops.sgl_kernel.sgl_per_token_group_quant_8bit_v2.default(
        x,
        x_q,
        x_s,
        group_size,
        eps,
        -fp8_max_,
        fp8_max_,
        True,  # scale_ue8m0
        False,  # fuse_silu_and_mul
        None,  # masked_m
    )

    assert x_s.shape == (num_tokens, num_groups)
    assert x_s.dtype == torch.uint8

    # Reference UE8M0 byte: exp = ceil(log2(max(amax / 448, 1e-10))); byte = exp + 127
    xv = x.cpu().view(num_tokens, num_groups, group_size).float()
    amax = xv.abs().amax(dim=2).clamp(min=eps)
    exp_s = torch.ceil(torch.log2((amax / fp8_max_).clamp(min=1e-10)))
    byte_ref = (exp_s.to(torch.int32) + 127).to(torch.uint8)
    torch.testing.assert_close(x_s.cpu(), byte_ref, rtol=0, atol=0)

    # Dequant round-trip sanity.
    scale = torch.pow(2.0, (x_s.cpu().to(torch.int32) - 127).float())
    x_dq = (
        x_q.cpu().view(num_tokens, num_groups, group_size).float() * scale.unsqueeze(2)
    ).view(num_tokens, hidden_dim)
    cos = F.cosine_similarity(x_dq.flatten(), x.cpu().float().flatten(), dim=0).item()
    assert cos >= 0.99, f"dequant cosine too low: {cos}"

    # Exact FP8 bytes: q = x * 2^-exp (exact for a power of two), clamped, rounded to e4m3.
    q_ref = (xv * torch.pow(2.0, -exp_s).unsqueeze(2)).clamp(-fp8_max_, fp8_max_)
    q_ref = q_ref.to(fp8_dtype).view(num_tokens, hidden_dim)
    torch.testing.assert_close(
        x_q.cpu().view(torch.uint8), q_ref.view(torch.uint8), rtol=0, atol=0
    )


def _quant_plain_ue8m0(x, x_q, group_size):
    fp8_max_ = torch.finfo(fp8_dtype).max
    x_s = torch.empty(
        (x.shape[0], x.shape[1] // group_size), device=x.device, dtype=torch.uint8
    )
    torch.ops.sgl_kernel.sgl_per_token_group_quant_8bit_v2.default(
        x, x_q, x_s, group_size, 1e-10, -fp8_max_, fp8_max_, True, False, None
    )
    return x_s


@pytest.mark.parametrize(
    "num_tokens, hidden_dim, group_size",
    [(3, 160, 32), (64, 7168, 32), (16, 1024, 128)],
)
# in_off 4 (8 bytes) keeps the input off the 16-byte grid; smaller input offsets are left out: the
# general kernel itself (before this change too) needs the input at least 8-byte aligned.
@pytest.mark.parametrize(
    "in_off, out_off", [(0, 1), (0, 2), (0, 4), (0, 15), (4, 0), (4, 7)]
)
def test_plain_row_major_ue8m0_v2_unaligned(
    num_tokens, hidden_dim, group_size, in_off, out_off
):
    """Contiguous input / output_q views with a storage offset (not 16-byte aligned) pass the
    input checks: the result must be byte-identical to the aligned call. in_off counts bf16
    elements (2 bytes), out_off fp8 bytes."""
    device = torch.device("xpu")
    torch.manual_seed(0)
    n = num_tokens * hidden_dim
    x = torch.randn(num_tokens, hidden_dim, device=device, dtype=torch.bfloat16)
    x_q = torch.empty((num_tokens, hidden_dim), device=device, dtype=fp8_dtype)
    x_s = _quant_plain_ue8m0(x, x_q, group_size)

    x_buf = torch.empty(n + 16, device=device, dtype=torch.bfloat16)
    x_u = x_buf[in_off : in_off + n].view(num_tokens, hidden_dim)
    x_u.copy_(x)
    q_buf = torch.zeros(n + 64, device=device, dtype=torch.uint8)
    q_u = q_buf[out_off : out_off + n].view(fp8_dtype).view(num_tokens, hidden_dim)
    assert x_u.is_contiguous() and q_u.is_contiguous()
    s_u = _quant_plain_ue8m0(x_u, q_u, group_size)

    torch.testing.assert_close(s_u.cpu(), x_s.cpu(), rtol=0, atol=0)
    torch.testing.assert_close(
        q_u.view(torch.uint8).cpu(), x_q.view(torch.uint8).cpu(), rtol=0, atol=0
    )
    # nothing written outside the view
    assert (
        int(q_buf[:out_off].count_nonzero()) == 0
        and int(q_buf[out_off + n :].count_nonzero()) == 0
    )


def _ref_plain_ue8m0(x, group_size=32):
    """FP32 reference: UE8M0 scale bytes [M, K/group] and FP8 bytes [M, K] for a bf16 [M, K] input."""
    fp8_max_ = torch.finfo(fp8_dtype).max
    xf = x.cpu().float().view(x.shape[0], -1, group_size)
    exp_s = torch.ceil(
        torch.log2(
            (xf.abs().amax(dim=2, keepdim=True).clamp(min=1e-10) / fp8_max_).clamp(
                min=1e-10
            )
        )
    )
    q = (
        (xf * torch.pow(2.0, -exp_s))
        .clamp(-fp8_max_, fp8_max_)
        .to(fp8_dtype)
        .view(x.shape)
    )
    return (exp_s.squeeze(2).to(torch.int32) + 127).to(torch.uint8), q.view(torch.uint8)


def test_plain_row_major_ue8m0_v2_boundaries():
    """Deterministic group-32 rows: zero / tiny / max-bf16 groups, scale at and next to a power of two,
    E4M3 rounding ties and underflow. Scales and FP8 bytes must equal the FP32 reference exactly.
    """
    t = [
        448.0,
        1.0625,
        1.1875,
        -1.0625,
        2**-9,
        2**-10,
        3 * 2**-10,
        2**-11,
        432.0,
        -432.0,
    ]
    rows = [
        [0.0],
        [9.2e-41, -1e-38],
        [3.3895e38, -3.3895e38, 1.0],
        t,
        [v * 2**-20 for v in t],
        [450.0, 1.0625],
    ]
    x = torch.zeros(len(rows), 32)
    for i, r in enumerate(rows):
        x[i, : len(r)] = torch.tensor(r)
    x = x.to(torch.bfloat16).to("xpu")
    x_q = torch.empty(x.shape, device="xpu", dtype=fp8_dtype)
    x_s = _quant_plain_ue8m0(x, x_q, 32)
    s_ref, q_ref = _ref_plain_ue8m0(x)
    torch.testing.assert_close(x_s.cpu(), s_ref, rtol=0, atol=0)
    torch.testing.assert_close(x_q.cpu().view(torch.uint8), q_ref, rtol=0, atol=0)


@pytest.mark.parametrize(
    "out_off", [0, 1]
)  # 0: group-per-item path, 1: unaligned output -> general kernel
def test_plain_row_major_ue8m0_v2_graph(out_off):
    """XPU graph capture/replay, new input values on every replay; bytes checked against the FP32 reference."""
    m, k = 64, 7168
    fp8_max_ = torch.finfo(fp8_dtype).max
    x = torch.randn(m, k, device="xpu", dtype=torch.bfloat16)
    q_buf = torch.zeros(m * k + 64, device="xpu", dtype=torch.uint8)
    x_q = q_buf[out_off : out_off + m * k].view(fp8_dtype).view(m, k)
    x_s = torch.empty((m, k // 32), device="xpu", dtype=torch.uint8)
    op = torch.ops.sgl_kernel.sgl_per_token_group_quant_8bit_v2.default

    def run():
        op(x, x_q, x_s, 32, 1e-10, -fp8_max_, fp8_max_, True, False, None)

    run()
    torch.xpu.synchronize()
    graph = torch.xpu.XPUGraph()
    with torch.xpu.graph(graph):
        run()
    for seed in (1, 2):
        torch.manual_seed(seed)
        x.copy_(torch.randn(m, k, device="xpu", dtype=torch.bfloat16) * 10.0**seed)
        q_buf.zero_()
        x_s.zero_()
        graph.replay()
        torch.xpu.synchronize()
        s_ref, q_ref = _ref_plain_ue8m0(x)
        torch.testing.assert_close(x_s.cpu(), s_ref, rtol=0, atol=0)
        torch.testing.assert_close(x_q.cpu().view(torch.uint8), q_ref, rtol=0, atol=0)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
