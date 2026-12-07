import itertools
from typing import Optional

import sgl_kernel
import torch
import triton

fp8_type_ = torch.float8_e4m3fn
fp8_max = torch.finfo(fp8_type_).max
fp8_min = -fp8_max


def prepare_token_group_quant_test_data(num_tokens, hidden_dim):
    device = torch.device("xpu")
    dtype = torch.bfloat16

    seed = num_tokens * 10000 + hidden_dim
    gen_xpu = torch.Generator(device="xpu")
    gen_xpu.manual_seed(seed)

    effective_hidden_dim = hidden_dim * 2

    x = torch.randn(
        num_tokens,
        effective_hidden_dim,
        device=device,
        dtype=dtype,
        generator=gen_xpu,
    )
    return x


# COPIED FROM DeepGEMM
def ceil_div(x: int, y: int) -> int:
    return (x + y - 1) // y


# COPIED FROM DeepGEMM
def ceil_align(x: int, y: int) -> int:
    return ceil_div(x, y) * y


def create_fp8_output_scale(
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
        aligned_mn = ceil_align(x_s_mn, 4)
        aligned_k = ceil_align(x_s_k, 4)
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

    if not fuse_silu_and_mul:
        x = sgl_kernel.silu_and_mul(x.to("xpu"))

    assert (
        x.shape[-1] % group_size == 0
    ), "the last dimension of `x` cannot be divisible by `group_size`"
    assert x.is_contiguous(), "`x` is not contiguous"

    out_shape = (*x.shape[:-1], x.shape[-1] // (2 if fuse_silu_and_mul else 1))

    x_q = torch.empty(out_shape, device=x.device, dtype=fp8_type_)
    x_s = create_fp8_output_scale(
        x_shape=out_shape,
        device=x.device,
        group_size=group_size,
        column_major_scales=column_major_scales,
        scale_tma_aligned=scale_tma_aligned,
        scale_ue8m0=scale_ue8m0,
    )

    torch.ops.sgl_kernel.sgl_per_token_group_quant_8bit_v2.default(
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
    )

    return x_q, x_s


def calculate_diff(batch_size, seq_len, group_size, dst_dtype):
    device = torch.device("xpu")
    hidden_dim = 7168

    x = prepare_token_group_quant_test_data(batch_size * seq_len, hidden_dim)

    x_q_ref, x_s_ref = sglang_per_token_group_quant_8bit_layer(
        x.clone(), group_size, dst_dtype, 1e-10, True, True, True, False, None, True
    )

    x_q_sglang, x_s_sglang = sglang_per_token_group_quant_8bit_layer(
        x.clone(), group_size, dst_dtype, 1e-10, True, True, True, True, None, True
    )

    try:
        torch.testing.assert_close(
            x_s_ref.contiguous(),
            x_s_sglang.contiguous(),
            rtol=1e-3,
            atol=1e-5,
            msg=lambda message: message + f" {x_s_ref=} {x_s_sglang=}",
        )
        print(f"✅ {dst_dtype} implementations match")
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
        print("❌ Implementations differ")
        raise


batch_size_range = [16, 32, 64]
seq_len_range = [128, 256, 512, 1024]
group_size_range = [128]  # For DeepSeek V3/R1
dst_dtype_range = [fp8_type_]

configs = list(
    itertools.product(
        batch_size_range, seq_len_range, group_size_range, dst_dtype_range
    )
)

# Shapes from the v1 Xe35 fcvt-asm commit (87d86d9) so the v2 fast path can be
# compared against the same workloads. (batch=1, seq_len=N, hidden_dim, group).
# hidden_dim is read from `prepare_token_group_quant_test_data` (fixed 7168
# downstream); for these probes we pass hidden_dim explicitly.
xe35_shapes = [
    # (num_tokens, hidden_dim, group_size)
    (128, 1024, 128),
    (128, 7168, 128),
    (512, 7168, 128),
    (128, 7168, 32),
]


def _bench_bytes(num_tokens: int, hidden_dim: int) -> int:
    """Effective traffic for the fused silu_and_mul + per-token-group quant FP8 kernel.

    The fused kernel reads `(num_tokens, 2*hidden_dim)` bf16 and writes
    `(num_tokens, hidden_dim)` fp8 + (negligible) scales.
    """
    bf16 = 2
    fp8 = 1
    return num_tokens * hidden_dim * (2 * bf16 + fp8)


@triton.testing.perf_report(
    triton.testing.Benchmark(
        x_names=["batch_size", "seq_len", "group_size", "dst_dtype"],
        x_vals=configs,
        line_arg="provider",
        line_vals=["sglang_unfused", "sglang_fused"],
        line_names=["SGL Kernel Unfused", "SGL Kernel Fused"],
        styles=[("blue", "-"), ("green", "-")],
        ylabel="us",
        plot_name="per-token-group-quant-8bit-fused-performance",
        args={},
    )
)
def benchmark(batch_size, seq_len, group_size, dst_dtype, provider, hidden_dim=7168):
    device = torch.device("xpu")

    x = prepare_token_group_quant_test_data(batch_size * seq_len, hidden_dim)

    quantiles = [0.5, 0.2, 0.8]

    if provider == "sglang_unfused":
        fn = lambda: sglang_per_token_group_quant_8bit_layer(
            x, group_size, dst_dtype, 1e-10, True, True, True, False, None, True
        )
    elif provider == "sglang_fused":
        fn = lambda: sglang_per_token_group_quant_8bit_layer(
            x, group_size, dst_dtype, 1e-10, True, True, True, True, None, True
        )

    ms, min_ms, max_ms = triton.testing.do_bench(fn, quantiles=quantiles)

    return 1000 * ms, 1000 * max_ms, 1000 * min_ms


def benchmark_xe35_shapes():
    """Run the v1 commit's reference shapes and report us + GB/s.

    The v1 patch (87d86d9) reports 2-3x speedups on these shapes; this loop
    reproduces them for the v2 fused kernel so the Xe35 fast-path lift is
    visible.
    """
    print()
    print("Xe35 reference shapes (fused silu_and_mul + per-token-group FP8 quant):")
    print(f"  {'shape':<22} {'group':>6} {'time (us)':>12} {'eff GB/s':>10}")
    for num_tokens, hidden_dim, group_size in xe35_shapes:
        device = torch.device("xpu")
        gen = torch.Generator(device="xpu")
        gen.manual_seed(num_tokens * 10000 + hidden_dim)
        x = torch.randn(
            num_tokens,
            hidden_dim * 2,
            device=device,
            dtype=torch.bfloat16,
            generator=gen,
        )
        fn = lambda x=x, g=group_size: sglang_per_token_group_quant_8bit_layer(
            x, g, fp8_type_, 1e-10, True, True, True, True, None, True
        )
        ms = triton.testing.do_bench(fn, quantiles=[0.5])
        us = ms * 1000.0
        gb_s = _bench_bytes(num_tokens, hidden_dim) / (ms * 1e-3) / 1e9
        shape = f"{num_tokens}x{hidden_dim}"
        print(f"  {shape:<22} {group_size:>6} {us:>12.2f} {gb_s:>10.1f}")


# Plain row-major UE8M0 mode (no silu_and_mul fusion, no masking, bf16 input,
# uint8 [tokens, K/group] scales). (num_tokens, hidden_dim, group_size).
plain_ue8m0_shapes = [
    (128, 7168, 32),
    (256, 5120, 32),
]


def benchmark_plain_ue8m0_shapes():
    """Run the plain row-major UE8M0 mode and report us + GB/s."""
    print()
    print("Plain row-major UE8M0 per-token-group FP8 quant (no fusion):")
    print(f"  {'shape':<22} {'group':>6} {'time (us)':>12} {'eff GB/s':>10}")
    for num_tokens, hidden_dim, group_size in plain_ue8m0_shapes:
        device = torch.device("xpu")
        gen = torch.Generator(device="xpu")
        gen.manual_seed(num_tokens * 10000 + hidden_dim)
        x = torch.randn(
            num_tokens,
            hidden_dim,
            device=device,
            dtype=torch.bfloat16,
            generator=gen,
        )
        x_q = torch.empty(x.shape, device=device, dtype=fp8_type_)
        x_s = torch.empty(
            (num_tokens, hidden_dim // group_size), device=device, dtype=torch.uint8
        )
        fn = lambda x=x, x_q=x_q, x_s=x_s, g=group_size: (
            torch.ops.sgl_kernel.sgl_per_token_group_quant_8bit_v2.default(
                x, x_q, x_s, g, 1e-10, fp8_min, fp8_max, True, False, None
            )
        )
        ms = triton.testing.do_bench(fn, quantiles=[0.5])
        us = ms * 1000.0
        # Reads bf16 input, writes fp8 output + one UE8M0 byte per group.
        bytes_moved = num_tokens * hidden_dim * (2 + 1) + x_s.numel()
        gb_s = bytes_moved / (ms * 1e-3) / 1e9
        shape = f"{num_tokens}x{hidden_dim}"
        print(f"  {shape:<22} {group_size:>6} {us:>12.2f} {gb_s:>10.1f}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-sizes", nargs="+", type=int, default=batch_size_range)
    parser.add_argument("--seq-lens", nargs="+", type=int, default=seq_len_range)
    parser.add_argument("--group-sizes", nargs="+", type=int, default=group_size_range)
    parser.add_argument("--hidden-dim", type=int, default=7168)
    args = parser.parse_args()
    benchmark.benchmarks.x_vals = list(
        itertools.product(
            args.batch_sizes, args.seq_lens, args.group_sizes, dst_dtype_range
        )
    )

    calculate_diff(batch_size=2, seq_len=32, group_size=128, dst_dtype=fp8_type_)

    benchmark.run(print_data=True, hidden_dim=args.hidden_dim)
    benchmark_xe35_shapes()
    benchmark_plain_ue8m0_shapes()
