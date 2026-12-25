import argparse

import pandas as pd
import torch
import triton
from sgl_kernel import (
    causal_conv1d_fn_xpu,
    causal_conv1d_update_verify_xpu,
    causal_conv1d_update_xpu,
)


def _do_bench_us(fn):
    for _ in range(5):
        fn()
    torch.xpu.synchronize()
    ms = triton.testing.do_bench(fn, return_mode="median")
    return ms * 1e3


def bench_prefill(dims, dtypes, width=4, layout="token_major"):
    rows = []
    shapes = [
        (1, 128),
        (1, 1024),
        (1, 4096),
        (4, 1024),
        (4, 4096),
        (8, 1024),
    ]
    for dtype in dtypes:
        elem_bytes = torch.tensor([], dtype=dtype).element_size()
        for dim in dims:
            for batch, seqlen in shapes:
                total_tokens = batch * seqlen
                torch.manual_seed(0)
                if layout == "token_major":
                    # Physical [total_tokens, dim], viewed as [dim, total_tokens] (x_c_stride == 1).
                    x = torch.randn(
                        total_tokens, dim, device="xpu", dtype=dtype
                    ).transpose(0, 1)
                else:
                    # Physical [dim, total_tokens] (x_l_stride == 1).
                    x = torch.randn(dim, total_tokens, device="xpu", dtype=dtype)
                # Keep weight small so repeated in-place calls remain finite.
                weight = torch.randn(dim, width, device="xpu", dtype=dtype) * (
                    0.25 / width
                )
                bias = torch.randn(dim, device="xpu", dtype=dtype) * 0.01
                conv_states = torch.randn(
                    batch, dim, width - 1, device="xpu", dtype=dtype
                )
                query_start_loc = torch.arange(
                    0,
                    total_tokens + 1,
                    seqlen,
                    dtype=torch.int32,
                    device="xpu",
                )
                cache_indices = torch.arange(batch, dtype=torch.int32, device="xpu")
                has_initial_state = torch.ones(batch, dtype=torch.bool, device="xpu")

                def fn():
                    causal_conv1d_fn_xpu(
                        x,
                        weight,
                        bias,
                        conv_states,
                        query_start_loc,
                        cache_indices,
                        has_initial_state,
                        "silu",
                        -1,
                    )

                us = _do_bench_us(fn)
                total_bytes = (
                    2 * total_tokens * dim
                    + dim * width
                    + dim
                    + 2 * batch * dim * (width - 1)
                ) * elem_bytes
                bw = total_bytes / (us * 1e-6) / 1e9
                rows.append(
                    {
                        "op": f"prefill_{layout}",
                        "dtype": str(dtype).removeprefix("torch."),
                        "shape": f"b{batch}_s{seqlen}_d{dim}_k{width}",
                        "time_us": round(us, 2),
                        "bw_gbs": round(bw, 1),
                    }
                )
    return rows


def bench_decode(dims, dtypes, width=4):
    rows = []
    batches = [1, 4, 16, 64, 128]
    for dtype in dtypes:
        elem_bytes = torch.tensor([], dtype=dtype).element_size()
        for dim in dims:
            for state_layout in ["BDL", "BLD"]:
                for batch in batches:
                    torch.manual_seed(0)
                    x = torch.randn(batch, dim, device="xpu", dtype=dtype)
                    weight = torch.randn(dim, width, device="xpu", dtype=dtype) * (
                        0.25 / width
                    )
                    bias = torch.randn(dim, device="xpu", dtype=dtype) * 0.01
                    if state_layout == "BDL":
                        # SGLang default: [slots, dim, width-1] (l_stride == 1)
                        conv_state = torch.randn(
                            batch, dim, width - 1, device="xpu", dtype=dtype
                        )
                    else:
                        # Channel-contiguous: [slots, width-1, dim].transpose(1, 2) (c_stride == 1)
                        conv_state = torch.randn(
                            batch, width - 1, dim, device="xpu", dtype=dtype
                        ).transpose(1, 2)
                    conv_state_indices = torch.arange(
                        batch, dtype=torch.int32, device="xpu"
                    )

                    def fn():
                        causal_conv1d_update_xpu(
                            x,
                            conv_state,
                            weight,
                            bias,
                            "silu",
                            None,
                            conv_state_indices,
                            -1,
                        )

                    us = _do_bench_us(fn)
                    total_bytes = (
                        2 * batch * dim * width + dim * (width + 1)
                    ) * elem_bytes
                    bw = total_bytes / (us * 1e-6) / 1e9
                    rows.append(
                        {
                            "op": f"decode_{state_layout}",
                            "dtype": str(dtype).removeprefix("torch."),
                            "shape": f"b{batch}_d{dim}_k{width}",
                            "time_us": round(us, 2),
                            "bw_gbs": round(bw, 1),
                        }
                    )
    return rows


def bench_verify(dims, dtypes, width=4):
    rows = []
    shapes = [
        (1, 4),
        (4, 4),
        (16, 4),
        (16, 8),
        (64, 4),
    ]
    for dtype in dtypes:
        elem_bytes = torch.tensor([], dtype=dtype).element_size()
        for dim in dims:
            for batch, steps in shapes:
                torch.manual_seed(0)
                x = torch.randn(batch, steps, dim, device="xpu", dtype=dtype).transpose(
                    1, 2
                )
                conv_state = torch.randn(
                    batch, dim, width - 1, device="xpu", dtype=dtype
                )
                weight = torch.randn(dim, width, device="xpu", dtype=dtype) * (
                    0.25 / width
                )
                bias = torch.randn(dim, device="xpu", dtype=dtype) * 0.01
                cache_indices = torch.arange(batch, dtype=torch.int32, device="xpu")
                inter_indices = torch.arange(batch, dtype=torch.int32, device="xpu")
                inter_window = torch.empty(
                    batch, steps, dim, width - 1, device="xpu", dtype=dtype
                )

                # Binary tree encoding
                next_token = torch.full((batch, steps), -1, dtype=torch.int32)
                next_sibling = torch.full((batch, steps), -1, dtype=torch.int32)
                for t in range(steps):
                    c0, c1 = 2 * t + 1, 2 * t + 2
                    if c0 < steps:
                        next_token[:, t] = c0
                    if c1 < steps:
                        next_sibling[:, c0] = c1
                next_token = next_token.to("xpu")
                next_sibling = next_sibling.to("xpu")
                parent_token = torch.empty_like(next_token)

                def fn_tree():
                    causal_conv1d_update_verify_xpu(
                        x,
                        conv_state,
                        weight,
                        inter_window,
                        inter_indices,
                        next_token,
                        next_sibling,
                        parent_token,
                        bias=bias,
                        activation="silu",
                        cache_indices=cache_indices,
                    )

                us = _do_bench_us(fn_tree)
                total_bytes = (
                    batch * steps * dim * (width + 1)
                    + batch * dim * (width - 1)
                    + dim * (width + 1)
                ) * elem_bytes
                bw = total_bytes / (us * 1e-6) / 1e9
                rows.append(
                    {
                        "op": "verify_tree",
                        "dtype": str(dtype).removeprefix("torch."),
                        "shape": f"b{batch}_s{steps}_d{dim}_k{width}",
                        "time_us": round(us, 2),
                        "bw_gbs": round(bw, 1),
                    }
                )
    return rows


def main():
    parser = argparse.ArgumentParser(description="Benchmark causal_conv1d XPU ops")
    parser.add_argument(
        "--ops",
        nargs="+",
        choices=["prefill_tm", "prefill_cm", "decode", "verify"],
        default=["prefill_tm", "prefill_cm", "decode", "verify"],
    )
    parser.add_argument("--dims", nargs="+", type=int, default=[8192])
    parser.add_argument(
        "--dtypes",
        nargs="+",
        choices=["bfloat16", "float16", "float32"],
        default=["bfloat16"],
    )
    parser.add_argument("--width", type=int, default=4)
    args = parser.parse_args()

    dtypes = [getattr(torch, d) for d in args.dtypes]
    all_rows = []
    if "prefill_tm" in args.ops:
        all_rows.extend(bench_prefill(args.dims, dtypes, args.width, "token_major"))
    if "prefill_cm" in args.ops:
        all_rows.extend(bench_prefill(args.dims, dtypes, args.width, "channel_major"))
    if "decode" in args.ops:
        all_rows.extend(bench_decode(args.dims, dtypes, args.width))
    if "verify" in args.ops:
        all_rows.extend(bench_verify(args.dims, dtypes, args.width))

    print(f"Device: {torch.xpu.get_device_name(0)}, torch: {torch.__version__}")
    df = pd.DataFrame(all_rows)
    print(df.to_markdown(index=False))


if __name__ == "__main__":
    main()
