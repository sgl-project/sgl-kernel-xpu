import argparse
import inspect
import itertools
import sys
from typing import Optional

import torch
import torch.nn.functional as F
import triton
from sgl_kernel import topk_sigmoid
from utils import get_model_config, parse_args


def native_topk_sigmoid(
    gating_output: torch.Tensor,
    topk: int,
    renormalize: bool,
    correction_bias: Optional[torch.Tensor],
):
    if correction_bias is not None:
        n_routed_experts = gating_output.shape[-1]
        scores = F.sigmoid(gating_output)
        scores_for_choice = scores.view(
            -1, n_routed_experts
        ) + correction_bias.unsqueeze(0)
        topk_ids = torch.topk(scores_for_choice, k=topk, dim=-1, sorted=False)[1]
        topk_weights = scores.gather(1, topk_ids)
    else:
        M, _ = gating_output.shape
        topk_weights = torch.empty(
            M,
            topk,
            dtype=torch.float32,
            device=gating_output.device,
        )
        topk_ids = torch.empty(M, topk, dtype=torch.int32, device=gating_output.device)
        topk_weights = F.sigmoid(gating_output.float())
        topk_weights, topk_ids = torch.topk(topk_weights, topk, dim=-1)
    if renormalize:
        topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True)
    return topk_weights, topk_ids


# Muse-Spark router constants (256 experts, top-8, multiplier 32**-0.5, eps 1e-15).
MUSE_MULTIPLIER = 0.17677669529663687
MUSE_EPS = 1e-15
HAS_MUSE_ROUTING = "muse_routing" in inspect.signature(topk_sigmoid).parameters
if HAS_MUSE_ROUTING:
    from sgl_kernel import MuseRoutingOptions


def sglang_topk_sigmoid(
    gating_output: torch.Tensor,
    topk: int,
    renormalize: bool,
    correction_bias: Optional[torch.Tensor],
    muse_routing: bool = False,
):
    num_tokens, _ = gating_output.shape

    topk_weights = torch.empty(
        (num_tokens, topk), device=gating_output.device, dtype=torch.float32
    )
    topk_indices = torch.empty(
        (num_tokens, topk), dtype=torch.int32, device=gating_output.device
    )

    # Only pass the options when asked, so the default call also runs against a
    # build that predates them.
    muse_kwargs = (
        dict(
            muse_routing=MuseRoutingOptions(
                router_output_multiplier=MUSE_MULTIPLIER, division_eps=MUSE_EPS
            )
        )
        if muse_routing
        else {}
    )
    topk_sigmoid(
        topk_weights,
        topk_indices,
        gating_output,
        renormalize,
        correction_bias,
        **muse_kwargs,
    )

    return topk_weights, topk_indices


def get_benchmark(configs, providers, device="xpu"):
    @triton.testing.perf_report(
        triton.testing.Benchmark(
            x_names=[
                "num_tokens",
                "num_experts",
                "topk",
                "dtype",
                "renormalize",
                "correction_bias",
            ],
            x_vals=configs,
            line_arg="provider",
            line_vals=providers,
            line_names=providers,
            styles=[("blue", "-"), ("green", "-"), ("red", "-")][: len(providers)],
            ylabel="Latency (us)",
            plot_name="topk-sigmoid-performance",
            args={},
        )
    )
    def benchmark(
        num_tokens, num_experts, topk, dtype, renormalize, correction_bias, provider
    ):
        if correction_bias:
            correction_bias = torch.randn(num_experts, device=device)
        else:
            correction_bias = None

        gating_output = torch.randn(
            (num_tokens, num_experts), device=device, dtype=dtype
        )

        if provider == "sglang":
            fn = lambda: sglang_topk_sigmoid(
                gating_output, topk, renormalize, correction_bias
            )
        elif provider == "sglang_muse":
            fn = lambda: sglang_topk_sigmoid(
                gating_output, topk, renormalize, correction_bias, muse_routing=True
            )
        elif provider == "native":
            fn = lambda: native_topk_sigmoid(
                gating_output, topk, renormalize, correction_bias
            )

        quantiles = [0.5, 0.2, 0.8]
        ms, min_ms, max_ms = triton.testing.do_bench(fn, quantiles=quantiles)

        return 1000 * ms, 1000 * max_ms, 1000 * min_ms

    return benchmark


if __name__ == "__main__":
    muse_parser = argparse.ArgumentParser(add_help=False)
    muse_parser.add_argument(
        "--muse-spark",
        action="store_true",
        help="Benchmark the Muse-Spark router (256 experts, top-8, bias, renormalize, "
        "fp32 and bf16) with the default and MuseRoutingOptions paths",
    )
    muse_args, sys.argv[1:] = muse_parser.parse_known_args()
    args = parse_args()
    params = get_model_config(args)

    if muse_args.muse_spark:
        sweep_params = {
            "num_tokens": [8, 32768],
            "num_experts": [256],
            "top_k": [8],
            "dtype": [torch.float32, torch.bfloat16],
            "renormalize": [True],
            "correction_bias": [True],
        }
        providers = ["sglang"] + (["sglang_muse"] if HAS_MUSE_ROUTING else [])
    else:
        sweep_params = {
            "num_tokens": args.num_tokens,
            "num_experts": params["num_experts"] or [64],
            "top_k": params["top_k"] or [2, 4],
            "dtype": [torch.bfloat16],
            "renormalize": [False],
            "correction_bias": [False],
        }
        providers = ["sglang", "native"]

    configs = list(itertools.product(*sweep_params.values()))
    print(f"Testing {len(configs)} configurations...")
    for config in configs:
        num_tokens, num_experts, topk, dtype, renormalize, correction_bias = config
        print(
            f"Config: num_tokens={num_tokens}, num_experts={num_experts}, topk={topk}, dtype={dtype}, renormalize={renormalize}, correction_bias={correction_bias}"
        )

    # Run benchmark
    print("Starting performance benchmark...")
    benchmark = get_benchmark(configs, providers)
    benchmark.run(print_data=True, show_plots=False, save_path=".")
