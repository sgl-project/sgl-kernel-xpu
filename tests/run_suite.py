import argparse
import glob
from dataclasses import dataclass

from test_utils import run_unittest_files


@dataclass
class TestFile:
    name: str
    estimated_time: float = 60


# Add Intel XPU Kernel tests
suites = {
    "per-commit": [
        TestFile("test_awq_dequant.py"),
        TestFile("test_ccl.py"),
        TestFile("test_biased_topk.py"),
        TestFile("test_topk_sigmoid.py"),
        TestFile("test_topk_softmax.py"),
        TestFile("test_hash_topk.py"),
        TestFile("test_flash_attention.py"),
        TestFile("test_flash_attention_xe3.py"),
        TestFile("test_flash_attention_xe3_decode_splitkv.py"),
        TestFile("test_flash_attn_bidirectional.py"),
        TestFile("test_flash_attn_sparse.py"),
        TestFile("test_flash_mla_decode.py"),
        TestFile("test_flash_mla_prefill.py"),
        TestFile("test_flash_mla_with_kvcache.py"),
        TestFile("test_flash_mla_sparse_fwd.py"),
        TestFile("test_moe_align.py"),
        TestFile("test_moe_gemm.py"),
        TestFile("test_moe_sum_reduce.py"),
        TestFile("test_moe_prepare_input.py"),
        TestFile("test_moe_weight_plan.py"),
        TestFile("test_remap_hidden_states.py"),
        TestFile("test_moe_finalize_with_rmsnorm.py"),
        TestFile("test_moe_zero_unrouted_rows.py"),
        TestFile("test_swiglu_with_alpha_limit.py"),
        TestFile("test_per_token_group_quant_8bit.py"),
        TestFile("test_per_token_group_quant_mxfp4.py"),
        TestFile("test_moe_fused_gate.py"),
        TestFile("test_minimax_decode_topk.py"),
        TestFile("test_mrope.py"),
        TestFile("test_per_tensor_quant_fp8.py"),
        TestFile("test_per_token_quant_fp8.py"),
        TestFile("test_fp8_linear.py"),
        TestFile("test_fused_qk_norm_rope.py"),
        TestFile("test_fused_qk_rope_with_cache.py"),
        TestFile("test_merge_state.py"),
        TestFile("test_merge_state_v2.py"),
        TestFile("test_norm.py"),
        TestFile("test_fused_norm_residual.py"),
        TestFile("test_per_token_group_quant_8bit_v2.py"),
        TestFile("test_activation.py"),
        TestFile("test_scatter_tokens_to_experts.py"),
        TestFile("test_shuffle_rows_with_scales.py"),
        TestFile("test_sampling.py"),
        TestFile("test_hc_split_sinkhorn.py"),
        TestFile("test_hc_pre_fuse.py"),
        TestFile("test_fused_experts_mxfp4_dsv4_shapes.py"),
        TestFile("test_store_cache_xpu.py"),
        TestFile("test_bf16_gemm_nt_xpu.py"),
        TestFile("test_fused_store_cache_flashmla.py"),
        TestFile("test_hc_pre_gemm_sqr_sum.py"),
        TestFile("test_mhc_pre.py"),
        TestFile("test_mhc_fused_post_pre.py"),
        TestFile("test_hc_head.py"),
        TestFile("test_per_token_group_quant_mxfp4_fused.py"),
        TestFile("test_mxfp4_blockwise_moe.py"),
        TestFile("test_mxfp4_moe_permutation.py"),
        TestFile("test_deepklox_moe_act_quant.py"),
        TestFile("test_moe_combine_triton.py"),
        TestFile("test_mxfp8_act_quant.py"),
        TestFile("test_fp8_reduce_scatter.py"),
        TestFile("deepklox/test_deepklox_mla_fp8_direct_prefill.py"),
        TestFile("test_silu_and_mul_clamp.py"),
        TestFile("test_hadamard.py"),
        TestFile("test_fp4_paged_mqa_logits.py"),
        TestFile("deepklox/test_fp4_paged_mqa_logits_deepklox.py"),
        TestFile("test_fp8_paged_mqa_logits.py"),
        TestFile("deepklox/test_fp8_paged_mqa_logits_deepklox.py"),
        TestFile("test_fp8_mqa_logits.py"),
        TestFile("test_indexer_rope_pack.py"),
        TestFile("test_c128_v2.py"),
        TestFile("test_c4_v2.py"),
        TestFile("test_fused_q_indexer_rope_hadamard_fp4_quant.py"),
        TestFile("test_fused_q_indexer_rope_hadamard_quant.py"),
        TestFile("test_fused_norm_rope_v2.py"),
        TestFile("test_hc_post.py"),
        TestFile("test_diffusion_scale_residual_norm.py"),
        TestFile("test_rmsnorm_indexed_scale_shift.py"),
        TestFile("test_jit_kernels.py"),
        TestFile("test_transfer_mamba.py"),
        TestFile("test_embedding_lora_a_fwd.py"),
        TestFile("test_sgemm_lora_a_fwd.py"),
        TestFile("test_sgemm_lora_b_fwd.py"),
        TestFile("test_qkv_lora_b_fwd.py"),
        TestFile("test_sconv_causal_conv1d.py"),
        TestFile("test_sconv_decode_metadata.py"),
        TestFile("test_sconv_extend_metadata.py"),
        TestFile("test_sconv_fused_decode_update.py"),
        TestFile("test_sconv_gather_scatter_and_draft_extend.py"),
        TestFile("test_sconv_metadata_and_windows.py"),
        TestFile("test_sconv_update_sconv_cache.py"),
        TestFile("test_topk_transform.py"),
        TestFile("test_inkling_attn_prologue.py"),
        TestFile("test_indexed_modulation.py"),
        TestFile("test_hisparse.py"),
        TestFile("test_kvcacheio.py"),
        TestFile("speculative/test_build_eagle_tree.py"),
        TestFile("speculative/test_eagle_utils.py"),
        TestFile("speculative/test_ngram_utils.py"),
        TestFile("speculative/test_ngram_embedding.py"),
        TestFile("test_gate_up_lora_b_fwd.py"),
        TestFile("test_chunked_sgmv_lora_shrink_fwd.py"),
        TestFile("test_chunked_sgmv_lora_expand_fwd.py"),
        TestFile("test_qsa_sparse_attention.py"),
        TestFile("test_qsa_mqa.py"),
        TestFile("test_qsa_prepare.py"),
        TestFile("test_qwen4_ple_gate.py"),
        TestFile("test_qwen4_ngram_hash.py"),
        TestFile("test_qwen4_short_conv.py"),
        TestFile("test_qwen4_hyperconnection.py"),
        TestFile("test_sigmoid_mul.py"),
        TestFile("test_convrot_int8.py"),
        # mono decode (Xe2 with at least 20 Xe cores; the TP2 file needs two such cards)
        TestFile("test_mono_decode.py", 240),
        TestFile("test_mono_decode_tp2.py", 240),
        TestFile("test_monokernel_frontend.py", 10),
        TestFile("deepklox/test_flash_attn_deepklox_api.py"),
        TestFile("deepklox/test_deepklox_api_parity.py"),
        TestFile("deepklox/test_mhc_deepklox.py"),
        TestFile("deepklox/test_deepklox_backends.py"),
        TestFile("deepklox/test_deepklox_gdn_numerics.py"),
        TestFile("deepklox/test_deepklox_qsa_numerics.py"),
        TestFile("deepklox/test_deepklox_hc_ops.py"),
        TestFile("deepklox/test_deepklox_mhc_numerics.py"),
        TestFile("deepklox/test_deepklox_hc_numerics.py"),
        TestFile("deepklox/test_moe_deepklox.py"),
        TestFile("test_megamoe_api.py"),
        TestFile("test_megamoe_native.py"),
    ],
    # Nightly suite: exercises the wheel installed in the intel/sgl-kernel-xpu-dev
    # nightly image. Populate with longer-running or full-shape tests that are
    # too slow for per-commit CI. Placeholder for now.
    "nightly-xpu": [
        TestFile("test_activation.py"),
    ],
}


def auto_partition(files, rank, size):
    """
    Partition files into size sublists with approximately equal sums of estimated times
    using stable sorting, and return the partition for the specified rank.

    Args:
        files (list): List of file objects with estimated_time attribute
        rank (int): Index of the partition to return (0 to size-1)
        size (int): Number of partitions

    Returns:
        list: List of file objects in the specified rank's partition
    """
    weights = [f.estimated_time for f in files]

    if not weights or size <= 0 or size > len(weights):
        return []

    # Create list of (weight, original_index) tuples
    # Using negative index as secondary key to maintain original order for equal weights
    indexed_weights = [(w, -i) for i, w in enumerate(weights)]
    # Stable sort in descending order by weight
    # If weights are equal, larger (negative) index comes first (i.e., earlier original position)
    indexed_weights = sorted(indexed_weights, reverse=True)

    # Extract original indices (negate back to positive)
    indexed_weights = [(w, -i) for w, i in indexed_weights]

    # Initialize partitions and their sums
    partitions = [[] for _ in range(size)]
    sums = [0.0] * size

    # Greedy approach: assign each weight to partition with smallest current sum
    for weight, idx in indexed_weights:
        # Find partition with minimum sum
        min_sum_idx = sums.index(min(sums))
        partitions[min_sum_idx].append(idx)
        sums[min_sum_idx] += weight

    # Return the files corresponding to the indices in the specified rank's partition
    indices = partitions[rank]
    return [files[i] for i in indices]


if __name__ == "__main__":
    arg_parser = argparse.ArgumentParser()
    arg_parser.add_argument(
        "--timeout-per-file",
        type=int,
        default=1800,
        help="The time limit for running one file in seconds.",
    )
    arg_parser.add_argument(
        "--suite",
        type=str,
        default=list(suites.keys())[0],
        choices=list(suites.keys()) + ["all"],
        help="The suite to run",
    )
    arg_parser.add_argument(
        "--range-begin",
        type=int,
        default=0,
        help="The begin index of the range of the files to run.",
    )
    arg_parser.add_argument(
        "--range-end",
        type=int,
        default=None,
        help="The end index of the range of the files to run.",
    )
    arg_parser.add_argument(
        "--auto-partition-id",
        type=int,
        help="Use auto load balancing. The part id.",
    )
    arg_parser.add_argument(
        "--auto-partition-size",
        type=int,
        help="Use auto load balancing. The number of parts.",
    )
    args = arg_parser.parse_args()
    print(f"{args=}")

    if args.suite == "all":
        files = glob.glob("**/test_*.py", recursive=True)
    else:
        files = suites[args.suite]

    if args.auto_partition_size:
        files = auto_partition(files, args.auto_partition_id, args.auto_partition_size)
    else:
        files = files[args.range_begin : args.range_end]

    print("The running tests are ", [f.name for f in files])

    exit_code = run_unittest_files(files, args.timeout_per_file)

    exit(exit_code)
