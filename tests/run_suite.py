import argparse
import glob
from dataclasses import dataclass

from test_utils import run_unittest_files


@dataclass
class TestFile:
    name: str
    estimated_time: float = 60
    isolated: bool = False


# Add Intel XPU Kernel tests
# estimated_time values are calibrated from sglang-bmg CI runs (seconds) so
# fast files (<=10s, not isolated) can be batched and --auto-partition balances
# shards accurately.
suites = {
    "per-commit": [
        TestFile("test_awq_dequant.py", 7),
        TestFile("test_biased_topk.py", 6),
        TestFile("test_topk_gate.py", 27),
        TestFile("test_hash_topk.py", 4),
        TestFile("test_flash_attention.py", 283),
        TestFile("test_flash_attn_page_size_1.py", 21),
        TestFile("test_flash_attn_bidirectional.py", 4),
        TestFile("test_flash_attn_sparse.py", 21),
        TestFile("test_flash_mla_decode.py", 25),
        TestFile("test_flash_mla_prefill.py", 20),
        TestFile("test_flash_mla_with_kvcache.py", 261),
        TestFile("test_flash_mla_sparse_fwd.py", 7),
        TestFile("test_moe_align.py", 31),
        TestFile("test_moe_gemm.py", 477),
        TestFile("test_moe_sum_reduce.py", 6),
        TestFile("test_moe_prepare_input.py", 28),
        TestFile("test_paged_experts.py", 6),
        TestFile("test_swiglu_with_alpha_limit.py", 10),
        TestFile("test_per_token_group_quant_8bit.py", 18),
        TestFile("test_per_token_group_quant_mxfp4.py", 4),
        TestFile("test_moe_fused_gate.py", 23),
        TestFile("test_gguf_prepare.py", 4),
        TestFile("test_gguf_dequantize.py", 4),
        TestFile("test_gguf_gemv.py", 5),
        TestFile("test_minimax_decode_topk.py", 4),
        TestFile("test_mrope.py", 22),
        TestFile("test_per_tensor_quant_fp8.py", 4),
        TestFile("test_per_token_quant_fp8.py", 5),
        TestFile("test_fp8_linear.py", 5),
        TestFile("test_fused_qk_norm_rope.py", 16),
        TestFile("test_fused_qk_rope.py", 5),
        TestFile("test_fused_qk_rope_with_cache.py", 32),
        TestFile("test_rotary_embedding.py", 5),
        TestFile("test_merge_state.py", 6),
        TestFile("test_merge_state_v2.py", 32),
        TestFile("test_norm.py", 11),
        TestFile("test_per_token_group_quant_8bit_v2.py", 23),
        TestFile("test_activation.py", 46),
        TestFile("test_scatter_tokens_to_experts.py", 6),
        TestFile("test_sampling.py", 49),
        TestFile("test_hc_split_sinkhorn.py", 4),
        TestFile("test_hc_pre_fuse.py", 6),
        TestFile("test_fused_experts_mxfp4_dsv4_shapes.py", 58),
        TestFile("test_store_cache_xpu.py", 8),
        TestFile("test_fused_store_cache_flashmla.py", 7),
        TestFile("test_dsv41_torch_reference_apis.py", 7),
        TestFile("test_mxfp4_act_quant.py", 5),
        TestFile("test_mxfp8_act_quant.py", 12),
        TestFile("test_moe_combine_triton.py", 7, isolated=True),
        TestFile("test_fp8_reduce_scatter.py", 6, isolated=True),
        TestFile("test_ccl.py", 3, isolated=True),
        TestFile("test_kv_canary.py", 21),
        TestFile("test_hc_pre_gemm_sqr_sum.py", 4),
        TestFile("test_mhc_pre.py", 4),
        TestFile("test_mhc_fused_post_pre.py", 4),
        TestFile("test_hc_head.py", 5),
        TestFile("test_per_token_group_quant_mxfp4_fused.py", 3),
        TestFile("test_silu_and_mul_clamp.py", 4),
        TestFile("test_hadamard.py", 6),
        TestFile("test_fp4_paged_mqa_logits.py", 6),
        TestFile("test_fp8_paged_mqa_logits.py", 6),
        TestFile("test_fp8_mqa_logits.py", 8),
        TestFile("test_indexer_rope_pack.py", 6),
        TestFile("test_c128_v2.py", 4),
        TestFile("test_c4_v2.py", 4),
        TestFile("test_fused_q_indexer_rope_hadamard_fp4_quant.py", 5),
        TestFile("test_fused_q_indexer_rope_hadamard_quant.py", 4),
        TestFile("test_fused_norm_rope_v2.py", 6),
        TestFile("test_hc_post.py", 5),
        TestFile("test_diffusion_scale_residual_norm.py", 5),
        TestFile("test_rmsnorm_indexed_scale_shift.py", 7),
        TestFile("test_rmsnorm_scale_gate.py", 7),
        TestFile("test_jit_kernels.py", 130),
        TestFile("test_transfer_mamba.py", 5),
        TestFile("test_embedding_lora_a_fwd.py", 6),
        TestFile("test_sgemm_lora_a_fwd.py", 4),
        TestFile("test_sgemm_lora_b_fwd.py", 5),
        TestFile("test_qkv_lora_b_fwd.py", 5),
        TestFile("test_causal_conv1d.py", 26),
        TestFile("test_causal_conv1d_verify.py", 7),
        TestFile("test_sconv_causal_conv1d.py", 4),
        TestFile("test_sconv_decode_metadata.py", 4),
        TestFile("test_sconv_extend_metadata.py", 4),
        TestFile("test_sconv_fused_decode_update.py", 4),
        TestFile("test_sconv_gather_scatter_and_draft_extend.py", 3),
        TestFile("test_sconv_metadata_and_windows.py", 4),
        TestFile("test_sconv_update_sconv_cache.py", 4),
        TestFile("test_topk_transform.py", 55),
        TestFile("test_inkling_attn_prologue.py", 5),
        TestFile("test_indexed_modulation.py", 4),
        TestFile("test_hisparse.py", 4),
        TestFile("test_kvcacheio.py", 35),
        TestFile("test_page_unified_transfer.py", 7),
        TestFile("speculative/test_build_eagle_tree.py", 4),
        TestFile("speculative/test_eagle_utils.py", 3),
        TestFile("speculative/test_ngram_utils.py", 3),
        TestFile("speculative/test_ngram_embedding.py", 3),
        TestFile("test_gate_up_lora_b_fwd.py", 5),
        TestFile("test_chunked_sgmv_lora_shrink_fwd.py", 5),
        TestFile("test_chunked_sgmv_lora_expand_fwd.py", 5),
        TestFile("test_fused_moe_lora_fwd.py", 9),
        TestFile("test_qsa_sparse_attention.py", 4),
        TestFile("test_qsa_mqa.py", 5),
        TestFile("test_qsa_prepare.py", 6),
        TestFile("test_qwen4_ple_gate.py", 5),
        TestFile("test_qwen4_ngram_hash.py", 4),
        TestFile("test_qwen4_short_conv.py", 6),
        TestFile("test_qwen4_hyperconnection.py", 5),
        TestFile("test_sigmoid_mul.py", 5),
        TestFile("test_convrot_int8.py", 9),
        TestFile("test_device.py", 3),
        # mono decode (Xe2 with at least 20 Xe cores; the TP2 file needs two such cards)
        TestFile("test_mono_decode.py", 240, isolated=True),
        TestFile("test_mono_decode_tp2.py", 240, isolated=True),
        TestFile("test_monokernel_frontend.py", 3),
        # Qwen4 MoE mono decode (two such cards; the rope file needs none)
        TestFile("test_mono_decode_qwen4.py", 60, isolated=True),
        TestFile("test_mono_decode_qwen4_rows.py", 60, isolated=True),
        TestFile("test_mono_decode_qwen4_rope.py", 3),
        TestFile("test_gated_delta_rule.py", 12),
        TestFile("test_gated_delta_rule_verify.py", 5),
        TestFile("minicpm5/test_numerics.py", 3),
        TestFile("minicpm5/test_decode.py", 120, isolated=True),
        TestFile("minicpm5/test_draft.py", 120, isolated=True),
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
