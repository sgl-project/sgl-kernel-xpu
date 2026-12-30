import ctypes
import os
import platform
from typing import Optional

import torch

SYSTEM_ARCH = platform.machine()


def _export_jit_toolchain_env() -> None:
    """Expose torch's include/lib dirs to the C++ runtime-JIT engine (src/jit).

    Only Python knows torch's install location; the C++ engine reads these env
    vars to build the icpx command line for on-demand FMHA kernel compilation.
    """
    try:
        from torch.utils.cpp_extension import include_paths

        os.environ.setdefault("SGL_JIT_TORCH_INCLUDE", os.pathsep.join(include_paths()))
        os.environ.setdefault(
            "SGL_JIT_TORCH_LIB", os.path.join(os.path.dirname(torch.__file__), "lib")
        )
    except Exception:
        pass


_export_jit_toolchain_env()

# Opt-in H2D transfer profiler. Set SGL_H2D_PROFILE=1 to print one perf line
# per cpu->xpu `.to()` call, using the same "op perf(source): time=... ms,
# bandwidth=... GB/s" shape as the C++ SGL_KERNEL_PERF_SCOPE output. See
# python/sgl_kernel/_h2d_profile.py.
if os.environ.get("SGL_H2D_PROFILE") == "1":
    from sgl_kernel._h2d_profile import install as _install_h2d_profile

    _install_h2d_profile()

cuda_path = f"/usr/local/cuda/targets/{SYSTEM_ARCH}-linux/lib/libcudart.so.12"
if os.path.exists(cuda_path):
    ctypes.CDLL(cuda_path, mode=ctypes.RTLD_GLOBAL)

# Multi-architecture wheels ship one backend per arch (_xe20/_xe35) and choose
# at import time; single-architecture builds keep common_ops at the package root.
try:
    from sgl_kernel import common_ops
except ImportError:
    from sgl_kernel._arch import load_backend

    common_ops = load_backend()
from sgl_kernel import ccl
from sgl_kernel.allreduce import *
from sgl_kernel.attention import (
    FlashMlaFeatures,
    flash_mla_decode,
    flash_mla_decode_get_workspace_size,
    flash_mla_features,
    flash_mla_get_workspace_size,
    flash_mla_prefill,
    flash_mla_prefill_get_workspace_size,
    flash_mla_sparse_fwd,
    flash_mla_with_kvcache,
    lightning_attention_decode,
    merge_state,
    merge_state_v2,
)
from sgl_kernel.compress_plan import (
    plan_compress_decode,
    plan_compress_decode_legacy,
    plan_compress_prefill,
    plan_compress_prefill_legacy,
)
from sgl_kernel.convrot import convrot_int8_linear_prequant, convrot_rotate_quantize
from sgl_kernel.diffusion import fused_scale_residual_norm_scale_shift
from sgl_kernel.elementwise import (
    apply_rope_with_cos_sin_cache_inplace,
    can_use_fused_inplace_qknorm_rope,
    fused_add_rmsnorm,
    fused_inplace_qknorm_rope,
    fused_k_norm_rope_flashmla,
    fused_q_norm_rope,
    fused_qk_norm_rope,
    fused_qk_rope,
    fused_qk_rope_with_cos_sin_cache_inplace,
    fused_sigmoid_mul,
    fused_store_cache_flashmla,
    gelu_and_mul,
    gelu_tanh_and_mul,
    gemma_fused_add_rmsnorm,
    gemma_rmsnorm,
    grouped_gemma_rmsnorm,
    indexed_gate_bf16_,
    indexed_scale_shift_bf16_,
    multimodal_rotary_embedding,
    qwen4_gate_reduce,
    qwen4_gate_value,
    qwen4_ngram_hash,
    rmsnorm,
    rmsnorm_indexed_scale_shift,
    rmsnorm_scale,
    rmsnorm_tanh_gate_residual,
    rmsnorm_tanh_gate_residual_rmsnorm_scale,
    silu_and_mul,
    silu_and_mul_clamp,
    store_cache_xpu,
)
from sgl_kernel.flash_compress_4 import flash_compress4_decode, flash_compress4_prefill
from sgl_kernel.flash_compress_128 import (
    flash_compress128_decode,
    flash_compress128_prefill,
)
from sgl_kernel.hc import hc_combine, hc_combine_norm, hc_gate_mix, hc_silu

try:
    from sgl_kernel.fp8_paged_mqa_logits import fp8_paged_mqa_logits_triton
except ImportError:
    # Triton (or its Intel backend) not importable in this environment.
    # fp8_paged_mqa_logits_triton will simply be unavailable.
    fp8_paged_mqa_logits_triton = None
try:
    from sgl_kernel.inkling_gate import inkling_gate_topk_renorm
except ImportError:
    # Triton (or its Intel backend) not importable in this environment.
    inkling_gate_topk_renorm = None
from sgl_kernel.fused_norm_rope_v2 import compress_norm_rope_store
from sgl_kernel.gdn_attn import gated_delta_rule, gated_delta_rule_verify, gdn_attention

hadamard_transform = torch.ops.sgl_kernel.hadamard_transform
fused_q_indexer_rope_hadamard_quant = (
    torch.ops.sgl_kernel.fused_q_indexer_rope_hadamard_quant
)
from sgl_kernel.elementwise import fused_q_indexer_rope_hadamard_fp4_quant
from sgl_kernel.gdn_attn import gdn_attention
from sgl_kernel.gemm import (
    awq_dequantize,
    bmm_fp8,
    cutlass_scaled_fp4_mm,
    dsv3_fused_a_gemm,
    dsv3_router_gemm,
    fp8_blockwise_scaled_mm,
    fp8_linear,
    fp8_linear_supported,
    fp8_scaled_mm,
    int8_scaled_mm,
    mxfp8_linear,
    mxfp8_linear_supported,
    prepack_mxfp8_linear_weight,
    qserve_w4a8_per_chn_gemm,
    qserve_w4a8_per_group_gemm,
    scaled_fp4_experts_quant,
    scaled_fp4_quant,
    sgl_per_tensor_quant_fp8,
    sgl_per_token_group_quant_8bit,
    sgl_per_token_group_quant_fp4,
    sgl_per_token_group_quant_fp8,
    sgl_per_token_group_quant_int8,
    sgl_per_token_quant_fp8,
)
from sgl_kernel.gguf import (
    PreparedWeight,
    gguf_q4_k_dequantize,
    gguf_q4_k_gemv,
    gguf_q4_k_prepare,
    gguf_q5_k_dequantize,
    gguf_q5_k_gemv,
    gguf_q5_k_prepare,
    gguf_q6_k_dequantize,
    gguf_q6_k_gemv,
    gguf_q6_k_prepare,
    gguf_q8_0_dequantize,
    gguf_q8_0_gemv,
    gguf_q8_0_prepare,
)
from sgl_kernel.grammar import apply_token_bitmask_inplace_cuda
from sgl_kernel.hisparse import (
    load_cache_to_device_buffer_dsv4_mla,
    load_cache_to_device_buffer_mla,
    transfer_cache_dsv4_mla,
)
from sgl_kernel.indexer_rope_pack import (
    index_k_norm_rope_pack_store,
    index_q_rope_pack_weights,
)
from sgl_kernel.inkling_attn_prologue import (
    compile_inkling_attn_prologue,
    inkling_attn_prologue_decode,
    inkling_attn_prologue_extend,
    inkling_attn_prologue_verify,
)
from sgl_kernel.inkling_sconv import (
    causal_conv1d,
    fused_causal_conv1d_update_decode,
    fused_decode_sconv_metadata,
    fused_draft_extend_sconv_cache,
    fused_extend_sconv_metadata,
    fused_gather_scatter_to_sconv_cache,
    precompute_helion_decode_metadata,
    precompute_helion_extend_metadata,
    save_intermediate_conv_windows,
    track_conv_indices,
    update_sconv_cache,
)
from sgl_kernel.kv_canary import (
    kv_canary_info,
    kv_canary_plan_entries,
    kv_canary_verify,
    kv_canary_write,
)
from sgl_kernel.kvcacheio import (
    transfer_kv_all_layer,
    transfer_kv_all_layer_direct_lf_pf,
    transfer_kv_all_layer_lf_page_unified,
    transfer_kv_all_layer_lf_pf,
    transfer_kv_all_layer_lf_ph,
    transfer_kv_all_layer_mla,
    transfer_kv_all_layer_mla_lf_page_unified,
    transfer_kv_all_layer_mla_lf_pf,
    transfer_kv_direct,
    transfer_kv_mamba_lf_pf,
    transfer_kv_mamba_pf_lf,
    transfer_kv_per_layer,
    transfer_kv_per_layer_direct_pf_lf,
    transfer_kv_per_layer_mla,
    transfer_kv_per_layer_mla_page_unified_lf,
    transfer_kv_per_layer_mla_pf_lf,
    transfer_kv_per_layer_page_unified_lf,
    transfer_kv_per_layer_pf_lf,
    transfer_kv_per_layer_ph_lf,
)
from sgl_kernel.lora import (
    chunked_sgmv_lora_expand_fwd,
    chunked_sgmv_lora_shrink_fwd,
    embedding_lora_a_fwd,
    fused_moe_lora,
    gate_up_lora_b_fwd,
    qkv_lora_b_fwd,
    sgemm_lora_a_fwd,
    sgemm_lora_b_fwd,
)
from sgl_kernel.mamba import (
    causal_conv1d_fn_xpu,
    causal_conv1d_update_verify_xpu,
    causal_conv1d_update_xpu,
    qwen4_short_conv_state,
    qwen4_verify_conv,
)
from sgl_kernel.memory import weak_ref_tensor
from sgl_kernel.mhc import (
    hc_post,
    hc_pre_big_fuse,
    hc_pre_gemm_sqr_sum,
    hc_split_sinkhorn,
    mhc_fused_post_pre_delayed,
    mhc_post,
    mhc_pre,
    mhc_pre_delayed,
)

fused_hc_head = torch.ops.sgl_kernel.fused_hc_head.default
mhc_fused_post_pre = torch.ops.sgl_kernel.mhc_fused_post_pre.default
from sgl_kernel.minimax import minimax_decode_topk, minimax_decode_topk_page_table
from sgl_kernel.moe import (
    FusedExpertsFeatures,
    MoeWeightPlan,
    MoeWeightQuantization,
    apply_shuffle_mul_sum,
    biased_topk,
    cutlass_fp4_group_mm,
    cutlass_fused_experts_fp8,
    cutlass_fused_experts_mxfp4,
    fp8_blockwise_scaled_grouped_mm,
    fused_experts,
    fused_experts_features,
    get_moe_weight_plan,
    hash_topk,
    moe_align_block_size,
    moe_fused_gate,
    moe_sum,
    moe_sum_reduce,
    mxfp4_blockwise_scaled_grouped_mm,
    paged_experts_decide,
    paged_experts_gather,
    prepare_moe_input,
    prepare_moe_weights,
    scatter_tokens_to_experts,
    swiglu_gpt_oss_sigmoid_alpha,
    topk_sigmoid,
    topk_softmax,
)
from sgl_kernel.nsa import (
    fp4_paged_mqa_logits,
    fp4_paged_sparse_mqa_logits,
    fp8_mqa_logits,
    fp8_paged_mqa_logits,
)
from sgl_kernel.qsa_prepare import (
    qsa_index_k_compress_store,
    qsa_index_q_norm_rope_store,
)
from sgl_kernel.qsa_sparse_attention import (
    qsa_mqa_decode,
    qsa_mqa_prefill,
    qsa_sparse_attention,
)
from sgl_kernel.sampling import (
    min_p_sampling_from_probs,
    top_k_renorm_prob,
    top_k_top_p_sampling_from_probs,
    top_p_renorm_prob,
    top_p_sampling_from_probs,
)
from sgl_kernel.sparse_flash_attn import (
    convert_vertical_slash_indexes,
    convert_vertical_slash_indexes_mergehead,
    sparse_attn_func,
    sparse_attn_varlen_func,
)
from sgl_kernel.speculative import (
    TreeMaskMode,
    build_tree_kernel_efficient,
    reconstruct_indices_from_tree_mask,
    segment_packbits,
    tree_speculative_sampling_target_only,
    verify_tree_greedy,
)
from sgl_kernel.top_k import (
    fast_topk_transform_fused,
    fast_topk_transform_ragged_fused,
    fast_topk_v2,
    topk_among_blocks,
    topk_transform,
    topk_transform_paged,
    topk_transform_ragged,
)
from sgl_kernel.utils import get_device_capability, is_xe2_arch, is_xe3_arch
from sgl_kernel.version import __version__

build_tree_kernel = (
    None  # TODO(ying): remove this after updating the sglang python code.
)
