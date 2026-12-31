/* Copyright 2025 SGLang Team. All Rights Reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/
#include <ATen/core/dispatch/Dispatcher.h>
#include <torch/all.h>
#include <torch/library.h>

#include "sgl_flash_kernel_ops.h"
#include "sgl_kernel_ops.h"
#include "sgl_kernel_torch_shim.h"
#ifdef USE_MINICPM5_MONO_DECODE
namespace sgl_kernel::minicpm5::xe20 {
void register_ops(torch::Library& m);
}
#endif

TORCH_LIBRARY_FRAGMENT(sgl_kernel, m) {
#ifdef USE_MINICPM5_MONO_DECODE
  sgl_kernel::minicpm5::xe20::register_ops(m);
#endif
  m.def("convrot_rotate_quantize(Tensor input, int group_size=256) -> (Tensor, Tensor)");
  m.impl("convrot_rotate_quantize", torch::kXPU, &convrot_rotate_quantize);
  m.def(
      "convrot_int8_linear_prequant(Tensor input, Tensor weight, Tensor input_scale, "
      "Tensor weight_scale, Tensor? bias=None) -> Tensor");
  m.impl("convrot_int8_linear_prequant", torch::kXPU, &convrot_int8_linear_prequant);

  m.def("weak_ref_tensor(Tensor(a) tensor) -> Tensor(a)");
  m.impl("weak_ref_tensor", torch::kXPU, &weak_ref_tensor);

  m.def("awq_dequantize(Tensor qweight, Tensor scales, Tensor qzeros) -> Tensor");
  m.impl("awq_dequantize", torch::kXPU, &awq_dequantize);

  m.def("silu_and_mul(Tensor! out, Tensor input) -> ()");
  m.impl("silu_and_mul", torch::kXPU, &at::native::xpu::silu_and_mul);

  m.def("silu_and_mul_clamp(Tensor! out, Tensor input, float swiglu_limit) -> ()");
  m.impl("silu_and_mul_clamp", torch::kXPU, &at::native::xpu::silu_and_mul_clamp);

  m.def("gelu_tanh_and_mul(Tensor! out, Tensor input) -> ()");
  m.impl("gelu_tanh_and_mul", torch::kXPU, &at::native::xpu::gelu_tanh_and_mul);

  m.def("gelu_and_mul(Tensor! out, Tensor input) -> ()");
  m.impl("gelu_and_mul", torch::kXPU, &at::native::xpu::gelu_and_mul);

  m.def("rmsnorm(Tensor! output, Tensor input, Tensor weight, float eps) -> ()");
  m.impl("rmsnorm", torch::kXPU, &at::native::xpu::rmsnorm);

  m.def(
      "rmsnorm_indexed_scale_shift(Tensor x, Tensor weight, Tensor shift, Tensor scale, Tensor indices, float eps) -> "
      "Tensor");
  m.impl("rmsnorm_indexed_scale_shift", torch::kXPU, &at::native::xpu::rmsnorm_indexed_scale_shift);

  m.def("fused_add_rmsnorm(Tensor! input, Tensor! residual, Tensor weight, float eps) -> ()");
  m.impl("fused_add_rmsnorm", torch::kXPU, &at::native::xpu::fused_add_rmsnorm);

  m.def("gemma_rmsnorm(Tensor! output, Tensor input, Tensor weight, float eps) -> ()");
  m.impl("gemma_rmsnorm", torch::kXPU, &at::native::xpu::gemma_rmsnorm);

  m.def("gemma_fused_add_rmsnorm(Tensor! input, Tensor! residual, Tensor weight, float eps) -> ()");
  m.impl("gemma_fused_add_rmsnorm", torch::kXPU, &at::native::xpu::gemma_fused_add_rmsnorm);

  m.def("grouped_gemma_rmsnorm(Tensor! output, Tensor input, Tensor weight, float eps, int group_size) -> ()");
  m.impl("grouped_gemma_rmsnorm", torch::kXPU, &at::native::xpu::grouped_gemma_rmsnorm);

  m.def("rmsnorm_scale(Tensor x, Tensor weight, Tensor scale, float eps, bool fp32_norm=False) -> Tensor");
  m.impl("rmsnorm_scale", torch::kXPU, &at::native::xpu::rmsnorm_scale);

  m.def(
      "rmsnorm_tanh_gate_residual(Tensor x, Tensor gate, Tensor residual, Tensor weight, float eps, "
      "bool fp32_norm=False) -> Tensor");
  m.impl("rmsnorm_tanh_gate_residual", torch::kXPU, &at::native::xpu::rmsnorm_tanh_gate_residual);

  m.def(
      "rmsnorm_tanh_gate_residual_rmsnorm_scale(Tensor x, Tensor gate, Tensor residual, Tensor weight, "
      "Tensor next_weight, Tensor next_scale, float eps, bool fp32_norm=False) -> (Tensor, Tensor)");
  m.impl(
      "rmsnorm_tanh_gate_residual_rmsnorm_scale",
      torch::kXPU,
      &at::native::xpu::rmsnorm_tanh_gate_residual_rmsnorm_scale);

  m.def("qwen4_gate_value(Tensor! output, Tensor gate, Tensor value) -> ()");
  m.impl("qwen4_gate_value", torch::kXPU, &at::native::xpu::qwen4_gate_value);

  m.def("qwen4_gate_reduce(Tensor! output, Tensor key, Tensor query, Tensor value) -> ()");
  m.impl("qwen4_gate_reduce", torch::kXPU, &at::native::xpu::qwen4_gate_reduce);

  m.def("fused_sigmoid_mul(Tensor! output, Tensor input, Tensor gate, bool round_sigmoid=False) -> ()");
  m.impl("fused_sigmoid_mul", torch::kXPU, &at::native::xpu::fused_sigmoid_mul);

  m.def("qwen4_hc_silu(Tensor! output, Tensor input, int hc_count) -> ()");
  m.impl("qwen4_hc_silu", torch::kXPU, &at::native::xpu::qwen4_hc_silu);

  m.def("qwen4_hc_gate_mix(Tensor! output, Tensor input, Tensor gate, int hc_count) -> ()");
  m.impl("qwen4_hc_gate_mix", torch::kXPU, &at::native::xpu::qwen4_hc_gate_mix);

  m.def(
      "qwen4_hc_combine(Tensor! output, Tensor residual, Tensor block_output, Tensor? injection, int hc_count) -> ()");
  m.impl("qwen4_hc_combine", torch::kXPU, &at::native::xpu::qwen4_hc_combine);

  m.def(
      "qwen4_hc_combine_norm(Tensor! combined, Tensor! normalized, Tensor residual, Tensor block_output, "
      "Tensor? injection, Tensor weight, float eps, int hc_count) -> ()");
  m.impl("qwen4_hc_combine_norm", torch::kXPU, &at::native::xpu::qwen4_hc_combine_norm);

  m.def(
      "qwen4_ngram_hash(Tensor! output, Tensor contexts, Tensor multipliers, Tensor vocab_sizes, Tensor offsets, "
      "int eos_token_id) -> ()");
  m.impl("qwen4_ngram_hash", torch::kXPU, &at::native::xpu::qwen4_ngram_hash);

  m.def(
      "fused_scale_residual_norm_scale_shift(Tensor residual, Tensor x, Tensor? gate, Tensor? weight, "
      "Tensor? bias, Tensor scale, Tensor shift, float eps) -> (Tensor, Tensor)");
  m.impl("fused_scale_residual_norm_scale_shift", torch::kXPU, &at::native::xpu::fused_scale_residual_norm_scale_shift);

  m.def("hadamard_transform(Tensor input, float scale=1.0) -> Tensor");
  m.impl("hadamard_transform", torch::kXPU, &at::native::xpu::hadamard_transform);

  m.def("topk_softmax(Tensor! topk_weights, Tensor! topk_indices, Tensor gating_output, bool renormalize) -> ()");
  m.impl("topk_softmax", torch::kXPU, &at::native::xpu::topk_softmax);

  m.def(
      "topk_sigmoid(Tensor! topk_weights, Tensor! topk_indices, Tensor gating_output, bool renormalize, Tensor? "
      "correction_bias, float routed_scaling_factor=1.0, int num_fused_shared_experts=0) -> ()");
  m.impl("topk_sigmoid", torch::kXPU, &at::native::xpu::topk_sigmoid);

  m.def(
      "hash_topk(Tensor router_logits, Tensor input_ids, Tensor tid2eid, Tensor! topk_weights, Tensor! topk_ids, "
      "float routed_scaling_factor=1.0) -> ()");
  m.impl("hash_topk", torch::kXPU, &at::native::xpu::hash_topk);

  m.def("top_k_renorm_probs(Tensor probs, Tensor! renorm_probs, Tensor? maybe_top_k_arr, int top_k_val) -> ()");
  m.impl("top_k_renorm_probs", torch::kXPU, &top_k_renorm_probs);

  m.def("top_p_renorm_probs(Tensor probs, Tensor! renorm_probs, Tensor? maybe_top_p_arr, float top_p_val) -> ()");
  m.impl("top_p_renorm_probs", torch::kXPU, &top_p_renorm_probs);

  m.def(
      "top_k_top_p_sampling_from_probs(Tensor probs, Tensor! output, Tensor? maybe_indices, Tensor? "
      "maybe_top_k_arr, int top_k_val, Tensor? maybe_top_p_arr, float top_p_val, bool deterministic, Generator? "
      "gen) -> ()");
  m.impl("top_k_top_p_sampling_from_probs", torch::kXPU, &top_k_top_p_sampling_from_probs);
  m.def(
      "min_p_sampling_from_probs(Tensor probs, Tensor! output, Tensor? maybe_indices, Tensor? "
      "maybe_min_p_arr, float min_p_val, bool deterministic, Generator? gen) -> ()");
  m.impl("min_p_sampling_from_probs", torch::kXPU, &min_p_sampling_from_probs);

  /*
   * Speculative decoding (EAGLE)
   */
  m.def(
      "build_tree_kernel_efficient(Tensor parent_list, Tensor selected_index, Tensor verified_seq_len, "
      "Tensor! tree_mask, Tensor! positions, Tensor! retrive_index, Tensor! retrive_next_token, "
      "Tensor! retrive_next_sibling, int topk, int depth, int draft_token_num, int tree_mask_mode=0) -> ()");
  m.impl("build_tree_kernel_efficient", torch::kXPU, &build_tree_kernel_efficient);

  m.def(
      "verify_tree_greedy(Tensor! predicts, Tensor! accept_index, Tensor! accept_token_num, "
      "Tensor candidates, Tensor retrive_index, Tensor retrive_next_token, "
      "Tensor retrive_next_sibling, Tensor target_predict) -> ()");
  m.impl("verify_tree_greedy", torch::kXPU, &verify_tree_greedy);

  /*
   * Speculative decoding (NGRAM)
   */
  m.def(
      "reconstruct_indices_from_tree_mask(Tensor tree_mask, Tensor verified_seq_len, "
      "Tensor! positions, Tensor! retrive_index, Tensor! retrive_next_token, "
      "Tensor! retrive_next_sibling, int batch_size, int draft_token_num) -> ()");
  m.impl("reconstruct_indices_from_tree_mask", torch::kXPU, &reconstruct_indices_from_tree_mask);

  /*
   * Ngram embedding (LongCat-Flash)
   */
  m.def(
      "compute_n_gram_ids(int ne_n, int ne_k, Tensor ne_weights, Tensor ne_mods, "
      "Tensor exclusive_ne_embedder_size_sums, Tensor tokens, Tensor exclusive_req_len_sums, "
      "Tensor ne_token_table, Tensor row_indices, Tensor column_starts, Tensor! n_gram_ids, "
      "int eos_token_id) -> ()");
  m.impl("compute_n_gram_ids", torch::kXPU, &compute_n_gram_ids);

  m.def(
      "compute_n_gram_ids_decode(int ne_n, int ne_k, Tensor ne_weights, Tensor ne_mods, "
      "Tensor exclusive_ne_embedder_size_sums, Tensor ne_token_table, Tensor row_indices, "
      "Tensor column_starts, Tensor! n_gram_ids, int eos_token_id) -> ()");
  m.impl("compute_n_gram_ids_decode", torch::kXPU, &compute_n_gram_ids_decode);

  m.def(
      "update_token_table(Tensor tokens, Tensor! ne_token_table, Tensor row_indices, "
      "Tensor column_starts, Tensor req_lens, Tensor ignore_tokens) -> ()");
  m.impl("update_token_table", torch::kXPU, &update_token_table);

  m.def(
      "update_token_table_decode(Tensor tokens, Tensor! ne_token_table, Tensor row_indices, "
      "Tensor column_starts) -> ()");
  m.impl("update_token_table_decode", torch::kXPU, &update_token_table_decode);

  /*
   * Fast radix top-k (DeepSeek V3.2 indexer)
   */
  m.def("fast_topk(Tensor score, Tensor lengths, int topk, Tensor? row_starts) -> Tensor");
  m.impl("fast_topk", torch::kXPU, &fast_topk);

#ifdef USE_QSA
  m.def(
      "qsa_sparse_attention(Tensor q, Tensor k_cache, Tensor v_cache, "
      "Tensor token_slots, float? softmax_scale=None) -> Tensor");
  m.impl("qsa_sparse_attention", torch::kXPU, &qsa_sparse_attention);
  m.def("qsa_mqa_prefill(Tensor q, Tensor k, Tensor row_starts, Tensor row_ends, float? score_scale=None) -> Tensor");
  m.impl("qsa_mqa_prefill", torch::kXPU, &qsa_mqa_prefill);
  m.def(
      "qsa_mqa_decode(Tensor q, Tensor k_cache, Tensor page_table, Tensor context_lens, "
      "int max_model_len, float? score_scale=None) -> Tensor");
  m.impl("qsa_mqa_decode", torch::kXPU, &qsa_mqa_decode);
#endif

#ifdef USE_QSA_PREPARE
  m.def(
      "qsa_index_q_norm_rope_store(Tensor qk, Tensor positions, Tensor cos_sin_cache, Tensor axis_map, "
      "Tensor weight, Tensor cache_loc, Tensor(a!) key_state_buffer, Tensor(b!) rope_position_buffer, "
      "int num_q_heads, int rotary_dim, float eps, bool is_neox_style, "
      "int? q_heads_padded=None, ScalarType? out_dtype=None) -> Tensor");
  m.impl("qsa_index_q_norm_rope_store", torch::kXPU, &qsa_index_q_norm_rope_store);
  m.def(
      "qsa_index_k_compress_store(Tensor key_state_buffer, Tensor group_locs, Tensor rope_position_buffer, "
      "Tensor cos_sin_cache, Tensor axis_map, Tensor weight, Tensor write_locs, Tensor(a!) compressed_k_buffer, "
      "int compress_ratio, int rotary_dim, float eps, bool is_neox_style) -> ()");
  m.impl("qsa_index_k_compress_store", torch::kXPU, &qsa_index_k_compress_store);
#endif

  m.def(
      "fast_topk_transform_fused(Tensor score, Tensor lengths, Tensor src_page_table, "
      "Tensor cu_seqlens_q, int topk, Tensor? row_starts) -> Tensor");
  m.impl("fast_topk_transform_fused", torch::kXPU, &fast_topk_transform_fused);

  m.def(
      "fast_topk_transform_ragged_fused(Tensor score, Tensor lengths, "
      "Tensor topk_indices_offset, int topk, Tensor? row_starts) -> Tensor");
  m.impl("fast_topk_transform_ragged_fused", torch::kXPU, &fast_topk_transform_ragged_fused);

  m.def(
      "topk_transform(Tensor scores, Tensor seq_lens, Tensor page_tables, Tensor! out_page_indices, "
      "int page_size, Tensor? out_raw_indices) -> ()");
  m.impl("topk_transform", torch::kXPU, &topk_transform);

  m.def("topk_among_blocks(Tensor scores, Tensor lengths, Tensor? blocks, int topk, int block_size=1) -> Tensor");
  m.impl("topk_among_blocks", torch::kXPU, &topk_among_blocks);

  m.def(
      "topk_transform_paged(Tensor scores, Tensor seq_lens, Tensor? page_tables, "
      "Tensor! out_page_indices, int page_size, Tensor metadata) -> ()");
  m.impl("topk_transform_paged", torch::kXPU, &topk_transform_paged);

  m.def(
      "topk_transform_ragged(Tensor scores, Tensor seq_lens, Tensor! out_indices, "
      "Tensor out_offsets, Tensor? row_starts) -> ()");
  m.impl("topk_transform_ragged", torch::kXPU, &topk_transform_ragged);

  m.def("swiglu_gpt_oss_sigmoid_alpha(Tensor x, float alpha, float limit) -> Tensor");
  m.impl("swiglu_gpt_oss_sigmoid_alpha", torch::kXPU, &at::native::xpu::swiglu_gpt_oss_sigmoid_alpha);

  m.def(
      "biased_topk(Tensor input, Tensor? bias, Tensor! output, Tensor! indices, int topk, int scoring_func, int "
      "num_fused_shared_experts, bool renormalize, float routed_scaling_factor, bool "
      "apply_routed_scaling_factor_on_output) -> ()");
  m.impl("biased_topk", torch::kXPU, &at::native::xpu::biased_topk);

  m.def(
      "rotary_embedding(Tensor positions, Tensor query, Tensor key, int head_size, Tensor cos_sin_cache, "
      "bool is_neox) -> (Tensor, Tensor)");
  m.impl("rotary_embedding", torch::kXPU, &at::native::xpu::rotary_embedding);

  m.def(
      "store_cache(Tensor k, Tensor v, Tensor(a!) k_cache, Tensor(b!) v_cache, "
      "Tensor indices) -> ()");
  m.impl("store_cache", torch::kXPU, &at::native::xpu::store_cache);

  m.def(
      "fused_store_cache_flashmla(Tensor input, Tensor(a!) cache, Tensor indices, int page_size, "
      "str layout) -> ()");
  m.impl("fused_store_cache_flashmla", torch::kXPU, &at::native::xpu::fused_store_cache_flashmla);
  // KV-cache canary ops; same argument order as SGLang's CUDA JIT wrappers.
  m.def(
      "kv_canary_plan_entries(Tensor req_pool_indices, Tensor prefix_lens, Tensor req_to_token, "
      "Tensor? full_to_swa_index_mapping, Tensor verify_offsets_scratch, Tensor verify_enable, "
      "Tensor? req_to_verify_expected_tokens, Tensor? req_to_verify_expected_tokens_valid_lens, "
      "Tensor(a!) out_verify_slot_indices, Tensor(b!) out_verify_expected_tokens, "
      "Tensor(c!) out_verify_expected_positions, Tensor(d!) out_verify_prev_slot_indices, "
      "int kv_token_id_vs_position_offset, int swa_window_size) -> ()");
  m.impl("kv_canary_plan_entries", torch::kXPU, &at::native::xpu::kv_canary_plan_entries);
  m.def(
      "kv_canary_verify(Tensor canary_buf, Tensor verify_slot_indices, Tensor verify_expected_tokens, "
      "Tensor verify_expected_positions, Tensor verify_prev_slot_indices, Tensor verify_num_valid, "
      "Tensor verify_enable, int kernel_kind, Tensor(a!) violation_ring, Tensor(b!) violation_write_index, "
      "Tensor(c!) slot_run_counter, Tensor(d!) kernel_run_counter, Tensor real_kv_buf_0, Tensor real_kv_buf_1, "
      "Tensor real_kv_buf_2, Tensor real_kv_buf_3, Tensor real_kv_source_params, int num_sources, "
      "int real_kv_hash_mode, bool check_verify_expected_token) -> ()");
  m.impl("kv_canary_verify", torch::kXPU, &at::native::xpu::kv_canary_verify);
  m.def(
      "kv_canary_write(Tensor(a!) canary_buf, Tensor write_offsets, Tensor write_seed_slot_indices, "
      "Tensor write_num_valid_reqs, Tensor input_ids, Tensor positions, Tensor out_cache_loc, int kernel_kind, "
      "bool enable_write_input_assert, Tensor? expected_input_tokens, Tensor? expected_input_positions, "
      "Tensor(b!) violation_ring, Tensor(c!) violation_write_index, Tensor(d!) slot_run_counter, "
      "Tensor(e!) kernel_run_counter, Tensor enable_chain_position_assert, Tensor real_kv_buf_0, "
      "Tensor real_kv_buf_1, Tensor real_kv_buf_2, Tensor real_kv_buf_3, Tensor real_kv_source_params, "
      "int num_sources, int real_kv_hash_mode) -> ()");
  m.impl("kv_canary_write", torch::kXPU, &at::native::xpu::kv_canary_write);
  m.def(
      "kv_canary_info(Tensor canary_buf, Tensor out_cache_loc, Tensor next_token_ids, Tensor accept_lens, "
      "int has_accept_lens, Tensor temperatures, Tensor top_ps, Tensor top_ks, Tensor min_ps, Tensor(a!) out) -> ()");
  m.impl("kv_canary_info", torch::kXPU, &at::native::xpu::kv_canary_info);

  // KV cache transfer ops
  m.def(
      "transfer_kv_per_layer(Tensor src_k, Tensor(a!) dst_k, Tensor src_v, Tensor(b!) dst_v, "
      "Tensor src_indices, Tensor dst_indices, int item_size, int block_quota, int sgs_per_wg, "
      "int src_row_stride=0, int dst_row_stride=0) -> ()");
  m.impl("transfer_kv_per_layer", torch::kXPU, &transfer_kv_per_layer);

  m.def(
      "transfer_kv_per_layer_mla(Tensor src, Tensor(a!) dst, "
      "Tensor src_indices, Tensor dst_indices, int item_size, int block_quota, int sgs_per_wg, "
      "int src_row_stride=0, int dst_row_stride=0) -> ()");
  m.impl("transfer_kv_per_layer_mla", torch::kXPU, &transfer_kv_per_layer_mla);

  m.def(
      "transfer_kv_all_layer(Tensor src_k_layers, Tensor(a!) dst_k_layers, "
      "Tensor src_v_layers, Tensor(b!) dst_v_layers, "
      "Tensor src_indices, Tensor dst_indices, int item_size, int num_layers, "
      "int block_quota, int sgs_per_wg, "
      "int src_row_stride=0, int dst_row_stride=0) -> ()");
  m.impl("transfer_kv_all_layer", torch::kXPU, &transfer_kv_all_layer);

  m.def(
      "transfer_kv_all_layer_mla(Tensor src_layers, Tensor(a!) dst_layers, "
      "Tensor src_indices, Tensor dst_indices, int item_size, int num_layers, "
      "int block_quota, int sgs_per_wg, "
      "int src_row_stride=0, int dst_row_stride=0) -> ()");
  m.impl("transfer_kv_all_layer_mla", torch::kXPU, &transfer_kv_all_layer_mla);

  m.def(
      "transfer_kv_all_layer_lf_ph(Tensor src_k_layers, Tensor(a!) dst_k, "
      "Tensor src_v_layers, Tensor(b!) dst_v, "
      "Tensor src_indices, Tensor dst_indices, int item_size, int dst_layout_dim, "
      "int num_layers, int page_size, int head_num, int block_quota, int sgs_per_wg, "
      "int src_row_stride=0, int dst_row_stride=0) -> ()");
  m.impl("transfer_kv_all_layer_lf_ph", torch::kXPU, &transfer_kv_all_layer_lf_ph);

  m.def(
      "transfer_kv_per_layer_ph_lf(Tensor src_k, Tensor(a!) dst_k, "
      "Tensor src_v, Tensor(b!) dst_v, "
      "Tensor src_indices, Tensor dst_indices, int layer_id, int item_size, int src_layout_dim, "
      "int page_size, int head_num, int block_quota, int sgs_per_wg, "
      "int src_row_stride=0, int dst_row_stride=0) -> ()");
  m.impl("transfer_kv_per_layer_ph_lf", torch::kXPU, &transfer_kv_per_layer_ph_lf);

  m.def(
      "transfer_kv_per_layer_pf_lf(Tensor src_k, Tensor(a!) dst_k, Tensor src_v, Tensor(b!) dst_v, "
      "Tensor src_indices, Tensor dst_indices, int layer_id, int item_size, int src_layout_dim, "
      "int block_quota, int sgs_per_wg, "
      "int src_row_stride=0, int dst_row_stride=0) -> ()");
  m.impl("transfer_kv_per_layer_pf_lf", torch::kXPU, &transfer_kv_per_layer_pf_lf);

  m.def(
      "transfer_kv_all_layer_lf_pf(Tensor src_k_layers, Tensor(a!) dst_k, "
      "Tensor src_v_layers, Tensor(b!) dst_v, "
      "Tensor src_indices, Tensor dst_indices, int item_size, int dst_layout_dim, "
      "int num_layers, int block_quota, int sgs_per_wg, "
      "int src_row_stride=0, int dst_row_stride=0) -> ()");
  m.impl("transfer_kv_all_layer_lf_pf", torch::kXPU, &transfer_kv_all_layer_lf_pf);

  m.def(
      "transfer_kv_per_layer_mla_pf_lf(Tensor src, Tensor(a!) dst, "
      "Tensor src_indices, Tensor dst_indices, int layer_id, int item_size, int src_layout_dim, "
      "int block_quota, int sgs_per_wg, "
      "int src_row_stride=0, int dst_row_stride=0) -> ()");
  m.impl("transfer_kv_per_layer_mla_pf_lf", torch::kXPU, &transfer_kv_per_layer_mla_pf_lf);

  m.def(
      "transfer_kv_all_layer_mla_lf_pf(Tensor src_layers, Tensor(a!) dst, "
      "Tensor src_indices, Tensor dst_indices, int item_size, int dst_layout_dim, "
      "int num_layers, int block_quota, int sgs_per_wg, "
      "int src_row_stride=0, int dst_row_stride=0) -> ()");
  m.impl("transfer_kv_all_layer_mla_lf_pf", torch::kXPU, &transfer_kv_all_layer_mla_lf_pf);

  // HiCache page_unified host layout: load takes TOKEN ids, write-back takes PAGE ids.
  m.def(
      "transfer_kv_per_layer_page_unified_lf(Tensor src, Tensor(a!) dst_k, Tensor(b!) dst_v, "
      "Tensor src_indices, Tensor dst_indices, int layer_id, int num_layers, "
      "int num_groups, int page_size, int group_bytes, "
      "int block_quota, int sgs_per_wg, int dst_row_stride=0) -> ()");
  m.impl("transfer_kv_per_layer_page_unified_lf", torch::kXPU, &transfer_kv_per_layer_page_unified_lf);

  m.def(
      "transfer_kv_all_layer_lf_page_unified(Tensor src_k_layers, Tensor src_v_layers, "
      "Tensor(a!) dst, Tensor src_pages, Tensor dst_pages, int num_layers, "
      "int num_groups, int page_size, int group_bytes, "
      "int block_quota, int sgs_per_wg, int src_row_stride=0) -> ()");
  m.impl("transfer_kv_all_layer_lf_page_unified", torch::kXPU, &transfer_kv_all_layer_lf_page_unified);

  m.def(
      "transfer_kv_per_layer_mla_page_unified_lf(Tensor src, Tensor(a!) dst, "
      "Tensor src_indices, Tensor dst_indices, int layer_id, int num_layers, "
      "int page_size, int row_bytes, int block_quota, int sgs_per_wg, "
      "int dst_row_stride=0) -> ()");
  m.impl("transfer_kv_per_layer_mla_page_unified_lf", torch::kXPU, &transfer_kv_per_layer_mla_page_unified_lf);

  m.def(
      "transfer_kv_all_layer_mla_lf_page_unified(Tensor src_layers, Tensor(a!) dst, "
      "Tensor src_pages, Tensor dst_pages, int num_layers, int page_size, "
      "int row_bytes, int block_quota, int sgs_per_wg, int src_row_stride=0) -> ()");
  m.impl("transfer_kv_all_layer_mla_lf_page_unified", torch::kXPU, &transfer_kv_all_layer_mla_lf_page_unified);

  // GGUF prepared weights (sgl_kernel_ops.h), not tied to the optional MoE build.
  m.def("gguf_q8_0_prepare(Tensor raw_qweight, Tensor! weights, Tensor! scales) -> ()");
  m.impl("gguf_q8_0_prepare", torch::kXPU, &gguf_q8_0_prepare);
  m.def("gguf_q4_k_prepare(Tensor raw_qweight, Tensor! low, Tensor! meta) -> ()");
  m.impl("gguf_q4_k_prepare", torch::kXPU, &gguf_q4_k_prepare);
  m.def("gguf_q5_k_prepare(Tensor raw_qweight, Tensor! low, Tensor! meta, Tensor! high) -> ()");
  m.impl("gguf_q5_k_prepare", torch::kXPU, &gguf_q5_k_prepare);
  m.def("gguf_q6_k_prepare(Tensor raw_qweight, Tensor! low, Tensor! scales, Tensor! high, Tensor! d) -> ()");
  m.impl("gguf_q6_k_prepare", torch::kXPU, &gguf_q6_k_prepare);
  m.def("gguf_q8_0_dequantize(Tensor(a!) output, Tensor weights, Tensor scales) -> ()");
  m.impl("gguf_q8_0_dequantize", torch::kXPU, &gguf_q8_0_dequantize);
  m.def("gguf_q4_k_dequantize(Tensor(a!) output, Tensor low, Tensor meta) -> ()");
  m.impl("gguf_q4_k_dequantize", torch::kXPU, &gguf_q4_k_dequantize);
  m.def("gguf_q5_k_dequantize(Tensor(a!) output, Tensor low, Tensor meta, Tensor high) -> ()");
  m.impl("gguf_q5_k_dequantize", torch::kXPU, &gguf_q5_k_dequantize);
  m.def("gguf_q6_k_dequantize(Tensor(a!) output, Tensor low, Tensor scales, Tensor high, Tensor d) -> ()");
  m.impl("gguf_q6_k_dequantize", torch::kXPU, &gguf_q6_k_dequantize);
  m.def("gguf_q8_0_gemv(Tensor(a!) output, Tensor input, Tensor weights, Tensor scales) -> ()");
  m.impl("gguf_q8_0_gemv", torch::kXPU, &gguf_q8_0_gemv);
  m.def("gguf_q4_k_gemv(Tensor(a!) output, Tensor input, Tensor low, Tensor meta) -> ()");
  m.impl("gguf_q4_k_gemv", torch::kXPU, &gguf_q4_k_gemv);
  m.def("gguf_q5_k_gemv(Tensor(a!) output, Tensor input, Tensor low, Tensor meta, Tensor high) -> ()");
  m.impl("gguf_q5_k_gemv", torch::kXPU, &gguf_q5_k_gemv);
  m.def("gguf_q6_k_gemv(Tensor(a!) output, Tensor input, Tensor low, Tensor scales, Tensor high, Tensor d) -> ()");
  m.impl("gguf_q6_k_gemv", torch::kXPU, &gguf_q6_k_gemv);

  // Mamba HiCache state transfer (single fused copy per page; no K/V split)
  m.def(
      "transfer_kv_mamba_pf_lf(Tensor src, Tensor(a!) dst, "
      "Tensor src_indices, Tensor dst_indices, int layer_id, int item_size, int src_layout_dim) -> ()");
  m.impl("transfer_kv_mamba_pf_lf", torch::kXPU, &transfer_kv_mamba_pf_lf);

  m.def(
      "transfer_kv_mamba_lf_pf(Tensor src_layers, Tensor(a!) dst, "
      "Tensor src_indices, Tensor dst_indices, int item_size, int dst_layout_dim, int num_layers) -> ()");
  m.impl("transfer_kv_mamba_lf_pf", torch::kXPU, &transfer_kv_mamba_lf_pf);

#ifdef USE_MOE
  m.def(
      "moe_fused_gate(Tensor input, Tensor? bias, int num_expert_group, int topk_group, int topk, int "
      "num_fused_shared_experts, int scoring_func, bool renormalize, float routed_scaling_factor, bool "
      "apply_routed_scaling_factor_on_output) -> "
      "(Tensor[])");
  m.impl("moe_fused_gate", torch::kXPU, &moe_fused_gate);
  m.def("moe_sum_reduce(Tensor input, Tensor output, float routed_scaling_factor) -> ()");
  m.impl("moe_sum_reduce", torch::kXPU, &moe_sum_reduce);
  m.def(
      "moe_align_block_size(Tensor topk_ids, int num_experts, int block_size, Tensor! sorted_token_ids, Tensor! "
      "experts_ids, Tensor! num_tokens_post_pad, Tensor! cumsum_buffer, bool "
      "pad_sorted_token_ids) -> ()");
  m.impl("moe_align_block_size", torch::kXPU, &moe_align_block_size);

  m.def("moe_sum(Tensor input, Tensor! output) -> ()");
  m.impl("moe_sum", torch::kXPU, &moe_sum);

  m.def(
      "paged_experts_decide(Tensor topk, Tensor weights, Tensor(a!) step, Tensor(b!) slot_expert, "
      "Tensor(c!) expert_slot, Tensor(d!) slot_lastuse, Tensor(e!) src, Tensor(f!) dst, Tensor(g!) count, "
      "Tensor(h!) run_ids, Tensor(i!) run_w) -> ()");
  m.impl("paged_experts_decide", torch::kXPU, &paged_experts_decide);
  // gpus holds the addresses of the tables the gather writes.
  m.def(
      "paged_experts_gather(Tensor hosts, Tensor(a!) gpus, Tensor row_bytes, Tensor src, Tensor dst, "
      "Tensor count, int blocks=256) -> ()");
  m.impl("paged_experts_gather", torch::kXPU, &paged_experts_gather);

// Xe20 only kernels
#if SYCL_INTEL_TARGET == 20
  m.def(
      "moe_grouped_mm_nt_xe20(Tensor! output, Tensor activations, Tensor weights, Tensor? bias, Tensor "
      "total_rows_for_experts, int n_experts, int activation_type, bool fuse_act, float gemm1_alpha=1.702, float "
      "gemm1_limit=7.0) -> ()");
  m.impl("moe_grouped_mm_nt_xe20", torch::kXPU, &moe_grouped_mm_nt_xe20);

  m.def(
      "moe_grouped_mm_nt_xe20_w4a16(Tensor! output, Tensor activations, Tensor packed_weights, Tensor scales, "
      "Tensor? zeros, Tensor? bias, Tensor rows_per_expert, int n_experts, bool is_int4, int group_size) -> ()");
  m.impl("moe_grouped_mm_nt_xe20_w4a16", torch::kXPU, &moe_grouped_mm_nt_xe20_w4a16);
  m.def(
      "gguf_q8_0_grouped_mm(Tensor! output, Tensor input, Tensor weights, Tensor scales, "
      "Tensor rows_per_expert) -> ()");
  m.impl("gguf_q8_0_grouped_mm", torch::kXPU, &gguf_q8_0_grouped_mm);
  m.def("gguf_q4_k_grouped_mm(Tensor! output, Tensor input, Tensor low, Tensor meta, Tensor rows_per_expert) -> ()");
  m.impl("gguf_q4_k_grouped_mm", torch::kXPU, &gguf_q4_k_grouped_mm);
  m.def(
      "gguf_q5_k_grouped_mm(Tensor! output, Tensor input, Tensor low, Tensor meta, Tensor high, "
      "Tensor rows_per_expert) -> ()");
  m.impl("gguf_q5_k_grouped_mm", torch::kXPU, &gguf_q5_k_grouped_mm);
  m.def(
      "gguf_q6_k_grouped_mm(Tensor! output, Tensor input, Tensor low, Tensor scales, Tensor high, Tensor d, "
      "Tensor rows_per_expert) -> ()");
  m.impl("gguf_q6_k_grouped_mm", torch::kXPU, &gguf_q6_k_grouped_mm);

  m.def(
      "moe_grouped_mm_nt_xe20_w8a16(Tensor! output, Tensor activations, Tensor weights, "
      "Tensor weight_scales, Tensor? bias, Tensor total_rows_for_experts, int n_experts) -> ()");
  m.impl("moe_grouped_mm_nt_xe20_w8a16", torch::kXPU, &moe_grouped_mm_nt_xe20_w8a16);

  m.def(
      "moe_quantize_int8_rows(Tensor input, Tensor(a!) output_q, Tensor(b!)? output_s, "
      "Tensor? static_scale, Tensor? rows_per_expert) -> ()");
  m.impl("moe_quantize_int8_rows", torch::kXPU, &moe_quantize_int8_rows);

  m.def(
      "moe_grouped_mm_nt_xe20_int8_w8a8(Tensor! output, Tensor activations, Tensor act_scales, "
      "Tensor weights, Tensor weight_scales, Tensor? bias, Tensor total_rows_for_experts, int n_experts) -> ()");
  m.impl("moe_grouped_mm_nt_xe20_int8_w8a8", torch::kXPU, &moe_grouped_mm_nt_xe20_int8_w8a8);
#endif  // Xe20 only kernels

// Xe35 (CRI) only kernels
#if SYCL_INTEL_TARGET == 35
  m.def(
      "moe_grouped_mm_nt_xe35(Tensor! output, Tensor activations, Tensor weights, Tensor? bias, Tensor "
      "total_rows_for_experts, int n_experts, int activation_type, bool fuse_act, "
      "float gemm1_alpha=1.702, float gemm1_limit=7.0) -> ()");
  m.impl("moe_grouped_mm_nt_xe35", torch::kXPU, &moe_grouped_mm_nt_xe35);
  m.def(
      "moe_grouped_mm_nt_xe35_mxfp4_w4a16(Tensor! output, Tensor activations, Tensor packed_weights, Tensor scales, "
      "Tensor? bias, Tensor total_rows_for_experts, int n_experts, int activation_type, bool fuse_act, "
      "float gemm1_alpha=1.702, float gemm1_limit=7.0) -> ()");
  m.impl("moe_grouped_mm_nt_xe35_mxfp4_w4a16", torch::kXPU, &moe_grouped_mm_nt_xe35_mxfp4_w4a16);
  m.def("dsv3_router_gemm(Tensor! output, Tensor mat_a, Tensor mat_b) -> ()");
  m.impl("dsv3_router_gemm", torch::kXPU, &dsv3_router_gemm_xpu);
  m.def("dsv3_fused_a_gemm(Tensor! output, Tensor mat_a, Tensor mat_b) -> ()");
  m.impl("dsv3_fused_a_gemm", torch::kXPU, &dsv3_fused_a_gemm_xpu);
  m.def(
      "fp8_scaled_mm(Tensor mat_a, Tensor mat_b, Tensor scales_a, Tensor scales_b, ScalarType out_dtype, Tensor? "
      "bias) -> Tensor");
  m.impl("fp8_scaled_mm", torch::kXPU, &fp8_scaled_mm_xpu);
  m.def(
      "fp8_blockwise_scaled_mm(Tensor mat_a, Tensor mat_b, Tensor scales_a, Tensor scales_b, ScalarType out_dtype)"
      " -> Tensor");
  m.impl("fp8_blockwise_scaled_mm", torch::kXPU, &fp8_blockwise_scaled_mm);
  m.def("cutlass_scaled_fp4_mm(Tensor! D, Tensor A, Tensor B, Tensor A_sf, Tensor B_sf, Tensor? alpha) -> ()");
  m.impl("cutlass_scaled_fp4_mm", torch::kXPU, &cutlass_scaled_fp4_mm);
  m.def(
      "mxfp4_blockwise_scaled_grouped_mm(Tensor! output, Tensor! a_ptrs, Tensor! b_ptrs, Tensor! out_ptrs, "
      "Tensor! a_scales_ptrs, Tensor! b_scales_ptrs, Tensor a, Tensor b, Tensor scales_a, Tensor scales_b, "
      "Tensor problem_sizes, Tensor expert_offsets, Tensor workspace) -> ()");
  m.impl("mxfp4_blockwise_scaled_grouped_mm", torch::kXPU, &mxfp4_blockwise_scaled_grouped_mm);

  m.def(
      "fp8_blockwise_scaled_grouped_mm(Tensor! output, Tensor! a_ptrs, Tensor! b_ptrs, Tensor! out_ptrs, "
      "Tensor! a_scales_ptrs, Tensor! b_scales_ptrs, Tensor a, Tensor b, Tensor scales_a, Tensor scales_b, "
      "Tensor stride_a, Tensor stride_b, Tensor stride_c, Tensor layout_sfa, Tensor layout_sfb, "
      "Tensor problem_sizes, Tensor expert_offsets, Tensor workspace) -> ()");
  m.impl("fp8_blockwise_scaled_grouped_mm", torch::kXPU, &fp8_blockwise_scaled_grouped_mm);
#endif  // Xe35 only kernels

  m.def(
      "prepare_moe_input(Tensor topk_ids, Tensor! expert_offsets, Tensor? blockscale_offsets, Tensor! problem_sizes1,"
      " Tensor! problem_sizes2, Tensor! input_permutation, Tensor! output_permutation, int num_experts, int n, int k)"
      " -> ()");
  m.impl("prepare_moe_input", torch::kXPU, &prepare_moe_input);
  m.def(
      "prepare_moe_input_small(Tensor input, Tensor topk_ids, Tensor! expert_counts, Tensor! output_permutation, "
      "Tensor! output) -> ()");
  m.impl("prepare_moe_input_small", torch::kXPU, &prepare_moe_input_small);
  m.def("scatter_tokens_to_experts(Tensor input, Tensor src2dst_map, Tensor! output) -> ()");
  m.impl("scatter_tokens_to_experts", torch::kXPU, &scatter_tokens_to_experts);
  m.def(
      "apply_shuffle_mul_sum(Tensor input, Tensor! output, Tensor permutation, float routed_scaling_factor, Tensor? "
      "factors) -> ()");
  m.impl("apply_shuffle_mul_sum", torch::kXPU, &apply_shuffle_mul_sum);
#endif  // USE_MOE

#if SYCL_INTEL_TARGET == 20
  m.def("fp8_w8a16_mm_xe20(Tensor! output, Tensor input, Tensor weight, Tensor weight_scale, Tensor? bias) -> ()");
  m.impl("fp8_w8a16_mm_xe20", torch::kXPU, &fp8_w8a16_mm_xe20);
#endif  // SYCL_INTEL_TARGET == 20

  m.def("merge_state_v2(Tensor v_a, Tensor s_a, Tensor v_b, Tensor s_b, Tensor! v_merged, Tensor! s_merged) -> ()");
  m.impl("merge_state_v2", torch::kXPU, &merge_state_v2);
  m.def("merge_state(Tensor v_a, Tensor s_a, Tensor v_b, Tensor s_b, Tensor! v_merged, Tensor! s_merged) -> ()");
  m.impl("merge_state", torch::kXPU, &merge_state);

  /*
   * Inkling short convolution
   */
  m.def(
      "inkling_sconv_forward(Tensor x, Tensor weight, Tensor sconv_cache, Tensor cache_mask, Tensor safe_idx, "
      "Tensor cu, Tensor si, bool silu_activation, bool use_residual, bool is_decode) -> Tensor");
  m.impl("inkling_sconv_forward", torch::kXPU, &inkling_sconv_forward);

  m.def(
      "inkling_update_sconv_cache(Tensor x, Tensor(a!) sconv_cache, Tensor cache_indices, "
      "Tensor has_initial_state, Tensor query_start_loc) -> ()");
  m.impl("inkling_update_sconv_cache", torch::kXPU, &inkling_update_sconv_cache);

  m.def(
      "inkling_fused_decode_update_sconv(Tensor x, Tensor weight, Tensor(a!) sconv_cache, "
      "Tensor cache_indices, Tensor cache_mask, bool silu_activation, bool use_residual, "
      "Tensor? track_mask=None, Tensor? track_indices=None) -> Tensor");
  m.impl("inkling_fused_decode_update_sconv", torch::kXPU, &inkling_fused_decode_update_sconv);

  m.def(
      "inkling_gather_scatter_sconv_cache(Tensor hidden_states, Tensor(a!) sconv_cache, "
      "Tensor track_conv_indices, Tensor mask, Tensor dst_indices) -> ()");
  m.impl("inkling_gather_scatter_sconv_cache", torch::kXPU, &inkling_gather_scatter_sconv_cache);

  m.def(
      "inkling_draft_extend_sconv_cache(Tensor hidden_states, Tensor(a!) sconv_cache, Tensor cache_indices, "
      "Tensor num_accepted_tokens, int draft_token_num, bool do_tracking, Tensor? crossed=None, "
      "Tensor? track_step=None, Tensor? mamba_track_indices=None) -> ()");
  m.impl("inkling_draft_extend_sconv_cache", torch::kXPU, &inkling_draft_extend_sconv_cache);

  m.def(
      "inkling_fused_decode_sconv_metadata(int B, Tensor cache_indices, "
      "Tensor(a!)? query_start_loc_out=None, Tensor(b!)? has_initial_state_out=None, "
      "Tensor(c!)? cache_mask_out=None, Tensor(d!)? safe_idx_out=None, "
      "Tensor(e!)? cu_out=None, Tensor(f!)? si_out=None) -> "
      "(Tensor(a!), Tensor(b!), Tensor(c!), Tensor(d!), Tensor(e!), Tensor(f!))");
  m.impl("inkling_fused_decode_sconv_metadata", torch::kXPU, &inkling_fused_decode_sconv_metadata);

  m.def(
      "inkling_fused_extend_sconv_metadata(int B, int T, Tensor cache_indices, int his_mode, "
      "Tensor? extend_seq_lens=None, Tensor? his_src=None, int draft_token_num=1, "
      "Tensor(a!)? query_start_loc_out=None, Tensor(b!)? has_initial_state_out=None, "
      "Tensor(c!)? cache_mask_out=None, Tensor(d!)? safe_idx_out=None, "
      "Tensor(e!)? cu_out=None, Tensor(f!)? si_out=None) -> "
      "(Tensor(a!), Tensor(b!), Tensor(c!), Tensor(d!), Tensor(e!), Tensor(f!))");
  m.impl("inkling_fused_extend_sconv_metadata", torch::kXPU, &inkling_fused_extend_sconv_metadata);

  m.def(
      "inkling_track_conv_indices(Tensor query_start_loc, Tensor mamba_track_seqlens, Tensor extend_prefix_lens, "
      "int width_minus_one, int chunk_size, int total_tokens) -> Tensor");
  m.impl("inkling_track_conv_indices", torch::kXPU, &inkling_track_conv_indices);

  m.def(
      "inkling_save_intermediate_conv_windows(Tensor sconv_cache, Tensor hidden_states, Tensor cache_indices, "
      "Tensor(a!) intermediate_out, int batch_size, int draft_token_num) -> ()");
  m.impl("inkling_save_intermediate_conv_windows", torch::kXPU, &inkling_save_intermediate_conv_windows);

  /*
   * Inkling fused attention prologue
   */
  m.def(
      "inkling_attn_prologue_verify(Tensor qkvr, Tensor k_cache, Tensor v_cache, "
      "Tensor cache_indices, Tensor cache_mask, Tensor k_weight, Tensor v_weight, "
      "Tensor(a!) k_inter, Tensor(a!) v_inter, Tensor q_gamma, Tensor k_gamma, float eps, "
      "Tensor loc, Tensor(a!) k_buf, Tensor(a!) v_buf, int q_off, int k_off, int v_off, "
      "int dq, int dkv, int draft_token_num, bool silu_activation, bool use_residual, "
      "bool do_store) -> (Tensor, Tensor, Tensor)");
  m.impl("inkling_attn_prologue_verify", torch::kXPU, &inkling_attn_prologue_verify);

  m.def(
      "inkling_attn_prologue_decode(Tensor qkvr, Tensor(a!) k_cache, Tensor(a!) v_cache, "
      "Tensor cache_indices, Tensor cache_mask, Tensor k_weight, Tensor v_weight, "
      "Tensor? track_mask, Tensor? track_indices, Tensor q_gamma, Tensor k_gamma, float eps, "
      "Tensor loc, Tensor(a!) k_buf, Tensor(a!) v_buf, int q_off, int k_off, int v_off, "
      "int dq, int dkv, bool silu_activation, bool use_residual, bool do_store) "
      "-> (Tensor, Tensor, Tensor)");
  m.impl("inkling_attn_prologue_decode", torch::kXPU, &inkling_attn_prologue_decode);

  m.def(
      "inkling_attn_prologue_extend(Tensor qkvr, Tensor(a!) k_cache, Tensor(a!) v_cache, "
      "Tensor cache_indices, Tensor cache_mask, Tensor has_initial_state, Tensor cu, Tensor si, "
      "Tensor k_weight, Tensor v_weight, Tensor? track_rows, Tensor? track_mask, Tensor? track_dst, "
      "Tensor q_gamma, Tensor k_gamma, float eps, Tensor loc, Tensor(a!) k_buf, Tensor(a!) v_buf, "
      "int q_off, int k_off, int v_off, int dq, int dkv, bool silu_activation, "
      "bool use_residual, bool do_store, bool do_cache_update) -> (Tensor, Tensor, Tensor)");
  m.impl("inkling_attn_prologue_extend", torch::kXPU, &inkling_attn_prologue_extend);

  /*
   * From cutlass attention
   */
#ifdef USE_FMHA
  m.def(
      "fwd(Tensor   q,"
      "    Tensor   k,"
      "    Tensor   v,"
      "    Tensor?  q_v,"
      "    Tensor  cu_seqlens_q,"
      "    Tensor  cu_seqlens_k,"
      "    int     max_seqlen_q,"
      "    int     max_seqlen_k,"
      "    Tensor?  page_table,"
      "    Tensor?  kv_batch_idx,"
      "    Tensor?  leftpad_k,"
      "    Tensor?  rotary_cos,"
      "    Tensor?  rotary_sin,"
      "    Tensor?  seqlens_rotary,"
      "    Tensor?  q_descale,"
      "    Tensor?  k_descale,"
      "    Tensor?  v_descale,"
      "    float    softmax_scale,"
      "    Tensor?  sinks,"
      "    bool     is_causal,"
      "    int      window_size_left,"
      "    int      window_size_right,"
      "    float    softcap,"
      "    bool     is_rotary_interleaved,"
      "    Tensor?  scheduler_metadata,"
      "    int      num_kv_splits,"
      "    bool?    pack_gqa,"
      "    int      sm_margin,"
      "    Tensor(a!)? out,"
      "    bool     return_softmax_lse,"
      "    Tensor?  rel_bias=None,"
      "    bool     rel_bias_is_sheared=False,"
      "    Tensor?  bidirectional_block_ids=None,"
      "    Tensor?  alibi_slopes=None,"
      "    Tensor?  seqused_q=None,"
      "    Tensor?  seqused_k=None) -> (Tensor(a!), Tensor?)");
  m.impl("fwd", torch::kXPU, make_pytorch_shim(&mha_fwd));
  m.def(
      "mha_decode_max_nosplit_seqlen_k(int page_size, int head_size_v, bool has_sinks=False) -> int",
      &mha_decode_max_nosplit_seqlen_k);
#endif  // USE_FMHA

#ifdef USE_MLA
  m.def("flash_mla_decode_get_workspace_size", &flash_mla_decode_get_workspace_size);

  m.def(
      "flash_mla_decode(Tensor(a!) out, Tensor(b!)? lse, Tensor! q_nope, Tensor! q_pe, Tensor! kv_c_and_k_pe_cache, "
      "Tensor! seq_lens, Tensor! "
      "page_table, Tensor! workspace, float sm_scale, int num_kv_splits) -> ()");
  m.impl("flash_mla_decode", torch::kXPU, &flash_mla_decode);

  m.def(
      "flash_mla_sparse_decode(Tensor! out, Tensor! lse_out, Tensor! q, Tensor! k_cache, "
      "Tensor! indices, Tensor? topk_length, "
      "Tensor? extra_k_cache, Tensor? extra_indices, Tensor? extra_topk_length, "
      "Tensor? attn_sink, float sm_scale, int head_dim_v, bool is_fp8_kvcache) -> ()");
  m.impl("flash_mla_sparse_decode", torch::kXPU, &flash_mla_sparse_decode);

  m.def("flash_mla_prefill_get_workspace_size", &flash_mla_prefill_get_workspace_size);

  m.def(
      "flash_mla_prefill(Tensor(a!) out, Tensor(b!)? lse, Tensor! q_nope, Tensor! q_pe, Tensor! kv_c_and_k_pe_cache, "
      "Tensor! cu_seqlens_q, Tensor! seq_lens, int max_seqlen_q, "
      "Tensor! page_table, Tensor! workspace, float sm_scale, bool causal, int num_kv_splits) -> ()");
  m.impl("flash_mla_prefill", torch::kXPU, &flash_mla_prefill);

  m.def(
      "flash_mla_sparse_prefill(Tensor! out, Tensor! max_logits, Tensor! lse, Tensor! q, Tensor! kv, "
      "Tensor! indices, float sm_scale, int head_dim_v, "
      "Tensor? attn_sink=None, Tensor? topk_length=None) -> ()");
  m.impl("flash_mla_sparse_prefill", torch::kXPU, &flash_mla_sparse_prefill);
#endif  // USE_MLA

  /*
   * From quantization ops
   */
  m.def(
      "sgl_per_token_group_quant_8bit(Tensor input, Tensor output_q, Tensor output_s, int group_size,"
      " float eps, float fp8_min, float fp8_max, bool scale_ue8m0) -> ()");
  m.impl("sgl_per_token_group_quant_8bit", torch::kXPU, &at::native::xpu::sgl_per_token_group_quant_8bit);
  m.def(
      "sgl_per_token_group_quant_8bit_v2(Tensor input, Tensor output_q, Tensor output_s, int group_size,"
      " float eps, float fp8_min, float fp8_max, bool scale_ue8m0, bool fuse_silu_and_mul, Tensor? masked_m) -> ()");
  m.impl("sgl_per_token_group_quant_8bit_v2", torch::kXPU, &at::native::xpu::sgl_per_token_group_quant_8bit_v2);
  m.def(
      "sgl_per_token_group_quant_fp4(Tensor input, Tensor output_q, Tensor output_s, int group_size,"
      " float eps, Tensor? input_secondary=None) -> ()");
  m.impl("sgl_per_token_group_quant_fp4", torch::kXPU, &at::native::xpu::sgl_per_token_group_quant_fp4);
  m.def("sgl_per_tensor_quant_fp8(Tensor input, Tensor output_q, Tensor output_s, bool is_static) -> ()");
  m.impl("sgl_per_tensor_quant_fp8", torch::kXPU, &sgl_per_tensor_quant_fp8);

  m.def("sgl_per_token_quant_fp8(Tensor input, Tensor(a!) output_q, Tensor(b!) output_s) -> ()");
  m.impl("sgl_per_token_quant_fp8", torch::kXPU, &sgl_per_token_quant_fp8);
  m.def(
      "fused_q_indexer_rope_hadamard_quant(Tensor q_input, Tensor(a!) q_fp8, Tensor weight, Tensor(b!) "
      "weights_out, float weight_scale, Tensor rope_cache, Tensor positions) -> ()");
  m.impl("fused_q_indexer_rope_hadamard_quant", torch::kXPU, &fused_q_indexer_rope_hadamard_quant);
  m.def(
      "fused_q_indexer_rope_hadamard_fp4_quant(Tensor q_input, Tensor weight, float weight_scale, "
      "Tensor freqs_cis, Tensor positions) -> (Tensor, Tensor, Tensor)");
  m.impl("fused_q_indexer_rope_hadamard_fp4_quant", torch::kXPU, &fused_q_indexer_rope_hadamard_fp4_quant);
  m.def(
      "index_q_rope_pack_weights(Tensor input, Tensor freqs_cis, Tensor positions, Tensor head_weights, "
      "float weight_scale) -> (Tensor, Tensor, Tensor)");
  m.impl("index_q_rope_pack_weights", torch::kXPU, &index_q_rope_pack_weights);
  m.def(
      "index_k_norm_rope_pack_store(Tensor input, Tensor norm_weight, float eps, Tensor freqs_cis, "
      "Tensor positions, Tensor loc, Tensor(a!) cache, int ratio) -> ()");
  m.impl("index_k_norm_rope_pack_store", torch::kXPU, &index_k_norm_rope_pack_store);

  /*
   * Indexed modulation (per-row gather of shift/scale/gate by index)
   */
  m.def("indexed_scale_shift_bf16_(Tensor! x, Tensor shift, Tensor scale, Tensor indices) -> ()");
  m.impl("indexed_scale_shift_bf16_", torch::kXPU, &indexed_scale_shift_bf16_);
  m.def("indexed_gate_bf16_(Tensor! x, Tensor gate, Tensor other, Tensor indices) -> ()");
  m.impl("indexed_gate_bf16_", torch::kXPU, &indexed_gate_bf16_);

  /*
   * From fused qk norm rope
   */
  m.def(
      "fused_qk_norm_rope(Tensor! qkv, int num_heads_q, int num_heads_k, int num_heads_v, int head_dim, "
      "float eps, Tensor! q_weight, Tensor! k_weight, float base, bool is_neox, Tensor! position_ids, "
      "float factor, float low, float high, float attention_factor, int rotary_dim) -> ()");
  m.impl("fused_qk_norm_rope", torch::kXPU, &at::native::xpu::fused_qk_norm_rope);
  m.def(
      "fused_inplace_qknorm_rope(Tensor! q, Tensor! k, Tensor q_weight, Tensor k_weight, "
      "Tensor cos_sin_cache, Tensor positions, bool is_neox, float eps, int head_dim=0, int rope_dim=0, "
      "bool round_norm_before_rope=False) -> ()");
  m.impl("fused_inplace_qknorm_rope", torch::kXPU, &at::native::xpu::fused_inplace_qknorm_rope);
  m.def(
      "fused_q_norm_rope(Tensor q_input, Tensor! q_output, Tensor freqs_cis, Tensor positions, "
      "float eps, bool apply_norm=True) -> ()");
  m.impl("fused_q_norm_rope", torch::kXPU, &at::native::xpu::fused_q_norm_rope);
  m.def(
      "fused_k_norm_rope_flashmla(Tensor kv, Tensor kv_weight, Tensor freqs_cis, Tensor positions, "
      "Tensor out_loc, Tensor! kvcache, float eps, int page_size, str layout=\"v4\") -> ()");
  m.impl("fused_k_norm_rope_flashmla", torch::kXPU, &at::native::xpu::fused_k_norm_rope_flashmla);
  /*
   * Fused QK RoPE (no RMS_Norm)
   */
  m.def(
      "fused_qk_rope(Tensor! qkv, int num_heads_q, int num_heads_k, int num_heads_v, int head_dim, "
      "Tensor! q_weight, Tensor! k_weight, float base, bool is_neox, Tensor! position_ids, "
      "float factor, float low, float high, float attention_factor, int rotary_dim) -> ()");
  m.impl("fused_qk_rope", torch::kXPU, &at::native::xpu::fused_qk_rope);

  m.def(
      "fused_qk_rope_with_cos_sin_cache_inplace(Tensor! q, Tensor! k, Tensor! cos_sin_cache, Tensor! positions, int "
      "rope_dim, "
      "bool is_neox) -> ()");
  m.impl(
      "fused_qk_rope_with_cos_sin_cache_inplace",
      torch::kXPU,
      &at::native::xpu::fused_qk_rope_with_cos_sin_cache_inplace);

  m.def(
      "multimodal_rotary_embedding(Tensor! query, Tensor! key, Tensor cos_sin_cache, Tensor positions, "
      "int[] mrope_section, int head_size, int rotary_dim, bool mrope_interleaved, bool mrope_interleaved_glm, "
      "bool is_neox_style, Tensor? axis_map) -> ()");
  m.impl("multimodal_rotary_embedding", torch::kXPU, &at::native::xpu::multimodal_rotary_embedding);

  /* utils */
  m.def("query_device(int device_id) -> (int, int)");
  m.impl("query_device", c10::DispatchKey::BackendSelect, &query_device);

  /* HC SPLIT SINKHORN */
  m.def(
      "hc_split_sinkhorn(Tensor mixes, Tensor hc_scale, Tensor hc_base, "
      "Tensor! pre, Tensor! post, Tensor! comb, "
      "int hc_mult, int sinkhorn_iters, float eps) -> ()");
  m.impl("hc_split_sinkhorn", torch::kXPU, &hc_split_sinkhorn);

  /* FUSED HC HEAD */
  m.def(
      "fused_hc_head(Tensor x, Tensor hc_fn, Tensor hc_scale, Tensor hc_base, float norm_eps, float hc_eps) -> Tensor");
  m.impl("fused_hc_head", torch::kXPU, &fused_hc_head);

  /* HC PRE BIG FUSE */
  m.def(
      "hc_pre_big_fuse(Tensor gemm_out_mul, Tensor gemm_out_sqrsum, "
      "Tensor hc_scale, Tensor hc_base, Tensor residual_flat, "
      "Tensor! post_mix, Tensor! comb_mix, Tensor! layer_input, "
      "int hc_mult, int sinkhorn_iters, int n_splits, "
      "float rms_eps, float hc_pre_eps, float hc_sinkhorn_eps, float hc_post_mult_value, "
      "Tensor? norm_weight=None, float? norm_eps=None) -> ()");
  m.impl("hc_pre_big_fuse", torch::kXPU, &hc_pre_big_fuse);

  /* HC PRE GEMM + SQUARE SUM */
  m.def("hc_pre_gemm_sqr_sum(Tensor! C, Tensor! sqr_sum, Tensor A, Tensor B) -> ()");
  m.impl("hc_pre_gemm_sqr_sum", torch::kXPU, &hc_pre_gemm_sqr_sum);

  /* HC POST */
  m.def("hc_post(Tensor x, Tensor residual, Tensor post_layer_mix, Tensor comb_res_mix, Tensor! out) -> ()");
  m.impl("hc_post", torch::kXPU, &hc_post);

  /* MHC FUSED POST+PRE */
  m.def(
      "mhc_fused_post_pre(Tensor x, Tensor residual, Tensor post_layer_mix, Tensor comb_res_mix, "
      "Tensor fn, Tensor hc_scale, Tensor hc_base, float rms_eps=1e-6, float hc_pre_eps=1e-6, "
      "float hc_sinkhorn_eps=1e-6, float hc_post_mult_value=2.0, int sinkhorn_repeat=20, int n_splits=0, "
      "Tensor? norm_weight=None, float? norm_eps=None) -> (Tensor, Tensor, Tensor, Tensor)");
  m.impl("mhc_fused_post_pre", torch::kXPU, &mhc_fused_post_pre);

  /*
   * From LoRA
   */
  m.def(
      "embedding_lora_a_fwd(Tensor! output, Tensor input_ids, Tensor weights, int vocab_size, Tensor seg_indptr, "
      "Tensor weight_indices, "
      "Tensor lora_ranks, Tensor? extra_embeddings, Tensor? seg_lens, int? max_len=None) -> ()");
  m.impl("embedding_lora_a_fwd", torch::kXPU, &embedding_lora_a_fwd);
  m.def(
      "sgemm_lora_a_fwd(Tensor! output, Tensor input_x, Tensor weights, int stack_num, Tensor seg_indptr, "
      "Tensor weight_indices, "
      "Tensor lora_ranks, Tensor? seg_lens) -> ()");
  m.impl("sgemm_lora_a_fwd", torch::kXPU, &sgemm_lora_a_fwd);
  m.def(
      "sgemm_lora_b_fwd(Tensor! output, Tensor input_x, Tensor weights, Tensor seg_indptr, "
      "Tensor weight_indices, "
      "Tensor lora_ranks, Tensor scalings, Tensor? seg_lens, Tensor? base_output) -> ()");
  m.impl("sgemm_lora_b_fwd", torch::kXPU, &sgemm_lora_b_fwd);
  m.def(
      "qkv_lora_b_fwd(Tensor! output, Tensor input_x, Tensor qkv_lora_b, Tensor output_offset, int max_qkv_out_dim, "
      "Tensor seg_indptr, Tensor weight_indices, Tensor lora_ranks, Tensor scalings, Tensor? seg_lens, "
      "Tensor? base_output) -> ()");
  m.impl("qkv_lora_b_fwd", torch::kXPU, &qkv_lora_b_fwd);
  m.def(
      "gate_up_lora_b_fwd(Tensor! output, Tensor input_x, Tensor gate_up_lora_b, int output_dim, "
      "Tensor seg_indptr, Tensor weight_indices, Tensor lora_ranks, Tensor scalings, Tensor? seg_lens, "
      "Tensor? base_output) -> ()");
  m.impl("gate_up_lora_b_fwd", torch::kXPU, &gate_up_lora_b_fwd);
  m.def(
      "chunked_sgmv_lora_shrink_fwd(Tensor! output, Tensor x, Tensor weights, int num_slices, int num_segments, "
      "Tensor seg_indptr, Tensor weight_indices, Tensor lora_ranks, Tensor? permutation) -> ()");
  m.impl("chunked_sgmv_lora_shrink_fwd", torch::kXPU, &chunked_sgmv_lora_shrink_fwd);
  m.def(
      "chunked_sgmv_lora_expand_fwd(Tensor! output, Tensor x, Tensor weights, Tensor slice_offsets, "
      "int max_slice_size, int num_slices, int num_segments, Tensor seg_indptr, Tensor weight_indices, "
      "Tensor lora_ranks, Tensor scalings, Tensor? permutation, Tensor? base_output) -> ()");
  m.impl("chunked_sgmv_lora_expand_fwd", torch::kXPU, &chunked_sgmv_lora_expand_fwd);
  m.def(
      "fused_moe_lora_fwd(Tensor! output, Tensor hidden_states, Tensor[] lora_a, Tensor[] lora_b, "
      "Tensor topk_weights, Tensor sorted_token_ids, Tensor expert_ids, Tensor num_tokens_post_padded, "
      "Tensor lora_ids, Tensor adapter_enabled, int max_lora_rank, int top_k, int block_size_m, "
      "bool mul_routed_weight, int offset) -> ()");
  m.impl("fused_moe_lora_fwd", torch::kXPU, &fused_moe_lora_fwd);

  /* NSA (Native Sparse Attention) indexer scoring */
  // fp8_mqa_logits (prefill) is implemented in pure Python via sgl_kernel.nsa.
#if SYCL_INTEL_TARGET == 20
  m.def(
      "fp8_paged_mqa_logits(Tensor q_fp8, Tensor kv_cache, Tensor weights, "
      "Tensor seq_lens, Tensor block_tables, Tensor? schedule_metadata, "
      "int max_seq_len, bool clean_logits) -> Tensor");
  m.impl("fp8_paged_mqa_logits", torch::kXPU, &fp8_paged_mqa_logits);
  m.def(
      "fp4_paged_mqa_logits(Tensor q_fp4, Tensor q_scale, Tensor kv_cache, Tensor weights, "
      "Tensor seq_lens, Tensor block_tables, Tensor? schedule_metadata, int max_seq_len, "
      "bool clean_logits) -> Tensor");
  m.impl("fp4_paged_mqa_logits", torch::kXPU, &fp4_paged_mqa_logits);
#endif  // SYCL_INTEL_TARGET == 20

  /*
   * From GDN (Gated DeltaNet) attention (Intel Xe2)
   */
#ifdef USE_GDN
  m.def(
      "gdn_attention(Tensor! core_attn_out, Tensor! z, Tensor projected_states_qkvz, Tensor projected_states_ba, "
      "int num_k_heads, int num_v_heads, int head_k_dim, int head_v_dim, "
      "Tensor! conv_state, Tensor! ssm_state, Tensor conv_weights, Tensor? conv_bias, str activation, Tensor A_log, "
      "Tensor dt_bias, int num_prefills, int num_decodes, int num_spec_decodes, Tensor? has_initial_state, "
      "Tensor? non_spec_query_start_loc, Tensor? non_spec_token_indx, Tensor? non_spec_state_indices_tensor, "
      "Tensor? spec_query_start_loc, Tensor? spec_token_indx, Tensor? spec_state_indices_tensor, "
      "Tensor? num_accepted_tokens, int num_actual_tokens, int tp_size, bool reorder_input, "
      "Tensor? workspace=None) -> ()");
  m.impl("gdn_attention", torch::kXPU, &gdn_attention);

  m.def(
      "gdn_attention_workspace_bytes_needed(int num_prefills, int num_decodes, int non_spec_token, "
      "int batch_size, int num_k_heads, int num_v_heads, int head_k_dim, int head_v_dim, int tp_size, "
      "ScalarType dtype) -> int");
  m.impl(
      "gdn_attention_workspace_bytes_needed", c10::DispatchKey::BackendSelect, &gdn_attention_workspace_bytes_needed);

  m.def(
      "gated_delta_rule(Tensor! core_attn_out, Tensor q, Tensor k, Tensor v, Tensor b, Tensor a, "
      "Tensor A_log, Tensor dt_bias, Tensor! ssm_state, Tensor query_start_loc, Tensor? token_indx, "
      "Tensor cache_indices, Tensor? has_initial_state, int num_prefills, int num_decodes) -> ()");
  m.impl("gated_delta_rule", torch::kXPU, &gated_delta_rule);

  m.def(
      "gated_delta_rule_verify(Tensor! core_attn_out, Tensor q, Tensor k, Tensor v, Tensor b, Tensor a, "
      "Tensor A_log, Tensor dt_bias, Tensor ssm_state, Tensor cache_indices, "
      "Tensor! intermediate_states_buffer, Tensor intermediate_state_indices, int cache_steps, "
      "Tensor? token_indx, Tensor? retrieve_parent_token) -> ()");
  m.impl("gated_delta_rule_verify", torch::kXPU, &gated_delta_rule_verify);
#endif  // USE_GDN

#if SYCL_INTEL_TARGET == 20 && defined(USE_MONO_DECODE)
  /* Qwen3.5 / Qwen3.6 MoE decode (sgl_kernel.qwen35_decode, TP2) */
  m.def("qwen35_supported(int device) -> bool");
  m.impl("qwen35_supported", c10::DispatchKey::BackendSelect, &qwen35_supported);
  m.def("qwen35_max_context() -> int");
  m.impl("qwen35_max_context", c10::DispatchKey::BackendSelect, &qwen35_max_context);
  m.def("qwen35_work_groups(int device) -> int");
  m.impl("qwen35_work_groups", c10::DispatchKey::BackendSelect, &qwen35_work_groups);
  m.def("qwen35_force_work_groups(int n) -> ()");
  m.impl("qwen35_force_work_groups", c10::DispatchKey::BackendSelect, &qwen35_force_work_groups);
  m.def("qwen35_sizes() -> int[]");
  m.impl("qwen35_sizes", c10::DispatchKey::BackendSelect, &qwen35_sizes);
  m.def("qwen35_mailbox_never() -> int");
  m.impl("qwen35_mailbox_never", c10::DispatchKey::BackendSelect, &qwen35_mailbox_never);
  m.def("qwen35_prepare_layer(bool attn, Tensor[] tensors) -> Tensor[]");
  m.impl("qwen35_prepare_layer", torch::kXPU, &qwen35_prepare_layer);
  m.def("qwen35_layer_desc(bool attn, Tensor[] tensors, Tensor mailbox, Tensor peer_mailbox) -> Tensor");
  m.impl("qwen35_layer_desc", torch::kXPU, &qwen35_layer_desc);
  m.def("qwen35_mtp_desc(Tensor[] tensors, Tensor mailbox, Tensor peer_mailbox, int rank) -> Tensor");
  m.impl("qwen35_mtp_desc", torch::kXPU, &qwen35_mtp_desc);
  m.def(
      "qwen35_bind_gdn_caches(Tensor(a!) desc, Tensor conv, Tensor ssm, Tensor? inter_ssm, Tensor? inter_conv) -> ()");
  m.impl("qwen35_bind_gdn_caches", torch::kXPU, &qwen35_bind_gdn_caches);
  m.def("qwen35_bind_attn_caches(Tensor(a!) desc, Tensor k, Tensor v, int page_size) -> ()");
  m.impl("qwen35_bind_attn_caches", torch::kXPU, &qwen35_bind_attn_caches);
  m.def(
      "qwen35_init_counters(Tensor(a!) counters, Tensor(b!) health, Tensor(c!) health_host, float deadline_s, "
      "Tensor? peer_health=None) -> ()");
  m.impl("qwen35_init_counters", torch::kXPU, &qwen35_init_counters);
  m.def(
      "qwen35_decode_step(int mode, int i0, int i1, Tensor(e!)? ar, Tensor layers, int l0, int l1, Tensor hidden, "
      "Tensor residual, Tensor(a!) hid_out, "
      "Tensor(b!) res_out, Tensor positions, Tensor(c!) workspace, Tensor(d!) counters, int tokens=1, "
      "Tensor? state_idx=None, Tensor? page_table=None, Tensor? seq_lens=None, Tensor? out_loc=None) -> bool");
  m.impl("qwen35_decode_step", torch::kXPU, &qwen35_decode_step);
  m.def(
      "qwen35_mtp_prologue(Tensor desc, Tensor embed, Tensor hidden, Tensor(a!) out, Tensor(b!) workspace, "
      "Tensor(c!) counters) -> bool");
  m.impl("qwen35_mtp_prologue", torch::kXPU, &qwen35_mtp_prologue);
  m.def("qwen35_split_ar_slots(Tensor layers, int l0, int l1) -> int[]");
  m.impl("qwen35_split_ar_slots", torch::kCPU, &qwen35_split_ar_slots);
  m.def("qwen35_fault_inject(Tensor(a!) counters, int delta, bool arrivals=False) -> ()");
  m.impl("qwen35_fault_inject", torch::kXPU, &qwen35_fault_inject);
#endif  // Xe20 only Qwen3.5 decode (USE_MONO_DECODE)

  /*
   * Mamba causal conv1d (XPU)
   */
  m.def(
      "causal_conv1d_fwd(Tensor! x, Tensor weight, Tensor? bias_, Tensor(a!)? conv_states, "
      "Tensor? query_start_loc, Tensor? cache_indices, Tensor? has_initial_state, "
      "bool silu_activation, int pad_slot_id) -> ()");
  m.impl("causal_conv1d_fwd", torch::kXPU, &causal_conv1d_fwd);

  m.def(
      "causal_conv1d_update(Tensor! x, Tensor! conv_state, Tensor weight, Tensor? bias_, "
      "bool silu_activation, Tensor? cache_seqlens_, Tensor? conv_state_indices_, "
      "int pad_slot_id) -> ()");
  m.impl("causal_conv1d_update", torch::kXPU, &causal_conv1d_update);

  m.def(
      "causal_conv1d_update_verify(Tensor x, Tensor conv_state, Tensor weight, Tensor? bias_, "
      "bool silu_activation, Tensor? cache_indices_, Tensor! intermediate_conv_window, "
      "Tensor intermediate_state_indices, Tensor? retrieve_next_token, Tensor? retrieve_next_sibling, "
      "Tensor(a!)? retrieve_parent_token, int pad_slot_id) -> Tensor");
  m.impl("causal_conv1d_update_verify", torch::kXPU, &causal_conv1d_update_verify);

  /*
   * Qwen3.8-Flash-Next PLE short convolution
   */
  m.def("qwen4_short_conv_state(Tensor! conv_input, Tensor! state, Tensor state_indices, Tensor x) -> ()");
  m.impl("qwen4_short_conv_state", torch::kXPU, &at::native::xpu::qwen4_short_conv_state);

  m.def(
      "qwen4_verify_conv(Tensor! output, Tensor(a!)? intermediate, Tensor x, Tensor residual, Tensor weight, "
      "Tensor state, Tensor state_indices, Tensor valid, int width, int dilation) -> ()");
  m.impl("qwen4_verify_conv", torch::kXPU, &at::native::xpu::qwen4_verify_conv);

  /*
   * Compress plan kernels
   */
  m.def(
      "plan_compress_prefill(Tensor req_pool_indices, Tensor req_to_token, Tensor full_to_state, "
      "Tensor seq_lens, Tensor extend_lens, Tensor pin_buffer, int num_q_tokens, int compress_ratio, int "
      "swa_page_size, "
      "int ring_size, bool use_cuda_graph=False) -> (Tensor, Tensor)");
  m.impl("plan_compress_prefill", torch::kXPU, &at::native::xpu::plan_compress_prefill);

  m.def(
      "plan_compress_decode(Tensor req_pool_indices, Tensor req_to_token, Tensor full_to_state, "
      "Tensor seq_lens, int compress_ratio, int swa_page_size, int ring_size) -> Tensor");
  m.impl("plan_compress_decode", torch::kXPU, &at::native::xpu::plan_compress_decode);

  m.def(
      "flash_compress128_decode(Tensor! kv_buffer, Tensor kv_input, Tensor! kv_output, Tensor ape, Tensor plan_d) "
      "-> ()");
  m.impl("flash_compress128_decode", torch::kXPU, &at::native::xpu::flash_compress128_decode);

  m.def(
      "flash_compress128_prefill(Tensor! kv_buffer, Tensor kv_input, Tensor! kv_output, Tensor ape, Tensor plan_c, "
      "Tensor plan_w) -> ()");
  m.impl("flash_compress128_prefill", torch::kXPU, &at::native::xpu::flash_compress128_prefill);

  m.def(
      "flash_compress4_decode(Tensor! kv_buffer, Tensor kv_input, Tensor! kv_output, Tensor ape, Tensor plan_d) "
      "-> ()");
  m.impl("flash_compress4_decode", torch::kXPU, &at::native::xpu::flash_compress4_decode);

  m.def(
      "flash_compress4_prefill(Tensor! kv_buffer, Tensor kv_input, Tensor! kv_output, Tensor ape, Tensor plan_c, "
      "Tensor plan_w) -> ()");
  m.impl("flash_compress4_prefill", torch::kXPU, &at::native::xpu::flash_compress4_prefill);

  m.def(
      "fused_norm_rope_store(Tensor input, Tensor plan, Tensor norm_weight, float norm_eps, Tensor freq_cis, "
      "Tensor out_loc, Tensor! kvcache, bool is_decode, int compress_ratio, int page_size, bool use_fp4, "
      "int preshuffle_size=0, bool use_bf16_store=False) -> ()");
  m.impl("fused_norm_rope_store", torch::kXPU, &at::native::xpu::fused_norm_rope_store);

  /*
   * HiSparse hierarchical sparse KV cache kernels
   */
  m.def(
      "transfer_cache_dsv4_mla(Tensor src_ptrs, Tensor(a!) dst_ptrs, "
      "Tensor src_indices, Tensor dst_indices, int block_size) -> ()");
  m.impl("transfer_cache_dsv4_mla", torch::kXPU, &transfer_cache_dsv4_mla);

  m.def(
      "load_cache_to_device_buffer_mla(Tensor top_k_tokens, Tensor(a!) device_buffer_tokens, "
      "Tensor host_cache_locs, Tensor device_buffer_locs, Tensor host_cache, "
      "Tensor(b!) device_buffer, Tensor(c!) top_k_device_locs, Tensor req_pool_indices, "
      "Tensor seq_lens, Tensor(d!) lru_slots, Tensor? num_real_reqs, int item_size_bytes, "
      "int num_top_k, int hot_buffer_size, int page_size, int block_size, "
      "bool is_dsv4_layout) -> ()");
  m.impl("load_cache_to_device_buffer_mla", torch::kXPU, &load_cache_to_device_buffer_mla);

  /*
   * MiniMax decode block top-k kernels
   */
  m.def(
      "minimax_decode_topk(Tensor score, Tensor seq_lens, Tensor(a!) out, "
      "int block_size, int topk) -> ()");
  m.impl("minimax_decode_topk", torch::kXPU, &minimax_decode_topk);

  m.def(
      "minimax_decode_topk_page_table(Tensor score, Tensor seq_lens, Tensor req_to_token, "
      "Tensor slot_ids, int block_size, int topk, int page_size) -> (Tensor, Tensor)");
  m.impl("minimax_decode_topk_page_table", torch::kXPU, &minimax_decode_topk_page_table);
}

REGISTER_EXTENSION(common_ops)
