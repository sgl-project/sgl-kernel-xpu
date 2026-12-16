/* Copyright 2025-2026 SGLang Team. All Rights Reserved.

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

#pragma once

#include <ATen/ATen.h>
#include <ATen/Tensor.h>
#include <Python.h>
#include <torch/library.h>
#include <torch/torch.h>

#include <tuple>
#include <vector>

#include "sgl_kernel_torch_shim.h"

#define TORCH_LIBRARY_EXPAND(NAME, MODULE) TORCH_LIBRARY(NAME, MODULE)

#define _CONCAT(A, B) A##B
#define CONCAT(A, B) _CONCAT(A, B)

#define _STRINGIFY(A) #A
#define STRINGIFY(A) _STRINGIFY(A)

#define REGISTER_EXTENSION(NAME)                                                                      \
  PyMODINIT_FUNC CONCAT(PyInit_, NAME)() {                                                            \
    static struct PyModuleDef module = {PyModuleDef_HEAD_INIT, STRINGIFY(NAME), nullptr, 0, nullptr}; \
    return PyModule_Create(&module);                                                                  \
  }

/*
 * From flash-attention
 */
// Defined in the FMHA/MLA SYCL shared libraries (built with -fvisibility=hidden)
// and called from common_ops; keep them exported with default visibility.
#pragma GCC visibility push(default)
std::tuple<at::Tensor, c10::optional<at::Tensor>> mha_fwd(
    const at::Tensor& q,  // (b, s_q, h, d) or (total_q, h, d) if there is cu_seqlens_q
    const at::Tensor& k,  // (b_k, s_k, h_k, d) or (total_k, h_k, d) if there is cu_seqlens_k or (num_pages, page_size,
                          // h_k, d) if there is page_table.
    const at::Tensor& v,  // (b_k, s_k, h_k, dv) or (total_k, h_k, dv) if there is cu_seqlens_k or (num_pages,
                          // page_size, h_k, dv) if there is page_table.
    std::optional<const at::Tensor>& q_v_,  // (b, s_q, h, dv) or (total_q_new, h, dv) if there is cu_seqlens_q
    const at::Tensor& cu_seqlens_q,         // b+1
    const at::Tensor& cu_seqlens_k,         // b+1
    int max_seqlen_q,
    int max_seqlen_k,
    std::optional<const at::Tensor>& page_table,
    std::optional<const at::Tensor>& kv_batch_idx_,    // b. indices to index into the KV cache
    std::optional<const at::Tensor>& leftpad_k_,       // b
    std::optional<const at::Tensor>& rotary_cos_,      // seqlen_ro x (rotary_dim / 2)
    std::optional<const at::Tensor>& rotary_sin_,      // seqlen_ro x (rotary_dim / 2)
    std::optional<const at::Tensor>& seqlens_rotary_,  // b
    std::optional<at::Tensor>& q_descale_,             // (b, h_k), not (b, h)
    std::optional<at::Tensor>& k_descale_,             // (b, h_k)
    std::optional<at::Tensor>& v_descale_,             // (b, h_k)
    float const softmax_scale,
    std::optional<const at::Tensor>& sinks,
    bool is_causal,
    int window_size_left,
    int window_size_right,
    float const softcap,
    bool const is_rotary_interleaved,  // if true, rotary combines indices 0 & 1, else indices 0 & rotary_dim / 2
    std::optional<at::Tensor>& scheduler_metadata_,  // (b + 1)
    int num_kv_splits,
    std::optional<bool> pack_gqa_,
    int const sm_margin,
    std::optional<at::Tensor>& out_,
    bool return_softmax_lse,
    // Device-resident Inkling logits [total_q, num_heads, extent], matching Q's dtype.
    // The XPU FMHA path shears this source on the current stream.
    std::optional<const at::Tensor>& rel_bias_,
    bool rel_bias_is_sheared,
    // Optional per-token block id (-1 = none) enabling the bidirectional-block
    // mask in the prefill path: keys sharing a query's non-negative id are
    // attended bidirectionally, causal otherwise.
    std::optional<const at::Tensor>& bidirectional_block_ids_,
    // Optional fp32 ALiBi slopes [num_heads]; bias = -slope * |i + s_k - s_q - j|.
    std::optional<const at::Tensor>& alibi_slopes_,
    // Optional (b,) int32 real lengths of each q / k sequence for non-paged prefill;
    // cu_seqlens_q / cu_seqlens_k then give only the offsets, so sequences may be padded.
    std::optional<const at::Tensor>& seqused_q_,
    std::optional<const at::Tensor>& seqused_k_);

// Return the inclusive max effective KV sequence length at which decode stays
// on the single-stage non-split kernel for the compiled XPU target.
// Preconditions: page_size is one of 1, 64, or 128 and head_size_v is positive.
// For page_size == 1, Xe20 returns -1 because non-paged varlen attention never
// splits; Xe35 applies its sequence-length heuristic (1023 without sinks, -1
// with sinks).
// has_sinks is architecture-specific: Xe20 keeps its heuristic unchanged, while
// Xe35 never splits when sinks are enabled.
//   > 0: single-stage non-split for [1, threshold], may use split-KV above
//        threshold depending on occupancy
//     0: no guaranteed non-split short regime (may split at any length)
//    -1: never splits at any sequence length
int64_t mha_decode_max_nosplit_seqlen_k(int64_t page_size, int64_t head_size_v, bool has_sinks = false);

void flash_mla_decode(
    torch::Tensor& out,
    const std::optional<torch::Tensor>& lse,
    const torch::Tensor& q_nope,
    const torch::Tensor& q_pe,
    const torch::Tensor& kv_c_and_k_pe_cache,
    const torch::Tensor& seq_lens,
    const torch::Tensor& page_table,
    torch::Tensor& workspace,
    double sm_scale,
    int64_t num_kv_splits = -1);

int64_t flash_mla_decode_get_workspace_size(
    int64_t max_seq_len,
    int64_t num_batches,
    int64_t num_heads,
    int64_t page_size,
    int64_t num_kv_splits = -1,
    int64_t seq_len_q = 1);

// DeepSeek V4 Sparse MLA decode (dual KV pools + attn_sink)
void flash_mla_sparse_decode(
    torch::Tensor& out,
    torch::Tensor& lse_out,
    const torch::Tensor& q,
    const torch::Tensor& k_cache,
    const torch::Tensor& indices,
    const std::optional<torch::Tensor>& topk_length,
    const std::optional<torch::Tensor>& extra_k_cache,
    const std::optional<torch::Tensor>& extra_indices,
    const std::optional<torch::Tensor>& extra_topk_length,
    const std::optional<torch::Tensor>& attn_sink,
    double sm_scale,
    int64_t head_dim_v,
    bool is_fp8_kvcache = false);

void flash_mla_prefill(
    torch::Tensor& out,
    const std::optional<torch::Tensor>& lse,  // (total_q, num_heads) fp32; nullopt = skip
    const torch::Tensor& q_nope,
    const torch::Tensor& q_pe,
    const torch::Tensor& kv_c_and_k_pe_cache,
    const torch::Tensor& cu_seqlens_q,
    const torch::Tensor& seq_lens,
    int64_t max_seqlen_q,
    const torch::Tensor& page_table,
    torch::Tensor& workspace,
    double sm_scale,
    bool causal,
    int64_t num_kv_splits = -1);

int64_t flash_mla_prefill_get_workspace_size(
    int64_t max_seq_len, int64_t num_batches, int64_t num_heads = 0, int64_t page_size = 0, int64_t num_kv_splits = -1);

void flash_mla_sparse_prefill(
    torch::Tensor& out,
    torch::Tensor& max_logits,
    torch::Tensor& lse,
    const torch::Tensor& q,
    const torch::Tensor& kv,
    const torch::Tensor& indices,
    double sm_scale,
    int64_t head_dim_v,
    const std::optional<torch::Tensor>& attn_sink = std::nullopt,
    const std::optional<torch::Tensor>& topk_length = std::nullopt);
#pragma GCC visibility pop
