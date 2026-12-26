/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *
 * 1. Redistributions of source code must retain the above copyright notice, this
 * list of conditions and the following disclaimer.
 *
 * 2. Redistributions in binary form must reproduce the above copyright notice,
 * this list of conditions and the following disclaimer in the documentation
 * and/or other materials provided with the distribution.
 *
 * 3. Neither the name of the copyright holder nor the names of its
 * contributors may be used to endorse or promote products derived from
 * this software without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
 * DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
 * FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
 * DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
 * SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
 * CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
 * OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 * OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 *
 **************************************************************************************************/
/*! \file
    \brief Fused MoE LoRA forward entrypoint (per-expert LoRA weights).

    Adds the LoRA delta of an MoE expert projection into the MoE runner's route-major buffer, in
    place: for every route p = token * top_k + k that sorted_token_ids lists under adapter l, with
    expert e = expert_ids[l, block], and every slice s,

        out[p, offset + s*N : offset + (s+1)*N] += (B_s[l, e] @ (A_s[l, e] @ x[row(p)])) [* w[p]]

    where row(p) = p / top_k when x holds one row per token (gate_up launch) and p when it holds one
    row per route (down launch). Drop-in for sglang's Triton fused_moe_lora: same inputs, same
    rounding points, same skip rules (lora_ids == -1, adapter_enabled == 0, expert_ids == -1,
    padding entries >= M * top_k, blocks past num_tokens_post_padded).

    Implementation (launched through the generated per-(dtype, rank tile) launchers declared in
    kernels/lora/device/fused_moe_lora_fwd_dispatch.hpp): one kernel that gathers the block's x
    rows, runs the shrink and the expand and adds into the output in one work-group, h kept in
    SLM. It is composed from CuTe-level LoRA collectives (kernels/lora/collective/xe_moe_*.hpp:
    tile scheduler, shrink and expand mainloops, scatter-add epilogue) in
    kernels/lora/kernel/xe_fused_moe_lora_fwd_kernel.hpp and driven by
    kernels/lora/device/fused_moe_lora_fwd_runner.hpp. The grid and the kernel variant come
    from shapes, dtypes, strides and pointer alignment only, so there is no host sync and the op
    is graph-capturable.
*/

#include <ATen/ATen.h>
#include <c10/xpu/XPUStream.h>
#include <torch/all.h>

#include <cstdint>
#include <limits>
#include <sycl/sycl.hpp>
#include <vector>

#include "Utils.h"
#include "kernels/lora/collective/xe_moe_block_tile_scheduler.hpp"
#include "kernels/lora/device/fused_moe_lora_fwd_dispatch.hpp"
#include "sgl_kernel_export.h"

namespace {

void check_weight_stack(const std::vector<torch::Tensor>& w, const char* name, const torch::Tensor& ref) {
  for (size_t s = 0; s < w.size(); ++s) {
    const auto& t = w[s];
    TORCH_CHECK(t.is_xpu(), name, "[", s, "] must be on XPU");
    TORCH_CHECK(t.dim() == 4, name, "[", s, "] must be 4D (max_loras, num_experts, rows, cols)");
    TORCH_CHECK(t.scalar_type() == ref.scalar_type(), name, "[", s, "] dtype must match the output dtype");
    TORCH_CHECK(t.stride(3) == 1, name, "[", s, "] must have a unit stride in its last dimension");
    TORCH_CHECK(t.sizes() == w[0].sizes(), name, " slices must have the same shape");
    TORCH_CHECK(t.strides() == w[0].strides(), name, " slices must have the same strides");
  }
}

//----------------- Per-(dtype, rank tile) dispatch macros --------------------//
// One tile per rank tile (see fused_moe_lora_fwd_types.hpp); `rank_tile` (set by the caller)
// picks one. Add tiles here, in FusedMoeLoraFwd.cmake, fused_moe_lora_fwd_dispatch.hpp and
// fused_moe_lora_fwd_types.hpp.
#define DISPATCH_FUSED_MOE_LORA_FWD_TILE(ELEM, ...)                                    \
  do {                                                                                 \
    switch (rank_tile) {                                                               \
      case 16:                                                                         \
        fused_moe_lora_fwd_impl::launch_fused_moe_lora_fwd_##ELEM##_r16(__VA_ARGS__);  \
        break;                                                                         \
      case 32:                                                                         \
        fused_moe_lora_fwd_impl::launch_fused_moe_lora_fwd_##ELEM##_r32(__VA_ARGS__);  \
        break;                                                                         \
      case 64:                                                                         \
        fused_moe_lora_fwd_impl::launch_fused_moe_lora_fwd_##ELEM##_r64(__VA_ARGS__);  \
        break;                                                                         \
      default:                                                                         \
        fused_moe_lora_fwd_impl::launch_fused_moe_lora_fwd_##ELEM##_r128(__VA_ARGS__); \
        break;                                                                         \
    }                                                                                  \
  } while (0)

#define DISPATCH_FUSED_MOE_LORA_FWD_DTYPE(...)                                                                    \
  do {                                                                                                            \
    switch (output.scalar_type()) {                                                                               \
      case torch::kHalf:                                                                                          \
        DISPATCH_FUSED_MOE_LORA_FWD_TILE(half, __VA_ARGS__);                                                      \
        break;                                                                                                    \
      case torch::kBFloat16:                                                                                      \
        DISPATCH_FUSED_MOE_LORA_FWD_TILE(bf16, __VA_ARGS__);                                                      \
        break;                                                                                                    \
      default:                                                                                                    \
        TORCH_CHECK(false, "fused_moe_lora_fwd: output must be float16 or bfloat16, got ", output.scalar_type()); \
    }                                                                                                             \
  } while (0)

}  // namespace

SGL_KERNEL_EXPORT void fused_moe_lora_fwd(
    torch::Tensor& output,                        // (>= M, top_k, W), updated in place
    const torch::Tensor& hidden_states,           // (M, K) gate_up launch | (M * top_k, K) down launch
    const std::vector<torch::Tensor>& lora_a,     // num_slices x (max_loras, E, max_rank, K)
    const std::vector<torch::Tensor>& lora_b,     // num_slices x (max_loras, E, N, max_rank)
    const torch::Tensor& topk_weights,            // (M, top_k) float32
    const torch::Tensor& sorted_token_ids,        // (max_loras, EM) int32, padding value M * top_k
    const torch::Tensor& expert_ids,              // (max_loras, >= EM / block_size_m) int32, -1 = skip
    const torch::Tensor& num_tokens_post_padded,  // (max_loras,) int32
    const torch::Tensor& lora_ids,                // (num_lora_ids,) int32, -1 = skip
    const torch::Tensor& adapter_enabled,         // (>= max_loras,) int32 or int64, 0 = skip
    int64_t max_lora_rank,
    int64_t top_k,
    int64_t block_size_m,
    bool mul_routed_weight,
    int64_t offset) {
  constexpr int64_t kIntMax = std::numeric_limits<int32_t>::max();
  const int64_t num_slices = static_cast<int64_t>(lora_a.size());
  TORCH_CHECK(
      num_slices == 1 || num_slices == 2, "fused_moe_lora_fwd: lora_a must hold 1 or 2 slices, got ", num_slices);
  TORCH_CHECK(
      lora_b.size() == lora_a.size(), "fused_moe_lora_fwd: lora_a and lora_b must hold the same number of slices");

  TORCH_CHECK(output.is_xpu() && hidden_states.is_xpu(), "fused_moe_lora_fwd: output and hidden_states must be on XPU");
  TORCH_CHECK(
      output.scalar_type() == torch::kHalf || output.scalar_type() == torch::kBFloat16,
      "fused_moe_lora_fwd: output must be float16 or bfloat16, got ",
      output.scalar_type());
  TORCH_CHECK(
      hidden_states.scalar_type() == output.scalar_type(), "fused_moe_lora_fwd: hidden_states dtype must match output");
  check_weight_stack(lora_a, "lora_a", output);
  check_weight_stack(lora_b, "lora_b", output);

  TORCH_CHECK(topk_weights.is_xpu(), "fused_moe_lora_fwd: topk_weights must be on XPU");
  TORCH_CHECK(
      topk_weights.dim() == 2 && topk_weights.size(1) == top_k, "fused_moe_lora_fwd: topk_weights must be (M, top_k)");
  const int64_t M = topk_weights.size(0);
  TORCH_CHECK(top_k > 0, "fused_moe_lora_fwd: top_k must be > 0");
  TORCH_CHECK(
      !mul_routed_weight || topk_weights.scalar_type() == torch::kFloat32,
      "fused_moe_lora_fwd: topk_weights must be float32 when mul_routed_weight is set");

  TORCH_CHECK(
      hidden_states.dim() == 2 && hidden_states.stride(1) == 1,
      "fused_moe_lora_fwd: hidden_states must be 2D with a unit last stride");
  const int64_t K = hidden_states.size(1);
  const bool expanded = hidden_states.size(0) == M * top_k;
  TORCH_CHECK(
      expanded || hidden_states.size(0) == M,
      "fused_moe_lora_fwd: hidden_states must have M (gate_up) or M * top_k (down) rows, got ",
      hidden_states.size(0));

  const auto& wa0 = lora_a[0];
  const auto& wb0 = lora_b[0];
  TORCH_CHECK(
      wa0.size(2) == max_lora_rank && wb0.size(3) == max_lora_rank,
      "fused_moe_lora_fwd: weight rank dims must equal max_lora_rank");
  TORCH_CHECK(wa0.size(3) == K, "fused_moe_lora_fwd: lora_a last dim must equal hidden_states.size(1)");
  TORCH_CHECK(
      wa0.size(0) == wb0.size(0), "fused_moe_lora_fwd: lora_a and lora_b must have the same number of adapters");
  TORCH_CHECK(wa0.size(1) == wb0.size(1), "fused_moe_lora_fwd: lora_a and lora_b must have the same number of experts");
  const int64_t N = wb0.size(2);

  TORCH_CHECK(
      output.dim() == 3 && output.size(0) >= M && output.size(1) == top_k,
      "fused_moe_lora_fwd: output must be (>= M, top_k, W)");
  TORCH_CHECK(output.stride(2) == 1, "fused_moe_lora_fwd: output must have a unit last stride");
  TORCH_CHECK(
      offset >= 0 && offset + num_slices * N <= output.size(2),
      "fused_moe_lora_fwd: offset + num_slices * N exceeds output.size(2)");

  constexpr int64_t kBlockRows = cutlass::lora::collective::MoeBlockTileScheduler::kBlockRows;
  TORCH_CHECK(
      block_size_m == kBlockRows,
      "fused_moe_lora_fwd: block_size_m must be ",
      kBlockRows,
      " (the alignment block size), got ",
      block_size_m);
  for (const auto* t : {&sorted_token_ids, &expert_ids, &num_tokens_post_padded, &lora_ids}) {
    TORCH_CHECK(
        t->is_xpu() && t->scalar_type() == torch::kInt32,
        "fused_moe_lora_fwd: alignment tensors and lora_ids must be int32 on XPU");
  }
  TORCH_CHECK(
      sorted_token_ids.dim() == 2 && sorted_token_ids.stride(1) == 1,
      "fused_moe_lora_fwd: sorted_token_ids must be 2D with a unit last stride");
  TORCH_CHECK(
      expert_ids.dim() == 2 && expert_ids.stride(1) == 1,
      "fused_moe_lora_fwd: expert_ids must be 2D with a unit last stride");
  // The kernel indexes the weights and adapter_enabled with adapter ids below num_lora_rows.
  const int64_t num_lora_rows = sorted_token_ids.size(0);
  TORCH_CHECK(
      num_lora_rows <= wa0.size(0),
      "fused_moe_lora_fwd: sorted_token_ids.size(0) (max_loras) must not exceed the adapter dim of lora_a / lora_b");
  const int64_t EM = sorted_token_ids.size(1);
  TORCH_CHECK(
      EM % block_size_m == 0, "fused_moe_lora_fwd: sorted_token_ids.size(1) must be a multiple of block_size_m");
  TORCH_CHECK(
      expert_ids.size(0) == num_lora_rows && expert_ids.size(1) * block_size_m >= EM,
      "fused_moe_lora_fwd: expert_ids must be (max_loras, >= EM / block_size_m)");
  TORCH_CHECK(
      num_tokens_post_padded.dim() == 1 && num_tokens_post_padded.numel() >= num_lora_rows &&
          num_tokens_post_padded.is_contiguous(),
      "fused_moe_lora_fwd: num_tokens_post_padded must be 1D with max_loras entries");
  TORCH_CHECK(lora_ids.dim() == 1 && lora_ids.is_contiguous(), "fused_moe_lora_fwd: lora_ids must be 1D contiguous");
  TORCH_CHECK(
      adapter_enabled.is_xpu() && adapter_enabled.dim() == 1 && adapter_enabled.is_contiguous() &&
          (adapter_enabled.scalar_type() == torch::kInt32 || adapter_enabled.scalar_type() == torch::kInt64),
      "fused_moe_lora_fwd: adapter_enabled must be a 1D contiguous int32 / int64 XPU tensor");
  TORCH_CHECK(
      adapter_enabled.numel() >= num_lora_rows,
      "fused_moe_lora_fwd: adapter_enabled must have at least sorted_token_ids.size(0) (max_loras) entries");

  TORCH_CHECK(
      max_lora_rank >= 0 && max_lora_rank <= 128,
      "fused_moe_lora_fwd: max_lora_rank must be in [0, 128], got ",
      max_lora_rank);
  TORCH_CHECK(
      K <= kIntMax && N <= kIntMax && M * top_k <= kIntMax && EM <= kIntMax && num_lora_rows <= kIntMax,
      "fused_moe_lora_fwd: sizes exceed int32");

  const int64_t num_lora_ids = lora_ids.numel();
  // Nothing to add: no routes, no adapters, an empty projection or a zero-rank / zero-K LoRA
  // (its delta is exactly zero, and out + 0 is out).
  if (M == 0 || EM == 0 || num_lora_ids == 0 || num_lora_rows == 0 || N == 0 || K == 0 || max_lora_rank == 0) {
    return;
  }

  // Every grid dimension must fit the kernel's int indexing.
  TORCH_CHECK(num_lora_ids <= kIntMax, "fused_moe_lora_fwd: too many lora_ids");

  const int rank_tile = max_lora_rank <= 16 ? 16 : max_lora_rank <= 32 ? 32 : max_lora_rank <= 64 ? 64 : 128;
  auto queue = at::xpu::getCurrentXPUStream().queue();
  DISPATCH_FUSED_MOE_LORA_FWD_DTYPE(
      output,
      hidden_states,
      lora_a,
      lora_b,
      topk_weights,
      sorted_token_ids,
      expert_ids,
      num_tokens_post_padded,
      lora_ids,
      adapter_enabled,
      max_lora_rank,
      top_k,
      mul_routed_weight,
      offset,
      device_subslice_count(),
      queue);
}

#undef DISPATCH_FUSED_MOE_LORA_FWD_TILE
#undef DISPATCH_FUSED_MOE_LORA_FWD_DTYPE
