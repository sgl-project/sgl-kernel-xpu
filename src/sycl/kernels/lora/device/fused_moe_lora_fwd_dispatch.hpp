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
/*!
  \file
  \brief Forward declarations of the generated per-(dtype, rank tile) launch functions of the
         fused MoE LoRA kernel. The definitions are produced by fused_moe_lora_fwd_kernel.cpp.in
         via FusedMoeLoraFwd.cmake, each in its own translation unit (parallel compilation; the
         entrypoint stays free of kernel code).

         Naming: launch_fused_moe_lora_fwd_<ELEM_TAG>_<TILE_TAG>
           ELEM_TAG  in {half, bf16}
           TILE_TAG  in {r16, r32, r64, r128}   -- see fused_moe_lora_fwd_types.hpp
*/

#pragma once

#include <ATen/ATen.h>
#include <torch/all.h>

#include <cstdint>
#include <sycl/sycl.hpp>
#include <vector>

namespace fused_moe_lora_fwd_impl {

#define DECLARE_FUSED_MOE_LORA_FWD_LAUNCH(ELEM, TILE) \
  void launch_fused_moe_lora_fwd_##ELEM##_##TILE(     \
      torch::Tensor& output,                          \
      const torch::Tensor& hidden_states,             \
      const std::vector<torch::Tensor>& lora_a,       \
      const std::vector<torch::Tensor>& lora_b,       \
      const torch::Tensor& topk_weights,              \
      const torch::Tensor& sorted_token_ids,          \
      const torch::Tensor& expert_ids,                \
      const torch::Tensor& num_tokens_post_padded,    \
      const torch::Tensor& lora_ids,                  \
      const torch::Tensor& adapter_enabled,           \
      const int64_t max_lora_rank,                    \
      const int64_t top_k,                            \
      const bool mul_routed_weight,                   \
      const int64_t offset,                           \
      const int64_t num_subslices,                    \
      sycl::queue& queue);

// One declaration per registered tile. Extend as tiles are added.
#define DECLARE_FUSED_MOE_LORA_FWD_ALL(ELEM)   \
  DECLARE_FUSED_MOE_LORA_FWD_LAUNCH(ELEM, r16) \
  DECLARE_FUSED_MOE_LORA_FWD_LAUNCH(ELEM, r32) \
  DECLARE_FUSED_MOE_LORA_FWD_LAUNCH(ELEM, r64) \
  DECLARE_FUSED_MOE_LORA_FWD_LAUNCH(ELEM, r128)

DECLARE_FUSED_MOE_LORA_FWD_ALL(half)
DECLARE_FUSED_MOE_LORA_FWD_ALL(bf16)

#undef DECLARE_FUSED_MOE_LORA_FWD_LAUNCH
#undef DECLARE_FUSED_MOE_LORA_FWD_ALL

}  // namespace fused_moe_lora_fwd_impl
