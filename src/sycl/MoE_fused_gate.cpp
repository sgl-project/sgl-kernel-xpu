#include <ATen/ATen.h>
#include <c10/core/DeviceGuard.h>
#include <c10/xpu/XPUStream.h>
#include <torch/all.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <sycl/sycl.hpp>

#include "SGLKernelPerf.h"
#include "SYCLHelpers.h"
#include "SubGroupReduce.h"
#include "Utils.h"
#include "sgl_kernel/aligned_vec.h"
#include "sgl_kernel_export.h"

/*
 *  [NB]: MoE Fused Grouped-TopK Gate Parallel Scheme (0 SLM, 0 WG barrier):
 *   - `moe_fused_gate` fast path
 *      (`MoeFusedGateSG32Kernel<T, VPT>`, E in {128, 256, 512}, G <= 32):
 *
 *      1. parallel on [num_rows], 8 SG=32 subgroups/WG, all 32 lanes collaborate on 1 token
 *         (lanes_per_group = 32 / G, VPT = E / 32 in {4, 8, 16}), eliminating 75% idle-lane waste.
 *      2. Coalesced 8B/16B aligned_vec loads (input + bias) keep scores[]/biased[] in GRFs;
 *      3. intra-group top-2/top-1 and inter-group topk_group use compile-time constant XOR masks (16/8/4/2/1);
 *      4. final top-k butterfly carries unbiased weight to lane 0 directly (zero global read-back);
 *      5. uses hardware native exp2 (sycl::native::exp2(x * kLog2E)).
 *
 *   - Dynamic fallback (`moe_fused_gate_impl`): remaining power-of-2 (E, G) configurations.
 */

namespace {

static constexpr int kRowsPerWg = 8;
static constexpr int kMaxExpertsPerGroup = 32;  // upper bound on num_experts / num_expert_group
static constexpr int kSubGroupSize = 32;
static constexpr float kLog2E = 1.4426950408889634074f;
static constexpr float kNegInf = -std::numeric_limits<float>::infinity();

enum class ScoringFunc : int32_t {
  kSigmoid = 0,
  kSoftmax = 1,
};

template <typename T, int VPT>
struct MoeFusedGateSG32Kernel {
  static constexpr int kNumExperts = VPT * kSubGroupSize;
  static constexpr int kVec = (VPT * static_cast<int>(sizeof(T)) >= 16) ? (16 / static_cast<int>(sizeof(T))) : VPT;
  static constexpr int kNumVecs = VPT / kVec;

  const T* input_;
  const T* bias_;
  float* output_;
  int32_t* indices_;
  int64_t num_rows_;  // int64_t prevents 32-bit row/output offset overflow.
  int32_t lanes_per_group_;
  int32_t lpg_shift_;
  int32_t topk_group_;
  int32_t topk_;
  int32_t num_fused_shared_experts_;
  int32_t scoring_func_;
  bool renormalize_;
  float routed_scaling_factor_;
  bool apply_routed_scaling_factor_on_output_;

  [[sycl::reqd_sub_group_size(kSubGroupSize)]] void operator()(sycl::nd_item<2> item) const {
    const int64_t thread_row = static_cast<int64_t>(item.get_global_id(0));
    if (thread_row >= num_rows_) return;

    auto sg = item.get_sub_group();
    const int lane = static_cast<int>(sg.get_local_id()[0]);
    const int lane_expert_base = lane * VPT;
    const int group_id = lane >> lpg_shift_;

    using Vec = aligned_vec<T, kVec>;
    T raw_in[VPT];
    const auto* vec_in = reinterpret_cast<const Vec*>(input_ + thread_row * kNumExperts + lane_expert_base);
    auto* dst_in = reinterpret_cast<Vec*>(raw_in);
#pragma unroll
    for (int v = 0; v < kNumVecs; ++v) {
      dst_in[v] = vec_in[v];
    }

    float scores[VPT];
    if (scoring_func_ == static_cast<int32_t>(ScoringFunc::kSigmoid)) {
#pragma unroll
      for (int i = 0; i < VPT; ++i) {
        scores[i] = 1.0f / (1.0f + sycl::native::exp2(-static_cast<float>(raw_in[i]) * kLog2E));
      }
    } else {
      float local_max = kNegInf;
#pragma unroll
      for (int i = 0; i < VPT; ++i) {
        const float val = static_cast<float>(raw_in[i]);
        scores[i] = val;
        local_max = sycl::fmax(local_max, val);
      }
      sgl_sycl::subgroup_reduce_xor<sgl_sycl::MaxOp>(sg, local_max);

      float local_sum = 0.0f;
#pragma unroll
      for (int i = 0; i < VPT; ++i) {
        const float e = sycl::native::exp2((scores[i] - local_max) * kLog2E);
        scores[i] = e;
        local_sum += e;
      }
      sgl_sycl::subgroup_reduce_xor<sgl_sycl::SumOp>(sg, local_sum);

      const float inv_sum = (local_sum > 0.0f) ? (1.0f / local_sum) : 0.0f;
#pragma unroll
      for (int i = 0; i < VPT; ++i) {
        scores[i] *= inv_sum;
      }
    }

    float biased[VPT];
    if (bias_ != nullptr) {
      T raw_bias[VPT];
      const auto* vec_bias = reinterpret_cast<const Vec*>(bias_ + lane_expert_base);
      auto* dst_bias = reinterpret_cast<Vec*>(raw_bias);
#pragma unroll
      for (int v = 0; v < kNumVecs; ++v) {
        dst_bias[v] = vec_bias[v];
      }
#pragma unroll
      for (int i = 0; i < VPT; ++i) {
        biased[i] = scores[i] + static_cast<float>(raw_bias[i]);
      }
    } else {
#pragma unroll
      for (int i = 0; i < VPT; ++i) {
        biased[i] = scores[i];
      }
    }

    // Intra-group top-2 (sigmoid) or top-1 (softmax) score reduction across lanes_per_group_ lanes.
    sgl_sycl::Top2State top2{kNegInf, kNegInf};
#pragma unroll
    for (int i = 0; i < VPT; ++i) {
      const float val = biased[i];
      if (val > top2.top1) {
        top2.top2 = top2.top1;
        top2.top1 = val;
      } else if (val > top2.top2) {
        top2.top2 = val;
      }
    }
    sgl_sycl::subgroup_reduce_xor<sgl_sycl::Top2Op>(sg, top2, lanes_per_group_);

    const float my_group_score =
        (scoring_func_ == static_cast<int32_t>(ScoringFunc::kSigmoid)) ? (top2.top1 + top2.top2) : top2.top1;

    // Select topk_group_ highest-scoring groups (smaller group_id wins ties).
    // Kept groups pass sentinel index kSubGroupSize so they always lose ties even at -inf.
    bool group_kept = false;
    for (int g = 0; g < topk_group_; ++g) {
      sgl_sycl::ArgMaxState best_grp{group_kept ? kNegInf : my_group_score, group_kept ? kSubGroupSize : group_id};
      sgl_sycl::subgroup_reduce_xor_strided<sgl_sycl::ArgMaxOp>(sg, best_grp, lanes_per_group_);
      if (group_id == best_grp.idx) group_kept = true;
    }

    // Track selectable experts per lane independently of -inf so finite scores/biases that
    // overflow to -inf never collide with the cleared sentinel.
    uint32_t alive_mask = group_kept ? ((VPT == 32) ? ~0u : ((1u << VPT) - 1u)) : 0u;

    // Global top-k across all 32 lanes; carry unbiased weight in the butterfly so lane 0 writes directly.
    const int32_t routed_topk = topk_ - num_fused_shared_experts_;
    const int64_t out_base = static_cast<int64_t>(topk_) * thread_row;
    float output_sum = 0.0f;

    for (int k_idx = 0; k_idx < routed_topk; ++k_idx) {
      sgl_sycl::WeightedArgMaxState best{kNegInf, 0.0f, kNumExperts};
#pragma unroll
      for (int i = 0; i < VPT; ++i) {
        if ((alive_mask & (1u << i)) != 0u) {
          const int expert_idx = lane_expert_base + i;
          if (biased[i] > best.val || (biased[i] == best.val && expert_idx < best.idx)) {
            best = {biased[i], scores[i], expert_idx};
          }
        }
      }

      sgl_sycl::subgroup_reduce_xor<sgl_sycl::WeightedArgMaxOp>(sg, best);

      if (lane == 0) {
        output_[out_base + k_idx] = best.weight;
        indices_[out_base + k_idx] = static_cast<int32_t>(best.idx);
        output_sum += best.weight;
      }

      if (k_idx + 1 < routed_topk) {
        if (lane == (best.idx / VPT)) {
          const int local_clear = best.idx & (VPT - 1);
          alive_mask &= ~(1u << local_clear);
        }
      }
    }

    if (lane == 0) {
      if (num_fused_shared_experts_ > 0) {
        const float shared_weight = output_sum / routed_scaling_factor_;
        for (int i = 0; i < num_fused_shared_experts_; ++i) {
          const int64_t idx = out_base + routed_topk + i;
          indices_[idx] = static_cast<int32_t>(kNumExperts + i);
          output_[idx] = shared_weight;
        }
      }
      if (renormalize_) {
        const float output_sum_inv = (output_sum > 0.0f) ? (1.0f / output_sum) : 0.0f;
        const float scale =
            apply_routed_scaling_factor_on_output_ ? (output_sum_inv * routed_scaling_factor_) : output_sum_inv;
        for (int i = 0; i < topk_; ++i) {
          output_[out_base + i] *= scale;
        }
      }
    }
  }
};

template <typename T, typename Params>
struct moe_fused_gate_impl {
  static constexpr float kTypeMaxF = std::numeric_limits<float>::max();
  moe_fused_gate_impl(
      const T* input,
      const T* bias,
      float* output,
      int32_t* indices,
      int64_t num_rows,
      int32_t topk_group,
      int32_t topk,
      int32_t num_fused_shared_experts,
      int32_t scoring_func,
      bool renormalize,
      double routed_scaling_factor,
      bool apply_routed_scaling_factor_on_output,
      Params params)
      : input_(input),
        bias_(bias),
        output_(output),
        indices_(indices),
        num_rows_(num_rows),
        topk_group_(topk_group),
        topk_(topk),
        num_fused_shared_experts_(num_fused_shared_experts),
        scoring_func_(scoring_func),
        renormalize_(renormalize),
        routed_scaling_factor_(routed_scaling_factor),
        apply_routed_scaling_factor_on_output_(apply_routed_scaling_factor_on_output),
        params_(params) {}

  inline void apply_sigmoid_scoring(float row_chunk[kMaxExpertsPerGroup]) const {
#pragma unroll
    for (int i = 0; i < params_.VPT; ++i) {
      row_chunk[i] = 1.0f / (1.0f + sycl::exp(-row_chunk[i]));
    }
  }

  inline void apply_softmax_scoring(float row_chunk[kMaxExpertsPerGroup], sycl::sub_group sg, bool active) const {
    float local_max = -kTypeMaxF;
    if (active) {
#pragma unroll
      for (int i = 0; i < params_.VPT; ++i) {
        local_max = sycl::fmax(local_max, row_chunk[i]);
      }
    }

    for (int mask = params_.NUM_EXPERT_GROUPS / 2; mask > 0; mask >>= 1) {
      float other_max = sycl::permute_group_by_xor(sg, local_max, static_cast<uint32_t>(mask));
      local_max = sycl::fmax(local_max, other_max);
    }

    float local_sum = 0.0f;
    if (active) {
#pragma unroll
      for (int i = 0; i < params_.VPT; ++i) {
        float exp_val = sycl::exp(row_chunk[i] - local_max);
        row_chunk[i] = exp_val;
        local_sum += exp_val;
      }
    }

    for (int mask = params_.NUM_EXPERT_GROUPS / 2; mask > 0; mask >>= 1) {
      float other_sum = sycl::permute_group_by_xor(sg, local_sum, static_cast<uint32_t>(mask));
      local_sum += other_sum;
    }

    if (active) {
      float inv_sum = (local_sum > 0.0f) ? (1.0f / local_sum) : 0.0f;
#pragma unroll
      for (int i = 0; i < params_.VPT; ++i) {
        row_chunk[i] *= inv_sum;
      }
    }
  }

  [[sycl::reqd_sub_group_size(kSubGroupSize)]]
  void operator()(sycl::nd_item<3> item) const {
    const int64_t thread_row = static_cast<int64_t>(item.get_global_linear_id()) / kSubGroupSize;
    if (thread_row >= num_rows_) return;

    // Calculate topk_excluding_share_expert_fusion from topk
    int32_t topk_excluding_share_expert_fusion = topk_ - num_fused_shared_experts_;

    auto sg = item.get_sub_group();

    int64_t block_id = static_cast<int64_t>(item.get_global_id(0));
    int64_t row_local_id = static_cast<int64_t>(item.get_local_id(1));
    int thread_id = static_cast<int>(item.get_local_id(2));

    // prepare row offset and chunk offset
    int64_t token_row_offset = (block_id * kRowsPerWg + row_local_id) * params_.NUM_EXPERTS;
    int64_t token_row_chunk_offset = token_row_offset + static_cast<int64_t>(thread_id) * params_.VPT;

    auto* thread_row_ptr = input_ + token_row_chunk_offset;
    auto* bias_ptr = bias_ ? (bias_ + thread_id * params_.VPT) : nullptr;

    float row_chunk[kMaxExpertsPerGroup];
    float bias_chunk[kMaxExpertsPerGroup];
    const bool lane_active = sg.get_local_id()[0] < params_.NUM_EXPERT_GROUPS;
    if (lane_active) {
#pragma unroll
      for (int i = 0; i < params_.VPT; ++i) {
        row_chunk[i] = static_cast<float>(thread_row_ptr[i]);
      }

      if (scoring_func_ == static_cast<int32_t>(ScoringFunc::kSigmoid)) {
        apply_sigmoid_scoring(row_chunk);
      }
    }
    if (scoring_func_ != static_cast<int32_t>(ScoringFunc::kSigmoid)) {
      apply_softmax_scoring(row_chunk, sg, lane_active);
    }
    if (lane_active) {
////////////////////// Add Bias //////////////////////
#pragma unroll
      for (int i = 0; i < params_.VPT; ++i) {
        bias_chunk[i] = row_chunk[i] + (bias_ptr ? static_cast<float>(bias_ptr[i]) : 0.0f);
      }
    }
    ////////////////////// Exclude Groups //////////////////////
    for (int k_idx = 0; k_idx < params_.NUM_EXPERT_GROUPS - topk_group_;
         ++k_idx) {  // QQ NOTE Here params.THREADS_PER_ROW = num_expert_group
      int expert = thread_id * params_.VPT;
      // local argmax
      float max_val = -kTypeMaxF;
      float max_val_second = -kTypeMaxF;
      if (sg.get_local_id()[0] < params_.NUM_EXPERT_GROUPS) {
#pragma unroll
        for (int i = 0; i < params_.VPT; ++i) {
          float val = bias_chunk[i];
          if (val > max_val) {
            max_val_second = max_val;
            max_val = val;
          } else if (val > max_val_second) {
            max_val_second = val;
          }
        }
      }

      // QQ NOTE: currently fixed to pick top2 activated weight values in each expert group and sum them as the
      // group weight to select expert groups
      float max_sum = max_val + max_val_second;
      // grouped_topk with softmax only uses the max value of each group rather than sum of top-2
      if (scoring_func_ == static_cast<int32_t>(ScoringFunc::kSoftmax)) {
        max_sum = max_val;
      }

      uint32_t lane = sg.get_local_id()[0];  // 0..15

      // Logical subgroup of size 8
      uint32_t logical_lane = lane & (params_.NUM_EXPERT_GROUPS - 1);  // lane % 8
      uint32_t group_base = lane & ~(params_.NUM_EXPERT_GROUPS - 1);   // (lane / 8) * 8

      // sug-group shuffle to find higher indices
      for (int mask = params_.NUM_EXPERT_GROUPS / 2; mask > 0; mask >>= 1) {
        uint32_t target_logical = logical_lane ^ mask;
        uint32_t target_lane = group_base + target_logical;

        // Convert absolute lane → xor distance
        uint32_t xor_mask = lane ^ target_lane;

        float other_max_sum = sycl::permute_group_by_xor(sg, max_sum, xor_mask);
        int other_expert = sycl::permute_group_by_xor(sg, expert, xor_mask);

        // higher indices win
        if ((max_sum > other_max_sum) || ((other_max_sum == max_sum) && other_expert > expert)) {
          max_sum = other_max_sum;
          expert = other_expert;
        }
      }

      // exclude topk expert group from experts
      {
        int const thread_to_clear_in_group = expert / params_.VPT;
        int thread_group_idx = item.get_global_linear_id() % params_.NUM_EXPERT_GROUPS;

        if (thread_group_idx == thread_to_clear_in_group) {
#pragma unroll
          for (int i = 0; i < params_.VPT; ++i) {
            bias_chunk[i] = kTypeMaxF;
          }
        }
      }
    }

    ////////////////////// Topk //////////////////////
    float output_sum = 0.0f;
    int first_elt_read_by_thread = thread_id * params_.VPT;
    for (int k_idx = 0; k_idx < topk_excluding_share_expert_fusion; ++k_idx) {
      float max_val = -kTypeMaxF;
      int expert = 0;
      if (sg.get_local_id()[0] < params_.NUM_EXPERT_GROUPS) {
        // local argmax
        max_val = bias_chunk[0];
        expert = first_elt_read_by_thread;
        if ((max_val != kTypeMaxF)) {
#pragma unroll
          for (int i = 1; i < params_.VPT; ++i) {
            float val = bias_chunk[i];
            if ((val > max_val)) {
              max_val = val;
              expert = first_elt_read_by_thread + i;
            }
          }
        } else {
          max_val = -kTypeMaxF;
        }
      }

      uint32_t lane = sg.get_local_id()[0];  // 0..15

      // Logical subgroup of size 8
      uint32_t logical_lane = lane & (params_.NUM_EXPERT_GROUPS - 1);  // lane % 8
      uint32_t group_base = lane & ~(params_.NUM_EXPERT_GROUPS - 1);   // (lane / 8) * 8

// argmax reduce
#pragma unroll
      for (int mask = params_.NUM_EXPERT_GROUPS / 2; mask > 0; mask >>= 1) {
        uint32_t target_logical = logical_lane ^ mask;
        uint32_t target_lane = group_base + target_logical;

        // Convert absolute lane → xor distance
        uint32_t xor_mask = lane ^ target_lane;

        float other_max = sycl::permute_group_by_xor(sg, max_val, xor_mask);
        int other_expert = sycl::permute_group_by_xor(sg, expert, xor_mask);

        // lower indices to win
        if ((other_max > max_val) || ((other_max == max_val) && other_expert < expert)) {
          max_val = other_max;
          expert = other_expert;
        }
      }

      // Select Topk indices and weight
      int64_t const idx = static_cast<int64_t>(topk_) * thread_row + k_idx;
      int const thread_group_idx = static_cast<int>(sg.get_local_id()[0]);
      if (sg.get_local_id()[0] < params_.NUM_EXPERT_GROUPS) {
        int const thread_to_clear_in_group = expert / params_.VPT;
        if (thread_group_idx == thread_to_clear_in_group) {
          int expert_to_clear_in_thread = expert % params_.VPT;
          bias_chunk[expert_to_clear_in_thread] = -kTypeMaxF;
          output_[idx] = row_chunk[expert_to_clear_in_thread];
          indices_[idx] = static_cast<int32_t>(expert);
        }
      }
      // Order the owning lane's global store to output_[idx] before lane 0 reads it back.
      sycl::group_barrier(sg);
      if (thread_group_idx == 0) {
        output_sum += output_[idx];
      }
    }

    if (sg.get_local_id()[0] < params_.NUM_EXPERT_GROUPS) {
      int thread_group_idx = item.get_global_linear_id() % params_.NUM_EXPERT_GROUPS;
      if (thread_group_idx == 0 && num_fused_shared_experts_ > 0) {
        int64_t last_idx = static_cast<int64_t>(topk_) * thread_row + topk_excluding_share_expert_fusion;
        int32_t expert_offset = 0;
        indices_[last_idx] = static_cast<int32_t>(params_.NUM_EXPERTS + expert_offset);

        // Set the weight to the sum of all weights divided by routed_scaling_factor
        output_[last_idx] = output_sum / routed_scaling_factor_;

        if (num_fused_shared_experts_ > 1) {
          for (int i = 1; i < num_fused_shared_experts_; ++i) {
            ++last_idx;
            ++expert_offset;
            indices_[last_idx] = static_cast<int32_t>(params_.NUM_EXPERTS + expert_offset);
            // Set the weight to the sum of all weights divided by routed_scaling_factor
            output_[last_idx] = output_sum / routed_scaling_factor_;
          }
        }
      }

      ////////////////////// Rescale Output //////////////////////
      if (thread_group_idx == 0) {
        if (renormalize_) {
          float output_sum_inv = (output_sum > 0.0f) ? (1.0f / output_sum) : 0.0f;
#pragma unroll
          for (int i = 0; i < topk_; ++i) {
            int64_t const idx = static_cast<int64_t>(topk_) * thread_row + i;
            output_[idx] = output_[idx] * output_sum_inv;
            if (apply_routed_scaling_factor_on_output_) {
              output_[idx] *= routed_scaling_factor_;
            }
          }
        }
      }
    }
  }

  const T* input_;
  const T* bias_;
  float* output_;
  int32_t* indices_;
  int64_t num_rows_;  // int64_t prevents 32-bit row/output offset overflow.
  int32_t topk_group_;
  int32_t topk_;
  int32_t num_fused_shared_experts_;
  int32_t scoring_func_;
  bool renormalize_;
  float routed_scaling_factor_;
  bool apply_routed_scaling_factor_on_output_;
  Params params_;
};

template <typename T, int VPT>
void launch_moe_fused_gate_sg32(
    const torch::Tensor& input,
    const T* bias_ptr,
    torch::Tensor& output,
    torch::Tensor& indices,
    int64_t num_rows,
    int64_t num_expert_group,
    int64_t topk_group,
    int64_t topk,
    int64_t num_fused_shared_experts,
    int64_t scoring_func,
    bool renormalize,
    double routed_scaling_factor,
    bool apply_routed_scaling_factor_on_output) {
  auto queue = at::xpu::getCurrentXPUStream().queue();
  const int32_t lanes_per_group = kSubGroupSize / static_cast<int32_t>(num_expert_group);
  const int32_t lpg_shift = __builtin_ctz(lanes_per_group);
  const int64_t num_blocks = div_up<int64_t>(num_rows, kRowsPerWg);
  const sycl::range<2> global_range{static_cast<size_t>(num_blocks * kRowsPerWg), kSubGroupSize};
  const sycl::range<2> local_range{kRowsPerWg, kSubGroupSize};

  MoeFusedGateSG32Kernel<T, VPT> task{
      reinterpret_cast<const T*>(input.data_ptr()),
      bias_ptr,
      reinterpret_cast<float*>(output.data_ptr()),
      reinterpret_cast<int32_t*>(indices.data_ptr()),
      num_rows,
      lanes_per_group,
      lpg_shift,
      static_cast<int32_t>(topk_group),
      static_cast<int32_t>(topk),
      static_cast<int32_t>(num_fused_shared_experts),
      static_cast<int32_t>(scoring_func),
      renormalize,
      static_cast<float>(routed_scaling_factor),
      apply_routed_scaling_factor_on_output,
  };
  sycl_kernel_submit(global_range, local_range, queue, task);
}

//------------------------------------------------------------------------------
// Dynamic Kernel Version (fallback for other power-of-2 shapes)
//------------------------------------------------------------------------------
struct KernelParamsDynamic {
  int VPT;
  int NUM_EXPERTS;
  int NUM_EXPERT_GROUPS;
};

template <typename T>
void moe_fused_gate_kernel_dynamic(
    const torch::Tensor& input,
    const T* bias_ptr,
    torch::Tensor& output,
    torch::Tensor& indices,
    int64_t num_rows,
    int64_t num_expert_group,
    int64_t topk_group,
    int64_t topk,
    int64_t num_fused_shared_experts,
    int64_t scoring_func,
    bool renormalize,
    double routed_scaling_factor,
    bool apply_routed_scaling_factor_on_output) {
  auto input_ptr = reinterpret_cast<T*>(input.data_ptr());
  auto output_ptr = reinterpret_cast<float*>(output.data_ptr());
  auto indices_ptr = reinterpret_cast<int32_t*>(indices.data_ptr());
  int32_t num_experts = static_cast<int32_t>(input.size(1));

  auto stream = at::xpu::getCurrentXPUStream();
  auto queue = stream.queue();

  const int64_t num_blocks = div_up<int64_t>(num_rows, kRowsPerWg);
  sycl::range<3> global_range{static_cast<size_t>(num_blocks), kRowsPerWg, kSubGroupSize};
  sycl::range<3> local_range{1, kRowsPerWg, kSubGroupSize};

  KernelParamsDynamic params;
  params.NUM_EXPERTS = num_experts;
  params.VPT = num_experts / static_cast<int>(num_expert_group);
  params.NUM_EXPERT_GROUPS = static_cast<int>(num_expert_group);

  using Kernel = moe_fused_gate_impl<T, decltype(params)>;

  Kernel task(
      input_ptr,
      bias_ptr,
      output_ptr,
      indices_ptr,
      num_rows,
      topk_group,
      topk,
      num_fused_shared_experts,
      scoring_func,
      renormalize,
      routed_scaling_factor,
      apply_routed_scaling_factor_on_output,
      params);

  sycl_kernel_submit(global_range, local_range, queue, task);
}

}  // namespace

//------------------------------------------------------------------------------
// Host Launcher Function
//------------------------------------------------------------------------------
// Grouped-topk gating: sigmoid/softmax scoring + optional bias + group top-k + expert top-k.
// Preconditions:
//   - input: 2D contiguous XPU tensor [num_rows, num_experts] in {fp16, bf16, fp32}
//   - bias (optional): 1D contiguous tensor [num_experts] on same device/dtype as input
//   - scoring_func in {0 (sigmoid), 1 (softmax)}
//   - num_experts: positive power of 2
//   - num_expert_group in (0, 32], dividing num_experts, with num_experts / num_expert_group <= 32
//   - 0 < topk_group <= num_expert_group
//   - num_fused_shared_experts >= 0, 0 < topk - num_fused_shared_experts <= topk_group * (num_experts /
//   num_expert_group)
//   - routed_scaling_factor != 0 when num_fused_shared_experts > 0
SGL_KERNEL_EXPORT std::vector<at::Tensor> moe_fused_gate(
    at::Tensor& input,
    const std::optional<at::Tensor>& bias,
    int64_t num_expert_group,
    int64_t topk_group,
    int64_t topk,
    int64_t num_fused_shared_experts,
    int64_t scoring_func,
    bool renormalize,
    double routed_scaling_factor,
    bool apply_routed_scaling_factor_on_output) {
  CHECK_INPUT(2, input);
  if (bias.has_value()) {
    const auto& bias_tensor = bias.value();
    CHECK_INPUT(1, bias_tensor);
    CHECK_SAME_DEVICE(input, bias_tensor);
    TORCH_CHECK(input.dtype() == bias_tensor.dtype(), "input and bias should have the same dtype");
    TORCH_CHECK(
        bias_tensor.size(0) == input.size(1),
        "bias size must match the number of experts, but got ",
        bias_tensor.size(0),
        " vs ",
        input.size(1));
  }
  TORCH_CHECK(
      scoring_func == static_cast<int64_t>(ScoringFunc::kSigmoid) ||
          scoring_func == static_cast<int64_t>(ScoringFunc::kSoftmax),
      "scoring_func must be 0 (sigmoid) or 1 (softmax), but got ",
      scoring_func);

  const at::DeviceGuard device_guard(input.device());

  int64_t num_rows = input.size(0);
  int64_t num_experts_i64 = input.size(1);
  TORCH_CHECK(
      num_experts_i64 > 0 && (num_experts_i64 & (num_experts_i64 - 1)) == 0,
      "num_experts must be a positive power of 2, but got ",
      num_experts_i64);
  TORCH_CHECK(
      num_expert_group > 0 && num_expert_group <= kSubGroupSize && num_experts_i64 % num_expert_group == 0,
      "num_expert_group must be in (0, ",
      kSubGroupSize,
      "] and divide num_experts, but got ",
      num_experts_i64,
      " / ",
      num_expert_group);
  const int64_t computed_vpt_i64 = num_experts_i64 / num_expert_group;
  TORCH_CHECK(
      computed_vpt_i64 <= kMaxExpertsPerGroup,
      "Per group experts: num_experts / num_expert_group = (",
      computed_vpt_i64,
      ") exceeds the maximum supported (",
      kMaxExpertsPerGroup,
      ")");
  TORCH_CHECK(
      scoring_func == static_cast<int64_t>(ScoringFunc::kSoftmax) || computed_vpt_i64 >= 2,
      "Per group experts: num_experts / num_expert_group must be >= 2 for sigmoid top-2 group scoring, got ",
      computed_vpt_i64);
  TORCH_CHECK(
      topk_group > 0 && topk_group <= num_expert_group,
      "topk_group must be in (0, num_expert_group], but got ",
      topk_group,
      " vs ",
      num_expert_group);
  TORCH_CHECK(num_fused_shared_experts >= 0, "num_fused_shared_experts must be >= 0, got ", num_fused_shared_experts);
  const int64_t routed_topk = topk - num_fused_shared_experts;
  const int64_t max_routed_topk = topk_group * computed_vpt_i64;
  TORCH_CHECK(
      routed_topk > 0 && routed_topk <= max_routed_topk,
      "topk - num_fused_shared_experts must be in (0, topk_group * (num_experts / num_expert_group)], got ",
      routed_topk,
      " vs ",
      max_routed_topk);
  TORCH_CHECK(
      !(num_fused_shared_experts > 0 && routed_scaling_factor == 0.0),
      "routed_scaling_factor must be non-zero when num_fused_shared_experts > 0");

  int32_t num_experts = static_cast<int32_t>(num_experts_i64);

  auto options = torch::TensorOptions().dtype(torch::kFloat32).device(input.device());
  auto output = torch::empty({num_rows, topk}, options);
  auto indices = torch::empty({num_rows, topk}, options.dtype(torch::kInt32));

  if (num_rows == 0) {
    return {output, indices};
  }

  auto queue = at::xpu::getCurrentXPUStream().queue();
  SGL_KERNEL_PERF_SCOPE(
      "moe_fused_gate",
      queue,
      static_cast<double>(num_rows) * static_cast<double>(num_experts) * static_cast<double>(input.element_size()) +
          (bias.has_value() ? static_cast<double>(num_experts) * static_cast<double>(bias->element_size()) : 0.0) +
          static_cast<double>(num_rows) * static_cast<double>(topk) * (4.0 + 4.0),
      5.0 * static_cast<double>(num_rows) * static_cast<double>(num_experts) +
          static_cast<double>(num_rows) * static_cast<double>(topk) *
              (1.0 + std::log2(std::max<double>(1.0, static_cast<double>(num_experts)))));

#define LAUNCH_MOE_FUSED_GATE_SG32(VPT)               \
  return launch_moe_fused_gate_sg32<scalar_t, (VPT)>( \
      input,                                          \
      bias_ptr,                                       \
      output,                                         \
      indices,                                        \
      num_rows,                                       \
      num_expert_group,                               \
      topk_group,                                     \
      topk,                                           \
      num_fused_shared_experts,                       \
      scoring_func,                                   \
      renormalize,                                    \
      routed_scaling_factor,                          \
      apply_routed_scaling_factor_on_output)

  SYCL_DISPATCH_FLOATING_TYPES_V2(input.scalar_type(), "moe_fused_gate", [&]() {
    auto bias_ptr =
        bias.has_value() ? reinterpret_cast<const scalar_t*>(bias->data_ptr()) : static_cast<const scalar_t*>(nullptr);
    const bool aligned_16b = (reinterpret_cast<std::uintptr_t>(input.data_ptr()) % 16) == 0 &&
                             (bias_ptr == nullptr || (reinterpret_cast<std::uintptr_t>(bias_ptr) % 16) == 0);
    if (aligned_16b && num_expert_group <= kSubGroupSize) {
      switch (num_experts) {
        case 128:
          LAUNCH_MOE_FUSED_GATE_SG32(4);
        case 256:
          LAUNCH_MOE_FUSED_GATE_SG32(8);
        case 512:
          LAUNCH_MOE_FUSED_GATE_SG32(16);
        default:
          break;
      }
    }
    moe_fused_gate_kernel_dynamic<scalar_t>(
        input,
        bias_ptr,
        output,
        indices,
        num_rows,
        num_expert_group,
        topk_group,
        topk,
        num_fused_shared_experts,
        scoring_func,
        renormalize,
        routed_scaling_factor,
        apply_routed_scaling_factor_on_output);
  });

#undef LAUNCH_MOE_FUSED_GATE_SG32

  return {output, indices};
}
