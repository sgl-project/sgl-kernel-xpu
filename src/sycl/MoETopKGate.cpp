#include <ATen/ATen.h>
#include <c10/core/DeviceGuard.h>
#include <c10/xpu/XPUStream.h>
#include <torch/all.h>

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
 *  [NB]: MoE TopK Gate Parallel Scheme (0 SLM, 0 WG barrier on fast path):
 *   - `topk_sigmoid` / `topk_softmax` fast path
 *     (`TopkGatingWarpKernel`, power-of-2 num_experts <= 512):
 *      1. Parallel on [num_tokens], 4 SG=32 subgroups/WG, (32 / threads_per_row) tokens per subgroup.
 *      2. Interleaved 16B aligned_vec loads (input + correction_bias) keep VPT = 4/8/16 in GRFs.
 *      3. Constant-index unrolled clear avoids GRF->scratch spill.
 *      4. Compile-time constant XOR masks (16/8/4/2/1) lower to single-instruction hardware swizzles
 *         while sharing 1 kernel per (LDG_PER_THREAD, FIXED_TPR) (66 -> 28 AOT kernels).
 *      5. Uses hardware native exp2 (sycl::native::exp2(x * kLog2E)).
 *
 *   - General fallback (`FusedTopkGateFallback`, non-power-of-2 / tiny / unaligned):
 *      parallel on [num_tokens], 1 SG=32 subgroup per token.
 */

namespace {

enum class GateKind {
  Softmax,
  Sigmoid,
};

constexpr int kSubGroupSize = 32;
constexpr int kMaxGroupSize = 1024;
constexpr int kWarpsPerCta = 4;
constexpr int kBytesPerLdg = 16;
constexpr float kLog2E = 1.4426950408889634074f;
constexpr float kNegInfinity = -std::numeric_limits<float>::infinity();

inline float fast_sigmoid(float x) {
  return sycl::native::recip(1.0f + sycl::native::exp2(-x * kLog2E));
}

template <typename scalar_t>
struct TopkGateParams {
  const scalar_t* gating_output;
  float* topk_weights;
  int32_t* topk_ids;
  const float* correction_bias;
  int64_t num_tokens;  // int64_t prevents 32-bit row/output offset overflow.
  int num_experts;
  int routed_topk;
  int total_topk;
  int threads_per_row;
  int tpr_shift;
  float routed_scaling_factor;
  int num_fused_shared_experts;
  bool renormalize;
};

// General fallback kernel for non-power-of-2 num_experts, tiny num_experts < ELTS_PER_LDG,
// or unaligned gating_output. One sub-group processes one token.
template <GateKind Kind, typename scalar_t>
struct FusedTopkGateFallback {
  TopkGateParams<scalar_t> p;

  static inline int calc_lanes_per_token(const int experts) {
    if (experts > kSubGroupSize) return kSubGroupSize;
    int lanes = 1;
    while (lanes < experts)
      lanes <<= 1;
    return lanes;
  }

  static inline sycl::nd_range<3> get_nd_range(const int64_t tokens, const int experts) {
    const int lanes_per_token = calc_lanes_per_token(experts);
    const int tokens_per_sg = kSubGroupSize / lanes_per_token;
    const int64_t total_sgs = div_up<int64_t>(tokens, tokens_per_sg);
    int sub_groups_per_group = kWarpsPerCta;
    if (experts > kSubGroupSize) {
      const int calc_per_item = div_up(experts, kSubGroupSize);
      int group_size = div_up(experts, calc_per_item);
      constexpr int kMinGroupSize = kWarpsPerCta * kSubGroupSize;
      group_size = group_size < kMinGroupSize ? kMinGroupSize : group_size;
      group_size = group_size < kMaxGroupSize ? group_size : kMaxGroupSize;
      sub_groups_per_group = div_up(group_size, kSubGroupSize);
    }
    const int group_size = sub_groups_per_group * kSubGroupSize;
    const int64_t global_size = div_up<int64_t>(total_sgs, sub_groups_per_group);
    sycl::range<3> local(1, 1, static_cast<size_t>(group_size));
    sycl::range<3> global(1, 1, static_cast<size_t>(global_size));
    return sycl::nd_range<3>(global * local, local);
  }

  [[sycl::reqd_sub_group_size(kSubGroupSize)]] void operator()(sycl::nd_item<3> item) const {
    const int64_t group_id = static_cast<int64_t>(item.get_group_linear_id());
    const int local_range = static_cast<int>(item.get_local_range(2));
    const int sub_groups_per_group = local_range / kSubGroupSize;

    sycl::sub_group sg = item.get_sub_group();
    const int sg_id = static_cast<int>(sg.get_group_id());
    const int sg_local_id = static_cast<int>(sg.get_local_id());

    if (p.num_experts <= kSubGroupSize) {
      // Register-only fast path: pack tokens_per_sg = 32 / next_pow2(E) tokens per sub-group.
      // All 32 lanes participate in subgroup_reduce_xor (no early return for inactive lanes).
      const int lanes_per_token = calc_lanes_per_token(p.num_experts);
      const int tokens_per_sg = kSubGroupSize / lanes_per_token;
      const int lane_in_token = sg_local_id & (lanes_per_token - 1);
      const int token_in_sg = sg_local_id / lanes_per_token;
      const int64_t tid = (group_id * sub_groups_per_group + sg_id) * tokens_per_sg + token_in_sg;
      const bool active = tid < p.num_tokens;
      const bool has_expert = active && (lane_in_token < p.num_experts);
      const int64_t row_offset = active ? (tid * p.num_experts) : 0;
      const int64_t output_offset = active ? (tid * p.total_topk) : 0;

      float my_weight = 0.0f;
      float my_score = kNegInfinity;
      if (has_expert) {
        const float logit = static_cast<float>(p.gating_output[row_offset + lane_in_token]);
        if constexpr (Kind == GateKind::Sigmoid) {
          my_weight = fast_sigmoid(logit);
          my_score = my_weight + (p.correction_bias != nullptr ? p.correction_bias[lane_in_token] : 0.0f);
        } else {
          my_score = logit;
        }
      }
      if constexpr (Kind == GateKind::Softmax) {
        float thread_max = my_score;
        sgl_sycl::subgroup_reduce_xor<sgl_sycl::MaxOp>(sg, thread_max, lanes_per_token);
        float exp_val = has_expert ? sycl::native::exp2((my_score - thread_max) * kLog2E) : 0.0f;
        float thread_sum = exp_val;
        sgl_sycl::subgroup_reduce_xor<sgl_sycl::SumOp>(sg, thread_sum, lanes_per_token);
        my_weight = has_expert ? (exp_val * sycl::native::recip(thread_sum)) : 0.0f;
        my_score = has_expert ? my_weight : kNegInfinity;
      }

      float row_sum_for_renormalize = 0.0f;
      bool alive = has_expert;
      for (int k = 0; k < p.routed_topk; ++k) {
        sgl_sycl::WeightedArgMaxState best{
            alive ? my_score : kNegInfinity, my_weight, alive ? lane_in_token : p.num_experts};
        sgl_sycl::subgroup_reduce_xor<sgl_sycl::WeightedArgMaxOp>(sg, best, lanes_per_token);
        if (active && lane_in_token == 0) {
          p.topk_weights[output_offset + k] = best.weight;
          p.topk_ids[output_offset + k] = best.idx;
          row_sum_for_renormalize += best.weight;
        }
        if (lane_in_token == best.idx) alive = false;
      }

      if (active && lane_in_token == 0) {
        if constexpr (Kind == GateKind::Sigmoid) {
          if (p.num_fused_shared_experts > 0) {
            const int64_t shared_idx = output_offset + p.routed_topk;
            p.topk_ids[shared_idx] = p.num_experts;
            p.topk_weights[shared_idx] = p.renormalize ? 1.0f : row_sum_for_renormalize / p.routed_scaling_factor;
          }
          if (p.renormalize) {
            const float scale = p.routed_scaling_factor / (row_sum_for_renormalize + 1e-20f);
            for (int i = 0; i < p.routed_topk; ++i) {
              p.topk_weights[output_offset + i] *= scale;
            }
          }
        } else {
          if (p.renormalize && row_sum_for_renormalize > 0.0f) {
            const float scale = 1.0f / row_sum_for_renormalize;
            for (int i = 0; i < p.routed_topk; ++i) {
              p.topk_weights[output_offset + i] *= scale;
            }
          }
        }
      }
      return;
    }

    const int64_t tid = group_id * sub_groups_per_group + sg_id;
    if (tid >= p.num_tokens) return;

    const int64_t row_offset = tid * p.num_experts;
    const int64_t output_offset = tid * p.total_topk;

    float row_sum_for_renormalize = 0.0f;
    {
      float thread_max = kNegInfinity;
      float thread_sum = 0.0f;
      if constexpr (Kind == GateKind::Softmax) {
        for (int expert = sg_local_id; expert < p.num_experts; expert += kSubGroupSize) {
          thread_max = sycl::max(thread_max, static_cast<float>(p.gating_output[row_offset + expert]));
        }
        sgl_sycl::subgroup_reduce_xor<sgl_sycl::MaxOp>(sg, thread_max);
        for (int expert = sg_local_id; expert < p.num_experts; expert += kSubGroupSize) {
          thread_sum += sycl::native::exp(static_cast<float>(p.gating_output[row_offset + expert]) - thread_max);
        }
        sgl_sycl::subgroup_reduce_xor<sgl_sycl::SumOp>(sg, thread_sum);
      }

      for (int k = 0; k < p.routed_topk; ++k) {
        float max_score = kNegInfinity;
        int max_expert = p.num_experts;
        for (int expert = sg_local_id; expert < p.num_experts; expert += kSubGroupSize) {
          bool selected = false;
          for (int prior_k = 0; prior_k < k; ++prior_k) {
            selected |= p.topk_ids[output_offset + prior_k] == expert;
          }
          if (!selected) {
            const float logit = static_cast<float>(p.gating_output[row_offset + expert]);
            float score = logit;
            if constexpr (Kind == GateKind::Sigmoid) {
              score = fast_sigmoid(logit);
              if (p.correction_bias != nullptr) score += p.correction_bias[expert];
            }
            if (score > max_score || (score == max_score && expert < max_expert)) {
              max_score = score;
              max_expert = expert;
            }
          }
        }

        sgl_sycl::ArgMaxState best{max_score, max_expert};
        sgl_sycl::subgroup_reduce_xor<sgl_sycl::ArgMaxOp>(sg, best);
        max_score = best.val;
        max_expert = best.idx;

        if (sg_local_id == 0) {
          float weight;
          if constexpr (Kind == GateKind::Sigmoid) {
            const float logit = static_cast<float>(p.gating_output[row_offset + max_expert]);
            weight = fast_sigmoid(logit);
          } else {
            weight = sycl::native::exp(max_score - thread_max) / thread_sum;
          }
          p.topk_weights[output_offset + k] = weight;
          p.topk_ids[output_offset + k] = max_expert;
          row_sum_for_renormalize += weight;
        }
        // Order lane 0's store to topk_ids[output_offset + k] before next iteration's reads.
        sycl::group_barrier(sg);
      }
    }

    if (sg_local_id == 0) {
      if constexpr (Kind == GateKind::Sigmoid) {
        if (p.num_fused_shared_experts > 0) {
          const int64_t shared_idx = output_offset + p.routed_topk;
          p.topk_ids[shared_idx] = p.num_experts;
          p.topk_weights[shared_idx] = p.renormalize ? 1.0f : row_sum_for_renormalize / p.routed_scaling_factor;
        }
        if (p.renormalize) {
          const float scale = p.routed_scaling_factor / (row_sum_for_renormalize + 1e-20f);
          for (int i = 0; i < p.routed_topk; ++i) {
            p.topk_weights[output_offset + i] *= scale;
          }
        }
      } else {
        if (p.renormalize && row_sum_for_renormalize > 0.0f) {
          const float scale = 1.0f / row_sum_for_renormalize;
          for (int i = 0; i < p.routed_topk; ++i) {
            p.topk_weights[output_offset + i] *= scale;
          }
        }
      }
    }
  }
};

// Fast power-of-2 warp gating kernel (adapted from SGLang CUDA moe_topk_{softmax,sigmoid}_kernels.cu).
// Parameterized by LDG_PER_THREAD and FIXED_TPR (32 for full-subgroup rows E >= 32 * ELTS_PER_LDG,
// 0 for runtime power-of-2 threads_per_row < 32), eliminating runtime branches on hot E=256/512 paths.
template <GateKind Kind, typename scalar_t, int LDG_PER_THREAD, int FIXED_TPR = 0>
struct TopkGatingWarpKernel {
  static constexpr int ELTS_PER_LDG = kBytesPerLdg / sizeof(scalar_t);
  static constexpr int VPT = LDG_PER_THREAD * ELTS_PER_LDG;

  static_assert((ELTS_PER_LDG & (ELTS_PER_LDG - 1)) == 0, "ELTS_PER_LDG must be power of 2");
  static_assert((VPT & (VPT - 1)) == 0, "VPT must be power of 2");
  static_assert(FIXED_TPR == 0 || FIXED_TPR == kSubGroupSize, "FIXED_TPR must be 0 or kSubGroupSize");

  TopkGateParams<scalar_t> p;

  [[sycl::reqd_sub_group_size(kSubGroupSize)]] void operator()(sycl::nd_item<2> item) const {
    auto sg = item.get_sub_group();
    const int local_id_x = static_cast<int>(item.get_local_id(1));
    const int local_id_y = static_cast<int>(item.get_local_id(0));
    const int64_t group_id_x = static_cast<int64_t>(item.get_group(1));

    const int threads_per_row = (FIXED_TPR != 0) ? FIXED_TPR : p.threads_per_row;
    const int tpr_shift = (FIXED_TPR != 0) ? 5 : p.tpr_shift;
    const int rows_per_warp = (FIXED_TPR != 0) ? 1 : (kSubGroupSize >> tpr_shift);
    const int rows_per_cta = kWarpsPerCta * rows_per_warp;
    const int64_t thread_row =
        group_id_x * rows_per_cta + local_id_y * rows_per_warp + ((FIXED_TPR != 0) ? 0 : (local_id_x >> tpr_shift));
    const bool active = thread_row < p.num_tokens;
    // When FIXED_TPR == 32 the entire sub-group shares one row, so an early return is converged.
    // When FIXED_TPR == 0 (rows_per_warp > 1), inactive lanes must still reach subgroup_reduce_xor below.
    if constexpr (FIXED_TPR != 0) {
      if (!active) return;
    }

    const int num_experts = (FIXED_TPR != 0) ? (VPT * FIXED_TPR) : p.num_experts;
    const int64_t safe_thread_row = active ? thread_row : 0;
    const scalar_t* thread_row_ptr = p.gating_output + safe_thread_row * num_experts;
    const int thread_group_idx = (FIXED_TPR != 0) ? local_id_x : (local_id_x & (threads_per_row - 1));
    const int first_elt_read_by_thread = thread_group_idx * ELTS_PER_LDG;
    const scalar_t* thread_read_ptr = thread_row_ptr + first_elt_read_by_thread;

    using AccessType = aligned_vec<scalar_t, ELTS_PER_LDG>;
    scalar_t row_chunk_temp[VPT];
    if (active) {
      auto* row_chunk_vec_ptr = reinterpret_cast<AccessType*>(row_chunk_temp);
      const auto* vec_thread_read_ptr = reinterpret_cast<const AccessType*>(thread_read_ptr);

#pragma unroll
      for (int ii = 0; ii < LDG_PER_THREAD; ++ii) {
        row_chunk_vec_ptr[ii] = vec_thread_read_ptr[ii * threads_per_row];
      }
    } else {
#pragma unroll
      for (int ii = 0; ii < VPT; ++ii) {
        row_chunk_temp[ii] = static_cast<scalar_t>(0);
      }
    }

    const int cols_per_group_ldg = ELTS_PER_LDG * threads_per_row;
    float row_chunk[VPT];

    if constexpr (Kind == GateKind::Sigmoid) {
#pragma unroll
      for (int ii = 0; ii < VPT; ++ii) {
        row_chunk[ii] = fast_sigmoid(static_cast<float>(row_chunk_temp[ii]));
      }
      if (p.correction_bias != nullptr) {
        using BiasVec = aligned_vec<float, 4>;
        static_assert(ELTS_PER_LDG % 4 == 0, "ELTS_PER_LDG must be a multiple of 4 for 16B float bias loads");
        constexpr int kBiasVecsPerLdg = ELTS_PER_LDG / 4;
#pragma unroll
        for (int ldg = 0; ldg < LDG_PER_THREAD; ++ldg) {
          const int base_col = first_elt_read_by_thread + ldg * cols_per_group_ldg;
#pragma unroll
          for (int bv = 0; bv < kBiasVecsPerLdg; ++bv) {
            const BiasVec bias_vec = *reinterpret_cast<const BiasVec*>(p.correction_bias + base_col + bv * 4);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
              row_chunk[ldg * ELTS_PER_LDG + bv * 4 + j] += bias_vec[j];
            }
          }
        }
      }
    } else {
#pragma unroll
      for (int ii = 0; ii < VPT; ++ii) {
        row_chunk[ii] = static_cast<float>(row_chunk_temp[ii]);
      }

      float thread_max = row_chunk[0];
#pragma unroll
      for (int ii = 1; ii < VPT; ++ii) {
        thread_max = sycl::max(thread_max, row_chunk[ii]);
      }

      sgl_sycl::subgroup_reduce_xor<sgl_sycl::MaxOp>(sg, thread_max, threads_per_row);

      float row_sum = 0.0f;
#pragma unroll
      for (int ii = 0; ii < VPT; ++ii) {
        row_chunk[ii] = sycl::native::exp2((row_chunk[ii] - thread_max) * kLog2E);
        row_sum += row_chunk[ii];
      }

      sgl_sycl::subgroup_reduce_xor<sgl_sycl::SumOp>(sg, row_sum, threads_per_row);

      const float reciprocal_row_sum = 1.0f / row_sum;
#pragma unroll
      for (int ii = 0; ii < VPT; ++ii) {
        row_chunk[ii] *= reciprocal_row_sum;
      }
    }

    const int64_t out_row_base = thread_row * p.total_topk;
    float row_sum_for_renormalize = 0.0f;

    for (int k_idx = 0; k_idx < p.routed_topk; ++k_idx) {
      float max_val = row_chunk[0];
      int expert = first_elt_read_by_thread;
#pragma unroll
      for (int ldg = 0, col = first_elt_read_by_thread; ldg < LDG_PER_THREAD; ++ldg, col += cols_per_group_ldg) {
#pragma unroll
        for (int ii = 0; ii < ELTS_PER_LDG; ++ii) {
          const float val = row_chunk[ldg * ELTS_PER_LDG + ii];
          if (val > max_val) {
            max_val = val;
            expert = col + ii;
          }
        }
      }

      sgl_sycl::ArgMaxState best{max_val, expert};
      sgl_sycl::subgroup_reduce_xor<sgl_sycl::ArgMaxOp>(sg, best, threads_per_row);
      max_val = best.val;
      expert = best.idx;

      if (active && thread_group_idx == 0) {
        const int64_t idx = out_row_base + k_idx;
        if constexpr (Kind == GateKind::Sigmoid) {
          if (p.correction_bias != nullptr) {
            max_val -= p.correction_bias[expert];
          }
        }
        p.topk_weights[idx] = max_val;
        p.topk_ids[idx] = expert;
        row_sum_for_renormalize += max_val;
      }

      if (k_idx + 1 < p.routed_topk) {
        const int vec_idx = expert / ELTS_PER_LDG;
        const int ldg_group_for_expert = vec_idx >> tpr_shift;
        const int thread_to_clear_in_group = vec_idx & (threads_per_row - 1);
        if (thread_group_idx == thread_to_clear_in_group) {
          // Use compile-time constant index loop so IGC keeps row_chunk[] in GRFs without scratch spill.
          const int target_idx = ldg_group_for_expert * ELTS_PER_LDG + (expert & (ELTS_PER_LDG - 1));
#pragma unroll
          for (int ii = 0; ii < VPT; ++ii) {
            if (ii == target_idx) row_chunk[ii] = kNegInfinity;
          }
        }
      }
    }

    if (active && thread_group_idx == 0) {
      if constexpr (Kind == GateKind::Sigmoid) {
        if (p.num_fused_shared_experts > 0) {
          const int64_t last_idx = out_row_base + p.routed_topk;
          p.topk_weights[last_idx] = p.renormalize ? 1.0f : row_sum_for_renormalize / p.routed_scaling_factor;
          p.topk_ids[last_idx] = num_experts;
        }
        if (p.renormalize) {
          const float scale = p.routed_scaling_factor / (row_sum_for_renormalize + 1e-20f);
          for (int k_idx = 0; k_idx < p.routed_topk; ++k_idx) {
            p.topk_weights[out_row_base + k_idx] *= scale;
          }
        }
      } else {
        if (p.renormalize && row_sum_for_renormalize > 0.0f) {
          const float scale = 1.0f / row_sum_for_renormalize;
          for (int k_idx = 0; k_idx < p.routed_topk; ++k_idx) {
            p.topk_weights[out_row_base + k_idx] *= scale;
          }
        }
      }
    }
  }
};

template <GateKind Kind, typename scalar_t>
void dispatch_topk_gate(TopkGateParams<scalar_t> params, sycl::queue& queue) {
  constexpr int ELTS_PER_LDG = kBytesPerLdg / sizeof(scalar_t);
  constexpr int kMaxLdg = 512 / (kSubGroupSize * ELTS_PER_LDG);  // 2 for fp16/bf16, 4 for fp32
  const int n = params.num_experts;
  const bool aligned = (reinterpret_cast<std::uintptr_t>(params.gating_output) % kBytesPerLdg) == 0 &&
                       (params.correction_bias == nullptr ||
                        (reinterpret_cast<std::uintptr_t>(params.correction_bias) % kBytesPerLdg) == 0);
  if (aligned && n >= ELTS_PER_LDG && (n & (n - 1)) == 0) {
    const int vecs = n / ELTS_PER_LDG;
    const int threads_per_row = std::min(vecs, kSubGroupSize);
    const int ldg_per_thread = std::max(1, vecs / kSubGroupSize);
    params.threads_per_row = threads_per_row;
    params.tpr_shift = __builtin_ctz(threads_per_row);
    const int rows_per_warp = kSubGroupSize >> params.tpr_shift;
    const int64_t num_blocks = div_up<int64_t>(div_up<int64_t>(params.num_tokens, rows_per_warp), kWarpsPerCta);
    const sycl::range<2> grid(1, static_cast<size_t>(num_blocks));
    const sycl::range<2> block(kWarpsPerCta, kSubGroupSize);
    DISPATCH_ALIGNED_VEC_SIZE(kMaxLdg, ldg_per_thread, [&] {
      if constexpr (VEC_SIZE > 1) {
        sycl_kernel_submit(
            grid * block, block, queue, TopkGatingWarpKernel<Kind, scalar_t, VEC_SIZE, kSubGroupSize>{params});
      } else if (threads_per_row == kSubGroupSize) {
        sycl_kernel_submit(grid * block, block, queue, TopkGatingWarpKernel<Kind, scalar_t, 1, kSubGroupSize>{params});
      } else {
        sycl_kernel_submit(grid * block, block, queue, TopkGatingWarpKernel<Kind, scalar_t, 1, 0>{params});
      }
    });
    return;
  }

  using Fallback = FusedTopkGateFallback<Kind, scalar_t>;
  auto range = Fallback::get_nd_range(params.num_tokens, params.num_experts);
  sycl_kernel_submit(range.get_global_range(), range.get_local_range(), queue, Fallback{params});
}

}  // namespace

namespace at::native::xpu {

// Fused sigmoid + top-k expert selection (optional correction_bias, renormalization, and 1 fused shared expert):
//   scores = sigmoid(gating_output) [+ correction_bias]; select top (n_topk - num_fused_shared_experts) experts.
// Shapes:
//   gating_output:   [n_tokens, n_experts] (XPU, fp16/bf16/fp32, contiguous, 0 < n_experts <= 512)
//   topk_weights:    [n_tokens, n_topk]    (XPU, fp32, contiguous)
//   topk_indices:    [n_tokens, n_topk]    (XPU, int32, contiguous)
//   correction_bias: [n_experts]           (optional, XPU, fp32, contiguous)
SGL_KERNEL_EXPORT void topk_sigmoid(
    at::Tensor& topk_weights,
    at::Tensor& topk_indices,
    at::Tensor& gating_output,
    bool renormalize,
    const c10::optional<at::Tensor>& correction_bias,
    double routed_scaling_factor,
    int64_t num_fused_shared_experts) {
  CHECK_INPUT(2, gating_output);
  CHECK_INPUT(2, at::kFloat, topk_weights);
  CHECK_INPUT(2, at::kInt, topk_indices);
  CHECK_SAME_DEVICE(gating_output, topk_weights, topk_indices);

  const int64_t n_tokens = gating_output.size(0);
  const int64_t n_experts = gating_output.size(1);
  TORCH_CHECK(n_experts > 0 && n_experts <= 512, "n_experts only support (0, 512], got ", n_experts);
  TORCH_CHECK(topk_weights.size(0) == n_tokens, "topk_weights.size(0) must equal n_tokens");
  TORCH_CHECK(topk_indices.size(0) == n_tokens, "topk_indices.size(0) must equal n_tokens");

  const int64_t n_topk = topk_weights.size(1);
  TORCH_CHECK(topk_indices.size(1) == n_topk, "topk_indices.size(1) must equal topk_weights.size(1)");
  TORCH_CHECK(
      num_fused_shared_experts >= 0 && num_fused_shared_experts <= 1, "num_fused_shared_experts must be in [0, 1]");
  TORCH_CHECK(
      n_topk > num_fused_shared_experts,
      "topk must be greater than num_fused_shared_experts, got topk = ",
      n_topk,
      ", num_fused_shared_experts = ",
      num_fused_shared_experts);
  const int64_t routed_topk = n_topk - num_fused_shared_experts;
  TORCH_CHECK(
      routed_topk <= n_experts,
      "routed topk must be less than or equal to num_experts, got routed_topk = ",
      routed_topk,
      ", num_experts = ",
      n_experts);
  TORCH_CHECK(
      !(num_fused_shared_experts > 0 && !renormalize && routed_scaling_factor == 0.0),
      "routed_scaling_factor must be non-zero when num_fused_shared_experts > 0 and renormalize is false");

  const float* bias_ptr = nullptr;
  if (correction_bias.has_value()) {
    const auto& bias = correction_bias.value();
    CHECK_INPUT(1, at::kFloat, bias);
    CHECK_SAME_DEVICE(gating_output, bias);
    CHECK_SHAPE(bias, n_experts);
    bias_ptr = bias.data_ptr<float>();
  }

  const at::DeviceGuard device_guard(gating_output.device());
  if (n_tokens == 0) {
    return;
  }

  auto queue = at::xpu::getCurrentXPUStream().queue();

  SGL_KERNEL_PERF_SCOPE(
      "topk_sigmoid",
      queue,
      static_cast<double>(gating_output.numel()) * static_cast<double>(gating_output.element_size()) +
          static_cast<double>(topk_weights.numel()) * static_cast<double>(topk_weights.element_size()) +
          static_cast<double>(topk_indices.numel()) * static_cast<double>(topk_indices.element_size()),
      0.0);

  AT_DISPATCH_FLOATING_TYPES_V2(gating_output.scalar_type(), "fused_topk_sigmoid_kernel", [&] {
    TopkGateParams<scalar_t> params{
        gating_output.data_ptr<scalar_t>(),
        topk_weights.data_ptr<float>(),
        topk_indices.data_ptr<int32_t>(),
        bias_ptr,
        n_tokens,
        static_cast<int>(n_experts),
        static_cast<int>(routed_topk),
        static_cast<int>(n_topk),
        0,
        0,
        static_cast<float>(routed_scaling_factor),
        static_cast<int>(num_fused_shared_experts),
        renormalize,
    };
    dispatch_topk_gate<GateKind::Sigmoid, scalar_t>(params, queue);
  });
}

// Fused softmax + top-k expert selection (optional renormalization):
//   scores = softmax(gating_output, dim=-1); select top n_topk experts per token.
// Shapes:
//   gating_output: [n_tokens, n_experts] (XPU, fp16/bf16/fp32, contiguous, 0 < n_experts <= 512)
//   topk_weights:  [n_tokens, n_topk]    (XPU, fp32, contiguous, 0 < n_topk <= n_experts)
//   topk_indices:  [n_tokens, n_topk]    (XPU, int32, contiguous)
SGL_KERNEL_EXPORT void
topk_softmax(at::Tensor& topk_weights, at::Tensor& topk_indices, at::Tensor& gating_output, bool renormalize) {
  CHECK_INPUT(2, gating_output);
  CHECK_INPUT(2, at::kFloat, topk_weights);
  CHECK_INPUT(2, at::kInt, topk_indices);
  CHECK_SAME_DEVICE(gating_output, topk_weights, topk_indices);

  const int64_t n_tokens = gating_output.size(0);
  const int64_t n_experts = gating_output.size(1);
  TORCH_CHECK(n_experts > 0 && n_experts <= 512, "n_experts only support (0, 512], but got ", n_experts);
  TORCH_CHECK(
      topk_weights.size(0) == n_tokens,
      "topk_weights.size(0) must equal n_tokens, but got ",
      topk_weights.size(0),
      " vs ",
      n_tokens);
  TORCH_CHECK(
      topk_indices.size(0) == n_tokens,
      "topk_indices.size(0) must equal n_tokens, but got ",
      topk_indices.size(0),
      " vs ",
      n_tokens);

  const int64_t n_topk = topk_weights.size(1);
  TORCH_CHECK(
      topk_indices.size(1) == n_topk,
      "topk_indices.size(1) must equal topk_weights.size(1), but got ",
      topk_indices.size(1),
      " vs ",
      n_topk);
  TORCH_CHECK(
      0 < n_topk && n_topk <= n_experts,
      "n_topk must satisfy 0 < n_topk <= n_experts, but got n_topk=",
      n_topk,
      " and n_experts=",
      n_experts);

  const at::DeviceGuard device_guard(gating_output.device());
  if (n_tokens == 0) {
    return;
  }

  auto queue = at::xpu::getCurrentXPUStream().queue();

  SGL_KERNEL_PERF_SCOPE(
      "topk_softmax",
      queue,
      static_cast<double>(n_tokens) * static_cast<double>(n_experts) *
              static_cast<double>(gating_output.element_size()) +
          static_cast<double>(n_tokens) * static_cast<double>(n_topk) * (4.0 + 4.0),
      5.0 * static_cast<double>(n_tokens) * static_cast<double>(n_experts) +
          static_cast<double>(n_tokens) * static_cast<double>(n_topk) *
              (1.0 + std::log2(static_cast<double>(n_experts))));

  AT_DISPATCH_FLOATING_TYPES_V2(gating_output.scalar_type(), "fused_topk_softmax_kernel", [&]() {
    TopkGateParams<scalar_t> params{
        gating_output.data_ptr<scalar_t>(),
        topk_weights.data_ptr<float>(),
        topk_indices.data_ptr<int32_t>(),
        nullptr,
        n_tokens,
        static_cast<int>(n_experts),
        static_cast<int>(n_topk),
        static_cast<int>(n_topk),
        0,
        0,
        1.0f,
        0,
        renormalize,
    };
    dispatch_topk_gate<GateKind::Softmax, scalar_t>(params, queue);
  });
}

}  // namespace at::native::xpu
