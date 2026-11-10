#include <ATen/ATen.h>
#include <c10/xpu/XPUStream.h>
#include <torch/all.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <sycl/ext/oneapi/sub_group_mask.hpp>
#include <sycl/sycl.hpp>

#include "SGLKernelPerf.h"
#include "SYCLHelpers.h"
#include "Utils.h"
#include "sgl_kernel_export.h"

namespace at::native::xpu {

namespace TopKSigmoidImpl {

template <typename T>
struct FusedTopkSigmoid {
  static constexpr int sub_group_size = 32;
  static constexpr int max_group_size = 1024;
  static constexpr float kNegInfinity = -std::numeric_limits<float>::infinity();

  FusedTopkSigmoid(
      float* topk_weights,
      int* topk_ids,
      const T* gating_output,
      const float* correction_bias,
      const bool renormalize,
      const float routed_scaling_factor,
      const int num_fused_shared_experts,
      const int tokens,
      const int experts,
      const int top_k)
      : topk_weights(topk_weights),
        topk_ids(topk_ids),
        gating_output(gating_output),
        correction_bias(correction_bias),
        renormalize(renormalize),
        routed_scaling_factor(routed_scaling_factor),
        num_fused_shared_experts(num_fused_shared_experts),
        tokens(tokens),
        experts(experts),
        top_k(top_k) {}

  static inline sycl::nd_range<3> get_nd_range(const int tokens, const int experts) {
    int calc_per_item = div_up(experts, sub_group_size);
    int group_size = div_up(experts, calc_per_item);
    group_size = group_size < sub_group_size ? sub_group_size : group_size;
    group_size = group_size < max_group_size ? group_size : max_group_size;
    int sub_groups_per_group = div_up(group_size, sub_group_size);
    group_size = sub_groups_per_group * sub_group_size;
    int global_size = div_up(tokens, sub_groups_per_group);
    sycl::range<3> local(1, 1, group_size);
    sycl::range<3> global(1, 1, global_size);
    return sycl::nd_range<3>(global * local, local);
  }

  [[sycl::reqd_sub_group_size(sub_group_size)]]
  void operator()(sycl::nd_item<3> item) const {
    int group_id = item.get_group_linear_id();
    int local_range = item.get_local_range(2);
    int sub_groups_per_group = local_range / sub_group_size;

    sycl::sub_group sg = item.get_sub_group();
    int sg_id = sg.get_group_id();
    int sg_local_id = sg.get_local_id();

    int tid = group_id * sub_groups_per_group + sg_id;
    if (tid >= tokens) return;

    const int row_offset = tid * experts;
    const int output_offset = tid * top_k;
    const int routed_topk = top_k - num_fused_shared_experts;
    float row_sum_for_renormalize = 0.0f;

    for (int k = 0; k < routed_topk; ++k) {
      float max_score = kNegInfinity;
      int max_expert = experts;
      for (int expert = sg_local_id; expert < experts; expert += sub_group_size) {
        bool selected = false;
        for (int prior_k = 0; prior_k < k; ++prior_k) {
          selected |= topk_ids[output_offset + prior_k] == expert;
        }
        if (!selected) {
          float logit = static_cast<float>(gating_output[row_offset + expert]);
          float score = 1.0f / (1.0f + sycl::native::exp(-logit));
          if (correction_bias != nullptr) score += correction_bias[expert];
          if (score > max_score || (score == max_score && expert < max_expert)) {
            max_score = score;
            max_expert = expert;
          }
        }
      }

      for (int offset = sub_group_size / 2; offset > 0; offset /= 2) {
        float other_score = sycl::permute_group_by_xor(sg, max_score, offset);
        int other_expert = sycl::permute_group_by_xor(sg, max_expert, offset);
        if (other_score > max_score || (other_score == max_score && other_expert < max_expert)) {
          max_score = other_score;
          max_expert = other_expert;
        }
      }

      if (sg_local_id == 0) {
        float logit = static_cast<float>(gating_output[row_offset + max_expert]);
        float weight = 1.0f / (1.0f + sycl::native::exp(-logit));
        topk_weights[output_offset + k] = weight;
        topk_ids[output_offset + k] = max_expert;
        row_sum_for_renormalize += weight;
      }
      sycl::group_barrier(sg);
    }

    if (sg_local_id == 0) {
      if (num_fused_shared_experts > 0) {
        const int shared_idx = output_offset + routed_topk;
        topk_ids[shared_idx] = experts;
        topk_weights[shared_idx] = renormalize ? 1.0f : row_sum_for_renormalize / routed_scaling_factor;
      }

      if (renormalize) {
        const float scale = routed_scaling_factor / (row_sum_for_renormalize + 1e-20f);
        for (int i = 0; i < routed_topk; ++i) {
          topk_weights[output_offset + i] *= scale;
        }
      }
    }
  }

  float* topk_weights;
  int* topk_ids;
  const T* gating_output;
  const float* correction_bias;
  const bool renormalize;
  const float routed_scaling_factor;
  const int num_fused_shared_experts;
  const int tokens;
  const int experts;
  const int top_k;
};

/// Aligned array type
template <
    typename T,
    /// Number of elements in the array
    int N,
    /// Alignment requirement in bytes
    int Alignment = sizeof(T) * N>
class alignas(Alignment) AlignedArray {
  T data[N];
};

static constexpr int sub_group_size = 32;
static constexpr int WARP_SIZE = sub_group_size;
static constexpr float NEG_INIFINITY = -std::numeric_limits<float>::infinity();
#define MAX(a, b) ((a) > (b) ? (a) : (b))
#define MIN(a, b) ((a) < (b) ? (a) : (b))

/*
  This gating kernel is adapted from
  https://github.com/sgl-project/sglang/blob/v0.5.12/sgl-kernel/csrc/moe/moe_topk_sigmoid_kernels.cu

  A Top-K gating sigmoid written to exploit when the number of experts in the MoE layers
  are a small power of 2. This allows us to cleanly share the rows among the threads in
  a single warp and eliminate communication between warps (so no need to use shared mem).

  It fuses the sigmoid, max and argmax into a single kernel.

  Limitations:
  1) This implementation is intended for when the number of experts is a small power of 2.
  2) This implementation assumes k is small, but will work for any k.
*/

template <typename T, int VPT, int NUM_EXPERTS, int WARPS_PER_CTA, int BYTES_PER_LDG>
struct TopkGatingSigmoid {
  [[sycl::reqd_sub_group_size(sub_group_size)]] void operator()(sycl::nd_item<2> item) const {
    // We begin by enforcing compile time assertions and setting up compile time constants.
    static_assert(VPT == (VPT & -VPT), "VPT must be power of 2");
    static_assert(NUM_EXPERTS == (NUM_EXPERTS & -NUM_EXPERTS), "NUM_EXPERTS must be power of 2");
    static_assert(BYTES_PER_LDG == (BYTES_PER_LDG & -BYTES_PER_LDG), "BYTES_PER_LDG must be power of 2");
    static_assert(BYTES_PER_LDG <= 16, "BYTES_PER_LDG must be leq 16");

    // Number of bytes each thread pulls in per load
    static constexpr int ELTS_PER_LDG = BYTES_PER_LDG / sizeof(T);
    static constexpr int ELTS_PER_ROW = NUM_EXPERTS;
    static constexpr int THREADS_PER_ROW = ELTS_PER_ROW / VPT;
    static constexpr int LDG_PER_THREAD = VPT / ELTS_PER_LDG;

    // Restrictions based on previous section.
    static_assert(VPT % ELTS_PER_LDG == 0, "The elements per thread must be a multiple of the elements per ldg");
    static_assert(WARP_SIZE % THREADS_PER_ROW == 0, "The threads per row must cleanly divide the threads per warp");
    static_assert(THREADS_PER_ROW == (THREADS_PER_ROW & -THREADS_PER_ROW), "THREADS_PER_ROW must be power of 2");
    static_assert(THREADS_PER_ROW <= WARP_SIZE, "THREADS_PER_ROW can be at most warp size");

    // We have NUM_EXPERTS elements per row. We specialize for small #experts
    static constexpr int ELTS_PER_WARP = WARP_SIZE * VPT;
    static constexpr int ROWS_PER_WARP = ELTS_PER_WARP / ELTS_PER_ROW;
    static constexpr int ROWS_PER_CTA = WARPS_PER_CTA * ROWS_PER_WARP;

    // Restrictions for previous section.
    static_assert(ELTS_PER_WARP % ELTS_PER_ROW == 0, "The elts per row must cleanly divide the total elt per warp");

    // ===================== From this point, we finally start computing run-time variables. ========================

    // Compute CTA and warp rows. We pack multiple rows into a single warp, and a block contains WARPS_PER_CTA warps.
    // This, each block processes a chunk of rows. We start by computing the start row for each block.
    auto sg = item.get_sub_group();
    auto local_id_x = item.get_local_id(1);
    auto local_id_y = item.get_local_id(0);
    auto group_id_x = item.get_group(1);

    const int cta_base_row = group_id_x * ROWS_PER_CTA;

    // Now, using the base row per thread block, we compute the base row per warp.
    const int warp_base_row = cta_base_row + local_id_y * ROWS_PER_WARP;

    // The threads in a warp are split into sub-groups that will work on a row.
    // We compute row offset for each thread sub-group
    const int thread_row_in_warp = local_id_x / THREADS_PER_ROW;
    const int thread_row = warp_base_row + thread_row_in_warp;

    // Threads with indices out of bounds should early exit here.
    if (thread_row >= num_rows) {
      return;
    }

    const bool row_is_active = finished ? !finished[thread_row] : true;

    // We finally start setting up the read pointers for each thread. First, each thread jumps to the start of the
    // row it will read.
    const T* thread_row_ptr = input + thread_row * ELTS_PER_ROW;

    // Now, we compute the group each thread belong to in order to determine the first column to start loads.
    const int thread_group_idx = local_id_x % THREADS_PER_ROW;
    const int first_elt_read_by_thread = thread_group_idx * ELTS_PER_LDG;
    const T* thread_read_ptr = thread_row_ptr + first_elt_read_by_thread;

    // Determine the pointer type to use to read in the data depending on the BYTES_PER_LDG template param. In theory,
    // this can support all powers of 2 up to 16.
    // NOTE(woosuk): The original implementation uses CUTLASS aligned array here.
    // We defined our own aligned array and use it here to avoid the dependency on CUTLASS.
    using AccessType = AlignedArray<T, ELTS_PER_LDG>;

    // Finally, we pull in the data from global mem
    T row_chunk_temp[VPT];
    AccessType* row_chunk_vec_ptr = reinterpret_cast<AccessType*>(&row_chunk_temp);
    const AccessType* vec_thread_read_ptr = reinterpret_cast<const AccessType*>(thread_read_ptr);
#pragma unroll
    // Note(Byron): interleaved loads to achieve better memory coalescing
    // | thread[0] | thread[1] | thread[2] | thread[3] | thread[0] | thread[1] | thread[2] | thread[3] | ...
    for (int ii = 0; ii < LDG_PER_THREAD; ++ii) {
      row_chunk_vec_ptr[ii] = vec_thread_read_ptr[ii * THREADS_PER_ROW];
    }

    float row_chunk[VPT];
#pragma unroll
    // Note(Byron): upcast logits to float32
    for (int ii = 0; ii < VPT; ++ii) {
      float val = static_cast<float>(row_chunk_temp[ii]);
      val = 1.0f / (1.0f + sycl::native::exp(-val));
      if (correction_bias != nullptr) {
        /*
        LDG is interleaved
        |thread0 LDG| |thread1 LDG| |thread0 LDG| |thread1 LDG|
        |--------- group0 --------| |----------group1 --------|
                                      ^ local2
        */
        const int group_id = ii / ELTS_PER_LDG;
        const int local_id = ii % ELTS_PER_LDG;
        const int expert_idx = first_elt_read_by_thread + group_id * THREADS_PER_ROW * ELTS_PER_LDG + local_id;
        val = val + correction_bias[expert_idx];
      }
      row_chunk[ii] = val;
    }

    // Now, row_chunk contains the sigmoid of the row chunk. Now, I want to find the topk elements in each row, along
    // with the max index.
    int start_col = first_elt_read_by_thread;
    static constexpr int COLS_PER_GROUP_LDG = ELTS_PER_LDG * THREADS_PER_ROW;

    float row_sum_for_renormalize = 0;

    const int topk = k + num_fused_shared_experts;

    for (int k_idx = 0; k_idx < k; ++k_idx) {
      // First, each thread does the local argmax
      float max_val = row_chunk[0];
      int expert = start_col;
#pragma unroll
      for (int ldg = 0, col = start_col; ldg < LDG_PER_THREAD; ++ldg, col += COLS_PER_GROUP_LDG) {
#pragma unroll
        for (int ii = 0; ii < ELTS_PER_LDG; ++ii) {
          float val = row_chunk[ldg * ELTS_PER_LDG + ii];

          // No check on the experts here since columns with the smallest index are processed first and only
          // updated if > (not >=)
          if (val > max_val) {
            max_val = val;
            expert = col + ii;
          }
        }
      }

// Now, we perform the argmax reduce. We use the butterfly pattern so threads reach consensus about the max.
// This will be useful for K > 1 so that the threads can agree on "who" had the max value. That thread can
// then blank out their max with -inf and the warp can run more iterations...
#pragma unroll
      for (int mask = THREADS_PER_ROW / 2; mask > 0; mask /= 2) {
        float other_max = sycl::permute_group_by_xor(sg, max_val, mask);
        int other_expert = sycl::permute_group_by_xor(sg, expert, mask);

        // We want lower indices to "win" in every thread so we break ties this way
        if (other_max > max_val || (other_max == max_val && other_expert < expert)) {
          max_val = other_max;
          expert = other_expert;
        }
      }

      // Write the max for this k iteration to global memory.
      if (thread_group_idx == 0) {
        // Add a guard to ignore experts not included by this node
        const bool node_uses_expert = expert >= start_expert && expert < end_expert;
        const bool should_process_row = row_is_active && node_uses_expert;

        // The lead thread from each sub-group will write out the final results to global memory. (This will be a
        // single) thread per row of the input/output matrices.
        const int idx = topk * thread_row + k_idx;
        if (correction_bias != nullptr) {
          max_val -= correction_bias[expert];
        }
        output[idx] = max_val;
        indices[idx] = should_process_row ? (expert - start_expert) : NUM_EXPERTS;
        row_sum_for_renormalize += max_val;
      }

      // Finally, we clear the value in the thread with the current max if there is another iteration to run.
      if (k_idx + 1 < k) {
        const int ldg_group_for_expert = expert / COLS_PER_GROUP_LDG;
        const int thread_to_clear_in_group = (expert / ELTS_PER_LDG) % THREADS_PER_ROW;

        // Only the thread in the group which produced the max will reset the "winning" value to -inf.
        if (thread_group_idx == thread_to_clear_in_group) {
          const int offset_for_expert = expert % ELTS_PER_LDG;
          // Safe to set to any negative value since row_chunk values must be between 0 and 1.
          row_chunk[ldg_group_for_expert * ELTS_PER_LDG + offset_for_expert] = -10000.f;
        }
      }
    }

    if (num_fused_shared_experts > 0 && thread_group_idx == 0) {
      const int last_idx = topk * thread_row + k;
      output[last_idx] = renormalize ? 1.0f : row_sum_for_renormalize / routed_scaling_factor;
      indices[last_idx] = NUM_EXPERTS;
    }

    // Fuse renormalization of topk_weights into this kernel
    if (renormalize && thread_group_idx == 0) {
      float row_sum_for_renormalize_inv = routed_scaling_factor / (row_sum_for_renormalize + 1e-20f);
#pragma unroll
      for (int k_idx = 0; k_idx < k; ++k_idx) {
        const int idx = topk * thread_row + k_idx;
        output[idx] = output[idx] * row_sum_for_renormalize_inv;
      }
    }
  }

  const T* input;
  const bool* finished;
  float* output;
  const int num_rows;
  int* indices;
  const float* correction_bias;
  const int k;
  const int start_expert;
  const int end_expert;
  const bool renormalize;
  const float routed_scaling_factor;
  const int num_fused_shared_experts;
};

namespace detail {
// Constructs some constants needed to partition the work across threads at compile time.
template <typename T, int EXPERTS, int BYTES_PER_LDG>
struct TopkConstants {
  static constexpr int ELTS_PER_LDG = BYTES_PER_LDG / sizeof(T);
  static_assert(EXPERTS / (ELTS_PER_LDG * WARP_SIZE) == 0 || EXPERTS % (ELTS_PER_LDG * WARP_SIZE) == 0, "");
  static constexpr int VECs_PER_THREAD = MAX(1, EXPERTS / (ELTS_PER_LDG * WARP_SIZE));
  static constexpr int VPT = VECs_PER_THREAD * ELTS_PER_LDG;
  static constexpr int THREADS_PER_ROW = EXPERTS / VPT;
  static constexpr int ROWS_PER_WARP = WARP_SIZE / THREADS_PER_ROW;
};
}  // namespace detail

template <typename T, int NUM_EXPERTS, int WARPS_PER_TB>
void launch_topk_gating_sigmoid(
    const T* input,
    const bool* finished,
    float* output,
    int* indices,
    const float* correction_bias,
    const int num_rows,
    const int k,
    const int start_expert,
    const int end_expert,
    const bool renormalize,
    const float routed_scaling_factor,
    const int num_fused_shared_experts,
    sycl::queue& queue) {
  static constexpr std::size_t MAX_BYTES_PER_LDG = 16;

  static constexpr int BYTES_PER_LDG = MIN(MAX_BYTES_PER_LDG, sizeof(T) * NUM_EXPERTS);
  using Constants = detail::TopkConstants<T, NUM_EXPERTS, BYTES_PER_LDG>;
  static constexpr int VPT = Constants::VPT;
  static constexpr int ROWS_PER_WARP = Constants::ROWS_PER_WARP;
  const int num_warps = (num_rows + ROWS_PER_WARP - 1) / ROWS_PER_WARP;
  const int num_blocks = (num_warps + WARPS_PER_TB - 1) / WARPS_PER_TB;

  sycl::range<2> grid(1, num_blocks);
  sycl::range<2> block(WARPS_PER_TB, WARP_SIZE);

  using Kernel = TopkGatingSigmoid<T, VPT, NUM_EXPERTS, WARPS_PER_TB, BYTES_PER_LDG>;

  Kernel task{
      input,
      finished,
      output,
      num_rows,
      indices,
      correction_bias,
      k,
      start_expert,
      end_expert,
      renormalize,
      routed_scaling_factor,
      num_fused_shared_experts};

  sycl_kernel_submit(grid * block, block, queue, task);
}

// One subgroup per token, one vector load per lane.
//
// Lane `l` owns the V contiguous experts [l*V, l*V+V).  Each of the k rounds finds the
// subgroup-wide maximum key with a `reduce_over_group`, takes the lowest lane holding it
// (a ballot), and asks that lane for the slot, so ties resolve to the lowest expert id.
// Rank k's lane keeps the winner, and the weights, their rank-ordered sum and the
// stores then run in parallel on the first k lanes instead of serially on lane 0.
//
// The mode picks the numerics:
//  - kBiasedKey:  TopkGatingSigmoid's. Key = sigmoid + bias, weight = key - bias,
//                 cleared experts drop to -10000.
//  - kRecompute:  FusedTopkSigmoid's. Same key, weight = sigmoid of the selected logit.
//  - kMuseFast:   Muse routing at 128/256 experts, top-8. The multiplier is folded into
//                 an exp2/fast-reciprocal ranking key; the weight is the exact fp32
//                 sigmoid of the selected logit.
//  - kMuseExact:  Muse routing at any other shape; exact key and weight.
enum class SubgroupMode { kBiasedKey, kRecompute, kMuseFast, kMuseExact };

// The logits arrive as a plain vector load of `Raw`, the integer or float unit that has
// T's layout: `sycl::vec` has no bf16 element type.
template <typename T>
struct LogitBits {
  using Raw = uint16_t;
  static float to_float(Raw bits) {
    return static_cast<float>(sycl::bit_cast<T>(bits));
  }
};
template <>
struct LogitBits<float> {
  using Raw = float;
  static float to_float(Raw value) {
    return value;
  }
};

// 1 / y for y >= 1, bit-identical to the correctly rounded `1.0f / y` the kernels are built
// with (-cl-fp32-correctly-rounded-divide-sqrt), without its multi-instruction division
// sequence: the hardware reciprocal plus one fma Newton step.  The step is correctly rounded
// for every float in [1, 2^120); checked exhaustively on CRI against `1.0f / y` over all
// 2^30 floats in [1, inf].  Above that the quotient nears the subnormal range, and large
// y (including inf) takes the division itself.
inline float reciprocal_ge_one(float y) {
  if (y >= 0x1p120f) {
    return 1.0f / y;
  }
  const float r = sycl::native::recip(y);
  return sycl::fma(sycl::fma(-y, r, 1.0f), r, r);
}

struct SubgroupArguments {
  float* weights;
  int* ids;
  const float* correction_bias;     // null for no bias
  const int* local_expert_mapping;  // Muse only; null when a rank owns every expert
  const int* num_valid_tokens;      // Muse only; device scalar, null when every row is real
  int tokens;
  int experts;
  int routed_topk;
  int num_fused_shared_experts;
  float router_multiplier;  // Muse only
  float route_scale;        // routed_scaling_factor
  float division_eps;
  bool renormalize;
};

// Output weights of the Muse modes: the exact fp32 sigmoid of the scaled logit.
inline float muse_routing_score(float logit, float multiplier) {
  return 1.0f / (1.0f + sycl::exp(-(logit * multiplier)));
}

template <typename T, int V, SubgroupMode kMode, bool kVector, int kFixedTopK>
struct SubgroupTopkSigmoid {
  static constexpr int kSubgroup = 32;
  static constexpr int kSubgroupsPerGroup = 8;
  static constexpr bool kMuse = kMode == SubgroupMode::kMuseFast || kMode == SubgroupMode::kMuseExact;
  static_assert(!kVector || V >= 2, "vector loads need at least two values per lane");

  using Raw = typename LogitBits<T>::Raw;
  static_assert(sizeof(T) == sizeof(Raw), "raw unit must have T's layout");
  using LogitVec = sycl::vec<Raw, V>;
  using BiasVec = sycl::vec<float, V>;

  // The vector loads need the logits and the bias aligned to one lane's slice.
  static bool aligned(const T* input, const float* bias) {
    auto aligned_to = [](const void* pointer, size_t bytes) {
      return reinterpret_cast<uintptr_t>(pointer) % bytes == 0;
    };
    return aligned_to(input, sizeof(LogitVec)) && (bias == nullptr || aligned_to(bias, sizeof(BiasVec)));
  }

  const T* input;
  SubgroupArguments args;

  [[sycl::reqd_sub_group_size(kSubgroup)]]
  void operator()(sycl::nd_item<1> item) const {
    constexpr float kInfinity = std::numeric_limits<float>::infinity();
    // main's TopkGatingSigmoid clears a taken expert to -10000; the others to -inf.
    constexpr float kTaken = kMode == SubgroupMode::kBiasedKey ? -10000.0f : -kInfinity;
    sycl::sub_group subgroup = item.get_sub_group();
    const int lane = static_cast<int>(subgroup.get_local_linear_id());
    const int row =
        static_cast<int>(item.get_group(0)) * kSubgroupsPerGroup + static_cast<int>(subgroup.get_group_linear_id());
    if (row >= args.tokens) {
      return;
    }
    const int routed = kFixedTopK > 0 ? kFixedTopK : args.routed_topk;
    const int stride = routed + args.num_fused_shared_experts;
    const int out = row * stride + lane;
    if constexpr (kMuse) {
      if (args.num_valid_tokens != nullptr && row >= *args.num_valid_tokens) {
        // A row past the real token count is padding: id -1 matches no expert.
        if (lane < stride) {
          args.ids[out] = -1;
          args.weights[out] = 0.0f;
        }
        return;
      }
    }

    const T* row_ptr = input + static_cast<size_t>(row) * args.experts;
    float logits[V];
    if constexpr (kVector) {
      LogitVec raw = *reinterpret_cast<const LogitVec*>(row_ptr + lane * V);
#pragma unroll
      for (int i = 0; i < V; ++i) {
        logits[i] = LogitBits<T>::to_float(raw[i]);
      }
    } else {
#pragma unroll
      for (int i = 0; i < V; ++i) {
        const int expert = lane * V + i;
        logits[i] = expert < args.experts ? static_cast<float>(row_ptr[expert]) : 0.0f;
      }
    }

    float values[V];
    // Ranking key.  kMuseFast folds the multiplier into the exponent:
    // exp(-x * m) == exp2(x * -m * log2e).  Its weights are recomputed exactly below.
    const float exp2_scale = args.router_multiplier * -1.4426950408889634f;
    float bias[V];
    if (args.correction_bias != nullptr) {
      if constexpr (kVector) {
        BiasVec bias_vec = *reinterpret_cast<const BiasVec*>(args.correction_bias + lane * V);
#pragma unroll
        for (int i = 0; i < V; ++i) {
          bias[i] = bias_vec[i];
        }
      } else {
#pragma unroll
        for (int i = 0; i < V; ++i) {
          const int expert = lane * V + i;
          bias[i] = expert < args.experts ? args.correction_bias[expert] : 0.0f;
        }
      }
    } else {
#pragma unroll
      for (int i = 0; i < V; ++i) {
        bias[i] = 0.0f;
      }
    }
#pragma unroll
    for (int i = 0; i < V; ++i) {
      float score;
      if constexpr (kMode == SubgroupMode::kMuseFast) {
        score = sycl::native::recip(1.0f + sycl::exp2(logits[i] * exp2_scale));
      } else if constexpr (kMode == SubgroupMode::kMuseExact) {
        score = muse_routing_score(logits[i], args.router_multiplier);
      } else {
        score = reciprocal_ge_one(1.0f + sycl::native::exp(-logits[i]));
      }
      values[i] = (kVector || lane * V + i < args.experts) ? score + bias[i] : -kInfinity;
    }

    int selected_id = -1;
    float selected_key = 0.0f;
#pragma unroll
    for (int k = 0; k < routed; ++k) {
      float lane_value = -kInfinity;
      int lane_slot = 0;
#pragma unroll
      for (int i = 0; i < V; ++i) {
        const bool greater = values[i] > lane_value;
        lane_value = greater ? values[i] : lane_value;
        lane_slot = greater ? i : lane_slot;
      }
      const float group_value = sycl::reduce_over_group(subgroup, lane_value, sycl::maximum<float>());
      uint32_t holders = 0;
      sycl::ext::oneapi::group_ballot(subgroup, lane_value == group_value).extract_bits(holders);
      const int winner_lane = __builtin_ctz(holders);
      const int winner_slot = sycl::select_from_group(subgroup, lane_slot, winner_lane);
      if (lane == k) {
        selected_id = winner_lane * V + winner_slot;
        selected_key = group_value;
      }
      if (lane == winner_lane) {
#pragma unroll
        for (int i = 0; i < V; ++i) {
          if (i == winner_slot) {
            values[i] = kTaken;
          }
        }
      }
    }

    // Rank k's lane produces rank k's weight.
    float weight = 0.0f;
    if (lane < routed) {
      if constexpr (kMode == SubgroupMode::kBiasedKey) {
        weight = args.correction_bias != nullptr ? selected_key - args.correction_bias[selected_id] : selected_key;
      } else if constexpr (kMuse) {
        weight = muse_routing_score(static_cast<float>(row_ptr[selected_id]), args.router_multiplier);
      } else {
        weight = reciprocal_ge_one(1.0f + sycl::native::exp(-static_cast<float>(row_ptr[selected_id])));
      }
    }
    // Sum in rank order rather than in tree order.
    float sum = 0.0f;
#pragma unroll
    for (int k = 0; k < routed; ++k) {
      sum += sycl::select_from_group(subgroup, weight, k);
    }
    if (lane < routed) {
      args.ids[out] =
          (kMuse && args.local_expert_mapping != nullptr) ? args.local_expert_mapping[selected_id] : selected_id;
      args.weights[out] = args.renormalize ? weight * (args.route_scale / (sum + args.division_eps)) : weight;
    } else if (lane < stride) {
      // The fused shared expert.
      args.ids[out] = args.experts;
      args.weights[out] = args.renormalize ? 1.0f : sum / args.route_scale;
    }
  }
};

template <typename T, int V, SubgroupMode kMode, bool kVector, int kFixedTopK = 0>
void launch_subgroup_topk_sigmoid(sycl::queue& queue, const T* input, const SubgroupArguments& args) {
  using Kernel = SubgroupTopkSigmoid<T, V, kMode, kVector, kFixedTopK>;
  const int groups = div_up(args.tokens, Kernel::kSubgroupsPerGroup);
  sycl::range<1> local(Kernel::kSubgroupsPerGroup * Kernel::kSubgroup);
  sycl::range<1> global(static_cast<size_t>(groups) * local[0]);
  sycl_kernel_submit(global, local, queue, Kernel{input, args});
}

// Vector-load launch for 32*V experts; false when the alignment does not allow it.
template <typename T, int V, SubgroupMode kMode, int kFixedTopK = 0>
bool try_launch_vector(sycl::queue& queue, const T* input, const SubgroupArguments& args) {
  if (!SubgroupTopkSigmoid<T, V, kMode, true, kFixedTopK>::aligned(input, args.correction_bias)) {
    return false;
  }
  launch_subgroup_topk_sigmoid<T, V, kMode, true, kFixedTopK>(queue, input, args);
  return true;
}

// Any expert count up to 256, with scalar loads.
template <typename T, SubgroupMode kMode>
void launch_scalar(sycl::queue& queue, const T* input, const SubgroupArguments& args) {
  switch (div_up(args.experts, 32)) {
    case 1:
      return launch_subgroup_topk_sigmoid<T, 1, kMode, false>(queue, input, args);
    case 2:
      return launch_subgroup_topk_sigmoid<T, 2, kMode, false>(queue, input, args);
    case 3:
      return launch_subgroup_topk_sigmoid<T, 3, kMode, false>(queue, input, args);
    case 4:
      return launch_subgroup_topk_sigmoid<T, 4, kMode, false>(queue, input, args);
    case 5:
      return launch_subgroup_topk_sigmoid<T, 5, kMode, false>(queue, input, args);
    case 6:
      return launch_subgroup_topk_sigmoid<T, 6, kMode, false>(queue, input, args);
    case 7:
      return launch_subgroup_topk_sigmoid<T, 7, kMode, false>(queue, input, args);
    case 8:
      return launch_subgroup_topk_sigmoid<T, 8, kMode, false>(queue, input, args);
    default:
      TORCH_CHECK(false, "the scalar subgroup kernel supports up to 256 experts, got ", args.experts);
  }
}

// The default path.  Takes the subgroup kernel where it applies and returns false to
// leave the launch to the row-per-thread-group kernels: pow2 expert counts up to 32 (and 64
// in 16-bit types), non-pow2 counts above 256, and misaligned views.
template <typename T>
bool try_launch_default_subgroup(sycl::queue& queue, const T* input, const SubgroupArguments& args) {
  if (args.tokens == 0 || args.routed_topk + args.num_fused_shared_experts > sub_group_size) {
    return false;
  }
  const int e = args.experts;
  const bool top8 = args.routed_topk == 8;
  if (e == 64) {
    // A lane's two logits are a 4-byte load in 16-bit types, and one token per subgroup
    // then loses to the original kernel's two tokens per subgroup at large token counts.
    return sizeof(T) == 4 && try_launch_vector<T, 2, SubgroupMode::kBiasedKey>(queue, input, args);
  } else if (e == 128) {
    return top8 ? try_launch_vector<T, 4, SubgroupMode::kBiasedKey, 8>(queue, input, args)
                : try_launch_vector<T, 4, SubgroupMode::kBiasedKey>(queue, input, args);
  } else if (e == 256) {
    return top8 ? try_launch_vector<T, 8, SubgroupMode::kBiasedKey, 8>(queue, input, args)
                : try_launch_vector<T, 8, SubgroupMode::kBiasedKey>(queue, input, args);
  } else if (e == 512) {
    return try_launch_vector<T, 16, SubgroupMode::kBiasedKey>(queue, input, args);
  } else if (e < 256 && (e & (e - 1)) != 0) {
    launch_scalar<T, SubgroupMode::kRecompute>(queue, input, args);
    return true;
  }
  return false;
}

// Muse routing: 128 and 256 experts at top-8 take the fast ranking key with vector
// loads; every other shape takes the exact key.
template <typename T>
void launch_muse_routing(sycl::queue& queue, const T* input, const SubgroupArguments& args) {
  if (args.routed_topk == 8) {
    if (args.experts == 256 && try_launch_vector<T, 8, SubgroupMode::kMuseFast, 8>(queue, input, args)) {
      return;
    }
    if (args.experts == 128 && try_launch_vector<T, 4, SubgroupMode::kMuseFast, 8>(queue, input, args)) {
      return;
    }
  }
  launch_scalar<T, SubgroupMode::kMuseExact>(queue, input, args);
}

template <typename T>
void launch_fused_topk_sigmoid(
    sycl::queue& queue,
    const T* gating_output,
    float* topk_weights,
    int* topk_indices,
    const float* correction_bias,
    const bool renormalize,
    const float routed_scaling_factor,
    const int num_fused_shared_experts,
    const int top_k,
    const int num_tokens,
    const int num_experts) {
  using Kernel = FusedTopkSigmoid<T>;
  auto range = Kernel::get_nd_range(num_tokens, num_experts);
  Kernel task(
      topk_weights,
      topk_indices,
      gating_output,
      correction_bias,
      renormalize,
      routed_scaling_factor,
      num_fused_shared_experts,
      num_tokens,
      num_experts,
      top_k);
  sycl_kernel_submit(range.get_global_range(), range.get_local_range(), queue, task);
}

template <typename T>
void fused_topk_sigmoid(
    const T* gating_output,
    float* topk_weights,
    int* topk_indices,
    const float* correction_bias,
    const bool renormalize,
    const float routed_scaling_factor,
    const int num_fused_shared_experts,
    const int num_tokens,
    const int num_experts,
    const int topk) {
  auto queue = at::xpu::getCurrentXPUStream().queue();
  constexpr int WARPS_PER_TB = 4;

  const SubgroupArguments args{
      topk_weights,
      topk_indices,
      correction_bias,
      nullptr,
      nullptr,
      num_tokens,
      num_experts,
      topk - num_fused_shared_experts,
      num_fused_shared_experts,
      1.0f,
      routed_scaling_factor,
      1e-20f,
      renormalize};
  if (try_launch_default_subgroup<T>(queue, gating_output, args)) {
    return;
  }

#define LAUNCH_GATING_SIGMOID(TYPE, NUM_EXPERTS, WARPS_PER_TB) \
  launch_topk_gating_sigmoid<TYPE, NUM_EXPERTS, WARPS_PER_TB>( \
      gating_output,                                           \
      nullptr,                                                 \
      topk_weights,                                            \
      topk_indices,                                            \
      correction_bias,                                         \
      num_tokens,                                              \
      topk - num_fused_shared_experts,                         \
      0,                                                       \
      num_experts,                                             \
      renormalize,                                             \
      routed_scaling_factor,                                   \
      num_fused_shared_experts,                                \
      queue);

  switch (num_experts) {
    case 1:
      LAUNCH_GATING_SIGMOID(T, 1, WARPS_PER_TB);
      break;
    case 2:
      LAUNCH_GATING_SIGMOID(T, 2, WARPS_PER_TB);
      break;
    case 4:
      LAUNCH_GATING_SIGMOID(T, 4, WARPS_PER_TB);
      break;
    case 8:
      LAUNCH_GATING_SIGMOID(T, 8, WARPS_PER_TB);
      break;
    case 16:
      LAUNCH_GATING_SIGMOID(T, 16, WARPS_PER_TB);
      break;
    case 32:
      LAUNCH_GATING_SIGMOID(T, 32, WARPS_PER_TB);
      break;
    case 64:
      LAUNCH_GATING_SIGMOID(T, 64, WARPS_PER_TB);
      break;
    case 128:
      LAUNCH_GATING_SIGMOID(T, 128, WARPS_PER_TB);
      break;
    case 256:
      LAUNCH_GATING_SIGMOID(T, 256, WARPS_PER_TB);
      break;
    case 512:
      LAUNCH_GATING_SIGMOID(T, 512, WARPS_PER_TB);
      break;
    default:
      launch_fused_topk_sigmoid(
          queue,
          gating_output,
          topk_weights,
          topk_indices,
          correction_bias,
          renormalize,
          routed_scaling_factor,
          num_fused_shared_experts,
          topk,
          num_tokens,
          num_experts);
  }
#undef LAUNCH_GATING_SIGMOID
}
};  // namespace TopKSigmoidImpl

namespace {
// Validation shared by topk_sigmoid and topk_sigmoid.muse_routing. Returns the bias pointer (or null).
const float* check_topk_sigmoid_inputs(
    const at::Tensor& topk_weights,
    const at::Tensor& topk_indices,
    const at::Tensor& gating_output,
    bool renormalize,
    const c10::optional<at::Tensor>& correction_bias,
    double routed_scaling_factor,
    int64_t num_fused_shared_experts) {
  CHECK_DIM(2, gating_output);
  CHECK_DIM(2, topk_weights);
  int64_t n_experts = gating_output.size(1);
  TORCH_CHECK(n_experts <= 512, "n_experts only support up to 512, got ", n_experts);
  CHECK_DTYPE(at::kFloat, topk_weights);
  CHECK_DTYPE(at::kInt, topk_indices);

  int64_t n_topk = topk_weights.size(1);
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

  if (!correction_bias.has_value()) {
    return nullptr;
  }
  const auto& bias = correction_bias.value();
  CHECK_SHAPE(bias, n_experts);
  CHECK_DTYPE(at::kFloat, bias);
  return bias.data_ptr<float>();
}
}  // namespace

/**
 * @brief Perform topk after sigmoid on gating_output.
 * @param topk_weights The topk_weights tensor of shape [n_tokens, n_topk].
 * @param topk_indices The topk_indices tensor of shape [n_tokens, n_topk].
 * @param gating_output The gating output tensor of shape [n_tokens, n_experts].
 * @param renormalize The renormalize bool whether the topk_weights needs to be renormalized.
 * @param correction_bias The correction_bias tensor of shape [num_experts].
 * @param routed_scaling_factor Scale of the renormalized weights.
 * @param num_fused_shared_experts Number of fused shared experts (0 or 1).
 * @return void.
 */
SGL_KERNEL_EXPORT void topk_sigmoid(
    at::Tensor& topk_weights,
    at::Tensor& topk_indices,
    at::Tensor& gating_output,
    bool renormalize,
    const c10::optional<at::Tensor>& correction_bias,
    double routed_scaling_factor,
    int64_t num_fused_shared_experts) {
  const int64_t n_tokens = gating_output.size(0);
  const int64_t n_experts = gating_output.size(1);
  const int64_t n_topk = topk_weights.size(1);
  const float* bias_ptr = check_topk_sigmoid_inputs(
      topk_weights,
      topk_indices,
      gating_output,
      renormalize,
      correction_bias,
      routed_scaling_factor,
      num_fused_shared_experts);

#if defined(CUTLASS_SYCL_PROFILING_ENABLED)
  const double flops = 0.0;
  const double bytes = static_cast<double>(gating_output.numel()) * static_cast<double>(gating_output.element_size()) +
                       static_cast<double>(topk_weights.numel()) * static_cast<double>(topk_weights.element_size()) +
                       static_cast<double>(topk_indices.numel()) * static_cast<double>(topk_indices.element_size());
  auto profiling_queue = at::xpu::getCurrentXPUStream().queue();
  SGL_KERNEL_PERF_SCOPE("topk_sigmoid", profiling_queue, bytes, flops);
#endif

  // Cover Float in addition to the reduced float types (Half, BFloat16): some
  // models (e.g. Nemotron-3-Nano MoE) emit fp32 router gating logits. The kernel
  // already upcasts each element to float internally, so the fp32 path is a
  // no-op cast and adds no numerical change.
  AT_DISPATCH_FLOATING_TYPES_V2(gating_output.scalar_type(), "fused_topk_sigmoid_kernel", [&] {
    TopKSigmoidImpl::fused_topk_sigmoid<scalar_t>(
        gating_output.data_ptr<scalar_t>(),
        topk_weights.data_ptr<float>(),
        topk_indices.data_ptr<int>(),
        bias_ptr,
        renormalize,
        static_cast<float>(routed_scaling_factor),
        static_cast<int>(num_fused_shared_experts),
        n_tokens,
        n_experts,
        n_topk);
  });
}

/**
 * @brief Muse-Spark sigmoid top-k routing (op topk_sigmoid.muse_routing): <= 256 experts, top-k <= 8, no fused
 *        shared experts, XPU tensors. Runs the same subgroup kernel as topk_sigmoid.
 * @param routed_scaling_factor Scale of the renormalized weights (Muse "route_scale").
 * @param router_output_multiplier Scales logits before the sigmoid.
 * @param division_eps Added to the renormalization denominator.
 * @param local_expert_mapping Optional int32 [num_experts] global->local expert id table.
 * @param num_valid_tokens Optional int32 device scalar; rows at or after it get id -1, weight 0.
 */
SGL_KERNEL_EXPORT void topk_sigmoid_muse_routing(
    at::Tensor& topk_weights,
    at::Tensor& topk_indices,
    at::Tensor& gating_output,
    bool renormalize,
    const c10::optional<at::Tensor>& correction_bias,
    double routed_scaling_factor,
    double router_output_multiplier,
    double division_eps,
    const c10::optional<at::Tensor>& local_expert_mapping,
    const c10::optional<at::Tensor>& num_valid_tokens) {
  const float* bias_ptr = check_topk_sigmoid_inputs(
      topk_weights, topk_indices, gating_output, renormalize, correction_bias, routed_scaling_factor, 0);
  const int64_t n_tokens = gating_output.size(0);
  const int64_t n_experts = gating_output.size(1);
  const int64_t n_topk = topk_weights.size(1);
  TORCH_CHECK(gating_output.is_xpu() && topk_weights.is_xpu() && topk_indices.is_xpu(), "tensors must be on XPU");
  TORCH_CHECK(
      !local_expert_mapping.has_value() || local_expert_mapping->is_xpu(), "local_expert_mapping must be on XPU");
  TORCH_CHECK(!num_valid_tokens.has_value() || num_valid_tokens->is_xpu(), "num_valid_tokens must be on XPU");
  TORCH_CHECK(gating_output.is_contiguous(), "gating_output must be contiguous");
  TORCH_CHECK(n_experts <= 256, "Muse routing supports up to 256 experts, got ", n_experts);
  TORCH_CHECK(topk_weights.size(0) == n_tokens, "topk_weights must be [n_tokens, topk]");
  TORCH_CHECK(topk_indices.sizes() == topk_weights.sizes(), "topk_indices and topk_weights must have the same shape");
  TORCH_CHECK(topk_weights.is_contiguous() && topk_indices.is_contiguous(), "outputs must be contiguous");
  TORCH_CHECK(
      0 < n_topk && n_topk <= std::min<int64_t>(n_experts, 8), "Muse routing needs 0 < topk <= min(num_experts, 8)");
  if (bias_ptr != nullptr) {
    TORCH_CHECK(correction_bias.value().is_xpu(), "correction_bias must be on XPU");
    TORCH_CHECK(correction_bias.value().is_contiguous(), "correction_bias must be contiguous");
  }
  const int* mapping_ptr = nullptr;
  if (local_expert_mapping.has_value()) {
    const auto& mapping = local_expert_mapping.value();
    TORCH_CHECK(mapping.dim() == 1 && mapping.size(0) == n_experts, "local_expert_mapping must be 1D [num_experts]");
    TORCH_CHECK(mapping.scalar_type() == at::kInt, "local_expert_mapping must be int32");
    TORCH_CHECK(mapping.is_contiguous(), "local_expert_mapping must be contiguous");
    mapping_ptr = mapping.data_ptr<int>();
  }
  const int* valid_ptr = nullptr;
  if (num_valid_tokens.has_value()) {
    const auto& valid = num_valid_tokens.value();
    TORCH_CHECK(valid.numel() == 1, "num_valid_tokens must be a single element tensor");
    TORCH_CHECK(valid.scalar_type() == at::kInt, "num_valid_tokens must be int32");
    valid_ptr = valid.data_ptr<int>();
  }
  if (n_tokens == 0) {
    return;
  }
  auto muse_queue = at::xpu::getCurrentXPUStream().queue();
  AT_DISPATCH_FLOATING_TYPES_V2(gating_output.scalar_type(), "topk_sigmoid_muse_routing", [&] {
    TopKSigmoidImpl::launch_muse_routing<scalar_t>(
        muse_queue,
        gating_output.data_ptr<scalar_t>(),
        TopKSigmoidImpl::SubgroupArguments{
            topk_weights.data_ptr<float>(),
            topk_indices.data_ptr<int>(),
            bias_ptr,
            mapping_ptr,
            valid_ptr,
            static_cast<int>(n_tokens),
            static_cast<int>(n_experts),
            static_cast<int>(n_topk),
            0,
            static_cast<float>(router_output_multiplier),
            static_cast<float>(routed_scaling_factor),
            static_cast<float>(division_eps),
            renormalize});
  });
}
}  // namespace at::native::xpu
