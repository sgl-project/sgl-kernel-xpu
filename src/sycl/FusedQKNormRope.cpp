#include <ATen/ATen.h>
#include <ATen/Parallel.h>
#include <c10/core/DeviceGuard.h>
#include <c10/xpu/XPUStream.h>
#include <torch/all.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <sycl/sycl.hpp>
#include <type_traits>
#include <utility>
#include <vector>

#include "Device.h"
#include "Norm.h"
#include "SGLKernelPerf.h"
#include "SYCLHelpers.h"
#include "Utils.h"
#include "VecUtils.h"
#include "cutlass/float8.h"
#include "sgl_kernel/aligned_vec.h"
#include "sgl_kernel_export.h"

namespace at::native::xpu {

namespace {

// dispatch pattern used only in this file
#define SGL_DISPATCH_FLOATING_TYPES_V2_AND_FP8(TYPE, NAME, ...) \
  do {                                                          \
    if ((TYPE) == at::ScalarType::Float8_e4m3fn) {              \
      using scalar_t = cutlass::float_e4m3_t;                   \
      (__VA_ARGS__)();                                          \
    } else {                                                    \
      SYCL_DISPATCH_FLOATING_TYPES_V2(TYPE, NAME, __VA_ARGS__); \
    }                                                           \
  } while (0)

#define _SGL_HEAD_DIM_CASE(DIM, ...)    \
  case (DIM): {                         \
    constexpr int64_t kHeadDim = (DIM); \
    return (__VA_ARGS__)();             \
  }

#define SGL_DISPATCH_HEAD_DIM(HEAD_DIM, NAME, ...)                                   \
  [&]() -> decltype(auto) {                                                          \
    switch (HEAD_DIM) {                                                              \
      _SGL_HEAD_DIM_CASE(64, __VA_ARGS__)                                            \
      _SGL_HEAD_DIM_CASE(96, __VA_ARGS__)                                            \
      _SGL_HEAD_DIM_CASE(128, __VA_ARGS__)                                           \
      _SGL_HEAD_DIM_CASE(256, __VA_ARGS__)                                           \
      default:                                                                       \
        TORCH_CHECK(false, "Unsupported head dimension for ", NAME, ": ", HEAD_DIM); \
    }                                                                                \
  }()

// Uses exp2(x * log2_base) instead of pow(base, x): exp2 lowers to a single
// hardware instruction on Intel GPUs, whereas pow goes through a slow
// polynomial path. Callers precompute log2_base = log2(base) once on the host.
inline float computeFreqYarn(float log2_base, int rotary_dim, int half_dim, float factor, float low, float high) {
  const float exponent = -2.0f * static_cast<float>(half_dim) / static_cast<float>(rotary_dim);
  float freq = sycl::exp2(exponent * log2_base);

  if (factor != 1.0f) {
    float inv_freq_extrapolation = freq;
    float inv_freq_interpolation = freq / factor;

    float high_adj = high;
    if (sycl::fabs(low - high_adj) <= 1e-6f) {
      high_adj += 0.001f;
    }

    float dim_value = 2.0f * static_cast<float>(half_dim);
    float linear_func = (dim_value - low) / (high_adj - low);
    float ramp_func = sycl::fmin(sycl::fmax(linear_func, 0.0f), 1.0f);

    freq = inv_freq_interpolation * (1.0f - ramp_func) + inv_freq_extrapolation * ramp_func;
  }

  return freq;
}

struct PersistentLaunchConfig {
  int64_t blockSize;
  int64_t gridSize;
};

template <typename scalar_t, int64_t kElemsPerThread>
constexpr int max_vec_for_elems() {
  constexpr int max_pow2_div = static_cast<int>(kElemsPerThread & -kElemsPerThread);
  constexpr int v = std::min(max_vec_size<scalar_t>(), max_pow2_div);
  return (v == 2) ? 1 : v;
}

inline int64_t capWorkgroupSize(int64_t maxWgSize, int64_t subgroupSize) {
  if (subgroupSize == 16) {
    maxWgSize = std::min<int64_t>(maxWgSize, 512);
  }
  return std::max(maxWgSize, subgroupSize);
}

inline PersistentLaunchConfig computePersistentLaunchConfig(int64_t totalWork, int64_t subgroupSize) {
  auto dev_id = current_device_id();
  const int64_t maxWgSize = capWorkgroupSize(device_max_work_group_size(dev_id), subgroupSize);

  const int64_t maxSubgroupsPerWg = std::max<int64_t>(1, maxWgSize / subgroupSize);
  const int64_t subgroupsPerWg = std::max<int64_t>(1, std::min<int64_t>(totalWork, maxSubgroupsPerWg));
  const int64_t blockSize = subgroupsPerWg * subgroupSize;

  const int64_t totalResource = std::max<int64_t>(
      subgroupSize, device_max_work_items_per_tile(dev_id) / device_max_sub_group_size(dev_id) * subgroupSize);
  const int64_t maxResidentBlocks = std::max<int64_t>(1, totalResource / blockSize);
  const int64_t neededBlocks = div_up(totalWork, subgroupsPerWg);
  const int64_t gridSize = std::max<int64_t>(1, std::min(neededBlocks, maxResidentBlocks));

  return {blockSize, gridSize};
}

template <typename T>
inline T* rowPtr(T* base, int64_t token_id, int64_t head_id, int64_t token_stride, int64_t head_stride) {
  return base + token_id * token_stride + head_id * head_stride;
}

// (x_re + i*x_im) * (f_re + i*f_im); outputs may alias the inputs.
inline void ropeRotate(float x_re, float x_im, float f_re, float f_im, float& out_re, float& out_im) {
  out_re = x_re * f_re - x_im * f_im;
  out_im = x_re * f_im + x_im * f_re;
}

template <bool ApplyNorm, typename scalar_t, int head_dim>
constexpr int fused_qk_norm_rope_sg_size() {
  if constexpr (
      !ApplyNorm || (head_dim != 96 && (std::is_same_v<scalar_t, cutlass::float_e4m3_t> || head_dim == 256))) {
    return 32;
  }
  return NUM_REDUCE_STAGES;
}

// Unified QKV Norm+RoPE / WeightScale+RoPE kernel (packed QKV layout):
// analytic (YaRN-aware) RoPE frequencies computed on the fly.
// `ApplyNorm = true` corresponds to `fused_qk_norm_rope`;
// `ApplyNorm = false` corresponds to `fused_qk_rope`.
template <int head_dim, bool interleave, bool ApplyNorm, typename scalar_t, int VecSize>
struct FusedQKNormRopeKernel {
  static constexpr int kSgSize = fused_qk_norm_rope_sg_size<ApplyNorm, scalar_t, head_dim>();

  scalar_t* qkv;
  int64_t num_heads_q;
  int64_t num_heads_k;
  int64_t num_heads_v;
  float eps;
  const scalar_t* q_weight;
  const scalar_t* k_weight;
  float log2_base;
  const int* position_ids;
  int64_t num_tokens;
  float factor;
  float low;
  float high;
  float attention_factor;
  int rotary_dim;

  [[sycl::reqd_sub_group_size(kSgSize)]] void operator()(sycl::nd_item<1> item) const {
    using accscalar_t = float;
    constexpr int numElemsPerThread = head_dim / kSgSize;
    static_assert(numElemsPerThread % VecSize == 0, "VecSize must evenly divide numElemsPerThread");
    static_assert(
        !interleave || numElemsPerThread % 2 == 0, "numElemsPerThread must be even for the interleaved pairing");
    constexpr int numChunks = numElemsPerThread / VecSize;
    using VecT = aligned_vec<scalar_t, VecSize>;

    auto sg = item.get_sub_group();
    const int laneId = static_cast<int>(item.get_local_id(0) % kSgSize);
    const int warpId = static_cast<int>(item.get_local_id(0) / kSgSize);
    const int warpsPerBlock = static_cast<int>(item.get_local_range(0) / kSgSize);
    const uint32_t startWorkerId = static_cast<uint32_t>(item.get_group(0)) * warpsPerBlock + warpId;
    const uint32_t numWorkers = static_cast<uint32_t>(item.get_group_range(0)) * warpsPerBlock;

    const uint32_t totalQKHeads = static_cast<uint32_t>(num_heads_q + num_heads_k);
    const uint32_t totalWarps = static_cast<uint32_t>(num_tokens) * totalQKHeads;

    for (uint32_t globalWarpId = startWorkerId; globalWarpId < totalWarps; globalWarpId += numWorkers) {
      const int64_t tokenIdx = static_cast<int64_t>(globalWarpId / totalQKHeads);
      const int64_t headIdx = static_cast<int64_t>(globalWarpId % totalQKHeads);
      const bool isQ = headIdx < num_heads_q;
      const int64_t localHeadIdx = isQ ? headIdx : (headIdx - num_heads_q);

      const int64_t totalHeads = num_heads_q + num_heads_k + num_heads_v;
      const int64_t rowStride = totalHeads * head_dim;
      const int64_t kColOffset = num_heads_q * head_dim;
      const int64_t headColOffset = isQ ? localHeadIdx * head_dim : kColOffset + localHeadIdx * head_dim;
      const int64_t rowBase = tokenIdx * rowStride + headColOffset;
      const int64_t offsetThread = rowBase + static_cast<int64_t>(laneId) * numElemsPerThread;

      accscalar_t elements[numElemsPerThread];
      accscalar_t sumOfSquares = 0.0f;
#pragma unroll
      for (int c = 0; c < numChunks; c++) {
        const VecT in_vec = *reinterpret_cast<const VecT*>(qkv + offsetThread + c * VecSize);
#pragma unroll
        for (int v = 0; v < VecSize; v++) {
          const accscalar_t val = static_cast<accscalar_t>(in_vec[v]);
          elements[c * VecSize + v] = val;
          if constexpr (ApplyNorm) {
            sumOfSquares += val * val;
          }
        }
      }

      float scale_factor = 1.0f;
      if constexpr (ApplyNorm) {
        sumOfSquares = sycl::reduce_over_group(sg, sumOfSquares, sycl::plus<float>());
        scale_factor = sycl::rsqrt(sumOfSquares / static_cast<float>(head_dim) + eps);
      }

      const scalar_t* weight_ptr = isQ ? q_weight : k_weight;
#pragma unroll
      for (int c = 0; c < numChunks; c++) {
        const VecT w_vec = *reinterpret_cast<const VecT*>(weight_ptr + laneId * numElemsPerThread + c * VecSize);
#pragma unroll
        for (int v = 0; v < VecSize; v++) {
          const accscalar_t weight = static_cast<accscalar_t>(w_vec[v]);
          if constexpr (ApplyNorm) {
            elements[c * VecSize + v] *= scale_factor * weight;
          } else {
            elements[c * VecSize + v] *= weight;
          }
        }
      }

      const float pos_id = static_cast<float>(position_ids[tokenIdx]);
      const int rotary_lanes = rotary_dim / numElemsPerThread;
      const bool applyRotary = (laneId < rotary_lanes);

      if constexpr (interleave) {
        if (applyRotary) {
          constexpr int numPairs = numElemsPerThread / 2;
          // Pair members (2p, 2p+1) share half_dim and sin/cos.
#pragma unroll
          for (int p = 0; p < numPairs; p++) {
            const int dim_idx = laneId * numElemsPerThread + 2 * p;
            const int half_dim = dim_idx / 2;
            const float freq = computeFreqYarn(log2_base, rotary_dim, half_dim, factor, low, high);
            const float theta = pos_id * freq;
            float c = 0.0f;
            const float s = ApplyNorm ? sycl::sincos(theta, &c) : sycl::native::sin(theta);
            if constexpr (!ApplyNorm) {
              c = sycl::native::cos(theta);
            }
            const float x_re = elements[2 * p];
            const float x_im = elements[2 * p + 1];
            elements[2 * p] = (x_re * c - x_im * s) * attention_factor;
            elements[2 * p + 1] = (x_im * c + x_re * s) * attention_factor;
          }
        }
      } else {
        const int half_rotary_lanes = rotary_lanes / 2;
        const bool first_half = (laneId < half_rotary_lanes);
        const int half_base = laneId * numElemsPerThread - (first_half ? 0 : rotary_dim / 2);
#pragma unroll
        for (int i = 0; i < numElemsPerThread; i++) {
          const float partner = sycl::permute_group_by_xor(sg, elements[i], half_rotary_lanes);
          if (applyRotary) {
            const float swapped = first_half ? -partner : partner;
            const int half_dim = half_base + i;
            const float freq = computeFreqYarn(log2_base, rotary_dim, half_dim, factor, low, high);
            const float theta = pos_id * freq;
            float c = 0.0f;
            const float s = ApplyNorm ? sycl::sincos(theta, &c) : sycl::native::sin(theta);
            if constexpr (!ApplyNorm) {
              c = sycl::native::cos(theta);
            }
            elements[i] = (elements[i] * c + swapped * s) * attention_factor;
          }
        }
      }

#pragma unroll
      for (int c = 0; c < numChunks; c++) {
        VecT out_vec;
#pragma unroll
        for (int v = 0; v < VecSize; v++) {
          out_vec[v] = static_cast<scalar_t>(elements[c * VecSize + v]);
        }
        *reinterpret_cast<VecT*>(qkv + offsetThread + c * VecSize) = out_vec;
      }
    }
  }
};

template <int head_dim, bool interleave, bool ApplyNorm, typename scalar_t>
void launchFusedQKNormRopeImpl(
    void* qkv,
    int64_t num_tokens,
    int64_t num_heads_q,
    int64_t num_heads_k,
    int64_t num_heads_v,
    float eps,
    const void* q_weight,
    const void* k_weight,
    float base,
    const int* position_ids,
    float factor,
    float low,
    float high,
    float attention_factor,
    int rotary_dim,
    int vec_size,
    sycl::queue& q) {
  constexpr int kSgSize = fused_qk_norm_rope_sg_size<ApplyNorm, scalar_t, head_dim>();
  const int64_t totalQKHeads = num_heads_q + num_heads_k;
  const int64_t totalWarps = num_tokens * totalQKHeads;
  const auto launch_cfg = computePersistentLaunchConfig(totalWarps, kSgSize);
  const float log2_base = std::log2(base);

  constexpr int64_t kElemsPerThread = head_dim / kSgSize;
  constexpr int kMaxVec = max_vec_for_elems<scalar_t, kElemsPerThread>();

  DISPATCH_ALIGNED_VEC_SIZE_NO_VEC2(kMaxVec, vec_size, [&] {
    FusedQKNormRopeKernel<head_dim, interleave, ApplyNorm, scalar_t, static_cast<int>(VEC_SIZE)> kernel{
        static_cast<scalar_t*>(qkv),
        num_heads_q,
        num_heads_k,
        num_heads_v,
        eps,
        static_cast<const scalar_t*>(q_weight),
        static_cast<const scalar_t*>(k_weight),
        log2_base,
        position_ids,
        num_tokens,
        factor,
        low,
        high,
        attention_factor,
        rotary_dim};

    sycl_kernel_submit(
        sycl::range<1>(launch_cfg.gridSize * launch_cfg.blockSize), sycl::range<1>(launch_cfg.blockSize), q, kernel);
  });
}

template <bool ApplyNorm>
void launch_fused_qk_norm_or_rope(
    torch::Tensor& qkv,
    int64_t num_heads_q,
    int64_t num_heads_k,
    int64_t num_heads_v,
    int64_t head_dim,
    double eps,
    torch::Tensor& q_weight,
    torch::Tensor& k_weight,
    double base,
    bool is_neox,
    torch::Tensor& position_ids,
    double factor,
    double low,
    double high,
    double attention_factor,
    int64_t rotary_dim,
    const char* op_name) {
  CHECK_INPUT(2, qkv);
  CHECK_INPUT(1, at::ScalarType::Int, position_ids);
  CHECK_INPUT(1, qkv.scalar_type(), q_weight);
  CHECK_INPUT(1, qkv.scalar_type(), k_weight);

  TORCH_CHECK(q_weight.size(0) == head_dim, "Query weights size must match head dimension");
  TORCH_CHECK(k_weight.size(0) == head_dim, "Key weights size must match head dimension");
  TORCH_CHECK(
      rotary_dim > 0 && rotary_dim <= head_dim,
      "rotary_dim must be in the range (0, head_dim], got ",
      rotary_dim,
      " with head_dim ",
      head_dim);
  TORCH_CHECK(rotary_dim % 2 == 0, "rotary_dim must be even for RoPE, got ", rotary_dim);

  const int64_t num_tokens = qkv.size(0);
  TORCH_CHECK(position_ids.size(0) == num_tokens, "Number of tokens in position_ids must match QKV");
  const int64_t total_heads = num_heads_q + num_heads_k + num_heads_v;
  TORCH_CHECK(
      qkv.size(1) == total_heads * head_dim, "QKV tensor size must match total number of heads and head dimension");
  TORCH_CHECK(
      num_tokens * (num_heads_q + num_heads_k) <= static_cast<int64_t>(UINT32_MAX),
      op_name,
      ": (num_tokens * qk_heads) exceeds uint32 range");

  if (num_tokens == 0 || (num_heads_q + num_heads_k) == 0) {
    return;
  }

  auto queue = get_current_queue();
  const bool interleave = !is_neox;

  SGL_PERF_SCOPE(
      op_name,
      queue,
      2.0 * static_cast<double>(num_tokens) * (num_heads_q + num_heads_k) * head_dim * qkv.element_size() +
          2.0 * static_cast<double>(head_dim) * q_weight.element_size(),
      static_cast<double>(num_tokens) * (num_heads_q + num_heads_k) *
          ((ApplyNorm ? 4.0 * head_dim : 1.0 * head_dim) + 4.0 * rotary_dim));

  SGL_DISPATCH_FLOATING_TYPES_V2_AND_FP8(qkv.scalar_type(), (ApplyNorm ? "fused_qk_norm_rope" : "fused_qk_rope"), [&] {
    SGL_DISPATCH_HEAD_DIM(head_dim, op_name, [&] {
      if constexpr (!ApplyNorm && kHeadDim == 96) {
        TORCH_CHECK(false, "Unsupported head dimension for fused_qk_rope: ", head_dim);
      } else {
        constexpr int kSgSize = fused_qk_norm_rope_sg_size<ApplyNorm, scalar_t, static_cast<int>(kHeadDim)>();
        constexpr int64_t kElemsPerThread = kHeadDim / kSgSize;
        TORCH_CHECK(rotary_dim % kElemsPerThread == 0, "rotary_dim must be divisible by numElemsPerThread");
        if (is_neox) {
          TORCH_CHECK(
              rotary_dim % (2 * kElemsPerThread) == 0,
              "rotary_dim must be divisible by 2 * numElemsPerThread for neox style, got ",
              rotary_dim);
          const int64_t half_rotary_lanes = rotary_dim / (2 * kElemsPerThread);
          TORCH_CHECK(
              half_rotary_lanes >= 1 && half_rotary_lanes < kSgSize &&
                  (half_rotary_lanes & (half_rotary_lanes - 1)) == 0,
              "half_rotary_lanes must be a power of 2 and less than ",
              kSgSize,
              " for neox style, got ",
              half_rotary_lanes);
        }
        constexpr int kMaxVec = max_vec_for_elems<scalar_t, kElemsPerThread>();
        const int vec_size = get_vec_size(kMaxVec, {qkv, q_weight, k_weight});
        SGL_DISPATCH_BOOL(interleave, INTERLEAVE, [&] {
          launchFusedQKNormRopeImpl<static_cast<int>(kHeadDim), INTERLEAVE, ApplyNorm, scalar_t>(
              qkv.data_ptr(),
              num_tokens,
              num_heads_q,
              num_heads_k,
              num_heads_v,
              static_cast<float>(eps),
              q_weight.data_ptr(),
              k_weight.data_ptr(),
              static_cast<float>(base),
              position_ids.data_ptr<int>(),
              static_cast<float>(factor),
              static_cast<float>(low),
              static_cast<float>(high),
              static_cast<float>(attention_factor),
              static_cast<int>(rotary_dim),
              vec_size,
              queue);
        });
      }
    });
  });
}

}  // namespace

SGL_KERNEL_EXPORT void fused_qk_norm_rope(
    torch::Tensor& qkv,
    int64_t num_heads_q,
    int64_t num_heads_k,
    int64_t num_heads_v,
    int64_t head_dim,
    double eps,
    torch::Tensor& q_weight,
    torch::Tensor& k_weight,
    double base,
    bool is_neox,
    torch::Tensor& position_ids,
    double factor,
    double low,
    double high,
    double attention_factor,
    int64_t rotary_dim) {
  launch_fused_qk_norm_or_rope<true>(
      qkv,
      num_heads_q,
      num_heads_k,
      num_heads_v,
      head_dim,
      eps,
      q_weight,
      k_weight,
      base,
      is_neox,
      position_ids,
      factor,
      low,
      high,
      attention_factor,
      rotary_dim,
      "fused_qk_norm_rope");
}

SGL_KERNEL_EXPORT void fused_qk_rope(
    torch::Tensor& qkv,
    int64_t num_heads_q,
    int64_t num_heads_k,
    int64_t num_heads_v,
    int64_t head_dim,
    torch::Tensor& q_weight,
    torch::Tensor& k_weight,
    double base,
    bool is_neox,
    torch::Tensor& position_ids,
    double factor,
    double low,
    double high,
    double attention_factor,
    int64_t rotary_dim) {
  launch_fused_qk_norm_or_rope<false>(
      qkv,
      num_heads_q,
      num_heads_k,
      num_heads_v,
      head_dim,
      0.0,
      q_weight,
      k_weight,
      base,
      is_neox,
      position_ids,
      factor,
      low,
      high,
      attention_factor,
      rotary_dim,
      "fused_qk_rope");
}

namespace {

template <typename scalar_t, typename index_t>
struct FusedQKNormRopeCacheParams {
  scalar_t* q_ptr;
  scalar_t* k_ptr;
  const scalar_t* q_weight_ptr;
  const scalar_t* k_weight_ptr;
  const void* cos_sin_cache_ptr;  // [max_position, rope_dim]
  const index_t* positions;       // [num_tokens]
  int64_t q_token_stride;
  int64_t k_token_stride;
  int64_t q_head_stride;
  int64_t k_head_stride;
  int64_t num_qo_heads;
  int64_t num_kv_heads;
  int64_t num_tokens;
  int64_t rope_dim;
  float eps;
  bool cache_is_fp32;
};

// SYCL Kernel for Fused QK Norm + RoPE using a precomputed cos/sin cache
// (mirrors CUDA's qknorm_rope.cuh).
template <int64_t kHeadDim, bool kIsNeox, typename scalar_t, typename index_t, int64_t kVecSize>
struct FusedQKNormRopeCacheKernel {
  static_assert(kHeadDim <= 256, "Only head_dim <= 256 is supported");
  static_assert(
      kHeadDim % NUM_REDUCE_STAGES == 0, "head_dim must be divisible by the sub-group size (NUM_REDUCE_STAGES)");

  static constexpr uint32_t kElemsPerThread = static_cast<uint32_t>(kHeadDim / NUM_REDUCE_STAGES);
  static_assert(kElemsPerThread % kVecSize == 0, "kVecSize must evenly divide kElemsPerThread");
  static_assert(
      kIsNeox || kElemsPerThread % 2 == 0, "kElemsPerThread must be even for the interleaved real/imag pairing");
  static constexpr uint32_t kNumChunks = kElemsPerThread / kVecSize;

  FusedQKNormRopeCacheParams<scalar_t, index_t> p;
  int64_t rotary_lanes;
  int64_t half_rotary_lanes;

  template <typename CacheT, typename SubGroup>
  inline void apply_cache_rope(
      SubGroup& sg, uint32_t lane_id, int64_t cos_base, int64_t sin_base, bool apply_rotary, float* elems) const {
    const auto* cos_ptr = static_cast<const CacheT*>(p.cos_sin_cache_ptr) + cos_base;
    const auto* sin_ptr = static_cast<const CacheT*>(p.cos_sin_cache_ptr) + sin_base;
    if constexpr (kIsNeox) {
      float permuted[kElemsPerThread];
#pragma unroll
      for (uint32_t i = 0; i < kElemsPerThread; ++i) {
        permuted[i] = sycl::permute_group_by_xor(sg, elems[i], static_cast<int>(half_rotary_lanes));
      }
      if (apply_rotary) {
        const bool first_half = static_cast<int64_t>(lane_id) < half_rotary_lanes;
        const int half_base =
            static_cast<int>(lane_id * kElemsPerThread) - (first_half ? 0 : static_cast<int>(p.rope_dim / 2));
#pragma unroll
        for (uint32_t i = 0; i < kElemsPerThread; ++i) {
          const float swapped = first_half ? -permuted[i] : permuted[i];
          const int half_idx = half_base + static_cast<int>(i);
          const float cos_v = static_cast<float>(cos_ptr[half_idx]);
          const float sin_v = static_cast<float>(sin_ptr[half_idx]);
          elems[i] = elems[i] * cos_v + swapped * sin_v;
        }
      }
    } else {
      if (apply_rotary) {
#pragma unroll
        for (uint32_t i = 0; i < kElemsPerThread; i += 2) {
          const int half_idx = static_cast<int>(lane_id * kElemsPerThread + i) / 2;
          ropeRotate(
              elems[i],
              elems[i + 1],
              static_cast<float>(cos_ptr[half_idx]),
              static_cast<float>(sin_ptr[half_idx]),
              elems[i],
              elems[i + 1]);
        }
      }
    }
  }

  [[sycl::reqd_sub_group_size(NUM_REDUCE_STAGES)]] void operator()(sycl::nd_item<1> item) const {
    auto sg = item.get_sub_group();
    const uint32_t lane_id = static_cast<uint32_t>(item.get_local_id(0) % NUM_REDUCE_STAGES);
    const uint32_t warp_id = static_cast<uint32_t>(item.get_local_id(0) / NUM_REDUCE_STAGES);
    const uint32_t warps_per_block = static_cast<uint32_t>(item.get_local_range(0) / NUM_REDUCE_STAGES);
    const uint32_t start_worker_id = static_cast<uint32_t>(item.get_group(0)) * warps_per_block + warp_id;
    const uint32_t num_workers = static_cast<uint32_t>(item.get_group_range(0)) * warps_per_block;

    const uint32_t nqk = static_cast<uint32_t>(p.num_qo_heads + p.num_kv_heads);
    const uint32_t num_works = nqk * static_cast<uint32_t>(p.num_tokens);

    for (uint32_t idx = start_worker_id; idx < num_works; idx += num_workers) {
      const int64_t token_id = static_cast<int64_t>(idx / nqk);
      const int64_t head_id = static_cast<int64_t>(idx % nqk);
      const bool load_q = head_id < p.num_qo_heads;

      scalar_t* row_ptr;
      const scalar_t* weight_ptr;
      if (load_q) {
        row_ptr = rowPtr(p.q_ptr, token_id, head_id, p.q_token_stride, p.q_head_stride);
        weight_ptr = p.q_weight_ptr;
      } else {
        row_ptr = rowPtr(p.k_ptr, token_id, head_id - p.num_qo_heads, p.k_token_stride, p.k_head_stride);
        weight_ptr = p.k_weight_ptr;
      }

      using VecT = aligned_vec<scalar_t, kVecSize>;
      float elems[kElemsPerThread];
      float sum_of_squares = 0.0f;
#pragma unroll
      for (uint32_t c = 0; c < kNumChunks; ++c) {
        const VecT in_vec = *reinterpret_cast<const VecT*>(row_ptr + lane_id * kElemsPerThread + c * kVecSize);
#pragma unroll
        for (uint32_t v = 0; v < kVecSize; ++v) {
          const float x = static_cast<float>(in_vec[v]);
          elems[c * kVecSize + v] = x;
          sum_of_squares += x * x;
        }
      }

      sum_of_squares = sycl::reduce_over_group(sg, sum_of_squares, sycl::plus<float>());
      const float norm_factor = sycl::rsqrt(sum_of_squares / static_cast<float>(kHeadDim) + p.eps);

#pragma unroll
      for (uint32_t c = 0; c < kNumChunks; ++c) {
        const VecT w_vec = *reinterpret_cast<const VecT*>(weight_ptr + lane_id * kElemsPerThread + c * kVecSize);
#pragma unroll
        for (uint32_t v = 0; v < kVecSize; ++v) {
          const float w = static_cast<float>(w_vec[v]);
          elems[c * kVecSize + v] *= norm_factor * w;
        }
      }

      const int64_t pos = static_cast<int64_t>(p.positions[token_id]);
      const int64_t cos_base = pos * p.rope_dim;
      const int64_t sin_base = cos_base + p.rope_dim / 2;
      const bool apply_rotary = static_cast<int64_t>(lane_id) < rotary_lanes;

      if (p.cache_is_fp32) {
        apply_cache_rope<float>(sg, lane_id, cos_base, sin_base, apply_rotary, elems);
      } else {
        apply_cache_rope<sycl::ext::oneapi::bfloat16>(sg, lane_id, cos_base, sin_base, apply_rotary, elems);
      }

#pragma unroll
      for (uint32_t c = 0; c < kNumChunks; ++c) {
        VecT out_vec;
#pragma unroll
        for (uint32_t v = 0; v < kVecSize; ++v) {
          out_vec[v] = static_cast<scalar_t>(elems[c * kVecSize + v]);
        }
        *reinterpret_cast<VecT*>(row_ptr + lane_id * kElemsPerThread + c * kVecSize) = out_vec;
      }
    }
  }
};

// CTA fallback for non-lane-aligned rope_dim in `fused_inplace_qknorm_rope`.
// head_dim, is_neox, and cache_is_fp32 are runtime parameters so only
// (scalar_t, index_t) are instantiated.
template <typename scalar_t, typename index_t>
struct FusedQKNormRopeCacheCTAKernel {
  FusedQKNormRopeCacheParams<scalar_t, index_t> p;
  int64_t head_dim;
  bool is_neox;
  sycl::local_accessor<float, 1> stage;

  template <typename CacheT>
  inline void
  write_cta_row(scalar_t* row_ptr, int64_t local_id, int64_t workgroup_size, int64_t cos_base, int64_t sin_base) const {
    const int64_t half_rope_dim = p.rope_dim / 2;
    const auto* cos_ptr = static_cast<const CacheT*>(p.cos_sin_cache_ptr) + cos_base;
    const auto* sin_ptr = static_cast<const CacheT*>(p.cos_sin_cache_ptr) + sin_base;
    for (int64_t dim = local_id; dim < head_dim; dim += workgroup_size) {
      float out = stage[dim];
      if (dim < p.rope_dim) {
        if (is_neox) {
          const bool first_half = dim < half_rope_dim;
          const int64_t partner_dim = first_half ? dim + half_rope_dim : dim - half_rope_dim;
          const float partner = stage[partner_dim];
          const int64_t half_idx = first_half ? dim : dim - half_rope_dim;
          const float cos_v = static_cast<float>(cos_ptr[half_idx]);
          const float sin_v = static_cast<float>(sin_ptr[half_idx]);
          out = out * cos_v + (first_half ? -partner : partner) * sin_v;
        } else {
          const bool even_dim = (dim & 1) == 0;
          const int64_t partner_dim = even_dim ? dim + 1 : dim - 1;
          const float partner = stage[partner_dim];
          const int64_t half_idx = dim / 2;
          const float cos_v = static_cast<float>(cos_ptr[half_idx]);
          const float sin_v = static_cast<float>(sin_ptr[half_idx]);
          out = even_dim ? out * cos_v - partner * sin_v : out * cos_v + partner * sin_v;
        }
      }
      row_ptr[dim] = static_cast<scalar_t>(out);
    }
  }

  [[sycl::reqd_sub_group_size(NUM_REDUCE_STAGES)]] void operator()(sycl::nd_item<1> item) const {
    const int64_t local_id = static_cast<int64_t>(item.get_local_id(0));
    const int64_t workgroup_size = static_cast<int64_t>(item.get_local_range(0));
    const int64_t workgroup_id = static_cast<int64_t>(item.get_group(0));
    const int64_t num_workgroups = static_cast<int64_t>(item.get_group_range(0));
    const uint32_t nqk = static_cast<uint32_t>(p.num_qo_heads + p.num_kv_heads);
    const uint32_t num_works = static_cast<uint32_t>(p.num_tokens) * nqk;

    for (uint32_t work_id = static_cast<uint32_t>(workgroup_id); work_id < num_works;
         work_id += static_cast<uint32_t>(num_workgroups)) {
      const int64_t token_id = static_cast<int64_t>(work_id / nqk);
      const int64_t head_id = static_cast<int64_t>(work_id % nqk);
      const bool load_q = head_id < p.num_qo_heads;

      scalar_t* row_ptr;
      const scalar_t* weight_ptr;
      if (load_q) {
        row_ptr = rowPtr(p.q_ptr, token_id, head_id, p.q_token_stride, p.q_head_stride);
        weight_ptr = p.q_weight_ptr;
      } else {
        row_ptr = rowPtr(p.k_ptr, token_id, head_id - p.num_qo_heads, p.k_token_stride, p.k_head_stride);
        weight_ptr = p.k_weight_ptr;
      }

      float sum_of_squares = 0.0f;
      for (int64_t dim = local_id; dim < head_dim; dim += workgroup_size) {
        const float x = static_cast<float>(row_ptr[dim]);
        stage[dim] = x;
        sum_of_squares += x * x;
      }

      sum_of_squares = sycl::reduce_over_group(item.get_group(), sum_of_squares, sycl::plus<float>());
      const float norm_factor = sycl::rsqrt(sum_of_squares / static_cast<float>(head_dim) + p.eps);

      item.barrier(sycl::access::fence_space::local_space);

      for (int64_t dim = local_id; dim < head_dim; dim += workgroup_size) {
        stage[dim] = stage[dim] * norm_factor * static_cast<float>(weight_ptr[dim]);
      }

      item.barrier(sycl::access::fence_space::local_space);

      const int64_t pos = static_cast<int64_t>(p.positions[token_id]);
      const int64_t cos_base = pos * p.rope_dim;
      const int64_t sin_base = cos_base + p.rope_dim / 2;

      if (p.cache_is_fp32) {
        write_cta_row<float>(row_ptr, local_id, workgroup_size, cos_base, sin_base);
      } else {
        write_cta_row<sycl::ext::oneapi::bfloat16>(row_ptr, local_id, workgroup_size, cos_base, sin_base);
      }

      item.barrier(sycl::access::fence_space::local_space);
    }
  }
};

// round_norm_before_rope: reproduce PyTorch eager `nn.RMSNorm` followed by
// RoPE in BF16 bit-for-bit on XPU for head_dim in {64, 128}.
template <int64_t kHeadDim, bool kIsNeox, typename scalar_t, typename index_t, int64_t kVecSize>
struct FusedQKNormRopeCacheEagerKernel {
  static constexpr uint32_t kElemsPerThread = static_cast<uint32_t>(kHeadDim / NUM_REDUCE_STAGES);
  static constexpr uint32_t kTorchLaneElems = 4;
  static constexpr uint32_t kPartials = kElemsPerThread / kTorchLaneElems;
  static_assert(kElemsPerThread % kTorchLaneElems == 0, "lane must hold whole torch-xpu reduction lanes");
  static_assert(kElemsPerThread % 2 == 0, "interleaved pairs must stay within a lane");
  static_assert(kElemsPerThread % kVecSize == 0, "kVecSize must evenly divide kElemsPerThread");
  static constexpr uint32_t kNumChunks = kElemsPerThread / kVecSize;

  FusedQKNormRopeCacheParams<scalar_t, index_t> p;

  static inline float roundToScalar(float v) {
    return static_cast<float>(static_cast<scalar_t>(v));
  }

  static inline float roundRopeProduct(float v, bool is_fp32_cache) {
    return is_fp32_cache ? v : roundToScalar(v);
  }

  template <typename CacheT, typename SubGroup>
  inline void apply_eager_rope(
      SubGroup& sg,
      uint32_t lane_id,
      int64_t cos_base,
      int64_t sin_base,
      bool first_half,
      bool neox_rotary_lane,
      uint32_t partner_lane,
      float* elems) const {
#pragma clang fp contract(off)
    constexpr bool kFp32Cache = std::is_same_v<CacheT, float>;
    const auto* cos_ptr = static_cast<const CacheT*>(p.cos_sin_cache_ptr) + cos_base;
    const auto* sin_ptr = static_cast<const CacheT*>(p.cos_sin_cache_ptr) + sin_base;
    if constexpr (kIsNeox) {
      float partner[kElemsPerThread];
#pragma unroll
      for (uint32_t i = 0; i < kElemsPerThread; ++i) {
        partner[i] = sycl::select_from_group(sg, elems[i], partner_lane);
      }
      if (neox_rotary_lane) {
        const int64_t half_offset = first_half ? 0 : p.rope_dim / 2;
#pragma unroll
        for (uint32_t i = 0; i < kElemsPerThread; ++i) {
          const int64_t half_idx = static_cast<int64_t>(lane_id * kElemsPerThread + i) - half_offset;
          const float lhs = roundRopeProduct(elems[i] * static_cast<float>(cos_ptr[half_idx]), kFp32Cache);
          const float rhs = roundRopeProduct(partner[i] * static_cast<float>(sin_ptr[half_idx]), kFp32Cache);
          elems[i] = first_half ? lhs - rhs : lhs + rhs;
        }
      }
    } else {
#pragma unroll
      for (uint32_t i = 0; i < kElemsPerThread; i += 2) {
        const int64_t dim = static_cast<int64_t>(lane_id * kElemsPerThread + i);
        if (dim < p.rope_dim) {
          const float cos_v = static_cast<float>(cos_ptr[dim / 2]);
          const float sin_v = static_cast<float>(sin_ptr[dim / 2]);
          const float re = elems[i];
          const float im = elems[i + 1];
          elems[i] = roundRopeProduct(re * cos_v, kFp32Cache) - roundRopeProduct(im * sin_v, kFp32Cache);
          elems[i + 1] = roundRopeProduct(re * sin_v, kFp32Cache) + roundRopeProduct(im * cos_v, kFp32Cache);
        }
      }
    }
  }

  [[sycl::reqd_sub_group_size(NUM_REDUCE_STAGES)]] void operator()(sycl::nd_item<1> item) const {
#pragma clang fp contract(off)
    auto sg = item.get_sub_group();
    const uint32_t lane_id = static_cast<uint32_t>(item.get_local_id(0) % NUM_REDUCE_STAGES);
    const uint32_t warp_id = static_cast<uint32_t>(item.get_local_id(0) / NUM_REDUCE_STAGES);
    const uint32_t warps_per_block = static_cast<uint32_t>(item.get_local_range(0) / NUM_REDUCE_STAGES);
    const uint32_t start_worker_id = static_cast<uint32_t>(item.get_group(0)) * warps_per_block + warp_id;
    const uint32_t num_workers = static_cast<uint32_t>(item.get_group_range(0)) * warps_per_block;
    const uint32_t nqk = static_cast<uint32_t>(p.num_qo_heads + p.num_kv_heads);
    const uint32_t num_works = nqk * static_cast<uint32_t>(p.num_tokens);

    const int64_t half_rotary_lanes = p.rope_dim / 2 / kElemsPerThread;
    const bool first_half = static_cast<int64_t>(lane_id) < half_rotary_lanes;
    const bool neox_rotary_lane = static_cast<int64_t>(lane_id) < 2 * half_rotary_lanes;
    uint32_t partner_lane = lane_id;
    if (kIsNeox && neox_rotary_lane) {
      partner_lane = static_cast<uint32_t>(first_half ? lane_id + half_rotary_lanes : lane_id - half_rotary_lanes);
    }

    for (uint32_t idx = start_worker_id; idx < num_works; idx += num_workers) {
      const int64_t token_id = static_cast<int64_t>(idx / nqk);
      const int64_t head_id = static_cast<int64_t>(idx % nqk);
      const bool load_q = head_id < p.num_qo_heads;
      scalar_t* row_ptr;
      const scalar_t* weight_ptr;
      if (load_q) {
        row_ptr = rowPtr(p.q_ptr, token_id, head_id, p.q_token_stride, p.q_head_stride);
        weight_ptr = p.q_weight_ptr;
      } else {
        row_ptr = rowPtr(p.k_ptr, token_id, head_id - p.num_qo_heads, p.k_token_stride, p.k_head_stride);
        weight_ptr = p.k_weight_ptr;
      }

      using VecT = aligned_vec<scalar_t, kVecSize>;
      float elems[kElemsPerThread];
#pragma unroll
      for (uint32_t c = 0; c < kNumChunks; ++c) {
        const VecT in_vec = *reinterpret_cast<const VecT*>(row_ptr + lane_id * kElemsPerThread + c * kVecSize);
#pragma unroll
        for (uint32_t v = 0; v < kVecSize; ++v) {
          elems[c * kVecSize + v] = static_cast<float>(in_vec[v]);
        }
      }

      float partial[kPartials];
#pragma unroll
      for (uint32_t p_idx = 0; p_idx < kPartials; ++p_idx) {
        const float* x = elems + p_idx * kTorchLaneElems;
        float s = x[0] * x[0];
#pragma unroll
        for (uint32_t e = 1; e < kTorchLaneElems; ++e) {
          const float sq = x[e] * x[e];
          s = s + sq;
        }
        partial[p_idx] = s;
      }
#pragma unroll
      for (int mask = NUM_REDUCE_STAGES / 2; mask >= 1; mask >>= 1) {
#pragma unroll
        for (uint32_t p_idx = 0; p_idx < kPartials; ++p_idx) {
          partial[p_idx] = partial[p_idx] + sycl::permute_group_by_xor(sg, partial[p_idx], mask);
        }
      }
      float sum_of_squares = partial[0];
#pragma unroll
      for (uint32_t p_idx = 1; p_idx < kPartials; ++p_idx) {
        sum_of_squares = sum_of_squares + partial[p_idx];
      }
      const float rstd = sycl::rsqrt(sum_of_squares / static_cast<float>(kHeadDim) + p.eps);

#pragma unroll
      for (uint32_t c = 0; c < kNumChunks; ++c) {
        const VecT w_vec = *reinterpret_cast<const VecT*>(weight_ptr + lane_id * kElemsPerThread + c * kVecSize);
#pragma unroll
        for (uint32_t v = 0; v < kVecSize; ++v) {
          const float normed = elems[c * kVecSize + v] * rstd;
          elems[c * kVecSize + v] = roundToScalar(normed * static_cast<float>(w_vec[v]));
        }
      }

      const int64_t pos = static_cast<int64_t>(p.positions[token_id]);
      const int64_t cos_base = pos * p.rope_dim;
      const int64_t sin_base = cos_base + p.rope_dim / 2;

      if (p.cache_is_fp32) {
        apply_eager_rope<float>(sg, lane_id, cos_base, sin_base, first_half, neox_rotary_lane, partner_lane, elems);
      } else {
        apply_eager_rope<sycl::ext::oneapi::bfloat16>(
            sg, lane_id, cos_base, sin_base, first_half, neox_rotary_lane, partner_lane, elems);
      }

#pragma unroll
      for (uint32_t c = 0; c < kNumChunks; ++c) {
        VecT out_vec;
#pragma unroll
        for (uint32_t v = 0; v < kVecSize; ++v) {
          out_vec[v] = static_cast<scalar_t>(elems[c * kVecSize + v]);
        }
        *reinterpret_cast<VecT*>(row_ptr + lane_id * kElemsPerThread + c * kVecSize) = out_vec;
      }
    }
  }
};

template <int64_t kHeadDim, bool kIsNeox, typename scalar_t>
struct QKNormRopeCacheTraits {
  static constexpr bool kSupportsEager =
      (kHeadDim == 64 || kHeadDim == 128) && std::is_same_v<scalar_t, sycl::ext::oneapi::bfloat16>;
  static constexpr int64_t kElemsPerThread = kHeadDim / NUM_REDUCE_STAGES;
  static constexpr int kMaxVec = max_vec_for_elems<scalar_t, kElemsPerThread>();

  static inline bool needs_cta(int64_t rope_dim) {
    if (rope_dim % kElemsPerThread != 0) {
      return true;
    }
    if constexpr (kIsNeox) {
      const int64_t rotary_lanes = rope_dim / kElemsPerThread;
      return rotary_lanes < 2 || (rotary_lanes & (rotary_lanes - 1)) != 0;
    }
    return false;
  }

  static inline void validate_eager(int64_t rope_dim) {
    TORCH_CHECK(kSupportsEager, "round_norm_before_rope supports bfloat16 with head_dim 64 and 128, got ", kHeadDim);
    TORCH_CHECK(
        rope_dim > 0 && rope_dim <= kHeadDim, "round_norm_before_rope needs 0 < rope_dim <= head_dim, got ", rope_dim);
    if constexpr (kIsNeox) {
      TORCH_CHECK(
          rope_dim % (2 * kElemsPerThread) == 0,
          "round_norm_before_rope with NeoX RoPE needs each rotary half to cover whole lanes (rope_dim % ",
          2 * kElemsPerThread,
          " == 0), got ",
          rope_dim);
    }
  }
};

template <int64_t kHeadDim, bool kIsNeox, typename scalar_t, typename index_t>
void launchFusedQKNormRopeCacheImpl(
    const FusedQKNormRopeCacheParams<scalar_t, index_t>& p,
    int vec_size,
    bool round_norm_before_rope,
    sycl::queue& queue) {
  using Traits = QKNormRopeCacheTraits<kHeadDim, kIsNeox, scalar_t>;
  if (round_norm_before_rope) {
    Traits::validate_eager(p.rope_dim);
  } else {
    TORCH_CHECK(p.rope_dim > 0 && p.rope_dim <= kHeadDim, "Invalid rope_dim: ", p.rope_dim);
    if (Traits::needs_cta(p.rope_dim)) {
      const int64_t num_works = p.num_tokens * (p.num_qo_heads + p.num_kv_heads);
      const int64_t max_wg_size = capWorkgroupSize(device_max_work_group_size(current_device_id()), NUM_REDUCE_STAGES);
      const int64_t workgroup_size = std::max<int64_t>(
          NUM_REDUCE_STAGES,
          std::min<int64_t>(max_wg_size, div_up<int64_t>(kHeadDim, NUM_REDUCE_STAGES) * NUM_REDUCE_STAGES));
      const int64_t max_resident_wgs =
          std::max<int64_t>(1, device_max_work_items_per_tile(current_device_id()) / workgroup_size);
      const int64_t num_wgs = std::max<int64_t>(1, std::min<int64_t>(num_works, max_resident_wgs));

      queue.submit([&](sycl::handler& cgh) {
        sycl::local_accessor<float, 1> stage(sycl::range<1>(static_cast<size_t>(kHeadDim)), cgh);
        FusedQKNormRopeCacheCTAKernel<scalar_t, index_t> kernel{p, kHeadDim, kIsNeox, stage};
        cgh.parallel_for(
            sycl::nd_range<1>(
                sycl::range<1>(static_cast<size_t>(num_wgs * workgroup_size)),
                sycl::range<1>(static_cast<size_t>(workgroup_size))),
            kernel);
      });
      return;
    }
  }

  const auto launch_cfg =
      computePersistentLaunchConfig(p.num_tokens * (p.num_qo_heads + p.num_kv_heads), NUM_REDUCE_STAGES);
  const auto global_range = sycl::range<1>(launch_cfg.gridSize * launch_cfg.blockSize);
  const auto local_range = sycl::range<1>(launch_cfg.blockSize);

  DISPATCH_ALIGNED_VEC_SIZE_NO_VEC2(Traits::kMaxVec, vec_size, [&] {
    if (round_norm_before_rope) {
      if constexpr (Traits::kSupportsEager) {
        FusedQKNormRopeCacheEagerKernel<kHeadDim, kIsNeox, scalar_t, index_t, static_cast<int64_t>(VEC_SIZE)> kernel{p};
        sycl_kernel_submit(global_range, local_range, queue, kernel);
      }
    } else {
      const int64_t rotary_lanes = p.rope_dim / Traits::kElemsPerThread;
      FusedQKNormRopeCacheKernel<kHeadDim, kIsNeox, scalar_t, index_t, static_cast<int64_t>(VEC_SIZE)> kernel{
          p, rotary_lanes, rotary_lanes / 2};
      sycl_kernel_submit(global_range, local_range, queue, kernel);
    }
  });
}

// ============================================================================
// Fused Q-only RMSNorm-self (no weight) + RoPE for DeepSeek-V4's Q path
// (`fused_q_norm_rope`), reading an *interleaved* freqs_cis table
// [max_position, rope_dim] ([re0, im0, re1, im1, ...]). Differs from
// `fused_inplace_qknorm_rope` above: no learned weight, and RoPE applies to
// the *last* rope_dim elements (DSV4's [nope | rope] layout).
//
// Two paths, dispatched on head_dim and rope_dim alignment:
//   - Warp: one sub-group per (token, head) row. Uses SG=16 for head_dim in
//     {64, 128, 192, 256} (rope_dim % (head_dim / 16) == 0) and SG=32 for
//     head_dim == 512 (rope_dim % (head_dim / 32) == 0, e.g. DSV4's 512/64)
//     so each real/imag pair stays within one lane -- no cross-lane traffic.
//   - CTA: one work-group per row, staged through local memory as fallback
//     for unaligned rope_dim or other head_dim values.
// ============================================================================

template <int64_t kHeadDim>
constexpr int q_norm_rope_warp_sg_size() {
  return (kHeadDim > 256) ? 32 : NUM_REDUCE_STAGES;
}

template <int64_t kHeadDim, typename scalar_t, typename index_t, int64_t kVecSize>
struct FusedQNormRopeWarpKernel {
  static constexpr int kSgSize = q_norm_rope_warp_sg_size<kHeadDim>();
  static_assert(kHeadDim % kSgSize == 0, "head_dim must be divisible by kSgSize");
  static constexpr uint32_t kElemsPerThread = static_cast<uint32_t>(kHeadDim / kSgSize);
  static_assert(kElemsPerThread % kVecSize == 0, "kVecSize must evenly divide kElemsPerThread");
  static_assert(kElemsPerThread % 2 == 0, "kElemsPerThread must be even for real/imag pairing");
  static constexpr uint32_t kNumChunks = kElemsPerThread / kVecSize;

  const scalar_t* q_ptr;
  scalar_t* out_ptr;
  const float* freqs_cis_ptr;  // [max_position, rope_dim], interleaved re/im
  const index_t* positions;    // [num_tokens]
  int64_t q_token_stride;
  int64_t q_head_stride;
  int64_t out_token_stride;
  int64_t out_head_stride;
  int64_t rope_dim;
  int64_t num_heads;
  int64_t num_tokens;
  float eps;

  [[sycl::reqd_sub_group_size(kSgSize)]] void operator()(sycl::nd_item<1> item) const {
    auto sg = item.get_sub_group();
    const uint32_t lane_id = static_cast<uint32_t>(item.get_local_id(0) % kSgSize);
    const uint32_t warp_id = static_cast<uint32_t>(item.get_local_id(0) / kSgSize);
    const uint32_t warps_per_block = static_cast<uint32_t>(item.get_local_range(0) / kSgSize);
    const uint32_t start_worker_id = static_cast<uint32_t>(item.get_group(0)) * warps_per_block + warp_id;
    const uint32_t num_workers = static_cast<uint32_t>(item.get_group_range(0)) * warps_per_block;

    const uint32_t nheads = static_cast<uint32_t>(num_heads);
    const uint32_t num_works = static_cast<uint32_t>(num_tokens) * nheads;
    const int64_t nope_dim = kHeadDim - rope_dim;
    const int64_t rotary_lanes = rope_dim / static_cast<int64_t>(kElemsPerThread);
    const bool is_rope_lane = static_cast<int64_t>(lane_id) >= (kSgSize - rotary_lanes);

    for (uint32_t idx = start_worker_id; idx < num_works; idx += num_workers) {
      const int64_t token_id = static_cast<int64_t>(idx / nheads);
      const int64_t head_id = static_cast<int64_t>(idx % nheads);

      const scalar_t* row_in = rowPtr(q_ptr, token_id, head_id, q_token_stride, q_head_stride);
      scalar_t* row_out = rowPtr(out_ptr, token_id, head_id, out_token_stride, out_head_stride);

      using VecT = aligned_vec<scalar_t, kVecSize>;
      float elems[kElemsPerThread];
      float sum_of_squares = 0.0f;
#pragma unroll
      for (uint32_t c = 0; c < kNumChunks; ++c) {
        const VecT in_vec = *reinterpret_cast<const VecT*>(row_in + lane_id * kElemsPerThread + c * kVecSize);
#pragma unroll
        for (uint32_t v = 0; v < kVecSize; ++v) {
          const float x = static_cast<float>(in_vec[v]);
          elems[c * kVecSize + v] = x;
          sum_of_squares += x * x;
        }
      }

      sum_of_squares = sycl::reduce_over_group(sg, sum_of_squares, sycl::plus<float>());
      const float norm_factor = sycl::rsqrt(sum_of_squares / static_cast<float>(kHeadDim) + eps);

#pragma unroll
      for (uint32_t i = 0; i < kElemsPerThread; ++i) {
        elems[i] *= norm_factor;
      }

      if (is_rope_lane) {
        const int64_t pos = static_cast<int64_t>(positions[token_id]);
        const float* freq_row = freqs_cis_ptr + pos * rope_dim;
        const int64_t lane_rope_base = static_cast<int64_t>(lane_id) * kElemsPerThread - nope_dim;
#pragma unroll
        for (uint32_t i = 0; i < kElemsPerThread; i += 2) {
          const int64_t p = lane_rope_base + i;
          ropeRotate(elems[i], elems[i + 1], freq_row[p], freq_row[p + 1], elems[i], elems[i + 1]);
        }
      }

#pragma unroll
      for (uint32_t c = 0; c < kNumChunks; ++c) {
        VecT out_vec;
#pragma unroll
        for (uint32_t v = 0; v < kVecSize; ++v) {
          out_vec[v] = static_cast<scalar_t>(elems[c * kVecSize + v]);
        }
        *reinterpret_cast<VecT*>(row_out + lane_id * kElemsPerThread + c * kVecSize) = out_vec;
      }
    }
  }
};

template <int64_t kHeadDim, typename scalar_t, typename index_t>
void launchFusedQNormRopeWarpImpl(
    const scalar_t* q_ptr,
    scalar_t* out_ptr,
    const float* freqs_cis_ptr,
    const index_t* positions,
    int64_t q_token_stride,
    int64_t q_head_stride,
    int64_t out_token_stride,
    int64_t out_head_stride,
    int64_t rope_dim,
    int64_t num_tokens,
    int64_t num_heads,
    float eps,
    int vec_size,
    sycl::queue& queue) {
  constexpr int kSgSize = q_norm_rope_warp_sg_size<kHeadDim>();
  const int64_t totalWork = num_tokens * num_heads;
  const auto launch_cfg = computePersistentLaunchConfig(totalWork, kSgSize);

  constexpr int64_t kElemsPerThread = kHeadDim / kSgSize;
  constexpr int kMaxVec = max_vec_for_elems<scalar_t, kElemsPerThread>();

  DISPATCH_ALIGNED_VEC_SIZE_NO_VEC2(kMaxVec, vec_size, [&] {
    FusedQNormRopeWarpKernel<kHeadDim, scalar_t, index_t, static_cast<int64_t>(VEC_SIZE)> kernel{
        q_ptr,
        out_ptr,
        freqs_cis_ptr,
        positions,
        q_token_stride,
        q_head_stride,
        out_token_stride,
        out_head_stride,
        rope_dim,
        num_heads,
        num_tokens,
        eps};
    sycl_kernel_submit(
        sycl::range<1>(launch_cfg.gridSize * launch_cfg.blockSize),
        sycl::range<1>(launch_cfg.blockSize),
        queue,
        kernel);
  });
}

// CTA path: one work-group per (token, head) row. head_dim/rope_dim are runtime values.
template <typename scalar_t, typename index_t, int64_t kVecSize>
struct FusedQNormRopeCTAKernel {
  using VecT = aligned_vec<scalar_t, kVecSize>;

  const scalar_t* q_ptr;
  scalar_t* out_ptr;
  const float* freqs_cis_ptr;
  const index_t* positions;
  int64_t q_token_stride;
  int64_t q_head_stride;
  int64_t out_token_stride;
  int64_t out_head_stride;
  int64_t head_dim;
  int64_t rope_dim;
  int64_t num_heads;
  int64_t num_tokens;
  float eps;
  sycl::local_accessor<float, 1> stage;

  [[sycl::reqd_sub_group_size(NUM_REDUCE_STAGES)]] void operator()(sycl::nd_item<1> item) const {
    const int64_t local_id = static_cast<int64_t>(item.get_local_id(0));
    const int64_t workgroup_size = static_cast<int64_t>(item.get_local_range(0));
    const int64_t workgroup_id = static_cast<int64_t>(item.get_group(0));
    const int64_t num_workgroups = static_cast<int64_t>(item.get_group_range(0));
    const uint32_t nheads = static_cast<uint32_t>(num_heads);
    const uint32_t num_works = static_cast<uint32_t>(num_tokens) * nheads;
    const int64_t nope_dim = head_dim - rope_dim;

    for (uint32_t work_id = static_cast<uint32_t>(workgroup_id); work_id < num_works;
         work_id += static_cast<uint32_t>(num_workgroups)) {
      const int64_t token_id = static_cast<int64_t>(work_id / nheads);
      const int64_t head_id = static_cast<int64_t>(work_id % nheads);

      const scalar_t* row_in = rowPtr(q_ptr, token_id, head_id, q_token_stride, q_head_stride);
      scalar_t* row_out = rowPtr(out_ptr, token_id, head_id, out_token_stride, out_head_stride);

      float sum_of_squares = 0.0f;
      for (int64_t dim = local_id * kVecSize; dim < head_dim; dim += workgroup_size * kVecSize) {
        const VecT in_vec = *reinterpret_cast<const VecT*>(row_in + dim);
#pragma unroll
        for (int64_t v = 0; v < kVecSize; ++v) {
          const float x = static_cast<float>(in_vec[v]);
          stage[dim + v] = x;
          sum_of_squares += x * x;
        }
      }

      sum_of_squares = sycl::reduce_over_group(item.get_group(), sum_of_squares, sycl::plus<float>());
      const float norm_factor = sycl::rsqrt(sum_of_squares / static_cast<float>(head_dim) + eps);

      item.barrier(sycl::access::fence_space::local_space);

      const int64_t pos = static_cast<int64_t>(positions[token_id]);
      const float* freq_row = freqs_cis_ptr + pos * rope_dim;

      for (int64_t dim = local_id * kVecSize; dim < head_dim; dim += workgroup_size * kVecSize) {
        VecT out_vec;
#pragma unroll
        for (int64_t v = 0; v < kVecSize; ++v) {
          const int64_t abs_dim = dim + v;
          float x = stage[abs_dim] * norm_factor;
          if (abs_dim >= nope_dim) {
            const int64_t p = abs_dim - nope_dim;
            const bool is_real = (p % 2) == 0;
            const int64_t partner_abs_dim = is_real ? abs_dim + 1 : abs_dim - 1;
            const float partner = stage[partner_abs_dim] * norm_factor;
            const float x_re = is_real ? x : partner;
            const float x_im = is_real ? partner : x;
            const float f_re = freq_row[is_real ? p : p - 1];
            const float f_im = freq_row[is_real ? p + 1 : p];
            float out_re, out_im;
            ropeRotate(x_re, x_im, f_re, f_im, out_re, out_im);
            x = is_real ? out_re : out_im;
          }
          out_vec[v] = static_cast<scalar_t>(x);
        }
        *reinterpret_cast<VecT*>(row_out + dim) = out_vec;
      }

      item.barrier(sycl::access::fence_space::local_space);
    }
  }
};

inline int64_t computeQNormRopeCTAWorkgroupSize(int64_t head_dim, int64_t vec_size) {
  const int64_t max_wg_size = capWorkgroupSize(device_max_work_group_size(current_device_id()), NUM_REDUCE_STAGES);
  const int64_t plane_vecs = div_up(head_dim, vec_size);
  int64_t workgroup_size = div_up(plane_vecs, static_cast<int64_t>(NUM_REDUCE_STAGES)) * NUM_REDUCE_STAGES;
  workgroup_size = std::min(workgroup_size, max_wg_size);
  return std::max<int64_t>(workgroup_size, NUM_REDUCE_STAGES);
}

template <typename scalar_t, typename index_t>
void launchFusedQNormRopeCTA(
    const scalar_t* q_ptr,
    scalar_t* out_ptr,
    const float* freqs_cis_ptr,
    const index_t* positions,
    int64_t q_token_stride,
    int64_t q_head_stride,
    int64_t out_token_stride,
    int64_t out_head_stride,
    int64_t head_dim,
    int64_t rope_dim,
    int64_t num_tokens,
    int64_t num_heads,
    float eps,
    int vec_size,
    sycl::queue& queue) {
  const auto dev_id = current_device_id();
  const int64_t required_slm_bytes = head_dim * static_cast<int64_t>(sizeof(float));
  const int64_t available_slm_bytes = device_local_mem_size(dev_id);
  TORCH_CHECK(
      required_slm_bytes <= available_slm_bytes,
      "fused_q_norm_rope (CTA path): head_dim=",
      head_dim,
      " requires ",
      required_slm_bytes,
      " bytes of SLM staging, but the device only provides ",
      available_slm_bytes,
      " bytes of local memory per work-group");

  const int64_t num_works = num_tokens * num_heads;
  constexpr int kMaxVec = max_vec_size<scalar_t>();

  DISPATCH_ALIGNED_VEC_SIZE_NO_VEC2(kMaxVec, vec_size, [&] {
    const int64_t workgroup_size = computeQNormRopeCTAWorkgroupSize(head_dim, VEC_SIZE);
    const int64_t max_resident_wgs = std::max<int64_t>(1, device_max_work_items_per_tile(dev_id) / workgroup_size);
    const int64_t num_wgs = std::max<int64_t>(1, std::min<int64_t>(num_works, max_resident_wgs));

    queue.submit([&](sycl::handler& cgh) {
      sycl::local_accessor<float, 1> stage(sycl::range<1>(static_cast<size_t>(head_dim)), cgh);
      FusedQNormRopeCTAKernel<scalar_t, index_t, static_cast<int64_t>(VEC_SIZE)> kernel{
          q_ptr,
          out_ptr,
          freqs_cis_ptr,
          positions,
          q_token_stride,
          q_head_stride,
          out_token_stride,
          out_head_stride,
          head_dim,
          rope_dim,
          num_heads,
          num_tokens,
          eps,
          stage};
      cgh.parallel_for(
          sycl::nd_range<1>(
              sycl::range<1>(static_cast<size_t>(num_wgs * workgroup_size)),
              sycl::range<1>(static_cast<size_t>(workgroup_size))),
          kernel);
    });
  });
}

template <int64_t kHeadDim, typename scalar_t>
struct QNormRopeTraits {
  static constexpr bool kUseWarp = (kHeadDim > 0);
  static constexpr int kMaxVec = kUseWarp
                                     ? max_vec_for_elems<scalar_t, kHeadDim / q_norm_rope_warp_sg_size<kHeadDim>()>()
                                     : max_vec_size<scalar_t>();
};

template <int64_t kHeadDim, typename scalar_t, typename index_t>
void launchFusedQNormRopeImpl(
    const scalar_t* q_ptr,
    scalar_t* out_ptr,
    const float* freqs_cis_ptr,
    const index_t* positions,
    int64_t q_token_stride,
    int64_t q_head_stride,
    int64_t out_token_stride,
    int64_t out_head_stride,
    int64_t head_dim,
    int64_t rope_dim,
    int64_t num_tokens,
    int64_t num_heads,
    float eps,
    int vec_size,
    sycl::queue& queue) {
  if constexpr (QNormRopeTraits<kHeadDim, scalar_t>::kUseWarp) {
    launchFusedQNormRopeWarpImpl<kHeadDim, scalar_t, index_t>(
        q_ptr,
        out_ptr,
        freqs_cis_ptr,
        positions,
        q_token_stride,
        q_head_stride,
        out_token_stride,
        out_head_stride,
        rope_dim,
        num_tokens,
        num_heads,
        eps,
        vec_size,
        queue);
  } else {
    launchFusedQNormRopeCTA<scalar_t, index_t>(
        q_ptr,
        out_ptr,
        freqs_cis_ptr,
        positions,
        q_token_stride,
        q_head_stride,
        out_token_stride,
        out_head_stride,
        head_dim,
        rope_dim,
        num_tokens,
        num_heads,
        eps,
        vec_size,
        queue);
  }
}

#define _SGL_Q_NORM_ROPE_DIM_CASE(DIM, ROPE_DIM, ...)                    \
  case (DIM):                                                            \
    if ((ROPE_DIM) % ((DIM) / q_norm_rope_warp_sg_size<(DIM)>()) == 0) { \
      constexpr int64_t kHeadDim = (DIM);                                \
      return (__VA_ARGS__)();                                            \
    }                                                                    \
    break;

#define SGL_DISPATCH_Q_NORM_ROPE_HEAD_DIM(HEAD_DIM, ROPE_DIM, ...) \
  [&]() -> decltype(auto) {                                        \
    switch (HEAD_DIM) {                                            \
      _SGL_Q_NORM_ROPE_DIM_CASE(64, ROPE_DIM, __VA_ARGS__)         \
      _SGL_Q_NORM_ROPE_DIM_CASE(128, ROPE_DIM, __VA_ARGS__)        \
      _SGL_Q_NORM_ROPE_DIM_CASE(192, ROPE_DIM, __VA_ARGS__)        \
      _SGL_Q_NORM_ROPE_DIM_CASE(256, ROPE_DIM, __VA_ARGS__)        \
      _SGL_Q_NORM_ROPE_DIM_CASE(512, ROPE_DIM, __VA_ARGS__)        \
      default:                                                     \
        break;                                                     \
    }                                                              \
    constexpr int64_t kHeadDim = 0;                                \
    return (__VA_ARGS__)();                                        \
  }()

// ============================================================================
// `fused_q_norm_rope` with apply_norm=false: copy the NoPE dims and rotate the last
// rope_dim (GPT-J pairs, fp32 math, one rounding) into q_output. One 16-lane
// sub-group per (token, head) row moving kVec-element chunks, so each load / store
// is one contiguous sub-group access; kVec divides both regions, so a chunk is
// either all NoPE or whole (real, imag) pairs. q_output may alias q_input, in which
// case only the RoPE dims are written.
// ============================================================================

constexpr uint32_t kQRopeRowsPerWorkGroup = 16;

template <typename scalar_t, typename IdType, int kVec>
struct FusedQRopeKernel {
  using VecT = aligned_vec<scalar_t, kVec>;
  static_assert(kVec % 2 == 0, "a chunk must hold whole (real, imag) pairs");

  const scalar_t* q_ptr;
  scalar_t* out_ptr;
  const float* freqs_cis_ptr;
  const IdType* positions;
  int64_t q_token_stride;
  int64_t q_head_stride;
  int64_t out_token_stride;
  int64_t out_head_stride;
  int64_t num_heads;
  int64_t num_rows;
  int64_t head_dim;
  int64_t rope_dim;
  bool in_place;

  [[sycl::reqd_sub_group_size(NUM_REDUCE_STAGES)]] void operator()(sycl::nd_item<1> item) const {
    const auto sg = item.get_sub_group();
    const int64_t lane = sg.get_local_linear_id();
    const int64_t row = static_cast<int64_t>(item.get_group(0)) * kQRopeRowsPerWorkGroup + sg.get_group_linear_id();
    if (row >= num_rows) return;  // uniform across the sub-group
    const int64_t token = row / num_heads;
    const int64_t head = row - token * num_heads;
    const scalar_t* src = q_ptr + token * q_token_stride + head * q_head_stride;
    scalar_t* dst = out_ptr + token * out_token_stride + head * out_head_stride;
    const int64_t nope_dim = head_dim - rope_dim;
    const float* freq = freqs_cis_ptr + static_cast<int64_t>(positions[token]) * rope_dim;

    // In place, the NoPE dims are already in place: start at the first RoPE chunk.
    const int64_t first = in_place ? nope_dim / kVec : 0;
    for (int64_t chunk = first + lane; chunk < head_dim / kVec; chunk += NUM_REDUCE_STAGES) {
      VecT v = *reinterpret_cast<const VecT*>(src + chunk * kVec);
      const int64_t offset = chunk * kVec - nope_dim;
      if (offset >= 0) {
#pragma unroll
        for (int p = 0; p < kVec; p += 2) {
          const float x_real = static_cast<float>(v[p]);
          const float x_imag = static_cast<float>(v[p + 1]);
          const float cos_v = freq[offset + p];
          const float sin_v = freq[offset + p + 1];
          v[p] = static_cast<scalar_t>(x_real * cos_v - x_imag * sin_v);
          v[p + 1] = static_cast<scalar_t>(x_real * sin_v + x_imag * cos_v);
        }
      }
      *reinterpret_cast<VecT*>(dst + chunk * kVec) = v;
    }
  }
};

template <typename scalar_t, typename IdType>
void launchFusedQRope(
    const scalar_t* q_ptr,
    scalar_t* out_ptr,
    const float* freqs_cis_ptr,
    const IdType* positions,
    int64_t q_token_stride,
    int64_t q_head_stride,
    int64_t out_token_stride,
    int64_t out_head_stride,
    int64_t num_tokens,
    int64_t num_heads,
    int64_t head_dim,
    int64_t rope_dim,
    int vec_size,
    sycl::queue& queue) {
  const bool in_place = q_ptr == out_ptr;
  TORCH_CHECK(
      vec_size >= 2, "fused_q_norm_rope(apply_norm=False): q rows must be aligned to two elements (one RoPE pair)");

  const int64_t num_rows = num_tokens * num_heads;
  const int64_t num_wgs = (num_rows + kQRopeRowsPerWorkGroup - 1) / kQRopeRowsPerWorkGroup;
  const int64_t wg_size = kQRopeRowsPerWorkGroup * NUM_REDUCE_STAGES;
  auto launch = [&](auto vec_tag) {
    constexpr int kVec = decltype(vec_tag)::value;
    FusedQRopeKernel<scalar_t, IdType, kVec> kernel{
        q_ptr,
        out_ptr,
        freqs_cis_ptr,
        positions,
        q_token_stride,
        q_head_stride,
        out_token_stride,
        out_head_stride,
        num_heads,
        num_rows,
        head_dim,
        rope_dim,
        in_place};
    sycl_kernel_submit(
        sycl::range<1>(static_cast<size_t>(num_wgs * wg_size)),
        sycl::range<1>(static_cast<size_t>(wg_size)),
        queue,
        kernel);
  };
  switch (vec_size) {
    case 8:
      launch(std::integral_constant<int, 8>{});
      break;
    case 4:
      launch(std::integral_constant<int, 4>{});
      break;
    default:
      launch(std::integral_constant<int, 2>{});
      break;
  }
}

// [first, last] byte addresses a strided tensor spans (numel > 0, non-negative strides).
std::pair<uintptr_t, uintptr_t> byteSpan(const at::Tensor& t) {
  int64_t last_offset = 0;
  for (int64_t d = 0; d < t.dim(); ++d) {
    last_offset += (t.size(d) - 1) * t.stride(d);
  }
  const auto first = reinterpret_cast<uintptr_t>(t.data_ptr());
  return {first, first + static_cast<uintptr_t>((last_offset + 1) * t.element_size()) - 1};
}

// Whether no two indices of `t` share an element: every dimension's stride (size-1
// dims aside, in increasing stride order) must step past the extent of the smaller
// ones. Holds for dense and padded rows; conservatively rejects interleaved layouts.
bool hasNoInternalOverlap(const at::Tensor& t) {
  std::vector<std::pair<int64_t, int64_t>> dims;  // (stride, size)
  for (int64_t d = 0; d < t.dim(); ++d) {
    if (t.size(d) > 1) dims.emplace_back(t.stride(d), t.size(d));
  }
  std::sort(dims.begin(), dims.end());
  int64_t extent = 0;  // largest offset reachable through the smaller dims
  for (const auto& [stride, size] : dims) {
    if (stride <= extent) return false;
    extent += (size - 1) * stride;
  }
  return true;
}

}  // namespace

SGL_KERNEL_EXPORT void fused_q_norm_rope(
    torch::Tensor& q_input,
    torch::Tensor& q_output,
    torch::Tensor& freqs_cis,
    torch::Tensor& positions,
    double eps,
    bool apply_norm) {
  CHECK_LAST_DIM_CONTIGUOUS_INPUT(3, q_input);
  CHECK_LAST_DIM_CONTIGUOUS_INPUT(3, q_output);
  CHECK_SAME_SHAPE(q_input, q_output);
  TORCH_CHECK(q_input.scalar_type() == q_output.scalar_type(), "q_input and q_output must have the same dtype");
  CHECK_INPUT(2, at::ScalarType::Float, freqs_cis);
  CHECK_INPUT(1, positions);
  CHECK_DTYPES(positions, at::ScalarType::Int, at::ScalarType::Long);
  TORCH_CHECK(
      q_output.device() == q_input.device() && freqs_cis.device() == q_input.device() &&
          positions.device() == q_input.device(),
      "q_input, q_output, freqs_cis and positions must be on the same device");
  // The kernels are submitted to the current device's queue.
  const c10::DeviceGuard device_guard(q_input.device());

  const int64_t num_tokens = q_input.size(0);
  const int64_t num_heads = q_input.size(1);
  const int64_t head_dim = q_input.size(2);
  TORCH_CHECK(positions.size(0) == num_tokens, "positions size must match q_input's token count");

  const int64_t rope_dim = freqs_cis.size(1);
  TORCH_CHECK(rope_dim % 2 == 0, "rope_dim must be even (interleaved re/im)");
  TORCH_CHECK(rope_dim > 0 && rope_dim <= head_dim, "rope_dim must be in (0, head_dim]");

  if (q_input.numel() == 0) {
    return;
  }
  // Overlapping output rows (expanded, or strided closer than a row) would have
  // several subgroups write, and in place also read, the same elements.
  TORCH_CHECK(hasNoInternalOverlap(q_output), "q_output must not have overlapping rows or heads");

  const int64_t q_token_stride = q_input.stride(0);
  const int64_t q_head_stride = q_input.stride(1);
  const int64_t out_token_stride = q_output.stride(0);
  const int64_t out_head_stride = q_output.stride(1);
  auto queue = get_current_queue();

  if (!apply_norm) {
    TORCH_CHECK(
        q_input.data_ptr() != q_output.data_ptr() ||
            (q_token_stride == out_token_stride && q_head_stride == out_head_stride),
        "an in-place q_output must be q_input itself");
    // Any other aliasing lets a lane overwrite elements another lane has yet to read.
    // Comparing the spanned byte ranges is exact for dense views and conservative for
    // padded ones. Storage identity is not checked: separately wrapped tensors (e.g.
    // DLPack imports) have their own storage but may still share bytes.
    if (q_input.data_ptr() != q_output.data_ptr()) {
      const auto [in_first, in_last] = byteSpan(q_input);
      const auto [out_first, out_last] = byteSpan(q_output);
      TORCH_CHECK(in_last < out_first || out_last < in_first, "q_output must be q_input itself or not overlap it");
    }
    SYCL_DISPATCH_FLOATING_TYPES_V2(q_input.scalar_type(), "fused_q_norm_rope", [&] {
      AT_DISPATCH_INDEX_TYPES(positions.scalar_type(), "fused_q_norm_rope", [&] {
        const int max_vec = static_cast<int>(std::gcd<int64_t>(max_vec_size<scalar_t>(), std::gcd(head_dim, rope_dim)));
        launchFusedQRope<scalar_t, index_t>(
            static_cast<const scalar_t*>(q_input.data_ptr()),
            static_cast<scalar_t*>(q_output.data_ptr()),
            static_cast<const float*>(freqs_cis.data_ptr()),
            positions.data_ptr<index_t>(),
            q_token_stride,
            q_head_stride,
            out_token_stride,
            out_head_stride,
            num_tokens,
            num_heads,
            head_dim,
            rope_dim,
            get_vec_size(max_vec, {q_input, q_output}),
            queue);
      });
    });
    return;
  }

  TORCH_CHECK(
      num_tokens * num_heads <= static_cast<int64_t>(UINT32_MAX),
      "fused_q_norm_rope: (num_tokens * num_heads) exceeds uint32 range");

  SGL_PERF_SCOPE(
      "fused_q_norm_rope",
      queue,
      static_cast<double>(num_tokens) * num_heads * head_dim * (q_input.element_size() + q_output.element_size()) +
          static_cast<double>(num_tokens) * rope_dim * freqs_cis.element_size(),
      static_cast<double>(num_tokens) * num_heads * (4.0 * head_dim + 4.0 * rope_dim));

  SYCL_DISPATCH_FLOATING_TYPES_V2(q_input.scalar_type(), "fused_q_norm_rope", [&] {
    AT_DISPATCH_INDEX_TYPES(positions.scalar_type(), "fused_q_norm_rope", [&] {
      const scalar_t* q_ptr = static_cast<const scalar_t*>(q_input.data_ptr());
      scalar_t* out_ptr = static_cast<scalar_t*>(q_output.data_ptr());
      const float* freqs_ptr = static_cast<const float*>(freqs_cis.data_ptr());
      const index_t* pos_ptr = positions.data_ptr<index_t>();

      SGL_DISPATCH_Q_NORM_ROPE_HEAD_DIM(head_dim, rope_dim, [&] {
        const int vec_size = get_vec_size(QNormRopeTraits<kHeadDim, scalar_t>::kMaxVec, {q_input, q_output});
        launchFusedQNormRopeImpl<kHeadDim, scalar_t, index_t>(
            q_ptr,
            out_ptr,
            freqs_ptr,
            pos_ptr,
            q_token_stride,
            q_head_stride,
            out_token_stride,
            out_head_stride,
            head_dim,
            rope_dim,
            num_tokens,
            num_heads,
            static_cast<float>(eps),
            vec_size,
            queue);
      });
    });
  });
}

SGL_KERNEL_EXPORT void fused_inplace_qknorm_rope(
    torch::Tensor& q,
    torch::Tensor& k,
    torch::Tensor& q_weight,
    torch::Tensor& k_weight,
    torch::Tensor& cos_sin_cache,
    torch::Tensor& positions,
    bool is_neox,
    double eps,
    int64_t head_dim,
    int64_t rope_dim,
    bool round_norm_before_rope) {
  TORCH_CHECK(q.dim() == k.dim(), "q and k must have the same rank, got q:", q.dim(), " k:", k.dim());
  TORCH_CHECK(q.dim() == 3 || q.dim() == 4, "q/k must be 3D or 4D tensors, got q:", q.dim());
  TORCH_CHECK(q.scalar_type() == k.scalar_type(), "q and k must have the same dtype");
  TORCH_CHECK(q_weight.scalar_type() == q.scalar_type(), "q_weight dtype must match q dtype");
  TORCH_CHECK(k_weight.scalar_type() == k.scalar_type(), "k_weight dtype must match k dtype");
  TORCH_CHECK(
      cos_sin_cache.scalar_type() == at::ScalarType::Float || cos_sin_cache.scalar_type() == at::ScalarType::BFloat16,
      "cos_sin_cache must be float32 or bfloat16");
  TORCH_CHECK(
      !round_norm_before_rope || q.scalar_type() == at::ScalarType::BFloat16,
      "round_norm_before_rope supports bfloat16 only, got ",
      q.scalar_type());

  CHECK_DEVICE(q);
  TORCH_CHECK(q.stride(-1) == 1, "q must be contiguous in its last dimension (head_dim)");
  CHECK_DEVICE(k);
  TORCH_CHECK(k.stride(-1) == 1, "k must be contiguous in its last dimension (head_dim)");
  CHECK_DEVICE(q_weight);
  CHECK_CONTIGUOUS(q_weight);
  CHECK_DEVICE(k_weight);
  CHECK_CONTIGUOUS(k_weight);
  CHECK_DEVICE(cos_sin_cache);
  CHECK_CONTIGUOUS(cos_sin_cache);
  CHECK_DEVICE(positions);
  CHECK_CONTIGUOUS(positions);
  TORCH_CHECK(
      positions.scalar_type() == at::ScalarType::Int || positions.scalar_type() == at::ScalarType::Long,
      "Unsupported dtype for fused_inplace_qknorm_rope positions: ",
      positions.scalar_type());

  if (q.dim() == 4) {
    TORCH_CHECK(
        q.stride(0) == q.size(1) * q.stride(1),
        "q batch and sequence dimensions must be mergeable (i.e. contiguous with each other) for 4D input");
  }
  if (k.dim() == 4) {
    TORCH_CHECK(
        k.stride(0) == k.size(1) * k.stride(1),
        "k batch and sequence dimensions must be mergeable (i.e. contiguous with each other) for 4D input");
  }

  auto q_view = q.dim() == 4 ? q.view({-1, q.size(2), q.size(3)}) : q;
  auto k_view = k.dim() == 4 ? k.view({-1, k.size(2), k.size(3)}) : k;
  TORCH_CHECK(q_view.dim() == 3 && k_view.dim() == 3, "Flattened q/k must be 3D tensors");
  TORCH_CHECK(q_view.size(0) == k_view.size(0), "q and k must have the same token count after flattening");
  TORCH_CHECK(q_view.size(2) == k_view.size(2), "q and k must have the same head_dim");

  const int64_t num_tokens = q_view.size(0);
  const int64_t num_qo_heads = q_view.size(1);
  const int64_t num_kv_heads = k_view.size(1);
  const int64_t inferred_head_dim = q_view.size(2);
  const int64_t q_head_stride = q_view.stride(1);
  const int64_t k_head_stride = k_view.stride(1);

  TORCH_CHECK(q_weight.dim() == 1, "q_weight must be 1D [head_dim]");
  TORCH_CHECK(k_weight.dim() == 1, "k_weight must be 1D [head_dim]");
  TORCH_CHECK(q_weight.size(0) == inferred_head_dim, "q_weight size must match head_dim");
  TORCH_CHECK(k_weight.size(0) == inferred_head_dim, "k_weight size must match head_dim");
  TORCH_CHECK(cos_sin_cache.dim() == 2, "cos_sin_cache must be 2D [max_position, rope_dim]");
  const int64_t inferred_rope_dim = cos_sin_cache.size(1);
  if (head_dim != 0) {
    TORCH_CHECK(
        head_dim == inferred_head_dim,
        "head_dim must match q/k hidden size, got ",
        head_dim,
        " vs ",
        inferred_head_dim);
  }
  if (rope_dim != 0) {
    TORCH_CHECK(
        rope_dim == inferred_rope_dim,
        "rope_dim must match cos_sin_cache width, got ",
        rope_dim,
        " vs ",
        inferred_rope_dim);
  }
  head_dim = inferred_head_dim;
  rope_dim = inferred_rope_dim;
  TORCH_CHECK(rope_dim % 2 == 0, "rope_dim must be even");
  TORCH_CHECK(rope_dim <= head_dim, "rope_dim must be <= head_dim");
  TORCH_CHECK(positions.dim() == 1, "positions must be 1D [num_tokens]");
  TORCH_CHECK(positions.size(0) == num_tokens, "positions size must match flattened q/k tokens");

  if (num_tokens == 0 || (num_qo_heads + num_kv_heads) == 0) {
    return;
  }
  TORCH_CHECK(
      num_tokens * (num_qo_heads + num_kv_heads) <= static_cast<int64_t>(UINT32_MAX),
      "fused_inplace_qknorm_rope: (num_tokens * qk_heads) exceeds uint32 range");

  const bool cache_is_fp32 = (cos_sin_cache.scalar_type() == at::ScalarType::Float);
  auto queue = get_current_queue();

  SGL_PERF_SCOPE(
      "fused_inplace_qknorm_rope",
      queue,
      2.0 * static_cast<double>(num_tokens) * (num_qo_heads + num_kv_heads) * head_dim * q_view.element_size() +
          2.0 * static_cast<double>(head_dim) * q_weight.element_size() +
          static_cast<double>(num_tokens) * rope_dim * cos_sin_cache.element_size(),
      static_cast<double>(num_tokens) * (num_qo_heads + num_kv_heads) * (4.0 * head_dim + 4.0 * rope_dim));

  SYCL_DISPATCH_FLOATING_TYPES_V2(q_view.scalar_type(), "fused_inplace_qknorm_rope", [&] {
    AT_DISPATCH_INDEX_TYPES(positions.scalar_type(), "fused_inplace_qknorm_rope", [&] {
      SGL_DISPATCH_HEAD_DIM(head_dim, "fused_inplace_qknorm_rope", [&] {
        constexpr int64_t kElemsPerThread = kHeadDim / NUM_REDUCE_STAGES;
        constexpr int kMaxVec = max_vec_for_elems<scalar_t, kElemsPerThread>();
        const int vec_size = get_vec_size(kMaxVec, {q_view, k_view, q_weight, k_weight});
        const FusedQKNormRopeCacheParams<scalar_t, index_t> params{
            static_cast<scalar_t*>(q_view.data_ptr()),
            static_cast<scalar_t*>(k_view.data_ptr()),
            static_cast<const scalar_t*>(q_weight.data_ptr()),
            static_cast<const scalar_t*>(k_weight.data_ptr()),
            cos_sin_cache.data_ptr(),
            positions.data_ptr<index_t>(),
            q_view.stride(0),
            k_view.stride(0),
            q_head_stride,
            k_head_stride,
            num_qo_heads,
            num_kv_heads,
            num_tokens,
            rope_dim,
            static_cast<float>(eps),
            cache_is_fp32};
        SGL_DISPATCH_BOOL(is_neox, IS_NEOX, [&] {
          launchFusedQKNormRopeCacheImpl<kHeadDim, IS_NEOX>(params, vec_size, round_norm_before_rope, queue);
        });
      });
    });
  });
}

namespace {

template <bool is_neox, typename scalar_t, typename index_t>
struct FusedRopeCacheKernel {
  scalar_t* query;
  scalar_t* key;
  const void* cos_sin_cache;
  const index_t* positions;
  int64_t rope_dim;
  int64_t q_stride;
  int64_t k_stride;
  int64_t q_head_stride;
  int64_t k_head_stride;
  int64_t num_tokens;
  int64_t num_q_heads;
  int64_t num_k_heads;
  int64_t cache_stride;
  bool cache_is_fp32;

  template <typename CacheT>
  inline void
  run_row(scalar_t* base_ptr, const CacheT* cos_ptr, const CacheT* sin_ptr, int64_t lane_id, int64_t half_rope) const {
    if constexpr (is_neox) {
      scalar_t* x_ptr = base_ptr;
      scalar_t* y_ptr = base_ptr + half_rope;
      for (int64_t i = lane_id; i < half_rope; i += NUM_REDUCE_STAGES) {
        const float c = static_cast<float>(cos_ptr[i]);
        const float s = static_cast<float>(sin_ptr[i]);
        float out_re, out_im;
        ropeRotate(static_cast<float>(x_ptr[i]), static_cast<float>(y_ptr[i]), c, s, out_re, out_im);
        x_ptr[i] = static_cast<scalar_t>(out_re);
        y_ptr[i] = static_cast<scalar_t>(out_im);
      }
    } else {
      for (int64_t i = lane_id; i < half_rope; i += NUM_REDUCE_STAGES) {
        const float c = static_cast<float>(cos_ptr[i]);
        const float s = static_cast<float>(sin_ptr[i]);
        float out_re, out_im;
        ropeRotate(static_cast<float>(base_ptr[2 * i]), static_cast<float>(base_ptr[2 * i + 1]), c, s, out_re, out_im);
        base_ptr[2 * i] = static_cast<scalar_t>(out_re);
        base_ptr[2 * i + 1] = static_cast<scalar_t>(out_im);
      }
    }
  }

  [[sycl::reqd_sub_group_size(NUM_REDUCE_STAGES)]]
  void operator()(sycl::nd_item<1> item) const {
    const uint32_t local_id = static_cast<uint32_t>(item.get_local_id(0));
    const uint32_t worker_in_work_group = local_id / NUM_REDUCE_STAGES;
    const int64_t lane_id = static_cast<int64_t>(local_id % NUM_REDUCE_STAGES);
    const uint32_t workers_per_work_group = static_cast<uint32_t>(item.get_local_range(0)) / NUM_REDUCE_STAGES;
    const uint32_t idx = static_cast<uint32_t>(item.get_group(0)) * workers_per_work_group + worker_in_work_group;

    const uint32_t num_qk_heads = static_cast<uint32_t>(num_q_heads + num_k_heads);
    const uint32_t num_works = static_cast<uint32_t>(num_tokens) * num_qk_heads;
    if (idx >= num_works) {
      return;
    }

    const int64_t token_id = static_cast<int64_t>(idx / num_qk_heads);
    const int64_t head_id = static_cast<int64_t>(idx % num_qk_heads);
    const bool is_q_head = head_id < num_q_heads;

    const int64_t pos = static_cast<int64_t>(positions[token_id]);
    scalar_t* base_ptr = is_q_head ? rowPtr(query, token_id, head_id, q_stride, q_head_stride)
                                   : rowPtr(key, token_id, head_id - num_q_heads, k_stride, k_head_stride);

    const int64_t half_rope = rope_dim / 2;
    const int64_t cos_offset = pos * cache_stride;
    if (cache_is_fp32) {
      const auto* cos_ptr = static_cast<const float*>(cos_sin_cache) + cos_offset;
      run_row(base_ptr, cos_ptr, cos_ptr + half_rope, lane_id, half_rope);
    } else {
      const auto* cos_ptr = static_cast<const scalar_t*>(cos_sin_cache) + cos_offset;
      run_row(base_ptr, cos_ptr, cos_ptr + half_rope, lane_id, half_rope);
    }
  }
};

}  // namespace

SGL_KERNEL_EXPORT void fused_qk_rope_with_cos_sin_cache_inplace(
    at::Tensor& query,
    at::Tensor& key,
    at::Tensor& cos_sin_cache,
    at::Tensor& positions,
    int64_t rope_dim,
    bool is_neox) {
  CHECK_LAST_DIM_CONTIGUOUS_INPUT(3, query);
  CHECK_LAST_DIM_CONTIGUOUS_INPUT(3, key);
  CHECK_DTYPES(query, at::ScalarType::Half, at::ScalarType::BFloat16, at::ScalarType::Float);
  TORCH_CHECK(key.scalar_type() == query.scalar_type(), "query and key must have the same dtype");
  CHECK_INPUT(2, cos_sin_cache);
  CHECK_INPUT(1, positions);
  CHECK_DTYPES(positions, at::ScalarType::Int, at::ScalarType::Long);
  TORCH_CHECK(
      cos_sin_cache.scalar_type() == at::ScalarType::Float || cos_sin_cache.scalar_type() == query.scalar_type(),
      "cos_sin_cache must be float32 or match query dtype, got ",
      cos_sin_cache.scalar_type());
  TORCH_CHECK(query.size(0) == key.size(0), "query and key token count mismatch");
  TORCH_CHECK(positions.size(0) == query.size(0), "positions size must match query token count");
  TORCH_CHECK(
      rope_dim > 0 && rope_dim % 2 == 0 && rope_dim <= query.size(2) && rope_dim <= key.size(2),
      "Invalid rope_dim: ",
      rope_dim);
  TORCH_CHECK(cos_sin_cache.size(1) == rope_dim, "cos_sin_cache width must match rope_dim");

  const int64_t num_tokens = query.size(0);
  const int64_t num_q_heads = query.size(1);
  const int64_t num_k_heads = key.size(1);
  if (num_tokens == 0 || (num_q_heads + num_k_heads) == 0) {
    return;
  }
  TORCH_CHECK(
      num_tokens * (num_q_heads + num_k_heads) <= static_cast<int64_t>(UINT32_MAX),
      "fused_qk_rope_with_cos_sin_cache_inplace: (num_tokens * qk_heads) exceeds uint32 range");

  const bool cache_is_fp32 = (cos_sin_cache.scalar_type() == at::ScalarType::Float);
  auto queue = get_current_queue();

  SGL_PERF_SCOPE(
      "fused_qk_rope_with_cos_sin_cache_inplace",
      queue,
      2.0 * static_cast<double>(num_tokens) * num_q_heads * rope_dim * query.element_size() +
          2.0 * static_cast<double>(num_tokens) * num_k_heads * rope_dim * key.element_size() +
          static_cast<double>(num_tokens) * rope_dim * cos_sin_cache.element_size(),
      4.0 * static_cast<double>(num_tokens) * (num_q_heads + num_k_heads) * rope_dim);

  constexpr int64_t kWorkGroupSize = 128;
  constexpr int64_t kWorkersPerWg = kWorkGroupSize / NUM_REDUCE_STAGES;
  const int64_t num_works = num_tokens * (num_q_heads + num_k_heads);
  const int64_t num_groups = div_up(num_works, kWorkersPerWg);

  SYCL_DISPATCH_FLOATING_TYPES_V2(query.scalar_type(), "fused_qk_rope_with_cos_sin_cache_inplace", [&]() {
    AT_DISPATCH_INDEX_TYPES(positions.scalar_type(), "fused_qk_rope_with_cos_sin_cache_inplace", [&]() {
      SGL_DISPATCH_BOOL(is_neox, IS_NEOX, [&] {
        FusedRopeCacheKernel<IS_NEOX, scalar_t, index_t> kernel{
            static_cast<scalar_t*>(query.data_ptr()),
            static_cast<scalar_t*>(key.data_ptr()),
            cos_sin_cache.data_ptr(),
            positions.data_ptr<index_t>(),
            rope_dim,
            query.stride(0),
            key.stride(0),
            query.stride(1),
            key.stride(1),
            num_tokens,
            num_q_heads,
            num_k_heads,
            cos_sin_cache.stride(0),
            cache_is_fp32};
        sycl_kernel_submit(
            sycl::range<1>(static_cast<size_t>(num_groups * kWorkGroupSize)),
            sycl::range<1>(static_cast<size_t>(kWorkGroupSize)),
            queue,
            kernel);
      });
    });
  });
}

}  // namespace at::native::xpu
