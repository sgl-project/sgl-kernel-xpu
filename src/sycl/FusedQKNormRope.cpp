#include <ATen/ATen.h>
#include <ATen/OpMathType.h>
#include <ATen/Parallel.h>
#include <c10/core/DeviceGuard.h>
#include <c10/util/Float8_e4m3fn.h>
#include <c10/xpu/XPUStream.h>
#include <torch/all.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <initializer_list>
#include <iostream>
#include <numeric>
#include <sycl/sycl.hpp>
#include <type_traits>
#include <utility>
#include <vector>

#include "Device.h"
#include "FlashMLAKVCache.h"
#include "Norm.h"
#include "QuantUtils.h"
#include "SGLKernelPerf.h"
#include "SYCLHelpers.h"
#include "Utils.h"
#include "VecUtils.h"
#include "cutlass/float8.h"
#include "sgl_kernel/aligned_vec.h"
#include "sgl_kernel_export.h"

// TODO: Remove this when sycl float8 is supported
using cutlass::float_e4m3_t;

namespace at::native::xpu {

template <typename T>
inline T divUp(T m, T n) {
  return (m + n - 1) / n;
}

// Sub-group reduction for sum
template <typename T>
inline T subGroupReduceSum(T val, const sycl::sub_group& sg) {
  return sycl::reduce_over_group(sg, val, sycl::plus<T>());
}

// Uses exp2(x * log2_base) instead of pow(base, x): exp2 lowers to a single
// hardware instruction on Intel GPUs, whereas pow goes through a slow
// polynomial path. Callers precompute log2_base = log2(base) once on the
// host (see launchFusedQKNormRopeImpl below) instead of passing base.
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

    // Match Python: dim_range is [0, 2, 4, 6, ...], so use 2*half_dim
    float dim_value = 2.0f * static_cast<float>(half_dim);
    float linear_func = (dim_value - low) / (high_adj - low);
    float ramp_func = sycl::fmin(sycl::fmax(linear_func, 0.0f), 1.0f);

    // Match Python formula exactly
    freq = inv_freq_interpolation * (1.0f - ramp_func) + inv_freq_extrapolation * ramp_func;
  }

  return freq;
}

struct PersistentLaunchConfig {
  int64_t blockSize;
  int64_t gridSize;
};

template <typename T>
struct TypeTag {
  using type = T;
};

template <bool kAllowFloat8, typename Fn>
inline void dispatchFusedQKNormRopeScalarType(at::ScalarType scalar_type, const char* kernel_name, Fn&& fn) {
  switch (scalar_type) {
    case at::ScalarType::Half:
      fn(TypeTag<sycl::half>{});
      break;
    case at::ScalarType::BFloat16:
      fn(TypeTag<sycl::ext::oneapi::bfloat16>{});
      break;
    case at::ScalarType::Float:
      fn(TypeTag<float>{});
      break;
    case at::ScalarType::Float8_e4m3fn:
      if constexpr (kAllowFloat8) {
        fn(TypeTag<float_e4m3_t>{});
        break;
      }
      [[fallthrough]];
    default:
      TORCH_CHECK(false, "Unsupported dtype for ", kernel_name, ": ", scalar_type);
  }
}

template <typename Fn>
inline void dispatchFusedQKNormRopeCacheType(at::ScalarType scalar_type, const char* kernel_name, Fn&& fn) {
  switch (scalar_type) {
    case at::ScalarType::BFloat16:
      fn(TypeTag<sycl::ext::oneapi::bfloat16>{});
      break;
    case at::ScalarType::Float:
      fn(TypeTag<float>{});
      break;
    default:
      TORCH_CHECK(false, "Unsupported dtype for ", kernel_name, ": ", scalar_type);
  }
}

template <typename Fn>
inline void dispatchFusedQKNormRopePositionsType(at::ScalarType scalar_type, const char* kernel_name, Fn&& fn) {
  switch (scalar_type) {
    case at::ScalarType::Int:
      fn(TypeTag<int32_t>{});
      break;
    case at::ScalarType::Long:
      fn(TypeTag<int64_t>{});
      break;
    default:
      TORCH_CHECK(false, "Unsupported dtype for ", kernel_name, " positions: ", scalar_type);
  }
}

template <typename Fn>
inline void dispatchFusedQKNormRopeHeadDim(int64_t head_dim, const char* kernel_name, Fn&& fn) {
  switch (head_dim) {
    case 64:
      fn(std::integral_constant<int64_t, 64>{});
      break;
    case 96:
      fn(std::integral_constant<int64_t, 96>{});
      break;
    case 128:
      fn(std::integral_constant<int64_t, 128>{});
      break;
    case 256:
      fn(std::integral_constant<int64_t, 256>{});
      break;
    default:
      TORCH_CHECK(false, "Unsupported head dimension for ", kernel_name, ": ", head_dim);
  }
}

// Dispatches over vectorized VecSize instantiations (16/8/4/2), accepting
// only widths that both fit within the per-lane element count and divide it
// evenly, then unconditionally falling back to scalar (VecSize=1) -- always
// valid regardless of alignment -- if none matched, guaranteeing the kernel
// is always launched.
template <int64_t kElemsPerThread, typename Fn>
inline void dispatchFusedQKNormRopeVecSize(int64_t vec_size, Fn&& fn) {
  bool dispatched = false;
  auto try_vec_size = [&](auto vec_size_tag) {
    constexpr int64_t kCandidate = decltype(vec_size_tag)::value;
    if constexpr (kCandidate <= kElemsPerThread && kElemsPerThread % kCandidate == 0) {
      if (!dispatched && vec_size == kCandidate) {
        fn(vec_size_tag);
        dispatched = true;
      }
    }
  };
  try_vec_size(std::integral_constant<int64_t, 16>{});
  try_vec_size(std::integral_constant<int64_t, 8>{});
  try_vec_size(std::integral_constant<int64_t, 4>{});
  try_vec_size(std::integral_constant<int64_t, 2>{});
  if (!dispatched) {
    fn(std::integral_constant<int64_t, 1>{});
  }
}

// Caps work-group size for warp-per-(token,head) kernels: work-groups wider
// than 512 sub-groups-of-16 add barrier/sync overhead without improving
// occupancy, so the cap only applies at that width.
inline int64_t capWorkgroupSize(int64_t maxWgSize, int64_t subgroupSize) {
  if (subgroupSize == 16) {
    maxWgSize = std::min<int64_t>(maxWgSize, 512);
  }
  return std::max(maxWgSize, subgroupSize);
}

// Computes an occupancy-aware, persistent-kernel launch config for kernels
// where each sub-group handles one unit of work, with a grid-stride loop
// consuming any remainder.
//  - blockSize: sub-groups per work-group, capped by the max work-group size.
//  - gridSize: capped by the device's resident work-item capacity (rescaled
//    to this kernel's sub-group width) -- the SYCL analog of CUDA's "max
//    active blocks per SM * SM count" -- so oversubscribed work is consumed
//    by the in-kernel grid-stride loop instead of launching extra work-groups.
inline PersistentLaunchConfig computePersistentLaunchConfig(int64_t totalWork, int64_t subgroupSize) {
  auto dev_id = current_device_id();
  const int64_t maxWgSize = capWorkgroupSize(device_max_work_group_size(dev_id), subgroupSize);

  const int64_t maxSubgroupsPerWg = std::max<int64_t>(1, maxWgSize / subgroupSize);
  const int64_t subgroupsPerWg = std::max<int64_t>(1, std::min<int64_t>(totalWork, maxSubgroupsPerWg));
  const int64_t blockSize = subgroupsPerWg * subgroupSize;

  const int64_t totalResource = std::max<int64_t>(
      subgroupSize, device_max_work_items_per_tile(dev_id) / device_max_sub_group_size(dev_id) * subgroupSize);
  const int64_t maxResidentBlocks = std::max<int64_t>(1, totalResource / blockSize);
  const int64_t neededBlocks = divUp(totalWork, subgroupsPerWg);
  const int64_t gridSize = std::max<int64_t>(1, std::min(neededBlocks, maxResidentBlocks));

  return {blockSize, gridSize};
}

// Shared row addressing: base + token_id*token_stride + head_id*head_stride.
template <typename T>
inline T* rowPtr(T* base, int64_t token_id, int64_t head_id, int64_t token_stride, int64_t head_stride) {
  return base + token_id * token_stride + head_id * head_stride;
}

// (x_re + i*x_im) * (f_re + i*f_im); outputs may alias the inputs.
inline void ropeRotate(float x_re, float x_im, float f_re, float f_im, float& out_re, float& out_im) {
  out_re = x_re * f_re - x_im * f_im;
  out_im = x_re * f_im + x_im * f_re;
}

// SYCL Kernel for Fused QK Norm and RoPE (packed QKV layout, legacy path):
// analytic (YaRN-aware) RoPE frequencies computed on the fly, rather than
// read from a cache. Not used by production sglang model code today (which
// uses the cos_sin_cache op below); kept for existing test/benchmark
// coverage. Each sub-group processes one (token, head) pair from Q or K
// (V heads untouched).
template <int head_dim, bool interleave, typename scalar_t, int VecSize>
struct FusedQKNormRopeKernel {
  scalar_t* qkv;
  int num_heads_q;
  int num_heads_k;
  int num_heads_v;
  float eps;
  const scalar_t* q_weight;
  const scalar_t* k_weight;
  float log2_base;
  const int* position_ids;
  int num_tokens;
  float factor;
  float low;
  float high;
  float attention_factor;
  int rotary_dim;

  [[sycl::reqd_sub_group_size(NUM_REDUCE_STAGES)]] void operator()(sycl::nd_item<1> item) const {
    using accscalar_t = float;
    constexpr int numElemsPerThread = head_dim / NUM_REDUCE_STAGES;
    static_assert(numElemsPerThread % VecSize == 0, "VecSize must evenly divide numElemsPerThread");
    // The interleave path pairs elements[i +/- 1] within a lane, so each lane
    // must hold an even number of elements.
    static_assert(
        !interleave || numElemsPerThread % 2 == 0, "numElemsPerThread must be even for the interleaved pairing");
    constexpr int numChunks = numElemsPerThread / VecSize;
    using VecT = aligned_vec<scalar_t, VecSize>;

    auto sg = item.get_sub_group();
    const int laneId = static_cast<int>(item.get_local_id(0) % NUM_REDUCE_STAGES);
    const int warpId = static_cast<int>(item.get_local_id(0) / NUM_REDUCE_STAGES);
    const int warpsPerBlock = static_cast<int>(item.get_local_range(0) / NUM_REDUCE_STAGES);
    const int startWorkerId = static_cast<int>(item.get_group(0)) * warpsPerBlock + warpId;
    const int numWorkers = static_cast<int>(item.get_group_range(0)) * warpsPerBlock;

    const int totalQKHeads = num_heads_q + num_heads_k;
    const int totalWarps = num_tokens * totalQKHeads;

    // Grid-stride loop: when the launch is persistent (fewer work-groups than
    // totalWarps would need for a 1:1 mapping), each sub-group processes
    // multiple (token, head) pairs in sequence instead of exactly one.
    for (int globalWarpId = startWorkerId; globalWarpId < totalWarps; globalWarpId += numWorkers) {
      const int tokenIdx = globalWarpId / totalQKHeads;
      const int headIdx = globalWarpId % totalQKHeads;
      const bool isQ = headIdx < num_heads_q;
      const int localHeadIdx = isQ ? headIdx : (headIdx - num_heads_q);

      const int64_t totalHeads = static_cast<int64_t>(num_heads_q) + num_heads_k + num_heads_v;
      const int64_t rowStride = totalHeads * head_dim;
      const int64_t kColOffset = static_cast<int64_t>(num_heads_q) * head_dim;
      const int64_t headColOffset = isQ ? static_cast<int64_t>(localHeadIdx) * head_dim
                                        : kColOffset + static_cast<int64_t>(localHeadIdx) * head_dim;
      const int64_t rowBase = static_cast<int64_t>(tokenIdx) * rowStride + headColOffset;
      const int64_t offsetThread = rowBase + static_cast<int64_t>(laneId) * numElemsPerThread;

      accscalar_t elements[numElemsPerThread];
      accscalar_t sumOfSquares = 0;
#pragma unroll
      for (int c = 0; c < numChunks; c++) {
        const VecT in_vec = *reinterpret_cast<const VecT*>(qkv + offsetThread + c * VecSize);
#pragma unroll
        for (int v = 0; v < VecSize; v++) {
          accscalar_t val = static_cast<accscalar_t>(in_vec[v]);
          elements[c * VecSize + v] = val;
          sumOfSquares += val * val;
        }
      }

      // Reduce sum across sub-group (warp)
      sumOfSquares = subGroupReduceSum(sumOfSquares, sg);

      // Compute RMS normalization factor
      float rms_rcp = sycl::rsqrt(sumOfSquares / static_cast<float>(head_dim) + eps);

      // Normalize elements
      const scalar_t* weight_ptr = isQ ? q_weight : k_weight;
#pragma unroll
      for (int c = 0; c < numChunks; c++) {
        const VecT w_vec = *reinterpret_cast<const VecT*>(weight_ptr + laneId * numElemsPerThread + c * VecSize);
#pragma unroll
        for (int v = 0; v < VecSize; v++) {
          accscalar_t weight = static_cast<accscalar_t>(w_vec[v]);
          elements[c * VecSize + v] *= rms_rcp * weight;
        }
      }

      // Apply RoPE to normalized elements
      accscalar_t elements2[numElemsPerThread];
      accscalar_t cos_vals[numElemsPerThread];
      accscalar_t sin_vals[numElemsPerThread];
      float pos_id = static_cast<float>(position_ids[tokenIdx]);
      const int rotary_lanes = rotary_dim / numElemsPerThread;
      const bool applyRotary = (laneId < rotary_lanes);

      if (applyRotary) {
        if constexpr (interleave) {
          // Interleave mode
          for (int i = 0; i < numElemsPerThread; i++) {
            elements2[i] = (i % 2 == 0) ? -elements[i + 1] : elements[i - 1];

            int dim_idx = laneId * numElemsPerThread + i;
            int half_dim = dim_idx / 2;
            float freq = computeFreqYarn(log2_base, rotary_dim, half_dim, factor, low, high);
            float theta = pos_id * freq;
            sin_vals[i] = sycl::sin(theta);
            cos_vals[i] = sycl::cos(theta);
          }
        } else {
          // Neox style - use XOR shuffle like CUDA
          sycl::group_barrier(sg);
          const int half_rotary_lanes = rotary_lanes / 2;

          for (int i = 0; i < numElemsPerThread; i++) {
            // XOR shuffle to exchange between first and second half
            elements2[i] = sycl::permute_group_by_xor(sg, elements[i], half_rotary_lanes);
            if (laneId < half_rotary_lanes) {
              elements2[i] = -elements2[i];
            }

            int dim_idx = laneId * numElemsPerThread + i;
            dim_idx = (dim_idx * 2) % rotary_dim;
            int half_dim = dim_idx / 2;
            float freq = computeFreqYarn(log2_base, rotary_dim, half_dim, factor, low, high);
            float theta = pos_id * freq;
            sin_vals[i] = sycl::sin(theta);
            cos_vals[i] = sycl::cos(theta);
          }
          sycl::group_barrier(sg);
        }

        // Apply rotation with attention_factor
        for (int i = 0; i < numElemsPerThread; i++) {
          elements[i] = (elements[i] * cos_vals[i] + elements2[i] * sin_vals[i]) * attention_factor;
        }
      }

      // Store results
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

template <int head_dim, bool interleave, typename scalar_t, int VecSize>
void launchFusedQKNormRopeVecImpl(
    void* qkv,
    int num_tokens,
    int num_heads_q,
    int num_heads_k,
    int num_heads_v,
    float eps,
    const void* q_weight,
    const void* k_weight,
    float log2_base,
    const int* position_ids,
    float factor,
    float low,
    float high,
    float attention_factor,
    int rotary_dim,
    sycl::queue& q,
    int64_t gridSize,
    int64_t blockSize) {
  FusedQKNormRopeKernel<head_dim, interleave, scalar_t, VecSize> kernel{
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

  sycl_kernel_submit(sycl::range<1>(gridSize * blockSize), sycl::range<1>(blockSize), q, kernel);
}

template <int head_dim, bool interleave, typename scalar_t>
void launchFusedQKNormRopeImpl(
    void* qkv,
    int num_tokens,
    int num_heads_q,
    int num_heads_k,
    int num_heads_v,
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
  const int totalQKHeads = num_heads_q + num_heads_k;
  const int64_t totalWarps = static_cast<int64_t>(num_tokens) * totalQKHeads;
  const auto launch_cfg = computePersistentLaunchConfig(totalWarps, NUM_REDUCE_STAGES);

  // Precompute log2(base) once per launch instead of per-thread (see
  // compute_freq_yarn above).
  const float log2_base = std::log2(base);

  constexpr int64_t numElemsPerThread = head_dim / NUM_REDUCE_STAGES;

  dispatchFusedQKNormRopeVecSize<numElemsPerThread>(vec_size, [&](auto vec_size_tag) {
    constexpr int kVecSize = static_cast<int>(decltype(vec_size_tag)::value);
    launchFusedQKNormRopeVecImpl<head_dim, interleave, scalar_t, kVecSize>(
        qkv,
        num_tokens,
        num_heads_q,
        num_heads_k,
        num_heads_v,
        eps,
        q_weight,
        k_weight,
        log2_base,
        position_ids,
        factor,
        low,
        high,
        attention_factor,
        rotary_dim,
        q,
        launch_cfg.gridSize,
        launch_cfg.blockSize);
  });
}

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
  // Input validation
  TORCH_CHECK(qkv.dim() == 2, "QKV tensor must be 2D: [num_tokens, (num_heads_q+num_heads_k+num_heads_v)*head_dim]");
  TORCH_CHECK(position_ids.dim() == 1, "Position IDs must be 1D: [num_tokens]");
  TORCH_CHECK(q_weight.dim() == 1, "Query weights must be 1D: [head_dim]");
  TORCH_CHECK(k_weight.dim() == 1, "Key weights must be 1D: [head_dim]");
  TORCH_CHECK(q_weight.size(0) == head_dim, "Query weights size must match head dimension");
  TORCH_CHECK(k_weight.size(0) == head_dim, "Key weights size must match head dimension");
  TORCH_CHECK(rotary_dim % (head_dim / NUM_REDUCE_STAGES) == 0, "rotary_dim must be divisible by numElemsPerThread");

  if (is_neox) {
    int64_t half_rotary_lanes = rotary_dim / (head_dim / NUM_REDUCE_STAGES) / 2;
    TORCH_CHECK(
        half_rotary_lanes >= 1 && (half_rotary_lanes & (half_rotary_lanes - 1)) == 0,
        "half_rotary_lanes must be a power of 2 for neox style, got ",
        half_rotary_lanes);
  }

  CHECK_DEVICE(qkv);
  CHECK_CONTIGUOUS(qkv);
  CHECK_DEVICE(position_ids);
  CHECK_CONTIGUOUS(position_ids);
  TORCH_CHECK(
      position_ids.scalar_type() == at::ScalarType::Int,
      "position_ids must have dtype int32 (at::kInt); got ",
      position_ids.scalar_type());
  CHECK_DEVICE(q_weight);
  CHECK_CONTIGUOUS(q_weight);
  CHECK_DEVICE(k_weight);
  CHECK_CONTIGUOUS(k_weight);

  int64_t num_tokens = qkv.size(0);
  TORCH_CHECK(position_ids.size(0) == num_tokens, "Number of tokens in position_ids must match QKV");

  int64_t total_heads = num_heads_q + num_heads_k + num_heads_v;
  TORCH_CHECK(
      qkv.size(1) == total_heads * head_dim, "QKV tensor size must match total number of heads and head dimension");

  auto queue = get_current_queue();
  bool interleave = !is_neox;

#if defined(CUTLASS_SYCL_PROFILING_ENABLED)
  SGL_KERNEL_PERF_BEGIN(perf, "fused_qk_norm_rope", queue);
#endif

  dispatchFusedQKNormRopeScalarType<true>(qkv.scalar_type(), "fused_qk_norm_rope", [&](auto scalar_tag) {
    using scalar_t = typename decltype(scalar_tag)::type;
    dispatchFusedQKNormRopeHeadDim(head_dim, "fusedQKNormRope", [&](auto head_dim_tag) {
      constexpr int64_t kHeadDimConst = decltype(head_dim_tag)::value;
      constexpr int64_t kElemsPerThread = kHeadDimConst / NUM_REDUCE_STAGES;
      constexpr int max_vec = std::gcd(max_vec_size<scalar_t>(), static_cast<int>(kElemsPerThread));
      const int vec_size = get_vec_size(max_vec, {qkv, q_weight, k_weight});
      if (interleave) {
        launchFusedQKNormRopeImpl<kHeadDimConst, true, scalar_t>(
            qkv.data_ptr(),
            static_cast<int>(num_tokens),
            static_cast<int>(num_heads_q),
            static_cast<int>(num_heads_k),
            static_cast<int>(num_heads_v),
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
      } else {
        launchFusedQKNormRopeImpl<kHeadDimConst, false, scalar_t>(
            qkv.data_ptr(),
            static_cast<int>(num_tokens),
            static_cast<int>(num_heads_q),
            static_cast<int>(num_heads_k),
            static_cast<int>(num_heads_v),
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
      }
    });
  });

#if defined(CUTLASS_SYCL_PROFILING_ENABLED)
  // Per q/k head we do: RMSNorm (~4 * head_dim flops) + RoPE on rotary_dim lanes (~4 * rotary_dim flops).
  const double qk_heads = static_cast<double>(num_heads_q) + static_cast<double>(num_heads_k);
  const double flops = static_cast<double>(num_tokens) *
                       (qk_heads * (4.0 * static_cast<double>(head_dim) + 4.0 * static_cast<double>(rotary_dim)));
  const double qkv_elem = static_cast<double>(qkv.element_size());
  const double w_elem = static_cast<double>(q_weight.element_size());
  // Read+write q,k rows (v skipped); read q_weight/k_weight.
  const double bytes = 2.0 * static_cast<double>(num_tokens) * qk_heads * static_cast<double>(head_dim) * qkv_elem +
                       2.0 * static_cast<double>(head_dim) * w_elem;
  SGL_KERNEL_PERF_END(perf, bytes, flops);
#endif
}

// SYCL Kernel for Fused QK Norm + RoPE using a precomputed cos/sin cache
// (mirrors CUDA's qknorm_rope.cuh). q/k must be 3D tensors (after flattening
// any leading batch/seq dims): [num_tokens, num_heads, head_dim]. Only the
// last dimension (head_dim) is required to be contiguous; the token and head
// strides may be arbitrary (e.g. q/k sliced out of a larger packed buffer),
// so they are passed in explicitly rather than assumed to equal
// num_heads * head_dim / head_dim.
template <int64_t kHeadDim, bool kIsNeox, typename scalar_t, typename cache_t, typename IdType, int64_t kVecSize>
struct FusedQKNormRopeCacheKernel {
  static_assert(kHeadDim <= 256, "Only head_dim <= 256 is supported");
  static_assert(
      kHeadDim % NUM_REDUCE_STAGES == 0, "head_dim must be divisible by the sub-group size (NUM_REDUCE_STAGES)");

  static constexpr uint32_t kElemsPerThread = static_cast<uint32_t>(kHeadDim / NUM_REDUCE_STAGES);
  static_assert(kElemsPerThread % kVecSize == 0, "kVecSize must evenly divide kElemsPerThread");
  // The non-neox (interleaved) path rotates (elems[i], elems[i+1]) pairs
  // within a lane, so each lane must hold an even number of elements.
  static_assert(
      kIsNeox || kElemsPerThread % 2 == 0, "kElemsPerThread must be even for the interleaved real/imag pairing");
  static constexpr uint32_t kNumChunks = kElemsPerThread / kVecSize;

  scalar_t* q_ptr;
  scalar_t* k_ptr;
  const scalar_t* q_weight_ptr;
  const scalar_t* k_weight_ptr;
  const cache_t* cos_sin_cache_ptr;  // [max_position, kRopeDim]
  const IdType* positions;           // [num_tokens]
  int64_t rope_dim;
  int64_t rotary_lanes;
  int64_t half_rotary_lanes;
  int64_t q_token_stride;  // elements between consecutive tokens in q
  int64_t k_token_stride;  // elements between consecutive tokens in k
  int64_t q_head_stride;   // elements between consecutive heads in q (may differ from kHeadDim)
  int64_t k_head_stride;   // elements between consecutive heads in k (may differ from kHeadDim)
  uint32_t num_qo_heads;
  uint32_t num_kv_heads;
  uint32_t num_tokens;
  float eps;

  [[sycl::reqd_sub_group_size(NUM_REDUCE_STAGES)]] void operator()(sycl::nd_item<1> item) const {
    auto sg = item.get_sub_group();
    const uint32_t lane_id = static_cast<uint32_t>(item.get_local_id(0) % NUM_REDUCE_STAGES);
    const uint32_t warp_id = static_cast<uint32_t>(item.get_local_id(0) / NUM_REDUCE_STAGES);
    const uint32_t warps_per_block = static_cast<uint32_t>(item.get_local_range(0) / NUM_REDUCE_STAGES);
    const uint32_t start_worker_id = static_cast<uint32_t>(item.get_group(0)) * warps_per_block + warp_id;
    const uint32_t num_workers = static_cast<uint32_t>(item.get_group_range(0)) * warps_per_block;

    const uint32_t num_qk_heads = num_qo_heads + num_kv_heads;
    const uint32_t num_works = num_qk_heads * num_tokens;

    for (uint32_t idx = start_worker_id; idx < num_works; idx += num_workers) {
      const uint32_t token_id = idx / num_qk_heads;
      const uint32_t head_id = idx % num_qk_heads;
      const bool load_q = head_id < num_qo_heads;

      scalar_t* row_ptr;
      const scalar_t* weight_ptr;
      if (load_q) {
        row_ptr =
            rowPtr(q_ptr, static_cast<int64_t>(token_id), static_cast<int64_t>(head_id), q_token_stride, q_head_stride);
        weight_ptr = q_weight_ptr;
      } else {
        const uint32_t k_head_id = head_id - num_qo_heads;
        row_ptr = rowPtr(
            k_ptr, static_cast<int64_t>(token_id), static_cast<int64_t>(k_head_id), k_token_stride, k_head_stride);
        weight_ptr = k_weight_ptr;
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

      sum_of_squares = subGroupReduceSum(sum_of_squares, sg);
      const float norm_factor = sycl::rsqrt(sum_of_squares / static_cast<float>(kHeadDim) + eps);

#pragma unroll
      for (uint32_t c = 0; c < kNumChunks; ++c) {
        const VecT w_vec = *reinterpret_cast<const VecT*>(weight_ptr + lane_id * kElemsPerThread + c * kVecSize);
#pragma unroll
        for (uint32_t v = 0; v < kVecSize; ++v) {
          const float w = static_cast<float>(w_vec[v]);
          elems[c * kVecSize + v] *= norm_factor * w;
        }
      }

      const int64_t pos = static_cast<int64_t>(positions[token_id]);
      const cache_t* cos_ptr = cos_sin_cache_ptr + pos * rope_dim;
      const cache_t* sin_ptr = cos_ptr + rope_dim / 2;
      const bool apply_rotary = static_cast<int64_t>(lane_id) < rotary_lanes;

      if constexpr (kIsNeox) {
        sycl::group_barrier(sg);
        float permuted[kElemsPerThread];
#pragma unroll
        for (uint32_t i = 0; i < kElemsPerThread; ++i) {
          permuted[i] = sycl::permute_group_by_xor(sg, elems[i], static_cast<int>(half_rotary_lanes));
        }
        sycl::group_barrier(sg);
        if (apply_rotary) {
#pragma unroll
          for (uint32_t i = 0; i < kElemsPerThread; ++i) {
            float swapped = permuted[i];
            if (static_cast<int64_t>(lane_id) < half_rotary_lanes) {
              swapped = -swapped;
            }

            int dim_idx = static_cast<int>(lane_id * kElemsPerThread + i);
            dim_idx = (dim_idx * 2) % static_cast<int>(rope_dim);
            const int half_idx = dim_idx / 2;
            const float cos = static_cast<float>(cos_ptr[half_idx]);
            const float sin = static_cast<float>(sin_ptr[half_idx]);
            elems[i] = elems[i] * cos + swapped * sin;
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

template <int64_t kHeadDim, bool kIsNeox, typename scalar_t, typename cache_t, typename IdType, int64_t kVecSize>
void launchFusedQKNormRopeCacheVecImpl(
    scalar_t* q_ptr,
    scalar_t* k_ptr,
    const scalar_t* q_weight_ptr,
    const scalar_t* k_weight_ptr,
    const cache_t* cos_sin_cache_ptr,
    const IdType* positions_ptr,
    int64_t q_token_stride,
    int64_t k_token_stride,
    int64_t q_head_stride,
    int64_t k_head_stride,
    int64_t num_tokens,
    int64_t num_qo_heads,
    int64_t num_kv_heads,
    int64_t rope_dim,
    int64_t rotary_lanes,
    int64_t half_rotary_lanes,
    float eps,
    sycl::queue& queue,
    int64_t gridSize,
    int64_t blockSize) {
  using KernelT = FusedQKNormRopeCacheKernel<kHeadDim, kIsNeox, scalar_t, cache_t, IdType, kVecSize>;
  KernelT kernel{
      q_ptr,
      k_ptr,
      q_weight_ptr,
      k_weight_ptr,
      cos_sin_cache_ptr,
      positions_ptr,
      rope_dim,
      rotary_lanes,
      half_rotary_lanes,
      q_token_stride,
      k_token_stride,
      q_head_stride,
      k_head_stride,
      static_cast<uint32_t>(num_qo_heads),
      static_cast<uint32_t>(num_kv_heads),
      static_cast<uint32_t>(num_tokens),
      eps};

  sycl_kernel_submit(sycl::range<1>(gridSize * blockSize), sycl::range<1>(blockSize), queue, kernel);
}

template <int64_t kHeadDim, bool kIsNeox, typename scalar_t, typename cache_t, typename IdType>
struct FusedQKNormRopeCacheCTAKernel {
  scalar_t* q_ptr;
  scalar_t* k_ptr;
  const scalar_t* q_weight_ptr;
  const scalar_t* k_weight_ptr;
  const cache_t* cos_sin_cache_ptr;
  const IdType* positions;
  int64_t rope_dim;
  int64_t q_token_stride;
  int64_t k_token_stride;
  int64_t q_head_stride;
  int64_t k_head_stride;
  uint32_t num_qo_heads;
  uint32_t num_kv_heads;
  uint32_t num_tokens;
  float eps;
  sycl::local_accessor<float, 1> stage;

  [[sycl::reqd_sub_group_size(NUM_REDUCE_STAGES)]] void operator()(sycl::nd_item<1> item) const {
    const int64_t local_id = static_cast<int64_t>(item.get_local_id(0));
    const int64_t workgroup_size = static_cast<int64_t>(item.get_local_range(0));
    const int64_t workgroup_id = static_cast<int64_t>(item.get_group(0));
    const int64_t num_workgroups = static_cast<int64_t>(item.get_group_range(0));
    const int64_t num_qk_heads = static_cast<int64_t>(num_qo_heads) + static_cast<int64_t>(num_kv_heads);
    const int64_t num_works = static_cast<int64_t>(num_tokens) * num_qk_heads;

    for (int64_t work_id = workgroup_id; work_id < num_works; work_id += num_workgroups) {
      const int64_t token_id = work_id / num_qk_heads;
      const int64_t head_id = work_id % num_qk_heads;
      const bool load_q = head_id < static_cast<int64_t>(num_qo_heads);

      scalar_t* row_ptr;
      const scalar_t* weight_ptr;
      if (load_q) {
        row_ptr = rowPtr(q_ptr, token_id, head_id, q_token_stride, q_head_stride);
        weight_ptr = q_weight_ptr;
      } else {
        row_ptr = rowPtr(k_ptr, token_id, head_id - static_cast<int64_t>(num_qo_heads), k_token_stride, k_head_stride);
        weight_ptr = k_weight_ptr;
      }

      float sum_of_squares = 0.0f;
      for (int64_t dim = local_id; dim < kHeadDim; dim += workgroup_size) {
        const float x = static_cast<float>(row_ptr[dim]);
        stage[dim] = x;
        sum_of_squares += x * x;
      }

      sum_of_squares = sycl::reduce_over_group(item.get_group(), sum_of_squares, sycl::plus<float>());
      const float norm_factor = sycl::rsqrt(sum_of_squares / static_cast<float>(kHeadDim) + eps);

      item.barrier(sycl::access::fence_space::local_space);

      for (int64_t dim = local_id; dim < kHeadDim; dim += workgroup_size) {
        stage[dim] = stage[dim] * norm_factor * static_cast<float>(weight_ptr[dim]);
      }

      item.barrier(sycl::access::fence_space::local_space);

      const int64_t pos = static_cast<int64_t>(positions[token_id]);
      const cache_t* cos_ptr = cos_sin_cache_ptr + pos * rope_dim;
      const cache_t* sin_ptr = cos_ptr + rope_dim / 2;
      const int64_t half_rope_dim = rope_dim / 2;

      for (int64_t dim = local_id; dim < kHeadDim; dim += workgroup_size) {
        float out = stage[dim];
        if (dim < rope_dim) {
          if constexpr (kIsNeox) {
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

      item.barrier(sycl::access::fence_space::local_space);
    }
  }
};

template <int64_t kHeadDim, bool kIsNeox, typename scalar_t, typename cache_t, typename IdType>
void launchFusedQKNormRopeCacheCTAImpl(
    scalar_t* q_ptr,
    scalar_t* k_ptr,
    const scalar_t* q_weight_ptr,
    const scalar_t* k_weight_ptr,
    const cache_t* cos_sin_cache_ptr,
    const IdType* positions_ptr,
    int64_t q_token_stride,
    int64_t k_token_stride,
    int64_t q_head_stride,
    int64_t k_head_stride,
    int64_t num_tokens,
    int64_t num_qo_heads,
    int64_t num_kv_heads,
    int64_t rope_dim,
    float eps,
    sycl::queue& queue) {
  const int64_t num_works = num_tokens * (num_qo_heads + num_kv_heads);
  const int64_t max_wg_size = capWorkgroupSize(device_max_work_group_size(current_device_id()), NUM_REDUCE_STAGES);
  const int64_t workgroup_size = std::max<int64_t>(
      NUM_REDUCE_STAGES,
      std::min<int64_t>(max_wg_size, divUp<int64_t>(kHeadDim, NUM_REDUCE_STAGES) * NUM_REDUCE_STAGES));
  const int64_t max_resident_wgs =
      std::max<int64_t>(1, device_max_work_items_per_tile(current_device_id()) / workgroup_size);
  const int64_t num_wgs = std::max<int64_t>(1, std::min<int64_t>(num_works, max_resident_wgs));

  queue.submit([&](sycl::handler& cgh) {
    sycl::local_accessor<float, 1> stage(sycl::range<1>(static_cast<size_t>(kHeadDim)), cgh);
    FusedQKNormRopeCacheCTAKernel<kHeadDim, kIsNeox, scalar_t, cache_t, IdType> kernel{
        q_ptr,
        k_ptr,
        q_weight_ptr,
        k_weight_ptr,
        cos_sin_cache_ptr,
        positions_ptr,
        rope_dim,
        q_token_stride,
        k_token_stride,
        q_head_stride,
        k_head_stride,
        static_cast<uint32_t>(num_qo_heads),
        static_cast<uint32_t>(num_kv_heads),
        static_cast<uint32_t>(num_tokens),
        eps,
        stage};
    cgh.parallel_for(
        sycl::nd_range<1>(
            sycl::range<1>(static_cast<size_t>(num_wgs * workgroup_size)),
            sycl::range<1>(static_cast<size_t>(workgroup_size))),
        kernel);
  });
}

// round_norm_before_rope: reproduce PyTorch eager `nn.RMSNorm` followed by
// RoPE in the activation dtype, bit for bit on XPU. The norm output is rounded
// to scalar_t before RoPE, and each RoPE product and the sum are rounded, as
// eager rounds every op. The sum of squares follows torch-xpu's RMSNorm order
// for head_dim 64 and 128: head_dim / 4 "torch lanes" of 4 consecutive elements
// accumulated left to right, then a pairwise tree (lane i + lane i + half, ...).
// With 16-lane sub-groups each SYCL lane holds head_dim / 64 such partials.
// cache_t (float or bf16) is read as float; RoPE then follows eager's type promotion
// for that cache dtype (see roundRopeProduct).
template <int64_t kHeadDim, bool kIsNeox, typename scalar_t, typename cache_t, typename IdType, int64_t kVecSize>
struct FusedQKNormRopeCacheEagerKernel {
  static constexpr uint32_t kElemsPerThread = static_cast<uint32_t>(kHeadDim / NUM_REDUCE_STAGES);
  static constexpr uint32_t kTorchLaneElems = 4;
  static constexpr uint32_t kPartials = kElemsPerThread / kTorchLaneElems;
  static_assert(kElemsPerThread % kTorchLaneElems == 0, "lane must hold whole torch-xpu reduction lanes");
  static_assert(kElemsPerThread % 2 == 0, "interleaved pairs must stay within a lane");
  static_assert(kElemsPerThread % kVecSize == 0, "kVecSize must evenly divide kElemsPerThread");
  static constexpr uint32_t kNumChunks = kElemsPerThread / kVecSize;

  scalar_t* q_ptr;
  scalar_t* k_ptr;
  const scalar_t* q_weight_ptr;
  const scalar_t* k_weight_ptr;
  const cache_t* cos_sin_cache_ptr;  // [max_position, rope_dim]
  const IdType* positions;           // [num_tokens]
  int64_t rope_dim;
  int64_t q_token_stride;
  int64_t k_token_stride;
  int64_t q_head_stride;
  int64_t k_head_stride;
  uint32_t num_qo_heads;
  uint32_t num_kv_heads;
  uint32_t num_tokens;
  float eps;

  static inline float roundToScalar(float v) {
    return static_cast<float>(static_cast<scalar_t>(v));
  }

  // A RoPE product follows eager's type promotion: x * cos in the activation dtype rounds
  // when the cache holds that dtype; with a float32 cache (bf16 * fp32 -> fp32) it stays
  // in fp32, and the sum then rounds once when stored, as the CUDA kernel does.
  static inline float roundRopeProduct(float v) {
    if constexpr (std::is_same_v<cache_t, float>) {
      return v;
    } else {
      return roundToScalar(v);
    }
  }

  [[sycl::reqd_sub_group_size(NUM_REDUCE_STAGES)]] void operator()(sycl::nd_item<1> item) const {
    // every product and sum must round separately, as the eager ops do
#pragma clang fp contract(off)
    auto sg = item.get_sub_group();
    const uint32_t lane_id = static_cast<uint32_t>(item.get_local_id(0) % NUM_REDUCE_STAGES);
    const uint32_t warp_id = static_cast<uint32_t>(item.get_local_id(0) / NUM_REDUCE_STAGES);
    const uint32_t warps_per_block = static_cast<uint32_t>(item.get_local_range(0) / NUM_REDUCE_STAGES);
    const uint32_t start_worker_id = static_cast<uint32_t>(item.get_group(0)) * warps_per_block + warp_id;
    const uint32_t num_workers = static_cast<uint32_t>(item.get_group_range(0)) * warps_per_block;
    const uint32_t num_qk_heads = num_qo_heads + num_kv_heads;
    // 64-bit so the grid stride can't wrap at the launcher's 2^32 - 1 row limit
    const uint64_t num_works = static_cast<uint64_t>(num_qk_heads) * num_tokens;

    // NeoX pairs dim d with d +/- rope_dim / 2, which the launcher aligns to whole lanes
    const int64_t half_rotary_lanes = rope_dim / 2 / kElemsPerThread;
    const bool first_half = static_cast<int64_t>(lane_id) < half_rotary_lanes;
    const bool neox_rotary_lane = static_cast<int64_t>(lane_id) < 2 * half_rotary_lanes;
    uint32_t partner_lane = lane_id;
    if (kIsNeox && neox_rotary_lane) {
      partner_lane = static_cast<uint32_t>(first_half ? lane_id + half_rotary_lanes : lane_id - half_rotary_lanes);
    }

    for (uint64_t work = start_worker_id; work < num_works; work += num_workers) {
      const uint32_t idx = static_cast<uint32_t>(work);  // < num_works <= UINT32_MAX
      const uint32_t token_id = idx / num_qk_heads;
      const uint32_t head_id = idx % num_qk_heads;
      const bool load_q = head_id < num_qo_heads;
      scalar_t* row_ptr;
      const scalar_t* weight_ptr;
      if (load_q) {
        row_ptr =
            rowPtr(q_ptr, static_cast<int64_t>(token_id), static_cast<int64_t>(head_id), q_token_stride, q_head_stride);
        weight_ptr = q_weight_ptr;
      } else {
        row_ptr = rowPtr(
            k_ptr,
            static_cast<int64_t>(token_id),
            static_cast<int64_t>(head_id - num_qo_heads),
            k_token_stride,
            k_head_stride);
        weight_ptr = k_weight_ptr;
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
      for (uint32_t p = 0; p < kPartials; ++p) {
        const float* x = elems + p * kTorchLaneElems;
        float s = x[0] * x[0];
#pragma unroll
        for (uint32_t e = 1; e < kTorchLaneElems; ++e) {
          const float sq = x[e] * x[e];
          s = s + sq;
        }
        partial[p] = s;
      }
#pragma unroll
      for (int mask = NUM_REDUCE_STAGES / 2; mask >= 1; mask >>= 1) {
#pragma unroll
        for (uint32_t p = 0; p < kPartials; ++p) {
          partial[p] = partial[p] + sycl::permute_group_by_xor(sg, partial[p], mask);
        }
      }
      float sum_of_squares = partial[0];
#pragma unroll
      for (uint32_t p = 1; p < kPartials; ++p) {
        sum_of_squares = sum_of_squares + partial[p];
      }
      const float rstd = sycl::rsqrt(sum_of_squares / static_cast<float>(kHeadDim) + eps);

#pragma unroll
      for (uint32_t c = 0; c < kNumChunks; ++c) {
        const VecT w_vec = *reinterpret_cast<const VecT*>(weight_ptr + lane_id * kElemsPerThread + c * kVecSize);
#pragma unroll
        for (uint32_t v = 0; v < kVecSize; ++v) {
          const float normed = elems[c * kVecSize + v] * rstd;
          elems[c * kVecSize + v] = roundToScalar(normed * static_cast<float>(w_vec[v]));
        }
      }

      const int64_t pos = static_cast<int64_t>(positions[token_id]);
      const cache_t* cos_ptr = cos_sin_cache_ptr + pos * rope_dim;
      const cache_t* sin_ptr = cos_ptr + rope_dim / 2;
      if constexpr (kIsNeox) {
        float partner[kElemsPerThread];
#pragma unroll
        for (uint32_t i = 0; i < kElemsPerThread; ++i) {
          partner[i] = sycl::select_from_group(sg, elems[i], partner_lane);
        }
        if (neox_rotary_lane) {
          const int64_t half_offset = first_half ? 0 : rope_dim / 2;
#pragma unroll
          for (uint32_t i = 0; i < kElemsPerThread; ++i) {
            const int64_t half_idx = static_cast<int64_t>(lane_id * kElemsPerThread + i) - half_offset;
            const float lhs = roundRopeProduct(elems[i] * static_cast<float>(cos_ptr[half_idx]));
            const float rhs = roundRopeProduct(partner[i] * static_cast<float>(sin_ptr[half_idx]));
            elems[i] = first_half ? lhs - rhs : lhs + rhs;
          }
        }
      } else {
#pragma unroll
        for (uint32_t i = 0; i < kElemsPerThread; i += 2) {
          const int64_t dim = static_cast<int64_t>(lane_id * kElemsPerThread + i);
          if (dim < rope_dim) {
            const float cos = static_cast<float>(cos_ptr[dim / 2]);
            const float sin = static_cast<float>(sin_ptr[dim / 2]);
            const float re = elems[i];
            const float im = elems[i + 1];
            elems[i] = roundRopeProduct(re * cos) - roundRopeProduct(im * sin);
            elems[i + 1] = roundRopeProduct(re * sin) + roundRopeProduct(im * cos);
          }
        }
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

template <int64_t kHeadDim, bool kIsNeox, typename scalar_t, typename cache_t, typename IdType>
void launchFusedQKNormRopeCacheEagerImpl(
    scalar_t* q_ptr,
    scalar_t* k_ptr,
    const scalar_t* q_weight_ptr,
    const scalar_t* k_weight_ptr,
    const cache_t* cos_sin_cache_ptr,
    const IdType* positions_ptr,
    int64_t q_token_stride,
    int64_t k_token_stride,
    int64_t q_head_stride,
    int64_t k_head_stride,
    int64_t num_tokens,
    int64_t num_qo_heads,
    int64_t num_kv_heads,
    int64_t rope_dim,
    float eps,
    int vec_size,
    sycl::queue& queue) {
  constexpr int64_t kElemsPerThread = kHeadDim / NUM_REDUCE_STAGES;
  TORCH_CHECK(
      rope_dim > 0 && rope_dim <= kHeadDim, "round_norm_before_rope needs 0 < rope_dim <= head_dim, got ", rope_dim);
  // the kernel indexes (token, head) rows with uint32_t
  TORCH_CHECK(
      num_tokens * (num_qo_heads + num_kv_heads) <= static_cast<int64_t>(UINT32_MAX),
      "round_norm_before_rope supports at most 2^32 - 1 (token, head) rows, got ",
      num_tokens * (num_qo_heads + num_kv_heads));
  if constexpr (kIsNeox) {
    TORCH_CHECK(
        rope_dim % (2 * kElemsPerThread) == 0,
        "round_norm_before_rope with NeoX RoPE needs each rotary half to cover whole lanes (rope_dim % ",
        2 * kElemsPerThread,
        " == 0), got ",
        rope_dim);
  }
  const auto launch_cfg = computePersistentLaunchConfig(num_tokens * (num_qo_heads + num_kv_heads), NUM_REDUCE_STAGES);
  dispatchFusedQKNormRopeVecSize<kElemsPerThread>(vec_size, [&](auto vec_size_tag) {
    constexpr int64_t kVecSize = decltype(vec_size_tag)::value;
    FusedQKNormRopeCacheEagerKernel<kHeadDim, kIsNeox, scalar_t, cache_t, IdType, kVecSize> kernel{
        q_ptr,
        k_ptr,
        q_weight_ptr,
        k_weight_ptr,
        cos_sin_cache_ptr,
        positions_ptr,
        rope_dim,
        q_token_stride,
        k_token_stride,
        q_head_stride,
        k_head_stride,
        static_cast<uint32_t>(num_qo_heads),
        static_cast<uint32_t>(num_kv_heads),
        static_cast<uint32_t>(num_tokens),
        eps};
    sycl_kernel_submit(
        sycl::range<1>(launch_cfg.gridSize * launch_cfg.blockSize),
        sycl::range<1>(launch_cfg.blockSize),
        queue,
        kernel);
  });
}

template <int64_t kHeadDim, bool kIsNeox, typename scalar_t, typename cache_t, typename IdType>
void launchFusedQKNormRopeCacheImpl(
    scalar_t* q_ptr,
    scalar_t* k_ptr,
    const scalar_t* q_weight_ptr,
    const scalar_t* k_weight_ptr,
    const cache_t* cos_sin_cache_ptr,
    const IdType* positions_ptr,
    int64_t q_token_stride,
    int64_t k_token_stride,
    int64_t q_head_stride,
    int64_t k_head_stride,
    int64_t num_tokens,
    int64_t num_qo_heads,
    int64_t num_kv_heads,
    int64_t rope_dim,
    float eps,
    int vec_size,
    bool round_norm_before_rope,
    sycl::queue& queue) {
  // Checked before the warp/CTA choice below: the eager-rounding kernel has its
  // own lane layout, and the CTA fallback doesn't reproduce eager rounding.
  if (round_norm_before_rope) {
    // the torch-xpu RMSNorm summation order is only reproduced for these head dims, and
    // per-op rounding only for bf16 (the host check rejects other dtypes); no other instances
    if constexpr ((kHeadDim == 64 || kHeadDim == 128) && std::is_same_v<scalar_t, sycl::ext::oneapi::bfloat16>) {
      launchFusedQKNormRopeCacheEagerImpl<kHeadDim, kIsNeox, scalar_t, cache_t, IdType>(
          q_ptr,
          k_ptr,
          q_weight_ptr,
          k_weight_ptr,
          cos_sin_cache_ptr,
          positions_ptr,
          q_token_stride,
          k_token_stride,
          q_head_stride,
          k_head_stride,
          num_tokens,
          num_qo_heads,
          num_kv_heads,
          rope_dim,
          eps,
          vec_size,
          queue);
      return;
    } else {
      TORCH_CHECK(false, "round_norm_before_rope supports bfloat16 with head_dim 64 and 128, got ", kHeadDim);
    }
  }
  const int64_t totalWork = num_tokens * (num_qo_heads + num_kv_heads);
  const auto launch_cfg = computePersistentLaunchConfig(totalWork, NUM_REDUCE_STAGES);

  constexpr int64_t kElemsPerThread = kHeadDim / NUM_REDUCE_STAGES;
  TORCH_CHECK(rope_dim > 0 && rope_dim <= kHeadDim, "Invalid rope_dim: ", rope_dim);
  // The warp kernel assigns each lane kElemsPerThread consecutive elements and
  // decides apply_rotary at lane granularity, so the rope region must end on a
  // lane boundary (rope_dim % kElemsPerThread == 0). Its neox path additionally
  // swaps the first/second rope halves via an XOR sub-group shuffle with
  // half_rotary_lanes, which only pairs lanes correctly when rotary_lanes is a
  // power of two (>= 2). Any configuration the warp kernel can't express falls
  // back to the CTA kernel, which stages rows through local memory and indexes
  // per element, so it has neither restriction.
  const bool lane_aligned = (rope_dim % kElemsPerThread == 0);
  const int64_t rotary_lanes = rope_dim / kElemsPerThread;
  const int64_t half_rotary_lanes = rotary_lanes / 2;
  bool use_cta = !lane_aligned;
  if constexpr (kIsNeox) {
    use_cta = use_cta || rotary_lanes < 2 || (rotary_lanes & (rotary_lanes - 1)) != 0;
  }
  if (use_cta) {
    launchFusedQKNormRopeCacheCTAImpl<kHeadDim, kIsNeox, scalar_t, cache_t, IdType>(
        q_ptr,
        k_ptr,
        q_weight_ptr,
        k_weight_ptr,
        cos_sin_cache_ptr,
        positions_ptr,
        q_token_stride,
        k_token_stride,
        q_head_stride,
        k_head_stride,
        num_tokens,
        num_qo_heads,
        num_kv_heads,
        rope_dim,
        eps,
        queue);
    return;
  }
  dispatchFusedQKNormRopeVecSize<kElemsPerThread>(vec_size, [&](auto vec_size_tag) {
    constexpr int64_t kVecSize = decltype(vec_size_tag)::value;
    launchFusedQKNormRopeCacheVecImpl<kHeadDim, kIsNeox, scalar_t, cache_t, IdType, kVecSize>(
        q_ptr,
        k_ptr,
        q_weight_ptr,
        k_weight_ptr,
        cos_sin_cache_ptr,
        positions_ptr,
        q_token_stride,
        k_token_stride,
        q_head_stride,
        k_head_stride,
        num_tokens,
        num_qo_heads,
        num_kv_heads,
        rope_dim,
        rotary_lanes,
        half_rotary_lanes,
        eps,
        queue,
        launch_cfg.gridSize,
        launch_cfg.blockSize);
  });
}

// ============================================================================
// Fused Q-only RMSNorm-self (no weight) + RoPE for DeepSeek-V4's Q path
// (`fused_q_norm_rope`), reading an *interleaved* freqs_cis table
// [max_position, rope_dim] ([re0, im0, re1, im1, ...]). Differs from
// `fused_inplace_qknorm_rope` above: no learned weight, and RoPE applies to
// the *last* rope_dim elements (DSV4's [nope | rope] layout).
//
// Two paths, dispatched on head_dim:
//   - Warp: one sub-group per (token, head) row. Only for head_dim in
//     {64, 128, 192, 256} with rope_dim aligned to a lane boundary (so the
//     real/imag pair always lands within one lane -- no cross-lane traffic).
//   - CTA: one work-group per row, staged through local memory so the
//     real/imag pairing works for any head_dim/rope_dim (e.g. DSV4's 512).
// ============================================================================

template <int64_t kHeadDim, typename scalar_t, typename IdType, int64_t kVecSize>
struct FusedQNormRopeWarpKernel {
  static_assert(kHeadDim % NUM_REDUCE_STAGES == 0, "head_dim must be divisible by NUM_REDUCE_STAGES");
  static constexpr uint32_t kElemsPerThread = static_cast<uint32_t>(kHeadDim / NUM_REDUCE_STAGES);
  static_assert(kElemsPerThread % kVecSize == 0, "kVecSize must evenly divide kElemsPerThread");
  static_assert(kElemsPerThread % 2 == 0, "kElemsPerThread must be even for real/imag pairing");
  static constexpr uint32_t kNumChunks = kElemsPerThread / kVecSize;

  const scalar_t* q_ptr;
  scalar_t* out_ptr;
  const float* freqs_cis_ptr;  // [max_position, rope_dim], interleaved re/im
  const IdType* positions;     // [num_tokens]
  int64_t q_token_stride;
  int64_t q_head_stride;
  int64_t out_token_stride;
  int64_t out_head_stride;
  int64_t rope_dim;
  uint32_t num_heads;
  uint32_t num_tokens;
  float eps;

  [[sycl::reqd_sub_group_size(NUM_REDUCE_STAGES)]] void operator()(sycl::nd_item<1> item) const {
    auto sg = item.get_sub_group();
    const uint32_t lane_id = static_cast<uint32_t>(item.get_local_id(0) % NUM_REDUCE_STAGES);
    const uint32_t warp_id = static_cast<uint32_t>(item.get_local_id(0) / NUM_REDUCE_STAGES);
    const uint32_t warps_per_block = static_cast<uint32_t>(item.get_local_range(0) / NUM_REDUCE_STAGES);
    const uint32_t start_worker_id = static_cast<uint32_t>(item.get_group(0)) * warps_per_block + warp_id;
    const uint32_t num_workers = static_cast<uint32_t>(item.get_group_range(0)) * warps_per_block;

    const uint32_t num_works = num_tokens * num_heads;

    // rope_dim % kElemsPerThread == 0 is enforced by the host launcher before
    // selecting this path, so nope_dim is also a multiple of kElemsPerThread
    // and every lane's contiguous block is either fully nope or fully rope.
    const int64_t nope_dim = kHeadDim - rope_dim;
    const int64_t rotary_lanes = rope_dim / static_cast<int64_t>(kElemsPerThread);
    const bool is_rope_lane = static_cast<int64_t>(lane_id) >= (NUM_REDUCE_STAGES - rotary_lanes);

    for (uint32_t idx = start_worker_id; idx < num_works; idx += num_workers) {
      const uint32_t token_id = idx / num_heads;
      const uint32_t head_id = idx % num_heads;

      const scalar_t* row_in =
          rowPtr(q_ptr, static_cast<int64_t>(token_id), static_cast<int64_t>(head_id), q_token_stride, q_head_stride);
      scalar_t* row_out = rowPtr(
          out_ptr, static_cast<int64_t>(token_id), static_cast<int64_t>(head_id), out_token_stride, out_head_stride);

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

      sum_of_squares = subGroupReduceSum(sum_of_squares, sg);
      const float norm_factor = sycl::rsqrt(sum_of_squares / static_cast<float>(kHeadDim) + eps);

#pragma unroll
      for (uint32_t i = 0; i < kElemsPerThread; ++i) {
        elems[i] *= norm_factor;
      }

      if (is_rope_lane) {
        const int64_t pos = static_cast<int64_t>(positions[token_id]);
        const float* freq_row = freqs_cis_ptr + pos * rope_dim;
        // First owned element's rope-local offset (>=0 and even, by the
        // alignment precondition above).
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

template <int64_t kHeadDim, typename scalar_t, typename IdType>
void launchFusedQNormRopeWarpImpl(
    const scalar_t* q_ptr,
    scalar_t* out_ptr,
    const float* freqs_cis_ptr,
    const IdType* positions,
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
  const int64_t totalWork = num_tokens * num_heads;
  const auto launch_cfg = computePersistentLaunchConfig(totalWork, NUM_REDUCE_STAGES);

  constexpr int64_t kElemsPerThread = kHeadDim / NUM_REDUCE_STAGES;

  dispatchFusedQKNormRopeVecSize<kElemsPerThread>(vec_size, [&](auto vec_size_tag) {
    constexpr int64_t kVecSize = decltype(vec_size_tag)::value;
    using KernelT = FusedQNormRopeWarpKernel<kHeadDim, scalar_t, IdType, kVecSize>;
    KernelT kernel{
        q_ptr,
        out_ptr,
        freqs_cis_ptr,
        positions,
        q_token_stride,
        q_head_stride,
        out_token_stride,
        out_head_stride,
        rope_dim,
        static_cast<uint32_t>(num_heads),
        static_cast<uint32_t>(num_tokens),
        eps};
    sycl_kernel_submit(
        sycl::range<1>(launch_cfg.gridSize * launch_cfg.blockSize),
        sycl::range<1>(launch_cfg.blockSize),
        queue,
        kernel);
  });
}

// CTA path: one work-group per (token, head) row (grid-stride when rows
// exceed resident work-groups). head_dim/rope_dim are runtime values.
template <typename scalar_t, typename IdType, int64_t kVecSize>
struct FusedQNormRopeCTAKernel {
  using VecT = aligned_vec<scalar_t, kVecSize>;

  const scalar_t* q_ptr;
  scalar_t* out_ptr;
  const float* freqs_cis_ptr;
  const IdType* positions;
  int64_t q_token_stride;
  int64_t q_head_stride;
  int64_t out_token_stride;
  int64_t out_head_stride;
  int64_t head_dim;
  int64_t rope_dim;
  uint32_t num_heads;
  uint32_t num_tokens;
  float eps;
  sycl::local_accessor<float, 1> stage;  // [head_dim], raw (pre-norm) row values

  [[sycl::reqd_sub_group_size(NUM_REDUCE_STAGES)]] void operator()(sycl::nd_item<1> item) const {
    const int64_t local_id = static_cast<int64_t>(item.get_local_id(0));
    const int64_t workgroup_size = static_cast<int64_t>(item.get_local_range(0));
    const int64_t workgroup_id = static_cast<int64_t>(item.get_group(0));
    const int64_t num_workgroups = static_cast<int64_t>(item.get_group_range(0));
    const int64_t num_works = static_cast<int64_t>(num_tokens) * static_cast<int64_t>(num_heads);
    const int64_t nope_dim = head_dim - rope_dim;

    for (int64_t work_id = workgroup_id; work_id < num_works; work_id += num_workgroups) {
      const int64_t token_id = work_id / num_heads;
      const int64_t head_id = work_id % num_heads;

      const scalar_t* row_in = rowPtr(q_ptr, token_id, head_id, q_token_stride, q_head_stride);
      scalar_t* row_out = rowPtr(out_ptr, token_id, head_id, out_token_stride, out_head_stride);

      // Phase 1: load, stage into local memory, accumulate sum-of-squares.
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

      // Wait for every lane to finish staging before reading neighbors for
      // RoPE pairing below.
      item.barrier(sycl::access::fence_space::local_space);

      const int64_t pos = static_cast<int64_t>(positions[token_id]);
      const float* freq_row = freqs_cis_ptr + pos * rope_dim;

      // Phase 2: read back, apply norm + RoPE, vectorized store.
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

      // Wait before the next grid-stride iteration reuses `stage`.
      item.barrier(sycl::access::fence_space::local_space);
    }
  }
};

// Work-group size for the CTA path: sub-group-sized (16-lane) chunks that
// cover head_dim/vec_size elements, capped by the device max. Mirrors
// QKNormCommon.h's cta_workgroup_size.
inline int64_t computeQNormRopeCTAWorkgroupSize(int64_t head_dim, int64_t vec_size) {
  const int64_t max_wg_size = capWorkgroupSize(device_max_work_group_size(current_device_id()), NUM_REDUCE_STAGES);
  const int64_t plane_vecs = divUp(head_dim, vec_size);
  int64_t workgroup_size = divUp(plane_vecs, static_cast<int64_t>(NUM_REDUCE_STAGES)) * NUM_REDUCE_STAGES;
  workgroup_size = std::min(workgroup_size, max_wg_size);
  return std::max<int64_t>(workgroup_size, NUM_REDUCE_STAGES);
}

template <typename scalar_t, typename IdType, int64_t kVecSize>
void launchFusedQNormRopeCTAImpl(
    const scalar_t* q_ptr,
    scalar_t* out_ptr,
    const float* freqs_cis_ptr,
    const IdType* positions,
    int64_t q_token_stride,
    int64_t q_head_stride,
    int64_t out_token_stride,
    int64_t out_head_stride,
    int64_t head_dim,
    int64_t rope_dim,
    int64_t num_tokens,
    int64_t num_heads,
    float eps,
    sycl::queue& queue) {
  const int64_t num_works = num_tokens * num_heads;
  const int64_t workgroup_size = computeQNormRopeCTAWorkgroupSize(head_dim, kVecSize);

  const int64_t max_resident_wgs =
      std::max<int64_t>(1, device_max_work_items_per_tile(current_device_id()) / workgroup_size);
  const int64_t num_wgs = std::max<int64_t>(1, std::min<int64_t>(num_works, max_resident_wgs));

  queue.submit([&](sycl::handler& cgh) {
    sycl::local_accessor<float, 1> stage(sycl::range<1>(static_cast<size_t>(head_dim)), cgh);
    FusedQNormRopeCTAKernel<scalar_t, IdType, kVecSize> kernel{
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
        static_cast<uint32_t>(num_heads),
        static_cast<uint32_t>(num_tokens),
        eps,
        stage};
    cgh.parallel_for(
        sycl::nd_range<1>(
            sycl::range<1>(static_cast<size_t>(num_wgs * workgroup_size)),
            sycl::range<1>(static_cast<size_t>(workgroup_size))),
        kernel);
  });
}

template <typename scalar_t, typename IdType>
void launchFusedQNormRopeCTA(
    const scalar_t* q_ptr,
    scalar_t* out_ptr,
    const float* freqs_cis_ptr,
    const IdType* positions,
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
  // `stage` in FusedQNormRopeCTAKernel is head_dim floats of SLM per
  // work-group; unlike the warp path (register-only), this scales directly
  // with head_dim, so an unbounded head_dim could request more SLM than the
  // device provides per work-group. Fail loudly instead of letting the SYCL
  // runtime reject (or silently misbehave on) an oversized local_accessor.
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

  // head_dim is a runtime value here (unlike the warp path), so there's no
  // real compile-time elems-per-thread to pass. 16 is just the largest
  // candidate dispatchFusedQKNormRopeVecSize ever tries, used as a ceiling
  // that lets every candidate (16/8/4/2) pass its `if constexpr` filter;
  // the actual choice is made at runtime via `vec_size == kCandidate`.
  dispatchFusedQKNormRopeVecSize<16>(vec_size, [&](auto vec_size_tag) {
    constexpr int64_t kVecSize = decltype(vec_size_tag)::value;
    launchFusedQNormRopeCTAImpl<scalar_t, IdType, kVecSize>(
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
        queue);
  });
}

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

// Largest power-of-two width <= max_vec_size that divides elems_per_thread and to
// which every pointer (in bytes) and stride (in elements) is aligned; 1 otherwise.
inline int64_t pickAlignedVecSize(
    int64_t max_vec_size,
    int64_t elem_size,
    std::initializer_list<const void*> ptrs,
    int64_t elems_per_thread,
    std::initializer_list<int64_t> elem_strides = {}) {
  for (int64_t vec_size = max_vec_size; vec_size > 1; vec_size >>= 1) {
    if (elems_per_thread % vec_size != 0) continue;
    const int64_t align_bytes = elem_size * vec_size;
    bool ok = true;
    for (const void* p : ptrs)
      ok = ok && reinterpret_cast<uintptr_t>(p) % align_bytes == 0;
    for (int64_t stride : elem_strides)
      ok = ok && stride % vec_size == 0;
    if (ok) return vec_size;
  }
  return 1;
}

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
    sycl::queue& queue) {
  const bool in_place = q_ptr == out_ptr;
  const int64_t vec_size = pickAlignedVecSize(
      16 / static_cast<int64_t>(sizeof(scalar_t)),
      sizeof(scalar_t),
      {q_ptr, out_ptr},
      std::gcd(head_dim, rope_dim),
      {q_token_stride, q_head_stride, out_token_stride, out_head_stride});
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
    queue.submit([&](sycl::handler& cgh) {
      cgh.parallel_for(
          sycl::nd_range<1>(
              sycl::range<1>(static_cast<size_t>(num_wgs * wg_size)), sycl::range<1>(static_cast<size_t>(wg_size))),
          kernel);
    });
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
static std::pair<uintptr_t, uintptr_t> byteSpan(const at::Tensor& t) {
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
static bool hasNoInternalOverlap(const at::Tensor& t) {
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

SGL_KERNEL_EXPORT void fused_q_norm_rope(
    torch::Tensor& q_input,
    torch::Tensor& q_output,
    torch::Tensor& freqs_cis,
    torch::Tensor& positions,
    double eps,
    bool apply_norm) {
  TORCH_CHECK(q_input.dim() == 3, "q_input must be 3D: [num_tokens, num_heads, head_dim]");
  TORCH_CHECK(q_output.dim() == 3, "q_output must be 3D: [num_tokens, num_heads, head_dim]");
  TORCH_CHECK(q_input.scalar_type() == q_output.scalar_type(), "q_input and q_output must have the same dtype");
  TORCH_CHECK(freqs_cis.scalar_type() == at::ScalarType::Float, "freqs_cis must be float32");
  TORCH_CHECK(freqs_cis.dim() == 2, "freqs_cis must be 2D: [max_position, rope_dim]");

  CHECK_DEVICE(q_input);
  TORCH_CHECK(q_input.stride(-1) == 1, "q_input must be contiguous in its last dimension (head_dim)");
  CHECK_DEVICE(q_output);
  TORCH_CHECK(q_output.stride(-1) == 1, "q_output must be contiguous in its last dimension (head_dim)");
  CHECK_DEVICE(freqs_cis);
  CHECK_CONTIGUOUS(freqs_cis);
  CHECK_DEVICE(positions);
  CHECK_CONTIGUOUS(positions);
  TORCH_CHECK(
      q_output.device() == q_input.device() && freqs_cis.device() == q_input.device() &&
          positions.device() == q_input.device(),
      "q_input, q_output, freqs_cis and positions must be on the same device");
  // The kernels are submitted to the current device's queue.
  const c10::DeviceGuard device_guard(q_input.device());

  const int64_t num_tokens = q_input.size(0);
  const int64_t num_heads = q_input.size(1);
  const int64_t head_dim = q_input.size(2);
  TORCH_CHECK(
      q_output.size(0) == num_tokens && q_output.size(1) == num_heads && q_output.size(2) == head_dim,
      "q_output shape must match q_input");
  TORCH_CHECK(positions.dim() == 1, "positions must be 1D [num_tokens]");
  TORCH_CHECK(positions.size(0) == num_tokens, "positions size must match q_input's token count");

  const int64_t rope_dim = freqs_cis.size(1);
  TORCH_CHECK(rope_dim % 2 == 0, "rope_dim must be even (interleaved re/im)");
  TORCH_CHECK(rope_dim > 0 && rope_dim <= head_dim, "rope_dim must be in (0, head_dim]");

  if (q_input.numel() == 0) return;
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
    // padded ones.
    if (q_input.data_ptr() != q_output.data_ptr() && q_input.storage().is_alias_of(q_output.storage())) {
      const auto [in_first, in_last] = byteSpan(q_input);
      const auto [out_first, out_last] = byteSpan(q_output);
      TORCH_CHECK(in_last < out_first || out_last < in_first, "q_output must be q_input itself or not overlap it");
    }
    dispatchFusedQKNormRopeScalarType<false>(q_input.scalar_type(), "fused_q_norm_rope", [&](auto scalar_tag) {
      using scalar_t = typename decltype(scalar_tag)::type;
      dispatchFusedQKNormRopePositionsType(positions.scalar_type(), "fused_q_norm_rope", [&](auto id_tag) {
        using IdType = typename decltype(id_tag)::type;
        launchFusedQRope<scalar_t, IdType>(
            static_cast<const scalar_t*>(q_input.data_ptr()),
            static_cast<scalar_t*>(q_output.data_ptr()),
            static_cast<const float*>(freqs_cis.data_ptr()),
            static_cast<const IdType*>(positions.data_ptr()),
            q_token_stride,
            q_head_stride,
            out_token_stride,
            out_head_stride,
            num_tokens,
            num_heads,
            head_dim,
            rope_dim,
            queue);
      });
    });
    return;
  }

#if defined(CUTLASS_SYCL_PROFILING_ENABLED)
  SGL_KERNEL_PERF_BEGIN(perf, "fused_q_norm_rope", queue);
#endif

  dispatchFusedQKNormRopeScalarType<false>(q_input.scalar_type(), "fused_q_norm_rope", [&](auto scalar_tag) {
    using scalar_t = typename decltype(scalar_tag)::type;
    dispatchFusedQKNormRopePositionsType(positions.scalar_type(), "fused_q_norm_rope", [&](auto id_tag) {
      using IdType = typename decltype(id_tag)::type;

      const scalar_t* q_ptr = static_cast<const scalar_t*>(q_input.data_ptr());
      scalar_t* out_ptr = static_cast<scalar_t*>(q_output.data_ptr());
      const float* freqs_ptr = static_cast<const float*>(freqs_cis.data_ptr());
      const IdType* pos_ptr = static_cast<const IdType*>(positions.data_ptr());

      // Warp path for head_dim in {64,128,192,256} when rope_dim aligns to a
      // lane boundary; everything else (incl. head_dim > 256, e.g. DSV4's
      // 512) falls back to CTA. Try each head_dim through one lambda
      // instead of repeating the ~10-argument call three times.
      bool dispatched = false;
      auto try_warp_head_dim = [&](auto head_dim_tag) {
        constexpr int64_t kHeadDimConst = decltype(head_dim_tag)::value;
        constexpr int64_t kElemsPerThread = kHeadDimConst / NUM_REDUCE_STAGES;
        if (dispatched || head_dim != kHeadDimConst || rope_dim % kElemsPerThread != 0) return;
        dispatched = true;
        constexpr int max_vec = std::gcd(max_vec_size<scalar_t>(), static_cast<int>(kElemsPerThread));
        const int vec_size = get_vec_size(max_vec, {q_input, q_output});
        launchFusedQNormRopeWarpImpl<kHeadDimConst, scalar_t, IdType>(
            q_ptr,
            out_ptr,
            freqs_ptr,
            pos_ptr,
            q_token_stride,
            q_head_stride,
            out_token_stride,
            out_head_stride,
            rope_dim,
            num_tokens,
            num_heads,
            static_cast<float>(eps),
            vec_size,
            queue);
      };
      try_warp_head_dim(std::integral_constant<int64_t, 64>{});
      try_warp_head_dim(std::integral_constant<int64_t, 128>{});
      try_warp_head_dim(std::integral_constant<int64_t, 192>{});
      try_warp_head_dim(std::integral_constant<int64_t, 256>{});

      if (!dispatched) {
        const int vec_size = get_vec_size<scalar_t>({q_input, q_output});
        launchFusedQNormRopeCTA<scalar_t, IdType>(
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
      }
    });
  });

#if defined(CUTLASS_SYCL_PROFILING_ENABLED)
  // Q-only norm+rope: RMSNorm (~4*head_dim) + RoPE (~4*rope_dim) per token*head.
  const double flops = static_cast<double>(num_tokens) * static_cast<double>(num_heads) *
                       (4.0 * static_cast<double>(head_dim) + 4.0 * static_cast<double>(rope_dim));
  const double q_in_elem = static_cast<double>(q_input.element_size());
  const double q_out_elem = static_cast<double>(q_output.element_size());
  const double freqs_elem = static_cast<double>(freqs_cis.element_size());
  const double bytes = static_cast<double>(num_tokens) * static_cast<double>(num_heads) *
                           static_cast<double>(head_dim) * (q_in_elem + q_out_elem) +
                       static_cast<double>(num_tokens) * static_cast<double>(rope_dim) * freqs_elem;
  SGL_KERNEL_PERF_END(perf, bytes, flops);
#endif
}

// ============================================================================
// Fused K Norm + RoPE + FlashMLA Paged Cache Store
// (`fused_k_norm_rope_flashmla`)
// ============================================================================

constexpr float FP8_E4M3_MAX = 448.0f;
// Each FP8 quantization scale chunk / warp covers 64 elements
constexpr int64_t kElementsPerScaleChunk = 64;

template <typename scalar_t, typename IdType, int64_t kVecSize>
struct FusedKNormRopeFlashMLAKernel {
  using VecT = aligned_vec<scalar_t, kVecSize>;

  const scalar_t* kv_ptr;
  const scalar_t* kv_weight_ptr;
  const float* freqs_cis_ptr;
  const IdType* positions;
  const int32_t* out_loc;
  uint8_t* kvcache_ptr;
  int64_t kv_stride_batch;
  int64_t kPageBytes;
  int64_t page_size;
  int32_t page_bits;
  int64_t head_dim;
  int64_t rope_dim;
  uint32_t num_tokens;
  float eps;

  sycl::local_accessor<float, 1> stage;    // [head_dim]
  sycl::local_accessor<float, 1> stage_w;  // [head_dim]

  [[sycl::reqd_sub_group_size(NUM_REDUCE_STAGES)]] void operator()(sycl::nd_item<1> item) const {
    const int64_t local_id = static_cast<int64_t>(item.get_local_id(0));
    const int64_t workgroup_size = static_cast<int64_t>(item.get_local_range(0));
    const int64_t workgroup_id = static_cast<int64_t>(item.get_group(0));
    const int64_t num_workgroups = static_cast<int64_t>(item.get_group_range(0));
    const int64_t sg_id = local_id / NUM_REDUCE_STAGES;
    const int64_t lane_id = local_id % NUM_REDUCE_STAGES;
    const int64_t nope_dim = head_dim - rope_dim;
    const int64_t num_nope_sgs = divUp<int64_t>(nope_dim, kElementsPerScaleChunk);
    const int64_t value_bytes = nope_dim + rope_dim * 2;
    const int64_t scale_slot_bytes = divUp<int64_t>(num_nope_sgs, 8) * 8;

    for (int64_t token_id = workgroup_id; token_id < static_cast<int64_t>(num_tokens); token_id += num_workgroups) {
      const int32_t slot = out_loc[token_id];

      // Phase 1: load kv and kv_weight into SLM, compute sum of squares
      const scalar_t* row_kv = kv_ptr + token_id * kv_stride_batch;
      float sum_of_squares = 0.0f;

      for (int64_t dim = local_id * kVecSize; dim < head_dim; dim += workgroup_size * kVecSize) {
        const VecT in_vec = *reinterpret_cast<const VecT*>(row_kv + dim);
        const VecT w_vec = *reinterpret_cast<const VecT*>(kv_weight_ptr + dim);
#pragma unroll
        for (int64_t v = 0; v < kVecSize; ++v) {
          const float x = static_cast<float>(in_vec[v]);
          const float w = static_cast<float>(w_vec[v]);
          stage[dim + v] = x;
          stage_w[dim + v] = w;
          sum_of_squares += x * x;
        }
      }

      sum_of_squares = sycl::reduce_over_group(item.get_group(), sum_of_squares, sycl::plus<float>());
      const float norm_factor = sycl::rsqrt(sum_of_squares / static_cast<float>(head_dim) + eps);

      item.barrier(sycl::access::fence_space::local_space);

      // Phase 2: normalize values in SLM
      for (int64_t dim = local_id * kVecSize; dim < head_dim; dim += workgroup_size * kVecSize) {
#pragma unroll
        for (int64_t v = 0; v < kVecSize; ++v) {
          const int64_t d = dim + v;
          stage[d] = stage[d] * norm_factor * stage_w[d];
        }
      }

      item.barrier(sycl::access::fence_space::local_space);

      // If slot < 0, skip cache write (out of window or padded token)
      if (slot < 0) {
        item.barrier(sycl::access::fence_space::local_space);
        continue;
      }

      const int64_t page = slot >> page_bits;
      const int64_t offset = slot & (page_size - 1);
      uint8_t* page_ptr = kvcache_ptr + page * kPageBytes;
      uint8_t* value_ptr = page_ptr + offset * value_bytes;
      uint8_t* scale_ptr = page_ptr + page_size * value_bytes + offset * scale_slot_bytes;

      // Phase 3: NoPE FP8 quant (for sub-groups 0..num_nope_sgs-1) and RoPE (for remaining sub-groups)
      if (sg_id < num_nope_sgs) {
        // Each sub-group (16 lanes) handles 1 chunk of 64 elements (4 elems/lane)
        const int64_t chunk_idx = sg_id;
        const int64_t chunk_start = chunk_idx * kElementsPerScaleChunk;
        float local_max = 0.0f;
        float x_vals[4] = {0.0f, 0.0f, 0.0f, 0.0f};

#pragma unroll
        for (int64_t v = 0; v < 4; ++v) {
          const int64_t d = chunk_start + lane_id * 4 + v;
          if (d < nope_dim) {
            const float x = stage[d];
            x_vals[v] = x;
            local_max = sycl::fmax(local_max, sycl::fabs(x));
          }
        }

        const float abs_max = sycl::reduce_over_group(item.get_sub_group(), local_max, sycl::maximum<float>());
        const float scale_raw = sycl::fmax(1e-4f, abs_max) / FP8_E4M3_MAX;
        const uint8_t ue8m0 = castToUE8M0(scale_raw);

        if (lane_id == 0) {
          scale_ptr[chunk_idx] = ue8m0;
        }

        const float inv_scale = invScaleUE8M0(ue8m0);

#pragma unroll
        for (int64_t v = 0; v < 4; ++v) {
          const int64_t d = chunk_start + lane_id * 4 + v;
          if (d < nope_dim) {
            float qval = x_vals[v] * inv_scale;
            qval = sycl::fmax(-FP8_E4M3_MAX, sycl::fmin(qval, FP8_E4M3_MAX));
            const cutlass::float_e4m3_t fp8_elem = static_cast<cutlass::float_e4m3_t>(qval);
            value_ptr[d] = sycl::bit_cast<uint8_t>(fp8_elem);
          }
        }
      } else {
        // RoPE sub-groups: handle elements from nope_dim to head_dim
        const int64_t pos = static_cast<int64_t>(positions[token_id]);
        const float* freq_row = freqs_cis_ptr + pos * rope_dim;
        const int64_t rope_sg_idx = sg_id - num_nope_sgs;
        const int64_t num_rope_sgs = divUp<int64_t>(rope_dim, kElementsPerScaleChunk);

        if (rope_sg_idx < num_rope_sgs) {
          const int64_t rope_chunk_start = rope_sg_idx * kElementsPerScaleChunk;
          // Each sub-group (16 lanes) handles 32 complex pairs (2 pairs = 4 elems / lane)
#pragma unroll
          for (int64_t pair_step = 0; pair_step < 2; ++pair_step) {
            const int64_t pair_idx = rope_chunk_start / 2 + lane_id * 2 + pair_step;
            const int64_t p = pair_idx * 2;  // relative index in rope_dim
            if (p + 1 < rope_dim) {
              const int64_t abs_d = nope_dim + p;
              const float x_re = stage[abs_d];
              const float x_im = stage[abs_d + 1];
              const float f_re = freq_row[p];
              const float f_im = freq_row[p + 1];

              const float rot_re = x_re * f_re - x_im * f_im;
              const float rot_im = x_re * f_im + x_im * f_re;

              const sycl::ext::oneapi::bfloat16 bf_re(rot_re);
              const sycl::ext::oneapi::bfloat16 bf_im(rot_im);

              auto* rope_dest = reinterpret_cast<sycl::ext::oneapi::bfloat16*>(value_ptr + nope_dim) + p;
              rope_dest[0] = bf_re;
              rope_dest[1] = bf_im;
            }
          }
        }

        // Fill padding bytes in scale slot if last sub-group lane 0
        if (sg_id == (workgroup_size / NUM_REDUCE_STAGES - 1) && lane_id == 0) {
          for (int64_t pad = num_nope_sgs; pad < scale_slot_bytes; ++pad) {
            scale_ptr[pad] = 0;
          }
        }
      }

      item.barrier(sycl::access::fence_space::local_space);
    }
  }
};

template <typename scalar_t, typename IdType, int64_t kVecSize>
void launchFusedKNormRopeFlashMLAImpl(
    const scalar_t* kv_ptr,
    const scalar_t* kv_weight_ptr,
    const float* freqs_cis_ptr,
    const IdType* positions,
    const int32_t* out_loc,
    uint8_t* kvcache_ptr,
    int64_t kv_stride_batch,
    int64_t kPageBytes,
    int64_t page_size,
    int32_t page_bits,
    int64_t head_dim,
    int64_t rope_dim,
    int64_t num_tokens,
    float eps,
    sycl::queue& queue) {
  const int64_t nope_dim = head_dim - rope_dim;
  const int64_t num_sgs =
      divUp<int64_t>(nope_dim, kElementsPerScaleChunk) + divUp<int64_t>(rope_dim, kElementsPerScaleChunk);
  const int64_t workgroup_size = std::max<int64_t>(NUM_REDUCE_STAGES, num_sgs * NUM_REDUCE_STAGES);

  const int64_t max_resident_wgs =
      std::max<int64_t>(1, device_max_work_items_per_tile(current_device_id()) / workgroup_size);
  const int64_t num_wgs = std::max<int64_t>(1, std::min<int64_t>(num_tokens, max_resident_wgs));

  queue.submit([&](sycl::handler& cgh) {
    sycl::local_accessor<float, 1> stage(sycl::range<1>(static_cast<size_t>(head_dim)), cgh);
    sycl::local_accessor<float, 1> stage_w(sycl::range<1>(static_cast<size_t>(head_dim)), cgh);

    FusedKNormRopeFlashMLAKernel<scalar_t, IdType, kVecSize> kernel{
        kv_ptr,
        kv_weight_ptr,
        freqs_cis_ptr,
        positions,
        out_loc,
        kvcache_ptr,
        kv_stride_batch,
        kPageBytes,
        page_size,
        page_bits,
        head_dim,
        rope_dim,
        static_cast<uint32_t>(num_tokens),
        eps,
        stage,
        stage_w};

    cgh.parallel_for(
        sycl::nd_range<1>(
            sycl::range<1>(static_cast<size_t>(num_wgs * workgroup_size)),
            sycl::range<1>(static_cast<size_t>(workgroup_size))),
        kernel);
  });
}

template <typename scalar_t, typename IdType>
void launchFusedKNormRopeFlashMLA(
    const scalar_t* kv_ptr,
    const scalar_t* kv_weight_ptr,
    const float* freqs_cis_ptr,
    const IdType* positions,
    const int32_t* out_loc,
    uint8_t* kvcache_ptr,
    int64_t kv_stride_batch,
    int64_t kPageBytes,
    int64_t page_size,
    int32_t page_bits,
    int64_t head_dim,
    int64_t rope_dim,
    int64_t num_tokens,
    float eps,
    int vec_size,
    sycl::queue& queue) {
  const auto dev_id = current_device_id();
  const int64_t required_slm_bytes = 2 * head_dim * static_cast<int64_t>(sizeof(float));
  const int64_t available_slm_bytes = device_local_mem_size(dev_id);
  TORCH_CHECK(
      required_slm_bytes <= available_slm_bytes,
      "fused_k_norm_rope_flashmla: head_dim=",
      head_dim,
      " requires ",
      required_slm_bytes,
      " bytes of SLM staging, but the device only provides ",
      available_slm_bytes,
      " bytes of local memory per work-group");

  dispatchFusedQKNormRopeVecSize<16>(vec_size, [&](auto vec_size_tag) {
    constexpr int64_t kVecSize = decltype(vec_size_tag)::value;
    launchFusedKNormRopeFlashMLAImpl<scalar_t, IdType, kVecSize>(
        kv_ptr,
        kv_weight_ptr,
        freqs_cis_ptr,
        positions,
        out_loc,
        kvcache_ptr,
        kv_stride_batch,
        kPageBytes,
        page_size,
        page_bits,
        head_dim,
        rope_dim,
        num_tokens,
        eps,
        queue);
  });
}

// ============================================================================
// V41 (528 B/token) variant of `fused_k_norm_rope_flashmla`. Mirrors the
// non-V4 branch of sglang's `fused_k_norm_rope_flashmla` CUDA kernel
// (deepseek_v4/main_norm_rope.cuh): rmsnorm with kv_weight in fp32, round to the
// input dtype, rotate the 64-dim tail (GPT-J pairs) and round again, then
// quantize all 512 dims with one ue8m0 scale per 32 values.
// One 16-lane sub-group per token, lane `l` owning elements [32 l, 32 l + 32).
// ============================================================================

constexpr uint32_t kV41TokensPerWorkGroup = 16;

template <typename scalar_t>
inline float roundToScalar(float x) {
  return static_cast<float>(static_cast<scalar_t>(x));
}

template <typename scalar_t, typename IdType>
struct FusedKNormRopeFlashMLAV41Kernel {
  const scalar_t* kv_ptr;
  const scalar_t* kv_weight_ptr;
  const float* freqs_cis_ptr;
  const IdType* positions;
  const int32_t* out_loc;
  uint8_t* kvcache_ptr;
  int64_t kv_stride_batch;
  int64_t page_bytes;
  int64_t page_size;
  int32_t page_bits;
  int64_t num_tokens;
  float eps;

  [[sycl::reqd_sub_group_size(flashmla::kSubGroupSize)]] void operator()(sycl::nd_item<1> item) const {
    using namespace flashmla;
    const auto sg = item.get_sub_group();
    const uint32_t lane = sg.get_local_linear_id();
    const int64_t token = static_cast<int64_t>(item.get_group(0)) * kV41TokensPerWorkGroup + sg.get_group_linear_id();
    if (token >= num_tokens) return;  // uniform across the sub-group
    const int64_t loc = out_loc[token];
    if (loc < 0) return;  // uniform across the sub-group

    const scalar_t* row = kv_ptr + token * kv_stride_batch + lane * kElemsPerLane;
    const scalar_t* weight = kv_weight_ptr + lane * kElemsPerLane;
    float v[kElemsPerLane];
    float sum_of_squares = 0.0f;
#pragma unroll
    for (uint32_t i = 0; i < kElemsPerLane; ++i) {
      v[i] = static_cast<float>(row[i]);
      sum_of_squares += v[i] * v[i];
    }
    sum_of_squares = sycl::reduce_over_group(sg, sum_of_squares, sycl::plus<float>());
    const float norm_factor = sycl::rsqrt(sum_of_squares / static_cast<float>(kHeadDim) + eps);
#pragma unroll
    for (uint32_t i = 0; i < kElemsPerLane; ++i) {
      v[i] = roundToScalar<scalar_t>(v[i] * norm_factor * static_cast<float>(weight[i]));
    }

    if (lane >= kRopeLaneBegin) {
      const int64_t position = static_cast<int64_t>(positions[token]);
      const float* freq = freqs_cis_ptr + position * kRopeDim + (lane - kRopeLaneBegin) * kElemsPerLane;
#pragma unroll
      for (uint32_t j = 0; j < kElemsPerLane; j += 2) {
        const float x_real = v[j];
        const float x_imag = v[j + 1];
        const float freq_real = freq[j];
        const float freq_imag = freq[j + 1];
        v[j] = roundToScalar<scalar_t>(x_real * freq_real - x_imag * freq_imag);
        v[j + 1] = roundToScalar<scalar_t>(x_real * freq_imag + x_imag * freq_real);
      }
    }

    store_lane_v41(kvcache_ptr + (loc >> page_bits) * page_bytes, page_size, loc & (page_size - 1), lane, v);
  }
};

template <typename scalar_t, typename IdType>
void launchFusedKNormRopeFlashMLAV41(
    const scalar_t* kv_ptr,
    const scalar_t* kv_weight_ptr,
    const float* freqs_cis_ptr,
    const IdType* positions,
    const int32_t* out_loc,
    uint8_t* kvcache_ptr,
    int64_t kv_stride_batch,
    int64_t page_bytes,
    int64_t page_size,
    int32_t page_bits,
    int64_t num_tokens,
    float eps,
    sycl::queue& queue) {
  const int64_t num_wgs = (num_tokens + kV41TokensPerWorkGroup - 1) / kV41TokensPerWorkGroup;
  const int64_t wg_size = kV41TokensPerWorkGroup * flashmla::kSubGroupSize;
  FusedKNormRopeFlashMLAV41Kernel<scalar_t, IdType> kernel{
      kv_ptr,
      kv_weight_ptr,
      freqs_cis_ptr,
      positions,
      out_loc,
      kvcache_ptr,
      kv_stride_batch,
      page_bytes,
      page_size,
      page_bits,
      num_tokens,
      eps};
  queue.submit([&](sycl::handler& cgh) {
    cgh.parallel_for(
        sycl::nd_range<1>(
            sycl::range<1>(static_cast<size_t>(num_wgs * wg_size)), sycl::range<1>(static_cast<size_t>(wg_size))),
        kernel);
  });
}

SGL_KERNEL_EXPORT void fused_k_norm_rope_flashmla(
    torch::Tensor& kv,
    torch::Tensor& kv_weight,
    torch::Tensor& freqs_cis,
    torch::Tensor& positions,
    torch::Tensor& out_loc,
    torch::Tensor& kvcache,
    double eps,
    int64_t page_size,
    std::string_view layout) {
  const bool is_v41 = layout == "v41";
  TORCH_CHECK(
      is_v41 || layout == "v4",
      "fused_k_norm_rope_flashmla: layout must be 'v4' or 'v41', got '",
      std::string(layout),
      "' (the fp4 and interleaved V4.1 layouts are not supported on XPU)");
  TORCH_CHECK(kv.dim() == 2, "kv must be 2D [num_tokens, head_dim]");
  const int64_t head_dim = kv.size(1);
  TORCH_CHECK(kv_weight.dim() == 1, "kv_weight must be 1D [head_dim]");
  TORCH_CHECK(
      kv_weight.size(0) == head_dim, "kv_weight size (", kv_weight.size(0), ") must match head_dim (", head_dim, ")");
  TORCH_CHECK(kv.scalar_type() == kv_weight.scalar_type(), "kv and kv_weight must have the same dtype");
  TORCH_CHECK(freqs_cis.scalar_type() == at::ScalarType::Float, "freqs_cis must be float32");
  TORCH_CHECK(freqs_cis.dim() == 2, "freqs_cis must be 2D [max_pos, rope_dim]");
  const int64_t rope_dim = freqs_cis.size(1);
  TORCH_CHECK(rope_dim % 2 == 0, "rope_dim must be even");
  TORCH_CHECK(rope_dim > 0 && rope_dim <= head_dim, "rope_dim must be in (0, head_dim]");
  TORCH_CHECK(positions.dim() == 1, "positions must be 1D [num_tokens]");
  TORCH_CHECK(out_loc.dim() == 1, "out_loc must be 1D [num_tokens]");
  TORCH_CHECK(out_loc.scalar_type() == at::ScalarType::Int, "out_loc must be int32");
  TORCH_CHECK(kvcache.dim() == 2, "kvcache must be 2D [npages, kPageBytes]");
  TORCH_CHECK(kvcache.scalar_type() == at::ScalarType::Byte, "kvcache must be uint8");

  CHECK_DEVICE(kv);
  TORCH_CHECK(kv.stride(-1) == 1, "kv must be contiguous in its last dimension (head_dim)");
  CHECK_DEVICE(kv_weight);
  CHECK_CONTIGUOUS(kv_weight);
  CHECK_DEVICE(freqs_cis);
  CHECK_CONTIGUOUS(freqs_cis);
  CHECK_DEVICE(positions);
  CHECK_CONTIGUOUS(positions);
  CHECK_DEVICE(out_loc);
  CHECK_CONTIGUOUS(out_loc);
  CHECK_DEVICE(kvcache);
  TORCH_CHECK(kvcache.stride(-1) == 1, "kvcache must be contiguous in its last dimension");
  for (const at::Tensor* t : {&kv_weight, &freqs_cis, &positions, &out_loc, &kvcache}) {
    TORCH_CHECK(t->device() == kv.device(), "all fused_k_norm_rope_flashmla tensors must be on the same device");
  }
  // The kernels are submitted to the current device's queue.
  const c10::DeviceGuard device_guard(kv.device());

  const int64_t num_tokens = kv.size(0);
  TORCH_CHECK(positions.size(0) == num_tokens, "positions size must match kv token count");
  TORCH_CHECK(out_loc.size(0) == num_tokens, "out_loc size must match kv token count");

  TORCH_CHECK(page_size > 0 && (page_size & (page_size - 1)) == 0, "page_size must be a power of 2, got ", page_size);

  int32_t page_bits = 0;
  while ((1LL << page_bits) < page_size) {
    page_bits++;
  }

  if (is_v41) {
    TORCH_CHECK(
        head_dim == flashmla::kHeadDim && rope_dim == flashmla::kRopeDim,
        "the v41 layout needs head_dim 512 and rope_dim 64, got ",
        head_dim,
        " and ",
        rope_dim);
    const int64_t page_bytes = kvcache.stride(0);
    TORCH_CHECK(
        page_bytes == flashmla::page_bytes(true, page_size),
        "kvcache stride(0) must be ",
        flashmla::page_bytes(true, page_size),
        " bytes for the v41 layout and page_size ",
        page_size,
        ", got ",
        page_bytes);
    TORCH_CHECK(
        kvcache.size(1) >= page_bytes,
        "kvcache rows must hold a ",
        page_bytes,
        "-byte page, got ",
        kvcache.size(1),
        " bytes");
    // The data rows are written in 32-byte packs.
    TORCH_CHECK(reinterpret_cast<uintptr_t>(kvcache.data_ptr()) % 32 == 0, "kvcache must be 32-byte aligned");
    if (num_tokens == 0) return;
    auto queue = get_current_queue();
    dispatchFusedQKNormRopeScalarType<false>(kv.scalar_type(), "fused_k_norm_rope_flashmla", [&](auto scalar_tag) {
      using scalar_t = typename decltype(scalar_tag)::type;
      dispatchFusedQKNormRopePositionsType(positions.scalar_type(), "fused_k_norm_rope_flashmla", [&](auto id_tag) {
        using IdType = typename decltype(id_tag)::type;
        launchFusedKNormRopeFlashMLAV41<scalar_t, IdType>(
            static_cast<const scalar_t*>(kv.data_ptr()),
            static_cast<const scalar_t*>(kv_weight.data_ptr()),
            static_cast<const float*>(freqs_cis.data_ptr()),
            static_cast<const IdType*>(positions.data_ptr()),
            static_cast<const int32_t*>(out_loc.data_ptr()),
            static_cast<uint8_t*>(kvcache.data_ptr()),
            kv.stride(0),
            page_bytes,
            page_size,
            page_bits,
            num_tokens,
            static_cast<float>(eps),
            queue);
      });
    });
    return;
  }

  const int64_t kPageBytes = kvcache.stride(0);
  const int64_t nope_dim = head_dim - rope_dim;
  const int64_t value_bytes = nope_dim + rope_dim * 2;
  const int64_t scale_slot_bytes = divUp<int64_t>(divUp<int64_t>(nope_dim, kElementsPerScaleChunk), 8) * 8;
  const int64_t min_page_bytes = page_size * (value_bytes + scale_slot_bytes);
  TORCH_CHECK(
      kPageBytes >= min_page_bytes,
      "kvcache stride(0) (",
      kPageBytes,
      ") must be at least page_size * ",
      value_bytes + scale_slot_bytes,
      " (",
      min_page_bytes,
      ")");

  if (num_tokens == 0) return;

  const int64_t kv_stride_batch = kv.stride(0);
  auto queue = get_current_queue();

#if defined(CUTLASS_SYCL_PROFILING_ENABLED)
  SGL_KERNEL_PERF_BEGIN(perf, "fused_k_norm_rope_flashmla", queue);
#endif

  dispatchFusedQKNormRopeScalarType<false>(kv.scalar_type(), "fused_k_norm_rope_flashmla", [&](auto scalar_tag) {
    using scalar_t = typename decltype(scalar_tag)::type;
    dispatchFusedQKNormRopePositionsType(positions.scalar_type(), "fused_k_norm_rope_flashmla", [&](auto id_tag) {
      using IdType = typename decltype(id_tag)::type;

      const scalar_t* kv_ptr = static_cast<const scalar_t*>(kv.data_ptr());
      const scalar_t* kv_weight_ptr = static_cast<const scalar_t*>(kv_weight.data_ptr());
      const float* freqs_ptr = static_cast<const float*>(freqs_cis.data_ptr());
      const IdType* pos_ptr = static_cast<const IdType*>(positions.data_ptr());
      const int32_t* out_loc_ptr = static_cast<const int32_t*>(out_loc.data_ptr());
      uint8_t* kvcache_ptr = static_cast<uint8_t*>(kvcache.data_ptr());

      const int vec_size = get_vec_size<scalar_t>({kv, kv_weight});
      launchFusedKNormRopeFlashMLA<scalar_t, IdType>(
          kv_ptr,
          kv_weight_ptr,
          freqs_ptr,
          pos_ptr,
          out_loc_ptr,
          kvcache_ptr,
          kv_stride_batch,
          kPageBytes,
          page_size,
          page_bits,
          head_dim,
          rope_dim,
          num_tokens,
          static_cast<float>(eps),
          vec_size,
          queue);
    });
  });

#if defined(CUTLASS_SYCL_PROFILING_ENABLED)
  // K norm+rope + fp8 store into paged cache. Norm ~4 flops per head_dim, rope ~4 per rope_dim,
  // plus fp8 quant for nope lane values (~2 flops per elem).
  const double flops =
      static_cast<double>(num_tokens) *
      (4.0 * static_cast<double>(head_dim) + 4.0 * static_cast<double>(rope_dim) + 2.0 * static_cast<double>(nope_dim));
  const double kv_elem = static_cast<double>(kv.element_size());
  const double freqs_elem = static_cast<double>(freqs_cis.element_size());
  // Read kv, read kv_weight, read freqs, write kvcache page slice (value_bytes+scale_bytes per token).
  const double bytes = static_cast<double>(num_tokens) * static_cast<double>(head_dim) * kv_elem +
                       static_cast<double>(head_dim) * kv_elem +
                       static_cast<double>(num_tokens) * static_cast<double>(rope_dim) * freqs_elem +
                       static_cast<double>(num_tokens) * static_cast<double>(value_bytes + scale_slot_bytes);
  SGL_KERNEL_PERF_END(perf, bytes, flops);
#endif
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
  // fp16 needs a fold-proof per-op rounding and fp32's summation order is unverified
  TORCH_CHECK(
      !round_norm_before_rope || q.scalar_type() == at::ScalarType::BFloat16,
      "round_norm_before_rope supports bfloat16 only, got ",
      q.scalar_type());

  CHECK_DEVICE(q);
  // Only the last dimension (head_dim) needs to be contiguous; q/k may be
  // views sliced out of a larger packed buffer (e.g. per-head strides that
  // don't equal head_dim), so full tensor contiguity is not required. Token
  // and head strides are read directly below instead of being assumed.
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

  auto queue = get_current_queue();

#if defined(CUTLASS_SYCL_PROFILING_ENABLED)
  SGL_KERNEL_PERF_BEGIN(perf, "fused_inplace_qknorm_rope", queue);
#endif

  dispatchFusedQKNormRopeScalarType<false>(q_view.scalar_type(), "fused_inplace_qknorm_rope", [&](auto scalar_tag) {
    using scalar_t = typename decltype(scalar_tag)::type;
    dispatchFusedQKNormRopeCacheType(cos_sin_cache.scalar_type(), "fused_inplace_qknorm_rope", [&](auto cache_tag) {
      using cache_t = typename decltype(cache_tag)::type;
      dispatchFusedQKNormRopePositionsType(positions.scalar_type(), "fused_inplace_qknorm_rope", [&](auto id_tag) {
        using IdType = typename decltype(id_tag)::type;
        dispatchFusedQKNormRopeHeadDim(head_dim, "fused_inplace_qknorm_rope", [&](auto head_dim_tag) {
          constexpr int64_t kHeadDimConst = decltype(head_dim_tag)::value;
          constexpr int64_t kElemsPerThread = kHeadDimConst / NUM_REDUCE_STAGES;
          constexpr int max_vec = std::gcd(max_vec_size<scalar_t>(), static_cast<int>(kElemsPerThread));
          const int vec_size = get_vec_size(max_vec, {q_view, k_view, q_weight, k_weight});
          if (is_neox) {
            launchFusedQKNormRopeCacheImpl<kHeadDimConst, true, scalar_t, cache_t, IdType>(
                static_cast<scalar_t*>(q_view.data_ptr()),
                static_cast<scalar_t*>(k_view.data_ptr()),
                static_cast<const scalar_t*>(q_weight.data_ptr()),
                static_cast<const scalar_t*>(k_weight.data_ptr()),
                static_cast<const cache_t*>(cos_sin_cache.data_ptr()),
                static_cast<const IdType*>(positions.data_ptr()),
                q_view.stride(0),
                k_view.stride(0),
                q_head_stride,
                k_head_stride,
                num_tokens,
                num_qo_heads,
                num_kv_heads,
                rope_dim,
                static_cast<float>(eps),
                vec_size,
                round_norm_before_rope,
                queue);
          } else {
            launchFusedQKNormRopeCacheImpl<kHeadDimConst, false, scalar_t, cache_t, IdType>(
                static_cast<scalar_t*>(q_view.data_ptr()),
                static_cast<scalar_t*>(k_view.data_ptr()),
                static_cast<const scalar_t*>(q_weight.data_ptr()),
                static_cast<const scalar_t*>(k_weight.data_ptr()),
                static_cast<const cache_t*>(cos_sin_cache.data_ptr()),
                static_cast<const IdType*>(positions.data_ptr()),
                q_view.stride(0),
                k_view.stride(0),
                q_head_stride,
                k_head_stride,
                num_tokens,
                num_qo_heads,
                num_kv_heads,
                rope_dim,
                static_cast<float>(eps),
                vec_size,
                round_norm_before_rope,
                queue);
          }
        });
      });
    });
  });

#if defined(CUTLASS_SYCL_PROFILING_ENABLED)
  const double qk_heads = static_cast<double>(num_qo_heads) + static_cast<double>(num_kv_heads);
  const double flops = static_cast<double>(num_tokens) * qk_heads *
                       (4.0 * static_cast<double>(head_dim) + 4.0 * static_cast<double>(rope_dim));
  const double q_elem = static_cast<double>(q_view.element_size());
  const double w_elem = static_cast<double>(q_weight.element_size());
  const double cs_elem = static_cast<double>(cos_sin_cache.element_size());
  const double bytes = 2.0 * static_cast<double>(num_tokens) * qk_heads * static_cast<double>(head_dim) * q_elem +
                       2.0 * static_cast<double>(head_dim) * w_elem +
                       static_cast<double>(num_tokens) * static_cast<double>(rope_dim) * cs_elem;
  SGL_KERNEL_PERF_END(perf, bytes, flops);
#endif
}

}  // namespace at::native::xpu
