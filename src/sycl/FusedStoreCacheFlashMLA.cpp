// SPDX-License-Identifier: Apache-2.0
//
// DeepSeek-V4 FlashMLA paged K cache store (`fused_store_cache_flashmla`).
//
// Quantizes already normed and rotated rows `input [num_tokens, 512]` into a paged
// FlashMLA cache at `indices`, byte for byte as sglang's
// `kernels/jit/csrc/deepseek_v4/store.cuh` (`FusedStoreCacheFlashMLAKernel::run`).
// Layouts are described in FlashMLAKVCache.h:
//   V4   scale = ue8m0_ceil(max(amax, 1e-4) / 448) per 64 NoPE values, RoPE kept bf16.
//   V41  scale = 2^ceil(log2(max(amax / 448, 1e-4))) per 32 values, all 512 dims fp8
//        (sglang `torch_quant.quantize_k_cache_v41`).
//
// One 16-lane sub-group stores one token; lane `l` owns elements [32 l, 32 l + 32).
// For V41 that is exactly one scale tile, for V4 two lanes share a 64-wide tile and
// lanes 14/15 copy the bf16 RoPE tail.

#include <ATen/ATen.h>
#include <c10/core/DeviceGuard.h>
#include <c10/xpu/XPUStream.h>
#include <torch/all.h>

#include <cstdint>
#include <string_view>
#include <sycl/sycl.hpp>

#include "Device.h"
#include "FlashMLAKVCache.h"
#include "SGLKernelPerf.h"
#include "SYCLHelpers.h"
#include "Utils.h"
#include "sgl_kernel/aligned_vec.h"
#include "sgl_kernel_export.h"

namespace at::native::xpu {

namespace {

using namespace flashmla;

constexpr uint32_t kTokensPerWorkGroup = 16;

enum class StoreLayout : int32_t { V4 = 0, V41 = 1 };

constexpr int64_t kV4NopeLanes = (kHeadDim - kRopeDim) / kElemsPerLane;  // 14

inline uint32_t bf16_bits(float x) {
  return sycl::bit_cast<uint16_t>(static_cast<sycl::ext::oneapi::bfloat16>(x));
}

// Round 32 values to bf16 and write them as two 32-byte stores (`dst` 32-byte aligned).
inline void store_bf16_x32(uint8_t* dst, const float (&v)[kElemsPerLane]) {
#pragma unroll
  for (uint32_t half = 0; half < 2; ++half) {
    Pack32B out;
#pragma unroll
    for (uint32_t w = 0; w < 8; ++w) {
      const uint32_t i = 16 * half + 2 * w;
      out[w] = bf16_bits(v[i]) | (bf16_bits(v[i + 1]) << 16);
    }
    *reinterpret_cast<Pack32B*>(dst + 32 * half) = out;
  }
}

// kVec elements per input load: 16 bytes when the rows allow it, else 1.
template <typename scalar_t, typename index_t, StoreLayout kLayout, int kVec>
struct FusedStoreCacheFlashMLAKernel {
  static_assert(kElemsPerLane % kVec == 0);
  using LoadT = aligned_vec<scalar_t, kVec>;

  const scalar_t* input;
  uint8_t* cache;
  const index_t* indices;
  int64_t input_row_stride;
  int64_t num_tokens;
  int64_t num_pages;
  int64_t page_bytes;
  int64_t page_size;
  int32_t page_bits;

  [[sycl::reqd_sub_group_size(kSubGroupSize)]] void operator()(sycl::nd_item<1> item) const {
    const auto sg = item.get_sub_group();
    const uint32_t lane = sg.get_local_linear_id();
    const int64_t token = static_cast<int64_t>(item.get_group(0)) * kTokensPerWorkGroup + sg.get_group_linear_id();
    if (token >= num_tokens) return;  // uniform across the sub-group

    const int64_t index = static_cast<int64_t>(indices[token]);
    const int64_t page = index >> page_bits;
    // Skipped slots, and indices past the cache: uniform across the sub-group.
    if (index < 0 || page >= num_pages) return;
    const int64_t slot = index & (page_size - 1);
    uint8_t* page_ptr = cache + page * page_bytes;

    const auto* row = reinterpret_cast<const LoadT*>(input + token * input_row_stride + lane * kElemsPerLane);
    float v[kElemsPerLane];
#pragma unroll
    for (uint32_t c = 0; c < kElemsPerLane / kVec; ++c) {
      const LoadT chunk = row[c];
#pragma unroll
      for (int i = 0; i < kVec; ++i) {
        v[c * kVec + i] = static_cast<float>(chunk[i]);
      }
    }
    if constexpr (kLayout == StoreLayout::V41) {
      store_lane_v41(page_ptr, page_size, slot, lane, v);
    } else {
      // Two lanes share a 64-wide NoPE tile; every lane joins the shuffle.
      float amax = lane_amax(v);
      amax = sycl::fmax(amax, sycl::permute_group_by_xor(sg, amax, 1));
      uint8_t* data = page_ptr + slot * kV4DataBytes;
      if (lane < kV4NopeLanes) {
        // The 1e-4 floor applies to amax before the division, as in the CUDA kernel.
        const int32_t e = castToUE8M0DivFp8E4M3Max(sycl::fmax(amax, 1e-4f));
        store_e4m3_x32(data + lane * kElemsPerLane, v, invScaleUE8M0(static_cast<uint8_t>(e)));
        if ((lane & 1u) == 0) {
          uint8_t* scale = page_ptr + page_size * kV4DataBytes + slot * kV4ScaleBytes;
          scale[lane / 2] = static_cast<uint8_t>(e);  // the 8th (pad) byte is left untouched
        }
      } else {
        // RoPE tail stays bf16: 32 values = 64 bytes per lane.
        store_bf16_x32(data + 448 + (lane - kV4NopeLanes) * 64, v);
      }
    }
  }
};

template <typename scalar_t, typename index_t, StoreLayout kLayout, int kVec>
void launch_store_vec(
    const at::Tensor& input,
    at::Tensor& cache,
    const at::Tensor& indices,
    int64_t page_bytes,
    int64_t page_size,
    int32_t page_bits) {
  const int64_t num_tokens = input.size(0);
  const int64_t num_groups = (num_tokens + kTokensPerWorkGroup - 1) / kTokensPerWorkGroup;
  const int64_t wg_size = kTokensPerWorkGroup * kSubGroupSize;
  FusedStoreCacheFlashMLAKernel<scalar_t, index_t, kLayout, kVec> kernel{
      .input = reinterpret_cast<const scalar_t*>(input.data_ptr()),
      .cache = reinterpret_cast<uint8_t*>(cache.data_ptr()),
      .indices = indices.data_ptr<index_t>(),
      .input_row_stride = input.stride(0),
      .num_tokens = num_tokens,
      .num_pages = cache.size(0),
      .page_bytes = page_bytes,
      .page_size = page_size,
      .page_bits = page_bits,
  };
  auto queue = get_current_queue();
  sycl_kernel_submit(
      sycl::range<1>(static_cast<size_t>(num_groups * wg_size)),
      sycl::range<1>(static_cast<size_t>(wg_size)),
      queue,
      kernel);
}

template <typename scalar_t, typename index_t, StoreLayout kLayout>
void launch_store(
    const at::Tensor& input,
    at::Tensor& cache,
    const at::Tensor& indices,
    int64_t page_bytes,
    int64_t page_size,
    int32_t page_bits) {
  // Each lane reads 32 contiguous values; use 16-byte loads when every row start is
  // 16-byte aligned (the lane offset, 32 values, always is).
  constexpr int kVec = 16 / sizeof(scalar_t);
  const bool vec_aligned = reinterpret_cast<uintptr_t>(input.data_ptr()) % 16 == 0 &&
                           (input.stride(0) * static_cast<int64_t>(sizeof(scalar_t))) % 16 == 0;
  if (vec_aligned) {
    launch_store_vec<scalar_t, index_t, kLayout, kVec>(input, cache, indices, page_bytes, page_size, page_bits);
  } else {
    launch_store_vec<scalar_t, index_t, kLayout, 1>(input, cache, indices, page_bytes, page_size, page_bits);
  }
}

template <typename scalar_t, StoreLayout kLayout>
void dispatch_index(
    const at::Tensor& input,
    at::Tensor& cache,
    const at::Tensor& indices,
    int64_t page_bytes,
    int64_t page_size,
    int32_t page_bits) {
  if (indices.scalar_type() == at::kInt) {
    launch_store<scalar_t, int32_t, kLayout>(input, cache, indices, page_bytes, page_size, page_bits);
  } else {
    launch_store<scalar_t, int64_t, kLayout>(input, cache, indices, page_bytes, page_size, page_bits);
  }
}

template <StoreLayout kLayout>
void dispatch_dtype(
    const at::Tensor& input,
    at::Tensor& cache,
    const at::Tensor& indices,
    int64_t page_bytes,
    int64_t page_size,
    int32_t page_bits) {
  switch (input.scalar_type()) {
    case at::kBFloat16:
      dispatch_index<sycl::ext::oneapi::bfloat16, kLayout>(input, cache, indices, page_bytes, page_size, page_bits);
      break;
    case at::kHalf:
      dispatch_index<sycl::half, kLayout>(input, cache, indices, page_bytes, page_size, page_bits);
      break;
    case at::kFloat:
      dispatch_index<float, kLayout>(input, cache, indices, page_bytes, page_size, page_bits);
      break;
    default:
      TORCH_CHECK(false, "fused_store_cache_flashmla: input must be bf16, fp16 or fp32, got ", input.scalar_type());
  }
}

}  // namespace

SGL_KERNEL_EXPORT void fused_store_cache_flashmla(
    const at::Tensor& input, at::Tensor& cache, const at::Tensor& indices, int64_t page_size, std::string_view layout) {
  StoreLayout store_layout;
  if (layout == "v4") {
    store_layout = StoreLayout::V4;
  } else if (layout == "v41") {
    store_layout = StoreLayout::V41;
  } else {
    TORCH_CHECK(
        false,
        "fused_store_cache_flashmla: layout must be 'v4' or 'v41', got '",
        std::string(layout),
        "' (the fp4 and interleaved V4.1 layouts are not supported on XPU)");
  }

  CHECK_DEVICE(input);
  CHECK_DEVICE(cache);
  CHECK_DEVICE(indices);
  TORCH_CHECK(
      cache.device() == input.device() && indices.device() == input.device(),
      "input, cache and indices must be on the same device");
  // The kernel is submitted to the current device's queue.
  const c10::DeviceGuard device_guard(input.device());
  TORCH_CHECK(input.dim() == 2 && input.size(1) == kHeadDim, "input must be [num_tokens, 512], got ", input.sizes());
  TORCH_CHECK(input.stride(1) == 1, "input must be contiguous in its last dimension");
  TORCH_CHECK(indices.dim() == 1 && indices.size(0) == input.size(0), "indices must be [num_tokens]");
  TORCH_CHECK(
      indices.scalar_type() == at::kInt || indices.scalar_type() == at::kLong, "indices must be int32 or int64");
  TORCH_CHECK(indices.is_contiguous(), "indices must be contiguous");
  TORCH_CHECK(page_size > 0 && (page_size & (page_size - 1)) == 0, "page_size must be a power of 2, got ", page_size);

  const int64_t page_bytes = flashmla::page_bytes(store_layout == StoreLayout::V41, page_size);
  TORCH_CHECK(cache.element_size() == 1, "cache must be a byte tensor (uint8 / int8 / fp8), got ", cache.scalar_type());
  TORCH_CHECK(cache.dim() == 2 && cache.stride(1) == 1, "cache must be [num_pages, page_bytes] and row-contiguous");
  TORCH_CHECK(
      cache.stride(0) == page_bytes && cache.size(1) >= page_bytes,
      "cache page stride must be ",
      page_bytes,
      " bytes for layout '",
      std::string(layout),
      "' and page_size ",
      page_size,
      ", got stride ",
      cache.stride(0));
  // The data rows are written in 32-byte packs.
  TORCH_CHECK(reinterpret_cast<uintptr_t>(cache.data_ptr()) % 32 == 0, "cache must be 32-byte aligned");
  const int64_t num_tokens = input.size(0);
  if (num_tokens == 0) return;

  int32_t page_bits = 0;
  while ((int64_t{1} << page_bits) < page_size) {
    ++page_bits;
  }

#if defined(CUTLASS_SYCL_PROFILING_ENABLED)
  const double bytes = static_cast<double>(num_tokens) * (kHeadDim * input.element_size() + indices.element_size() +
                                                          (store_layout == StoreLayout::V4 ? 584.0 : 528.0));
  auto profiling_queue = get_current_queue();
  SGL_KERNEL_PERF_SCOPE("fused_store_cache_flashmla", profiling_queue, bytes, 0.0);
#endif

  if (store_layout == StoreLayout::V4) {
    dispatch_dtype<StoreLayout::V4>(input, cache, indices, page_bytes, page_size, page_bits);
  } else {
    dispatch_dtype<StoreLayout::V41>(input, cache, indices, page_bytes, page_size, page_bits);
  }
}

}  // namespace at::native::xpu
