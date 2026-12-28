// SPDX-License-Identifier: Apache-2.0
//
// DeepSeek-V4 FlashMLA paged K cache layouts and the row writer shared by
// `fused_store_cache_flashmla` and `fused_k_norm_rope_flashmla`.
//
//   V4   584 B/token: 448 e4m3 + 64 bf16 data, 7 ue8m0 scales + 1 pad (one per 64
//        values). Page = [P x 576 data][P x 8 scale], padded to a multiple of 576.
//   V41  528 B/token: 512 e4m3 data, 16 ue8m0 scales (one per 32 values).
//        Page = [P x 512 data][P x 16 scale], padded to a multiple of 512.
//
// A 512-wide token is held by one 16-lane sub-group, lane `l` owning elements
// [32 l, 32 l + 32), so for V41 every lane holds exactly one scale tile.

#pragma once

#include <cstdint>
#include <sycl/sycl.hpp>

#include "QuantUtils.h"

namespace at::native::xpu::flashmla {

constexpr int64_t kHeadDim = 512;
constexpr int64_t kRopeDim = 64;
constexpr uint32_t kSubGroupSize = 16;
constexpr uint32_t kElemsPerLane = kHeadDim / kSubGroupSize;                // 32
constexpr uint32_t kRopeLaneBegin = (kHeadDim - kRopeDim) / kElemsPerLane;  // 14

constexpr int64_t kV4DataBytes = 576;
constexpr int64_t kV4ScaleBytes = 8;
constexpr int64_t kV41DataBytes = 512;
constexpr int64_t kV41ScaleBytes = 16;

// Bytes of one page: `page_size` tokens, padded up to the reader's row stride (the data bytes).
inline int64_t page_bytes(bool v41, int64_t page_size) {
  const int64_t data = v41 ? kV41DataBytes : kV4DataBytes;
  const int64_t per_token = data + (v41 ? kV41ScaleBytes : kV4ScaleBytes);
  return (page_size * per_token + data - 1) / data * data;
}

using Pack32B = sycl::vec<uint32_t, 8>;

// Quantize 32 values to e4m3 (round to nearest even) and write them as one 32-byte
// store (`dst` 32-byte aligned).
inline void store_e4m3_x32(uint8_t* dst, const float (&v)[kElemsPerLane], float inv_scale) {
  Pack32B out;
#pragma unroll
  for (uint32_t w = 0; w < 8; ++w) {
    uint32_t word = 0;
#pragma unroll
    for (uint32_t b = 0; b < 4; ++b) {
      word |= static_cast<uint32_t>(castToFp8E4M3RN(v[4 * w + b] * inv_scale)) << (8 * b);
    }
    out[w] = word;
  }
  *reinterpret_cast<Pack32B*>(dst) = out;
}

inline float lane_amax(const float (&v)[kElemsPerLane]) {
  float amax = 0.0f;
#pragma unroll
  for (uint32_t i = 0; i < kElemsPerLane; ++i) {
    amax = sycl::fmax(amax, sycl::fabs(v[i]));
  }
  return amax;
}

// Store lane `lane`'s 32 values of token `slot` into a V41 page: ue8m0 scale
// 2^ceil(log2(max(amax, 1e-4) / 448)) and e4m3(x / scale) data.
// The quantization tile amax is required to be finite and non-negative;
// individual data values may be negative. NaN and Inf are not handled.

inline void
store_lane_v41(uint8_t* page_ptr, int64_t page_size, int64_t slot, uint32_t lane, const float (&v)[kElemsPerLane]) {
  const int32_t e = castToUE8M0DivFp8E4M3Max(sycl::fmax(lane_amax(v), 1e-4f));
  store_e4m3_x32(page_ptr + slot * kV41DataBytes + lane * kElemsPerLane, v, invScaleUE8M0(static_cast<uint8_t>(e)));
  page_ptr[page_size * kV41DataBytes + slot * kV41ScaleBytes + lane] = static_cast<uint8_t>(e);
}

}  // namespace at::native::xpu::flashmla
