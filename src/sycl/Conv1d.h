/* Copyright 2025 SGLang Team. All Rights Reserved.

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

#include <cstdint>
#include <sycl/sycl.hpp>

#include "sgl_kernel/aligned_vec.h"

namespace sgl::conv1d {

constexpr int kSubGroupSize = 32;
constexpr int kFastWidth = 4;
constexpr int kFastHist = kFastWidth - 1;

// Fast FP32 sigmoid and SiLU using native hardware exp2 (single Xe EM instruction).
inline float fast_sigmoid(float x) {
  return 1.0f / (1.0f + sycl::native::exp2(-x * 1.4426950408889634f));
}

inline float fast_silu(float x) {
  return x * fast_sigmoid(x);
}

struct FastSiLU {
  inline float operator()(float x) const {
    return fast_silu(x);
  }
};

// Load kVecSize channels of contiguous [dim, 4] weights into 4 aligned_vec<T, kVecSize> tap vectors.
template <typename T, int kVecSize>
inline void load_weights_k4(const T* w_ptr, int64_t ch, aligned_vec<T, kVecSize> (&wt)[kFastWidth]) {
#pragma unroll
  for (int e = 0; e < kVecSize; ++e) {
    auto cw = aligned_vec<T, kFastWidth>::load(w_ptr + (ch + e) * kFastWidth);
#pragma unroll
    for (int w = 0; w < kFastWidth; ++w) {
      wt[w][e] = cw[w];
    }
  }
}

template <typename T, int kVecSize>
inline aligned_vec<float, kVecSize> load_bias_f32(const T* bias_ptr, int64_t ch) {
  if (bias_ptr != nullptr) {
    return aligned_vec<T, kVecSize>::load(bias_ptr + ch).template cast<float>();
  }
  return aligned_vec<float, kVecSize>::zero();
}

// Compute one SIMD step of K == 4 causal conv1d in FP32 (+ optional SiLU) and advance
// the 3-tap sliding window h[0..2]. Returns FP32 outputs so fused callers (e.g. GDN
// Q/K L2-norm) can normalize directly in FP32 registers before casting back to T.
template <typename T, int kVecSize>
inline aligned_vec<float, kVecSize> conv1d_step_k4(
    aligned_vec<T, kVecSize> (&h)[kFastHist],
    const aligned_vec<T, kVecSize>& cur,
    const aligned_vec<T, kVecSize> (&wt)[kFastWidth],
    const aligned_vec<float, kVecSize>& b_val,
    bool silu_activation) {
  using fVec = aligned_vec<float, kVecSize>;
  fVec acc = b_val;
#pragma unroll
  for (int w = 0; w < kFastHist; ++w) {
    acc = fVec::fma(h[w].template cast<float>(), wt[w].template cast<float>(), acc);
  }
  acc = fVec::fma(cur.template cast<float>(), wt[kFastHist].template cast<float>(), acc);
  if (silu_activation) {
    acc = acc.apply(FastSiLU{});
  }
  h[0] = h[1];
  h[1] = h[2];
  h[2] = cur;
  return acc;
}

// Scalar runtime-width (2..4) causal conv1d step in FP32 (+ optional SiLU) with window shift.
template <typename T>
inline float conv1d_step_scalar(T (&h)[3], T cur, const float (&wt)[4], float b_val, int width, bool silu_activation) {
  const int hist_len = width - 1;
  float acc = b_val;
  for (int w = 0; w < hist_len; ++w) {
    acc += static_cast<float>(h[w]) * wt[w];
  }
  acc += static_cast<float>(cur) * wt[hist_len];
  if (silu_activation) {
    acc = fast_silu(acc);
  }
  for (int w = 0; w < hist_len - 1; ++w) {
    h[w] = h[w + 1];
  }
  h[hist_len - 1] = cur;
  return acc;
}

}  // namespace sgl::conv1d
