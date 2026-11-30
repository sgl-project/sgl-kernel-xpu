/* Copyright 2026 SGLang Team. All Rights Reserved.
 * SPDX-License-Identifier: Apache-2.0
 * Single-row (M = 1) GEMVs on the prepared GGUF weights of gguf_formats.hpp,
 * either [N, K] or split-K slices stored as [S, N, K/S]. One subgroup owns one
 * output column; each lane covers 32 values per step. Decode is weight-bandwidth
 * bound and this streams the weights near peak bandwidth, where the grouped GEMM
 * would waste most of its M = 8 DPAS tile.
 */
#include <ATen/ATen.h>
#include <c10/core/DeviceGuard.h>
#include <c10/xpu/XPUStream.h>
#include <torch/all.h>

#include <cute/tensor.hpp>
#include <sycl/sycl.hpp>

#include "sgl_kernel_export.h"
#include "sycl/kernels/moe/xe20/gguf/gguf_formats.hpp"

namespace {
constexpr int kSubgroup = 32;
constexpr int kFragment = 32;
constexpr int kColumns = 4;

enum class Format { kQ8_0, kQ4K, kQ5K, kQ6K };

inline float half_bits(uint16_t bits) {
  return float(sycl::bit_cast<sycl::half>(bits));
}

// Plane pointers; per row of a slice the planes hold slice_k / div elements.
struct Planes {
  const uint8_t* weights;
  const uint8_t* p0;
  const uint8_t* p1;
  const uint8_t* p2;
};

// The dot product of one lane's 32 values, starting at `local` (a multiple of
// 32) along `row` of a slice of slice_k values, with its activations x.
template <Format F>
__attribute__((always_inline)) inline float
lane_dot(const Planes& planes, int64_t row, int slice_k, int local, const float (&x)[kFragment]) {
  using namespace cute;
  if constexpr (F == Format::kQ8_0) {
    auto codes = make_tensor<int8_t>(make_layout(Int<kFragment>{}));
    copy(
        AutoVectorizingCopy{},
        make_tensor(
            make_gmem_ptr(reinterpret_cast<const int8_t*>(planes.weights) + row * slice_k + local),
            make_layout(Int<kFragment>{})),
        codes);
    const float scale = float(reinterpret_cast<const sycl::half*>(planes.p0)[row * (slice_k / 32) + local / 32]);
    float dot = 0;
    CUTE_UNROLL
    for (int j = 0; j < kFragment; ++j)
      dot = sycl::fma(x[j], float(codes(j)), dot);
    return dot * scale;
  } else {
    auto packed = make_tensor<uint8_t>(make_layout(Int<kFragment / 2>{}));
    copy(
        AutoVectorizingCopy{},
        make_tensor(make_gmem_ptr(planes.weights + row * (slice_k / 2) + local / 2), make_layout(Int<kFragment / 2>{})),
        packed);
    const int64_t block = row * (slice_k / 256) + local / 256;  // block index within the slice's plane
    const int group = local % 256 / 32;
    if constexpr (F == Format::kQ6K) {
      const uint32_t* high = reinterpret_cast<const uint32_t*>(planes.p1) + block * 16 + group;
      const uint32_t high_word[2] = {high[0], high[8]};  // parity 0, 1
      const int8_t* sc = reinterpret_cast<const int8_t*>(planes.p0) + block * 16 + group * 2;
      const float d = float(reinterpret_cast<const sycl::half*>(planes.p2)[block]);
      float dot[2] = {0, 0};
      CUTE_UNROLL
      for (int j = 0; j < kFragment; ++j) {
        const int q = ((packed(j / 2) >> (4 * (j & 1))) & 15) | (((high_word[j & 1] >> (2 * (j >> 1))) & 3) << 4);
        dot[j / 16] = sycl::fma(x[j], float(q - 32), dot[j / 16]);
      }
      return d * (float(sc[0]) * dot[0] + float(sc[1]) * dot[1]);
    } else {
      // Q4_K / Q5_K: the group's scale and minimum from the 16-byte block header.
      const sycl::vec<uint32_t, 4> header = *reinterpret_cast<const sycl::vec<uint32_t, 4>*>(planes.p0 + block * 16);
      uint32_t scale_code, min_code;
      moe_w4a16::gguf::kquant_scale_min(header[1], header[2], header[3], group, scale_code, min_code);
      const float scale = half_bits(uint16_t(header[0] & 0xffff)) * float(scale_code);
      const float minimum = half_bits(uint16_t(header[0] >> 16)) * float(min_code);
      uint32_t high_word[2] = {0, 0};
      if constexpr (F == Format::kQ5K) {
        const uint16_t* high = reinterpret_cast<const uint16_t*>(planes.p1) + block * 16 + group;
        high_word[0] = high[0];
        high_word[1] = high[8];
      }
      float dot = 0, sum = 0;
      CUTE_UNROLL
      for (int j = 0; j < kFragment; ++j) {
        int q = (packed(j / 2) >> (4 * (j & 1))) & 15;
        if constexpr (F == Format::kQ5K) q |= ((high_word[j & 1] >> (j >> 1)) & 1) << 4;
        dot = sycl::fma(x[j], float(q), dot);
        sum += x[j];
      }
      return dot * scale - sum * minimum;
    }
  }
}

template <Format F, typename T, bool Split>
struct GgufGemv {
  const T* input;
  Planes planes;
  T* output;
  int n, k, slices;  // each plane [slices, N, K/slices/div]; one slice is the plain [N, K/div]

  [[sycl::reqd_sub_group_size(kSubgroup)]]
  void operator()(sycl::nd_item<1> item) const {
    using namespace cute;
    const auto subgroup = item.get_sub_group();
    const int lane = subgroup.get_local_linear_id();
    const int column = item.get_group(0) * kColumns + subgroup.get_group_linear_id();
    if (column >= n) return;
    const int slice_k = k / slices;
    float accum = 0;
    // Split-K slices are stored as consecutive [N, K/slices] matrices. The lane's
    // (slice, local) position advances by a fixed step, so track it incrementally
    // instead of dividing per step.
    int slice = 0, local = lane * kFragment;
    if constexpr (Split) {
      while (local >= slice_k)
        local -= slice_k, ++slice;
    }
    for (int base = 0; base < k; base += kFragment * kSubgroup) {
      const int offset = base + lane * kFragment;  // position along the full K
      if (offset >= k) break;
      if constexpr (!Split) local = offset;
      auto activation = make_tensor<T>(make_layout(Int<kFragment>{}));
      copy(
          AutoVectorizingCopy{}, make_tensor(make_gmem_ptr(input + offset), make_layout(Int<kFragment>{})), activation);
      float x[kFragment];
      CUTE_UNROLL
      for (int j = 0; j < kFragment; ++j)
        x[j] = float(activation(j));
      accum += lane_dot<F>(planes, int64_t(slice) * n + column, slice_k, local, x);
      if constexpr (Split) {
        local += kFragment * kSubgroup;
        while (local >= slice_k)
          local -= slice_k, ++slice;
      }
    }
    const float total = sycl::reduce_over_group(subgroup, accum, sycl::plus<float>());
    if (lane == 0) output[column] = T(total);
  }
};

struct PlaneSpec {
  const torch::Tensor* tensor;
  const char* name;
  at::ScalarType dtype;
  int div;    // values per element along K
  int align;  // bytes the kernel's loads need the base aligned to
};

void check_aligned(const torch::Tensor& t, int align, const char* op, const char* name) {
  TORCH_CHECK(
      reinterpret_cast<uintptr_t>(t.data_ptr()) % align == 0, op, ": ", name, " must be ", align, "-byte aligned");
}

// weights and planes [N, K/div] or split-K [S, N, K/S/div]; returns (S, N).
std::pair<int64_t, int64_t> check_gemv(
    const char* op,
    torch::Tensor& output,
    const torch::Tensor& input,
    int block,
    std::initializer_list<PlaneSpec> planes) {
  TORCH_CHECK(input.is_xpu() && input.dim() == 2 && input.is_contiguous(), op, ": input must be contiguous XPU [1, K]");
  TORCH_CHECK(
      input.scalar_type() == at::kHalf || input.scalar_type() == at::kBFloat16, op, ": input must be FP16/BF16");
  TORCH_CHECK(input.size(0) == 1, op, " takes one row (M = 1)");
  check_aligned(input, 16, op, "input");  // 32-value vector loads
  const int64_t k = input.size(1);
  const torch::Tensor& weights = *planes.begin()->tensor;
  TORCH_CHECK(weights.dim() == 2 || weights.dim() == 3, op, ": weights must be [N, ..] or split-K [S, N, ..]");
  const int64_t slices = weights.dim() == 3 ? weights.size(0) : 1;
  const int64_t n = weights.size(weights.dim() - 2);
  TORCH_CHECK(n > 0 && slices > 0, op, ": weights must not be empty");
  TORCH_CHECK(k > 0 && k % (block * slices) == 0, op, ": K must be a positive multiple of ", block, " per slice");
  for (const auto& plane : planes) {
    const torch::Tensor& t = *plane.tensor;
    TORCH_CHECK(t.device() == input.device(), op, ": ", plane.name, " must be on the input device");
    TORCH_CHECK(
        t.is_contiguous() && t.scalar_type() == plane.dtype, op, ": ", plane.name, " must be contiguous ", plane.dtype);
    check_aligned(t, plane.align, op, plane.name);
    TORCH_CHECK(
        t.dim() == weights.dim() && t.size(0) == weights.size(0) && t.size(t.dim() - 2) == n &&
            t.size(t.dim() - 1) == k / slices / plane.div,
        op,
        ": ",
        plane.name,
        " must be [N, K/",
        plane.div,
        "] (or split-K [S, N, K/S/",
        plane.div,
        "])");
  }
  TORCH_CHECK(
      output.device() == input.device() && output.dim() == 2 && output.is_contiguous() && output.size(0) == 1 &&
          output.size(1) == n && output.scalar_type() == input.scalar_type(),
      op,
      ": output must be [1, N] of the input dtype");
  TORCH_CHECK(!output.is_alias_of(input), op, ": output must not alias input");
  return {slices, n};
}

template <Format F>
void launch(
    torch::Tensor& output, const torch::Tensor& input, std::pair<int64_t, int64_t> shape, const Planes& planes) {
  const auto [slices, n] = shape;
  const int k = input.size(1);
  c10::DeviceGuard guard(input.device());
  auto& queue = c10::xpu::getCurrentXPUStream(input.get_device()).queue();
  const int groups = (n + kColumns - 1) / kColumns;
  const sycl::nd_range<1> range(groups * kColumns * kSubgroup, kColumns * kSubgroup);
  auto run = [&](auto tag) {
    using T = decltype(tag);
    const T* x = reinterpret_cast<const T*>(input.data_ptr());
    T* y = reinterpret_cast<T*>(output.data_ptr());
    if (slices > 1)
      queue.parallel_for(range, GgufGemv<F, T, true>{x, planes, y, int(n), k, int(slices)});
    else
      queue.parallel_for(range, GgufGemv<F, T, false>{x, planes, y, int(n), k, 1});
  };
  if (input.scalar_type() == at::kHalf)
    run(sycl::half{});
  else
    run(sycl::ext::oneapi::bfloat16{});
}

const uint8_t* bytes(const torch::Tensor& t) {
  return static_cast<const uint8_t*>(t.data_ptr());
}
}  // namespace

SGL_KERNEL_EXPORT void gguf_q8_0_gemv(
    torch::Tensor& output, const torch::Tensor& input, const torch::Tensor& weights, const torch::Tensor& scales) {
  const auto shape = check_gemv(
      "gguf_q8_0_gemv",
      output,
      input,
      32,
      {{&weights, "weights", at::kChar, 1, 16}, {&scales, "scales", at::kHalf, 32, 2}});
  launch<Format::kQ8_0>(output, input, shape, {bytes(weights), bytes(scales), nullptr, nullptr});
}

SGL_KERNEL_EXPORT void
gguf_q4_k_gemv(torch::Tensor& output, const torch::Tensor& input, const torch::Tensor& low, const torch::Tensor& meta) {
  const auto shape = check_gemv(
      "gguf_q4_k_gemv", output, input, 256, {{&low, "low", at::kByte, 2, 16}, {&meta, "meta", at::kByte, 16, 16}});
  launch<Format::kQ4K>(output, input, shape, {bytes(low), bytes(meta), nullptr, nullptr});
}

SGL_KERNEL_EXPORT void gguf_q5_k_gemv(
    torch::Tensor& output,
    const torch::Tensor& input,
    const torch::Tensor& low,
    const torch::Tensor& meta,
    const torch::Tensor& high) {
  const auto shape = check_gemv(
      "gguf_q5_k_gemv",
      output,
      input,
      256,
      {{&low, "low", at::kByte, 2, 16}, {&meta, "meta", at::kByte, 16, 16}, {&high, "high", at::kByte, 8, 2}});
  launch<Format::kQ5K>(output, input, shape, {bytes(low), bytes(meta), bytes(high), nullptr});
}

SGL_KERNEL_EXPORT void gguf_q6_k_gemv(
    torch::Tensor& output,
    const torch::Tensor& input,
    const torch::Tensor& low,
    const torch::Tensor& scales,
    const torch::Tensor& high,
    const torch::Tensor& d) {
  const auto shape = check_gemv(
      "gguf_q6_k_gemv",
      output,
      input,
      256,
      {{&low, "low", at::kByte, 2, 16},
       {&scales, "scales", at::kChar, 16, 1},
       {&high, "high", at::kByte, 4, 4},
       {&d, "d", at::kHalf, 256, 2}});
  launch<Format::kQ6K>(output, input, shape, {bytes(low), bytes(scales), bytes(high), bytes(d)});
}
