/* Copyright 2026 SGLang Team. All Rights Reserved.
 * SPDX-License-Identifier: Apache-2.0
 * Expand the prepared GGUF weights of gguf_formats.hpp ([N, K] planes or
 * split-K slices [S, N, K/S]) into a dense FP16/BF16 [N, K] weight, for a dense
 * GEMM at large M.
 */
#include <c10/core/DeviceGuard.h>
#include <c10/xpu/XPUStream.h>

#include <sycl/sycl.hpp>

#include "sgl_kernel_export.h"
#include "sgl_kernel_ops.h"
#include "sycl/kernels/gguf/gguf_checks.hpp"
#include "sycl/kernels/gguf/gguf_formats.hpp"

namespace {
// One work-item expands 8 consecutive values of one output row with one vector
// load and one 16-byte store; adjacent lanes write adjacent chunks, so a
// subgroup's stores coalesce. 8 divides every group size (16, 32).
constexpr int kFragment = 8;
constexpr int kLocalSize = 256;

using Codes8 = sycl::vec<int8_t, kFragment>;
using Out8 = sycl::vec<uint16_t, kFragment>;  // FP16/BF16 bit patterns

enum class Format { kQ8_0, kQ4K, kQ5K, kQ6K };

using gguf::bytes;
using gguf::check_aligned;
using gguf::Planes;
using gguf::PlaneSpec;

// The 8 values at `local` (a multiple of 8) of `row` of a slice of slice_k values.
template <Format F>
inline void fragment_values(const Planes& planes, int64_t row, int slice_k, int local, float (&value)[kFragment]) {
  if constexpr (F == Format::kQ8_0) {
    const Codes8 codes =
        *reinterpret_cast<const Codes8*>(reinterpret_cast<const int8_t*>(planes.weights) + row * slice_k + local);
    const float scale =
        static_cast<float>(reinterpret_cast<const sycl::half*>(planes.p0)[row * (slice_k / 32) + local / 32]);
#pragma unroll
    for (int j = 0; j < kFragment; ++j)
      value[j] = static_cast<float>(codes[j]) * scale;
  } else {
    // Two 4-bit values per byte, low nibble first: value j at bits 4j.
    const uint32_t packed = *reinterpret_cast<const uint32_t*>(planes.weights + row * (slice_k / 2) + local / 2);
    const int64_t block = row * (slice_k / 256) + local / 256;  // block index within the slice's plane
    const int group = local % 256 / 32;
    const int first = local % 32;  // the fragment's first value within its 32-value group
    if constexpr (F == Format::kQ6K) {
      uint32_t high_word[2];
      gguf::high_words<uint32_t>(planes.p1, block, group, high_word);
      const int8_t sc = reinterpret_cast<const int8_t*>(planes.p0)[block * 16 + local % 256 / 16];
      const float scale = static_cast<float>(reinterpret_cast<const sycl::half*>(planes.p2)[block]) * sc;
#pragma unroll
      for (int j = 0; j < kFragment; ++j) {
        const int q = ((packed >> (4 * j)) & 15) | (gguf::high_bits<uint32_t>(high_word, first + j) << 4);
        value[j] = static_cast<float>(q - 32) * scale;
      }
    } else {
      // Q4_K / Q5_K: the group's scale and minimum from the 16-byte block header.
      float scale, minimum;
      gguf::kquant_group_scale_min(planes.p0, block, group, scale, minimum);
      uint32_t high_word[2] = {0, 0};
      if constexpr (F == Format::kQ5K) gguf::high_words<uint16_t>(planes.p1, block, group, high_word);
#pragma unroll
      for (int j = 0; j < kFragment; ++j) {
        int q = (packed >> (4 * j)) & 15;
        if constexpr (F == Format::kQ5K) q |= gguf::high_bits<uint16_t>(high_word, first + j) << 4;
        value[j] = static_cast<float>(q) * scale - minimum;
      }
    }
  }
}

template <Format F, typename T>
struct DequantizeKernel {
  Planes planes;
  T* output;
  int64_t fragments;
  int n, k, slice_k;

  void operator()(sycl::nd_item<1> item) const {
    const int64_t fragment = item.get_global_linear_id();
    if (fragment >= fragments) return;
    // Fragment `fragment` of the row-major [N, K] output: 8 values of row `row`
    // starting at `offset`, held by slice `slice` at `offset - slice * slice_k`.
    const int64_t row = fragment / (k / kFragment);
    const int offset = static_cast<int>(fragment % (k / kFragment)) * kFragment;
    const int slice = offset / slice_k;
    float value[kFragment];
    fragment_values<F>(planes, static_cast<int64_t>(slice) * n + row, slice_k, offset - slice * slice_k, value);
    Out8 out;
#pragma unroll
    for (int j = 0; j < kFragment; ++j)
      out[j] = sycl::bit_cast<uint16_t>(static_cast<T>(value[j]));
    *reinterpret_cast<Out8*>(output + fragment * kFragment) = out;
  }
};

// output [N, K]; weights and planes [N, K/div] or split-K [S, N, K/S/div].
// Returns S.
int64_t
check_dequantize(const char* op, const torch::Tensor& output, int block, std::initializer_list<PlaneSpec> planes) {
  TORCH_CHECK(
      output.is_xpu() && output.dim() == 2 && output.is_contiguous(), op, ": output must be contiguous XPU [N, K]");
  TORCH_CHECK(
      output.scalar_type() == at::kHalf || output.scalar_type() == at::kBFloat16, op, ": output must be FP16 or BF16");
  check_aligned(output, 16, "-byte aligned", op, "output");  // 8-value vector stores
  const int64_t slices = gguf::plane_slices(op, planes);
  const int64_t n = output.size(0), k = output.size(1);
  TORCH_CHECK(n > 0 && k > 0 && slices > 0, op, ": empty weights");
  // The kernel indexes rows and columns with 32-bit ints (offsets are 64-bit).
  TORCH_CHECK(n <= INT32_MAX && k <= INT32_MAX, op, ": N and K must each fit in 32 bits");
  TORCH_CHECK(k % (block * slices) == 0, op, ": each split-K slice must hold whole ", block, "-value blocks");
  gguf::check_planes(op, planes, output, "output", n, k, slices);
  return slices;
}

template <Format F>
void launch(torch::Tensor& output, int64_t slices, const Planes& planes) {
  const int n = static_cast<int>(output.size(0)), k = static_cast<int>(output.size(1));
  const int64_t fragments = static_cast<int64_t>(n) * (k / kFragment);
  const int64_t global = (fragments + kLocalSize - 1) / kLocalSize * kLocalSize;
  const sycl::nd_range<1> range{sycl::range<1>(global), sycl::range<1>(kLocalSize)};
  c10::DeviceGuard guard(output.device());
  auto& queue = c10::xpu::getCurrentXPUStream(output.get_device()).queue();
  auto run = [&](auto tag) {
    using T = decltype(tag);
    queue.parallel_for(
        range,
        DequantizeKernel<F, T>{planes, reinterpret_cast<T*>(output.data_ptr()), fragments, n, k, int(k / slices)});
  };
  if (output.scalar_type() == at::kHalf)
    run(sycl::half{});
  else
    run(sycl::ext::oneapi::bfloat16{});
}
}  // namespace

SGL_KERNEL_EXPORT void
gguf_q8_0_dequantize(torch::Tensor& output, const torch::Tensor& weights, const torch::Tensor& scales) {
  const int64_t slices = check_dequantize(
      "gguf_q8_0_dequantize", output, 32, {{&weights, "weights", at::kChar, 1}, {&scales, "scales", at::kHalf, 32}});
  launch<Format::kQ8_0>(output, slices, {bytes(weights), bytes(scales), nullptr, nullptr});
}

SGL_KERNEL_EXPORT void
gguf_q4_k_dequantize(torch::Tensor& output, const torch::Tensor& low, const torch::Tensor& meta) {
  const int64_t slices = check_dequantize(
      "gguf_q4_k_dequantize", output, 256, {{&low, "low", at::kByte, 2}, {&meta, "meta", at::kByte, 16}});
  launch<Format::kQ4K>(output, slices, {bytes(low), bytes(meta), nullptr, nullptr});
}

SGL_KERNEL_EXPORT void gguf_q5_k_dequantize(
    torch::Tensor& output, const torch::Tensor& low, const torch::Tensor& meta, const torch::Tensor& high) {
  const int64_t slices = check_dequantize(
      "gguf_q5_k_dequantize",
      output,
      256,
      {{&low, "low", at::kByte, 2}, {&meta, "meta", at::kByte, 16}, {&high, "high", at::kByte, 8}});
  launch<Format::kQ5K>(output, slices, {bytes(low), bytes(meta), bytes(high), nullptr});
}

SGL_KERNEL_EXPORT void gguf_q6_k_dequantize(
    torch::Tensor& output,
    const torch::Tensor& low,
    const torch::Tensor& scales,
    const torch::Tensor& high,
    const torch::Tensor& d) {
  const int64_t slices = check_dequantize(
      "gguf_q6_k_dequantize",
      output,
      256,
      {{&low, "low", at::kByte, 2},
       {&scales, "scales", at::kChar, 16},
       {&high, "high", at::kByte, 4},
       {&d, "d", at::kHalf, 256}});
  launch<Format::kQ6K>(output, slices, {bytes(low), bytes(scales), bytes(high), bytes(d)});
}
