/* Copyright 2026 SGLang Team. All Rights Reserved.
 * SPDX-License-Identifier: Apache-2.0
 * Single-row (M = 1) GEMV y = x W^T on the prepared GGUF weights of
 * gguf_formats.hpp ([N, K] planes or split-K slices [S, N, K/S]). A subgroup
 * computes whole output rows: each lane decodes 32 consecutive values of a row
 * per step and accumulates in FP32, then the subgroup adds its lanes.
 */
#include <c10/core/DeviceGuard.h>
#include <c10/xpu/XPUStream.h>

#include <sycl/sycl.hpp>

#include "sgl_kernel_export.h"
#include "sgl_kernel_ops.h"
#include "sycl/kernels/gguf/gguf_checks.hpp"
#include "sycl/kernels/gguf/gguf_formats.hpp"

namespace {
constexpr int kSubgroup = 32;
constexpr int kFragment = 32;                 // values per lane per step
constexpr int kStep = kSubgroup * kFragment;  // values per subgroup per step
constexpr int kSubgroupsPerGroup = 4;

enum class Format { kQ8_0, kQ4K, kQ5K, kQ6K };

using gguf::bytes;
using gguf::check_aligned;
using gguf::Planes;
using gguf::PlaneSpec;
using Bytes16 = sycl::vec<uint32_t, 4>;

// The Q8_0 codes and the 4-bit low nibbles are read with 16-byte vector loads at
// offsets from the plane base that are multiples of 16 (rows hold whole blocks
// and a lane starts at a 32-value boundary), so the plane alignment keeps them
// aligned.
static_assert(gguf::kPlaneAlignment % alignof(Bytes16) == 0, "the lane loads need 16-byte aligned planes");

// One lane's 32 activations, as FP32. A BF16 value is the high half of its FP32
// value, so each 32-bit word of two BF16 values gives both with one shift and one
// mask, without 16-bit intermediates.
template <typename T>
inline void load_activations(const T* input, int offset, float (&x)[kFragment]) {
  const Bytes16* src = reinterpret_cast<const Bytes16*>(input + offset);
#pragma unroll
  for (int i = 0; i < kFragment / 8; ++i) {
    const Bytes16 words = src[i];
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      if constexpr (std::is_same_v<T, sycl::ext::oneapi::bfloat16>) {
        x[8 * i + 2 * w] = sycl::bit_cast<float>(words[w] << 16);
        x[8 * i + 2 * w + 1] = sycl::bit_cast<float>(words[w] & 0xffff0000u);
      } else {
        x[8 * i + 2 * w] = static_cast<float>(sycl::bit_cast<T>(static_cast<uint16_t>(words[w] & 0xffff)));
        x[8 * i + 2 * w + 1] = static_cast<float>(sycl::bit_cast<T>(static_cast<uint16_t>(words[w] >> 16)));
      }
    }
  }
}

// The dot product of the 32 values at `local` (a multiple of 32) of `row` of a
// slice of slice_k values with the activations x.
template <Format F>
inline float lane_dot(const Planes& planes, int64_t row, int slice_k, int local, const float (&x)[kFragment]) {
  if constexpr (F == Format::kQ8_0) {
    const Bytes16* src = reinterpret_cast<const Bytes16*>(planes.weights + row * slice_k + local);
    const Bytes16 codes[2] = {src[0], src[1]};
    const float scale =
        static_cast<float>(reinterpret_cast<const sycl::half*>(planes.p0)[row * (slice_k / 32) + local / 32]);
    float dot = 0;
#pragma unroll
    for (int j = 0; j < kFragment; ++j) {
      const int8_t code = static_cast<int8_t>(codes[j / 16][j % 16 / 4] >> (8 * (j % 4)));
      dot = sycl::fma(x[j], static_cast<float>(code), dot);
    }
    return dot * scale;
  } else {
    // Two 4-bit values per byte, low nibble first.
    const Bytes16 packed = *reinterpret_cast<const Bytes16*>(planes.weights + row * (slice_k / 2) + local / 2);
    const int64_t block = row * (slice_k / 256) + local / 256;  // block index within the slice's plane
    const int group = local % 256 / 32;
    uint32_t high_word[2] = {0, 0};
    if constexpr (F == Format::kQ5K) gguf::high_words<uint16_t>(planes.p1, block, group, high_word);
    if constexpr (F == Format::kQ6K) gguf::high_words<uint32_t>(planes.p1, block, group, high_word);
    auto code = [&](int j) {
      int q = static_cast<int>(packed[j / 8] >> (4 * (j % 8))) & 15;
      if constexpr (F == Format::kQ5K) q |= static_cast<int>(gguf::high_bits<uint16_t>(high_word, j) << 4);
      if constexpr (F == Format::kQ6K) q |= static_cast<int>(gguf::high_bits<uint32_t>(high_word, j) << 4);
      return static_cast<float>(q);
    };
    if constexpr (F == Format::kQ6K) {
      const int8_t* sc = reinterpret_cast<const int8_t*>(planes.p0) + block * 16 + group * 2;
      const float d = static_cast<float>(reinterpret_cast<const sycl::half*>(planes.p2)[block]);
      // The group's two 16-value halves have their own scales. The offset 32 is
      // subtracted once per half, as 32 * sum(x), instead of from every code.
      float dot[2] = {0, 0}, sum[2] = {0, 0};
#pragma unroll
      for (int j = 0; j < kFragment; ++j) {
        dot[j / 16] = sycl::fma(x[j], code(j), dot[j / 16]);
        sum[j / 16] += x[j];
      }
      return d *
             (static_cast<float>(sc[0]) * (dot[0] - 32 * sum[0]) + static_cast<float>(sc[1]) * (dot[1] - 32 * sum[1]));
    } else {
      float scale, minimum;
      gguf::kquant_group_scale_min(planes.p0, block, group, scale, minimum);
      float dot = 0, sum = 0;
#pragma unroll
      for (int j = 0; j < kFragment; ++j) {
        dot = sycl::fma(x[j], code(j), dot);
        sum += x[j];
      }
      return dot * scale - sum * minimum;
    }
  }
}

// Each subgroup computes Rows consecutive output rows; with Rows = 2 the rows
// share the activations and the per-subgroup fixed cost.
template <Format F, typename T, bool Split, int Rows>
struct GemvKernel {
  const T* input;
  Planes planes;
  T* output;
  int n, k, slice_k;

  [[sycl::reqd_sub_group_size(kSubgroup)]] void operator()(sycl::nd_item<1> item) const {
    const auto subgroup = item.get_sub_group();
    const int lane = subgroup.get_local_linear_id();
    const int64_t first =
        (static_cast<int64_t>(item.get_group(0)) * kSubgroupsPerGroup + subgroup.get_group_linear_id()) * Rows;
    if (first >= n) return;
    int64_t rows[Rows];  // a row past N recomputes row N - 1 and is not stored
#pragma unroll
    for (int r = 0; r < Rows; ++r)
      rows[r] = sycl::min(first + r, static_cast<int64_t>(n) - 1);
    float accum[Rows] = {};
    // Split-K slices are consecutive [N, K/S] matrices. The lane's position
    // (slice, local) advances by a fixed step, so track it incrementally.
    int slice = 0, local = lane * kFragment;
    if constexpr (Split) {
      while (local >= slice_k)
        local -= slice_k, ++slice;
    }
    for (int offset = lane * kFragment; offset < k; offset += kStep) {
      if constexpr (!Split) local = offset;
      float x[kFragment];
      load_activations(input, offset, x);
#pragma unroll
      for (int r = 0; r < Rows; ++r)
        accum[r] += lane_dot<F>(planes, static_cast<int64_t>(slice) * n + rows[r], slice_k, local, x);
      if constexpr (Split) {
        local += kStep;
        while (local >= slice_k)
          local -= slice_k, ++slice;
      }
    }
#pragma unroll
    for (int r = 0; r < Rows; ++r) {
      const float total = sycl::reduce_over_group(subgroup, accum[r], sycl::plus<float>());
      if (lane == 0 && first + r < n) output[first + r] = static_cast<T>(total);
    }
  }
};

// output [1, N], input [1, K]; weights and planes [N, K/div] or split-K
// [S, N, K/S/div]. Returns S.
int64_t check_gemv(
    const char* op,
    const torch::Tensor& output,
    const torch::Tensor& input,
    int block,
    std::initializer_list<PlaneSpec> planes) {
  TORCH_CHECK(input.is_xpu() && input.dim() == 2 && input.is_contiguous(), op, ": input must be contiguous XPU [1, K]");
  TORCH_CHECK(
      input.scalar_type() == at::kHalf || input.scalar_type() == at::kBFloat16, op, ": input must be FP16 or BF16");
  TORCH_CHECK(input.size(0) == 1, op, ": input must have one row (M = 1)");
  check_aligned(input, 16, "-byte aligned", op, "input");  // 16-byte vector loads
  const int64_t slices = gguf::plane_slices(op, planes);
  const torch::Tensor& weights = *planes.begin()->tensor;
  const int64_t n = weights.size(weights.dim() - 2), k = input.size(1);
  TORCH_CHECK(n > 0 && k > 0 && slices > 0, op, ": empty weights");
  // The kernel indexes rows and columns with 32-bit ints (offsets are 64-bit):
  // the launch range, up to 32 work-items per row rounded up to whole
  // work-groups, must fit in int (SYCL's default id range), and the position
  // along K steps up to kStep past K.
  constexpr int64_t kMaxN = INT32_MAX / (kSubgroupsPerGroup * kSubgroup) * kSubgroupsPerGroup;
  TORCH_CHECK(
      n <= kMaxN && k <= INT32_MAX - kStep,
      op,
      ": N must be at most ",
      kMaxN,
      " and K below 2^31 - ",
      kStep,
      " (32-bit indexing)");
  gguf::check_slice_blocks(op, k, block, slices);
  TORCH_CHECK(
      output.device() == input.device() && output.dim() == 2 && output.is_contiguous(),
      op,
      ": output must be contiguous [1, N] on the input device");
  TORCH_CHECK(
      output.size(0) == 1 && output.size(1) == n && output.scalar_type() == input.scalar_type(),
      op,
      ": output must be [1, N] of the input dtype");
  TORCH_CHECK(!output.is_alias_of(input), op, ": output must not alias input");
  gguf::check_planes(op, planes, output, "input", n, k, slices);
  return slices;
}

template <Format F, typename T, bool Split, int Rows>
void submit(
    sycl::queue& queue, torch::Tensor& output, const torch::Tensor& input, int64_t slices, const Planes& planes) {
  const int n = static_cast<int>(output.size(1)), k = static_cast<int>(input.size(1));
  const int64_t groups = (static_cast<int64_t>(n) + kSubgroupsPerGroup * Rows - 1) / (kSubgroupsPerGroup * Rows);
  const sycl::nd_range<1> range{
      sycl::range<1>(groups * kSubgroupsPerGroup * kSubgroup), sycl::range<1>(kSubgroupsPerGroup * kSubgroup)};
  queue.parallel_for(
      range,
      GemvKernel<F, T, Split, Rows>{
          reinterpret_cast<const T*>(input.data_ptr()),
          planes,
          reinterpret_cast<T*>(output.data_ptr()),
          n,
          k,
          static_cast<int>(k / slices)});
}

template <Format F>
void launch(torch::Tensor& output, const torch::Tensor& input, int64_t slices, const Planes& planes) {
  c10::DeviceGuard guard(input.device());
  auto& queue = c10::xpu::getCurrentXPUStream(input.get_device()).queue();
  // When a row is a single subgroup step (K <= 1024), a subgroup computes two
  // rows, so that the second row amortizes its fixed cost.
  const bool two_rows = input.size(1) <= kStep;
  auto run = [&](auto tag, auto split) {
    using T = decltype(tag);
    constexpr bool S = decltype(split)::value;
    if (two_rows)
      submit<F, T, S, 2>(queue, output, input, slices, planes);
    else
      submit<F, T, S, 1>(queue, output, input, slices, planes);
  };
  auto by_split = [&](auto tag) {
    if (slices > 1)
      run(tag, std::true_type{});
    else
      run(tag, std::false_type{});
  };
  if (input.scalar_type() == at::kHalf)
    by_split(sycl::half{});
  else
    by_split(sycl::ext::oneapi::bfloat16{});
}
}  // namespace

SGL_KERNEL_EXPORT void gguf_q8_0_gemv(
    torch::Tensor& output, const torch::Tensor& input, const torch::Tensor& weights, const torch::Tensor& scales) {
  const int64_t slices = check_gemv(
      "gguf_q8_0_gemv", output, input, 32, {{&weights, "weights", at::kChar, 1}, {&scales, "scales", at::kHalf, 32}});
  launch<Format::kQ8_0>(output, input, slices, {bytes(weights), bytes(scales), nullptr, nullptr});
}

SGL_KERNEL_EXPORT void
gguf_q4_k_gemv(torch::Tensor& output, const torch::Tensor& input, const torch::Tensor& low, const torch::Tensor& meta) {
  const int64_t slices =
      check_gemv("gguf_q4_k_gemv", output, input, 256, {{&low, "low", at::kByte, 2}, {&meta, "meta", at::kByte, 16}});
  launch<Format::kQ4K>(output, input, slices, {bytes(low), bytes(meta), nullptr, nullptr});
}

SGL_KERNEL_EXPORT void gguf_q5_k_gemv(
    torch::Tensor& output,
    const torch::Tensor& input,
    const torch::Tensor& low,
    const torch::Tensor& meta,
    const torch::Tensor& high) {
  const int64_t slices = check_gemv(
      "gguf_q5_k_gemv",
      output,
      input,
      256,
      {{&low, "low", at::kByte, 2}, {&meta, "meta", at::kByte, 16}, {&high, "high", at::kByte, 8}});
  launch<Format::kQ5K>(output, input, slices, {bytes(low), bytes(meta), bytes(high), nullptr});
}

SGL_KERNEL_EXPORT void gguf_q6_k_gemv(
    torch::Tensor& output,
    const torch::Tensor& input,
    const torch::Tensor& low,
    const torch::Tensor& scales,
    const torch::Tensor& high,
    const torch::Tensor& d) {
  const int64_t slices = check_gemv(
      "gguf_q6_k_gemv",
      output,
      input,
      256,
      {{&low, "low", at::kByte, 2},
       {&scales, "scales", at::kChar, 16},
       {&high, "high", at::kByte, 4},
       {&d, "d", at::kHalf, 256}});
  launch<Format::kQ6K>(output, input, slices, {bytes(low), bytes(scales), bytes(high), bytes(d)});
}
