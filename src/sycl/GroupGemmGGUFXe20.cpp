/* Copyright 2026 SGLang Team. All Rights Reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Host entry points of the GGUF grouped GEMM (sycl/kernels/moe/xe20/gguf): shape,
 * dtype and alignment checks, launch policy, and the AOT instance or runtime-JIT
 * dispatch.
 */
#undef SYCL_INTEL_TARGET
#define SYCL_INTEL_TARGET 20

#include <ATen/ATen.h>
#include <c10/core/DeviceGuard.h>
#include <c10/xpu/XPUStream.h>
#include <torch/all.h>

#include <cstdint>
#include <initializer_list>
#include <sycl/sycl.hpp>

#include "sgl_kernel_export.h"
#include "sycl/Device.h"
#include "sycl/Utils.h"
#include "sycl/kernels/gguf/gguf_checks.hpp"
#include "sycl/kernels/moe/xe20/gguf/formats.hpp"
#include "sycl/kernels/moe/xe20/w4a16_launch_policy.hpp"
#ifdef USE_MOE_JIT
#include "jit/moe_jit.h"
#endif

#define DECLARE_GGUF_EXTERN(Format, Policy, ElementA)                                          \
  extern template void moe_w4a16::gguf_launch<moe_w4a16::Format, moe_w4a16::Policy, ElementA>( \
      sycl::queue,                                                                             \
      const void*,                                                                             \
      ::gguf::Planes,                                                                          \
      void*,                                                                                   \
      const int,                                                                               \
      const int,                                                                               \
      const int*,                                                                              \
      const int,                                                                               \
      const int,                                                                               \
      int32_t*);

#define DECLARE_GGUF_POLICY(Format, Policy)                \
  DECLARE_GGUF_EXTERN(Format, Policy, cutlass::bfloat16_t) \
  DECLARE_GGUF_EXTERN(Format, Policy, cutlass::half_t)

#define DECLARE_GGUF_FORMAT(Format)                                \
  DECLARE_GGUF_POLICY(Format, w4a16_launch_policy_m_8_n_64)        \
  DECLARE_GGUF_POLICY(Format, w4a16_launch_policy_m_16_n_64)       \
  DECLARE_GGUF_POLICY(Format, w4a16_launch_policy_m_32_n_64)       \
  DECLARE_GGUF_POLICY(Format, w4a16_launch_policy_m_64_n_128)      \
  DECLARE_GGUF_POLICY(Format, w4a16_launch_policy_m_64_n_128_skip) \
  DECLARE_GGUF_POLICY(Format, w4a16_launch_policy_m_64_n_256)      \
  DECLARE_GGUF_POLICY(Format, w4a16_launch_policy_m_64_n_256_skip)

DECLARE_GGUF_FORMAT(gguf_q8_0)
DECLARE_GGUF_FORMAT(gguf_q4_k)
DECLARE_GGUF_FORMAT(gguf_q5_k)
DECLARE_GGUF_FORMAT(gguf_q6_k)

#undef DECLARE_GGUF_FORMAT
#undef DECLARE_GGUF_POLICY
#undef DECLARE_GGUF_EXTERN

namespace {

using gguf::bytes;
using gguf::PlaneSpec;

// A 2D block message addresses a surface of at most 2^24 rows and 2^24 bytes per row.
constexpr int64_t kBlock2DMaxDim = int64_t{1} << 24;

// output [total_m, N], input [total_m, K]; weights and planes [E, N, K/div];
// rows_per_expert [E]. Returns the launch policy id.
int check_grouped_mm(
    const char* op,
    const torch::Tensor& output,
    const torch::Tensor& input,
    int block,
    std::initializer_list<PlaneSpec> planes,
    const torch::Tensor& rows_per_expert) {
  TORCH_CHECK(
      input.is_xpu() && input.dim() == 2 && input.is_contiguous(), op, ": input must be contiguous XPU [total_m, K]");
  TORCH_CHECK(
      input.scalar_type() == at::kHalf || input.scalar_type() == at::kBFloat16, op, ": input must be FP16 or BF16");
  // A, B and D move through 2D block messages, which need a 64-byte aligned base;
  // each expert's surface starts pre_rows rows into A and D (see N below).
  gguf::check_aligned(input, 64, "-byte aligned", op, "input");
  const torch::Tensor& weights = *planes.begin()->tensor;
  TORCH_CHECK(weights.dim() == 3, op, ": weights must be [E, N, ..]");
  const int64_t experts = weights.size(0), n = weights.size(1), total_m = input.size(0), k = input.size(1);
  TORCH_CHECK(experts > 0 && n > 0 && k > 0, op, ": empty weights");
  TORCH_CHECK(k % block == 0, op, ": K must be a multiple of ", block);
  TORCH_CHECK(n % 8 == 0, op, ": N must be a multiple of 8");
  // An expert's D starts pre_rows * N * 2 bytes into output, a multiple of 64
  // for every pre_rows only if N % 32 == 0. (Its A starts pre_rows * K * 2 bytes
  // in, its B e * N * K / 2 or e * N * K bytes in: multiples of 64, as K % 32 == 0
  // and N % 8 == 0.)
  TORCH_CHECK(experts == 1 || n % 32 == 0, op, ": N must be a multiple of 32 with several experts");
  TORCH_CHECK(
      output.device() == input.device() && output.dim() == 2 && output.is_contiguous(),
      op,
      ": output must be contiguous [total_m, N] on the input device");
  TORCH_CHECK(
      output.size(0) == total_m && output.size(1) == n && output.scalar_type() == input.scalar_type(),
      op,
      ": output must be [total_m, N] of the input dtype");
  gguf::check_aligned(output, 64, "-byte aligned", op, "output");
  TORCH_CHECK(!output.is_alias_of(input), op, ": output must not alias input");
  TORCH_CHECK(
      rows_per_expert.device() == input.device() && rows_per_expert.dim() == 1 && rows_per_expert.is_contiguous() &&
          rows_per_expert.scalar_type() == at::kInt && rows_per_expert.size(0) == experts,
      op,
      ": rows_per_expert must be contiguous int32 [E] on the input device");
  TORCH_CHECK(!rows_per_expert.is_alias_of(output), op, ": rows_per_expert must not alias output");
  gguf::check_expert_planes(op, planes, output, "input", experts, n, k);

  // The kernel indexes rows, columns and tiles with 32-bit ints (offsets are
  // 64-bit). The surfaces must fit a 2D block message: A and D are [total_m, K]
  // and [total_m, N] of 2-byte values, B is at most a tile past N rows of at most
  // K bytes. The tile index times the tile width, at most every expert's M tiles
  // times the padded N plus the overshoot of the last steals, must fit in int.
  const int policy_id = moe_w4a16::select_w4a16_policy_id(total_m / experts, n, k);
  const int64_t tile_m = moe_w4a16::w4a16_launch_policy_tiles::m[policy_id],
                tile_n = moe_w4a16::w4a16_launch_policy_tiles::n[policy_id];
  TORCH_CHECK(
      total_m <= kBlock2DMaxDim && 2 * k <= kBlock2DMaxDim && 2 * n <= kBlock2DMaxDim && experts <= INT32_MAX,
      op,
      ": total_m must be at most 2^24, and K and N at most 2^23 (2D block surface limits)");
  const int64_t m_tiles = total_m / tile_m + experts;
  TORCH_CHECK(
      device_subslice_count(input.get_device()) * moe_w4a16::kGGUFStealOvershootPerXeCore <=
          moe_w4a16::kGGUFStealOvershoot,
      op,
      ": too many Xe cores for the work-stealing room of 32-bit tile indexing");
  TORCH_CHECK(
      m_tiles <= INT32_MAX / moe_w4a16::w4a16_round_up(n, tile_n) - moe_w4a16::kGGUFStealOvershoot,
      op,
      ": too many tiles for 32-bit tile indexing (total_m / ",
      tile_m,
      " + E tile rows by N = ",
      n,
      ")");
  return policy_id;
}

template <class Format>
void launch(
    torch::Tensor& output,
    const torch::Tensor& input,
    int policy_id,
    const gguf::Planes& planes,
    const torch::Tensor& rows_per_expert) {
  const int total_m = static_cast<int>(input.size(0));
  if (total_m == 0) return;
  const int gemm_k = static_cast<int>(input.size(1)), gemm_n = static_cast<int>(output.size(1));
  const int experts = static_cast<int>(rows_per_expert.size(0));

  c10::DeviceGuard guard(input.device());
  auto& queue = c10::xpu::getCurrentXPUStream(input.get_device()).queue();
  // The work-stealing counter, zeroed per call.
  at::Tensor counter = at::zeros({1}, input.options().dtype(at::kInt));
  const bool fp16 = input.scalar_type() == at::kHalf;

#ifdef USE_MOE_JIT
  std::string jit_err;
  TORCH_CHECK(
      sgl::moe_jit::gguf_grouped_gemm_launch(
          Format::kJitName,
          policy_id,
          fp16,
          &queue,
          input.data_ptr(),
          planes.weights,
          planes.p0,
          planes.p1,
          planes.p2,
          output.data_ptr(),
          gemm_n,
          gemm_k,
          rows_per_expert.data_ptr<int>(),
          total_m,
          experts,
          counter.data_ptr<int>(),
          jit_arch_code(),
          &jit_err),
      jit_err);
#else
  auto run = [&](auto policy) {
    using Policy = decltype(policy);
    auto go = [&](auto element) {
      moe_w4a16::gguf_launch<Format, Policy, decltype(element)>(
          queue,
          input.data_ptr(),
          planes,
          output.data_ptr(),
          gemm_n,
          gemm_k,
          rows_per_expert.data_ptr<int>(),
          total_m,
          experts,
          counter.data_ptr<int>());
    };
    if (fp16)
      go(cutlass::half_t{});
    else
      go(cutlass::bfloat16_t{});
  };
  switch (policy_id) {
    case 0:
      run(moe_w4a16::w4a16_launch_policy_m_8_n_64{});
      break;
    case 1:
      run(moe_w4a16::w4a16_launch_policy_m_16_n_64{});
      break;
    case 2:
      run(moe_w4a16::w4a16_launch_policy_m_32_n_64{});
      break;
    case 3:
      run(moe_w4a16::w4a16_launch_policy_m_64_n_128{});
      break;
    case 4:
      run(moe_w4a16::w4a16_launch_policy_m_64_n_128_skip{});
      break;
    case 5:
      run(moe_w4a16::w4a16_launch_policy_m_64_n_256{});
      break;
    case 6:
      run(moe_w4a16::w4a16_launch_policy_m_64_n_256_skip{});
      break;
  }
#endif
}

}  // namespace

SGL_KERNEL_EXPORT void gguf_q8_0_grouped_mm(
    torch::Tensor& output,
    const torch::Tensor& input,
    const torch::Tensor& weights,
    const torch::Tensor& scales,
    const torch::Tensor& rows_per_expert) {
  const int policy = check_grouped_mm(
      "gguf_q8_0_grouped_mm",
      output,
      input,
      32,
      {{&weights, "weights", at::kChar, 1}, {&scales, "scales", at::kHalf, 32}},
      rows_per_expert);
  launch<moe_w4a16::gguf_q8_0>(
      output, input, policy, {bytes(weights), bytes(scales), nullptr, nullptr}, rows_per_expert);
}

SGL_KERNEL_EXPORT void gguf_q4_k_grouped_mm(
    torch::Tensor& output,
    const torch::Tensor& input,
    const torch::Tensor& low,
    const torch::Tensor& meta,
    const torch::Tensor& rows_per_expert) {
  const int policy = check_grouped_mm(
      "gguf_q4_k_grouped_mm",
      output,
      input,
      256,
      {{&low, "low", at::kByte, 2}, {&meta, "meta", at::kByte, 16}},
      rows_per_expert);
  launch<moe_w4a16::gguf_q4_k>(output, input, policy, {bytes(low), bytes(meta), nullptr, nullptr}, rows_per_expert);
}

SGL_KERNEL_EXPORT void gguf_q5_k_grouped_mm(
    torch::Tensor& output,
    const torch::Tensor& input,
    const torch::Tensor& low,
    const torch::Tensor& meta,
    const torch::Tensor& high,
    const torch::Tensor& rows_per_expert) {
  const int policy = check_grouped_mm(
      "gguf_q5_k_grouped_mm",
      output,
      input,
      256,
      {{&low, "low", at::kByte, 2}, {&meta, "meta", at::kByte, 16}, {&high, "high", at::kByte, 8}},
      rows_per_expert);
  launch<moe_w4a16::gguf_q5_k>(output, input, policy, {bytes(low), bytes(meta), bytes(high), nullptr}, rows_per_expert);
}

SGL_KERNEL_EXPORT void gguf_q6_k_grouped_mm(
    torch::Tensor& output,
    const torch::Tensor& input,
    const torch::Tensor& low,
    const torch::Tensor& scales,
    const torch::Tensor& high,
    const torch::Tensor& d,
    const torch::Tensor& rows_per_expert) {
  const int policy = check_grouped_mm(
      "gguf_q6_k_grouped_mm",
      output,
      input,
      256,
      {{&low, "low", at::kByte, 2},
       {&scales, "scales", at::kChar, 16},
       {&high, "high", at::kByte, 4},
       {&d, "d", at::kHalf, 256}},
      rows_per_expert);
  launch<moe_w4a16::gguf_q6_k>(
      output, input, policy, {bytes(low), bytes(scales), bytes(high), bytes(d)}, rows_per_expert);
}
