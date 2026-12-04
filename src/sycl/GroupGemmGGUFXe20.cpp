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
#include <utility>

#include "sgl_kernel_export.h"
#include "sycl/Utils.h"
#include "sycl/kernels/moe/xe20/gguf/gguf_formats.hpp"
#include "sycl/kernels/moe/xe20/w4a16_launch_policy.hpp"
#ifdef USE_MOE_JIT
#include "jit/moe_jit.h"
#endif

#define DECLARE_GGUF_EXTERN(Format, Policy, ElementA)                                          \
  extern template void moe_w4a16::gguf_launch<moe_w4a16::Format, moe_w4a16::Policy, ElementA>( \
      sycl::queue,                                                                             \
      const void*,                                                                             \
      const void*,                                                                             \
      const void*,                                                                             \
      const void*,                                                                             \
      const void*,                                                                             \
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

// The launch policy and work-stealing counter of the W4A16 MoE GEMM, whose tile
// registry the GGUF grouped GEMM shares (GroupGemmW4A16Xe20.cpp keeps them file
// local): fmha-cri's production registry keeps one M subgroup in the large-M
// tiles; the 256-wide variant wins long-K GEMM1 except where N padding outweighs
// its measured peak advantage, short-K GEMM2 uses the 128-wide variant.
constexpr float kPeakN256 = 82.9f;
constexpr float kPeakN128 = 75.6f;
constexpr int kShortK = 1024;

int round_up(int value, int multiple) {
  return (value + multiple - 1) / multiple * multiple;
}

bool want_nskip(int gemm_n, int tile_n) {
  const int tail = gemm_n % tile_n;
  return tail != 0 && tail <= tile_n / 2;
}

int select_policy_id(int avg_m, int gemm_n, int gemm_k) {
  if (avg_m <= 8) return 0;
  if (avg_m <= 16) return 1;
  if (avg_m <= 32) return 2;
  if (gemm_k <= kShortK) {
    return want_nskip(gemm_n, 128) ? 4 : 3;
  }
  const float fill_n256 = static_cast<float>(gemm_n) / round_up(gemm_n, 256);
  const float fill_n128 = static_cast<float>(gemm_n) / round_up(gemm_n, 128);
  if (kPeakN256 * fill_n256 >= kPeakN128 * fill_n128) {
    return want_nskip(gemm_n, 256) ? 6 : 5;
  }
  return want_nskip(gemm_n, 128) ? 4 : 3;
}

// One prepared plane of a GGUF grouped GEMM operand: [E, N, K / k_div] of dtype.
struct GgufPlaneSpec {
  const char* name;
  at::ScalarType dtype;
  int k_div;
  int align;  // bytes the kernel's vector loads need the base aligned to
};

void check_gguf_plane(
    const torch::Tensor& t,
    const GgufPlaneSpec& spec,
    const torch::Tensor& activations,
    int64_t n_experts,
    int gemm_n,
    int gemm_k) {
  CHECK_INPUT(t);
  TORCH_CHECK(t.device() == activations.device(), spec.name, " must be on the same device as activations");
  TORCH_CHECK(t.scalar_type() == spec.dtype, spec.name, " must be ", spec.dtype);
  TORCH_CHECK(
      t.dim() == 3 && t.size(0) == n_experts && t.size(1) == gemm_n && t.size(2) == gemm_k / spec.k_div,
      spec.name,
      " must be [E, N, K/",
      spec.k_div,
      "]");
  TORCH_CHECK(
      reinterpret_cast<uintptr_t>(t.data_ptr()) % spec.align == 0, spec.name, " must be ", spec.align, "-byte aligned");
}

// weights and planes as listed for each format in gguf_formats.hpp, all [E, N, ..].
template <class Format>
void gguf_grouped_mm(
    torch::Tensor& output,
    const torch::Tensor& activations,
    const torch::Tensor& weights,
    std::initializer_list<std::pair<const torch::Tensor*, GgufPlaneSpec>> planes,
    const torch::Tensor& rows_per_expert,
    const int64_t n_experts) {
  CHECK_INPUT(activations);
  CHECK_INPUT(output);
  CHECK_INPUT(rows_per_expert);
  TORCH_CHECK(output.device() == activations.device(), "output must be on the same device as activations");
  TORCH_CHECK(
      rows_per_expert.device() == activations.device(), "rows_per_expert must be on the same device as activations");
  TORCH_CHECK(activations.dim() == 2, "activations must be 2D [total_m, K]");
  TORCH_CHECK(
      activations.scalar_type() == at::kBFloat16 || activations.scalar_type() == at::kHalf,
      "activations must be bfloat16 or float16");
  TORCH_CHECK(weights.dim() == 3, "weights must be 3D [E, N, ...]");
  TORCH_CHECK(n_experts > 0, "n_experts must be positive");
  TORCH_CHECK(rows_per_expert.dim() == 1 && rows_per_expert.size(0) == n_experts, "rows_per_expert must be [E]");
  TORCH_CHECK(rows_per_expert.scalar_type() == at::kInt, "rows_per_expert must be int32");

  const int total_m = activations.size(0);
  const int gemm_k = activations.size(1);
  const int gemm_n = weights.size(1);
  constexpr bool kKQuant = Format::kKQuant;
  constexpr int kBlock = kKQuant ? 256 : 32;
  TORCH_CHECK(gemm_k > 0 && gemm_k % kBlock == 0, "K must be a positive multiple of ", kBlock);
  // A 2D block surface is at least 64 bytes wide: Q8_0's int8 weights rows.
  TORCH_CHECK(kKQuant || gemm_k >= 64, "Q8_0 K must be at least 64");
  TORCH_CHECK(gemm_n > 0 && gemm_n % 8 == 0, "N must be a positive multiple of 8");
  TORCH_CHECK(
      output.dim() == 2 && output.size(0) == total_m && output.size(1) == gemm_n, "output must be [total_m, N]");
  TORCH_CHECK(output.scalar_type() == activations.scalar_type(), "output dtype must match activations dtype");
  // A, B and D are all moved with 2D block messages, which need a 64-byte aligned
  // base (the per-expert offsets keep it for A and B).
  TORCH_CHECK(reinterpret_cast<uintptr_t>(activations.data_ptr()) % 64 == 0, "activations must be 64-byte aligned");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(output.data_ptr()) % 64 == 0, "output must be 64-byte aligned");
  check_gguf_plane(
      weights,
      {"weights", kKQuant ? at::kByte : at::kChar, kKQuant ? 2 : 1, 64},
      activations,
      n_experts,
      gemm_n,
      gemm_k);
  const void* plane_ptrs[3] = {nullptr, nullptr, nullptr};
  int p = 0;
  for (const auto& [tensor, spec] : planes) {
    check_gguf_plane(*tensor, spec, activations, n_experts, gemm_n, gemm_k);
    plane_ptrs[p++] = tensor->data_ptr();
  }
  if (total_m == 0) {
    return;
  }

  c10::DeviceGuard device_guard(activations.device());
  auto stream = at::xpu::getCurrentXPUStream();
  auto queue = stream.queue();
  // The kernel resets the work-stealing counter itself, so it needs no initialization.
  at::Tensor atomic_buffer = at::empty({1}, activations.options().dtype(at::kInt));
  const int avg_m = total_m / static_cast<int>(n_experts);
  const int policy_id = select_policy_id(avg_m, gemm_n, gemm_k);
  const bool is_fp16_act = activations.scalar_type() == at::kHalf;

#ifdef USE_MOE_JIT
  std::string jit_err;
  TORCH_CHECK(
      sgl::moe_jit::gguf_grouped_gemm_launch(
          Format::kJitName,
          policy_id,
          is_fp16_act,
          &queue,
          activations.data_ptr(),
          weights.data_ptr(),
          plane_ptrs[0],
          plane_ptrs[1],
          plane_ptrs[2],
          output.data_ptr(),
          gemm_n,
          gemm_k,
          rows_per_expert.data_ptr<int>(),
          total_m,
          static_cast<int>(n_experts),
          atomic_buffer.data_ptr<int>(),
          jit_arch_code(),
          &jit_err),
      jit_err);
#else
#define LAUNCH_GGUF(Policy, ElementA)                          \
  moe_w4a16::gguf_launch<Format, moe_w4a16::Policy, ElementA>( \
      queue,                                                   \
      activations.data_ptr(),                                  \
      weights.data_ptr(),                                      \
      plane_ptrs[0],                                           \
      plane_ptrs[1],                                           \
      plane_ptrs[2],                                           \
      output.data_ptr(),                                       \
      gemm_n,                                                  \
      gemm_k,                                                  \
      rows_per_expert.data_ptr<int>(),                         \
      total_m,                                                 \
      static_cast<int>(n_experts),                             \
      atomic_buffer.data_ptr<int>())
#define LAUNCH_GGUF_POLICY(Policy)              \
  do {                                          \
    if (is_fp16_act) {                          \
      LAUNCH_GGUF(Policy, cutlass::half_t);     \
    } else {                                    \
      LAUNCH_GGUF(Policy, cutlass::bfloat16_t); \
    }                                           \
  } while (0)

  switch (policy_id) {
    case 0:
      LAUNCH_GGUF_POLICY(w4a16_launch_policy_m_8_n_64);
      break;
    case 1:
      LAUNCH_GGUF_POLICY(w4a16_launch_policy_m_16_n_64);
      break;
    case 2:
      LAUNCH_GGUF_POLICY(w4a16_launch_policy_m_32_n_64);
      break;
    case 3:
      LAUNCH_GGUF_POLICY(w4a16_launch_policy_m_64_n_128);
      break;
    case 4:
      LAUNCH_GGUF_POLICY(w4a16_launch_policy_m_64_n_128_skip);
      break;
    case 5:
      LAUNCH_GGUF_POLICY(w4a16_launch_policy_m_64_n_256);
      break;
    case 6:
      LAUNCH_GGUF_POLICY(w4a16_launch_policy_m_64_n_256_skip);
      break;
  }
#undef LAUNCH_GGUF_POLICY
#undef LAUNCH_GGUF
#endif
}

}  // namespace

SGL_KERNEL_EXPORT void gguf_q8_0_grouped_mm(
    torch::Tensor& output,
    const torch::Tensor& activations,
    const torch::Tensor& weights,
    const torch::Tensor& scales,
    const torch::Tensor& rows_per_expert,
    const int64_t n_experts) {
  gguf_grouped_mm<moe_w4a16::gguf_q8_0>(
      output, activations, weights, {{&scales, {"scales", at::kHalf, 32, 2}}}, rows_per_expert, n_experts);
}

SGL_KERNEL_EXPORT void gguf_q4_k_grouped_mm(
    torch::Tensor& output,
    const torch::Tensor& activations,
    const torch::Tensor& low,
    const torch::Tensor& meta,
    const torch::Tensor& rows_per_expert,
    const int64_t n_experts) {
  gguf_grouped_mm<moe_w4a16::gguf_q4_k>(
      output, activations, low, {{&meta, {"meta", at::kByte, 16, 16}}}, rows_per_expert, n_experts);
}

SGL_KERNEL_EXPORT void gguf_q5_k_grouped_mm(
    torch::Tensor& output,
    const torch::Tensor& activations,
    const torch::Tensor& low,
    const torch::Tensor& meta,
    const torch::Tensor& high,
    const torch::Tensor& rows_per_expert,
    const int64_t n_experts) {
  gguf_grouped_mm<moe_w4a16::gguf_q5_k>(
      output,
      activations,
      low,
      {{&meta, {"meta", at::kByte, 16, 16}}, {&high, {"high", at::kByte, 8, 16}}},
      rows_per_expert,
      n_experts);
}

SGL_KERNEL_EXPORT void gguf_q6_k_grouped_mm(
    torch::Tensor& output,
    const torch::Tensor& activations,
    const torch::Tensor& low,
    const torch::Tensor& scales,
    const torch::Tensor& high,
    const torch::Tensor& d,
    const torch::Tensor& rows_per_expert,
    const int64_t n_experts) {
  gguf_grouped_mm<moe_w4a16::gguf_q6_k>(
      output,
      activations,
      low,
      {{&scales, {"scales", at::kChar, 16, 16}}, {&high, {"high", at::kByte, 4, 32}}, {&d, {"d", at::kHalf, 256, 2}}},
      rows_per_expert,
      n_experts);
}
