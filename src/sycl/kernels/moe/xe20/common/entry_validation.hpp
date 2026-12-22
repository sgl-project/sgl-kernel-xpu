/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/

#pragma once

#include <ATen/ATen.h>

#include <cstdint>
#include <limits>
#include <utility>

namespace moe_xe20 {

// Intel Xe2 LSC 2D block load/store payload fields (width - 1, height - 1, pitch - 1)
// are 24-bit unsigned integers, capping each surface dimension at 2^24.
inline constexpr int64_t kBlock2DMaxDim = int64_t{1} << 24;

struct LayoutBInfo {
  at::Tensor weights_b;
  int ld_b;
  int64_t expert_stride_b;
};

// Guard Xe2 24-bit 2D block-surface limits and int32 CuTe 2D linear-stride bounds
// for A [M, K] and D [M, out_n] (SO-5).
inline void check_xe2_2d_surface_bounds(
    const char* op_tag, int64_t total_m, int64_t gemm_k, int64_t out_n, int64_t a_elem_bytes, int64_t d_elem_bytes) {
  TORCH_CHECK(
      total_m <= kBlock2DMaxDim, op_tag, " M_total (", total_m, ") exceeds Xe2 2D block-surface height limit (2^24)");
  TORCH_CHECK(
      gemm_k * a_elem_bytes <= kBlock2DMaxDim && out_n * d_elem_bytes <= kBlock2DMaxDim,
      op_tag,
      " K*elem_a or out_N*elem_d exceeds Xe2 2D block-surface width/pitch limit (2^24 bytes)");
  TORCH_CHECK(
      total_m * out_n <= std::numeric_limits<int32_t>::max() && total_m * gemm_k <= std::numeric_limits<int32_t>::max(),
      op_tag,
      " M*N and M*K element counts must fit in int32 for 2D surface strides");
}

// Validate Layout-B weights_b byte pitch/extent (SO-5) and the 64B base / 16B pitch /
// 64B per-expert alignment required by Xe2 2D block loads.
inline LayoutBInfo validate_xe2_layout_b(const char* op_tag, at::Tensor weights_b, int64_t n_experts, int gemm_k) {
  const int64_t elem_bytes = static_cast<int64_t>(weights_b.element_size());
  const int64_t ld_b_64 = weights_b.stride(2);
  const int64_t expert_stride_b = weights_b.stride(0);
  TORCH_CHECK(
      ld_b_64 * elem_bytes <= kBlock2DMaxDim &&
          ld_b_64 * static_cast<int64_t>(gemm_k) * elem_bytes <= std::numeric_limits<int32_t>::max(),
      op_tag,
      " per-expert weight pitch/extent exceeds Xe2 2D block-load surface limit");
  const int ld_b = static_cast<int>(ld_b_64);
  const uintptr_t weights_base_addr = reinterpret_cast<uintptr_t>(weights_b.data_ptr());
  TORCH_CHECK(
      (weights_base_addr % 64) == 0 && ((ld_b_64 * elem_bytes) % 16) == 0 &&
          (n_experts == 1 || ((expert_stride_b * elem_bytes) % 64) == 0),
      op_tag,
      " Layout-B requires 64-byte base alignment, 16-byte pitch alignment, and "
      "64-byte expert base alignment, got base_mod_64=",
      (weights_base_addr % 64),
      ", ld_b=",
      ld_b,
      ", expert_stride_b=",
      expert_stride_b);
  return LayoutBInfo{std::move(weights_b), ld_b, expert_stride_b};
}

// Resolve Layout-B view for 8-bit Xe2 MoE weights (FP8 W8A16 / INT8 W8A8):
//   1) Preferred N-major view `[E, N, K]` with `stride(1) == 1` (zero-copy).
//   2) Non-square physical `[E, K, N]` with `stride(2) == 1` (zero-copy view).
//   3) Legacy K-major `[E, N, K]` with `stride(2) == 1` (converted on stream).
inline LayoutBInfo
resolve_xe2_8bit_layout_b(const char* op_tag, const at::Tensor& weights, int64_t n_experts, int gemm_n, int gemm_k) {
  at::Tensor weights_b;
  if (weights.size(1) == gemm_n && weights.size(2) == gemm_k && weights.stride(1) == 1 && weights.stride(2) >= gemm_n &&
      (n_experts == 1 || weights.stride(0) >= static_cast<int64_t>(gemm_k) * weights.stride(2))) {
    weights_b = weights;
  } else if (
      gemm_n != gemm_k && weights.size(1) == gemm_k && weights.size(2) == gemm_n && weights.stride(2) == 1 &&
      weights.stride(1) >= gemm_n &&
      (n_experts == 1 || weights.stride(0) >= static_cast<int64_t>(gemm_k) * weights.stride(1))) {
    weights_b = weights.transpose(1, 2);
  } else {
    TORCH_CHECK(
        weights.size(1) == gemm_n && weights.size(2) == gemm_k && weights.stride(2) == 1,
        op_tag,
        " weights shape/stride mismatch: expected [E=",
        n_experts,
        ", N=",
        gemm_n,
        ", K=",
        gemm_k,
        "] with unit N-stride or unit K-stride, got shape ",
        weights.sizes(),
        " and stride ",
        weights.strides());
    weights_b = weights.transpose(1, 2).contiguous().transpose(1, 2);
  }
  return validate_xe2_layout_b(op_tag, std::move(weights_b), n_experts, gemm_k);
}

}  // namespace moe_xe20
