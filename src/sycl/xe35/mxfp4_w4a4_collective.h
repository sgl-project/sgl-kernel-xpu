// SPDX-License-Identifier: Apache-2.0
// Entry points of the W4A4 grouped-GEMM collective (mxfp4_w4a4_collective.cpp).
#pragma once

#include <ATen/ATen.h>

#include <optional>

#include "sgl_kernel_export.h"

// Sync-free mode: rows_per_expert (int32 [E], device) and an MN-major a_scale.
//   a [total_M, K/2], a_scale [padded_M, K/32] (expert blocks of K/32 x round_up(M_e, 4), M fastest),
//   b [E, N, K/2], b_scale [E, K/32, N] or its [E, N, K/32] view, output bf16 [total_M, N].
SGL_KERNEL_EXPORT void sgl_mxfp4_w4a4_rows_mode(
    at::Tensor& output,
    const at::Tensor& a,
    const at::Tensor& a_scale,
    const at::Tensor& b,
    const at::Tensor& b_scale,
    const std::optional<at::Tensor>& bias,
    const at::Tensor& rows_per_expert);

// Flat-2D mode of mxfp4_blockwise_scaled_grouped_mm. Returns false, leaving the operands
// untouched, when the shape or layout needs the pointer-table mainloop.
SGL_KERNEL_EXPORT bool sgl_mxfp4_w4a4_try_flat(
    at::Tensor& output,
    const at::Tensor& a,
    const at::Tensor& b,
    const at::Tensor& scales_a,
    const at::Tensor& scales_b,
    const at::Tensor& problem_sizes,
    const at::Tensor& expert_offsets,
    const at::Tensor& problem_sizes_host,
    const std::optional<at::Tensor>& bias);
