/* Copyright 2026 SGLang Team. All Rights Reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <ATen/ATen.h>

#include <cstdint>
#include <initializer_list>

#include "sycl/kernels/gguf/gguf_formats.hpp"

namespace gguf {

// Host-side checks shared by the ops that read prepared planes.

// One plane argument of an op: the name its messages use, its dtype, and the
// K values per element.
struct PlaneSpec {
  const at::Tensor* tensor;
  const char* name;
  at::ScalarType dtype;
  int div;
};

inline void check_aligned(const at::Tensor& t, int align, const char* hint, const char* op, const char* name) {
  TORCH_CHECK(reinterpret_cast<uintptr_t>(t.data_ptr()) % align == 0, op, ": ", name, " must be ", align, hint);
}

// The split-K slice count S of planes [N, ..] (S = 1) or [S, N, ..], from the first.
inline int64_t plane_slices(const char* op, std::initializer_list<PlaneSpec> planes) {
  const at::Tensor& weights = *planes.begin()->tensor;
  TORCH_CHECK(weights.dim() == 2 || weights.dim() == 3, op, ": weights must be [N, ..] or split-K [S, N, ..]");
  return weights.dim() == 3 ? weights.size(0) : 1;
}

// Each of the S split-K slices of K holds whole `block`-value blocks. Divides
// rather than multiplying block * S, which overflows for the S of an expanded
// tensor.
inline void check_slice_blocks(const char* op, int64_t k, int block, int64_t slices) {
  TORCH_CHECK(
      k % block == 0 && (k / block) % slices == 0, op, ": each split-K slice must hold whole ", block, "-value blocks");
}

// A plane on the device of `output` (`device_of` names the tensor it comes from),
// not aliasing `output`, contiguous, of its dtype and kPlaneAlignment-aligned.
inline void check_plane(const char* op, const PlaneSpec& plane, const at::Tensor& output, const char* device_of) {
  const at::Tensor& t = *plane.tensor;
  TORCH_CHECK(t.device() == output.device(), op, ": ", plane.name, " must be on the ", device_of, " device");
  TORCH_CHECK(!t.is_alias_of(output), op, ": ", plane.name, " must not alias output");
  TORCH_CHECK(
      t.is_contiguous() && t.scalar_type() == plane.dtype, op, ": ", plane.name, " must be contiguous ", plane.dtype);
  check_aligned(t, kPlaneAlignment, kPlaneAlignmentHint, op, plane.name);
}

// Every plane as check_plane requires, and [N, K/div] or split-K [S, N, K/S/div]
// like the first plane.
inline void check_planes(
    const char* op,
    std::initializer_list<PlaneSpec> planes,
    const at::Tensor& output,
    const char* device_of,
    int64_t n,
    int64_t k,
    int64_t slices) {
  const at::Tensor& weights = *planes.begin()->tensor;
  for (const auto& plane : planes) {
    check_plane(op, plane, output, device_of);
    const at::Tensor& t = *plane.tensor;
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
}

// Every plane as check_plane requires, and [E, N, K/div]: the weights of E experts.
inline void check_expert_planes(
    const char* op,
    std::initializer_list<PlaneSpec> planes,
    const at::Tensor& output,
    const char* device_of,
    int64_t experts,
    int64_t n,
    int64_t k) {
  for (const auto& plane : planes) {
    check_plane(op, plane, output, device_of);
    const at::Tensor& t = *plane.tensor;
    TORCH_CHECK(
        t.dim() == 3 && t.size(0) == experts && t.size(1) == n && t.size(2) == k / plane.div,
        op,
        ": ",
        plane.name,
        " must be [E, N, K/",
        plane.div,
        "]");
  }
}

inline const uint8_t* bytes(const at::Tensor& t) {
  return static_cast<const uint8_t*>(t.data_ptr());
}

}  // namespace gguf
