/* Copyright 2026 SGLang Team. All Rights Reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cstdint>
#include <sycl/sycl.hpp>

#include "sycl/kernels/gguf/gguf_formats.hpp"

namespace moe_w4a16 {

// Format traits of the GGUF grouped GEMM, over the prepared planes of
// sycl/kernels/gguf/gguf_formats.hpp. kKQuant: B is a K-quant's low nibbles
// (uint4), else Q8_0's int8 codes. kPlaneBlockBytes: bytes of p0, p1, p2 per 256
// values, which give each expert's offset into a plane.
struct gguf_q8_0 {
  static constexpr const char* kJitName = "gguf_q8_0";
  static constexpr ::gguf::Format kFormat = ::gguf::Format::kQ8_0;
  static constexpr bool kKQuant = false;
  static constexpr int kPlaneBlockBytes[3] = {16, 0, 0};  // one fp16 scale per 32 values
  using ElementB = int8_t;
};

struct gguf_q4_k {
  static constexpr const char* kJitName = "gguf_q4_k";
  static constexpr ::gguf::Format kFormat = ::gguf::Format::kQ4K;
  static constexpr bool kKQuant = true;
  static constexpr int kPlaneBlockBytes[3] = {16, 0, 0};
  using ElementB = uint8_t;
};

struct gguf_q5_k {
  static constexpr const char* kJitName = "gguf_q5_k";
  static constexpr ::gguf::Format kFormat = ::gguf::Format::kQ5K;
  static constexpr bool kKQuant = true;
  static constexpr int kPlaneBlockBytes[3] = {16, 32, 0};
  using ElementB = uint8_t;
};

struct gguf_q6_k {
  static constexpr const char* kJitName = "gguf_q6_k";
  static constexpr ::gguf::Format kFormat = ::gguf::Format::kQ6K;
  static constexpr bool kKQuant = true;
  static constexpr int kPlaneBlockBytes[3] = {16, 64, 2};
  using ElementB = uint8_t;
};

// Tiles past the last one that the work-stealing scheduler (grouped_gemm.hpp)
// can index: each work-group's last steal may start past the last tile, and
// later steals only go further, so at most StealChunk x work-groups. The host
// keeps this many tiles of room below the 32-bit limit.
constexpr int64_t kGGUFStealOvershoot = int64_t{1} << 16;
// The same per Xe core, which runs 512 work-items' worth of work-groups: at most
// StealChunk x 512 / work-group size, static_asserted for every launch policy.
// The host checks Xe cores x this against kGGUFStealOvershoot.
constexpr int64_t kGGUFStealOvershootPerXeCore = 16;

// planes: every expert's [E, N, ..] planes, unused ones null. atomic_buffer: one
// int32, zero on entry (the work-stealing counter).
template <class Format, class Policy, typename ElementA>
void gguf_launch(
    sycl::queue stream,
    const void* activations,
    ::gguf::Planes planes,
    void* outputs,
    const int gemm_n,
    const int gemm_k,
    const int* rows_per_expert,
    const int total_rows,
    const int num_experts,
    int32_t* atomic_buffer);

}  // namespace moe_w4a16
