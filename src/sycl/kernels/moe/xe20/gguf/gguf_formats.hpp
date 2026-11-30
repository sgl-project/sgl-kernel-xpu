/* Copyright 2026 SGLang Team. All Rights Reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cstdint>
#include <sycl/sycl.hpp>

namespace moe_w4a16 {

// Prepared GGUF weight formats: the layouts GGUFPrepare.cpp writes and the GGUF
// kernels (dequantize, GEMV, grouped GEMM) read.
//
// Every format keeps the GGUF block's bytes -- nothing is expanded -- split into
// planes that are K-contiguous per output row and block-local, so a [N, K] plane
// can also be stored as split-K slices [S, N, K/S] (K/S a multiple of the block).
//
//   Q8_0  weights int8 [N, K]          p0 scales fp16 [N, K/32]
//   Q4_K  weights 4-bit [N, K/2]       p0 block headers [N, K/256 * 16]
//   Q5_K  weights 4-bit [N, K/2]       p0 block headers [N, K/256 * 16]
//                                      p1 high bits [N, K/8]
//   Q6_K  weights 4-bit [N, K/2]       p0 group scales int8 [N, K/16]
//                                      p1 high bits [N, K/4]
//                                      p2 block scales fp16 [N, K/256]
//
// 4-bit weights hold the low nibbles of the codes, two adjacent values per byte
// (value 2j in the low nibble). A Q4_K/Q5_K block header is the GGUF one: FP16 d
// and dmin, then the 12 bytes of packed 6-bit group scales and minimums. The
// high-bit planes are ordered per 256-value block as [parity p][32-value group t]
// words -- 16 bits (Q5_K) or 32 bits (Q6_K) each -- whose bit (or 2-bit field) i
// is value 32t + 2i + p: the values a GEMM work-item holds for one column of one
// K tile, so its eight words for a block are one contiguous load.
namespace gguf {

enum class Kind { kQ8_0, kQ4K, kQ5K, kQ6K };

// GGUF's get_scale_min_k4: the 6-bit scale and minimum codes of 32-value group
// `group` (0..7) of a Q4_K/Q5_K block, from header words 1..3 (little-endian
// bytes 4..15). Branch-free, so it suits a group that differs across lanes, and
// folds to a few shifts when the group is a compile-time constant.
inline void kquant_scale_min(uint32_t w1, uint32_t w2, uint32_t w3, int group, uint32_t& scale, uint32_t& minimum) {
  const uint32_t shift = 8 * (group & 3);
  const uint32_t lows = w3 >> shift;  // bytes 8..11: low 4 bits of groups 4..7
  const bool low_group = group < 4;   // bytes 0..7 hold groups 0..3 and the high 2 bits of 4..7
  scale = low_group ? (w1 >> shift) & 63 : (lows & 15) | ((w1 >> (shift + 2)) & 48);
  minimum = low_group ? (w2 >> shift) & 63 : ((lows >> 4) & 15) | ((w2 >> (shift + 2)) & 48);
}

// The planes of a format besides the weights, as the bytes of one expert's
// [N, K] matrix (the grouped GEMM offsets them per expert).
struct Planes {
  const uint8_t* p0 = nullptr;
  const uint8_t* p1 = nullptr;
  const uint8_t* p2 = nullptr;
};

}  // namespace gguf

// Traits for the grouped GEMM. kKQuant: the weights are the low nibbles of a
// K-quant, else Q8_0's INT8 codes. kPlaneBlockBytes: bytes of p0, p1, p2 per 256
// values.
struct gguf_q8_0 {
  static constexpr const char* kJitName = "gguf_q8_0";
  static constexpr bool kKQuant = false;
  static constexpr gguf::Kind kKind = gguf::Kind::kQ8_0;
  static constexpr int kPlaneBlockBytes[3] = {16, 0, 0};  // one fp16 scale per 32 values
  using ElementB = int8_t;
};

struct gguf_q4_k {
  static constexpr const char* kJitName = "gguf_q4_k";
  static constexpr bool kKQuant = true;
  static constexpr gguf::Kind kKind = gguf::Kind::kQ4K;
  static constexpr int kPlaneBlockBytes[3] = {16, 0, 0};
  using ElementB = uint8_t;
};

struct gguf_q5_k {
  static constexpr const char* kJitName = "gguf_q5_k";
  static constexpr bool kKQuant = true;
  static constexpr gguf::Kind kKind = gguf::Kind::kQ5K;
  static constexpr int kPlaneBlockBytes[3] = {16, 32, 0};
  using ElementB = uint8_t;
};

struct gguf_q6_k {
  static constexpr const char* kJitName = "gguf_q6_k";
  static constexpr bool kKQuant = true;
  static constexpr gguf::Kind kKind = gguf::Kind::kQ6K;
  static constexpr int kPlaneBlockBytes[3] = {16, 64, 2};
  using ElementB = uint8_t;
};

// planes: the format's p0..p2 above, unused ones null.
template <class Format, class Policy, typename ElementA>
void gguf_launch(
    sycl::queue stream,
    const void* activations,
    const void* weights,
    const void* p0,
    const void* p1,
    const void* p2,
    void* outputs,
    const int gemm_n,
    const int gemm_k,
    const int* rows_per_expert,
    const int total_rows,
    const int num_experts,
    int32_t* atomic_buffer);

}  // namespace moe_w4a16
