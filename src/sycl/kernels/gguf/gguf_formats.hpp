/* Copyright 2026 SGLang Team. All Rights Reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cstdint>
#include <sycl/sycl.hpp>

namespace gguf {

// Prepared GGUF weight formats: the layouts GGUFPrepare.cpp writes and the GGUF
// kernels read.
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

// Every plane of a prepared weight must have a base address aligned to this many
// bytes: the 2D block loads of the grouped GEMM need it, and one number for every
// plane keeps prepare and the kernels that read the planes in agreement. A tensor
// from torch.empty satisfies it (the prepare Python wrappers allocate the planes
// that way); a view at an offset may not.
constexpr int kPlaneAlignment = 64;
constexpr const char* kPlaneAlignmentHint =
    "-byte aligned (a view at an offset may not be: pass a tensor from torch.empty, or .clone() the view)";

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

// Plane base addresses of a prepared weight, in the order of the table above.
struct Planes {
  const uint8_t* weights;
  const uint8_t* p0;
  const uint8_t* p1;
  const uint8_t* p2;
};

inline float half_bits(uint16_t bits) {
  return static_cast<float>(sycl::bit_cast<sycl::half>(bits));
}

// The scale and minimum of 32-value group `group` of Q4_K/Q5_K block `block`
// (block index within the meta plane), as d * scale code and dmin * minimum code.
// The 16-byte header is one vector load, aligned by the plane alignment.
static_assert(kPlaneAlignment % alignof(sycl::vec<uint32_t, 4>) == 0, "the header load needs 16-byte aligned planes");
inline void kquant_group_scale_min(const uint8_t* meta, int64_t block, int group, float& scale, float& minimum) {
  const sycl::vec<uint32_t, 4> header = *reinterpret_cast<const sycl::vec<uint32_t, 4>*>(meta + block * 16);
  uint32_t scale_code, min_code;
  kquant_scale_min(header[1], header[2], header[3], group, scale_code, min_code);
  scale = half_bits(static_cast<uint16_t>(header[0] & 0xffff)) * static_cast<float>(scale_code);
  minimum = half_bits(static_cast<uint16_t>(header[0] >> 16)) * static_cast<float>(min_code);
}

// The high-bit planes, read the way the layout above orders them. Word is
// uint16_t (Q5_K, 1 bit per value) or uint32_t (Q6_K, 2 bits per value).
//
// high_words: the parity 0 and parity 1 words of 32-value group `group` of block
// `block` (block index within the high-bit plane).
template <typename Word>
inline void high_words(const uint8_t* high, int64_t block, int group, uint32_t (&word)[2]) {
  const Word* words = reinterpret_cast<const Word*>(high) + block * 16 + group;
  word[0] = words[0];
  word[1] = words[8];
}

// high_bits: the high bits of value `v` (0..31) of the group whose words are `word`.
template <typename Word>
inline uint32_t high_bits(const uint32_t (&word)[2], int v) {
  constexpr int kBits = sizeof(Word) / 2;  // 1 or 2
  return (word[v & 1] >> (kBits * (v >> 1))) & ((1u << kBits) - 1);
}

}  // namespace gguf
