/* Copyright 2026 SGLang Team. All Rights Reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * B-side decode of the GGUF K-quants (Q4_K, Q5_K, Q6_K) for the GGUF grouped
 * GEMM (gemm.hpp), from the prepared planes described in sycl/kernels/gguf/gguf_formats.hpp.
 *
 * The low nibbles are the uint4 B tensor and arrive through the usual 2D block
 * copy. What a K-quant adds -- high bits, group scales, block scales -- changes
 * per 256-value block, so it is loaded once per block (Block) and the k-loop is
 * run as blocks of eight 32-value tiles with that state invariant inside: kept in
 * a flat loop and refreshed every eighth tile, the carried registers cost phi
 * copies at every branch join, and loaded per tile they cost up to 1.7x at large
 * M. Per tile, the group's scale is picked from the block state and the uint4 ->
 * bf16/fp16 conversion is replaced by one that also merges the high bits and
 * applies the scale (Decoder::reorder).
 */
#pragma once

#include <cute/tensor.hpp>
#include <sycl/ext/oneapi/experimental/prefetch.hpp>
#include <sycl/sycl.hpp>

#include "formats.hpp"

namespace moe_w4a16::gguf_grouped {

using namespace cute;

// The conversion works in the bit pattern of a magic-biased value: bf16 128 + q
// is 0x4300 | q and fp16 1024 + q is 0x6400 | q for q < 128, so merging the high
// bits into the nibble is integer work and removing the bias is exact.
//
// It replaces cute's VV uint4 reorder atom for atom (see Decoder::reorder): the
// same nibble expansion into 4 GRFs of words per 8 values a work-item holds, after
// which GRF i holds fragment value i of both channels of the work-item (the
// fragment index being 2 * i + channel, channel 0 in the low 16 words). Per GRF:
//
//   T = (high >> s) & mask | magic        the value's high bits at bit 4 (Q5_K: 1
//   v = (T & ~0xF) | (nibble & 0xF)       bit, Q6_K: 2), from the two channels'
//                                         high words in adjacent registers
//                                         (Q4_K: v = magic | nibble)
// then, with a single rounding:
//   bf16, Q4_K/Q5_K: v = (float)v * scale + bias, bias = -min - 128 * scale, in
//                    f32 (bf16 has no arithmetic of its own; a mixed-mode mad
//                    writes the bf16 result); rounding bias to f32 adds at most
//                    2^-17 * scale + 2^-24 * |min|
//   fp16, Q4_K/Q5_K: v = (v - 1024) * scale - min, in fp16 (the subtraction is
//                    exact, then one SIMD32 mad over both channels; a mixed-mode
//                    mad cannot write fp16 directly), scale and min rounded to fp16
//                    as the W4A16 fp16 path rounds its scales
//   Q6_K:            v = (v - (magic + 32)) * scale    (q - 32 is exact)
// The fp16 steps come as one SIMD32 instruction over both channels or as two
// independent SIMD16 halves (kSimd16): with only the M = 8 tile's few dpas to
// hide behind, Q5_K's and Q6_K's longer per-GRF chains run faster split
// (~15% at M <= 8); otherwise SIMD32 is faster.
#define SGL_KQ_EXPAND                                                     \
  "shr (M1_NM, 32) OUT_UW(0,0)<1> IN_UB(0,0)<4;2,0> SHIFTS(0,0)<0;2,1>\n" \
  "shr (M1_NM, 32) OUT_UW(1,0)<1> IN_UB(0,1)<4;2,0> SHIFTS(0,0)<0;2,1>\n" \
  "shr (M1_NM, 32) OUT_UW(2,0)<1> IN_UB(0,2)<4;2,0> SHIFTS(0,0)<0;2,1>\n" \
  "shr (M1_NM, 32) OUT_UW(3,0)<1> IN_UB(0,3)<4;2,0> SHIFTS(0,0)<0;2,1>\n"
#define SGL_KQ_DECLS(T)                                       \
  ".decl IN_UB v_type=G type=UB num_elts=64 alias=<%1,0>\n"   \
  ".decl OUT_UW v_type=G type=UW num_elts=128 alias=<%0,0>\n" \
  ".decl OUT_T v_type=G type=" T                              \
  " num_elts=128 alias=<%0,0>\n"                              \
  ".decl SHIFTS v_type=G type=UW num_elts=2 alias=<%2,0>\n"
// Q4_K: no high bits.
#define SGL_KQ_MAGIC(R, MAGIC) "bfn.xCA (M1_NM, 32) OUT_UW(" #R ",0)<1> " MAGIC ":uw OUT_UW(" #R ",0)<1;1,0> 0xF:uw\n"
// High bits of the GRF's value at bit 4. HALF: which 16-bit half of the high
// words holds them (Q6_K values i >= 8); SHOP/SH: the shift that gets them there.
#define SGL_KQ_HIGH(R, HALF, SHOP, SH, MASK, MAGIC)                                     \
  SHOP " (M1_NM, 32) T_UW(" #R ",0)<1> H_UW(0," #HALF ")<2;1,0> " #SH                   \
       ":uw\n"                                                                          \
       "bfn.xF8 (M1_NM, 32) T_UW(" #R ",0)<1> T_UW(" #R ",0)<1;1,0> " MASK ":uw " MAGIC \
       ":uw\n"                                                                          \
       "bfn.xCA (M1_NM, 32) OUT_UW(" #R ",0)<1> T_UW(" #R ",0)<1;1,0> OUT_UW(" #R ",0)<1;1,0> 0xF:uw\n"
// Q4_K/Q5_K, one group per channel per tile.
#define SGL_KQ_AFFINE_BF(R)                                  \
  "mov (M1_NM, 16) F_F(0,0)<1> OUT_T(" #R                    \
  ",0)<1;1,0>\n"                                             \
  "mov (M1_NM, 16) F_F(1,0)<1> OUT_T(" #R                    \
  ",16)<1;1,0>\n"                                            \
  "mad (M1_NM, 16) OUT_T(" #R                                \
  ",0)<1> F_F(0,0)<1;1,0> S_F(0,0)<1;1,0> B_F(0,0)<1;1,0>\n" \
  "mad (M1_NM, 16) OUT_T(" #R ",16)<1> F_F(1,0)<1;1,0> S_F(1,0)<1;1,0> B_F(1,0)<1;1,0>\n"
#define SGL_KQ_AFFINE_HF(R)                      \
  "add (M1_NM, 32) OUT_T(" #R ",0)<1> OUT_T(" #R \
  ",0)<1;1,0> 0xE400:hf\n" /* -1024 */           \
  "mad (M1_NM, 32) OUT_T(" #R ",0)<1> OUT_T(" #R ",0)<1;1,0> S_F(0,0)<1;1,0> B_F(0,0)<1;1,0>\n"
// The same as two independent SIMD16 halves, one per channel.
#define SGL_KQ_AFFINE_HF16(R)                     \
  "add (M1_NM, 16) OUT_T(" #R ",0)<1> OUT_T(" #R  \
  ",0)<1;1,0> 0xE400:hf\n"                        \
  "add (M1_NM, 16) OUT_T(" #R ",16)<1> OUT_T(" #R \
  ",16)<1;1,0> 0xE400:hf\n"                       \
  "mad (M1_NM, 16) OUT_T(" #R ",0)<1> OUT_T(" #R  \
  ",0)<1;1,0> S_F(0,0)<1;1,0> B_F(0,0)<1;1,0>\n"  \
  "mad (M1_NM, 16) OUT_T(" #R ",16)<1> OUT_T(" #R ",16)<1;1,0> S_F(0,16)<1;1,0> B_F(0,16)<1;1,0>\n"
// Q6_K, two 16-value groups per tile: G is the GRF's group, S0/S1 the rows of its
// two channels' f32 scales.
#define SGL_KQ6_SCALE_BF(R, G, S0, S1)                                 \
  "add (M1_NM, 32) OUT_T(" #R ",0)<1> OUT_T(" #R                       \
  ",0)<1;1,0> 0xC3200000:f\n" /* -(128 + 32) */                        \
  "mul (M1_NM, 16) OUT_T(" #R ",0)<1> OUT_T(" #R ",0)<1;1,0> S_F(" #S0 \
  ",0)<1;1,0>\n"                                                       \
  "mul (M1_NM, 16) OUT_T(" #R ",16)<1> OUT_T(" #R ",16)<1;1,0> S_F(" #S1 ",0)<1;1,0>\n"
#define SGL_KQ6_SCALE_HF(R, G, S0, S1)           \
  "add (M1_NM, 32) OUT_T(" #R ",0)<1> OUT_T(" #R \
  ",0)<1;1,0> 0xE420:hf\n" /* -(1024 + 32) */    \
  "mul (M1_NM, 32) OUT_T(" #R ",0)<1> OUT_T(" #R ",0)<1;1,0> S_F(" #G ",0)<1;1,0>\n"
#define SGL_KQ6_SCALE_HF16(R, G, S0, S1)                              \
  "add (M1_NM, 16) OUT_T(" #R ",0)<1> OUT_T(" #R                      \
  ",0)<1;1,0> 0xE420:hf\n"                                            \
  "add (M1_NM, 16) OUT_T(" #R ",16)<1> OUT_T(" #R                     \
  ",16)<1;1,0> 0xE420:hf\n"                                           \
  "mul (M1_NM, 16) OUT_T(" #R ",0)<1> OUT_T(" #R ",0)<1;1,0> S_F(" #G \
  ",0)<1;1,0>\n"                                                      \
  "mul (M1_NM, 16) OUT_T(" #R ",16)<1> OUT_T(" #R ",16)<1;1,0> S_F(" #G ",16)<1;1,0>\n"

// Atom t produces fragment values i = 4t .. 4t+3, in GRFs R = 0 .. 3.
// Q4_K
#define SGL_KQ4_ATOM(M, AFF) \
  SGL_KQ_MAGIC(0, M)         \
  AFF(0) SGL_KQ_MAGIC(1, M) AFF(1) SGL_KQ_MAGIC(2, M) AFF(2) SGL_KQ_MAGIC(3, M) AFF(3)
// Q5_K: bit i of the channel's 16-bit tile word.
#define SGL_KQ5_GRF(R, SHOP, SH, M, AFF) SGL_KQ_HIGH(R, 0, SHOP, SH, "0x10", M) AFF(R)
#define SGL_KQ5_ATOM0(M, AFF)      \
  SGL_KQ5_GRF(0, "shl", 4, M, AFF) \
  SGL_KQ5_GRF(1, "shl", 3, M, AFF) \
  SGL_KQ5_GRF(2, "shl", 2, M, AFF) SGL_KQ5_GRF(3, "shl", 1, M, AFF)
#define SGL_KQ5_ATOM1(M, AFF)      \
  SGL_KQ5_GRF(0, "shr", 0, M, AFF) \
  SGL_KQ5_GRF(1, "shr", 1, M, AFF) \
  SGL_KQ5_GRF(2, "shr", 2, M, AFF) SGL_KQ5_GRF(3, "shr", 3, M, AFF)
#define SGL_KQ5_ATOM2(M, AFF)      \
  SGL_KQ5_GRF(0, "shr", 4, M, AFF) \
  SGL_KQ5_GRF(1, "shr", 5, M, AFF) \
  SGL_KQ5_GRF(2, "shr", 6, M, AFF) SGL_KQ5_GRF(3, "shr", 7, M, AFF)
#define SGL_KQ5_ATOM3(M, AFF)      \
  SGL_KQ5_GRF(0, "shr", 8, M, AFF) \
  SGL_KQ5_GRF(1, "shr", 9, M, AFF) \
  SGL_KQ5_GRF(2, "shr", 10, M, AFF) SGL_KQ5_GRF(3, "shr", 11, M, AFF)
// Q6_K: bits 2(i%8)..+1 of the low (i < 8) or high half of the channel's word.
// Fragment values i < 8 are the tile's first 16-value group, in the B fragment
// order of cute's VV reorder; Decoder::reorder static_asserts that order.
#define SGL_KQ6_GRF(R, HALF, SHOP, SH, M, SC, G, S0, S1) SGL_KQ_HIGH(R, HALF, SHOP, SH, "0x30", M) SC(R, G, S0, S1)
#define SGL_KQ6_ATOM0(M, SC)                  \
  SGL_KQ6_GRF(0, 0, "shl", 4, M, SC, 0, 0, 1) \
  SGL_KQ6_GRF(1, 0, "shl", 2, M, SC, 0, 0, 1) \
  SGL_KQ6_GRF(2, 0, "shr", 0, M, SC, 0, 0, 1) SGL_KQ6_GRF(3, 0, "shr", 2, M, SC, 0, 0, 1)
#define SGL_KQ6_ATOM1(M, SC)                  \
  SGL_KQ6_GRF(0, 0, "shr", 4, M, SC, 0, 0, 1) \
  SGL_KQ6_GRF(1, 0, "shr", 6, M, SC, 0, 0, 1) \
  SGL_KQ6_GRF(2, 0, "shr", 8, M, SC, 0, 0, 1) SGL_KQ6_GRF(3, 0, "shr", 10, M, SC, 0, 0, 1)
#define SGL_KQ6_ATOM2(M, SC)                  \
  SGL_KQ6_GRF(0, 1, "shl", 4, M, SC, 1, 2, 3) \
  SGL_KQ6_GRF(1, 1, "shl", 2, M, SC, 1, 2, 3) \
  SGL_KQ6_GRF(2, 1, "shr", 0, M, SC, 1, 2, 3) SGL_KQ6_GRF(3, 1, "shr", 2, M, SC, 1, 2, 3)
#define SGL_KQ6_ATOM3(M, SC)                  \
  SGL_KQ6_GRF(0, 1, "shr", 4, M, SC, 1, 2, 3) \
  SGL_KQ6_GRF(1, 1, "shr", 6, M, SC, 1, 2, 3) \
  SGL_KQ6_GRF(2, 1, "shr", 8, M, SC, 1, 2, 3) SGL_KQ6_GRF(3, 1, "shr", 10, M, SC, 1, 2, 3)

// Operands: %0 dst words, %1 src nibble bytes, %2 nibble shifts, then
// Q4_K: %3 scale, %4 bias; Q5_K: %3 high words, %4 scale, %5 bias;
// Q6_K: %3 high words, %4 scales. ST: the scale/bias type, F (bf16 A) or HF.
#define SGL_KQ4_ASM(T, ST, BODY)                                                                         \
  asm("{\n" SGL_KQ_DECLS(T) ".decl S_F v_type=G type=" ST                                                \
                            " num_elts=32 alias=<%3,0>\n"                                                \
                            ".decl B_F v_type=G type=" ST                                                \
                            " num_elts=32 alias=<%4,0>\n"                                                \
                            ".decl F_F v_type=G type=F num_elts=32 align=GRF\n" SGL_KQ_EXPAND BODY "}\n" \
      : "=rw"(dst)                                                                                       \
      : "rw"(src), "rw.u"(kShifts), "rw"(tile.scale), "rw"(tile.bias))
#define SGL_KQ5_ASM(T, ST, BODY) \
  asm("{\n" SGL_KQ_DECLS(T) ".decl H_UW v_type=G type=UW num_elts=64 alias=<%3,0>\n"         \
      ".decl S_F v_type=G type=" ST " num_elts=32 alias=<%4,0>\n"                            \
      ".decl B_F v_type=G type=" ST " num_elts=32 alias=<%5,0>\n"                            \
      ".decl T_UW v_type=G type=UW num_elts=128 align=GRF\n"                                 \
      ".decl F_F v_type=G type=F num_elts=32 align=GRF\n" SGL_KQ_EXPAND BODY "}\n"            \
      : "=rw"(dst)                                                                           \
      : "rw"(src), "rw.u"(kShifts), "rw"(tile.high), "rw"(tile.scale), "rw"(tile.bias))
#define SGL_KQ6_ASM(T, ST, BODY) \
  asm("{\n" SGL_KQ_DECLS(T) ".decl H_UW v_type=G type=UW num_elts=64 alias=<%3,0>\n"         \
      ".decl S_F v_type=G type=" ST " num_elts=64 alias=<%4,0>\n"                            \
      ".decl T_UW v_type=G type=UW num_elts=128 align=GRF\n" SGL_KQ_EXPAND BODY "}\n"         \
      : "=rw"(dst)                                                                           \
      : "rw"(src), "rw.u"(kShifts), "rw"(tile.high), "rw"(tile.scale))

// Per-tile operands of the conversion, for the two channels of a work-item. The
// scales are f32 for bf16 A and fp16 bit patterns for fp16 A (see above).
template <typename TA>
using KQScale2 = std::conditional_t<std::is_same_v<TA, bfloat16_t>, intel::float2, intel::ushort2>;
template <typename TA>
using KQScale4 = std::conditional_t<std::is_same_v<TA, bfloat16_t>, intel::float4, intel::ushort4>;

template <typename TA>
struct TileQ4 {
  KQScale2<TA> scale;  // per channel
  KQScale2<TA> bias;   // bf16: -min - 128 * scale; fp16: -min
};
template <typename TA>
struct TileQ5 {
  intel::uint2 high;  // the tile's 16-bit word of each channel, in the low half
  KQScale2<TA> scale;
  KQScale2<TA> bias;
};
template <typename TA>
struct TileQ6 {
  intel::uint2 high;   // the tile's 32-bit word of each channel
  KQScale4<TA> scale;  // channel 0 group 0, channel 1 group 0, channel 0 group 1, channel 1 group 1
};

template <::gguf::Format K, int Atom, typename TA, bool kSimd16, class Tile>
CUTE_DEVICE void kquant_reorder_atom(intel::uchar4 const& src, intel::ushort8& dst, Tile const& tile) {
#if defined(__SYCL_DEVICE_ONLY__) && defined(SYCL_INTEL_TARGET)
  static_assert(std::is_same_v<TA, bfloat16_t> || std::is_same_v<TA, half_t>, "GGUF K-quants need bf16 or fp16 A");
  constexpr bool kBF16 = std::is_same_v<TA, bfloat16_t>;
  const uint32_t kShifts = 0x00040000;  // low nibble, high nibble
  if constexpr (K == ::gguf::Format::kQ4K) {
    if constexpr (kBF16) {
      SGL_KQ4_ASM("BF", "F", SGL_KQ4_ATOM("0x4300", SGL_KQ_AFFINE_BF));
    } else if constexpr (kSimd16) {
      SGL_KQ4_ASM("HF", "HF", SGL_KQ4_ATOM("0x6400", SGL_KQ_AFFINE_HF16));
    } else {
      SGL_KQ4_ASM("HF", "HF", SGL_KQ4_ATOM("0x6400", SGL_KQ_AFFINE_HF));
    }
  } else if constexpr (K == ::gguf::Format::kQ5K) {
#define SGL_KQ5_CASE(T, ST, M, AFF)                                   \
  if constexpr (Atom == 0) SGL_KQ5_ASM(T, ST, SGL_KQ5_ATOM0(M, AFF)); \
  if constexpr (Atom == 1) SGL_KQ5_ASM(T, ST, SGL_KQ5_ATOM1(M, AFF)); \
  if constexpr (Atom == 2) SGL_KQ5_ASM(T, ST, SGL_KQ5_ATOM2(M, AFF)); \
  if constexpr (Atom == 3) SGL_KQ5_ASM(T, ST, SGL_KQ5_ATOM3(M, AFF));
    if constexpr (kBF16) {
      SGL_KQ5_CASE("BF", "F", "0x4300", SGL_KQ_AFFINE_BF)
    } else if constexpr (kSimd16) {
      SGL_KQ5_CASE("HF", "HF", "0x6400", SGL_KQ_AFFINE_HF16)
    } else {
      SGL_KQ5_CASE("HF", "HF", "0x6400", SGL_KQ_AFFINE_HF)
    }
#undef SGL_KQ5_CASE
  } else {
#define SGL_KQ6_CASE(T, ST, M, SC)                                   \
  if constexpr (Atom == 0) SGL_KQ6_ASM(T, ST, SGL_KQ6_ATOM0(M, SC)); \
  if constexpr (Atom == 1) SGL_KQ6_ASM(T, ST, SGL_KQ6_ATOM1(M, SC)); \
  if constexpr (Atom == 2) SGL_KQ6_ASM(T, ST, SGL_KQ6_ATOM2(M, SC)); \
  if constexpr (Atom == 3) SGL_KQ6_ASM(T, ST, SGL_KQ6_ATOM3(M, SC));
    if constexpr (kBF16) {
      SGL_KQ6_CASE("BF", "F", "0x4300", SGL_KQ6_SCALE_BF)
    } else if constexpr (kSimd16) {
      SGL_KQ6_CASE("HF", "HF", "0x6400", SGL_KQ6_SCALE_HF16)
    } else {
      SGL_KQ6_CASE("HF", "HF", "0x6400", SGL_KQ6_SCALE_HF)
    }
#undef SGL_KQ6_CASE
  }
#else
  (void)src;
  (void)dst;
  (void)tile;
  CUTE_INVALID_CONTROL_PATH("the GGUF K-quant decode needs an Xe device");
#endif
}

#undef SGL_KQ_EXPAND
#undef SGL_KQ_DECLS
#undef SGL_KQ_MAGIC
#undef SGL_KQ_HIGH
#undef SGL_KQ_AFFINE_BF
#undef SGL_KQ_AFFINE_HF
#undef SGL_KQ_AFFINE_HF16
#undef SGL_KQ6_SCALE_BF
#undef SGL_KQ6_SCALE_HF
#undef SGL_KQ6_SCALE_HF16
#undef SGL_KQ4_ATOM
#undef SGL_KQ5_GRF
#undef SGL_KQ5_ATOM0
#undef SGL_KQ5_ATOM1
#undef SGL_KQ5_ATOM2
#undef SGL_KQ5_ATOM3
#undef SGL_KQ6_GRF
#undef SGL_KQ6_ATOM0
#undef SGL_KQ6_ATOM1
#undef SGL_KQ6_ATOM2
#undef SGL_KQ6_ATOM3
#undef SGL_KQ4_ASM
#undef SGL_KQ5_ASM
#undef SGL_KQ6_ASM

// The block state and decode of one work-item's two B columns (channels).
template <class Format, typename TA>
struct Decoder {
  static constexpr ::gguf::Format kFormat = Format::kFormat;
  static constexpr bool kQ6 = kFormat == ::gguf::Format::kQ6K;
  static constexpr bool kQ5 = kFormat == ::gguf::Format::kQ5K;
  static constexpr bool kBF16 = std::is_same_v<TA, bfloat16_t>;
  using Tile = std::conditional_t<kQ6, TileQ6<TA>, std::conditional_t<kQ5, TileQ5<TA>, TileQ4<TA>>>;

  // A tile scale operand: f32 for bf16 A, fp16 bits for fp16 A. fp16 assumes the
  // group scale and minimum are finite in fp16: |d|, |dmin| <= 1039 (Q4_K, Q5_K) and
  // |d| <= 511.75 (Q6_K), so that d times the largest code (63, -128) is <= 65504.
  static CUTE_DEVICE auto scale_operand(float value) {
    if constexpr (kBF16) {
      return value;
    } else {
      return sycl::bit_cast<uint16_t>(static_cast<sycl::half>(value));
    }
  }

  // One 256-value block of both channels.
  struct Block {
    intel::uint4 meta[2];             // Q4_K/Q5_K block header; Q6_K 16 int8 group scales
    intel::uint4 high5[kQ5 ? 2 : 1];  // Q5_K: this work-item's parity, one 16-bit word per tile
    intel::uint8 high6[kQ6 ? 2 : 1];  // Q6_K: this work-item's parity, one word per tile
    float d[2];                       // block scale
    float dmin[kQ6 ? 1 : 2];          // Q4_K/Q5_K block minimum scale
  };

  const intel::uint4* meta_ptr[2];
  const intel::uint4* high5_ptr[kQ5 ? 2 : 1];
  const intel::uint8* high6_ptr[kQ6 ? 2 : 1];
  const sycl::half* d_ptr[kQ6 ? 2 : 1];

  // col: each channel's column, already clamped to the expert's N; blocks: per
  // column; parity: this work-item's (lane & 1).
  CUTE_DEVICE Decoder(::gguf::Planes const& planes, const int (&col)[2], int blocks, int parity) {
    CUTLASS_PRAGMA_UNROLL
    for (int c = 0; c < 2; ++c) {
      const int64_t block0 = static_cast<int64_t>(col[c]) * blocks;
      meta_ptr[c] = reinterpret_cast<const intel::uint4*>(planes.p0) + block0;
      if constexpr (kQ5) {
        high5_ptr[c] = reinterpret_cast<const intel::uint4*>(planes.p1) + block0 * 2 + parity;
      }
      if constexpr (kQ6) {
        high6_ptr[c] = reinterpret_cast<const intel::uint8*>(planes.p1) + block0 * 2 + parity;
        d_ptr[c] = reinterpret_cast<const sycl::half*>(planes.p2) + block0;
      }
    }
  }

  CUTE_DEVICE Block load(int b) const {
    Block block;
    CUTLASS_PRAGMA_UNROLL
    for (int c = 0; c < 2; ++c) {
      block.meta[c] = meta_ptr[c][b];
      if constexpr (kQ6) {
        block.high6[c] = high6_ptr[c][2 * b];
        block.d[c] = static_cast<float>(d_ptr[c][b]);
      } else {
        const uint32_t d_dmin = block.meta[c][0];
        block.d[c] = static_cast<float>(sycl::bit_cast<sycl::half>(static_cast<uint16_t>(d_dmin & 0xffff)));
        block.dmin[c] = static_cast<float>(sycl::bit_cast<sycl::half>(static_cast<uint16_t>(d_dmin >> 16)));
        if constexpr (kQ5) {
          block.high5[c] = high5_ptr[c][2 * b];
        }
      }
    }
    return block;
  }

  CUTE_DEVICE void prefetch(int b) const {
    namespace syclex = sycl::ext::oneapi::experimental;
    CUTLASS_PRAGMA_UNROLL
    for (int c = 0; c < 2; ++c) {
      syclex::prefetch(meta_ptr[c] + b);
      if constexpr (kQ5) {
        syclex::prefetch(high5_ptr[c] + 2 * b);
      }
      if constexpr (kQ6) {
        syclex::prefetch(high6_ptr[c] + 2 * b);
        syclex::prefetch(d_ptr[c] + b);
      }
    }
  }

  // The operands of tile G (= k_tile % 8) of the block.
  template <int G>
  CUTE_DEVICE Tile tile(Block const& block) const {
    Tile tile;
    if constexpr (kQ6) {
      float scale[2][2];  // [group][channel]
      CUTLASS_PRAGMA_UNROLL
      for (int c = 0; c < 2; ++c) {
        const uint32_t pair = block.meta[c][G / 2] >> ((G % 2) * 16);
        scale[0][c] = block.d[c] * static_cast<float>(static_cast<int8_t>(pair & 0xff));
        scale[1][c] = block.d[c] * static_cast<float>(static_cast<int8_t>((pair >> 8) & 0xff));
        tile.high[c] = block.high6[c][G];
      }
      tile.scale[0] = scale_operand(scale[0][0]);
      tile.scale[1] = scale_operand(scale[0][1]);
      tile.scale[2] = scale_operand(scale[1][0]);
      tile.scale[3] = scale_operand(scale[1][1]);
    } else {
      CUTLASS_PRAGMA_UNROLL
      for (int c = 0; c < 2; ++c) {
        uint32_t sc, mn;
        ::gguf::kquant_scale_min(block.meta[c][1], block.meta[c][2], block.meta[c][3], G, sc, mn);
        const float scale = block.d[c] * static_cast<float>(sc);
        const float minimum = block.dmin[c] * static_cast<float>(mn);
        tile.scale[c] = scale_operand(scale);
        // bf16 converts the magic-biased 128 + q, fp16 first subtracts its 1024.
        tile.bias[c] = scale_operand(kBF16 ? -minimum - 128.0f * scale : -minimum);
        if constexpr (kQ5) {
          tile.high[c] = block.high5[c][G / 2] >> ((G % 2) * 16);
        }
      }
    }
    return tile;
  }

  // cute::reorder(src, dst) of the uint4 B fragment, decoding tile `tile`;
  // kSimd16: the fp16 steps as SIMD16 halves (see kquant_reorder_atom).
  template <bool kSimd16, class SrcFrag, class DstFrag>
  CUTE_DEVICE void reorder(SrcFrag const& src, DstFrag& dst, Tile const& tile) const {
    using SType = typename SrcFrag::element_type;
    auto sl0 = cute::detail::subbyte_sg_tv_swizzle<SType>(project_strides(src.tv_layout()));
    auto dl0 = cute::detail::subbyte_sg_tv_swizzle<TA>(project_strides(dst.tv_layout()));
    static_assert(
        std::is_same_v<decltype(choose_xe_reorder_impl<SType, TA>(sl0, dl0)), Xe_Reorder<ReorderKind::VV, uint4_t, TA>>,
        "the GGUF K-quant decode replaces cute's VV uint4 reorder atom");
    using SL = decltype(sl0);
    constexpr int values = size(SL{}) / size<0>(SL{});
    static_assert(values == 32, "the GGUF K-quant decode expects 32 B values per work-item");
    // The scales are picked per (channel, K group) from the B fragment's (N, K)
    // coordinates as the decode assumes them, so pin those: in every lane,
    // fragment value v must be in the column of channel v % 2, which gemm.hpp
    // loads as lane / 2 + 8 * channel of the 16-column n-block; and for Q6_K,
    // whose SGL_KQ6_ATOM* scale values 0 .. 15 (i < 8 of both channels) by the
    // tile's first 16-value group, at K 0 .. 15 of the tile for v < 16.
    using TV = decltype(dst.tv_layout());
    for_each(make_int_sequence<intel::_SGSize::value>{}, [](auto lane) {
      for_each(make_int_sequence<values>{}, [lane](auto v) {
        constexpr int l = decltype(lane)::value, i = decltype(v)::value;
        constexpr int n = decltype(get<0>(TV{}(lane, v)))::value;
        constexpr int k = decltype(get<1>(TV{}(lane, v)))::value;
        static_assert(n == l / 2 + 8 * (i % 2), "K-quant fragment value v must be in the column of channel v % 2");
        static_assert(!kQ6 || k / 16 == i / 16, "Q6_K fragment values 0 .. 15 must be the tile's K 0 .. 15");
      });
    });
    auto rlayout = coalesce(composition(right_inverse(dl0), sl0));
    auto vrlayout = composition(
        composition(Layout<Shape<intel::_SGSize, Int<values>>, Stride<_0, _1>>{}, rlayout),
        Layout<Shape<_1, Int<values>>, Stride<_0, intel::_SGSize>>{});
    for_each(make_int_sequence<values / 8>{}, [&](auto t) {
      constexpr int sv = decltype(t)::value * 8;
      constexpr int dv = decltype(vrlayout(Int<sv>{}))::value;
      static_assert(dv % 8 == 0, "a reorder atom must produce whole fragment values 4t .. 4t+3");
      auto pS = recast_ptr<intel::uchar4>(src.data() + sv);
      auto pD = recast_ptr<intel::ushort8>(dst.data() + dv);
      kquant_reorder_atom<kFormat, dv / 8, TA, kSimd16>(*pS, *pD, tile);
    });
  }
};

}  // namespace moe_w4a16::gguf_grouped
