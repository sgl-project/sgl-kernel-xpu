/* Copyright 2026 SGLang Team. All Rights Reserved.
 * SPDX-License-Identifier: Apache-2.0
 * Prepare raw GGUF blocks into the planes of gguf_formats.hpp, once at load time.
 * Lossless: every byte of a block lands in exactly one plane.
 */

#include <ATen/ATen.h>
#include <c10/core/DeviceGuard.h>
#include <c10/xpu/XPUStream.h>
#include <torch/all.h>

#include <cstdint>
#include <sycl/sycl.hpp>

#include "sgl_kernel_export.h"
#include "sgl_kernel_ops.h"
#include "sycl/Utils.h"
#include "sycl/kernels/gguf/gguf_formats.hpp"

namespace {

constexpr int kQ4KValuesPerBlock = 256;
constexpr int kQ4KBytesPerBlock = 144;
constexpr int kQ4KGroupsPerBlock = 8;
constexpr int kQ4KValuesPerGroup = 32;
constexpr int kQ4KPackedBytesPerBlock = kQ4KValuesPerBlock / 2;
constexpr int kQ80ValuesPerBlock = 32;
constexpr int kQ80BytesPerBlock = 34;
constexpr int kQ6KValuesPerBlock = 256;
constexpr int kQ6KBytesPerBlock = 210;
constexpr int kQ6KScaleGroupsPerBlock = 16;
constexpr int kQ5KValuesPerBlock = 256;
constexpr int kQ5KBytesPerBlock = 176;
constexpr int kQ5KGroupsPerBlock = 8;

class GGUFQ4KPrepareKernel;
class GGUFQ80PrepareKernel;
class GGUFQ6KPrepareKernel;
class GGUFQ5KPrepareKernel;

// The planes are gguf::kPlaneAlignment-aligned and the kernels write them at
// offsets that are multiples of the store width, so each plane store is one
// aligned store of up to 16 bytes.
using Bytes16 = sycl::vec<uint8_t, 16>;
static_assert(gguf::kPlaneAlignment % alignof(Bytes16) == 0, "the plane stores need 16-byte aligned planes");

// raw has no alignment requirement, and Q8_0 (34-byte) and Q6_K (210-byte) blocks
// are not 4-byte multiples, so every read of raw is kept a byte load: a volatile
// read cannot be merged with its neighbours into a 2- or 4-byte load, which would
// be misaligned whenever raw or the block is, and then slow.
inline uint8_t raw_byte(const volatile uint8_t* src) {
  return *src;
}

inline uint16_t load_u16(const uint8_t* src) {
  return static_cast<uint16_t>(raw_byte(src)) | (static_cast<uint16_t>(raw_byte(src + 1)) << 8);
}

// The nibbles at `shift` of 32 raw bytes, packed two adjacent values per byte
// (value 2i in the low nibble).
inline Bytes16 pack_low_nibbles(const uint8_t* src, int shift) {
  Bytes16 packed;
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    packed[i] = ((raw_byte(src + 2 * i) >> shift) & 0x0f) | (((raw_byte(src + 2 * i + 1) >> shift) & 0x0f) << 4);
  }
  return packed;
}

void launch_q4_k_prepare(
    sycl::queue& queue, const uint8_t* raw, uint8_t* packed, uint8_t* metadata, int64_t rows, int64_t blocks_per_row) {
  const int64_t group_count = rows * blocks_per_row * kQ4KGroupsPerBlock;
  constexpr int64_t kLocalSize = 256;
  const int64_t global_size = div_up(group_count, kLocalSize) * kLocalSize;

  queue.submit([&](sycl::handler& cgh) {
    cgh.parallel_for<GGUFQ4KPrepareKernel>(
        sycl::nd_range<1>(sycl::range<1>(global_size), sycl::range<1>(kLocalSize)), [=](sycl::nd_item<1> item) {
          const int64_t linear_group = item.get_global_linear_id();
          if (linear_group >= group_count) {
            return;
          }

          const int group = linear_group % kQ4KGroupsPerBlock;
          const int64_t row_block = linear_group / kQ4KGroupsPerBlock;
          const uint8_t* block = raw + row_block * kQ4KBytesPerBlock;
          *reinterpret_cast<uint16_t*>(metadata + row_block * 16 + group * 2) = load_u16(block + group * 2);

          const int region = group / 2;
          const int shift = (group & 1) * 4;
          *reinterpret_cast<Bytes16*>(packed + row_block * kQ4KPackedBytesPerBlock + group * (kQ4KValuesPerGroup / 2)) =
              pack_low_nibbles(block + 16 + region * kQ4KValuesPerGroup, shift);
        });
  });
}

// Q8_0: two work-items per block, one per 16 codes; the first also copies the
// scale.
void launch_q8_0_prepare(
    sycl::queue& queue, const uint8_t* raw, int8_t* weights, uint16_t* scales, int64_t rows, int64_t blocks_per_row) {
  const int64_t half_count = rows * blocks_per_row * 2;
  constexpr int64_t kLocalSize = 256;
  const int64_t global_size = div_up(half_count, kLocalSize) * kLocalSize;

  queue.submit([&](sycl::handler& cgh) {
    cgh.parallel_for<GGUFQ80PrepareKernel>(
        sycl::nd_range<1>(sycl::range<1>(global_size), sycl::range<1>(kLocalSize)), [=](sycl::nd_item<1> item) {
          const int64_t half_idx = item.get_global_linear_id();
          if (half_idx >= half_count) {
            return;
          }
          const int64_t block_idx = half_idx / 2;
          const int half = half_idx % 2;
          const uint8_t* src = raw + block_idx * kQ80BytesPerBlock;
          if (half == 0) {
            scales[block_idx] = load_u16(src);
          }
          Bytes16 codes;
#pragma unroll
          for (int i = 0; i < 16; ++i) {
            codes[i] = raw_byte(src + 2 + half * 16 + i);
          }
          *reinterpret_cast<Bytes16*>(weights + block_idx * kQ80ValuesPerBlock + half * 16) = codes;
        });
  });
}

// Q5_K: one work-item per 32-value group. Low nibbles packed like Q4_K, the
// 16-byte header copied, and the group's high bits as two 16-bit words, one per
// parity: word (p, t) bit i is value 32t + 2i + p (see gguf_formats.hpp).
void launch_q5_k_prepare(
    sycl::queue& queue,
    const uint8_t* raw,
    uint8_t* low,
    uint8_t* meta,
    uint16_t* high,
    int64_t rows,
    int64_t blocks_per_row) {
  const int64_t group_count = rows * blocks_per_row * kQ5KGroupsPerBlock;
  constexpr int64_t kLocalSize = 256;
  const int64_t global_size = div_up(group_count, kLocalSize) * kLocalSize;

  queue.submit([&](sycl::handler& cgh) {
    cgh.parallel_for<GGUFQ5KPrepareKernel>(
        sycl::nd_range<1>(sycl::range<1>(global_size), sycl::range<1>(kLocalSize)), [=](sycl::nd_item<1> item) {
          const int64_t linear_group = item.get_global_linear_id();
          if (linear_group >= group_count) {
            return;
          }
          const int group = linear_group % kQ5KGroupsPerBlock;
          const int64_t row_block = linear_group / kQ5KGroupsPerBlock;
          const uint8_t* block = raw + row_block * kQ5KBytesPerBlock;
          *reinterpret_cast<uint16_t*>(meta + row_block * 16 + group * 2) = load_u16(block + group * 2);

          const uint8_t* qh = block + 16;
          *reinterpret_cast<Bytes16*>(low + row_block * (kQ5KValuesPerBlock / 2) + group * 16) =
              pack_low_nibbles(block + 48 + (group / 2) * 32, (group & 1) * 4);
#pragma unroll
          for (int p = 0; p < 2; ++p) {
            uint16_t bits = 0;
#pragma unroll
            for (int i = 0; i < 16; ++i) {
              bits |= static_cast<uint16_t>((raw_byte(qh + 2 * i + p) >> group) & 1) << i;
            }
            high[row_block * 16 + p * 8 + group] = bits;
          }
        });
  });
}

// Q6_K: one work-item per 32-value group. Low nibbles packed like Q4_K, the
// group's high bits as two 32-bit words, one per parity: word (p, t) bits
// 2i..2i+1 are value 32t + 2i + p; the int8 group scales (in value order in the
// raw block) and d copied.
void launch_q6_k_prepare(
    sycl::queue& queue,
    const uint8_t* raw,
    uint8_t* low,
    int8_t* scales,
    uint32_t* high,
    uint16_t* d,
    int64_t rows,
    int64_t blocks_per_row) {
  const int64_t group_count = rows * blocks_per_row * 8;
  constexpr int64_t kLocalSize = 256;
  const int64_t global_size = div_up(group_count, kLocalSize) * kLocalSize;

  queue.submit([&](sycl::handler& cgh) {
    cgh.parallel_for<GGUFQ6KPrepareKernel>(
        sycl::nd_range<1>(sycl::range<1>(global_size), sycl::range<1>(kLocalSize)), [=](sycl::nd_item<1> item) {
          const int64_t linear_group = item.get_global_linear_id();
          if (linear_group >= group_count) {
            return;
          }
          const int group = linear_group % 8;
          const int64_t row_block = linear_group / 8;
          const uint8_t* block = raw + row_block * kQ6KBytesPerBlock;
          // The raw block is two 128-value halves; within a half, 32-value part j
          // has its low nibbles in ql[32 * (j & 1) ..] (shift 4 * (j >> 1)) and its
          // high bits in qh[..] at shift 2 * j.
          const int half = group / 4;
          const int j = group % 4;
          const uint8_t* ql = block + half * 64 + 32 * (j & 1);
          const uint8_t* qh = block + 128 + half * 32;
          const int shift_low = 4 * (j >> 1);
          const int shift_high = 2 * j;
          *reinterpret_cast<Bytes16*>(low + row_block * (kQ6KValuesPerBlock / 2) + group * 16) =
              pack_low_nibbles(ql, shift_low);
#pragma unroll
          for (int p = 0; p < 2; ++p) {
            uint32_t bits = 0;
#pragma unroll
            for (int i = 0; i < 16; ++i) {
              bits |= static_cast<uint32_t>((raw_byte(qh + 2 * i + p) >> shift_high) & 3) << (2 * i);
            }
            high[row_block * 16 + p * 8 + group] = bits;
          }
          // The group's two int8 scales as one 2-byte store, aligned since the plane
          // is and the offset is even; load_u16 reads the first byte into the low
          // byte, so the little-endian store keeps the raw byte order.
          *reinterpret_cast<uint16_t*>(scales + row_block * kQ6KScaleGroupsPerBlock + 2 * group) =
              load_u16(block + 192 + 2 * group);
          if (group == 0) {
            d[row_block] = load_u16(block + 208);
          }
        });
  });
}

void check_same_device(const torch::Tensor& tensor, const torch::Tensor& raw, const char* name) {
  TORCH_CHECK(tensor.device() == raw.device(), name, " must be on the same device as raw_qweight");
}

// Shared shape checks of a prepare op: raw [N, blocks * block_bytes] uint8, and
// each output [N, blocks * per_block] of its dtype.
struct PrepareOutput {
  const torch::Tensor* tensor;
  const char* name;
  at::ScalarType dtype;
  int64_t per_block;
};

int64_t check_prepare(const torch::Tensor& raw, int64_t block_bytes, std::initializer_list<PrepareOutput> outputs) {
  TORCH_CHECK(raw.is_xpu(), "raw_qweight must be on XPU");
  TORCH_CHECK(raw.is_contiguous(), "raw_qweight must be contiguous");
  TORCH_CHECK(raw.scalar_type() == at::kByte, "raw_qweight must be uint8");
  TORCH_CHECK(
      raw.dim() == 2 && raw.size(0) > 0, "raw_qweight must be a non-empty rank-2 [N, blocks * ", block_bytes, "]");
  TORCH_CHECK(
      raw.size(1) > 0 && raw.size(1) % block_bytes == 0,
      "raw_qweight width must be a non-zero multiple of ",
      block_bytes);
  const int64_t blocks = raw.size(1) / block_bytes;
  for (const auto& out : outputs) {
    const torch::Tensor& t = *out.tensor;
    TORCH_CHECK(t.is_xpu(), out.name, " must be on XPU");
    TORCH_CHECK(t.is_contiguous(), out.name, " must be contiguous");
    check_same_device(t, raw, out.name);
    TORCH_CHECK(t.scalar_type() == out.dtype, out.name, " must be ", out.dtype);
    TORCH_CHECK(!t.is_alias_of(raw), out.name, " must not alias raw_qweight");
    for (const auto& earlier : outputs) {
      if (&earlier == &out) break;
      TORCH_CHECK(!t.is_alias_of(*earlier.tensor), out.name, " must not alias ", earlier.name);
    }
    TORCH_CHECK(
        reinterpret_cast<uintptr_t>(t.data_ptr()) % gguf::kPlaneAlignment == 0,
        out.name,
        " must be ",
        gguf::kPlaneAlignment,
        gguf::kPlaneAlignmentHint);
    TORCH_CHECK(
        t.dim() == 2 && t.size(0) == raw.size(0) && t.size(1) == blocks * out.per_block,
        out.name,
        " shape must be [N, blocks * ",
        out.per_block,
        "]");
  }
  return blocks;
}

}  // namespace

SGL_KERNEL_EXPORT void gguf_q4_k_prepare(const torch::Tensor& raw_qweight, torch::Tensor& low, torch::Tensor& meta) {
  const int64_t blocks = check_prepare(
      raw_qweight,
      kQ4KBytesPerBlock,
      {{&low, "low", at::kByte, kQ4KPackedBytesPerBlock}, {&meta, "meta", at::kByte, 16}});
  c10::DeviceGuard device_guard(raw_qweight.device());
  auto queue = at::xpu::getCurrentXPUStream().queue();
  launch_q4_k_prepare(
      queue,
      raw_qweight.data_ptr<uint8_t>(),
      low.data_ptr<uint8_t>(),
      meta.data_ptr<uint8_t>(),
      raw_qweight.size(0),
      blocks);
}

SGL_KERNEL_EXPORT void
gguf_q8_0_prepare(const torch::Tensor& raw_qweight, torch::Tensor& weights, torch::Tensor& scales) {
  const int64_t blocks = check_prepare(
      raw_qweight,
      kQ80BytesPerBlock,
      {{&weights, "weights", at::kChar, kQ80ValuesPerBlock}, {&scales, "scales", at::kHalf, 1}});
  c10::DeviceGuard device_guard(raw_qweight.device());
  auto queue = at::xpu::getCurrentXPUStream().queue();
  launch_q8_0_prepare(
      queue,
      raw_qweight.data_ptr<uint8_t>(),
      weights.data_ptr<int8_t>(),
      reinterpret_cast<uint16_t*>(scales.data_ptr()),
      raw_qweight.size(0),
      blocks);
}

SGL_KERNEL_EXPORT void
gguf_q5_k_prepare(const torch::Tensor& raw_qweight, torch::Tensor& low, torch::Tensor& meta, torch::Tensor& high) {
  const int64_t blocks = check_prepare(
      raw_qweight,
      kQ5KBytesPerBlock,
      {{&low, "low", at::kByte, 128}, {&meta, "meta", at::kByte, 16}, {&high, "high", at::kByte, 32}});
  c10::DeviceGuard device_guard(raw_qweight.device());
  auto queue = at::xpu::getCurrentXPUStream().queue();
  launch_q5_k_prepare(
      queue,
      raw_qweight.data_ptr<uint8_t>(),
      low.data_ptr<uint8_t>(),
      meta.data_ptr<uint8_t>(),
      reinterpret_cast<uint16_t*>(high.data_ptr()),
      raw_qweight.size(0),
      blocks);
}

SGL_KERNEL_EXPORT void gguf_q6_k_prepare(
    const torch::Tensor& raw_qweight,
    torch::Tensor& low,
    torch::Tensor& scales,
    torch::Tensor& high,
    torch::Tensor& d) {
  const int64_t blocks = check_prepare(
      raw_qweight,
      kQ6KBytesPerBlock,
      {{&low, "low", at::kByte, 128},
       {&scales, "scales", at::kChar, 16},
       {&high, "high", at::kByte, 64},
       {&d, "d", at::kHalf, 1}});
  c10::DeviceGuard device_guard(raw_qweight.device());
  auto queue = at::xpu::getCurrentXPUStream().queue();
  launch_q6_k_prepare(
      queue,
      raw_qweight.data_ptr<uint8_t>(),
      low.data_ptr<uint8_t>(),
      reinterpret_cast<int8_t*>(scales.data_ptr()),
      reinterpret_cast<uint32_t*>(high.data_ptr()),
      reinterpret_cast<uint16_t*>(d.data_ptr()),
      raw_qweight.size(0),
      blocks);
}
