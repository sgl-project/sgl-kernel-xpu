#include <ATen/ATen.h>
#include <c10/core/DeviceGuard.h>
#include <c10/xpu/XPUStream.h>
#include <torch/all.h>

#include <cstdint>
#include <string>
#include <string_view>
#include <sycl/sycl.hpp>

#include "Compress.h"
#include "Fp4Utils.h"
#include "QuantUtils.h"
#include "SGLKernelPerf.h"
#include "SYCLHelpers.h"
#include "Utils.h"
#include "VecUtils.h"
#include "sgl_kernel/aligned_vec.h"
#include "sgl_kernel_export.h"
#include "sycl/mla/FlashMLAKVCache.h"

namespace at::native::xpu {

namespace {

namespace fp4_utils = at::native::xpu::fp4;

constexpr int64_t kRopeDim = 64;
constexpr int64_t kElementsPerScaleChunk = 64;

// Indexer variant constants
constexpr int64_t kIndexerHeadDim = 128;
constexpr uint32_t kFp4Groups = 4;  // 128 / 32

// FlashMLA variant constants
constexpr int64_t kFlashMLAHeadDim = 512;
constexpr int64_t kFlashMLANopeDim = kFlashMLAHeadDim - kRopeDim;  // 448
constexpr int64_t kFlashMLANopeSgs = 7;

inline int64_t flashmla_page_bytes(int64_t page_size) {
  // FlashMLA per-token cache layout: NoPE FP8 + RoPE BF16 + scales.
  constexpr int64_t kFlashMLAValueBytes = kFlashMLANopeDim + kRopeDim * 2;  // 576
  constexpr int64_t kFlashMLAScaleBytes = 8;
  constexpr int64_t kFlashMLAPerTokenBytes = kFlashMLAValueBytes + kFlashMLAScaleBytes;  // 584
  return ((kFlashMLAPerTokenBytes * page_size + kFlashMLAValueBytes - 1) / kFlashMLAValueBytes) * kFlashMLAValueBytes;
}

inline int64_t log2_i64(int64_t v) {
  int64_t bits = 0;
  while ((1LL << bits) < v) {
    ++bits;
  }
  return bits;
}

inline uint16_t float_to_bf16_bits(float x) {
  sycl::ext::oneapi::bfloat16 bf = static_cast<sycl::ext::oneapi::bfloat16>(x);
  return sycl::bit_cast<uint16_t>(bf);
}

struct PlanSlot {
  int64_t position;
  int64_t slot;
  bool active;
};

template <typename index_t>
inline PlanSlot read_plan_slot(
    const DecodePlan* plan_d,
    const CompressPlan* plan_c,
    const index_t* out_loc,
    int64_t out_loc_len,
    int64_t max_pos,
    uint32_t group_id,
    uint32_t compress_ratio,
    bool is_decode) {
  PlanSlot r{0, -1, false};
  if (is_decode) {
    const DecodePlan plan = plan_d[group_id];
    if (plan.seq_len != 0 && plan.seq_len % compress_ratio == 0) {
      const int64_t pos = static_cast<int64_t>(plan.seq_len) - static_cast<int64_t>(compress_ratio);
      if (pos >= 0 && pos < max_pos && static_cast<int64_t>(group_id) < out_loc_len) {
        r.position = pos;
        r.slot = static_cast<int64_t>(out_loc[group_id]);
        r.active = true;
      }
    }
  } else {
    const CompressPlan plan = plan_c[group_id];
    if (!plan.is_invalid()) {
      const int64_t pos = static_cast<int64_t>(plan.seq_len) - static_cast<int64_t>(compress_ratio);
      const int64_t rid = static_cast<int64_t>(plan.ragged_id);
      if (pos >= 0 && pos < max_pos && rid >= 0 && rid < out_loc_len) {
        r.position = pos;
        r.slot = static_cast<int64_t>(out_loc[rid]);
        r.active = true;
      }
    }
  }
  return r;
}

template <typename T, int N>
inline aligned_vec<T, N> load_vec_safe(const T* ptr) {
  using VecT = aligned_vec<T, N>;
  if ((reinterpret_cast<uintptr_t>(ptr) & (alignof(VecT) - 1)) == 0) {
    return *reinterpret_cast<const VecT*>(ptr);
  }
  VecT v;
#pragma unroll
  for (int i = 0; i < N; ++i) {
    v[i] = ptr[i];
  }
  return v;
}

inline void store_u16_safe(uint8_t* dst, uint16_t val) {
  if ((reinterpret_cast<uintptr_t>(dst) & 1u) == 0) {
    *reinterpret_cast<uint16_t*>(dst) = val;
  } else {
    dst[0] = static_cast<uint8_t>(val & 0xFFu);
    dst[1] = static_cast<uint8_t>((val >> 8) & 0xFFu);
  }
}

inline void store_u32_safe(uint8_t* dst, uint32_t val) {
  if ((reinterpret_cast<uintptr_t>(dst) & 3u) == 0) {
    *reinterpret_cast<uint32_t*>(dst) = val;
  } else {
    dst[0] = static_cast<uint8_t>(val & 0xFFu);
    dst[1] = static_cast<uint8_t>((val >> 8) & 0xFFu);
    dst[2] = static_cast<uint8_t>((val >> 16) & 0xFFu);
    dst[3] = static_cast<uint8_t>((val >> 24) & 0xFFu);
  }
}

inline void store_u32x4_safe(uint8_t* dst, const aligned_vec<uint32_t, 4>& v) {
  const uintptr_t addr = reinterpret_cast<uintptr_t>(dst);
  if ((addr & 15u) == 0) {
    *reinterpret_cast<aligned_vec<uint32_t, 4>*>(dst) = v;
  } else if ((addr & 7u) == 0) {
    aligned_vec<uint32_t, 2> lo, hi;
    lo[0] = v[0];
    lo[1] = v[1];
    hi[0] = v[2];
    hi[1] = v[3];
    *reinterpret_cast<aligned_vec<uint32_t, 2>*>(dst) = lo;
    *reinterpret_cast<aligned_vec<uint32_t, 2>*>(dst + 8) = hi;
  } else {
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      store_u32_safe(dst + w * 4, v[w]);
    }
  }
}

// Register-resident Indexer K-store kernel (head_dim=128, SG=32, 4 elems/lane):
// zero SLM and zero work-group barriers for RMSNorm, tail RoPE, 128-pt FWHT,
// and FP8 (scalar/preshuffled) or FP4 UE8M0 quantization.
template <typename scalar_t, typename index_t>
struct FusedNormRopeIndexerKernel {
  static constexpr uint32_t kIndexerSgSize = 32;
  static constexpr uint32_t kElemsPerLane = static_cast<uint32_t>(kIndexerHeadDim) / kIndexerSgSize;  // 4
  static constexpr uint32_t kRopeLanes = static_cast<uint32_t>(kRopeDim) / kElemsPerLane;             // 16
  static constexpr float kHadamardScale = 0.08838834764831845f;                                       // 1 / sqrt(128)
  using VecT = aligned_vec<scalar_t, kElemsPerLane>;

  [[sycl::reqd_sub_group_size(kIndexerSgSize)]] void operator()(sycl::nd_item<1> item) const {
    auto sg = item.get_sub_group();
    const uint32_t local_id = static_cast<uint32_t>(item.get_local_id(0));
    const uint32_t sg_in_wg = local_id / kIndexerSgSize;
    const uint32_t sgs_per_wg = static_cast<uint32_t>(item.get_local_range(0)) / kIndexerSgSize;
    const uint32_t lane_id = local_id % kIndexerSgSize;
    const uint32_t token_id = static_cast<uint32_t>(item.get_group(0)) * sgs_per_wg + sg_in_wg;
    if (token_id >= num_tokens) {
      return;
    }

    const auto ps = read_plan_slot(plan_d, plan_c, out_loc, out_loc_len, max_pos, token_id, compress_ratio, is_decode);
    if (!ps.active || ps.slot < 0) {
      return;
    }

    const scalar_t* row_in = input + static_cast<int64_t>(token_id) * kIndexerHeadDim;
    const uint32_t lane_dim = lane_id * kElemsPerLane;
    const VecT in_vec = load_vec_safe<scalar_t, kElemsPerLane>(row_in + lane_dim);
    const VecT w_vec = load_vec_safe<scalar_t, kElemsPerLane>(weight + lane_dim);

    float x[kElemsPerLane];
    float local_sum = 0.0f;
#pragma unroll
    for (uint32_t i = 0; i < kElemsPerLane; ++i) {
      const float v = static_cast<float>(in_vec[i]);
      x[i] = v;
      local_sum += v * v;
    }

    const float total_sum = sycl::reduce_over_group(sg, local_sum, sycl::plus<float>());
    const float norm_factor = sycl::rsqrt(total_sum / static_cast<float>(kIndexerHeadDim) + eps);

#pragma unroll
    for (uint32_t i = 0; i < kElemsPerLane; ++i) {
      x[i] *= norm_factor * static_cast<float>(w_vec[i]);
    }

    // Tail RoPE on dims [64, 128) -> lanes [16, 31], 2 interleaved pairs per lane.
    if (lane_id >= kIndexerSgSize - kRopeLanes) {
      const float* freq =
          freqs_cis + ps.position * kRopeDim + static_cast<int64_t>(lane_id - kRopeLanes) * kElemsPerLane;
      const float re0 = x[0], im0 = x[1];
      const float re1 = x[2], im1 = x[3];
      x[0] = re0 * freq[0] - im0 * freq[1];
      x[1] = re0 * freq[1] + im0 * freq[0];
      x[2] = re1 * freq[2] - im1 * freq[3];
      x[3] = re1 * freq[3] + im1 * freq[2];
    }

    // 128-pt FWHT: 2 intra-lane butterflies + 5 sub-group XOR butterflies.
    {
      const float a0 = x[0] + x[1];
      const float a1 = x[0] - x[1];
      const float a2 = x[2] + x[3];
      const float a3 = x[2] - x[3];
      x[0] = a0 + a2;
      x[1] = a1 + a3;
      x[2] = a0 - a2;
      x[3] = a1 - a3;
    }
#pragma unroll
    for (uint32_t mask = 1; mask < kIndexerSgSize; mask <<= 1) {
#pragma unroll
      for (uint32_t i = 0; i < kElemsPerLane; ++i) {
        const float other = sycl::permute_group_by_xor(sg, x[i], mask);
        x[i] = (lane_id & mask) ? (other - x[i]) : (x[i] + other);
      }
    }
#pragma unroll
    for (uint32_t i = 0; i < kElemsPerLane; ++i) {
      x[i] *= kHadamardScale;
    }

    const int64_t page = ps.slot >> page_bits;
    const int64_t offset = ps.slot & (page_size - 1);

    float local_max = sycl::fabs(x[0]);
#pragma unroll
    for (uint32_t i = 1; i < kElemsPerLane; ++i) {
      local_max = sycl::fmax(local_max, sycl::fabs(x[i]));
    }

    if (!use_fp4) {
      const float abs_max = sycl::reduce_over_group(sg, local_max, sycl::maximum<float>());
      const float scale = sycl::fmax(1.0e-4f, abs_max) / kFp8E4m3Max;
      const float inv_scale = 1.0f / scale;

      const uint32_t q0 = cvt_float_to_fp8_e4m3(x[0] * inv_scale);
      const uint32_t q1 = cvt_float_to_fp8_e4m3(x[1] * inv_scale);
      const uint32_t q2 = cvt_float_to_fp8_e4m3(x[2] * inv_scale);
      const uint32_t q3 = cvt_float_to_fp8_e4m3(x[3] * inv_scale);

      if (preshuffle_size == 0) {
        const int64_t value_base = page * page_bytes + offset * kIndexerHeadDim;
        store_u32_safe(
            kvcache + value_base + static_cast<int64_t>(lane_id) * 4, q0 | (q1 << 8) | (q2 << 16) | (q3 << 24));
      } else {
        const uint32_t ps_u32 = static_cast<uint32_t>(preshuffle_size);
        const uint32_t off_u32 = static_cast<uint32_t>(offset);
        const int64_t tile_base = page * page_bytes +
                                  static_cast<int64_t>(off_u32 / ps_u32) * (preshuffle_size * kIndexerHeadDim) +
                                  static_cast<int64_t>(off_u32 % ps_u32) * preshuffle_size;
        const uint8_t q_bytes[4] = {
            static_cast<uint8_t>(q0), static_cast<uint8_t>(q1), static_cast<uint8_t>(q2), static_cast<uint8_t>(q3)};
#pragma unroll
        for (uint32_t i = 0; i < kElemsPerLane; ++i) {
          const uint32_t col = lane_dim + i;
          const int64_t col_tile_id = static_cast<int64_t>(col / ps_u32);
          const int64_t col_in_tile = static_cast<int64_t>(col % ps_u32);
          kvcache[tile_base + col_tile_id * (preshuffle_size * preshuffle_size) + col_in_tile] = q_bytes[i];
        }
      }

      if (lane_id == 0) {
        const int64_t scale_base =
            page * page_bytes + kIndexerHeadDim * page_size + offset * static_cast<int64_t>(sizeof(float));
        store_u32_safe(kvcache + scale_base, sycl::bit_cast<uint32_t>(scale));
      }
      return;
    }

    // FP4 store: 4 groups x 32 dims -> 8 lanes per group (3 XOR shuffles).
    float g_abs_max = sycl::fmax(local_max, sycl::permute_group_by_xor(sg, local_max, 1));
    g_abs_max = sycl::fmax(g_abs_max, sycl::permute_group_by_xor(sg, g_abs_max, 2));
    g_abs_max = sycl::fmax(g_abs_max, sycl::permute_group_by_xor(sg, g_abs_max, 4));

    const float scale_raw = sycl::fmax(1.0e-4f, g_abs_max) / 6.0f;
    const uint8_t ue8 = castToUE8M0(scale_raw);
    const float inv_g = invScaleUE8M0(ue8);

    const uint8_t e0 = fp4_utils::encode_e2m1_ties_to_zero(x[0] * inv_g);
    const uint8_t e1 = fp4_utils::encode_e2m1_ties_to_zero(x[1] * inv_g);
    const uint8_t e2 = fp4_utils::encode_e2m1_ties_to_zero(x[2] * inv_g);
    const uint8_t e3 = fp4_utils::encode_e2m1_ties_to_zero(x[3] * inv_g);
    const uint16_t packed_u16 = static_cast<uint16_t>((e0 & 0x0Fu) | ((e1 & 0x0Fu) << 4)) |
                                (static_cast<uint16_t>((e2 & 0x0Fu) | ((e3 & 0x0Fu) << 4)) << 8);

    const int64_t value_base = page * page_bytes + offset * (kIndexerHeadDim / 2);
    store_u16_safe(kvcache + value_base + static_cast<int64_t>(lane_id) * 2, packed_u16);

    if ((lane_id & 7) == 0) {
      const int64_t scale_base = page * page_bytes + (kIndexerHeadDim / 2) * page_size + offset * kFp4Groups;
      kvcache[scale_base + (lane_id >> 3)] = ue8;
    }
  }

  const scalar_t* input;
  const scalar_t* weight;
  const float* freqs_cis;
  const index_t* out_loc;
  uint8_t* kvcache;
  const DecodePlan* plan_d;
  const CompressPlan* plan_c;
  int64_t out_loc_len;
  int64_t max_pos;
  uint32_t num_tokens;
  uint32_t compress_ratio;
  int64_t page_size;
  int64_t page_bits;
  int64_t page_bytes;
  float eps;
  bool is_decode;
  bool use_fp4;
  int64_t preshuffle_size;
};

// Unified FlashMLA K-store kernel: RMSNorm + tail RoPE + 64-elem UE8M0 FP8 quant
// (or optional plain BF16 store), serving both `fused_k_norm_rope_flashmla`
// (UsePlan=false) and `fused_norm_rope_store` (UsePlan=true).
// Runs register-resident on SG=32 (16 elems/lane for head_dim=512): zero SLM
// and zero work-group barriers, with 4-lane XOR reductions for 64-elem scales.
constexpr uint32_t kFlashMLASgSize = 32;

template <typename scalar_t, typename index_t, bool UsePlan, int kVecSize>
struct FusedNormRopeFlashMLAKernel {
  static constexpr uint32_t kElemsPerLane = static_cast<uint32_t>(kFlashMLAHeadDim) / kFlashMLASgSize;  // 16
  static constexpr uint32_t kNumChunks = kElemsPerLane / static_cast<uint32_t>(kVecSize);
  static constexpr uint32_t kNopeLanes = static_cast<uint32_t>(kFlashMLANopeDim) / kElemsPerLane;  // 28
  static constexpr int64_t kFlashMLAValueBytes = kFlashMLANopeDim + kRopeDim * 2;                  // 576
  static constexpr int64_t kFlashMLAScaleBytes = 8;

  using VecT = aligned_vec<scalar_t, kVecSize>;

  const scalar_t* input;
  const scalar_t* weight;
  const float* freqs_cis;
  const index_t* positions;  // used when !UsePlan
  const void* out_loc;       // int32_t* when !UsePlan, index_t* when UsePlan
  uint8_t* kvcache;
  const DecodePlan* plan_d;
  const CompressPlan* plan_c;
  int64_t out_loc_len;
  int64_t max_pos;
  int64_t input_stride_batch;
  int64_t page_size;
  int64_t page_bits;
  int64_t page_bytes;
  uint32_t num_tokens;
  uint32_t compress_ratio;
  float eps;
  bool is_decode;
  bool use_bf16_store;

  [[sycl::reqd_sub_group_size(kFlashMLASgSize)]] void operator()(sycl::nd_item<1> item) const {
    auto sg = item.get_sub_group();
    const uint32_t local_id = static_cast<uint32_t>(item.get_local_id(0));
    const uint32_t sg_in_wg = local_id / kFlashMLASgSize;
    const uint32_t sgs_per_wg = static_cast<uint32_t>(item.get_local_range(0)) / kFlashMLASgSize;
    const uint32_t lane_id = local_id % kFlashMLASgSize;
    const uint32_t token_id = static_cast<uint32_t>(item.get_group(0)) * sgs_per_wg + sg_in_wg;
    if (token_id >= num_tokens) {
      return;
    }

    int64_t slot = -1;
    int64_t position = 0;
    if constexpr (UsePlan) {
      const auto ps = read_plan_slot(
          plan_d,
          plan_c,
          static_cast<const index_t*>(out_loc),
          out_loc_len,
          max_pos,
          token_id,
          compress_ratio,
          is_decode);
      if (!ps.active || ps.slot < 0) {
        return;
      }
      slot = ps.slot;
      position = ps.position;
    } else {
      slot = static_cast<int64_t>(static_cast<const int32_t*>(out_loc)[token_id]);
      if (slot < 0) {
        return;
      }
      position = static_cast<int64_t>(positions[token_id]);
      if (position < 0 || position >= max_pos) {
        return;
      }
    }

    // Load input and weight directly into registers; compute RMSNorm factor via sub-group reduction.
    const scalar_t* row_in = input + static_cast<int64_t>(token_id) * input_stride_batch;
    const uint32_t lane_dim = lane_id * kElemsPerLane;
    float elems[kElemsPerLane];
    float sum_of_squares = 0.0f;
#pragma unroll
    for (uint32_t c = 0; c < kNumChunks; ++c) {
      const VecT in_vec = *reinterpret_cast<const VecT*>(row_in + lane_dim + c * kVecSize);
#pragma unroll
      for (uint32_t v = 0; v < static_cast<uint32_t>(kVecSize); ++v) {
        const float x = static_cast<float>(in_vec[v]);
        elems[c * static_cast<uint32_t>(kVecSize) + v] = x;
        sum_of_squares += x * x;
      }
    }

    sum_of_squares = sycl::reduce_over_group(sg, sum_of_squares, sycl::plus<float>());
    const float norm_factor = sycl::rsqrt(sum_of_squares / static_cast<float>(kFlashMLAHeadDim) + eps);

#pragma unroll
    for (uint32_t c = 0; c < kNumChunks; ++c) {
      const VecT w_vec = *reinterpret_cast<const VecT*>(weight + lane_dim + c * kVecSize);
#pragma unroll
      for (uint32_t v = 0; v < static_cast<uint32_t>(kVecSize); ++v) {
        elems[c * static_cast<uint32_t>(kVecSize) + v] *= norm_factor * static_cast<float>(w_vec[v]);
      }
    }

    // Tail RoPE: lanes 28..31 hold the last 64 elements (8 interleaved pairs per lane).
    const bool is_rope_lane = lane_id >= kNopeLanes;
    if (is_rope_lane) {
      const float* freq_lane =
          freqs_cis + position * kRopeDim + static_cast<int64_t>(lane_id - kNopeLanes) * kElemsPerLane;
#pragma unroll
      for (uint32_t p = 0; p < kElemsPerLane; p += 2) {
        const float x_re = elems[p];
        const float x_im = elems[p + 1];
        const float f_re = freq_lane[p];
        const float f_im = freq_lane[p + 1];
        elems[p] = x_re * f_re - x_im * f_im;
        elems[p + 1] = x_re * f_im + x_im * f_re;
      }
    }

    const int64_t page = slot >> page_bits;
    const int64_t offset = slot & (page_size - 1);
    uint8_t* page_ptr = kvcache + page * page_bytes;

    if constexpr (UsePlan) {
      if (use_bf16_store) {
        using StoreVecT = aligned_vec<uint32_t, 4>;  // 8 x BF16 = 16 bytes
        uint8_t* dst = page_ptr + offset * (kFlashMLAHeadDim * 2) + lane_dim * 2;
#pragma unroll
        for (uint32_t half = 0; half < 2; ++half) {
          StoreVecT out_vec;
#pragma unroll
          for (uint32_t w = 0; w < 4; ++w) {
            const uint16_t b0 = float_to_bf16_bits(elems[half * 8 + w * 2]);
            const uint16_t b1 = float_to_bf16_bits(elems[half * 8 + w * 2 + 1]);
            out_vec[w] = static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 16);
          }
          store_u32x4_safe(dst + half * 16, out_vec);
        }
        return;
      }
    }

    uint8_t* value_ptr = page_ptr + offset * kFlashMLAValueBytes;
    uint8_t* scale_ptr = page_ptr + page_size * kFlashMLAValueBytes + offset * kFlashMLAScaleBytes;

    // 4-lane groups (lanes 0..27 -> chunks 0..6, 64 elems/chunk) compute UE8M0 abs-max via 2 XOR shuffles.
    // kNopeLanes (28) is divisible by 4, so nope 4-lane groups never mix with RoPE lanes 28..31.
    float local_max = 0.0f;
    if (!is_rope_lane) {
#pragma unroll
      for (uint32_t i = 0; i < kElemsPerLane; ++i) {
        local_max = sycl::fmax(local_max, sycl::fabs(elems[i]));
      }
    }
    float abs_max = sycl::fmax(local_max, sycl::permute_group_by_xor(sg, local_max, 1));
    abs_max = sycl::fmax(abs_max, sycl::permute_group_by_xor(sg, abs_max, 2));

    if (!is_rope_lane) {
      const float scale_raw = sycl::fmax(1.0e-4f, abs_max) / kFp8E4m3Max;
      const uint8_t ue8m0 = castToUE8M0(scale_raw);
      const float inv_scale = invScaleUE8M0(ue8m0);

      if ((lane_id & 3) == 0) {
        scale_ptr[lane_id >> 2] = ue8m0;
      }

      aligned_vec<uint32_t, 4> fp8_vec;  // 16 x FP8 = 16 bytes
#pragma unroll
      for (uint32_t w = 0; w < 4; ++w) {
        const uint32_t b0 = cvt_float_to_fp8_e4m3(elems[w * 4 + 0] * inv_scale);
        const uint32_t b1 = cvt_float_to_fp8_e4m3(elems[w * 4 + 1] * inv_scale);
        const uint32_t b2 = cvt_float_to_fp8_e4m3(elems[w * 4 + 2] * inv_scale);
        const uint32_t b3 = cvt_float_to_fp8_e4m3(elems[w * 4 + 3] * inv_scale);
        fp8_vec[w] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
      }
      store_u32x4_safe(value_ptr + lane_id * kElemsPerLane, fp8_vec);
    } else {
      using StoreVecT = aligned_vec<uint32_t, 4>;
      uint8_t* rope_dest = value_ptr + kFlashMLANopeDim + (lane_id - kNopeLanes) * kElemsPerLane * 2;
#pragma unroll
      for (uint32_t half = 0; half < 2; ++half) {
        StoreVecT out_vec;
#pragma unroll
        for (uint32_t w = 0; w < 4; ++w) {
          const uint16_t b0 = float_to_bf16_bits(elems[half * 8 + w * 2]);
          const uint16_t b1 = float_to_bf16_bits(elems[half * 8 + w * 2 + 1]);
          out_vec[w] = static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 16);
        }
        store_u32x4_safe(rope_dest + half * 16, out_vec);
      }
      if (lane_id == kNopeLanes) {
        scale_ptr[kFlashMLANopeSgs] = 0;
      }
    }
  }
};

template <typename scalar_t, typename index_t, bool UsePlan>
void launch_flashmla_store(
    const scalar_t* input,
    const scalar_t* weight,
    const float* freqs_cis,
    const index_t* positions,
    const void* out_loc,
    uint8_t* kvcache,
    const DecodePlan* plan_d,
    const CompressPlan* plan_c,
    int64_t out_loc_len,
    int64_t max_pos,
    int64_t input_stride_batch,
    int64_t page_size,
    int64_t page_bits,
    int64_t page_bytes,
    int64_t head_dim,
    int64_t rope_dim,
    int64_t num_tokens,
    int64_t compress_ratio,
    float eps,
    bool is_decode,
    bool use_bf16_store,
    int vec_size,
    sycl::queue& queue) {
  TORCH_CHECK(head_dim == kFlashMLAHeadDim && rope_dim == kRopeDim, "flashmla store expects head_dim=512, rope_dim=64");
  constexpr int64_t kSgsPerWg = 8;
  constexpr int64_t kWorkgroupSize = kSgsPerWg * static_cast<int64_t>(kFlashMLASgSize);  // 256
  const int64_t num_wgs = div_up<int64_t>(num_tokens, kSgsPerWg);

  constexpr int kMaxVec = max_vec_size<scalar_t>();
  DISPATCH_ALIGNED_VEC_SIZE_NO_VEC2(kMaxVec, vec_size, [&] {
    FusedNormRopeFlashMLAKernel<scalar_t, index_t, UsePlan, VEC_SIZE> kernel{
        input,
        weight,
        freqs_cis,
        positions,
        out_loc,
        kvcache,
        plan_d,
        plan_c,
        out_loc_len,
        max_pos,
        input_stride_batch,
        page_size,
        page_bits,
        page_bytes,
        static_cast<uint32_t>(num_tokens),
        static_cast<uint32_t>(compress_ratio),
        eps,
        is_decode,
        use_bf16_store};

    sycl_kernel_submit(
        sycl::range<1>(static_cast<size_t>(num_wgs * kWorkgroupSize)),
        sycl::range<1>(static_cast<size_t>(kWorkgroupSize)),
        queue,
        kernel);
  });
}

// ============================================================================
// V41 (528 B/token) variant of `fused_k_norm_rope_flashmla`. Mirrors the
// non-V4 branch of sglang's `fused_k_norm_rope_flashmla` CUDA kernel
// (deepseek_v4/main_norm_rope.cuh): rmsnorm with kv_weight in fp32, round to the
// input dtype, rotate the 64-dim tail (GPT-J pairs) and round again, then
// quantize all 512 dims with one ue8m0 scale per 32 values.
// One 16-lane sub-group per token, lane `l` owning elements [32 l, 32 l + 32).
// ============================================================================

constexpr uint32_t kV41TokensPerWorkGroup = 16;

template <typename scalar_t>
inline float roundToScalar(float x) {
  return static_cast<float>(static_cast<scalar_t>(x));
}

template <typename scalar_t, typename IdType>
struct FusedKNormRopeFlashMLAV41Kernel {
  const scalar_t* kv_ptr;
  const scalar_t* kv_weight_ptr;
  const float* freqs_cis_ptr;
  const IdType* positions;
  const int32_t* out_loc;
  uint8_t* kvcache_ptr;
  int64_t kv_stride_batch;
  int64_t num_pages;
  int64_t page_bytes;
  int64_t page_size;
  int32_t page_bits;
  int64_t num_tokens;
  float eps;

  [[sycl::reqd_sub_group_size(flashmla::kSubGroupSize)]] void operator()(sycl::nd_item<1> item) const {
    using namespace flashmla;
    const auto sg = item.get_sub_group();
    const uint32_t lane = sg.get_local_linear_id();
    const int64_t token = static_cast<int64_t>(item.get_group(0)) * kV41TokensPerWorkGroup + sg.get_group_linear_id();
    if (token >= num_tokens) return;  // uniform across the sub-group
    const int64_t loc = out_loc[token];
    const int64_t page = loc >> page_bits;
    // Skipped slots, and slots past the cache: uniform across the sub-group.
    if (loc < 0 || page >= num_pages) return;

    const scalar_t* row = kv_ptr + token * kv_stride_batch + lane * kElemsPerLane;
    const scalar_t* weight = kv_weight_ptr + lane * kElemsPerLane;
    float v[kElemsPerLane];
    float sum_of_squares = 0.0f;
#pragma unroll
    for (uint32_t i = 0; i < kElemsPerLane; ++i) {
      v[i] = static_cast<float>(row[i]);
      sum_of_squares += v[i] * v[i];
    }
    sum_of_squares = sycl::reduce_over_group(sg, sum_of_squares, sycl::plus<float>());
    const float norm_factor = sycl::rsqrt(sum_of_squares / static_cast<float>(kHeadDim) + eps);
#pragma unroll
    for (uint32_t i = 0; i < kElemsPerLane; ++i) {
      v[i] = roundToScalar<scalar_t>(v[i] * norm_factor * static_cast<float>(weight[i]));
    }

    if (lane >= kRopeLaneBegin) {
      const int64_t position = static_cast<int64_t>(positions[token]);
      const float* freq = freqs_cis_ptr + position * kRopeDim + (lane - kRopeLaneBegin) * kElemsPerLane;
#pragma unroll
      for (uint32_t j = 0; j < kElemsPerLane; j += 2) {
        const float x_real = v[j];
        const float x_imag = v[j + 1];
        const float freq_real = freq[j];
        const float freq_imag = freq[j + 1];
        v[j] = roundToScalar<scalar_t>(x_real * freq_real - x_imag * freq_imag);
        v[j + 1] = roundToScalar<scalar_t>(x_real * freq_imag + x_imag * freq_real);
      }
    }

    store_lane_v41(kvcache_ptr + page * page_bytes, page_size, loc & (page_size - 1), lane, v);
  }
};

template <typename scalar_t, typename IdType>
void launchFusedKNormRopeFlashMLAV41(
    const scalar_t* kv_ptr,
    const scalar_t* kv_weight_ptr,
    const float* freqs_cis_ptr,
    const IdType* positions,
    const int32_t* out_loc,
    uint8_t* kvcache_ptr,
    int64_t kv_stride_batch,
    int64_t num_pages,
    int64_t page_bytes,
    int64_t page_size,
    int32_t page_bits,
    int64_t num_tokens,
    float eps,
    sycl::queue& queue) {
  const int64_t num_wgs = (num_tokens + kV41TokensPerWorkGroup - 1) / kV41TokensPerWorkGroup;
  const int64_t wg_size = kV41TokensPerWorkGroup * flashmla::kSubGroupSize;
  FusedKNormRopeFlashMLAV41Kernel<scalar_t, IdType> kernel{
      kv_ptr,
      kv_weight_ptr,
      freqs_cis_ptr,
      positions,
      out_loc,
      kvcache_ptr,
      kv_stride_batch,
      num_pages,
      page_bytes,
      page_size,
      page_bits,
      num_tokens,
      eps};
  sycl_kernel_submit(
      sycl::range<1>(static_cast<size_t>(num_wgs * wg_size)),
      sycl::range<1>(static_cast<size_t>(wg_size)),
      queue,
      kernel);
}

}  // namespace

SGL_KERNEL_EXPORT void fused_norm_rope_store(
    torch::Tensor input,
    torch::Tensor plan,
    torch::Tensor norm_weight,
    double norm_eps,
    torch::Tensor freq_cis,
    torch::Tensor out_loc,
    torch::Tensor kvcache,
    bool is_decode,
    int64_t compress_ratio,
    int64_t page_size,
    bool use_fp4,
    int64_t preshuffle_size,
    bool use_bf16_store) {
  CHECK_INPUT(2, input);
  CHECK_INPUT(2, torch::kUInt8, plan);
  CHECK_INPUT(1, input.scalar_type(), norm_weight);
  CHECK_INPUT(2, torch::kFloat, freq_cis);
  CHECK_INPUT(1, out_loc);
  CHECK_DTYPES(out_loc, at::ScalarType::Int, at::ScalarType::Long);
  CHECK_INPUT(2, torch::kUInt8, kvcache);

  const int64_t num_tokens = input.size(0);
  const int64_t head_dim = input.size(1);

  TORCH_CHECK(
      head_dim == kIndexerHeadDim || head_dim == kFlashMLAHeadDim, "head_dim must be 128 or 512, got ", head_dim);
  CHECK_SHAPE(norm_weight, head_dim);
  CHECK_SHAPE(freq_cis, freq_cis.size(0), kRopeDim);
  CHECK_SHAPE(plan, num_tokens, static_cast<int64_t>(sizeof(DecodePlan)));
  TORCH_CHECK(compress_ratio > 0, "compress_ratio must be > 0");
  TORCH_CHECK(page_size > 0 && (page_size & (page_size - 1)) == 0, "page_size must be power of 2");
  if (is_decode) {
    TORCH_CHECK(
        out_loc.size(0) >= num_tokens,
        "fused_norm_rope_store: out_loc size must be >= num_tokens in decode mode, got ",
        out_loc.size(0),
        " vs ",
        num_tokens);
  }

  CHECK_DTYPES(input, at::ScalarType::Half, at::ScalarType::BFloat16, at::ScalarType::Float);

  if (use_fp4) {
    TORCH_CHECK(head_dim == kIndexerHeadDim, "use_fp4 is only supported for head_dim=128");
  }

  TORCH_CHECK(preshuffle_size >= 0, "preshuffle_size must be >= 0");
  if (preshuffle_size > 0) {
    TORCH_CHECK(head_dim == kIndexerHeadDim, "preshuffle_size is only supported for head_dim=128");
    TORCH_CHECK(!use_fp4, "preshuffle_size is not supported with use_fp4=True");
    TORCH_CHECK(preshuffle_size % 2 == 0, "preshuffle_size must be even");
    TORCH_CHECK(kIndexerHeadDim % preshuffle_size == 0, "head_dim(128) must be divisible by preshuffle_size");
    TORCH_CHECK(page_size % preshuffle_size == 0, "page_size must be divisible by preshuffle_size");
  }

  if (use_bf16_store) {
    TORCH_CHECK(head_dim == kFlashMLAHeadDim, "use_bf16_store is only supported for head_dim=512");
    TORCH_CHECK(!use_fp4, "use_bf16_store is not supported with use_fp4=True");
  }

  const int64_t expected_page_bytes =
      (head_dim == kIndexerHeadDim)
          ? ((use_fp4 ? 68 : 132) * page_size)
          : (use_bf16_store ? (kFlashMLAHeadDim * 2 * page_size) : flashmla_page_bytes(page_size));
  CHECK_SHAPE(kvcache, kvcache.size(0), expected_page_bytes);

  if (num_tokens == 0) {
    return;
  }
  TORCH_CHECK(num_tokens <= static_cast<int64_t>(UINT32_MAX), "fused_norm_rope_store: num_tokens exceeds uint32 range");
  TORCH_CHECK(
      compress_ratio <= static_cast<int64_t>(UINT32_MAX), "fused_norm_rope_store: compress_ratio exceeds uint32 range");

  const auto* plan_d = reinterpret_cast<const DecodePlan*>(plan.data_ptr<uint8_t>());
  const auto* plan_c = reinterpret_cast<const CompressPlan*>(plan.data_ptr<uint8_t>());
  const int64_t page_bits = log2_i64(page_size);
  auto queue = get_current_queue();

  SGL_PERF_SCOPE(
      "fused_norm_rope_store",
      queue,
      static_cast<double>(num_tokens) * head_dim * input.element_size() +
          static_cast<double>(head_dim) * input.element_size() +
          static_cast<double>(num_tokens) * kRopeDim * freq_cis.element_size() +
          static_cast<double>(num_tokens) * kvcache.size(1),
      static_cast<double>(num_tokens) * (6.0 * head_dim + 4.0 * kRopeDim));

  SYCL_DISPATCH_FLOATING_TYPES_V2(input.scalar_type(), "fused_norm_rope_store", [&]() {
    AT_DISPATCH_INDEX_TYPES(out_loc.scalar_type(), "fused_norm_rope_store", [&]() {
      if (head_dim == kIndexerHeadDim) {
        constexpr int64_t kSgsPerWg = 8;
        constexpr int64_t kWorkgroupSize = kSgsPerWg * FusedNormRopeIndexerKernel<scalar_t, index_t>::kIndexerSgSize;
        const int64_t num_wgs = div_up<int64_t>(num_tokens, kSgsPerWg);
        FusedNormRopeIndexerKernel<scalar_t, index_t> kernel{
            static_cast<const scalar_t*>(input.data_ptr()),
            static_cast<const scalar_t*>(norm_weight.data_ptr()),
            freq_cis.data_ptr<float>(),
            out_loc.data_ptr<index_t>(),
            kvcache.data_ptr<uint8_t>(),
            plan_d,
            plan_c,
            out_loc.size(0),
            freq_cis.size(0),
            static_cast<uint32_t>(num_tokens),
            static_cast<uint32_t>(compress_ratio),
            page_size,
            page_bits,
            kvcache.stride(0),
            static_cast<float>(norm_eps),
            is_decode,
            use_fp4,
            preshuffle_size};

        sycl_kernel_submit(
            sycl::range<1>(static_cast<size_t>(num_wgs * kWorkgroupSize)),
            sycl::range<1>(static_cast<size_t>(kWorkgroupSize)),
            queue,
            kernel);
        return;
      }

      const int vec_size = get_vec_size<scalar_t>({input, norm_weight});
      launch_flashmla_store<scalar_t, index_t, /*UsePlan=*/true>(
          static_cast<const scalar_t*>(input.data_ptr()),
          static_cast<const scalar_t*>(norm_weight.data_ptr()),
          freq_cis.data_ptr<float>(),
          nullptr,
          out_loc.data_ptr(),
          kvcache.data_ptr<uint8_t>(),
          plan_d,
          plan_c,
          out_loc.size(0),
          freq_cis.size(0),
          input.stride(0),
          page_size,
          page_bits,
          kvcache.stride(0),
          head_dim,
          kRopeDim,
          num_tokens,
          compress_ratio,
          static_cast<float>(norm_eps),
          is_decode,
          use_bf16_store,
          vec_size,
          queue);
    });
  });
}

SGL_KERNEL_EXPORT void fused_k_norm_rope_flashmla(
    torch::Tensor& kv,
    torch::Tensor& kv_weight,
    torch::Tensor& freqs_cis,
    torch::Tensor& positions,
    torch::Tensor& out_loc,
    torch::Tensor& kvcache,
    double eps,
    int64_t page_size,
    std::string_view layout) {
  const bool is_v41 = layout == "v41";
  TORCH_CHECK(
      is_v41 || layout == "v4",
      "fused_k_norm_rope_flashmla: layout must be 'v4' or 'v41', got '",
      std::string(layout),
      "' (the fp4 and interleaved V4.1 layouts are not supported on XPU)");
  CHECK_LAST_DIM_CONTIGUOUS_INPUT(2, kv);
  CHECK_DTYPES(kv, at::ScalarType::Half, at::ScalarType::BFloat16, at::ScalarType::Float);
  const int64_t head_dim = kv.size(1);
  CHECK_INPUT(1, kv.scalar_type(), kv_weight);
  CHECK_SHAPE(kv_weight, head_dim);
  CHECK_INPUT(2, at::ScalarType::Float, freqs_cis);
  const int64_t rope_dim = freqs_cis.size(1);
  TORCH_CHECK(
      head_dim == kFlashMLAHeadDim && rope_dim == kRopeDim,
      "fused_k_norm_rope_flashmla expects head_dim=",
      kFlashMLAHeadDim,
      ", rope_dim=",
      kRopeDim,
      ", got head_dim=",
      head_dim,
      ", rope_dim=",
      rope_dim);
  CHECK_INPUT(1, positions);
  CHECK_DTYPES(positions, at::ScalarType::Int, at::ScalarType::Long);
  CHECK_INPUT(1, at::ScalarType::Int, out_loc);
  CHECK_LAST_DIM_CONTIGUOUS_INPUT(2, at::ScalarType::Byte, kvcache);
  for (const at::Tensor* t : {&kv_weight, &freqs_cis, &positions, &out_loc, &kvcache}) {
    TORCH_CHECK(t->device() == kv.device(), "all fused_k_norm_rope_flashmla tensors must be on the same device");
  }
  // The kernels are submitted to the current device's queue.
  const c10::DeviceGuard device_guard(kv.device());

  const int64_t num_tokens = kv.size(0);
  TORCH_CHECK(positions.size(0) == num_tokens, "positions size must match kv token count");
  TORCH_CHECK(out_loc.size(0) == num_tokens, "out_loc size must match kv token count");
  TORCH_CHECK(page_size > 0 && (page_size & (page_size - 1)) == 0, "page_size must be a power of 2, got ", page_size);

  const int64_t page_bits = log2_i64(page_size);
  const int64_t page_bytes = kvcache.stride(0);

  if (is_v41) {
    CHECK_CONTIGUOUS(kvcache);
    TORCH_CHECK(
        page_bytes == flashmla::page_bytes(true, page_size),
        "kvcache stride(0) must be ",
        flashmla::page_bytes(true, page_size),
        " bytes for the v41 layout and page_size ",
        page_size,
        ", got ",
        page_bytes);
    TORCH_CHECK(
        kvcache.size(1) >= page_bytes,
        "kvcache rows must hold a ",
        page_bytes,
        "-byte page, got ",
        kvcache.size(1),
        " bytes");
    // The data rows are written in 32-byte packs.
    TORCH_CHECK(reinterpret_cast<uintptr_t>(kvcache.data_ptr()) % 32 == 0, "kvcache must be 32-byte aligned");
    if (num_tokens == 0) {
      return;
    }
    auto queue = get_current_queue();
    SYCL_DISPATCH_FLOATING_TYPES_V2(kv.scalar_type(), "fused_k_norm_rope_flashmla", [&]() {
      AT_DISPATCH_INDEX_TYPES(positions.scalar_type(), "fused_k_norm_rope_flashmla", [&]() {
        launchFusedKNormRopeFlashMLAV41<scalar_t, index_t>(
            static_cast<const scalar_t*>(kv.data_ptr()),
            static_cast<const scalar_t*>(kv_weight.data_ptr()),
            freqs_cis.data_ptr<float>(),
            positions.data_ptr<index_t>(),
            out_loc.data_ptr<int32_t>(),
            kvcache.data_ptr<uint8_t>(),
            kv.stride(0),
            kvcache.size(0),
            page_bytes,
            page_size,
            static_cast<int32_t>(page_bits),
            num_tokens,
            static_cast<float>(eps),
            queue);
      });
    });
    return;
  }

  const int64_t nope_dim = head_dim - rope_dim;
  const int64_t value_bytes = nope_dim + rope_dim * 2;
  const int64_t scale_slot_bytes = div_up<int64_t>(div_up<int64_t>(nope_dim, kElementsPerScaleChunk), 8) * 8;
  const int64_t min_page_bytes = page_size * (value_bytes + scale_slot_bytes);
  TORCH_CHECK(
      page_bytes >= min_page_bytes,
      "kvcache stride(0) (",
      page_bytes,
      ") must be at least page_size * ",
      value_bytes + scale_slot_bytes,
      " (",
      min_page_bytes,
      ")");

  if (num_tokens == 0) {
    return;
  }
  TORCH_CHECK(
      num_tokens <= static_cast<int64_t>(UINT32_MAX), "fused_k_norm_rope_flashmla: num_tokens exceeds uint32 range");

  auto queue = get_current_queue();

  SGL_PERF_SCOPE(
      "fused_k_norm_rope_flashmla",
      queue,
      static_cast<double>(num_tokens) * head_dim * kv.element_size() +
          static_cast<double>(head_dim) * kv.element_size() +
          static_cast<double>(num_tokens) * rope_dim * freqs_cis.element_size() +
          static_cast<double>(num_tokens) * (value_bytes + scale_slot_bytes),
      static_cast<double>(num_tokens) * (4.0 * head_dim + 4.0 * rope_dim + 2.0 * nope_dim));

  SYCL_DISPATCH_FLOATING_TYPES_V2(kv.scalar_type(), "fused_k_norm_rope_flashmla", [&]() {
    AT_DISPATCH_INDEX_TYPES(positions.scalar_type(), "fused_k_norm_rope_flashmla", [&]() {
      const int vec_size = get_vec_size<scalar_t>({kv, kv_weight});
      launch_flashmla_store<scalar_t, index_t, /*UsePlan=*/false>(
          static_cast<const scalar_t*>(kv.data_ptr()),
          static_cast<const scalar_t*>(kv_weight.data_ptr()),
          freqs_cis.data_ptr<float>(),
          positions.data_ptr<index_t>(),
          out_loc.data_ptr(),
          kvcache.data_ptr<uint8_t>(),
          nullptr,
          nullptr,
          out_loc.size(0),
          freqs_cis.size(0),
          kv.stride(0),
          page_size,
          page_bits,
          page_bytes,
          head_dim,
          rope_dim,
          num_tokens,
          /*compress_ratio=*/1,
          static_cast<float>(eps),
          /*is_decode=*/false,
          /*use_bf16_store=*/false,
          vec_size,
          queue);
    });
  });
}

}  // namespace at::native::xpu
