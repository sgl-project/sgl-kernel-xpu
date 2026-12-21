/***************************************************************************************************
 * Copyright (C) 2025 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *
 * 1. Redistributions of source code must retain the above copyright notice, this
 * list of conditions and the following disclaimer.
 *
 * 2. Redistributions in binary form must reproduce the above copyright notice,
 * this list of conditions and the following disclaimer in the documentation
 * and/or other materials provided with the distribution.
 *
 * 3. Neither the name of the copyright holder nor the names of its
 * contributors may be used to endorse or promote products derived from
 * this software without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
 * DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
 * FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
 * DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
 * SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
 * CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
 * OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 * OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 *
 **************************************************************************************************/

#include <ATen/ATen.h>
#include <c10/core/DeviceGuard.h>
#include <c10/xpu/XPUStream.h>
#include <cutlass/float8.h>
#include <torch/all.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <sycl/sycl.hpp>

#include "Fp4Utils.h"
#include "QuantUtils.h"
#include "SGLKernelPerf.h"
#include "SYCLHelpers.h"
#include "Utils.h"
#include "VecUtils.h"
#include "sgl_kernel/aligned_vec.h"
#include "sgl_kernel_export.h"

/*
 *  [NB]: Quant Kernel Parallel Scheme (all 16B aligned_vec, 0 SLM, 0 WG barrier on group-quant):
 *   - `per_token_group_quant_8bit` (v1): parallel on [num_tokens, num_groups_per_row],
 *      sub-warp (min(16, gs / VEC) lanes) per group + XOR max reduce.
 *
 *   - `per_token_group_quant_8bit_v2` (v2): naive parallel on [num_tokens, num_groups_per_row];
 *      masked MoE parallel on [num_experts, 1024_token_blocks, hidden_group_chunks].
 *
 *   - `per_token_group_quant_fp4` (MXFP4, gs=32): parallel on [num_groups] —
 *      fused: 4 lanes/group (8 for fp32) + native SFU SiLU; unfused: 1 lane/group + 16B store.
 *
 *   - `per_token_quant_fp8`: parallel on [num_tokens] —
 *      warp (1 SG/token) for hidden_dim < 2048; block (1 WG=256/token, reg-cached <= 8192) otherwise.
 *
 *   - `per_tensor_quant_fp8`: parallel on [num_elements], async 2-stage (AbsMax -> Quant) on current queue.
 *
 *  [NB]: Xe35 (SYCL_INTEL_TARGET == 35):
 *   - Group-quant FP8 ops (v1/v2) use SG=16 + cute::Xe_Quantize_Optimized (hardware fcvt)
 *     when one quant group fills the entire 16-lane sub-group (threads_per_group == 16).
 *   - Per-token and per-tensor FP8 ops use direct FP32->E4M3 RTNE (SG=32) to avoid the
 *     FP32->FP16->E4M3 double rounding in the hardware atom.
 *   - All kernels stay in 256-GRF budget (<= 64B/lane reg cache) for full occupancy on DRAM.
 */

// Xe35 fused-VISA quantize atom: mul + F32->HF + fcvt(HF->E4M3/E5M2).
// `tensor.hpp` must come BEFORE `quantize_xe.hpp` because the latter pulls in
// `sycl_vec.hpp` which references `cute::Int<>` and `cute::ceil_div` at
// namespace scope without declaring them itself.
#if defined(SYCL_INTEL_TARGET) && (SYCL_INTEL_TARGET == 35)
// clang-format off
#include <cute/tensor.hpp>
#include <cute/arch/quantize_xe.hpp>
// clang-format on
#endif

#if defined(CUTLASS_SYCL_PROFILING_ENABLED)
#define QUANT_PERF_SCOPE(op_name, queue, input, output_q, output_s)                              \
  const double _quant_flops = static_cast<double>((input).numel());                              \
  const double _quant_bytes =                                                                    \
      static_cast<double>((input).numel()) * static_cast<double>((input).element_size()) +       \
      static_cast<double>((output_q).numel()) * static_cast<double>((output_q).element_size()) + \
      static_cast<double>((output_s).numel()) * static_cast<double>((output_s).element_size());  \
  SGL_KERNEL_PERF_SCOPE((op_name), (queue), _quant_bytes, _quant_flops)
#else
#define QUANT_PERF_SCOPE(op_name, queue, input, output_q, output_s) ((void)0)
#endif

namespace at::native::xpu {
namespace {

// E4M3FN max finite value (1.75 * 2^8): neither cutlass::float_e4m3_t nor
// c10::Float8_e4m3fn::operator float() is constexpr in device code.
constexpr float kFP8E4M3Max = 448.0f;
// Algorithm-defined stability epsilons matching SGLang CUDA/PyTorch references.
constexpr float kPerTensorEps = 1e-8f;
constexpr float kUE8M0MinScale = 1e-10f;
constexpr float kV2LocalAbsmaxEps = 1e-10f;

// Xe35 (SYCL_INTEL_TARGET == 35) uses SIMD-16 for FP8 group-quant kernels to enable
// hardware fused-VISA `cute::Xe_Quantize_Optimized` (offloads conversion from XVE).
// Xe2 (BMG) has no hardware FP8 fcvt and prefers SIMD-32 for software bit-ops.
constexpr int kDefaultSubGroupSize = 32;
constexpr uint32_t kV2DefaultVecBytes = 32;
#if defined(SYCL_INTEL_TARGET) && (SYCL_INTEL_TARGET == 35)
constexpr int kFP8SubGroupSize = 16;
constexpr uint32_t kV2FP8VecBytes = 16;
#else
constexpr int kFP8SubGroupSize = 32;
constexpr uint32_t kV2FP8VecBytes = 32;
#endif

struct fp4_e2m1_tag {};

template <typename dst_t>
struct SiluMul {
  template <typename scalar_t>
  static inline float apply(scalar_t gate, scalar_t up) {
    // 8-bit fusion: exact sycl::exp + scalar_t rounding matching CUDA v2 / PyTorch.
    const float g = static_cast<float>(gate);
    const scalar_t fused = static_cast<scalar_t>(g / (1.0f + sycl::exp(-g))) * up;
    return static_cast<float>(fused);
  }
};

template <>
struct SiluMul<fp4_e2m1_tag> {
  template <typename scalar_t>
  static inline float apply(scalar_t gate, scalar_t up) {
    // 4-bit MXFP4 fusion: native SFU exp/recip in FP32.
    const float g = static_cast<float>(gate);
    return g * sycl::native::recip(1.0f + sycl::native::exp(-g)) * static_cast<float>(up);
  }
};

template <typename dst_t>
struct QuantizeVal;

template <>
struct QuantizeVal<cutlass::float_e4m3_t> {
  static inline uint8_t apply(float val, float inv_scale, float min_8bit, float max_8bit) {
    // cvt_float_to_fp8_e4m3 requires finite inputs within [-448, 448]; clamp
    // bounds to E4M3FN finite range independently of caller-supplied min/max.
    const float lo = sycl::fmax(min_8bit, -kFP8E4M3Max);
    const float hi = sycl::fmin(max_8bit, kFP8E4M3Max);
    return cvt_float_to_fp8_e4m3(sycl::fmax(sycl::fmin(val * inv_scale, hi), lo));
  }
};

template <>
struct QuantizeVal<int8_t> {
  static inline uint8_t apply(float val, float inv_scale, float min_8bit, float max_8bit) {
    return static_cast<uint8_t>(static_cast<int8_t>(sycl::fmax(sycl::fmin(val * inv_scale, max_8bit), min_8bit)));
  }
};

template <typename dst_t, int VEC_SIZE, int SUB_GROUP_SIZE>
inline constexpr bool kUseXe35FastFP8 =
#if defined(SYCL_INTEL_TARGET) && (SYCL_INTEL_TARGET == 35)
    std::is_same_v<dst_t, cutlass::float_e4m3_t> && SUB_GROUP_SIZE == 16 && (VEC_SIZE % 4 == 0);
#else
    false;
#endif

template <typename dst_t, int VEC_SIZE, bool USE_XE35_FAST_FP8>
struct QuantizeVec {
  static inline aligned_vec<uint8_t, VEC_SIZE>
  apply(const float* vals, float inv_scale, float min_8bit, float max_8bit) {
    aligned_vec<uint8_t, VEC_SIZE> out;
#pragma unroll
    for (int j = 0; j < VEC_SIZE; ++j) {
      out[j] = QuantizeVal<dst_t>::apply(vals[j], inv_scale, min_8bit, max_8bit);
    }
    return out;
  }
};

#if defined(SYCL_INTEL_TARGET) && (SYCL_INTEL_TARGET == 35)
template <int VEC_SIZE>
struct QuantizeVec<cutlass::float_e4m3_t, VEC_SIZE, true> {
  static inline aligned_vec<uint8_t, VEC_SIZE>
  apply(const float* vals, float inv_scale, [[maybe_unused]] float min_8bit, [[maybe_unused]] float max_8bit) {
    using Atom = cute::Xe_Quantize_Optimized<float, cutlass::float_e4m3_t>;
    cute::intel::float4 scales{inv_scale, inv_scale, inv_scale, inv_scale};
    aligned_vec<uint8_t, VEC_SIZE> out;
#pragma unroll
    for (int j = 0; j < VEC_SIZE; j += 4) {
      cute::intel::float4 src{vals[j], vals[j + 1], vals[j + 2], vals[j + 3]};
      cute::intel::uchar4 dst;
      Atom::quantize(&src, &dst, scales);
      out[j] = dst[0];
      out[j + 1] = dst[1];
      out[j + 2] = dst[2];
      out[j + 3] = dst[3];
    }
    return out;
  }
};
#endif

inline void compute_ue8m0_scale(float y_s, float& out_inv_scale, uint8_t& out_ue8m0) {
  // Floor at kUE8M0MinScale (1e-10f) matches PyTorch ceil_to_ue8m0 reference even
  // when y_s = eps / 448.0f falls below 1e-10f for all-zero groups.
  const float clamped = sycl::fmax(y_s, kUE8M0MinScale);
  out_ue8m0 = castToUE8M0(clamped);
  out_inv_scale = invScaleUE8M0(out_ue8m0);
}

inline float quant_subwarp_reduce_max(sycl::sub_group sg, float val, int width) {
  if (width >= 16) val = sycl::fmax(val, sycl::permute_group_by_xor(sg, val, 8u));
  if (width >= 8) val = sycl::fmax(val, sycl::permute_group_by_xor(sg, val, 4u));
  if (width >= 4) val = sycl::fmax(val, sycl::permute_group_by_xor(sg, val, 2u));
  if (width >= 2) val = sycl::fmax(val, sycl::permute_group_by_xor(sg, val, 1u));
  return val;
}

// ============================================================================
// 1. Per-token group quantization to 8-bit (v1)
// ============================================================================

template <typename scalar_t, typename dst_t, int MAX_VECS, int SUB_GROUP_SIZE>
struct PerTokenGroupQuant8bitKernel {
  static constexpr int VEC_SIZE = kArchMaxVecBytes / sizeof(scalar_t);
  static constexpr bool USE_XE35_FAST_FP8 = kUseXe35FastFP8<dst_t, VEC_SIZE, SUB_GROUP_SIZE>;

  const scalar_t* input;
  uint8_t* output_q;
  void* output_s;
  int64_t num_groups_per_row;
  int64_t scale_stride;
  int group_size;
  int threads_per_group;
  int threads_per_group_shift;
  int groups_per_block;
  float eps;
  float min_8bit;
  float max_8bit;
  bool is_column_major;
  bool scale_ue8m0;

  [[sycl::reqd_sub_group_size(SUB_GROUP_SIZE)]] void operator()(sycl::nd_item<2> item) const {
    const int local_id = static_cast<int>(item.get_local_id(1));
    const int local_group_id = local_id >> threads_per_group_shift;
    const int lane_id = local_id & (threads_per_group - 1);

    const int64_t row_idx = static_cast<int64_t>(item.get_group(0));
    const int64_t col_idx_unpacked = static_cast<int64_t>(item.get_group(1)) * groups_per_block + local_group_id;
    const bool active = col_idx_unpacked < num_groups_per_row;

    const int64_t global_group_id = row_idx * num_groups_per_row + col_idx_unpacked;
    const int64_t block_group_offset = global_group_id * group_size;
    const scalar_t* group_input = input + block_group_offset;
    uint8_t* group_output = output_q + block_group_offset;

    float input_vals[MAX_VECS][VEC_SIZE];
    float local_absmax = eps;

    if (active) {
#pragma unroll
      for (int v = 0; v < MAX_VECS; ++v) {
        const int i = lane_id + v * threads_per_group;
        const auto in_vec = load_aligned<scalar_t, VEC_SIZE>(group_input + static_cast<int64_t>(i) * VEC_SIZE);
#pragma unroll
        for (int j = 0; j < VEC_SIZE; ++j) {
          const float val = static_cast<float>(in_vec[j]);
          input_vals[v][j] = val;
          local_absmax = sycl::fmax(local_absmax, sycl::fabs(val));
        }
      }
    }

    auto sg = item.get_sub_group();
    local_absmax = quant_subwarp_reduce_max(sg, local_absmax, threads_per_group);
    if (!active) return;

    float y_s = local_absmax / max_8bit;
    float inv_y_s;
    uint8_t y_s_ue8m0 = 0;
    if (scale_ue8m0) {
      compute_ue8m0_scale(y_s, inv_y_s, y_s_ue8m0);
    } else {
      inv_y_s = 1.0f / y_s;
    }

    if (lane_id == 0) {
      if (scale_ue8m0) {
        uint8_t* scale_base = static_cast<uint8_t*>(output_s);
        if (is_column_major) {
          constexpr int64_t kPack = 4;
          const int64_t col_idx = col_idx_unpacked >> 2;
          const int64_t pack_idx = col_idx_unpacked & 3;
          scale_base[col_idx * scale_stride * kPack + row_idx * kPack + pack_idx] = y_s_ue8m0;
        } else {
          scale_base[global_group_id] = y_s_ue8m0;
        }
      } else {
        float* scale_base = static_cast<float*>(output_s);
        if (is_column_major) {
          scale_base[col_idx_unpacked * scale_stride + row_idx] = y_s;
        } else {
          scale_base[global_group_id] = y_s;
        }
      }
    }

#pragma unroll
    for (int v = 0; v < MAX_VECS; ++v) {
      const int i = lane_id + v * threads_per_group;
      const auto out_vec =
          QuantizeVec<dst_t, VEC_SIZE, USE_XE35_FAST_FP8>::apply(input_vals[v], inv_y_s, min_8bit, max_8bit);
      store_aligned<uint8_t, VEC_SIZE>(group_output + static_cast<int64_t>(i) * VEC_SIZE, out_vec);
    }
  }
};

// ============================================================================
// 2. Per-token group quantization to 8-bit (v2: optional SiLU*mul & masked MoE)
// ============================================================================

constexpr int kMaskedTokenBlocksPerExpert = 1024;
constexpr int kMaskedSubwarpsPerBlock = 16;

template <
    typename scalar_t,
    typename dst_t,
    bool FUSE_SILU_AND_MUL,
    bool MASKED_LAYOUT,
    int SUB_GROUP_SIZE,
    uint32_t VEC_NUM_BYTES>
struct PerTokenGroupQuant8bitV2Kernel {
  static constexpr int VEC_SIZE = static_cast<int>(VEC_NUM_BYTES / sizeof(scalar_t));
  static constexpr int CHUNK_ELEMS = kArchMaxVecBytes / sizeof(scalar_t);
  static constexpr int NUM_CHUNKS = VEC_SIZE / CHUNK_ELEMS;
  static_assert(VEC_SIZE % CHUNK_ELEMS == 0 && NUM_CHUNKS >= 1);
  static constexpr bool USE_XE35_FAST_FP8 = kUseXe35FastFP8<dst_t, VEC_SIZE, SUB_GROUP_SIZE>;

  const scalar_t* input;
  uint8_t* output_q;
  void* output_s;
  const int32_t* masked_m;
  int64_t hidden_dim_num_groups;
  int64_t num_tokens_per_expert;
  int64_t scale_expert_stride;
  int64_t scale_hidden_stride;
  int group_size;
  int threads_per_subwarp;
  int threads_per_subwarp_shift;
  int subwarps_per_block;
  float min_8bit;
  float max_8bit;
  bool is_column_major;
  bool scale_ue8m0;
  bool idx_fits_u32;

  inline int64_t
  compute_input_group_start_offset(int64_t expert_idx, int64_t token_idx, int64_t hidden_dim_group_idx) const {
    const int64_t hidden_size = hidden_dim_num_groups * group_size;
    const int64_t row_stride = FUSE_SILU_AND_MUL ? hidden_size * 2 : hidden_size;
    return (expert_idx * num_tokens_per_expert + token_idx) * row_stride + hidden_dim_group_idx * group_size;
  }

  inline void process_group(
      int64_t expert_idx,
      int64_t token_idx,
      int64_t hidden_dim_group_idx,
      int lane_id,
      int64_t input_group_start_offset,
      sycl::sub_group sg,
      bool active) const {
    const int64_t offset_num_groups =
        (expert_idx * num_tokens_per_expert + token_idx) * hidden_dim_num_groups + hidden_dim_group_idx;

    float vals[VEC_SIZE];
    float local_absmax = kV2LocalAbsmaxEps;

    const scalar_t* primary_ptr = input + input_group_start_offset + static_cast<int64_t>(lane_id) * VEC_SIZE;
    const int64_t secondary_offset = hidden_dim_num_groups * group_size;
    const scalar_t* secondary_ptr = FUSE_SILU_AND_MUL ? (primary_ptr + secondary_offset) : nullptr;

    if (active) {
#pragma unroll
      for (int c = 0; c < NUM_CHUNKS; ++c) {
        const auto p_vec = load_aligned<scalar_t, CHUNK_ELEMS>(primary_ptr + c * CHUNK_ELEMS);
        if constexpr (FUSE_SILU_AND_MUL) {
          const auto s_vec = load_aligned<scalar_t, CHUNK_ELEMS>(secondary_ptr + c * CHUNK_ELEMS);
#pragma unroll
          for (int j = 0; j < CHUNK_ELEMS; ++j) {
            const float v = SiluMul<dst_t>::apply(p_vec[j], s_vec[j]);
            vals[c * CHUNK_ELEMS + j] = v;
            local_absmax = sycl::fmax(local_absmax, sycl::fabs(v));
          }
        } else {
#pragma unroll
          for (int j = 0; j < CHUNK_ELEMS; ++j) {
            const float v = static_cast<float>(p_vec[j]);
            vals[c * CHUNK_ELEMS + j] = v;
            local_absmax = sycl::fmax(local_absmax, sycl::fabs(v));
          }
        }
      }
    }

    local_absmax = quant_subwarp_reduce_max(sg, local_absmax, threads_per_subwarp);
    if (!active) return;

    float y_s = local_absmax / max_8bit;
    float inv_y_s;
    uint8_t y_s_ue8m0 = 0;
    if (scale_ue8m0) {
      compute_ue8m0_scale(y_s, inv_y_s, y_s_ue8m0);
    } else {
      inv_y_s = 1.0f / y_s;
    }

    if (lane_id == 0) {
      if (scale_ue8m0) {
        uint8_t* scale_base = static_cast<uint8_t*>(output_s);
        if (is_column_major) {
          constexpr int64_t kPack = 4;
          const int64_t flat_idx = token_idx + hidden_dim_group_idx * num_tokens_per_expert;
          int64_t output_token_idx, output_group_idx;
          divmod_idx(flat_idx, hidden_dim_num_groups, idx_fits_u32, output_token_idx, output_group_idx);
          const int64_t hidden_idx_packed = output_group_idx >> 2;
          const int64_t pack_idx = output_group_idx & 3;
          uint8_t* scale_ptr =
              scale_base + (expert_idx * scale_expert_stride * kPack + hidden_idx_packed * scale_hidden_stride * kPack +
                            output_token_idx * kPack + pack_idx);
          *scale_ptr = y_s_ue8m0;
          const int64_t rem = hidden_dim_num_groups & 3;
          if (rem != 0 && output_group_idx == hidden_dim_num_groups - 1) {
            for (int64_t i = pack_idx + 1; i < kPack; ++i) {
              scale_ptr[i - pack_idx] = 0;
            }
          }
        } else {
          scale_base[offset_num_groups] = y_s_ue8m0;
        }
      } else {
        float* scale_base = static_cast<float*>(output_s);
        if (is_column_major) {
          const int64_t flat_idx = token_idx + hidden_dim_group_idx * num_tokens_per_expert;
          int64_t output_token_idx, output_group_idx;
          divmod_idx(flat_idx, hidden_dim_num_groups, idx_fits_u32, output_token_idx, output_group_idx);
          scale_base[expert_idx * scale_expert_stride + output_group_idx * scale_hidden_stride + output_token_idx] =
              y_s;
        } else {
          scale_base[offset_num_groups] = y_s;
        }
      }
    }

    const auto out_vec = QuantizeVec<dst_t, VEC_SIZE, USE_XE35_FAST_FP8>::apply(vals, inv_y_s, min_8bit, max_8bit);
    store_aligned<uint8_t, VEC_SIZE>(
        output_q + offset_num_groups * group_size + static_cast<int64_t>(lane_id) * VEC_SIZE, out_vec);
  }

  [[sycl::reqd_sub_group_size(SUB_GROUP_SIZE)]] void operator()(sycl::nd_item<3> item) const {
    const int tid = static_cast<int>(item.get_local_linear_id());
    const int subwarp_id = tid >> threads_per_subwarp_shift;
    const int lane_id = tid & (threads_per_subwarp - 1);
    auto sg = item.get_sub_group();

    if constexpr (MASKED_LAYOUT) {
      auto group = item.get_group();
      const int64_t expert_idx = static_cast<int64_t>(group.get_group_id(0));
      const int64_t token_idx_start = static_cast<int64_t>(group.get_group_id(1));
      const int64_t chunk_id = static_cast<int64_t>(group.get_group_id(2));
      const int64_t hidden_dim_group_idx = chunk_id * kMaskedSubwarpsPerBlock + subwarp_id;
      const int64_t curr_expert_token_num = static_cast<int64_t>(masked_m[expert_idx]);

      for (int64_t token_idx = token_idx_start; token_idx < curr_expert_token_num;
           token_idx += kMaskedTokenBlocksPerExpert) {
        const int64_t input_offset = compute_input_group_start_offset(expert_idx, token_idx, hidden_dim_group_idx);
        process_group(expert_idx, token_idx, hidden_dim_group_idx, lane_id, input_offset, sg, /*active=*/true);
      }
    } else {
      const int64_t token_idx = static_cast<int64_t>(item.get_group(0));
      const int64_t hidden_dim_group_idx = static_cast<int64_t>(item.get_group(1)) * subwarps_per_block + subwarp_id;
      const bool active = hidden_dim_group_idx < hidden_dim_num_groups;
      const int64_t input_offset = active ? compute_input_group_start_offset(0, token_idx, hidden_dim_group_idx) : 0;
      process_group(0, token_idx, hidden_dim_group_idx, lane_id, input_offset, sg, active);
    }
  }
};

// ============================================================================
// 3. Per-token group quantization to MXFP4 (E2M1, group_size == 32)
// ============================================================================

template <typename scalar_t, bool FUSE_SILU_AND_MUL>
struct PerTokenGroupQuantFP4Kernel {
  static constexpr int GROUP_SIZE = 32;
  static constexpr int VEC_SIZE = kArchMaxVecBytes / sizeof(scalar_t);
  // Fused path uses sub-warp collaboration (4 lanes/group for fp16/bf16, 8 for fp32)
  // for 4x parallel SiLU + lower GRF pressure; unfused path uses 1 lane/group for 16B stores.
  static constexpr int THREADS_PER_GROUP = FUSE_SILU_AND_MUL ? (GROUP_SIZE / VEC_SIZE) : 1;
  static constexpr int ELEMS_PER_LANE = GROUP_SIZE / THREADS_PER_GROUP;
  static constexpr int NUM_VECS_PER_LANE = ELEMS_PER_LANE / VEC_SIZE;
  static constexpr int PACKED_BYTES_PER_LANE = ELEMS_PER_LANE / 2;

  const scalar_t* input;
  uint8_t* output_q;
  uint8_t* output_s;
  const scalar_t* input_secondary;
  int64_t num_groups;
  int64_t num_tokens_per_expert;
  int64_t hidden_dim_num_groups;
  float eps;
  bool is_column_major;
  bool idx_fits_u32;

  [[sycl::reqd_sub_group_size(32)]] void operator()(sycl::nd_item<1> item) const {
    const int64_t gid = static_cast<int64_t>(item.get_global_id(0));
    const int64_t global_group_id = gid / THREADS_PER_GROUP;
    const int lane_id = static_cast<int>(gid % THREADS_PER_GROUP);
    const bool active = global_group_id < num_groups;

    const int64_t lane_elem_offset = global_group_id * GROUP_SIZE + static_cast<int64_t>(lane_id) * ELEMS_PER_LANE;
    float input_vals[ELEMS_PER_LANE];
    float local_absmax = eps;

    if (active) {
#pragma unroll
      for (int v = 0; v < NUM_VECS_PER_LANE; ++v) {
        const int64_t offset = lane_elem_offset + v * VEC_SIZE;
        const auto in_vec = load_aligned<scalar_t, VEC_SIZE>(input + offset);
        if constexpr (FUSE_SILU_AND_MUL) {
          const auto sec_vec = load_aligned<scalar_t, VEC_SIZE>(input_secondary + offset);
#pragma unroll
          for (int j = 0; j < VEC_SIZE; ++j) {
            const float fused_val = SiluMul<fp4_e2m1_tag>::apply(in_vec[j], sec_vec[j]);
            input_vals[v * VEC_SIZE + j] = fused_val;
            local_absmax = sycl::fmax(local_absmax, sycl::fabs(fused_val));
          }
        } else {
#pragma unroll
          for (int j = 0; j < VEC_SIZE; ++j) {
            const float val = static_cast<float>(in_vec[j]);
            input_vals[v * VEC_SIZE + j] = val;
            local_absmax = sycl::fmax(local_absmax, sycl::fabs(val));
          }
        }
      }
    }

    if constexpr (THREADS_PER_GROUP > 1) {
      auto sg = item.get_sub_group();
      local_absmax = quant_subwarp_reduce_max(sg, local_absmax, THREADS_PER_GROUP);
    }
    if (!active) return;

    // Shared exponent per OCP MX spec: floor(log2(absmax)) - E2M1_EMAX (2).
    // For positive normal FP32 (local_absmax >= eps > 0), floor(log2(x)) == exp_bits - 127,
    // so ue8m0 = clamp(exp_bits - 2, 0, 254) and inv_scale = 2^(127 - ue8m0).
    const int exp_bits = static_cast<int>((sycl::bit_cast<uint32_t>(local_absmax) >> 23) & 0xFFu);
    const uint8_t ue8m0 = static_cast<uint8_t>(sycl::clamp(exp_bits - 2, 0, 254));

    if (lane_id == 0) {
      if (is_column_major) {
        int64_t token_idx, group_idx;
        divmod_idx(global_group_id, hidden_dim_num_groups, idx_fits_u32, token_idx, group_idx);
        const int64_t flat_idx = token_idx + group_idx * num_tokens_per_expert;
        int64_t output_token_idx, output_group_idx;
        divmod_idx(flat_idx, hidden_dim_num_groups, idx_fits_u32, output_token_idx, output_group_idx);
        output_s[output_token_idx + output_group_idx * num_tokens_per_expert] = ue8m0;
      } else {
        output_s[global_group_id] = ue8m0;
      }
    }

    const float inv_scale = invScaleUE8M0(ue8m0);
    aligned_vec<uint8_t, PACKED_BYTES_PER_LANE> packed_out;
#pragma unroll
    for (int i = 0; i < PACKED_BYTES_PER_LANE; ++i) {
      const uint8_t q0 = fp4::encode_e2m1_ties_to_even(input_vals[2 * i] * inv_scale);
      const uint8_t q1 = fp4::encode_e2m1_ties_to_even(input_vals[2 * i + 1] * inv_scale);
      packed_out[i] = static_cast<uint8_t>(q0 | (q1 << 4));
    }
    store_aligned<uint8_t, PACKED_BYTES_PER_LANE>(
        output_q + global_group_id * (GROUP_SIZE / 2) + static_cast<int64_t>(lane_id) * PACKED_BYTES_PER_LANE,
        packed_out);
  }
};

// ============================================================================
// 4. Per-token dynamic FP8 E4M3 quantization
// ============================================================================

// Always use direct FP32->E4M3 RTNE (SG=32) rather than Xe_Quantize_Optimized
// so per-token quantization avoids FP32->FP16->E4M3 double rounding and preserves
// the [-448, 448] saturation clamp.
constexpr int kPerTokenSubGroupSize = kDefaultSubGroupSize;
constexpr int kPerTokenTokensPerWG = 256 / kPerTokenSubGroupSize;

template <typename scalar_t, int VEC_SIZE>
struct PerTokenQuantFP8WarpKernel {
  const scalar_t* input;
  uint8_t* output_q;
  float* output_s;
  int64_t hidden_dim;
  int64_t num_tokens;

  [[sycl::reqd_sub_group_size(kPerTokenSubGroupSize)]] void operator()(sycl::nd_item<1> item) const {
    auto sg = item.get_sub_group();
    const int warp_id = static_cast<int>(item.get_local_id(0)) / kPerTokenSubGroupSize;
    const int lane_id = static_cast<int>(item.get_local_id(0)) % kPerTokenSubGroupSize;
    const int64_t token_id = static_cast<int64_t>(item.get_group(0)) * kPerTokenTokensPerWG + warp_id;
    if (token_id >= num_tokens) return;

    const scalar_t* token_input = input + token_id * hidden_dim;
    uint8_t* token_output = output_q + token_id * hidden_dim;
    const int64_t num_vec_elems = hidden_dim / VEC_SIZE;

    using vec_in_t = aligned_vec<scalar_t, VEC_SIZE>;
    using vec_out_t = aligned_vec<uint8_t, VEC_SIZE>;
    const auto* in_vecs = reinterpret_cast<const vec_in_t*>(token_input);
    auto* out_vecs = reinterpret_cast<vec_out_t*>(token_output);

    float max_value = 0.0f;
    for (int64_t i = lane_id; i < num_vec_elems; i += kPerTokenSubGroupSize) {
      const vec_in_t in = in_vecs[i];
#pragma unroll
      for (int j = 0; j < VEC_SIZE; ++j) {
        max_value = sycl::fmax(max_value, sycl::fabs(static_cast<float>(in[j])));
      }
    }

    max_value = sycl::reduce_over_group(sg, max_value, sycl::maximum<float>());

    const float scale = max_value / kFP8E4M3Max;
    if (lane_id == 0) {
      output_s[token_id] = scale;
    }
    const float scale_inv = (scale == 0.0f) ? 0.0f : 1.0f / scale;

    for (int64_t i = lane_id; i < num_vec_elems; i += kPerTokenSubGroupSize) {
      const vec_in_t in = in_vecs[i];
      float vals[VEC_SIZE];
#pragma unroll
      for (int j = 0; j < VEC_SIZE; ++j) {
        vals[j] = static_cast<float>(in[j]);
      }
      out_vecs[i] =
          QuantizeVec<cutlass::float_e4m3_t, VEC_SIZE, false>::apply(vals, scale_inv, -kFP8E4M3Max, kFP8E4M3Max);
    }
  }
};

template <typename scalar_t, int VEC_SIZE, int CACHED_ITERS = 0>
struct PerTokenQuantFP8BlockKernel {
  const scalar_t* input;
  uint8_t* output_q;
  float* output_s;
  int64_t hidden_dim;
  int64_t num_tokens;

  [[sycl::reqd_sub_group_size(kPerTokenSubGroupSize)]] void operator()(sycl::nd_item<1> item) const {
    const int64_t token_id = static_cast<int64_t>(item.get_group(0));
    if (token_id >= num_tokens) return;

    const int tid = static_cast<int>(item.get_local_id(0));
    const int block_dim = static_cast<int>(item.get_local_range(0));

    const scalar_t* token_input = input + token_id * hidden_dim;
    uint8_t* token_output = output_q + token_id * hidden_dim;
    const int64_t num_vec_elems = hidden_dim / VEC_SIZE;

    using vec_in_t = aligned_vec<scalar_t, VEC_SIZE>;
    using vec_out_t = aligned_vec<uint8_t, VEC_SIZE>;
    const auto* in_vecs = reinterpret_cast<const vec_in_t*>(token_input);
    auto* out_vecs = reinterpret_cast<vec_out_t*>(token_output);

    float max_value = 0.0f;

    if constexpr (CACHED_ITERS > 0) {
      vec_in_t cached[CACHED_ITERS];
#pragma unroll
      for (int it = 0; it < CACHED_ITERS; ++it) {
        const int64_t i = tid + static_cast<int64_t>(it) * block_dim;
        if (i < num_vec_elems) {
          const vec_in_t in = in_vecs[i];
          cached[it] = in;
#pragma unroll
          for (int j = 0; j < VEC_SIZE; ++j) {
            max_value = sycl::fmax(max_value, sycl::fabs(static_cast<float>(in[j])));
          }
        }
      }

      max_value = sycl::reduce_over_group(item.get_group(), max_value, sycl::maximum<float>());

      const float scale = max_value / kFP8E4M3Max;
      if (tid == 0) {
        output_s[token_id] = scale;
      }
      const float scale_inv = (scale == 0.0f) ? 0.0f : 1.0f / scale;

#pragma unroll
      for (int it = 0; it < CACHED_ITERS; ++it) {
        const int64_t i = tid + static_cast<int64_t>(it) * block_dim;
        if (i < num_vec_elems) {
          float vals[VEC_SIZE];
#pragma unroll
          for (int j = 0; j < VEC_SIZE; ++j) {
            vals[j] = static_cast<float>(cached[it][j]);
          }
          out_vecs[i] =
              QuantizeVec<cutlass::float_e4m3_t, VEC_SIZE, false>::apply(vals, scale_inv, -kFP8E4M3Max, kFP8E4M3Max);
        }
      }
    } else {
      for (int64_t i = tid; i < num_vec_elems; i += block_dim) {
        const vec_in_t in = in_vecs[i];
#pragma unroll
        for (int j = 0; j < VEC_SIZE; ++j) {
          max_value = sycl::fmax(max_value, sycl::fabs(static_cast<float>(in[j])));
        }
      }

      max_value = sycl::reduce_over_group(item.get_group(), max_value, sycl::maximum<float>());

      const float scale = max_value / kFP8E4M3Max;
      if (tid == 0) {
        output_s[token_id] = scale;
      }
      const float scale_inv = (scale == 0.0f) ? 0.0f : 1.0f / scale;

      for (int64_t i = tid; i < num_vec_elems; i += block_dim) {
        const vec_in_t in = in_vecs[i];
        float vals[VEC_SIZE];
#pragma unroll
        for (int j = 0; j < VEC_SIZE; ++j) {
          vals[j] = static_cast<float>(in[j]);
        }
        out_vecs[i] =
            QuantizeVec<cutlass::float_e4m3_t, VEC_SIZE, false>::apply(vals, scale_inv, -kFP8E4M3Max, kFP8E4M3Max);
      }
    }
  }
};

// ============================================================================
// 5. Per-tensor FP8 E4M3 quantization (static and dynamic)
// ============================================================================

template <typename scalar_t, int VEC_SIZE>
struct PerTensorAbsMaxKernel {
  const scalar_t* input;
  float* output_s;
  int64_t num_elements;

  [[sycl::reqd_sub_group_size(32)]] void operator()(sycl::nd_item<1> item) const {
    const int64_t gid = static_cast<int64_t>(item.get_global_id(0));
    const int64_t grid_size = static_cast<int64_t>(item.get_global_range(0));
    const int64_t num_vec_elems = num_elements / VEC_SIZE;

    using vec_in_t = aligned_vec<scalar_t, VEC_SIZE>;
    const auto* in_vecs = reinterpret_cast<const vec_in_t*>(input);
    float max_value = 0.0f;

    for (int64_t i = gid; i < num_vec_elems; i += grid_size) {
      const vec_in_t in = in_vecs[i];
#pragma unroll
      for (int j = 0; j < VEC_SIZE; ++j) {
        max_value = sycl::fmax(max_value, sycl::fabs(static_cast<float>(in[j])));
      }
    }

    const int64_t remaining_start = num_vec_elems * VEC_SIZE;
    for (int64_t idx = remaining_start + gid; idx < num_elements; idx += grid_size) {
      max_value = sycl::fmax(max_value, sycl::fabs(static_cast<float>(input[idx])));
    }

    max_value = sycl::reduce_over_group(item.get_group(), max_value, sycl::maximum<float>());

    if (item.get_local_id(0) == 0) {
      const float local_scale = max_value / kFP8E4M3Max;
      sycl::atomic_ref<
          float,
          sycl::memory_order::acq_rel,
          sycl::memory_scope::device,
          sycl::access::address_space::global_space>
          atomic_scale(*output_s);

      float global_scale = atomic_scale.load();
      while (global_scale < local_scale && !atomic_scale.compare_exchange_strong(global_scale, local_scale)) {
      }
    }
  }
};

template <typename scalar_t, int VEC_SIZE>
struct PerTensorQuantFP8Kernel {
  const scalar_t* input;
  uint8_t* output_q;
  const float* scale;
  int64_t num_elements;

  [[sycl::reqd_sub_group_size(kDefaultSubGroupSize)]] void operator()(sycl::nd_item<1> item) const {
    const int64_t gid = static_cast<int64_t>(item.get_global_id(0));
    const int64_t grid_size = static_cast<int64_t>(item.get_global_range(0));
    const int64_t num_vec_elems = num_elements / VEC_SIZE;

    const float scale_val = 1.0f / (*scale + kPerTensorEps);
    using vec_in_t = aligned_vec<scalar_t, VEC_SIZE>;
    using vec_out_t = aligned_vec<uint8_t, VEC_SIZE>;
    const auto* in_vecs = reinterpret_cast<const vec_in_t*>(input);
    auto* out_vecs = reinterpret_cast<vec_out_t*>(output_q);

    for (int64_t i = gid; i < num_vec_elems; i += grid_size) {
      const vec_in_t in = in_vecs[i];
      float vals[VEC_SIZE];
#pragma unroll
      for (int j = 0; j < VEC_SIZE; ++j) {
        vals[j] = static_cast<float>(in[j]);
      }
      out_vecs[i] =
          QuantizeVec<cutlass::float_e4m3_t, VEC_SIZE, false>::apply(vals, scale_val, -kFP8E4M3Max, kFP8E4M3Max);
    }

    const int64_t remaining_start = num_vec_elems * VEC_SIZE;
    for (int64_t idx = remaining_start + gid; idx < num_elements; idx += grid_size) {
      output_q[idx] = QuantizeVal<cutlass::float_e4m3_t>::apply(
          static_cast<float>(input[idx]), scale_val, -kFP8E4M3Max, kFP8E4M3Max);
    }
  }
};

}  // namespace

// ============================================================================
// Host launchers in at::native::xpu
// ============================================================================

// Preconditions:
// - input, output_q: contiguous 16B-aligned XPU tensors with equal numel, divisible by group_size.
// - input dtype in {Half, BFloat16, Float}; output_q dtype in {Char, Float8_e4m3fn}.
// - group_size in {32, 64, 128, 256, 512}; output_s is 2D XPU tensor.
SGL_KERNEL_EXPORT void sgl_per_token_group_quant_8bit(
    torch::Tensor input,
    torch::Tensor output_q,
    torch::Tensor output_s,
    int64_t group_size,
    double eps,
    double min_8bit,
    double max_8bit,
    bool scale_ue8m0) {
  CHECK_INPUT(input);
  CHECK_INPUT(output_q);
  CHECK_DEVICE(output_s);
  CHECK_DTYPES(input, at::kHalf, at::kBFloat16, at::kFloat);
  CHECK_DTYPES(output_q, at::kChar, at::kFloat8_e4m3fn);
  TORCH_CHECK(input.dim() >= 1, "input must have at least 1 dimension");
  TORCH_CHECK(
      group_size == 32 || group_size == 64 || group_size == 128 || group_size == 256 || group_size == 512,
      "Unsupported group_size: ",
      group_size,
      ". Supported sizes are: 32, 64, 128, 256, 512");
  CHECK_EQ(input.numel() % group_size, 0);
  CHECK_EQ(output_q.numel(), input.numel());
  CHECK_DIM(2, output_s);

  const int64_t num_groups = input.numel() / group_size;
  if (num_groups == 0) return;

  const int64_t required_scale_bytes = num_groups * (scale_ue8m0 ? 1 : static_cast<int64_t>(sizeof(float)));
  TORCH_CHECK(
      output_s.numel() * static_cast<int64_t>(output_s.element_size()) >= required_scale_bytes,
      "output_s is too small for ",
      num_groups,
      " groups");

  const c10::DeviceGuard device_guard(input.device());

  const bool is_column_major = output_s.stride(0) < output_s.stride(1);
  const int64_t hidden_dim = input.size(input.dim() - 1);
  TORCH_CHECK(hidden_dim % group_size == 0, "last dimension must be divisible by group_size");
  const int64_t num_groups_per_row = hidden_dim / group_size;
  const int64_t num_rows = num_groups / num_groups_per_row;
  const int64_t scale_stride = output_s.stride(1);

  auto& queue = get_current_queue();
  QUANT_PERF_SCOPE("per_token_group_quant_8bit", queue, input, output_q, output_s);

  auto launch = [&]<typename scalar_t, typename dst_t, int SG>() {
    constexpr int kVecSize = kArchMaxVecBytes / sizeof(scalar_t);
    CHECK_ALIGNMENT(kArchMaxVecBytes, input);
    CHECK_ALIGNMENT(kVecSize, output_q);

    const int num_vec_elems = static_cast<int>(group_size / kVecSize);
    const int threads_per_group = std::min(16, num_vec_elems);
    const int threads_per_group_shift = __builtin_ctz(static_cast<unsigned>(threads_per_group));
    const int vecs_per_thread = num_vec_elems / threads_per_group;

    const int min_gpb = std::max(1, SG / threads_per_group);
    const int max_gpb = 256 / threads_per_group;
    int groups_per_block = max_gpb;
    if (num_groups_per_row < max_gpb) {
      groups_per_block = static_cast<int>(((num_groups_per_row + min_gpb - 1) / min_gpb) * min_gpb);
    } else {
      for (int g = max_gpb; g >= min_gpb; g >>= 1) {
        if (num_groups_per_row % g == 0) {
          groups_per_block = g;
          break;
        }
      }
    }
    const int64_t num_col_blocks = (num_groups_per_row + groups_per_block - 1) / groups_per_block;
    const int64_t wg_size = static_cast<int64_t>(groups_per_block) * threads_per_group;
    sycl::range<2> global_range(static_cast<size_t>(num_rows), static_cast<size_t>(num_col_blocks * wg_size));
    sycl::range<2> local_range(1, static_cast<size_t>(wg_size));

#define LAUNCH_GROUP_QUANT_8BIT(MAX_VECS)                               \
  do {                                                                  \
    PerTokenGroupQuant8bitKernel<scalar_t, dst_t, MAX_VECS, SG> kernel{ \
        static_cast<const scalar_t*>(input.data_ptr()),                 \
        static_cast<uint8_t*>(output_q.data_ptr()),                     \
        output_s.data_ptr(),                                            \
        num_groups_per_row,                                             \
        scale_stride,                                                   \
        static_cast<int>(group_size),                                   \
        threads_per_group,                                              \
        threads_per_group_shift,                                        \
        groups_per_block,                                               \
        static_cast<float>(eps),                                        \
        static_cast<float>(min_8bit),                                   \
        static_cast<float>(max_8bit),                                   \
        is_column_major,                                                \
        scale_ue8m0};                                                   \
    sycl_kernel_submit(global_range, local_range, queue, kernel);       \
  } while (0)

    switch (vecs_per_thread) {
      case 1:
        LAUNCH_GROUP_QUANT_8BIT(1);
        break;
      case 2:
        LAUNCH_GROUP_QUANT_8BIT(2);
        break;
      case 4:
        LAUNCH_GROUP_QUANT_8BIT(4);
        break;
      case 8:
        if constexpr (sizeof(scalar_t) == 4) {
          LAUNCH_GROUP_QUANT_8BIT(8);
          break;
        }
        [[fallthrough]];
      default:
        TORCH_INTERNAL_ASSERT(false, "Unexpected vecs_per_thread: ", vecs_per_thread);
    }

#undef LAUNCH_GROUP_QUANT_8BIT
  };

  const auto dst_type = output_q.scalar_type();
  AT_DISPATCH_FLOATING_TYPES_V2(input.scalar_type(), "sgl_per_token_group_quant_8bit", [&] {
    using sycl_scalar_t = sycl_type_t<scalar_t>;
    if (dst_type == at::kChar) {
      launch.template operator()<sycl_scalar_t, int8_t, kDefaultSubGroupSize>();
    } else {
      // On Xe35, cute::Xe_Quantize_Optimized broadcasts lane-0's scale across all
      // 16 lanes of the sub-group and always saturates at +-448, so only use SG=16
      // when one quant group fills all 16 lanes and caller bounds do not clip tighter.
      constexpr int kVecSize = kArchMaxVecBytes / sizeof(sycl_scalar_t);
      const bool standard_fp8_bounds =
          static_cast<float>(min_8bit) <= -kFP8E4M3Max && static_cast<float>(max_8bit) >= kFP8E4M3Max;
      const bool one_group_per_sg16 = (group_size / kVecSize) >= 16 && standard_fp8_bounds;
      if (one_group_per_sg16) {
        launch.template operator()<sycl_scalar_t, cutlass::float_e4m3_t, kFP8SubGroupSize>();
      } else {
        launch.template operator()<sycl_scalar_t, cutlass::float_e4m3_t, kDefaultSubGroupSize>();
      }
    }
  });
}

// Preconditions:
// - input, output_q: contiguous 16B-aligned XPU tensors; input dtype in {Half, BFloat16};
//   output_q dtype in {Char, Float8_e4m3fn}.
// - group_size in {16, 32, 64, 128}; eps == 1e-10; min_8bit/max_8bit match output_q bounds.
// - masked_m (when present) requires fuse_silu_and_mul == true, 3D output_s, and
//   hidden_dim_num_groups % 16 == 0.
SGL_KERNEL_EXPORT void sgl_per_token_group_quant_8bit_v2(
    torch::Tensor input,
    torch::Tensor output_q,
    torch::Tensor output_s,
    int64_t group_size,
    double eps,
    double min_8bit,
    double max_8bit,
    bool scale_ue8m0,
    bool fuse_silu_and_mul,
    const std::optional<torch::Tensor>& masked_m) {
  CHECK_INPUT(input);
  CHECK_INPUT(output_q);
  CHECK_DEVICE(output_s);
  CHECK_DTYPES(input, at::kHalf, at::kBFloat16);
  CHECK_DTYPES(output_q, at::kChar, at::kFloat8_e4m3fn);
  TORCH_CHECK(output_q.dim() >= 2, "output_q must have at least 2 dimensions");
  TORCH_CHECK(
      group_size == 16 || group_size == 32 || group_size == 64 || group_size == 128,
      "Unsupported group_size: ",
      group_size);
  TORCH_CHECK(std::abs(kV2LocalAbsmaxEps - eps) < 1e-13);

  const bool masked_layout = masked_m.has_value();
  TORCH_CHECK(!masked_layout || fuse_silu_and_mul, "masked_m requires fuse_silu_and_mul=true");
  if (masked_layout) {
    CHECK_INPUT(masked_m.value());
    CHECK_DTYPE(at::kInt, masked_m.value());
    TORCH_CHECK(input.dim() == 3 && output_q.dim() == 3, "masked layout requires 3D input and output_q");
    TORCH_CHECK(
        masked_m->dim() == 1 && masked_m->size(0) == input.size(0),
        "masked_m must be 1D with length == num_experts (",
        input.size(0),
        ")");
  }
  TORCH_CHECK(input.dim() == output_q.dim(), "input and output_q must have the same rank");
  for (int64_t d = 0; d < output_q.dim() - 1; ++d) {
    TORCH_CHECK(
        input.size(d) == output_q.size(d),
        "input and output_q must match on leading dim ",
        d,
        " (",
        input.size(d),
        " vs ",
        output_q.size(d),
        ")");
  }
  TORCH_CHECK(
      output_q.size(-1) % group_size == 0,
      "output_q last dimension (",
      output_q.size(-1),
      ") must be divisible by group_size (",
      group_size,
      ")");
  const int64_t width_mult = fuse_silu_and_mul ? 2 : 1;
  TORCH_CHECK(
      input.size(-1) == output_q.size(-1) * width_mult,
      "input last dimension (",
      input.size(-1),
      ") must equal output_q last dimension * ",
      width_mult,
      " (",
      output_q.size(-1) * width_mult,
      ")");
  TORCH_CHECK(output_s.dim() == (masked_layout ? 3 : 2));
  CHECK_EQ(input.numel() % group_size, 0);

  const auto dst_type = output_q.scalar_type();
  if (dst_type == at::kChar) {
    CHECK_EQ(static_cast<float>(std::numeric_limits<int8_t>::lowest()), static_cast<float>(min_8bit));
    CHECK_EQ(static_cast<float>(std::numeric_limits<int8_t>::max()), static_cast<float>(max_8bit));
  } else {
    CHECK_EQ(-kFP8E4M3Max, static_cast<float>(min_8bit));
    CHECK_EQ(kFP8E4M3Max, static_cast<float>(max_8bit));
  }

  if (input.numel() == 0) return;

  const c10::DeviceGuard device_guard(input.device());

  const int64_t num_local_experts = masked_layout ? input.size(0) : 1;
  const bool is_column_major = output_s.stride(-2) < output_s.stride(-1);
  const int64_t hidden_dim_num_groups = output_q.size(-1) / group_size;
  const int64_t num_tokens_per_expert = masked_layout ? output_q.size(1) : (output_q.numel() / output_q.size(-1));
  const int64_t total_groups = num_local_experts * num_tokens_per_expert * hidden_dim_num_groups;
  const int64_t required_scale_bytes = total_groups * (scale_ue8m0 ? 1 : static_cast<int64_t>(sizeof(float)));
  TORCH_CHECK(
      output_s.numel() * static_cast<int64_t>(output_s.element_size()) >= required_scale_bytes,
      "output_s is too small for ",
      total_groups,
      " groups");
  const int64_t scale_expert_stride = masked_layout ? output_s.stride(0) : 0;
  const int64_t scale_hidden_stride = output_s.stride(-1);
  const bool idx_fits_u32 =
      num_tokens_per_expert * hidden_dim_num_groups <= static_cast<int64_t>(std::numeric_limits<uint32_t>::max());

  auto& queue = get_current_queue();
  QUANT_PERF_SCOPE("per_token_group_quant_8bit_v2", queue, input, output_q, output_s);

  auto launch = [&]<typename scalar_t, typename dst_t, int SG, uint32_t VEC_BYTES>() {
    SGL_DISPATCH_BOOL2(fuse_silu_and_mul, FUSE, masked_layout, MASKED, [&] {
      if constexpr (!FUSE && MASKED) {
        TORCH_INTERNAL_ASSERT(false, "masked_m requires fuse_silu_and_mul=true");
      } else {
        constexpr int kVecSize = static_cast<int>(VEC_BYTES / sizeof(scalar_t));
        CHECK_ALIGNMENT(kArchMaxVecBytes, input);
        CHECK_ALIGNMENT(kVecSize, output_q);

        const int threads_per_subwarp = static_cast<int>(group_size / kVecSize);
        TORCH_CHECK(
            static_cast<int64_t>(threads_per_subwarp) * VEC_BYTES ==
            group_size * static_cast<int64_t>(sizeof(scalar_t)));
        const int threads_per_subwarp_shift = __builtin_ctz(static_cast<unsigned>(threads_per_subwarp));

        int subwarps_per_block;
        sycl::range<3> global_range{1, 1, 1};
        sycl::range<3> local_range{1, 1, 1};

        if constexpr (MASKED) {
          subwarps_per_block = kMaskedSubwarpsPerBlock;
          TORCH_CHECK(hidden_dim_num_groups % subwarps_per_block == 0);
          const size_t sub_warp_chunks = static_cast<size_t>(hidden_dim_num_groups / subwarps_per_block);
          const size_t num_block_threads = static_cast<size_t>(subwarps_per_block * threads_per_subwarp);
          global_range = sycl::range<3>{
              static_cast<size_t>(num_local_experts),
              static_cast<size_t>(kMaskedTokenBlocksPerExpert),
              sub_warp_chunks * num_block_threads};
          local_range = sycl::range<3>{1, 1, num_block_threads};
        } else {
          const int min_spb = std::max(1, SG / threads_per_subwarp);
          const int max_spb = 256 / threads_per_subwarp;
          subwarps_per_block = max_spb;
          if (hidden_dim_num_groups < max_spb) {
            subwarps_per_block = static_cast<int>(((hidden_dim_num_groups + min_spb - 1) / min_spb) * min_spb);
          } else {
            for (int g = max_spb; g >= min_spb; g >>= 1) {
              if (hidden_dim_num_groups % g == 0) {
                subwarps_per_block = g;
                break;
              }
            }
          }
          const size_t num_col_blocks =
              static_cast<size_t>((hidden_dim_num_groups + subwarps_per_block - 1) / subwarps_per_block);
          const size_t num_block_threads = static_cast<size_t>(subwarps_per_block * threads_per_subwarp);
          global_range =
              sycl::range<3>{static_cast<size_t>(num_tokens_per_expert), num_col_blocks * num_block_threads, 1};
          local_range = sycl::range<3>{1, num_block_threads, 1};
        }

        PerTokenGroupQuant8bitV2Kernel<scalar_t, dst_t, FUSE, MASKED, SG, VEC_BYTES> kernel{
            static_cast<const scalar_t*>(input.data_ptr()),
            static_cast<uint8_t*>(output_q.data_ptr()),
            output_s.data_ptr(),
            masked_m.has_value() ? masked_m->data_ptr<int32_t>() : nullptr,
            hidden_dim_num_groups,
            num_tokens_per_expert,
            scale_expert_stride,
            scale_hidden_stride,
            static_cast<int>(group_size),
            threads_per_subwarp,
            threads_per_subwarp_shift,
            subwarps_per_block,
            static_cast<float>(min_8bit),
            static_cast<float>(max_8bit),
            is_column_major,
            scale_ue8m0,
            idx_fits_u32};
        sycl_kernel_submit(global_range, local_range, queue, kernel);
      }
    });
  };

  AT_DISPATCH_REDUCED_FLOATING_TYPES(input.scalar_type(), "sgl_per_token_group_quant_8bit_v2", [&] {
    using sycl_scalar_t = sycl_type_t<scalar_t>;
    if (dst_type == at::kChar) {
      launch.template operator()<sycl_scalar_t, int8_t, kDefaultSubGroupSize, kV2DefaultVecBytes>();
    } else if (group_size == 128) {
      launch.template operator()<sycl_scalar_t, cutlass::float_e4m3_t, kFP8SubGroupSize, kV2FP8VecBytes>();
    } else {
      launch.template operator()<sycl_scalar_t, cutlass::float_e4m3_t, kDefaultSubGroupSize, kV2DefaultVecBytes>();
    }
  });
}

// Preconditions:
// - input, output_q: contiguous 16B-aligned XPU tensors; input dtype in {Half, BFloat16, Float};
//   output_q, output_s dtype == Byte; group_size == 32; input.size(-1) % 32 == 0.
// - input_secondary (when present): contiguous, same shape/dtype/device as input.
SGL_KERNEL_EXPORT void sgl_per_token_group_quant_fp4(
    torch::Tensor input,
    torch::Tensor output_q,
    torch::Tensor output_s,
    int64_t group_size,
    double eps,
    std::optional<torch::Tensor> input_secondary) {
  CHECK_INPUT(input);
  CHECK_INPUT(output_q);
  CHECK_DEVICE(output_s);
  TORCH_CHECK(group_size == 32, "sgl_per_token_group_quant_fp4: group_size must be 32 for MXFP4, got ", group_size);
  CHECK_DTYPES(input, at::kHalf, at::kBFloat16, at::kFloat);
  CHECK_DTYPE(at::kByte, output_q);
  CHECK_DTYPE(at::kByte, output_s);
  TORCH_CHECK(input.dim() >= 1, "input must have at least 1 dimension");
  TORCH_CHECK(
      input.size(-1) % group_size == 0,
      "sgl_per_token_group_quant_fp4: last dimension of input (",
      input.size(-1),
      ") must be divisible by group_size (",
      group_size,
      ")");

  const bool enable_fusion = input_secondary.has_value();
  if (enable_fusion) {
    const auto& input_sec = input_secondary.value();
    CHECK_CONTIGUOUS(input_sec);
    CHECK_SAME_SHAPE(input_sec, input);
    CHECK_DTYPE(input.scalar_type(), input_sec);
    CHECK_EQ(input_sec.device(), input.device());
  }

  CHECK_EQ(output_q.numel(), input.numel() / 2);

  const int64_t num_groups = input.numel() / group_size;
  if (num_groups == 0) return;

  TORCH_CHECK(output_s.numel() >= num_groups, "output_s is too small for ", num_groups, " groups");

  const c10::DeviceGuard device_guard(input.device());

  const bool is_column_major = (output_s.dim() >= 2) && (output_s.stride(-2) < output_s.stride(-1));
  int64_t num_tokens_per_expert = 1;
  int64_t hidden_dim_num_groups = num_groups;
  if (is_column_major && output_s.dim() >= 2) {
    num_tokens_per_expert = output_s.size(-2);
    hidden_dim_num_groups = output_s.size(-1);
  }
  const bool idx_fits_u32 = num_groups <= static_cast<int64_t>(std::numeric_limits<uint32_t>::max());

  float eps_f = static_cast<float>(eps);
  if (eps_f <= 0.0f) {
    eps_f = 1e-10f;
  }

  CHECK_ALIGNMENT(kArchMaxVecBytes, input);
  CHECK_ALIGNMENT(kArchMaxVecBytes, output_q);
  if (enable_fusion) {
    CHECK_ALIGNMENT(kArchMaxVecBytes, input_secondary.value());
  }

  auto& queue = get_current_queue();
  constexpr int64_t kWorkGroupSize = 256;
  QUANT_PERF_SCOPE("per_token_group_quant_fp4", queue, input, output_q, output_s);

  AT_DISPATCH_FLOATING_TYPES_V2(input.scalar_type(), "sgl_per_token_group_quant_fp4", [&] {
    using sycl_scalar_t = sycl_type_t<scalar_t>;
    SGL_DISPATCH_BOOL(enable_fusion, FUSE_SILU_AND_MUL, [&] {
      constexpr int64_t kThreadsPerGroup =
          PerTokenGroupQuantFP4Kernel<sycl_scalar_t, FUSE_SILU_AND_MUL>::THREADS_PER_GROUP;
      const int64_t num_blocks = (num_groups * kThreadsPerGroup + kWorkGroupSize - 1) / kWorkGroupSize;
      PerTokenGroupQuantFP4Kernel<sycl_scalar_t, FUSE_SILU_AND_MUL> kernel{
          static_cast<const sycl_scalar_t*>(input.data_ptr()),
          static_cast<uint8_t*>(output_q.data_ptr()),
          static_cast<uint8_t*>(output_s.data_ptr()),
          FUSE_SILU_AND_MUL ? static_cast<const sycl_scalar_t*>(input_secondary->data_ptr()) : nullptr,
          num_groups,
          num_tokens_per_expert,
          hidden_dim_num_groups,
          eps_f,
          is_column_major,
          idx_fits_u32};
      sycl_kernel_submit(
          sycl::range<1>(static_cast<size_t>(num_blocks * kWorkGroupSize)),
          sycl::range<1>(static_cast<size_t>(kWorkGroupSize)),
          queue,
          kernel);
    });
  });
}

}  // namespace at::native::xpu

// ============================================================================
// Host launchers in global namespace (matching include/sgl_kernel_ops.h)
// ============================================================================

// Preconditions:
// - input, output_q: contiguous 2D XPU tensors of equal shape; input dtype in {Half, BFloat16};
//   output_q dtype == Float8_e4m3fn; output_s contiguous Float with numel == input.size(0).
SGL_KERNEL_EXPORT void sgl_per_token_quant_fp8(at::Tensor input, at::Tensor output_q, at::Tensor output_s) {
  CHECK_INPUT(2, input);
  CHECK_INPUT(output_q);
  CHECK_INPUT(output_s);
  CHECK_DTYPES(input, at::kHalf, at::kBFloat16);
  CHECK_DTYPE(at::kFloat8_e4m3fn, output_q);
  CHECK_DTYPE(at::kFloat, output_s);

  const int64_t num_tokens = input.size(0);
  const int64_t hidden_dim = input.size(1);
  CHECK_SAME_SHAPE(input, output_q);
  TORCH_CHECK(
      output_s.numel() == num_tokens,
      "output_s must have numel == num_tokens (",
      num_tokens,
      "), got ",
      output_s.numel());
  if (num_tokens == 0 || hidden_dim == 0) return;

  const c10::DeviceGuard device_guard(input.device());

  auto& queue = get_current_queue();
  const int dev_id = current_device_id();
  const int raw_vec_size = get_vec_size(max_vec_size_for_bytes(input.element_size()), {input, output_q});
  const int vec_size = (raw_vec_size == 2) ? 1 : raw_vec_size;

  const int64_t xe_cores = device_max_compute_units(dev_id);
  // Use 1 WG (256 threads) per token for small batches OR wide rows (hidden_dim >= 2048):
  // for wide rows, 1 sub-group per token puts ~8x more tokens concurrently in flight,
  // whose aggregate read+write working set can thrash L2 cache
  // and force DRAM reloads on pass 2.
  const bool use_warp_kernel =
      (num_tokens >= xe_cores * 2 * at::native::xpu::kPerTokenTokensPerWG) && hidden_dim < 2048;

  QUANT_PERF_SCOPE("per_token_quant_fp8", queue, input, output_q, output_s);

  AT_DISPATCH_REDUCED_FLOATING_TYPES(input.scalar_type(), "sgl_per_token_quant_fp8", [&] {
    using sycl_scalar_t = sycl_type_t<scalar_t>;
    DISPATCH_ALIGNED_VEC_SIZE(max_vec_size<sycl_scalar_t>(), vec_size, [&] {
      if constexpr (VEC_SIZE != 2) {
        constexpr int64_t kWgSize = 256;
        if (use_warp_kernel) {
          const int64_t num_wgs =
              (num_tokens + at::native::xpu::kPerTokenTokensPerWG - 1) / at::native::xpu::kPerTokenTokensPerWG;
          at::native::xpu::PerTokenQuantFP8WarpKernel<sycl_scalar_t, VEC_SIZE> kernel{
              static_cast<const sycl_scalar_t*>(input.data_ptr()),
              static_cast<uint8_t*>(output_q.data_ptr()),
              output_s.data_ptr<float>(),
              hidden_dim,
              num_tokens};
          sycl_kernel_submit(
              sycl::range<1>(static_cast<size_t>(num_wgs * kWgSize)),
              sycl::range<1>(static_cast<size_t>(kWgSize)),
              queue,
              kernel);
        } else {
          auto submit_block = [&]<int CACHED_ITERS>() {
            at::native::xpu::PerTokenQuantFP8BlockKernel<sycl_scalar_t, VEC_SIZE, CACHED_ITERS> kernel{
                static_cast<const sycl_scalar_t*>(input.data_ptr()),
                static_cast<uint8_t*>(output_q.data_ptr()),
                output_s.data_ptr<float>(),
                hidden_dim,
                num_tokens};
            sycl_kernel_submit(
                sycl::range<1>(static_cast<size_t>(num_tokens * kWgSize)),
                sycl::range<1>(static_cast<size_t>(kWgSize)),
                queue,
                kernel);
          };
          constexpr int kMaxCachedIters = 4;
          if constexpr (VEC_SIZE == max_vec_size<sycl_scalar_t>()) {
            if (hidden_dim / VEC_SIZE <= kMaxCachedIters * kWgSize) {
              submit_block.template operator()<kMaxCachedIters>();
              return;
            }
          }
          submit_block.template operator()<0>();
        }
      }
    });
  });
}

// Preconditions:
// - input, output_q, output_s: contiguous XPU tensors; input dtype in {Half, BFloat16};
//   output_q dtype == Float8_e4m3fn with equal numel; output_s dtype == Float with numel == 1.
// - When is_static == false, caller initializes output_s to 0; absmax and quantize run
//   asynchronously in order on the current queue without host-device sync.
SGL_KERNEL_EXPORT void
sgl_per_tensor_quant_fp8(at::Tensor input, at::Tensor output_q, at::Tensor output_s, bool is_static) {
  CHECK_INPUT(input);
  CHECK_INPUT(output_q);
  CHECK_INPUT(output_s);
  CHECK_DTYPES(input, at::kHalf, at::kBFloat16);
  CHECK_DTYPE(at::kFloat8_e4m3fn, output_q);
  CHECK_DTYPE(at::kFloat, output_s);
  CHECK_EQ(output_q.numel(), input.numel());
  TORCH_CHECK(output_s.numel() == 1, "output_s must have 1 element, got ", output_s.numel());

  const int64_t num_elements = input.numel();
  if (num_elements == 0) return;

  const c10::DeviceGuard device_guard(input.device());

  constexpr int64_t kBlockSize = 256;
  const int64_t max_blocks = is_static ? 4096 : 2048;
  const int64_t num_blocks = std::min((num_elements + kBlockSize - 1) / kBlockSize, max_blocks);

  auto& queue = get_current_queue();
  const int raw_vec_size =
      get_vec_size(max_vec_size_for_bytes(input.element_size()), {input, output_q}, /*has_tail=*/true);
  const int vec_size = (raw_vec_size == 2) ? 1 : raw_vec_size;
  sycl::range<1> global_range(static_cast<size_t>(num_blocks * kBlockSize));
  sycl::range<1> local_range(static_cast<size_t>(kBlockSize));

  QUANT_PERF_SCOPE("per_tensor_quant_fp8", queue, input, output_q, output_s);

  AT_DISPATCH_REDUCED_FLOATING_TYPES(input.scalar_type(), "sgl_per_tensor_quant_fp8", [&] {
    using sycl_scalar_t = sycl_type_t<scalar_t>;
    DISPATCH_ALIGNED_VEC_SIZE(max_vec_size<sycl_scalar_t>(), vec_size, [&] {
      if constexpr (VEC_SIZE != 2) {
        // get_current_queue() is an in-order SYCL queue, so PerTensorQuantFP8Kernel
        // observes output_s written by PerTensorAbsMaxKernel without host sync.
        if (!is_static) {
          at::native::xpu::PerTensorAbsMaxKernel<sycl_scalar_t, VEC_SIZE> absmax_kernel{
              static_cast<const sycl_scalar_t*>(input.data_ptr()), output_s.data_ptr<float>(), num_elements};
          sycl_kernel_submit(global_range, local_range, queue, absmax_kernel);
        }
        at::native::xpu::PerTensorQuantFP8Kernel<sycl_scalar_t, VEC_SIZE> quant_kernel{
            static_cast<const sycl_scalar_t*>(input.data_ptr()),
            static_cast<uint8_t*>(output_q.data_ptr()),
            output_s.data_ptr<float>(),
            num_elements};
        sycl_kernel_submit(global_range, local_range, queue, quant_kernel);
      }
    });
  });
}

#undef QUANT_PERF_SCOPE
