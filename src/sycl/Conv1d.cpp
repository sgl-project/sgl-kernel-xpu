/* Copyright 2025 SGLang Team. All Rights Reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

                http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#include "Conv1d.h"

#include <ATen/ATen.h>
#include <c10/core/DeviceGuard.h>
#include <c10/xpu/XPUStream.h>
#include <torch/all.h>

#include <cstdint>
#include <optional>
#include <sycl/sycl.hpp>

#include "SGLKernelPerf.h"
#include "SYCLHelpers.h"
#include "Utils.h"
#include "VecUtils.h"
#include "sgl_kernel/aligned_vec.h"
#include "sgl_kernel_export.h"

/* [NB]: Depthwise 1D causal convolution kernels for Intel XPU (K in {2, 3, 4}, fast path K = 4).
 *
 * Three public entry points share one translation unit:
 *   1. causal_conv1d_fwd (Prefill / Varlen, in-place on x):
 *      - Token-major fast path (K == 4, x_c_stride == 1, aligned): 2D virtual tiling over time and channels.
 *        x [T, D] -> view [T/BT, BT, D/BD, BD] -> parallel across (tiles, D/BD), serial over BT.
 *        Multi-tile launches run a tiny SaveTileHaloKernel to snapshot (K-1) boundary rows and initial
 *        conv_states into a channel-contiguous halo buffer so the main kernel updates x and conv_states
 *        in place with zero race and zero full-tensor copy.
 *      - Strided / K in {2, 3} fallback: 1 work-item per (batch, channel), serial over T.
 *
 *   2. causal_conv1d_update (Decode):
 *      - Single-step BLD (K == 4, seqlen == 1, conv_state c_stride == 1): 0 SLM, aligned_vec<T, 4>.
 *      - Single-step BDL (K == 4, seqlen == 1, conv_state [slots, D, 3]): SG=32 cooperative 128B/SG
 *        coalesced load into 384B/SG SLM (bank-conflict-free stride-3 access), SIMD FMA, coalesced store.
 *      - Fallback (seqlen > 1, state_len > K-1, cache_seqlens, K in {2, 3}, or unaligned): 1 item per (b, c).
 *
 *   3. causal_conv1d_update_verify (Speculative / EAGLE Tree Verify):
 *      - Tree-decode kernel (AT_DISPATCH_INDEX_TYPES) + 3D-parallel (batch, step, d_blocks) verify kernel
 *        with SG=32 cooperative SLM for BDL conv_state and intermediate_conv_window, plus compact fallback.
 *
 * All tensor strides and global offsets use 64-bit int64_t. Accumulation and SiLU run in FP32.
 */

namespace {

using sgl::conv1d::conv1d_step_k4;
using sgl::conv1d::conv1d_step_scalar;
using sgl::conv1d::fast_silu;
using sgl::conv1d::FastSiLU;
using sgl::conv1d::kFastHist;
using sgl::conv1d::kFastWidth;
using sgl::conv1d::kSubGroupSize;
using sgl::conv1d::load_bias_f32;
using sgl::conv1d::load_weights_k4;

constexpr int kVerifyMaxCacheSteps = 128;

/* Parameter structs (shared base for all three ops) */

struct ConvBaseParams {
  int64_t batch = 0;
  int64_t dim = 0;
  int64_t pad_slot_id = -1;
  int width = 0;
  bool silu_activation = false;

  int64_t x_batch_stride = 0;
  int64_t x_c_stride = 0;
  int64_t x_l_stride = 0;
  int64_t cs_batch_stride = 0;
  int64_t cs_c_stride = 0;
  int64_t cs_l_stride = 0;

  void* x_ptr = nullptr;
  const void* w_ptr = nullptr;
  const void* bias_ptr = nullptr;
  void* cs_ptr = nullptr;
  const int* cache_indices_ptr = nullptr;
};

struct FwdParams : ConvBaseParams {
  int64_t seqlen = 0;  // total_tokens for varlen, per-seq length for 3D
  int block_t = 0;
  int block_t_shift = 0;
  uint32_t tiles_per_seq_3d = 0;
  bool x_16b_aligned = false;
  bool cs_c_aligned = false;

  int64_t halo_tile_stride = 0;
  int64_t halo_l_stride = 0;

  void* halo_ptr = nullptr;
  const int* query_start_loc_ptr = nullptr;
  const bool* has_initial_state_ptr = nullptr;
};

struct UpdateParams : ConvBaseParams {
  int64_t seqlen = 0;
  int64_t state_len = 0;
  const int* cache_seqlens_ptr = nullptr;
};

struct VerifyParams : ConvBaseParams {
  int64_t cache_steps = 0;
  bool cs_c_aligned = false;
  bool cs_bdl_aligned = false;

  int64_t out_batch_stride = 0;
  int64_t out_c_stride = 0;
  int64_t out_l_stride = 0;
  int64_t inter_seq_stride = 0;
  int64_t inter_step_stride = 0;
  int64_t inter_dim_stride = 0;
  int64_t inter_win_stride = 0;

  void* out_ptr = nullptr;
  void* inter_ptr = nullptr;
  const int* inter_indices_ptr = nullptr;
  const int* parent_idx_ptr = nullptr;
};

// Path A: causal_conv1d_fwd (Prefill / Varlen & 3D)
inline bool resolve_fwd_tile(
    const FwdParams& p,
    uint32_t tile_id,
    int64_t& batch_id,
    int64_t& seq_start,
    int64_t& cur_seqlen,
    int64_t& tile_start) {
  if (p.query_start_loc_ptr == nullptr) {
    if (p.tiles_per_seq_3d == 0) {
      return false;
    }
    const uint32_t b = tile_id / p.tiles_per_seq_3d;
    if (static_cast<int64_t>(b) >= p.batch) {
      return false;
    }
    batch_id = static_cast<int64_t>(b);
    seq_start = 0;
    cur_seqlen = p.seqlen;
    tile_start = static_cast<int64_t>(tile_id - b * p.tiles_per_seq_3d) << p.block_t_shift;
    return tile_start < cur_seqlen;
  }
  if (p.batch == 1) {
    batch_id = 0;
    seq_start = static_cast<int64_t>(p.query_start_loc_ptr[0]);
    cur_seqlen = static_cast<int64_t>(p.query_start_loc_ptr[1]) - seq_start;
    tile_start = static_cast<int64_t>(tile_id) << p.block_t_shift;
    return tile_start < cur_seqlen;
  }
  int64_t acc = 0;
  const int64_t bt_mask = (int64_t{1} << p.block_t_shift) - 1;
  for (int64_t b = 0; b < p.batch; ++b) {
    const int64_t s0 = static_cast<int64_t>(p.query_start_loc_ptr[b]);
    const int64_t s1 = static_cast<int64_t>(p.query_start_loc_ptr[b + 1]);
    const int64_t len = s1 - s0;
    const int64_t ntiles = (len > 0) ? ((len + bt_mask) >> p.block_t_shift) : 0;
    if (static_cast<int64_t>(tile_id) < acc + ntiles) {
      batch_id = b;
      seq_start = s0;
      cur_seqlen = len;
      tile_start = (static_cast<int64_t>(tile_id) - acc) << p.block_t_shift;
      return true;
    }
    acc += ntiles;
  }
  return false;
}

// Type-erased bitwise copy (uint16_t for bf16/fp16, uint32_t for fp32) that snapshots
// each tile's 3 predecessor rows (or initial conv_states for tile 0) into halo_buf.
template <typename BitsT>
struct SaveTileHaloKernel {
  static constexpr int kVecSize = max_vec_size<BitsT>();
  static constexpr int kWorkGroupSize = 64;
  static constexpr int kChannelsPerBlock = kWorkGroupSize * kVecSize;
  using iVec = aligned_vec<BitsT, kVecSize>;

  FwdParams p;

  [[sycl::reqd_sub_group_size(kSubGroupSize)]] void operator()(sycl::nd_item<2> item) const {
    const uint32_t tile_id = static_cast<uint32_t>(item.get_group(0));
    const int64_t ch =
        (static_cast<int64_t>(item.get_group(1)) * kWorkGroupSize + static_cast<int64_t>(item.get_local_id(1))) *
        kVecSize;
    if (ch >= p.dim) {
      return;
    }

    int64_t batch_id = 0, seq_start = 0, cur_seqlen = 0, tile_start = 0;
    if (!resolve_fwd_tile(p, tile_id, batch_id, seq_start, cur_seqlen, tile_start)) {
      return;
    }

    const int64_t cache_idx =
        (p.cache_indices_ptr != nullptr) ? static_cast<int64_t>(p.cache_indices_ptr[batch_id]) : batch_id;
    if (cache_idx == p.pad_slot_id) {
      return;
    }

    auto* halo_base = reinterpret_cast<BitsT*>(p.halo_ptr) + static_cast<int64_t>(tile_id) * p.halo_tile_stride + ch;
    const bool full_vec = (ch + kVecSize <= p.dim);

    if (tile_start == 0) {
      const bool has_init =
          (p.cs_ptr != nullptr) && (p.has_initial_state_ptr != nullptr) && p.has_initial_state_ptr[batch_id];
      if (!has_init) {
        return;
      }
      const auto* cs_ptr = reinterpret_cast<const BitsT*>(p.cs_ptr) + cache_idx * p.cs_batch_stride;
      if (full_vec && p.cs_c_aligned && p.x_16b_aligned) {
#pragma unroll
        for (int w = 0; w < kFastHist; ++w) {
          iVec::load(cs_ptr + w * p.cs_l_stride + ch).store(halo_base + w * p.halo_l_stride);
        }
      } else {
        const int64_t active = full_vec ? kVecSize : (p.dim - ch);
#pragma unroll
        for (int w = 0; w < kFastHist; ++w) {
          for (int64_t e = 0; e < active; ++e) {
            halo_base[w * p.halo_l_stride + e] = cs_ptr[(ch + e) * p.cs_c_stride + w * p.cs_l_stride];
          }
        }
      }
    } else {
      const auto* x_ptr = reinterpret_cast<const BitsT*>(p.x_ptr);
      const int64_t seq_off =
          (p.query_start_loc_ptr != nullptr) ? (seq_start * p.x_l_stride) : (batch_id * p.x_batch_stride);
      const auto* x_seq = x_ptr + seq_off + ch;
      if (full_vec && p.x_16b_aligned) {
#pragma unroll
        for (int w = 0; w < kFastHist; ++w) {
          const int64_t src_t = tile_start - kFastHist + w;
          iVec::load(x_seq + src_t * p.x_l_stride).store(halo_base + w * p.halo_l_stride);
        }
      } else {
        const int64_t active = full_vec ? kVecSize : (p.dim - ch);
#pragma unroll
        for (int w = 0; w < kFastHist; ++w) {
          const int64_t src_t = tile_start - kFastHist + w;
          for (int64_t e = 0; e < active; ++e) {
            halo_base[w * p.halo_l_stride + e] = x_seq[src_t * p.x_l_stride + e];
          }
        }
      }
    }
  }
};

// Token-major 2D virtual-tiled causal conv1d forward kernel (K == 4, in-place on x).
// Caller guarantees x_c_stride == 1, dim % kVecSize == 0, and aligned x/weight/bias.
template <typename scalar_t>
struct CausalConv1dFwdTiledK4Kernel {
  static constexpr int kVecSize = 4;
  static constexpr int kWorkGroupSize = 64;
  static constexpr int kChannelsPerBlock = kWorkGroupSize * kVecSize;
  using bVec = aligned_vec<scalar_t, kVecSize>;
  using fVec = aligned_vec<float, kVecSize>;

  FwdParams p;

  [[sycl::reqd_sub_group_size(kSubGroupSize)]] void operator()(sycl::nd_item<2> item) const {
    const uint32_t tile_id = static_cast<uint32_t>(item.get_group(0));
    const int64_t ch =
        (static_cast<int64_t>(item.get_group(1)) * kWorkGroupSize + static_cast<int64_t>(item.get_local_id(1))) *
        kVecSize;
    if (ch >= p.dim) {
      return;
    }

    int64_t batch_id = 0, seq_start = 0, cur_seqlen = 0, tile_start = 0;
    if (!resolve_fwd_tile(p, tile_id, batch_id, seq_start, cur_seqlen, tile_start)) {
      return;
    }

    const int64_t cache_idx =
        (p.cache_indices_ptr != nullptr) ? static_cast<int64_t>(p.cache_indices_ptr[batch_id]) : batch_id;
    if (cache_idx == p.pad_slot_id) {
      return;
    }

    const int64_t tile_tokens = sycl::min(static_cast<int64_t>(p.block_t), cur_seqlen - tile_start);
    const bool is_last_tile = (tile_start + tile_tokens == cur_seqlen);
    const bool has_init =
        (p.cs_ptr != nullptr) && (p.has_initial_state_ptr != nullptr) && p.has_initial_state_ptr[batch_id];

    auto* x_ptr = reinterpret_cast<scalar_t*>(p.x_ptr);
    const auto* w_ptr = reinterpret_cast<const scalar_t*>(p.w_ptr);
    const auto* bias_ptr = reinterpret_cast<const scalar_t*>(p.bias_ptr);
    auto* cs_ptr = reinterpret_cast<scalar_t*>(p.cs_ptr);
    const auto* halo_ptr = reinterpret_cast<const scalar_t*>(p.halo_ptr);

    const int64_t seq_off =
        (p.query_start_loc_ptr != nullptr) ? (seq_start * p.x_l_stride) : (batch_id * p.x_batch_stride);
    auto* x_tile = x_ptr + seq_off + tile_start * p.x_l_stride + ch;

    bVec wt[kFastWidth];
    load_weights_k4<scalar_t, kVecSize>(w_ptr, ch, wt);
    const fVec b_val = load_bias_f32<scalar_t, kVecSize>(bias_ptr, ch);

    bVec h[kFastHist];
    if (tile_start > 0 || (has_init && halo_ptr != nullptr)) {
      const auto* halo_base = halo_ptr + static_cast<int64_t>(tile_id) * p.halo_tile_stride + ch;
#pragma unroll
      for (int w = 0; w < kFastHist; ++w) {
        h[w] = bVec::load(halo_base + w * p.halo_l_stride);
      }
    } else if (has_init) {
      if (p.cs_c_aligned) {
        const auto* cs_base = cs_ptr + cache_idx * p.cs_batch_stride + ch;
#pragma unroll
        for (int w = 0; w < kFastHist; ++w) {
          h[w] = bVec::load(cs_base + w * p.cs_l_stride);
        }
      } else {
        const auto* cs_base = cs_ptr + cache_idx * p.cs_batch_stride;
#pragma unroll
        for (int w = 0; w < kFastHist; ++w) {
#pragma unroll
          for (int e = 0; e < kVecSize; ++e) {
            h[w][e] = cs_base[(ch + e) * p.cs_c_stride + w * p.cs_l_stride];
          }
        }
      }
    } else {
#pragma unroll
      for (int w = 0; w < kFastHist; ++w) {
        h[w] = bVec::zero();
      }
    }

    // Software-pipelined time loop: overlap next-token load with current SIMD conv step + store.
    bVec cur = bVec::load(x_tile);
    for (int64_t t = 0; t < tile_tokens; ++t) {
      const bVec next_cur = (t + 1 < tile_tokens) ? bVec::load(x_tile + (t + 1) * p.x_l_stride) : cur;
      const fVec acc = conv1d_step_k4<scalar_t, kVecSize>(h, cur, wt, b_val, p.silu_activation);
      acc.template cast<scalar_t>().store(x_tile + t * p.x_l_stride);
      cur = next_cur;
    }

    if (is_last_tile && cs_ptr != nullptr) {
      if (p.cs_c_aligned) {
        auto* cs_base = cs_ptr + cache_idx * p.cs_batch_stride + ch;
#pragma unroll
        for (int w = 0; w < kFastHist; ++w) {
          h[w].store(cs_base + w * p.cs_l_stride);
        }
      } else {
        auto* cs_base = cs_ptr + cache_idx * p.cs_batch_stride;
#pragma unroll
        for (int w = 0; w < kFastHist; ++w) {
#pragma unroll
          for (int e = 0; e < kVecSize; ++e) {
            cs_base[(ch + e) * p.cs_c_stride + w * p.cs_l_stride] = h[w][e];
          }
        }
      }
    }
  }
};

// General fallback for Channel-Major, unaligned/odd dim, or width in {2, 3}.
template <typename scalar_t>
struct CausalConv1dFwdFallbackKernel {
  static constexpr int kWorkGroupSize = 64;

  FwdParams p;

  [[sycl::reqd_sub_group_size(kSubGroupSize)]] void operator()(sycl::nd_item<2> item) const {
    const int64_t batch_id = static_cast<int64_t>(item.get_group(0));
    const int64_t ch =
        static_cast<int64_t>(item.get_group(1)) * kWorkGroupSize + static_cast<int64_t>(item.get_local_id(1));
    if (batch_id >= p.batch || ch >= p.dim) {
      return;
    }

    const bool varlen = (p.query_start_loc_ptr != nullptr);
    const int64_t seq_start = varlen ? static_cast<int64_t>(p.query_start_loc_ptr[batch_id]) : 0;
    const int64_t cur_seqlen =
        varlen ? (static_cast<int64_t>(p.query_start_loc_ptr[batch_id + 1]) - seq_start) : p.seqlen;
    if (cur_seqlen <= 0) {
      return;
    }

    const int64_t cache_idx =
        (p.cache_indices_ptr != nullptr) ? static_cast<int64_t>(p.cache_indices_ptr[batch_id]) : batch_id;
    if (cache_idx == p.pad_slot_id) {
      return;
    }

    const int width = p.width;
    const bool has_init =
        (p.cs_ptr != nullptr) && (p.has_initial_state_ptr != nullptr) && p.has_initial_state_ptr[batch_id];

    auto* x_ptr = reinterpret_cast<scalar_t*>(p.x_ptr);
    const auto* w_ptr = reinterpret_cast<const scalar_t*>(p.w_ptr) + ch * width;
    const auto* bias_ptr = reinterpret_cast<const scalar_t*>(p.bias_ptr);
    auto* cs_ptr = reinterpret_cast<scalar_t*>(p.cs_ptr);
    const float b_val = (bias_ptr != nullptr) ? static_cast<float>(bias_ptr[ch]) : 0.0f;
    auto* x_base = x_ptr + (varlen ? (seq_start * p.x_l_stride) : (batch_id * p.x_batch_stride)) + ch * p.x_c_stride;
    const int64_t x_step = p.x_l_stride;

    if (width == kFastWidth) {
      const float wt0 = static_cast<float>(w_ptr[0]);
      const float wt1 = static_cast<float>(w_ptr[1]);
      const float wt2 = static_cast<float>(w_ptr[2]);
      const float wt3 = static_cast<float>(w_ptr[3]);

      float h0 = 0.0f, h1 = 0.0f, h2 = 0.0f;
      if (has_init) {
        const auto* cs_base = cs_ptr + cache_idx * p.cs_batch_stride + ch * p.cs_c_stride;
        h0 = static_cast<float>(cs_base[0]);
        h1 = static_cast<float>(cs_base[p.cs_l_stride]);
        h2 = static_cast<float>(cs_base[2 * p.cs_l_stride]);
      }

      auto* x_cur = x_base;
      float x_t = static_cast<float>(*x_cur);
      for (int64_t t = 0; t < cur_seqlen; ++t) {
        auto* x_next_ptr = x_cur + x_step;
        const float x_next = (t + 1 < cur_seqlen) ? static_cast<float>(*x_next_ptr) : 0.0f;
        float acc = sycl::fma(h0, wt0, b_val);
        acc = sycl::fma(h1, wt1, acc);
        acc = sycl::fma(h2, wt2, acc);
        acc = sycl::fma(x_t, wt3, acc);
        if (p.silu_activation) {
          acc = fast_silu(acc);
        }
        *x_cur = static_cast<scalar_t>(acc);
        h0 = h1;
        h1 = h2;
        h2 = x_t;
        x_t = x_next;
        x_cur = x_next_ptr;
      }

      if (cs_ptr != nullptr) {
        auto* cs_base = cs_ptr + cache_idx * p.cs_batch_stride + ch * p.cs_c_stride;
        cs_base[0] = static_cast<scalar_t>(h0);
        cs_base[p.cs_l_stride] = static_cast<scalar_t>(h1);
        cs_base[2 * p.cs_l_stride] = static_cast<scalar_t>(h2);
      }
      return;
    }

    const int hist_len = width - 1;
    float wt[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int w = 0; w < width; ++w) {
      wt[w] = static_cast<float>(w_ptr[w]);
    }

    scalar_t h[3] = {static_cast<scalar_t>(0.0f), static_cast<scalar_t>(0.0f), static_cast<scalar_t>(0.0f)};
    if (has_init) {
      const auto* cs_base = cs_ptr + cache_idx * p.cs_batch_stride + ch * p.cs_c_stride;
      for (int w = 0; w < hist_len; ++w) {
        h[w] = cs_base[w * p.cs_l_stride];
      }
    }

    for (int64_t t = 0; t < cur_seqlen; ++t) {
      const float acc = conv1d_step_scalar(h, x_base[t * x_step], wt, b_val, width, p.silu_activation);
      x_base[t * x_step] = static_cast<scalar_t>(acc);
    }

    if (cs_ptr != nullptr) {
      auto* cs_base = cs_ptr + cache_idx * p.cs_batch_stride + ch * p.cs_c_stride;
      for (int w = 0; w < hist_len; ++w) {
        cs_base[w * p.cs_l_stride] = h[w];
      }
    }
  }
};

// Path B: causal_conv1d_update (Decode Single-Step & Multi-Step / Circular)
// Single-step decode for K == 4, channel-contiguous conv_state ([slots, 3, D], BLD), 0 SLM.
template <typename scalar_t>
struct CausalConv1dUpdateBLDK4Kernel {
  static constexpr int kVecSize = 4;
  using bVec = aligned_vec<scalar_t, kVecSize>;
  using fVec = aligned_vec<float, kVecSize>;

  UpdateParams p;

  [[sycl::reqd_sub_group_size(kSubGroupSize)]] void operator()(sycl::nd_item<2> item) const {
    const int64_t batch_id = static_cast<int64_t>(item.get_group(0));
    const int64_t wg_size = static_cast<int64_t>(item.get_local_range(1));
    const int64_t ch =
        (static_cast<int64_t>(item.get_group(1)) * wg_size + static_cast<int64_t>(item.get_local_id(1))) * kVecSize;
    if (ch >= p.dim) {
      return;
    }

    const int64_t cache_idx =
        (p.cache_indices_ptr != nullptr) ? static_cast<int64_t>(p.cache_indices_ptr[batch_id]) : batch_id;
    if (cache_idx == p.pad_slot_id) {
      return;
    }

    auto* x_row = reinterpret_cast<scalar_t*>(p.x_ptr) + batch_id * p.x_batch_stride + ch;
    auto* cs_row = reinterpret_cast<scalar_t*>(p.cs_ptr) + cache_idx * p.cs_batch_stride + ch;

    bVec h[kFastHist];
#pragma unroll
    for (int w = 0; w < kFastHist; ++w) {
      h[w] = bVec::load(cs_row + w * p.cs_l_stride);
    }
    const bVec cur = bVec::load(x_row);

    bVec wt[kFastWidth];
    load_weights_k4<scalar_t, kVecSize>(reinterpret_cast<const scalar_t*>(p.w_ptr), ch, wt);
    fVec acc = load_bias_f32<scalar_t, kVecSize>(reinterpret_cast<const scalar_t*>(p.bias_ptr), ch);

#pragma unroll
    for (int w = 0; w < kFastHist; ++w) {
      acc = fVec::fma(h[w].template cast<float>(), wt[w].template cast<float>(), acc);
    }
    acc = fVec::fma(cur.template cast<float>(), wt[kFastHist].template cast<float>(), acc);
    if (p.silu_activation) {
      acc = acc.apply(FastSiLU{});
    }

    h[1].store(cs_row);
    h[2].store(cs_row + p.cs_l_stride);
    cur.store(cs_row + 2 * p.cs_l_stride);
    acc.template cast<scalar_t>().store(x_row);
  }
};

// Single-step decode for K == 4, SGLang default conv_state layout ([slots, D, 3], BDL).
// Each SG=32 handles 64 channels (kVecSize = 2) via 384B/SG SLM with bank-conflict-free stride-3 access.
template <typename scalar_t>
struct CausalConv1dUpdateBDLK4Kernel : public __SYCL_KER_CONFIG_CONVENTION__ {
  static constexpr int kVecSize = 2;
  static constexpr int kChannelsPerSubGroup = kSubGroupSize * kVecSize;  // 64
  static constexpr int kSlmElemsPerSubGroup = kChannelsPerSubGroup * kFastHist;
  using bVec = aligned_vec<scalar_t, kVecSize>;
  using fVec = aligned_vec<float, kVecSize>;

  UpdateParams p;
  int num_sgs;
  sycl::local_accessor<scalar_t, 1> slm;

  CausalConv1dUpdateBDLK4Kernel(const UpdateParams& params, int sgs) : p(params), num_sgs(sgs) {}

  void sycl_ker_config_convention(sycl::handler& cgh) {
    slm = sycl::local_accessor<scalar_t, 1>(sycl::range<1>(static_cast<size_t>(num_sgs) * kSlmElemsPerSubGroup), cgh);
  }

  [[sycl::reqd_sub_group_size(kSubGroupSize)]] void operator()(sycl::nd_item<2> item) const {
    const int64_t batch_id = static_cast<int64_t>(item.get_group(0));
    const int64_t cache_idx =
        (p.cache_indices_ptr != nullptr) ? static_cast<int64_t>(p.cache_indices_ptr[batch_id]) : batch_id;
    if (cache_idx == p.pad_slot_id) {
      return;
    }

    auto sg = item.get_sub_group();
    const int sg_id = static_cast<int>(sg.get_group_linear_id());
    const int lane = static_cast<int>(sg.get_local_linear_id());
    const int64_t sg_ch_base =
        (static_cast<int64_t>(item.get_group(1)) * num_sgs + static_cast<int64_t>(sg_id)) * kChannelsPerSubGroup;
    if (sg_ch_base >= p.dim) {
      return;
    }

    scalar_t* sg_slm = slm.template get_multi_ptr<sycl::access::decorated::no>().get() +
                       static_cast<int64_t>(sg_id) * kSlmElemsPerSubGroup;
    auto* cs_sg = reinterpret_cast<scalar_t*>(p.cs_ptr) + cache_idx * p.cs_batch_stride + sg_ch_base * kFastHist;

    // Step 1: Coalesced 128B/SG (bf16) loads of [64, 3] conv_state into per-SG SLM.
#pragma unroll
    for (int s = 0; s < kFastHist; ++s) {
      const int64_t off = (static_cast<int64_t>(s) * kSubGroupSize + lane) * kVecSize;
      bVec::load(cs_sg + off).store(sg_slm + off);
    }
    sycl::group_barrier(sg);

    // Step 2: Vectorized SLM read + SIMD FMA + SiLU + output store.
    const int64_t ch = sg_ch_base + static_cast<int64_t>(lane) * kVecSize;
    auto* x_row = reinterpret_cast<scalar_t*>(p.x_ptr) + batch_id * p.x_batch_stride + ch;
    const bVec cur = bVec::load(x_row);

    bVec s_raw[kFastHist];
    scalar_t* lane_slm = sg_slm + static_cast<int64_t>(lane) * kFastHist * kVecSize;
#pragma unroll
    for (int i = 0; i < kFastHist; ++i) {
      s_raw[i] = bVec::load(lane_slm + i * kVecSize);
    }

    bVec wt[kFastWidth];
    load_weights_k4<scalar_t, kVecSize>(reinterpret_cast<const scalar_t*>(p.w_ptr), ch, wt);
    fVec acc = load_bias_f32<scalar_t, kVecSize>(reinterpret_cast<const scalar_t*>(p.bias_ptr), ch);

    // Step 2.a: Unpack 2 channels x 3 state taps from s_raw[0..2] into 3 bVec taps h[0..2].
    const bVec h0{{s_raw[0][0], s_raw[1][1]}};
    const bVec h1{{s_raw[0][1], s_raw[2][0]}};
    const bVec h2{{s_raw[1][0], s_raw[2][1]}};
    acc = fVec::fma(h0.template cast<float>(), wt[0].template cast<float>(), acc);
    acc = fVec::fma(h1.template cast<float>(), wt[1].template cast<float>(), acc);
    acc = fVec::fma(h2.template cast<float>(), wt[2].template cast<float>(), acc);
    acc = fVec::fma(cur.template cast<float>(), wt[3].template cast<float>(), acc);
    if (p.silu_activation) {
      acc = acc.apply(FastSiLU{});
    }
    acc.template cast<scalar_t>().store(x_row);

    // Step 3: Pack shifted state [h1, h2, cur] into lane_slm and write back coalesced to global memory.
    const bVec s_new0{{h1[0], h2[0]}};
    const bVec s_new1{{cur[0], h1[1]}};
    const bVec s_new2{{h2[1], cur[1]}};
    s_new0.store(lane_slm);
    s_new1.store(lane_slm + kVecSize);
    s_new2.store(lane_slm + 2 * kVecSize);
    sycl::group_barrier(sg);

#pragma unroll
    for (int s = 0; s < kFastHist; ++s) {
      const int64_t off = (static_cast<int64_t>(s) * kSubGroupSize + lane) * kVecSize;
      bVec::load(sg_slm + off).store(cs_sg + off);
    }
  }
};

// General fallback for multi-step (seqlen > 1), state_len > width - 1, circular cache_seqlens,
// width in {2, 3}, or unaligned/non-multiple dim.
template <typename scalar_t>
struct CausalConv1dUpdateFallbackKernel {
  static constexpr int kWorkGroupSize = 64;

  UpdateParams p;

  [[sycl::reqd_sub_group_size(kSubGroupSize)]] void operator()(sycl::nd_item<2> item) const {
    const int64_t batch_id = static_cast<int64_t>(item.get_group(0));
    const int64_t ch =
        static_cast<int64_t>(item.get_group(1)) * kWorkGroupSize + static_cast<int64_t>(item.get_local_id(1));
    if (batch_id >= p.batch || ch >= p.dim) {
      return;
    }

    const int64_t cache_idx =
        (p.cache_indices_ptr != nullptr) ? static_cast<int64_t>(p.cache_indices_ptr[batch_id]) : batch_id;
    if (cache_idx == p.pad_slot_id) {
      return;
    }

    const int width = p.width;
    const int hist_len = width - 1;
    const int64_t state_len = p.state_len;

    auto* x_ptr = reinterpret_cast<scalar_t*>(p.x_ptr) + batch_id * p.x_batch_stride + ch * p.x_c_stride;
    const auto* w_ptr = reinterpret_cast<const scalar_t*>(p.w_ptr) + ch * width;
    const auto* bias_ptr = reinterpret_cast<const scalar_t*>(p.bias_ptr);
    auto* cs_ptr = reinterpret_cast<scalar_t*>(p.cs_ptr) + cache_idx * p.cs_batch_stride + ch * p.cs_c_stride;

    float wt[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int w = 0; w < width; ++w) {
      wt[w] = static_cast<float>(w_ptr[w]);
    }
    const float b_val = (bias_ptr != nullptr) ? static_cast<float>(bias_ptr[ch]) : 0.0f;

    const bool circular = (p.cache_seqlens_ptr != nullptr);
    const int64_t seqlen_offset = circular ? static_cast<int64_t>(p.cache_seqlens_ptr[batch_id]) : 0;

    scalar_t h[3] = {static_cast<scalar_t>(0.0f), static_cast<scalar_t>(0.0f), static_cast<scalar_t>(0.0f)};
    if (circular) {
      for (int w = 0; w < hist_len; ++w) {
        int64_t idx = (seqlen_offset - hist_len + w) % state_len;
        if (idx < 0) idx += state_len;
        h[w] = cs_ptr[idx * p.cs_l_stride];
      }
    } else {
      for (int w = 0; w < hist_len; ++w) {
        h[w] = cs_ptr[(state_len - hist_len + w) * p.cs_l_stride];
      }
      if (p.seqlen < state_len) {
        const int64_t keep = state_len - p.seqlen;
        for (int64_t i = 0; i < keep; ++i) {
          cs_ptr[i * p.cs_l_stride] = cs_ptr[(i + p.seqlen) * p.cs_l_stride];
        }
      }
    }

    for (int64_t t = 0; t < p.seqlen; ++t) {
      const scalar_t cur = x_ptr[t * p.x_l_stride];
      if (circular) {
        int64_t dst = (seqlen_offset + t) % state_len;
        if (dst < 0) dst += state_len;
        cs_ptr[dst * p.cs_l_stride] = cur;
      } else {
        const int64_t dst = state_len - p.seqlen + t;
        if (dst >= 0) {
          cs_ptr[dst * p.cs_l_stride] = cur;
        }
      }

      float acc = b_val;
      for (int w = 0; w < hist_len; ++w) {
        acc += static_cast<float>(h[w]) * wt[w];
      }
      acc += static_cast<float>(cur) * wt[hist_len];
      if (p.silu_activation) {
        acc = fast_silu(acc);
      }
      x_ptr[t * p.x_l_stride] = static_cast<scalar_t>(acc);

      for (int w = 0; w < hist_len - 1; ++w) {
        h[w] = h[w + 1];
      }
      h[hist_len - 1] = cur;
    }
  }
};

// Path C: causal_conv1d_update_verify (Speculative / EAGLE Tree Verify)
template <typename index_t>
struct CausalConv1dVerifyTreeDecodeKernel {
  const int* cache_indices;
  const index_t* retrieve_next_token;
  const index_t* retrieve_next_sibling;
  index_t* retrieve_parent_token;
  int* parent_idx;
  int64_t pad_slot_id;
  int64_t cache_steps;

  void operator()(sycl::item<1> item) const {
    const int64_t batch_id = static_cast<int64_t>(item.get_id(0));
    const int64_t cache_idx = (cache_indices != nullptr) ? static_cast<int64_t>(cache_indices[batch_id]) : batch_id;
    if (cache_idx == pad_slot_id) {
      return;
    }
    const int64_t row_off = batch_id * cache_steps;
    int* row = parent_idx + row_off;
    for (int64_t i = 0; i < cache_steps; ++i) {
      row[i] = 0;
    }
    for (int64_t t = 0; t < cache_steps; ++t) {
      const index_t child = retrieve_next_token[row_off + t];
      if (child != -1) {
        row[static_cast<int64_t>(child)] = static_cast<int>(t);
      }
      const index_t sibling = retrieve_next_sibling[row_off + t];
      if (sibling != -1) {
        row[static_cast<int64_t>(sibling)] = row[t];
      }
    }
    for (int64_t t = 0; t < cache_steps; ++t) {
      retrieve_parent_token[row_off + t] = static_cast<index_t>(row[t]);
    }
  }
};

// Fast 3D-parallel verify kernel (K == 4, dim % 64 == 0, aligned x/out/intermediate_conv_window).
// Parallel across (batch, cache_steps, d_blocks); SG=32 cooperative SLM for BDL conv_state and
// intermediate_conv_window with only 1 barrier on the store path (each lane overwrites its own lane_slm).
template <typename scalar_t>
struct CausalConv1dUpdateVerifyK4Kernel : public __SYCL_KER_CONFIG_CONVENTION__ {
  static constexpr int kVecSize = 2;
  static constexpr int kSubGroupsPerWorkGroup = 4;
  static constexpr int kWorkGroupSize = kSubGroupsPerWorkGroup * kSubGroupSize;  // 128
  static constexpr int kChannelsPerSubGroup = kSubGroupSize * kVecSize;          // 64
  static constexpr int kChannelsPerBlock = kWorkGroupSize * kVecSize;            // 256
  static constexpr int kSlmElemsPerSubGroup = kChannelsPerSubGroup * kFastHist;
  using bVec = aligned_vec<scalar_t, kVecSize>;
  using fVec = aligned_vec<float, kVecSize>;

  VerifyParams p;
  sycl::local_accessor<scalar_t, 1> slm;

  explicit CausalConv1dUpdateVerifyK4Kernel(const VerifyParams& params) : p(params) {}

  void sycl_ker_config_convention(sycl::handler& cgh) {
    slm = sycl::local_accessor<scalar_t, 1>(
        sycl::range<1>(static_cast<size_t>(kSubGroupsPerWorkGroup) * kSlmElemsPerSubGroup), cgh);
  }

  [[sycl::reqd_sub_group_size(kSubGroupSize)]] void operator()(sycl::nd_item<3> item) const {
    const int64_t batch_id = static_cast<int64_t>(item.get_group(0));
    const int64_t t = static_cast<int64_t>(item.get_group(1));
    auto sg = item.get_sub_group();
    const int sg_id = static_cast<int>(sg.get_group_linear_id());
    const int lane = static_cast<int>(sg.get_local_linear_id());
    const int64_t sg_ch_base =
        (static_cast<int64_t>(item.get_group(2)) * kSubGroupsPerWorkGroup + static_cast<int64_t>(sg_id)) *
        kChannelsPerSubGroup;
    if (sg_ch_base >= p.dim) {
      return;
    }
    const int64_t ch = sg_ch_base + static_cast<int64_t>(lane) * kVecSize;

    const auto* x_b = reinterpret_cast<const scalar_t*>(p.x_ptr) + batch_id * p.x_batch_stride + ch;
    auto* out_b = reinterpret_cast<scalar_t*>(p.out_ptr) + batch_id * p.out_batch_stride + ch;
    const int64_t cache_idx =
        (p.cache_indices_ptr != nullptr) ? static_cast<int64_t>(p.cache_indices_ptr[batch_id]) : batch_id;

    if (cache_idx == p.pad_slot_id) {
      bVec::load(x_b + t * p.x_l_stride).store(out_b + t * p.out_l_stride);
      return;
    }

    // Step 1: Resolve 4 ancestor token sources (negative encodes conv_state column -(tok + 1)).
    const int* batch_parent = (p.parent_idx_ptr != nullptr) ? (p.parent_idx_ptr + batch_id * p.cache_steps) : nullptr;
    int64_t src_tok[kFastWidth];
    {
      int64_t cur = t;
      int which_col = 0;
#pragma unroll
      for (int j = 0; j < kFastWidth; ++j) {
        src_tok[j] = cur;
        if (j + 1 < kFastWidth) {
          if (cur > 0) {
            cur = (batch_parent != nullptr) ? static_cast<int64_t>(batch_parent[cur]) : (cur - 1);
          } else {
            const int col_idx = sycl::max(0, (kFastHist - 1) + which_col);
            cur = -static_cast<int64_t>(col_idx) - 1;
            --which_col;
          }
        }
      }
    }

    scalar_t* sg_slm = slm.template get_multi_ptr<sycl::access::decorated::no>().get() +
                       static_cast<int64_t>(sg_id) * kSlmElemsPerSubGroup;
    scalar_t* lane_slm = sg_slm + static_cast<int64_t>(lane) * kFastHist * kVecSize;
    const auto* cs_b = reinterpret_cast<const scalar_t*>(p.cs_ptr) + cache_idx * p.cs_batch_stride;

    // Step 2: Load BDL conv_state into per-SG SLM only if this draft token reaches root.
    const bool use_slm_cs = (src_tok[kFastWidth - 1] < 0) && p.cs_bdl_aligned;
    bVec cs_raw[kFastHist];
    if (use_slm_cs) {
      const auto* cs_sg = cs_b + sg_ch_base * kFastHist;
#pragma unroll
      for (int s = 0; s < kFastHist; ++s) {
        const int64_t off = (static_cast<int64_t>(s) * kSubGroupSize + lane) * kVecSize;
        bVec::load(cs_sg + off).store(sg_slm + off);
      }
      sycl::group_barrier(sg);
#pragma unroll
      for (int i = 0; i < kFastHist; ++i) {
        cs_raw[i] = bVec::load(lane_slm + i * kVecSize);
      }
    }

    // Step 3: Compute K == 4 SIMD FMA + SiLU, store out, and collect window taps.
    bVec wt[kFastWidth];
    load_weights_k4<scalar_t, kVecSize>(reinterpret_cast<const scalar_t*>(p.w_ptr), ch, wt);
    fVec acc = load_bias_f32<scalar_t, kVecSize>(reinterpret_cast<const scalar_t*>(p.bias_ptr), ch);

    bVec win_taps[kFastHist];
#pragma unroll
    for (int j = 0; j < kFastWidth; ++j) {
      bVec cur_v;
      const int64_t tok = src_tok[j];
      if (tok >= 0) {
        cur_v = bVec::load(x_b + tok * p.x_l_stride);
      } else {
        const int col_idx = static_cast<int>(-tok - 1);
        if (use_slm_cs) {
          cur_v[0] = (col_idx == 0) ? cs_raw[0][0] : ((col_idx == 1) ? cs_raw[0][1] : cs_raw[1][0]);
          cur_v[1] = (col_idx == 0) ? cs_raw[1][1] : ((col_idx == 1) ? cs_raw[2][0] : cs_raw[2][1]);
        } else if (p.cs_c_aligned) {
          cur_v = bVec::load(cs_b + ch + static_cast<int64_t>(col_idx) * p.cs_l_stride);
        } else {
          cur_v[0] = cs_b[ch * p.cs_c_stride + static_cast<int64_t>(col_idx) * p.cs_l_stride];
          cur_v[1] = cs_b[(ch + 1) * p.cs_c_stride + static_cast<int64_t>(col_idx) * p.cs_l_stride];
        }
      }
      acc = fVec::fma(cur_v.template cast<float>(), wt[kFastWidth - 1 - j].template cast<float>(), acc);
      if (j < kFastHist) {
        win_taps[kFastHist - 1 - j] = cur_v;
      }
    }

    if (p.silu_activation) {
      acc = acc.apply(FastSiLU{});
    }
    acc.template cast<scalar_t>().store(out_b + t * p.out_l_stride);

    // Step 4: Pack win_taps[0..2] into lane_slm and execute 3 coalesced 128B/SG stores.
    const bVec w0{{win_taps[0][0], win_taps[1][0]}};
    const bVec w1{{win_taps[2][0], win_taps[0][1]}};
    const bVec w2{{win_taps[1][1], win_taps[2][1]}};
    w0.store(lane_slm);
    w1.store(lane_slm + kVecSize);
    w2.store(lane_slm + 2 * kVecSize);
    sycl::group_barrier(sg);

    const int64_t scratch_row =
        (p.inter_indices_ptr != nullptr) ? static_cast<int64_t>(p.inter_indices_ptr[batch_id]) : batch_id;
    auto* inter_sg = reinterpret_cast<scalar_t*>(p.inter_ptr) + scratch_row * p.inter_seq_stride +
                     t * p.inter_step_stride + sg_ch_base * kFastHist;
#pragma unroll
    for (int s = 0; s < kFastHist; ++s) {
      const int64_t off = (static_cast<int64_t>(s) * kSubGroupSize + lane) * kVecSize;
      bVec::load(sg_slm + off).store(inter_sg + off);
    }
  }
};

// General fallback verify kernel for width in {2, 3}, Channel-Major, or unaligned/odd dim.
template <typename scalar_t>
struct CausalConv1dUpdateVerifyFallbackKernel {
  static constexpr int kWorkGroupSize = 64;

  VerifyParams p;

  [[sycl::reqd_sub_group_size(kSubGroupSize)]] void operator()(sycl::nd_item<3> item) const {
    const int64_t batch_id = static_cast<int64_t>(item.get_group(0));
    const int64_t t = static_cast<int64_t>(item.get_group(1));
    const int64_t ch =
        static_cast<int64_t>(item.get_group(2)) * kWorkGroupSize + static_cast<int64_t>(item.get_local_id(2));
    if (ch >= p.dim) {
      return;
    }

    const auto* x_b = reinterpret_cast<const scalar_t*>(p.x_ptr) + batch_id * p.x_batch_stride;
    auto* out_b = reinterpret_cast<scalar_t*>(p.out_ptr) + batch_id * p.out_batch_stride;
    const int64_t cache_idx =
        (p.cache_indices_ptr != nullptr) ? static_cast<int64_t>(p.cache_indices_ptr[batch_id]) : batch_id;
    if (cache_idx == p.pad_slot_id) {
      out_b[ch * p.out_c_stride + t * p.out_l_stride] = x_b[ch * p.x_c_stride + t * p.x_l_stride];
      return;
    }

    const int width = p.width;
    const int hist_len = width - 1;
    const auto* w_ptr = reinterpret_cast<const scalar_t*>(p.w_ptr) + ch * width;
    const auto* bias_ptr = reinterpret_cast<const scalar_t*>(p.bias_ptr);
    const auto* cs_b = reinterpret_cast<const scalar_t*>(p.cs_ptr) + cache_idx * p.cs_batch_stride + ch * p.cs_c_stride;
    const int64_t scratch_row =
        (p.inter_indices_ptr != nullptr) ? static_cast<int64_t>(p.inter_indices_ptr[batch_id]) : batch_id;
    auto* inter_t = reinterpret_cast<scalar_t*>(p.inter_ptr) + scratch_row * p.inter_seq_stride +
                    t * p.inter_step_stride + ch * p.inter_dim_stride;
    const int* batch_parent = (p.parent_idx_ptr != nullptr) ? (p.parent_idx_ptr + batch_id * p.cache_steps) : nullptr;

    float acc = (bias_ptr != nullptr) ? static_cast<float>(bias_ptr[ch]) : 0.0f;
    int64_t cur = t;
    int which_col = 0;
    scalar_t cur_val = x_b[ch * p.x_c_stride + cur * p.x_l_stride];
    for (int j = 0; j < width; ++j) {
      acc += static_cast<float>(cur_val) * static_cast<float>(w_ptr[width - 1 - j]);
      if (j < hist_len) {
        inter_t[(hist_len - 1 - j) * p.inter_win_stride] = cur_val;
      }
      if (j + 1 < width) {
        if (cur > 0) {
          cur = (batch_parent != nullptr) ? static_cast<int64_t>(batch_parent[cur]) : (cur - 1);
          cur_val = x_b[ch * p.x_c_stride + cur * p.x_l_stride];
        } else {
          const int col_idx = sycl::max(0, (hist_len - 1) + which_col);
          cur_val = cs_b[static_cast<int64_t>(col_idx) * p.cs_l_stride];
          --which_col;
        }
      }
    }
    if (p.silu_activation) {
      acc = fast_silu(acc);
    }
    out_b[ch * p.out_c_stride + t * p.out_l_stride] = static_cast<scalar_t>(acc);
  }
};

}  // namespace

/* Public C++ Entry Points */

// Depthwise 1D causal convolution forward (prefill / varlen, in-place on x).
// Preconditions:
//   x                 : [dim, total_tokens] (varlen) or [batch, dim, seqlen] (3D), fp16/bf16 on XPU.
//   weight            : [dim, width], contiguous, width in {2, 3, 4}, same dtype as x.
//   bias_             : [dim] (optional), contiguous, same dtype as x.
//   conv_states       : [slots, dim, width - 1] (optional), same dtype as x; valid non-pad slots unique.
//   query_start_loc   : [batch + 1] (optional), int32.
//   cache_indices     : [batch] (optional), int32.
//   has_initial_state : [batch] (optional), bool.
SGL_KERNEL_EXPORT void causal_conv1d_fwd(
    at::Tensor& x,
    const at::Tensor& weight,
    const std::optional<at::Tensor>& bias_,
    const std::optional<at::Tensor>& conv_states,
    const std::optional<at::Tensor>& query_start_loc,
    const std::optional<at::Tensor>& cache_indices,
    const std::optional<at::Tensor>& has_initial_state,
    bool silu_activation,
    int64_t pad_slot_id) {
  c10::DeviceGuard device_guard(x.device());
  CHECK_DEVICE(x);
  const auto input_type = x.scalar_type();
  CHECK_DTYPES(x, at::kHalf, at::kBFloat16);
  CHECK_INPUT(2, input_type, weight);
  TORCH_CHECK(weight.device() == x.device(), "weight must be on the same device as x");

  const bool is_varlen = query_start_loc.has_value();
  CHECK_DIM(is_varlen ? 2 : 3, x);
  const int64_t batch_size = is_varlen ? (query_start_loc->size(0) - 1) : x.size(0);
  const int64_t dim = is_varlen ? x.size(0) : x.size(1);
  const int64_t seqlen = is_varlen ? x.size(1) : x.size(2);
  const int64_t width = weight.size(1);
  CHECK_SHAPE(weight, dim, width);
  TORCH_CHECK(width >= 2 && width <= 4, "causal_conv1d_fwd: width must be 2, 3, or 4");

  if (bias_.has_value()) {
    const auto& bias = *bias_;
    CHECK_LAST_DIM_CONTIGUOUS_INPUT(1, input_type, bias);
    TORCH_CHECK(bias.device() == x.device(), "bias must be on the same device as x");
    CHECK_SHAPE(bias, dim);
  }
  if (has_initial_state.has_value()) {
    const auto& his = *has_initial_state;
    CHECK_DEVICE(his);
    TORCH_CHECK(his.device() == x.device(), "has_initial_state must be on the same device as x");
    CHECK_DTYPE(at::kBool, his);
    CHECK_SHAPE(his, batch_size);
  }
  if (is_varlen) {
    const auto& qsl = *query_start_loc;
    CHECK_DEVICE(qsl);
    TORCH_CHECK(qsl.device() == x.device(), "query_start_loc must be on the same device as x");
    CHECK_DTYPE(at::kInt, qsl);
    TORCH_CHECK(qsl.dim() == 1 && qsl.size(0) >= 1, "query_start_loc must be 1D");
  }
  if (cache_indices.has_value()) {
    const auto& ci = *cache_indices;
    CHECK_DEVICE(ci);
    TORCH_CHECK(ci.device() == x.device(), "cache_indices must be on the same device as x");
    CHECK_DTYPE(at::kInt, ci);
    CHECK_SHAPE(ci, batch_size);
  }
  if (conv_states.has_value()) {
    const auto& cs = *conv_states;
    CHECK_DEVICE(cs);
    TORCH_CHECK(cs.device() == x.device(), "conv_states must be on the same device as x");
    CHECK_DTYPE(input_type, cs);
    CHECK_DIM(3, cs);
    CHECK_SHAPE(cs, cs.size(0), dim, width - 1);
  }
  if (batch_size <= 0 || dim <= 0 || seqlen <= 0) {
    return;
  }

  FwdParams p;
  p.batch = batch_size;
  p.dim = dim;
  p.seqlen = seqlen;
  p.width = static_cast<int>(width);
  p.pad_slot_id = pad_slot_id;
  p.silu_activation = silu_activation;
  p.x_ptr = x.data_ptr();
  p.w_ptr = weight.data_ptr();
  p.bias_ptr = bias_.has_value() ? bias_->data_ptr() : nullptr;
  p.query_start_loc_ptr = is_varlen ? query_start_loc->data_ptr<int>() : nullptr;
  p.cache_indices_ptr = cache_indices.has_value() ? cache_indices->data_ptr<int>() : nullptr;
  p.has_initial_state_ptr = has_initial_state.has_value() ? has_initial_state->data_ptr<bool>() : nullptr;

  p.x_batch_stride = is_varlen ? 0 : x.stride(0);
  p.x_c_stride = x.stride(is_varlen ? 0 : 1);
  p.x_l_stride = x.stride(is_varlen ? 1 : 2);

  int64_t cs_slots = 0;
  if (conv_states.has_value()) {
    p.cs_ptr = conv_states->data_ptr();
    cs_slots = conv_states->size(0);
    p.cs_batch_stride = conv_states->stride(0);
    p.cs_c_stride = conv_states->stride(-2);
    p.cs_l_stride = conv_states->stride(-1);
  }

  auto queue = at::xpu::getCurrentXPUStream().queue();
  SGL_KERNEL_PERF_SCOPE(
      "causal_conv1d_fwd",
      queue,
      2.0 * static_cast<double>(x.numel()) * x.element_size() +
          static_cast<double>(weight.numel()) * weight.element_size(),
      2.0 * static_cast<double>(batch_size) * seqlen * dim * width);

  // [NB]: causal_conv1d_fwd fast path (CausalConv1dFwdTiledK4Kernel)
  //   - Entry: width == 4, token-major (x_c_stride == 1), dim % 4 == 0, 8B-aligned x/weight/bias.
  //   - Fast vs fallback:
  //       * Fallback assigns 1 item per (batch, channel) serially over the entire sequence.
  //       * Fast path 2D-tiles across (time_tiles, D / 256) with a lightweight SaveTileHaloKernel
  //         (~4.7% traffic) for race-free in-place updates, 8B aligned_vec<T, 4> loads/stores,
  //         and software-pipelined next-token prefetch within 128 GRFs.
  constexpr int kFwdVec = 4;
  const size_t elem_size = x.element_size();
  const size_t fwd_align = kFwdVec * elem_size;
  const bool use_fast_path =
      (width == kFastWidth) && (p.x_c_stride == 1) && (dim % kFwdVec == 0) && is_ptr_aligned(p.x_ptr, fwd_align) &&
      is_ptr_aligned(p.w_ptr, fwd_align) && (p.bias_ptr == nullptr || is_ptr_aligned(p.bias_ptr, fwd_align)) &&
      (p.x_l_stride % kFwdVec == 0) && (is_varlen || batch_size <= 1 || p.x_batch_stride % kFwdVec == 0);

  if (use_fast_path) {
    const int64_t total_tokens = is_varlen ? seqlen : (batch_size * seqlen);
    const bool is_single_pass = is_varlen ? (total_tokens <= 32) : (seqlen <= 32);
    const int block_t_shift = is_single_pass ? 5 : ((total_tokens <= 256) ? 4 : 6);
    const int block_t = 1 << block_t_shift;
    p.block_t = block_t;
    p.block_t_shift = block_t_shift;

    int64_t max_tiles = 0;
    if (is_varlen) {
      max_tiles = is_single_pass ? batch_size : (div_up(total_tokens, static_cast<int64_t>(block_t)) + batch_size);
    } else {
      const int64_t tiles_per_seq = div_up(seqlen, static_cast<int64_t>(block_t));
      TORCH_CHECK(tiles_per_seq <= static_cast<int64_t>(UINT32_MAX), "causal_conv1d_fwd: seqlen too large");
      p.tiles_per_seq_3d = static_cast<uint32_t>(tiles_per_seq);
      max_tiles = batch_size * tiles_per_seq;
    }

    if (p.cs_ptr != nullptr && p.cs_c_stride == 1) {
      p.cs_c_aligned = is_ptr_aligned(p.cs_ptr, fwd_align) && (cs_slots <= 1 || p.cs_batch_stride % kFwdVec == 0) &&
                       (p.cs_l_stride % kFwdVec == 0);
    }

    at::Tensor halo_buf;
    if (!is_single_pass) {
      const int kHaloVec = max_vec_size<uint16_t>();  // 8 (16B for bf16/fp16)
      const int64_t halo_dim = div_up(dim, static_cast<int64_t>(kHaloVec)) * kHaloVec;
      halo_buf = at::empty({max_tiles, kFastHist, halo_dim}, x.options());
      p.halo_ptr = halo_buf.data_ptr();
      p.halo_tile_stride = halo_buf.stride(0);
      p.halo_l_stride = halo_buf.stride(1);

      FwdParams hp = p;
      hp.x_16b_aligned = is_ptr_aligned(p.x_ptr, kArchMaxVecBytes) && (p.x_l_stride % kHaloVec == 0) &&
                         (is_varlen || batch_size <= 1 || p.x_batch_stride % kHaloVec == 0);
      hp.cs_c_aligned = (p.cs_ptr != nullptr) && (p.cs_c_stride == 1) && is_ptr_aligned(p.cs_ptr, kArchMaxVecBytes) &&
                        (cs_slots <= 1 || p.cs_batch_stride % kHaloVec == 0) && (p.cs_l_stride % kHaloVec == 0);

      using HaloKer = SaveTileHaloKernel<uint16_t>;
      const int64_t d_blocks = div_up(dim, static_cast<int64_t>(HaloKer::kChannelsPerBlock));
      sycl_kernel_submit(
          sycl::range<2>(static_cast<size_t>(max_tiles), static_cast<size_t>(d_blocks * HaloKer::kWorkGroupSize)),
          sycl::range<2>(1, HaloKer::kWorkGroupSize),
          queue,
          HaloKer{hp});
    }

    SYCL_DISPATCH_FLOATING_TYPES_V1(input_type, "causal_conv1d_fwd", [&]() {
      using Ker = CausalConv1dFwdTiledK4Kernel<scalar_t>;
      const int64_t d_blocks = div_up(dim, static_cast<int64_t>(Ker::kChannelsPerBlock));
      sycl_kernel_submit(
          sycl::range<2>(static_cast<size_t>(max_tiles), static_cast<size_t>(d_blocks * Ker::kWorkGroupSize)),
          sycl::range<2>(1, Ker::kWorkGroupSize),
          queue,
          Ker{p});
    });
  } else {
    SYCL_DISPATCH_FLOATING_TYPES_V1(input_type, "causal_conv1d_fwd_fallback", [&]() {
      using Ker = CausalConv1dFwdFallbackKernel<scalar_t>;
      const int64_t d_blocks = div_up(dim, static_cast<int64_t>(Ker::kWorkGroupSize));
      sycl_kernel_submit(
          sycl::range<2>(static_cast<size_t>(batch_size), static_cast<size_t>(d_blocks * Ker::kWorkGroupSize)),
          sycl::range<2>(1, Ker::kWorkGroupSize),
          queue,
          Ker{p});
    });
  }
}

// Depthwise 1D causal convolution decode update (in-place on x and conv_state).
// Preconditions:
//   x                   : [batch, dim, seqlen], fp16/bf16 on XPU.
//   conv_state          : [slots, dim, state_len] with state_len >= width - 1, same dtype as x.
//   weight              : [dim, width], contiguous, width in {2, 3, 4}, same dtype as x.
//   bias_               : [dim] (optional), contiguous, same dtype as x.
//   cache_seqlens_      : [batch] (optional), int32.
//   conv_state_indices_ : [batch] (optional), int32.
SGL_KERNEL_EXPORT void causal_conv1d_update(
    at::Tensor& x,
    at::Tensor& conv_state,
    const at::Tensor& weight,
    const std::optional<at::Tensor>& bias_,
    bool silu_activation,
    const std::optional<at::Tensor>& cache_seqlens_,
    const std::optional<at::Tensor>& conv_state_indices_,
    int64_t pad_slot_id) {
  c10::DeviceGuard device_guard(x.device());
  CHECK_DEVICE(x);
  CHECK_DEVICE(conv_state);
  TORCH_CHECK(conv_state.device() == x.device(), "conv_state must be on the same device as x");
  CHECK_DIM(3, x);
  const auto input_type = x.scalar_type();
  CHECK_DTYPES(x, at::kHalf, at::kBFloat16);
  CHECK_DTYPE(input_type, conv_state);
  CHECK_INPUT(2, input_type, weight);
  TORCH_CHECK(weight.device() == x.device(), "weight must be on the same device as x");

  const int64_t batch_size = x.size(0);
  const int64_t dim = x.size(1);
  const int64_t seqlen = x.size(2);
  const int64_t width = weight.size(1);
  const int64_t state_len = conv_state.size(2);

  CHECK_SHAPE(weight, dim, width);
  TORCH_CHECK(state_len >= width - 1, "conv_state_len must be >= width - 1");
  TORCH_CHECK(width >= 2 && width <= 4, "causal_conv1d only supports width between 2 and 4");

  if (bias_.has_value()) {
    const auto& bias = *bias_;
    CHECK_LAST_DIM_CONTIGUOUS_INPUT(1, input_type, bias);
    CHECK_SHAPE(bias, dim);
  }
  if (cache_seqlens_.has_value()) {
    const auto& cache_seqlens = *cache_seqlens_;
    CHECK_LAST_DIM_CONTIGUOUS_INPUT(1, at::kInt, cache_seqlens);
    CHECK_SHAPE(cache_seqlens, batch_size);
  }
  if (conv_state_indices_.has_value()) {
    const auto& idx = *conv_state_indices_;
    CHECK_LAST_DIM_CONTIGUOUS_INPUT(1, at::kInt, idx);
    CHECK_SHAPE(idx, batch_size);
    CHECK_SHAPE(conv_state, conv_state.size(0), dim, state_len);
  } else {
    CHECK_SHAPE(conv_state, batch_size, dim, state_len);
  }
  if (batch_size <= 0 || dim <= 0 || seqlen <= 0) {
    return;
  }

  UpdateParams p;
  p.batch = batch_size;
  p.dim = dim;
  p.seqlen = seqlen;
  p.state_len = state_len;
  p.width = static_cast<int>(width);
  p.pad_slot_id = pad_slot_id;
  p.silu_activation = silu_activation;
  p.x_ptr = x.data_ptr();
  p.w_ptr = weight.data_ptr();
  p.bias_ptr = bias_.has_value() ? bias_->data_ptr() : nullptr;
  p.cs_ptr = conv_state.data_ptr();
  p.cache_seqlens_ptr = cache_seqlens_.has_value() ? cache_seqlens_->data_ptr<int>() : nullptr;
  p.cache_indices_ptr = conv_state_indices_.has_value() ? conv_state_indices_->data_ptr<int>() : nullptr;

  p.x_batch_stride = x.stride(0);
  p.x_c_stride = x.stride(1);
  p.x_l_stride = x.stride(2);
  p.cs_batch_stride = conv_state.stride(0);
  p.cs_c_stride = conv_state.stride(1);
  p.cs_l_stride = conv_state.stride(2);

  auto queue = at::xpu::getCurrentXPUStream().queue();
  SGL_KERNEL_PERF_SCOPE(
      "causal_conv1d_update",
      queue,
      2.0 * static_cast<double>(batch_size) * dim * width * x.element_size(),
      2.0 * static_cast<double>(batch_size) * seqlen * dim * width);

  // [NB]: causal_conv1d_update fast paths (BDL & BLD single-step K == 4)
  //   - Entry: width == 4, seqlen == 1, no circular cache_seqlens, state_len == 3, x_c_stride == 1.
  //   - Fast vs fallback:
  //       * Fallback does scalar 2B loads/stores per channel (stride-3 uncoalesced on [B, D, 3]).
  //       * use_bdl_fast_path ([slots, D, 3], dim % 64 == 0): SG=32 cooperatively stages 128B/SG
  //         into 384B/SG SLM with bank-conflict-free stride-3 access (kVecSize = 2).
  //       * use_bld_fast_path ([slots, 3, D], dim % 4 == 0): 0-SLM 8B aligned_vec<T, 4> direct R/W.
  const bool is_single_k4 = (width == kFastWidth) && (seqlen == 1) && !cache_seqlens_.has_value() &&
                            (state_len == kFastHist) && (p.x_c_stride == 1);
  if (is_single_k4) {
    const size_t elem_size = x.element_size();
    const int64_t cs_slots = conv_state.size(0);
    const int num_sgs = (batch_size <= 8) ? 2 : 4;
    const int wg_size = num_sgs * kSubGroupSize;

    const bool use_bdl_fast_path = (p.cs_l_stride == 1) && (p.cs_c_stride == kFastHist) && (dim % 64 == 0) &&
                                   is_ptr_aligned(p.x_ptr, 2 * elem_size) && is_ptr_aligned(p.cs_ptr, 2 * elem_size) &&
                                   is_ptr_aligned(p.w_ptr, 4 * elem_size) &&
                                   (p.bias_ptr == nullptr || is_ptr_aligned(p.bias_ptr, 2 * elem_size)) &&
                                   (batch_size <= 1 || p.x_batch_stride % 2 == 0) &&
                                   (cs_slots <= 1 || p.cs_batch_stride % 2 == 0);
    const bool use_bld_fast_path = (p.cs_c_stride == 1) && (dim % 4 == 0) && is_ptr_aligned(p.x_ptr, 4 * elem_size) &&
                                   is_ptr_aligned(p.cs_ptr, 4 * elem_size) && is_ptr_aligned(p.w_ptr, 4 * elem_size) &&
                                   (p.bias_ptr == nullptr || is_ptr_aligned(p.bias_ptr, 4 * elem_size)) &&
                                   (batch_size <= 1 || p.x_batch_stride % 4 == 0) &&
                                   (cs_slots <= 1 || p.cs_batch_stride % 4 == 0) && (p.cs_l_stride % 4 == 0);

    if (use_bdl_fast_path) {
      SYCL_DISPATCH_FLOATING_TYPES_V1(input_type, "causal_conv1d_update_bdl", [&]() {
        using Ker = CausalConv1dUpdateBDLK4Kernel<scalar_t>;
        const int64_t d_blocks = div_up(dim, static_cast<int64_t>(num_sgs) * Ker::kChannelsPerSubGroup);
        sycl_kernel_submit(
            sycl::range<2>(static_cast<size_t>(batch_size), static_cast<size_t>(d_blocks * wg_size)),
            sycl::range<2>(1, static_cast<size_t>(wg_size)),
            queue,
            Ker(p, num_sgs));
      });
      return;
    }
    if (use_bld_fast_path) {
      SYCL_DISPATCH_FLOATING_TYPES_V1(input_type, "causal_conv1d_update_bld", [&]() {
        using Ker = CausalConv1dUpdateBLDK4Kernel<scalar_t>;
        const int64_t d_blocks = div_up(dim, static_cast<int64_t>(wg_size) * Ker::kVecSize);
        sycl_kernel_submit(
            sycl::range<2>(static_cast<size_t>(batch_size), static_cast<size_t>(d_blocks * wg_size)),
            sycl::range<2>(1, static_cast<size_t>(wg_size)),
            queue,
            Ker{p});
      });
      return;
    }
  }

  SYCL_DISPATCH_FLOATING_TYPES_V1(input_type, "causal_conv1d_update_fallback", [&]() {
    using Ker = CausalConv1dUpdateFallbackKernel<scalar_t>;
    const int64_t d_blocks = div_up(dim, static_cast<int64_t>(Ker::kWorkGroupSize));
    sycl_kernel_submit(
        sycl::range<2>(static_cast<size_t>(batch_size), static_cast<size_t>(d_blocks * Ker::kWorkGroupSize)),
        sycl::range<2>(1, Ker::kWorkGroupSize),
        queue,
        Ker{p});
  });
}

// Verify-path conv1d for linear draft chains or speculative trees.
// Preconditions:
//   x                          : [batch, dim, cache_steps], read-only, fp16/bf16 on XPU.
//   conv_state                 : [slots, dim, state_len] with state_len >= width - 1, read-only.
//   weight                     : [dim, width], contiguous, width in {2, 3, 4}, same dtype as x.
//   bias_                      : [dim] (optional), contiguous, same dtype as x.
//   cache_indices_             : [batch] (optional), int32.
//   intermediate_conv_window   : [rows, cache_steps, dim, width - 1], written per-step.
//   intermediate_state_indices : [batch], int32.
//   retrieve_*_token/sibling   : [batch, cache_steps] (all present or all None), int32/int64.
SGL_KERNEL_EXPORT at::Tensor causal_conv1d_update_verify(
    const at::Tensor& x,
    const at::Tensor& conv_state,
    const at::Tensor& weight,
    const std::optional<at::Tensor>& bias_,
    bool silu_activation,
    const std::optional<at::Tensor>& cache_indices_,
    at::Tensor& intermediate_conv_window,
    const at::Tensor& intermediate_state_indices,
    const std::optional<at::Tensor>& retrieve_next_token,
    const std::optional<at::Tensor>& retrieve_next_sibling,
    const std::optional<at::Tensor>& retrieve_parent_token,
    int64_t pad_slot_id) {
  c10::DeviceGuard device_guard(x.device());
  CHECK_DEVICE(x);
  CHECK_DEVICE(conv_state);
  TORCH_CHECK(conv_state.device() == x.device(), "conv_state must be on the same device as x");
  const auto input_type = x.scalar_type();
  CHECK_DTYPES(x, at::kHalf, at::kBFloat16);
  CHECK_DIM(3, x);
  CHECK_DIM(3, conv_state);
  CHECK_DTYPE(input_type, conv_state);
  CHECK_INPUT(2, input_type, weight);
  TORCH_CHECK(weight.device() == x.device(), "weight must be on the same device as x");

  const int64_t batch_size = x.size(0);
  const int64_t dim = x.size(1);
  const int64_t cache_steps = x.size(2);
  const int64_t width = weight.size(1);

  CHECK_SHAPE(weight, dim, width);
  CHECK_SHAPE(conv_state, conv_state.size(0), dim, conv_state.size(2));
  TORCH_CHECK(width >= 2 && width <= 4, "causal_conv1d_update_verify only supports width between 2 and 4");
  TORCH_CHECK(conv_state.size(2) >= width - 1, "conv_state's window length must be >= width - 1");
  TORCH_CHECK(
      cache_steps <= kVerifyMaxCacheSteps,
      "cache_steps exceeds the max speculative-tree size supported (",
      kVerifyMaxCacheSteps,
      ")");

  if (bias_.has_value()) {
    const auto& bias = *bias_;
    CHECK_LAST_DIM_CONTIGUOUS_INPUT(1, input_type, bias);
    CHECK_SHAPE(bias, dim);
  }
  CHECK_INPUT(1, at::kInt, intermediate_state_indices);
  CHECK_SHAPE(intermediate_state_indices, batch_size);

  const bool has_tree = retrieve_next_token.has_value();
  TORCH_CHECK(
      retrieve_next_sibling.has_value() == has_tree && retrieve_parent_token.has_value() == has_tree,
      "retrieve_next_token, retrieve_next_sibling and retrieve_parent_token must all be present or all be None");
  if (has_tree) {
    const auto& nt = *retrieve_next_token;
    const auto& ns = *retrieve_next_sibling;
    const auto& pt = *retrieve_parent_token;
    const auto index_type = nt.scalar_type();
    TORCH_CHECK(index_type == at::kInt || index_type == at::kLong, "retrieve_next_token must be int32 or int64");
    TORCH_CHECK(
        ns.scalar_type() == index_type && pt.scalar_type() == index_type,
        "retrieve_next_sibling and retrieve_parent_token must match retrieve_next_token dtype");
    CHECK_INPUT(2, nt);
    CHECK_INPUT(2, ns);
    CHECK_INPUT(2, pt);
    CHECK_SHAPE(nt, batch_size, cache_steps);
    CHECK_SHAPE(ns, batch_size, cache_steps);
    CHECK_SHAPE(pt, batch_size, cache_steps);
  }

  TORCH_CHECK(
      intermediate_conv_window.dim() == 4 && intermediate_conv_window.is_xpu() &&
          intermediate_conv_window.scalar_type() == input_type && intermediate_conv_window.size(1) == cache_steps &&
          intermediate_conv_window.size(2) == dim && intermediate_conv_window.size(3) == width - 1,
      "intermediate_conv_window must be an XPU tensor of shape (rows, cache_steps, dim, width-1) matching input dtype");
  if (cache_indices_.has_value()) {
    const auto& ci = *cache_indices_;
    CHECK_INPUT(1, at::kInt, ci);
    CHECK_SHAPE(ci, batch_size);
  }

  at::Tensor out = x.is_non_overlapping_and_dense() ? at::empty_like(x) : at::empty(x.sizes(), x.options());
  if (batch_size <= 0 || dim <= 0 || cache_steps <= 0) {
    return out;
  }

  auto queue = at::xpu::getCurrentXPUStream().queue();
  SGL_KERNEL_PERF_SCOPE(
      "causal_conv1d_update_verify",
      queue,
      static_cast<double>(batch_size) * cache_steps * dim * (width + 1) * x.element_size(),
      2.0 * static_cast<double>(batch_size) * cache_steps * dim * width);

  std::optional<at::Tensor> parent_idx;
  if (has_tree) {
    parent_idx = at::empty({batch_size, cache_steps}, x.options().dtype(at::kInt));
    AT_DISPATCH_INDEX_TYPES(retrieve_next_token->scalar_type(), "causal_conv1d_verify_tree_decode", [&]() {
      using TreeKer = CausalConv1dVerifyTreeDecodeKernel<index_t>;
      sycl_kernel_submit(
          sycl::range<1>(static_cast<size_t>(batch_size)),
          queue,
          TreeKer{
              cache_indices_.has_value() ? cache_indices_->data_ptr<int>() : nullptr,
              retrieve_next_token->data_ptr<index_t>(),
              retrieve_next_sibling->data_ptr<index_t>(),
              retrieve_parent_token->data_ptr<index_t>(),
              parent_idx->data_ptr<int>(),
              pad_slot_id,
              cache_steps});
    });
  }

  VerifyParams p;
  p.batch = batch_size;
  p.dim = dim;
  p.cache_steps = cache_steps;
  p.width = static_cast<int>(width);
  p.pad_slot_id = pad_slot_id;
  p.silu_activation = silu_activation;
  p.out_ptr = out.data_ptr();
  p.x_ptr = x.data_ptr();
  p.w_ptr = weight.data_ptr();
  p.bias_ptr = bias_.has_value() ? bias_->data_ptr() : nullptr;
  p.cs_ptr = conv_state.data_ptr();
  p.inter_ptr = intermediate_conv_window.data_ptr();
  p.cache_indices_ptr = cache_indices_.has_value() ? cache_indices_->data_ptr<int>() : nullptr;
  p.inter_indices_ptr = intermediate_state_indices.data_ptr<int>();
  p.parent_idx_ptr = parent_idx.has_value() ? parent_idx->data_ptr<int>() : nullptr;

  p.x_batch_stride = x.stride(0);
  p.x_c_stride = x.stride(1);
  p.x_l_stride = x.stride(2);
  p.out_batch_stride = out.stride(0);
  p.out_c_stride = out.stride(1);
  p.out_l_stride = out.stride(2);
  p.cs_batch_stride = conv_state.stride(0);
  p.cs_c_stride = conv_state.stride(1);
  p.cs_l_stride = conv_state.stride(2);
  p.inter_seq_stride = intermediate_conv_window.stride(0);
  p.inter_step_stride = intermediate_conv_window.stride(1);
  p.inter_dim_stride = intermediate_conv_window.stride(2);
  p.inter_win_stride = intermediate_conv_window.stride(3);

  // [NB]: causal_conv1d_update_verify fast path (CausalConv1dUpdateVerifyK4Kernel)
  //   - Entry: width == 4, dim % 64 == 0, channel-contiguous x/out, BDL intermediate_conv_window, aligned.
  //   - Fast vs fallback:
  //       * Fallback does scalar 2B loads/stores per channel (stride-3 uncoalesced on conv_state
  //         and intermediate_conv_window).
  //       * Fast path runs 3D-parallel (batch, step, d_blocks) with kVecSize = 2 and SG=32 cooperative
  //         SLM for coalesced BDL conv_state reads (on demand only when root is reached) and coalesced
  //         intermediate_conv_window stores (52% of total memory traffic).
  const size_t elem_size = x.element_size();
  const int64_t cs_slots = conv_state.size(0);
  const int64_t inter_rows = intermediate_conv_window.size(0);
  const bool use_fast_path = (width == kFastWidth) && (dim % 64 == 0) && (p.x_c_stride == 1) && (p.out_c_stride == 1) &&
                             (p.inter_win_stride == 1) && (p.inter_dim_stride == kFastHist) &&
                             is_ptr_aligned(p.x_ptr, 2 * elem_size) && is_ptr_aligned(p.out_ptr, 2 * elem_size) &&
                             is_ptr_aligned(p.w_ptr, 4 * elem_size) && is_ptr_aligned(p.inter_ptr, 2 * elem_size) &&
                             (p.bias_ptr == nullptr || is_ptr_aligned(p.bias_ptr, 2 * elem_size)) &&
                             (batch_size <= 1 || (p.x_batch_stride % 2 == 0 && p.out_batch_stride % 2 == 0)) &&
                             (cache_steps <= 1 || (p.x_l_stride % 2 == 0 && p.out_l_stride % 2 == 0)) &&
                             (inter_rows <= 1 || p.inter_seq_stride % 2 == 0) &&
                             (cache_steps <= 1 || p.inter_step_stride % 2 == 0);

  if (use_fast_path) {
    if (p.cs_c_stride == 1) {
      p.cs_c_aligned = is_ptr_aligned(p.cs_ptr, 2 * elem_size) && (cs_slots <= 1 || p.cs_batch_stride % 2 == 0) &&
                       (p.cs_l_stride % 2 == 0);
    } else if (p.cs_l_stride == 1 && p.cs_c_stride == kFastHist) {
      p.cs_bdl_aligned = is_ptr_aligned(p.cs_ptr, 2 * elem_size) && (cs_slots <= 1 || p.cs_batch_stride % 2 == 0);
    }
    SYCL_DISPATCH_FLOATING_TYPES_V1(input_type, "causal_conv1d_update_verify", [&]() {
      using Ker = CausalConv1dUpdateVerifyK4Kernel<scalar_t>;
      const int64_t d_blocks = div_up(dim, static_cast<int64_t>(Ker::kChannelsPerBlock));
      sycl_kernel_submit(
          sycl::range<3>(
              static_cast<size_t>(batch_size),
              static_cast<size_t>(cache_steps),
              static_cast<size_t>(d_blocks * Ker::kWorkGroupSize)),
          sycl::range<3>(1, 1, Ker::kWorkGroupSize),
          queue,
          Ker(p));
    });
  } else {
    SYCL_DISPATCH_FLOATING_TYPES_V1(input_type, "causal_conv1d_update_verify_fallback", [&]() {
      using Ker = CausalConv1dUpdateVerifyFallbackKernel<scalar_t>;
      const int64_t d_blocks = div_up(dim, static_cast<int64_t>(Ker::kWorkGroupSize));
      sycl_kernel_submit(
          sycl::range<3>(
              static_cast<size_t>(batch_size),
              static_cast<size_t>(cache_steps),
              static_cast<size_t>(d_blocks * Ker::kWorkGroupSize)),
          sycl::range<3>(1, 1, Ker::kWorkGroupSize),
          queue,
          Ker{p});
    });
  }

  return out;
}
