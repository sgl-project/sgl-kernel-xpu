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

#pragma once

#include <ATen/ATen.h>
#include <torch/all.h>

#include <cstdint>
#include <optional>
#include <sycl/sycl.hpp>

#include "../Conv1d.h"
#include "../SYCLHelpers.h"
#include "../SubGroupReduce.h"
#include "../Utils.h"
#include "gdn_attn_utils.h"
#include "sgl_kernel/aligned_vec.h"

/*
 *  [NB]: Fused GDN prefill/decode conv1d kernels:
 *
 *   - Prefill (GdnFusedChunkConv1dKernel): fuses qkvz_split + causal_conv1d + SiLU + Q/K L2-norm + chunk_pack.
 *   - Decode / Spec-decode (GdnFusedNativeConv1dKernel): fuses qkvz_split + causal_conv1d + SiLU.
 *     Core conv1d sliding-window math is shared with standalone causal_conv1d via ../Conv1d.h.
 */

namespace gdn {

// Compute source offset in mixed_qkvz [global_T, qkvz_dim] and destination channel index
// in conv_dim [Q | K | V] for k-head `kh` and per-k-head feature offset `feat` in [0, qkv_per_kh).
inline void resolve_gdn_feat(
    int64_t kh,
    int64_t feat,
    int64_t nk,
    int64_t hk,
    int64_t v_grp,
    bool reorder_input,
    int64_t& src_qkvz_off,
    int64_t& conv_ch) {
  const int64_t q_dim = nk * hk;
  if (feat < hk) {
    conv_ch = kh * hk + feat;
    src_qkvz_off = reorder_input ? conv_ch : (kh * (2 * hk + 2 * v_grp) + feat);
  } else if (feat < 2 * hk) {
    const int64_t local_k = feat - hk;
    conv_ch = q_dim + kh * hk + local_k;
    src_qkvz_off = reorder_input ? conv_ch : (kh * (2 * hk + 2 * v_grp) + hk + local_k);
  } else {
    const int64_t local_v = feat - 2 * hk;
    conv_ch = 2 * q_dim + kh * v_grp + local_v;
    src_qkvz_off = reorder_input ? conv_ch : (kh * (2 * hk + 2 * v_grp) + 2 * hk + local_v);
  }
}

template <typename T, int kVecSize>
inline aligned_vec<T, kVecSize> load_cs_vec(
    const T* cs_slot_ptr, int64_t w_idx, int64_t ch, int64_t cs_w_stride, int64_t cs_d_stride, bool cs_d_aligned) {
  if (cs_d_aligned) {
    return aligned_vec<T, kVecSize>::load(cs_slot_ptr + w_idx * cs_w_stride + ch);
  }
  aligned_vec<T, kVecSize> out;
#pragma unroll
  for (int e = 0; e < kVecSize; ++e) {
    out[e] = cs_slot_ptr[w_idx * cs_w_stride + (ch + e) * cs_d_stride];
  }
  return out;
}

template <typename T, int kVecSize>
inline void store_cs_vec(
    T* cs_slot_ptr,
    int64_t w_idx,
    int64_t ch,
    int64_t cs_w_stride,
    int64_t cs_d_stride,
    bool cs_d_aligned,
    const aligned_vec<T, kVecSize>& v) {
  if (cs_d_aligned) {
    v.store(cs_slot_ptr + w_idx * cs_w_stride + ch);
  } else {
#pragma unroll
    for (int e = 0; e < kVecSize; ++e) {
      cs_slot_ptr[w_idx * cs_w_stride + (ch + e) * cs_d_stride] = v[e];
    }
  }
}

/* Prefill fused kernel: qkvz_split + conv1d + SiLU + L2-norm + chunk_pack */

struct GdnChunkConvParams {
  int64_t batch_size = 0;
  int64_t nk = 0;
  int64_t nv = 0;
  int64_t hk = 0;
  int64_t hv = 0;
  int64_t v_per_k = 0;
  int64_t v_grp = 0;
  int64_t qkv_per_kh = 0;
  int64_t qkvz_dim = 0;
  int64_t conv_dim = 0;
  int64_t z_dim = 0;
  int64_t num_virtual_tokens = 0;
  int64_t pad_slot_id = -1;
  int64_t cs_stride_0 = 0;
  int64_t cs_w_stride = 0;
  int64_t cs_d_stride = 0;
  int width = 4;
  int tile_t = 64;
  int tile_t_shift = 6;
  int num_feat_chunks = 1;
  bool reorder_input = false;
  bool cs_d_aligned = false;
  bool single_pass = false;

  void* q_out = nullptr;
  void* k_out = nullptr;
  void* v_out = nullptr;
  void* z_out = nullptr;
  float* b_out = nullptr;
  float* a_out = nullptr;
  const void* mixed_qkvz = nullptr;
  const void* mixed_ba = nullptr;
  const void* conv_weights = nullptr;
  const void* conv_bias = nullptr;
  void* conv_states = nullptr;
  void* conv_states_tmp = nullptr;
  const int* query_start_loc = nullptr;
  const int* cache_indices = nullptr;
  const bool* has_initial_state = nullptr;
  const int* token_indx = nullptr;
};

template <typename scalar_t, bool kFastK4>
struct GdnFusedChunkConv1dKernel {
  static constexpr int kVecSize = 4;
  static constexpr int kWorkGroupSize = 64;  // 2 x SG32 = 256 features/WG
  static constexpr int kFeaturesPerWorkGroup = kWorkGroupSize * kVecSize;
  using bVec = aligned_vec<scalar_t, kVecSize>;
  using fVec = aligned_vec<float, kVecSize>;

  GdnChunkConvParams p;

  inline int64_t lookup(int64_t t) const {
    return (p.token_indx != nullptr) ? static_cast<int64_t>(p.token_indx[t]) : t;
  }

  [[sycl::reqd_sub_group_size(sgl::conv1d::kSubGroupSize)]] void operator()(sycl::nd_item<3> item) const {
    const int64_t tile_id = static_cast<int64_t>(item.get_group(0));
    const int64_t feat_chunk_id = static_cast<int64_t>(item.get_group(1));
    const int64_t kh = static_cast<int64_t>(item.get_group(2));
    const int64_t lid = static_cast<int64_t>(item.get_local_id(2));

    // Resolve (batch_id, seq_start, seq_len, tile_start_in_seq, virtual_seq_start).
    int64_t batch_id = -1;
    int64_t seq_start = 0;
    int64_t seq_len = 0;
    int64_t tile_start = 0;
    int64_t virt_seq_start = 0;
    int64_t acc_tiles = 0;
    const int64_t tile_mask = static_cast<int64_t>(p.tile_t - 1);
    for (int64_t b = 0; b < p.batch_size; ++b) {
      const int64_t s0 = static_cast<int64_t>(p.query_start_loc[b]);
      const int64_t s1 = static_cast<int64_t>(p.query_start_loc[b + 1]);
      const int64_t len = s1 - s0;
      const int64_t ntiles = (len > 0) ? ((len + tile_mask) >> p.tile_t_shift) : 0;
      if (tile_id < acc_tiles + ntiles) {
        batch_id = b;
        seq_start = s0;
        seq_len = len;
        tile_start = (tile_id - acc_tiles) << p.tile_t_shift;
        break;
      }
      acc_tiles += ntiles;
      virt_seq_start += (len + (chunk_size_xe2 - 1)) & ~static_cast<int64_t>(chunk_size_xe2 - 1);
    }
    if (batch_id < 0) {
      return;
    }

    const int64_t states_id = static_cast<int64_t>(p.cache_indices[batch_id]);
    if (states_id == p.pad_slot_id) {
      return;
    }

    const int64_t tile_tokens = sycl::min(static_cast<int64_t>(p.tile_t), seq_len - tile_start);
    const bool is_last_tile = (tile_start + tile_tokens == seq_len);
    const int64_t padded_seq_len = (seq_len + (chunk_size_xe2 - 1)) & ~static_cast<int64_t>(chunk_size_xe2 - 1);
    const int64_t pad_tokens = is_last_tile ? (padded_seq_len - seq_len) : 0;

    const auto* mixed_qkvz = reinterpret_cast<const scalar_t*>(p.mixed_qkvz);
    const auto* mixed_ba = reinterpret_cast<const scalar_t*>(p.mixed_ba);
    const auto* w_ptr = reinterpret_cast<const scalar_t*>(p.conv_weights);
    const auto* bias_ptr = reinterpret_cast<const scalar_t*>(p.conv_bias);
    auto* cs_ptr = reinterpret_cast<scalar_t*>(p.conv_states);
    auto* q_out = reinterpret_cast<scalar_t*>(p.q_out);
    auto* k_out = reinterpret_cast<scalar_t*>(p.k_out);
    auto* v_out = reinterpret_cast<scalar_t*>(p.v_out);
    auto* z_out = reinterpret_cast<scalar_t*>(p.z_out);

    // Gate b/a reorder + sigmoid: parallelize across all 64 lanes (1 token per lane, 0 serial loop).
    if (feat_chunk_id == 0) {
      if (lid < tile_tokens) {
        const int64_t g_tok = lookup(seq_start + tile_start + lid);
        const scalar_t* ba_row = mixed_ba + g_tok * (2 * p.nv);
        for (int64_t vl = 0; vl < p.v_per_k; ++vl) {
          const int64_t v_head = kh * p.v_per_k + vl;
          const int64_t out_idx = v_head * p.num_virtual_tokens + virt_seq_start + tile_start + lid;
          float bv, av;
          if (p.reorder_input) {
            bv = static_cast<float>(ba_row[v_head]);
            av = static_cast<float>(ba_row[p.nv + v_head]);
          } else {
            const int64_t base = kh * (2 * p.v_per_k);
            bv = static_cast<float>(ba_row[base + vl]);
            av = static_cast<float>(ba_row[base + p.v_per_k + vl]);
          }
          p.b_out[out_idx] = sgl::conv1d::fast_sigmoid(bv);
          p.a_out[out_idx] = av;
        }
      } else if (lid < tile_tokens + pad_tokens) {
        for (int64_t vl = 0; vl < p.v_per_k; ++vl) {
          const int64_t v_head = kh * p.v_per_k + vl;
          const int64_t out_idx = v_head * p.num_virtual_tokens + virt_seq_start + tile_start + lid;
          p.b_out[out_idx] = 0.0f;
          p.a_out[out_idx] = 0.0f;
        }
      }
    }

    const int64_t feat = feat_chunk_id * kFeaturesPerWorkGroup + lid * kVecSize;
    if (feat >= p.qkv_per_kh + p.v_grp) {
      return;
    }

    // Dedicated Z-copy feature chunks (balances work across WGs instead of doubling V-chunk traffic).
    if (feat >= p.qkv_per_kh) {
      const int64_t z_local = feat - p.qkv_per_kh;
      const int64_t z_src_off = p.reorder_input ? (p.conv_dim + kh * p.v_grp + z_local)
                                                : (kh * (2 * p.hk + 2 * p.v_grp) + 2 * p.hk + p.v_grp + z_local);
      const int64_t z_dst_off = kh * p.v_grp + z_local;
      for (int64_t t = 0; t < tile_tokens; ++t) {
        const int64_t g_tok = lookup(seq_start + tile_start + t);
        bVec::load(mixed_qkvz + g_tok * p.qkvz_dim + z_src_off).store(z_out + g_tok * p.z_dim + z_dst_off);
      }
      return;
    }

    int64_t src_qkvz_off = 0;
    int64_t conv_ch = 0;
    resolve_gdn_feat(kh, feat, p.nk, p.hk, p.v_grp, p.reorder_input, src_qkvz_off, conv_ch);

    const bool is_q = (feat < p.hk);
    const bool is_k = (!is_q && feat < 2 * p.hk);
    const bool is_v = (!is_q && !is_k);

    const bool has_init = (p.has_initial_state == nullptr) || p.has_initial_state[batch_id];
    const auto* cs_slot = cs_ptr + states_id * p.cs_stride_0;

    // Preload weights and bias (compile-time pruned so kFastK4 == true allocates zero scalar weight arrays).
    bVec wt4[kFastK4 ? sgl::conv1d::kFastWidth : 1];
    float wt_s[kFastK4 ? 1 : 4][kFastK4 ? 1 : kVecSize];
    if constexpr (kFastK4) {
      sgl::conv1d::load_weights_k4<scalar_t, kVecSize>(w_ptr, conv_ch, wt4);
    } else {
      for (int w = 0; w < p.width; ++w) {
#pragma unroll
        for (int e = 0; e < kVecSize; ++e) {
          wt_s[w][e] = static_cast<float>(w_ptr[(conv_ch + e) * p.width + w]);
        }
      }
    }
    const fVec b_val = sgl::conv1d::load_bias_f32<scalar_t, kVecSize>(bias_ptr, conv_ch);

    // Initialize sliding window history h[0..hist_len-1].
    const int hist_len = kFastK4 ? sgl::conv1d::kFastHist : (p.width - 1);
    bVec h[sgl::conv1d::kFastHist];
#pragma unroll
    for (int w = 0; w < sgl::conv1d::kFastHist; ++w) {
      h[w] = bVec::zero();
    }
    for (int w = 0; w < hist_len; ++w) {
      const int64_t src_pos = tile_start - hist_len + w;
      if (src_pos >= 0) {
        const int64_t g_tok = lookup(seq_start + src_pos);
        h[w] = bVec::load(mixed_qkvz + g_tok * p.qkvz_dim + src_qkvz_off);
      } else if (has_init) {
        const int64_t cs_w = hist_len + src_pos;
        h[w] = load_cs_vec<scalar_t, kVecSize>(cs_slot, cs_w, conv_ch, p.cs_w_stride, p.cs_d_stride, p.cs_d_aligned);
      }
    }

    const int64_t v_local = is_v ? (feat - 2 * p.hk) : 0;
    const int64_t z_dst_off = kh * p.v_grp + v_local;

    // L2-norm reduction width within a single SG=32 (0 SLM, 0 WG barriers for hk in {32, 64, 128}).
    auto sg = item.get_sub_group();
    const int norm_xor_width = (p.hk == 128) ? 32 : ((p.hk == 64) ? 16 : 8);
    const float q_scale = sycl::rsqrt(static_cast<float>(p.hk));

    // Software-pipelined token loop.
    int64_t cur_g_tok = lookup(seq_start + tile_start);
    bVec cur = bVec::load(mixed_qkvz + cur_g_tok * p.qkvz_dim + src_qkvz_off);

    for (int64_t t = 0; t < tile_tokens; ++t) {
      int64_t next_g_tok = cur_g_tok;
      bVec next_cur = cur;
      if (t + 1 < tile_tokens) {
        next_g_tok = lookup(seq_start + tile_start + t + 1);
        next_cur = bVec::load(mixed_qkvz + next_g_tok * p.qkvz_dim + src_qkvz_off);
      }

      fVec acc;
      if constexpr (kFastK4) {
        acc = sgl::conv1d::conv1d_step_k4<scalar_t, kVecSize>(h, cur, wt4, b_val, /*silu=*/true);
      } else {
#pragma unroll
        for (int e = 0; e < kVecSize; ++e) {
          scalar_t hs[3] = {h[0][e], h[1][e], h[2][e]};
          float wts[4] = {wt_s[0][e], wt_s[1][e], wt_s[2][e], wt_s[3][e]};
          acc[e] = sgl::conv1d::conv1d_step_scalar(hs, cur[e], wts, b_val[e], p.width, /*silu=*/true);
          h[0][e] = hs[0];
          h[1][e] = hs[1];
          h[2][e] = hs[2];
        }
      }

      const int64_t v_tok = virt_seq_start + tile_start + t;
      if (is_q || is_k) {
        float lane_sq = 0.0f;
#pragma unroll
        for (int e = 0; e < kVecSize; ++e) {
          lane_sq += acc[e] * acc[e];
        }
        float sum_sq = lane_sq;
        sgl::subgroup_reduce_xor<sgl::SumOp>(sg, sum_sq, norm_xor_width);
        const float inv = sycl::rsqrt(sum_sq + l2norm_eps) * (is_q ? q_scale : 1.0f);
        acc = acc * fVec::fill(inv);
        if (is_q) {
          acc.template cast<scalar_t>().store(q_out + (v_tok * p.nk + kh) * p.hk + feat);
        } else {
          acc.template cast<scalar_t>().store(k_out + (v_tok * p.nk + kh) * p.hk + (feat - p.hk));
        }
      } else {
        acc.template cast<scalar_t>().store(v_out + v_tok * p.z_dim + z_dst_off);
      }

      cur_g_tok = next_g_tok;
      cur = next_cur;
    }

    // Zero-fill trailing chunk padding tokens in the last tile (replaces workspace.zero_()).
    if (pad_tokens > 0) {
      const bVec z_vec = bVec::zero();
      for (int64_t t = 0; t < pad_tokens; ++t) {
        const int64_t v_tok = virt_seq_start + seq_len + t;
        if (is_q) {
          z_vec.store(q_out + (v_tok * p.nk + kh) * p.hk + feat);
        } else if (is_k) {
          z_vec.store(k_out + (v_tok * p.nk + kh) * p.hk + (feat - p.hk));
        } else {
          z_vec.store(v_out + v_tok * p.z_dim + z_dst_off);
        }
      }
    }

    // Last tile writes trailing conv_state window.
    if (is_last_tile) {
      if (p.single_pass) {
        auto* dst_slot = cs_ptr + states_id * p.cs_stride_0;
        for (int w = 0; w < hist_len; ++w) {
          store_cs_vec<scalar_t, kVecSize>(dst_slot, w, conv_ch, p.cs_w_stride, p.cs_d_stride, p.cs_d_aligned, h[w]);
        }
      } else {
        auto* tmp_slot = reinterpret_cast<scalar_t*>(p.conv_states_tmp) + batch_id * (hist_len * p.conv_dim);
        for (int w = 0; w < hist_len; ++w) {
          h[w].store(tmp_slot + w * p.conv_dim + conv_ch);
        }
      }
    }
  }
};

template <typename scalar_t>
struct GdnScatterConvStatesKernel {
  static constexpr int kVecSize = 4;
  static constexpr int kWorkGroupSize = 64;
  using Vec = aligned_vec<scalar_t, kVecSize>;

  const scalar_t* tmp;
  scalar_t* cs_ptr;
  const int* cache_indices;
  int64_t batch_size;
  int64_t conv_dim;
  int64_t hist_len;
  int64_t cs_stride_0;
  int64_t cs_w_stride;
  int64_t cs_d_stride;
  int64_t pad_slot_id;
  bool cs_d_aligned;

  [[sycl::reqd_sub_group_size(sgl::conv1d::kSubGroupSize)]] void operator()(sycl::nd_item<2> item) const {
    const int64_t b = static_cast<int64_t>(item.get_group(0));
    const int64_t ch =
        (static_cast<int64_t>(item.get_group(1)) * kWorkGroupSize + static_cast<int64_t>(item.get_local_id(1))) *
        kVecSize;
    if (b >= batch_size || ch >= conv_dim) {
      return;
    }
    const int64_t slot = static_cast<int64_t>(cache_indices[b]);
    if (slot == pad_slot_id) {
      return;
    }
    const scalar_t* src = tmp + b * (hist_len * conv_dim);
    scalar_t* dst = cs_ptr + slot * cs_stride_0;
    for (int64_t w = 0; w < hist_len; ++w) {
      store_cs_vec<scalar_t, kVecSize>(
          dst, w, ch, cs_w_stride, cs_d_stride, cs_d_aligned, Vec::load(src + w * conv_dim + ch));
    }
  }
};

/* Decode / spec-decode fused kernel: qkvz_split + conv1d + SiLU */

struct GdnNativeConvParams {
  int64_t batch_size = 0;
  int64_t num_spec_tokens = 1;  // 1 for decode, num_spec + 1 for spec-decode
  int64_t nk = 0;
  int64_t nv = 0;
  int64_t hk = 0;
  int64_t hv = 0;
  int64_t v_per_k = 0;
  int64_t v_grp = 0;
  int64_t qkv_per_kh = 0;
  int64_t qkvz_dim = 0;
  int64_t conv_dim = 0;
  int64_t z_dim = 0;
  int64_t pad_slot_id = -1;
  int64_t cs_stride_0 = 0;
  int64_t cs_w_stride = 0;
  int64_t cs_d_stride = 0;
  int64_t ssi_stride_0 = 0;
  int width = 4;
  bool reorder_input = false;
  bool cs_d_aligned = false;

  void* q_out = nullptr;
  void* k_out = nullptr;
  void* v_out = nullptr;
  void* z_out = nullptr;
  void* b_out = nullptr;
  void* a_out = nullptr;
  const void* mixed_qkvz = nullptr;
  const void* mixed_ba = nullptr;
  const void* conv_weights = nullptr;
  const void* conv_bias = nullptr;
  void* conv_states = nullptr;
  const int* query_start_loc = nullptr;
  const int* token_indx = nullptr;
  const int* cache_indices = nullptr;
  const bool* has_initial_state = nullptr;
  const int* num_accepted_tokens = nullptr;
};

// Unified single-pass kernel for both non-spec decode (num_accepted_tokens == nullptr)
// and spec-decode (num_accepted_tokens != nullptr). Processes each sequence's tokens
// serially in registers with aligned_vec<T, 4> and updates conv_states directly in place.
template <typename scalar_t, bool kFastK4>
struct GdnFusedNativeConv1dKernel {
  static constexpr int kVecSize = 4;
  static constexpr int kWorkGroupSize = 32;  // 1 x SG32 for higher WG concurrency on small-batch decode
  using bVec = aligned_vec<scalar_t, kVecSize>;
  using fVec = aligned_vec<float, kVecSize>;

  GdnNativeConvParams p;

  inline int64_t lookup(int64_t t) const {
    return (p.token_indx != nullptr) ? static_cast<int64_t>(p.token_indx[t]) : t;
  }

  [[sycl::reqd_sub_group_size(sgl::conv1d::kSubGroupSize)]] void operator()(sycl::nd_item<3> item) const {
    const int64_t batch_id = static_cast<int64_t>(item.get_group(0));
    const int64_t kh = static_cast<int64_t>(item.get_group(1));
    const int64_t local_idx =
        static_cast<int64_t>(item.get_group(2)) * kWorkGroupSize + static_cast<int64_t>(item.get_local_id(2));
    if (batch_id >= p.batch_size || kh >= p.nk) {
      return;
    }

    const bool is_spec = (p.num_accepted_tokens != nullptr);
    const int64_t seq_start =
        is_spec ? (batch_id * p.num_spec_tokens) : static_cast<int64_t>(p.query_start_loc[batch_id]);
    const int64_t seq_len =
        is_spec ? p.num_spec_tokens : (static_cast<int64_t>(p.query_start_loc[batch_id + 1]) - seq_start);
    if (seq_len <= 0) {
      return;
    }

    int64_t init_slot = 0;
    int64_t write_slot = 0;
    if (is_spec) {
      int64_t init_col = static_cast<int64_t>(p.num_accepted_tokens[batch_id]) - 1;
      if (init_col < 0) init_col = 0;
      init_slot = static_cast<int64_t>(p.cache_indices[batch_id * p.ssi_stride_0 + init_col]);
      write_slot = p.pad_slot_id;
    } else {
      init_slot = static_cast<int64_t>(p.cache_indices[batch_id]);
      write_slot = init_slot;
      if (init_slot == p.pad_slot_id) {
        return;
      }
    }

    const auto* mixed_qkvz = reinterpret_cast<const scalar_t*>(p.mixed_qkvz);
    const auto* mixed_ba = reinterpret_cast<const scalar_t*>(p.mixed_ba);
    auto* b_out = reinterpret_cast<scalar_t*>(p.b_out);
    auto* a_out = reinterpret_cast<scalar_t*>(p.a_out);

    // Split b/a for this k-head (first v_per_k work-items).
    if (local_idx < p.v_per_k) {
      const int64_t v_head = kh * p.v_per_k + local_idx;
      for (int64_t t = 0; t < seq_len; ++t) {
        const int64_t l_tok = seq_start + t;
        const int64_t g_tok = lookup(l_tok);
        const scalar_t* ba_row = mixed_ba + g_tok * (2 * p.nv);
        if (p.reorder_input) {
          b_out[l_tok * p.nv + v_head] = ba_row[v_head];
          a_out[l_tok * p.nv + v_head] = ba_row[p.nv + v_head];
        } else {
          const int64_t base = kh * (2 * p.v_per_k);
          b_out[l_tok * p.nv + v_head] = ba_row[base + local_idx];
          a_out[l_tok * p.nv + v_head] = ba_row[base + p.v_per_k + local_idx];
        }
      }
    }

    const int64_t feat = local_idx * kVecSize;
    if (feat >= p.qkv_per_kh) {
      return;
    }

    int64_t src_qkvz_off = 0;
    int64_t conv_ch = 0;
    resolve_gdn_feat(kh, feat, p.nk, p.hk, p.v_grp, p.reorder_input, src_qkvz_off, conv_ch);

    const bool is_q = (feat < p.hk);
    const bool is_k = (!is_q && feat < 2 * p.hk);
    const bool is_v = (!is_q && !is_k);

    const auto* w_ptr = reinterpret_cast<const scalar_t*>(p.conv_weights);
    const auto* bias_ptr = reinterpret_cast<const scalar_t*>(p.conv_bias);
    auto* cs_ptr = reinterpret_cast<scalar_t*>(p.conv_states);
    auto* q_out = reinterpret_cast<scalar_t*>(p.q_out);
    auto* k_out = reinterpret_cast<scalar_t*>(p.k_out);
    auto* v_out = reinterpret_cast<scalar_t*>(p.v_out);
    auto* z_out = reinterpret_cast<scalar_t*>(p.z_out);

    bVec wt4[kFastK4 ? sgl::conv1d::kFastWidth : 1];
    float wt_s[kFastK4 ? 1 : 4][kFastK4 ? 1 : kVecSize];
    if constexpr (kFastK4) {
      sgl::conv1d::load_weights_k4<scalar_t, kVecSize>(w_ptr, conv_ch, wt4);
    } else {
      for (int w = 0; w < p.width; ++w) {
#pragma unroll
        for (int e = 0; e < kVecSize; ++e) {
          wt_s[w][e] = static_cast<float>(w_ptr[(conv_ch + e) * p.width + w]);
        }
      }
    }
    const fVec b_val = sgl::conv1d::load_bias_f32<scalar_t, kVecSize>(bias_ptr, conv_ch);

    const int hist_len = kFastK4 ? sgl::conv1d::kFastHist : (p.width - 1);
    bVec h[sgl::conv1d::kFastHist];
#pragma unroll
    for (int w = 0; w < sgl::conv1d::kFastHist; ++w) {
      h[w] = bVec::zero();
    }
    const bool has_init =
        is_spec ? (init_slot != p.pad_slot_id) : ((p.has_initial_state == nullptr) || p.has_initial_state[batch_id]);
    if (has_init && init_slot != p.pad_slot_id) {
      const auto* src_slot = cs_ptr + init_slot * p.cs_stride_0;
      for (int w = 0; w < hist_len; ++w) {
        h[w] = load_cs_vec<scalar_t, kVecSize>(src_slot, w, conv_ch, p.cs_w_stride, p.cs_d_stride, p.cs_d_aligned);
      }
    }

    const int64_t v_local = is_v ? (feat - 2 * p.hk) : 0;
    const int64_t z_src_off = p.reorder_input ? (p.conv_dim + kh * p.v_grp + v_local)
                                              : (kh * (2 * p.hk + 2 * p.v_grp) + 2 * p.hk + p.v_grp + v_local);
    const int64_t z_dst_off = kh * p.v_grp + v_local;

    for (int64_t t = 0; t < seq_len; ++t) {
      const int64_t l_tok = seq_start + t;
      const int64_t g_tok = lookup(l_tok);
      const bVec cur = bVec::load(mixed_qkvz + g_tok * p.qkvz_dim + src_qkvz_off);

      fVec acc;
      if constexpr (kFastK4) {
        acc = sgl::conv1d::conv1d_step_k4<scalar_t, kVecSize>(h, cur, wt4, b_val, /*silu=*/true);
      } else {
#pragma unroll
        for (int e = 0; e < kVecSize; ++e) {
          scalar_t hs[3] = {h[0][e], h[1][e], h[2][e]};
          float wts[4] = {wt_s[0][e], wt_s[1][e], wt_s[2][e], wt_s[3][e]};
          acc[e] = sgl::conv1d::conv1d_step_scalar(hs, cur[e], wts, b_val[e], p.width, /*silu=*/true);
          h[0][e] = hs[0];
          h[1][e] = hs[1];
          h[2][e] = hs[2];
        }
      }

      if (is_q) {
        acc.template cast<scalar_t>().store(q_out + (l_tok * p.nk + kh) * p.hk + feat);
      } else if (is_k) {
        acc.template cast<scalar_t>().store(k_out + (l_tok * p.nk + kh) * p.hk + (feat - p.hk));
      } else {
        acc.template cast<scalar_t>().store(v_out + l_tok * p.z_dim + z_dst_off);
        bVec::load(mixed_qkvz + g_tok * p.qkvz_dim + z_src_off).store(z_out + g_tok * p.z_dim + z_dst_off);
      }

      if (is_spec) {
        const int64_t save_slot = static_cast<int64_t>(p.cache_indices[batch_id * p.ssi_stride_0 + t]);
        if (save_slot != p.pad_slot_id) {
          auto* dst_slot = cs_ptr + save_slot * p.cs_stride_0;
          for (int w = 0; w < hist_len; ++w) {
            store_cs_vec<scalar_t, kVecSize>(dst_slot, w, conv_ch, p.cs_w_stride, p.cs_d_stride, p.cs_d_aligned, h[w]);
          }
        }
      }
    }

    if (!is_spec && write_slot != p.pad_slot_id) {
      auto* dst_slot = cs_ptr + write_slot * p.cs_stride_0;
      for (int w = 0; w < hist_len; ++w) {
        store_cs_vec<scalar_t, kVecSize>(dst_slot, w, conv_ch, p.cs_w_stride, p.cs_d_stride, p.cs_d_aligned, h[w]);
      }
    }
  }
};

/* Host launchers */

inline void fused_chunk_causal_conv1d(
    sycl::queue& queue,
    torch::Tensor& q_out,
    torch::Tensor& k_out,
    torch::Tensor& v_out,
    torch::Tensor& z_out,
    torch::Tensor& b_out,
    torch::Tensor& a_out,
    const torch::Tensor& mixed_qkvz,
    const torch::Tensor& mixed_ba,
    const torch::Tensor& conv_weights,
    const std::optional<torch::Tensor>& conv_bias,
    torch::Tensor& conv_states,
    const torch::Tensor& query_start_loc,
    const torch::Tensor& cache_indices,
    const std::optional<torch::Tensor>& has_initial_state,
    int64_t pad_slot_id,
    bool reorder_input,
    const int* token_indx_ptr,
    int64_t non_spec_token) {
  const int64_t batch_size = query_start_loc.size(0) - 1;
  const int64_t nk = q_out.size(1);
  const int64_t hk = q_out.size(2);
  const int64_t nv = v_out.size(1);
  const int64_t hv = v_out.size(2);
  const int64_t width = conv_weights.size(1);
  if (batch_size <= 0 || non_spec_token <= 0) {
    return;
  }

  CHECK_DTYPES(mixed_qkvz, at::kHalf, at::kBFloat16);
  // Fused L2-norm uses SG=32 XOR reductions sized for hk in {32, 64, 128};
  // other head_k_dim values fail fast instead of falling back to standalone l2norm.
  TORCH_CHECK(hk == 32 || hk == 64 || hk == 128, "gdn fused_chunk_causal_conv1d supports head_k_dim in {32, 64, 128}");
  TORCH_CHECK(width >= 2 && width <= 4, "gdn fused_chunk_causal_conv1d supports width in {2, 3, 4}");

  GdnChunkConvParams p;
  p.batch_size = batch_size;
  p.nk = nk;
  p.nv = nv;
  p.hk = hk;
  p.hv = hv;
  p.v_per_k = nv / nk;
  p.v_grp = p.v_per_k * hv;
  p.qkv_per_kh = 2 * hk + p.v_grp;
  p.qkvz_dim = mixed_qkvz.size(1);
  p.conv_dim = conv_weights.size(0);
  p.z_dim = nv * hv;
  p.num_virtual_tokens = q_out.size(0);
  p.pad_slot_id = pad_slot_id;
  p.cs_stride_0 = conv_states.stride(0);
  p.cs_w_stride = conv_states.stride(1);
  p.cs_d_stride = conv_states.stride(2);
  p.width = static_cast<int>(width);
  p.num_feat_chunks = static_cast<int>(div_up(p.qkv_per_kh + p.v_grp, static_cast<int64_t>(256)));
  p.reorder_input = reorder_input;
  const size_t align4 = 4 * mixed_qkvz.element_size();
  p.cs_d_aligned = (p.cs_d_stride == 1) && is_ptr_aligned(conv_states.data_ptr(), align4) &&
                   (conv_states.size(0) <= 1 || p.cs_stride_0 % 4 == 0) && (p.cs_w_stride % 4 == 0);
  p.tile_t_shift = (non_spec_token <= 2048) ? 5 : 6;
  p.tile_t = 1 << p.tile_t_shift;
  p.single_pass = (non_spec_token <= p.tile_t);

  p.q_out = q_out.data_ptr();
  p.k_out = k_out.data_ptr();
  p.v_out = v_out.data_ptr();
  p.z_out = z_out.data_ptr();
  p.b_out = b_out.data_ptr<float>();
  p.a_out = a_out.data_ptr<float>();
  p.mixed_qkvz = mixed_qkvz.data_ptr();
  p.mixed_ba = mixed_ba.data_ptr();
  p.conv_weights = conv_weights.data_ptr();
  p.conv_bias = conv_bias.has_value() ? conv_bias->data_ptr() : nullptr;
  p.conv_states = conv_states.data_ptr();
  p.query_start_loc = query_start_loc.data_ptr<int>();
  p.cache_indices = cache_indices.data_ptr<int>();
  p.has_initial_state = has_initial_state.has_value() ? has_initial_state->data_ptr<bool>() : nullptr;
  p.token_indx = token_indx_ptr;

  const int64_t max_tiles =
      p.single_pass ? batch_size : (div_up(non_spec_token, static_cast<int64_t>(p.tile_t)) + batch_size);
  torch::Tensor conv_states_tmp;
  if (!p.single_pass) {
    conv_states_tmp = torch::empty({batch_size, width - 1, p.conv_dim}, conv_states.options());
    p.conv_states_tmp = conv_states_tmp.data_ptr();
  }

  const bool use_fast_k4 = (width == sgl::conv1d::kFastWidth);
  SGL_DISPATCH_BOOL(use_fast_k4, kFastK4, [&]() {
    SYCL_DISPATCH_FLOATING_TYPES_V1(mixed_qkvz.scalar_type(), "gdn_fused_chunk_causal_conv1d", [&]() {
      using Ker = GdnFusedChunkConv1dKernel<scalar_t, kFastK4>;
      sycl_kernel_submit(
          sycl::range<3>(
              static_cast<size_t>(max_tiles),
              static_cast<size_t>(p.num_feat_chunks),
              static_cast<size_t>(nk * Ker::kWorkGroupSize)),
          sycl::range<3>(1, 1, Ker::kWorkGroupSize),
          queue,
          Ker{p});
    });
  });

  if (!p.single_pass) {
    SYCL_DISPATCH_FLOATING_TYPES_V1(mixed_qkvz.scalar_type(), "gdn_scatter_conv_states", [&]() {
      using ScatterKer = GdnScatterConvStatesKernel<scalar_t>;
      const int64_t d_blocks =
          div_up(p.conv_dim, static_cast<int64_t>(ScatterKer::kWorkGroupSize * ScatterKer::kVecSize));
      sycl_kernel_submit(
          sycl::range<2>(static_cast<size_t>(batch_size), static_cast<size_t>(d_blocks * ScatterKer::kWorkGroupSize)),
          sycl::range<2>(1, ScatterKer::kWorkGroupSize),
          queue,
          ScatterKer{
              reinterpret_cast<const scalar_t*>(conv_states_tmp.data_ptr()),
              reinterpret_cast<scalar_t*>(conv_states.data_ptr()),
              cache_indices.data_ptr<int>(),
              batch_size,
              p.conv_dim,
              width - 1,
              p.cs_stride_0,
              p.cs_w_stride,
              p.cs_d_stride,
              pad_slot_id,
              p.cs_d_aligned});
    });
  }
}

inline void fused_native_causal_conv1d(
    sycl::queue& queue,
    torch::Tensor& q_out,
    torch::Tensor& k_out,
    torch::Tensor& v_out,
    torch::Tensor& z_out,
    torch::Tensor& b_out,
    torch::Tensor& a_out,
    const torch::Tensor& mixed_qkvz,
    const torch::Tensor& mixed_ba,
    const torch::Tensor& conv_weights,
    const std::optional<torch::Tensor>& conv_bias,
    torch::Tensor& conv_states,
    const std::optional<torch::Tensor>& query_start_loc,
    const std::optional<torch::Tensor>& token_indx,
    const std::optional<torch::Tensor>& cache_indices,
    const std::optional<torch::Tensor>& has_initial_state,
    const std::optional<torch::Tensor>& num_accepted_tokens,
    int64_t pad_slot_id,
    bool reorder_input) {
  TORCH_CHECK(query_start_loc.has_value() && cache_indices.has_value());
  const bool is_spec = num_accepted_tokens.has_value();
  const int64_t batch_size = is_spec ? cache_indices->size(0) : (query_start_loc->size(0) - 1);
  if (batch_size <= 0 || q_out.size(0) <= 0) {
    return;
  }

  GdnNativeConvParams p;
  p.batch_size = batch_size;
  p.num_spec_tokens = is_spec ? cache_indices->size(1) : 1;
  p.nk = q_out.size(1);
  p.hk = q_out.size(2);
  p.nv = v_out.size(1);
  p.hv = v_out.size(2);
  p.v_per_k = p.nv / p.nk;
  p.v_grp = p.v_per_k * p.hv;
  p.qkv_per_kh = 2 * p.hk + p.v_grp;
  p.qkvz_dim = mixed_qkvz.size(1);
  p.conv_dim = conv_weights.size(0);
  p.z_dim = p.nv * p.hv;
  p.pad_slot_id = pad_slot_id;
  p.cs_stride_0 = conv_states.stride(0);
  p.cs_w_stride = conv_states.stride(1);
  p.cs_d_stride = conv_states.stride(2);
  p.ssi_stride_0 = is_spec ? cache_indices->stride(0) : 0;
  p.width = static_cast<int>(conv_weights.size(1));
  p.reorder_input = reorder_input;
  const size_t align4 = 4 * mixed_qkvz.element_size();
  p.cs_d_aligned = (p.cs_d_stride == 1) && is_ptr_aligned(conv_states.data_ptr(), align4) &&
                   (conv_states.size(0) <= 1 || p.cs_stride_0 % 4 == 0) && (p.cs_w_stride % 4 == 0);

  p.q_out = q_out.data_ptr();
  p.k_out = k_out.data_ptr();
  p.v_out = v_out.data_ptr();
  p.z_out = z_out.data_ptr();
  p.b_out = b_out.data_ptr();
  p.a_out = a_out.data_ptr();
  p.mixed_qkvz = mixed_qkvz.data_ptr();
  p.mixed_ba = mixed_ba.data_ptr();
  p.conv_weights = conv_weights.data_ptr();
  p.conv_bias = conv_bias.has_value() ? conv_bias->data_ptr() : nullptr;
  p.conv_states = conv_states.data_ptr();
  p.query_start_loc = query_start_loc->data_ptr<int>();
  p.token_indx = token_indx.has_value() ? token_indx->data_ptr<int>() : nullptr;
  p.cache_indices = cache_indices->data_ptr<int>();
  p.has_initial_state = has_initial_state.has_value() ? has_initial_state->data_ptr<bool>() : nullptr;
  p.num_accepted_tokens = is_spec ? num_accepted_tokens->data_ptr<int>() : nullptr;

  CHECK_DTYPES(mixed_qkvz, at::kHalf, at::kBFloat16);
  TORCH_CHECK(p.width >= 2 && p.width <= 4, "gdn fused_native_causal_conv1d supports width in {2, 3, 4}");
  const bool use_fast_k4 = (p.width == sgl::conv1d::kFastWidth);
  SGL_DISPATCH_BOOL(use_fast_k4, kFastK4, [&]() {
    SYCL_DISPATCH_FLOATING_TYPES_V1(mixed_qkvz.scalar_type(), "gdn_fused_native_causal_conv1d", [&]() {
      using Ker = GdnFusedNativeConv1dKernel<scalar_t, kFastK4>;
      const int64_t items_per_kh = std::max(div_up(p.qkv_per_kh, static_cast<int64_t>(Ker::kVecSize)), p.v_per_k);
      const int64_t d_blocks = div_up(items_per_kh, static_cast<int64_t>(Ker::kWorkGroupSize));
      sycl_kernel_submit(
          sycl::range<3>(
              static_cast<size_t>(batch_size),
              static_cast<size_t>(p.nk),
              static_cast<size_t>(d_blocks * Ker::kWorkGroupSize)),
          sycl::range<3>(1, 1, Ker::kWorkGroupSize),
          queue,
          Ker{p});
    });
  });
}

}  // namespace gdn
