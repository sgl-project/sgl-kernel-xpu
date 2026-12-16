/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/

// Native Xe2 (BMG) W8A8 INT8 grouped GEMM using hardware `XE_DPAS_TT<8, int32_t, int8_t>`
// (`dpas.s8.s8.8.8`, K=32 per instruction, 2x XMX throughput over BF16 DPAS) and
// Column-Major Layout-B (`Stride<_1, int>`) 64B LSC VNNI loads.

#pragma once

#include "../common/block_2d_copy_d.hpp"
#include "cute/tensor.hpp"
#include "cutlass/bfloat16.h"
#include "cutlass/cutlass.h"
#include "cutlass/gemm/gemm.h"
#include "cutlass/kernel_hardware_info.hpp"
#include "cutlass/platform/platform.h"
#include "sycl/SYCLHelpers.h"

#pragma clang diagnostic ignored "-Wpass-failed"
#pragma clang diagnostic ignored "-Wdeprecated-declarations"

namespace moe_w8a8_int8 {

using namespace cute;

enum class ScaleMode : int32_t {
  ScalarSingle = 1,  // [E] or [E, 1] per-expert scalar scale
  ScalarGateUp = 2,  // [E, 2] separate scalar scale for gate and up projections
  BlockFP32 = 3,     // [E, ceil(N/block_n), K/block_k] 2D block scales
  PerChannelN = 5,   // [E, N] or [E, N, 1] per-output-channel scales
  GroupNK = 6,       // [E, N, K/group_size] per-channel K-grouped scales
};

inline constexpr bool is_block_scale_mode(int32_t mode) {
  return mode == static_cast<int32_t>(ScaleMode::BlockFP32) || mode == static_cast<int32_t>(ScaleMode::GroupNK);
}

// Shift sentinel for s_n == 1 ([E, 1, s_k]): any non-negative int32 column
// right-shifted by 31 yields scale_row == 0. Never use in `1 << shift`.
inline constexpr int kSingleNBlockShift = 31;

template <
    typename TileShape,
    typename SubgroupLayout,
    typename TensorA,
    typename TensorB,
    typename TensorD,
    typename TiledMMA_I8,
    typename TiledMMA_F32,
    bool EpilogueScale>
class W8A8Int8Kernel {
 public:
  using ElementA = int8_t;
  using ElementB = int8_t;
  using ElementD = cutlass::bfloat16_t;
  using TiledCopyA = decltype(make_block_2d_copy_A(TiledMMA_I8{}, TensorA{}));
  using TiledCopyB = decltype(make_block_2d_copy_B(TiledMMA_I8{}, TensorB{}));
  using TiledCopyD = decltype(moe_xe20::make_moe_block_2d_copy_D<void>(TiledMMA_F32{}, TensorD{}));

  static constexpr int Stages = EpilogueScale ? 3 : 2;

  struct Params {
    const int8_t* Activations;   // [M_total, K] row-major int8
    const float* ActScales;      // [1], [E], [M_total], or [M_total, K/group_size] float32
    const int8_t* Weights;       // [num_experts, N, K] Layout-B with stride (expert_stride_b, 1, ld_b)
    const void* WeightScales;    // Scalar, gate+up, per-channel, or 2D block scales (fp32 or bf16)
    const float* Bias;           // Optional [num_experts, N] float32
    ElementD* Outputs;           // [M_total, N] bf16
    const int32_t* M_per_group;  // [num_experts] int32
    int32_t N;
    int32_t K;
    int32_t num_experts;
    int32_t* workspace;
    TiledMMA_I8 mma_i8;
    TiledMMA_F32 mma_f32;
    int32_t ld_b;
    int64_t expert_stride_b;
    int64_t act_scale_row_stride;
    int64_t expert_stride_ws;
    int64_t w_scale_n_stride;
    int64_t w_scale_k_stride;
    int32_t w_scale_mode;
    int32_t group_size;
    int32_t n_block_shift;
    bool act_scale_per_expert;
    bool w_scale_is_bf16;
    bool static_scheduler;
  };

  CUTE_DEVICE static float read_fp_scale(const uint8_t* scale_bytes, int64_t idx, bool is_bf16) {
    if (is_bf16) {
      return static_cast<float>(reinterpret_cast<const cutlass::bfloat16_t*>(scale_bytes)[idx]);
    }
    return reinterpret_cast<const float*>(scale_bytes)[idx];
  }

  auto make_A_tensor(int8_t* ptr_A, int M, int K) {
    return make_tensor(make_gmem_ptr(ptr_A), make_layout(make_shape(M, K), make_stride(K, _1{})));
  }

  auto make_B_tensor(int8_t* ptr_B, int N, int K, int ld_b) {
    return make_tensor(make_gmem_ptr(ptr_B), make_layout(make_shape(N, K), make_stride(_1{}, ld_b)));
  }

  auto make_D_tensor(ElementD* ptr_D, int64_t pre_rows, int M, int N) {
    return make_tensor(
        make_gmem_ptr<ElementD>(ptr_D + pre_rows * N), make_layout(make_shape(M, N), make_stride(N, _1{})));
  }

  template <typename ATensor, typename BTensor, typename DTensor, typename Coord>
  CUTLASS_DEVICE void run_tile(
      ATensor& A,
      BTensor& B,
      const float* act_scale_curr,
      const uint8_t* w_scale_bytes,
      DTensor& D,
      Coord blk_coord,
      Params const& params,
      int M,
      int row_off,
      int thr_id,
      const float* Bias) {
    auto wg_m = get<0>(blk_coord);
    auto wg_n = get<1>(blk_coord);
    auto wg_tile = params.mma_i8.tile_mnk();
    auto wg_coord = make_coord(wg_m, wg_n, 0);
    constexpr int BLK_M = get<0>(decltype(wg_tile){});
    constexpr int BLK_N = get<1>(decltype(wg_tile){});
    constexpr int BLK_K = get<2>(decltype(wg_tile){});
    constexpr SPIRVScope barrier_scope = ScopeWorkgroup;

    Tensor cA = domain_offset(make_coord(row_off, _0{}), make_identity_tensor(make_shape(M, shape<1>(A))));
    Tensor cB = make_identity_tensor(B.shape());
    Tensor cD = domain_offset(make_coord(row_off, _0{}), make_identity_tensor(make_shape(M, shape<1>(D))));
    Tensor gA = local_tile(cA, select<0, 2>(wg_tile), make_coord(wg_m, _));
    Tensor gB = local_tile(cB, select<1, 2>(wg_tile), make_coord(wg_n, _));
    Tensor gD = local_tile(cD, wg_tile, wg_coord, Step<_1, _1, X>{});

    TiledCopyA tiled_copy_a{A};
    TiledCopyB tiled_copy_b{B};
    TiledCopyD tiled_copy_d{D};
    auto thr_copy_a = tiled_copy_a.get_slice(thr_id);
    auto thr_copy_b = tiled_copy_b.get_slice(thr_id);
    auto thr_copy_d = tiled_copy_d.get_slice(thr_id);
    auto thr_mma_i8 = params.mma_i8.get_slice(thr_id);
    auto thr_mma_f32 = params.mma_f32.get_slice(thr_id);

    auto tAgA = thr_copy_a.partition_S(gA);
    auto tBgB = thr_copy_b.partition_S(gB);
    auto tArA_packed = thr_copy_a.partition_sg_fragment_D(gA(_, _, 0));
    auto tBrB_packed = thr_copy_b.partition_sg_fragment_D(gB(_, _, 0));
    auto tSrA = thr_mma_i8.partition_sg_fragment_A(gA(_, _, 0));
    auto tSrB = thr_mma_i8.partition_sg_fragment_B(gB(_, _, 0));

    constexpr int ATOM_M_V = get<1>(typename TiledMMA_I8::ThrLayoutVMNK{}.shape());
    constexpr int ATOM_N_V = get<2>(typename TiledMMA_I8::ThrLayoutVMNK{}.shape());
    constexpr int SG_M = BLK_M / ATOM_M_V;
    constexpr int SG_N = BLK_N / ATOM_N_V;
    constexpr int N_ATOMS = SG_N / intel::sg_size;

    SubgroupTensor tCrC_f32 = thr_mma_f32.partition_sg_fragment_C(gD);
    Tensor tCgC = thr_mma_i8.partition_C(gD);
    static_assert(
        decltype(size(tCgC))::value == decltype(size(tCrC_f32.shape()))::value,
        "Coordinate tensor must match accumulator fragment size");
    static_assert(decltype(size(tCgC))::value == N_ATOMS * SG_M, "Accumulator fragment size must equal N_ATOMS * SG_M");

    auto prefetch_a = make_block_2d_prefetch(tiled_copy_a);
    auto prefetch_b = make_block_2d_prefetch(tiled_copy_b);
    auto pAgA = prefetch_a.get_slice(thr_id).partition_S(gA);
    auto pBgB = prefetch_b.get_slice(thr_id).partition_S(gB);
    const int k_tile_count = ceil_div(shape<1>(A), BLK_K);

    CUTE_UNROLL
    for (int prefetch_k = 0; prefetch_k < Stages; ++prefetch_k) {
      if (prefetch_k < k_tile_count) {
        prefetch(prefetch_a, pAgA(_, _, _, prefetch_k));
        prefetch(prefetch_b, pBgB(_, _, _, prefetch_k));
      }
    }

    const int gemm_n = params.N;

    if constexpr (EpilogueScale) {
      SubgroupTensor tCrC_i32 = thr_mma_i8.partition_sg_fragment_C(gD);
      static_assert(
          decltype(size(tCrC_f32.shape()))::value == decltype(size(tCrC_i32.shape()))::value,
          "FP32 and INT32 accumulator fragments must match");
      cute::clear(tCrC_i32);
      for (int k_tile = 0, k_tile_prefetch = Stages; k_tile < k_tile_count; ++k_tile, ++k_tile_prefetch) {
        barrier_arrive(barrier_scope);
        copy(tiled_copy_a, tAgA(_, _, _, k_tile), tArA_packed);
        copy(tiled_copy_b, tBgB(_, _, _, k_tile), tBrB_packed);
        if (k_tile_prefetch < k_tile_count) {
          prefetch(prefetch_a, pAgA(_, _, _, k_tile_prefetch));
          prefetch(prefetch_b, pBgB(_, _, _, k_tile_prefetch));
        }
        reorder(tArA_packed, tSrA);
        reorder(tBrB_packed, tSrB);
        cute::gemm(params.mma_i8, tSrA, tSrB, tCrC_i32);
        barrier_wait(barrier_scope);
      }

      float s_a_vals[SG_M];
      CUTLASS_PRAGMA_UNROLL
      for (int sm = 0; sm < SG_M; ++sm) {
        const int clamped_m = cute::min(static_cast<int>(get<0>(tCgC(sm))) - row_off, M - 1);
        s_a_vals[sm] = act_scale_curr[static_cast<int64_t>(clamped_m) * params.act_scale_row_stride];
      }
      CUTLASS_PRAGMA_UNROLL
      for (int sn = 0; sn < N_ATOMS; ++sn) {
        const int raw_n = static_cast<int>(get<1>(tCgC(sn * SG_M)));
        const int clamped_n = cute::min(raw_n, gemm_n - 1);
        const int w_idx =
            (params.w_scale_mode == static_cast<int>(ScaleMode::PerChannelN))
                ? clamped_n
                : ((params.w_scale_mode == static_cast<int>(ScaleMode::ScalarGateUp) && clamped_n >= gemm_n / 2) ? 1
                                                                                                                 : 0);
        const float s_b = read_fp_scale(w_scale_bytes, w_idx, params.w_scale_is_bf16);
        const float bias_val = (Bias != nullptr && raw_n < gemm_n) ? Bias[raw_n] : 0.0f;
        CUTLASS_PRAGMA_UNROLL
        for (int sm = 0; sm < SG_M; ++sm) {
          const int idx = sn * SG_M + sm;
          // Multiply sequentially `(acc * s_a) * s_b` so `s_a * s_b` cannot overflow to
          // `inf` (causing `0 * inf = NaN`) or prematurely underflow to 0.
          tCrC_f32(idx) = (static_cast<float>(tCrC_i32(idx)) * s_a_vals[sm]) * s_b + bias_val;
        }
      }
    } else {
      cute::clear(tCrC_f32);
      const int tiles_per_group = cute::max(1, params.group_size / BLK_K);
      int k_tile_prefetch = Stages;

      for (int k_group_base = 0, k_group_idx = 0; k_group_base < k_tile_count;
           k_group_base += tiles_per_group, ++k_group_idx) {
        SubgroupTensor tCrC_i32 = thr_mma_i8.partition_sg_fragment_C(gD);
        cute::clear(tCrC_i32);
        const int k_group_end = cute::min(k_group_base + tiles_per_group, k_tile_count);
        for (int k_tile = k_group_base; k_tile < k_group_end; ++k_tile, ++k_tile_prefetch) {
          barrier_arrive(barrier_scope);
          copy(tiled_copy_a, tAgA(_, _, _, k_tile), tArA_packed);
          copy(tiled_copy_b, tBgB(_, _, _, k_tile), tBrB_packed);
          if (k_tile_prefetch < k_tile_count) {
            prefetch(prefetch_a, pAgA(_, _, _, k_tile_prefetch));
            prefetch(prefetch_b, pBgB(_, _, _, k_tile_prefetch));
          }
          reorder(tArA_packed, tSrA);
          reorder(tBrB_packed, tSrB);
          cute::gemm(params.mma_i8, tSrA, tSrB, tCrC_i32);
          barrier_wait(barrier_scope);
        }

        CUTLASS_PRAGMA_UNROLL
        for (int sn = 0; sn < N_ATOMS; ++sn) {
          const int clamped_n = cute::min(static_cast<int>(get<1>(tCgC(sn * SG_M))), gemm_n - 1);
          int64_t w_offset = 0;
          if (params.w_scale_mode == static_cast<int>(ScaleMode::PerChannelN)) {
            w_offset = clamped_n;
          } else if (params.w_scale_mode == static_cast<int>(ScaleMode::ScalarGateUp)) {
            w_offset = (clamped_n >= gemm_n / 2) ? 1 : 0;
          } else if (params.w_scale_mode == static_cast<int>(ScaleMode::ScalarSingle)) {
            w_offset = 0;
          } else {
            const int scale_row = clamped_n >> params.n_block_shift;
            w_offset = static_cast<int64_t>(scale_row) * params.w_scale_n_stride +
                       static_cast<int64_t>(k_group_idx) * params.w_scale_k_stride;
          }
          const float s_b = read_fp_scale(w_scale_bytes, w_offset, params.w_scale_is_bf16);
          CUTLASS_PRAGMA_UNROLL
          for (int sm = 0; sm < SG_M; ++sm) {
            const int idx = sn * SG_M + sm;
            const int clamped_m = cute::min(static_cast<int>(get<0>(tCgC(sm))) - row_off, M - 1);
            const int64_t a_idx = static_cast<int64_t>(clamped_m) * params.act_scale_row_stride +
                                  (params.act_scale_row_stride > 1 ? k_group_idx : 0);
            const float s_a = act_scale_curr[a_idx];
            tCrC_f32(idx) += (static_cast<float>(tCrC_i32(idx)) * s_a) * s_b;
          }
        }
      }

      if (Bias != nullptr) {
        CUTLASS_PRAGMA_UNROLL
        for (int sn = 0; sn < N_ATOMS; ++sn) {
          const int raw_n = static_cast<int>(get<1>(tCgC(sn * SG_M)));
          const float bias_val = (raw_n < gemm_n) ? Bias[raw_n] : 0.0f;
          CUTLASS_PRAGMA_UNROLL
          for (int sm = 0; sm < SG_M; ++sm) {
            tCrC_f32(sn * SG_M + sm) += bias_val;
          }
        }
      }
    }

    SubgroupTensor tCrD = thr_copy_d.partition_sg_fragment_S(gD);
    Tensor tCgD_copy = thr_copy_d.partition_D(gD);
    reorder(tCrC_f32, tCrD);
    copy(tiled_copy_d, tCrD, tCgD_copy);
  }

  CUTLASS_DEVICE void operator()(Params const& params, sycl::nd_item<3> item, int32_t* slm_mem) {
    const int N = params.N;
    const int K = params.K;
    const int32_t* M_per_group = params.M_per_group;
    const int num_experts = params.num_experts;
    int32_t* workspace = params.workspace;

    auto wg_tile = params.mma_i8.tile_mnk();
    auto wg_tile_m = get<0>(wg_tile);
    auto wg_tile_n = get<1>(wg_tile);

    int group_id = item.get_group_linear_id();
    int N_pad = ceil_div(N, wg_tile_n) * wg_tile_n;
    int n_tiles = N_pad / wg_tile_n;
    int group_m_id = (group_id * wg_tile_n) / N_pad;
    int group_range = item.get_group_range(1);
    int32_t thr_id = static_cast<int32_t>(item.get_local_linear_id());
    const int scale_elem_bytes = params.w_scale_is_bf16 ? 2 : 4;

    int64_t pre_rows = 0;
    int pre_tiles = 0;
    for (int expert_id = 0; expert_id < num_experts; ++expert_id) {
      int M = M_per_group[expert_id];
      int expert_m_tiles = (M + wg_tile_m - 1) / wg_tile_m;
      int64_t cumsum_rows_for_experts = M + pre_rows;
      int cumsum_tiles_for_experts = expert_m_tiles + pre_tiles;

      if (group_m_id >= cumsum_tiles_for_experts) {
        pre_rows = cumsum_rows_for_experts;
        pre_tiles = cumsum_tiles_for_experts;
        continue;
      }

      // Rebase A and D surfaces to even `aligned_pre = pre_rows & ~1` so both
      // `aligned_pre * K` (K % 32 == 0 -> 2*K % 64 == 0) and `aligned_pre * N * 2B`
      // (N % 16 == 0 -> 4*N % 64 == 0) are guaranteed 64-byte aligned for 2D block IO.
      const int64_t aligned_pre = pre_rows & ~int64_t{1};
      const int row_off = static_cast<int>(pre_rows & int64_t{1});
      int8_t* ptr_A_curr = const_cast<int8_t*>(params.Activations) + aligned_pre * K;
      const float* ptr_AS_curr = params.act_scale_per_expert
                                     ? (params.ActScales + expert_id)
                                     : (params.ActScales + pre_rows * params.act_scale_row_stride);
      int8_t* ptr_B_curr =
          const_cast<int8_t*>(params.Weights) + static_cast<int64_t>(expert_id) * params.expert_stride_b;
      const uint8_t* ptr_WS_curr = static_cast<const uint8_t*>(params.WeightScales) +
                                   static_cast<int64_t>(expert_id) * params.expert_stride_ws * scale_elem_bytes;
      const float* ptr_Bias_curr = params.Bias == nullptr ? nullptr : params.Bias + static_cast<int64_t>(expert_id) * N;

      auto A_tensor = make_A_tensor(ptr_A_curr, row_off + M, K);
      auto B_tensor = make_B_tensor(ptr_B_curr, N, K, params.ld_b);
      auto D_tensor = make_D_tensor(params.Outputs, aligned_pre, row_off + M, N);

      while (group_m_id < cumsum_tiles_for_experts) {
        // M-inner (B-stationary) tile ordering within each expert keeps concurrent
        // WGs hitting L2 on the same N-strip of weights when expert_m_tiles > 1.
        int local_tile = group_id - pre_tiles * n_tiles;
        int n_coord = (expert_m_tiles > 1) ? (local_tile / expert_m_tiles) : local_tile;
        int m_coord = (expert_m_tiles > 1) ? (local_tile % expert_m_tiles) : 0;
        auto tile_coord = make_coord(m_coord, n_coord, _, 0);

        run_tile(
            A_tensor,
            B_tensor,
            ptr_AS_curr,
            ptr_WS_curr,
            D_tensor,
            tile_coord,
            params,
            M,
            row_off,
            thr_id,
            ptr_Bias_curr);

        if (params.static_scheduler) {
          group_id += group_range;
        } else {
          if (thr_id == 0) {
            slm_mem[0] = cutlass::atomicAdd(workspace, 1);
          }
          item.barrier(sycl::access::fence_space::local_space);
          group_id = group_range + slm_mem[0];
        }
        group_m_id = (group_id * wg_tile_n) / N_pad;
      }
      pre_rows = cumsum_rows_for_experts;
      pre_tiles = cumsum_tiles_for_experts;
    }
  }
};

}  // namespace moe_w8a8_int8
