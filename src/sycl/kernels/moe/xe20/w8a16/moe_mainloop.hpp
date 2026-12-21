/***************************************************************************************************
 * Copyright (C) 2025 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/

// 8-bit FP8 E4M3 weight, BF16 activation grouped-GEMM mainloop for Intel Xe2
// (BMG).
//
// Supports all FP8/MXFP8 W8A16 weight scale layouts in a single unified mainloop:
//   - ScalarSingle ([E] / [E, 1]) / ScalarGateUp ([E, 2]):
//     unscaled K-loop + epilogue scaling.
//   - PerChannelN ([E, N] / [E, N, 1]), BlockFP32 ([E, ceil(N/block_n), K/block_k]),
//     GroupNK ([E, N, K/G]), and BlockMXFP8 ([E, N, K/32] UE8M0):
//     scales folded directly into the E4M3 -> BF16 VISA subgroup reorder using
//     a single FP32 accumulator `tCrC` (with an 8-GRF 3-regime range-safe fallback
//     for extreme scales outside [2^-117, 2^8)).

#pragma once

#include <cute/tensor.hpp>
#include <cute/util/compat.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <sycl/sycl.hpp>

#include "cutlass/bfloat16.h"
#include "cutlass/float8.h"
#include "cutlass/half.h"
#include "cutlass/kernel_hardware_info.h"
#include "cutlass/platform/platform.h"
#include "cutlass/tensor_ref.h"
#include "scale_mode.h"
#include "sycl/SYCLHelpers.h"
#include "w8a16_dequant.hpp"

#pragma clang diagnostic ignored "-Wpass-failed"
#pragma clang diagnostic ignored "-Wdeprecated-declarations"

namespace moe_w8a16 {

using namespace cute;

// Number of work-items per subgroup on Xe (SIMD lane count).
static constexpr int SUBGROUP_SIZE = 16;

template <int Stages>
class W8A16MainloopPolicy {};

template <
    class DispatchPolicy_,
    class TiledCopyA_,
    class TiledCopyBPacked_,
    class TiledCopyD_,
    class ATensor_,
    class BPackedTensor_,
    class DTensor_,
    class TiledMMA_>
struct W8A16Mainloop {
  static_assert(cutlass::detail::dependent_false<DispatchPolicy_>, "Could not find a mainloop specialization.");
};

template <
    int Stages,
    class TiledCopyA_,
    class TiledCopyBPacked_,
    class TiledCopyD_,
    class ATensor_,
    class BPackedTensor_,
    class DTensor_,
    class TiledMMA_>
struct W8A16Mainloop<
    W8A16MainloopPolicy<Stages>,
    TiledCopyA_,
    TiledCopyBPacked_,
    TiledCopyD_,
    ATensor_,
    BPackedTensor_,
    DTensor_,
    TiledMMA_> {
  using TiledMMA = TiledMMA_;
  using TiledCopyA = TiledCopyA_;
  using TiledCopyBPacked = TiledCopyBPacked_;
  using TiledCopyD = TiledCopyD_;
  using ATensor = ATensor_;
  using BPackedTensor = BPackedTensor_;
  using DTensor = DTensor_;

  W8A16Mainloop() {}

  CUTE_DEVICE static float read_fp_scale(const uint8_t* scale_bytes, int64_t idx, bool scale_is_bf16) {
    if (scale_is_bf16) {
      return static_cast<float>(reinterpret_cast<const cutlass::bfloat16_t*>(scale_bytes)[idx]);
    }
    return reinterpret_cast<const float*>(scale_bytes)[idx];
  }

  template <typename Coord>
  CUTLASS_DEVICE void operator()(
      ATensor& A,
      BPackedTensor& Bp,
      const uint8_t* w_scale_bytes,
      int64_t w_scale_n_stride,
      int64_t w_scale_k_stride,
      DTensor& D,
      Coord blk_coord,
      TiledMMA mma,
      int thr_id,
      const float* Bias,
      int gemm_n,
      int scale_mode,
      int group_size,
      int n_block_shift,
      bool scale_is_bf16) {
    auto wg_m = get<0>(blk_coord);
    auto wg_n = get<1>(blk_coord);
    auto wg_tile = mma.tile_mnk();
    auto wg_coord = make_coord(wg_m, wg_n, 0);
    constexpr int BLK_M = get<0>(decltype(wg_tile){});
    constexpr int BLK_N = get<1>(decltype(wg_tile){});
    constexpr int BLK_K = get<2>(decltype(wg_tile){});
    constexpr int ATOM_M_V = get<1>(typename TiledMMA::ThrLayoutVMNK{}.shape());
    constexpr int ATOM_N_V = get<2>(typename TiledMMA::ThrLayoutVMNK{}.shape());
    constexpr int SG_M = BLK_M / ATOM_M_V;
    constexpr int SG_N = BLK_N / ATOM_N_V;

    Tensor cA = make_identity_tensor(A.shape());
    Tensor cBp = make_identity_tensor(Bp.shape());
    Tensor cD = make_identity_tensor(D.shape());
    Tensor gA = local_tile(cA, select<0, 2>(wg_tile), make_coord(wg_m, _));
    Tensor gBp = local_tile(cBp, select<1, 2>(wg_tile), make_coord(wg_n, _));
    Tensor gD = local_tile(cD, wg_tile, wg_coord, Step<_1, _1, X>{});

    TiledCopyA tiled_copy_a{A};
    TiledCopyBPacked tiled_copy_b{Bp};
    TiledCopyD tiled_copy_d{D};
    auto thr_copy_a = tiled_copy_a.get_slice(thr_id);
    auto thr_copy_b = tiled_copy_b.get_slice(thr_id);
    auto thr_copy_d = tiled_copy_d.get_slice(thr_id);
    auto thr_mma = mma.get_slice(thr_id);
    auto tAgA = thr_copy_a.partition_S(gA);
    auto tBgBp = thr_copy_b.partition_S(gBp);
    auto tArA_packed = thr_copy_a.partition_sg_fragment_D(gA(_, _, 0));
    auto tBrB_packed = thr_copy_b.partition_sg_fragment_D(gBp(_, _, 0));
    auto tSrA = thr_mma.partition_sg_fragment_A(gA(_, _, 0));
    auto tSrB = thr_mma.partition_sg_fragment_B(gBp(_, _, 0));
    SubgroupTensor tCrC = thr_mma.partition_sg_fragment_C(gD);
    cute::clear(tCrC);

    auto prefetch_a = make_block_2d_prefetch(tiled_copy_a);
    auto prefetch_b = make_block_2d_prefetch(tiled_copy_b);
    auto pAgA = prefetch_a.get_slice(thr_id).partition_S(gA);
    auto pBgBp = prefetch_b.get_slice(thr_id).partition_S(gBp);
    constexpr SPIRVScope barrier_scope = ScopeWorkgroup;
    const int k_tile_count = ceil_div(shape<1>(A), BLK_K);

    CUTE_UNROLL
    for (int prefetch_k = 0; prefetch_k < Stages; ++prefetch_k) {
      if (prefetch_k < k_tile_count) {
        prefetch(prefetch_a, pAgA(_, _, _, prefetch_k));
        prefetch(prefetch_b, pBgBp(_, _, _, prefetch_k));
      }
    }

    const int sg_local_n_coord = cutlass::get_sub_group_id() % ATOM_N_V;
    const int sg_local_id = cutlass::get_sub_group_local_id();
    const int n_tile_start = wg_n * BLK_N;
    const int n_sg_start = sg_local_n_coord * SG_N;
    const bool use_epilogue_scale = is_epilogue_scale_mode(scale_mode);

    if (use_epilogue_scale) {
      for (int k_tile = 0, k_tile_prefetch = Stages; k_tile < k_tile_count; ++k_tile, ++k_tile_prefetch) {
        barrier_arrive(barrier_scope);
        copy(tiled_copy_a, tAgA(_, _, _, k_tile), tArA_packed);
        copy(tiled_copy_b, tBgBp(_, _, _, k_tile), tBrB_packed);
        if (k_tile_prefetch < k_tile_count) {
          prefetch(prefetch_a, pAgA(_, _, _, k_tile_prefetch));
          prefetch(prefetch_b, pBgBp(_, _, _, k_tile_prefetch));
        }
        reorder(tArA_packed, tSrA);
        reorder(tBrB_packed, tSrB);
        cute::gemm(mma, tSrA, tSrB, tCrC);
        barrier_wait(barrier_scope);
      }

      CUTLASS_PRAGMA_UNROLL
      for (int sn = 0; sn < SG_N / SUBGROUP_SIZE; ++sn) {
        const int global_n = n_tile_start + n_sg_start + sn * SUBGROUP_SIZE + sg_local_id;
        const int clamped_n = cute::min(global_n, gemm_n - 1);
        const int scale_idx =
            (scale_mode == static_cast<int>(ScaleMode::ScalarGateUp) && clamped_n >= gemm_n / 2) ? 1 : 0;
        const float weight_scale = read_fp_scale(w_scale_bytes, scale_idx, scale_is_bf16);
        CUTLASS_PRAGMA_UNROLL
        for (int sm = 0; sm < SG_M; ++sm) {
          tCrC(sn * SG_M + sm) *= weight_scale;
        }
      }
    } else {
      using BFragLayout = decltype(tSrB.layout());
      static constexpr int channel_num = get<0>(get<0>(tSrB.shape()));
      static constexpr int thr_N = get<1>(tSrB.shape());
      static constexpr int frag_mode0 = size<0>(tSrB.shape());
      static_assert(channel_num == 2, "W8A16 folded multiply expects 2 VNNI channels per lane");
      static_assert(
          stride<0, 0>(BFragLayout{}) == 1 && stride<0, 1>(BFragLayout{}) == channel_num &&
              (thr_N == 1 || stride<1>(BFragLayout{}) == frag_mode0),
          "W8A16 folded dequant needs channel-innermost B fragment with n above mode 0");
      static_assert(frag_mode0 % 4 == 0, "a 4-value 8-bit reorder chunk must stay inside one n-block");

      intel::vector_t<float, 2> mul_pairs[thr_N];
      auto mul_of = [&](auto dv) -> intel::vector_t<float, 2> const& {
        constexpr int n = (decltype(dv)::value / frag_mode0) % thr_N;
        return mul_pairs[n];
      };

      const int x_idx = sg_local_id / channel_num;
      const bool is_mxfp8 = (scale_mode == static_cast<int>(ScaleMode::BlockMXFP8));
      const int scale_elem_bytes = is_mxfp8 ? 1 : (scale_is_bf16 ? 2 : 4);
      const int64_t scale_k_step_bytes = w_scale_k_stride * scale_elem_bytes;
      const int tiles_per_group = cute::max(1, cute::min(k_tile_count, group_size / BLK_K));
      // When s_k == 1 (e.g., PerChannelN or [E, 1, 1]), group_size == K may not be a
      // power of two (e.g., K = 288 -> 9 K-tiles), so (tiles_per_group - 1) is not a
      // valid bitmask; 0x7FFFFFFF ensures reload fires only at k_tile == 0.
      const int reload_mask = (group_size >= k_tile_count * BLK_K) ? 0x7FFFFFFF : (tiles_per_group - 1);

      auto sg = sycl::ext::oneapi::this_work_item::get_sub_group();
      uint32_t out_of_fast_range = 0u;
      if (is_mxfp8 && BLK_K == 32) {
        const uint8_t* scale_ptr[thr_N * channel_num];
        CUTLASS_PRAGMA_UNROLL
        for (int n = 0; n < thr_N; ++n) {
          CUTLASS_PRAGMA_UNROLL
          for (int c = 0; c < channel_num; ++c) {
            const int col = n_tile_start + n_sg_start + n * SUBGROUP_SIZE + x_idx + c * (SUBGROUP_SIZE / channel_num);
            const int clamped_col = cute::min(col, gemm_n - 1);
            const int scale_row = clamped_col >> n_block_shift;
            scale_ptr[n * channel_num + c] =
                w_scale_bytes + static_cast<int64_t>(scale_row) * w_scale_n_stride * scale_elem_bytes;
          }
        }
        const bool can_vec4_mxfp8 = (w_scale_k_stride == 1) && ((k_tile_count & 3) == 0) &&
                                    ((reinterpret_cast<uintptr_t>(w_scale_bytes) & 3u) == 0u) &&
                                    ((w_scale_n_stride & 3) == 0);
        if (can_vec4_mxfp8) {
          // Vectorized K-major MXFP8 K-loop: load 4 consecutive K-tile scale bytes
          // per `(n, c)` as a single 32-bit word every 4 K-tiles and defer the
          // fast-range check (`[10, 134]`, letting 0xFF NaN fall back cleanly) to
          // a single post-loop `min/max` test.
          uint32_t min_e8m0 = 255u;
          uint32_t max_e8m0 = 0u;
          for (int k_base = 0, k_tile_prefetch = Stages; k_base < k_tile_count; k_base += 4) {
            uint32_t packed_s[thr_N * channel_num];
            CUTLASS_PRAGMA_UNROLL
            for (int slot = 0; slot < thr_N * channel_num; ++slot) {
              const uint8_t* sp = scale_ptr[slot];
              scale_ptr[slot] = sp + 4;
              packed_s[slot] = *reinterpret_cast<const uint32_t*>(sp);
            }
            CUTLASS_PRAGMA_UNROLL
            for (int step = 0; step < 4; ++step, ++k_tile_prefetch) {
              const int k_tile = k_base + step;
              barrier_arrive(barrier_scope);
              copy(tiled_copy_a, tAgA(_, _, _, k_tile), tArA_packed);
              copy(tiled_copy_b, tBgBp(_, _, _, k_tile), tBrB_packed);

              CUTLASS_PRAGMA_UNROLL
              for (int n = 0; n < thr_N; ++n) {
                CUTLASS_PRAGMA_UNROLL
                for (int c = 0; c < channel_num; ++c) {
                  const uint32_t e8m0 = (packed_s[n * channel_num + c] >> (step * 8)) & 0xFFu;
                  min_e8m0 = cute::min(min_e8m0, e8m0);
                  max_e8m0 = cute::max(max_e8m0, e8m0);
                  mul_pairs[n][c] = sycl::bit_cast<float>((e8m0 + 120u) << 23);
                }
              }

              if (k_tile_prefetch < k_tile_count) {
                prefetch(prefetch_a, pAgA(_, _, _, k_tile_prefetch));
                prefetch(prefetch_b, pBgBp(_, _, _, k_tile_prefetch));
              }

              reorder(tArA_packed, tSrA);
              e4m3_reorder_dequant(tBrB_packed, tSrB, mul_of);
              cute::gemm(mma, tSrA, tSrB, tCrC);
              barrier_wait(barrier_scope);
            }
          }
          out_of_fast_range = static_cast<uint32_t>(min_e8m0 < 10u || max_e8m0 > 134u);
        } else {
          // Single-basic-block scalar-byte MXFP8 K-loop for N-major or non-4x-K scales.
          for (int k_tile = 0, k_tile_prefetch = Stages; k_tile < k_tile_count; ++k_tile, ++k_tile_prefetch) {
            barrier_arrive(barrier_scope);
            copy(tiled_copy_a, tAgA(_, _, _, k_tile), tArA_packed);
            copy(tiled_copy_b, tBgBp(_, _, _, k_tile), tBrB_packed);

            CUTLASS_PRAGMA_UNROLL
            for (int n = 0; n < thr_N; ++n) {
              CUTLASS_PRAGMA_UNROLL
              for (int c = 0; c < channel_num; ++c) {
                const int slot = n * channel_num + c;
                const uint8_t* sp = scale_ptr[slot];
                scale_ptr[slot] = sp + scale_k_step_bytes;
                const uint32_t e8m0 = static_cast<uint32_t>(sp[0]);
                out_of_fast_range |= static_cast<uint32_t>(e8m0 != 0xFFu && (e8m0 - 10u) > 124u);
                const uint32_t bits = (e8m0 == 0xFFu) ? 0x7FC00000u : ((e8m0 + 120u) << 23);
                mul_pairs[n][c] = sycl::bit_cast<float>(bits);
              }
            }

            if (k_tile_prefetch < k_tile_count) {
              prefetch(prefetch_a, pAgA(_, _, _, k_tile_prefetch));
              prefetch(prefetch_b, pBgBp(_, _, _, k_tile_prefetch));
            }

            reorder(tArA_packed, tSrA);
            e4m3_reorder_dequant(tBrB_packed, tSrB, mul_of);
            cute::gemm(mma, tSrA, tSrB, tCrC);
            barrier_wait(barrier_scope);
          }
        }
      } else if (n_block_shift >= 7 && group_size == 128 && !scale_is_bf16) {
        // Uniform 128x128+ FP32 block scale fast path: BLK_N <= 128 and block_n >= 128,
        // and K % 128 == 0 implies k_tile_count % 4 == 0 (4 K-tiles per 128-K group),
        // so one uniform scalar load serves all lanes via hardware `<0;1,0>` broadcast.
        const int scale_row = (n_tile_start >> n_block_shift);
        const uint8_t* blk_scale_ptr =
            w_scale_bytes + static_cast<int64_t>(scale_row) * w_scale_n_stride * scale_elem_bytes;
        for (int k_base = 0, k_tile_prefetch = Stages; k_base < k_tile_count; k_base += 4) {
          const float s = *reinterpret_cast<const float*>(blk_scale_ptr);
          blk_scale_ptr += scale_k_step_bytes;
          const uint32_t s_bits = sycl::bit_cast<uint32_t>(s);
          const uint32_t exp_b = (s_bits >> 23) & 0xFFu;
          out_of_fast_range |=
              static_cast<uint32_t>(((s_bits & 0x7FFFFFFFu) != 0u) && (exp_b != 0xFFu) && ((exp_b - 10u) > 124u));
          const float m_val = s * 0x1p120f;

          CUTLASS_PRAGMA_UNROLL
          for (int step = 0; step < 4; ++step, ++k_tile_prefetch) {
            const int k_tile = k_base + step;
            barrier_arrive(barrier_scope);
            copy(tiled_copy_a, tAgA(_, _, _, k_tile), tArA_packed);
            copy(tiled_copy_b, tBgBp(_, _, _, k_tile), tBrB_packed);
            if (k_tile_prefetch < k_tile_count) {
              prefetch(prefetch_a, pAgA(_, _, _, k_tile_prefetch));
              prefetch(prefetch_b, pBgBp(_, _, _, k_tile_prefetch));
            }
            reorder(tArA_packed, tSrA);
            e4m3_reorder_dequant_scalar(tBrB_packed, tSrB, m_val);
            cute::gemm(mma, tSrA, tSrB, tCrC);
            barrier_wait(barrier_scope);
          }
        }
      } else {
        // General power-of-two 2D block / GroupNK / BF16 scale K-loop.
        const uint8_t* scale_ptr[thr_N * channel_num];
        CUTLASS_PRAGMA_UNROLL
        for (int n = 0; n < thr_N; ++n) {
          CUTLASS_PRAGMA_UNROLL
          for (int c = 0; c < channel_num; ++c) {
            const int col = n_tile_start + n_sg_start + n * SUBGROUP_SIZE + x_idx + c * (SUBGROUP_SIZE / channel_num);
            const int clamped_col = cute::min(col, gemm_n - 1);
            const int scale_row = clamped_col >> n_block_shift;
            scale_ptr[n * channel_num + c] =
                w_scale_bytes + static_cast<int64_t>(scale_row) * w_scale_n_stride * scale_elem_bytes;
          }
        }
        for (int k_tile = 0, k_tile_prefetch = Stages; k_tile < k_tile_count; ++k_tile, ++k_tile_prefetch) {
          barrier_arrive(barrier_scope);
          copy(tiled_copy_a, tAgA(_, _, _, k_tile), tArA_packed);
          copy(tiled_copy_b, tBgBp(_, _, _, k_tile), tBrB_packed);

          if ((k_tile & reload_mask) == 0) {
            CUTLASS_PRAGMA_UNROLL
            for (int n = 0; n < thr_N; ++n) {
              CUTLASS_PRAGMA_UNROLL
              for (int c = 0; c < channel_num; ++c) {
                const int slot = n * channel_num + c;
                const uint8_t* sp = scale_ptr[slot];
                scale_ptr[slot] = sp + scale_k_step_bytes;
                const float s = read_fp_scale(sp, 0, scale_is_bf16);
                const uint32_t s_bits = sycl::bit_cast<uint32_t>(s);
                const uint32_t exp_b = (s_bits >> 23) & 0xFFu;
                out_of_fast_range |=
                    static_cast<uint32_t>(((s_bits & 0x7FFFFFFFu) != 0u) && (exp_b != 0xFFu) && ((exp_b - 10u) > 124u));
                mul_pairs[n][c] = s * 0x1p120f;
              }
            }
          }

          if (k_tile_prefetch < k_tile_count) {
            prefetch(prefetch_a, pAgA(_, _, _, k_tile_prefetch));
            prefetch(prefetch_b, pBgBp(_, _, _, k_tile_prefetch));
          }

          reorder(tArA_packed, tSrA);
          e4m3_reorder_dequant(tBrB_packed, tSrB, mul_of);
          cute::gemm(mma, tSrA, tSrB, tCrC);
          barrier_wait(barrier_scope);
        }
      }

      if (sycl::any_of_group(sg, out_of_fast_range != 0u)) {
        // Exact per-group unscaled fallback for extreme scales (< 2^-117 or >= 2^8):
        // accumulate one DPAS (8x16) sub-tile at a time into an 8-float `acc_atom`
        // (8 GRFs instead of a full 64-GRF second accumulator) so Tile_64_128_32
        // and Tile_128_128_32 compile with 0 register spills on the fast path.
        cute::clear(tCrC);
        const uint8_t* ep_scale_ptr[SG_N / SUBGROUP_SIZE];
        CUTLASS_PRAGMA_UNROLL
        for (int sn = 0; sn < SG_N / SUBGROUP_SIZE; ++sn) {
          const int global_n = n_tile_start + n_sg_start + sn * SUBGROUP_SIZE + sg_local_id;
          const int clamped_n = cute::min(global_n, gemm_n - 1);
          const int scale_row = clamped_n >> n_block_shift;
          ep_scale_ptr[sn] = w_scale_bytes + static_cast<int64_t>(scale_row) * w_scale_n_stride * scale_elem_bytes;
        }
        CUTLASS_PRAGMA_UNROLL
        for (int n = 0; n < thr_N; ++n) {
          mul_pairs[n][0] = 0x1p120f;
          mul_pairs[n][1] = 0x1p120f;
        }
        auto tSrA_raw = make_tensor(tSrA.data(), tSrA.layout());
        auto tSrB_raw = make_tensor(tSrB.data(), tSrB.layout());
        auto tCrC_raw = make_tensor(tCrC.data(), tCrC.layout());
        auto acc_atom = make_tensor<float>(get<0>(tCrC.shape()));
        constexpr int M_atoms = decltype(size<1>(tCrC.shape()))::value;
        constexpr int N_atoms = decltype(size<2>(tCrC.shape()))::value;
        constexpr int K_atoms = decltype(size<2>(tSrA.shape()))::value;
        static_assert(N_atoms == thr_N, "Fallback mul_pairs indexing assumes N_atoms == thr_N");
        for (int group_base = 0; group_base < k_tile_count; group_base += tiles_per_group) {
          const int group_end = cute::min(group_base + tiles_per_group, k_tile_count);
          CUTE_UNROLL
          for (int sn = 0; sn < N_atoms; ++sn) {
            const uint8_t* sp = ep_scale_ptr[sn];
            ep_scale_ptr[sn] = sp + scale_k_step_bytes;
            // Range-safe 3-regime per-column split:
            //   - Tiny scales (0 < |s| < 2^-117): pre-scale B by s * 2^64 inside the
            //     reorder so large activations (e.g. A=2^126, B=8) cannot overflow FP32
            //     before scaling, then multiply by 2^-64 post-DPAS.
            //   - Normal or zero scales (2^-117 <= |s| < 2^8 or ±0.0f): fold s directly
            //     into B just like the fast path (col_post = 1.0f), preventing both
            //     overflow on small-scale groups and `inf * 0 = NaN` on zero-scale groups
            //     when a K-slice mixes normal/zero scales with an extreme scale.
            //   - Large/Inf/NaN scales (|s| >= 2^8, Inf, NaN): keep B unscaled (2^120)
            //     so small activations (e.g. A=2^-110) cannot underflow before scaling,
            //     then multiply by s post-DPAS.
            float col_mul = 0x1p120f;
            float col_post = 0.0f;
            if (is_mxfp8) {
              const uint32_t e8m0 = static_cast<uint32_t>(sp[0]);
              if (e8m0 < 10u) {
                col_mul = sycl::bit_cast<float>((e8m0 + 184u) << 23);
                col_post = 0x1p-64f;
              } else if (e8m0 < 135u) {
                col_mul = sycl::bit_cast<float>((e8m0 + 120u) << 23);
                col_post = 1.0f;
              } else {
                col_post = ue8m0_to_float32(static_cast<uint8_t>(e8m0));
              }
            } else {
              const float s = read_fp_scale(sp, 0, scale_is_bf16);
              const uint32_t s_bits = sycl::bit_cast<uint32_t>(s);
              const uint32_t exp_b = (s_bits >> 23) & 0xFFu;
              if ((s_bits & 0x7FFFFFFFu) != 0u && exp_b < 10u) {
                col_mul = (s * 0x1p64f) * 0x1p120f;
                col_post = 0x1p-64f;
              } else if (exp_b < 135u) {
                col_mul = s * 0x1p120f;
                col_post = 1.0f;
              } else {
                col_post = s;
              }
            }
            mul_pairs[sn][0] = sycl::select_from_group(sg, col_mul, x_idx);
            mul_pairs[sn][1] = sycl::select_from_group(sg, col_mul, x_idx + (SUBGROUP_SIZE / channel_num));

            CUTE_UNROLL
            for (int sm = 0; sm < M_atoms; ++sm) {
              cute::clear(acc_atom);
              for (int k_tile = group_base; k_tile < group_end; ++k_tile) {
                // Do not emit ScopeWorkgroup barriers in this subgroup-divergent fallback loop.
                copy(tiled_copy_a, tAgA(_, _, _, k_tile), tArA_packed);
                copy(tiled_copy_b, tBgBp(_, _, _, k_tile), tBrB_packed);
                reorder(tArA_packed, tSrA);
                e4m3_reorder_dequant(tBrB_packed, tSrB, mul_of);
                CUTE_UNROLL
                for (int kk = 0; kk < K_atoms; ++kk) {
                  cute::gemm(mma, acc_atom, tSrA_raw(_, sm, kk), tSrB_raw(_, sn, kk), acc_atom);
                }
              }
              CUTE_UNROLL
              for (int v = 0; v < size(acc_atom); ++v) {
                tCrC_raw(v, sm, sn) += acc_atom(v) * col_post;
              }
            }
          }
        }
      }
    }

    if (Bias != nullptr) {
      add_bias<SG_M, SG_N, BLK_N>(Bias, tCrC, wg_n, thr_id, gemm_n);
    }
    SubgroupTensor tCrD = thr_copy_d.partition_sg_fragment_S(gD);
    Tensor tCgD = thr_copy_d.partition_D(gD);
    reorder(tCrC, tCrD);
    copy(tiled_copy_d, tCrD, tCgD);
  }

  template <int SG_M, int SG_N, int BLK_N, typename tCrC_t>
  void add_bias(const float* Bias, tCrC_t& tCrC, int wg_n, int thr_id, int gemm_n) {
    static constexpr auto ATOM_N = get<2>(typename TiledMMA::ThrLayoutVMNK{}.shape());
    constexpr int N_ATOMS = SG_N / SUBGROUP_SIZE;
    int sg_local_n_coord = (thr_id / SUBGROUP_SIZE) % ATOM_N;
    int lane = thr_id % SUBGROUP_SIZE;

    CUTLASS_PRAGMA_UNROLL
    for (int na = 0; na < N_ATOMS; ++na) {
      int n = wg_n * BLK_N + sg_local_n_coord * SG_N + na * SUBGROUP_SIZE + lane;
      float bias = (n < gemm_n) ? Bias[n] : 0.0f;
      CUTLASS_PRAGMA_UNROLL
      for (int sm = 0; sm < SG_M; ++sm) {
        tCrC(na * SG_M + sm) += bias;
      }
    }
  }
};

}  // namespace moe_w8a16
