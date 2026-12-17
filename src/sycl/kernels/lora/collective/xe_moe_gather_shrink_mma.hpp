/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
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
/*!
  \file
  \brief Shrink mainloop of the fused MoE LoRA kernel: h[64, r] = x[block rows] @ A[l, e]^T for
         one alignment block, gathered x rows, split-K over the work-group, h left in SLM.

    * MMA    : XE_DPAS_TT, one sub-group per TiledMma copy (BM x RT x BK = 16 x RT x 32).
    * layout : sub-group sg takes row group sg % G and every (8 / G)-th k-block starting at
               sg / G, G = the tile's row groups (1, 2 or 4): decode blocks (G = 1) split K 8
               ways, full prefill blocks 2 ways.
    * A (x)  : the block's rows are gathered (x[route / x_div]), so they are not one block-2D
               surface. cute's A fragment element s * BM + i is (row i, k0 + 16 s + lane): one
               sub-group block read per row and 16-wide k step (per-element loads for rows that
               are not 16-byte aligned and for the K tail). Padding rows read x row 0.
    * B (A)  : the adapter's [r, K] matrix as a cute tensor.
               BLK_A = true  : make_block_2d_copy_B + reorder, prefetched Stages k-blocks ahead.
               BLK_A = false : weights a 2D block load cannot read; the fragment is filled from
                               the coordinates cute assigns it.
    * reduce : the 8 partial 16 x RT tiles go to SLM; after a barrier the work-group sums each
               row group's k-split and stores h in the output dtype (where Triton rounds its
               a_intermediate_cache1), followed by a second barrier.
*/

#pragma once

#include <cstdint>
#include <cute/tensor.hpp>
#include <sycl/sycl.hpp>

#include "cutlass/cutlass.h"
#include "sycl/kernels/lora/collective/xe_gather_scatter_copy.hpp"
#include "sycl/kernels/lora/collective/xe_moe_block_tile_scheduler.hpp"

namespace cutlass::lora::collective {

template <class Element_, int RT_, bool BLK_A_>
struct MoeGatherShrinkMma {
  using Element = Element_;  // cute::bfloat16_t / cute::half_t
  using Scheduler = MoeBlockTileScheduler;
  using WorkTile = typename Scheduler::WorkTile;
  static constexpr int RT = RT_;  // rank tile
  static constexpr bool BLK_A = BLK_A_;
  static constexpr int BM = Scheduler::BM;
  static constexpr int BK = 32;     // k-block: two 16-wide DPAS steps
  static constexpr int Stages = 2;  // k-blocks prefetched ahead, per sub-group
  static constexpr int kSubgroupSize = Scheduler::kSubgroupSize;
  static constexpr int kNumSubgroups = Scheduler::kNumSubgroups;
  static constexpr int kThreads = Scheduler::kThreads;
  static_assert(RT % 16 == 0 && RT >= 16 && RT <= 128, "rank tile is 16 / 32 / 64 / 128");

  using TiledMma = typename cute::TiledMMAHelper<
      cute::MMA_Atom<cute::XE_DPAS_TT<8, float, Element>>,
      cute::Layout<cute::Shape<cute::Int<BM>, cute::Int<RT>, cute::Int<BK>>>,
      cute::Layout<cute::Shape<cute::_1, cute::_1, cute::_1>>>::TiledMMA;

  struct Arguments {
    // Input rows: x[row, k] at x + row * x_ld + k. Route p reads row p / x_div.
    const uint16_t* x;
    int64_t x_ld;
    int x_div;
    bool x_rows_aligned;  // every x row 16-byte aligned: sub-group block reads
    // LoRA A of slice s, adapter l, expert e: [r, K] at wa[s] + l * wa_sl + e * wa_se, row
    // stride wa_ld. An expert stride of 0 is the shared-outer layout (one matrix for all experts).
    const uint16_t* wa[2];
    int64_t wa_sl, wa_se, wa_ld;
    int K, R;
    int num_valid;  // M * top_k
  };
  using Params = Arguments;

  struct SharedStorage {
    float partials[kNumSubgroups * BM * RT];  // one 16 x RT partial per sub-group
    uint16_t h[Scheduler::kBlockRows * RT];   // h of the block, output dtype
  };

  Params const& p;

  CUTLASS_DEVICE explicit MoeGatherShrinkMma(Params const& params) : p(params) {}

  // Computes h of `tile` into smem.h. Every work-item of the work-group must call it (barriers).
  template <class SubGroup>
  CUTLASS_DEVICE void operator()(
      WorkTile const& tile, sycl::nd_item<3> const& item, SubGroup const& sgrp, int lane, int sg, SharedStorage& smem)
      const {
    using namespace cute;
    const int groups = tile.groups;
    const int k_split = kNumSubgroups / groups;
    const int thread_idx = static_cast<int>(item.get_local_linear_id());
    {
      const int rg = sg % groups;
      const int kh = sg / groups;
      const int my_ids = tile.row_group_ids(rg);
      const uint16_t* a_w = p.wa[tile.slice] + tile.lora_id * p.wa_sl + tile.expert * p.wa_se;
      TiledMma mma{};
      auto thr_mma = mma.get_slice(lane);
      auto B = make_tensor(
          make_gmem_ptr(reinterpret_cast<const Element*>(a_w)),
          make_layout(make_shape(p.R, p.K), make_stride(p.wa_ld, _1{})));
      auto cB = make_identity_tensor(B.shape());
      auto gB = local_tile(cB, select<1, 2>(mma.tile_mnk()), make_coord(0, _));  // (RT, BK, k)
      auto tSrB = thr_mma.partition_sg_fragment_B(gB(_, _, 0));
      auto tSrA = thr_mma.partition_sg_fragment_A(make_identity_tensor(make_shape(Int<BM>{}, Int<BK>{})));
      auto accum = partition_fragment_C(mma, Shape<Int<BM>, Int<RT>>{});
      clear(accum);

      if (rg < tile.busy) {
        // Padding rows read x row 0 (always present); their results are never stored.
        const uint16_t* arow[BM];
        CUTE_UNROLL
        for (int i = 0; i < BM; ++i) {
          const int r = sycl::select_from_group(sgrp, my_ids, i);
          arow[i] = p.x + static_cast<int64_t>(r < p.num_valid ? r / p.x_div : 0) * p.x_ld;
        }
        auto load_a = [&](int c) {
          const int k0 = c * BK;
          if (p.x_rows_aligned && k0 + BK <= p.K) {
            CUTE_UNROLL
            for (int i = 0; i < BM; ++i) {
              const auto v = sg_block_read<BK / 16>(arow[i] + k0);
              CUTE_UNROLL
              for (int s = 0; s < BK / 16; ++s) {
                tSrA(s * BM + i) = Element::bitcast(v[s]);
              }
            }
          } else {
            CUTE_UNROLL
            for (int s = 0; s < BK / 16; ++s) {
              const int k = k0 + s * 16 + lane;
              CUTE_UNROLL
              for (int i = 0; i < BM; ++i) {
                tSrA(s * BM + i) = Element::bitcast(k < p.K ? arow[i][k] : uint16_t(0));
              }
            }
          }
        };

        const int k_tiles = (p.K + BK - 1) / BK;
        if constexpr (BLK_A) {
          auto tiled_copy_b = make_block_2d_copy_B(mma, B);
          auto thr_copy_b = tiled_copy_b.get_slice(lane);
          auto tBgB = thr_copy_b.partition_S(gB);
          auto tBrB = thr_copy_b.partition_sg_fragment_D(gB(_, _, 0));
          auto prefetch_a = make_block_2d_prefetch(tiled_copy_b);
          auto pAgB = prefetch_a.get_slice(lane).partition_S(gB);
          CUTE_UNROLL
          for (int st = 0; st < Stages; ++st) {
            const int c = kh + st * k_split;
            if (c < k_tiles) prefetch(prefetch_a, pAgB(_, _, _, c));
          }
          for (int c = kh; c < k_tiles; c += k_split) {
            const int cp = c + Stages * k_split;
            if (cp < k_tiles) prefetch(prefetch_a, pAgB(_, _, _, cp));
            copy(tiled_copy_b, tBgB(_, _, _, c), tBrB);
            load_a(c);
            reorder(tBrB, tSrB);
            cute::gemm(mma, tSrA, tSrB, accum);
          }
        } else {
          auto tCcB = thr_mma.partition_B(gB(_, _, 0));
          for (int c = kh; c < k_tiles; c += k_split) {
            const int k0 = c * BK;
            CUTE_UNROLL
            for (int i = 0; i < size(tCcB); ++i) {
              const int n = get<0>(tCcB(i)), k = get<1>(tCcB(i)) + k0;
              tSrB(i) = Element::bitcast(n < p.R && k < p.K ? a_w[static_cast<int64_t>(n) * p.wa_ld + k] : uint16_t(0));
            }
            load_a(c);
            cute::gemm(mma, tSrA, tSrB, accum);
          }
        }
      }

      // accum element idx is (row idx % 16, column (idx / 16) * 16 + lane).
      float* mine = smem.partials + sg * (BM * RT);
      CUTE_UNROLL
      for (int i = 0; i < size(accum); ++i) {
        mine[i * kSubgroupSize + lane] = accum(i);
      }
    }
    sycl::group_barrier(item.get_group());
    // h[row, col] = sum over the k-split of the partials of the row's group.
    for (int e = thread_idx; e < groups * BM * RT; e += kThreads) {
      const int rg = e / (BM * RT);
      const int w = e % (BM * RT);
      float s = 0.f;
      for (int kh = 0; kh < k_split; ++kh) {
        s += smem.partials[(kh * groups + rg) * (BM * RT) + w];
      }
      const int idx = w / kSubgroupSize;
      const int row = rg * BM + idx % BM;
      const int col = (idx / BM) * kSubgroupSize + w % kSubgroupSize;
      smem.h[row * RT + col] = Element(s).raw();  // rounded like Triton's a_intermediate_cache1
    }
    sycl::group_barrier(item.get_group());
  }
};

}  // namespace cutlass::lora::collective
