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
  \brief Expand mainloop of the fused MoE LoRA kernel: d[16 rows, 128 columns] = h @ B[l, e]^T per
         N step, for one sub-group of the work-group, handed to the epilogue tile by tile.

    * MMA    : XE_DPAS_TT, one sub-group per TiledMma copy (BM x SG_N x 16 = 16 x 128 x 16);
               K is the rank tile, so a tile takes RT / 16 DPAS steps.
    * layout : sub-group sg takes row group rg = sg % G and 128-column group cg = sg / G of every
               N step (128 * 8 / G columns), so each B [N, r] tile is fetched once per
               work-group (the sub-groups of a column group share it through L1).
    * A (h)  : the row group's 16 x RT slice of h in SLM. cute's A fragment element i is
               (row i, column 16 c + lane); for RT <= 64 h is hoisted into registers across the
               N loop.
    * B      : the adapter's [N, r] matrix as a cute tensor, the step's first column entered as
               a coordinate offset (domain_offset) so the surface base stays 64-byte aligned.
               BLK_B = true  : make_block_2d_copy_B + reorder.
               BLK_B = false : weights a 2D block load cannot read; per-element loads.
*/

#pragma once

#include <cstdint>
#include <cute/tensor.hpp>
#include <sycl/sycl.hpp>

#include "cutlass/cutlass.h"
#include "sycl/kernels/lora/collective/xe_moe_block_tile_scheduler.hpp"

namespace cutlass::lora::collective {

template <class Element_, int RT_, bool BLK_B_>
struct MoeExpandMma {
  using Element = Element_;
  using Scheduler = MoeBlockTileScheduler;
  using WorkTile = typename Scheduler::WorkTile;
  static constexpr int RT = RT_;
  static constexpr bool BLK_B = BLK_B_;
  static constexpr int BM = Scheduler::BM;
  static constexpr int SG_N = 128;  // columns per sub-group and N step
  static constexpr int KS = RT / 16;
  static constexpr bool kHoistH = RT <= 64;  // h fits in registers next to the accumulator
  static_assert(SG_N * Scheduler::kNumSubgroups == Scheduler::kChunkN, "an N chunk is one step of all sub-groups");

  using TiledMma = typename cute::TiledMMAHelper<
      cute::MMA_Atom<cute::XE_DPAS_TT<8, float, Element>>,
      cute::Layout<cute::Shape<cute::Int<BM>, cute::Int<SG_N>, cute::_16>>,
      cute::Layout<cute::Shape<cute::_1, cute::_1, cute::_1>>>::TiledMMA;

  struct Arguments {
    // LoRA B of slice s, adapter l, expert e: [N, r] at wb[s] + l * wb_sl + e * wb_se, row
    // stride wb_ld.
    const uint16_t* wb[2];
    int64_t wb_sl, wb_se, wb_ld;
    int N, R;
  };
  using Params = Arguments;

  Params const& p;

  CUTLASS_DEVICE explicit MoeExpandMma(Params const& params) : p(params) {}

  // Sub-group (rg, cg) of `tile`: for every N step of the chunk computes its 16 x 128 tile from
  // h_rows (the row group's [16, RT] slice of h in SLM) and calls epilogue(accum, nb).
  template <class Epilogue>
  CUTLASS_DEVICE void
  operator()(WorkTile const& tile, const uint16_t* h_rows, int cg, int lane, Epilogue const& epilogue) const {
    using namespace cute;
    const int step = SG_N * (Scheduler::kNumSubgroups / tile.groups);
    const uint16_t* b_w = p.wb[tile.slice] + tile.lora_id * p.wb_sl + tile.expert * p.wb_se;
    auto Bt = make_tensor(
        make_gmem_ptr(reinterpret_cast<const Element*>(b_w)),
        make_layout(make_shape(p.N, p.R), make_stride(p.wb_ld, _1{})));

    TiledMma mma{};
    auto thr_mma = mma.get_slice(lane);
    auto tSrA = thr_mma.partition_sg_fragment_A(make_identity_tensor(make_shape(Int<BM>{}, _16{})));
    // A fragment element i is (row i, column 16 c + lane).
    Element hreg[kHoistH ? KS * BM : 1];
    if constexpr (kHoistH) {
      CUTE_UNROLL
      for (int c = 0; c < KS; ++c) {
        CUTE_UNROLL
        for (int i = 0; i < BM; ++i) {
          hreg[c * BM + i] = Element::bitcast(h_rows[i * RT + c * 16 + lane]);
        }
      }
    }
    auto load_h = [&](int c) {
      CUTE_UNROLL
      for (int i = 0; i < BM; ++i) {
        if constexpr (kHoistH) {
          tSrA(i) = hreg[c * BM + i];
        } else {
          tSrA(i) = Element::bitcast(h_rows[i * RT + c * 16 + lane]);
        }
      }
    };

    for (int nb = tile.n_lo + cg * SG_N; nb < tile.n_hi; nb += step) {
      auto cB = domain_offset(make_coord(nb, 0), make_identity_tensor(Bt.shape()));
      auto gB = local_tile(cB, select<1, 2>(mma.tile_mnk()), make_coord(0, _));  // (128, 16, k)
      auto tSrB = thr_mma.partition_sg_fragment_B(gB(_, _, 0));
      auto accum = partition_fragment_C(mma, Shape<Int<BM>, Int<SG_N>>{});
      clear(accum);
      if constexpr (BLK_B) {
        auto tiled_copy_b = make_block_2d_copy_B(mma, Bt);
        auto thr_copy_b = tiled_copy_b.get_slice(lane);
        auto tBgB = thr_copy_b.partition_S(gB);
        auto tBrB = thr_copy_b.partition_sg_fragment_D(gB(_, _, 0));
        CUTE_UNROLL
        for (int c = 0; c < KS; ++c) {
          copy(tiled_copy_b, tBgB(_, _, _, c), tBrB);
          load_h(c);
          reorder(tBrB, tSrB);
          cute::gemm(mma, tSrA, tSrB, accum);
        }
      } else {
        auto tCcB = thr_mma.partition_B(gB(_, _, 0));
        CUTE_UNROLL
        for (int c = 0; c < KS; ++c) {
          CUTE_UNROLL
          for (int i = 0; i < size(tCcB); ++i) {
            const int n = get<0>(tCcB(i)), k = get<1>(tCcB(i)) + c * 16;
            tSrB(i) = Element::bitcast(n < p.N && k < p.R ? b_w[static_cast<int64_t>(n) * p.wb_ld + k] : uint16_t(0));
          }
          load_h(c);
          cute::gemm(mma, tSrA, tSrB, accum);
        }
      }
      epilogue(accum, nb);
    }
  }
};

}  // namespace cutlass::lora::collective
