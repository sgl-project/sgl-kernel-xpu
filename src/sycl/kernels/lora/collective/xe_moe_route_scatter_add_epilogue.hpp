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
  \brief Epilogue of the fused MoE LoRA kernel: adds a sub-group's 16 x 128 expand tile into the
         route rows of the MoE runner's route-major output, in place.

      out[route row, nb + j] = Element( float(out) + float(Element(d * w[route])) )

  The two roundings to the output dtype are where sglang's Triton expand rounds (before its
  fp32 read-modify-write). Route (t, k) is row t * out_st + k * out_sk; each route appears once
  per adapter and slices own disjoint columns, so the in-place add needs no atomics.

  The C fragment element t * BM + i is (row i, column nb + 16 t + lane), so a sub-group row is
  NT = SG_N / 16 elements per lane: one sub-group block read and write per row when the tile
  is whole and the row 16-byte aligned, per-element otherwise. Rows are read-modified-written
  one at a time (reading several rows before writing any measured 12% slower on BMG).
*/

#pragma once

#include <cstdint>
#include <cute/tensor.hpp>
#include <sycl/sycl.hpp>

#include "cutlass/cutlass.h"
#include "sycl/kernels/lora/collective/xe_gather_scatter_copy.hpp"
#include "sycl/kernels/lora/collective/xe_moe_block_tile_scheduler.hpp"

namespace cutlass::lora::collective {

template <class Element_, int SG_N_>
struct MoeRouteScatterAddEpilogue {
  using Element = Element_;
  using Scheduler = MoeBlockTileScheduler;
  using WorkTile = typename Scheduler::WorkTile;
  static constexpr int BM = Scheduler::BM;
  static constexpr int SG_N = SG_N_;
  static constexpr int NT = SG_N / 16;

  struct Arguments {
    // Output (M, top_k, W): route (t, k) row at out + t * out_st + k * out_sk; slice s starts
    // at column s * N (the op's column offset already folded into out).
    uint16_t* out;
    int64_t out_st, out_sk;
    const float* topk_w;  // (M, top_k), read only when mul_routed_weight
    int64_t tw_st, tw_sk;
    int top_k;
    int num_valid;  // M * top_k
    int N;
    bool mul_routed_weight;
  };
  using Params = Arguments;

  // Per-row output pointers, routed weights and valid flags of the sub-group's row group.
  uint16_t* orow[BM];
  float wrow[BM];
  bool valid[BM];
  int n_hi;
  int lane;

  template <class SubGroup>
  CUTLASS_DEVICE
  MoeRouteScatterAddEpilogue(Params const& p, WorkTile const& tile, int row_ids, SubGroup const& sgrp, int lane_)
      : n_hi(tile.n_hi), lane(lane_) {
    CUTE_UNROLL
    for (int i = 0; i < BM; ++i) {
      const int r = sycl::select_from_group(sgrp, row_ids, i);
      valid[i] = r < p.num_valid;
      const int rv = valid[i] ? r : 0;
      const int t = rv / p.top_k, k = rv % p.top_k;
      orow[i] = p.out + t * p.out_st + k * p.out_sk + static_cast<int64_t>(tile.slice) * p.N;
      wrow[i] = p.mul_routed_weight ? p.topk_w[t * p.tw_st + k * p.tw_sk] : 1.f;
    }
  }

  template <class FragC>
  CUTLASS_DEVICE void operator()(FragC const& accum, int nb) const {
    const bool full_cols = nb + SG_N <= n_hi;
    CUTE_UNROLL
    for (int i = 0; i < BM; ++i) {
      if (!valid[i]) continue;
      uint16_t* dst = orow[i] + nb;
      if (full_cols && aligned16(dst)) {
        const auto prev = sg_block_read<NT>(dst);
        sycl::vec<uint16_t, NT> o;
        CUTE_UNROLL
        for (int t = 0; t < NT; ++t) {
          const float d = float(Element(accum(t * BM + i) * wrow[i]));
          o[t] = Element(float(Element::bitcast(prev[t])) + d).raw();
        }
        sg_block_write<NT>(dst, o);
      } else {
        CUTE_UNROLL
        for (int t = 0; t < NT; ++t) {
          if (nb + t * 16 + lane < n_hi) {
            const float d = float(Element(accum(t * BM + i) * wrow[i]));
            dst[t * 16 + lane] = Element(float(Element::bitcast(dst[t * 16 + lane])) + d).raw();
          }
        }
      }
    }
  }
};

}  // namespace cutlass::lora::collective
