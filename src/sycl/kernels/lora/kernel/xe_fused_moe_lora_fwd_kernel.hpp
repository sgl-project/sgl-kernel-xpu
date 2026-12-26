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
  \brief Fused MoE LoRA forward kernel: the per-expert LoRA delta of an MoE projection, added in
         place into the MoE runner's route-major buffer. Drop-in for sglang's Triton
         fused_moe_lora (python/sglang/kernels/ops/lora/moe/fused_moe_lora_kernel.py).

  For every route p = token * top_k + k listed in sorted_token_ids[l] (adapter l, expert
  e = expert_ids[l, block]) and every slice s:

      h   = Element( A_s[l, e] @ x[p / x_div] )        shrink, fp32 accumulate   (r)
      d   = Element( (B_s[l, e] @ h) [* w[p]] )         expand, fp32 accumulate   (N)
      out[p, offset + s*N : offset + (s+1)*N] = Element( float(out) + float(d) )

  The two roundings to the output dtype are where the Triton kernel rounds, so both produce the
  same numbers up to the fp32 accumulation order. Triton runs this as two grouped-GEMM launches
  with h in global memory; here one work-group of 8 sub-groups x 16 lanes does the gather,
  shrink, expand and in-place add of one 64-row alignment block, one slice and one N-chunk, with
  h kept in SLM, so the block's LoRA weights are read once and there is one launch.

  Composition (the CUTLASS collective -> kernel layering, built on CuTe):
    TileScheduler      MoeBlockTileScheduler       grid, skip rules, busy row groups
    Shrink mainloop    MoeGatherShrinkMma          h = x[rows] @ A^T, split-K, h -> SLM
    Expand mainloop    MoeExpandMma                d = h @ B^T per 16 x 128 sub-group tile
    Epilogue           MoeRouteScatterAddEpilogue  out[route rows] += d [* w]
*/

#pragma once

#include <sycl/sycl.hpp>

#include "cutlass/cutlass.h"

namespace cutlass::lora::kernel {

template <class TileScheduler_, class ShrinkMainloop_, class ExpandMainloop_, class Epilogue_>
struct XeFusedMoeLoraFwd {
  using TileScheduler = TileScheduler_;
  using ShrinkMainloop = ShrinkMainloop_;
  using ExpandMainloop = ExpandMainloop_;
  using Epilogue = Epilogue_;
  using Element = typename ShrinkMainloop::Element;
  static constexpr int RT = ShrinkMainloop::RT;
  static constexpr int BM = TileScheduler::BM;
  static constexpr int kSubgroupSize = TileScheduler::kSubgroupSize;
  static constexpr int kThreads = TileScheduler::kThreads;
  static_assert(ExpandMainloop::RT == RT, "shrink and expand use the same rank tile");
  static_assert(Epilogue::SG_N == ExpandMainloop::SG_N, "the epilogue consumes the expand tile");

  struct Arguments {
    typename TileScheduler::Arguments scheduler;
    typename ShrinkMainloop::Arguments shrink;
    typename ExpandMainloop::Arguments expand;
    typename Epilogue::Arguments epilogue;
  };
  using Params = Arguments;

  struct SharedStorage {
    typename ShrinkMainloop::SharedStorage shrink;  // split-K partials and h
  };
  static constexpr int SharedStorageSize = sizeof(SharedStorage);

  static Params to_underlying_arguments(Arguments const& args) {
    return args;
  }

  static bool can_implement(Arguments const& args) {
    const auto& s = args.scheduler;
    return args.shrink.R >= 1 && args.shrink.R <= RT && args.expand.R == args.shrink.R && s.num_slices >= 1 &&
           s.num_slices <= 2 && s.num_blocks >= 1 && s.n_split >= 1 && s.n_chunk % TileScheduler::kChunkN == 0 &&
           args.shrink.x_div >= 1;
  }

  static sycl::range<3> get_grid_shape(Params const& params) {
    return TileScheduler::get_grid_shape(params.scheduler);
  }

  static sycl::range<3> get_block_shape() {
    return TileScheduler::get_block_shape();
  }

  CUTLASS_DEVICE void operator()(Params const& params, sycl::nd_item<3> const& item, char* smem_buf) const {
    SharedStorage& smem = *reinterpret_cast<SharedStorage*>(smem_buf);
    auto sgrp = item.get_sub_group();
    const int thread_idx = static_cast<int>(item.get_local_linear_id());
    const int lane = thread_idx % kSubgroupSize;
    const int sg = thread_idx / kSubgroupSize;

    const auto tile = TileScheduler::get_work_tile(params.scheduler, item, sgrp, lane);
    if (!tile.valid) {
      return;  // work-group uniform, before any barrier
    }

    ShrinkMainloop shrink(params.shrink);
    shrink(tile, item, sgrp, lane, sg, smem.shrink);

    // Expand + epilogue: sub-group sg takes row group sg % groups, column group sg / groups.
    const int rg = sg % tile.groups;
    const int cg = sg / tile.groups;
    if (rg >= tile.busy) {
      return;  // a padding row group (busy == 3 with the 4-group layout); no barrier follows
    }
    const Epilogue epilogue(params.epilogue, tile, tile.row_group_ids(rg), sgrp, lane);
    ExpandMainloop expand(params.expand);
    expand(tile, smem.shrink.h + rg * BM * RT, cg, lane, epilogue);
  }
};

}  // namespace cutlass::lora::kernel
