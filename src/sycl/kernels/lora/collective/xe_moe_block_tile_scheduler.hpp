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
  \brief Tile scheduler of the fused MoE LoRA kernel: maps a work-group to one 64-row alignment
         block of sglang's moe_lora_align_block_size layout, one slice and one N-chunk.

  The rows of an (adapter, expert) group are listed in sorted_token_ids[l] in blocks of
  kBlockRows = 64 rows, each block tagged with its expert in expert_ids[l, block]. The grid is

      (lora_idx, slice * n_split + chunk, block)

  with every bound host-known (plan() below), so the host never reads the alignment tensors and
  never syncs. get_work_tile() applies the skip rules of sglang's Triton fused_moe_lora on the
  device -- lora_ids == -1, adapter_enabled == 0, blocks past num_tokens_post_padded,
  expert_ids == -1, padding-only blocks -- and returns an invalid tile for them (work-group
  uniform, before any barrier).

  Rows of a block form kRowGroups = 4 row groups of BM = 16. Each sub-group reads the 64 route
  ids (4 per lane) and votes which row groups hold routes, so every sub-group knows the number
  of busy row groups without a barrier; the collectives lay their sub-groups out over 1, 2 or 4
  row groups accordingly.
*/

#pragma once

#include <algorithm>
#include <cstdint>
#include <cute/config.hpp>
#include <sycl/sycl.hpp>

#include "cutlass/cutlass.h"

namespace cutlass::lora::collective {

struct MoeBlockTileScheduler {
  static constexpr int kBlockRows = 64;  // sglang's moe_lora_align_block_size block size
  static constexpr int kSubgroupSize = 16;
  static constexpr int kNumSubgroups = 8;
  static constexpr int kThreads = kSubgroupSize * kNumSubgroups;
  static constexpr int BM = 16;  // rows per row group (one DPAS M tile)
  static constexpr int kRowGroups = kBlockRows / BM;
  static constexpr int kChunkN = 1024;  // N-chunk granularity: 8 sub-groups x 128 columns

  struct Arguments {
    const int32_t* sorted;  // sorted_token_ids (num_lora_rows, EM)
    int64_t sorted_ld;
    const int32_t* expert_ids;  // (num_lora_rows, >= EM / kBlockRows)
    int64_t expert_ld;
    const int32_t* ntpp;          // num_tokens_post_padded (num_lora_rows,)
    const int32_t* lora_ids;      // (num_lora_ids,)
    const void* adapter_enabled;  // int32 or int64 per adapter
    bool adapter_enabled_i64;
    int num_lora_ids;
    int num_lora_rows;
    int num_slices;
    int num_valid;  // M * top_k: route ids >= num_valid are padding
    int N;
    // Filled by plan().
    int num_blocks = 0;
    int n_split = 1;
    int n_chunk = 0;  // columns per chunk, a multiple of kChunkN
  };
  using Params = Arguments;

  struct WorkTile {
    int lora_id;
    int expert;
    int slice;
    int n_lo, n_hi;       // the chunk's columns
    int ids[kRowGroups];  // ids[j]: route id of block row 16 j + lane
    int busy;             // last busy row group + 1
    int groups;           // row groups of the sub-group layout: 1, 2 or 4 (busy == 3 rounds up)
    bool valid;

    CUTLASS_DEVICE int row_group_ids(int rg) const {
      return rg == 0 ? ids[0] : rg == 1 ? ids[1] : rg == 2 ? ids[2] : ids[3];
    }
  };

  //
  // Host side: grid planning from host-known sizes only.
  //

  // Blocks to launch per adapter. num_tokens_post_padded is every route of the adapter plus at
  // most 63 padding rows per expert that has routes (at most min(routes, EM / 64) experts), and
  // at most EM. Blocks past the adapter's actual count exit at once.
  static int64_t block_bound(int64_t num_routes, int64_t EM) {
    const int64_t padded = std::min(
        EM,
        (num_routes + (kBlockRows - 1) * std::min(num_routes, EM / kBlockRows) + kBlockRows - 1) / kBlockRows *
            kBlockRows);
    return padded / kBlockRows;
  }

  // N-split: the n_split work-groups of one block each own a range of kChunkN-column chunks of
  // N and each recompute the block's shrink. Pick the split that minimizes
  //   max(throughput, latency) = max(busy * (3 * s * shrink + expand) / slots, shrink / 2 + expand / s),
  // where the recomputed shrinks cost machine throughput and the split shortens each
  // work-group's serial path. The weights were fitted to n_split sweeps on BMG and CRI (both
  // within ~2% of the per-case best). From host-known sizes only:
  //   busy  : busy blocks if the routes spread evenly over the (adapter, expert) groups, times slices;
  //   rows  : routes per busy block;
  //   shrink: x rows + A [r, K];  expand: B [N, r] + the output rows read and written.
  static int64_t choose_n_split(
      int64_t num_routes,
      int64_t num_experts,
      int64_t num_lora_ids,
      int64_t num_slices,
      int64_t K,
      int64_t N,
      int rank_tile,
      int64_t num_subslices) {
    constexpr int64_t kMaxSplit = 6;  // 7 chunks of 2048 columns measured slow on BMG
    const int64_t groups = std::max<int64_t>(1, std::min(num_routes, num_experts * num_lora_ids));
    const int64_t busy_per_slice = groups * ((num_routes + groups * kBlockRows - 1) / (groups * kBlockRows));
    const int64_t busy = busy_per_slice * num_slices;
    const double rows = std::clamp<double>(static_cast<double>(num_routes) / busy_per_slice, 1.0, kBlockRows);
    const double shrink_bytes = (rows + rank_tile) * K;
    const double expand_bytes = (rank_tile + 2.0 * rows) * N;
    const double slots = static_cast<double>(std::max<int64_t>(1, num_subslices) * 8);
    const int64_t n_wg_tiles = (N + kChunkN - 1) / kChunkN;
    int64_t n_split = 1;
    double best_cost = -1.0;
    for (int64_t s = 1; s <= std::min(n_wg_tiles, kMaxSplit); ++s) {
      const int64_t chunk = (n_wg_tiles + s - 1) / s;
      const int64_t split = (n_wg_tiles + chunk - 1) / chunk;  // the split the chunking realizes
      const double cost = std::max(
          busy * (3.0 * split * shrink_bytes + expand_bytes) / slots, 0.5 * shrink_bytes + expand_bytes / split);
      if (best_cost < 0.0 || cost < best_cost) {
        best_cost = cost;
        n_split = split;
      }
    }
    return n_split;
  }

  // Fills num_blocks / n_split / n_chunk of `args` (args.N and args.num_slices already set).
  static void plan(
      Arguments& args,
      int64_t num_routes,
      int64_t EM,
      int64_t num_experts,
      int64_t K,
      int rank_tile,
      int64_t num_subslices) {
    const int64_t N = args.N;
    const int64_t n_wg_tiles = (N + kChunkN - 1) / kChunkN;
    const int64_t n_split =
        choose_n_split(num_routes, num_experts, args.num_lora_ids, args.num_slices, K, N, rank_tile, num_subslices);
    const int64_t n_chunk = ((n_wg_tiles + n_split - 1) / n_split) * kChunkN;
    args.num_blocks = static_cast<int>(block_bound(num_routes, EM));
    args.n_chunk = static_cast<int>(n_chunk);
    args.n_split = static_cast<int>((N + n_chunk - 1) / n_chunk);
  }

  static sycl::range<3> get_grid_shape(Params const& p) {
    return sycl::range<3>(
        static_cast<size_t>(p.num_lora_ids),
        static_cast<size_t>(p.num_slices * p.n_split),
        static_cast<size_t>(p.num_blocks) * kThreads);
  }

  static sycl::range<3> get_block_shape() {
    return sycl::range<3>(1, 1, kThreads);
  }

  //
  // Device side.
  //

  CUTLASS_DEVICE static bool adapter_enabled(Params const& p, int lora_id) {
    return p.adapter_enabled_i64 ? static_cast<const int64_t*>(p.adapter_enabled)[lora_id] != 0
                                 : static_cast<const int32_t*>(p.adapter_enabled)[lora_id] != 0;
  }

  template <class SubGroup>
  CUTLASS_DEVICE static WorkTile
  get_work_tile(Params const& p, sycl::nd_item<3> const& item, SubGroup const& sgrp, int lane) {
    WorkTile t;
    t.valid = false;
    t.lora_id = p.lora_ids[item.get_group(0)];
    if (t.lora_id < 0 || t.lora_id >= p.num_lora_rows || !adapter_enabled(p, t.lora_id)) {
      return t;
    }
    t.slice = static_cast<int>(item.get_group(1)) / p.n_split;
    const int chunk = static_cast<int>(item.get_group(1)) % p.n_split;
    const int block = static_cast<int>(item.get_group(2));
    const int row_base = block * kBlockRows;
    if (row_base >= p.ntpp[t.lora_id]) {
      return t;
    }
    t.expert = p.expert_ids[t.lora_id * p.expert_ld + block];
    if (t.expert < 0) {
      return t;
    }
    t.n_lo = chunk * p.n_chunk;
    if (t.n_lo >= p.N) {
      return t;
    }
    t.n_hi = sycl::min(p.N, t.n_lo + p.n_chunk);

    // Route ids of the block: ids[j] is row 16 j + lane. Busy row groups by sub-group vote.
    const int32_t* block_ids = p.sorted + t.lora_id * p.sorted_ld + row_base;
    t.busy = 0;
    CUTE_UNROLL
    for (int j = 0; j < kRowGroups; ++j) {
      t.ids[j] = block_ids[j * BM + lane];
      if (sycl::any_of_group(sgrp, t.ids[j] < p.num_valid)) t.busy = j + 1;
    }
    if (t.busy == 0) {
      return t;  // padding-only block
    }
    t.groups = t.busy == 1 ? 1 : t.busy == 2 ? 2 : 4;
    t.valid = true;
    return t;
  }
};

}  // namespace cutlass::lora::collective
