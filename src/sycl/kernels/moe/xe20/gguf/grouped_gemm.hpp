/* Copyright 2026 SGLang Team. All Rights Reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * The GGUF grouped GEMM: for every expert e, D_e = A_e * B_e^T with B_e a prepared
 * GGUF weight. The persistent work-stealing tile scheduler and the tile-aligned
 * surface extension follow the W4A16 MoE kernel (w4a16/grouped_gemm_xe2.hpp,
 * imported from fmha-cri and kept byte-identical, hence the separate copy here);
 * each tile runs gemm (gemm.hpp).
 */
#pragma once

#include "../w4a16/grouped_gemm_xe2.hpp"
#include "gemm.hpp"

namespace moe_w4a16::gguf_grouped {

template <
    class GmemTiledCopyA,
    class GmemTiledCopyB,
    class GmemTiledCopyD,
    class Format,
    int StealChunk,
    int PrefetchDist,
    bool MainloopBarrier,
    bool RowExtend,
    bool SkipPaddedN,
    class TiledMMA,
    typename ElementA,
    typename ElementD>
CUTE_DEVICE void moe_gemm(
    const ElementA* Activations,   // [total_rows, K], row-major
    ::gguf::Planes const& planes,  // every expert's planes, [E, N, ..] each
    ElementD* Outputs,             // [total_rows, N]
    TiledMMA const& mma,
    // Rows of each expert, read on the device. Their running sum is clamped to
    // [0, total_rows], so a count that does not add up cannot reach past
    // Activations or Outputs.
    const int* rows_per_expert,
    // Rows of Activations and Outputs, which bound the A surface extension below.
    const int32_t total_rows,
    const int32_t num_experts,
    const int32_t gemm_n,
    const int32_t gemm_k,
    // The work-stealing counter, zero on entry.
    int32_t* atomic_buffer,
    const sycl::local_accessor<int32_t, 1>& slm_mem_const) {
  using ElementB = typename Format::ElementB;
  static constexpr bool kKQuant = Format::kKQuant;
  static constexpr int kValuesPerByte = kKQuant ? 2 : 1;

  auto item = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
  auto wg_tile = mma.tile_mnk();
  auto wg_tile_m = get<0>(wg_tile);
  auto wg_tile_n = get<1>(wg_tile);

  int group_id = item.get_group_linear_id();
  int gemm_n_pad = (gemm_n + wg_tile_n - 1) / wg_tile_n * wg_tile_n;
  int group_m_id = (group_id * wg_tile_n) / gemm_n_pad;
  int group_range = item.get_group_range(1);
  int local_id = item.get_local_linear_id();

  int pre_rows = 0;
  int pre_tiles = 0;
  // Tiles of the current steal still to run before the next atomic.
  static_assert(StealChunk >= 1, "work-stealing chunk must be positive");
  int steal_tiles_left = 0;

  int32_t* slm_mem = static_cast<int32_t*>(slm_mem_const.template get_multi_ptr<sycl::access::decorated::no>().get());

  for (int i = 0; i < num_experts; ++i) {
    const int gemm_m = sycl::clamp(rows_per_expert[i], 0, total_rows - pre_rows);
    int cumsum_rows_for_experts = pre_rows + gemm_m;
    int cumsum_tiles_for_experts = (gemm_m + wg_tile_m - 1) / wg_tile_m + pre_tiles;

    if (group_m_id >= cumsum_tiles_for_experts) {
      pre_rows = cumsum_rows_for_experts;
      pre_tiles = cumsum_tiles_for_experts;
      continue;
    }

    const int expert_id = i;
    const int64_t expert_values = static_cast<int64_t>(expert_id) * gemm_n * gemm_k;
    const ElementA* ptr_A_curr_batch = Activations + static_cast<int64_t>(pre_rows) * gemm_k;
    const ElementB* ptr_B_curr_batch =
        reinterpret_cast<const ElementB*>(planes.weights) + expert_values / kValuesPerByte;
    ElementD* ptr_D_curr_batch = Outputs + static_cast<int64_t>(pre_rows) * gemm_n;
    const uint8_t* const all_planes[3] = {planes.p0, planes.p1, planes.p2};
    const uint8_t* expert_planes[3];
    CUTLASS_PRAGMA_UNROLL
    for (int p = 0; p < 3; ++p) {
      expert_planes[p] =
          Format::kPlaneBlockBytes[p] ? all_planes[p] + expert_values * Format::kPlaneBlockBytes[p] / 256 : nullptr;
    }
    const ::gguf::Planes planes_curr_batch{
        reinterpret_cast<const uint8_t*>(ptr_B_curr_batch), expert_planes[0], expert_planes[1], expert_planes[2]};

    // A 2D-block load whose block crosses the surface's last row costs far more
    // than the rows it discards. Both surfaces are slices of a larger buffer --
    // the rows past an expert's A are the next expert's rows, the rows past its B
    // the next expert's weights -- so give each a tile-aligned height and let the
    // edge tiles read them; D keeps the true row and column counts. The last
    // expert has nothing after it, so it keeps its true height. (As in the W4A16
    // kernel.)
    int a_rows = gemm_m;
    int b_rows = gemm_n;
    if constexpr (RowExtend) {
      const int padded_m = (gemm_m + wg_tile_m - 1) / wg_tile_m * wg_tile_m;
      a_rows = cute::max(gemm_m, cute::min(padded_m, total_rows - pre_rows));
      if (expert_id + 1 < num_experts) {
        b_rows = gemm_n_pad;
      }
    }

    auto A_tensor = make_moe_tensor<ElementA, 'R'>(const_cast<ElementA*>(ptr_A_curr_batch), a_rows, gemm_k);
    auto B_tensor = [&]() {
      if constexpr (kKQuant) {
        return make_moe_tensor<uint4_t, 'R'>(
            reinterpret_cast<uint4_t*>(const_cast<ElementB*>(ptr_B_curr_batch)), b_rows, gemm_k);
      } else {
        return make_moe_tensor<int8_t, 'R'>(const_cast<ElementB*>(ptr_B_curr_batch), b_rows, gemm_k);
      }
    }();
    auto D_tensor = make_moe_tensor<ElementD, 'R'>(ptr_D_curr_batch, gemm_m, gemm_n);

    while (group_m_id < cumsum_tiles_for_experts) {
      int n_coord = (group_id * wg_tile_n) % gemm_n_pad / wg_tile_n;
      int m_coord = (group_m_id - pre_tiles);
      auto tile_coord = make_coord(m_coord, n_coord, _, 0);

      gemm<GmemTiledCopyA, GmemTiledCopyB, GmemTiledCopyD, PrefetchDist, MainloopBarrier, SkipPaddedN, Format>(
          A_tensor, B_tensor, planes_curr_batch, D_tensor, tile_coord, mma);

      // Work stealing in chunks of StealChunk tiles: one atomic per chunk, and a
      // chunk's tiles are consecutive in the tile order, so they share their A rows.
      if (steal_tiles_left > 0) {
        ++group_id;
        --steal_tiles_left;
      } else {
        if (local_id == 0) {
          slm_mem[0] = cutlass::atomicAdd(atomic_buffer, StealChunk);
        }
        item.barrier(sycl::access::fence_space::local_space);
        group_id = group_range + slm_mem[0];
        // Every subgroup reads the slot before the next steal overwrites it: with
        // SkipPaddedN or no mainloop barrier, gemm() has no work-group barrier.
        item.barrier(sycl::access::fence_space::local_space);
        steal_tiles_left = StealChunk - 1;
      }
      group_m_id = (group_id * wg_tile_n) / gemm_n_pad;
    }
    pre_rows = cumsum_rows_for_experts;
    pre_tiles = cumsum_tiles_for_experts;
  }
}

}  // namespace moe_w4a16::gguf_grouped
