/* Copyright 2026 SGLang Team. All Rights Reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * One work-group tile of the GGUF grouped GEMM: D[M, N] = A[M, K] * B[N, K]^T with
 * B a prepared GGUF weight (sycl/kernels/gguf/gguf_formats.hpp).
 *
 * The tile machinery -- work-group and subgroup tiling, 2D block copies and
 * prefetches, the padded-M dpas skip, the padded-N subgroup skip, the split
 * barrier and the epilogue -- follows the W4A16 kernel (w4a16/gemm_xe2.hpp,
 * imported from fmha-cri and kept byte-identical, hence the separate copy here);
 * the B decode and the k-loop are the GGUF formats' own:
 *
 *   K-quants (Q4_K, Q5_K, Q6_K): B is the uint4 low nibbles. What a K-quant adds
 *     changes per 256-value block, so it is loaded once per block and the k-loop
 *     runs as blocks of eight 32-value tiles with that state invariant inside
 *     (see kquant_decode.hpp).
 *   Q8_0: B is the int8 codes, one fp16 scale per 32 values gathered per tile.
 */
#pragma once

#include "../w4a16/gemm_xe2.hpp"
#include "kquant_decode.hpp"

namespace moe_w4a16::gguf_grouped {

template <
    class GmemTiledCopyA,
    class GmemTiledCopyB,
    class GmemTiledCopyC,
    int PrefetchDist,
    bool MainloopBarrier,
    bool SkipPaddedN,
    class Format,
    class ATensor,
    class BTensor,
    class DTensor,
    class TiledMMA>
CUTE_DEVICE void gemm(
    ATensor const& A,  // (M,K)
    BTensor const& B,  // (N,K)
    ::gguf::Planes const& planes,
    DTensor& C,  // (M,N)
    Coord<int, int, cute::Underscore, int> blk_coord,
    TiledMMA const& mma) {
  using TA = typename ATensor::element_type;
  using TB = typename BTensor::element_type;
  static constexpr bool kKQuant = Format::kKQuant;
  static_assert(
      kKQuant ? std::is_same_v<TB, uint4_t> : std::is_same_v<TB, int8_t>,
      "B is a K-quant's uint4 low nibbles or Q8_0's int8 codes");
  static constexpr int group_size = 32;  // Q8_0's scale group, a K-quant's tile
  static constexpr int sg_local_range = 16;
  auto item = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
  auto wg_m = get<0>(blk_coord);
  auto wg_n = get<1>(blk_coord);
  int local_id = item.get_local_linear_id();

  Tensor cA = make_identity_tensor(A.shape());
  Tensor cB = make_identity_tensor(B.shape());
  Tensor cC = make_identity_tensor(C.shape());

  auto wg_tile = mma.tile_mnk();
  auto wg_coord = make_coord(wg_m, wg_n, 0);

  Tensor gA = local_tile(cA, select<0, 2>(wg_tile), make_coord(wg_m, _));  // (BLK_M,BLK_K,k)
  Tensor gB = local_tile(cB, select<1, 2>(wg_tile), make_coord(wg_n, _));  // (BLK_N,BLK_K,k)
  Tensor gC = local_tile(cC, wg_tile, wg_coord, Step<_1, _1, X>{});        // (BLK_M,BLK_N)

  auto copy_a = get_block_2d_copy_A<GmemTiledCopyA>(mma, A);
  auto copy_b = get_block_2d_copy_B<GmemTiledCopyB>(mma, B);
  auto copy_c = moe_xe20::make_moe_block_2d_copy_D<GmemTiledCopyC>(mma, C);

  auto thr_mma = mma.get_slice(local_id);
  auto thr_copy_a = copy_a.get_slice(local_id);
  auto thr_copy_b = copy_b.get_slice(local_id);
  auto thr_copy_c = copy_c.get_slice(local_id);

  auto tCrA = thr_mma.partition_sg_fragment_A(gA(_, _, 0));
  auto tCrB = thr_mma.partition_sg_fragment_B(gB(_, _, 0));

  auto tArA = thr_copy_a.partition_sg_fragment_D(gA(_, _, 0));
  auto tBrB = thr_copy_b.partition_sg_fragment_D(gB(_, _, 0));

  Tensor tAgA = thr_copy_a.partition_S(gA);
  Tensor tBgB = thr_copy_b.partition_S(gB);

  auto tCrC = thr_mma.partition_sg_fragment_C(gC);
  auto tCrC_out = thr_copy_c.partition_sg_fragment_S(gC);
  auto tCgC = thr_copy_c.partition_D(gC);

  auto prefetch_a = make_block_2d_prefetch(copy_a);
  auto prefetch_b = make_block_2d_prefetch(copy_b);

  auto thr_prefetch_A = prefetch_a.get_slice(local_id);
  auto thr_prefetch_B = prefetch_b.get_slice(local_id);

  auto pAgA = thr_prefetch_A.partition_S(gA);
  auto pBgB = thr_prefetch_B.partition_S(gB);

  // A plain const int in this position, as in the W4A16 kernel: the mainloop's
  // IGC schedule is sensitive to the shape of the prologue.
  static_assert(PrefetchDist > 0, "prefetch distance must be positive");
  const int prefetch_dist = PrefetchDist;

  constexpr SPIRVScope barrier_scope = ScopeWorkgroup;

  int k_tile_count = ceil_div(shape<1>(A), get<2>(wg_tile));
  int k_tile_prefetch = 0;

  static constexpr auto ATOM_M = get<1>(typename TiledMMA::ThrLayoutVMNK{}.shape());
  static constexpr auto ATOM_N = get<2>(typename TiledMMA::ThrLayoutVMNK{}.shape());

  static constexpr auto tile_m = get<0>(wg_tile);
  static constexpr auto tile_n = get<1>(wg_tile);
  static constexpr auto tile_k = get<2>(wg_tile);
  static_assert(tile_k == group_size, "one 32-value group per K tile");

  static constexpr auto SG_M = tile_m / ATOM_M;
  static constexpr auto SG_N = tile_n / ATOM_N;

  static constexpr auto thr_N = get<1>(tCrB.shape());
  static constexpr auto channel_num = get<0>(get<0>(tCrB.shape()));
  auto n_tile_start = wg_n * tile_n;

  auto sg_local_n_coord = cutlass::get_sub_group_id() % ATOM_N;
  int sg_local_id = cutlass::get_sub_group_local_id();
  int n_sg_start = sg_local_n_coord * SG_N;
  int group_num = get<1>(A.shape()) / group_size;
  int x_idx = sg_local_id / channel_num;

  // Each (n, channel) slot's B column, for the planes. The N direction is tiled
  // to a BLK_N multiple, so the last tile of an expert whose N is not a multiple
  // holds columns that do not exist: they read the expert's last real column
  // and are not stored, the D copy being bounds-checked. The bound is D's N, not
  // B's row count, which the grouped GEMM may extend into the next expert.
  const int col_bound = size<1>(C.shape()) - 1;
  int cols[thr_N * channel_num];
  CUTLASS_PRAGMA_UNROLL
  for (int n = 0; n < thr_N; ++n) {
    CUTLASS_PRAGMA_UNROLL
    for (int c = 0; c < channel_num; ++c) {
      const int col = n_tile_start + n_sg_start + n * sg_local_range + x_idx + c * (sg_local_range / channel_num);
      cols[n * channel_num + c] = cute::min(col, col_bound);
    }
  }

  clear(tCrC);

  // The padded-M dpas skip and padded-N subgroup skip of the W4A16 kernel; see
  // there for when each pays.
  static constexpr int kMBlocks = size<1>(tCrA.shape());
  static constexpr int kMBlockRows = SG_M / kMBlocks;
  static_assert(kMBlocks * kMBlockRows == SG_M, "the M mode of the A fragment must tile SG_M");
  static constexpr bool kSkipPaddedM = ATOM_M == 1 && kMBlocks > 1;
  const int sg_m_row0 = (cutlass::get_sub_group_id() / ATOM_N) * SG_M;
  const int sg_m_blocks = cute::max(
      0, cute::min(kMBlocks, ceil_div(int(size<0>(C.shape())) - int(wg_m) * int(tile_m) - sg_m_row0, kMBlockRows)));

  static constexpr bool kSkipPaddedN = SkipPaddedN;
  const bool sg_alive = !kSkipPaddedN || n_tile_start + n_sg_start < int(size<1>(C.shape()));

  // A split barrier is only legal if every subgroup reaches it, which the N skip
  // breaks.
  static constexpr bool kMainloopBarrier = MainloopBarrier && !kSkipPaddedN;

  if (!sg_alive) {
    return;
  }

  // One k-tile: load A and B, pick the tile's scales, prefetch, decode B (the
  // order of the W4A16 kernel), multiply.
  auto mainloop_tile = [&](int k_tile, auto&& pick_scales, auto&& decode_b) {
    if constexpr (kMainloopBarrier) {
      barrier_arrive(barrier_scope);
    }

    copy(copy_a, tAgA(_, _, _, k_tile), tArA);
    copy(copy_b, tBgB(_, _, _, k_tile), tBrB);
    pick_scales();

    if (k_tile_prefetch < k_tile_count) {
      prefetch(prefetch_a, pAgA(_, _, _, k_tile_prefetch));
      prefetch(prefetch_b, pBgB(_, _, _, k_tile_prefetch));
    }
    ++k_tile_prefetch;

    reorder(tArA, tCrA);
    decode_b();  // tBrB -> tCrB

    if constexpr (kSkipPaddedM) {
      if (sg_m_blocks == kMBlocks) {
        cute::gemm(mma, tCrA, tCrB, tCrC);
      } else {
        // One gemm over the whole valid block range, picked by an equality test
        // on a subgroup-uniform count (see the W4A16 kernel).
        for_each(make_int_sequence<kMBlocks - 1>{}, [&](auto mb) {
          constexpr int blocks = decltype(mb)::value + 1;
          if (sg_m_blocks == blocks) {
            cute::gemm(mma, m_block_view<0, blocks>(tCrA), tCrB, m_block_view<0, blocks>(tCrC));
          }
        });
      }
    } else {
      cute::gemm(mma, tCrA, tCrB, tCrC);
    }

    if constexpr (kMainloopBarrier) {
      barrier_wait(barrier_scope);
    }
  };

  CUTE_UNROLL
  for (; k_tile_prefetch < prefetch_dist; k_tile_prefetch++) {
    prefetch(prefetch_a, pAgA(_, _, _, k_tile_prefetch));
    prefetch(prefetch_b, pBgB(_, _, _, k_tile_prefetch));
  }

  if constexpr (kKQuant) {
    static_assert(
        thr_N == 1 && channel_num == 2 && tCrB.size() == 32,
        "the K-quant decode covers one 16-column n-block of two channels");
    // K is a multiple of the 256-value block (eight K tiles); the host checks it.
    const Decoder<Format, TA> decoder(planes, cols, group_num / 8, sg_local_id & 1);
    const int last_block = (k_tile_count - 1) / 8;
    // How far ahead the block state is L1-prefetched: eight short small-M tiles do
    // not cover a memory round trip, while at large M the A tiles fill L1 and evict
    // what was fetched that early.
    constexpr int kBlockPrefetch = tile_m <= 32 ? 2 : 1;
    // fp16 decode steps as SIMD16 halves: faster for Q5_K and Q6_K on the M = 8
    // tile, slower everywhere else (see kquant_decode.hpp).
    constexpr bool kSimd16 = tile_m == 8 && Format::kFormat != ::gguf::Format::kQ4K;
    CUTLASS_PRAGMA_UNROLL
    for (int ahead = 1; ahead < kBlockPrefetch; ++ahead) {
      decoder.prefetch(cute::min(ahead, last_block));
    }
    for (int k_block = 0; k_block < k_tile_count; k_block += 8) {
      const auto block = decoder.load(k_block / 8);
      decoder.prefetch(cute::min(k_block / 8 + kBlockPrefetch, last_block));
      // Unrolled, so each tile's group is a compile-time constant: picking its
      // scales and high bits from the block state folds to register selects, and
      // consecutive tiles overlap.
      for_each(make_int_sequence<8>{}, [&](auto group) {
        typename Decoder<Format, TA>::Tile tile;
        mainloop_tile(
            k_block + decltype(group)::value,
            [&] { tile = decoder.template tile<decltype(group)::value>(block); },
            [&] { decoder.template reorder<kSimd16>(tBrB, tCrB, tile); });
      });
    }
  } else {
    // Q8_0: w = code * scale, one fp16 scale per 32 values. Each slot carries a
    // pointer to its column's scales and advances it by one group per tile.
    using scaleStoreType = conditional_t<is_same_v<TA, half_t>, half_t, float>;
    scaleStoreType scales[thr_N * channel_num];
    const half_t* scale_ptr[thr_N * channel_num];
    CUTLASS_PRAGMA_UNROLL
    for (int slot = 0; slot < thr_N * channel_num; ++slot) {
      scale_ptr[slot] = reinterpret_cast<const half_t*>(planes.p0) + int64_t(cols[slot]) * group_num;
    }
    for (int k_tile = 0; k_tile < k_tile_count; k_tile++) {
      auto pick_scales = [&] {
        CUTLASS_PRAGMA_UNROLL
        for (int slot = 0; slot < thr_N * channel_num; ++slot) {
          scales[slot] = static_cast<scaleStoreType>(scale_ptr[slot][0]);
          ++scale_ptr[slot];
        }
      };
      mainloop_tile(k_tile, pick_scales, [&] {
        reorder(tBrB, tCrB);
        CUTLASS_PRAGMA_UNROLL
        for (int n = 0; n < thr_N; ++n) {
          CUTLASS_PRAGMA_UNROLL
          for (int c = 0; c < channel_num; ++c) {
            CUTLASS_PRAGMA_UNROLL
            for (int i = 0; i < tCrB.size() / thr_N / channel_num; ++i) {
              if constexpr (std::is_same_v<TA, half_t>) {
                tCrB(cute::tuple(c, _), n, _)[i] *= scales[n * channel_num + c];
              } else {
                tCrB(cute::tuple(c, _), n, _)[i] =
                    moe_xe20::apply_bf16_or_fp16_scale(tCrB(cute::tuple(c, _), n, _)[i], scales[n * channel_num + c]);
              }
            }
          }
        }
      });
    }
  }

  reorder(tCrC, tCrC_out);
  copy(copy_c, tCrC_out, tCgC);
}

}  // namespace moe_w4a16::gguf_grouped
