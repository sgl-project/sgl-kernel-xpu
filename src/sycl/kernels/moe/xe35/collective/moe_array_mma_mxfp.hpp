/***************************************************************************************************
 * Copyright (c) 2025 - 2025 Codeplay Software Ltd. All rights reserved.
 * Copyright (C) 2025 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *
 * 1. Redistributions of source code must retain the above copyright notice,
 *this list of conditions and the following disclaimer.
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
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
 *ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
 *LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
 *CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
 *SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
 *INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
 *CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
 *ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
 *POSSIBILITY OF SUCH DAMAGE.
 *
 **************************************************************************************************/
#pragma once

#include "cute/algorithm/functional.hpp"
#include "cute/algorithm/gemm.hpp"
#include "cute/atom/mma_atom.hpp"
#include "cutlass/cutlass.h"
#include "cutlass/fp8_to_fp16.h"
#include "cutlass/gemm/dispatch_policy.hpp"
// cutlass v0.1.0_next (PR #671) refactored the monolithic
// xe_mma_blockscaled_mxfp.hpp into native/fallback/scale_traits headers.
// Including the native header pulls in the fallback + scale_traits headers and
// provides the CollectiveMma specializations for both the native (Int
// GroupSize) and fallback (tuple GroupSize) block-scaled mainloops.
#include "cutlass/gemm/collective/xe_mma_blockscaled_native.hpp"

namespace cute {

// make_block_2d_prefetch(tiled_copy) with dword-sized block messages where the
// tile width allows. CUTLASS sizes prefetch messages by the element (d8 for
// e2m1), and on CRI d8 block messages move about a quarter of the bytes per
// clock of d32 ones.
template <class CopyAtom, class LayoutCopy_TV, class ShapeTiler_MN>
CUTE_HOST_DEVICE auto make_block_2d_prefetch_d32(TiledCopy<CopyAtom, LayoutCopy_TV, ShapeTiler_MN> const& tiled_copy) {
  using TCopy = TiledCopy<CopyAtom, LayoutCopy_TV, ShapeTiler_MN>;
  using ValType = typename CopyAtom::ValType;
  constexpr int sg_count = int(typename TCopy::TiledNumThr{} / typename TCopy::AtomNumThr{});
  auto& traits = detail::as_block_2d_traits(tiled_copy);
  auto x_mode = traits.get_x_mode();
  auto y_mode = traits.get_y_mode();
  // Same tiling as make_block_2d_prefetch: whole cache lines along x.
  constexpr auto shape_x = get<decltype(x_mode)::value>(ShapeTiler_MN{});
  constexpr auto shape_y = get<decltype(y_mode)::value>(ShapeTiler_MN{});
  constexpr auto width = cute::gcd(shape_x, 512 / sizeof_bits_v<ValType>);
  constexpr int n_sg_x = cute::gcd(sg_count, ceil_div(shape_x, width));
  constexpr int n_sg_y = sg_count / n_sg_x;
  constexpr auto height = cute::min(32, ceil_div(shape_y, n_sg_y));
  constexpr int copy_bits = (width * sizeof_bits_v<ValType>) % 32 == 0 ? 32 : 8;
  using CopyOp = XE_PREFETCH_2D<copy_bits, height, width * sizeof_bits_v<ValType> / copy_bits>;
  return make_block_2d_prefetch<ValType, sg_count>(CopyOp{}, ShapeTiler_MN{}, traits.tiled_strides, x_mode, y_mode)
      .with(traits);
}

}  // namespace cute

/////////////////////////////////////////////////////////////////////////////////////////////////
namespace cutlass::gemm {

// PerTileFragments selects the mainloop variant that declares its copy/scale
// register fragments per K tile (see CollectiveMma::operator() below). It only
// pays off for 64x64 subgroup tiles; the default keeps the CUTLASS mainloop.
// LockstepEvery, SkipEmptyRows and DeferredStores are options of that variant
// (see there).
template <
    int Stages_,
    class KernelSchedule = KernelMoEArrayCooperative,
    bool PerTileFragments_ = false,
    int LockstepEvery_ = 0,
    bool SkipEmptyRows_ = false,
    int DeferredStores_ = 0>
struct MainloopMXFPXGroup {
  constexpr static int Stages = Stages_;
  constexpr static int SubgroupSize = 16;
  constexpr static bool PerTileFragments = PerTileFragments_;
  // Work-group barrier every LockstepEvery K tiles (0: none).
  constexpr static int LockstepEvery = LockstepEvery_;
  constexpr static bool SkipEmptyRows = SkipEmptyRows_;
  // Output block stores of the previous tile issued during the first
  // DeferredStores K tiles of this one (see the kernel and the epilogue).
  constexpr static int DeferredStores = DeferredStores_;
  using ArchTag = arch::IntelXe;
  using Schedule = KernelSchedule;
  using ClusterShape = Shape<_1, _1, _1>;
};

template <int Stages_, class KernelSchedule = KernelMoEArrayCooperative>
struct MainloopMXFPXGroupUnaligned {
  constexpr static int Stages = Stages_;
  constexpr static int SubgroupSize = 16;
  using ArchTag = arch::IntelXe;
  using Schedule = KernelSchedule;
  using ClusterShape = Shape<_1, _1, _1>;
};

}  // namespace cutlass::gemm

/////////////////////////////////////////////////////////////////////////////////////////////////

namespace cutlass::gemm::collective {

template <
    int Stages,
    class Schedule,
    bool PerTileFragments,
    int LockstepEvery,
    bool SkipEmptyRows,
    int DeferredStores,
    class TileShape_,
    class ElementPairA_,
    class StridePairA_,
    class ElementPairB_,
    class StridePairB_,
    class TiledMma_,
    class GmemTiledCopyPairA_,
    class SmemLayoutAtomA_,
    class SmemCopyAtomA_,
    class TransformA_,
    class GmemTiledCopyPairB_,
    class SmemLayoutAtomB_,
    class SmemCopyAtomB_,
    class TransformB_>
struct CollectiveMma<
    MainloopMXFPXGroup<Stages, Schedule, PerTileFragments, LockstepEvery, SkipEmptyRows, DeferredStores>,
    TileShape_,
    ElementPairA_,
    StridePairA_,
    ElementPairB_,
    StridePairB_,
    TiledMma_,
    GmemTiledCopyPairA_,
    SmemLayoutAtomA_,
    SmemCopyAtomA_,
    TransformA_,
    GmemTiledCopyPairB_,
    SmemLayoutAtomB_,
    SmemCopyAtomB_,
    TransformB_>
    : public CollectiveMma<
          MainloopIntelXeXMX16BlockScaled<Stages>,
          TileShape_,
          ElementPairA_,
          StridePairA_,
          ElementPairB_,
          StridePairB_,
          TiledMma_,
          GmemTiledCopyPairA_,
          SmemLayoutAtomA_,
          SmemCopyAtomA_,
          TransformA_,
          GmemTiledCopyPairB_,
          SmemLayoutAtomB_,
          SmemCopyAtomB_,
          TransformB_> {
 public:
  //
  // Type Aliases
  //
  using DispatchPolicy =
      MainloopMXFPXGroup<Stages, Schedule, PerTileFragments, LockstepEvery, SkipEmptyRows, DeferredStores>;
  using Base = CollectiveMma<
      MainloopIntelXeXMX16BlockScaled<Stages>,
      TileShape_,
      ElementPairA_,
      StridePairA_,
      ElementPairB_,
      StridePairB_,
      TiledMma_,
      GmemTiledCopyPairA_,
      SmemLayoutAtomA_,
      SmemCopyAtomA_,
      TransformA_,
      GmemTiledCopyPairB_,
      SmemLayoutAtomB_,
      SmemCopyAtomB_,
      TransformB_>;

  using BaseArguments = typename Base::Arguments;
  using BaseParams = typename Base::Params;

  using ElementA = typename Base::ElementA;
  using ElementB = typename Base::ElementB;
  using StrideA = remove_cvref_t<decltype(get<0>(StridePairA_{}))>;
  using StrideB = remove_cvref_t<decltype(get<0>(StridePairB_{}))>;
  using InternalStrideA = cute::remove_pointer_t<StrideA>;
  using InternalStrideB = cute::remove_pointer_t<StrideB>;

  using ElementScaleA = typename Base::ElementScaleA;
  using ElementScaleB = typename Base::ElementScaleB;
  using InternalStrideScaleA = typename Base::StrideScaleA;
  using InternalStrideScaleB = typename Base::StrideScaleB;
  using ElementSF = typename Base::ElementSF;

  using StrideScaleA = remove_cvref_t<decltype(get<1>(StridePairA_{}))>;
  using StrideScaleB = remove_cvref_t<decltype(get<1>(StridePairB_{}))>;

  using TensorMKL = decltype(make_tensor(
      make_gmem_ptr(static_cast<ElementA const*>(nullptr)), make_shape(0, 0, 0), InternalStrideA{}));  //(m, k)
  using TensorNKL = decltype(make_tensor(
      make_gmem_ptr(static_cast<ElementB const*>(nullptr)), make_shape(0, 0, 0), InternalStrideB{}));  //(n, k)
  using TensorScaleA = decltype(make_tensor(
      make_gmem_ptr(static_cast<ElementScaleA const*>(nullptr)),
      make_shape(0, 0, 0),
      InternalStrideScaleA{}));  //(m, scale_k)
  using TensorScaleB = decltype(make_tensor(
      make_gmem_ptr(static_cast<ElementScaleB const*>(nullptr)),
      make_shape(0, 0, 0),
      InternalStrideScaleB{}));  //(n, scale_k)

  using MainloopTensors = cute::tuple<TensorMKL, TensorNKL, TensorScaleA, TensorScaleB>;

  static constexpr auto GROUP_K = Base::GroupK;

  // Host side kernel arguments
  struct Arguments {
    ElementA const* ptr_A;
    ElementB const* ptr_B;
    ElementScaleA const* ptr_SA = nullptr;
    ElementScaleB const* ptr_SB = nullptr;
    // TODO: Current implementation only support group size = 32 and Set as
    // GROUP_K = 32
    int group_size = GROUP_K;
  };

  using Params = Arguments;

  //
  // Methods
  //

  CollectiveMma() = default;

  static constexpr Params to_underlying_arguments(Arguments const& args) {
    return Params{args};
  }

  template <typename ProblemShape_MNKL>
  CUTLASS_DEVICE static constexpr BaseArguments to_base_arguments(
      Arguments const& mainloop_params,
      int next_group,
      ProblemShape_MNKL const& problem_shape_mnkl,
      int64_t expert_first_token_offset,
      int64_t expert_first_scale_offset = 0) {
    const int32_t M = get<0>(problem_shape_mnkl);
    const int32_t N = get<1>(problem_shape_mnkl);
    const int32_t K = get<2>(problem_shape_mnkl);

    auto scale_k = cute::ceil_div(K, GROUP_K);
    // 2D block load of MXFP scales (cutlass PR #570) requires the scale-A
    // surface width to be a multiple of 4 elements. The caller pads the
    // per-expert M dimension of scale-A up to 4; here we use the padded M
    // (and the padded cumulative offset) for the scale-A stride and ptr.
    int32_t scale_M = (M + 3) & ~int32_t(3);
    if constexpr (cute::is_same_v<ElementA, cutlass::float_e4m3_t>) {
      ElementA const* ptr_A_curr_batch =
          static_cast<ElementA const*>(mainloop_params.ptr_A) + expert_first_token_offset * K;
      // B may be 8-bit (mxfp8 e4m3) or 4-bit packed (w4a8 e2m1); divide the
      // per-expert element offset by B's packing factor (2 for 4-bit).
      ElementB const* ptr_B_curr_batch =
          static_cast<ElementB const*>(mainloop_params.ptr_B) +
          static_cast<int64_t>(next_group) * N * K / (cute::is_same_v<ElementB, cutlass::float_e2m1_t> ? 2 : 1);
      ElementSF const* ptr_SFA_curr_batch =
          static_cast<ElementSF const*>(mainloop_params.ptr_SA) + expert_first_scale_offset * scale_k;
      ElementSF const* ptr_SFB_curr_batch =
          static_cast<ElementSF const*>(mainloop_params.ptr_SB) + static_cast<int64_t>(next_group) * N * scale_k;
      StrideA dA = cutlass::make_cute_packed_stride(InternalStrideA{}, {M, K, 1});
      StrideB dB = cutlass::make_cute_packed_stride(InternalStrideB{}, {N, K, 1});
      StrideScaleA dSA = cutlass::make_cute_packed_stride(InternalStrideScaleA{}, {scale_M, scale_k, 1});
      StrideScaleB dSB = cutlass::make_cute_packed_stride(InternalStrideScaleB{}, {N, scale_k, 1});

      return BaseArguments{
          ptr_A_curr_batch, dA, ptr_B_curr_batch, dB, ptr_SFA_curr_batch, dSA, ptr_SFB_curr_batch, dSB};
    } else if constexpr (cute::is_same_v<ElementA, cutlass::float_e2m1_t>) {
      ElementA const* ptr_A_curr_batch =
          static_cast<ElementA const*>(mainloop_params.ptr_A) + expert_first_token_offset * K / 2;
      ElementB const* ptr_B_curr_batch =
          static_cast<ElementB const*>(mainloop_params.ptr_B) + static_cast<int64_t>(next_group) * N * K / 2;
      ElementSF const* ptr_SFA_curr_batch =
          static_cast<ElementSF const*>(mainloop_params.ptr_SA) + expert_first_scale_offset * scale_k;
      ElementSF const* ptr_SFB_curr_batch =
          static_cast<ElementSF const*>(mainloop_params.ptr_SB) + static_cast<int64_t>(next_group) * N * scale_k;
      StrideA dA = cutlass::make_cute_packed_stride(InternalStrideA{}, {M, K, 1});
      StrideB dB = cutlass::make_cute_packed_stride(InternalStrideB{}, {N, K, 1});
      StrideScaleA dSA = cutlass::make_cute_packed_stride(InternalStrideScaleA{}, {scale_M, scale_k, 1});
      StrideScaleB dSB = cutlass::make_cute_packed_stride(InternalStrideScaleB{}, {N, scale_k, 1});

      return BaseArguments{
          ptr_A_curr_batch, dA, ptr_B_curr_batch, dB, ptr_SFA_curr_batch, dSA, ptr_SFB_curr_batch, dSB};
    }
  }

  // Mainloop with per-K-tile register fragments (PerTileFragments policies;
  // otherwise this forwards to the CUTLASS mainloop).
  //
  // Same load -> prefetch -> reorder -> bdpas structure as the CUTLASS
  // block-scaled mainloop, with two changes measured on the Muse TP4 prefill
  // shapes (random routing, 256 experts):
  //  * The copy and scale fragments are declared inside the K loop body. With
  //    the 64x64 subgroup tile (4x8 subgroups over 256x512) the base loop keeps
  //    them live across iterations and IGC materialises the e2m1 reorder as
  //    ~340 byte moves per K tile; per-iteration fragments fold it away and the
  //    same tile goes from 448 TF to 1086 TF.
  //  * Prefetches stop at the last K tile instead of running past the end of
  //    the expert's A/B surfaces.
  //  * Prefetches use dword block messages (make_block_2d_prefetch_d32).
  // LockstepEvery adds a work-group split barrier every LockstepEvery K
  // tiles (arrive after the loads are issued, wait before the loads of the
  // next synchronized tile). Without it the subgroups of the 256x512 tile
  // drift apart, stop sharing the A/B lines in L1 and fall into a slow mode
  // 1.5-3x slower (seen at random in the registered-op benchmark); with it the
  // tile is stable and also tolerates two prefetch stages, which thrashed L1
  // before. Every 4 K tiles is enough for that and cheaper at K=4096; every 8
  // drifts again.
  // SkipEmptyRows: see sg_active below.
  // Software pipelining was tried and rejected: loop-carried fragments make
  // IGC copy every load result (byte moves for e2m1 fragments, GRF moves even
  // for dword-typed ones), which costs more than the overlap gains; full
  // unrolling, ping-pong subgroup groups and 256-GRF/8-thread tiles were
  // slower as well.
  template <class FrgTensorD, class TensorA, class TensorB, class FrgTensorC, class KTileIterator, class BlkCoord>
  CUTLASS_DEVICE void operator()(
      FrgTensorD& accum,
      TensorA gA,
      TensorB gB,
      FrgTensorC const& src_accum,
      KTileIterator k_tile_iter,
      int k_tile_count,
      BlkCoord const& blk_coord,
      int const& K_start,
      int thread_idx,
      BaseParams const& mainloop) {
    (*this)(accum, gA, gB, src_accum, k_tile_iter, k_tile_count, blk_coord, K_start, thread_idx, mainloop, [](auto) {});
  }

  // `pending(Int<j>{})` is called once for each j < DeferredStores, in K tile
  // j after its loads are issued (or after the loop if there are fewer K
  // tiles), to interleave the previous tile's output stores with this tile's
  // loads.
  template <
      class FrgTensorD,
      class TensorA,
      class TensorB,
      class FrgTensorC,
      class KTileIterator,
      class BlkCoord,
      class PendingStores>
  CUTLASS_DEVICE void operator()(
      FrgTensorD& accum,
      TensorA gA,
      TensorB gB,
      FrgTensorC const& src_accum,
      KTileIterator k_tile_iter,
      int k_tile_count,
      BlkCoord const& blk_coord,
      int const& K_start,
      int thread_idx,
      BaseParams const& mainloop,
      PendingStores&& pending) {
    if constexpr (!PerTileFragments) {
      Base::operator()(accum, gA, gB, src_accum, k_tile_iter, k_tile_count, blk_coord, K_start, thread_idx, mainloop);
      return;
    }
    static_assert(is_rmem<FrgTensorD>::value, "D tensor must be rmem resident.");
    static_assert(is_rmem<FrgTensorC>::value, "C tensor must be rmem resident.");
    static_assert(Base::DispatchPolicy::Use2DBlockLoadScaleA, "this mainloop expects 2D block scale-A loads");

    using TiledMma = typename Base::TiledMma;
    using GmemTiledCopyA = typename Base::GmemTiledCopyA;
    using GmemTiledCopyB = typename Base::GmemTiledCopyB;
    using GmemTiledCopyScaleA = typename Base::GmemTiledCopyScaleA;
    using GmemTiledCopyScaleB = typename Base::GmemTiledCopyScaleB;
    using NonVoidElementScaleA = typename Base::NonVoidElementScaleA;
    using NonVoidElementScaleB = typename Base::NonVoidElementScaleB;
    constexpr int BLK_M = Base::BLK_M;
    constexpr int BLK_N = Base::BLK_N;
    constexpr int BLK_K = Base::BLK_K;
    constexpr int SG_M = Base::SG_M;
    constexpr int SG_N = Base::SG_N;
    constexpr int SG_K = Base::SG_K;
    constexpr int SG_NUMS_N = Base::SG_NUMS_N;
    constexpr int MMA_K = Base::MMA_K;
    constexpr int GroupK = Base::GroupK;

    auto batch_idx = get<3>(blk_coord);
    auto copy_a = get_block_2d_copy_A<GmemTiledCopyA>(TiledMma{}, mainloop.mA_mkl(_, _, batch_idx));
    auto copy_b = get_block_2d_copy_B<GmemTiledCopyB>(TiledMma{}, mainloop.mB_nkl(_, _, batch_idx));
    auto thr_copy_a = copy_a.get_slice(thread_idx);
    auto thr_copy_b = copy_b.get_slice(thread_idx);

    TiledMma tiled_mma;
    auto thr_mma = tiled_mma.get_slice(thread_idx);

    auto tCrA = thr_mma.partition_sg_fragment_A(gA(_, _, 0));
    auto tCrB = thr_mma.partition_sg_fragment_B(gB(_, _, 0));
    Tensor tAgA = thr_copy_a.partition_S(gA);
    Tensor tBgB = thr_copy_b.partition_S(gB);

    auto prefetch_a = make_block_2d_prefetch_d32(copy_a);
    auto prefetch_b = make_block_2d_prefetch_d32(copy_b);
    auto thr_prefetch_A = prefetch_a.get_slice(thread_idx);
    auto thr_prefetch_B = prefetch_b.get_slice(thread_idx);
    auto pAgA = thr_prefetch_A.partition_S(gA);
    auto pBgB = thr_prefetch_B.partition_S(gB);

    using GemmIterM = Int<decltype(size<1>(tCrA.shape()))::value>;
    using GemmIterN = Int<decltype(size<1>(tCrB.shape()))::value>;
    using GemmIterK = Int<decltype(size<2>(tCrB.shape()))::value>;

    auto [m_idx, n_idx, k_idx, l_idx] = blk_coord;
    const int m_coord = m_idx * BLK_M + (get_sub_group_id() / SG_NUMS_N) * SG_M;
    const int n_coord = n_idx * BLK_N + (get_sub_group_id() % SG_NUMS_N) * SG_N;
    const int l_coord = l_idx;
    const int k_start_idx = crd2idx((*k_tile_iter), make_shape(K_start));
    const int k_end = k_start_idx + k_tile_count;
    constexpr int k_reload_factor = cute::max(GroupK / BLK_K, 1);

    auto [tiled_copy_scaleA, copy_iter_scaleA, fragment_scaleA] =
        make_scaled_copy<GmemTiledCopyScaleA, NonVoidElementScaleA, SG_M, SG_K, GroupK>(
            mainloop.mAscale, m_coord, l_coord, k_tile_count);
    auto [tiled_copy_scaleB, copy_iter_scaleB, fragment_scaleB] =
        make_scaled_copy<GmemTiledCopyScaleB, NonVoidElementScaleB, SG_N, SG_K, GroupK>(
            mainloop.mBscale, n_coord, l_coord, k_tile_count);
    auto [scale_m_offsets, scale_n_offsets, scale_ak_offsets, scale_bk_offsets] = make_scaled_offsets<
        GemmIterM::value,
        GemmIterN::value,
        GemmIterK::value,
        MMA_K,
        GroupK,
        typename decltype(tiled_copy_scaleA)::BlockShape,
        typename decltype(tiled_copy_scaleB)::BlockShape>();
    auto [tiled_prefetch_scaleA, prefetch_iter_scaleA] =
        make_scaled_prefetch<decltype(tiled_copy_scaleA), SG_M, SG_K, GroupK>(
            tiled_copy_scaleA, m_coord, l_coord, k_tile_count);
    auto [tiled_prefetch_scaleB, prefetch_iter_scaleB] =
        make_scaled_prefetch<decltype(tiled_copy_scaleB), SG_N, SG_K, GroupK>(
            tiled_copy_scaleB, n_coord, l_coord, k_tile_count);

    using scaleA_vec_t = intel::vector_t<NonVoidElementScaleA, decltype(size(fragment_scaleA))::value>;
    using scaleB_vec_t = intel::vector_t<NonVoidElementScaleB, decltype(size(fragment_scaleB))::value>;

    auto issue_prefetch = [&](int prefetch_k) {
      if (prefetch_k >= k_end) return;
      prefetch(prefetch_a, pAgA(_, _, _, prefetch_k));
      prefetch(prefetch_b, pBgB(_, _, _, prefetch_k));
      prefetch(tiled_prefetch_scaleA, prefetch_iter_scaleA(_, _, _, prefetch_k / k_reload_factor));
      prefetch(tiled_prefetch_scaleB, prefetch_iter_scaleB(_, _, _, prefetch_k / k_reload_factor));
    };

    int prefetch_k = k_start_idx;
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < Base::DispatchPolicy::Stages; i++, prefetch_k++) {
      issue_prefetch(prefetch_k);
    }

    // Subgroups whose SG_M rows all lie past the expert's last row (the padded
    // tail of its last M tile) skip their loads and bdpas, which leaves the
    // XVE to the subgroups that share it.
    bool sg_active = true;
    if constexpr (SkipEmptyRows) {
      sg_active = m_coord < int(get<0>(mainloop.mA_mkl.shape()));
    }
    // One K tile: barrier bookkeeping, loads, prefetch, the pending-store hook
    // and the bdpas.
    auto k_step = [&](int k_tile, auto&& after_loads) {
      constexpr int kEvery = LockstepEvery > 0 ? LockstepEvery : 1;
      const bool sync_here = ((k_tile - k_start_idx) % kEvery) == 0;
      if constexpr (LockstepEvery > 0) {
        if (k_tile > k_start_idx && sync_here) barrier_wait(ScopeWorkgroup);
      }
      if (!sg_active) {
        if constexpr (LockstepEvery > 0) {
          if (k_tile + kEvery < k_end && sync_here) barrier_arrive(ScopeWorkgroup);
        }
        after_loads();
        return;
      }
      // Fresh fragments per K tile: see the comment above.
      auto tArA = thr_copy_a.partition_sg_fragment_D(gA(_, _, 0));
      auto tBrB = thr_copy_b.partition_sg_fragment_D(gB(_, _, 0));
      auto fsA = make_fragment_like(fragment_scaleA);
      auto fsB = make_fragment_like(fragment_scaleB);
      copy(copy_a, tAgA(_, _, _, k_tile), tArA);
      copy(copy_b, tBgB(_, _, _, k_tile), tBrB);
      copy(tiled_copy_scaleA, copy_iter_scaleA(_, _, _, k_tile / k_reload_factor), fsA);
      copy(tiled_copy_scaleB, copy_iter_scaleB(_, _, _, k_tile / k_reload_factor), fsB);
      issue_prefetch(prefetch_k);
      if constexpr (LockstepEvery > 0) {
        if (k_tile + kEvery < k_end && sync_here) barrier_arrive(ScopeWorkgroup);
      }
      after_loads();

      reorder(tArA, tCrA);
      reorder(tBrB, tCrB);
      Tensor scaleA =
          make_tensor(recast<scaleA_vec_t>(fsA).data(), make_layout(Shape<_1, GemmIterM, _1>{}, Stride<_1, _0, _0>{}));
      Tensor scaleB =
          make_tensor(recast<scaleB_vec_t>(fsB).data(), make_layout(Shape<_1, GemmIterN, _1>{}, Stride<_1, _0, _0>{}));
      cute::gemm(
          tiled_mma,
          make_zip_tensor(tCrA, scaleA, scale_m_offsets, scale_ak_offsets),
          make_zip_tensor(tCrB, scaleB, scale_n_offsets, scale_bk_offsets),
          accum);
    };

    int k_tile = k_start_idx;
    if constexpr (DeferredStores > 0) {
      cute::for_each(make_int_sequence<DeferredStores>{}, [&](auto j) {
        if (k_tile < k_end) {
          k_step(k_tile, [&]() { pending(j); });
          ++k_tile;
          ++prefetch_k;
        } else {
          pending(j);
        }
      });
    }
    for (; k_tile < k_end; k_tile++, prefetch_k++) {
      k_step(k_tile, []() {});
    }
  }

  template <class ProblemShape>
  static bool can_implement(int64_t N, int64_t K, Arguments const& args) {
    constexpr int copy_alignment_bits = 128;
    constexpr int batch_alignment_bits = 512;
    int M, L = 1;
    bool implementable = true;

    constexpr int min_aligned_elements_A = copy_alignment_bits / sizeof_bits<ElementA>::value;
    constexpr int min_aligned_elements_B = copy_alignment_bits / sizeof_bits<ElementB>::value;
    constexpr int min_batch_aligned_elements_A = batch_alignment_bits / sizeof_bits<ElementA>::value;
    constexpr int min_batch_aligned_elements_B = batch_alignment_bits / sizeof_bits<ElementB>::value;

    implementable &=
        cutlass::detail::check_alignment<min_aligned_elements_A>(cute::make_shape(M, K, L), InternalStrideA{});
    implementable &=
        cutlass::detail::check_alignment<min_aligned_elements_B>(cute::make_shape(N, K, L), InternalStrideB{});

    if (L > 1) {
      implementable &= get<2>(InternalStrideA{}) % min_batch_aligned_elements_A == 0;
      implementable &= get<2>(InternalStrideB{}) % min_batch_aligned_elements_B == 0;
    }

    if (!implementable) {
      CUTLASS_TRACE_HOST(
          "  CAN IMPLEMENT: Problem Size doesn't meet the minimum alignment "
          "requirements for XE 2D copy.\n");
    }

    return implementable;
  }
};

template <
    int Stages,
    class Schedule,
    class TileShape_,
    class ElementPairA_,
    class StridePairA_,
    class ElementPairB_,
    class StridePairB_,
    class TiledMma_,
    class GmemTiledCopyPairA_,
    class SmemLayoutAtomA_,
    class SmemCopyAtomA_,
    class TransformA_,
    class GmemTiledCopyPairB_,
    class SmemLayoutAtomB_,
    class SmemCopyAtomB_,
    class TransformB_>
struct CollectiveMma<
    MainloopMXFPXGroupUnaligned<Stages, Schedule>,
    TileShape_,
    ElementPairA_,
    StridePairA_,
    ElementPairB_,
    StridePairB_,
    TiledMma_,
    GmemTiledCopyPairA_,
    SmemLayoutAtomA_,
    SmemCopyAtomA_,
    TransformA_,
    GmemTiledCopyPairB_,
    SmemLayoutAtomB_,
    SmemCopyAtomB_,
    TransformB_>
    : public CollectiveMma<
          MainloopIntelXeXMX16BlockScaled<Stages, cute::tuple<cute::_1, cute::_1, cute::Int<32>>>,
          TileShape_,
          ElementPairA_,
          StridePairA_,
          ElementPairB_,
          StridePairB_,
          TiledMma_,
          GmemTiledCopyPairA_,
          SmemLayoutAtomA_,
          SmemCopyAtomA_,
          TransformA_,
          GmemTiledCopyPairB_,
          SmemLayoutAtomB_,
          SmemCopyAtomB_,
          TransformB_> {
 public:
  using DispatchPolicy = MainloopMXFPXGroupUnaligned<Stages, Schedule>;
  using Base = CollectiveMma<
      MainloopIntelXeXMX16BlockScaled<Stages, cute::tuple<cute::_1, cute::_1, cute::Int<32>>>,
      TileShape_,
      ElementPairA_,
      StridePairA_,
      ElementPairB_,
      StridePairB_,
      TiledMma_,
      GmemTiledCopyPairA_,
      SmemLayoutAtomA_,
      SmemCopyAtomA_,
      TransformA_,
      GmemTiledCopyPairB_,
      SmemLayoutAtomB_,
      SmemCopyAtomB_,
      TransformB_>;

  using BaseArguments = typename Base::Arguments;
  using BaseParams = typename Base::Params;

  using ElementA = typename Base::ElementA;
  using ElementB = typename Base::ElementB;
  using StrideA = remove_cvref_t<decltype(get<0>(StridePairA_{}))>;
  using StrideB = remove_cvref_t<decltype(get<0>(StridePairB_{}))>;
  using InternalStrideA = cute::remove_pointer_t<StrideA>;
  using InternalStrideB = cute::remove_pointer_t<StrideB>;

  using ElementScaleA = typename Base::ElementScaleA;
  using ElementScaleB = typename Base::ElementScaleB;
  using InternalStrideScaleA = typename Base::StrideScaleA;
  using InternalStrideScaleB = typename Base::StrideScaleB;
  using ElementSF = ElementScaleA;

  using StrideScaleA = remove_cvref_t<decltype(get<1>(StridePairA_{}))>;
  using StrideScaleB = remove_cvref_t<decltype(get<1>(StridePairB_{}))>;

  using TensorMKL = decltype(make_tensor(
      make_gmem_ptr(static_cast<ElementA const*>(nullptr)), make_shape(0, 0, 0), InternalStrideA{}));
  using TensorNKL = decltype(make_tensor(
      make_gmem_ptr(static_cast<ElementB const*>(nullptr)), make_shape(0, 0, 0), InternalStrideB{}));
  using TensorScaleA = decltype(make_tensor(
      make_gmem_ptr(static_cast<ElementScaleA const*>(nullptr)), make_shape(0, 0, 0), InternalStrideScaleA{}));
  using TensorScaleB = decltype(make_tensor(
      make_gmem_ptr(static_cast<ElementScaleB const*>(nullptr)), make_shape(0, 0, 0), InternalStrideScaleB{}));

  using MainloopTensors = cute::tuple<TensorMKL, TensorNKL, TensorScaleA, TensorScaleB>;

  static constexpr auto GROUP_K = Base::GroupK;

  struct Arguments {
    ElementA const* ptr_A;
    ElementB const* ptr_B;
    ElementScaleA const* ptr_SA = nullptr;
    ElementScaleB const* ptr_SB = nullptr;
    int group_size = GROUP_K;
  };

  using Params = Arguments;

  CollectiveMma() = default;

  static constexpr Params to_underlying_arguments(Arguments const& args) {
    return Params{args};
  }

  template <typename ProblemShape_MNKL>
  CUTLASS_DEVICE static constexpr BaseArguments to_base_arguments(
      Arguments const& mainloop_params,
      int next_group,
      ProblemShape_MNKL const& problem_shape_mnkl,
      int64_t expert_first_token_offset,
      int64_t expert_first_scale_offset = 0) {
    const int32_t M = get<0>(problem_shape_mnkl);
    const int32_t N = get<1>(problem_shape_mnkl);
    const int32_t K = get<2>(problem_shape_mnkl);

    auto scale_k = cute::ceil_div(K, GROUP_K);
    // 2D block load of MXFP scales (cutlass PR #570) requires the scale-A
    // surface width to be a multiple of 4 elements. The caller pads the
    // per-expert M dimension of scale-A up to 4; here we use the padded M
    // (and the padded cumulative offset) for the scale-A stride and ptr.
    int32_t scale_M = (M + 3) & ~int32_t(3);
    if constexpr (cute::is_same_v<ElementA, cutlass::float_e4m3_t>) {
      ElementA const* ptr_A_curr_batch =
          static_cast<ElementA const*>(mainloop_params.ptr_A) + expert_first_token_offset * K;
      // B may be 8-bit (mxfp8 e4m3) or 4-bit packed (w4a8 e2m1); divide the
      // per-expert element offset by B's packing factor (2 for 4-bit).
      ElementB const* ptr_B_curr_batch =
          static_cast<ElementB const*>(mainloop_params.ptr_B) +
          static_cast<int64_t>(next_group) * N * K / (cute::is_same_v<ElementB, cutlass::float_e2m1_t> ? 2 : 1);
      ElementSF const* ptr_SFA_curr_batch =
          static_cast<ElementSF const*>(mainloop_params.ptr_SA) + expert_first_scale_offset * scale_k;
      ElementSF const* ptr_SFB_curr_batch =
          static_cast<ElementSF const*>(mainloop_params.ptr_SB) + static_cast<int64_t>(next_group) * N * scale_k;
      StrideA dA = cutlass::make_cute_packed_stride(InternalStrideA{}, {M, K, 1});
      StrideB dB = cutlass::make_cute_packed_stride(InternalStrideB{}, {N, K, 1});
      StrideScaleA dSA = cutlass::make_cute_packed_stride(InternalStrideScaleA{}, {scale_M, scale_k, 1});
      StrideScaleB dSB = cutlass::make_cute_packed_stride(InternalStrideScaleB{}, {N, scale_k, 1});

      return BaseArguments{
          ptr_A_curr_batch, dA, ptr_B_curr_batch, dB, ptr_SFA_curr_batch, dSA, ptr_SFB_curr_batch, dSB};
    } else if constexpr (cute::is_same_v<ElementA, cutlass::float_e2m1_t>) {
      ElementA const* ptr_A_curr_batch =
          static_cast<ElementA const*>(mainloop_params.ptr_A) + expert_first_token_offset * K / 2;
      ElementB const* ptr_B_curr_batch =
          static_cast<ElementB const*>(mainloop_params.ptr_B) + static_cast<int64_t>(next_group) * N * K / 2;
      ElementSF const* ptr_SFA_curr_batch =
          static_cast<ElementSF const*>(mainloop_params.ptr_SA) + expert_first_scale_offset * scale_k;
      ElementSF const* ptr_SFB_curr_batch =
          static_cast<ElementSF const*>(mainloop_params.ptr_SB) + static_cast<int64_t>(next_group) * N * scale_k;
      StrideA dA = cutlass::make_cute_packed_stride(InternalStrideA{}, {M, K, 1});
      StrideB dB = cutlass::make_cute_packed_stride(InternalStrideB{}, {N, K, 1});
      StrideScaleA dSA = cutlass::make_cute_packed_stride(InternalStrideScaleA{}, {scale_M, scale_k, 1});
      StrideScaleB dSB = cutlass::make_cute_packed_stride(InternalStrideScaleB{}, {N, scale_k, 1});

      return BaseArguments{
          ptr_A_curr_batch, dA, ptr_B_curr_batch, dB, ptr_SFA_curr_batch, dSA, ptr_SFB_curr_batch, dSB};
    }
  }

  template <class ProblemShape>
  static bool can_implement(int64_t N, int64_t K, Arguments const& args) {
    constexpr int copy_alignment_bits = 128;
    constexpr int batch_alignment_bits = 512;
    int M, L = 1;
    bool implementable = true;

    constexpr int min_aligned_elements_A = copy_alignment_bits / sizeof_bits<ElementA>::value;
    constexpr int min_aligned_elements_B = copy_alignment_bits / sizeof_bits<ElementB>::value;
    constexpr int min_batch_aligned_elements_A = batch_alignment_bits / sizeof_bits<ElementA>::value;
    constexpr int min_batch_aligned_elements_B = batch_alignment_bits / sizeof_bits<ElementB>::value;

    implementable &=
        cutlass::detail::check_alignment<min_aligned_elements_A>(cute::make_shape(M, K, L), InternalStrideA{});
    implementable &=
        cutlass::detail::check_alignment<min_aligned_elements_B>(cute::make_shape(N, K, L), InternalStrideB{});

    if (L > 1) {
      implementable &= get<2>(InternalStrideA{}) % min_batch_aligned_elements_A == 0;
      implementable &= get<2>(InternalStrideB{}) % min_batch_aligned_elements_B == 0;
    }

    if (!implementable) {
      CUTLASS_TRACE_HOST(
          "  CAN IMPLEMENT: Problem Size doesn't meet the minimum alignment "
          "requirements for XE 2D copy.\n");
    }

    return implementable;
  }
};

}  // namespace cutlass::gemm::collective

/////////////////////////////////////////////////////////////////////////////////////////////////
