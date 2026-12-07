/***************************************************************************************************
 * Copyright (c) 2024 - 2025 Codeplay Software Ltd. All rights reserved.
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
/*! \file
  \brief Functor performing elementwise operations used by epilogues.
*/

#pragma once

#include <sycl/sycl.hpp>

#include "cute/tensor.hpp"
#include "cutlass/cutlass.h"
#include "cutlass/detail/layout.hpp"
#include "cutlass/epilogue/collective/detail.hpp"
#include "cutlass/epilogue/dispatch_policy.hpp"
#include "cutlass/epilogue/fusion/callbacks.hpp"
#include "cutlass/epilogue/fusion/sm90_visitor_tma_warpspecialized.hpp"
#include "cutlass/epilogue/fusion/xe_visitor_softmax.hpp"

/////////////////////////////////////////////////////////////////////////////////////////////////
namespace cutlass::epilogue::collective {

/////////////////////////////////////////////////////////////////////////////////////////////////
struct EpilogueTileAuto {};

// An epilogue tile shape plus the cache policy of the output block stores.
template <class Tile_, cute::XeStoreCachePolicy StorePolicy_>
struct EpilogueTileStorePolicy {
  using Tile = Tile_;
  static constexpr cute::XeStoreCachePolicy StorePolicy = StorePolicy_;
};

namespace detail {
template <class T>
struct epilogue_tile_traits {
  using Tile = T;
  static constexpr cute::XeStoreCachePolicy StorePolicy = cute::XeStoreCachePolicy::kDefault;
};
template <class Tile_, cute::XeStoreCachePolicy StorePolicy_>
struct epilogue_tile_traits<EpilogueTileStorePolicy<Tile_, StorePolicy_>> {
  using Tile = Tile_;
  static constexpr cute::XeStoreCachePolicy StorePolicy = StorePolicy_;
};
}  // namespace detail
template <class DispatchPolicy, class... Args>
class CollectiveEpilogue {
  static_assert(cutlass::detail::dependent_false<DispatchPolicy>, "Could not find an epilogue specialization.");
};

}  // namespace cutlass::epilogue::collective

namespace cutlass {
namespace epilogue {

struct MoE16Group {
  static constexpr int SubgroupSize = 16;
};

namespace collective {

namespace detail {

// CuTe's coalesced Xe float->bfloat16 reorder converts with `(bits + 0x8000)
// >> 16`, which rounds ties away from zero instead of to nearest even. Block-
// scaled (MXFP4/NVFP4/FP8) products carry few mantissa bits, so exact ties are
// common: ~6% of the Muse W4A4 gate/up outputs and ~9% of its down outputs,
// every one biased away from zero. Both paths need it: the MoE policies'
// LinearCombination outputs float, so the fusion path also ends in a
// float->bf16 reorder. Pre-rounding the fp32 accumulators to their
// bfloat16 RNE value (low 16 bits cleared) makes any later conversion exact.
// Inf/NaN are left to the reorder untouched. Rounds in place: the epilogue is
// the accumulator fragment's last reader.
template <class ElementD, class Fragment>
CUTLASS_DEVICE void round_to_bf16_rne_inplace(Fragment&& frag) {
  using Element = typename cute::remove_cvref_t<Fragment>::value_type;
  if constexpr (cute::is_same_v<ElementD, cutlass::bfloat16_t> && cute::is_same_v<Element, float>) {
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < cute::size(frag); ++i) {
      uint32_t bits = sycl::bit_cast<uint32_t>(static_cast<float>(frag(i)));
      uint32_t rne = (bits + 0x7FFFu + ((bits >> 16) & 1u)) & 0xFFFF0000u;
      frag(i) = sycl::bit_cast<float>((bits & 0x7F800000u) == 0x7F800000u ? bits : rne);
    }
  }
}

}  // namespace detail

/////////////////////////////////////////////////////////////////////////////////////////////////

template <
    class WGTileMNK_,
    class EpilogueTile_,
    class ElementC_,
    class StrideC_,
    class ElementD_,
    class StrideD_,
    class FusionCallbacks_,
    class CopyOpG2R_,
    class CopyOpR2G_>
class CollectiveEpilogue<
    MoE16Group,
    WGTileMNK_,
    EpilogueTile_,
    ElementC_,
    StrideC_,
    ElementD_,
    StrideD_,
    FusionCallbacks_,
    CopyOpG2R_,
    CopyOpR2G_> {
 public:
  //
  // Type Aliases
  //
  using DispatchPolicy = MoE16Group;

  using WGTileMNK = WGTileMNK_;
  using ElementC = ElementC_;
  using StrideC = StrideC_;
  using InternalStrideC = cute::remove_pointer_t<StrideC>;
  using ElementD = ElementD_;
  using StrideD = StrideD_;
  using InternalStrideD = cute::remove_pointer_t<StrideD>;
  using FusionCallbacks = FusionCallbacks_;
  using CopyOpG2R = CopyOpG2R_;
  using CopyOpR2G = CopyOpR2G_;

  using NonVoidElementC = replace_void_t<ElementC, ElementD>;

  using ThreadEpilogueOp = typename fusion::FusionCallbacksTraits<FusionCallbacks>::Operation;
  using ElementCompute = typename ThreadEpilogueOp::ElementCompute;
  using ElementOutput = ElementD;

  static constexpr int CopyBitsC = cute::min(sizeof(NonVoidElementC) * 8, 64);
  static constexpr int CopyBitsD = cute::min(sizeof(ElementD) * 8, 64);

  // NOTE: GmemTiledCopy* may not be the actual C/D copy operations. They are
  // declared here only so
  //         that GemmUniversalAdapter can inspect their alignment requirements.
  //       The real C/D copy operations are deduced inside operator() once we
  //       have access to
  //         the TiledMMA.
  using GmemTiledCopyC = replace_void_t<CopyOpG2R, XE_LOAD_2D<CopyBitsC, 8, 512 / CopyBitsC>>;
  using GmemTiledCopyD = replace_void_t<CopyOpR2G, XE_STORE_2D<CopyBitsD, 8, 512 / CopyBitsD>>;

  static constexpr int SubgroupSize = DispatchPolicy::SubgroupSize;

  // SFINAE: detect FusionCallbacks that provide is_identity().
  template <class T, class = void>
  struct has_is_identity : cute::false_type {};
  template <class T>
  struct has_is_identity<T, cute::void_t<decltype(cute::declval<T const&>().is_identity())>> : cute::true_type {};

  static_assert(cute::rank(WGTileMNK{}) == 3, "WGTileMNK must be rank-3: [M, N, K]");
  static_assert(cute::rank(InternalStrideC{}) == 3, "StrideC must be rank-3: [M, N, L]");
  static_assert(cute::rank(InternalStrideD{}) == 3, "StrideD must be rank-3: [M, N, L]");

  using TensorC = decltype(make_tensor(
      make_gmem_ptr(static_cast<NonVoidElementC const*>(nullptr)), Layout<Shape<int, int, int>, InternalStrideC>{}));

  using TensorD = decltype(make_tensor(
      make_gmem_ptr(static_cast<ElementD*>(nullptr)), Layout<Shape<int, int, int>, InternalStrideD>{}));

  using EpilogueTensors = cute::tuple<TensorC, TensorD>;

 private:
  constexpr static bool is_source_supported = not is_void_v<ElementC>;
  constexpr static bool is_destination_supported = not is_void_v<ElementD>;

 public:
  struct SharedStorage {
    using FusionSharedStorage = typename FusionCallbacks::SharedStorage;
    FusionSharedStorage thread;
  };
  using TensorStorage = SharedStorage;  // Compatibility with legacy epilogues

  // Host side epilogue arguments
  struct Arguments {
    typename FusionCallbacks::Arguments thread{};
    ElementC const* ptr_C;
    ElementD* ptr_D;
  };
  // Device side epilogue params
  struct Params {
    typename FusionCallbacks::Params thread{};
    ElementC const* ptr_C;
    ElementD* ptr_D;
  };

  //
  // Methods
  //

  template <class ProblemShape>
  static constexpr Params to_underlying_arguments(Arguments const& args, [[maybe_unused]] void* workspace) {
    // Optionally append 1s until problem shape is rank-4 in case its is only
    // rank-3 (MNK)
    auto problem_shape_MNL = repeat_like(typename ProblemShape::UnderlyingProblemShape{}, int32_t(1));
    auto [M, N, L] = problem_shape_MNL;

    return {FusionCallbacks::to_underlying_arguments(nullptr, args.thread, workspace), args.ptr_C, args.ptr_D};
  }

  template <class ProblemShape>
  static size_t get_workspace_size(ProblemShape const& problem_shape, Arguments const& args) {
    return 0;
  }

  template <class ProblemShape>
  static cutlass::Status initialize_workspace(
      ProblemShape const& problem_shape,
      Arguments const& args,
      void* workspace,
      cudaStream_t stream,
      CudaHostAdapter* cuda_adapter = nullptr) {
    return Status::kSuccess;
  }

  template <class ProblemShape>
  static bool can_implement(int64_t N_, int64_t K_, Arguments const& args) {
    constexpr int copy_alignment_bits = 128;
    constexpr int batch_alignment_bits = 512;
    bool implementable = true;
    bool fusion_implementable = true;

    auto problem_shape_MNKL = cutlass::Shape(1, N_, K_, 1);
    auto [M, N, K, L] = problem_shape_MNKL;
    if constexpr (is_destination_supported) {
      constexpr int min_aligned_elements_D = copy_alignment_bits / sizeof_bits<ElementD>::value;
      implementable &=
          cutlass::detail::check_alignment<min_aligned_elements_D>(cute::make_shape(M, N, L), InternalStrideD{});
      if (L > 1) {
        constexpr int min_batch_aligned_elements_D = batch_alignment_bits / sizeof_bits<ElementD>::value;
        implementable &= get<2>(InternalStrideD{}) % min_batch_aligned_elements_D == 0;
      }
    }

    if constexpr (is_source_supported) {
      constexpr int min_aligned_elements_C = copy_alignment_bits / sizeof_bits<ElementC>::value;
      implementable &=
          cutlass::detail::check_alignment<min_aligned_elements_C>(cute::make_shape(M, N, L), InternalStrideC{});
      if (L > 1) {
        constexpr int min_batch_aligned_elements_C = batch_alignment_bits / sizeof_bits<ElementC>::value;
        implementable &= get<2>(InternalStrideC{}) % min_batch_aligned_elements_C == 0;
      }
    }

    fusion_implementable = fusion_implementable && FusionCallbacks::can_implement(problem_shape_MNKL, args.thread);

    if (!implementable) {
      CUTLASS_TRACE_HOST(
          "  CAN IMPLEMENT: Problem Size doesn't meet the minimum alignment "
          "requirements for XE 2D copy.\n");
    }

    if (!fusion_implementable) {
      CUTLASS_TRACE_HOST(
          "  CAN IMPLEMENT: Problem Size doesn't meet the minimum requirements "
          "for FusionCallbacks.\n");
    }

    return implementable && fusion_implementable;
  }

  CUTLASS_HOST_DEVICE
  CollectiveEpilogue(Params const& params_, TensorStorage const& shared_storage_)
      : params(params_), fusion_callbacks(params_.thread, shared_storage_.thread) {}

  CUTLASS_DEVICE
  bool is_producer_load_needed() const {
    return fusion_callbacks.is_producer_load_needed();
  }

  template <
      class ProblemShapeMNKL,
      class TileShapeMNK,
      class TileCoordMNKL,
      class Accumulator,
      class TiledMMA,
      class LoadStoreTensor>
  CUTLASS_DEVICE void operator()(
      ProblemShapeMNKL problem_shape_mnkl,
      TileShapeMNK, /* compatibility with legacy epilogues */
      TileCoordMNKL tile_coord_mnkl,
      Accumulator accumulators,
      TiledMMA,
      int thread_idx,
      LoadStoreTensor const& load_store_tensors) {
    using namespace cute;

    using MMATile = decltype(take<0, 2>(typename TiledMMA::AtomShape_MNK{}));

    static constexpr int EpiRPreferred = 8;
    static constexpr int EpiCPreferred =
        512 / cute::min(sizeof_bits_v<ElementC>, sizeof_bits_v<ElementD>);  // 1 cache line
    static constexpr int EpiR = cute::gcd(EpiRPreferred, get<0>(MMATile{}));
    static constexpr int EpiC = cute::gcd(EpiCPreferred, get<1>(MMATile{}));

    using DefaultEpilogueTile = Shape<Int<EpiR>, Int<EpiC>>;
    using EpilogueTileTraits = detail::epilogue_tile_traits<EpilogueTile_>;
    using EpilogueTile = conditional_t<
        is_void_v<EpilogueTile_> || is_same_v<EpilogueTile_, EpilogueTileAuto>,
        DefaultEpilogueTile,
        typename EpilogueTileTraits::Tile>;

    using DefaultCopyOpG2R =
        XE_LOAD_2D<CopyBitsC, cute::gcd(8, get<0>(EpilogueTile{})), cute::gcd(512 / CopyBitsC, get<1>(EpilogueTile{}))>;
    using DefaultCopyOpR2G = XE_STORE_2D<
        CopyBitsD,
        cute::gcd(8, get<0>(EpilogueTile{})),
        cute::gcd(512 / CopyBitsD, get<1>(EpilogueTile{})),
        EpilogueTileTraits::StorePolicy>;

    using ActualGmemTiledCopyC = replace_void_t<CopyOpG2R, DefaultCopyOpG2R>;
    using ActualGmemTiledCopyD = replace_void_t<CopyOpR2G, DefaultCopyOpR2G>;

    bool is_C_load_needed = is_source_supported && fusion_callbacks.is_C_load_needed();

    auto MN = take<0, 2>(problem_shape_mnkl);
    auto cCD = make_identity_tensor(MN);                                               // (m,n)
    auto gCD = local_tile(cCD, take<0, 2>(WGTileMNK{}), take<0, 2>(tile_coord_mnkl));  // (m_in_wg_tile, n_in_wg_tile)

    auto thr_mma = TiledMMA{}.get_slice(thread_idx);
    auto tCDgCD = thr_mma.partition_C(gCD);  // (mma_v,mma_m,mma_n) -> coord

    // Tile accumulator into epilogue tiles.
    auto mma_per_epi = shape_div(EpilogueTile{}, MMATile{});
    auto tiled_acc_layout =
        group<0, 3>(prepend(flat_divide(remove<0>(accumulators.layout()), mma_per_epi), get<0>(accumulators.layout())));
    auto tiled_acc = make_tensor(accumulators.data(),
                                 tiled_acc_layout);  // ((mma_v,mma_m,mma_n),epi_m,epi_n)

    // Tile subgroup's TV coord layout into epilogue tiles.
    auto sg_v_coord = prepend(
        flat_divide(remove<0>(tCDgCD.layout()), mma_per_epi),
        get<0>(tCDgCD.layout()));  // (mma_v,mma_m,mma_n,epi_m,epi_n) -> coord

    // Copy C/D one epilogue tile at a time. Prepare:
    //   - subgroup-scope TiledCopy objects
    //   - global coordinate tensors, partitioned into epilogue tiles
    //   - copy fragments
    //   - compute fragments (same layout as accumulator)
    // Both copy and compute fragments are SubgroupTensors, holding coordinate
    // mappings
    //   within the epilogue tile.
    auto copy_c = make_block_2d_copy(ActualGmemTiledCopyC{}, get<0>(load_store_tensors)(_, _, 0));
    auto copy_d = make_block_2d_copy(ActualGmemTiledCopyD{}, get<1>(load_store_tensors)(_, _, 0));

    int wi_idx = thread_idx % intel::sg_size;
    auto thr_copy_c = copy_c.get_slice(wi_idx);
    auto thr_copy_d = copy_d.get_slice(wi_idx);

    // Partition global coordinate tensors into epilogue tiles, matching
    //  the work-division from the TiledMMA.
    auto gCD_epi_layout = append(append(make_identity_layout(EpilogueTile{}), get<3>(sg_v_coord)), get<4>(sg_v_coord));
    auto gCD_epi = make_tensor(tCDgCD.data(), gCD_epi_layout);  // (m,n,epi_m,epi_n) -> coord

    auto tCgC = thr_copy_c.partition_S(gCD_epi);  // (atom_v,atom_m,atom_n,epi_m,epi_n)
    auto tDgD = thr_copy_d.partition_D(gCD_epi);  // (atom_v,atom_m,atom_n,epi_m,epi_n)

    auto tCrC = thr_copy_c.partition_sg_fragment_D(gCD_epi(_, _, 0, 0));  // (atom_v,atom_m,atom_n,epi_m,epi_n)
    auto tDrD = thr_copy_d.partition_sg_fragment_S(gCD_epi(_, _, 0, 0));  // (atom_v,atom_m,atom_n,epi_m,epi_n)

    // Create C subgroup fragments for epilogue compute.
    using AccTVLayout = decltype(thr_mma.partition_sg_fragment_C(gCD).tv_layout());
    auto cd_compute_tv = make_layout(get<0>(AccTVLayout{}), sg_v_coord(_, _, _, _0{}, _0{}));

    auto tCrC_compute_wi = make_fragment_like<NonVoidElementC>(tiled_acc(_, _0{}, _0{}));
    auto tCrC_compute = make_subgroup_tensor(tCrC_compute_wi, cd_compute_tv);  // (mma_v,mma_m,mma_n)

    // Calculate residues.
    auto residue_gCD = MN - gCD(_0{});        // (res_m, res_n)
    auto residue_tCDgCD = MN - tCDgCD(_0{});  // (res_m, res_n)

    // Outer loop extents over epilogue tiles.
    constexpr auto EpiTilesM = size<2>(gCD_epi);
    constexpr auto EpiTilesN = size<3>(gCD_epi);

    // Identity fast path: when D = Acc (alpha == 1, beta == 0), skip the
    // fusion-callback path and directly reorder + store, matching the sycl-tla
    // IntelXeGeneric epilogue.
    bool is_identity_epilogue = false;
    if constexpr (has_is_identity<FusionCallbacks>::value) {
      is_identity_epilogue = fusion_callbacks.is_identity();
    }

    if (is_identity_epilogue) {
      CUTLASS_PRAGMA_UNROLL
      for (int epi_m = 0; epi_m < EpiTilesM; epi_m++) {
        CUTLASS_PRAGMA_UNROLL
        for (int epi_n = 0; epi_n < EpiTilesN; epi_n++) {
          // Gather the epilogue tile into a compact fragment first: when the
          // tile spans several MMA atoms (e.g. an 8x32 store tile over 8x16
          // atoms) the atoms are strided in the accumulator, and reorder()
          // reads its source in compact order.
          auto acc_epi_wi = make_fragment_like(tiled_acc(_, _0{}, _0{}));
          copy(tiled_acc(_, epi_m, epi_n), acc_epi_wi);
          auto acc_epi = make_subgroup_tensor(acc_epi_wi, cd_compute_tv);
          if constexpr (is_destination_supported) {
            if constexpr (
                is_same_v<ElementD, cutlass::bfloat16_t> &&
                is_same_v<typename decltype(acc_epi_wi)::value_type, float>) {
              // The hardware float->bf16 conversion rounds to nearest even
              // (Inf/NaN preserved), one instruction per register. The
              // integer rounding below plus CuTe's float->bf16 reorder made
              // this epilogue ALU bound: ~5 us per 256x512 tile, 13-15% of
              // the Muse TP4 down projection.
              auto acc_bf_wi = make_fragment_like<cutlass::bfloat16_t>(acc_epi_wi);
              CUTLASS_PRAGMA_UNROLL
              for (int i = 0; i < size(acc_epi_wi); ++i) {
                acc_bf_wi(i) = sycl::bit_cast<cutlass::bfloat16_t>(sycl::ext::oneapi::bfloat16(float(acc_epi_wi(i))));
              }
              reorder(make_subgroup_tensor(acc_bf_wi, cd_compute_tv), tDrD);
            } else {
              detail::round_to_bf16_rne_inplace<ElementD>(acc_epi_wi);
              reorder(acc_epi, tDrD);
            }
            copy(copy_d, tDrD, tDgD(_, _, _, epi_m, epi_n));
          }
        }
      }
      return;
    }

    // Pass data to fusions.
    // FIXME: Some Xe visitors expect subgroup tiles/coordinates here and should
    // be updated to accept
    //        workgroup tiles/coordinates, like the NV code. Note that CuTe has
    //        no concept of a "subgroup tile." Work division within a TiledMMA
    //        is flexible, and a subgroup's data need not be contiguous.
    //        Instead, visitors should retrieve data coordinates within the WG
    //        tile via tDgD.
    constexpr bool RefSrc = true;
    auto cst_args = cutlass::epilogue::fusion::detail::ConsumerStoreArgs{
        problem_shape_mnkl,
        WGTileMNK{},
        tile_coord_mnkl,
        TiledMMA{},
        EpilogueTile{},
        copy_d,
        gCD,
        residue_gCD,
        tDgD,
        residue_tCDgCD,
        tCrC_compute,
        thread_idx,
    };
    auto cst_callbacks = fusion_callbacks.template get_consumer_store_callbacks<RefSrc>(cst_args);

    // Epilogue visitors work on cutlass::Arrays of values for better
    // vectorization. For now, choose array size so there is one array per MMA
    // atom C tile -- later
    //   we might want to make it configurable (FragmentSize in NV code).
    using ElementAccumulator = typename Accumulator::element_type;
    constexpr int ComputeVectorLen = size<0>(Accumulator{});
    auto tiled_acc_v = recast<Array<ElementAccumulator, ComputeVectorLen>>(tiled_acc);

    // Create D subgroup fragments for epilogue compute.
    using FragmentVisit = decltype(cst_callbacks.visit(tiled_acc_v(0), 0, 0, 0));
    using ElementVisit = typename FragmentVisit::Element;

    auto tDrD_compute_wi = make_fragment_like<ElementVisit>(tiled_acc(_, _0{}, _0{}));
    auto tDrD_compute = make_subgroup_tensor(tDrD_compute_wi, cd_compute_tv);  // (mma_v,mma_m,mma_n)
    auto tDrD_compute_v = recast<FragmentVisit>(tDrD_compute_wi);

    cst_callbacks.begin();

    CUTLASS_PRAGMA_UNROLL
    for (int epi_m = 0; epi_m < EpiTilesM; epi_m++) {
      CUTLASS_PRAGMA_UNROLL
      for (int epi_n = 0; epi_n < EpiTilesN; epi_n++) {
        cst_callbacks.begin_loop(epi_m, epi_n);

        // Load C + reorder.
        if constexpr (is_source_supported) {
          if (is_C_load_needed) {
            copy(copy_c, tCgC(_, _, _, epi_m, epi_n), tCrC);
            reorder(tCrC, tCrC_compute);
          }
        }

        cst_callbacks.previsit(epi_m, epi_n, 0, is_C_load_needed);

        // Epilogue computation, one ComputeVectorLen-sized array at a time.
        CUTLASS_PRAGMA_UNROLL
        for (int epi_v = 0; epi_v < size<0>(tiled_acc_v); ++epi_v) {
          tDrD_compute_v(epi_v) = cst_callbacks.visit(tiled_acc_v(epi_v, epi_m, epi_n), epi_v, epi_m, epi_n);
        }

        bool last_epi = (epi_m == EpiTilesM - 1) && (epi_n == EpiTilesN - 1);
        cst_callbacks.reduce(nullptr, [=] {}, epi_m, epi_n, last_epi, tDrD_compute_v);

        // Reorder D (possibly including data conversion) and store.
        if constexpr (is_destination_supported) {
          detail::round_to_bf16_rne_inplace<ElementD>(tDrD_compute_wi);
          reorder(tDrD_compute, tDrD);
          copy(copy_d, tDrD, tDgD(_, _, _, epi_m, epi_n));
        }

        cst_callbacks.end_loop(epi_m, epi_n);
      }
    }

    cst_callbacks.end();
  }

  // Deferred bf16 identity epilogue.
  //
  // A core issues about one block store message per 16 clocks whatever its
  // size, so the 512-byte stores of a 256x512 bf16 tile take >= 3.3 us of the
  // core's store path, and the next tile's loads wait behind them. The
  // kernel keeps the last Deferred epilogue tiles of each subgroup in a
  // register payload and stores them during the next tile's first K tiles.
  //
  // make_deferred_payload: register payload for Deferred epilogue tiles of
  //   a SubgroupTileShape subgroup tile.
  // store_split: converts all epilogue tiles, stores all but the last
  //   Deferred ones and moves those into the payload.
  // store_deferred<J>: stores payload entry J for the tile given.
  template <class SubgroupTileShape, int Deferred>
  CUTLASS_DEVICE static auto make_deferred_payload() {
    using EpiTile = typename detail::epilogue_tile_traits<EpilogueTile_>::Tile;
    constexpr int per_tile = size(EpiTile{}) / intel::sg_size;
    return make_tensor<cutlass::bfloat16_t>(Shape<Int<per_tile>, Int<Deferred>>{});
  }

 private:
  // The D store machinery of operator() for one tile.
  template <class ProblemShapeMNKL, class TileCoordMNKL, class TiledMMA, class LoadStoreTensor>
  CUTLASS_DEVICE static auto d_store_context(
      ProblemShapeMNKL problem_shape_mnkl,
      TileCoordMNKL tile_coord_mnkl,
      int thread_idx,
      LoadStoreTensor const& load_store_tensors) {
    using namespace cute;
    using MMATile = decltype(take<0, 2>(typename TiledMMA::AtomShape_MNK{}));
    using EpilogueTile = typename detail::epilogue_tile_traits<EpilogueTile_>::Tile;
    using CopyOpR2G = XE_STORE_2D<
        CopyBitsD,
        cute::gcd(8, get<0>(EpilogueTile{})),
        cute::gcd(512 / CopyBitsD, get<1>(EpilogueTile{})),
        detail::epilogue_tile_traits<EpilogueTile_>::StorePolicy>;
    auto MN = take<0, 2>(problem_shape_mnkl);
    auto cCD = make_identity_tensor(MN);
    auto gCD = local_tile(cCD, take<0, 2>(WGTileMNK{}), take<0, 2>(tile_coord_mnkl));
    auto thr_mma = TiledMMA{}.get_slice(thread_idx);
    auto tCDgCD = thr_mma.partition_C(gCD);
    auto mma_per_epi = shape_div(EpilogueTile{}, MMATile{});
    auto sg_v_coord = prepend(flat_divide(remove<0>(tCDgCD.layout()), mma_per_epi), get<0>(tCDgCD.layout()));
    auto copy_d = make_block_2d_copy(CopyOpR2G{}, get<1>(load_store_tensors)(_, _, 0));
    auto thr_copy_d = copy_d.get_slice(thread_idx % intel::sg_size);
    auto gCD_epi_layout = append(append(make_identity_layout(EpilogueTile{}), get<3>(sg_v_coord)), get<4>(sg_v_coord));
    auto gCD_epi = make_tensor(tCDgCD.data(), gCD_epi_layout);
    auto tDgD = thr_copy_d.partition_D(gCD_epi);
    auto tDrD = thr_copy_d.partition_sg_fragment_S(gCD_epi(_, _, 0, 0));
    using AccTVLayout = decltype(thr_mma.partition_sg_fragment_C(gCD).tv_layout());
    auto cd_compute_tv = make_layout(get<0>(AccTVLayout{}), sg_v_coord(_, _, _, _0{}, _0{}));
    return cute::make_tuple(copy_d, tDgD, tDrD, cd_compute_tv, size<2>(gCD_epi), size<3>(gCD_epi));
  }

 public:
  template <
      int Deferred,
      class ProblemShapeMNKL,
      class TileCoordMNKL,
      class Accumulator,
      class TiledMMA,
      class LoadStoreTensor,
      class Payload>
  CUTLASS_DEVICE void store_split(
      ProblemShapeMNKL problem_shape_mnkl,
      TileCoordMNKL tile_coord_mnkl,
      Accumulator accumulators,
      TiledMMA,
      int thread_idx,
      LoadStoreTensor const& load_store_tensors,
      Payload& payload) {
    using namespace cute;
    static_assert(is_same_v<ElementD, cutlass::bfloat16_t>, "deferred stores are bf16 only");
    using MMATile = decltype(take<0, 2>(typename TiledMMA::AtomShape_MNK{}));
    using EpilogueTile = typename detail::epilogue_tile_traits<EpilogueTile_>::Tile;
    auto [copy_d, tDgD, tDrD, cd_compute_tv, epi_m_count, epi_n_count] =
        d_store_context<ProblemShapeMNKL, TileCoordMNKL, TiledMMA>(
            problem_shape_mnkl, tile_coord_mnkl, thread_idx, load_store_tensors);
    constexpr int EpiTilesM = decltype(epi_m_count)::value;
    constexpr int EpiTilesN = decltype(epi_n_count)::value;
    constexpr int EpiTiles = EpiTilesM * EpiTilesN;
    static_assert(Deferred <= EpiTiles, "more deferred stores than epilogue tiles");
    auto mma_per_epi = shape_div(EpilogueTile{}, MMATile{});
    auto tiled_acc_layout =
        group<0, 3>(prepend(flat_divide(remove<0>(accumulators.layout()), mma_per_epi), get<0>(accumulators.layout())));
    auto tiled_acc = make_tensor(accumulators.data(), tiled_acc_layout);
    CUTLASS_PRAGMA_UNROLL
    for (int e = 0; e < EpiTiles; ++e) {
      const int epi_m = e / EpiTilesN;
      const int epi_n = e % EpiTilesN;
      auto acc_epi_wi = make_fragment_like(tiled_acc(_, _0{}, _0{}));
      copy(tiled_acc(_, epi_m, epi_n), acc_epi_wi);
      auto acc_bf_wi = make_fragment_like<cutlass::bfloat16_t>(acc_epi_wi);
      CUTLASS_PRAGMA_UNROLL
      for (int i = 0; i < size(acc_epi_wi); ++i) {
        acc_bf_wi(i) = sycl::bit_cast<cutlass::bfloat16_t>(sycl::ext::oneapi::bfloat16(float(acc_epi_wi(i))));
      }
      reorder(make_subgroup_tensor(acc_bf_wi, cd_compute_tv), tDrD);
      if (e < EpiTiles - Deferred) {
        copy(copy_d, tDrD, tDgD(_, _, _, epi_m, epi_n));
      } else {
        copy(tDrD.tensor(), payload(_, e - (EpiTiles - Deferred)));
      }
    }
  }

  template <int J, class ProblemShapeMNKL, class TileCoordMNKL, class TiledMMA, class LoadStoreTensor, class Payload>
  CUTLASS_DEVICE void store_deferred(
      ProblemShapeMNKL problem_shape_mnkl,
      TileCoordMNKL tile_coord_mnkl,
      TiledMMA,
      int thread_idx,
      LoadStoreTensor const& load_store_tensors,
      Payload const& payload) {
    using namespace cute;
    auto [copy_d, tDgD, tDrD, cd_compute_tv, epi_m_count, epi_n_count] =
        d_store_context<ProblemShapeMNKL, TileCoordMNKL, TiledMMA>(
            problem_shape_mnkl, tile_coord_mnkl, thread_idx, load_store_tensors);
    constexpr int EpiTilesN = decltype(epi_n_count)::value;
    constexpr int EpiTiles = decltype(epi_m_count)::value * EpiTilesN;
    constexpr int Deferred = decltype(size<1>(payload))::value;
    constexpr int e = EpiTiles - Deferred + J;
    auto tDrD_view = make_tensor(tDrD.data(), tDrD.layout());
    copy(payload(_, J), tDrD_view);
    copy(copy_d, tDrD, tDgD(_, _, _, e / EpiTilesN, e % EpiTilesN));
  }

  template <typename ProblemShape_MNKL>
  CUTLASS_DEVICE auto update_tensor_shape_stride(
      int32_t const& next_group, ProblemShape_MNKL const& problem_shape_mnkl, int64_t expert_first_token_offset) {
    auto [M, N, K, L] = problem_shape_mnkl;

    TensorC mC_mnl;
    TensorD mD_mnl;
    if constexpr (is_source_supported) {
      ElementC const* ptr_C_curr_batch =
          reinterpret_cast<ElementC const*>(params.ptr_C) + expert_first_token_offset * N;
      mC_mnl = make_tensor(
          make_gmem_ptr(ptr_C_curr_batch),
          make_layout(make_shape(M, N, L), cutlass::make_cute_packed_stride(InternalStrideC{}, {M, N, 1})));
    }

    if constexpr (is_destination_supported) {
      ElementD* ptr_D_curr_batch = reinterpret_cast<ElementD*>(params.ptr_D) + expert_first_token_offset * N;
      mD_mnl = make_tensor(
          make_gmem_ptr(ptr_D_curr_batch),
          make_layout(make_shape(M, N, L), cutlass::make_cute_packed_stride(InternalStrideD{}, {M, N, 1})));
    }
    return cute::make_tuple(mC_mnl, mD_mnl);
  }

 private:
  Params const& params;
  FusionCallbacks fusion_callbacks;
};

/////////////////////////////////////////////////////////////////////////////////////////////////

}  // namespace collective
}  // namespace epilogue
}  // namespace cutlass

/////////////////////////////////////////////////////////////////////////////////////////////////
