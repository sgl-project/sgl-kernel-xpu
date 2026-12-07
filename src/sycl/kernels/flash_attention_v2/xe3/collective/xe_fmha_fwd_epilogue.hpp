/***************************************************************************************************
 * Copyright (C) 2025 Intel Corporation, All rights reserved.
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

#pragma once

#include <sycl/sycl.hpp>

#include "copy_block_slm.hpp"
#include "cute/algorithm/subgroup_algorithms.hpp"
#include "cute/algorithm/tensor_algorithms.hpp"
#include "cutlass/cutlass.h"
#include "cutlass/detail/layout.hpp"
#include "cutlass/epilogue/collective/collective_epilogue.hpp"
#include "cutlass/epilogue/collective/detail.hpp"
#include "cutlass/epilogue/dispatch_policy.hpp"

namespace cutlass::fmha::collective {

using namespace cute;

template <
    class CollectiveMainloop,  // Attention mainloop
    class TileShapeO_,         // Shape of output tile, may be larger than P*V GEMM
    class TensorO_,            // 2D slice of global output tensor
    class TiledCopyO_ = void,  // Optional TiledCopy for loading O
    bool Sink_ = false>
class FMHAFwdEpilogue {
 public:
  //
  // Type Aliases
  //
  using TiledMMAPV = typename CollectiveMainloop::TiledMMAPV;
  using TileShapePV = decltype(TiledMMAPV{}.tile_mnk());
  using TileShapeO = TileShapeO_;
  using SGPerWG = decltype(product(take<1, 4>(shape(typename TiledMMAPV::ThrLayoutVMNK{}))));

  using TensorO = TensorO_;
  using TensorO2D = decltype(TensorO_{}(append<rank_v<TensorO_>>(make_coord(_, _), 0)));
  using ElementO = typename TensorO_::value_type;

  using FragA = typename CollectiveMainloop::FragA;
  using FragARow = typename CollectiveMainloop::FragARow;
  using ElementA = typename FragA::value_type;
  using ElementSink = typename CollectiveMainloop::TensorQ::element_type;
  static constexpr bool Sink = Sink_;

  // Split k-reduced tiles between participating subgroups.
  // Assumption: the A tile is contiguous.
  using ReduceK = decltype(size<3>(typename TiledMMAPV::ThrLayoutVMNK{}));

  static auto reduce_sg_v_helper() {
    constexpr auto v_total_sg = get<1>(SGTileShapeA{}) / intel::_SGSize{};
    constexpr auto v_avail_sg = ReduceK{} / ReduceSGQ{};
    return Int < (v_total_sg > v_avail_sg) ? cute::gcd(v_total_sg, v_avail_sg) : v_total_sg > {};
  }

  using SGTileShapeA = decltype(atuple_coshape(FragA{}.tv_layout()));
  using ReduceSGQ = decltype(cute::gcd(get<0>(SGTileShapeA{}), ReduceK{}));
  using ReduceSGV = decltype(reduce_sg_v_helper());
  using ReduceSGLayout = decltype(make_identity_layout(Shape<ReduceSGQ, ReduceSGV>{}));

  using SGTileShapeO = decltype(shape_div(take<0, 2>(SGTileShapeA{}), shape(ReduceSGLayout{})));

  using ReduceFragA =
      decltype(make_subgroup_tensor<ElementA>(make_layout(select<1, 0>(SGTileShapeO{}), Stride<E<1>, E<0>>{})));
  using ReduceFragARow = decltype(reduce<1>(ReduceFragA{}, sycl::plus<void>{}));

  static auto make_default_tiled_copy_O_base() {
    if constexpr (ReduceK{} == _1{})
      return make_block_2d_copy_D<XeStoreCachePolicy::kWT_WB_WB>(TiledMMAPV{}, TensorO2D{});
    else
      return make_block_2d_copy_D_subtiled<XeStoreCachePolicy::kWT_WB_WB>(
          TiledMMAPV{}, ReduceFragA{}.tv_layout(), ReduceSGLayout{}, TensorO2D{});
  }

  static auto default_tiled_copy_O_helper() {
    auto default_copy = make_default_tiled_copy_O_base();
    using DefaultStoreOp = typename decltype(default_copy)::CopyOp;
    if constexpr (sizeof_bits_v<ElementO> == 16 && DefaultStoreOp::AtomWidth <= 16) {
      static_assert(DefaultStoreOp::CopyBits == 16 && DefaultStoreOp::AtomWidth % 2 == 0);
      using D32StoreOp =
          XE_STORE_2D<32, DefaultStoreOp::AtomHeight, DefaultStoreOp::AtomWidth, DefaultStoreOp::StoreCachePolicy>;
      if constexpr (ReduceK{} == _1{}) {
        return make_block_2d_copy_CD(D32StoreOp{}, TiledMMAPV{}, TensorO2D{});
      } else {
        return make_block_2d_copy_CD_subtiled<ElementO>(
                   D32StoreOp{},
                   TiledMMAPV{},
                   atuple_coshape(ReduceFragA{}.tv_layout()),
                   ReduceSGLayout{},
                   TensorO2D{}.stride())
            .with(TensorO2D{});
      }
    } else {
      return default_copy;
    }
  }

  using DefaultTiledCopyO = decltype(default_tiled_copy_O_helper());
  using TiledCopyO = conditional_t<is_void_v<TiledCopyO_>, DefaultTiledCopyO, TiledCopyO_>;

  // Stateless design -- no arguments or parameters.
  struct Arguments {};
  struct Params {};

  // Shared memory storage
  // Note sum/max tiles are padded to 16 elements, due to limitations in CuTe block load infrastructure.
  using AlignedSGTileA_Q = C<((size<0>(SGTileShapeA{}) + intel::sg_size - 1) / intel::sg_size) * intel::sg_size>;

  struct SharedStorageNone {};
  struct SharedStorageReduceK {
    cute::array<ElementA, size(SGTileShapeA{}) * SGPerWG{}> a_data;
    cute::array<ElementA, AlignedSGTileA_Q{} * SGPerWG{}> a_sum_data, a_max_data;
  };

  using SharedStorage = conditional_t<(ReduceK{} > _1{}), SharedStorageReduceK, SharedStorageNone>;

 private:
  SharedStorage& shared;

 public:
  static constexpr Params to_underlying_arguments(Arguments const& args, void* /* workspace */) {
    return {};
  }

  CUTLASS_HOST_DEVICE static bool can_implement(Arguments const&) {
    return true;
  }

  CUTLASS_HOST_DEVICE
  FMHAFwdEpilogue(Params const&, SharedStorage& shared_) : shared(shared_) {}

  // max is in log2 units (softmax scale already folded with log2(e)); returns natural-log LSE.
  CUTLASS_DEVICE static float make_lse(float max_log2, float sum) {
    constexpr float kLn2 = 0.69314718055994530942f;
    return sum > 0.0f ? (max_log2 + sycl::log2(sum)) * kLn2 : INFINITY;
  }

  template <bool SumIsReduced = false, typename QVCoord, typename FragSPRow>
  CUTLASS_DEVICE void operator()(
      TensorO2D const& O,    // Global O tensor: (q,v)
      FragA& tArA,           // O accumulator:   (q,v)
      FragARow& tA_max,      // Softmax row-wise max accumulator
      FragSPRow& tA_sum,     // Softmax row-wise partial sum (per-lane, deferred hreduce)
      QVCoord blk_qv,        // WG tile indices: (q,v)
      int thr_id,            // Work-item ID
      float v_scale = 1.0f,  // Per-tensor V dequant scale (fp8 path)
      ElementSink sink_val = ElementSink{},
      float* lse = nullptr,  // LSE row base for this (head, sequence); indexed by q row
      int lse_rows = 0) {
    using namespace cute;
    using ElementA = typename FragA::element_type;
    auto tA_sum_full = [&]() -> decltype(auto) {
      if constexpr (SumIsReduced)
        return (tA_sum);
      else
        return reduce<0, ReduceMode::Horizontal>(tA_sum, sycl::plus<void>{});
    }();

    // Reduce k-blocks of A and A_sum across WG, if needed.
    auto [rA, rA_max, rA_sum, active] = reduce_A(tArA, tA_max, tA_sum_full, thr_id);

    /* Some subgroups may not have any work to do; if so, quit early. */
    if (!active) return;

    if constexpr (Sink) {
      constexpr double kLog2e = 1.4426950408889634074;
      CUTLASS_PRAGMA_UNROLL
      for (int i = 0; i < rA_sum.size(); ++i) {
        if (rA_sum(i) != ElementA(0)) {
          rA_sum(i) += sycl::native::exp2(static_cast<ElementA>(sink_val * kLog2e) - rA_max(i));
        }
      }
    }

    if constexpr (ReduceK{} == _1{}) {
      if (lse != nullptr && get<1>(blk_qv) == 0) {
        auto cA = TiledMMAPV{}.get_slice(thr_id).partition_C(make_identity_tensor(select<0, 1>(TileShapePV{})));
        const int q_base = get<0>(blk_qv) * int(get<0>(TileShapeO{}));
        CUTLASS_PRAGMA_UNROLL
        for (int i = 0; i < size(cA); i++) {
          const int row = q_base + int(get<0>(cA(i)));
          if (get<1>(cA(i)) == 0 && row < lse_rows) {
            lse[row] = make_lse(broadcast<0>(rA_max, rA, i), broadcast<0>(rA_sum, rA, i));
          }
        }
      }
    }

    /* Complete softmax, dividing out sums. */
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < rA_sum.size(); i++) {
      if (rA_sum(i) == ElementA(0)) {
        continue;
      }
      if constexpr (CollectiveMainloop::PerTensorScale)
        rA_sum(i) = ElementA(v_scale) / rA_sum(i);
      else
        rA_sum(i) = ElementA(1) / rA_sum(i);
    }

    /* Tile output */
    Tensor cO = make_identity_tensor(O.shape());       // (q,v)
    Tensor gO = local_tile(cO, TileShapeO{}, blk_qv);  // (q,v)

    /* Prepare slices */
    TiledCopyO copy_o{O};
    auto thr_copy_o = copy_o.get_slice(thr_id);

    auto tOrO = thr_copy_o.partition_sg_fragment_S(gO);
    auto tOgO = thr_copy_o.partition_D(gO);

    /* Rescale + reorder*/
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < rA.size(); i++) {
      rA(i) *= broadcast<0>(rA_sum, rA, i);
    }
    cute::reorder(rA, tOrO);
    auto prepared_o = prepare_payloads(copy_o, tOgO);
    copy(copy_o, prepared_o, tOrO);
  }

  template <typename QVCoord, typename FragSPRow, typename TensorLSE2D>
  CUTLASS_DEVICE void operator()(
      TensorO2D const& O,
      FragA& tArA,
      FragARow& tA_max,
      FragSPRow& tA_sum,
      QVCoord blk_qv,
      int thr_id,
      const TensorLSE2D& exp_sums,
      const TensorLSE2D& max_logits,
      int idx_kv_split,
      int head_group_q,
      int num_kv_splits,
      bool is_single_split,
      float v_scale = 1.0f,
      float* lse = nullptr,  // LSE base for the first q head of this group (no-reduce path only)
      int lse_head_stride = 0) {
    using namespace cute;
    using ElementA = typename FragA::element_type;
    auto tA_sum_full = reduce<0, ReduceMode::Horizontal>(tA_sum, sycl::plus<void>{});
    auto [rA, rA_max, rA_sum, active] = reduce_A(tArA, tA_max, tA_sum_full, thr_id);
    auto write_row_stats = [&](int row, ElementA row_max, ElementA row_sum) {
      if (is_single_split) {
        // O is already normalized here; sum=1 keeps the reduce a pass-through while
        // max carries the full log2-domain LSE so the reduce kernel can recover it.
        const bool has_sum = row_sum > ElementA(0);
        exp_sums(row, idx_kv_split) = ElementA(1);
        max_logits(row, idx_kv_split) = has_sum ? row_max + sycl::log2(row_sum) : ElementA(0);
        for (int s = 1; s < num_kv_splits; ++s) {
          exp_sums(row, s) = ElementA(0);
        }
      } else if (num_kv_splits > 1) {
        exp_sums(row, idx_kv_split) = row_sum;
        max_logits(row, idx_kv_split) = row_max;
      } else if (lse != nullptr) {
        lse[row * lse_head_stride] = make_lse(row_max, row_sum);
      }
    };
    if constexpr (ReduceK{} == _1{}) {
      // Map fragment elements to tile rows; thr_id == row only holds for 16 rows per subgroup.
      auto cA = TiledMMAPV{}.get_slice(thr_id).partition_C(make_identity_tensor(select<0, 1>(TileShapePV{})));
      CUTLASS_PRAGMA_UNROLL
      for (int i = 0; i < size(cA); i++) {
        const int row = int(get<0>(cA(i)));
        if (get<1>(cA(i)) == 0 && row < head_group_q) {
          write_row_stats(row, broadcast<0>(rA_max, rA, i), broadcast<0>(rA_sum, rA, i));
        }
      }
    } else if (thr_id < head_group_q) {
      write_row_stats(thr_id, rA_max(0), rA_sum(0));
    }
    if (!active) return;
    if (is_single_split || num_kv_splits <= 1) {
      // The split-K reduce kernel applies v_scale itself whenever it runs (num_kv_splits > 1).
      const ElementA o_scale = is_single_split ? ElementA(1) : ElementA(v_scale);
      CUTLASS_PRAGMA_UNROLL
      for (int i = 0; i < rA_sum.size(); ++i) {
        rA_sum(i) = o_scale / rA_sum(i);
      }
      CUTLASS_PRAGMA_UNROLL
      for (int i = 0; i < rA.size(); ++i) {
        rA(i) *= broadcast<0>(rA_sum, rA, i);
      }
    }

    Tensor cO = make_identity_tensor(O.shape());
    Tensor gO = local_tile(cO, TileShapeO{}, blk_qv);
    TiledCopyO copy_o{O};
    auto thr_copy_o = copy_o.get_slice(thr_id);
    auto tOrO = thr_copy_o.partition_sg_fragment_S(gO);
    auto tOgO = thr_copy_o.partition_D(gO);
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < rA.size(); ++i) {
      ElementA value = rA(i);
      rA(i) = value == value ? value : ElementA(0);
    }
    cute::reorder(rA, tOrO);
    auto prepared_o = prepare_payloads(copy_o, tOgO);
    copy(copy_o, prepared_o, tOrO);
  }

  // Reduce k-blocks of A and A_sum across WG, if needed.
  // Note that each k block has its own scale factor based on A_max,
  //   so A/A_sum contributions need to be rescaled to match.
  template <typename FragA, typename FragARow, typename FragSPRow>
  CUTLASS_DEVICE decltype(auto) reduce_A(
      FragA& tArA,        // O accumulator:   (q,v)
      FragARow& tA_max,   // Softmax row-wise max accumulator
      FragSPRow& tA_sum,  // Softmax row-wise partial sum (per-lane)
      int thr_id) {       // Work-item ID

    using namespace sycl::ext::oneapi::this_work_item;

    if constexpr (ReduceK{} == _1{}) {
      return std::make_tuple(tArA, tA_max, tA_sum, true);
    } else {
      /* Identify A tile ID and k block for this subgroup. */
      auto thr_vak = group<1, 3>(TiledMMAPV{}.get_thr_layout_vmnk()).get_flat_coord(assert_uniform(thr_id));
      auto a_tile = get<1>(thr_vak);
      auto k_blk = get<2>(thr_vak);

      /* Set up SLM tensors and partition A tiles among participating subgroups */
      auto shape_A = append(append(SGTileShapeA{}, ReduceK{}), SGPerWG{} / ReduceK{});
      auto shape_A_row = make_shape(get<0>(SGTileShapeO{}), shape(ReduceSGLayout{}), ReduceK{}, SGPerWG{} / ReduceK{});

      /* Physical layouts, with sub-tile modes broken out */
      auto sA_layout = group<2, 4>(flat_divide(make_ordered_layout(shape_A, Step<_1, _0, _2, _3>{}), SGTileShapeO{}));
      auto sA_row_stride =
          make_stride(_1{}, make_stride(get<0>(shape_A_row), _0{}), AlignedSGTileA_Q{}, AlignedSGTileA_Q{} * ReduceK{});
      auto sA_row_layout = make_layout(shape_A_row, sA_row_stride);

      /* Coordinate layouts, with sub-tile modes broken out */
      auto basis2 = make_basis_like(SGTileShapeO{});
      auto sA_coords = make_layout(
          append(SGTileShapeO{}, shape(ReduceSGLayout{})), append(basis2, product_each(zip(SGTileShapeO{}, basis2))));

      auto basis1 = make_basis_like(take<0, 1>(SGTileShapeO{}));
      auto sA_row_coords = make_layout(
          append(take<0, 1>(SGTileShapeO{}), shape(ReduceSGLayout{})),
          append(basis1, make_stride(get<0>(product_each(zip(take<0, 1>(SGTileShapeO{}), basis1))), _0{})));

      auto sA = make_tensor(make_smem_ptr<ElementA>(&shared.a_data), sA_layout);  // (q,v,rblk_dst,rblk_src,a_tile)
      auto sA_max =
          make_tensor(make_smem_ptr<ElementA>(&shared.a_max_data), sA_row_layout);  // (q,rblk_dst,rblk_src,a_tile)
      auto sA_sum =
          make_tensor(make_smem_ptr<ElementA>(&shared.a_sum_data), sA_row_layout);  // (q,rblk_dst,rblk_src,a_tile)

      /* Write my contributions to SLM. */
      copy_block_r2s(tA_max, sA_max(_, _, k_blk, a_tile), sA_row_coords);
      barrier_arrive(ScopeWorkgroup, SemanticsRelease | SemanticsWGMemory);
      copy_block_r2s(tA_sum, sA_sum(_, _, k_blk, a_tile), sA_row_coords);
      copy_block_r2s(tArA, sA(_, _, _, k_blk, a_tile), sA_coords);

      bool active = (k_blk < size(ReduceSGLayout{})) || (ReduceK{} == size(ReduceSGLayout{}));  // help compiler out

      /* Wait for maxima to be available, signal other data available */
      barrier_wait(ScopeWorkgroup, SemanticsAcquire | SemanticsWGMemory);
      barrier_arrive(ScopeWorkgroup, SemanticsRelease | SemanticsWGMemory);

      ReduceFragA rA;
      ReduceFragARow rA_sum, rA_max, rA_kmax[ReduceK{}];

      if (active) {
        /* Read A_max back from SLM and reduce. */
        CUTLASS_PRAGMA_UNROLL
        for (int kr = 0; kr < ReduceK{}; kr++) {
          copy_block_s2r(sA_max(_, k_blk, kr, a_tile), sA_row_coords(_, 0), rA_kmax[kr]);
        }

        rA_max = rA_kmax[0];
        for (int kr = 1; kr < ReduceK{}; kr++) {
          CUTLASS_PRAGMA_UNROLL
          for (int i = 0; i < rA_max.size(); i++)
            rA_max(i) = sycl::max(rA_max(i), rA_kmax[kr](i));
        }

        /* Calculate scale factors for aligning per-block maxima. */
        for (int kr = 0; kr < ReduceK{}; kr++) {
          CUTLASS_PRAGMA_UNROLL
          for (int i = 0; i < rA_max.size(); i++)
            rA_kmax[kr](i) = sycl::native::exp2(rA_kmax[kr](i) - rA_max(i));
        }
      }

      /* Wait for A/A_sum data to be available */
      barrier_wait(ScopeWorkgroup, SemanticsAcquire | SemanticsWGMemory);

      if (active) {
        /* Read A/A_sum back from SLM, align scaling to new maxima, and reduce. */
        clear(rA_sum);

        CUTLASS_PRAGMA_UNROLL
        for (int kr = 0; kr < ReduceK{}; kr++) {
          ReduceFragARow rA_sum_read;
          copy_block_s2r(sA_sum(_, k_blk, kr, a_tile), sA_row_coords(_, 0), rA_sum_read);

          CUTLASS_PRAGMA_UNROLL
          for (int i = 0; i < rA_sum_read.size(); i++) {
            rA_sum(i) += rA_sum_read(i) * rA_kmax[kr](i);
          }
        }

        clear(rA);

        CUTLASS_PRAGMA_UNROLL
        for (int kr = 0; kr < ReduceK{}; kr++) {
          ReduceFragA rA_read;
          copy_block_s2r(sA(_, _, k_blk, kr, a_tile), sA_coords(_, _, 0), rA_read);

          CUTLASS_PRAGMA_UNROLL
          for (int i = 0; i < rA_read.size(); i++) {
            rA(i) += rA_read(i) * broadcast<0>(rA_kmax[kr], rA, i);
          }
        }
      }
      return std::make_tuple(rA, rA_max, rA_sum, active);
    }
  }
};

}  // namespace cutlass::fmha::collective
