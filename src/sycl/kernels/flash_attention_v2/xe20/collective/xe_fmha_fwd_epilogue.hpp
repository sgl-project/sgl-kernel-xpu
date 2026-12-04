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

#include "cute/algorithm/subgroup_algorithms.hpp"
#include "cute/algorithm/tensor_algorithms.hpp"
#include "cutlass/cutlass.h"
#include "cutlass/detail/layout.hpp"
#include "cutlass/epilogue/collective/collective_epilogue.hpp"
#include "cutlass/epilogue/collective/detail.hpp"
#include "cutlass/epilogue/dispatch_policy.hpp"
#include "sycl/Utils.h"
#include "sycl/comm/copy_block_slm.hpp"

namespace cutlass::fmha::collective {

using namespace cute;

template <
    class CollectiveMainloop,  // Attention mainloop
    class TileShapeO_,         // Shape of output tile, may be larger than P*V GEMM
    class TensorO_,            // 2D slice of global output tensor
    class TiledCopyO_ = void,  // Optional TiledCopy for loading O
    bool Sink_ = false,        // Whether to add a sink token to the softmax denominator
    // PackGQA: the M tile holds the head_group_q query heads of one GQA group
    // (decode only). Each packed row is a distinct query head with its own sink
    // logit, so the sink is applied per row. Default false keeps prefill and
    // non-packed decode on the scalar (per-head) path.
    bool PackGQA_ = false,
    // LSE: when false, the epilogue skips writing softmax_lse.
    // Defaults to false; every instantiation site threads the flag explicitly.
    bool LSE_ = false>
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

  // Sink support
  static constexpr bool Sink = Sink_;
  static constexpr bool LSE = LSE_;
  using ElementSink = typename CollectiveMainloop::TensorQ::element_type;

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

  static auto default_tiled_copy_O_helper() {
    if constexpr (ReduceK{} == _1{})
      return make_block_2d_copy_D(TiledMMAPV{}, TensorO2D{});
    else
      return make_block_2d_copy_D_subtiled(TiledMMAPV{}, ReduceFragA{}.tv_layout(), ReduceSGLayout{}, TensorO2D{});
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
  static constexpr Params to_underlying_arguments([[maybe_unused]] Arguments const& args, void* /* workspace */) {
    return {};
  }

  CUTLASS_HOST_DEVICE static bool can_implement(Arguments const&) {
    return true;
  }

  CUTLASS_HOST_DEVICE
  FMHAFwdEpilogue(Params const&, SharedStorage& shared_) : shared(shared_) {}

  template <typename QVCoord>
  CUTLASS_DEVICE void operator()(
      TensorO2D const& O,                     // Global O tensor: (q,v)
      FragA& tArA,                            // O accumulator:   (q,v)
      FragARow& tA_max,                       // Softmax row-wise max accumulator
      FragARow& tA_sum,                       // Softmax row-wise sum accumulator
      QVCoord blk_qv,                         // WG tile indices: (q,v)
      int thr_id,                             // Work-item ID
      float scale_v = 1.0f,                   // Per-tensor V dequant scale (fp8 path)
      ElementSink sink_val = ElementSink{},   // Per-head sink logit (non-packed, used when Sink==true)
      const ElementSink* sink_ptr = nullptr,  // Per-row sink logits base (PackGQA, used when Sink==true)
      int head_group_q = 0,                   // # packed query heads in the M tile (PackGQA)
      // Optional softmax LSE output (natural-log log-sum-exp), row-major
      // (num_heads_q, total_q). Null => don't write. LSE is written in
      // output-element space at the v==0 column so each query row is emitted
      // exactly once.
      float* lse_ptr = nullptr,     // Base pointer of softmax_lse, or null
      int64_t lse_head_stride = 0,  // Row stride (= total_q)
      int lse_q_base = 0,           // Query-token base (non-packed: batch offset; packed: this token)
      int lse_head_base = 0,        // Head base (non-packed: q head; packed: head*head_group_q)
      // Number of VALID query rows in this tile (non-packed only). The Q tile is
      // padded up to TileShapeQK's M extent, so rows [seq_len_qo, TileM) are
      // padding whose softmax state is degenerate (denom == seq_len_k, max == 0,
      // i.e. LSE == log(seq_len_k)). Without this bound the per-row LSE store
      // writes those padding rows at qtok = lse_q_base + row, which spills past
      // this batch's tokens and corrupts other heads' rows in the row-major
      // (num_heads_q, total_q) buffer. -1 => unbounded (legacy callers).
      int lse_num_rows = -1) {
    using namespace cute;
    using ElementA = typename FragA::element_type;
    // ln(2): converts the log2-domain row max back to the natural log used by LSE.
    constexpr float kRcpLog2e = 0.6931471805599453f;

    // Reduce k-blocks of A and A_sum across WG, if needed.
    auto [rA, rA_max_local, rA_sum, active] = reduce_A(tArA, tA_max, tA_sum, thr_id);

    /* Some subgroups may not have any work to do; if so, quit early. */
    if (!active) return;

    /* Non-packed sink (prefill / MHA decode): every row in this tile belongs to
       the SAME query head, so a single scalar sink applies to all rows. Add
       exp2(sink_val * log2e - row_max) to each row's running sum. */
    if constexpr (Sink && !PackGQA_) {
      constexpr double kLog2e = 1.4426950408889634074;
      CUTLASS_PRAGMA_UNROLL
      for (int i = 0; i < rA_sum.size(); i++) {
        // Only add sink if this row has at least some unmasked KV tokens (sum != 0).
        // Fully-masked rows have sum==0 and max==lowest(), so skipping prevents overflow.
        if (rA_sum(i) != ElementA(0)) {
          rA_sum(i) += sycl::native::exp2(static_cast<ElementA>(sink_val * kLog2e) - rA_max_local(i));
        }
      }
    }

    /* Tile output coordinates. cO/gO are identity tensors, so tOgO exposes the
       (q,v) coordinate of each output fragment element. */
    Tensor cO = make_identity_tensor(O.shape());       // (q,v)
    Tensor gO = local_tile(cO, TileShapeO{}, blk_qv);  // (q,v)

    /* Prepare slices */
    TiledCopyO copy_o{O};
    auto thr_copy_o = copy_o.get_slice(thr_id);

    auto tOrO = thr_copy_o.partition_sg_fragment_S(gO);
    auto tOgO = thr_copy_o.partition_D(gO);

    if constexpr (Sink && PackGQA_) {
      /* Packed-GQA decode stacks head_group_q distinct query heads into the row
         dimension, so each row needs its OWN sink logit. Unlike the split-decode
         epilogue, the general mainloop's reduced row fragment does NOT preserve
         the query-head order across (subgroup, lane), so we cannot index the
         sink by lane. Instead fold the per-row sink into the denominator in
         OUTPUT-element space, where tOgO gives each element's q coordinate
         (= query head within the KV group). Build the per-element denominator
         (sum of weights) and row max in the A layout via broadcast<0>, reorder
         both into the output fragment layout, then divide each element by
         (sum_w + sink_term) using that element's own head. */
      constexpr double kLog2e = 1.4426950408889634074;
      auto denom_e = rA;  // per-element softmax denominator (sum of weights)
      auto max_e = rA;    // per-element row max
      CUTLASS_PRAGMA_UNROLL
      for (int i = 0; i < rA.size(); i++) {
        denom_e(i) = broadcast<0>(rA_sum, rA, i);
        max_e(i) = broadcast<0>(rA_max_local, rA, i);
      }
      // Keep numerator / denominator / row max in float (ElementA); the output
      // fragment tOrO is ElementO (e.g. bf16), so doing the division there would
      // round the denominator and degrade accuracy. Only the final result casts
      // to ElementO when written into tOrO. reorder() requires SubgroupTensor
      // destinations, so wrap the float fragments with tOrO's TV layout.
      auto tv = tOrO.tv_layout();
      auto tO_num = make_subgroup_tensor(make_fragment_like<ElementA>(tOrO.layout()), tv);
      auto tO_denom = make_subgroup_tensor(make_fragment_like<ElementA>(tOrO.layout()), tv);
      auto tO_max = make_subgroup_tensor(make_fragment_like<ElementA>(tOrO.layout()), tv);
      reorder(rA, tO_num);  // un-normalized accumulator in output layout
      reorder(denom_e, tO_denom);
      reorder(max_e, tO_max);

      CUTLASS_PRAGMA_UNROLL
      for (int j = 0; j < int(tO_num.size()); j++) {
        ElementA denom = tO_denom(j);
        int head_off = int(get<0>(tOgO(j)));
        // Guard against padded rows (qg_sz rounded up beyond head_group_q).
        if (head_off < head_group_q) {
          ElementA sink_term = sycl::native::exp2(static_cast<ElementA>(sink_ptr[head_off] * kLog2e) - tO_max(j));
          if (sycl::isfinite(sink_term)) {
            denom += sink_term;
          }
        }
        // Emit the natural-log LSE once per query head (at the v==0 column).
        if constexpr (LSE) {
          if (int(get<1>(blk_qv)) == 0 && int(get<1>(tOgO(j))) == 0 && head_off < head_group_q) {
            float d = float(denom);
            float lse = (d > 0.f) ? (float(tO_max(j)) * kRcpLog2e + sycl::log(d)) : -INFINITY;
            lse_ptr[(lse_head_base + head_off) * lse_head_stride + lse_q_base] = lse;
          }
        }
        // Rows that attend to no (unmasked) keys have denom==0 -> emit 0, not NaN.
        ElementA outv = (denom != ElementA(0)) ? (tO_num(j) / denom) : ElementA(0);
        //  For an fp8 KV cache the per-tensor V dequant scale is folded in here
        //  (O = scale_v * (P @ V_fp8) / sum), avoiding a per-element V scale in the
        //  mainloop GEMM2.
        if constexpr (CollectiveMainloop::Fp8KV) {
          outv *= ElementA(scale_v);
        }
        tOrO(j) = static_cast<ElementO>(outv);
      }
      copy(copy_o, tOrO, tOgO);
    } else {
      /* Complete softmax, dividing out sums. Rows whose denominator is exactly
         zero attend to no (unmasked) keys -- e.g. a batch with zero KV length --
         so emit 0 instead of NaN to match the reference implementation.
         For an fp8 KV cache the per-tensor V dequant scale is folded in here
         (O = scale_v * (P @ V_fp8) / sum), avoiding a per-element V scale in the
         mainloop GEMM2. */
      // Emit the natural-log LSE in output-element space (before rA_sum is
      // overwritten by its reciprocal). Each query row writes exactly once, at
      // the v==0 column. Works for both non-packed (prefill / MHA decode) and
      // non-sink PackGQA decode tiles.
      if constexpr (LSE) {
        auto denom_e = rA;  // per-element softmax denominator (sum of weights)
        auto max_e = rA;    // per-element row max
        CUTLASS_PRAGMA_UNROLL
        for (int i = 0; i < rA.size(); i++) {
          denom_e(i) = broadcast<0>(rA_sum, rA, i);
          max_e(i) = broadcast<0>(rA_max_local, rA, i);
        }
        auto tv = tOrO.tv_layout();
        auto tO_denom = make_subgroup_tensor(make_fragment_like<ElementA>(tOrO.layout()), tv);
        auto tO_max = make_subgroup_tensor(make_fragment_like<ElementA>(tOrO.layout()), tv);
        reorder(denom_e, tO_denom);
        reorder(max_e, tO_max);
        CUTLASS_PRAGMA_UNROLL
        for (int j = 0; j < int(tO_denom.size()); j++) {
          if (int(get<1>(blk_qv)) != 0 || int(get<1>(tOgO(j))) != 0) continue;
          int row = int(get<0>(tOgO(j)));
          int h, qtok;
          if constexpr (PackGQA_) {
            if (row >= head_group_q) continue;
            h = lse_head_base + row;
            qtok = lse_q_base;
          } else {
            // Skip padding rows beyond the real query length (see lse_num_rows).
            if (lse_num_rows >= 0 && row >= lse_num_rows) continue;
            h = lse_head_base;
            qtok = lse_q_base + row;
          }
          float d = float(tO_denom(j));
          float lse = (d > 0.f) ? (float(tO_max(j)) * kRcpLog2e + sycl::log(d)) : -INFINITY;
          lse_ptr[int64_t(h) * lse_head_stride + qtok] = lse;
        }
      }
      CUTLASS_PRAGMA_UNROLL
      for (int i = 0; i < rA_sum.size(); i++) {
        if constexpr (CollectiveMainloop::LocalMask || CollectiveMainloop::CausalMask) {
          rA_sum(i) = safe_recip(rA_sum(i));
        } else if constexpr (!CollectiveMainloop::PagedKV) {
          // seqused_k == 0 leaves a zero sum; other rows keep the exact division.
          rA_sum(i) = (rA_sum(i) != ElementA(0)) ? ElementA(1) / rA_sum(i) : ElementA(0);
        } else {
          rA_sum(i) = ElementA(1) / rA_sum(i);
        }
        if constexpr (CollectiveMainloop::Fp8KV) {
          rA_sum(i) *= ElementA(scale_v);
        }
      }

      CUTLASS_PRAGMA_UNROLL
      for (int i = 0; i < rA.size(); i++)
        rA(i) *= broadcast<0>(rA_sum, rA, i);

      /* Reorder tile and write out */
      reorder(rA, tOrO);
      copy(copy_o, tOrO, tOgO);
    }
  }

  // Reduce k-blocks of A and A_sum across WG, if needed.
  // Note that each k block has its own scale factor based on A_max,
  //   so A/A_sum contributions need to be rescaled to match.
  template <typename FragA, typename FragARow>
  CUTLASS_DEVICE decltype(auto) reduce_A(
      FragA& tArA,       // O accumulator:   (q,v)
      FragARow& tA_max,  // Softmax row-wise max accumulator
      FragARow& tA_sum,  // Softmax row-wise sum accumulator
      int thr_id) {      // Work-item ID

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

      auto sA_layout = group<2, 4>(flat_divide(make_ordered_layout(shape_A, Step<_1, _0, _2, _3>{}), SGTileShapeO{}));
      auto sA_row_stride =
          make_stride(_1{}, make_stride(get<0>(shape_A_row), _0{}), AlignedSGTileA_Q{}, AlignedSGTileA_Q{} * ReduceK{});
      auto sA_row_layout = make_layout(shape_A_row, sA_row_stride);

      auto basis2 = make_basis_like(SGTileShapeO{});
      auto sA_coords = make_layout(
          append(SGTileShapeO{}, shape(ReduceSGLayout{})), append(basis2, product_each(zip(SGTileShapeO{}, basis2))));

      auto sA = make_tensor(make_smem_ptr<ElementA>(&shared.a_data), sA_layout);  // (q,v,rblk_dst,rblk_src,a_tile)
      auto sA_max =
          make_tensor(make_smem_ptr<ElementA>(&shared.a_max_data), sA_row_layout);  // (q,rblk_dst,rblk_src,a_tile)
      auto sA_sum =
          make_tensor(make_smem_ptr<ElementA>(&shared.a_sum_data), sA_row_layout);  // (q,rblk_dst,rblk_src,a_tile)

      /* Write my contributions to SLM. */
      // Row (max/sum) copies use the 2-arg flat overload; only the 2D accumulator
      // (tArA/sA) needs the coordinate-aware 3-arg overload.
      copy_block_r2s(tA_max, sA_max(_, _, k_blk, a_tile));
      barrier_arrive(ScopeWorkgroup, SemanticsRelease | SemanticsWGMemory);
      copy_block_r2s(tA_sum, sA_sum(_, _, k_blk, a_tile));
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
          copy_block_s2r(sA_max(_, k_blk, kr, a_tile), rA_kmax[kr]);
        }

        rA_max = rA_kmax[0];
        for (int kr = 1; kr < ReduceK{}; kr++) {
          CUTLASS_PRAGMA_UNROLL
          for (int i = 0; i < rA_max.size(); i++) {
            rA_max(i) = sycl::max(rA_max(i), rA_kmax[kr](i));
          }
        }

        /* Calculate scale factors for aligning per-block maxima. */
        for (int kr = 0; kr < ReduceK{}; kr++) {
          CUTLASS_PRAGMA_UNROLL
          for (int i = 0; i < rA_kmax[kr].size(); i++) {
            rA_kmax[kr](i) = sycl::native::exp2(rA_kmax[kr](i) - rA_max(i));
          }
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
          copy_block_s2r(sA_sum(_, k_blk, kr, a_tile), rA_sum_read);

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

template <
    class CollectiveMainloop,  // Attention mainloop
    class TileShapeO_,         // Shape of output tile, may be larger than P*V GEMM
    class TensorO_,            // 2D slice of global output tensor
    class TensorLSE_ = void,   // Optional tensor for storing intermediate exp
                               // sums and max logits
    class TiledCopyO_ = void,  // Optional TiledCopy for loading O
    bool Sink_ = false,        // Whether to sink softmax into epilogue
    bool LSE_ = false>         // Whether to emit softmax log-sum-exp
class DecodeFwdEpilogue {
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

  using TensorLSE = TensorLSE_;
  using TensorLSE2D = conditional_t<
      is_void_v<TensorLSE_>,
      void,
      decltype(TensorLSE_{}(append<rank_v<TensorLSE_>>(make_coord(_, _), 0)))>;
  using ElementLSE = conditional_t<is_void_v<TensorLSE_>, void, typename TensorLSE_::value_type>;

  using FragA = typename CollectiveMainloop::FragA;
  using FragARow = typename CollectiveMainloop::FragARow;
  using ElementA = typename FragA::value_type;

  // softmax sink, same dtype
  static constexpr bool Sink = Sink_;
  // Whether to emit the softmax log-sum-exp output.
  static constexpr bool LSE = LSE_;
  using ElementSink = typename CollectiveMainloop::TensorQ::element_type;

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

  static auto default_tiled_copy_O_helper() {
    if constexpr (ReduceK{} == _1{})
      return make_block_2d_copy_D(TiledMMAPV{}, TensorO2D{});
    else
      return make_block_2d_copy_D_subtiled(TiledMMAPV{}, ReduceFragA{}.tv_layout(), ReduceSGLayout{}, TensorO2D{});
  }

  using DefaultTiledCopyO = decltype(default_tiled_copy_O_helper());
  using TiledCopyO = conditional_t<is_void_v<TiledCopyO_>, DefaultTiledCopyO, TiledCopyO_>;

  // Stateless design -- no arguments or parameters.
  struct Arguments {};
  struct Params {};

  // Shared memory storage
  // Note sum/max tiles are padded to 16 elements, due to limitations in CuTe
  // block load infrastructure.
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
  static constexpr Params to_underlying_arguments([[maybe_unused]] Arguments const& args, void* /* workspace */) {
    return {};
  }

  CUTLASS_HOST_DEVICE static bool can_implement(Arguments const&) {
    return true;
  }

  CUTLASS_HOST_DEVICE
  DecodeFwdEpilogue(Params const&, SharedStorage& shared_) : shared(shared_) {}

  template <typename QVCoord>
  CUTLASS_DEVICE void operator()(
      TensorO2D const& O,      // Global O tensor: (q,v)
      FragA& tArA,             // O accumulator:   (q,v)
      FragARow& tA_max,        // Softmax row-wise max accumulator
      FragARow& tA_sum,        // Softmax row-wise sum accumulator
      QVCoord blk_qv,          // WG tile indices: (q,v)
      int thr_id,              // Work-item ID
      float scale_v = 1.0f) {  // Per-tensor V dequant scale (fp8 path)

    using namespace cute;
    using ElementA = typename FragA::element_type;

    // Reduce k-blocks of A and A_sum across WG, if needed.
    auto [rA, rA_max_unused, rA_sum, active] = reduce_A(tArA, tA_max, tA_sum, thr_id);

    /* Some subgroups may not have any work to do; if so, quit early. */
    if (!active) return;

    /* Complete softmax, dividing out sums. Rows whose denominator is exactly
       zero attend to no (unmasked) keys -- e.g. a batch with zero KV length --
       so emit 0 instead of NaN to match the reference implementation..
       FP8 KV cache: the per-tensor V dequant scale (O = scale_v * (P @ V_fp8) /
       sum) is folded into the 1/rA_sum reciprocal, so the output is scaled in
       the same multiply that normalizes it instead of a separate pass. */
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < rA_sum.size(); i++) {
      if constexpr (CollectiveMainloop::LocalMask || CollectiveMainloop::CausalMask) {
        rA_sum(i) = safe_recip(rA_sum(i));
      } else {
        rA_sum(i) = ElementA(1) / rA_sum(i);
      }
      if constexpr (CollectiveMainloop::Fp8KV) {
        rA_sum(i) *= ElementA(scale_v);
      }
    }

    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < rA.size(); i++)
      rA(i) *= broadcast<0>(rA_sum, rA, i);

    /* Tile output */
    Tensor cO = make_identity_tensor(O.shape());       // (q,v)
    Tensor gO = local_tile(cO, TileShapeO{}, blk_qv);  // (q,v)

    /* Prepare slices */
    TiledCopyO copy_o{O};
    auto thr_copy_o = copy_o.get_slice(thr_id);

    auto tOrO = thr_copy_o.partition_sg_fragment_S(gO);
    auto tOgO = thr_copy_o.partition_D(gO);

    /* Reorder tile and write out */
    reorder(rA, tOrO);
    copy(copy_o, tOrO, tOgO);
  }

  // splitK version
  template <typename QVCoord, class TensorSink>
  CUTLASS_DEVICE void operator()(
      TensorO2D const& O,             // Global O tensor: (q,v)
      FragA& tArA,                    // O accumulator:   (q,v)
      FragARow& tA_max,               // Softmax row-wise max accumulator
      FragARow& tA_sum,               // Softmax row-wise sum accumulator
      QVCoord blk_qv,                 // WG tile indices: (q,v)
      int thr_id,                     // Work-item ID
      float scale_v,                  // Per-tensor V dequant scale (fp8 path)
      const TensorLSE2D& exp_sums,    // Global exp sum tensor
      const TensorLSE2D& max_logits,  // Global max logits tensor
      int idx_kv_split,
      int head_group_q,
      TensorSink& tSink,  // Sink for current head
      int num_kv_splits,
      bool is_single_split,
      // Optional softmax LSE output (natural log). Written only for
      // single-split sequences; multi-split LSE is produced by ReduceSplitK.
      float* lse_ptr = nullptr,     // Base pointer of softmax_lse, or null
      int64_t lse_head_stride = 0,  // Row stride (= total_q)
      int lse_q_base = 0,           // Query-token index for this decode step
      int lse_head_base = 0) {      // Head base (= head * head_group_q)
    using namespace cute;
    using ElementA = typename FragA::element_type;

    // Reduce k-blocks of A and A_sum across WG, if needed.
    int sg_id = thr_id / intel::sg_size;
    if constexpr (Sink) {
      constexpr double kLog2e = 1.4426950408889634074;
      if (idx_kv_split == 0 && sg_id == 0 && thr_id < head_group_q) {
        const ElementA s = static_cast<ElementA>(tSink(thr_id) * kLog2e);
        if (tA_sum(0) != ElementA(0)) {
          // This split holds in-window tokens for the row: add the sink
          // relative to the partial max; reduce_A rescales it to the global max.
          tA_sum(0) += sycl::native::exp2(s - tA_max(0));
        } else {
          // No in-window tokens in this split's k-blocks for the row. Seed the
          // max with the sink logit and the sum with exp2(s - s) = 1 so the
          // sink survives the reduction at the true global max instead of being
          // dropped (shrunk denominator) or overflowing to NaN. Sink is still
          // only injected once, in idx_kv_split == 0.
          tA_max(0) = s;
          tA_sum(0) = ElementA(1);
        }
      }
    }

    auto [rA, rA_max, rA_sum, active] = reduce_A(tArA, tA_max, tA_sum, thr_id);

    // Always store exp sum and max logits for current KV split.
    // assume seq_len_qo == 1
    if (thr_id < head_group_q) {
      if (is_single_split) {
        // Sentinel values: make ReduceSplitK a pass-through copy.
        exp_sums(thr_id, idx_kv_split) = ElementA(1);
        max_logits(thr_id, idx_kv_split) = ElementA(0);
      } else if (num_kv_splits > 1) {
        exp_sums(thr_id, idx_kv_split) = rA_sum(0);
        max_logits(thr_id, idx_kv_split) = rA_max(0);
      }
    }

    // Single-split sequences are normalized here (ReduceSplitK is a pass-through
    // for them), so emit their LSE directly. Multi-split LSE is written by
    // ReduceSplitK after the cross-split reduction.
    if constexpr (LSE) {
      if (int(get<1>(blk_qv)) == 0 && thr_id < head_group_q && (is_single_split || num_kv_splits <= 1)) {
        constexpr float kRcpLog2e = 0.6931471805599453f;  // ln(2)
        float d = float(rA_sum(0));
        float lse = (d > 0.f) ? (float(rA_max(0)) * kRcpLog2e + sycl::log(d)) : -INFINITY;
        lse_ptr[int64_t(lse_head_base + thr_id) * lse_head_stride + lse_q_base] = lse;
      }
    }

    /* Some subgroups may not have any work to do; if so, quit early. */
    if (!active) return;

    /* Complete softmax: normalize output for single-split sequences
       (so ReduceSplitK pass-through gives correct result).
       For multi-split, store unnormalized to avoid divide-multiply
       precision loss in the reduce roundtrip.
       FP8 KV cache: the per-tensor V dequant scale (O = scale_v * (P @ V_fp8) /
       sum) is folded into the 1/rA_sum reciprocal, so the output is scaled in
       the same multiply that normalizes it instead of a separate pass. */
    if (is_single_split || num_kv_splits <= 1) {
      CUTLASS_PRAGMA_UNROLL
      for (int i = 0; i < rA_sum.size(); i++) {
        if constexpr (CollectiveMainloop::Fp8KV)
          rA_sum(i) = ElementA(scale_v) / rA_sum(i);
        else
          rA_sum(i) = ElementA(1) / rA_sum(i);
      }

      CUTLASS_PRAGMA_UNROLL
      for (int i = 0; i < rA.size(); i++) {
        rA(i) *= broadcast<0>(rA_sum, rA, i);
      }
    } else if constexpr (CollectiveMainloop::Fp8KV) {
      CUTLASS_PRAGMA_UNROLL
      for (int i = 0; i < rA.size(); i++) {
        rA(i) *= ElementA(scale_v);
      }
    }

    /* Tile output */
    Tensor cO = make_identity_tensor(O.shape());       // (q,v)
    Tensor gO = local_tile(cO, TileShapeO{}, blk_qv);  // (q,v)

    /* Prepare slices */
    TiledCopyO copy_o{O};
    auto thr_copy_o = copy_o.get_slice(thr_id);

    auto tOrO = thr_copy_o.partition_sg_fragment_S(gO);
    auto tOgO = thr_copy_o.partition_D(gO);

    /* Reorder tile and write out */
    reorder(rA, tOrO);
    copy(copy_o, tOrO, tOgO);
  }

  // Reduce k-blocks of A and A_sum across WG, if needed.
  // Note that each k block has its own scale factor based on A_max,
  //   so A/A_sum contributions need to be rescaled to match.
  template <typename FragA, typename FragARow>
  CUTLASS_DEVICE decltype(auto) reduce_A(
      FragA& tArA,       // O accumulator:   (q,v)
      FragARow& tA_max,  // Softmax row-wise max accumulator
      FragARow& tA_sum,  // Softmax row-wise sum accumulator
      int thr_id) {      // Work-item ID

    using namespace sycl::ext::oneapi::this_work_item;

    if constexpr (ReduceK{} == _1{}) {
      return std::make_tuple(tArA, tA_max, tA_sum, true);
    } else {
      /* Identify A tile ID and k block for this subgroup. */
      auto thr_vak = group<1, 3>(TiledMMAPV{}.get_thr_layout_vmnk()).get_flat_coord(assert_uniform(thr_id));
      auto a_tile = get<1>(thr_vak);
      auto k_blk = get<2>(thr_vak);

      /* Set up SLM tensors and partition A tiles among participating subgroups
       */
      auto shape_A = append(append(SGTileShapeA{}, ReduceK{}), SGPerWG{} / ReduceK{});
      auto shape_A_row = make_shape(get<0>(SGTileShapeO{}), shape(ReduceSGLayout{}), ReduceK{}, SGPerWG{} / ReduceK{});

      /* Physical layouts, with sub_tile modes broken out */
      auto sA_layout = group<2, 4>(flat_divide(make_ordered_layout(shape_A, Step<_1, _0, _2, _3>{}), SGTileShapeO{}));
      auto sA_row_stride =
          make_stride(_1{}, make_stride(get<0>(shape_A_row), _0{}), AlignedSGTileA_Q{}, AlignedSGTileA_Q{} * ReduceK{});
      auto sA_row_layout = make_layout(shape_A_row, sA_row_stride);

      /* Coordinate layouts, with sub_tile modes broken out */
      auto basis2 = make_basis_like(SGTileShapeO{});
      auto sA_coords = make_layout(
          append(SGTileShapeO{}, shape(ReduceSGLayout{})), append(basis2, product_each(zip(SGTileShapeO{}, basis2))));

      auto sA = make_tensor(make_smem_ptr<ElementA>(&shared.a_data),
                            sA_layout);  // (q,v,rblk_dst,rblk_src,a_tile)
      auto sA_max = make_tensor(
          make_smem_ptr<ElementA>(&shared.a_max_data),
          sA_row_layout);  // (q,rblk_dst,rblk_src,a_tile)
      auto sA_sum = make_tensor(
          make_smem_ptr<ElementA>(&shared.a_sum_data),
          sA_row_layout);  // (q,rblk_dst,rblk_src,a_tile)

      /* Write my contributions to SLM. */
      // Row (max/sum) copies use the 2-arg flat overload; only the 2D accumulator
      // (tArA/sA) needs the coordinate-aware 3-arg overload.
      copy_block_r2s(tA_max, sA_max(_, _, k_blk, a_tile));
      barrier_arrive(ScopeWorkgroup, SemanticsRelease | SemanticsWGMemory);
      copy_block_r2s(tA_sum, sA_sum(_, _, k_blk, a_tile));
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
          copy_block_s2r(sA_max(_, k_blk, kr, a_tile), rA_kmax[kr]);
        }

        rA_max = rA_kmax[0];
        for (int kr = 1; kr < ReduceK{}; kr++) {
          CUTLASS_PRAGMA_UNROLL
          for (int i = 0; i < rA_max.size(); i++) {
            rA_max(i) = sycl::max(rA_max(i), rA_kmax[kr](i));
          }
        }

        /* Calculate scale factors for aligning per-block maxima. */
        for (int kr = 0; kr < ReduceK{}; kr++) {
          CUTLASS_PRAGMA_UNROLL
          for (int i = 0; i < rA_kmax[kr].size(); i++) {
            rA_kmax[kr](i) = sycl::native::exp2(rA_kmax[kr](i) - rA_max(i));
          }
        }
      }

      /* Wait for A/A_sum data to be available */
      barrier_wait(ScopeWorkgroup, SemanticsAcquire | SemanticsWGMemory);

      if (active) {
        /* Read A/A_sum back from SLM, align scaling to new maxima, and reduce.
         */
        clear(rA_sum);

        CUTLASS_PRAGMA_UNROLL
        for (int kr = 0; kr < ReduceK{}; kr++) {
          ReduceFragARow rA_sum_read;
          copy_block_s2r(sA_sum(_, k_blk, kr, a_tile), rA_sum_read);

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
