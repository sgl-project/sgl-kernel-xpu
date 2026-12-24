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

#include "cute/util/type_traits.hpp"
#include "cutlass/cutlass.h"
#include "cutlass/gemm/dispatch_policy.hpp"
#include "cutlass/gemm/gemm.h"
#include "cutlass/kernel_hardware_info.hpp"
#include "sycl/kernels/flash_attention_v2/xe20/collective/fmha_fusion.hpp"
#include "sycl/kernels/flash_attention_v2/xe20/collective/xe_fmha_fwd_epilogue.hpp"
#include "sycl/kernels/flash_attention_v2/xe20/collective/xe_fmha_fwd_mainloop.hpp"
#include "sycl/kernels/flash_attention_v2/xe20/kernel/xe_tile_scheduler.hpp"

namespace cutlass::fmha::kernel {

using namespace cute;

///////////////////////////////////////////////////////////////////////////////
template <bool IsVarLen_ = false>
struct FMHAProblemShape {
  using SeqLenType = cute::conditional_t<IsVarLen_, cutlass::fmha::collective::VariableLength, int>;
  int batch;
  int num_heads_q, num_heads_kv;
  SeqLenType seq_len_qo, seq_len_kv, seq_len_kv_cache;
  int head_size_qk, head_size_vo;
};

///////////////////////////////////////////////////////////////////////////////

template <
    class ProblemShape_,
    class CollectiveMainloop_,
    class CollectiveEpilogue_,
    class TileScheduler_,
    class VarLenQLayoutStep_,
    class VarLenKLayoutStep_,
    class VarLenVLayoutStep_,
    class VarLenOLayoutStep_ = VarLenQLayoutStep_,
    // PackGQA: fold the head_group_q query heads that share a KV head into the
    // M (q) tile, so a single work-group computes the whole GQA group for one
    // decode step. Only enabled by the decode runner for the plain attention
    // case (no causal/local mask, no sink); prefill keeps the default (false)
    // and is therefore unaffected.
    bool PackGQA_ = false,
    int StaticScoreMode_ = -1>
class XeFMHAFwdKernel {
 public:
  //
  // Type Aliases
  //
  using ProblemShape = ProblemShape_;
  using VariableLength = cutlass::fmha::collective::VariableLength;
  static constexpr bool is_var_len = cutlass::fmha::collective::is_variable_length_v<typename ProblemShape::SeqLenType>;

  template <int ScoreMode>
  using WithStaticScoreMode = XeFMHAFwdKernel<
      ProblemShape_,
      CollectiveMainloop_,
      CollectiveEpilogue_,
      TileScheduler_,
      VarLenQLayoutStep_,
      VarLenKLayoutStep_,
      VarLenVLayoutStep_,
      VarLenOLayoutStep_,
      PackGQA_,
      ScoreMode>;

  // Mainloop derived types
  using CollectiveMainloop = CollectiveMainloop_;
  using MainloopArguments = typename CollectiveMainloop::Arguments;
  using MainloopParams = typename CollectiveMainloop::Params;

  using TiledMMAQK = typename CollectiveMainloop::TiledMMAQK;
  using TiledMMAPV = typename CollectiveMainloop::TiledMMAPV;
  using TileShapeQK = typename CollectiveMainloop::TileShapeQK;
  using TileShapePV = typename CollectiveMainloop::TileShapePV;
  using SubgroupLayoutQK = typename CollectiveMainloop::SubgroupLayoutQK;
  using ElementQ = typename CollectiveMainloop::TensorQ::element_type;
  using ElementK = typename CollectiveMainloop::TensorK::element_type;
  using ElementV = typename CollectiveMainloop::TensorV::element_type;

  using StrideQ = decltype(stride(typename CollectiveMainloop::TensorQ{}));
  using StrideK = decltype(stride(typename CollectiveMainloop::TensorK{}));
  using StrideV = decltype(stride(typename CollectiveMainloop::TensorV{}));

  using SGPerWG = typename CollectiveMainloop::SGPerWG;

  using FragA = typename CollectiveMainloop::FragA;
  using FragARow = typename CollectiveMainloop::FragARow;

  // Tile scheduler derived types
  using TileScheduler = TileScheduler_;
  using TileSchedulerParams = typename TileScheduler::Params;

  // Epilogue derived types
  using CollectiveEpilogue = CollectiveEpilogue_;
  using EpilogueArguments = typename CollectiveEpilogue::Arguments;
  using EpilogueParams = typename CollectiveEpilogue::Params;

  using TileShapeO = typename CollectiveEpilogue::TileShapeO;
  using ElementO = typename CollectiveEpilogue::TensorO::element_type;
  using StrideO = decltype(stride(typename CollectiveEpilogue::TensorO{}));

  using ElementLSE = void;

  // Sink support from epilogue
  static constexpr bool Sink = CollectiveEpilogue::Sink;
  // Whether the epilogue emits softmax log-sum-exp.
  static constexpr bool LSE = CollectiveEpilogue::LSE;
  using ElementSink = typename CollectiveEpilogue::ElementSink;

  // Kernel level shared memory storage
  using MainloopSharedStorage = typename CollectiveMainloop::SharedStorage;
  using EpilogueSharedStorage = typename CollectiveEpilogue::SharedStorage;
  union SharedStorage {
    MainloopSharedStorage mainloop;
    EpilogueSharedStorage epilogue;
  };

  static constexpr int SharedStorageSize = is_empty_v<SharedStorage> ? size_t(0) : sizeof(SharedStorage);

  // Device side arguments
  struct KernelArguments {
    ProblemShape shape;
    const ElementQ* Q;
    StrideQ dQ;
    const ElementK* K;
    StrideK dK;
    const ElementV* V;
    StrideV dV;
    ElementO* O;
    StrideO dO;
    const ElementK* K_cache;
    StrideK dK_cache{};
    const ElementV* V_cache;
    StrideV dV_cache{};
    const ElementSink* sm_sink = nullptr;  // Per-head sink logits (nheads,), null if no sink
    // Per-batch skip mask for two-kernel mix-batch dispatch
    // If non-null, the tile loop skips batches where mask[idx_b] is true.
    const bool* skip_batch_mask = nullptr;
    // FP8 KV per-tensor dequant scales. Device pointers to the single descale
    // scalar; the kernel dereferences them on-device, so the caller never does
    // a host-side D2H sync (tensor.item()). Null => non-fp8 KV (scale = 1.0f).
    const float* scale_k_ptr = nullptr;
    const float* scale_v_ptr = nullptr;
    // Optional softmax LSE output (natural-log log-sum-exp), row-major
    // (num_heads_q, total_q). Null => don't write.
    float* softmax_lse = nullptr;
    int64_t lse_head_stride = 0;  // = total_q
    // ScoreBlock2D processes this contiguous Q-tile interval. Non-score paths
    // leave q_tile_count at -1 and use the complete Q extent.
    int q_tile_start = 0;
    int q_tile_count = -1;
  };
  using KernelParams = KernelArguments;

  struct Arguments {
    KernelArguments kernel{};
    MainloopArguments mainloop{};
    EpilogueArguments epilogue{};
    KernelHardwareInfo hw_info{};
    int num_kv_splits = -1;
    // Optional real lengths of each varlen q / k sequence (non-paged prefill only).
    const int* seqused_q = nullptr;
    const int* seqused_k = nullptr;
  };

  // Kernel entry point API
  struct Params {
    KernelParams kernel;
    MainloopParams mainloop;
    EpilogueParams epilogue;
    TileSchedulerParams scheduler;
    // Last, so every other field keeps its offset.
    const int* seqused_q = nullptr;
    const int* seqused_k = nullptr;
  };

  //
  // Methods
  //

  template <class ArgumentsT>
  static Params to_underlying_arguments(ArgumentsT const& args, void* workspace) {
    // When packing GQA into M, grid over KV heads instead of Q heads by reusing
    // the scheduler's num_heads_kv path (num_kv_splits == 1, no actual split).
    const int sched_num_kv_splits = PackGQA_ ? 1 : -1;
    KernelParams kernel_params{
        args.kernel.shape,
        args.kernel.Q,
        args.kernel.dQ,
        args.kernel.K,
        args.kernel.dK,
        args.kernel.V,
        args.kernel.dV,
        args.kernel.O,
        args.kernel.dO,
        args.kernel.K_cache,
        args.kernel.dK_cache,
        args.kernel.V_cache,
        args.kernel.dV_cache,
        args.kernel.sm_sink,
        args.kernel.skip_batch_mask,
        args.kernel.scale_k_ptr,
        args.kernel.scale_v_ptr,
        args.kernel.softmax_lse,
        args.kernel.lse_head_stride,
        args.kernel.q_tile_start,
        args.kernel.q_tile_count};
    auto scheduler_params =
        TileScheduler::to_underlying_arguments(args.kernel.shape, args.hw_info, TileShapeO{}, sched_num_kv_splits);
    if constexpr (CollectiveMainloop::ScoreBlock2D && StaticScoreMode_ >= 0) {
      scheduler_params.grid.x = 1;
      scheduler_params.q_tile_start = args.kernel.q_tile_start;
      if (args.kernel.q_tile_count > 0) {
        scheduler_params.grid.y = args.kernel.q_tile_count;
      }
    }
    return {
        kernel_params,
        CollectiveMainloop::to_underlying_arguments(args.mainloop, workspace),
        CollectiveEpilogue::to_underlying_arguments(args.epilogue, workspace),
        scheduler_params,
        args.seqused_q,
        args.seqused_k};
  }

  static bool can_implement(Arguments const& args) {
    return CollectiveMainloop::can_implement(args.mainloop) && CollectiveEpilogue::can_implement(args.epilogue);
  }

  static size_t get_workspace_size(Arguments const& args) {
    if constexpr (CollectiveMainloop::ScoreBlock2D) {
      size_t score_q_extent;
      size_t score_k_extent;
      if constexpr (is_var_len) {
        score_q_extent = size_t(args.kernel.shape.seq_len_qo.max_length);
        score_k_extent = size_t(args.kernel.shape.seq_len_kv_cache.max_length);
      } else {
        score_q_extent = size_t(args.kernel.shape.seq_len_qo);
        score_k_extent = size_t(args.kernel.shape.seq_len_kv_cache);
      }
      const size_t score_rows_per_wg = size_t(get<0>(TileShapeQK{}));
      const size_t total_q_tiles = cute::ceil_div(score_q_extent, score_rows_per_wg);
      const size_t q_tiles =
          args.kernel.q_tile_count > 0 ? cute::min(total_q_tiles, size_t(args.kernel.q_tile_count)) : total_q_tiles;
      score_k_extent = cute::round_up(score_k_extent, size_t(get<1>(TileShapeQK{})));
      return size_t(args.kernel.shape.batch) * size_t(args.kernel.shape.num_heads_q) * q_tiles * score_rows_per_wg *
             score_k_extent * sizeof(typename CollectiveMainloop::ElementScoreStore);
    }
    return 0;
  }

  static cutlass::Status initialize_workspace(
      [[maybe_unused]] Arguments const& args,
      [[maybe_unused]] void* workspace = nullptr,
      [[maybe_unused]] cudaStream_t stream = nullptr,
      [[maybe_unused]] CudaHostAdapter* cuda_adapter = nullptr) {
    return Status::kSuccess;
  }

  static dim3 get_grid_shape(Params const& params) {
    return TileScheduler::template get_grid_shape<SGPerWG::value>(params.scheduler);
  }

  static dim3 get_block_shape() {
    return dim3(SGPerWG::value * intel::sg_size, 1, 1);
  }

  CUTLASS_DEVICE
  Shape<int, int, int> get_sequence_length_shape(
      ProblemShape const& problem_shape, int const& batch, const int* seqused_q, const int* seqused_k) {
    if constexpr (is_var_len) {
      // return cutlass::fmha::collective::apply_variable_length(
      //     Shape<VariableLength, VariableLength, VariableLength>{
      //         problem_shape.seq_len_qo, problem_shape.seq_len_kv, problem_shape.seq_len_kv_cache},
      //     batch);

      int seq_q =
          problem_shape.seq_len_qo.cumulative_length[batch + 1] - problem_shape.seq_len_qo.cumulative_length[batch];
      int seq_len_q = seq_q;
      if constexpr (!CollectiveMainloop::PagedKV) {
        // seqused (non-paged only) is clamped to [0, cu_seqlens length]; a negative one wraps the 2D block extents.
        if (seqused_q) seq_len_q = cute::max(0, cute::min(seqused_q[batch], seq_q));
      }
      int seq_len_k_new = 0;
      // Paged KV passes per-batch cache lengths in cu_seqlens_k (cumulative_length[b]
      // already holds this batch's KV length). Non-paged KV passes a cumulative
      // prefix-sum array (b+1 entries), so the per-batch length is the difference.
      int seq_len_k_cache;
      if constexpr (CollectiveMainloop::PagedKV) {
        seq_len_k_cache = problem_shape.seq_len_kv_cache.cumulative_length[batch];
      } else {
        int seq_k = problem_shape.seq_len_kv_cache.cumulative_length[batch + 1] -
                    problem_shape.seq_len_kv_cache.cumulative_length[batch];
        seq_len_k_cache = seqused_k ? cute::max(0, cute::min(seqused_k[batch], seq_k)) : seq_k;
      }
      return cute::make_tuple<int, int, int>(seq_len_q, seq_len_k_new, seq_len_k_cache);

    } else {
      return Shape<int, int, int>{problem_shape.seq_len_qo, problem_shape.seq_len_kv, problem_shape.seq_len_kv_cache};
    }
  }

  CUTLASS_DEVICE
  void operator()(Params const& params, char* smem_buf) {
    using namespace sycl::ext::oneapi::this_work_item;

    SharedStorage& shared_storage = *reinterpret_cast<SharedStorage*>(smem_buf);

    auto& p = params.kernel;
    ProblemShape const& s = p.shape;
    int head_group_q = s.num_heads_q / s.num_heads_kv;

    int thr_id = int(ThreadIdxX());
    [[maybe_unused]] int sub_group_id = thr_id / intel::sg_size;
    int q_sg_tile = get<0>(shape_div(TileShapeQK{}, shape(SubgroupLayoutQK{})));

    auto cS = make_identity_tensor(take<0, 2>(TiledMMAQK{}.tile_mnk()));
    auto tScS = TiledMMAQK{}.get_slice(thr_id).partition_C(cS);
    auto q_offset_wi = get<0>(tScS(0));
    auto q_offset_sg = group_broadcast(sycl::ext::oneapi::this_work_item::get_sub_group(), q_offset_wi, 0);

    TileScheduler tile_scheduler{params.scheduler};

    CUTLASS_PRAGMA_NO_UNROLL
    for (; tile_scheduler.is_valid(); ++tile_scheduler) {
      auto [blk_q, blk_v, head_q, idx_b, unused] = tile_scheduler.get_block_coord();  // (Q,V,h,b)
      // Mix-batch dispatch: skip batches not owned by this kernel launch.
      if (p.skip_batch_mask != nullptr && p.skip_batch_mask[idx_b]) continue;
      if constexpr (CollectiveMainloop::ScoreBlock2D) {
        static_assert(StaticScoreMode_ == 0 || StaticScoreMode_ == 1);
        blk_v = StaticScoreMode_;
      }
      auto blk_qv = make_coord(blk_q, blk_v);
      // PackGQA: the scheduler grids over KV heads, so head_q already is the KV
      // head index and the head_group_q query heads are folded into the M tile.
      int head = PackGQA_ ? head_q : head_q / head_group_q;

      auto sequence_length_shape = get_sequence_length_shape(s, idx_b, params.seqused_q, params.seqused_k);
      auto [seq_len_qo, seq_len_kv, seq_len_kv_cache] = sequence_length_shape;
      if (seq_len_qo <= 0) continue;
      // M extent of the Q/O tile: the packed GQA group for decode, otherwise the
      // query sequence length. Masking below still uses the real seq_len_qo so
      // the decode KV position (seq_len_kv_cache - seq_len_qo) stays correct.
      const int m_extent = PackGQA_ ? head_group_q : seq_len_qo;
      if (blk_q * get<0>(TileShapeQK{}) >= m_extent) continue;
      // auto offset = cute::min(seq_len_qo, seq_len_kv);
      // auto discard_seq_coord = seq_len_qo - offset;
      // auto full_tile_offset = seq_len_kv - offset;
      // auto offset = cute::min(seq_len_qo, seq_len_kv_cache);
      auto offset = seq_len_qo;
      auto discard_seq_coord = seq_len_qo - offset;
      auto full_tile_offset = seq_len_kv_cache - offset;
      int seq_coord = cute::min(seq_len_qo, (blk_q * get<0>(TileShapeQK{}) + q_offset_sg));

      // if (CollectiveMainloop::CausalMask && seq_coord < discard_seq_coord) continue;

      // const int seq_len_new = CollectiveMainloop::CausalMask
      //                             ? full_tile_offset + cute::min(seq_len_kv, seq_coord - discard_seq_coord) +
      //                             q_sg_tile : seq_len_kv;
      // const int seq_len = seq_len_new + seq_len_kv_cache;
      // const int k_blocks = cute::ceil_div(seq_len, get<1>(TileShapeQK{}));

      const int seq_len = CollectiveMainloop::CausalMask
                              ? cute::min(seq_len_kv_cache, full_tile_offset + seq_coord + q_sg_tile)
                              : seq_len_kv_cache;
      const int k_blocks = cute::ceil_div(seq_len, get<1>(TileShapeQK{}));
      const int k_blocks_causal =
          CollectiveMainloop::CausalMask ? (seq_coord + full_tile_offset) / get<1>(TileShapeQK{}) : 0;

      // Sliding-window pruning: skip K blocks that are entirely outside the
      // [row - window_size_left, row + window_size_right] band for all rows in
      // this Q-tile. Mirrors the LocalMask optimization on the decode path.
      // Use Q-tile granularity so all subgroups in the WG agree on the loop
      // count (avoids per-SG barrier mismatch).
      int blk_k0 = 0;
      int blk_k1 = k_blocks;
      if constexpr (CollectiveMainloop::LocalMask) {
        const int tile_q = get<0>(TileShapeQK{});
        const int tile_k = get<1>(TileShapeQK{});
        // PackGQA decode folds query heads (not sequence positions) into the M
        // tile, so every row is the single decode token at KV position
        // full_tile_offset; the sliding-window band is independent of blk_q.
        const int q_tile_min_row_kv = PackGQA_ ? full_tile_offset : (blk_q * tile_q + full_tile_offset);
        const int q_tile_max_row_kv = PackGQA_ ? full_tile_offset : (q_tile_min_row_kv + tile_q - 1);
        const int lo_kv = cute::max(0, q_tile_min_row_kv - params.mainloop.window_size_left);
        const int hi_kv_plus_one = q_tile_max_row_kv + params.mainloop.window_size_right + 1;
        blk_k0 = lo_kv / tile_k;
        blk_k1 = cute::min(k_blocks, cute::ceil_div(hi_kv_plus_one, tile_k));
        // An empty band still runs the epilogue, so the tile's rows get 0 (and the LSE) written.
        if (blk_k0 >= blk_k1) {
          blk_k0 = 0;
          blk_k1 = 0;
        }
      }

      [[maybe_unused]] int offset_q = 0, offset_k = 0, offset_v = 0, offset_o = 0;
      int offset_k_cache = 0, offset_v_cache = 0;
      if constexpr (is_var_len) {
        auto qo_cumulative = s.seq_len_qo.cumulative_length;
        [[maybe_unused]] auto kv_cumulative = s.seq_len_kv.cumulative_length;
        offset_q = get<0>(p.dQ) * qo_cumulative[idx_b];
        // offset_k = s.num_heads_kv * s.head_size_qk * kv_cumulative[idx_b];
        // offset_v = s.num_heads_kv * s.head_size_vo * kv_cumulative[idx_b];
        offset_o = get<0>(p.dO) * qo_cumulative[idx_b];
        if (s.seq_len_kv_cache.cumulative_length) {
          auto kv_cumulative_cache = s.seq_len_kv_cache.cumulative_length;
          // Non-paged KV stores all batches in one contiguous ragged buffer, so each
          // batch starts at its cumulative KV offset. Paged KV uses the page table for
          // absolute addressing, so no base offset is applied here.
          if constexpr (!CollectiveMainloop::PagedKV) {
            offset_k_cache = get<0>(p.dK_cache) * kv_cumulative_cache[idx_b];
            offset_v_cache = get<1>(p.dV_cache) * kv_cumulative_cache[idx_b];
          }
        }
      }

      auto batch_dim = is_var_len ? 1 : s.batch;
      // Paged KV addresses the whole cache buffer (page table remaps tiles), so the
      // sequence extent is the global total. Non-paged KV points at a single batch's
      // contiguous region, so the extent must be this batch's KV length to keep the
      // 2D block loads in-bounds.
      int kv_seq_extent = CollectiveMainloop::PagedKV ? int(s.seq_len_kv_cache.total_length) : int(seq_len_kv_cache);
      // PackGQA folds the head_group_q query heads into M and grids over KV
      // heads, so the Q/O head extent collapses to num_heads_kv.
      auto q_head_count = PackGQA_ ? s.num_heads_kv : s.num_heads_q;
      auto shape_Q = make_shape(m_extent, s.head_size_qk, q_head_count, batch_dim);
      auto shape_K = make_shape(kv_seq_extent, s.head_size_qk, s.num_heads_kv, batch_dim);
      auto shape_V = make_shape(s.head_size_vo, kv_seq_extent, s.num_heads_kv, batch_dim);
      auto shape_O = make_shape(m_extent, s.head_size_vo, q_head_count, batch_dim);

      auto dcQ = const_cast<ElementQ*>(p.Q + offset_q);
      auto dcK_cache = const_cast<ElementK*>(p.K_cache + offset_k_cache);
      auto dcV_cache = const_cast<ElementV*>(p.V_cache + offset_v_cache);
      auto dcO = const_cast<ElementO*>(p.O + offset_o);
      // Under standard NHD layout for GQA, non-contiguous stride layouts are currently disabled for PackedGQA_ = 1.
      // When PackedGQA is enabled, the head dimension packs multiple query heads sharing the same KV group,
      // causing standard stride calculations to mismatch the underlying memory layout.
      // Supporting strided layouts for PackedGQA would require introducing a dedicated `head_stride`.
      auto layout_q = [&] {
        if constexpr (is_var_len && (PackGQA_)) {
          return make_ordered_layout(shape_Q, VarLenQLayoutStep_{});
        }
        return make_layout(shape_Q, p.dQ);
      }();
      auto layout_k = [&] {
        if constexpr (is_var_len && (PackGQA_)) {
          return make_ordered_layout(shape_K, VarLenKLayoutStep_{});
        }
        return make_layout(shape_K, p.dK);
      }();
      auto layout_v = [&] {
        if constexpr (is_var_len && (PackGQA_)) {
          return make_ordered_layout(shape_V, VarLenVLayoutStep_{});
        }
        return make_layout(shape_V, p.dV);
      }();

      // NHD layout for GQA
      auto layout_o = [&] {
        if constexpr (is_var_len && (PackGQA_)) {
          return make_ordered_layout(shape_O, VarLenOLayoutStep_{});
        }
        return make_layout(shape_O, p.dO);
      }();

      Tensor Q = make_tensor(make_gmem_ptr(dcQ), layout_q);
      Tensor K_cache = make_tensor(make_gmem_ptr(dcK_cache), layout_k);
      Tensor V_cache = make_tensor(make_gmem_ptr(dcV_cache), layout_v);
      Tensor O = make_tensor(make_gmem_ptr(dcO), layout_o);
      // O accumulator types
      FragA tArA;
      FragARow tA_max, tA_sum;

      // Main loop
      int l_coord = is_var_len ? 0 : idx_b;
      // With PackGQA the Q/O head dimension is indexed by the KV head; otherwise
      // by the (un-grouped) query head.
      int q_head_idx = PackGQA_ ? head : head_q;
      int q_token_offset = 0;
      if constexpr (is_var_len) {
        q_token_offset = s.seq_len_qo.cumulative_length[idx_b];
      } else {
        q_token_offset = idx_b * int(s.seq_len_qo);
      }
#if FMHA_PREFILL_ENABLE_SCORE_BLOCK2D
      typename CollectiveMainloop::ElementScoreStore* score_head_ptr = nullptr;
      int score_region_cols = 0;
      bool score_pf_q_ok = false;
      if constexpr (CollectiveMainloop::ScoreBlock2D) {
        int score_q_extent;
        int score_k_extent;
        int score_batch;
        if constexpr (is_var_len) {
          score_q_extent = int(s.seq_len_qo.max_length);
          score_k_extent = int(s.seq_len_kv_cache.max_length);
          score_batch = idx_b;
        } else {
          score_q_extent = int(s.seq_len_qo);
          score_k_extent = int(s.seq_len_kv_cache);
          score_batch = l_coord;
        }
        score_k_extent = cute::round_up(score_k_extent, int(get<1>(TileShapeQK{})));
        score_region_cols = score_k_extent;
        score_pf_q_ok = score_q_extent >= cutlass::fmha::ScoreBlock2DPolicy::ScorePrefetchQMin;
        const int total_q_tiles = cute::ceil_div(score_q_extent, int(get<0>(TileShapeQK{})));
        const int q_tiles = p.q_tile_count > 0 ? cute::min(total_q_tiles, p.q_tile_count) : total_q_tiles;
        const int q_tile_slot = blk_q - p.q_tile_start;
        const size_t wg_slot = (size_t(score_batch) * s.num_heads_q + q_head_idx) * q_tiles + size_t(q_tile_slot);
        score_head_ptr = params.mainloop.ptr_score + wg_slot * size_t(get<0>(TileShapeQK{})) * size_t(score_k_extent);
      }
#endif
      // FP8 KV: the per-tensor dequant scale baked into KernelArguments is
      // passed as a float function argument (scale_k) to the mainloop GEMM1.
      // It defaults to 1.0f for non-fp8 KV; the fp8 dequant scalar is read
      // on-device from scale_k_ptr (avoids a host-side .item() D2H sync) only
      // in the fp8 instantiation, so non-fp8 kernels compile the read out.
      float scale_k = 1.0f;
      if constexpr (CollectiveMainloop::Fp8KV) {
        scale_k = *p.scale_k_ptr;
      }
      CollectiveMainloop mainloop(params.mainloop, shared_storage.mainloop);
#if FMHA_PREFILL_ENABLE_SCORE_BLOCK2D
      mainloop.template operator()<StaticScoreMode_>(
          Q(_, _, q_head_idx, l_coord),
          K_cache(_, _, head, l_coord),
          V_cache(_, _, head, l_coord),
          tArA,
          tA_max,
          tA_sum,
          blk_qv,
          blk_k0,
          blk_k1,
          k_blocks,
          k_blocks_causal,
          thr_id,
          seq_len,
          seq_len_kv_cache,
          idx_b,
          q_head_idx,
          PackGQA_ ? head * head_group_q : head_q,
          q_token_offset,
          full_tile_offset,
          discard_seq_coord,
          K_cache(_, _, head, l_coord),
          V_cache(_, _, head, l_coord),
          scale_k,
          score_head_ptr,
          score_region_cols,
          0,
          score_pf_q_ok);
#else
      mainloop(
          Q(_, _, q_head_idx, l_coord),
          K_cache(_, _, head, l_coord),
          V_cache(_, _, head, l_coord),
          tArA,
          tA_max,
          tA_sum,
          blk_qv,
          blk_k0,
          blk_k1,
          k_blocks,
          k_blocks_causal,
          thr_id,
          seq_len,
          seq_len_kv_cache,
          idx_b,
          q_head_idx,
          PackGQA_ ? head * head_group_q : head_q,
          q_token_offset,
          full_tile_offset,
          discard_seq_coord,
          K_cache(_, _, head, l_coord),
          V_cache(_, _, head, l_coord),
          scale_k);
#endif

      if constexpr (!is_empty_v<MainloopSharedStorage> && !is_empty_v<EpilogueSharedStorage>) {
        sycl::group_barrier(get_work_group<3>());
      }

      // Epilogue
      CollectiveEpilogue epilogue{params.epilogue, shared_storage.epilogue};
      // FP8 KV: the per-tensor V dequant scale is applied once in the epilogue
      // (folded into the softmax normalization) instead of per V element in the
      // mainloop GEMM2. It defaults to 1.0f for non-fp8 KV; the fp8 dequant
      // scalar is read on-device from scale_v_ptr only in the fp8 instantiation.
      float scale_v = 1.0f;
      if constexpr (CollectiveMainloop::Fp8KV) {
        scale_v = *p.scale_v_ptr;
      }
      // softmax_lse output coordinates. get<0>(tOgO) inside the epilogue is the
      // global row within this head/batch O slice, so the query-token base is
      // just this batch's offset (the epilogue adds the row for non-packed
      // tiles). For PackGQA decode the single query token maps to lse_q_base and
      // the row selects the query head within the KV group.
      int lse_q_base = 0;
      int lse_head_base = 0;
      if constexpr (LSE) {
        if constexpr (is_var_len) {
          lse_q_base = s.seq_len_qo.cumulative_length[idx_b];
        } else {
          lse_q_base = idx_b * seq_len_qo;
        }
        lse_head_base = PackGQA_ ? (head * head_group_q) : q_head_idx;
      }
      if constexpr (Sink) {
        if constexpr (PackGQA_) {
          // Packed decode: pass the per-row sink base for this KV head's group
          // (heads head*head_group_q .. +head_group_q-1), applied per row in the
          // epilogue.
          epilogue(
              O(_, _, q_head_idx, l_coord),
              tArA,
              tA_max,
              tA_sum,
              blk_qv,
              thr_id,
              scale_v,
              ElementSink{},
              p.sm_sink + head * head_group_q,
              head_group_q,
              p.softmax_lse,
              p.lse_head_stride,
              lse_q_base,
              lse_head_base,
              seq_len_qo);
        } else {
          epilogue(
              O(_, _, q_head_idx, l_coord),
              tArA,
              tA_max,
              tA_sum,
              blk_qv,
              thr_id,
              scale_v,
              p.sm_sink[q_head_idx],
              nullptr,
              0,
              p.softmax_lse,
              p.lse_head_stride,
              lse_q_base,
              lse_head_base,
              seq_len_qo);
        }
      } else {
        epilogue(
            O(_, _, q_head_idx, l_coord),
            tArA,
            tA_max,
            tA_sum,
            blk_qv,
            thr_id,
            scale_v,
            ElementSink{},
            nullptr,
            head_group_q,
            p.softmax_lse,
            p.lse_head_stride,
            lse_q_base,
            lse_head_base,
            seq_len_qo);
      }
    }
  }
};

template <class ProblemShape_, class CollectiveMainloop_, class CollectiveEpilogue_, class TileScheduler_>
class XeFMHAFwdDynamicSplitKernel {
 public:
  //
  // Type Aliases
  //
  using ProblemShape = ProblemShape_;

  // Mainloop derived types
  using CollectiveMainloop = CollectiveMainloop_;
  using MainloopArguments = typename CollectiveMainloop::Arguments;
  using MainloopParams = typename CollectiveMainloop::Params;

  using TiledMMAQK = typename CollectiveMainloop::TiledMMAQK;
  using TiledMMAPV = typename CollectiveMainloop::TiledMMAPV;
  using TileShapeQK = typename CollectiveMainloop::TileShapeQK;
  using TileShapePV = typename CollectiveMainloop::TileShapePV;

  using ElementQ = typename CollectiveMainloop::TensorQ::element_type;
  using ElementK = typename CollectiveMainloop::TensorK::element_type;
  using ElementV = typename CollectiveMainloop::TensorV::element_type;

  using StrideQ = decltype(stride(typename CollectiveMainloop::TensorQ{}));
  using StrideK = decltype(stride(typename CollectiveMainloop::TensorK{}));
  using StrideV = decltype(stride(typename CollectiveMainloop::TensorV{}));

  using SGPerWG = typename CollectiveMainloop::SGPerWG;

  using FragA = typename CollectiveMainloop::FragA;
  using SingleFragA = typename CollectiveMainloop::SingleFragA;
  using FragARow = typename CollectiveMainloop::FragARow;
  // element dtype for MmaPV results
  using ElementA = typename CollectiveMainloop::ElementA;

  // Tile scheduler derived types
  static_assert(is_same_v<TileScheduler_, XeFHMAIndividualPersistentTileScheduler>);
  using TileScheduler = TileScheduler_;
  using TileSchedulerParams = typename TileScheduler::Params;

  // Epilogue derived types
  using CollectiveEpilogue = CollectiveEpilogue_;
  using EpilogueArguments = typename CollectiveEpilogue::Arguments;
  using EpilogueParams = typename CollectiveEpilogue::Params;

  using TileShapeO = typename CollectiveEpilogue::TileShapeO;
  using ElementO = typename CollectiveEpilogue::TensorO::element_type;
  using StrideO = decltype(stride(typename CollectiveEpilogue::TensorO{}));

  // Kernel level shared memory storage
  using MainloopSharedStorage = typename CollectiveMainloop::SharedStorage;
  using EpilogueSharedStorage = typename CollectiveEpilogue::SharedStorage;
  union SharedStorage {
    MainloopSharedStorage mainloop;
    EpilogueSharedStorage epilogue;
  };

  static constexpr int SharedStorageSize = is_empty_v<SharedStorage> ? size_t(0) : sizeof(SharedStorage);

  // Important: make sure multiple of 16 element for each copy
  // this is for storing partial results from different KV partitions
  static constexpr int num_elem_per_thread = (size(FragA{}.shape()) + 2 * size(FragARow{}.shape()) + 15) / 16 * 16;
  static const int max_num_partitions = 8;

  // Device side arguments
  struct KernelArguments {
    ProblemShape shape;
    const ElementQ* Q;
    StrideQ dQ;
    const ElementK* K;
    StrideK dK;
    const ElementV* V;
    StrideV dV;
    ElementO* O;
    StrideO dO;
    const ElementK* K_cache = nullptr;
    StrideK dK_cache{};
    const ElementV* V_cache = nullptr;
    StrideV dV_cache{};
    // Per-batch skip mask, see XeFMHAFwdKernel above. Not honored by this
    // kernel (DynamicSplit scheduler is not used by the chunkprefill
    // mix-batch path) but kept for uniform aggregate initialization in the
    // shared runner template.
    const bool* skip_batch_mask = nullptr;
    // FP8 KV per-tensor dequant scales. Device pointers to the single descale
    // scalar (DynamicSplit does not support fp8, so these stay null and the
    // scale resolves to 1.0f); present for uniform aggregate initialization.
    const float* scale_k_ptr = nullptr;
    const float* scale_v_ptr = nullptr;
  };
  using KernelParams = KernelArguments;

  struct Arguments {
    KernelArguments kernel{};
    MainloopArguments mainloop{};
    EpilogueArguments epilogue{};
    KernelHardwareInfo hw_info{};
  };

  // Kernel entry point API
  struct Params {
    KernelParams kernel;
    MainloopParams mainloop;
    EpilogueParams epilogue;
    TileSchedulerParams scheduler;
    // workspace for storing partial results of different KV partitions
    ElementA* partial_results_ptr = nullptr;
    // for atomic add
    int32_t* atomic_reduce_cnt_ptr = nullptr;
  };

  //
  // Methods
  //

  static Params to_underlying_arguments(Arguments const& args, void* workspace) {
    int num_batch_heads = args.kernel.shape.batch * args.kernel.shape.num_heads_q;
    int32_t* atomic_reduce_cnt_ptr = reinterpret_cast<int32_t*>(workspace);
    ElementA* partial_results_ptr = reinterpret_cast<ElementA*>(atomic_reduce_cnt_ptr + num_batch_heads);
    return {
        args.kernel,
        CollectiveMainloop::to_underlying_arguments(args.mainloop, workspace),
        CollectiveEpilogue::to_underlying_arguments(args.epilogue, workspace),
        TileScheduler::to_underlying_arguments(args.kernel.shape, args.hw_info, TileShapeO{}),
        partial_results_ptr,
        atomic_reduce_cnt_ptr};
  }

  static bool can_implement(Arguments const& args) {
    // current kernel only support decode
    if (args.kernel.shape.seq_len_qo > 1) {
      return false;
    }
    // current kernel only support num batch heads less than total XeCore count
    if (args.kernel.shape.batch * args.kernel.shape.num_heads_q > args.hw_info.sm_count) {
      return false;
    }
    return CollectiveMainloop::can_implement(args.mainloop) && CollectiveEpilogue::can_implement(args.epilogue);
  }

  static int get_workspace_size(Arguments const& args) {
    int ws_size = 0;
    int num_batch_heads = args.kernel.shape.batch * args.kernel.shape.num_heads_q;
    const int wg_size = SGPerWG::value * intel::sg_size;

    // partial attn outputs, exp sum and max logits
    ws_size += (max_num_partitions * num_batch_heads) * wg_size * num_elem_per_thread * sizeof(ElementA);
    // atomic counter
    ws_size += num_batch_heads * sizeof(int32_t);
    return ws_size;
  }

  static cutlass::Status initialize_workspace(
      Arguments const& args,
      void* workspace = nullptr,
      cudaStream_t stream = nullptr,
      CudaHostAdapter* cuda_adapter = nullptr) {
    int num_batch_heads = args.kernel.shape.batch * args.kernel.shape.num_heads_q;
    compat::fill(reinterpret_cast<int32_t*>(workspace), (int32_t)0, num_batch_heads);
    auto partial_ws_count = (get_workspace_size(args) - num_batch_heads * sizeof(int32_t)) / sizeof(ElementA);
    auto* partial_results_ptr = reinterpret_cast<ElementA*>(reinterpret_cast<int32_t*>(workspace) + num_batch_heads);
    compat::fill(partial_results_ptr, (ElementA)0, partial_ws_count);
    return Status::kSuccess;
  }

  static dim3 get_grid_shape(Params const& params) {
    return TileScheduler::template get_grid_shape<SGPerWG::value>(params.scheduler);
  }

  static dim3 get_block_shape() {
    return dim3(SGPerWG::value * intel::sg_size, 1, 1);
  }

  CUTLASS_DEVICE
  int get_partition_id(
      const int cur_wg_id, const int batch_head_id, const int num_blocks_per_wg, const int local_k_blocks) {
    int partition_id = 0;
    if (batch_head_id == 0) {
      return cur_wg_id;
    }
    int start_wg_id = batch_head_id * local_k_blocks / num_blocks_per_wg;
    partition_id = cur_wg_id - start_wg_id;
    return partition_id;
  }

  CUTLASS_DEVICE
  int get_num_partitions(const int batch_head_id, const int num_blocks_per_wg, const int local_k_blocks) {
    int num_partitions = 1;
    int start_wg_id = batch_head_id * local_k_blocks / num_blocks_per_wg;
    int end_wg_id = (batch_head_id + 1) * local_k_blocks / num_blocks_per_wg;
    num_partitions = end_wg_id - start_wg_id + 1;
    // end_wg_id is the starting wg id of next batch head id
    if (((batch_head_id + 1) * local_k_blocks) % num_blocks_per_wg == 0) {
      num_partitions -= 1;
    }
    return num_partitions;
  }

  template <class Params, class FragA, class FragARow>
  CUTLASS_DEVICE void reduce_split2(
      const Params& params,
      FragA& out1,
      FragARow& max_val1,
      FragARow& exp_sum_val1,
      FragA& out2,
      FragARow& max_val2,
      FragARow& exp_sum_val2) {
    // global max value
    FragARow max_prev1 = max_val1;
    FragARow max_prev2 = max_val2;

    auto scale = params.mainloop.scale;

    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < max_val1.size(); i++) {
      max_val1(i) = sycl::max(max_val1(i), max_val2(i));
    }

    FragARow rescale1, rescale2;
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < max_val1.size(); i++) {
      rescale1(i) = sycl::native::exp2(max_prev1(i) - max_val1(i));
      rescale2(i) = sycl::native::exp2(max_prev2(i) - max_val1(i));
    }

    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < exp_sum_val1.size(); i++) {
      exp_sum_val1(i) = exp_sum_val1(i) * rescale1(i) + exp_sum_val2(i) * rescale2(i);
    }

    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < out1.size(); i++)
      out1(i) = out1(i) * broadcast<0>(rescale1, out1, i) + out2(i) * broadcast<0>(rescale2, out2, i);
  }

  CUTLASS_DEVICE
  void operator()(Params const& params, char* smem_buf) {
    using namespace sycl::ext::oneapi::this_work_item;

    SharedStorage& shared_storage = *reinterpret_cast<SharedStorage*>(smem_buf);

    auto& p = params.kernel;
    ProblemShape const& s = p.shape;
    int head_group_q = s.num_heads_q / s.num_heads_kv;

    int thr_id = int(ThreadIdxX());
    int wg_id = int(BlockIdxZ());

    int sg_id = thr_id / intel::sg_size;
    int tid_in_sg = thr_id % intel::sg_size;
    int num_batch_heads = s.batch * s.num_heads_q;

    int local_k_blocks = cute::ceil_div(s.seq_len_kv, get<1>(TileShapeQK{}));
    // total number of blocks need to be processed across all wgs
    int total_k_blocks = local_k_blocks * num_batch_heads;
    // to guarantee all wg process similar number of blocks of KV
    int num_blocks_per_wg = cute::ceil_div(total_k_blocks, GridDimZ());

    TileScheduler tile_scheduler{params.scheduler, get<1>(TileShapeQK{}), local_k_blocks, num_batch_heads};

    CUTLASS_PRAGMA_NO_UNROLL
    for (; tile_scheduler.is_valid(); ++tile_scheduler) {
      auto [blk_q, blk_v, start_batch_head_id] = tile_scheduler.get_block_coord();  // (Q,V, batch_head_idx)
      auto blk_qv = make_coord(blk_q, blk_v);

      auto shape_Q = make_shape(s.seq_len_qo, s.head_size_qk, s.num_heads_q, s.batch);
      auto shape_K = make_shape(s.seq_len_kv, s.head_size_qk, s.num_heads_kv, s.batch);
      auto shape_V = make_shape(s.head_size_vo, s.seq_len_kv, s.num_heads_kv, s.batch);
      auto shape_O = make_shape(s.seq_len_qo, s.head_size_vo, s.num_heads_q, s.batch);

      auto dcQ = const_cast<ElementQ*>(p.Q);  // de-const these for uniformity
      auto dcK = const_cast<ElementK*>(p.K);
      auto dcV = const_cast<ElementV*>(p.V);

      Tensor Q = make_tensor(make_gmem_ptr(dcQ), make_layout(shape_Q, p.dQ));  // (q,d,h,b)
      Tensor K = make_tensor(make_gmem_ptr(dcK), make_layout(shape_K, p.dK));  // (k,d,h,b)
      Tensor V = make_tensor(make_gmem_ptr(dcV), make_layout(shape_V, p.dV));  // (v,k,h,b)
      Tensor O = make_tensor(make_gmem_ptr(p.O), make_layout(shape_O, p.dO));  // (q,v,h,b)

      auto shape_K_cache = make_shape(s.seq_len_kv_cache, s.head_size_qk, s.num_heads_kv, s.batch);
      auto shape_V_cache = make_shape(s.head_size_vo, s.seq_len_kv_cache, s.num_heads_kv, s.batch);
      auto dcK_cache = const_cast<ElementK*>(p.K_cache);
      auto dcV_cache = const_cast<ElementV*>(p.V_cache);
      Tensor K_cache = make_tensor(make_gmem_ptr(dcK_cache), make_layout(shape_K_cache, p.dK_cache));
      Tensor V_cache = make_tensor(make_gmem_ptr(dcV_cache), make_layout(shape_V_cache, p.dV_cache));

      // O accumulator types
      FragA tArA;
      FragARow tA_max, tA_sum;

      // compute num computed blocks for start batch head id
      int num_computed_blocks = (start_batch_head_id == 0)
                                    ? (wg_id * num_blocks_per_wg)
                                    : (wg_id * num_blocks_per_wg - start_batch_head_id * local_k_blocks);
      int start_blk, end_blk, head_q, idx_b, head_kv;
      // leader wg is also responsible for reducing partial results, while other
      // worker wg only to compute partial results
      bool is_leader_wg = wg_id < num_batch_heads;

      if (thr_id == 0 && is_leader_wg) {
        // reset atomic counter before computation
        *(params.atomic_reduce_cnt_ptr + wg_id) = 0;
      }

      // Main loop
      CollectiveMainloop mainloop(params.mainloop, shared_storage.mainloop);

      // compute blocks budget remained for each wg
      int block_budget_remained = num_blocks_per_wg;
      int batch_head_id = start_batch_head_id;
      bool is_update_batch_head_id = false;
      while (block_budget_remained > 0) {
        int num_new_blocks = local_k_blocks - num_computed_blocks;
        if (num_new_blocks <= block_budget_remained) {
          // finished current batch head id
          start_blk = num_computed_blocks;
          end_blk = start_blk + num_new_blocks;

          // update states
          num_computed_blocks = 0;
          block_budget_remained -= num_new_blocks;
          is_update_batch_head_id = true;
        } else {
          // budget cannot afford finishing current batch head id
          start_blk = num_computed_blocks;
          end_blk = start_blk + block_budget_remained;

          block_budget_remained = 0;
          is_update_batch_head_id = false;
        }

        head_q = batch_head_id % s.num_heads_q;
        idx_b = batch_head_id / s.num_heads_q;
        head_kv = head_q / head_group_q;
        // mainloop
        mainloop(
            Q(_, _, head_q, idx_b),
            K(_, _, head_kv, idx_b),
            V(_, _, head_kv, idx_b),
            tArA,
            tA_max,
            tA_sum,
            blk_qv,
            start_blk,
            end_blk,
            local_k_blocks,
            thr_id,
            s.seq_len_kv,
            0,
            0,
            0,
            0,
            0,
            0,
            0);

        // partition id of start batch head id in current wg
        int partition_id = get_partition_id(wg_id, batch_head_id, num_blocks_per_wg, local_k_blocks);

        // store partial result: tArA, tA_max and tA_sum
        int offset = batch_head_id * max_num_partitions * num_elem_per_thread * SGPerWG::value * intel::sg_size +
                     partition_id * num_elem_per_thread * SGPerWG::value * intel::sg_size +
                     sg_id * intel::sg_size * num_elem_per_thread + tid_in_sg * num_elem_per_thread;
        Tensor tPartial = make_tensor(params.partial_results_ptr + offset, make_shape(Int<num_elem_per_thread>{}));
        Tensor merged_res = make_tensor<ElementA>(Int<num_elem_per_thread>{});

        CUTLASS_PRAGMA_UNROLL
        for (int i = 0; i < size(FragA{}.shape()); ++i) {
          merged_res(i) = tArA(i);
        }
        CUTLASS_PRAGMA_UNROLL
        for (int i = 0; i < size(FragARow{}.shape()); ++i) {
          merged_res(2 * i + size(FragA{}.shape())) = tA_max(i);
          merged_res(2 * i + 1 + size(FragA{}.shape())) = tA_sum(i);
        }
        copy(merged_res, tPartial);

        // after store, set atomic cnt
        if (thr_id == 0) {
          atomicAdd(params.atomic_reduce_cnt_ptr + batch_head_id, 1);
        }

        // advance to next batch head id
        if (is_update_batch_head_id) {
          batch_head_id += 1;
          if (batch_head_id >= num_batch_heads) {
            break;
          }
        }
      }

      if (is_leader_wg) {
        int num_partitions = get_num_partitions(wg_id, num_blocks_per_wg, local_k_blocks);

        // check atomic to wait for partial results ready
        while (atomicLoad(params.atomic_reduce_cnt_ptr + wg_id) != num_partitions) {
        }

        clear(tArA);
        clear(tA_max);
        clear(tA_sum);

        for (int i = 0; i < num_partitions; ++i) {
          int offset = wg_id * max_num_partitions * SGPerWG::value * intel::sg_size * num_elem_per_thread +
                       i * SGPerWG::value * intel::sg_size * num_elem_per_thread +
                       sg_id * intel::sg_size * num_elem_per_thread + tid_in_sg * num_elem_per_thread;
          Tensor tPartial = make_tensor(params.partial_results_ptr + offset, make_shape(Int<num_elem_per_thread>{}));
          Tensor merged_res = make_tensor<ElementA>(Int<num_elem_per_thread>{});
          copy(tPartial, merged_res);

          if (i == 0) {
            CUTLASS_PRAGMA_UNROLL
            for (int i = 0; i < size(FragA{}.shape()); ++i) {
              tArA(i) = merged_res(i);
            }

            CUTLASS_PRAGMA_UNROLL
            for (int i = 0; i < size(FragARow{}.shape()); ++i) {
              tA_max(i) = merged_res(2 * i + size(FragA{}.shape()));
              tA_sum(i) = merged_res(2 * i + 1 + size(FragA{}.shape()));
            }

            continue;
          }

          FragA tArA_2;
          FragARow tA_max_2, tA_sum_2;
          CUTLASS_PRAGMA_UNROLL
          for (int i = 0; i < size(FragA{}.shape()); ++i) {
            tArA_2(i) = merged_res(i);
          }

          CUTLASS_PRAGMA_UNROLL
          for (int i = 0; i < size(FragARow{}.shape()); ++i) {
            tA_max_2(i) = merged_res(2 * i + size(FragA{}.shape()));
            tA_sum_2(i) = merged_res(2 * i + 1 + size(FragA{}.shape()));
          }

          reduce_split2(params, tArA, tA_max, tA_sum, tArA_2, tA_max_2, tA_sum_2);
        }

        // require group barrier if using SLM
        if constexpr (!is_empty_v<MainloopSharedStorage> && !is_empty_v<EpilogueSharedStorage>) {
          sycl::group_barrier(get_work_group<3>());
        }

        head_q = wg_id % s.num_heads_q;
        idx_b = wg_id / s.num_heads_q;
        head_kv = head_q / head_group_q;

        // Epilogue
        CollectiveEpilogue epilogue{params.epilogue, shared_storage.epilogue};
        // FP8 KV: apply the per-tensor V dequant scale once in the epilogue.
        // It defaults to 1.0f for non-fp8 KV; read on-device only in the fp8
        // instantiation.
        float scale_v = 1.0f;
        if constexpr (CollectiveMainloop::Fp8KV) {
          scale_v = *p.scale_v_ptr;
        }
        epilogue(O(_, _, head_q, idx_b), tArA, tA_max, tA_sum, blk_qv, thr_id, scale_v);
      }
    }
  }
};

template <class ProblemShape_, class CollectiveMainloop_, class CollectiveEpilogue_, class TileScheduler_>
class XeFMHAFwdSplitKVKernel {
 public:
  //
  // Type Aliases
  //
  using ProblemShape = ProblemShape_;
  using VariableLength = cutlass::fmha::collective::VariableLength;
  static constexpr bool is_var_len = cutlass::fmha::collective::is_variable_length_v<typename ProblemShape::SeqLenType>;
  using CollectiveMainloop = CollectiveMainloop_;
  using MainloopArguments = typename CollectiveMainloop::Arguments;
  using MainloopParams = typename CollectiveMainloop::Params;

  using TiledMMAQK = typename CollectiveMainloop::TiledMMAQK;
  using TiledMMAPV = typename CollectiveMainloop::TiledMMAPV;
  using TileShapeQK = typename CollectiveMainloop::TileShapeQK;
  using TileShapePV = typename CollectiveMainloop::TileShapePV;
  using SubgroupLayoutQK = typename CollectiveMainloop::SubgroupLayoutQK;
  using ElementQ = typename CollectiveMainloop::TensorQ::element_type;
  using ElementK = typename CollectiveMainloop::TensorK::element_type;
  using ElementV = typename CollectiveMainloop::TensorV::element_type;

  using StrideQ = decltype(stride(typename CollectiveMainloop::TensorQ{}));
  using StrideK = decltype(stride(typename CollectiveMainloop::TensorK{}));
  using StrideV = decltype(stride(typename CollectiveMainloop::TensorV{}));

  using SGPerWG = typename CollectiveMainloop::SGPerWG;

  using FragA = typename CollectiveMainloop::FragA;
  using FragARow = typename CollectiveMainloop::FragARow;

  // Tile scheduler derived types
  using TileScheduler = TileScheduler_;
  using TileSchedulerParams = typename TileScheduler::Params;

  // Epilogue derived types
  using CollectiveEpilogue = CollectiveEpilogue_;
  using EpilogueArguments = typename CollectiveEpilogue::Arguments;
  using EpilogueParams = typename CollectiveEpilogue::Params;

  using TileShapeO = typename CollectiveEpilogue::TileShapeO;
  using ElementO = typename CollectiveEpilogue::TensorO::element_type;
  using ElementLSE = typename CollectiveEpilogue::ElementLSE;
  using StrideO = decltype(stride(typename CollectiveEpilogue::TensorO{}));

  // Whether the epilogue emits softmax log-sum-exp.
  static constexpr bool LSE = CollectiveEpilogue::LSE;
  using MainloopSharedStorage = typename CollectiveMainloop::SharedStorage;
  using EpilogueSharedStorage = typename CollectiveEpilogue::SharedStorage;
  union SharedStorage {
    MainloopSharedStorage mainloop;
    EpilogueSharedStorage epilogue;
  };

  static constexpr int SharedStorageSize = is_empty_v<SharedStorage> ? size_t(0) : sizeof(SharedStorage);

  static constexpr int max_num_kv_splits = SGPerWG::value * intel::sg_size;
  static constexpr bool Sink = CollectiveEpilogue::Sink;
  using ElementSink = typename CollectiveEpilogue::ElementSink;

  // Device side arguments
  struct KernelArguments {
    ProblemShape shape;
    const ElementQ* Q;
    StrideQ dQ;
    const ElementK* K;
    StrideK dK;
    const ElementV* V;
    StrideV dV;
    ElementO* Oaccum;
    StrideO dOaccum;
    ElementLSE* exp_sums;
    StrideO dExp_sums;
    ElementLSE* max_logits;
    StrideO dMax_logits;

    const ElementSink* sm_sink;
    // Per-batch skip mask for two-kernel mix-batch dispatch
    // (see https://github.com/vllm-project/vllm-xpu-kernels/pull/218).
    const bool* skip_batch_mask = nullptr;
    // FP8 KV per-tensor dequant scales. Device pointers to the single descale
    // scalar; the kernel dereferences them on-device, so the caller never does
    // a host-side D2H sync (tensor.item()). Null => non-fp8 KV (scale = 1.0f).
    const float* scale_k_ptr = nullptr;
    const float* scale_v_ptr = nullptr;
    int min_blocks_for_split = 2;
    // Optional softmax LSE output (natural-log log-sum-exp), row-major
    // (num_heads_q, total_q). Written here only for single-split sequences;
    // multi-split LSE is produced by ReduceSplitK. Null => don't write.
    float* softmax_lse = nullptr;
    int64_t lse_head_stride = 0;  // = total_q
  };
  using KernelParams = KernelArguments;

  struct Arguments {
    KernelArguments kernel{};
    MainloopArguments mainloop{};
    EpilogueArguments epilogue{};
    KernelHardwareInfo hw_info{};
    int num_kv_splits = -1;  // no split by default
  };

  // Kernel entry point API
  struct Params {
    KernelParams kernel;
    MainloopParams mainloop;
    EpilogueParams epilogue;
    TileSchedulerParams scheduler;
  };

  //
  // Methods
  //

  static Params to_underlying_arguments(Arguments const& args, void* workspace) {
    return {
        args.kernel,
        CollectiveMainloop::to_underlying_arguments(args.mainloop, workspace),
        CollectiveEpilogue::to_underlying_arguments(args.epilogue, workspace),
        TileScheduler::to_underlying_arguments(args.kernel.shape, args.hw_info, TileShapeO{}, args.num_kv_splits)};
  }

  static bool can_implement(Arguments const& args) {
    if (!is_var_len && args.kernel.shape.seq_len_qo != 1) {
      // decode only
      return false;
    }

    if (args.num_kv_splits > max_num_kv_splits) {
      return false;
    }

    return CollectiveMainloop::can_implement(args.mainloop) && CollectiveEpilogue::can_implement(args.epilogue);
  }

  static int get_workspace_size([[maybe_unused]] Arguments const& args) {
    return 0;
  }

  static cutlass::Status initialize_workspace(
      [[maybe_unused]] Arguments const& args,
      [[maybe_unused]] void* workspace = nullptr,
      [[maybe_unused]] cudaStream_t stream = nullptr,
      [[maybe_unused]] CudaHostAdapter* cuda_adapter = nullptr) {
    return Status::kSuccess;
  }

  static dim3 get_grid_shape(Params const& params) {
    return TileScheduler::template get_grid_shape<SGPerWG::value>(params.scheduler);
  }

  static dim3 get_block_shape() {
    return dim3(SGPerWG::value * intel::sg_size, 1, 1);
  }

  CUTLASS_DEVICE
  Shape<int, int> get_sequence_length_shape(ProblemShape const& problem_shape, int const& batch) {
    if constexpr (is_var_len) {
      auto q_len =
          cutlass::fmha::collective::apply_variable_length(Shape<VariableLength>{problem_shape.seq_len_qo}, batch);
      return Shape<int, int>{get<0>(q_len), problem_shape.seq_len_kv.cumulative_length[batch]};
    } else {
      return Shape<int, int>{problem_shape.seq_len_qo, problem_shape.seq_len_kv};
    }
  }

  CUTLASS_DEVICE
  void operator()(Params const& params, char* smem_buf) {
    using namespace sycl::ext::oneapi::this_work_item;

    SharedStorage& shared_storage = *reinterpret_cast<SharedStorage*>(smem_buf);

    auto& p = params.kernel;
    ProblemShape const& s = p.shape;
    int head_group_q = s.num_heads_q / s.num_heads_kv;

    int thr_id = int(ThreadIdxX());
    [[maybe_unused]] int sub_group_id = thr_id / intel::sg_size;
    [[maybe_unused]] int q_sg_tile = get<0>(shape_div(TileShapeQK{}, shape(SubgroupLayoutQK{})));

    auto cS = make_identity_tensor(take<0, 2>(TiledMMAQK{}.tile_mnk()));
    auto tScS = TiledMMAQK{}.get_slice(thr_id).partition_C(cS);
    auto q_offset_wi = get<0>(tScS(0));
    auto q_offset_sg = group_broadcast(sycl::ext::oneapi::this_work_item::get_sub_group(), q_offset_wi, 0);

    TileScheduler tile_scheduler{params.scheduler};
    auto num_kv_splits = params.scheduler.num_kv_splits_;

    CUTLASS_PRAGMA_NO_UNROLL
    for (; tile_scheduler.is_valid(); ++tile_scheduler) {
      auto [blk_q, blk_v, head, idx_b, idx_kv_split] = tile_scheduler.get_block_coord();  // (Q,V,h,b,id_split)
      // Mix-batch dispatch: skip batches not owned by this kernel launch.
      if (p.skip_batch_mask != nullptr && p.skip_batch_mask[idx_b]) continue;
      auto blk_qv = make_coord(blk_q, blk_v);
      int head_q_start = 0;
      if constexpr (LSE) {
        head_q_start = head * head_group_q;
      }

      auto sequence_length_shape = get_sequence_length_shape(s, idx_b);
      auto [seq_len_qo, seq_len_kv] = sequence_length_shape;
      if (blk_q * get<0>(TileShapeQK{}) >= seq_len_qo) continue;

      auto offset = cute::min(seq_len_qo, seq_len_kv);
      auto discard_seq_coord = seq_len_qo - offset;
      auto full_tile_offset = seq_len_kv - offset;
      int seq_coord = cute::min(seq_len_qo, (blk_q * get<0>(TileShapeQK{}) + q_offset_sg));

      if (CollectiveMainloop::CausalMask && seq_coord < discard_seq_coord) continue;
      // For decode window_size_right doesn't have effect
      const int seq_len = seq_len_kv;
      // For decode, all packed GQA heads are at position seq_len_kv - 1.
      // Use seq_len - 1 (= seq_len_kv - 1) as the decode position for
      // k_block0 to match ReduceSplitK's computation.
      const int k_block0 = CollectiveMainloop::LocalMask
                               ? cute::max(seq_len - 1 - params.mainloop.window_size_left, 0) / get<1>(TileShapeQK{})
                               : 0;
      const int k_blocks = cute::ceil_div(seq_len, get<1>(TileShapeQK{}));
      const int windowed_k_blocks = k_blocks - k_block0;

      [[maybe_unused]] int offset_q = 0, offset_k = 0, offset_v = 0, offset_o = 0;
      int offset_exp_sums = 0, offset_max_logits = 0;
      // Query-token index in the (num_heads_q, total_q) softmax_lse output. For
      // decode seq_len_qo == 1, so each (batch) maps to a single token.
      int lse_q_base = 0;
      if constexpr (LSE) {
        lse_q_base = idx_b;
      }
      if constexpr (is_var_len) {
        auto qo_cumulative = s.seq_len_qo.cumulative_length;

        offset_q = s.num_heads_q * s.head_size_qk * qo_cumulative[idx_b];
        offset_o = s.num_heads_q * s.head_size_vo * num_kv_splits * qo_cumulative[idx_b];
        offset_exp_sums = s.num_heads_q * num_kv_splits * qo_cumulative[idx_b];
        offset_max_logits = s.num_heads_q * num_kv_splits * qo_cumulative[idx_b];
        if constexpr (LSE) {
          lse_q_base = qo_cumulative[idx_b];
        }

        // for gqa packing, seq_len_qo must be 1
        seq_len_qo = 1;
      }

      // neglect seq_len_qo since it's always 1 for decode
      auto batch_dim = is_var_len ? 1 : s.batch;
      auto shape_Q = make_shape(head_group_q, s.head_size_qk, s.num_heads_kv, batch_dim);
      // shape
      auto total_seqlen_kv = params.mainloop.total_seqlen_kv;
      auto shape_K = make_shape(total_seqlen_kv, s.head_size_qk, s.num_heads_kv, batch_dim);
      auto shape_V = make_shape(s.head_size_vo, total_seqlen_kv, s.num_heads_kv, batch_dim);

      auto shape_O = make_shape(head_group_q, s.head_size_vo, s.num_heads_kv, num_kv_splits, batch_dim);
      auto shape_exp_sums = make_shape(head_group_q, num_kv_splits, s.num_heads_kv, batch_dim);
      auto shape_max_logits = make_shape(head_group_q, num_kv_splits, s.num_heads_kv, batch_dim);
      auto shape_sink = make_shape(s.num_heads_kv, head_group_q);

      int num_blocks_per_split = cute::ceil_div(windowed_k_blocks, num_kv_splits);

      // Per-sequence split decision: short sequences are treated as
      // single-split even when num_kv_splits > 1, avoiding precision
      // loss from the split-reduce roundtrip.
      bool is_single_split = (num_kv_splits > 1) && (windowed_k_blocks < p.min_blocks_for_split);

      int kv_split_offset;
      int num_effective_kv_blocks;
      if (is_single_split) {
        // Split 0 processes all blocks; splits 1+ skip entirely.
        if (idx_kv_split > 0) {
          continue;
        }
        kv_split_offset = k_block0;
        num_effective_kv_blocks = windowed_k_blocks;
      } else {
        kv_split_offset = k_block0 + idx_kv_split * num_blocks_per_split;
        num_effective_kv_blocks =
            cute::min(windowed_k_blocks - idx_kv_split * num_blocks_per_split, num_blocks_per_split);
      }

      if (num_effective_kv_blocks <= 0) {
        // no need computation
        continue;
      }

      auto dcQ = const_cast<ElementQ*>(p.Q + offset_q);
      auto dcK = const_cast<ElementK*>(p.K);
      auto dcV = const_cast<ElementV*>(p.V);
      auto ptrO = p.Oaccum + offset_o;
      auto ptrExp_sums = p.exp_sums + offset_exp_sums;
      auto ptrMax_logits = p.max_logits + offset_max_logits;

      auto layout_q = make_ordered_layout(shape_Q, Step<_1, _0, _2, _3>{});
      auto layout_k = make_ordered_layout(shape_K, Step<_2, _0, _1, _3>{});
      auto layout_v = make_ordered_layout(shape_V, Step<_0, _2, _1, _3>{});

      // auto layout_k = make_layout(shape_K, make_stride(get<0>(p.dK), _1{}, get<2>(p.dK), get<3>(p.dK)));
      // auto layout_v = make_layout(shape_V, make_stride(_1{}, get<1>(p.dV), get<2>(p.dV), get<3>(p.dV)));

      auto layout_o = make_ordered_layout(shape_O, Step<_1, _0, _2, _3, _4>{});
      auto layout_exp_sums = make_ordered_layout(shape_exp_sums, Step<_1, _0, _2, _3>{});
      auto layout_max_logits = make_ordered_layout(shape_max_logits, Step<_1, _0, _2, _3>{});
      auto layout_sink = make_ordered_layout(shape_sink, Step<_1, _0>{});

      Tensor Q = make_tensor(make_gmem_ptr(dcQ), layout_q);
      Tensor K = make_tensor(make_gmem_ptr(dcK), layout_k);
      Tensor V = make_tensor(make_gmem_ptr(dcV), layout_v);
      Tensor O = make_tensor(make_gmem_ptr(ptrO), layout_o);
      Tensor exp_sums = make_tensor(make_gmem_ptr(ptrExp_sums), layout_exp_sums);
      Tensor max_logits = make_tensor(make_gmem_ptr(ptrMax_logits), layout_max_logits);
      Tensor sinks = make_tensor(make_gmem_ptr(const_cast<ElementSink*>(p.sm_sink)), layout_sink);

      // O accumulator types
      FragA tArA;
      FragARow tA_max, tA_sum;

      // Main loop
      int l_coord = is_var_len ? 0 : idx_b;

      int start_blk = kv_split_offset;
      int end_blk = kv_split_offset + num_effective_kv_blocks;

      // FP8 KV: the per-tensor dequant scales baked into KernelArguments.
      // scale_k is applied to K in the mainloop GEMM1; scale_v is folded into
      // the softmax normalization in the epilogue (not the mainloop GEMM2).
      // Both default to 1.0f for non-fp8 KV; the fp8 dequant scalars are read
      // on-device from the descale pointers only in the fp8 instantiation
      // (avoids a host-side .item() D2H sync).
      float scale_k = 1.0f;
      float scale_v = 1.0f;
      if constexpr (CollectiveMainloop::Fp8KV) {
        scale_k = *p.scale_k_ptr;
        scale_v = *p.scale_v_ptr;
      }
      CollectiveMainloop mainloop(params.mainloop, shared_storage.mainloop);
      int bias_row_base = 0;
      if constexpr (CollectiveMainloop::HasRelBias) {
        int const q_token = is_var_len ? s.seq_len_qo.cumulative_length[idx_b] : idx_b * seq_len_qo;
        bias_row_base = params.mainloop.ptr_alibi_slopes ? head * head_group_q : q_token * s.num_heads_q + head_q_start;
      }

      mainloop(
          Q(_, _, head, l_coord),
          K(_, _, head, l_coord),
          V(_, _, head, l_coord),
          tArA,
          tA_max,
          tA_sum,
          blk_qv,
          idx_b,
          start_blk,
          end_blk,
          k_blocks,
          thr_id,
          seq_len,
          full_tile_offset,
          discard_seq_coord,
          scale_k,
          bias_row_base);

      if constexpr (!is_empty_v<MainloopSharedStorage> && !is_empty_v<EpilogueSharedStorage>) {
        sycl::group_barrier(get_work_group<3>());
      }

      // Epilogue
      CollectiveEpilogue epilogue{params.epilogue, shared_storage.epilogue};
      if constexpr (Sink) {
        auto sinks_per_kv = sinks(head, _);
        epilogue(
            O(_, _, head, idx_kv_split, l_coord),
            tArA,
            tA_max,
            tA_sum,
            blk_qv,
            thr_id,
            scale_v,
            exp_sums(_, _, head, l_coord),
            max_logits(_, _, head, l_coord),
            idx_kv_split,
            head_group_q,
            sinks_per_kv,
            num_kv_splits,
            is_single_split,
            p.softmax_lse,
            p.lse_head_stride,
            lse_q_base,
            head_q_start);
      } else {
        epilogue(
            O(_, _, head, idx_kv_split, l_coord),
            tArA,
            tA_max,
            tA_sum,
            blk_qv,
            thr_id,
            scale_v,
            exp_sums(_, _, head, l_coord),
            max_logits(_, _, head, l_coord),
            idx_kv_split,
            head_group_q,
            sinks,
            num_kv_splits,
            is_single_split,
            p.softmax_lse,
            p.lse_head_stride,
            lse_q_base,
            head_q_start);
      }
    }
  }
};

}  // namespace cutlass::fmha::kernel
