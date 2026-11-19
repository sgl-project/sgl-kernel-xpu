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
#include <array>
#include <type_traits>

#include "cute/algorithm/functional.hpp"
#include "cute/algorithm/gemm.hpp"
#include "cute/algorithm/subgroup_algorithms.hpp"
#include "cute/atom/mma_atom.hpp"
#include "cute/util/sycl_vec.hpp"
#include "cutlass/cutlass.h"
// Public sycl-tla has the make_scaled_* helpers in xe_common_blockscaled_mxfp.hpp.
#if __has_include("cutlass/gemm/collective/xe_mma_blockscaled_scale_traits.hpp")
#include "cutlass/gemm/collective/xe_mma_blockscaled_scale_traits.hpp"
#else
#include "cutlass/gemm/collective/xe_common_blockscaled_mxfp.hpp"
#endif
#include "cutlass/gemm/dispatch_policy.hpp"
#include "fmha_fusion.hpp"

namespace cutlass::fmha {

template <int Stages>
class XeDefault {};  // Default FMHA mainloop, P in registers.

};  // namespace cutlass::fmha

namespace cutlass::fmha::collective {

using namespace cute;
#if defined(__SYCL_DEVICE_ONLY__) && defined(SYCL_INTEL_TARGET)
using float2v = intel::vector_t<float, 2>;
// Two exp2 per lane issued as one SIMD32 `exp`.
CUTE_DEVICE float2v exp2_float2(float2v x) {
  float2v y;
  asm("exp (M1_NM,32) %0(0,0)<1> %1(0,0)<1;1,0>\n" : "=rw"(y) : "rw"(x));
  return y;
}

CUTE_DEVICE
uint32_t subgroup_any_less(float const& lhs, float const& rhs) {
  uint32_t result;
  asm("{\n"
      ".decl OUT_UD v_type=G type=UD num_elts=16 alias=<%0,0>\n"
      ".decl LHS_F v_type=G type=F num_elts=16 alias=<%1,0>\n"
      ".decl RHS_F v_type=G type=F num_elts=16 alias=<%2,0>\n"
      ".decl ANY_LESS v_type=P num_elts=16\n"
      "cmp.lt (M1_NM, 16) ANY_LESS LHS_F(0,0)<1;1,0> RHS_F(0,0)<1;1,0>\n"
      "(ANY_LESS.any) sel (M1_NM, 16) OUT_UD(0,0)<1> 0x1:ud 0x0:ud\n"
      "}\n"
      : "=rw"(result)
      : "rw"(lhs), "rw"(rhs));
  return result;
}
#else
CUTE_DEVICE
uint32_t subgroup_any_less(float const& /*lhs*/, float const& /*rhs*/) {
  CUTE_INVALID_CONTROL_PATH("subgroup_any_less requires Intel Xe SYCL device target");
}
#endif
/////////////////////////////////////////////////////////////////////////////////////////////////

template <
    class DispatchPolicy_,
    bool CausalMask_,
    bool LocalMask_,
    bool BlockScale_,
    bool F8kvF16mma_,
    bool PerTensorScale_,
    bool CachedKV_,
    bool PagedKV_,
    class TiledMMAQK_,  // Tiling for Q*K GEMM
    class TiledMMAPV_,  // Tiling for P*V GEMM
    int VTiles_,        // # of tiles in V dimension
    class TensorQ_,     // Global Q/K/V tensors
    class TensorK_,
    class TensorV_,
    class TensorScaleQ_,
    class TensorScaleK_,
    class TensorScaleV_,
    class TensorK_cache_,
    class TensorV_cache_,
    class TiledCopyQ_ = void,  // Optional TiledCopy for loading Q
    class TiledCopyK_ = void,  // Optional TiledCopy for loading K
    class TiledCopyV_ = void,  // Optional TiledCopy for loading V
    class TiledCopyK_cache_ = void,
    class TiledCopyV_cache_ = void,  // Optional TiledCopy for loading V_cache
    int FixedPageSize_ = -1>
struct FMHAFwdMainloop {
  static_assert(cutlass::detail::dependent_false<DispatchPolicy_>, "Could not find a mainloop specialization.");
};

/////////////////////////////////////////////////////////////////////////////////////////////////

template <
    int Stages,
    bool CausalMask_,
    bool LocalMask_,
    bool BlockScale_,
    bool F8kvF16mma_,
    bool PerTensorScale_,
    bool CachedKV_,
    bool PagedKV_,
    class TiledMMAQK_,
    class TiledMMAPV_,
    int VTiles_,
    class TensorQ_,
    class TensorK_,
    class TensorV_,
    class TensorScaleQ_,
    class TensorScaleK_,
    class TensorScaleV_,
    class TensorK_cache_,
    class TensorV_cache_,
    class TiledCopyQ_,
    class TiledCopyK_,
    class TiledCopyV_,
    class TiledCopyK_cache_,
    class TiledCopyV_cache_,
    int FixedPageSize_>
struct FMHAFwdMainloop<
    XeDefault<Stages>,
    CausalMask_,
    LocalMask_,
    BlockScale_,
    F8kvF16mma_,
    PerTensorScale_,
    CachedKV_,
    PagedKV_,
    TiledMMAQK_,
    TiledMMAPV_,
    VTiles_,
    TensorQ_,
    TensorK_,
    TensorV_,
    TensorScaleQ_,
    TensorScaleK_,
    TensorScaleV_,
    TensorK_cache_,
    TensorV_cache_,
    TiledCopyQ_,
    TiledCopyK_,
    TiledCopyV_,
    TiledCopyK_cache_,
    TiledCopyV_cache_,
    FixedPageSize_> {
  //
  // Type Aliases
  //
  using TiledMMAQK = TiledMMAQK_;
  using TiledMMAPV = TiledMMAPV_;
  using TileShapeQK = decltype(TiledMMAQK{}.tile_mnk());
  using TileShapePV = decltype(TiledMMAPV{}.tile_mnk());
  static constexpr int VTiles = VTiles_;
  static_assert(
      (VTiles * decltype(get<1>(TileShapePV{}))::value) % decltype(get<2>(TileShapeQK{}))::value == 0,
      "Head size (VTiles * PV N-tile) must be divisible by the QK K-tile (BLK_QK_D); "
      "check the ShapeQK/ShapePV tile configuration for this head dimension.");
  static constexpr int DTiles =
      VTiles * decltype(get<1>(TileShapePV{}))::value / decltype(get<2>(TileShapeQK{}))::value;
  using SubgroupLayoutQK = decltype(TiledMMAQK{}.get_atom_layout_mnk());
  using SGPerWG = decltype(product(take<1, 4>(shape(typename TiledMMAQK::ThrLayoutVMNK{}))));

  using TensorQ = TensorQ_;
  using TensorK = TensorK_;
  using TensorV = TensorV_;
  using ElementQ = typename TensorQ::element_type;
  static constexpr bool FP4Input = cute::is_same_v<ElementQ, cutlass::float_e2m1_t>;
  using TensorQ2D = decltype(TensorQ_{}(append<rank_v<TensorQ_>>(make_coord(_, _), 0)));
  using TensorK2D = decltype(TensorK_{}(append<rank_v<TensorK_>>(make_coord(_, _), 0)));
  using TensorV2D = decltype(TensorV_{}(append<rank_v<TensorV_>>(make_coord(_, _), 0)));
  using TiledCopyQ =
      conditional_t<is_void_v<TiledCopyQ_>, decltype(make_block_2d_copy_A(TiledMMAQK{}, TensorQ2D{})), TiledCopyQ_>;
  using TiledCopyK =
      conditional_t<is_void_v<TiledCopyK_>, decltype(make_block_2d_copy_B(TiledMMAQK{}, TensorK2D{})), TiledCopyK_>;
  using TiledCopyV =
      conditional_t<is_void_v<TiledCopyV_>, decltype(make_block_2d_copy_B(TiledMMAPV{}, TensorV2D{})), TiledCopyV_>;
  static constexpr bool BlockScale = BlockScale_;
  static constexpr bool F8kvF16mma = F8kvF16mma_;
  static constexpr bool PerTensorScale = PerTensorScale_;

  using TensorScaleQ = TensorScaleQ_;
  using TensorScaleK = TensorScaleK_;
  using TensorScaleV = TensorScaleV_;
  using TensorScaleQ2D = decltype(TensorScaleQ_{}(append<rank_v<TensorScaleQ_>>(make_coord(_, _), 0)));
  using TensorScaleK2D = decltype(TensorScaleK_{}(append<rank_v<TensorScaleK_>>(make_coord(_, _), 0)));
  using TensorScaleV2D = decltype(TensorScaleV_{}(append<rank_v<TensorScaleV_>>(make_coord(_, _), 0)));
  using ElementScaleQ = typename TensorScaleQ::element_type;
  using ElementScaleK = typename TensorScaleK::element_type;
  using ElementScaleV = typename TensorScaleV::element_type;
  using StrideScaleQ = decltype(stride(TensorScaleQ{}));
  using StrideScaleK = decltype(stride(TensorScaleK{}));
  using StrideScaleV = decltype(stride(TensorScaleV{}));
  using TensorK_cache = TensorK_cache_;
  using TensorV_cache = TensorV_cache_;
  using TensorK_cache2D = decltype(TensorK_cache_{}(append<rank_v<TensorK_cache_>>(make_coord(_, _), 0)));
  using TensorV_cache2D = decltype(TensorV_cache_{}(append<rank_v<TensorV_cache_>>(make_coord(_, _), 0)));
  using TiledCopyK_cache = conditional_t<
      is_void_v<TiledCopyK_cache_>,
      decltype(make_block_2d_copy_B(TiledMMAQK{}, TensorK_cache2D{})),
      TiledCopyK_cache_>;
  using TiledCopyV_cache = conditional_t<
      is_void_v<TiledCopyV_cache_>,
      decltype(make_block_2d_copy_B(TiledMMAPV{}, TensorV_cache2D{})),
      TiledCopyV_cache_>;

  // TODO: static_asserts on TiledMMAPV here...

  //
  // Accumulator types
  //
  // FragS:    accumulator for Q*K MMA
  // FragO:    accumulator for P*V MMAs.
  //           Note: v mode may be split into multiple pieces
  //             to reduce register pressure.
  // Frag*Row types are reductions of the corresponding Frag* types
  //   over rows.
  //
  template <typename TiledMMA>
  using FragC = decltype(TiledMMA{}.get_slice(0).partition_sg_fragment_C(
      make_identity_tensor(select<0, 1>(TiledMMA{}.tile_mnk()))));

  using FragS = FragC<TiledMMAQK>;
  using FragSRow = decltype(reduce<1>(FragS{}, sycl::plus<void>{}));
  using FragSPartialRow = decltype(reduce<1, ReduceMode::Vertical>(FragS{}, sycl::plus<void>{}));
  using FragSCol = decltype(reduce<0>(FragS{}, sycl::plus<void>{}));
  using ElementS = typename TiledMMAQK::ValTypeD;

  using SingleFragA = FragC<TiledMMAPV>;                       // (atom val,q',v')
  using FragA = expand_sg_fragment_t<SingleFragA, 1, VTiles>;  // (atom val,q',v',VV)
  using FragARow = decltype(reduce<1>(FragA{}, sycl::plus<void>{}));
  using ElementA = typename TiledMMAPV::ValTypeD;

  static constexpr bool CausalMask = CausalMask_;
  static constexpr bool LocalMask = LocalMask_;
  static constexpr bool CachedKV = CachedKV_;
  static constexpr bool PagedKV = PagedKV_;
  // Compile-time page-size specialization (-1: read from Params).
  static constexpr int FixedPageSize = FixedPageSize_;

  static constexpr int BLK_Q = get<0>(TileShapeQK{});
  static constexpr int BLK_K = get<1>(TileShapeQK{});
  static constexpr int BLK_QK_D = get<2>(TileShapeQK{});

  static constexpr int BLK_P = get<0>(TileShapePV{});
  static constexpr int BLK_V = get<1>(TileShapePV{});
  static constexpr int BLK_PV_D = get<2>(TileShapePV{});

  static constexpr int ATOM_Q = get<1>(typename TiledMMAQK::ThrLayoutVMNK{}.shape());
  static constexpr int ATOM_K = get<2>(typename TiledMMAQK::ThrLayoutVMNK{}.shape());
  static constexpr int ATOM_QK_D = get<3>(typename TiledMMAQK::ThrLayoutVMNK{}.shape());

  static constexpr int MMA_Q = get<0>(typename TiledMMAQK::Shape_MNK{});
  static constexpr int MMA_K = get<1>(typename TiledMMAQK::Shape_MNK{});
  static constexpr int MMA_QK_D = get<2>(typename TiledMMAQK::Shape_MNK{});

  static constexpr int ATOM_P = get<1>(typename TiledMMAPV::ThrLayoutVMNK{}.shape());
  static constexpr int ATOM_V = get<2>(typename TiledMMAPV::ThrLayoutVMNK{}.shape());
  static constexpr int ATOM_PV_D = get<3>(typename TiledMMAPV::ThrLayoutVMNK{}.shape());

  static constexpr int MMA_P = get<0>(typename TiledMMAPV::Shape_MNK{});
  static constexpr int MMA_V = get<1>(typename TiledMMAPV::Shape_MNK{});
  static constexpr int MMA_PV_D = get<2>(typename TiledMMAPV::Shape_MNK{});

  static constexpr int SG_Q = ceil_div(BLK_Q, ATOM_Q);
  static constexpr int SG_K = ceil_div(BLK_K, ATOM_K);
  static constexpr int SG_QK_D = ceil_div(BLK_QK_D, ATOM_QK_D);

  static constexpr int SG_P = ceil_div(BLK_P, ATOM_P);
  static constexpr int SG_V = ceil_div(BLK_V, ATOM_V);
  static constexpr int SG_PV_D = ceil_div(BLK_PV_D, ATOM_PV_D);

  static constexpr auto GROUP_K = 32;

  using DefScaleType = cutlass::float_ue8m0_t;
  using ElementScaleP = cute::conditional_t<BlockScale, ElementScaleV, DefScaleType>;

  // User-facing arguments
  struct Arguments {
    ElementS const scale;
    int const* ptr_page_table = nullptr;
    int page_size = 0;
    int num_pages_per_seq = 0;
    // Total number of rows in the paged K/V pool (num_pages * page_size).
    // Under PagedKV the physical tile index can address any page in the pool,
    // so the cache tensor must span the whole pool, not just seq_len_kv_cache.
    int total_seqlen_kv = 0;
    int window_size_left = -1;
    int window_size_right = -1;
  };

  // Kernel-facing parameters
  using Params = Arguments;

  // SLM data
  struct SharedStorage {};

  Params params;

  //
  // Methods
  //

  FMHAFwdMainloop(Params const& params_, SharedStorage&) : params(params_) {}

  static constexpr Params to_underlying_arguments(Arguments const& args, void* /* workspace */) {
    constexpr double kLog2e = 1.4426950408889634074;  // log_2(e)
    ElementS val = args.scale * static_cast<ElementS>(kLog2e);
    return Params{
        val,
        args.ptr_page_table,
        args.page_size,
        args.num_pages_per_seq,
        args.total_seqlen_kv,
        args.window_size_left,
        args.window_size_right};
  }

  CUTLASS_HOST_DEVICE static int window_size_left(Params const& params) {
    return params.window_size_left;
  }

  CUTLASS_HOST_DEVICE static int window_size_right(Params const& params) {
    return params.window_size_right;
  }

  CUTLASS_HOST_DEVICE static int page_size(Params const& params) {
    if constexpr (FixedPageSize > 0)
      return FixedPageSize;
    else
      return params.page_size;
  }

  CUTLASS_HOST_DEVICE static bool can_implement(Arguments const& args) {
    if constexpr (FixedPageSize > 0) {
      if (args.page_size != FixedPageSize) return false;
    }
    return true;
  }

  template <bool WithoutAcc, int KAtom, class ATensor, class BTensor, class CTensor>
  CUTE_DEVICE static constexpr void gemm_qk_wide_b(ATensor const& A, BTensor const& B, CTensor& C) {
    using MMAOp = typename TiledMMAQK::MMA_Op;
    using DVector = typename remove_extent<typename MMAOp::DRegisters>::type;
    using AVector = typename remove_extent<typename MMAOp::ARegisters>::type;
    using BVector = typename remove_extent<typename MMAOp::BRegisters>::type;
    using BWideVector = typename MMAOp::BWideVector;
    using CVector = typename remove_extent<typename MMAOp::CRegisters>::type;

    constexpr int MAtoms = decltype(size<1>(typename CTensor::layout_type{}))::value;
    constexpr int NAtoms = decltype(size<2>(typename CTensor::layout_type{}))::value;
    constexpr int Owner = NAtoms * (KAtom / 2);
    constexpr int BByteOffset = (KAtom % 2) * sizeof(BVector);

    static_assert(sizeof(BWideVector) == 2 * sizeof(BVector));

    auto rB = recast<BWideVector>(B);
    for_each(make_seq<NAtoms>{}, [&](auto n) {
      for_each(make_seq<MAtoms>{}, [&](auto m) {
        auto rD = recast<DVector>(C(_, m, n));
        auto rA = recast<AVector>(A(_, m));
        auto rC = recast<CVector>(C(_, m, n));
        if constexpr (WithoutAcc) {
          MMAOp::template fma<BByteOffset>(rD[0], rA[0], rB[Owner + decltype(n)::value]);
        } else {
          MMAOp::template fma<BByteOffset>(rD[0], rA[0], rB[Owner + decltype(n)::value], rC[0]);
        }
      });
    });
  }

  /* Block-scaled counterpart of gemm_qk_wide_b for MXFP8:
     BDPAS selects each K atom out of the wide fragment by byte offset,
     eliminating reorder and software packing for hardware block scaled GEMM. */
  template <
      bool NoAcc,
      int KAtom,
      class ATensor,
      class BTensor,
      class CTensor,
      class SFAVec,
      class SFBVec,
      class SFAMOff,
      class SFBNOff,
      class SFAKOff,
      class SFBKOff>
  CUTE_DEVICE static constexpr void gemm_qk_wide_b_scaled(
      ATensor const& A,
      BTensor const& B,
      CTensor& C,
      SFAVec const& sfa,
      SFBVec const& sfb,
      SFAMOff const& sfa_m_off,
      SFBNOff const& sfb_n_off,
      SFAKOff const& sfa_k_off,
      SFBKOff const& sfb_k_off) {
    using MMAOp = typename TiledMMAQK::MMA_Op;
    using DVector = typename remove_extent<typename MMAOp::DRegisters>::type;
    using AVector = typename remove_extent<typename MMAOp::ARegisters>::type;
    using BVector = typename remove_extent<typename MMAOp::BRegisters>::type;
    using BWideVector = typename MMAOp::BWideVector;
    using CVector = typename remove_extent<typename MMAOp::CRegisters>::type;

    constexpr int MAtoms = decltype(size<1>(typename CTensor::layout_type{}))::value;
    constexpr int NAtoms = decltype(size<2>(typename CTensor::layout_type{}))::value;
    constexpr int Owner = NAtoms * (KAtom / 2);
    constexpr int BByteOffset = (KAtom % 2) * sizeof(BVector);

    static_assert(sizeof(BWideVector) == 2 * sizeof(BVector));

    auto rB = recast<BWideVector>(B);
    for_each(make_seq<NAtoms>{}, [&](auto n) {
      for_each(make_seq<MAtoms>{}, [&](auto m) {
        auto rD = recast<DVector>(C(_, m, n));
        auto rA = recast<AVector>(A(_, m));
        auto rC = recast<CVector>(C(_, m, n));
        if constexpr (NoAcc) {
          MMAOp::template fma<BByteOffset>(
              rD[0],
              rA[0],
              rB[Owner + decltype(n)::value],
              sfa,
              sfb,
              static_cast<uint16_t>(sfa_m_off(0, decltype(m)::value, 0) + sfa_k_off(0, 0, KAtom)),
              static_cast<uint16_t>(sfb_n_off(0, decltype(n)::value, 0) + sfb_k_off(0, 0, KAtom)));
        } else {
          MMAOp::template fma<BByteOffset>(
              rD[0],
              rA[0],
              rB[Owner + decltype(n)::value],
              rC[0],
              sfa,
              sfb,
              static_cast<uint16_t>(sfa_m_off(0, decltype(m)::value, 0) + sfa_k_off(0, 0, KAtom)),
              static_cast<uint16_t>(sfb_n_off(0, decltype(n)::value, 0) + sfb_k_off(0, 0, KAtom)));
        }
      });
    });
  }

  static constexpr int kAtomsPerD =
      decltype(get<2>(TileShapeQK{}))::value / decltype(get<2>(typename TiledMMAQK::AtomShape_MNK{}))::value;
  static constexpr bool use_wide_b = !BlockScale_ && !F8kvF16mma_ && is_void_v<TiledCopyK_> &&
                                     sizeof_bits_v<typename TiledMMAQK::ValTypeB> == 8 &&
                                     (kAtomsPerD == 2 || kAtomsPerD == 4);
  static constexpr bool use_wide_b_scaled = BlockScale_ && !F8kvF16mma_ && is_void_v<TiledCopyK_> &&
                                            sizeof_bits_v<typename TiledMMAQK::ValTypeB> == 8 &&
                                            (kAtomsPerD == 2 || kAtomsPerD == 4);
  static constexpr bool preload_k = use_wide_b && DTiles == 1;

  template <bool GqaFusion = false, typename QVCoord>
  CUTLASS_DEVICE void operator()(
      TensorQ2D const& Q_2D,    // (q,d)
      TensorK2D const& K_2D,    // (k,d)
      TensorV2D const& V_2D,    // (d,k)
      FragA& tArA,              // Output accumulator (q,v)
      FragARow& tA_max,         // Softmax row-wise max accumulator
      FragSPartialRow& tA_sum,  // Softmax row-wise sum accumulator
      QVCoord blk_qv,           // WG tile indices: (Q,V)
      int blk_k0,               // K block range: [K0,K1)
      int blk_k1,
      int total_blk,  // Total # of K blocks
      int thr_id,
      int seq_len,
      int seq_len_kv_cache,
      int l_coord,
      int full_tile_offset,
      int discard_seq_coord,
      int causal_k_block_start = 0,
      int q_pos_base = 0,  // Tile-row offset of this block (GQA fusion / spec-decode)
      int gqa_fusion_q_per_head = 0,
      TensorK_cache2D const& K_cache_2D = TensorK_cache2D{},
      TensorV_cache2D const& V_cache_2D = TensorV_cache2D{},
      float scale_q = 1.0f,
      float scale_k = 1.0f,
      float scale_v = 1.0f,
      TensorScaleQ2D const& scaleQ = TensorScaleQ2D{},
      TensorScaleK2D const& scaleK = TensorScaleK2D{},
      TensorScaleV2D const& scaleV = TensorScaleV2D{},
      int prefetch_k1 = 0) {
    using namespace sycl::ext::oneapi::this_work_item;

    // Short dimension names:
    //    q = sequence len dimension for Q
    //    k = sequence len dimension for K
    //    d = head size dimension for K/Q
    //    v = head size dimension for V
    //   VV = MMA tile indices for V
    // Capital letters (Q, K, ...) refer to WG block indices.
    // Primed letters (q', k', ...) refer to atom block indices.

    auto tile_shape_v = make_shape(get<1>(TileShapePV{}) * C<VTiles>{}, get<2>(TileShapePV{}));

    /* Create proxy coordinate tensors for Q/K/P/V */
    Tensor cQ = make_identity_tensor(Q_2D.shape());               // (q,d)
    Tensor cK = make_identity_tensor(K_2D.shape());               // (k,d)
    Tensor cV = make_identity_tensor(V_2D.shape());               // (v,k)
    Tensor cK_cache = make_identity_tensor(K_cache_2D.shape());   // (k,d)
    Tensor cV_cache = make_identity_tensor(V_cache_2D.shape());   // (v,k)
    Tensor cP = make_identity_tensor(take<0, 2>(TileShapeQK{}));  // (q,k)

    /* Partition global tensors into workgroup tiles */
    Tensor gQ = local_tile(cQ, TileShapeQK{}, append(blk_qv, _), Step<_1, X, _1>{});          // (q,d,D)
    Tensor gK = local_tile(cK, TileShapeQK{}, make_coord(_, _, _), Step<X, _1, _1>{});        // (k,d,K,D)
    Tensor gV = local_tile(cV, tile_shape_v, make_coord(get<1>(blk_qv), _));                  // (v,k,K)
    Tensor gV_split = local_tile(gV, TileShapePV{}, make_coord(_, _, 0), Step<X, _1, _1>{});  // (v,k,VV,K)

    auto tile_shape_k = make_shape(get<1>(TileShapeQK{}), get<2>(TileShapeQK{}) * C<DTiles>{});
    Tensor gK_prefetch = local_tile(cK, tile_shape_k, make_coord(_, 0));                                  // (k,d,K)
    Tensor gK_cache = local_tile(cK_cache, TileShapeQK{}, make_coord(_, _, _), Step<X, _1, _1>{});        // (k,d,K,D)
    Tensor gV_cache = local_tile(cV_cache, tile_shape_v, make_coord(get<1>(blk_qv), _));                  // (v,k,K)
    Tensor gV_cache_split = local_tile(gV_cache, TileShapePV{}, make_coord(_, _, 0), Step<X, _1, _1>{});  // (v,k,VV,K)

    /* Create global -> register copies */
    TiledCopyQ copy_q{Q_2D};
    TiledCopyK copy_k{K_2D};
    TiledCopyV copy_v{V_2D};
    TiledCopyK_cache copy_k_cache{K_cache_2D};
    TiledCopyV_cache copy_v_cache{V_cache_2D};

    /* Create MMAs */
    TiledMMAQK mma_qk{};
    TiledMMAPV mma_pv{};
    auto mma_qk_without_acc = mma_qk.without_acc();

    /* Slice TiledCopy/TiledMMA operations down to to work-item level */
    auto thr_copy_q = copy_q.get_slice(thr_id);
    auto thr_copy_k = copy_k.get_slice(thr_id);
    auto thr_copy_v = copy_v.get_slice(thr_id);
    auto thr_copy_k_cache = copy_k_cache.get_slice(thr_id);
    auto thr_copy_v_cache = copy_v_cache.get_slice(thr_id);
    auto thr_mma_qk = mma_qk.get_slice(thr_id);
    auto thr_mma_pv = mma_pv.get_slice(thr_id);

    /* Partition coordinate tensors for copy */
    auto tQgQ = thr_copy_q.partition_S(gQ);        // (atom_val,q',d',D)
    auto tKgK = thr_copy_k.partition_S(gK);        // (atom_val,k',d',K,D)
    auto tVgV = thr_copy_v.partition_S(gV_split);  // (atom_val,v',k',VV,K)
    auto tKgK_cache = thr_copy_k_cache.partition_S(gK_cache);
    auto tVgV_cache = thr_copy_v_cache.partition_S(gV_cache_split);

    /* Create register fragments for MMA and copies */
    auto tQrQ = thr_copy_q.partition_sg_fragment_D(gQ(_, _, 0));
    [[maybe_unused]] auto tSrQ = thr_mma_qk.partition_sg_fragment_A(gQ(_, _, 0));
    std::array<decltype(tSrQ), DTiles> tSrQ_arr;

    auto tKrK = thr_copy_k.partition_sg_fragment_D(gK(_, _, 0, 0));
    auto tSrK = thr_mma_qk.partition_sg_fragment_B(gK(_, _, 0, 0));

    auto tSrS = thr_mma_qk.partition_sg_fragment_C(cP);
    auto tArP = thr_mma_pv.partition_sg_fragment_A(cP);

    auto tVrV = thr_copy_v.partition_sg_fragment_D(gV_split(_, _, 0, 0));
    auto tArV = thr_mma_pv.partition_sg_fragment_B(gV_split(_, _, 0, 0));

    /* Create TiledCopy objects for prefetches */
    constexpr int RegularKVPrefetchSGs = cute::bit_floor(static_cast<unsigned>(SGPerWG::value));
    constexpr int RegularKVPrefetchThreads = RegularKVPrefetchSGs * intel::sg_size;
    constexpr bool kUseDuplicatePrefetch = RegularKVPrefetchSGs != static_cast<int>(SGPerWG::value);
    int prefetch_thr_id = thr_id;
    if constexpr (kUseDuplicatePrefetch) {
      prefetch_thr_id %= RegularKVPrefetchThreads;
    }
    auto prefetch_k = make_block_2d_prefetch<RegularKVPrefetchSGs>(tile_shape_k, K_2D);
    auto prefetch_v = make_block_2d_prefetch<RegularKVPrefetchSGs>(tile_shape_v, V_2D);
    auto prefetch_k_cache = make_block_2d_prefetch<RegularKVPrefetchSGs>(tile_shape_k, K_cache_2D);
    auto prefetch_v_cache = make_block_2d_prefetch<RegularKVPrefetchSGs>(tile_shape_v, V_cache_2D);

    /* Partition global tensors for prefetch */
    auto pKgK = prefetch_k.get_slice(prefetch_thr_id).partition_S(gK_prefetch);
    auto pVgV = prefetch_v.get_slice(prefetch_thr_id).partition_S(gV);
    auto pKgK_cache = prefetch_k_cache.get_slice(prefetch_thr_id).partition_S(gK_prefetch);
    auto pVgV_cache = prefetch_v_cache.get_slice(prefetch_thr_id).partition_S(gV);
    const auto subgroup_id = thr_id / intel::sg_size;

    using ScaleCopyQK = void;
    using ScaleCopyPV = void;
    auto scale_context_qk = [&]() {
      if constexpr (BlockScale) {
        auto scale_copy_Q = gemm::collective::make_scaled_copy<ScaleCopyQK, ElementScaleQ, SG_Q, SG_QK_D, GROUP_K>(
            scaleQ, 0, 0, size<4>(tKgK));
        auto scale_copy_K = gemm::collective::make_scaled_copy<ScaleCopyQK, ElementScaleK, SG_K, SG_QK_D, GROUP_K>(
            scaleK, 0, 0, size<4>(tKgK));
        auto scale_prefetch_Q =
            gemm::collective::make_scaled_prefetch<decltype(get<0>(scale_copy_Q)), SG_Q, SG_QK_D, GROUP_K>(
                get<0>(scale_copy_Q), 0, l_coord, size<4>(tKgK));
        auto scale_prefetch_K =
            gemm::collective::make_scaled_prefetch<decltype(get<0>(scale_copy_K)), SG_K, SG_QK_D, GROUP_K>(
                get<0>(scale_copy_K), 0, l_coord, size<4>(tKgK));
        auto scale_offsets_qk = gemm::collective::make_scaled_offsets<
            decltype(size<1>(tSrQ.shape()))::value,
            decltype(size<1>(tSrK.shape()))::value,
            decltype(size<2>(tSrK.shape()))::value,
            MMA_QK_D,
            GROUP_K,
            typename cute::remove_cvref_t<decltype(get<0>(scale_copy_Q))>::BlockShape,
            typename cute::remove_cvref_t<decltype(get<0>(scale_copy_K))>::BlockShape>();
        return cute::make_tuple(scale_copy_Q, scale_copy_K, scale_prefetch_Q, scale_prefetch_K, scale_offsets_qk);
      } else {
        return cute::tuple<>{};
      }
    }();

    auto scale_context_pv = [&]() {
      if constexpr (BlockScale) {
        auto scale_copy_P =
            gemm::collective::make_scaled_copy<ScaleCopyPV, ElementScaleP, SG_P, SG_PV_D, GROUP_K>(scaleV);
        auto scale_copy_V = gemm::collective::make_scaled_copy<ScaleCopyPV, ElementScaleV, SG_V, SG_PV_D, GROUP_K>(
            scaleV, 0, 0, blk_k1);
        auto scale_prefetch_V =
            gemm::collective::make_scaled_prefetch<decltype(get<0>(scale_copy_V)), SG_V, SG_PV_D, GROUP_K>(
                get<0>(scale_copy_V), 0, l_coord, blk_k1);
        auto scale_offsets_pv = gemm::collective::make_scaled_offsets<
            decltype(size<1>(tArP.shape()))::value,
            decltype(size<1>(tArV.shape()))::value,
            decltype(size<2>(tArV.shape()))::value,
            MMA_PV_D,
            GROUP_K,
            typename cute::remove_cvref_t<decltype(get<0>(scale_copy_P))>::BlockShape,
            typename cute::remove_cvref_t<decltype(get<0>(scale_copy_V))>::BlockShape>();
        return cute::make_tuple(scale_copy_P, scale_copy_V, scale_prefetch_V, scale_offsets_pv);
      } else {
        return cute::tuple<>{};
      }
    }();

    // ------
    // Kernel
    // ------

    /* Initialization steps for first block: Q/K prefetch, O init */
    /* TODO: limit D prefetch for large head size, and reorder K prefetches */
    constexpr int kv_stride = get<1>(TileShapeQK{});
    auto k_seq_delta = [](auto n) { return make_coord(n, _0{}); };
    auto v_seq_delta = [](auto n) { return make_coord(_0{}, n); };

    int kblocks_cache = ceil_div(seq_len_kv_cache, get<1>(TileShapeQK{}));
    int const eff_prefetch_k1 = prefetch_k1 > blk_k1 ? prefetch_k1 : blk_k1;
    int const prefetch_cache_end = CachedKV ? cute::min(eff_prefetch_k1, kblocks_cache) : 0;
    [[maybe_unused]] int const tiles_per_page = PagedKV ? int(uint32_t(page_size(params)) / BLK_K) : 1;
    [[maybe_unused]] int const page_shift = sycl::ctz(tiles_per_page);
    [[maybe_unused]] int const tile_in_page_mask = tiles_per_page - 1;
    [[maybe_unused]] int const batch_offset = l_coord * params.num_pages_per_seq;
    [[maybe_unused]] int const* seq_pages = PagedKV ? (params.ptr_page_table + batch_offset) : nullptr;
    [[maybe_unused]] int const last_cache_tile = cute::max(prefetch_cache_end - 1, 0);

    auto const tile_sg = get_sub_group();
    int const tile_lane = tile_sg.get_local_linear_id();
    auto chunk_page_ids = [&](int k) { return seq_pages[cute::min(k + tile_lane, last_cache_tile) >> page_shift]; };
    auto chunk_tiles = [&](int k, int page_ids) {
      return (page_ids << page_shift) | (cute::min(k + tile_lane, last_cache_tile) & tile_in_page_mask);
    };

    static_assert(Stages >= 1 && Stages + 2 <= intel::sg_size);
    int chunk_k = blk_k0;
    int kv_chunk = 0;
    int first_chunk_page_ids = 0;
    int next_chunk_page_ids = 0;
    if constexpr (CachedKV && PagedKV) {
      if (prefetch_cache_end > 0) {
        first_chunk_page_ids = chunk_page_ids(chunk_k);
        next_chunk_page_ids = chunk_page_ids(chunk_k + intel::sg_size);
      }
    }

    /* Preload + reorder Q once; reused across all K iterations. */
    CUTLASS_PRAGMA_UNROLL
    for (int d = 0; d < DTiles; d++) {
      copy(copy_q, tQgQ(_, _, _, d), tQrQ);
      reorder(tQrQ, tSrQ_arr[d]);
    }

    std::array<int, Stages + 2> kv_tile_window{};
    if constexpr (CachedKV && PagedKV) {
      if (prefetch_cache_end > 0) {
        kv_chunk = chunk_tiles(chunk_k, first_chunk_page_ids);
        CUTLASS_PRAGMA_UNROLL
        for (int stage = 0; stage <= Stages + 1; stage++) {
          kv_tile_window[stage] = group_broadcast(tile_sg, kv_chunk, stage);
        }
      }
    } else if constexpr (CachedKV) {
      if (prefetch_cache_end > 0) {
        CUTLASS_PRAGMA_UNROLL
        for (int stage = 0; stage <= Stages + 1; stage++) {
          kv_tile_window[stage] = blk_k0 + stage;
        }
      }
    }

    auto window_tile_delta = [&](int stage) {
      if constexpr (PagedKV) {
        return (kv_tile_window[stage + 1] - kv_tile_window[stage]) * kv_stride;
      } else {
        return kv_stride;
      }
    };
    auto advance_tile_window = [&](int K) {
      if constexpr (CachedKV && PagedKV) {
        CUTLASS_PRAGMA_UNROLL
        for (int stage = 0; stage <= Stages; stage++) {
          kv_tile_window[stage] = kv_tile_window[stage + 1];
        }
        int const k = K + Stages + 2;
        if (k == chunk_k + intel::sg_size) {
          chunk_k = k;
          kv_chunk = chunk_tiles(k, next_chunk_page_ids);
          next_chunk_page_ids = chunk_page_ids(k + intel::sg_size);
        }
        kv_tile_window[Stages + 1] = group_broadcast(tile_sg, kv_chunk, k - chunk_k);
      } else if constexpr (CachedKV) {
        CUTLASS_PRAGMA_UNROLL
        for (int stage = 0; stage <= Stages + 1; stage++) {
          kv_tile_window[stage] += 1;
        }
      }
    };

    int const initial_cache_k = CachedKV ? kv_tile_window[0] : 0;

    using PreparedK_t = decltype(prepare_payloads(copy_k, tKgK(_, _, _, 0, 0)));
    using PreparedV_t = decltype(prepare_payloads(copy_v, tVgV(_, _, _, 0, 0)));
    using PreparedKCache_t = decltype(prepare_payloads(copy_k_cache, tKgK_cache(_, _, _, 0, 0)));
    using PreparedVCache_t = decltype(prepare_payloads(copy_v_cache, tVgV_cache(_, _, _, 0, 0)));
    std::array<PreparedK_t, DTiles> prepared_k;
    std::array<PreparedV_t, VTiles> prepared_v;
    std::array<PreparedKCache_t, DTiles> prepared_k_cache;
    std::array<PreparedVCache_t, VTiles> prepared_v_cache;

    CUTLASS_PRAGMA_UNROLL
    for (int d = 0; d < DTiles; d++) {
      if constexpr (CachedKV) {
        prepared_k_cache[d] = prepare_payloads(copy_k_cache, tKgK_cache(_, _, _, initial_cache_k, d));
      } else {
        prepared_k[d] = prepare_payloads(copy_k, tKgK(_, _, _, 0, d));
      }
    }
    CUTLASS_PRAGMA_UNROLL
    for (int VV = 0; VV < VTiles; VV++) {
      if constexpr (CachedKV) {
        prepared_v_cache[VV] = prepare_payloads(copy_v_cache, tVgV_cache(_, _, _, VV, initial_cache_k));
      } else {
        prepared_v[VV] = prepare_payloads(copy_v, tVgV(_, _, _, VV, 0));
      }
    }

    using PreparedPK_t = decltype(prepare_payloads(prefetch_k, pKgK(_, _, _, 0)));
    using PreparedPV_t = decltype(prepare_payloads(prefetch_v, pVgV(_, _, _, 0)));
    using PreparedPKCache_t = decltype(prepare_payloads(prefetch_k_cache, pKgK_cache(_, _, _, 0)));
    using PreparedPVCache_t = decltype(prepare_payloads(prefetch_v_cache, pVgV_cache(_, _, _, 0)));
    [[maybe_unused]] PreparedPK_t prepared_pk;
    [[maybe_unused]] PreparedPV_t prepared_pv;
    [[maybe_unused]] PreparedPKCache_t prepared_pk_cache;
    [[maybe_unused]] PreparedPVCache_t prepared_pv_cache;

    if constexpr (!CachedKV) {
      prepared_pk = prepare_payloads(prefetch_k, pKgK(_, _, _, 0));
      prepared_pv = prepare_payloads(prefetch_v, pVgV(_, _, _, 0));
      const int k_start = (blk_k0 > kblocks_cache ? blk_k0 : kblocks_cache) - kblocks_cache;
      if (k_start > 0) {
        const int k_start_delta = k_start * kv_stride;
        CUTLASS_PRAGMA_UNROLL
        for (int d = 0; d < DTiles; d++) {
          prepared_k[d] += k_seq_delta(k_start_delta);
        }
        CUTLASS_PRAGMA_UNROLL
        for (int VV = 0; VV < VTiles; VV++) {
          prepared_v[VV] += v_seq_delta(k_start_delta);
        }
        prepared_pk += k_seq_delta(k_start_delta);
        prepared_pv += v_seq_delta(k_start_delta);
      }
      if constexpr (!GqaFusion) {
        CUTLASS_PRAGMA_UNROLL
        for (int K = 0; K < Stages; K++) {
          prefetch(prefetch_k, prepared_pk);
          prepared_pk += k_seq_delta(kv_stride);
        }
        CUTLASS_PRAGMA_UNROLL
        for (int K = 0; K < Stages; K++) {
          prefetch(prefetch_v, prepared_pv);
          prepared_pv += v_seq_delta(kv_stride);
        }
      }
    }
    if constexpr (CachedKV) {
      prepared_pk_cache = prepare_payloads(prefetch_k_cache, pKgK_cache(_, _, _, 0));
      prepared_pv_cache = prepare_payloads(prefetch_v_cache, pVgV_cache(_, _, _, 0));
      if (blk_k0 < prefetch_cache_end) {
        int const initial_row = initial_cache_k * kv_stride;
        prepared_pk_cache += k_seq_delta(initial_row);
        prepared_pv_cache += v_seq_delta(initial_row);
        CUTLASS_PRAGMA_UNROLL
        for (int stage = 0; stage < Stages; stage++) {
          if (blk_k0 + stage >= prefetch_cache_end) break;
          int const row_delta = window_tile_delta(stage);
          prefetch(prefetch_k_cache, prepared_pk_cache);
          prepared_pk_cache += k_seq_delta(row_delta);
        }
        CUTLASS_PRAGMA_UNROLL
        for (int stage = 0; stage < Stages; stage++) {
          if (blk_k0 + stage >= prefetch_cache_end) break;
          int const row_delta = window_tile_delta(stage);
          prefetch(prefetch_v_cache, prepared_pv_cache);
          prepared_pv_cache += v_seq_delta(row_delta);
        }
      }
    }
    if constexpr (BlockScale) {
      const int q_coord = get<0>(blk_qv) * BLK_Q + (subgroup_id / ATOM_K) * SG_Q;
      auto& tiled_prefetch_scaleQ = get<0>(get<2>(scale_context_qk));
      auto prefetch_iter_scaleQ = get<1>(get<2>(scale_context_qk));
      auto& tiled_prefetch_scaleK = get<0>(get<3>(scale_context_qk));
      auto prefetch_iter_scaleK = get<1>(get<3>(scale_context_qk));
      prefetch_iter_scaleQ.data().coord_ = {q_coord, 0, l_coord};
      for (int D = 0; D < DTiles; D++) {
        prefetch(tiled_prefetch_scaleQ, prefetch_iter_scaleQ(_, _, _, D));
      }

      for (int K = 0; K < Stages; K++) {
        const int k_coord = K * BLK_K + (subgroup_id % ATOM_K) * SG_K;
        prefetch_iter_scaleK.data().coord_ = {k_coord, 0, l_coord};
        for (int D = 0; D < DTiles; D++) {
          prefetch(tiled_prefetch_scaleK, prefetch_iter_scaleK(_, _, _, D));
        }
      }
    }

    /* Preload scaleQ once; reused across all K iterations (BlockScale only).
     * scaleQ depends on (q_coord, l_coord, D) only -- all KV-loop invariants. */
    auto scaleQ_arr_ctx = [&]() {
      if constexpr (BlockScale) {
        using FragScaleQ_t = cute::remove_cvref_t<decltype(get<2>(get<0>(scale_context_qk)))>;
        std::array<FragScaleQ_t, DTiles> arr{};
        auto& tiled_copy_scaleQ = get<0>(get<0>(scale_context_qk));
        auto copy_iter_scaleQ = get<1>(get<0>(scale_context_qk));
        const int q_coord_sc = get<0>(blk_qv) * BLK_Q + (subgroup_id / ATOM_K) * SG_Q;
        copy_iter_scaleQ.data().coord_ = {q_coord_sc, 0, l_coord};
        CUTLASS_PRAGMA_UNROLL
        for (int D = 0; D < DTiles; D++) {
          copy(tiled_copy_scaleQ, copy_iter_scaleQ(_, _, _, D), arr[D]);
        }
        return arr;
      } else {
        return cute::tuple<>{};
      }
    }();

    clear(tArA);
    fill(tA_max, cutlass::platform::numeric_limits<ElementA>::lowest());
    clear(tA_sum);

    int const cache_end = CachedKV ? cute::min(blk_k1, kblocks_cache) : 0;
    int const new_start = blk_k0 > kblocks_cache ? blk_k0 : kblocks_cache;
    if constexpr (preload_k) {
      if constexpr (CachedKV) {
        if (blk_k0 < cache_end) {
          copy(copy_k_cache, prepared_k_cache[0], tKrK);
          prepared_k_cache[0] += k_seq_delta(window_tile_delta(0));
        }
      } else {
        if (new_start < blk_k1) {
          copy(copy_k, prepared_k[0], tKrK);
          prepared_k[0] += k_seq_delta(kv_stride);
        }
      }
    }

    int const seq_len_new = seq_len - seq_len_kv_cache;
    bool const check_remainder_k = (seq_len_new % get<1>(TileShapeQK{}) != 0);
    bool const check_remainder_k_cache = CachedKV && (seq_len_kv_cache % get<1>(TileShapeQK{}) != 0);

    constexpr int kAtomsPerD =
        decltype(get<2>(TileShapeQK{}))::value / decltype(get<2>(typename TiledMMAQK::AtomShape_MNK{}))::value;
    /* Main loop body */
    auto mainloop_body = [&](auto cached_k, auto is_masked_block, int K, auto& copy_k_cur, auto& copy_v_cur) {
#if not defined(CUTLASS_TEST_FOR_CRI)
      /* Split barrier to keep threads together */
      constexpr auto barrier_scope = (CausalMask || LocalMask) ? ScopeSubgroup : ScopeWorkgroup;
      barrier_arrive(barrier_scope);
#endif
      constexpr bool is_cache = decltype(cached_k)::value;
      constexpr bool IsMaskedBlock = decltype(is_masked_block)::value;
      constexpr bool preload_k_cur = preload_k;

      [[maybe_unused]] int const row_delta = is_cache ? window_tile_delta(0) : kv_stride;
      [[maybe_unused]] int const next_row_delta = is_cache ? window_tile_delta(1) : kv_stride;
      [[maybe_unused]] int const prefetch_row_delta = is_cache ? window_tile_delta(Stages) : kv_stride;

      int k_idx;
      if constexpr (is_cache) {
        k_idx = PagedKV ? kv_tile_window[0] : K;
      } else {
        k_idx = K - kblocks_cache;
      }

      // Paged tail tile: rows past seq_len_kv_cache are stale slots of the request's last
      // page and may hold NaN/Inf, which P=0 would still turn into NaN. Re-point the V
      // copy at a view whose row extent ends at the last valid key, so the block load
      // zero-fills the stale rows.
      if constexpr (is_cache && PagedKV) {
        if (check_remainder_k_cache && K == kblocks_cache - 1) {
          int const valid_rows = k_idx * kv_stride + (seq_len_kv_cache - K * kv_stride);
          copy_v_cache = TiledCopyV_cache{make_tensor(
              V_cache_2D.data(), make_layout(make_shape(get<0>(V_cache_2D.shape()), valid_rows), V_cache_2D.stride()))};
          CUTLASS_PRAGMA_UNROLL
          for (int VV = 0; VV < VTiles; VV++) {
            prepared_v_cache[VV] = prepare_payloads(copy_v_cache, tVgV_cache(_, _, _, VV, k_idx));
          }
        }
      }

      if constexpr (is_cache) {
        prefetch(prefetch_v_cache, prepared_pv_cache);
        prepared_pv_cache += v_seq_delta(prefetch_row_delta);
      } else if constexpr (!GqaFusion) {
        prefetch(prefetch_v, prepared_pv);
        prepared_pv += v_seq_delta(kv_stride);
      }
      /* GEMM 1: S = K * Q */
      CUTLASS_PRAGMA_UNROLL

      for (int D = 0; D < DTiles; D++) {
        if constexpr (!preload_k_cur) {
          if constexpr (is_cache) {
            copy(copy_k_cache, prepared_k_cache[D], tKrK);
            prepared_k_cache[D] += k_seq_delta(row_delta);
          } else {
            copy(copy_k_cur, prepared_k[D], tKrK);
            prepared_k[D] += k_seq_delta(kv_stride);
          }

          if constexpr (!use_wide_b && !use_wide_b_scaled) {
            reorder(tKrK, tSrK);
          }
        }

        if constexpr (BlockScale) {
          if constexpr (sizeof_bits_v<ElementQ> <= 8) {
            static_assert(SG_QK_D >= 32, "Intel Xe blockscaled MMA requires SG_QK_D to be at least 32.");
            static_assert(SG_PV_D >= 32, "Intel Xe blockscaled MMA requires SG_PV_D to be at least 32.");
          }

          static_assert(SG_Q == SG_P && SG_K == SG_PV_D && BLK_P == BLK_Q);

          const int k_coord = K * BLK_K + (subgroup_id % ATOM_K) * SG_K;

          auto& tiled_copy_scaleK = get<0>(get<1>(scale_context_qk));
          auto copy_iter_scaleK = get<1>(get<1>(scale_context_qk));
          auto fragment_scaleK = get<2>(get<1>(scale_context_qk));
          auto [gemm_qm_offsets, gemm_kn_offsets, gemm_qk_offsets, gemm_kk_offsets] = get<4>(scale_context_qk);

          auto& fragment_scaleQ_d = scaleQ_arr_ctx[D];
          using scaleQSize = decltype(size(fragment_scaleQ_d));
          using scaleKSize = decltype(size(fragment_scaleK));

          copy_iter_scaleK.data().coord_ = {k_coord, 0, l_coord};
          copy(tiled_copy_scaleK, copy_iter_scaleK(_, _, _, D), fragment_scaleK);

          if constexpr (use_wide_b_scaled) {
            auto sfa_vec = recast<intel::vector_t<ElementScaleQ, scaleQSize::value>>(fragment_scaleQ_d);
            auto sfb_vec = recast<intel::vector_t<ElementScaleK, scaleKSize::value>>(fragment_scaleK);
            auto const& qk_offsets = get<4>(scale_context_qk);
            auto const& tSrQ_d = tSrQ_arr[D];
            if (D == 0) {
              for_each(make_seq<kAtomsPerD>{}, [&](auto k) {
                constexpr int KAtom = decltype(k)::value;
                gemm_qk_wide_b_scaled<KAtom == 0, KAtom>(
                    tSrQ_d(_, _, k),
                    tKrK,
                    tSrS,
                    sfa_vec[0],
                    sfb_vec[0],
                    get<0>(qk_offsets),
                    get<1>(qk_offsets),
                    get<2>(qk_offsets),
                    get<3>(qk_offsets));
              });
            } else {
              for_each(make_seq<kAtomsPerD>{}, [&](auto k) {
                constexpr int KAtom = decltype(k)::value;
                gemm_qk_wide_b_scaled<false, KAtom>(
                    tSrQ_d(_, _, k),
                    tKrK,
                    tSrS,
                    sfa_vec[0],
                    sfb_vec[0],
                    get<0>(qk_offsets),
                    get<1>(qk_offsets),
                    get<2>(qk_offsets),
                    get<3>(qk_offsets));
              });
            }
          } else {
            Tensor scaleQ_view = make_tensor(
                recast<intel::vector_t<ElementScaleQ, scaleQSize::value>>(fragment_scaleQ_d).data(),
                make_layout(Shape<_1, decltype(size<1>(tSrQ.shape())), _1>{}, Stride<_1, _0, _0>{}));
            Tensor scaleK_view = make_tensor(
                recast<intel::vector_t<ElementScaleK, scaleKSize::value>>(fragment_scaleK).data(),
                make_layout(Shape<_1, decltype(size<1>(tSrK.shape())), _1>{}, Stride<_1, _0, _0>{}));

            auto zipped_q = make_zip_tensor(tSrQ_arr[D], scaleQ_view, gemm_qm_offsets, gemm_qk_offsets);
            auto zipped_k = make_zip_tensor(tSrK, scaleK_view, gemm_kn_offsets, gemm_kk_offsets);

            if (D == 0) {
              cute::gemm(mma_qk_without_acc, zipped_q, zipped_k, tSrS);
            } else {
              cute::gemm(mma_qk, zipped_q, zipped_k, tSrS);
            }
          }
        } else {
          if constexpr (use_wide_b) {
            auto const& tSrQ_d = tSrQ_arr[D];
            if (D == 0) {
              for_each(make_seq<kAtomsPerD>{}, [&](auto k) {
                constexpr int KAtom = decltype(k)::value;
                gemm_qk_wide_b<KAtom == 0, KAtom>(tSrQ_d(_, _, k), tKrK, tSrS);
              });
            } else {
              for_each(make_seq<kAtomsPerD>{}, [&](auto k) {
                constexpr int KAtom = decltype(k)::value;
                gemm_qk_wide_b<false, KAtom>(tSrQ_d(_, _, k), tKrK, tSrS);
              });
            }
          } else {
            if constexpr (F8kvF16mma) {
              dequantize(tSrK, scale_k);
            }
            auto const& tSrQ_d = tSrQ_arr[D];
            if (D == 0) {
              cute::gemm(mma_qk_without_acc, tSrQ_d(_, _, 0), tSrK(_, _, 0), tSrS);
              CUTLASS_PRAGMA_UNROLL
              for (int k = 1; k < kAtomsPerD; k++) {
                cute::gemm(mma_qk, tSrQ_d(_, _, k), tSrK(_, _, k), tSrS);
              }
            } else {
              cute::gemm(mma_qk, tSrQ_d, tSrK, tSrS);
            }
          }
        }
      }

      /* K prefetch for next iteration */
      if constexpr (is_cache) {
        advance_tile_window(K);
        prefetch(prefetch_k_cache, prepared_pk_cache);
        prepared_pk_cache += k_seq_delta(prefetch_row_delta);
      } else if constexpr (!GqaFusion) {
        prefetch(prefetch_k, prepared_pk);
        prepared_pk += k_seq_delta(kv_stride);
      }
      // Prefetch V scale
      if constexpr (BlockScale) {
        auto& tiled_prefetch_scaleV = get<0>(get<2>(scale_context_pv));
        auto prefetch_iter_scaleV = get<1>(get<2>(scale_context_pv));
        CUTLASS_PRAGMA_UNROLL
        for (int VV = 0; VV < VTiles; VV++) {
          const int v_coord = get<1>(blk_qv) * VTiles * BLK_V + VV * BLK_V + (subgroup_id % ATOM_V) * SG_V;
          prefetch_iter_scaleV.data().coord_ = {v_coord, 0, l_coord};
          prefetch(tiled_prefetch_scaleV, prefetch_iter_scaleV(_, _, _, K - kblocks_cache));
        }
      }
      /* Causal masking */
      if constexpr (CausalMask && IsMaskedBlock) {
        if constexpr (is_cache) {
          if (K >= causal_k_block_start) {
            Tensor cPgP = make_identity_tensor(make_shape(seq_len, seq_len));
            Tensor gP = local_tile(cPgP, take<0, 2>(TileShapeQK{}), make_coord(get<0>(blk_qv), K));
            auto cS_thread = thr_mma_qk.partition_C(gP);
            // Skip the per-element mask when the whole tile is visible to every row.
            const int row_off = get<0>(blk_qv) * BLK_Q;
            const int col_off = K * BLK_K;
            const int row_lo = (GqaFusion && gqa_fusion_q_per_head > 0) ? 0 : row_off;
            if (col_off + BLK_K - 1 > row_lo + full_tile_offset) {
              CUTLASS_PRAGMA_UNROLL
              for (int i = 0; i < tSrS.size(); ++i) {
                int row_idx = get<0>(cS_thread(i));
                int col_idx = get<1>(cS_thread(i));
                int row_q_idx = (GqaFusion && gqa_fusion_q_per_head > 0)
                                    ? ((q_pos_base + row_idx) % gqa_fusion_q_per_head)
                                    : row_idx;
                tSrS(i) = (col_idx > full_tile_offset + row_q_idx) ? ElementS(-INFINITY) : tSrS(i);
              }
            }
          }
        } else if (K >= causal_k_block_start) {
          int new_k_tile = K - kblocks_cache;
          Tensor cPgP = make_identity_tensor(make_shape(seq_len, seq_len));
          Tensor gP = local_tile(cPgP, take<0, 2>(TileShapeQK{}), make_coord(get<0>(blk_qv), new_k_tile));
          auto cS_thread = thr_mma_qk.partition_C(gP);
          CUTLASS_PRAGMA_UNROLL
          for (int i = 0; i < tSrS.size(); ++i) {
            int row_idx = get<0>(cS_thread(i));
            int col_idx = get<1>(cS_thread(i)) + seq_len_kv_cache;
            int seq_coord = (gqa_fusion_q_per_head > 0) ? ((q_pos_base + row_idx) % gqa_fusion_q_per_head) : row_idx;
            tSrS(i) = (col_idx - seq_len_kv_cache - full_tile_offset > seq_coord - discard_seq_coord)
                          ? ElementS(-INFINITY)
                          : tSrS(i);
          }
        }
      }
      if constexpr (LocalMask && IsMaskedBlock) {
        // A full-coverage local window is equivalent to plain attention.
        // Window size of -1 indicates infinite window (no masking).
        const int win_left = window_size_left(params);
        const int win_right = window_size_right(params);
        const bool full_window = (win_left < 0) && (win_right < 0);
        if (!full_window) {
          Tensor cPgP = make_identity_tensor(make_shape(seq_len, seq_len));
          Tensor gP = local_tile(cPgP, take<0, 2>(TileShapeQK{}), make_coord(get<0>(blk_qv), K));
          auto cS_thread = thr_mma_qk.partition_C(gP);
          // Tile-level bounds: skip the per-element mask when no row of the tile
          // can be outside the window.
          const int row_off = get<0>(blk_qv) * BLK_Q;
          const int col_off = K * BLK_K;
          const bool fused = GqaFusion && gqa_fusion_q_per_head > 0;
          const int row_lo = fused ? 0 : row_off;
          const int row_hi = fused ? (gqa_fusion_q_per_head - 1) : (row_off + BLK_Q - 1);
          const bool any_left_masked = win_left >= 0 && col_off < row_hi + full_tile_offset - win_left;
          const bool any_right_masked = win_right >= 0 && col_off + BLK_K - 1 > row_lo + full_tile_offset + win_right;
          if (any_left_masked || any_right_masked) {
            if (win_left >= 0 && win_right == 0 && !fused) {
              // Causal sliding window: the masked condition depends on (row - col) only.
              const int row_col_delta0 = get<0>(cS_thread(0)) + full_tile_offset - get<1>(cS_thread(0));
              CUTLASS_PRAGMA_UNROLL
              for (int i = 0; i < tSrS.size(); ++i) {
                const int coord_delta =
                    (get<0>(cS_thread(i)) - get<0>(cS_thread(0))) - (get<1>(cS_thread(i)) - get<1>(cS_thread(0)));
                if (static_cast<unsigned>(row_col_delta0 + coord_delta) > static_cast<unsigned>(win_left)) {
                  tSrS(i) = ElementS(-INFINITY);
                }
              }
            } else {
              CUTLASS_PRAGMA_UNROLL
              for (int i = 0; i < tSrS.size(); ++i) {
                const int row_idx = get<0>(cS_thread(i));
                const int col_idx = get<1>(cS_thread(i));
                const int row_q_idx = fused ? ((q_pos_base + row_idx) % gqa_fusion_q_per_head) : row_idx;
                const int row_kv_idx = row_q_idx + full_tile_offset;
                // A negative window size means "unbounded" on that side (no mask).
                const bool left_mask = win_left >= 0 && col_idx < row_kv_idx - win_left;
                const bool right_mask = win_right >= 0 && col_idx > row_kv_idx + win_right;
                if (left_mask || right_mask) {
                  tSrS(i) = ElementS(-INFINITY);
                }
              }
            }
          }
        }
      }
      /* k masking for remainder tiles (cache and new) */
      if constexpr (IsMaskedBlock) {
        bool has_remainder =
            is_cache ? (check_remainder_k_cache && K == kblocks_cache - 1) : (check_remainder_k && K == total_blk - 1);
        if (has_remainder) {
          int seq_bound = is_cache ? seq_len_kv_cache : seq_len_new;
          int logical_k_tile = is_cache ? K : (K - kblocks_cache);
          Tensor cKrem = make_identity_tensor(make_shape(seq_len, seq_len));
          Tensor gKrem = local_tile(cKrem, take<0, 2>(TileShapeQK{}), make_coord(get<0>(blk_qv), logical_k_tile));
          auto cS_thread = thr_mma_qk.partition_C(gKrem);
          CUTLASS_PRAGMA_UNROLL
          for (int i = 0; i < tSrS.size(); i++) {
            tSrS(i) = (get<1>(cS_thread(i)) >= seq_bound) ? ElementS(-INFINITY) : tSrS(i);
          }
        }
      }
      // fence_sw removed: DPAS is synchronous on Xe3, softmax reads tSrS directly
      // Fold Q*K  scale into params.scale
      ElementS qk_scale = params.scale;
      if constexpr (PerTensorScale) {
        qk_scale = params.scale * ElementS(scale_q) * ElementS(scale_k);
      }

      // BF16: enable preload_v only for decode (BLK_K>=128 compact tile) to avoid
      // register pressure in prefill (BLK_K=64) where it caused 17% TFLOPS loss.
      constexpr bool preload_v = (cute::is_any_of_v<ElementQ, cutlass::float_e4m3_t, cutlass::float_e5m2_t> ||
                                  (cute::is_same_v<ElementQ, cutlass::bfloat16_t> && BLK_K >= 128)) &&
                                 BLK_V <= 64;
      if constexpr (preload_v) {
        if constexpr (is_cache) {
          copy(copy_v_cache, prepared_v_cache[0], tVrV);
          prepared_v_cache[0] += v_seq_delta(row_delta);
        } else {
          copy(copy_v_cur, prepared_v[0], tVrV);
          prepared_v[0] += v_seq_delta(kv_stride);
        }
      }

      auto [rescale, tS_partial_sum, subgroup_needs_rescale] = softmax(tSrS, tA_max, tA_sum, qk_scale);
      auto sg = sycl::ext::oneapi::this_work_item::get_sub_group();
      constexpr int kSumSize = decltype(tA_sum.size())::value;
      constexpr bool kSumDivVT = (kSumSize % VTiles == 0);
      constexpr int kSumPerVT = kSumDivVT ? (kSumSize / VTiles) : 0;
      /* Apply softmax and scaling (tA rescaling fused into GEMM2 VTile loop) */
      reorder(tSrS, tArP);

      if constexpr (preload_v) {
        reorder(tVrV, tArV);
      }

      if constexpr (preload_k_cur) {
        if constexpr (is_cache) {
          if (!IsMaskedBlock || K + 1 < cache_end) {
            copy(copy_k_cache, prepared_k_cache[0], tKrK);
            prepared_k_cache[0] += k_seq_delta(next_row_delta);
          }
        } else {
          if (!IsMaskedBlock || K + 1 < blk_k1) {
            copy(copy_k_cur, prepared_k[0], tKrK);
            prepared_k[0] += k_seq_delta(kv_stride);
          }
        }
      }

      /* GEMM 2: A += P * V, split in v dimension.
        tArA rescaling is fused to per-VTile */
      CUTLASS_PRAGMA_UNROLL
      for (int VV = 0; VV < VTiles; VV++) {
        if constexpr (!preload_v) {
          if constexpr (is_cache) {
            copy(copy_v_cache, prepared_v_cache[VV], tVrV);
            prepared_v_cache[VV] += v_seq_delta(row_delta);
          } else {
            copy(copy_v_cur, prepared_v[VV], tVrV);
            prepared_v[VV] += v_seq_delta(kv_stride);
          }
          reorder(tVrV, tArV);
        }

        if (subgroup_needs_rescale) {
          CUTLASS_PRAGMA_UNROLL
          for (int i = tArA.size() / VTiles - 1; i >= 0; i--)
            tArA(_, _, _, VV)(i) *= broadcast<0>(rescale, tArA, i);
        }

        if constexpr (kSumDivVT) {
          CUTLASS_PRAGMA_UNROLL
          for (int j = 0; j < kSumPerVT; j++) {
            int const i = VV * kSumPerVT + j;
            if (subgroup_needs_rescale) {
              tA_sum(i) =
                  tA_sum(i) * group_broadcast(sg, rescale(i / intel::sg_size), i % intel::sg_size) + tS_partial_sum(i);
            } else {
              tA_sum(i) = tA_sum(i) + tS_partial_sum(i);
            }
          }
        }
        if constexpr (BlockScale && !FP4Input) {
          const int v_coord = get<1>(blk_qv) * VTiles * BLK_V + VV * BLK_V + (subgroup_id % ATOM_V) * SG_V;
          auto& tiled_copy_scaleP = get<0>(get<0>(scale_context_pv));
          // P is dummy scale, just the same as V
          auto fragment_scaleP = get<2>(get<0>(scale_context_pv));
          auto& tiled_copy_scaleV = get<0>(get<1>(scale_context_pv));
          auto copy_iter_scaleV = get<1>(get<1>(scale_context_pv));
          auto fragment_scaleV = get<2>(get<1>(scale_context_pv));
          auto [gemm_p_offsets, gemm_v_offsets, gemm_pk_offsets, gemm_vk_offsets] = get<3>(scale_context_pv);

          using scalePSize = decltype(size(fragment_scaleP));
          using scaleVSize = decltype(size(fragment_scaleV));

          Tensor scaleP_view = make_tensor(
              recast<intel::vector_t<ElementScaleV, scalePSize::value>>(fragment_scaleP).data(),
              make_layout(Shape<_1, decltype(size<1>(tArP.shape())), _1>{}, Stride<_1, _0, _0>{}));
          Tensor scaleV_view = make_tensor(
              recast<intel::vector_t<ElementScaleV, scaleVSize::value>>(fragment_scaleV).data(),
              make_layout(Shape<_1, decltype(size<1>(tArV.shape())), _1>{}, Stride<_1, _0, _0>{}));

          auto zipped_p = make_zip_tensor(tArP, scaleP_view, gemm_p_offsets, gemm_pk_offsets);
          auto zipped_v = make_zip_tensor(tArV, scaleV_view, gemm_v_offsets, gemm_vk_offsets);

          copy_iter_scaleV.data().coord_ = {v_coord, 0, l_coord};

          fill(fragment_scaleP, ElementScaleV(1));
          copy(tiled_copy_scaleV, copy_iter_scaleV(_, _, _, K), fragment_scaleV);

          cute::gemm(mma_pv, zipped_p, zipped_v, tArA(_, _, _, VV));
        } else {
          if constexpr (F8kvF16mma) {
            dequantize(tArV, scale_v);
          }
          cute::gemm(mma_pv, tArP, tArV, tArA(_, _, _, VV));
        }

        if constexpr (preload_v) {
          if (VV + 1 < VTiles) {
            int next_vv = VV + 1;
            if constexpr (is_cache) {
              copy(copy_v_cache, prepared_v_cache[next_vv], tVrV);
              prepared_v_cache[next_vv] += v_seq_delta(row_delta);
            } else {
              copy(copy_v_cur, prepared_v[next_vv], tVrV);
              prepared_v[next_vv] += v_seq_delta(kv_stride);
            }
            reorder(tVrV, tArV);
          }
        }
      }

      /* K scale prefetch */
      int K_next = K + Stages;
      if constexpr (BlockScale) {
        auto& tiled_prefetch_scaleK = get<0>(get<3>(scale_context_qk));
        auto prefetch_iter_scaleK = get<1>(get<3>(scale_context_qk));
        const int k_coord_next = (K_next - kblocks_cache) * BLK_K + (subgroup_id % ATOM_K) * SG_K;
        prefetch_iter_scaleK.data().coord_ = {k_coord_next, 0, l_coord};
        for (int D = 0; D < DTiles; D++) {
          prefetch(tiled_prefetch_scaleK, prefetch_iter_scaleK(_, _, _, D));
        }
      }
#if not defined(CUTLASS_TEST_FOR_CRI)
      barrier_wait(barrier_scope);
#endif
    };

    /* Main loop, blocked in k. */
    if constexpr (CachedKV) {
      int masked_cache_k0 = kblocks_cache - 1;
      if constexpr (CausalMask) {
        masked_cache_k0 = cute::min(masked_cache_k0, causal_k_block_start);
      }
      if constexpr (LocalMask) {
        if (window_size_left(params) >= 0 || window_size_right(params) >= 0) {
          masked_cache_k0 = blk_k0;
        }
      }
      int K = blk_k0;
      int const unmasked_cache_end = cute::min(cache_end, masked_cache_k0);
      for (; K < unmasked_cache_end; K++) {
        mainloop_body(std::bool_constant<true>{}, std::false_type{}, K, copy_k_cache, copy_v_cache);
      }
      for (; K < cache_end; K++) {
        mainloop_body(std::bool_constant<true>{}, std::true_type{}, K, copy_k_cache, copy_v_cache);
      }
      for (; K < prefetch_cache_end; K++) {
#if not defined(CUTLASS_TEST_FOR_CRI)
        constexpr auto barrier_scope = (CausalMask || LocalMask) ? ScopeSubgroup : ScopeWorkgroup;
        barrier_arrive(barrier_scope);
#endif
        int const prefetch_row_delta = window_tile_delta(Stages);
        prefetch(prefetch_v_cache, prepared_pv_cache);
        prepared_pv_cache += v_seq_delta(prefetch_row_delta);
        advance_tile_window(K);
        prefetch(prefetch_k_cache, prepared_pk_cache);
        prepared_pk_cache += k_seq_delta(prefetch_row_delta);
#if not defined(CUTLASS_TEST_FOR_CRI)
        barrier_wait(barrier_scope);
#endif
      }
    } else {
      int const new_start = blk_k0 > kblocks_cache ? blk_k0 : kblocks_cache;
      int masked_new_k0 = total_blk - 1;
      if constexpr (CausalMask) {
        masked_new_k0 = cute::min(masked_new_k0, causal_k_block_start);
      }
      if constexpr (LocalMask) {
        if (window_size_left(params) >= 0 || window_size_right(params) >= 0) {
          masked_new_k0 = new_start;
        }
      }
      int K = new_start;
      int const unmasked_new_end = cute::min(blk_k1, masked_new_k0);
      for (; K < unmasked_new_end; K++) {
        mainloop_body(std::bool_constant<false>{}, std::false_type{}, K, copy_k, copy_v);
      }
      for (; K < blk_k1; K++) {
        mainloop_body(std::bool_constant<false>{}, std::true_type{}, K, copy_k, copy_v);
      }
      if constexpr (!GqaFusion) {
        for (; K < eff_prefetch_k1; K++) {
#if not defined(CUTLASS_TEST_FOR_CRI)
          constexpr auto barrier_scope = (CausalMask || LocalMask) ? ScopeSubgroup : ScopeWorkgroup;
          barrier_arrive(barrier_scope);
#endif
          prefetch(prefetch_v, prepared_pv);
          prepared_pv += v_seq_delta(kv_stride);
          prefetch(prefetch_k, prepared_pk);
          prepared_pk += k_seq_delta(kv_stride);
#if not defined(CUTLASS_TEST_FOR_CRI)
          barrier_wait(barrier_scope);
#endif
        }
      }
    }
  }

  // Single step of blocked softmax.
  template <bool EnableFast64Rows = !CausalMask>
  CUTLASS_DEVICE auto softmax(
      FragS& tS,                // Softmax src/dst block
      FragARow& tA_max,         // Softmax row-wise max accumulator
      FragSPartialRow& tA_sum,  // Softmax row-wise partial sum (per-lane)
      ElementS qk_scale) {      //  Q*K scale fold with original scale
    /* Compute row-wise maxima for this block */
    auto tS_bmax = reduce<1, ReduceMode::Full, EnableFast64Rows>(tS, sycl::maximum<void>{});

    FragARow rescale;
    uint32_t subgroup_needs_rescale = 0;
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < tA_max.size(); i++) {
      ElementS new_max = sycl::max(tA_max(i), qk_scale * tS_bmax(i));
#if defined(__SYCL_DEVICE_ONLY__) && defined(SYCL_INTEL_TARGET)
      subgroup_needs_rescale |= subgroup_any_less(tA_max(i), new_max);
#else
      subgroup_needs_rescale = 1;
#endif
      rescale(i) = tA_max(i) - new_max;
      tA_max(i) = new_max;
    }
    // The rescale factor is only consumed when some lane's max moved.
    if (subgroup_needs_rescale) {
      CUTLASS_PRAGMA_UNROLL
      for (int i = 0; i < rescale.size(); ++i) {
        rescale(i) = sycl::native::exp2(rescale(i));
      }
    }

    /* Scale S and subtract maxima, then exponentiate */
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < tS.size(); i++)
      tS(i) = qk_scale * tS(i) - broadcast<0>(tA_max, tS, i);

#if defined(__SYCL_DEVICE_ONLY__) && defined(SYCL_INTEL_TARGET)
    constexpr int kExpSize = decltype(tS.size())::value;
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < kExpSize - 1; i += 2) {
      float2v x{tS(i), tS(i + 1)};
      float2v y = exp2_float2(x);
      tS(i) = y[0];
      tS(i + 1) = y[1];
    }
    if constexpr (kExpSize % 2 != 0) {
      tS(kExpSize - 1) = sycl::native::exp2(tS(kExpSize - 1));
    }
#else
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < tS.size(); i++)
      tS(i) = sycl::native::exp2(tS(i));
#endif

    /* Per-lane vertical partial sum (deferred horizontal reduction) */
    auto tS_partial_sum = reduce<1, ReduceMode::Vertical>(tS, sycl::plus<void>{});

    constexpr int kSumSize = decltype(tA_sum.size())::value;
    constexpr bool kSumDivVT = (kSumSize % VTiles == 0);

    // When tA_sum.size() does not divide VTiles (e.g. decode with q=1),
    // rescale + accumulate sums once here instead of fusing per VTile.
    if constexpr (!kSumDivVT) {
      if (subgroup_needs_rescale) {
        auto sg = sycl::ext::oneapi::this_work_item::get_sub_group();
        CUTLASS_PRAGMA_UNROLL
        for (int i = 0; i < kSumSize; i++) {
          tA_sum(i) =
              tA_sum(i) * group_broadcast(sg, rescale(i / intel::sg_size), i % intel::sg_size) + tS_partial_sum(i);
        }
      } else {
        CUTLASS_PRAGMA_UNROLL
        for (int i = 0; i < kSumSize; i++) {
          tA_sum(i) += tS_partial_sum(i);
        }
      }
    }

    return cute::make_tuple(rescale, tS_partial_sum, subgroup_needs_rescale);
  }
};

template <typename SGLayoutQK>
CUTLASS_HOST_DEVICE constexpr auto get_sg_layout_pv(SGLayoutQK const&) {
  return make_layout(get<0>(SGLayoutQK{}), Layout<_1, _0>{}, get<1>(SGLayoutQK{}));
}

// Get a P*V TiledMMA given K*Q tile size and SG configuration, for mainloops
//   not supporting S data interchange among subgroups (e.g. XeDefault).
template <typename MMAOp, typename WGTileQK, typename SGLayoutQK, typename TileV>
CUTLASS_HOST_DEVICE constexpr auto
get_tiled_mma_pv(MMAOp const&, WGTileQK const& wg_tile_qk, SGLayoutQK const& sg_layout_qk, TileV const&) {
  using TileQ = decltype(get<0>(wg_tile_qk));
  using TileK = decltype(get<1>(wg_tile_qk));

  using WGTilePV = Shape<TileQ, TileV, TileK>;
  using SGLayoutPV = decltype(get_sg_layout_pv(sg_layout_qk));

  static_assert(size(SGLayoutPV{}) == size(SGLayoutQK{}), "Q*K cannot be parallelized in the head size dimension");

  return TiledMMAHelper<MMAOp, WGTilePV, SGLayoutPV>{};
}

}  // namespace cutlass::fmha::collective

/////////////////////////////////////////////////////////////////////////////////////////////////
