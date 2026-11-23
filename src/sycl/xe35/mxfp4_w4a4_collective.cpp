/***************************************************************************************************
 * Copyright 2025 SGLang Team. All Rights Reserved.
 * SPDX-License-Identifier: Apache-2.0
 **************************************************************************************************/
/*! \file
    \brief MXFP4 x MXFP4 grouped GEMM for MoE on Xe3.5 (CRI) built on the vLLM grouped-GEMM
           collective (ported from vllm-xpu-kernels @ 48313ef, csrc/xpu/grouped_gemm/xe_3/).

    Kept in its own translation unit: the vLLM collective and CUTLASS's in-tree
    MainloopIntelXeXMX16BlockScaledGroup (blockwise_moe_runner.hpp) define the same names.
    Called from mxfp4_blockwise_scaled_grouped_mm (blockwise_moe_mxfp4.cpp).
*/

#include "mxfp4_w4a4_collective.h"

#include <ATen/ATen.h>
#include <c10/xpu/XPUStream.h>
#include <torch/all.h>

#include <algorithm>
#include <cstdint>
#include <optional>

#include "sgl_kernel_export.h"
#include "sycl/kernels/moe/xe35/device/grouped_gemm_runner.hpp"

// ---------------------------------------------------------------------------
// W4A4 collective path: vLLM's MainloopMXFPXGroup with its per-shape tile family
// and persistent tile scheduler (sycl/kernels/moe/xe35/collective/). The
// pointer-table CUTLASS mainloop above remains for callers that pass their own
// pointer tables or want an fp32 output. Layout contract of this path:
//   a [total_M, K/2] packed e2m1, rows of expert e starting at sum(rows[:e])
//   a_scale [padded_M, K/32] e8m0, expert blocks of K/32 x round_up(M_e, 4),
//           M-fastest (MN-major), consecutive blocks
//   b [E, N, K/2], b_scale N-dense ([E, K/32, N] or its [E, N, K/32] view)
//   output [total_M, N] bf16, rows_per_expert [E] int32 on device
// ---------------------------------------------------------------------------
namespace gpu::cutlass_kernel::grouped_gemm {

// Small 256-expert MXFP4 projections benefit from a wider N tile and a
// two-stage pipeline while their average rows per expert remain in the decode
// regime.
class Mxfp4DecodeN256K64Stages2Policy : public moe_mxfp4_policy {
 public:
  using TileShape = Shape<_8, _256, _64>;
  using SGLayout = Layout<Shape<_1, _8, _1>, Stride<_8, _1, _0>>;
  using TiledMma =
      typename TiledMMAHelper<MMA_Atom<XE_BDPAS_TT<8, float, ElementA>>, Layout<TileShape>, SGLayout>::TiledMMA;
  static constexpr int PipelineStages = 2;
  using GEMMDispatchPolicy = cutlass::gemm::MainloopMXFPXGroup<PipelineStages>;
  CALL_GENERATE_GEMM();
};

// Muse TP4 rank decode tiles (256 experts, B8: 64 routed rows padded into a
// 256-row allocation). Both keep the 8-row M tile, which covers every padded
// expert block at decode, with a 128-wide N tile over 8 subgroups and a
// two-stage pipeline; they differ in the K tile. A CRI sweep over N/K tiles,
// subgroup layouts and 2/3/4 stages with uniform, Zipf-skewed and
// eight-hot routing (three seeds each) picked a 64-deep K tile for gate/up
// (N=2048, K=4096) and a 256-deep one for the short-K down projection
// (N=4096, K=1024).
class Mxfp4DecodeN128K64Stages2Policy : public moe_mxfp4_policy {
 public:
  using TileShape = Shape<_8, _128, _64>;
  using SGLayout = Layout<Shape<_1, _8, _1>, Stride<_8, _1, _0>>;
  using TiledMma =
      typename TiledMMAHelper<MMA_Atom<XE_BDPAS_TT<8, float, ElementA>>, Layout<TileShape>, SGLayout>::TiledMMA;
  static constexpr int PipelineStages = 2;
  using GEMMDispatchPolicy = cutlass::gemm::MainloopMXFPXGroup<PipelineStages>;
  CALL_GENERATE_GEMM();
};

class Mxfp4DecodeN128K256Stages2Policy : public moe_mxfp4_policy {
 public:
  using TileShape = Shape<_8, _128, _256>;
  using SGLayout = Layout<Shape<_1, _8, _1>, Stride<_8, _1, _0>>;
  using TiledMma =
      typename TiledMMAHelper<MMA_Atom<XE_BDPAS_TT<8, float, ElementA>>, Layout<TileShape>, SGLayout>::TiledMMA;
  static constexpr int PipelineStages = 2;
  using GEMMDispatchPolicy = cutlass::gemm::MainloopMXFPXGroup<PipelineStages>;
  CALL_GENERATE_GEMM();
};

// Muse TP4 prefill tiles (256 experts). The CUTLASS block-scaled mainloop is
// bound by its block-2D loads, not by bdpas (MMA on every 8th K tile leaves the
// time unchanged), so the lever is bytes loaded per MMA: a 64x64 subgroup tile
// (4x8 subgroups over 256x512) halves the A/B register traffic per FLOP versus
// the 32x64 tile of moe_mxfp4_policy. Only a single prefetch stage is stable
// with that tile: two or more stages, 16-subgroup work-groups (two per core),
// 512-row tiles or 256-deep K tiles thrash the per-core L1 and run 3-16x slower
// at K=4096 whenever rows per expert vary. For gate/up at B8 this tile measured
// 973-1090 TF against 856 TF, but in the registered-op benchmark it also showed
// a slow mode (12 ms vs 8 ms), so it is used for the down projection (stable:
// 694/632/640 GB/s at B1/B2/B4 vs 478 GB/s for the former 256x128 policy at B1)
// and the gate/up path stays on the 128-row tile below.
class Mxfp4PrefillWide256x512Policy : public moe_mxfp4_policy {
 public:
  using TileShape = Shape<_256, _512, _128>;
  using SGLayout = Layout<Shape<_4, _8, _1>, Stride<_8, _1, _0>>;
  using TiledMma =
      typename TiledMMAHelper<MMA_Atom<XE_BDPAS_TT<8, float, ElementA>>, Layout<TileShape>, SGLayout>::TiledMMA;
  static constexpr int PipelineStages = 1;
  // Per-K-tile fragments: with this subgroup tile the stock mainloop spends
  // ~340 byte moves per K tile on the e2m1 reorder (448 TF vs 1086 TF).
  using GEMMDispatchPolicy =
      cutlass::gemm::MainloopMXFPXGroup<PipelineStages, cutlass::gemm::KernelMoEArrayCooperative, true>;
  // 512-byte output stores (two MMA atoms per 2D block store): down B4 4.87 ->
  // 4.27 ms, B8 7.79 -> 7.57 ms.
  using EpilogueTile = Shape<_8, _32>;
  CALL_GENERATE_GEMM();
};

// Muse-Spark TP4 prefill (256 experts; gate/up N=2048 K=4096, down N=4096
// K=1024): the 256x512 tile of 4x8 64x64 subgroups with
//  * a work-group barrier every LockstepEvery K tiles: the subgroups
//    otherwise drift apart, stop sharing their A/B lines in L1 and run
//    1.5-3x slower in a random slow mode (the reason gate/up used to stay on
//    128x256);
//  * SkipEmptyRows: subgroups wholly in the padded tail of an expert's last
//    M tile skip their loads and bdpas (gate/up B4 2.40 -> 2.00 ms);
//  * dword A loads (d32.2x8x32, same registers as CUTLASS's d8.2x32x32);
//  * uncached 512-byte output stores (gate/up B8 3.32 -> 3.15 ms, down B8
//    3.06 -> 2.88 ms at one stage);
//  * Stages prefetch stages: two are stable under Lockstep and help from
//    ~384 rows per expert (gate/up B8 3.15 -> 2.94 ms), one is better below;
//  * LockstepEvery 4 instead of 1 is
//    cheaper at many tiles per expert (gate/up B8 2.95 -> 2.83 ms) and still
//    stable (every 8 drifts back into the slow mode);
//  * DeferredStores: the last 4 of each subgroup's 16 output block stores go
//    out during the next tile's first K tiles (down B8 2.77 -> 2.63 ms with
//    LockstepEvery 4). A core issues about one block store per 16 clocks, so a
//    tile's 256 KiB of output occupies its store path for >= 3.3 us.
// The dispatch below picks the parameters per projection and batch (previous
// dispatch, same harness: gate/up B1/B2/B3/B4/B8 1.39/1.54/1.96/2.55/4.36 ms,
// down 0.98/1.31/1.68/2.08/3.42 ms).
template <int Stages, int LockstepEvery = 1, int DeferredStores = 0>
class Mxfp4MusePrefillPolicy : public moe_mxfp4_policy {
 public:
  using TileShape = Shape<_256, _512, _128>;
  using SGLayout = Layout<Shape<_4, _8, _1>, Stride<_8, _1, _0>>;
  using TiledMma =
      typename TiledMMAHelper<MMA_Atom<XE_BDPAS_TT<8, float, ElementA>>, Layout<TileShape>, SGLayout>::TiledMMA;
  using GmemTiledCopyA = XE_LOAD_2D<32, 32, 16, 8>;
  static constexpr int PipelineStages = Stages;
  using GEMMDispatchPolicy = cutlass::gemm::MainloopMXFPXGroup<
      PipelineStages,
      cutlass::gemm::KernelMoEArrayCooperative,
      true,
      LockstepEvery,
      true,
      DeferredStores>;
  using EpilogueTile =
      cutlass::epilogue::collective::EpilogueTileStorePolicy<Shape<_8, _32>, XeStoreCachePolicy::kUC_UC_UC>;
  CALL_GENERATE_GEMM();
};
using Mxfp4MusePrefillS1 = Mxfp4MusePrefillPolicy<1>;
using Mxfp4MusePrefillS2Deferred = Mxfp4MusePrefillPolicy<2, 1, 4>;
using Mxfp4MusePrefillS2Every4 = Mxfp4MusePrefillPolicy<2, 4>;
using Mxfp4MusePrefillS2Every4Deferred = Mxfp4MusePrefillPolicy<2, 4, 4>;

// Gate/up prefill: a 128-row tile with 4x4 subgroups keeps the 32x64 subgroup
// tile, runs two work-groups per core and wastes less of the tile on padding
// at small batches. Needs the single prefetch stage for the L1 reason above.
// Stable across runs; measured 611/680/800/900 TF at B1/B2/B4/B8 against
// 460/602/750/856 TF for moe_mxfp4_policy.
class Mxfp4Prefill128x256Policy : public moe_mxfp4_policy {
 public:
  using TileShape = Shape<_128, _256, _128>;
  using SGLayout = Layout<Shape<_4, _4, _1>, Stride<_4, _1, _0>>;
  using TiledMma =
      typename TiledMMAHelper<MMA_Atom<XE_BDPAS_TT<8, float, ElementA>>, Layout<TileShape>, SGLayout>::TiledMMA;
  static constexpr int PipelineStages = 1;
  using GEMMDispatchPolicy = cutlass::gemm::MainloopMXFPXGroup<PipelineStages>;
  using EpilogueTile = Shape<_8, _32>;
  CALL_GENERATE_GEMM();
};

}  // namespace gpu::cutlass_kernel::grouped_gemm

namespace {

using namespace sgl_kernel::vllm_grouped_gemm;
namespace policies = gpu::cutlass_kernel::grouped_gemm;

// The Xe 2D block load of the A-scales is DWord-granular, so the mainloop indexes each
// expert's block as ceil(K/32) * round_up(M_e, kScaleAlignRows) bytes.
constexpr int64_t kScaleAlignRows = 4;

void check_a_scale_rows(int64_t a_scale_rows, int64_t total_m) {
  TORCH_CHECK(
      a_scale_rows >= total_m,
      "a_scale must have at least as many rows as a (",
      total_m,
      "), since it holds sum(round_up(M_e, ",
      kScaleAlignRows,
      ")) >= sum(M_e) rows, got ",
      a_scale_rows);
}

// Selects between the two general prefill tiles.
bool use_256x256_prefill_tile(int64_t M_total, int64_t N, int64_t groups) {
  constexpr int kCores = 32;
  constexpr double kMinUtil = 0.85;
  const int64_t M_g = M_total / (groups > 0 ? groups : 1);
  auto ceil_div = [](int64_t a, int64_t b) { return (a + b - 1) / b; };
  int64_t tiles_256 = groups * ceil_div(M_g > 0 ? M_g : 1, 256) * ceil_div(N, 256);
  int64_t waves_256 = ceil_div(tiles_256, kCores);
  double util_256 = static_cast<double>(tiles_256) / static_cast<double>(waves_256 * kCores);

  return util_256 >= kMinUtil;
}

// Muse-Spark TP4 prefill projections, see Mxfp4MusePrefillPolicy.
bool is_muse_tp4_prefill(int64_t N, int64_t K, int64_t groups) {
  return groups == 256 && ((N == 2048 && K == 4096) || (N == 4096 && K == 1024));
}

bool use_small_row_tile(int64_t M_total, int64_t N, int64_t K, int64_t groups) {
  // CRI operator sweeps with three routing histograms found a reliable
  // advantage through these allocated-row bounds. Down was near a tie at
  // 2944 rows for one histogram; gate/up became inconsistent at 3848.
  return groups == 256 && K == 4096 && ((N == 4096 && M_total <= 2880) || (N == 8192 && M_total <= 3840));
}

// Muse TP4 rank decode shapes, measured only at the B8 decode allocation
// (<= 256 rows); larger decode-regime allocations keep the generic tile.
enum class Tp4DecodeTile { kNone, kGateUp, kDown };

Tp4DecodeTile tp4_decode_tile(int64_t M_total, int64_t N, int64_t K, int64_t groups) {
  if (groups != 256 || M_total > 256) return Tp4DecodeTile::kNone;
  if (N == 2048 && K == 4096) return Tp4DecodeTile::kGateUp;
  if (N == 4096 && K == 1024) return Tp4DecodeTile::kDown;
  return Tp4DecodeTile::kNone;
}

// Launches the tile policy for the shape. `total_m` is the allocated row count
// (the dispatch heuristics key on it, not on the routed sum).
void launch_w4a4_collective(
    sycl::queue& dpcpp_queue,
    const torch::Tensor& output,
    const torch::Tensor& a,
    const torch::Tensor& a_scale,
    const torch::Tensor& b,
    const torch::Tensor& b_scale,
    const std::optional<at::Tensor>& bias,
    const torch::Tensor& rows_per_expert,
    const int64_t N,
    const int64_t K,
    const int64_t groups) {
  const int64_t total_m = a.size(0);
  const int64_t avg_tokens_cnt = total_m / groups;

#define SGL_GG_CALL(POLICY)              \
  kernel_functor<POLICY>(                \
      dpcpp_queue,                       \
      a.data_ptr(),                      \
      a_scale.data_ptr(),                \
      b.data_ptr(),                      \
      b_scale.data_ptr(),                \
      bias ? bias->data_ptr() : nullptr, \
      output.data_ptr(),                 \
      rows_per_expert.data_ptr(),        \
      N,                                 \
      K,                                 \
      groups)

  if (avg_tokens_cnt > 32 && avg_tokens_cnt <= 2048 && is_muse_tp4_prefill(N, K, groups)) {
    // Allocated rows per expert at ISL 4096: B1 131, B2 259, B3 387, B4 515,
    // B8 1027. Harness, 2.5 GHz, random routing (ms):
    //   gate/up            B1    B2    B3    B4    B8
    //   <1, 1, 0>        1.23  1.31  1.54  1.86  3.16
    //   <2, 1, 4>        1.32  1.47  1.49  1.77  2.97
    //   <2, 4, 0>        1.60  1.85  1.65  1.83  2.83
    //   down
    //   <1, 1, 0>        0.73  1.02  1.31  1.64  2.88
    //   <2, 1, 4>        0.74  1.00  1.28  1.58  2.74
    //   <2, 4, 4>          -     -   1.28  1.51  2.63
    if (K == 4096) {
      if (avg_tokens_cnt <= 320) {
        SGL_GG_CALL(policies::Mxfp4MusePrefillS1);
      } else if (avg_tokens_cnt <= 768) {
        SGL_GG_CALL(policies::Mxfp4MusePrefillS2Deferred);
      } else {
        SGL_GG_CALL(policies::Mxfp4MusePrefillS2Every4);
      }
    } else if (avg_tokens_cnt <= 192) {
      SGL_GG_CALL(policies::Mxfp4MusePrefillS1);
    } else if (avg_tokens_cnt <= 448) {
      SGL_GG_CALL(policies::Mxfp4MusePrefillS2Deferred);
    } else {
      SGL_GG_CALL(policies::Mxfp4MusePrefillS2Every4Deferred);
    }
  } else if (avg_tokens_cnt > 32) {
    if (K <= 1024 && N >= 1024) {
      // Narrow-K down-projection: a wider N tile amortizes the short K loop.
      // The 256x256 tile with 16 subgroups formerly picked below 2048 rows per
      // expert prefetches into a thrashing L1 (B1 prefill: 478 GB/s).
      if (avg_tokens_cnt <= 2048) {
        SGL_GG_CALL(policies::Mxfp4PrefillWide256x512Policy);
      } else {
        SGL_GG_CALL(policies::moe_mxfp4_downproj_wide_policy);
      }
    } else if (groups == 256 && N == 2048 && K == 4096) {
      // Muse TP4 gate/up prefill, see the policy comments.
      SGL_GG_CALL(policies::Mxfp4Prefill128x256Policy);
    } else {
      if (use_256x256_prefill_tile(total_m, N, groups)) {
        SGL_GG_CALL(policies::moe_mxfp4_policy);
      } else {
        SGL_GG_CALL(policies::moe_mxfp4_128x256_policy);
      }
    }
  } else if (use_small_row_tile(total_m, N, K, groups)) {
    SGL_GG_CALL(policies::Mxfp4DecodeN256K64Stages2Policy);
  } else if (const auto tile = tp4_decode_tile(total_m, N, K, groups); tile == Tp4DecodeTile::kGateUp) {
    SGL_GG_CALL(policies::Mxfp4DecodeN128K64Stages2Policy);
  } else if (tile == Tp4DecodeTile::kDown) {
    SGL_GG_CALL(policies::Mxfp4DecodeN128K256Stages2Policy);
  } else if (avg_tokens_cnt > 4) {
    SGL_GG_CALL(policies::moe_mxfp4_mid_policy);
  } else {
    SGL_GG_CALL(policies::moe_mxfp4_decode_policy);
  }

#undef SGL_GG_CALL
}

// [E, N, K/32] row-major scales viewed as the N-dense [E, K/32, N] transposed view.
bool is_n_dense_b_scale_view(const torch::Tensor& s, int64_t N, int64_t scale_k) {
  return s.size(1) == N && s.size(2) == scale_k && s.stride(0) == N * scale_k && (N == 1 || s.stride(1) == 1) &&
         (scale_k == 1 || s.stride(2) == N);
}

// Validates the operands of the collective path; `groups`, `N` and `K` are derived
// from the tensors by the callers.
void check_w4a4_operands(
    const torch::Tensor& output,
    const torch::Tensor& a,
    const torch::Tensor& a_scale,
    const torch::Tensor& b,
    const torch::Tensor& b_scale,
    const std::optional<at::Tensor>& bias,
    const torch::Tensor& rows_per_expert,
    const int64_t N,
    const int64_t K,
    const int64_t groups) {
  const int64_t total_m = a.size(0);
  const int64_t scale_k = (K + 31) / 32;

  TORCH_CHECK(groups > 0 && N > 0 && K > 0, "n, k and num_experts must be > 0");
  TORCH_CHECK(K % 64 == 0, "K must be a multiple of 64 (4-bit packing and the 32-element scale block)");
  // The XE 2D block copies need each row of B and D to start on a 128-bit boundary,
  // and cutlass reports a violation by aborting the process rather than returning.
  TORCH_CHECK(N % 32 == 0, "N must be a multiple of 32 so each 4-bit weight row is 128-bit aligned");

  TORCH_CHECK(
      a.device().is_xpu() && b.device().is_xpu() && a_scale.device().is_xpu() && b_scale.device().is_xpu() &&
          output.device().is_xpu() && rows_per_expert.device().is_xpu(),
      "all tensors must be on an XPU device");

  // Packed 4-bit data and e8m0 scales are carried as uint8 in sgl-kernel-xpu, so
  // accept either the byte view or the typed one.
  auto is_packed_fp4 = [](const torch::Tensor& t) {
    return t.scalar_type() == at::kFloat4_e2m1fn_x2 || t.scalar_type() == at::kByte;
  };
  auto is_e8m0 = [](const torch::Tensor& t) {
    return t.scalar_type() == at::kFloat8_e8m0fnu || t.scalar_type() == at::kByte;
  };
  TORCH_CHECK(
      is_packed_fp4(a) && is_packed_fp4(b),
      "a and b must be float4_e2m1fn_x2 (or its uint8 view); got ",
      a.scalar_type(),
      " and ",
      b.scalar_type());
  TORCH_CHECK(
      is_e8m0(a_scale) && is_e8m0(b_scale),
      "a_scale and b_scale must be float8_e8m0fnu (or its uint8 view); got ",
      a_scale.scalar_type(),
      " and ",
      b_scale.scalar_type());
  TORCH_CHECK(output.scalar_type() == at::kBFloat16, "output must be bfloat16");

  TORCH_CHECK(
      a.dim() == 2 && a.size(1) == K / 2 && a.is_contiguous(),
      "a must be a contiguous 2D [total_M, K/2] tensor of packed 4-bit activations");
  TORCH_CHECK(
      output.dim() == 2 && output.size(0) == total_m && output.size(1) == N && output.is_contiguous(),
      "output must be a contiguous 2D [total_M, N] tensor");
  TORCH_CHECK(
      b.dim() == 3 && b.size(0) == groups && b.size(1) == N && b.size(2) == K / 2 && b.is_contiguous(),
      "b must be a contiguous [num_experts, N, K/2] tensor");
  TORCH_CHECK(
      rows_per_expert.dim() == 1 && rows_per_expert.numel() == groups && rows_per_expert.scalar_type() == at::kInt &&
          rows_per_expert.is_contiguous(),
      "rows_per_expert must be a contiguous 1D int32 tensor with one entry per expert");

  // Only the extent of the A-scale surface is meaningful here: it is a plain
  // [padded_M, scale_k] buffer filled MN-major with each expert's row count rounded
  // up to a multiple of 4.
  TORCH_CHECK(
      a_scale.dim() == 2 && a_scale.size(1) == scale_k && a_scale.is_contiguous(),
      "a_scale must be a contiguous [padded_M, ceil(K/32)] tensor");
  // Callers that pad each expert's row block size the activation buffer from a host-side
  // upper bound rather than syncing the routing histogram, so a_scale is allowed to be
  // taller than the rows actually routed.
  check_a_scale_rows(a_scale.size(0), total_m);
  // Element (e, n, k) must sit at e * N * scale_k + n + k * N.
  TORCH_CHECK(
      b_scale.dim() == 3 && b_scale.size(0) == groups &&
          ((b_scale.size(1) == scale_k && b_scale.size(2) == N && b_scale.is_contiguous()) ||
           is_n_dense_b_scale_view(b_scale, N, scale_k)),
      "b_scale must be dense along N: either a contiguous [num_experts, ceil(K/32), N] tensor "
      "or its [num_experts, N, ceil(K/32)] transposed view");

  // The epilogue reads C as one fp32 row per token, so a per-expert bias must already
  // be expanded by the caller.
  if (bias) {
    TORCH_CHECK(
        bias->dim() == 2 && bias->size(0) == total_m && bias->size(1) == N && bias->is_contiguous() &&
            bias->scalar_type() == at::kFloat && bias->device().is_xpu(),
        "bias must be a contiguous fp32 [total_M, N] tensor");
  }
}

class MxfpW4a4ARelayoutKernel;

// Flat row-major A-scales [sum(M_e), scale_k] -> expert blocks of [scale_k, ru4(M_e)].
// `meta` holds ends[E] (inclusive cumulative rows) then blocks[E + 1] (exclusive
// cumulative padded rows).
void launch_a_scale_relayout(
    sycl::queue& q, const uint8_t* in, uint8_t* out, const int32_t* meta, int64_t E, int64_t rows, int64_t scale_k) {
  q.submit([&](sycl::handler& cgh) {
    cgh.parallel_for<MxfpW4a4ARelayoutKernel>(
        sycl::range<2>(static_cast<size_t>(rows), static_cast<size_t>(scale_k)), [=](sycl::id<2> id) {
          const int64_t r = static_cast<int64_t>(id[0]);
          const int64_t s = static_cast<int64_t>(id[1]);
          const int32_t* ends = meta;
          const int32_t* blocks = meta + E;
          // First expert whose inclusive end exceeds r (skips empty experts).
          int64_t lo = 0, hi = E - 1;
          while (lo < hi) {
            const int64_t mid = (lo + hi) / 2;
            if (ends[mid] > r) {
              hi = mid;
            } else {
              lo = mid + 1;
            }
          }
          const int64_t e = lo;
          const int64_t start = e == 0 ? 0 : ends[e - 1];
          const int64_t padded_m = blocks[e + 1] - blocks[e];
          out[static_cast<int64_t>(blocks[e]) * scale_k + s * padded_m + (r - start)] = in[r * scale_k + s];
        });
  });
}

class MxfpW4a4BScaleTransposeKernel;

// [E, N, K/32] -> [E, K/32, N].
void launch_b_scale_transpose(sycl::queue& q, int64_t E, int64_t N, int64_t scale_k, const uint8_t* in, uint8_t* out) {
  q.submit([&](sycl::handler& cgh) {
    cgh.parallel_for<MxfpW4a4BScaleTransposeKernel>(
        sycl::range<3>(static_cast<size_t>(E), static_cast<size_t>(N), static_cast<size_t>(scale_k)),
        [=](sycl::id<3> id) {
          const int64_t e = static_cast<int64_t>(id[0]);
          const int64_t n = static_cast<int64_t>(id[1]);
          const int64_t s = static_cast<int64_t>(id[2]);
          out[(e * scale_k + s) * N + n] = in[(e * N + n) * scale_k + s];
        });
  });
}

}  // namespace

// Sync-free entry: the caller supplies rows_per_expert on device and an already
// MN-major A-scale surface (the layout contract above).
SGL_KERNEL_EXPORT void sgl_mxfp4_w4a4_rows_mode(
    torch::Tensor& output,
    const torch::Tensor& a,
    const torch::Tensor& a_scale,
    const torch::Tensor& b,
    const torch::Tensor& b_scale,
    const std::optional<at::Tensor>& bias,
    const torch::Tensor& rows_per_expert) {
  TORCH_CHECK(a.dim() == 2 && output.dim() == 2 && b.dim() == 3, "a, output must be 2D and b 3D");
  const int64_t K = a.size(1) * 2;
  const int64_t N = output.size(1);
  const int64_t groups = rows_per_expert.numel();
  check_w4a4_operands(output, a, a_scale, b, b_scale, bias, rows_per_expert, N, K, groups);
  auto& q = at::xpu::getCurrentXPUStream(a.device().index()).queue();
  launch_w4a4_collective(q, output, a, a_scale, b, b_scale, bias, rows_per_expert, N, K, groups);
}

// Flat-2D mode of the original op (empty pointer tables, row-major scales, tokens of
// expert e starting at expert_offsets[e]) served by the collective. Returns false,
// leaving the operands untouched, when the shape or layout needs the pointer-table
// mainloop instead. `problem_sizes_host` comes from the caller's existing sync.
SGL_KERNEL_EXPORT bool sgl_mxfp4_w4a4_try_flat(
    torch::Tensor& output,
    const torch::Tensor& a,
    const torch::Tensor& b,
    const torch::Tensor& scales_a,
    const torch::Tensor& scales_b,
    const torch::Tensor& problem_sizes,
    const torch::Tensor& expert_offsets,
    const torch::Tensor& problem_sizes_host,
    const std::optional<at::Tensor>& bias) {
  // The collective writes bf16. An fp32 output keeps the fp32 mainloop so its
  // rounding is unchanged.
  if (output.scalar_type() != at::kBFloat16) return false;
  const int64_t E = problem_sizes_host.size(0);
  const int64_t K = a.size(1) * 2;
  const int64_t N = output.size(1);
  const int64_t scale_k = K / 32;
  if (E <= 0 || K % 64 != 0 || N % 32 != 0 || output.size(0) != a.size(0) || !output.is_contiguous() ||
      !a.is_contiguous() || !b.is_contiguous() || !scales_a.is_contiguous()) {
    return false;
  }
  const bool b_scale_dense_view = is_n_dense_b_scale_view(scales_b, N, scale_k);
  if (!b_scale_dense_view && !scales_b.is_contiguous()) return false;

  const int32_t* psz = problem_sizes_host.data_ptr<int32_t>();
  auto meta_cpu = torch::empty({2 * E + 1}, torch::TensorOptions().dtype(torch::kInt32));
  int32_t* meta = meta_cpu.data_ptr<int32_t>();
  int64_t sum_m = 0, sum_padded = 0;
  for (int64_t e = 0; e < E; ++e) {
    const int64_t m = psz[e * 3];
    if (m < 0) return false;
    meta[E + e] = static_cast<int32_t>(sum_padded);
    sum_m += m;
    if (sum_m > INT32_MAX) return false;
    sum_padded += (m + kScaleAlignRows - 1) / kScaleAlignRows * kScaleAlignRows;
    meta[e] = static_cast<int32_t>(sum_m);
  }
  meta[2 * E] = static_cast<int32_t>(sum_padded);
  if (sum_m <= 0 || sum_m > a.size(0) || sum_m > scales_a.size(0) || sum_padded * scale_k > INT32_MAX) return false;

  // The collective derives each expert's start row from the running sum of rows.
  auto offsets_host = expert_offsets.to(torch::kCPU).contiguous();
  if (offsets_host.scalar_type() != at::kInt || offsets_host.numel() != E) return false;
  const int32_t* off = offsets_host.data_ptr<int32_t>();
  for (int64_t e = 0; e < E; ++e) {
    if (off[e] != meta[e] - psz[e * 3]) return false;
  }

  auto& q = at::xpu::getCurrentXPUStream(a.device().index()).queue();
  auto opts_u8 = torch::TensorOptions().dtype(torch::kUInt8).device(a.device());
  auto meta_dev = meta_cpu.to(a.device());
  // Zero-filled: the padding rows of every expert block stay defined.
  auto a_scale_mn = torch::zeros({std::max<int64_t>(sum_padded, a.size(0)), scale_k}, opts_u8);
  launch_a_scale_relayout(
      q, scales_a.data_ptr<uint8_t>(), a_scale_mn.data_ptr<uint8_t>(), meta_dev.data_ptr<int32_t>(), E, sum_m, scale_k);

  torch::Tensor b_scale_n_dense = scales_b;
  if (!b_scale_dense_view) {
    b_scale_n_dense = torch::empty({E, scale_k, N}, opts_u8);
    launch_b_scale_transpose(q, E, N, scale_k, scales_b.data_ptr<uint8_t>(), b_scale_n_dense.data_ptr<uint8_t>());
  }

  auto rows_per_expert = problem_sizes.select(1, 0).contiguous();
  check_w4a4_operands(output, a, a_scale_mn, b, b_scale_n_dense, bias, rows_per_expert, N, K, E);
  launch_w4a4_collective(q, output, a, a_scale_mn, b, b_scale_n_dense, bias, rows_per_expert, N, K, E);
  return true;
}
