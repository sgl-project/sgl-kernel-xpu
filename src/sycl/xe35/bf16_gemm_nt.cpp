/***************************************************************************************************
 * Copyright 2026 SGLang Team
 * SPDX-License-Identifier: Apache-2.0
 **************************************************************************************************/

#define SYCL_INTEL_TARGET 35

#include <ATen/ATen.h>
#include <c10/core/DeviceGuard.h>
#include <c10/xpu/XPUStream.h>
#include <torch/all.h>

#include <climits>
#include <cute/tensor.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <type_traits>

#include "cutlass/epilogue/collective/xe_epilogue.hpp"
#include "cutlass/epilogue/fusion/xe_callbacks.hpp"
#include "cutlass/gemm/collective/collective_mma.hpp"
#include "cutlass/gemm/device/gemm_universal.h"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/kernel_hardware_info.hpp"
#include "cutlass/util/packed_stride.hpp"
#include "sgl_kernel_export.h"

// BF16 GEMM on a packed weight, kernel chosen by M: up to 32 rows run small
// CuTe tiles with 256 GRF per thread; larger M runs a 256x256 tile with 512
// GRF so each subgroup holds a 64x64 fp32 accumulator tile. The GRF mode is a
// per-kernel property (run_with_grf below), not a module-wide compiler flag.

namespace {

using namespace cute;

template <int TileM, int TileN, int SgM, int SgN, int TileK = 32, int Stages = 2>
struct GemmNTSmallTile {
  static constexpr int Grf = 256;
  using ElementAccumulator = float;
  using Element = cutlass::bfloat16_t;
  using TileShape = Shape<Int<TileM>, Int<TileN>, Int<TileK>>;
  using SubgroupLayout = Layout<Shape<Int<SgM>, Int<SgN>, _1>, Stride<Int<SgN>, _1, _0>>;

  using TiledMma =
      typename TiledMMAHelper<MMA_Atom<XE_DPAS_TT<8, float, cute::bfloat16_t>>, Layout<TileShape>, SubgroupLayout>::
          TiledMMA;

  using EpiloguePolicy = cutlass::epilogue::IntelXeXMX16;
  using EpilogueOp = cutlass::epilogue::fusion::LinearCombination<
      Element,
      float,
      ElementAccumulator,
      ElementAccumulator,
      cutlass::FloatRoundStyle::round_to_nearest>;
  using FusionCallbacks = cutlass::epilogue::fusion::
      FusionCallbacks<EpiloguePolicy, EpilogueOp, TileShape, decltype(tile_shape(TiledMma()))>;
  using CollectiveEpilogue = cutlass::epilogue::collective::CollectiveEpilogue<
      EpiloguePolicy,
      TileShape,
      ElementAccumulator,
      cutlass::gemm::TagToStrideC_t<cutlass::layout::RowMajor>,
      Element,
      cutlass::gemm::TagToStrideC_t<cutlass::layout::RowMajor>,
      FusionCallbacks,
      XE_2D_U32x8x16_LD_N,
      void,
      void,
      XE_2D_U16x8x16_ST_N,
      void,
      void>;

  using CollectiveMainloop = cutlass::gemm::collective::CollectiveMma<
      cutlass::gemm::MainloopXeL1Staged<Stages>,
      TileShape,
      Element,
      cutlass::gemm::TagToStrideA_t<cutlass::layout::RowMajor>,
      Element,
      cutlass::gemm::TagToStrideB_t<cutlass::layout::RowMajor>,
      TiledMma,
      void,
      void,
      void,
      cute::identity,
      void,
      void,
      void,
      cute::identity>;
  using Kernel =
      cutlass::gemm::kernel::GemmUniversal<Shape<int, int, int, int>, CollectiveMainloop, CollectiveEpilogue>;
  using Gemm = cutlass::gemm::device::GemmUniversalAdapter<Kernel>;
};

// GemmUniversal with the Xe collectives, a grouped tile raster and a lighter
// mainloop. Consecutive workgroups cover a GroupM x tiles_n band so a dispatch
// wave reuses its A and B strips from cache. The mainloop keeps one register
// buffer per operand, prefetches PrefetchStages k-tiles ahead into L1 (deeper
// prefetch thrashes L1 at a 256x256 tile) and synchronizes the workgroup once
// every BarrierEvery k-tiles. Each workgroup computes TilesPerWorkgroup
// vertically adjacent tiles: they share the B strip, and the next tile's first
// k-tiles are prefetched before the current tile's epilogue. Two tiles pay off
// for short K, where the per-tile start and epilogue dominate.
template <typename Base, int GroupM, int PrefetchStages, int BarrierEvery, int TilesPerWorkgroup>
struct GemmNTLargeTileKernel : Base {
  using Params = typename Base::Params;
  using CollectiveMainloop = typename Base::CollectiveMainloop;
  using CollectiveEpilogue = typename Base::CollectiveEpilogue;
  using TiledMma = typename Base::TiledMma;
  using TileShape = typename Base::TileShape;
  using GmemTiledCopyA = typename CollectiveMainloop::GmemTiledCopyA;
  using GmemTiledCopyB = typename CollectiveMainloop::GmemTiledCopyB;

  // One tile per workgroup keeps the base kernel's 2D grid: its dispatch order
  // is ~15% faster on the QKV+gate shard than a 1D grid of the same tiles.
  static dim3 get_grid_shape(Params const& params) {
    if constexpr (TilesPerWorkgroup == 1) {
      return Base::get_grid_shape(params);
    } else {
      const int tiles_m = ceil_div(int(get<0>(params.problem_shape)), int(get<0>(TileShape{})));
      const int tiles_n = ceil_div(int(get<1>(params.problem_shape)), int(get<1>(TileShape{})));
      return dim3(ceil_div(tiles_m, TilesPerWorkgroup) * tiles_n, 1, 1);
    }
  }

  CUTLASS_DEVICE
  void operator()(Params const& params, char* smem_buf) {
    (void)smem_buf;
    auto problem_shape_MNKL = append<4>(params.problem_shape, Int<1>{});
    auto M = get<0>(problem_shape_MNKL);
    auto N = get<1>(problem_shape_MNKL);
    auto K = get<2>(problem_shape_MNKL);
    auto L = get<3>(problem_shape_MNKL);

    const int tiles_m = ceil_div(M, get<0>(TileShape{}));
    const int groups_m = ceil_div(tiles_m, TilesPerWorkgroup);
    const int tiles_n = ceil_div(N, get<1>(TileShape{}));
    const int linear = int(BlockIdxX()) + int(BlockIdxY()) * int(GridDimX());
    const int band = GroupM * tiles_n;
    const int first_group = linear / band * GroupM;
    const int band_m = cute::min(GroupM, groups_m - first_group);
    const int in_band = linear % band;
    const int first_m = (first_group + in_band % band_m) * TilesPerWorkgroup;
    const int n_coord = in_band / band_m;

    int thread_idx = int(ThreadIdxX());
    auto blk_shape = TileShape{};

    Tensor cA = make_identity_tensor(make_shape(M, K, L));
    Tensor cB = make_identity_tensor(make_shape(N, K, L));
    Tensor gB = local_tile(cB, select<1, 2>(blk_shape), make_coord(n_coord, _, 0));

    auto const& mainloop = params.mainloop;
    auto copy_a = get_block_2d_copy_A<GmemTiledCopyA>(TiledMma{}, mainloop.mA_mkl(_, _, 0));
    auto copy_b = get_block_2d_copy_B<GmemTiledCopyB>(TiledMma{}, mainloop.mB_nkl(_, _, 0));
    auto thr_copy_a = copy_a.get_slice(thread_idx);
    auto thr_copy_b = copy_b.get_slice(thread_idx);
    TiledMma tiled_mma;
    auto thr_mma = tiled_mma.get_slice(thread_idx);
    auto tCrB = thr_mma.partition_sg_fragment_B(gB(_, _, 0));
    auto tBrB = thr_copy_b.partition_sg_fragment_D(gB(_, _, 0));
    Tensor tBgB = thr_copy_b.partition_S(gB);
    auto prefetch_a = make_block_2d_prefetch(copy_a);
    auto prefetch_b = make_block_2d_prefetch(copy_b);
    auto pBgB = prefetch_b.get_slice(thread_idx).partition_S(gB);

    // Round to BF16 and store with a block 2D copy that writes back through L1
    // but not L3: keeping the output out of L3 leaves it to the A and B strips
    // the band reuses (+3-13% over the stock Xe epilogue, most at K=2048).
    using ElementD = typename CollectiveEpilogue::ElementD;
    auto copy_d = make_block_2d_copy_D<XeStoreCachePolicy::kWB_UC_UC>(tiled_mma, params.epilogue.mD(_, _, 0));
    Tensor cD = make_identity_tensor(make_shape(M, N));

    const int k_tiles = ceil_div(K, get<2>(blk_shape));
    auto prefetch_tile_start = [&](int m_coord) {
      Tensor gA = local_tile(cA, select<0, 2>(blk_shape), make_coord(m_coord, _, 0));
      auto pAgA = prefetch_a.get_slice(thread_idx).partition_S(gA);
      CUTLASS_PRAGMA_UNROLL
      for (int p = 0; p < PrefetchStages; ++p) {
        if (p < k_tiles) {
          prefetch(prefetch_a, pAgA(_, _, _, p));
          prefetch(prefetch_b, pBgB(_, _, _, p));
        }
      }
    };
    constexpr SPIRVScope barrier_scope = ScopeWorkgroup;

    prefetch_tile_start(first_m);
    CUTLASS_PRAGMA_NO_UNROLL
    for (int t = 0; t < TilesPerWorkgroup; ++t) {
      const int m_coord = first_m + t;
      if (m_coord >= tiles_m) {
        break;
      }
      Tensor gA = local_tile(cA, select<0, 2>(blk_shape), make_coord(m_coord, _, 0));
      auto tCrA = thr_mma.partition_sg_fragment_A(gA(_, _, 0));
      auto tArA = thr_copy_a.partition_sg_fragment_D(gA(_, _, 0));
      Tensor tAgA = thr_copy_a.partition_S(gA);
      auto pAgA = prefetch_a.get_slice(thread_idx).partition_S(gA);
      Tensor accumulators = partition_fragment_C(tiled_mma, take<0, 2>(blk_shape));
      clear(accumulators);

      auto step = [&](int k) {
        copy(copy_a, tAgA(_, _, _, k), tArA);
        copy(copy_b, tBgB(_, _, _, k), tBrB);
        if (k + PrefetchStages < k_tiles) {
          prefetch(prefetch_a, pAgA(_, _, _, k + PrefetchStages));
          prefetch(prefetch_b, pBgB(_, _, _, k + PrefetchStages));
        }
        reorder(tArA, tCrA);
        reorder(tBrB, tCrB);
        cute::gemm(tiled_mma, tCrA, tCrB, accumulators);
      };
      int k = 0;
      for (; k + BarrierEvery <= k_tiles; k += BarrierEvery) {
        barrier_arrive(barrier_scope);
        CUTLASS_PRAGMA_UNROLL
        for (int u = 0; u < BarrierEvery; ++u) {
          step(k + u);
        }
        barrier_wait(barrier_scope);
      }
      for (; k < k_tiles; ++k) {
        step(k);
      }

      if (t + 1 < TilesPerWorkgroup && m_coord + 1 < tiles_m) {
        prefetch_tile_start(m_coord + 1);
      }
      Tensor gD = local_tile(cD, select<0, 1>(blk_shape), make_coord(m_coord, n_coord));
      Tensor tCgD = thr_mma.partition_C(gD);
      auto tCrD = make_fragment_like<ElementD>(accumulators);
      CUTLASS_PRAGMA_UNROLL
      for (int i = 0; i < size(accumulators); ++i) {
        tCrD(i) = ElementD(accumulators(i));
      }
      copy(copy_d, tCrD, tCgD);
    }
  }
};

// 256x256x32 workgroup tile, 4x4 subgroups of 64x64. A CRI sweep of prefetch
// depth (1-8), barrier interval (1-8), raster band (2-16) and K tile (16/32)
// on the Muse TP4 projections at M = 4096..32768 picked prefetch 2, bands of
// 4 and K=32. Packed widths that are not a power of two (QKV+gate 4608) run
// 5-10% slower; one extra 256-column pad recovers that but slows the small
// tiles that share the packed weight, so pack_bf16_gemm_weight is unchanged.
template <int TilesPerWorkgroup>
struct GemmNTLargeTile {
  static constexpr int Grf = 512;
  static constexpr int GroupM = 4;
  static constexpr int PrefetchStages = 2;
  static constexpr int BarrierEvery = 4;
  using ElementAccumulator = float;
  using Element = cutlass::bfloat16_t;
  using TileShape = Shape<_256, _256, _32>;
  using SubgroupLayout = Layout<Shape<_4, _4, _1>, Stride<_4, _1, _0>>;

  using TiledMma =
      typename TiledMMAHelper<MMA_Atom<XE_DPAS_TT<8, float, cute::bfloat16_t>>, Layout<TileShape>, SubgroupLayout>::
          TiledMMA;

  // The generic Xe epilogue keeps the D tensor in its params; GemmNTLargeTileKernel
  // stores through it with its own block 2D copy.
  using EpiloguePolicy = cutlass::epilogue::IntelXeGeneric;
  using EpilogueOp = cutlass::epilogue::fusion::LinearCombination<
      Element,
      float,
      ElementAccumulator,
      ElementAccumulator,
      cutlass::FloatRoundStyle::round_to_nearest>;
  using FusionCallbacks = cutlass::epilogue::fusion::
      FusionCallbacks<EpiloguePolicy, EpilogueOp, TileShape, decltype(tile_shape(TiledMma()))>;
  using CollectiveEpilogue = cutlass::epilogue::collective::CollectiveEpilogue<
      EpiloguePolicy,
      TileShape,
      void,
      ElementAccumulator,
      cutlass::gemm::TagToStrideC_t<cutlass::layout::RowMajor>,
      Element,
      cutlass::gemm::TagToStrideC_t<cutlass::layout::RowMajor>,
      FusionCallbacks,
      void,
      void>;

  // Stages is unused by GemmNTLargeTileKernel's own mainloop; the collective only
  // provides the copy atoms and parameter layout.
  using CollectiveMainloop = cutlass::gemm::collective::CollectiveMma<
      cutlass::gemm::MainloopXeL1Staged<PrefetchStages>,
      TileShape,
      Element,
      cutlass::gemm::TagToStrideA_t<cutlass::layout::RowMajor>,
      Element,
      cutlass::gemm::TagToStrideB_t<cutlass::layout::RowMajor>,
      TiledMma,
      void,
      void,
      void,
      cute::identity,
      void,
      void,
      void,
      cute::identity>;
  using BaseKernel =
      cutlass::gemm::kernel::GemmUniversal<Shape<int, int, int, int>, CollectiveMainloop, CollectiveEpilogue>;
  using Kernel = GemmNTLargeTileKernel<BaseKernel, GroupM, PrefetchStages, BarrierEvery, TilesPerWorkgroup>;
  using Gemm = cutlass::gemm::device::GemmUniversalAdapter<Kernel>;
};

// GemmUniversalAdapter::run() launches with only a subgroup-size property, so
// launch the initialized kernel here to also pin the per-thread GRF count.
template <int Grf, typename Gemm>
cutlass::Status run_with_grf(const Gemm& op, sycl::queue& queue) {
  using GemmKernel = typename Gemm::GemmKernel;
  namespace syclex = sycl::ext::oneapi::experimental;
  namespace intelex = sycl::ext::intel::experimental;
  auto params = op.params();
  const dim3 block = GemmKernel::get_block_shape();
  const dim3 grid = Gemm::get_grid_shape(params);
  compat::experimental::launch_properties launch_props{syclex::work_group_scratch_size(GemmKernel::SharedStorageSize)};
  compat::experimental::kernel_properties kernel_props{
      syclex::sub_group_size<Gemm::DispatchPolicy::SubgroupSize>, intelex::grf_size<Grf>};
  compat::experimental::launch_policy policy{
      compat::dim3(grid.x, grid.y, grid.z), compat::dim3(block.x, block.y, block.z), launch_props, kernel_props};
  compat::experimental::launch<cutlass::device_kernel<GemmKernel>, GemmKernel, false>(policy, queue, params);
  return cutlass::Status::kSuccess;
}

template <typename Config>
cutlass::Status launch(
    const at::Tensor& mat_a,
    const at::Tensor& mat_b,
    at::Tensor& output,
    const cutlass::KernelHardwareInfo& hw_info,
    sycl::queue& queue) {
  using Gemm = typename Config::Gemm;
  using StrideA = typename Gemm::GemmKernel::StrideA;
  using StrideB = typename Gemm::GemmKernel::StrideB;
  using StrideC = typename Gemm::GemmKernel::StrideC;
  using StrideD = typename Gemm::GemmKernel::StrideD;
  const int m = static_cast<int>(mat_a.size(0));
  const int n = static_cast<int>(output.size(1));
  const int k = static_cast<int>(mat_a.size(1));
  // The packed weight keeps its physical width even when fewer columns are
  // written, or when mat_b is a column view of a wider packed weight.
  const int packed_b_width = static_cast<int>(mat_b.stride(0));
  typename Gemm::GemmKernel::Arguments args{
      cutlass::gemm::GemmUniversalMode::kGemm,
      make_shape(m, n, k, 1),
      {static_cast<cutlass::bfloat16_t*>(mat_a.data_ptr()),
       cutlass::make_cute_packed_stride(StrideA{}, make_shape(m, k, 1)),
       static_cast<cutlass::bfloat16_t*>(mat_b.data_ptr()),
       cutlass::make_cute_packed_stride(StrideB{}, make_shape(packed_b_width, k, 1))},
      {{1.0f, 0.0f},
       nullptr,
       cutlass::make_cute_packed_stride(StrideC{}, make_shape(m, n, 1)),
       static_cast<cutlass::bfloat16_t*>(output.data_ptr()),
       cutlass::make_cute_packed_stride(StrideD{}, make_shape(m, n, 1))},
      hw_info};

  Gemm op;
  auto status = op.can_implement(args);
  if (status == cutlass::Status::kSuccess) status = op.initialize(args, nullptr, &queue);
  if (status == cutlass::Status::kSuccess) status = run_with_grf<Config::Grf>(op, queue);
  return status;
}

}  // namespace

SGL_KERNEL_EXPORT void bf16_gemm_nt_xpu(at::Tensor& output, const at::Tensor& mat_a, const at::Tensor& mat_b) {
  TORCH_CHECK(mat_a.dim() == 2 && mat_b.dim() == 2 && output.dim() == 2, "bf16_gemm_nt expects 2D tensors");
  TORCH_CHECK(mat_a.is_xpu() && mat_b.is_xpu() && output.is_xpu(), "bf16_gemm_nt expects XPU tensors");
  TORCH_CHECK(
      mat_a.device() == mat_b.device() && mat_a.device() == output.device(),
      "bf16_gemm_nt tensors must be on the same device");
  TORCH_CHECK(
      mat_a.scalar_type() == at::kBFloat16 && mat_b.scalar_type() == at::kBFloat16 &&
          output.scalar_type() == at::kBFloat16,
      "bf16_gemm_nt currently supports BF16 inputs and output");
  // mat_b is the packed [K, padded_N] weight from pack_bf16_gemm_weight, or a
  // 256-aligned unit-stride column view of one, read in place; stride(0) is
  // its physical width.
  TORCH_CHECK(
      mat_a.is_contiguous() && output.is_contiguous() && mat_b.stride(1) == 1 && mat_b.stride(0) >= mat_b.size(1),
      "tensors must be contiguous (the packed weight may be a unit-stride column view)");
  TORCH_CHECK(mat_a.size(1) == mat_b.size(0), "K mismatch");
  TORCH_CHECK(
      output.size(0) == mat_a.size(0) && output.size(1) > 0 && output.size(1) <= mat_b.size(1),
      "output shape mismatch");
  TORCH_CHECK(
      mat_b.size(1) % 256 == 0 && mat_b.stride(0) % 256 == 0 && mat_b.storage_offset() % 256 == 0,
      "bf16_gemm_nt needs a packed weight (or column view) padded and aligned to a multiple of 256");
  TORCH_CHECK(mat_b.stride(0) <= INT_MAX, "packed weight too wide");
  TORCH_CHECK(mat_a.size(0) > 0 && mat_b.size(0) > 0 && mat_a.size(1) > 0, "dimensions must be positive");
  TORCH_CHECK(mat_a.size(0) <= INT_MAX && mat_b.size(0) <= INT_MAX && mat_a.size(1) <= INT_MAX, "dimension too large");

  c10::DeviceGuard guard(mat_a.device());
  sycl::queue& queue = at::xpu::getCurrentXPUStream(mat_a.device().index()).queue();
  cutlass::KernelHardwareInfo hw_info;
  hw_info.device_id = mat_a.device().index();
  hw_info.sm_count = cutlass::KernelHardwareInfo::query_device_multiprocessor_count(hw_info.device_id);

  const int m = static_cast<int>(mat_a.size(0));
  const int n = static_cast<int>(output.size(1));
  const int k = static_cast<int>(mat_a.size(1));
  cutlass::Status status;
  // Small M is bound by reading the weight: tiles of 8/16/32 rows with a deep
  // prefetch. Larger M is compute bound: the 256x256 tile with 512 GRF.
  if (m <= 32 && n <= 2048) {
    // Narrow N: the 256-wide tiles below leave too few work-groups (N=1024:
    // 4, 43 us; N=2048: 8, 24 us at M=4, K=8192/4096). A CRI graph sweep
    // (62 distinct LLC-cold weights) of N=1024 K=8192 and N=2048 K=4096
    // picked 64-wide tiles with a 128-deep K step at small M (14.8-15.2 us),
    // a 128-wide one next (15.4-18.1 us) and, at N=2048 M=17..32, a 16-row
    // tile (17.9 us).
    if (m <= (n <= 1024 ? 16 : 8)) {
      status = launch<GemmNTSmallTile<8, 64, 1, 4, 128, 4>>(mat_a, mat_b, output, hw_info, queue);
    } else if (n <= 1024 || m <= 16) {
      status = launch<GemmNTSmallTile<8, 128, 1, 8, 128, 4>>(mat_a, mat_b, output, hw_info, queue);
    } else {
      status = launch<GemmNTSmallTile<16, 64, 2, 4, 32, 4>>(mat_a, mat_b, output, hw_info, queue);
    }
  } else if (m <= 32) {
    // Small-M tiles by row count. A CRI sweep of tile, subgroup layout,
    // K tile and prefetch depth (profiler device time, LLC-cold weights) on
    // the Muse TP4 rank projections picked a four-deep prefetch with a
    // 16-wide subgroup row for M<=16 -- 8 rows through M=8, 16 rows through
    // M=16 -- and the shared 32-row tile through M=32.
    if (m <= 8) {
      status = launch<GemmNTSmallTile<8, 256, 1, 16, 32, 4>>(mat_a, mat_b, output, hw_info, queue);
    } else if (m <= 16) {
      status = launch<GemmNTSmallTile<16, 256, 2, 16, 32, 4>>(mat_a, mat_b, output, hw_info, queue);
    } else {
      status = launch<GemmNTSmallTile<32, 256, 4, 8, 64, 2>>(mat_a, mat_b, output, hw_info, queue);
    }
  } else {
    // Two tiles per workgroup for short K (TP4 O shard, K=2048: 392 -> 408 TF
    // sustained at 1.8 GHz); at K>=4096 they lose 1-4%, and up to 2x on the
    // non-power-of-two widths (QKV+gate, QKV), so longer K keeps one.
    status = k <= 2048 ? launch<GemmNTLargeTile<2>>(mat_a, mat_b, output, hw_info, queue)
                       : launch<GemmNTLargeTile<1>>(mat_a, mat_b, output, hw_info, queue);
  }
  TORCH_CHECK(
      status == cutlass::Status::kSuccess,
      "bf16_gemm_nt failed: ",
      cutlassGetStatusString(status),
      " for M=",
      mat_a.size(0),
      " N=",
      n,
      " K=",
      mat_a.size(1));
}

#undef SYCL_INTEL_TARGET
