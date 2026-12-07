/***************************************************************************************************
 * Copyright 2026 Intel corporation. All rights reserved.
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
/*! \file
    \brief Dense MXFP4 (E2M1 data, UE8M0 scales, block=32) scaled GEMM on Intel XPU (xe35).

    D = alpha * (A @ B^T), with A/B dequantized per 32-element K block by their
    UE8M0 scales. HW-accelerated via XE_BDPAS. NVFP4 (block 16, E4M3 scales) has
    no Xe equivalent, so this op implements the MX flavour of the format.
*/

#undef SYCL_INTEL_TARGET
#define SYCL_INTEL_TARGET 35

#include <ATen/ATen.h>
#include <c10/xpu/XPUStream.h>
#include <torch/all.h>

#include <cstdint>
#include <cute/tensor.hpp>
#include <mutex>
#include <unordered_map>

#include "cutlass/epilogue/collective/xe_epilogue.hpp"
#include "cutlass/epilogue/fusion/xe_callbacks.hpp"
#include "cutlass/float_subbyte.h"
#include "cutlass/gemm/collective/collective_mma.hpp"
#include "cutlass/gemm/device/gemm_universal.h"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/util/packed_stride.hpp"
#include "sgl_kernel_export.h"

#define CUTLASS_CHECK(status)              \
  {                                        \
    auto s_ = (status);                    \
    if (s_ != cutlass::Status::kSuccess) { \
      return s_;                           \
    }                                      \
  }

using namespace cute;

namespace {

// A is (M, K) RowMajor and B is (N, K) ColumnMajor: both K-contiguous, which is
// what torch hands us for packed (M, K/2) and (N, K/2) uint8 buffers, so neither
// operand needs a transpose. Only the scales do (the mainloop wants MN-major).
//
// The tile is (WG_M, WG_N, WG_K) per work-group with (SG_M, SG_N, WG_K) per
// subgroup, laid out (WG_M / SG_M) x (WG_N / SG_N) row-major over the work-group
// -- the same spelling as sycl-tla's GemmMxE2M1_RCR, whose tuned tile list the
// tiles below come from.
template <int WG_M, int WG_N, int WG_K, int SG_M, int SG_N, typename OutputT>
struct MXFP4ScaledGemmConfigT {
  static_assert(WG_M % SG_M == 0 && WG_N % SG_N == 0, "WG tile must be a multiple of the SG tile");
  using MxType = cutlass::mx_float4_t<cutlass::float_e2m1_t>;
  using ElementInput = typename MxType::DataType;         // float_e2m1_t
  using ElementScale = typename MxType::ScaleFactorType;  // float_ue8m0_t

  using ElementAccumulator = float;
  using ElementComputeEpilogue = float;
  using ElementOutput = OutputT;

  using LayoutA = cutlass::layout::RowMajor;
  using LayoutB = cutlass::layout::ColumnMajor;
  using LayoutC = cutlass::layout::RowMajor;
  using LayoutD = cutlass::layout::RowMajor;
  using StrideScale = cute::Stride<_1, int64_t, int64_t>;

  using TileShape = Shape<Int<WG_M>, Int<WG_N>, Int<WG_K>>;
  using WarpLayout = Layout<Shape<Int<WG_M / SG_M>, Int<WG_N / SG_N>, _1>, Stride<Int<WG_N / SG_N>, _1, _0>>;

  using TiledMma = typename TiledMMAHelper<
      MMA_Atom<XE_BDPAS_TT<8, ElementAccumulator, ElementInput>>,
      cute::Layout<TileShape>,
      WarpLayout>::TiledMMA;

  // Block-scaled mainloop: XE_BDPAS applies one UE8M0 scale per 32-element K
  // block, the only scale block size it accepts for E2M1.
  using GEMMDispatchPolicy = cutlass::gemm::MainloopIntelXeXMX16BlockScaled<2>;
  using EpilogueDispatchPolicy = cutlass::epilogue::IntelXeGeneric;

  using EpilogueOp = cutlass::epilogue::fusion::LinearCombination<
      ElementOutput,
      ElementComputeEpilogue,
      ElementAccumulator,
      ElementAccumulator,
      cutlass::FloatRoundStyle::round_to_nearest>;

  using FusionCallbacks = cutlass::epilogue::fusion::
      FusionCallbacks<EpilogueDispatchPolicy, EpilogueOp, TileShape, decltype(tile_shape(TiledMma()))>;

  using CollectiveEpilogue = cutlass::epilogue::collective::CollectiveEpilogue<
      EpilogueDispatchPolicy,
      TileShape,
      Shape<_8, Int<64 / sizeof(ElementOutput)>>,  // EpilogueTile: one 64-byte row block per store
      void,                                        // ElementC: no source operand
      cutlass::gemm::TagToStrideC_t<LayoutC>,
      ElementOutput,
      cutlass::gemm::TagToStrideC_t<LayoutD>,
      FusionCallbacks,
      void,
      void>;

  using CollectiveMainloop = cutlass::gemm::collective::CollectiveMma<
      GEMMDispatchPolicy,
      TileShape,
      cute::tuple<ElementInput, ElementScale>,
      cute::tuple<cutlass::gemm::TagToStrideA_t<LayoutA>, StrideScale>,
      cute::tuple<ElementInput, ElementScale>,
      cute::tuple<cutlass::gemm::TagToStrideB_t<LayoutB>, StrideScale>,
      TiledMma,
      // void copy atoms select block-2D auto-detection. They are wrapped in
      // cute::type_list rather than a tuple because DPCPP's SYCL kernel-name
      // registrar instantiates this argument and no tuple can hold void members.
      cute::type_list<void, void>,
      void,
      void,
      cute::identity,
      cute::type_list<void, void>,
      void,
      void,
      cute::identity>;

  using GemmKernel =
      cutlass::gemm::kernel::GemmUniversal<Shape<int, int, int, int>, CollectiveMainloop, CollectiveEpilogue>;
  using Gemm = cutlass::gemm::device::GemmUniversalAdapter<GemmKernel>;
};

template <typename Gemm>
struct MXFP4ScaledGemmRunner {
  using CollectiveMainloop = typename Gemm::CollectiveMainloop;
  using CollectiveEpilogue = typename Gemm::CollectiveEpilogue;

  using ElementA = typename Gemm::ElementA;
  using ElementB = typename Gemm::ElementB;
  using ElementOutput = typename CollectiveEpilogue::ElementOutput;
  using ElementScaleA = typename CollectiveMainloop::NonVoidElementScaleA;
  using ElementScaleB = typename CollectiveMainloop::NonVoidElementScaleB;

  using StrideA = typename Gemm::GemmKernel::StrideA;
  using StrideB = typename Gemm::GemmKernel::StrideB;
  using StrideC = typename Gemm::GemmKernel::StrideC;
  using StrideD = typename Gemm::GemmKernel::StrideD;
  using StrideScaleA = typename CollectiveMainloop::StrideScaleA;
  using StrideScaleB = typename CollectiveMainloop::StrideScaleB;

  cutlass::Status
  run(const at::Tensor& mat_a,    // (M, K/2) uint8, packed E2M1
      const at::Tensor& mat_b,    // (N, K/2) uint8, packed E2M1
      const at::Tensor& scale_a,  // (K/32, padded_M) uint8, UE8M0, MN-major
      const at::Tensor& scale_b,  // (K/32, padded_N) uint8, UE8M0, MN-major
      const float* alpha_ptr,     // device scalar, or nullptr for alpha = 1
      at::Tensor& out,
      const cutlass::KernelHardwareInfo& hw_info,
      sycl::queue* queue) {
    const int M = static_cast<int>(mat_a.size(0));
    const int N = static_cast<int>(mat_b.size(0));
    const int K = static_cast<int>(mat_a.size(1)) * 2;
    const int L = 1;

    auto problem_shape = cute::make_shape(M, N, K, L);
    StrideA stride_A = cutlass::make_cute_packed_stride(StrideA{}, cute::make_shape(M, K, L));
    StrideB stride_B = cutlass::make_cute_packed_stride(StrideB{}, cute::make_shape(N, K, L));
    StrideC stride_C = cutlass::make_cute_packed_stride(StrideC{}, cute::make_shape(M, N, L));
    StrideD stride_D = cutlass::make_cute_packed_stride(StrideD{}, cute::make_shape(M, N, L));

    // Scale strides come from the padded buffers, not from M/N, so the block-2D
    // pitch stays DWord-aligned even when M or N is not a multiple of 4.
    StrideScaleA stride_SA{_1{}, scale_a.stride(0), scale_a.numel()};
    StrideScaleB stride_SB{_1{}, scale_b.stride(0), scale_b.numel()};

    using EpilogueArgs = typename Gemm::GemmKernel::EpilogueArguments;
    EpilogueArgs epilogue_args{
        {/*alpha*/ 1.0f, /*beta*/ 0.0f, alpha_ptr, /*beta_ptr*/ nullptr},
        /*C*/ nullptr,
        stride_C,
        static_cast<ElementOutput*>(out.data_ptr()),
        stride_D};

    typename Gemm::GemmKernel::Arguments arguments{
        cutlass::gemm::GemmUniversalMode::kGemm,
        problem_shape,
        {reinterpret_cast<ElementA const*>(mat_a.data_ptr()),
         stride_A,
         reinterpret_cast<ElementB const*>(mat_b.data_ptr()),
         stride_B,
         reinterpret_cast<ElementScaleA const*>(scale_a.data_ptr()),
         stride_SA,
         reinterpret_cast<ElementScaleB const*>(scale_b.data_ptr()),
         stride_SB},
        epilogue_args,
        hw_info};

    Gemm gemm_op;

    // Torch's allocator is stream-ordered; cutlass::device_memory frees without
    // waiting, which would race the kernel if the workspace were ever non-empty.
    size_t workspace_size = Gemm::get_workspace_size(arguments);
    at::Tensor workspace = at::empty({static_cast<int64_t>(workspace_size)}, mat_a.options().dtype(at::kByte));

    // The mainloop rejects M or N % 4 != 0 because a scale surface narrower than
    // a DWord is illegal, but CUTLASS rounds that width up itself and the
    // epilogue drops the extra rows/columns, so the padded scale buffers make
    // the load safe. Only consult can_implement where it can pass.
    if (M % 4 == 0 && N % 4 == 0) {
      CUTLASS_CHECK(gemm_op.can_implement(arguments));
    }
    CUTLASS_CHECK(gemm_op.initialize(arguments, workspace.data_ptr(), queue));
    CUTLASS_CHECK(gemm_op.run(queue));

    return cutlass::Status::kSuccess;
  }
};

// Compiled tiles: X(WG_M, WG_N, WG_K, SG_M, SG_N), taken from sycl-tla's
// GemmMxE2M1_RCR tile list (applications/gemm/runner/gemm_tile_list.hpp). Its
// rule: the K step must move >= 64 bytes per operand row (WG_K >= 128 for E2M1).
#define SGL_MXFP4_MM_TILES(X) \
  X(4, 128, 1024, 4, 16)      \
  X(4, 32, 1024, 4, 16)       \
  X(16, 128, 1024, 8, 16)     \
  X(16, 32, 1024, 8, 16)      \
  X(32, 128, 256, 8, 32)      \
  X(64, 64, 512, 32, 16)      \
  X(128, 128, 256, 16, 64)    \
  X(128, 256, 256, 32, 32)    \
  X(256, 256, 128, 64, 64)    \
  X(512, 256, 128, 64, 64)

struct MXFP4Tile {
  int wg_m, wg_n, wg_k, sg_m, sg_n;
  bool operator==(const MXFP4Tile& o) const {
    return wg_m == o.wg_m && wg_n == o.wg_n && wg_k == o.wg_k && sg_m == o.sg_m && sg_n == o.sg_n;
  }
  int64_t work_groups(int64_t M, int64_t N) const {
    return ((M + wg_m - 1) / wg_m) * ((N + wg_n - 1) / wg_n);
  }
};

// Xe-core count of the CRI (Xe3p) part the tile pick was measured on. Only a
// fallback: the pick uses the device's own count (`xe_core_count`), and this
// applies when the device query reports none.
constexpr int64_t kXe35CriXeCoreCount = 32;

// Tile pick: the compiled tile whose busiest Xe-core streams the fewest operand
// bytes, i.e. the smallest ceil(work_groups / xe_cores) * (WG_M + WG_N) (K
// cancels out); ties go to the smaller tile. Small M is bound by the weight
// stream, so this favours narrow work-groups spread over every core, and large
// M by how often A and B are re-read, so it favours large tiles. Scored against
// CRI measurements of every compiled tile (N = 1024 / 2048 / 4096 / 4608,
// K = 4096, M = 1 .. 4096, bf16 out, cold L2), the pick is within 0.4% of the
// fastest tile on geomean and 4.7% in the worst cell; a fixed per-M table
// scored 4.4% / 1.48x and sycl-tla's cost-model solver 2.6% / 1.30x.
//
// One exception, for short K loops: the 512x256 tile writes twice the output of a
// 256x256 one per work-group, and with few K steps there is little mainloop for
// that epilogue to overlap with. Measured on CRI (N = 4096, K = 128 / 256 / 512,
// M = 1024 .. 8192), 256x256x128 is 2-6% faster whenever K <= 512 and the 512x256
// grid needs more than one wave, or K <= 128; at K = 4096 the 512x256 tile stays
// 2-4% ahead for M >= 2048. So it is skipped for those short-K shapes.
constexpr int64_t kShortKMax = 512;
constexpr int64_t kSingleStepKMax = 128;

MXFP4Tile pick_mxfp4_tile(int64_t M, int64_t N, int64_t K, int64_t xe_cores) {
  static constexpr MXFP4Tile kTiles[] = {
#define SGL_MXFP4_MM_TILE_ENTRY(wm, wn, wk, sm, sn) {wm, wn, wk, sm, sn},
      SGL_MXFP4_MM_TILES(SGL_MXFP4_MM_TILE_ENTRY)
#undef SGL_MXFP4_MM_TILE_ENTRY
  };
  const int64_t cores = xe_cores > 0 ? xe_cores : kXe35CriXeCoreCount;
  const MXFP4Tile* best = nullptr;
  int64_t best_score = 0;
  for (const MXFP4Tile& t : kTiles) {
    const int64_t waves = (t.work_groups(M, N) + cores - 1) / cores;
    if (t.wg_m == 512 && K <= kShortKMax && (waves > 1 || K <= kSingleStepKMax)) {
      continue;
    }
    const int64_t score = waves * (t.wg_m + t.wg_n);
    if (best == nullptr || score < best_score || (score == best_score && t.wg_m * t.wg_n < best->wg_m * best->wg_n)) {
      best = &t;
      best_score = score;
    }
  }
  return *best;
}

template <typename OutputT>
cutlass::Status run_mxfp4_scaled_gemm_dispatch(
    const at::Tensor& A,
    const at::Tensor& B,
    const at::Tensor& SA,
    const at::Tensor& SB,
    const float* alpha_ptr,
    at::Tensor& out,
    const cutlass::KernelHardwareInfo& hw_info,
    sycl::queue* queue) {
  const int64_t M = A.size(0);
  const int64_t N = B.size(0);

  const MXFP4Tile tile = pick_mxfp4_tile(M, N, A.size(1) * 2, hw_info.sm_count);

#define SGL_MXFP4_MM_RUN_TILE(wm, wn, wk, sm, sn)                                                            \
  if (tile == MXFP4Tile{wm, wn, wk, sm, sn}) {                                                               \
    using Config = MXFP4ScaledGemmConfigT<wm, wn, wk, sm, sn, OutputT>;                                      \
    return MXFP4ScaledGemmRunner<typename Config::Gemm>{}.run(A, B, SA, SB, alpha_ptr, out, hw_info, queue); \
  }
  SGL_MXFP4_MM_TILES(SGL_MXFP4_MM_RUN_TILE)
#undef SGL_MXFP4_MM_RUN_TILE

  TORCH_CHECK(
      false,
      "cutlass_scaled_fp4_mm: tile ",
      tile.wg_m,
      "x",
      tile.wg_n,
      "x",
      tile.wg_k,
      "x",
      tile.sg_m,
      "x",
      tile.sg_n,
      " is not compiled");
  return cutlass::Status::kErrorNotSupported;
}

// Xe-core count of a device, queried once: the tile pick needs it on every call.
int xe_core_count(int device_id) {
  static std::mutex mu;
  static std::unordered_map<int, int> cache;
  std::lock_guard<std::mutex> lock(mu);
  auto it = cache.find(device_id);
  if (it == cache.end()) {
    it = cache.emplace(device_id, cutlass::KernelHardwareInfo::query_device_multiprocessor_count(device_id)).first;
  }
  return it->second;
}

// The mainloop reads the scales MN-major: a (K/32, pitch) surface, pitch >= MN and
// a multiple of 4, with a 64-byte-aligned base -- the block-2D scale load needs a
// DWord-aligned surface width and an aligned base address. Scales that are
// already laid out so -- an (MN, K/32) view with strides (1, pitch) of a
// (K/32, pitch) buffer -- are used in place. Row-major (MN, K/32) scales, and
// MN-major views that miss the alignment, are transposed into a padded copy; the
// pad is zeroed, though only rows (columns) the epilogue discards ever read it.
constexpr int64_t kScaleAlign = 4;
constexpr uintptr_t kScaleBaseAlign = 64;

bool in_place_mn_major(const at::Tensor& sf, int64_t mn, int64_t scale_k) {
  const int64_t pitch = sf.stride(1);
  return (sf.stride(0) == 1 || mn == 1) && pitch >= mn && pitch % kScaleAlign == 0 &&
         reinterpret_cast<uintptr_t>(sf.data_ptr()) % kScaleBaseAlign == 0 &&
         sf.storage_offset() + scale_k * pitch <= static_cast<int64_t>(sf.storage().nbytes());
}

at::Tensor to_mn_major_scales(const at::Tensor& sf, int64_t mn, int64_t scale_k) {
  if (in_place_mn_major(sf, mn, scale_k)) {
    const int64_t pitch = sf.stride(1);
    return sf.as_strided({scale_k, pitch}, {pitch, 1});
  }
  const int64_t padded_mn = (mn + kScaleAlign - 1) / kScaleAlign * kScaleAlign;
  at::Tensor out =
      (padded_mn == mn) ? at::empty({scale_k, padded_mn}, sf.options()) : at::zeros({scale_k, padded_mn}, sf.options());
  out.narrow(1, 0, mn).copy_(sf.t());
  return out;
}

}  // namespace

// D = alpha * (A @ B^T) in MXFP4.
//   A:     (M, K/2) uint8, two E2M1 nibbles per byte (low nibble first)
//   B:     (N, K/2) uint8, same packing
//   A_sf:  (M, K/32) uint8 UE8M0 (stored_byte = exponent + 127), row-major or an
//          MN-major view (strides (1, pitch), see in_place_mn_major)
//   B_sf:  (N, K/32) uint8 UE8M0, same
//   alpha: optional 1-element fp32 device tensor; read on device, so passing it
//          never forces a sync
//   D:     (M, N) in float32, bfloat16, or float16
SGL_KERNEL_EXPORT void cutlass_scaled_fp4_mm(
    torch::Tensor& D,
    torch::Tensor const& A,
    torch::Tensor const& B,
    torch::Tensor const& A_sf,
    torch::Tensor const& B_sf,
    c10::optional<torch::Tensor> const& alpha) {
  TORCH_CHECK(A.dim() == 2 && B.dim() == 2, "A/B must be 2D");
  TORCH_CHECK(A.size(1) == B.size(1), "A and B must agree on the packed K extent");
  TORCH_CHECK(D.dim() == 2 && D.size(0) == A.size(0) && D.size(1) == B.size(0), "D must be (M, N)");

  TORCH_CHECK(A.is_xpu() && B.is_xpu() && A_sf.is_xpu() && B_sf.is_xpu() && D.is_xpu(), "all tensors must be on XPU");
  TORCH_CHECK(B.device() == A.device() && D.device() == A.device(), "all tensors must share one device");

  TORCH_CHECK(
      A.scalar_type() == at::ScalarType::Byte && B.scalar_type() == at::ScalarType::Byte,
      "A/B must be uint8 (packed MXFP4)");
  TORCH_CHECK(
      A_sf.scalar_type() == at::ScalarType::Byte && B_sf.scalar_type() == at::ScalarType::Byte,
      "A_sf/B_sf must be uint8 (UE8M0)");
  TORCH_CHECK(
      D.scalar_type() == at::kFloat || D.scalar_type() == at::kBFloat16 || D.scalar_type() == at::kHalf,
      "D must be float32, bfloat16, or float16");
  TORCH_CHECK(A.is_contiguous() && B.is_contiguous() && D.is_contiguous(), "A/B/D must be contiguous");

  constexpr int64_t kBlockSize = 32;
  const int64_t M = A.size(0);
  const int64_t N = B.size(0);
  const int64_t K = A.size(1) * 2;
  const int64_t scale_k = K / kBlockSize;

  // A 128-bit block-2D load of E2M1 covers 32 elements, which is also the scale
  // block, so one check covers both.
  TORCH_CHECK(K % kBlockSize == 0, "K (", K, ") must be a multiple of ", kBlockSize);
  TORCH_CHECK(A_sf.dim() == 2 && A_sf.size(0) == M && A_sf.size(1) == scale_k, "A_sf must be (M, K/32)");
  TORCH_CHECK(B_sf.dim() == 2 && B_sf.size(0) == N && B_sf.size(1) == scale_k, "B_sf must be (N, K/32)");

  const float* alpha_ptr = nullptr;
  if (alpha.has_value()) {
    const at::Tensor& a = alpha.value();
    TORCH_CHECK(
        a.is_xpu() && a.scalar_type() == at::kFloat && a.numel() == 1, "alpha must be a 1-element float32 XPU tensor");
    alpha_ptr = a.data_ptr<float>();
  }

  c10::DeviceGuard guard(A.device());
  auto stream = at::xpu::getCurrentXPUStream(A.device().index());
  sycl::queue& queue = stream.queue();

  at::Tensor SA = to_mn_major_scales(A_sf, M, scale_k);
  at::Tensor SB = to_mn_major_scales(B_sf, N, scale_k);

  cutlass::KernelHardwareInfo hw_info;
  hw_info.device_id = A.device().index();
  hw_info.sm_count = xe_core_count(hw_info.device_id);

  cutlass::Status status;
  if (D.scalar_type() == at::kFloat) {
    status = run_mxfp4_scaled_gemm_dispatch<float>(A, B, SA, SB, alpha_ptr, D, hw_info, &queue);
  } else if (D.scalar_type() == at::kBFloat16) {
    status = run_mxfp4_scaled_gemm_dispatch<cutlass::bfloat16_t>(A, B, SA, SB, alpha_ptr, D, hw_info, &queue);
  } else {
    status = run_mxfp4_scaled_gemm_dispatch<cutlass::half_t>(A, B, SA, SB, alpha_ptr, D, hw_info, &queue);
  }

  TORCH_CHECK(
      status == cutlass::Status::kSuccess,
      "cutlass_scaled_fp4_mm failed with status: " + std::string(cutlassGetStatusString(status)));
}

#undef SYCL_INTEL_TARGET
