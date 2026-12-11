#undef SYCL_INTEL_TARGET
#define SYCL_INTEL_TARGET 20

#include <ATen/ATen.h>
#include <c10/xpu/XPUStream.h>
#include <torch/all.h>

#include <cute/tensor.hpp>
#include <limits>

#include "SGLKernelPerf.h"
#include "Utils.h"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/group_array_problem_shape.hpp"
#include "kernels/moe/xe20/w8a16/moe_kernel.hpp"
#include "sgl_kernel_export.h"
#ifdef USE_MOE_JIT
#include "jit/moe_jit.h"
#endif

using namespace cute;

template <typename Tile, typename SGLayout>
__attribute__((visibility("default"))) void Xe20MoEGEMMW8A16Launcher(
    sycl::queue q,
    const void* activations,
    const void* weights,
    const void* weight_scales,
    const void* bias,
    void* outputs,
    const int gemm_n,
    const int gemm_k,
    const int* num_rows_per_expert_device,
    const int num_experts,
    int* workspace,
    int ld_b,
    int64_t expert_stride_b,
    int64_t expert_stride_s,
    int64_t scale_n_stride,
    int64_t scale_k_stride,
    int scale_mode,
    bool static_scheduler);

using ScaleMode = moe_w8a16::ScaleMode;

using Tile_16_64_32 = Shape<_16, _64, _32>;
using Tile_32_64_32 = Shape<_32, _64, _32>;
using Tile_64_128_32 = Shape<_64, _128, _32>;
using Tile_128_128_32 = Shape<_128, _128, _32>;

using SG_1_4_1 = Layout<Shape<_1, _4, _1>, Stride<_4, _1, _0>>;
using SG_2_4_1 = Layout<Shape<_2, _4, _1>, Stride<_4, _1, _0>>;
using SG_4_4_1 = Layout<Shape<_4, _4, _1>, Stride<_4, _1, _0>>;

#define DECLARE_XE20_MOE_W8A16_EXTERN(Tile, SGLayout)            \
  extern template void Xe20MoEGEMMW8A16Launcher<Tile, SGLayout>( \
      sycl::queue,                                               \
      const void*,                                               \
      const void*,                                               \
      const void*,                                               \
      const void*,                                               \
      void*,                                                     \
      const int,                                                 \
      const int,                                                 \
      const int*,                                                \
      const int,                                                 \
      int*,                                                      \
      int,                                                       \
      int64_t,                                                   \
      int64_t,                                                   \
      int64_t,                                                   \
      int64_t,                                                   \
      int,                                                       \
      bool);

DECLARE_XE20_MOE_W8A16_EXTERN(Tile_16_64_32, SG_1_4_1)
DECLARE_XE20_MOE_W8A16_EXTERN(Tile_32_64_32, SG_1_4_1)
DECLARE_XE20_MOE_W8A16_EXTERN(Tile_64_128_32, SG_2_4_1)
DECLARE_XE20_MOE_W8A16_EXTERN(Tile_128_128_32, SG_4_4_1)

#undef DECLARE_XE20_MOE_W8A16_EXTERN

#define LAUNCH_MOE_W8A16(Tile, SGLayout)      \
  Xe20MoEGEMMW8A16Launcher<Tile, SGLayout>(   \
      queue,                                  \
      activations.data_ptr(),                 \
      weights_b.data_ptr(),                   \
      weight_scales.data_ptr(),               \
      bias_ptr,                               \
      output.data_ptr(),                      \
      gemm_n,                                 \
      gemm_k,                                 \
      total_rows_for_experts.data_ptr<int>(), \
      static_cast<int>(n_experts),            \
      atomic_ptr,                             \
      ld_b,                                   \
      expert_stride_b,                        \
      expert_stride_s,                        \
      scale_n_stride,                         \
      scale_k_stride,                         \
      scale_mode,                             \
      static_scheduler)

SGL_KERNEL_EXPORT void moe_grouped_mm_nt_xe20_w8a16(
    torch::Tensor& output,
    const torch::Tensor& activations,
    const torch::Tensor& weights,
    const torch::Tensor& weight_scales,
    const std::optional<at::Tensor>& bias,
    const torch::Tensor& total_rows_for_experts,
    const int64_t n_experts) {
  CHECK_INPUT(2, at::ScalarType::BFloat16, output);
  CHECK_INPUT(2, at::ScalarType::BFloat16, activations);
  TORCH_CHECK(weights.device().is_xpu(), "weights must be an XPU tensor");
  TORCH_CHECK(weights.dim() == 3, "W8A16 weights must be 3D");
  TORCH_CHECK(weights.scalar_type() == at::ScalarType::Float8_e4m3fn, "W8A16 weights must be float8_e4m3fn");

  CHECK_DEVICE(weight_scales);
  CHECK_INPUT(1, at::ScalarType::Int, total_rows_for_experts);
  TORCH_CHECK(output.device() == activations.device(), "output must be on the same device as activations");
  TORCH_CHECK(weights.device() == activations.device(), "weights must be on the same device as activations");
  TORCH_CHECK(
      weight_scales.device() == activations.device(), "weight_scales must be on the same device as activations");
  TORCH_CHECK(
      total_rows_for_experts.device() == activations.device(),
      "total_rows_for_experts must be on the same device as activations");
  if (bias.has_value()) {
    const auto& bias_tensor = *bias;
    CHECK_INPUT(2, at::kFloat, bias_tensor);
    TORCH_CHECK(bias_tensor.device() == activations.device(), "bias must be on the same device as activations");
  }

  TORCH_CHECK(n_experts > 0, "n_experts must be positive");
  CHECK_SHAPE(total_rows_for_experts, n_experts);

  TORCH_CHECK(
      activations.size(0) <= std::numeric_limits<int32_t>::max() &&
          activations.size(1) <= std::numeric_limits<int32_t>::max() &&
          output.size(1) <= std::numeric_limits<int32_t>::max(),
      "W8A16 M, N, and K must fit in int32");
  const int total_m = static_cast<int>(activations.size(0));
  const int gemm_k = static_cast<int>(activations.size(1));
  const int gemm_n = static_cast<int>(output.size(1));
  TORCH_CHECK(output.size(0) == total_m, "output rows must equal M_total");
  TORCH_CHECK(weights.size(0) == n_experts, "weights expert dimension mismatch");
  TORCH_CHECK(weight_scales.size(0) == n_experts, "weight scales expert dimension mismatch");
  TORCH_CHECK(gemm_n > 0 && gemm_k > 0, "W8A16 requires positive N and K, got N=", gemm_n, ", K=", gemm_k);
  TORCH_CHECK(gemm_n % 64 == 0 && gemm_k % 32 == 0, "W8A16 requires N divisible by 64 and K divisible by 32");

  // Resolve Layout B:
  //   1) Preferred N-major view `[E, N, K]` with `stride(1) == 1` (zero-copy).
  //   2) Non-square physical `[E, K, N]` with `stride(2) == 1` (zero-copy view).
  //   3) Legacy K-major `[E, N, K]` with `stride(2) == 1` (converted on stream).
  at::Tensor weights_b;
  if (weights.size(1) == gemm_n && weights.size(2) == gemm_k && weights.stride(1) == 1 && weights.stride(2) >= gemm_n &&
      (n_experts == 1 || weights.stride(0) >= static_cast<int64_t>(gemm_k) * weights.stride(2))) {
    weights_b = weights;
  } else if (
      gemm_n != gemm_k && weights.size(1) == gemm_k && weights.size(2) == gemm_n && weights.stride(2) == 1 &&
      weights.stride(1) >= gemm_n &&
      (n_experts == 1 || weights.stride(0) >= static_cast<int64_t>(gemm_k) * weights.stride(1))) {
    weights_b = weights.transpose(1, 2);
  } else {
    TORCH_CHECK(
        weights.size(1) == gemm_n && weights.size(2) == gemm_k && weights.stride(2) == 1,
        "W8A16 weights shape/stride mismatch: expected [E=",
        n_experts,
        ", N=",
        gemm_n,
        ", K=",
        gemm_k,
        "] with unit N-stride or unit K-stride, got shape ",
        weights.sizes(),
        " and stride ",
        weights.strides());
    weights_b = weights.transpose(1, 2).contiguous().transpose(1, 2);
  }

  const int64_t ld_b_64 = weights_b.stride(2);
  const int64_t expert_stride_b = weights_b.stride(0);
  // 2D block-load surface pitch / CuTe Stride<_1, int32_t> requires per-expert byte extent <= INT32_MAX (SO-5).
  TORCH_CHECK(
      ld_b_64 * gemm_k <= std::numeric_limits<int32_t>::max(),
      "W8A16 per-expert weight extent exceeds int32 2D block-load surface limit");
  const int ld_b = static_cast<int>(ld_b_64);
  const uintptr_t weights_base_addr = reinterpret_cast<uintptr_t>(weights_b.data_ptr());
  TORCH_CHECK(
      (weights_base_addr % 64) == 0 && (ld_b % 16) == 0 && (n_experts == 1 || (expert_stride_b % 64) == 0),
      "W8A16 Layout-B requires 64-byte base alignment, 16-byte pitch alignment (ld_b % 16 == 0), and "
      "64-byte expert base alignment (expert_stride_b % 64 == 0), got base_mod_64=",
      (weights_base_addr % 64),
      ", ld_b=",
      ld_b,
      ", expert_stride_b=",
      expert_stride_b);

  const bool is_mxfp8 =
      (weight_scales.scalar_type() == at::ScalarType::Byte ||
       weight_scales.scalar_type() == at::ScalarType::Float8_e8m0fnu);
  int scale_mode = static_cast<int>(ScaleMode::ScalarSingle);

  if (is_mxfp8) {
    CHECK_DIM(3, weight_scales);
    TORCH_CHECK(weight_scales.size(1) == gemm_n, "MXFP8 scale N dimension must equal N");
    TORCH_CHECK(gemm_k % 32 == 0 && weight_scales.size(2) == gemm_k / 32, "MXFP8 scale K dimension must be K/32");
    scale_mode = static_cast<int>(ScaleMode::BlockMXFP8);
  } else {
    TORCH_CHECK(weight_scales.scalar_type() == at::kFloat, "W8A16 non-MXFP8 weight_scales must be float32");
    if (weight_scales.dim() == 1) {
      scale_mode = static_cast<int>(ScaleMode::ScalarSingle);
    } else if (weight_scales.dim() == 2) {
      if (weight_scales.size(1) == 1) {
        scale_mode = static_cast<int>(ScaleMode::ScalarSingle);
      } else if (weight_scales.size(1) == 2) {
        scale_mode = static_cast<int>(ScaleMode::ScalarGateUp);
      } else {
        TORCH_CHECK(false, "W8A16 2D weight_scales second dim must be 1 or 2, got ", weight_scales.size(1));
      }
    } else if (weight_scales.dim() == 3) {
      const int64_t expected_n = (gemm_n + 127) / 128;
      TORCH_CHECK(
          gemm_k % 128 == 0 && weight_scales.size(1) == expected_n && weight_scales.size(2) == gemm_k / 128,
          "W8A16 3D FP8 block scales must have shape [E, ceil(N/128), K/128] with K divisible by 128, got ",
          weight_scales.sizes());
      scale_mode = static_cast<int>(ScaleMode::BlockFP32);
    } else {
      TORCH_CHECK(false, "W8A16 weight_scales must be 1D, 2D, or 3D");
    }
  }

  int64_t expert_stride_s = 1;
  int64_t scale_n_stride = 1;
  int64_t scale_k_stride = 1;
  if (weight_scales.dim() <= 2) {
    TORCH_CHECK(weight_scales.is_contiguous(), "W8A16 1D/2D weight_scales must be contiguous");
    expert_stride_s = weight_scales.stride(0);
  } else if (weight_scales.is_contiguous()) {
    expert_stride_s = weight_scales.stride(0);
    scale_n_stride = weight_scales.stride(1);
    scale_k_stride = weight_scales.stride(2);
  } else {
    TORCH_CHECK(
        weight_scales.stride(1) == 1 && weight_scales.stride(2) >= weight_scales.size(1) &&
            (n_experts == 1 || weight_scales.stride(0) >= weight_scales.size(2) * weight_scales.stride(2)),
        "W8A16 3D weight_scales must be K-major contiguous or N-major (stride(1) == 1), got shape ",
        weight_scales.sizes(),
        " and stride ",
        weight_scales.strides());
    expert_stride_s = weight_scales.stride(0);
    scale_n_stride = 1;
    scale_k_stride = weight_scales.stride(2);
  }

  if (bias.has_value()) {
    TORCH_CHECK(bias->size(0) == n_experts && bias->size(1) == gemm_n, "bias shape must be [E, N]");
  }
  if (total_m == 0) {
    return;
  }

  const int avg_m = static_cast<int>(total_m / n_experts);
  const bool weight_scale_blocked = moe_w8a16::is_block_scale_mode(scale_mode);
  const int64_t total_weight_bytes = static_cast<int64_t>(n_experts) * gemm_n * gemm_k;
  // Each active expert occupies at least one M-tile; upper-bound active experts by
  // min(total_m, n_experts) so decode (total_m <= n_experts) does not undercount tiles
  // by up to a factor of E and mis-select static scheduling on large-footprint decode.
  const int64_t est_m_tiles =
      std::max(std::min<int64_t>(total_m, n_experts), static_cast<int64_t>((total_m + 15) / 16));
  const int64_t est_tiles = est_m_tiles * ((gemm_n + 63) / 64);
  // Static round-robin scheduling avoids memset + atomic setup on single-wave
  // decode (est_tiles <= 256), short-K decode (gemm_k <= 128), and tiny matrices,
  // whereas dynamic work-stealing packs workgroups onto active experts when
  // multi-wave decode exceeds DTLB reach.
  const bool static_scheduler =
      (!weight_scale_blocked && gemm_k <= 128) ||
      (total_m <= n_experts && (gemm_k <= 128 || est_tiles <= 256 || total_weight_bytes <= (4LL << 20)));

  auto stream = at::xpu::getCurrentXPUStream();
  auto queue = stream.queue();
  at::Tensor atomic_buffer;
  int* atomic_ptr = nullptr;
  if (!static_scheduler) {
    atomic_buffer = at::zeros({1}, activations.options().dtype(at::kInt));
    atomic_ptr = atomic_buffer.data_ptr<int>();
  }
  void* bias_ptr = bias.has_value() ? bias->data_ptr() : nullptr;

#if defined(CUTLASS_SYCL_PROFILING_ENABLED)
  const double flops = 2.0 * static_cast<double>(total_m) * static_cast<double>(gemm_n) * static_cast<double>(gemm_k);
  const double a_bytes =
      static_cast<double>(total_m) * static_cast<double>(gemm_k) * static_cast<double>(activations.element_size());
  const double w_bytes = static_cast<double>(n_experts) * static_cast<double>(gemm_n) * static_cast<double>(gemm_k) *
                         static_cast<double>(weights_b.element_size());
  const double out_bytes =
      static_cast<double>(total_m) * static_cast<double>(gemm_n) * static_cast<double>(output.element_size());
  const double bytes = a_bytes + w_bytes + out_bytes;
  SGL_KERNEL_PERF_SCOPE("moe_grouped_mm_nt_xe20_w8a16", queue, bytes, flops);
#endif

#ifdef USE_MOE_JIT
  std::string jit_err;
  TORCH_CHECK(
      sgl::moe_jit::w8a16_grouped_gemm_launch(
          avg_m,
          scale_mode,
          &queue,
          activations.data_ptr(),
          weights_b.data_ptr(),
          weight_scales.data_ptr(),
          bias_ptr,
          output.data_ptr(),
          gemm_n,
          gemm_k,
          total_rows_for_experts.data_ptr<int>(),
          static_cast<int>(n_experts),
          atomic_ptr,
          ld_b,
          expert_stride_b,
          expert_stride_s,
          scale_n_stride,
          scale_k_stride,
          static_scheduler,
          jit_arch_code(),
          &jit_err),
      jit_err);
#else
  const int tile_id = moe_w8a16::w8a16_select_tile(avg_m, gemm_n);
  switch (tile_id) {
    case 0:
      LAUNCH_MOE_W8A16(Tile_16_64_32, SG_1_4_1);
      break;
    case 1:
      LAUNCH_MOE_W8A16(Tile_32_64_32, SG_1_4_1);
      break;
    case 2:
      LAUNCH_MOE_W8A16(Tile_64_128_32, SG_2_4_1);
      break;
    default:
      LAUNCH_MOE_W8A16(Tile_128_128_32, SG_4_4_1);
      break;
  }
#endif
}

#undef LAUNCH_MOE_W8A16

#undef SYCL_INTEL_TARGET
