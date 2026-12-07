/**
 * Xe35-specific grouped GEMM dispatch.
 *
 * Shares the same CuTe-based kernel template as xe20 (bf16/moe_kernel.hpp)
 * but uses tile-selection heuristics tuned for the Xe3 architecture:
 * - 32 Xe cores (vs 64 on Xe2)
 * - Higher per-core throughput
 * - Different occupancy/wave-quantization tradeoffs
 */

#include <ATen/ATen.h>
#include <c10/xpu/XPUStream.h>
#include <torch/all.h>

#include <cute/tensor.hpp>

#include "../../../Utils.h"
#include "sgl_kernel_export.h"
// NOTE: uses a Xe3-dedicated copy of the bf16 kernel template (see
// kernels/moe/xe35/bf16/moe_kernel.hpp), not xe20's, because the two repos'
// Xe2 kernel headers have drifted; keeping Xe3 self-contained avoids
// perturbing the existing Xe2 (BMG) bf16 grouped GEMM.
#include "bf16/moe_kernel.hpp"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/group_array_problem_shape.hpp"

// Defined in src/sycl/xe35/moe_grouped_mm_prefill.cpp (a separate 512-GRF
// library). include/sgl_kernel_ops.h pulls in Python headers that clash with
// cute's printf macro, so the prototype is repeated here.
SGL_KERNEL_EXPORT bool moe_grouped_mm_prefill_xe35(
    torch::Tensor& output,
    const torch::Tensor& activations,
    const torch::Tensor& weights,
    const torch::Tensor& rows_per_expert,
    int64_t min_avg_rows,
    bool gate_up_interleaved,
    const std::optional<at::Tensor>& row_dest);

using namespace cute;
using namespace MoE;

// Average rows per expert from which the 256x256-tile prefill kernel replaces
// the persistent kernels for plain K-major GEMMs. Measured on CRI with the
// Muse-Spark TP4 shapes (E=256, GEMM1 N=2048 K=4096, GEMM2 N=4096 K=1024,
// random top-8 routing, flushed caches): the persistent kernels are faster
// up to 192 rows per expert, the prefill kernel from 384 (GEMM1 -26%, GEMM2
// -25% at 384; -22% / -26% at 1024); at 256 GEMM1 still favours the
// persistent kernel. Fused modes and N-major weights always use the prefill
// kernel, the persistent kernels have neither.
constexpr int64_t kPrefillMinAvgRowsPerExpert = 384;

using ElementAccumulator = float;

template <typename Tile, typename SGLayout, ActivationType ActType, bool FuseAct, bool WithBias>
void Xe20MoEGEMMLauncher(
    sycl::queue q,
    const void* activations,
    const void* weights,
    const void* scales,
    const void* bias,
    void* outputs,
    const int gemm_n,
    const int gemm_k,
    const int* num_rows_per_expert_device,
    const int num_experts,
    int* workspace,
    float gemm1_alpha,
    float gemm1_limit,
    int ld_b);

using Tile_8_64_32 = Shape<_8, _64, _32>;
using Tile_16_64_32 = Shape<_16, _64, _32>;
using Tile_32_64_32 = Shape<_32, _64, _32>;
using Tile_128_64_32 = Shape<_128, _64, _32>;
using Tile_128_128_32 = Shape<_128, _128, _32>;
using Tile_256_64_32 = Shape<_256, _64, _32>;
using Tile_256_256_32 = Shape<_256, _256, _32>;

using SG_1_4_1 = Layout<Shape<_1, _4, _1>, Stride<_4, _1, _0>>;
using SG_4_2_1 = Layout<Shape<_4, _2, _1>, Stride<_2, _1, _0>>;
using SG_8_2_1 = Layout<Shape<_8, _2, _1>, Stride<_2, _1, _0>>;
using SG_8_4_1 = Layout<Shape<_8, _4, _1>, Stride<_4, _1, _0>>;

#define DECLARE_XE20_MOE_EXTERN(Tile, SGLayout, ActType, FuseAct, WithBias)             \
  extern template void Xe20MoEGEMMLauncher<Tile, SGLayout, ActType, FuseAct, WithBias>( \
      sycl::queue,                                                                      \
      const void*,                                                                      \
      const void*,                                                                      \
      const void*,                                                                      \
      const void*,                                                                      \
      void*,                                                                            \
      const int,                                                                        \
      const int,                                                                        \
      const int*,                                                                       \
      const int,                                                                        \
      int*,                                                                             \
      float,                                                                            \
      float,                                                                            \
      int);

#define DECLARE_XE20_MOE_TILE_ALL_FUSES(Tile, SGLayout)                                \
  DECLARE_XE20_MOE_EXTERN(Tile, SGLayout, ActivationType::SILU, true, true)            \
  DECLARE_XE20_MOE_EXTERN(Tile, SGLayout, ActivationType::SILU, true, false)           \
  DECLARE_XE20_MOE_EXTERN(Tile, SGLayout, ActivationType::SILU, false, true)           \
  DECLARE_XE20_MOE_EXTERN(Tile, SGLayout, ActivationType::SILU, false, false)          \
  DECLARE_XE20_MOE_EXTERN(Tile, SGLayout, ActivationType::GELU, true, true)            \
  DECLARE_XE20_MOE_EXTERN(Tile, SGLayout, ActivationType::GELU, true, false)           \
  DECLARE_XE20_MOE_EXTERN(Tile, SGLayout, ActivationType::GELU, false, true)           \
  DECLARE_XE20_MOE_EXTERN(Tile, SGLayout, ActivationType::GELU, false, false)          \
  DECLARE_XE20_MOE_EXTERN(Tile, SGLayout, ActivationType::SWIGLU_GPT_OSS, true, true)  \
  DECLARE_XE20_MOE_EXTERN(Tile, SGLayout, ActivationType::SWIGLU_GPT_OSS, true, false) \
  DECLARE_XE20_MOE_EXTERN(Tile, SGLayout, ActivationType::SWIGLU_GPT_OSS, false, true) \
  DECLARE_XE20_MOE_EXTERN(Tile, SGLayout, ActivationType::SWIGLU_GPT_OSS, false, false)

#define DECLARE_XE20_MOE_TILE_FUSE(Tile, SGLayout, FuseAct)                              \
  DECLARE_XE20_MOE_EXTERN(Tile, SGLayout, ActivationType::SILU, FuseAct, true)           \
  DECLARE_XE20_MOE_EXTERN(Tile, SGLayout, ActivationType::SILU, FuseAct, false)          \
  DECLARE_XE20_MOE_EXTERN(Tile, SGLayout, ActivationType::GELU, FuseAct, true)           \
  DECLARE_XE20_MOE_EXTERN(Tile, SGLayout, ActivationType::GELU, FuseAct, false)          \
  DECLARE_XE20_MOE_EXTERN(Tile, SGLayout, ActivationType::SWIGLU_GPT_OSS, FuseAct, true) \
  DECLARE_XE20_MOE_EXTERN(Tile, SGLayout, ActivationType::SWIGLU_GPT_OSS, FuseAct, false)

DECLARE_XE20_MOE_TILE_ALL_FUSES(Tile_8_64_32, SG_1_4_1)
DECLARE_XE20_MOE_TILE_ALL_FUSES(Tile_16_64_32, SG_1_4_1)
DECLARE_XE20_MOE_TILE_ALL_FUSES(Tile_32_64_32, SG_1_4_1)
DECLARE_XE20_MOE_TILE_FUSE(Tile_128_64_32, SG_4_2_1, true)
DECLARE_XE20_MOE_TILE_FUSE(Tile_128_128_32, SG_4_2_1, false)
DECLARE_XE20_MOE_TILE_FUSE(Tile_256_64_32, SG_8_2_1, true)
DECLARE_XE20_MOE_TILE_FUSE(Tile_256_256_32, SG_8_4_1, false)

#undef DECLARE_XE20_MOE_TILE_FUSE
#undef DECLARE_XE20_MOE_TILE_ALL_FUSES
#undef DECLARE_XE20_MOE_EXTERN

#define LAUNCH_MOE(...)                       \
  Xe20MoEGEMMLauncher<__VA_ARGS__>(           \
      queue,                                  \
      activations.data_ptr(),                 \
      weights.data_ptr(),                     \
      nullptr,                                \
      bias_ptr,                               \
      output.data_ptr(),                      \
      gemm_n,                                 \
      gemm_k,                                 \
      total_rows_for_experts.data_ptr<int>(), \
      n_experts,                              \
      atomic_buffer.data_ptr<int>(),          \
      static_cast<float>(gemm1_alpha),        \
      static_cast<float>(gemm1_limit),        \
      ld_b)

#define DISPATCH_MOE_HELPER_BIAS(ActType, FuseAct, WithBias, ...) \
  do {                                                            \
    if (WithBias) {                                               \
      LAUNCH_MOE(__VA_ARGS__, ActType, FuseAct, true);            \
    } else {                                                      \
      LAUNCH_MOE(__VA_ARGS__, ActType, FuseAct, false);           \
    }                                                             \
  } while (0)

#define DISPATCH_MOE_HELPER_FUSE_ACT(ActType, FuseAct, WithBias, ...)  \
  do {                                                                 \
    if (FuseAct) {                                                     \
      DISPATCH_MOE_HELPER_BIAS(ActType, true, WithBias, __VA_ARGS__);  \
    } else {                                                           \
      DISPATCH_MOE_HELPER_BIAS(ActType, false, WithBias, __VA_ARGS__); \
    }                                                                  \
  } while (0)

#define DISPATCH_MOE_HELPER_ACT_TYPE(ActType, FuseAct, WithBias, ...)                                 \
  do {                                                                                                \
    switch (ActType) {                                                                                \
      case 0:                                                                                         \
        DISPATCH_MOE_HELPER_FUSE_ACT(ActivationType::SILU, FuseAct, WithBias, __VA_ARGS__);           \
        break;                                                                                        \
      case 1:                                                                                         \
        DISPATCH_MOE_HELPER_FUSE_ACT(ActivationType::GELU, FuseAct, WithBias, __VA_ARGS__);           \
        break;                                                                                        \
      case 2:                                                                                         \
        DISPATCH_MOE_HELPER_FUSE_ACT(ActivationType::SWIGLU_GPT_OSS, FuseAct, WithBias, __VA_ARGS__); \
        break;                                                                                        \
      case 3:                                                                                         \
        DISPATCH_MOE_HELPER_FUSE_ACT(ActivationType::RELU2, FuseAct, false, __VA_ARGS__);             \
        break;                                                                                        \
      default:                                                                                        \
        TORCH_CHECK(false, "Unsupported activation type");                                            \
    }                                                                                                 \
  } while (0)

#define DISPATCH_MOE(ActType, FuseAct, WithBias, ...) \
  DISPATCH_MOE_HELPER_ACT_TYPE(ActType, FuseAct, WithBias, __VA_ARGS__)

// Xe35-tuned tile selection.
// Xe3 has 32 wider cores (vs 64 on Xe2) with higher per-core throughput.
// Key differences from xe20 dispatch, validated on CRI device-clock:
//   - Unfused: 128x128 tile for avg_m 9..128 (xe20 uses smaller 16x64/32x64
//     tiles at low avg_m, but on xe35 the wider cores benefit from the larger
//     tile's better arithmetic intensity — measured +5% at avg_m=32).
//   - At avg_m >= 64 with moderate K (<=1024), prefer 256x256 for better
//     N-coverage (e.g. MoE down-projection N=2048, K=768).
//   - Fused paths unchanged from xe20 (128x64 / 256x64).
SGL_KERNEL_EXPORT void moe_grouped_mm_nt_xe35(
    torch::Tensor& output,
    const torch::Tensor& activations,
    const torch::Tensor& weights,
    const std::optional<at::Tensor>& bias,
    const torch::Tensor& total_rows_for_experts,
    const int64_t n_experts,
    const int64_t activation_type,
    bool fuse_act,
    double gemm1_alpha,
    double gemm1_limit,
    bool gate_up_interleaved,
    const std::optional<at::Tensor>& row_dest) {
  int total_m = activations.sizes()[0];
  int gemm_k = activations.sizes()[1];
  auto weights_shape = weights.sizes().vec();
  int gemm_n = weights.sizes()[1];
  TORCH_CHECK(n_experts > 0, "n_experts must be positive");
  int avg_m = total_m / n_experts;

  TORCH_CHECK(weights_shape.size() == 3, "weights must be 3D");
  TORCH_CHECK(weights_shape[0] == n_experts, "weights must have n_experts as the first dimension");
  TORCH_CHECK(weights_shape[1] == gemm_n, "weights must be gemm_n * gemm_k");
  TORCH_CHECK(
      weights_shape[0] == total_rows_for_experts.size(0),
      "rows_for_experts must have the same size as the first dimension of weights");
  TORCH_CHECK(
      row_dest.has_value() || output.sizes()[0] == total_m, "output must have the same number of rows as activations");
  bool is_fused_non_gated_relu2 = (fuse_act && activation_type == static_cast<int64_t>(ActivationType::RELU2));
  if (fuse_act && !is_fused_non_gated_relu2) {
    TORCH_CHECK(output.sizes()[1] == gemm_n / 2, "output must have half the number of columns as activations");
  } else {
    TORCH_CHECK(output.sizes()[1] == gemm_n, "output must have the same number of columns as activations");
  }
  TORCH_CHECK(n_experts % 8 == 0, "n_experts must be a multiple of 8 for the current implementation");
  if (bias.has_value()) {
    TORCH_CHECK(
        bias->scalar_type() == at::kFloat,
        "moe_grouped_mm_nt_xe35: bias must be float32 (at::kFloat) to match kernel expectations");
    TORCH_CHECK(
        activation_type != static_cast<int>(ActivationType::RELU2), "RELU2 activation only supports no bias as of now");
  }
  TORCH_CHECK(
      activations.scalar_type() == weights.scalar_type(), "activations and weights must have the same data type");
  TORCH_CHECK(
      activations.scalar_type() == at::ScalarType::BFloat16,
      "Only bfloat16 are supported in moe_grouped_mm_nt currently");
  if (bias.has_value()) {
    TORCH_CHECK(bias->dim() == 2, "bias must be 2D [n_experts, N]");
    TORCH_CHECK(bias->size(0) == n_experts && bias->size(1) == gemm_n, "bias shape mismatch with weight");
  }
  TORCH_CHECK(
      activation_type >= static_cast<int>(ActivationType::MIN) &&
          activation_type <= static_cast<int>(ActivationType::MAX),
      "Unsupported activation_type: ",
      activation_type,
      ". Supported values are 0 (silu), 1 (gelu), 2 (swiglu_gpt_oss), 3 (relu2)");

  // 256x256-tile prefill kernel: the fused modes, N-major weights (a packed
  // [E, K, N] bank viewed as [E, N, K]) and plain prefill row counts.
  const bool fused_mode = gate_up_interleaved || row_dest.has_value();
  const bool n_major = !weights.is_contiguous();
  if (fused_mode || n_major || (!fuse_act && !bias.has_value())) {
    if (fused_mode || n_major) {
      TORCH_CHECK(!bias.has_value(), "bias needs K-major weights and no gate_up_interleaved or row_dest");
      TORCH_CHECK(
          fuse_act == gate_up_interleaved && !(row_dest.has_value() && gate_up_interleaved),
          "fuse_act is only supported with gate_up_interleaved here, and row_dest excludes both");
      TORCH_CHECK(
          !fuse_act || activation_type == static_cast<int64_t>(ActivationType::SILU),
          "gate_up_interleaved needs activation_type 0 (silu)");
    }
    if (total_m == 0 && (fused_mode || n_major)) return;
    const bool done = moe_grouped_mm_prefill_xe35(
        output,
        activations,
        weights,
        total_rows_for_experts,
        fused_mode || n_major ? 0 : kPrefillMinAvgRowsPerExpert,
        gate_up_interleaved,
        row_dest);
    if (done) return;
    TORCH_CHECK(
        !fused_mode && !n_major,
        "moe_grouped_mm_nt_xe35: gate_up_interleaved, row_dest and N-major weights need a bf16 prefill-kernel shape "
        "(K and N multiples of 32, N a multiple of 64 for the fused modes)");
  }

  auto stream = at::xpu::getCurrentXPUStream();
  auto queue = stream.queue();
  at::Tensor atomic_buffer = at::empty({static_cast<long>(1)}, activations.options().dtype(at::kInt));
  bool with_bias = bias.has_value();
  void* bias_ptr = with_bias ? bias->data_ptr() : nullptr;
  bool small_weight = (int64_t)gemm_k * gemm_n <= MOE_GROUPED_GEMM_SMALL_WEIGHT_THRESHOLD;
  int ld_b = static_cast<int>(weights.stride(1));

  bool narrow_k = gemm_k <= 256;
  bool narrow_n_fused = fuse_act && (gemm_n <= 512);

  if (avg_m <= 8) {
    DISPATCH_MOE(
        activation_type, fuse_act, with_bias, Shape<_8, _64, _32>, Layout<Shape<_1, _4, _1>, Stride<_4, _1, _0>>);
  } else if (avg_m <= 128 && small_weight) {
    if (fuse_act) {
      DISPATCH_MOE(
          activation_type, true, with_bias, Shape<_128, _64, _32>, Layout<Shape<_4, _2, _1>, Stride<_2, _1, _0>>);
    } else if (avg_m >= 64 && gemm_k <= 1024) {
      DISPATCH_MOE(
          activation_type, false, with_bias, Shape<_256, _256, _32>, Layout<Shape<_8, _4, _1>, Stride<_4, _1, _0>>);
    } else {
      DISPATCH_MOE(
          activation_type, false, with_bias, Shape<_128, _128, _32>, Layout<Shape<_4, _2, _1>, Stride<_2, _1, _0>>);
    }
  } else if (narrow_k) {
    if (fuse_act) {
      DISPATCH_MOE(
          activation_type, true, with_bias, Shape<_128, _64, _32>, Layout<Shape<_4, _2, _1>, Stride<_2, _1, _0>>);
    } else {
      DISPATCH_MOE(
          activation_type, false, with_bias, Shape<_128, _128, _32>, Layout<Shape<_4, _2, _1>, Stride<_2, _1, _0>>);
    }
  } else if (narrow_n_fused) {
    DISPATCH_MOE(
        activation_type, true, with_bias, Shape<_128, _64, _32>, Layout<Shape<_4, _2, _1>, Stride<_2, _1, _0>>);
  } else {
    if (fuse_act) {
      DISPATCH_MOE(
          activation_type, true, with_bias, Shape<_256, _64, _32>, Layout<Shape<_8, _2, _1>, Stride<_2, _1, _0>>);
    } else {
      DISPATCH_MOE(
          activation_type, false, with_bias, Shape<_256, _256, _32>, Layout<Shape<_8, _4, _1>, Stride<_4, _1, _0>>);
    }
  }
}

#undef DISPATCH_MOE
#undef DISPATCH_MOE_HELPER_ACT_TYPE
#undef DISPATCH_MOE_HELPER_FUSE_ACT
#undef DISPATCH_MOE_HELPER_BIAS
#undef LAUNCH_MOE
