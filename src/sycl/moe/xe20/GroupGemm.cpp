#undef SYCL_INTEL_TARGET
#define SYCL_INTEL_TARGET 20

#include <ATen/ATen.h>
#include <c10/xpu/XPUStream.h>
#include <torch/all.h>

#include <cute/tensor.hpp>
#include <limits>

#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/group_array_problem_shape.hpp"
#include "sycl/Utils.h"
#include "sycl/moe/xe20/bf16/grouped_gemm_dispatch.h"
#include "sycl/moe/xe20/bf16/moe_kernel.hpp"
#ifdef USE_MOE_JIT
#include "jit/moe_jit.h"
#endif
#include "sgl_kernel_export.h"
#include "sycl/SGLKernelPerf.h"

using namespace cute;
using namespace MoE;

using ElementAccumulator = float;  // <- data type of accumulator

// Defined (explicitly instantiated) in the GroupGemmXe20_inst_* libraries. The
// dispatcher is built with -fvisibility=hidden, so mark the declaration default
// so this cross-library reference stays dynamically resolvable.
template <typename Tile, typename SGLayout, ActivationType ActType, bool FuseAct, bool WithBias>
__attribute__((visibility("default"))) void Xe20MoEGEMMLauncher(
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
    int ld_b,
    int64_t expert_stride_b);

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
      int,                                                                              \
      int64_t);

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
      weights_b.data_ptr(),                   \
      nullptr,                                \
      bias_ptr,                               \
      output.data_ptr(),                      \
      gemm_n,                                 \
      gemm_k,                                 \
      total_rows_for_experts.data_ptr<int>(), \
      static_cast<int>(n_experts),            \
      atomic_buffer.data_ptr<int>(),          \
      static_cast<float>(gemm1_alpha),        \
      static_cast<float>(gemm1_limit),        \
      ld_b,                                   \
      expert_stride_b)

#define DISPATCH_MOE_HELPER_BIAS(ActType, FuseAct, WithBias, ...) \
  do {                                                            \
    if (WithBias) {                                               \
      LAUNCH_MOE(__VA_ARGS__, ActType, FuseAct, true);            \
    } else {                                                      \
      LAUNCH_MOE(__VA_ARGS__, ActType, FuseAct, false);           \
    }                                                             \
  } while (0)

// Dispatch on activation type with a compile-time fuse literal. The caller picks
// the fuse value -- pinned by the tile's fuse policy, or the runtime flag for
// kEither tiles -- so only reachable (act, fuse, bias) launchers are
// instantiated and the single-variant large tiles never emit a dead fuse branch
// (which would reference an undefined Xe20MoEGEMMLauncher symbol).
#define DISPATCH_MOE_ACT(ActType, FuseLit, WithBias, ...)                                         \
  do {                                                                                            \
    switch (ActType) {                                                                            \
      case 0:                                                                                     \
        DISPATCH_MOE_HELPER_BIAS(ActivationType::SILU, FuseLit, WithBias, __VA_ARGS__);           \
        break;                                                                                    \
      case 1:                                                                                     \
        DISPATCH_MOE_HELPER_BIAS(ActivationType::GELU, FuseLit, WithBias, __VA_ARGS__);           \
        break;                                                                                    \
      case 2:                                                                                     \
        DISPATCH_MOE_HELPER_BIAS(ActivationType::SWIGLU_GPT_OSS, FuseLit, WithBias, __VA_ARGS__); \
        break;                                                                                    \
      case 3:                                                                                     \
        DISPATCH_MOE_HELPER_BIAS(ActivationType::RELU2, FuseLit, false, __VA_ARGS__);             \
        break;                                                                                    \
      default:                                                                                    \
        TORCH_CHECK(false, "Unsupported activation type");                                        \
    }                                                                                             \
  } while (0)

SGL_KERNEL_EXPORT void moe_grouped_mm_nt_xe20(
    torch::Tensor& output,
    const torch::Tensor& activations,
    const torch::Tensor& weights,
    const std::optional<at::Tensor>& bias,
    const torch::Tensor& total_rows_for_experts,
    const int64_t n_experts,
    const int64_t activation_type,  // 0=silu, 1=gelu, 2=swiglu_gpt_oss, 3=relu2
    bool fuse_act,
    double gemm1_alpha,
    double gemm1_limit) {
  TORCH_CHECK(n_experts > 0, "n_experts must be positive");
  CHECK_INPUT(2, at::ScalarType::BFloat16, activations);
  CHECK_INPUT(2, at::ScalarType::BFloat16, output);
  CHECK_DEVICE(weights);
  CHECK_DIM(3, weights);
  CHECK_DTYPE(at::ScalarType::BFloat16, weights);
  CHECK_INPUT(1, at::ScalarType::Int, total_rows_for_experts);
  TORCH_CHECK(
      output.device() == activations.device() && weights.device() == activations.device() &&
          total_rows_for_experts.device() == activations.device(),
      "moe_grouped_mm_nt_xe20 tensors must be on the same XPU device");
  TORCH_CHECK(weights.size(0) == n_experts, "weights must have n_experts as the first dimension");
  TORCH_CHECK(
      n_experts == total_rows_for_experts.size(0),
      "rows_for_experts must have the same size as the first dimension of weights");

  const bool is_fused_non_gated_relu2 = (fuse_act && activation_type == static_cast<int64_t>(ActivationType::RELU2));
  const bool is_fused_gpt_oss = (fuse_act && activation_type == static_cast<int64_t>(ActivationType::SWIGLU_GPT_OSS));
  TORCH_CHECK(
      activations.size(0) <= std::numeric_limits<int32_t>::max() &&
          activations.size(1) <= std::numeric_limits<int32_t>::max() &&
          output.size(1) <= std::numeric_limits<int32_t>::max() / (fuse_act && !is_fused_non_gated_relu2 ? 2 : 1),
      "BF16 grouped GEMM M, N, and K must fit in int32");
  const int total_m = static_cast<int>(activations.size(0));
  const int gemm_k = static_cast<int>(activations.size(1));
  TORCH_CHECK(output.size(0) == total_m, "output must have the same number of rows as activations");

  const int gemm_n =
      (fuse_act && !is_fused_non_gated_relu2) ? static_cast<int>(output.size(1) * 2) : static_cast<int>(output.size(1));
  TORCH_CHECK(gemm_n > 0 && gemm_k > 0, "BF16 grouped GEMM requires positive N and K, got N=", gemm_n, ", K=", gemm_k);
  const int avg_m = static_cast<int>(total_m / n_experts);

  at::Tensor weights_b;
  if (weights.size(1) == gemm_n && weights.size(2) == gemm_k && weights.stride(1) == 1 && weights.stride(2) >= gemm_n &&
      (n_experts == 1 || weights.stride(0) >= static_cast<int64_t>(gemm_k) * weights.stride(2))) {
    weights_b = weights;
  } else if (
      !is_fused_gpt_oss && gemm_n != gemm_k && weights.size(1) == gemm_k && weights.size(2) == gemm_n &&
      weights.stride(2) == 1 && weights.stride(1) >= gemm_n &&
      (n_experts == 1 || weights.stride(0) >= static_cast<int64_t>(gemm_k) * weights.stride(1))) {
    weights_b = weights.transpose(1, 2);
  } else {
    TORCH_CHECK(
        weights.size(1) == gemm_n && weights.size(2) == gemm_k && weights.stride(2) == 1,
        "weights shape/stride mismatch: expected [E=",
        n_experts,
        ", N=",
        gemm_n,
        ", K=",
        gemm_k,
        "] with unit N-stride or unit K-stride, got shape ",
        weights.sizes(),
        " and stride ",
        weights.strides());
    const int64_t padded_ld_b = ((static_cast<int64_t>(gemm_n) + 7) / 8) * 8;
    const int64_t padded_expert_stride = (((padded_ld_b * gemm_k) + 31) / 32) * 32;
    const int64_t total_elems = (n_experts - 1) * padded_expert_stride + padded_ld_b * gemm_k;
    at::Tensor buf = (padded_ld_b == gemm_n && padded_expert_stride == static_cast<int64_t>(gemm_n) * gemm_k)
                         ? at::empty({total_elems}, weights.options())
                         : at::zeros({total_elems}, weights.options());
    weights_b = buf.as_strided({n_experts, gemm_n, gemm_k}, {padded_expert_stride, 1, padded_ld_b});
    if (is_fused_gpt_oss) {
      const int half_n = gemm_n / 2;
      weights_b.slice(1, 0, half_n).copy_(weights.slice(1, 0, gemm_n, 2));
      weights_b.slice(1, half_n, gemm_n).copy_(weights.slice(1, 1, gemm_n, 2));
    } else {
      weights_b.copy_(weights);
    }
  }

  if (bias.has_value()) {
    const auto& bias_tensor = *bias;
    CHECK_INPUT(2, at::kFloat, bias_tensor);
    TORCH_CHECK(
        bias_tensor.device() == activations.device(),
        "moe_grouped_mm_nt_xe20: bias must be on the same XPU device as activations");
    TORCH_CHECK(bias_tensor.size(0) == n_experts && bias_tensor.size(1) == gemm_n, "bias shape mismatch with weight");
    TORCH_CHECK(
        activation_type != static_cast<int>(ActivationType::RELU2), "RELU2 activation only supports no bias as of now");
  }
  TORCH_CHECK(
      activation_type >= static_cast<int>(ActivationType::MIN) &&
          activation_type <= static_cast<int>(ActivationType::MAX),
      "Unsupported activation_type: ",
      activation_type,
      ". Supported values are 0 (silu), 1 (gelu), 2 (swiglu_gpt_oss), 3 (relu2)");
  if (total_m == 0) {
    return;
  }

  if (fuse_act && !is_fused_non_gated_relu2 && (gemm_n % 64 != 0)) {
    // Fallback to unfused GEMM1 + standalone activation when gemm_n % 64 != 0,
    // where fused B1 base pointer (ptr_B + gemm_n / 2) would not satisfy the
    // 64-byte base alignment required by 2D block load.
    // Canonical SWIGLU_GPT_OSS contract (matching fused make_Bias_tensors stride 2):
    // Layout-B weights hold block-split [gate, up] columns while bias remains
    // checkpoint-interleaved [gate0, up0, gate1, up1, ...].
    at::Tensor intermediate = at::empty({total_m, gemm_n}, activations.options());
    std::optional<at::Tensor> unfused_bias = bias;
    if (bias.has_value() && is_fused_gpt_oss) {
      unfused_bias = at::cat({bias->slice(1, 0, gemm_n, 2), bias->slice(1, 1, gemm_n, 2)}, /*dim=*/1).contiguous();
    }
    moe_grouped_mm_nt_xe20(
        intermediate,
        activations,
        weights_b,
        unfused_bias,
        total_rows_for_experts,
        n_experts,
        activation_type,
        /*fuse_act=*/false,
        gemm1_alpha,
        gemm1_limit);
    if (is_fused_gpt_oss) {
      at::Tensor gpt_in =
          at::stack({intermediate.slice(1, 0, gemm_n / 2), intermediate.slice(1, gemm_n / 2, gemm_n)}, /*dim=*/2)
              .flatten(1);
      static auto op = c10::Dispatcher::singleton()
                           .findSchemaOrThrow("sgl_kernel::swiglu_gpt_oss_sigmoid_alpha", "")
                           .typed<at::Tensor(at::Tensor, double, double)>();
      at::Tensor act_out = op.call(gpt_in, gemm1_alpha, gemm1_limit);
      output.copy_(act_out);
    } else if (activation_type == static_cast<int64_t>(ActivationType::SILU)) {
      static auto op = c10::Dispatcher::singleton()
                           .findSchemaOrThrow("sgl_kernel::silu_and_mul", "")
                           .typed<void(at::Tensor&, at::Tensor&)>();
      op.call(output, intermediate);
    } else {
      static auto op = c10::Dispatcher::singleton()
                           .findSchemaOrThrow("sgl_kernel::gelu_tanh_and_mul", "")
                           .typed<void(at::Tensor&, at::Tensor&)>();
      op.call(output, intermediate);
    }
    return;
  }

  auto stream = at::xpu::getCurrentXPUStream();
  auto queue = stream.queue();
  at::Tensor atomic_buffer = at::empty({static_cast<long>(1)}, activations.options().dtype(at::kInt));
  bool with_bias = bias.has_value();
  void* bias_ptr = with_bias ? bias->data_ptr() : nullptr;
  const int64_t ld_b_64 = weights_b.stride(2);
  const int64_t expert_stride_b = weights_b.stride(0);
  // 2D block-load surface pitch / CuTe Stride<_1, int32_t> requires per-expert byte extent <= INT32_MAX (SO-5).
  TORCH_CHECK(
      ld_b_64 * gemm_k * static_cast<int64_t>(weights_b.element_size()) <= std::numeric_limits<int32_t>::max(),
      "BF16 per-expert weight extent exceeds int32 2D block-load surface limit");
  const int ld_b = static_cast<int>(ld_b_64);
  const uintptr_t weights_base_addr = reinterpret_cast<uintptr_t>(weights_b.data_ptr());
  const int64_t elem_bytes = static_cast<int64_t>(weights_b.element_size());
  TORCH_CHECK(
      (gemm_k * elem_bytes) % 16 == 0 && (gemm_n * elem_bytes) % 16 == 0,
      "BF16 grouped GEMM 2D block load/store requires N and K to be 16-byte aligned (multiples of 8 BF16 elements), "
      "got N=",
      gemm_n,
      ", K=",
      gemm_k);
  TORCH_CHECK(
      (weights_base_addr % 64) == 0 && (ld_b * elem_bytes) % 16 == 0 &&
          (n_experts == 1 || (expert_stride_b * elem_bytes) % 64 == 0),
      "BF16 Layout-B requires 64-byte base alignment, 16-byte pitch alignment, and 64-byte expert base alignment, got "
      "base_mod_64=",
      (weights_base_addr % 64),
      ", ld_b=",
      ld_b,
      ", expert_stride_b=",
      expert_stride_b);

#if defined(CUTLASS_SYCL_PROFILING_ENABLED)
  // Grouped GEMM: sum over experts of (m_e, K) @ (K, N). Total M rows summed as total_m.
  const double M = static_cast<double>(total_m);
  const double N = static_cast<double>(gemm_n);
  const double K = static_cast<double>(gemm_k);
  const double flops = 2.0 * M * N * K;
  const double bytes = static_cast<double>(activations.numel()) * static_cast<double>(activations.element_size()) +
                       static_cast<double>(weights_b.numel()) * static_cast<double>(weights_b.element_size()) +
                       static_cast<double>(output.numel()) * static_cast<double>(output.element_size());
  SGL_KERNEL_PERF_SCOPE("moe_grouped_mm_nt_xe20", queue, bytes, flops);
#endif

#ifdef USE_MOE_JIT
  {
    std::string jit_err;
    TORCH_CHECK(
        sgl::moe_jit::grouped_gemm_launch(
            avg_m,
            static_cast<int>(activation_type),
            fuse_act,
            with_bias,
            &queue,
            activations.data_ptr(),
            weights_b.data_ptr(),
            /*scales=*/nullptr,
            bias_ptr,
            output.data_ptr(),
            gemm_n,
            gemm_k,
            total_rows_for_experts.data_ptr<int>(),
            static_cast<int>(n_experts),
            atomic_buffer.data_ptr<int>(),
            static_cast<float>(gemm1_alpha),
            static_cast<float>(gemm1_limit),
            ld_b,
            expert_stride_b,
            jit_arch_code(),
            &jit_err),
        jit_err);
  }
#else
  // Tile selection AND the per-tile fuse reachability are shared with the
  // runtime-JIT path via grouped_gemm_dispatch.h. A per-tile template lambda
  // lets `if constexpr` genuinely discard the unreachable branch: tiles whose
  // fuse_act is fixed by the selector (grouped_gemm_tile_fuse_policy != kEither)
  // instantiate only that fuse variant, so the compiler never references the
  // uninstantiated (undefined) opposite variant of the large tiles; kEither
  // tiles keep the runtime split. (A non-template `if constexpr` would still
  // compile the discarded branch and reintroduce the undefined symbol.)
  auto dispatch_tile = [&]<int TileId, typename Tile, typename SGLayout>() {
    constexpr auto kPolicy = sgl::moe::grouped_gemm_tile_fuse_policy(TileId);
    if constexpr (kPolicy == sgl::moe::GroupedGemmFusePolicy::kFusedOnly) {
      DISPATCH_MOE_ACT(activation_type, true, with_bias, Tile, SGLayout);
    } else if constexpr (kPolicy == sgl::moe::GroupedGemmFusePolicy::kNonFusedOnly) {
      DISPATCH_MOE_ACT(activation_type, false, with_bias, Tile, SGLayout);
    } else if (fuse_act) {
      DISPATCH_MOE_ACT(activation_type, true, with_bias, Tile, SGLayout);
    } else {
      DISPATCH_MOE_ACT(activation_type, false, with_bias, Tile, SGLayout);
    }
  };
#define MOE_GG_CASE(id)                                                                     \
  case id:                                                                                  \
    dispatch_tile.template operator()<id, SGL_MOE_GG_SHAPE_##id, SGL_MOE_GG_LAYOUT_##id>(); \
    break;
  switch (sgl::moe::grouped_gemm_select_tile(avg_m, gemm_k, gemm_n, fuse_act)) {
    MOE_GG_CASE(0)
    MOE_GG_CASE(1)
    MOE_GG_CASE(2)
    MOE_GG_CASE(3)
    MOE_GG_CASE(4)
    MOE_GG_CASE(5)
    MOE_GG_CASE(6)
    default:
      TORCH_CHECK(false, "MoE grouped GEMM: invalid tile id");
  }
#undef MOE_GG_CASE
#endif
}

#undef SYCL_INTEL_TARGET
