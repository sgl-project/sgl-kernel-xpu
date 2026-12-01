#include <ATen/MemoryOverlap.h>
#include <c10/xpu/XPUStream.h>
#include <torch/all.h>

#include <cmath>
#include <cstdint>
#include <sycl/sycl.hpp>

#include "SGLKernelPerf.h"
#include "SYCLHelpers.h"
#include "Utils.h"
#include "VecUtils.h"
#include "sgl_kernel/aligned_vec.h"
#include "sgl_kernel_export.h"

namespace {

constexpr float LOG2E = 1.442695040888963f;

enum class ActivationKind : int32_t {
  kSilu,
  kGelu,
  kGeluTanh,
  kSiluClamp,
};

template <ActivationKind Kind>
struct ActivationOp;

template <>
struct ActivationOp<ActivationKind::kSilu> {
  static constexpr const char* name = "silu_and_mul";
  static constexpr double flops = 6.0;
  static float apply(float a, float b, float) {
    return (a / (1.0f + expf(-a))) * b;
  }
};

template <>
struct ActivationOp<ActivationKind::kGelu> {
  static constexpr const char* name = "gelu_and_mul";
  static constexpr double flops = 6.0;
  static float apply(float a, float b, float) {
    return (a * 0.5f * (1.0f + ::erf(a * static_cast<float>(M_SQRT1_2)))) * b;
  }
};

template <>
struct ActivationOp<ActivationKind::kGeluTanh> {
  static constexpr const char* name = "gelu_tanh_and_mul";
  static constexpr double flops = 11.0;
  static float apply(float a, float b, float) {
    constexpr float kBeta = static_cast<float>(M_SQRT2 * M_2_SQRTPI * 0.5);
    constexpr float kKappa = 0.044715f;
    return (0.5f * a * (1.0f + std::tanh(kBeta * (a + kKappa * a * a * a)))) * b;
  }
};

template <>
struct ActivationOp<ActivationKind::kSiluClamp> {
  static constexpr const char* name = "silu_and_mul_clamp";
  static constexpr double flops = 8.0;
  static float apply(float a, float b, float limit_bf16) {
    using bf16_t = sycl::ext::oneapi::bfloat16;
    const float gate_c = sycl::fmin(static_cast<float>(static_cast<bf16_t>(a)), limit_bf16);
    const float up_c = sycl::fmax(-limit_bf16, sycl::fmin(static_cast<float>(static_cast<bf16_t>(b)), limit_bf16));
    return gate_c * sycl::native::recip(1.0f + sycl::native::exp2(-gate_c * LOG2E)) * up_c;
  }
};

template <typename scalar_t, ActivationKind Kind, int N>
struct ActivationAndMulKernel {
  using Vec = aligned_vec<scalar_t, N>;

  const scalar_t* input;
  scalar_t* output;
  int64_t dim;
  float limit;

  void operator()(sycl::nd_item<1> item) const {
    const int64_t offset = item.get_local_linear_id();
    const int64_t step = item.get_local_range(0);
    const int64_t token = item.get_group(0);
    const int64_t bound = dim / N;

    for (int64_t i = offset; i < bound; i += step) {
      const Vec gate = reinterpret_cast<const Vec*>(input)[token * bound * 2 + i];
      const Vec up = reinterpret_cast<const Vec*>(input)[token * bound * 2 + i + bound];
      Vec result;
#pragma unroll
      for (int k = 0; k < N; ++k) {
        result[k] = static_cast<scalar_t>(
            ActivationOp<Kind>::apply(static_cast<float>(gate[k]), static_cast<float>(up[k]), limit));
      }
      reinterpret_cast<Vec*>(output)[token * bound + i] = result;
    }
  }
};

template <typename scalar_t, ActivationKind Kind>
void launch_activation_and_mul(sycl::queue& queue, const at::Tensor& input, at::Tensor& output, float limit) {
  const scalar_t* input_ptr = reinterpret_cast<const scalar_t*>(input.data_ptr());
  scalar_t* output_ptr = reinterpret_cast<scalar_t*>(output.data_ptr());

  const int64_t dim = output.size(-1);
  const int64_t num_group = output.numel() / dim;
  const int64_t wg_cap = std::min(dim, device_max_work_group_size(current_device_id()));

  int64_t wg_size = 1;
  while ((wg_size << 1) <= wg_cap) {
    wg_size <<= 1;
  }

  int vec_size = get_vec_size<scalar_t>({input, output});
  while (vec_size > 1 && (vec_size >> 1) * wg_size >= dim) {
    vec_size >>= 1;
  }

#if defined(CUTLASS_SYCL_PROFILING_ENABLED)
  const double out_elems = static_cast<double>(output.numel());
  const double flops = ActivationOp<Kind>::flops * out_elems;
  const double bytes = 2.0 * out_elems * static_cast<double>(input.element_size()) +
                       out_elems * static_cast<double>(output.element_size());
  SGL_KERNEL_PERF_SCOPE(ActivationOp<Kind>::name, queue, bytes, flops);
#endif

  SGL_DISPATCH_VEC_SIZE_SET(vec_size, (1, 2, 4, 8), [&] {
    ActivationAndMulKernel<scalar_t, Kind, VEC_SIZE> kernel{input_ptr, output_ptr, dim, limit};
    sycl_kernel_submit(num_group * wg_size, wg_size, queue, kernel);
  });
}

template <ActivationKind Kind>
void run_activation_and_mul(at::Tensor& out, const at::Tensor& input, float limit = 0.0f) {
  CHECK_INPUT(input);
  CHECK_INPUT(out);
  TORCH_CHECK(input.device() == out.device(), "input and out must be on the same device");
  CHECK_EQ(input.scalar_type(), out.scalar_type());
  TORCH_CHECK(input.dim() >= 1, "input must be at least 1D");
  CHECK_EQ(input.dim(), out.dim());
  TORCH_CHECK(input.size(-1) > 0 && input.size(-1) % 2 == 0, "input last dim must be even and non-zero");
  TORCH_CHECK(
      out.sizes().slice(0, input.dim() - 1) == input.sizes().slice(0, input.dim() - 1) &&
          out.size(-1) * 2 == input.size(-1),
      "out shape must match input leading dims and half of input last dim");
  at::assert_no_partial_overlap(out, input);

  if (out.numel() == 0) {
    return;
  }

  c10::DeviceGuard guard(input.device());
  auto queue = at::xpu::getCurrentXPUStream().queue();
  SYCL_DISPATCH_FLOATING_TYPES_V1(input.scalar_type(), ActivationOp<Kind>::name, [&] {
    launch_activation_and_mul<scalar_t, Kind>(queue, input, out, limit);
  });
}

}  // namespace

SGL_KERNEL_EXPORT void silu_and_mul(at::Tensor& out, at::Tensor& input) {
  launch_activation_and_mul<ActivationKind::kSilu>(out, input);
}

SGL_KERNEL_EXPORT void gelu_tanh_and_mul(at::Tensor& out, at::Tensor& input) {
  launch_activation_and_mul<ActivationKind::kGeluTanh>(out, input);
}

SGL_KERNEL_EXPORT void gelu_and_mul(at::Tensor& out, at::Tensor& input) {
  run_activation_and_mul<ActivationKind::kGelu>(out, input);
}

SGL_KERNEL_EXPORT void silu_and_mul_clamp(at::Tensor& out, at::Tensor& input, double swiglu_limit) {
  TORCH_CHECK(swiglu_limit > 0.0, "silu_and_mul_clamp: swiglu_limit must be > 0");
  const float limit_bf16 = static_cast<float>(static_cast<at::BFloat16>(static_cast<float>(swiglu_limit)));
  launch_activation_and_mul<ActivationKind::kSiluClamp>(out, input, limit_bf16);
}
