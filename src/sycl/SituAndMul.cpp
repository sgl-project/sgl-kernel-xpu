// SYCL kernel for Kimi-K3 SiTU (SoftCap-GLU) activation-and-mul.
//
// Input  [M, 2H]: gate = input[:, :H], up = input[:, H:] (split, not interleaved).
// Output [M, H]:
//   gate_out = beta * tanh(gate / beta) * sigmoid(gate)
//   up_out   = linear_beta * tanh(up / linear_beta)   (or up when linear_beta is None)
//   out      = gate_out * up_out, computed in fp32
//
// Must stay numerically aligned with SGLang's CUDA kernel
// (python/sglang/kernels/jit/csrc/kimi_k3/situ_and_mul.cuh) and SituAndMul.forward_native.
// Launch shape follows SiluAndMulClamp.cpp: one work-group per row, vectorised loads.

#include <ATen/ATen.h>
#include <c10/xpu/XPUStream.h>
#include <torch/all.h>

#include <cstdint>
#include <optional>
#include <sycl/sycl.hpp>

#include "MemoryAccess.h"
#include "SGLKernelPerf.h"
#include "SYCLHelpers.h"
#include "Utils.h"
#include "sgl_kernel_export.h"

namespace {

template <typename T>
struct ToSyclElementType {
  using type = T;
};

template <>
struct ToSyclElementType<at::Half> {
  using type = sycl::half;
};

template <>
struct ToSyclElementType<at::BFloat16> {
  using type = sycl::ext::oneapi::bfloat16;
};

// tanh from native::exp; |x| < 0.25 uses its Taylor series instead,
// since 1 - 2/(1 + e^2x) cancels catastrophically near 0 (series error < 1e-6 relative).
inline float fast_tanh(float x) {
  const float x2 = x * x;
  const float series = x * (1.0f + x2 * (-1.0f / 3.0f + x2 * (2.0f / 15.0f + x2 * (-17.0f / 315.0f))));
  // native::recip instead of an IEEE fp32 divide; its error is far below the bf16/fp16 quantum.
  const float via_exp = 1.0f - 2.0f * sycl::native::recip(1.0f + sycl::native::exp(2.0f * x));
  return sycl::fabs(x) < 0.25f ? series : via_exp;
}

// 2-byte outputs use native::exp (~1e-6 relative error, three decades below the bf16/fp16
// output quantum), as SwigluAlphaLimit.cpp does; fp32 outputs keep the precise functions.
template <typename scalar_t>
inline float situ_tanh(float x) {
  if constexpr (sizeof(scalar_t) == 2) {
    return fast_tanh(x);
  } else {
    return sycl::tanh(x);
  }
}

template <typename scalar_t>
inline float situ_sigmoid(float x) {
  if constexpr (sizeof(scalar_t) == 2) {
    return sycl::native::recip(1.0f + sycl::native::exp(-x));
  } else {
    return 1.0f / (1.0f + sycl::exp(-x));
  }
}

template <typename scalar_t, bool kHasLinearBeta>
inline float situ_elem(float g, float u, float beta, float inv_beta, float linear_beta, float inv_linear_beta) {
  const float gate_out = beta * situ_tanh<scalar_t>(g * inv_beta) * situ_sigmoid<scalar_t>(g);
  if constexpr (kHasLinearBeta) {
    return gate_out * (linear_beta * situ_tanh<scalar_t>(u * inv_linear_beta));
  } else {
    return gate_out * u;
  }
}

template <typename scalar_t, int N, bool kHasLinearBeta>
struct SituAndMulFunctor {
  const scalar_t* input_ptr;  // [M, 2H]
  scalar_t* output_ptr;       // [M, H]
  int64_t dim;                // H
  float beta;
  float inv_beta;
  float linear_beta;
  float inv_linear_beta;

  void operator()(sycl::nd_item<1> item) const {
    using vec_t = aligned_vector_loop<scalar_t, N>;
    const int64_t offset = item.get_local_linear_id();
    const int64_t step = item.get_local_range(0);
    const int64_t token_id = item.get_group(0);
    const int64_t bound = dim / N;  // vector units per half-row

    const vec_t* in_vec = reinterpret_cast<const vec_t*>(input_ptr);
    vec_t* out_vec = reinterpret_cast<vec_t*>(output_ptr);

    for (int64_t i = offset; i < bound; i += step) {
      const vec_t gate_v = in_vec[token_id * bound * 2 + i];
      const vec_t up_v = in_vec[token_id * bound * 2 + i + bound];

      vec_t out_v;
#pragma unroll
      for (int k = 0; k < N; ++k) {
        out_v[k] = static_cast<scalar_t>(situ_elem<scalar_t, kHasLinearBeta>(
            static_cast<float>(gate_v[k]), static_cast<float>(up_v[k]), beta, inv_beta, linear_beta, inv_linear_beta));
      }
      out_vec[token_id * bound + i] = out_v;
    }
  }
};

template <typename TensorDType, bool kHasLinearBeta>
void situ_and_mul_sycl(sycl::queue& q, const at::Tensor& input, at::Tensor& output, float beta, float linear_beta) {
  using KernelDType = typename ToSyclElementType<TensorDType>::type;
  const auto* in_ptr = reinterpret_cast<const KernelDType*>(input.data_ptr<TensorDType>());
  auto* out_ptr = reinterpret_cast<KernelDType*>(output.data_ptr<TensorDType>());

  // Nothing to compute; also keeps an (M, 0) input from dividing by a zero dim below.
  if (output.numel() == 0) return;
  const int64_t dim = output.size(-1);
  const int64_t tokens = output.numel() / dim;

  // 16 B vectors, narrowed when dim is not a multiple of the width or either pointer is not
  // aligned to it (aligned_vector_loop is alignas(sizeof(T) * N); a contiguous view at an odd
  // storage offset would otherwise get misaligned accesses and wrong output). Then one work-item
  // per vector of a half-row, rounded up to a multiple of 32 (a sub-group multiple; the i < bound
  // loop idles the few extras) so each row is a single pass. Rounding down to a power of 2 instead
  // splits non-power-of-2 rows (dim 7168: bound 896 -> 512 + 384) and runs up to 10% slower.
  const int64_t max_wg = dpcppMaxWorkGroupSize(dpcppGetDeviceIdOfCurrentQueue());
  const auto in_addr = reinterpret_cast<uintptr_t>(in_ptr);
  const auto out_addr = reinterpret_cast<uintptr_t>(out_ptr);
  int vec_size = sizeof(float) * 4 / sizeof(KernelDType);
  while (vec_size > 1 && (dim % vec_size != 0 || in_addr % (vec_size * sizeof(KernelDType)) != 0 ||
                          out_addr % (vec_size * sizeof(KernelDType)) != 0))
    vec_size >>= 1;
  constexpr int64_t kSgMultiple = 32;
  const int64_t bound = dim / vec_size;
  const int64_t wg_size = std::min(max_wg, (bound + kSgMultiple - 1) / kSgMultiple * kSgMultiple);

  const float inv_beta = 1.0f / beta;
  const float inv_linear_beta = kHasLinearBeta ? 1.0f / linear_beta : 0.0f;

#define SITU_VEC_LAUNCH(N)                                    \
  case N: {                                                   \
    SituAndMulFunctor<KernelDType, N, kHasLinearBeta> kfn = { \
        .input_ptr = in_ptr,                                  \
        .output_ptr = out_ptr,                                \
        .dim = dim,                                           \
        .beta = beta,                                         \
        .inv_beta = inv_beta,                                 \
        .linear_beta = linear_beta,                           \
        .inv_linear_beta = inv_linear_beta};                  \
    sycl_kernel_submit(tokens* wg_size, wg_size, q, kfn);     \
    break;                                                    \
  }

  switch (vec_size) {
    SITU_VEC_LAUNCH(1);
    SITU_VEC_LAUNCH(2);
    SITU_VEC_LAUNCH(4);
    SITU_VEC_LAUNCH(8);
    default:
      TORCH_CHECK(false, "situ_and_mul: unsupported vec_size ", vec_size);
  }
#undef SITU_VEC_LAUNCH
}

template <typename TensorDType>
void situ_and_mul_dispatch(
    sycl::queue& q, const at::Tensor& input, at::Tensor& output, float beta, std::optional<double> linear_beta) {
  if (linear_beta.has_value()) {
    situ_and_mul_sycl<TensorDType, true>(q, input, output, beta, static_cast<float>(*linear_beta));
  } else {
    situ_and_mul_sycl<TensorDType, false>(q, input, output, beta, 0.0f);
  }
}

}  // namespace

SGL_KERNEL_EXPORT void
situ_and_mul(torch::Tensor& output, torch::Tensor& input, double beta, std::optional<double> linear_beta) {
  CHECK_INPUT(input);
  CHECK_INPUT(output);
  TORCH_CHECK(output.dtype() == input.dtype(), "situ_and_mul: dtype mismatch");
  TORCH_CHECK(input.size(-1) % 2 == 0, "situ_and_mul: input last dim must be even");
  TORCH_CHECK(output.size(-1) * 2 == input.size(-1), "situ_and_mul: output last dim must be half of input's");
  TORCH_CHECK(output.numel() * 2 == input.numel(), "situ_and_mul: output numel must be half of input numel");
  TORCH_CHECK(beta != 0.0, "situ_and_mul: beta must be non-zero");
  TORCH_CHECK(!linear_beta.has_value() || *linear_beta != 0.0, "situ_and_mul: linear_beta must be non-zero");

  auto queue = at::xpu::getCurrentXPUStream().queue();
  const float beta_f = static_cast<float>(beta);

#if defined(CUTLASS_SYCL_PROFILING_ENABLED)
  // ~2 tanh + sigmoid + 5 mul per output, counted as 16 flops.
  const double out_elems = static_cast<double>(output.numel());
  const double bytes = 3.0 * out_elems * static_cast<double>(input.element_size());
  SGL_KERNEL_PERF_SCOPE("situ_and_mul", queue, bytes, 16.0 * out_elems);
#endif

  switch (input.scalar_type()) {
    case at::ScalarType::Float:
      situ_and_mul_dispatch<float>(queue, input, output, beta_f, linear_beta);
      break;
    case at::ScalarType::Half:
      situ_and_mul_dispatch<at::Half>(queue, input, output, beta_f, linear_beta);
      break;
    case at::ScalarType::BFloat16:
      situ_and_mul_dispatch<at::BFloat16>(queue, input, output, beta_f, linear_beta);
      break;
    default:
      TORCH_CHECK(false, "situ_and_mul: only fp32, fp16 and bf16 are supported, got ", input.dtype());
  }
}
