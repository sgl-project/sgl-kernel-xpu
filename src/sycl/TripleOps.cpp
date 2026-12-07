#include <ATen/ATen.h>
#include <ATen/OpMathType.h>
#include <ATen/Parallel.h>
#include <c10/xpu/XPUStream.h>
#include <torch/all.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <sycl/sycl.hpp>
#include <vector>

#include "MemoryAccess.h"
#include "SYCLHelpers.h"
#include "Utils.h"
#include "sgl_kernel_export.h"

#if defined(CUTLASS_SYCL_PROFILING_ENABLED)
#include <cutlass/util/GPU_Clock.hpp>
#endif

#define DPCPP_CONSTANT __attribute__((opencl_constant))

#define DPCPP_KER_STRING(var, str) static const DPCPP_CONSTANT char var[] = str;
#define DPCPP_KER_PRINTF sycl::ext::oneapi::experimental::printf

#define DPCPP_K_PRINT(fmt_str, ...)           \
  {                                           \
    DPCPP_KER_STRING(fmt_var, fmt_str);       \
    DPCPP_KER_PRINTF(fmt_var, ##__VA_ARGS__); \
  }

template <typename scalar_t, typename accscalar_t>
struct silu_mul_dpcpp_functor {
  scalar_t operator()(scalar_t a, scalar_t b) const {
    return (accscalar_t(a)) / (1.0f + sycl::native::exp(accscalar_t(-a))) * accscalar_t(b);
  }
};

template <typename scalar_t, typename accscalar_t>
struct gelu_tanh_mul_dpcpp_functor {
  scalar_t operator()(scalar_t a, scalar_t b) const {
    const accscalar_t kBeta = M_SQRT2 * M_2_SQRTPI * accscalar_t(0.5);
    const accscalar_t kKappa = 0.044715;
    auto x_cube = accscalar_t(a) * accscalar_t(a) * accscalar_t(a);
    auto inner = kBeta * (accscalar_t(a) + kKappa * x_cube);
    return (accscalar_t(0.5) * accscalar_t(a) * (accscalar_t(1) + std::tanh(accscalar_t(inner)))) * accscalar_t(b);
  }
};

template <typename scalar_t, typename accscalar_t>
struct gelu_erf_mul_dpcpp_functor {
  scalar_t operator()(scalar_t a, scalar_t b) const {
    return (accscalar_t(a) * accscalar_t(0.5) * (accscalar_t(1) + ::erf(accscalar_t(a) * accscalar_t(M_SQRT1_2)))) *
           accscalar_t(b);
  }
};

template <typename scalar_t, typename func_t, int N>
struct op_and_mul_functor {
  void operator()(sycl::nd_item<1> item) const {
    using accscalar_t [[maybe_unused]] = at::opmath_type<scalar_t>;
    int64_t local_id = item.get_local_linear_id();
    int64_t offset = local_id % threads_per_row;
    int64_t token_id = item.get_group(0) * rows_per_group + local_id / threads_per_row;
    if (token_id >= tokens) return;
    func_t fn;
    int64_t bound = dim / N;
    for (int64_t i = offset; i < bound; i += threads_per_row) {
      auto unary_val = reinterpret_cast<aligned_vector_loop<scalar_t, N>*>(input_ptr)[token_id * bound * 2 + i];
      auto mul_val = reinterpret_cast<aligned_vector_loop<scalar_t, N>*>(input_ptr)[token_id * bound * 2 + i + bound];
#pragma unroll
      for (int i = 0; i < N; ++i) {
        [[maybe_unused]] auto a = unary_val[i], b = mul_val[i];
        unary_val[i] = fn(unary_val[i], mul_val[i]);
      }
      reinterpret_cast<aligned_vector_loop<scalar_t, N>*>(output_ptr)[token_id * bound + i] = unary_val;
    }
  }

  scalar_t* input_ptr;
  scalar_t* output_ptr;
  int64_t num_;
  int64_t dim;
  int64_t tokens;
  int64_t threads_per_row;
  int64_t rows_per_group;
};

template <typename T = float>
void get_config(
    const at::Tensor& input,
    const at::Tensor& out,
    int64_t& numel,
    int64_t& dim,
    int64_t& tokens,
    int64_t& threads_per_row,
    int64_t& rows_per_group,
    int64_t& wg_size,
    int64_t& num_group,
    int& vec_size) {
  constexpr int64_t kTargetWgSize = 256;
  auto dev_id = dpcppGetDeviceIdOfCurrentQueue();
  int64_t max_wg_size = dpcppMaxWorkGroupSize(dev_id);
  numel = out.numel();
  dim = out.size(-1);
  tokens = dim > 0 ? numel / dim : 0;

  // 16-byte accesses; fall back to narrower vectors on misaligned shapes or pointers.
  vec_size = 16 / sizeof(T);
  auto in_addr = reinterpret_cast<uintptr_t>(input.data_ptr());
  auto out_addr = reinterpret_cast<uintptr_t>(out.data_ptr());
  while (vec_size > 1 &&
         (dim % vec_size != 0 || in_addr % (vec_size * sizeof(T)) != 0 || out_addr % (vec_size * sizeof(T)) != 0)) {
    vec_size >>= 1;
  }

  int64_t bound = std::max<int64_t>(dim / vec_size, 1);
  threads_per_row = std::min(bound, max_wg_size);
  rows_per_group = std::max<int64_t>(1, std::min(kTargetWgSize, max_wg_size) / threads_per_row);
  rows_per_group = std::max<int64_t>(1, std::min(rows_per_group, tokens));
  wg_size = threads_per_row * rows_per_group;
  num_group = (tokens + rows_per_group - 1) / rows_per_group;
}

template <typename T_to = float, typename T_from = float>
void silu_and_mul_sycl(sycl::queue& q, at::Tensor& input, at::Tensor& out) {
  auto _input = reinterpret_cast<T_to*>(input.data_ptr<T_from>());
  auto _out = reinterpret_cast<T_to*>(out.data_ptr<T_from>());

  int64_t numel, dim, tokens, threads_per_row, rows_per_group, wg_size, num_group;
  int vec_size;
  get_config<T_to>(input, out, numel, dim, tokens, threads_per_row, rows_per_group, wg_size, num_group, vec_size);
  if (num_group == 0) return;

  using accscalar_t = at::opmath_type<T_to>;
  SGL_DISPATCH_VEC_SIZE(vec_size, [&] {
    op_and_mul_functor<T_to, silu_mul_dpcpp_functor<T_to, accscalar_t>, VEC_SIZE> kfn = {
        .input_ptr = _input,
        .output_ptr = _out,
        .num_ = numel,
        .dim = dim,
        .tokens = tokens,
        .threads_per_row = threads_per_row,
        .rows_per_group = rows_per_group};
    sycl_kernel_submit(num_group * wg_size, wg_size, q, kfn);
  });

  return;
}

SGL_KERNEL_EXPORT void silu_and_mul(at::Tensor& out, at::Tensor& input) {
  input = input.contiguous();
  out = out.contiguous();

  auto stream = at::xpu::getCurrentXPUStream();
  auto queue = stream.queue();

#if defined(CUTLASS_SYCL_PROFILING_ENABLED)
  GPU_Clock timer;
  timer.start();
#endif

  AT_DISPATCH_REDUCED_FLOATING_TYPES(input.scalar_type(), "silu_and_mul", [&] {
    silu_and_mul_sycl<sycl_type_t<scalar_t>, scalar_t>(queue, input, out);
  });

#if defined(CUTLASS_SYCL_PROFILING_ENABLED)
  queue.wait();
  const double elapsed_s = timer.seconds();
  const double out_elems = static_cast<double>(out.numel());
  // silu(gate)*value: sigmoid (~4 flops) + mul + mul = ~6 flops per output element.
  const double flops = 6.0 * out_elems;
  const double bytes =
      2.0 * out_elems * static_cast<double>(input.element_size()) + out_elems * static_cast<double>(out.element_size());
  const double tflops = elapsed_s > 0.0 ? (flops * 1e-12) / elapsed_s : 0.0;
  const double gbps = elapsed_s > 0.0 ? (bytes * 1e-9) / elapsed_s : 0.0;
  ::printf(
      "silu_and_mul perf(gpu_clock): time=%.9f ms (%.3f us), bandwidth=%.6f GB/s, "
      "compute=%.6f TFLOPS (%.3f GFLOPS)\n",
      elapsed_s * 1000.0,
      elapsed_s * 1e6,
      gbps,
      tflops,
      tflops * 1e3);
  if (elapsed_s <= 0.0) {
    ::printf(
        "silu_and_mul perf(gpu_clock): unavailable (reported 0). Check SYCL profiling event path and "
        "CUTLASS_SYCL_PROFILING_ENABLED build flag.\n");
  }
#endif
  return;
}

template <typename T_to = float, typename T_from = float>
void gelu_tanh_and_mul_sycl(sycl::queue& q, at::Tensor& input, at::Tensor& out) {
  auto _input = reinterpret_cast<T_to*>(input.data_ptr<T_from>());
  auto _out = reinterpret_cast<T_to*>(out.data_ptr<T_from>());

  int64_t numel, dim, tokens, threads_per_row, rows_per_group, wg_size, num_group;
  int vec_size;
  get_config<T_to>(input, out, numel, dim, tokens, threads_per_row, rows_per_group, wg_size, num_group, vec_size);
  if (num_group == 0) return;

  using accscalar_t = at::opmath_type<T_to>;
  SGL_DISPATCH_VEC_SIZE(vec_size, [&] {
    op_and_mul_functor<T_to, gelu_tanh_mul_dpcpp_functor<T_to, accscalar_t>, VEC_SIZE> kfn = {
        .input_ptr = _input,
        .output_ptr = _out,
        .num_ = numel,
        .dim = dim,
        .tokens = tokens,
        .threads_per_row = threads_per_row,
        .rows_per_group = rows_per_group};
    sycl_kernel_submit(num_group * wg_size, wg_size, q, kfn);
  });

  return;
}

SGL_KERNEL_EXPORT void gelu_tanh_and_mul(at::Tensor& out, at::Tensor& input) {
  input = input.contiguous();
  out = out.contiguous();

  auto stream = at::xpu::getCurrentXPUStream();
  auto queue = stream.queue();

#if defined(CUTLASS_SYCL_PROFILING_ENABLED)
  GPU_Clock timer;
  timer.start();
#endif

  AT_DISPATCH_REDUCED_FLOATING_TYPES(input.scalar_type(), "gelu_tanh_and_mul", [&] {
    gelu_tanh_and_mul_sycl<sycl_type_t<scalar_t>, scalar_t>(queue, input, out);
  });

#if defined(CUTLASS_SYCL_PROFILING_ENABLED)
  queue.wait();
  const double elapsed_s = timer.seconds();
  const double out_elems = static_cast<double>(out.numel());
  // GELU-tanh approx: 0.5*x*(1+tanh(sqrt(2/pi)*(x+0.044715*x^3))) ~ 10 flops + 1 mul = ~11 flops per output.
  const double flops = 11.0 * out_elems;
  const double bytes =
      2.0 * out_elems * static_cast<double>(input.element_size()) + out_elems * static_cast<double>(out.element_size());
  const double tflops = elapsed_s > 0.0 ? (flops * 1e-12) / elapsed_s : 0.0;
  const double gbps = elapsed_s > 0.0 ? (bytes * 1e-9) / elapsed_s : 0.0;
  ::printf(
      "gelu_tanh_and_mul perf(gpu_clock): time=%.9f ms (%.3f us), bandwidth=%.6f GB/s, "
      "compute=%.6f TFLOPS (%.3f GFLOPS)\n",
      elapsed_s * 1000.0,
      elapsed_s * 1e6,
      gbps,
      tflops,
      tflops * 1e3);
  if (elapsed_s <= 0.0) {
    ::printf(
        "gelu_tanh_and_mul perf(gpu_clock): unavailable (reported 0). Check SYCL profiling event path and "
        "CUTLASS_SYCL_PROFILING_ENABLED build flag.\n");
  }
#endif
  return;
}

template <typename T_to = float, typename T_from = float>
void gelu_and_mul_sycl(sycl::queue& q, at::Tensor& input, at::Tensor& out) {
  auto _input = reinterpret_cast<T_to*>(input.data_ptr<T_from>());
  auto _out = reinterpret_cast<T_to*>(out.data_ptr<T_from>());

  int64_t numel, dim, tokens, threads_per_row, rows_per_group, wg_size, num_group;
  int vec_size;
  get_config<T_to>(input, out, numel, dim, tokens, threads_per_row, rows_per_group, wg_size, num_group, vec_size);
  if (num_group == 0) return;

  using accscalar_t = at::opmath_type<T_to>;
  SGL_DISPATCH_VEC_SIZE(vec_size, [&] {
    op_and_mul_functor<T_to, gelu_erf_mul_dpcpp_functor<T_to, accscalar_t>, VEC_SIZE> kfn = {
        .input_ptr = _input,
        .output_ptr = _out,
        .num_ = numel,
        .dim = dim,
        .tokens = tokens,
        .threads_per_row = threads_per_row,
        .rows_per_group = rows_per_group};
    sycl_kernel_submit(num_group * wg_size, wg_size, q, kfn);
  });

  return;
}

SGL_KERNEL_EXPORT void gelu_and_mul(at::Tensor& out, at::Tensor& input) {
  input = input.contiguous();
  out = out.contiguous();

  auto stream = at::xpu::getCurrentXPUStream();
  auto queue = stream.queue();

#if defined(CUTLASS_SYCL_PROFILING_ENABLED)
  GPU_Clock timer;
  timer.start();
#endif

  AT_DISPATCH_REDUCED_FLOATING_TYPES(input.scalar_type(), "gelu_and_mul", [&] {
    gelu_and_mul_sycl<sycl_type_t<scalar_t>, scalar_t>(queue, input, out);
  });

#if defined(CUTLASS_SYCL_PROFILING_ENABLED)
  queue.wait();
  const double elapsed_s = timer.seconds();
  const double out_elems = static_cast<double>(out.numel());
  // GELU-erf: 0.5*x*(1+erf(x/sqrt(2))) ~ 5 flops + 1 mul = ~6 flops per output.
  const double flops = 6.0 * out_elems;
  const double bytes =
      2.0 * out_elems * static_cast<double>(input.element_size()) + out_elems * static_cast<double>(out.element_size());
  const double tflops = elapsed_s > 0.0 ? (flops * 1e-12) / elapsed_s : 0.0;
  const double gbps = elapsed_s > 0.0 ? (bytes * 1e-9) / elapsed_s : 0.0;
  ::printf(
      "gelu_and_mul perf(gpu_clock): time=%.9f ms (%.3f us), bandwidth=%.6f GB/s, "
      "compute=%.6f TFLOPS (%.3f GFLOPS)\n",
      elapsed_s * 1000.0,
      elapsed_s * 1e6,
      gbps,
      tflops,
      tflops * 1e3);
  if (elapsed_s <= 0.0) {
    ::printf(
        "gelu_and_mul perf(gpu_clock): unavailable (reported 0). Check SYCL profiling event path and "
        "CUTLASS_SYCL_PROFILING_ENABLED build flag.\n");
  }
#endif
  return;
}
