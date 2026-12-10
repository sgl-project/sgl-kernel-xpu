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
  kSigmoidMul,
  kSwigluGptOss,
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
    constexpr float BETA = static_cast<float>(M_SQRT2 * M_2_SQRTPI * 0.5);
    constexpr float KAPPA = 0.044715f;
    return (0.5f * a * (1.0f + std::tanh(BETA * (a + KAPPA * a * a * a)))) * b;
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

template <>
struct ActivationOp<ActivationKind::kSigmoidMul> {
  static constexpr const char* name = "fused_sigmoid_mul";
  static constexpr double flops = 5.0;

  template <typename scalar_t, bool RoundSigmoid>
  static float apply(float x, float gate) {
    float s = sycl::native::recip(1.0f + sycl::native::exp(-gate));
    if constexpr (RoundSigmoid) {
      s = static_cast<float>(static_cast<scalar_t>(s));
    }
    return x * s;
  }
};

// gate * sigmoid(gate * alpha) * (up + 1), evaluated in fp32.
// Keep this expression identical to the fused BF16 grouped-GEMM epilogue.
template <>
struct ActivationOp<ActivationKind::kSwigluGptOss> {
  static constexpr const char* name = "swiglu_gpt_oss_sigmoid_alpha";
  static constexpr double flops = 10.0;
  template <typename scalar_t>
  static float apply(float gate, float up, float alpha, float limit) {
    gate = sycl::fmin(gate, limit);
    up = sycl::fmax(-limit, sycl::fmin(up, limit));

    const float t = gate * alpha;
    float s;
    if constexpr (sizeof(scalar_t) == 2) {
      s = 1.0f / (1.0f + sycl::native::exp(-t));
    } else {
      s = 1.0f / (1.0f + sycl::exp(-t));
    }
    return gate * s * (up + 1.0f);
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
void dispatch_activation_and_mul(sycl::queue& queue, const at::Tensor& input, at::Tensor& output, float limit) {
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

  DISPATCH_ALIGNED_VEC_SIZE(max_vec_size<scalar_t>(), vec_size, [&] {
    ActivationAndMulKernel<scalar_t, Kind, VEC_SIZE> kernel{input_ptr, output_ptr, dim, limit};
    sycl_kernel_submit(num_group * wg_size, wg_size, queue, kernel);
  });
}

template <ActivationKind Kind>
void launch_activation_and_mul(at::Tensor& out, const at::Tensor& input, float limit = 0.0f) {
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
    dispatch_activation_and_mul<scalar_t, Kind>(queue, input, out, limit);
  });
}

// out[r, c] = input[r, c] * sigmoid(gate[r, c / head_dim, c % head_dim]).
//  `RoundSigmoid` is true, sigmoid(gate) is rounded to scalar_t
//  Set True: Qwen3-next
template <typename scalar_t, int N, bool RoundSigmoid>
struct SigmoidMulKernel {
  static constexpr int SG_SIZE = 16;
  using Vec = aligned_vec<scalar_t, N>;
  const scalar_t* input;
  const scalar_t* gate;
  scalar_t* output;
  uint32_t vecs_per_row;
  uint32_t head_dim;
  int64_t gate_stride_row;
  int64_t gate_stride_head;

  [[sycl::reqd_sub_group_size(SG_SIZE)]] void operator()(sycl::nd_item<2> item) const {
    const uint32_t v = item.get_global_id(1);
    if (v >= vecs_per_row) {
      return;
    }
    const int64_t row = item.get_group(0);
    const uint32_t col = v * N;
    const uint32_t head = col / head_dim;
    const int64_t g_off = row * gate_stride_row + head * gate_stride_head + (col - head * head_dim);
    const int64_t x_off = row * vecs_per_row * N + col;
    const Vec x = *reinterpret_cast<const Vec*>(input + x_off);
    const Vec g = *reinterpret_cast<const Vec*>(gate + g_off);
    Vec y;
#pragma unroll
    for (int i = 0; i < N; ++i) {
      y[i] = static_cast<scalar_t>(ActivationOp<ActivationKind::kSigmoidMul>::apply<scalar_t, RoundSigmoid>(
          static_cast<float>(x[i]), static_cast<float>(g[i])));
    }
    *reinterpret_cast<Vec*>(output + x_off) = y;
  }
};

template <typename scalar_t, int N, bool RoundSigmoid>
void launch_sigmoid_mul(
    sycl::queue& queue,
    const at::Tensor& input,
    const at::Tensor& gate,
    at::Tensor& output,
    int64_t head_dim,
    int64_t gate_stride_head) {
  constexpr int WG_SIZE = 128;
  constexpr int SG_SIZE = SigmoidMulKernel<scalar_t, N, RoundSigmoid>::SG_SIZE;
  const int64_t vecs_per_row = input.size(1) / N;
  const int64_t wg_size = std::min<int64_t>(WG_SIZE, (vecs_per_row + SG_SIZE - 1) / SG_SIZE * SG_SIZE);
  const int64_t col_groups = (vecs_per_row + wg_size - 1) / wg_size;
  sycl_kernel_submit(
      sycl::range<2>(input.size(0), col_groups * wg_size),
      sycl::range<2>(1, wg_size),
      queue,
      SigmoidMulKernel<scalar_t, N, RoundSigmoid>{
          reinterpret_cast<const scalar_t*>(input.data_ptr()),
          reinterpret_cast<const scalar_t*>(gate.data_ptr()),
          reinterpret_cast<scalar_t*>(output.data_ptr()),
          static_cast<uint32_t>(vecs_per_row),
          static_cast<uint32_t>(head_dim),
          gate.stride(0),
          gate_stride_head});
}

template <typename scalar_t>
struct SwigluScalarKernel {
  const scalar_t* input;
  scalar_t* output;
  int64_t total_pairs;
  float alpha;
  float limit;

  void operator()(sycl::nd_item<1> item) const {
    const int64_t i = item.get_global_linear_id();
    if (i < total_pairs) {
      output[i] = static_cast<scalar_t>(ActivationOp<ActivationKind::kSwigluGptOss>::apply<scalar_t>(
          static_cast<float>(input[2 * i]), static_cast<float>(input[2 * i + 1]), alpha, limit));
    }
  }
};

// One work-item loads a contiguous interleaved pair block and stores one output vector.
template <typename scalar_t, int N>
struct SwigluInterleavedKernel {
  using InputVec = aligned_vec<scalar_t, 2 * N>;
  using OutputVec = aligned_vec<scalar_t, N>;

  const scalar_t* input;
  scalar_t* output;
  int64_t vec_count;
  int64_t total_pairs;
  float alpha;
  float limit;

  void operator()(sycl::nd_item<1> item) const {
    const int64_t i = item.get_global_linear_id();
    if (i < vec_count) {
      const InputVec in = reinterpret_cast<const InputVec*>(input)[i];
      OutputVec out;
#pragma unroll
      for (int k = 0; k < N; ++k) {
        out[k] = static_cast<scalar_t>(ActivationOp<ActivationKind::kSwigluGptOss>::apply<scalar_t>(
            static_cast<float>(in[2 * k]), static_cast<float>(in[2 * k + 1]), alpha, limit));
      }
      reinterpret_cast<OutputVec*>(output)[i] = out;
      return;
    }

    if (i == vec_count) {
      for (int64_t j = vec_count * N; j < total_pairs; ++j) {
        output[j] = static_cast<scalar_t>(ActivationOp<ActivationKind::kSwigluGptOss>::apply<scalar_t>(
            static_cast<float>(input[2 * j]), static_cast<float>(input[2 * j + 1]), alpha, limit));
      }
    }
  }
};

template <typename scalar_t>
void launch_swiglu_gpt_oss(sycl::queue& queue, const at::Tensor& input, at::Tensor& output, float alpha, float limit) {
  constexpr int VEC_ELEMS = max_vec_size<scalar_t>();
  constexpr int WG_SIZE = 256;

  const int64_t total_pairs = output.numel();
  const scalar_t* input_ptr = reinterpret_cast<const scalar_t*>(input.data_ptr());
  scalar_t* output_ptr = reinterpret_cast<scalar_t*>(output.data_ptr());
  const bool can_vectorize = reinterpret_cast<std::uintptr_t>(input_ptr) % (2 * VEC_ELEMS * sizeof(scalar_t)) == 0 &&
                             reinterpret_cast<std::uintptr_t>(output_ptr) % (VEC_ELEMS * sizeof(scalar_t)) == 0;

  if (!can_vectorize) {
    const int64_t global = ((total_pairs + WG_SIZE - 1) / WG_SIZE) * WG_SIZE;
    sycl_kernel_submit(
        global, WG_SIZE, queue, SwigluScalarKernel<scalar_t>{input_ptr, output_ptr, total_pairs, alpha, limit});
    return;
  }

  const int64_t vec_count = total_pairs / VEC_ELEMS;
  const int64_t work_items = vec_count + (total_pairs % VEC_ELEMS != 0);
  const int64_t global = ((work_items + WG_SIZE - 1) / WG_SIZE) * WG_SIZE;
  sycl_kernel_submit(
      global,
      WG_SIZE,
      queue,
      SwigluInterleavedKernel<scalar_t, VEC_ELEMS>{input_ptr, output_ptr, vec_count, total_pairs, alpha, limit});
}

}  // namespace

namespace at::native::xpu {

SGL_KERNEL_EXPORT void silu_and_mul(at::Tensor& out, at::Tensor& input) {
  launch_activation_and_mul<ActivationKind::kSilu>(out, input);
}

SGL_KERNEL_EXPORT void gelu_tanh_and_mul(at::Tensor& out, at::Tensor& input) {
  launch_activation_and_mul<ActivationKind::kGeluTanh>(out, input);
}

SGL_KERNEL_EXPORT void gelu_and_mul(at::Tensor& out, at::Tensor& input) {
  launch_activation_and_mul<ActivationKind::kGelu>(out, input);
}

SGL_KERNEL_EXPORT void silu_and_mul_clamp(at::Tensor& out, at::Tensor& input, double swiglu_limit) {
  TORCH_CHECK(swiglu_limit > 0.0, "silu_and_mul_clamp: swiglu_limit must be > 0");
  const float limit_bf16 = static_cast<float>(static_cast<at::BFloat16>(static_cast<float>(swiglu_limit)));
  launch_activation_and_mul<ActivationKind::kSiluClamp>(out, input, limit_bf16);
}

// output[N, H] = input[N, H] * sigmoid(gate)
// gate is [N, H] or [N, heads, head_dim] with heads * head_dim == H.
SGL_KERNEL_EXPORT void fused_sigmoid_mul(at::Tensor& output, at::Tensor& input, at::Tensor& gate, bool round_sigmoid) {
  CHECK_INPUT(output);
  CHECK_INPUT(2, input);
  CHECK_LAST_DIM_CONTIGUOUS_INPUT(gate);
  CHECK_SAME_SHAPE(output, input);
  CHECK_DTYPES(input, at::kBFloat16, at::kHalf);
  CHECK_DTYPE(input.scalar_type(), output);
  CHECK_DTYPE(input.scalar_type(), gate);
  TORCH_CHECK(
      gate.device() == input.device() && output.device() == input.device(),
      "input, gate and output must be on the same device");

  const int64_t rows = input.size(0), hidden = input.size(1);
  CHECK_EQ(gate.size(0), rows);
  int64_t head_dim, gate_stride_head;
  if (gate.dim() == 2) {
    CHECK_EQ(gate.size(1), hidden);
    head_dim = hidden;
    gate_stride_head = 0;
  } else {
    CHECK_DIM(3, gate);
    CHECK_EQ(gate.size(1) * gate.size(2), hidden);
    head_dim = gate.size(2);
    gate_stride_head = gate.stride(1);
  }
  at::assert_no_partial_overlap(output, input);
  TORCH_CHECK(
      !output.is_alias_of(gate) || at::get_overlap_status(output, gate) == at::MemOverlapStatus::No,
      "output and gate must not overlap or share storage when overlap cannot be determined");
  if (input.numel() == 0) {
    return;
  }

  c10::DeviceGuard guard(input.device());
  auto queue = at::xpu::getCurrentXPUStream().queue();
#if defined(CUTLASS_SYCL_PROFILING_ENABLED)
  const double out_elems = static_cast<double>(output.numel());
  const double bytes = 2.0 * out_elems * input.element_size() + out_elems * output.element_size();
  SGL_KERNEL_PERF_SCOPE(
      ActivationOp<ActivationKind::kSigmoidMul>::name,
      queue,
      bytes,
      ActivationOp<ActivationKind::kSigmoidMul>::flops * out_elems);
#endif
  SYCL_DISPATCH_FLOATING_TYPES_V1(input.scalar_type(), ActivationOp<ActivationKind::kSigmoidMul>::name, [&] {
    const int vec_size = get_vec_size<scalar_t>({output, input, gate});
    SGL_DISPATCH_BOOL(round_sigmoid, ROUND_SIGMOID, [&] {
      DISPATCH_ALIGNED_VEC_SIZE(max_vec_size<scalar_t>(), vec_size, [&] {
        if constexpr (VEC_SIZE == 2) {
          launch_sigmoid_mul<scalar_t, 1, ROUND_SIGMOID>(queue, input, gate, output, head_dim, gate_stride_head);
        } else {
          launch_sigmoid_mul<scalar_t, VEC_SIZE, ROUND_SIGMOID>(queue, input, gate, output, head_dim, gate_stride_head);
        }
      });
    });
  });
}

SGL_KERNEL_EXPORT at::Tensor swiglu_gpt_oss_sigmoid_alpha(at::Tensor input, double alpha, double limit) {
  CHECK_INPUT(2, input);
  CHECK_DTYPES(input, at::kFloat, at::kHalf, at::kBFloat16);
  TORCH_CHECK(input.size(1) % 2 == 0, "input last dim must be even");

  const int64_t batch = input.size(0);
  const int64_t hidden = input.size(1) / 2;
  auto output = at::empty({batch, hidden}, input.options());
  if (output.numel() == 0) {
    return output;
  }

  c10::DeviceGuard guard(input.device());
  auto queue = at::xpu::getCurrentXPUStream().queue();
#if defined(CUTLASS_SYCL_PROFILING_ENABLED)
  const double out_elems = static_cast<double>(output.numel());
  const double bytes = 2.0 * out_elems * input.element_size() + out_elems * output.element_size();
  SGL_KERNEL_PERF_SCOPE(
      ActivationOp<ActivationKind::kSwigluGptOss>::name,
      queue,
      bytes,
      ActivationOp<ActivationKind::kSwigluGptOss>::flops * out_elems);
#endif
  SYCL_DISPATCH_FLOATING_TYPES_V2(input.scalar_type(), ActivationOp<ActivationKind::kSwigluGptOss>::name, [&] {
    launch_swiglu_gpt_oss<scalar_t>(queue, input, output, static_cast<float>(alpha), static_cast<float>(limit));
  });
  return output;
}

}  // namespace at::native::xpu
