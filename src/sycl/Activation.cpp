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

#if defined(CUTLASS_SYCL_PROFILING_ENABLED)
#define SGL_ACT_PERF_SCOPE(KIND)                                    \
  const double _sgl_act_n = static_cast<double>(output.numel());    \
  SGL_KERNEL_PERF_SCOPE(                                            \
      ActivationOp<KIND>::name,                                     \
      queue,                                                        \
      3.0 * static_cast<double>(input.element_size()) * _sgl_act_n, \
      ActivationOp<KIND>::flops * _sgl_act_n)
#else
#define SGL_ACT_PERF_SCOPE(KIND) (void)0
#endif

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
    return (a / (1.0f + sycl::exp(-a))) * b;
  }
};

template <>
struct ActivationOp<ActivationKind::kGelu> {
  static constexpr const char* name = "gelu_and_mul";
  static constexpr double flops = 6.0;
  static float apply(float a, float b, float) {
    return (a * 0.5f * (1.0f + sycl::erf(a * static_cast<float>(M_SQRT1_2)))) * b;
  }
};

template <>
struct ActivationOp<ActivationKind::kGeluTanh> {
  static constexpr const char* name = "gelu_tanh_and_mul";
  static constexpr double flops = 11.0;
  static float apply(float a, float b, float) {
    constexpr float BETA = static_cast<float>(M_SQRT2 * M_2_SQRTPI * 0.5);
    constexpr float KAPPA = 0.044715f;
    return (0.5f * a * (1.0f + sycl::tanh(BETA * (a + KAPPA * a * a * a)))) * b;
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

  template <typename scalar_t>
  static scalar_t apply(scalar_t x, float gate, bool round_sigmoid) {
    const float s = sycl::native::recip(1.0f + sycl::native::exp(-gate));
    if (round_sigmoid) {
      if constexpr (std::is_same_v<scalar_t, sycl::half>) {
        return x * static_cast<scalar_t>(s);
      } else {
        return static_cast<scalar_t>(static_cast<float>(x) * static_cast<float>(static_cast<scalar_t>(s)));
      }
    }
    return static_cast<scalar_t>(static_cast<float>(x) * s);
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

  void operator()(sycl::nd_item<2> item) const {
    const int64_t offset = item.get_global_id(1);
    const int64_t step = item.get_global_range(1);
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
  const int64_t num_tokens = output.numel() / dim;
  const auto& dev_info = get_device_info(current_device_id());
  const int64_t max_wg = static_cast<int64_t>(dev_info.max_work_group_size);

  int vec_size = get_vec_size<scalar_t>({input, output});
  // Prune VEC = 2 to shrink AOT .so size; keep {1, 4, 8} (and {1, 4} for 4B if ever reached).
  if (vec_size == 2) {
    vec_size = 1;
  }
  const int64_t target_wgs = static_cast<int64_t>(dev_info.gpu_subslice_count) * 2;
  while (vec_size > 1) {
    const int next_vec = (vec_size == 4) ? 1 : (vec_size >> 1);
    const bool too_few_vecs = (dim / vec_size) < 32;
    // Small latency-bound decode shapes (e.g. 1x1024, 1x4096) prefer more active lanes over
    // 8x unrolled transcendental latency per work-item.
    const bool tiny_latency_bound =
        (num_tokens * (dim / vec_size) < target_wgs * 32) && ((dim / static_cast<int64_t>(next_vec)) <= max_wg);
    if (!too_few_vecs && !tiny_latency_bound) {
      break;
    }
    vec_size = next_vec;
  }

  const int64_t bound = dim / vec_size;
  // Split long rows across multiple WGs when num_tokens is small so decode-sized calls fill the GPU.
  constexpr int64_t kMinVecsPerSplitWg = 128;
  int64_t row_groups = 1;
  if (num_tokens < target_wgs && bound > kMinVecsPerSplitWg) {
    row_groups = std::min(bound / kMinVecsPerSplitWg, (target_wgs + num_tokens - 1) / num_tokens);
    row_groups = std::max<int64_t>(row_groups, 1);
  }
  const int64_t per_wg_vecs = (bound + row_groups - 1) / row_groups;
  const int64_t wg_cap = std::min(per_wg_vecs, max_wg);

  int64_t wg_size = 1;
  while ((wg_size << 1) <= wg_cap) {
    wg_size <<= 1;
  }

  SGL_ACT_PERF_SCOPE(Kind);

  DISPATCH_ALIGNED_VEC_SIZE(max_vec_size<scalar_t>(), vec_size, [&] {
    if constexpr (VEC_SIZE == 2) {
      TORCH_INTERNAL_ASSERT(false, "Unsupported vector size: ", VEC_SIZE);
    } else {
      ActivationAndMulKernel<scalar_t, Kind, VEC_SIZE> kernel{input_ptr, output_ptr, dim, limit};
      sycl_kernel_submit(
          sycl::range<2>(static_cast<size_t>(num_tokens), static_cast<size_t>(row_groups * wg_size)),
          sycl::range<2>(1, static_cast<size_t>(wg_size)),
          queue,
          kernel);
    }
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
// `nd_range<3>` maps (row, head, col_in_head) directly to hardware group ids (2D and contiguous-3D
// gates fold to heads=1), eliminating device integer division.
// `round_sigmoid` is uniform across the entire grid, so keeping it as a runtime
// bool avoids doubling SigmoidMulKernel AOT instantiations at zero divergence cost.
template <typename scalar_t, int N>
struct SigmoidMulKernel {
  static constexpr int SG_SIZE = 16;
  using Vec = aligned_vec<scalar_t, N>;
  const scalar_t* input;
  const scalar_t* gate;
  scalar_t* output;
  int64_t heads;
  int64_t head_dim;
  int64_t vecs_per_head;
  int64_t gate_stride_row;
  int64_t gate_stride_head;
  bool round_sigmoid;

  [[sycl::reqd_sub_group_size(SG_SIZE)]] void operator()(sycl::nd_item<3> item) const {
    const int64_t head = static_cast<int64_t>(item.get_global_id(1));
    const int64_t v = static_cast<int64_t>(item.get_global_id(2));
    if (head >= heads || v >= vecs_per_head) {
      return;
    }
    const int64_t row = static_cast<int64_t>(item.get_group(0));
    const int64_t col_in_head = v * N;
    const int64_t g_off = row * gate_stride_row + head * gate_stride_head + col_in_head;
    const int64_t x_off = (row * heads + head) * head_dim + col_in_head;
    const Vec x = *reinterpret_cast<const Vec*>(input + x_off);
    const Vec g = *reinterpret_cast<const Vec*>(gate + g_off);
    Vec y;
#pragma unroll
    for (int i = 0; i < N; ++i) {
      y[i] = ActivationOp<ActivationKind::kSigmoidMul>::apply<scalar_t>(x[i], static_cast<float>(g[i]), round_sigmoid);
    }
    *reinterpret_cast<Vec*>(output + x_off) = y;
  }
};

template <typename scalar_t, int N>
void launch_sigmoid_mul(
    sycl::queue& queue,
    const at::Tensor& input,
    const at::Tensor& gate,
    at::Tensor& output,
    int64_t heads,
    int64_t head_dim,
    int64_t gate_stride_head,
    bool round_sigmoid) {
  constexpr int64_t WG_SIZE = 128;
  constexpr int64_t SG_SIZE = SigmoidMulKernel<scalar_t, N>::SG_SIZE;
  const int64_t vecs_per_head = head_dim / N;
  int64_t heads_in_wg = 1;
  int64_t wg_z;
  if (vecs_per_head < SG_SIZE) {
    // Pack multiple heads into one WG so sub-group lanes stay utilized for narrow head_dim.
    wg_z = vecs_per_head;
    heads_in_wg = std::min<int64_t>(heads, WG_SIZE / wg_z);
  } else {
    wg_z = std::min<int64_t>(WG_SIZE, ((vecs_per_head + SG_SIZE - 1) / SG_SIZE) * SG_SIZE);
  }
  const int64_t head_groups_y = (heads + heads_in_wg - 1) / heads_in_wg;
  const int64_t head_groups_z = (vecs_per_head + wg_z - 1) / wg_z;
  sycl_kernel_submit(
      sycl::range<3>(
          static_cast<size_t>(input.size(0)),
          static_cast<size_t>(head_groups_y * heads_in_wg),
          static_cast<size_t>(head_groups_z * wg_z)),
      sycl::range<3>(1, static_cast<size_t>(heads_in_wg), static_cast<size_t>(wg_z)),
      queue,
      SigmoidMulKernel<scalar_t, N>{
          reinterpret_cast<const scalar_t*>(input.data_ptr()),
          reinterpret_cast<const scalar_t*>(gate.data_ptr()),
          reinterpret_cast<scalar_t*>(output.data_ptr()),
          heads,
          head_dim,
          vecs_per_head,
          gate.stride(0),
          gate_stride_head,
          round_sigmoid});
}

// One work-item loads two aligned `Vec` chunks (`2 * N` interleaved gate/up elements)
// and stores one output `Vec`, keeping alignment at standard `N * sizeof(scalar_t)` (<= 16B).
template <typename scalar_t, int N>
struct SwigluInterleavedKernel {
  using Vec = aligned_vec<scalar_t, N>;

  const scalar_t* input;
  scalar_t* output;
  int64_t vec_count;
  int64_t total_pairs;
  float alpha;
  float limit;

  void operator()(sycl::nd_item<1> item) const {
    const int64_t i = item.get_global_linear_id();
    if (i < vec_count) {
      const Vec* in_vec = reinterpret_cast<const Vec*>(input);
      const Vec in0 = in_vec[2 * i];
      const Vec in1 = in_vec[2 * i + 1];
      Vec out;
      if constexpr (N == 1) {
        out[0] = static_cast<scalar_t>(ActivationOp<ActivationKind::kSwigluGptOss>::apply<scalar_t>(
            static_cast<float>(in0[0]), static_cast<float>(in1[0]), alpha, limit));
      } else {
        constexpr int kHalf = N / 2;
#pragma unroll
        for (int k = 0; k < kHalf; ++k) {
          out[k] = static_cast<scalar_t>(ActivationOp<ActivationKind::kSwigluGptOss>::apply<scalar_t>(
              static_cast<float>(in0[2 * k]), static_cast<float>(in0[2 * k + 1]), alpha, limit));
          out[k + kHalf] = static_cast<scalar_t>(ActivationOp<ActivationKind::kSwigluGptOss>::apply<scalar_t>(
              static_cast<float>(in1[2 * k]), static_cast<float>(in1[2 * k + 1]), alpha, limit));
        }
      }
      reinterpret_cast<Vec*>(output)[i] = out;
    } else if constexpr (N > 1) {
      const int64_t tail = vec_count * N + (i - vec_count);
      if (tail < total_pairs) {
        output[tail] = static_cast<scalar_t>(ActivationOp<ActivationKind::kSwigluGptOss>::apply<scalar_t>(
            static_cast<float>(input[2 * tail]), static_cast<float>(input[2 * tail + 1]), alpha, limit));
      }
    }
  }
};

template <typename scalar_t>
void launch_swiglu_gpt_oss(sycl::queue& queue, const at::Tensor& input, at::Tensor& output, float alpha, float limit) {
  constexpr int kMaxVec = max_vec_size<scalar_t>();
  constexpr int WG_SIZE = 256;

  const int64_t total_pairs = output.numel();
  const scalar_t* input_ptr = reinterpret_cast<const scalar_t*>(input.data_ptr());
  scalar_t* output_ptr = reinterpret_cast<scalar_t*>(output.data_ptr());
  // Flat 1D alignment check: only base pointer alignment matters for contiguous 2D tensors.
  int vec_size = get_vec_size<scalar_t>({input.flatten(), output.flatten()}, /*has_tail=*/true);
  if (vec_size != kMaxVec && vec_size != kMaxVec / 2) {
    vec_size = 1;
  }

  DISPATCH_ALIGNED_VEC_SIZE(max_vec_size<scalar_t>(), vec_size, [&] {
    if constexpr (VEC_SIZE == kMaxVec || VEC_SIZE == kMaxVec / 2 || VEC_SIZE == 1) {
      const int64_t vec_count = total_pairs / VEC_SIZE;
      const int64_t work_items = vec_count + (total_pairs % VEC_SIZE);
      const int64_t global = ((work_items + WG_SIZE - 1) / WG_SIZE) * WG_SIZE;
      sycl_kernel_submit(
          global,
          WG_SIZE,
          queue,
          SwigluInterleavedKernel<scalar_t, VEC_SIZE>{input_ptr, output_ptr, vec_count, total_pairs, alpha, limit});
    } else {
      TORCH_INTERNAL_ASSERT(false, "Unsupported vector size: ", VEC_SIZE);
    }
  });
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
// Preconditions: `output` may alias `input` identically (in-place) or must be disjoint from
// `input` and `gate` (partial output/input overlap is unchecked, matching SGLang CUDA/Triton).
// Kernel offsets and 3D grid ranges use int64_t / size_t, so no INT32 row/hidden cap is required.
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
  int64_t heads, head_dim, gate_stride_head;
  if (gate.dim() == 2) {
    CHECK_EQ(gate.size(1), hidden);
    heads = 1;
    head_dim = hidden;
    gate_stride_head = 0;
  } else {
    CHECK_DIM(3, gate);
    CHECK_EQ(gate.size(1) * gate.size(2), hidden);
    if (gate.stride(1) == gate.size(2)) {
      heads = 1;
      head_dim = hidden;
      gate_stride_head = 0;
    } else {
      heads = gate.size(1);
      head_dim = gate.size(2);
      gate_stride_head = gate.stride(1);
    }
  }
  TORCH_CHECK(
      !output.is_alias_of(gate) || at::get_overlap_status(output, gate) == at::MemOverlapStatus::No,
      "output and gate must not overlap or share storage when overlap cannot be determined");
  if (input.numel() == 0) {
    return;
  }

  c10::DeviceGuard guard(input.device());
  auto queue = at::xpu::getCurrentXPUStream().queue();
  SGL_ACT_PERF_SCOPE(ActivationKind::kSigmoidMul);
  SYCL_DISPATCH_FLOATING_TYPES_V1(input.scalar_type(), ActivationOp<ActivationKind::kSigmoidMul>::name, [&] {
    const int vec_size = get_vec_size<scalar_t>({output, input, gate});
    DISPATCH_ALIGNED_VEC_SIZE(max_vec_size<scalar_t>(), vec_size, [&] {
      if constexpr (VEC_SIZE == 2) {
        launch_sigmoid_mul<scalar_t, 1>(queue, input, gate, output, heads, head_dim, gate_stride_head, round_sigmoid);
      } else {
        launch_sigmoid_mul<scalar_t, VEC_SIZE>(
            queue, input, gate, output, heads, head_dim, gate_stride_head, round_sigmoid);
      }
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
  SGL_ACT_PERF_SCOPE(ActivationKind::kSwigluGptOss);
  SYCL_DISPATCH_FLOATING_TYPES_V2(input.scalar_type(), ActivationOp<ActivationKind::kSwigluGptOss>::name, [&] {
    launch_swiglu_gpt_oss<scalar_t>(queue, input, output, static_cast<float>(alpha), static_cast<float>(limit));
  });
  return output;
}

}  // namespace at::native::xpu
