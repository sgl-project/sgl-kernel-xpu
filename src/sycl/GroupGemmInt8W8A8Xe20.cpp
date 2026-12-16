/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/

#undef SYCL_INTEL_TARGET
#define SYCL_INTEL_TARGET 20

#include <ATen/ATen.h>
#include <c10/core/DeviceGuard.h>
#include <c10/xpu/XPUStream.h>
#include <torch/all.h>

#include <cute/tensor.hpp>
#include <limits>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <sycl/sycl.hpp>

#include "SGLKernelPerf.h"
#include "Utils.h"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "kernels/moe/xe20/w8a8_int8/moe_kernel.hpp"
#include "sgl_kernel_export.h"

using namespace cute;

namespace {

template <typename InType, int WGSize = 256>
struct MoeQuantizeInt8RowsKernel {
  const InType* input;
  int8_t* output_q;
  float* output_s;
  const float* static_scale;
  const int32_t* rows_per_expert;
  int64_t num_rows;
  int64_t cols;
  int32_t num_experts;
  bool static_per_expert;

  void operator()(sycl::nd_item<1> item) const {
    const int64_t row = item.get_group(0);
    if (row >= num_rows) return;
    const int tid = item.get_local_id(0);
    const InType* in_row = input + row * cols;
    int8_t* out_row = output_q + row * cols;

    float inv_scale = 1.0f;
    if (static_scale != nullptr) {
      int expert_idx = 0;
      if (static_per_expert) {
        int64_t cum = 0;
        for (int e = 0; e < num_experts; ++e) {
          cum += rows_per_expert[e];
          if (row < cum) {
            expert_idx = e;
            break;
          }
        }
      }
      const float s = sycl::fmax(static_scale[expert_idx], 1e-10f);
      if (tid == 0 && output_s != nullptr) {
        output_s[row] = s;
      }
      inv_scale = 1.0f / s;
    } else {
      float thread_max = 0.0f;
      for (int64_t c = tid; c < cols; c += WGSize) {
        thread_max = sycl::fmax(thread_max, sycl::fabs(static_cast<float>(in_row[c])));
      }
      float wg_max = sycl::reduce_over_group(item.get_group(), thread_max, sycl::maximum<float>());
      const float scale = sycl::fmax(wg_max * (1.0f / 127.0f), 1e-10f);
      if (tid == 0) {
        output_s[row] = scale;
      }
      inv_scale = 1.0f / scale;
    }

    for (int64_t c = tid; c < cols; c += WGSize) {
      const float v = static_cast<float>(in_row[c]) * inv_scale;
      out_row[c] = static_cast<int8_t>(sycl::clamp(sycl::rint(v), -128.0f, 127.0f));
    }
  }
};

template <typename, typename, bool>
class GemmXe20W8A8Int8Name;

template <typename Tile, typename SGLayout, bool EpilogueScale>
void launch_w8a8_int8(
    sycl::queue q,
    const int8_t* activations,
    const float* act_scales,
    const int8_t* weights,
    const void* weight_scales,
    const float* bias,
    void* outputs,
    int gemm_n,
    int gemm_k,
    const int32_t* rows_per_expert,
    int num_experts,
    int32_t* workspace,
    int ld_b,
    int64_t expert_stride_b,
    int64_t act_scale_row_stride,
    int64_t expert_stride_ws,
    int64_t w_scale_n_stride,
    int64_t w_scale_k_stride,
    int w_scale_mode,
    int group_size,
    int n_block_shift,
    bool act_scale_per_expert,
    bool w_scale_is_bf16,
    bool static_scheduler) {
  using ElementA = int8_t;
  using ElementB = int8_t;
  using ElementD = cutlass::bfloat16_t;
  auto make_dummy = [&](auto val, auto stride) {
    return make_tensor(make_gmem_ptr(&val), make_layout(repeat<rank_v<decltype(stride)>>(1), stride));
  };
  using TensorA = decltype(make_dummy(ElementA{}, Stride<int, _1>{}));
  using TensorB = decltype(make_dummy(ElementB{}, Stride<_1, int>{}));
  using TensorD = decltype(make_dummy(ElementD{}, Stride<int, _1>{}));
  using TileF32 = Shape<decltype(get<0>(Tile{})), decltype(get<1>(Tile{})), _32>;
  using MMA_I8 = typename TiledMMAHelper<MMA_Atom<XE_DPAS_TT<8, int32_t, int8_t>>, Layout<Tile>, SGLayout>::TiledMMA;
  using MMA_F32 =
      typename TiledMMAHelper<MMA_Atom<XE_DPAS_TT<8, float, cutlass::bfloat16_t>>, Layout<TileF32>, SGLayout>::TiledMMA;

  auto mma_i8 = MMA_I8{};
  auto mma_f32 = MMA_F32{};
  const int sm_count = cutlass::KernelHardwareInfo::query_device_multiprocessor_count(0);
  const auto max_threads_per_wg = size(mma_i8);
  static constexpr int MaxThreadsPerSM = 512;
  TORCH_CHECK(MaxThreadsPerSM % max_threads_per_wg == 0, "MaxThreadsPerSM must be divisible by MaxThreadsPerWorkgroup");
  sycl::range<3> local(1, 1, max_threads_per_wg);
  sycl::range<3> global(1, sm_count * MaxThreadsPerSM / max_threads_per_wg, 1);

  namespace syclex = sycl::ext::oneapi::experimental;
  namespace intelex = sycl::ext::intel::experimental;
  syclex::properties kernel_props{syclex::sub_group_size<16>, intelex::grf_size<256>};
  using Kernel =
      moe_w8a8_int8::W8A8Int8Kernel<Tile, SGLayout, TensorA, TensorB, TensorD, MMA_I8, MMA_F32, EpilogueScale>;
  typename Kernel::Params params{
      activations,
      act_scales,
      weights,
      weight_scales,
      bias,
      static_cast<ElementD*>(outputs),
      rows_per_expert,
      gemm_n,
      gemm_k,
      num_experts,
      workspace,
      mma_i8,
      mma_f32,
      static_cast<int32_t>(ld_b),
      expert_stride_b,
      act_scale_row_stride,
      expert_stride_ws,
      w_scale_n_stride,
      w_scale_k_stride,
      w_scale_mode,
      group_size,
      n_block_shift,
      act_scale_per_expert,
      w_scale_is_bf16,
      static_scheduler};

  q.submit([&](sycl::handler& h) {
    sycl::local_accessor<int32_t, 1> local_mem(sycl::range<1>(1), h);
    h.parallel_for<GemmXe20W8A8Int8Name<Tile, SGLayout, EpilogueScale>>(
        sycl::nd_range<3>(global * local, local), kernel_props, [=](sycl::nd_item<3> item) {
          int32_t* slm_mem =
              static_cast<int32_t*>(local_mem.template get_multi_ptr<sycl::access::decorated::no>().get());
          Kernel{}(params, item, slm_mem);
        });
  });
}

}  // namespace

SGL_KERNEL_EXPORT void moe_quantize_int8_rows(
    const torch::Tensor& input,
    torch::Tensor& output_q,
    const std::optional<at::Tensor>& output_s,
    const std::optional<at::Tensor>& static_scale,
    const std::optional<at::Tensor>& rows_per_expert) {
  TORCH_CHECK(input.is_xpu() && output_q.is_xpu(), "moe_quantize_int8_rows requires XPU tensors");
  c10::DeviceGuard device_guard(input.device());
  TORCH_CHECK(input.dim() == 2 && input.is_contiguous(), "input must be 2D contiguous");
  TORCH_CHECK(
      input.scalar_type() == at::kBFloat16 || input.scalar_type() == at::kHalf, "input must be bfloat16 or float16");
  TORCH_CHECK(
      output_q.device() == input.device() && output_q.scalar_type() == at::kChar && output_q.is_contiguous() &&
          output_q.sizes() == input.sizes(),
      "output_q must be contiguous int8 matching input shape on the same device");

  const int64_t num_rows = input.size(0);
  const int64_t cols = input.size(1);
  TORCH_CHECK(cols > 0, "moe_quantize_int8_rows requires positive cols, got ", cols);
  if (num_rows == 0) return;

  float* out_s_ptr = nullptr;
  const float* static_s_ptr = nullptr;
  const int32_t* rows_ptr = nullptr;
  int32_t num_experts = 0;
  bool static_per_expert = false;

  if (static_scale.has_value()) {
    const auto& ss = *static_scale;
    TORCH_CHECK(
        ss.device() == input.device() && ss.scalar_type() == at::kFloat && ss.is_contiguous(),
        "static_scale must be contiguous float32 on the input device");
    const int64_t ss_numel = ss.numel();
    TORCH_CHECK(ss_numel <= std::numeric_limits<int32_t>::max(), "static_scale numel must fit in int32");
    if (ss_numel > 1) {
      TORCH_CHECK(rows_per_expert.has_value(), "per-expert static_scale requires rows_per_expert");
      const auto& rpe = *rows_per_expert;
      TORCH_CHECK(
          rpe.device() == input.device() && rpe.scalar_type() == at::kInt && rpe.is_contiguous() &&
              rpe.numel() == ss_numel,
          "rows_per_expert must be contiguous int32 matching per-expert static_scale");
      rows_ptr = rpe.data_ptr<int32_t>();
      num_experts = static_cast<int32_t>(ss_numel);
      static_per_expert = true;
    } else {
      TORCH_CHECK(ss_numel == 1, "static_scale must have 1 or E elements");
    }
    static_s_ptr = ss.data_ptr<float>();
    if (output_s.has_value()) {
      const auto& os = *output_s;
      TORCH_CHECK(
          os.device() == input.device() && os.scalar_type() == at::kFloat && os.is_contiguous() &&
              os.numel() == num_rows,
          "output_s must be contiguous float32 with num_rows elements");
      out_s_ptr = os.data_ptr<float>();
    }
  } else {
    TORCH_CHECK(output_s.has_value(), "output_s must be provided for dynamic per-token INT8 quantization");
    const auto& os = *output_s;
    TORCH_CHECK(
        os.device() == input.device() && os.scalar_type() == at::kFloat && os.is_contiguous() && os.numel() == num_rows,
        "output_s must be contiguous float32 with num_rows elements");
    out_s_ptr = os.data_ptr<float>();
  }

  auto queue = at::xpu::getCurrentXPUStream().queue();
  constexpr int WGSize = 256;
  sycl::range<1> local_range(WGSize);
  sycl::range<1> global_range(static_cast<size_t>(num_rows) * WGSize);

  if (input.scalar_type() == at::kBFloat16) {
    MoeQuantizeInt8RowsKernel<sycl::ext::oneapi::bfloat16, WGSize> kernel{
        reinterpret_cast<const sycl::ext::oneapi::bfloat16*>(input.data_ptr()),
        output_q.data_ptr<int8_t>(),
        out_s_ptr,
        static_s_ptr,
        rows_ptr,
        num_rows,
        cols,
        num_experts,
        static_per_expert};
    queue.parallel_for(sycl::nd_range<1>(global_range, local_range), kernel);
  } else {
    MoeQuantizeInt8RowsKernel<sycl::half, WGSize> kernel{
        reinterpret_cast<const sycl::half*>(input.data_ptr()),
        output_q.data_ptr<int8_t>(),
        out_s_ptr,
        static_s_ptr,
        rows_ptr,
        num_rows,
        cols,
        num_experts,
        static_per_expert};
    queue.parallel_for(sycl::nd_range<1>(global_range, local_range), kernel);
  }
}

SGL_KERNEL_EXPORT void moe_grouped_mm_nt_xe20_int8_w8a8(
    torch::Tensor& output,
    const torch::Tensor& activations,
    const torch::Tensor& act_scales,
    const torch::Tensor& weights,
    const torch::Tensor& weight_scales,
    const std::optional<at::Tensor>& bias,
    const torch::Tensor& total_rows_for_experts,
    const int64_t n_experts) {
  CHECK_INPUT(2, at::ScalarType::BFloat16, output);
  CHECK_INPUT(2, at::ScalarType::Char, activations);
  TORCH_CHECK(act_scales.is_xpu() && weights.is_xpu() && weight_scales.is_xpu(), "all inputs must be XPU tensors");
  c10::DeviceGuard device_guard(activations.device());

  TORCH_CHECK(
      output.device() == activations.device() && act_scales.device() == activations.device() &&
          weights.device() == activations.device() && weight_scales.device() == activations.device() &&
          total_rows_for_experts.device() == activations.device(),
      "moe_grouped_mm_nt_xe20_int8_w8a8: all tensors must be on the same XPU device");
  TORCH_CHECK(
      act_scales.scalar_type() == at::kFloat && act_scales.is_contiguous(), "act_scales must be contiguous float32");
  TORCH_CHECK(weights.dim() == 3 && weights.scalar_type() == at::kChar, "weights must be 3D int8");
  CHECK_INPUT(1, at::ScalarType::Int, total_rows_for_experts);
  TORCH_CHECK(n_experts > 0, "n_experts must be positive");
  CHECK_SHAPE(total_rows_for_experts, n_experts);

  if (bias.has_value()) {
    const auto& b = *bias;
    CHECK_INPUT(2, at::kFloat, b);
    TORCH_CHECK(b.device() == activations.device(), "bias must be on the same device as activations");
  }

  TORCH_CHECK(
      activations.size(0) <= std::numeric_limits<int32_t>::max() &&
          activations.size(1) <= std::numeric_limits<int32_t>::max() &&
          output.size(1) <= std::numeric_limits<int32_t>::max(),
      "INT8 W8A8 M, N, and K must fit in int32");
  const int total_m = static_cast<int>(activations.size(0));
  const int gemm_k = static_cast<int>(activations.size(1));
  const int gemm_n = static_cast<int>(output.size(1));
  TORCH_CHECK(output.size(0) == total_m, "output rows must equal M_total");
  TORCH_CHECK(weights.size(0) == n_experts && weight_scales.size(0) == n_experts, "expert dimension mismatch");
  TORCH_CHECK(gemm_n > 0 && gemm_k > 0, "INT8 W8A8 requires positive N and K, got N=", gemm_n, ", K=", gemm_k);
  TORCH_CHECK(
      gemm_n >= 64 && gemm_n % 16 == 0 && gemm_k % 32 == 0,
      "INT8 W8A8 requires N >= 64 divisible by 16 and K divisible by 32");
  if (total_m == 0) return;

  // 2D block-load on A (`activations [M_total, K] int8`) requires 64B base alignment and 16B pitch.
  at::Tensor activations_aligned =
      (reinterpret_cast<uintptr_t>(activations.data_ptr()) % 64 == 0) ? activations : activations.clone();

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
        "INT8 W8A8 weights shape/stride mismatch: expected [E=",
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
  TORCH_CHECK(
      ld_b_64 * gemm_k <= std::numeric_limits<int32_t>::max(),
      "INT8 W8A8 per-expert weight extent exceeds int32 2D block-load surface limit");
  const int ld_b = static_cast<int>(ld_b_64);
  const uintptr_t weights_base_addr = reinterpret_cast<uintptr_t>(weights_b.data_ptr());
  TORCH_CHECK(
      (weights_base_addr % 64) == 0 && (ld_b % 16) == 0 && (n_experts == 1 || (expert_stride_b % 64) == 0),
      "INT8 W8A8 Layout-B requires 64-byte base alignment, 16-byte pitch alignment, and "
      "64-byte expert base alignment, got base_mod_64=",
      (weights_base_addr % 64),
      ", ld_b=",
      ld_b,
      ", expert_stride_b=",
      expert_stride_b);

  using ScaleMode = moe_w8a8_int8::ScaleMode;
  TORCH_CHECK(
      weight_scales.scalar_type() == at::kFloat || weight_scales.scalar_type() == at::kBFloat16,
      "INT8 W8A8 weight_scales must be float32 or bfloat16");
  const bool w_scale_is_bf16 = (weight_scales.scalar_type() == at::kBFloat16);
  int w_scale_mode = static_cast<int>(ScaleMode::ScalarSingle);
  int group_size = gemm_k;
  int n_block_shift = 0;

  if (weight_scales.dim() == 1) {
    w_scale_mode = static_cast<int>(ScaleMode::ScalarSingle);
  } else if (weight_scales.dim() == 2) {
    if (weight_scales.size(1) == 1) {
      w_scale_mode = static_cast<int>(ScaleMode::ScalarSingle);
    } else if (weight_scales.size(1) == 2) {
      w_scale_mode = static_cast<int>(ScaleMode::ScalarGateUp);
    } else if (weight_scales.size(1) == gemm_n) {
      w_scale_mode = static_cast<int>(ScaleMode::PerChannelN);
    } else {
      TORCH_CHECK(
          false,
          "INT8 W8A8 2D weight_scales second dim must be 1, 2, or N (",
          gemm_n,
          "), got ",
          weight_scales.size(1));
    }
  } else if (weight_scales.dim() == 3) {
    const int64_t s_n = weight_scales.size(1);
    const int64_t s_k = weight_scales.size(2);
    TORCH_CHECK(
        s_n >= 1 && s_n <= gemm_n, "INT8 W8A8 3D weight_scales size(1) must be in [1, N (", gemm_n, ")], got ", s_n);
    TORCH_CHECK(
        s_k >= 1 && gemm_k % s_k == 0,
        "INT8 W8A8 K (",
        gemm_k,
        ") must be divisible by weight_scales.size(2) (",
        s_k,
        ")");
    if (s_n == gemm_n && s_k == 1) {
      w_scale_mode = static_cast<int>(ScaleMode::PerChannelN);
    } else {
      group_size = static_cast<int>(gemm_k / s_k);
      if (s_k > 1) {
        TORCH_CHECK(
            group_size >= 32 && (group_size & (group_size - 1)) == 0,
            "INT8 W8A8 group_size must be a power of two >= 32, got ",
            group_size);
      }
      if (s_n == gemm_n) {
        w_scale_mode = static_cast<int>(ScaleMode::GroupNK);
        n_block_shift = 0;
      } else if (s_n == 1) {
        w_scale_mode = static_cast<int>(ScaleMode::BlockFP32);
        n_block_shift = moe_w8a8_int8::kSingleNBlockShift;
      } else {
        int matched_shift = -1;
        for (int sh = 1; sh <= 20; ++sh) {
          const int64_t blk_n = int64_t{1} << sh;
          if (((gemm_n + blk_n - 1) >> sh) == s_n) {
            matched_shift = sh;
            break;
          }
        }
        TORCH_CHECK(
            matched_shift > 0,
            "Unsupported 3D INT8 W8A8 weight_scales shape ",
            weight_scales.sizes(),
            " for N=",
            gemm_n,
            ", K=",
            gemm_k);
        w_scale_mode = static_cast<int>(ScaleMode::BlockFP32);
        n_block_shift = matched_shift;
      }
    }
  } else {
    TORCH_CHECK(false, "INT8 W8A8 weight_scales must be 1D, 2D, or 3D");
  }

  int64_t expert_stride_ws = 1;
  int64_t w_scale_n_stride = 1;
  int64_t w_scale_k_stride = 1;
  if (weight_scales.dim() <= 2) {
    TORCH_CHECK(weight_scales.is_contiguous(), "INT8 W8A8 1D/2D weight_scales must be contiguous");
    expert_stride_ws = weight_scales.stride(0);
  } else if (weight_scales.is_contiguous()) {
    expert_stride_ws = weight_scales.stride(0);
    w_scale_n_stride = weight_scales.stride(1);
    w_scale_k_stride = weight_scales.stride(2);
  } else {
    TORCH_CHECK(
        weight_scales.stride(1) == 1 && weight_scales.stride(2) >= weight_scales.size(1) &&
            (n_experts == 1 || weight_scales.stride(0) >= weight_scales.size(2) * weight_scales.stride(2)),
        "INT8 W8A8 3D weight_scales must be K-major contiguous or N-major (stride(1) == 1)");
    expert_stride_ws = weight_scales.stride(0);
    w_scale_n_stride = 1;
    w_scale_k_stride = weight_scales.stride(2);
  }
  if (weight_scales.dim() == 3 && weight_scales.size(2) == 1) {
    w_scale_k_stride = 0;
  }

  bool act_scale_per_expert = false;
  int64_t act_scale_row_stride = 0;
  const int64_t w_k_groups = gemm_k / group_size;
  if (act_scales.dim() == 2 && act_scales.size(0) == total_m && act_scales.size(1) > 1) {
    const int64_t a_k_groups = act_scales.size(1);
    TORCH_CHECK(gemm_k % a_k_groups == 0, "act_scales group count must divide K");
    const int a_group_size = static_cast<int>(gemm_k / a_k_groups);
    TORCH_CHECK(
        a_group_size >= 32 && (a_group_size & (a_group_size - 1)) == 0,
        "act_scales group_size must be a power of two >= 32");
    if (w_k_groups > 1) {
      TORCH_CHECK(
          a_k_groups == w_k_groups,
          "act_scales K-groups (",
          a_k_groups,
          ") must match weight_scales K-groups (",
          w_k_groups,
          ")");
    } else {
      group_size = a_group_size;
    }
    act_scale_row_stride = a_k_groups;
  } else if (act_scales.dim() == 2 && act_scales.size(0) == total_m && act_scales.size(1) == 1) {
    act_scale_row_stride = 1;
  } else if (act_scales.numel() == 1) {
    act_scale_row_stride = 0;
  } else if (act_scales.dim() == 1 && act_scales.size(0) == n_experts && total_m != n_experts) {
    act_scale_per_expert = true;
    act_scale_row_stride = 0;
  } else if (act_scales.dim() == 1 && act_scales.size(0) == total_m) {
    act_scale_row_stride = 1;
  } else if (act_scales.dim() == 1 && act_scales.size(0) == n_experts) {
    act_scale_per_expert = true;
    act_scale_row_stride = 0;
  } else {
    TORCH_CHECK(
        false,
        "Unsupported act_scales shape ",
        act_scales.sizes(),
        " for total_m=",
        total_m,
        ", n_experts=",
        n_experts);
  }

  if (bias.has_value()) {
    TORCH_CHECK(bias->size(0) == n_experts && bias->size(1) == gemm_n, "bias shape must be [E, N]");
  }

  const int avg_m = static_cast<int>(total_m / n_experts);
  const bool blocked = moe_w8a8_int8::is_block_scale_mode(w_scale_mode) || (act_scale_row_stride > 1);
  const int64_t total_weight_bytes = static_cast<int64_t>(n_experts) * gemm_n * gemm_k;
  const int64_t est_m_tiles =
      std::max(std::min<int64_t>(total_m, n_experts), static_cast<int64_t>((total_m + 15) / 16));
  const int64_t est_tiles = est_m_tiles * ((gemm_n + 63) / 64);
  const bool static_scheduler =
      (!blocked && gemm_k <= 128) ||
      (total_m <= n_experts && (gemm_k <= 128 || est_tiles <= 256 || total_weight_bytes <= (4LL << 20)));

  auto stream = at::xpu::getCurrentXPUStream();
  auto queue = stream.queue();
  at::Tensor atomic_buffer;
  int32_t* atomic_ptr = nullptr;
  if (!static_scheduler) {
    atomic_buffer = at::zeros({1}, activations.options().dtype(at::kInt));
    atomic_ptr = atomic_buffer.data_ptr<int32_t>();
  }
  const float* bias_ptr = bias.has_value() ? bias->data_ptr<float>() : nullptr;

#if defined(CUTLASS_SYCL_PROFILING_ENABLED)
  const double flops = 2.0 * static_cast<double>(total_m) * static_cast<double>(gemm_n) * static_cast<double>(gemm_k);
  const double bytes = static_cast<double>(total_m) * gemm_k + static_cast<double>(n_experts) * gemm_n * gemm_k +
                       static_cast<double>(total_m) * gemm_n * output.element_size();
  SGL_KERNEL_PERF_SCOPE("moe_grouped_mm_nt_xe20_int8_w8a8", queue, bytes, flops);
#endif

  using Tile_32_64_32 = Shape<_32, _64, _32>;
  using Tile_16_64_64 = Shape<_16, _64, _64>;
  using Tile_32_64_64 = Shape<_32, _64, _64>;
  using Tile_64_128_64 = Shape<_64, _128, _64>;
  using Tile_128_128_64 = Shape<_128, _128, _64>;
  using Tile_256_128_64 = Shape<_256, _128, _64>;
  using SG_1_4_1 = Layout<Shape<_1, _4, _1>, Stride<_4, _1, _0>>;
  using SG_2_4_1 = Layout<Shape<_2, _4, _1>, Stride<_4, _1, _0>>;
  using SG_4_4_1 = Layout<Shape<_4, _4, _1>, Stride<_4, _1, _0>>;
  using SG_8_4_1 = Layout<Shape<_8, _4, _1>, Stride<_4, _1, _0>>;

  auto dispatch_tile = [&](auto tile_tag, auto sg_tag, auto epilogue_tag) {
    launch_w8a8_int8<decltype(tile_tag), decltype(sg_tag), decltype(epilogue_tag)::value>(
        queue,
        activations_aligned.data_ptr<int8_t>(),
        act_scales.data_ptr<float>(),
        weights_b.data_ptr<int8_t>(),
        weight_scales.data_ptr(),
        bias_ptr,
        output.data_ptr(),
        gemm_n,
        gemm_k,
        total_rows_for_experts.data_ptr<int32_t>(),
        static_cast<int>(n_experts),
        atomic_ptr,
        ld_b,
        expert_stride_b,
        act_scale_row_stride,
        expert_stride_ws,
        w_scale_n_stride,
        w_scale_k_stride,
        w_scale_mode,
        group_size,
        n_block_shift,
        act_scale_per_expert,
        w_scale_is_bf16,
        static_scheduler);
  };

  const bool use_k64 = (gemm_k % 64 == 0) && (group_size % 64 == 0);
  if (!blocked) {
    if (!use_k64) {
      dispatch_tile(Tile_32_64_32{}, SG_1_4_1{}, cute::true_type{});
    } else if (avg_m <= 16) {
      dispatch_tile(Tile_16_64_64{}, SG_1_4_1{}, cute::true_type{});
    } else if (avg_m <= 48 || gemm_n < 128) {
      dispatch_tile(Tile_32_64_64{}, SG_1_4_1{}, cute::true_type{});
    } else if (avg_m <= 80) {
      dispatch_tile(Tile_64_128_64{}, SG_2_4_1{}, cute::true_type{});
    } else if (avg_m < 384) {
      dispatch_tile(Tile_128_128_64{}, SG_4_4_1{}, cute::true_type{});
    } else {
      dispatch_tile(Tile_256_128_64{}, SG_8_4_1{}, cute::true_type{});
    }
  } else {
    if (!use_k64) {
      dispatch_tile(Tile_32_64_32{}, SG_1_4_1{}, cute::false_type{});
    } else if (avg_m <= 16) {
      dispatch_tile(Tile_16_64_64{}, SG_1_4_1{}, cute::false_type{});
    } else if (avg_m <= 48 || gemm_n < 128) {
      dispatch_tile(Tile_32_64_64{}, SG_1_4_1{}, cute::false_type{});
    } else {
      dispatch_tile(Tile_64_128_64{}, SG_4_4_1{}, cute::false_type{});
    }
  }
}

#undef SYCL_INTEL_TARGET
