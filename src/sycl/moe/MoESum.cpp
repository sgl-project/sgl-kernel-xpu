#include <ATen/ATen.h>
#include <c10/core/DeviceGuard.h>
#include <c10/xpu/XPUStream.h>
#include <torch/all.h>

#include <algorithm>
#include <cstdint>
#include <sycl/sycl.hpp>

#include "sgl_kernel/aligned_vec.h"
#include "sgl_kernel_export.h"
#include "sycl/Device.h"
#include "sycl/SGLKernelPerf.h"
#include "sycl/SYCLHelpers.h"
#include "sycl/Utils.h"

/*
 *  [NB]: MoE Sum(Reduce) Parallel Scheme (0 SLM, 0 WG barrier, 16B aligned_vec):
 *   - Input: [T, K, H] (num_tokens, topk, hidden_size) -> Output: [T, H]
 *   - Parallel on (T, H), serial FP32 reduction on K:
 *     [T, K, H] -> view [T, K, H/(WG*VEC), WG, VEC] -> transpose [T, H/(WG*VEC), WG, K, VEC]
 *     grid = (T, H/(WG*VEC)), local = (1, WG <= 256); each lane loops over K in FP32 regs.
 *   - Long rows (H = 4096/8192) split across multiple WGs to saturate Xe-cores on small-batch
 *     decode while maximizing DRAM bandwidth on large batches.
 */

namespace {

// int64_t sizes/strides prevent 32-bit offset overflow on large batches
template <typename scalar_t>
struct MoeSumParams {
  const scalar_t* input;
  scalar_t* output;
  int64_t token_num;
  int64_t topk_num;
  int64_t hidden_dim;
  int64_t in_stride_token;
  int64_t in_stride_topk;
  int64_t out_stride_token;
  float scale;
};

template <typename scalar_t, int VEC>
struct MoeSumReduceKernel {
  MoeSumParams<scalar_t> p;

  void operator()(sycl::nd_item<2> it) const {
    const int64_t token_id = static_cast<int64_t>(it.get_global_id(0));
    const int64_t col = static_cast<int64_t>(it.get_global_id(1)) * VEC;
    if (token_id >= p.token_num || col >= p.hidden_dim) return;

    const int64_t src_base = token_id * p.in_stride_token + col;
    const int64_t dst_idx = token_id * p.out_stride_token + col;

    using Vec = aligned_vec<scalar_t, VEC>;
    float acc[VEC];
#pragma unroll
    for (int v = 0; v < VEC; ++v) {
      acc[v] = 0.0f;
    }

    for (int64_t k = 0; k < p.topk_num; ++k) {
      const Vec in_vec = *reinterpret_cast<const Vec*>(p.input + src_base + k * p.in_stride_topk);
#pragma unroll
      for (int v = 0; v < VEC; ++v) {
        acc[v] += static_cast<float>(in_vec[v]);
      }
    }

    Vec out_vec;
#pragma unroll
    for (int v = 0; v < VEC; ++v) {
      out_vec[v] = static_cast<scalar_t>(acc[v] * p.scale);
    }
    *reinterpret_cast<Vec*>(p.output + dst_idx) = out_vec;
  }
};

template <typename scalar_t>
void dispatch_moe_sum(
    const at::Tensor& input, at::Tensor& output, float scale, sycl::queue& queue, int64_t max_wg_size) {
  const MoeSumParams<scalar_t> params{
      input.data_ptr<scalar_t>(),
      output.data_ptr<scalar_t>(),
      input.size(0),
      input.size(1),
      input.size(2),
      input.stride(0),
      input.stride(1),
      output.stride(0),
      scale,
  };

  const int vec_size = get_vec_size<scalar_t>({input, output});
  DISPATCH_ALIGNED_VEC_SIZE(max_vec_size<scalar_t>(), vec_size, [&] {
    constexpr int64_t kSubGroupSize = 32;
    constexpr int64_t kPreferredMaxWg = 256;

    const int64_t num_vecs = params.hidden_dim / VEC_SIZE;
    const int64_t wg_cap = std::min<int64_t>(max_wg_size, kPreferredMaxWg);
    const int64_t wg_size = std::min<int64_t>(wg_cap, div_up<int64_t>(num_vecs, kSubGroupSize) * kSubGroupSize);
    const int64_t row_groups = div_up<int64_t>(num_vecs, wg_size);

    const sycl::range<2> global_range{static_cast<size_t>(params.token_num), static_cast<size_t>(row_groups * wg_size)};
    const sycl::range<2> local_range{1, static_cast<size_t>(wg_size)};
    sycl_kernel_submit(global_range, local_range, queue, MoeSumReduceKernel<scalar_t, VEC_SIZE>{params});
  });
}

void moe_sum_common(at::Tensor& input, at::Tensor& output, double routed_scaling_factor, bool is_reduce) {
  CHECK_LAST_DIM_CONTIGUOUS_INPUT(3, input);
  CHECK_LAST_DIM_CONTIGUOUS_INPUT(2, output);
  CHECK_SAME_DEVICE(input, output);
  TORCH_CHECK(input.scalar_type() == output.scalar_type(), "input and output must have the same dtype");
  TORCH_CHECK(input.size(0) == output.size(0), "token dim mismatch");
  TORCH_CHECK(input.size(2) == output.size(1), "hidden_dim mismatch");

  const at::DeviceGuard device_guard(input.device());
  if (input.size(0) == 0 || input.size(2) == 0) {
    return;
  }

  auto queue = at::xpu::getCurrentXPUStream().queue();
  const int64_t max_wg_size = static_cast<int64_t>(device_max_work_group_size(current_device_id()));

  SGL_KERNEL_PERF_SCOPE(
      is_reduce ? "moe_sum_reduce" : "moe_sum",
      queue,
      static_cast<double>(input.numel()) * static_cast<double>(input.element_size()) +
          static_cast<double>(output.numel()) * static_cast<double>(output.element_size()),
      is_reduce
          ? static_cast<double>(input.size(0)) * static_cast<double>(input.size(2)) * static_cast<double>(input.size(1))
          : 0.0);

  const float scale = static_cast<float>(routed_scaling_factor);
  AT_DISPATCH_FLOATING_TYPES_V2(
      input.scalar_type(), "moe_sum", [&] { dispatch_moe_sum<scalar_t>(input, output, scale, queue, max_wg_size); });
}

}  // namespace

// Reduce MoE expert outputs along the topk dimension (fp32 accumulation):
//   output[t, d] = sum_{k=0}^{topk-1} input[t, k, d]
// Shapes:
//   input:  [num_tokens, topk, hidden_dim] (XPU, fp16/bf16/fp32, last-dim contiguous)
//   output: [num_tokens, hidden_dim]       (same device/dtype, last-dim contiguous)
SGL_KERNEL_EXPORT void moe_sum(torch::Tensor& input, torch::Tensor& output) {
  moe_sum_common(input, output, 1.0, /*is_reduce=*/false);
}

// Scaled reduction of MoE expert outputs along the topk dimension (fp32 accumulation):
//   output[t, d] = routed_scaling_factor * sum_{k=0}^{topk-1} input[t, k, d]
// Shapes:
//   input:  [num_tokens, topk, hidden_dim] (XPU, fp16/bf16/fp32, last-dim contiguous)
//   output: [num_tokens, hidden_dim]       (same device/dtype, last-dim contiguous)
SGL_KERNEL_EXPORT void moe_sum_reduce(at::Tensor& input, at::Tensor& output, double routed_scaling_factor) {
  moe_sum_common(input, output, routed_scaling_factor, /*is_reduce=*/true);
}
