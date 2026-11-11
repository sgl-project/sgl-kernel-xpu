#include <ATen/ATen.h>
#include <c10/xpu/XPUStream.h>
#include <torch/all.h>

#include <cstdint>
#include <optional>
#include <sycl/sycl.hpp>
#include <vector>

#include "MemoryAccess.h"
#include "SYCLHelpers.h"
#include "Utils.h"
#include "sgl_kernel_export.h"

// fused_norm_residual: post-norm + gated residual add + pre-norm.
//   normed_branch = bf16(RMSNorm_post(branch; post_weight, post_eps))
//   new_stream    = alpha * stream + beta * normed_branch          (fp32)
//   output        = bf16(RMSNorm_pre(new_stream; pre_weight, pre_eps))
// All reductions and arithmetic are fp32; bf16 rounding points follow the sglang
// reference (Muse-Spark fused_norm_residual).
namespace at::native::xpu {
namespace fused_norm_residual_detail {

constexpr int kVecSize = 8;
using fp32_vec_t = aligned_vector_loop<float, kVecSize>;
using bf16_vec_t = aligned_vector_loop<at::BFloat16, kVecSize>;

struct NormArgs {
  const at::BFloat16* __restrict__ branch;
  const float* __restrict__ stream;
  const at::BFloat16* __restrict__ post_weight;  // nullptr: unweighted post-norm
  const at::BFloat16* __restrict__ pre_weight;
  const float* __restrict__ alpha;
  const float* __restrict__ beta;
  at::BFloat16* __restrict__ output;
  float* __restrict__ new_stream;
  float* __restrict__ router_out;  // nullptr: not requested
  int64_t hidden_size;
  float post_eps;
  float pre_eps;
  bool post_norm_is_input_scale;
  bool pre_norm_bf16;
};

template <int WorkGroupSize, int MaxIters>
struct FusedNormResidual {
  NormArgs args;
  [[sycl::reqd_sub_group_size(32)]] void operator()(sycl::nd_item<1> item) const {
    const int64_t row_offset = item.get_group(0) * args.hidden_size;
    const int64_t lane = item.get_local_id(0);
    const bool has_post_weight = args.post_weight != nullptr;

    bf16_vec_t branch_reg[MaxIters];
    float branch_sum_sq = 0.0f;

#pragma unroll
    for (int it = 0; it < MaxIters; ++it) {
      const int64_t offset = (it * WorkGroupSize + lane) * kVecSize;
      if (offset >= args.hidden_size) {
        continue;
      }
      bf16_vec_t value = *reinterpret_cast<const bf16_vec_t*>(args.branch + row_offset + offset);
#pragma unroll
      for (int v = 0; v < kVecSize; ++v) {
        float x = static_cast<float>(value[v]);
        if (has_post_weight && args.post_norm_is_input_scale) {
          value[v] = static_cast<at::BFloat16>(x * static_cast<float>(args.post_weight[offset + v]));
          x = static_cast<float>(value[v]);
        }
        branch_sum_sq = sycl::fma(x, x, branch_sum_sq);
      }
      branch_reg[it] = value;
    }

    branch_sum_sq = sycl::reduce_over_group(item.get_group(), branch_sum_sq, sycl::plus<float>());
    const float post_rstd = sycl::rsqrt(branch_sum_sq / static_cast<float>(args.hidden_size) + args.post_eps);

    fp32_vec_t new_stream_reg[MaxIters];
    float stream_sum_sq = 0.0f;

#pragma unroll
    for (int it = 0; it < MaxIters; ++it) {
      const int64_t offset = (it * WorkGroupSize + lane) * kVecSize;
      if (offset >= args.hidden_size) {
        continue;
      }
      const fp32_vec_t stream_value = *reinterpret_cast<const fp32_vec_t*>(args.stream + row_offset + offset);
      const fp32_vec_t alpha_value = *reinterpret_cast<const fp32_vec_t*>(args.alpha + offset);
      const fp32_vec_t beta_value = *reinterpret_cast<const fp32_vec_t*>(args.beta + offset);
      fp32_vec_t updated;

#pragma unroll
      for (int v = 0; v < kVecSize; ++v) {
        float normalized_post = static_cast<float>(branch_reg[it][v]) * post_rstd;
        if (has_post_weight && !args.post_norm_is_input_scale) {
          normalized_post *= static_cast<float>(args.post_weight[offset + v]);
        }
        // The post-norm output is rounded to bf16 before the fp32 residual add.
        const float normed_branch = static_cast<float>(static_cast<at::BFloat16>(normalized_post));
        const float value = sycl::fma(alpha_value[v], stream_value[v], beta_value[v] * normed_branch);
        updated[v] = value;
        const float pre_norm_value = args.pre_norm_bf16 ? static_cast<float>(static_cast<at::BFloat16>(value)) : value;
        stream_sum_sq += pre_norm_value * pre_norm_value;
      }
      new_stream_reg[it] = updated;
    }

    stream_sum_sq = sycl::reduce_over_group(item.get_group(), stream_sum_sq, sycl::plus<float>());
    const float pre_rstd = sycl::rsqrt(stream_sum_sq / static_cast<float>(args.hidden_size) + args.pre_eps);

#pragma unroll
    for (int it = 0; it < MaxIters; ++it) {
      const int64_t offset = (it * WorkGroupSize + lane) * kVecSize;
      if (offset >= args.hidden_size) {
        continue;
      }
      const bf16_vec_t weight = *reinterpret_cast<const bf16_vec_t*>(args.pre_weight + offset);
      bf16_vec_t normalized;
#pragma unroll
      for (int v = 0; v < kVecSize; ++v) {
        const float pre_norm_value = args.pre_norm_bf16
                                         ? static_cast<float>(static_cast<at::BFloat16>(new_stream_reg[it][v]))
                                         : new_stream_reg[it][v];
        normalized[v] = static_cast<at::BFloat16>(pre_norm_value * pre_rstd * static_cast<float>(weight[v]));
      }
      *reinterpret_cast<fp32_vec_t*>(args.new_stream + row_offset + offset) = new_stream_reg[it];
      *reinterpret_cast<bf16_vec_t*>(args.output + row_offset + offset) = normalized;
      if (args.router_out != nullptr) {
        fp32_vec_t widened;
#pragma unroll
        for (int v = 0; v < kVecSize; ++v) {
          widened[v] = static_cast<float>(normalized[v]);
        }
        *reinterpret_cast<fp32_vec_t*>(args.router_out + row_offset + offset) = widened;
      }
    }
  }
};

template <int WorkGroupSize, int MaxIters>
void launch_fused_norm(const NormArgs& args, int64_t rows, sycl::queue& queue) {
  FusedNormResidual<WorkGroupSize, MaxIters> kernel{args};
  sycl_kernel_submit(sycl::range<1>(rows * WorkGroupSize), sycl::range<1>(WorkGroupSize), queue, kernel);
}

template <int WorkGroupSize>
void launch_for_group(const NormArgs& args, int64_t rows, sycl::queue& queue) {
  if (args.hidden_size <= WorkGroupSize * kVecSize) {
    launch_fused_norm<WorkGroupSize, 1>(args, rows, queue);
  } else if (args.hidden_size <= WorkGroupSize * kVecSize * 2) {
    launch_fused_norm<WorkGroupSize, 2>(args, rows, queue);
  } else {
    TORCH_CHECK(
        args.hidden_size <= WorkGroupSize * kVecSize * 4,
        "hidden size exceeds the four-vector per lane register budget");
    launch_fused_norm<WorkGroupSize, 4>(args, rows, queue);
  }
}

// True when the byte ranges of two non-empty tensors intersect.
inline bool memory_overlaps(const torch::Tensor& a, const torch::Tensor& b) {
  if (a.numel() == 0 || b.numel() == 0) {
    return false;
  }
  const auto a_begin = reinterpret_cast<std::uintptr_t>(a.data_ptr());
  const auto b_begin = reinterpret_cast<std::uintptr_t>(b.data_ptr());
  return a_begin < b_begin + b.nbytes() && b_begin < a_begin + a.nbytes();
}

}  // namespace fused_norm_residual_detail

SGL_KERNEL_EXPORT void fused_norm_residual(
    const torch::Tensor& branch,
    const torch::Tensor& stream,
    const torch::Tensor& pre_weight,
    const torch::Tensor& alpha,
    const torch::Tensor& beta,
    const torch::Tensor& output,
    const torch::Tensor& new_stream_out,
    double post_eps,
    double pre_eps,
    const std::optional<torch::Tensor>& post_weight,
    bool post_norm_is_input_scale,
    bool pre_norm_bf16,
    const std::optional<torch::Tensor>& router_out) {
  using namespace fused_norm_residual_detail;
  TORCH_CHECK(branch.device().is_xpu(), "branch must be an XPU tensor");
  TORCH_CHECK(branch.scalar_type() == at::kBFloat16, "branch must be bfloat16");
  TORCH_CHECK(stream.scalar_type() == at::kFloat, "stream must be float32");
  TORCH_CHECK(pre_weight.scalar_type() == at::kBFloat16, "pre_weight must be bfloat16");
  TORCH_CHECK(alpha.scalar_type() == at::kFloat, "alpha must be float32");
  TORCH_CHECK(beta.scalar_type() == at::kFloat, "beta must be float32");
  TORCH_CHECK(output.scalar_type() == at::kBFloat16, "output must be bfloat16");
  TORCH_CHECK(new_stream_out.scalar_type() == at::kFloat, "new_stream_out must be float32");
  TORCH_CHECK(
      branch.dim() == 2 && branch.size(1) > 0 && branch.size(1) % kVecSize == 0 && branch.size(1) <= 32768,
      "branch must have shape [M, H] with positive H divisible by 8 and H <= 32768");
  const int64_t hidden_size = branch.size(1);
  TORCH_CHECK(stream.device() == branch.device(), "stream must be on the branch device");
  TORCH_CHECK(pre_weight.device() == branch.device(), "pre_weight must be on the branch device");
  TORCH_CHECK(alpha.device() == branch.device(), "alpha must be on the branch device");
  TORCH_CHECK(beta.device() == branch.device(), "beta must be on the branch device");
  TORCH_CHECK(output.device() == branch.device(), "output must be on the branch device");
  TORCH_CHECK(new_stream_out.device() == branch.device(), "new_stream_out must be on the branch device");
  TORCH_CHECK(stream.sizes() == branch.sizes(), "stream must match branch shape");
  TORCH_CHECK(output.sizes() == branch.sizes(), "output must match branch shape");
  TORCH_CHECK(new_stream_out.sizes() == branch.sizes(), "new_stream_out must match branch shape");
  TORCH_CHECK(pre_weight.numel() == hidden_size, "pre_weight must match H");
  TORCH_CHECK(alpha.numel() == hidden_size, "alpha must match H");
  TORCH_CHECK(beta.numel() == hidden_size, "beta must match H");
  CHECK_CONTIGUOUS(branch);
  CHECK_CONTIGUOUS(stream);
  CHECK_CONTIGUOUS(pre_weight);
  CHECK_CONTIGUOUS(alpha);
  CHECK_CONTIGUOUS(beta);
  CHECK_CONTIGUOUS(output);
  CHECK_CONTIGUOUS(new_stream_out);

  const at::BFloat16* post_weight_ptr = nullptr;
  if (post_weight.has_value()) {
    TORCH_CHECK(post_weight->device() == branch.device(), "post_weight must be on the branch device");
    TORCH_CHECK(post_weight->scalar_type() == at::kBFloat16, "post_weight must be bfloat16");
    TORCH_CHECK(post_weight->numel() == hidden_size, "post_weight must match H");
    CHECK_CONTIGUOUS((*post_weight));
    post_weight_ptr = post_weight->data_ptr<at::BFloat16>();
  }
  float* router_out_ptr = nullptr;
  if (router_out.has_value()) {
    TORCH_CHECK(router_out->device() == branch.device(), "router_out must be on the branch device");
    TORCH_CHECK(router_out->scalar_type() == at::kFloat, "router_out must be float32");
    TORCH_CHECK(router_out->sizes() == branch.sizes(), "router_out must match branch shape");
    CHECK_CONTIGUOUS((*router_out));
    router_out_ptr = router_out->data_ptr<float>();
  }

  const c10::OptionalDeviceGuard device_guard(branch.device());
  std::vector<const torch::Tensor*> inputs = {&branch, &stream, &pre_weight, &alpha, &beta};
  if (post_weight.has_value()) {
    inputs.push_back(&*post_weight);
  }
  std::vector<const torch::Tensor*> outputs = {&output, &new_stream_out};
  if (router_out.has_value()) {
    outputs.push_back(&*router_out);
  }
  for (const torch::Tensor* t : inputs) {
    TORCH_CHECK(
        t->numel() == 0 || reinterpret_cast<std::uintptr_t>(t->data_ptr()) % 32 == 0,
        "fused_norm_residual: tensors must be 32-byte aligned");
  }
  for (size_t i = 0; i < outputs.size(); ++i) {
    TORCH_CHECK(
        outputs[i]->numel() == 0 || reinterpret_cast<std::uintptr_t>(outputs[i]->data_ptr()) % 32 == 0,
        "fused_norm_residual: tensors must be 32-byte aligned");
    for (const torch::Tensor* in : inputs) {
      TORCH_CHECK(!memory_overlaps(*outputs[i], *in), "fused_norm_residual: outputs must not overlap any input");
    }
    for (size_t j = i + 1; j < outputs.size(); ++j) {
      TORCH_CHECK(!memory_overlaps(*outputs[i], *outputs[j]), "fused_norm_residual: outputs must not overlap");
    }
  }

  const int64_t rows = branch.size(0);
  if (rows == 0) {
    return;
  }

  auto queue = at::xpu::getCurrentXPUStream().queue();
  NormArgs args{
      branch.data_ptr<at::BFloat16>(),
      stream.data_ptr<float>(),
      post_weight_ptr,
      pre_weight.data_ptr<at::BFloat16>(),
      alpha.data_ptr<float>(),
      beta.data_ptr<float>(),
      output.data_ptr<at::BFloat16>(),
      new_stream_out.data_ptr<float>(),
      router_out_ptr,
      hidden_size,
      static_cast<float>(post_eps),
      static_cast<float>(pre_eps),
      post_norm_is_input_scale,
      pre_norm_bf16};

  int workgroup_size;
  if (hidden_size == 4096) {
    workgroup_size = 512;
  } else if (hidden_size == 8192 || hidden_size == 16384) {
    workgroup_size = 1024;
  } else if (hidden_size <= 512 * kVecSize) {
    if (rows <= 128 || (rows >= 768 && rows < 3584)) {
      workgroup_size = 512;
    } else if (rows < 768) {
      workgroup_size = 256;
    } else {
      workgroup_size = 1024;
    }
  } else if (hidden_size <= 1024 * kVecSize) {
    workgroup_size = rows > 128 && rows <= 256 ? 256 : 1024;
  } else if (hidden_size <= 3 * 512 * kVecSize) {
    workgroup_size = rows > 64 && rows <= 384 ? 512 : 1024;
  } else {
    workgroup_size = 1024;
  }
  if (workgroup_size == 256) {
    launch_for_group<256>(args, rows, queue);
  } else if (workgroup_size == 512) {
    launch_for_group<512>(args, rows, queue);
  } else {
    launch_for_group<1024>(args, rows, queue);
  }
}

}  // namespace at::native::xpu
