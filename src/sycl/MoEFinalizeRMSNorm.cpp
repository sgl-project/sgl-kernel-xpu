// Fused MoE finalize with per-expert RMSNorm (Muse-Spark-Open post-expert norm).
//
// Per token: gather each top-k row from the permuted GEMM2 output, RMSNorm it
// (weight-first `rms_norm(weight * x)`) and accumulate `expert_weight *
// normalized` in FP32, storing the row once. Everything stays in FP32 with a
// single final rounding to BF16, as upstream's fused post-expert norm
// (`round_product=False`) does; there is no intermediate BF16 rounding of
// `weight * x` or of the normalized row.
//
// Only the Muse-Spark-Open configuration is implemented: BF16 rows of 4096
// elements, FP32 route weights, weight-first norm. Anything else is rejected.

#include <ATen/ATen.h>
#include <c10/xpu/XPUStream.h>
#include <torch/all.h>

#include <cstdint>
#include <sycl/ext/oneapi/bfloat16.hpp>
#include <sycl/sycl.hpp>

#include "MemoryAccess.h"
#include "SYCLHelpers.h"
#include "sgl_kernel_export.h"

namespace at::native::xpu {
namespace {

using scalar_t = at::BFloat16;

constexpr int kHidden = 4096;
constexpr int kVecSize = 8;
constexpr int kSubGroupSize = 32;
// One work-group per token, one 8-element vector per lane.
constexpr int kWorkGroupSize = kHidden / kVecSize;
constexpr int kSubGroups = kWorkGroupSize / kSubGroupSize;
// Expert rows held in registers at once ("chunk"). Every row of a chunk is
// loaded before the first reduction, and the chunk's RMS reductions share one
// barrier. Few-token grids are latency bound and keep a whole top-8 in flight;
// larger grids are bandwidth bound and run faster with two rows per chunk and
// the lower register pressure that buys.
constexpr int kLatencyBoundChunkRows = 8;
constexpr int kBandwidthBoundChunkRows = 2;
constexpr int64_t kLatencyBoundMaxTokens = 32;

struct FinalizeArgs {
  const scalar_t* __restrict__ gemm2;
  const float* __restrict__ route_weights;
  const int32_t* __restrict__ idx_map;
  const scalar_t* __restrict__ norm_weight;
  scalar_t* __restrict__ output;
  int64_t gemm2_row_stride;
  int64_t output_row_stride;
  int topk;
  float inv_hidden_size;
  float eps;
};

template <int ChunkRows>
struct MoeFinalizeRMSNormKernel : __SYCL_KER_CONFIG_CONVENTION__ {
  using vec_t = aligned_vector_loop<scalar_t, kVecSize>;

  MoeFinalizeRMSNormKernel(const FinalizeArgs& args_) : args(args_) {}

  void sycl_ker_config_convention(sycl::handler& cgh) {
    // Double-buffered by chunk parity, so one barrier per chunk suffices: a
    // buffer is rewritten only after the next chunk's barrier, which every
    // sub-group reaches after its last read of it.
    partial_sums = sycl::local_accessor<float, 1>(2 * ChunkRows * kSubGroups, cgh);
  }

  [[sycl::reqd_sub_group_size(kSubGroupSize)]] void operator()(sycl::nd_item<1> item) const {
    const int64_t token = item.get_group(0);
    const int lane = item.get_local_id(0);
    const auto sub_group = item.get_sub_group();
    const int sg_id = sub_group.get_group_linear_id();
    const int sg_lane = sub_group.get_local_linear_id();
    const int offset = lane * kVecSize;

    float weight[kVecSize];
    float acc[kVecSize];
    const vec_t w = *reinterpret_cast<const vec_t*>(args.norm_weight + offset);
#pragma unroll
    for (int v = 0; v < kVecSize; ++v) {
      weight[v] = static_cast<float>(w[v]);
      acc[v] = 0.0f;
    }

    for (int chunk = 0; chunk < args.topk; chunk += ChunkRows) {
      const int sums_base = (chunk / ChunkRows % 2) * ChunkRows * kSubGroups;
      int64_t row[ChunkRows];
      float route[ChunkRows];
#pragma unroll
      for (int r = 0; r < ChunkRows; ++r) {
        const int k = chunk + r;
        row[r] = -1;
        route[r] = 0.0f;
        if (k < args.topk) {
          const int64_t slot = token * args.topk + k;
          row[r] = args.idx_map[slot];
          route[r] = row[r] >= 0 ? args.route_weights[slot] : 0.0f;
        }
      }

      // Issue every load of the chunk before any arithmetic. A load behind a
      // per-row branch serializes the rows' memory latency; `-1` slots read
      // row 0 instead and are dropped after the reduction.
      vec_t x[ChunkRows];
#pragma unroll
      for (int r = 0; r < ChunkRows; ++r) {
        const scalar_t* src = args.gemm2 + (row[r] >= 0 ? row[r] : 0) * args.gemm2_row_stride;
        x[r] = *reinterpret_cast<const vec_t*>(src + offset);
      }

      float xf[ChunkRows][kVecSize];
      float sum_sq[ChunkRows];
#pragma unroll
      for (int r = 0; r < ChunkRows; ++r) {
        sum_sq[r] = 0.0f;
#pragma unroll
        for (int v = 0; v < kVecSize; ++v) {
          const float value = static_cast<float>(x[r][v]) * weight[v];
          xf[r][v] = value;
          sum_sq[r] += value * value;
        }
        sum_sq[r] = sycl::reduce_over_group(sub_group, sum_sq[r], sycl::plus<float>());
        if (sg_lane == r) {
          partial_sums[sums_base + r * kSubGroups + sg_id] = sum_sq[r];
        }
      }
      sycl::group_barrier(item.get_group());

#pragma unroll
      for (int r = 0; r < ChunkRows; ++r) {
        if (row[r] < 0) {
          continue;
        }
        float total = 0.0f;
        for (int s = sg_lane; s < kSubGroups; s += kSubGroupSize) {
          total += partial_sums[sums_base + r * kSubGroups + s];
        }
        total = sycl::reduce_over_group(sub_group, total, sycl::plus<float>());
        // rsqrt like the unfused norm; the build's correctly rounded divide and
        // sqrt are long sequences on this per-row critical path.
        const float inv_rms = sycl::rsqrt(total * args.inv_hidden_size + args.eps);
#pragma unroll
        for (int v = 0; v < kVecSize; ++v) {
          acc[v] += (xf[r][v] * inv_rms) * route[r];
        }
      }
    }

    // Round through the device's conversion instruction; c10's float
    // constructor uses a software round-to-nearest-even.
    vec_t out;
#pragma unroll
    for (int v = 0; v < kVecSize; ++v) {
      out[v] = sycl::bit_cast<scalar_t>(sycl::ext::oneapi::bfloat16(acc[v]));
    }
    *reinterpret_cast<vec_t*>(args.output + token * args.output_row_stride + offset) = out;
  }

  FinalizeArgs args;
  sycl::local_accessor<float, 1> partial_sums;
};

template <int ChunkRows>
void launch_finalize(const FinalizeArgs& args, int64_t tokens, sycl::queue& queue) {
  MoeFinalizeRMSNormKernel<ChunkRows> kernel(args);
  sycl_kernel_submit(sycl::range<1>(tokens * kWorkGroupSize), sycl::range<1>(kWorkGroupSize), queue, kernel);
}

bool is_vector_aligned(const torch::Tensor& t) {
  return reinterpret_cast<uintptr_t>(t.data_ptr()) % (kVecSize * t.element_size()) == 0;
}

}  // namespace

SGL_KERNEL_EXPORT void moe_finalize_with_rmsnorm(
    const torch::Tensor& gemm2_output,
    const torch::Tensor& expert_weights,
    const torch::Tensor& expanded_idx_to_permuted_idx,
    const torch::Tensor& rms_norm_weight,
    torch::Tensor& output,
    int64_t topk,
    int64_t hidden_dim,
    double eps,
    bool weight_first) {
  TORCH_CHECK(hidden_dim == kHidden, "moe_finalize_with_rmsnorm supports hidden_dim 4096 only, got ", hidden_dim);
  TORCH_CHECK(weight_first, "moe_finalize_with_rmsnorm supports weight_first=True only");
  TORCH_CHECK(output.dim() == 2 && output.size(1) == hidden_dim, "output must have shape [tokens, hidden_dim]");
  const int64_t tokens = output.size(0);
  if (tokens == 0) {
    return;
  }
  TORCH_CHECK(gemm2_output.device().is_xpu(), "gemm2_output must be an XPU tensor");
  TORCH_CHECK(gemm2_output.scalar_type() == at::kBFloat16, "gemm2_output must be bfloat16");
  TORCH_CHECK(output.scalar_type() == at::kBFloat16, "output must match the gemm2_output dtype");
  TORCH_CHECK(rms_norm_weight.scalar_type() == at::kBFloat16, "rms_norm_weight must match the gemm2_output dtype");
  TORCH_CHECK(expanded_idx_to_permuted_idx.scalar_type() == at::kInt, "expanded_idx_to_permuted_idx must be int32");
  TORCH_CHECK(expert_weights.scalar_type() == at::kFloat, "expert_weights must be float32");
  for (const torch::Tensor& t : {expert_weights, expanded_idx_to_permuted_idx, rms_norm_weight, output}) {
    TORCH_CHECK(t.device() == gemm2_output.device(), "all tensors must be on the gemm2_output device");
  }
  TORCH_CHECK(topk > 0, "topk must be positive");
  TORCH_CHECK(
      gemm2_output.dim() == 2 && gemm2_output.size(1) >= hidden_dim && gemm2_output.stride(1) == 1,
      "gemm2_output must be [rows, >= hidden_dim] with contiguous rows");
  TORCH_CHECK(output.stride(1) == 1, "output rows must be contiguous");
  TORCH_CHECK(
      gemm2_output.stride(0) % kVecSize == 0 && output.stride(0) % kVecSize == 0,
      "gemm2_output and output row strides must be multiples of 8 elements");
  TORCH_CHECK(
      is_vector_aligned(gemm2_output) && is_vector_aligned(output) && is_vector_aligned(rms_norm_weight),
      "gemm2_output, output and rms_norm_weight must be 16-byte aligned");
  TORCH_CHECK(
      rms_norm_weight.is_contiguous() && rms_norm_weight.numel() == hidden_dim, "rms_norm_weight must be [hidden_dim]");
  TORCH_CHECK(
      expert_weights.is_contiguous() && expert_weights.numel() == tokens * topk,
      "expert_weights must be contiguous with tokens * topk elements");
  TORCH_CHECK(
      expanded_idx_to_permuted_idx.is_contiguous() && expanded_idx_to_permuted_idx.numel() == tokens * topk,
      "expanded_idx_to_permuted_idx must be contiguous with tokens * topk elements");

  if (gemm2_output.size(0) == 0) {
    // Every slot is skipped; the kernel reads row 0 for skipped slots.
    output.zero_();
    return;
  }
  const at::DeviceGuard guard(gemm2_output.device());
  auto queue = at::xpu::getCurrentXPUStream().queue();
  const FinalizeArgs args{
      gemm2_output.data_ptr<scalar_t>(),
      expert_weights.data_ptr<float>(),
      expanded_idx_to_permuted_idx.data_ptr<int32_t>(),
      rms_norm_weight.data_ptr<scalar_t>(),
      output.data_ptr<scalar_t>(),
      gemm2_output.stride(0),
      output.stride(0),
      static_cast<int>(topk),
      static_cast<float>(1.0 / static_cast<double>(hidden_dim)),
      static_cast<float>(eps)};
  if (tokens <= kLatencyBoundMaxTokens) {
    launch_finalize<kLatencyBoundChunkRows>(args, tokens, queue);
  } else {
    launch_finalize<kBandwidthBoundChunkRows>(args, tokens, queue);
  }
}

}  // namespace at::native::xpu
