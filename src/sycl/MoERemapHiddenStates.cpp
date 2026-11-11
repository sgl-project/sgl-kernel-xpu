#include <ATen/ATen.h>
#include <c10/util/Float8_e4m3fn.h>
#include <c10/xpu/XPUStream.h>
#include <torch/all.h>

#include <optional>
#include <sycl/sycl.hpp>

#include "MoERemapRoutes.h"
#include "SYCLHelpers.h"
#include "Utils.h"
#include "sgl_kernel_export.h"

// remap_hidden_states: counts the routes of each local expert, ranks them,
// and copies each token row (and its block scales) to the rows of its routed
// experts in one step. Experts are mapped either by the contiguous shard
// [local_expert_start, local_expert_start + local_experts_num) or by an
// arbitrary global -> local expert_map; ids that map to no local expert and
// negative ids are dropped (their unpermuted_row_to_permuted_row entry is -1).
SGL_KERNEL_EXPORT void remap_hidden_states(
    torch::Tensor& hidden_states,
    const std::optional<torch::Tensor>& hidden_states_scales,
    torch::Tensor& remapped_hidden_states,
    const std::optional<torch::Tensor>& remapped_hidden_states_scales,
    const std::optional<torch::Tensor>& expert_map,
    torch::Tensor& rows_per_expert,
    torch::Tensor& unpermuted_row_to_permuted_row,
    torch::Tensor& topk_ids,
    int64_t total_experts_num,
    int64_t local_experts_num,
    const std::optional<torch::Tensor>& expert_scale_desc,
    const std::optional<torch::Tensor>& expert_plan,
    int64_t local_expert_start,
    const std::optional<torch::Tensor>& permuted_row_to_route) {
  // Local names of the kernel body.
  const torch::Tensor& input = hidden_states;
  const std::optional<torch::Tensor>& input_scales = hidden_states_scales;
  torch::Tensor& output = remapped_hidden_states;
  const std::optional<torch::Tensor>& output_scales = remapped_hidden_states_scales;
  torch::Tensor& expert_counts = rows_per_expert;
  torch::Tensor& output_permutation = unpermuted_row_to_permuted_row;

  TORCH_CHECK(
      input.is_xpu() && input.dim() == 2 && input.is_contiguous(),
      "hidden_states must be contiguous XPU [rows, hidden_dim]");
  const auto in_type = input.scalar_type();
  TORCH_CHECK(
      in_type == at::kBFloat16 || in_type == at::kHalf || in_type == at::kFloat || in_type == at::kFloat8_e4m3fn ||
          in_type == at::kFloat4_e2m1fn_x2,
      "hidden_states must be bfloat16, float16, float32, float8_e4m3fn or packed float4_e2m1fn_x2, got ",
      in_type);
  TORCH_CHECK(
      input.size(1) > 0 && reinterpret_cast<uintptr_t>(input.data_ptr()) % 16 == 0,
      "hidden_states must have a positive hidden_dim and a 16-byte aligned data pointer");
  // Each work-item moves 16 bytes: hidden_dim * element size is a multiple of
  // 16 bytes (hidden_dim divisible by ElemsPerItem: 8 for bf16/fp16, 4 for
  // fp32, 16 for fp8 and packed fp4).
  TORCH_CHECK(
      input.size(1) * input.element_size() % 16 == 0,
      "hidden_dim must be divisible by ElemsPerItem (16 bytes of elements)");
  TORCH_CHECK(
      topk_ids.is_xpu() && topk_ids.dim() == 2 && topk_ids.is_contiguous() && topk_ids.size(0) == input.size(0),
      "topk_ids must be contiguous XPU [rows, topk] with rows matching hidden_states");
  TORCH_CHECK(
      topk_ids.scalar_type() == at::kInt || topk_ids.scalar_type() == at::kLong, "topk_ids must be int32 or int64");
  const int64_t topk = topk_ids.size(1);
  TORCH_CHECK(
      topk == 1 || topk == 2 || topk == 3 || topk == 4 || topk == 6 || topk == 7 || topk == 8 || topk == 10,
      "topk must be one of 1, 2, 3, 4, 6, 7, 8, 10");
  const int64_t num_rows = input.size(0);
  const int64_t hidden_size = input.size(1);
  const int64_t routes = num_rows * topk;
  TORCH_CHECK(
      routes < (int64_t(1) << 30) && hidden_size < (int64_t(1) << 30),
      "rows * topk and hidden_dim must fit in int32 with headroom");
  TORCH_CHECK(
      output.is_xpu() && output.dim() == 2 && output.is_contiguous() && output.size(0) == routes &&
          output.size(1) == hidden_size,
      "remapped_hidden_states must be contiguous XPU [rows * topk, hidden_dim]");
  TORCH_CHECK(output.scalar_type() == in_type, "remapped_hidden_states dtype must match hidden_states");
  TORCH_CHECK(
      reinterpret_cast<uintptr_t>(output.data_ptr()) % 16 == 0,
      "remapped_hidden_states data pointer must be 16-byte aligned");
  TORCH_CHECK(
      expert_counts.is_xpu() && expert_counts.dim() == 1 && expert_counts.is_contiguous() &&
          expert_counts.scalar_type() == at::kInt && expert_counts.numel() > 0 && expert_counts.numel() <= 1024,
      "rows_per_expert must be a contiguous int32 XPU vector with 1 to 1024 elements");
  TORCH_CHECK(
      output_permutation.is_xpu() && output_permutation.is_contiguous() &&
          output_permutation.scalar_type() == at::kInt && output_permutation.numel() == routes,
      "unpermuted_row_to_permuted_row must be a contiguous int32 XPU tensor with rows * topk elements");
  TORCH_CHECK(
      input.device() == topk_ids.device() && input.device() == expert_counts.device() &&
          input.device() == output_permutation.device() && input.device() == output.device(),
      "all tensors must be on the same device");
  const auto check_optional = [&](const std::optional<torch::Tensor>& t, const char* name) {
    if (t.has_value()) {
      TORCH_CHECK(
          t->is_xpu() && t->device() == input.device() && t->is_contiguous(),
          name,
          " must be a contiguous tensor on the device of hidden_states");
    }
  };
  check_optional(input_scales, "hidden_states_scales");
  check_optional(output_scales, "remapped_hidden_states_scales");
  check_optional(expert_map, "expert_map");
  check_optional(expert_scale_desc, "expert_scale_desc");
  check_optional(expert_plan, "expert_plan");
  check_optional(permuted_row_to_route, "permuted_row_to_route");
  if (permuted_row_to_route.has_value()) {
    TORCH_CHECK(
        permuted_row_to_route->scalar_type() == at::kInt && permuted_row_to_route->numel() == routes,
        "permuted_row_to_route must be a contiguous int32 tensor with rows * topk entries");
  }
  const int64_t local_experts = expert_counts.numel();
  TORCH_CHECK(
      local_expert_start >= 0 && local_expert_start < (int64_t(1) << 30), "local_expert_start must be in [0, 2^30)");
  TORCH_CHECK(
      !(expert_map.has_value() && local_expert_start != 0),
      "local_expert_start applies to the contiguous-shard mapping and cannot be combined with expert_map");
  if (expert_map.has_value()) {
    TORCH_CHECK(
        expert_map->scalar_type() == at::kInt && expert_map->dim() == 1 && expert_map->numel() > 0 &&
            expert_map->numel() < (int64_t(1) << 30),
        "expert_map must be a non-empty int32 vector of global expert ids");
  }
  TORCH_CHECK(
      local_experts_num == local_experts,
      "local_experts_num must equal rows_per_expert.numel(), got ",
      local_experts_num,
      " and ",
      local_experts);
  // Number of global expert ids the mapping covers.
  const int64_t total_experts = expert_map.has_value() ? expert_map->size(0) : local_expert_start + local_experts;
  TORCH_CHECK(
      expert_map.has_value() ? total_experts_num == total_experts : total_experts_num >= total_experts,
      "total_experts_num must equal expert_map.numel(), or without expert_map cover the local shard, got ",
      total_experts_num);

  // The GEMMs' decode plan, written with the scale prefixes.
  if (expert_plan.has_value()) {
    TORCH_CHECK(expert_scale_desc.has_value(), "expert_plan needs expert_scale_desc (the padded MX scale layout)");
    TORCH_CHECK(
        expert_plan->scalar_type() == at::kInt && expert_plan->numel() >= 4 * (local_experts + 1) &&
            reinterpret_cast<uintptr_t>(expert_plan->data_ptr()) % 16 == 0,
        "expert_plan must be a contiguous, 16-byte aligned int32 tensor of at least 4 * (local experts + 1) elements");
    TORCH_CHECK(
        routes + 3 * local_experts < (int64_t(1) << sgl_kernel::moe::kPlanRowBits),
        "expert_plan is for decode-sized routing (too many rows)");
  }
  TORCH_CHECK(
      in_type != at::kFloat4_e2m1fn_x2 || input_scales.has_value(),
      "packed FP4 hidden_states requires hidden_states_scales");

  int block_k = 1;
  if (input_scales.has_value()) {
    TORCH_CHECK(
        output_scales.has_value(),
        "if hidden_states_scales is provided, remapped_hidden_states_scales must also be provided");
    TORCH_CHECK(
        input_scales->scalar_type() == output_scales->scalar_type(),
        "hidden_states_scales and remapped_hidden_states_scales must have the same dtype");
    TORCH_CHECK(
        input_scales->dim() == 2 && input_scales->size(0) == num_rows && input_scales->size(1) > 0 &&
            hidden_size % input_scales->size(1) == 0,
        "hidden_states_scales must be [rows, hidden_dim // block_k]");
    TORCH_CHECK(output_scales->dim() == 2, "remapped_hidden_states_scales must be 2-D");
    block_k = static_cast<int>(hidden_size / input_scales->size(1));
    TORCH_CHECK(
        input_scales->scalar_type() == at::kFloat || in_type == at::kFloat8_e4m3fn || in_type == at::kFloat4_e2m1fn_x2,
        "bfloat16, float16 and float32 inputs take float32 hidden_states_scales");
    if (expert_scale_desc.has_value()) {
      // Padded MN-major surface: [total_padded_rows, scale_k] with
      // total_padded_rows >= rows * topk + 3 * local experts, since each
      // expert's M is rounded up to a multiple of 4.
      TORCH_CHECK(
          output_scales->scalar_type() == at::kFloat8_e8m0fnu,
          "the padded MN-major scale layout requires float8_e8m0fnu scales");
      TORCH_CHECK(
          output_scales->size(0) >= routes + 3 * local_experts && input_scales->size(1) == output_scales->size(1),
          "remapped_hidden_states_scales must be [rows * topk + 3 * local experts, hidden_dim // block_k] when "
          "expert_scale_desc is "
          "given");
    } else {
      TORCH_CHECK(
          output_scales->size(0) == routes && input_scales->size(1) == output_scales->size(1),
          "remapped_hidden_states_scales must be [rows * topk, hidden_dim // block_k]");
    }
  } else {
    TORCH_CHECK(!output_scales.has_value(), "remapped_hidden_states_scales requires hidden_states_scales");
    TORCH_CHECK(!expert_scale_desc.has_value(), "expert_scale_desc requires hidden_states_scales");
  }
  if (expert_scale_desc.has_value()) {
    TORCH_CHECK(
        expert_scale_desc->scalar_type() == at::kInt && expert_scale_desc->dim() == 2 &&
            expert_scale_desc->size(0) == 2 && expert_scale_desc->size(1) == local_experts + 1,
        "expert_scale_desc must be a contiguous int32 [2, local experts + 1] tensor");
  }

  const at::DeviceGuard device_guard(input.device());
  auto queue = at::xpu::getCurrentXPUStream().queue();

  // Few rows cannot amortize the split path's extra launches (prefix, mapping
  // and scale-remap, plus the inverse-map allocation); use the fused kernels
  // there.
  constexpr int kSplitRowThreshold = 512;
  const bool use_split = num_rows > kSplitRowThreshold;
  torch::Tensor expert_cumsum;
  torch::Tensor permuted_to_unpermuted_row;
  if (use_split) {
    expert_cumsum = torch::empty_like(expert_counts);
    if (expert_scale_desc.has_value()) {
      permuted_to_unpermuted_row = torch::empty({routes}, expert_counts.options());
    }
  }

#define LAUNCH_REMAP_ROUTES(TA, TS, TopK)                                                                \
  sgl_kernel::moe::RemapHiddenStatesLauncher<TA, TS, TopK>(                                              \
      reinterpret_cast<TA*>(input.data_ptr()),                                                           \
      input_scales.has_value() ? reinterpret_cast<TS*>(input_scales->data_ptr()) : nullptr,              \
      reinterpret_cast<TA*>(output.data_ptr()),                                                          \
      output_scales.has_value() ? reinterpret_cast<TS*>(output_scales->data_ptr()) : nullptr,            \
      sgl_kernel::moe::ExpertMapping{                                                                    \
          expert_map.has_value() ? expert_map->data_ptr<int>() : nullptr,                                \
          static_cast<int>(total_experts),                                                               \
          static_cast<int>(local_experts),                                                               \
          static_cast<int>(local_expert_start)},                                                         \
      expert_counts.data_ptr<int>(),                                                                     \
      use_split ? expert_cumsum.data_ptr<int>() : nullptr,                                               \
      output_permutation.data_ptr<int>(),                                                                \
      use_split && expert_scale_desc.has_value() ? permuted_to_unpermuted_row.data_ptr<int>() : nullptr, \
      permuted_row_to_route.has_value() ? permuted_row_to_route->data_ptr<int>() : nullptr,              \
      topk_ids.data_ptr(),                                                                               \
      topk_ids.scalar_type() == at::kInt,                                                                \
      static_cast<int>(num_rows),                                                                        \
      static_cast<int>(hidden_size),                                                                     \
      block_k,                                                                                           \
      static_cast<int>(total_experts),                                                                   \
      static_cast<int>(local_experts),                                                                   \
      expert_scale_desc.has_value() ? expert_scale_desc->data_ptr<int>() : nullptr,                      \
      expert_plan.has_value() ? expert_plan->data_ptr<int>() : nullptr,                                  \
      use_split,                                                                                         \
      queue)

#define DISPATCH_REMAP_TOPK(TA, TS)    \
  switch (topk) {                      \
    case 1:                            \
      LAUNCH_REMAP_ROUTES(TA, TS, 1);  \
      break;                           \
    case 2:                            \
      LAUNCH_REMAP_ROUTES(TA, TS, 2);  \
      break;                           \
    case 3:                            \
      LAUNCH_REMAP_ROUTES(TA, TS, 3);  \
      break;                           \
    case 4:                            \
      LAUNCH_REMAP_ROUTES(TA, TS, 4);  \
      break;                           \
    case 6:                            \
      LAUNCH_REMAP_ROUTES(TA, TS, 6);  \
      break;                           \
    case 7:                            \
      LAUNCH_REMAP_ROUTES(TA, TS, 7);  \
      break;                           \
    case 8:                            \
      LAUNCH_REMAP_ROUTES(TA, TS, 8);  \
      break;                           \
    default:                           \
      LAUNCH_REMAP_ROUTES(TA, TS, 10); \
      break;                           \
  }

  const bool e8m0_scales = input_scales.has_value() && input_scales->scalar_type() == at::kFloat8_e8m0fnu;
  if (in_type == at::kBFloat16) {
    DISPATCH_REMAP_TOPK(sycl::ext::oneapi::bfloat16, float)
  } else if (in_type == at::kHalf) {
    DISPATCH_REMAP_TOPK(sycl::half, float)
  } else if (in_type == at::kFloat) {
    DISPATCH_REMAP_TOPK(float, float)
  } else if (in_type == at::kFloat8_e4m3fn) {
    if (!input_scales.has_value() || input_scales->scalar_type() == at::kFloat) {
      DISPATCH_REMAP_TOPK(uint8_t, float)
    } else {
      TORCH_CHECK(e8m0_scales, "hidden_states_scales must be float32 or float8_e8m0fnu");
      DISPATCH_REMAP_TOPK(uint8_t, uint8_t)
    }
  } else {
    TORCH_CHECK(e8m0_scales, "packed FP4 hidden_states requires float8_e8m0fnu hidden_states_scales");
    DISPATCH_REMAP_TOPK(uint8_t, uint8_t)
  }

#undef DISPATCH_REMAP_TOPK
#undef LAUNCH_REMAP_ROUTES
}
