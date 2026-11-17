// SPDX-License-Identifier: Apache-2.0
#include <ATen/ATen.h>
#include <c10/xpu/XPUStream.h>
#include <torch/all.h>

#include "SYCLHelpers.h"
#include "sgl_kernel_export.h"

namespace {

// Zero the output rows of routes without a local expert (mapping < 0); one
// sub-group per route, so routed rows cost one load each. Pairs with the fused
// GEMM2 + restore, which only writes routed rows.
struct ZeroUnroutedMoERows {
  static constexpr int Lanes = 16;
  static constexpr int Width = 256;
  const int32_t* mapping;
  uint32_t* output;
  int64_t words;
  int64_t routes;

  void operator() [[sycl::reqd_sub_group_size(Lanes)]] (sycl::nd_item<1> item) const {
    const int64_t route = item.get_global_id(0) / Lanes;
    if (route >= routes || mapping[route] >= 0) return;
    using Vector = sycl::vec<uint32_t, 4>;
    uint32_t* row = output + route * words;
    for (int64_t column = (item.get_local_id(0) % Lanes) * 4; column < words; column += Lanes * 4) {
      *reinterpret_cast<Vector*>(row + column) = Vector(0);
    }
  }
};

}  // namespace

SGL_KERNEL_EXPORT void zero_unrouted_moe_rows(const torch::Tensor& row_map, torch::Tensor& output) {
  TORCH_CHECK(output.dim() == 2 && output.is_contiguous() && row_map.is_contiguous(), "tensors must be contiguous");
  TORCH_CHECK(
      row_map.scalar_type() == at::kInt && row_map.numel() == output.size(0), "row_map must have one int32 per row");
  TORCH_CHECK(output.is_xpu() && row_map.device() == output.device(), "tensors must be on the same XPU");
  const int64_t bytes = output.size(1) * output.element_size();
  TORCH_CHECK(
      bytes % 16 == 0 && reinterpret_cast<uintptr_t>(output.data_ptr()) % 16 == 0,
      "row width and base pointer must be 16-byte aligned");
  const int64_t routes = output.size(0);
  if (routes == 0) return;
  const at::DeviceGuard guard(output.device());
  auto& queue = at::xpu::getCurrentXPUStream().queue();
  constexpr int width = ZeroUnroutedMoERows::Width;
  const int64_t items = routes * ZeroUnroutedMoERows::Lanes;
  sycl_kernel_submit(
      (items + width - 1) / width * width,
      width,
      queue,
      ZeroUnroutedMoERows{
          row_map.data_ptr<int32_t>(), reinterpret_cast<uint32_t*>(output.data_ptr()), bytes / 4, routes});
}
