// Per-call helpers for the deepklox MoE grouped GEMM (python/sgl_kernel/moe.py):
// the A-scale surface packer and per-token FP8 activation quantization. Each is
// one kernel launch with no host sync; built from torch ops they cost
// milliseconds per call, and torch's advanced indexing at surface sizes loses
// the device on CRI.
#include <ATen/ATen.h>
#include <c10/util/Float8_e4m3fn.h>
#include <c10/xpu/XPUStream.h>
#include <torch/all.h>

#include <sycl/sycl.hpp>

#include "SYCLHelpers.h"
#include "Utils.h"
#include "sgl_kernel_export.h"

namespace {

constexpr int kScaleAlign = 64;  // cutlass::moe::kScaleAlign
constexpr int kPackWorkGroup = 256;
constexpr int kMaxExperts = 4096;

// Fills deepklox's dynamic-M A-scale surface. Expert e owns
// scale_k * round_up(m_counts[e], 64) entries in which (row j, k) sits at
// j + k * padded_e; padding and the tail past the last expert are zero. Every
// work-group scans the counts into local memory, then each work-item writes
// one surface entry, gathered from its (expert, row, k) source.
template <typename T>
struct PackAScalesKernel : public __SYCL_KER_CONFIG_CONVENTION__ {
  PackAScalesKernel(
      const T* src, const int32_t* counts, T* surface, int64_t surface_len, int num_experts, int scale_k, int src_k)
      : src_(src),
        counts_(counts),
        surface_(surface),
        surface_len_(surface_len),
        num_experts_(num_experts),
        scale_k_(scale_k),
        src_k_(src_k) {}

  void sycl_ker_config_convention(sycl::handler& cgh) {
    block_end_ = sycl::local_accessor<int64_t, 1>(num_experts_, cgh);
    row_start_ = sycl::local_accessor<int64_t, 1>(num_experts_, cgh);
  }

  void operator()(sycl::nd_item<1> item) const {
    auto group = item.get_group();
    const int lid = item.get_local_id(0);
    const int wg = item.get_local_range(0);
    int64_t padded_carry = 0, row_carry = 0;
    for (int base = 0; base < num_experts_; base += wg) {
      const int e = base + lid;
      const int64_t count = e < num_experts_ ? counts_[e] : 0;
      const int64_t padded = (count + kScaleAlign - 1) / kScaleAlign * kScaleAlign;
      const int64_t padded_incl = sycl::inclusive_scan_over_group(group, padded, sycl::plus<int64_t>());
      const int64_t row_excl = sycl::exclusive_scan_over_group(group, count, sycl::plus<int64_t>());
      if (e < num_experts_) {
        block_end_[e] = padded_carry + padded_incl;  // in padded rows
        row_start_[e] = row_carry + row_excl;
      }
      padded_carry += sycl::reduce_over_group(group, padded, sycl::plus<int64_t>());
      row_carry += sycl::reduce_over_group(group, count, sycl::plus<int64_t>());
    }
    sycl::group_barrier(group);

    const int64_t pos = item.get_global_id(0);
    if (pos >= surface_len_) return;
    // First expert whose block ends past pos; empty experts own no entries.
    int lo = 0, hi = num_experts_;
    while (lo < hi) {
      const int mid = (lo + hi) / 2;
      if (block_end_[mid] * scale_k_ > pos)
        hi = mid;
      else
        lo = mid + 1;
    }
    T value = T(0);
    if (lo < num_experts_) {
      const int64_t padded = (static_cast<int64_t>(counts_[lo]) + kScaleAlign - 1) / kScaleAlign * kScaleAlign;
      const int64_t local = pos - (block_end_[lo] - padded) * scale_k_;
      const int64_t k = local / padded;
      const int64_t j = local % padded;
      if (j < counts_[lo]) value = src_[(row_start_[lo] + j) * src_k_ + (src_k_ == 1 ? 0 : k)];
    }
    surface_[pos] = value;
  }

  const T* src_;
  const int32_t* counts_;
  T* surface_;
  int64_t surface_len_;
  int num_experts_;
  int scale_k_;
  int src_k_;
  sycl::local_accessor<int64_t, 1> block_end_;
  sycl::local_accessor<int64_t, 1> row_start_;
};

// One work-group per row: FP8 e4m3 values with one power-of-two (E8M0) scale,
// 2^ceil(log2(max|x| / 448)), written as its biased exponent byte.
template <typename scalar_t>
struct QuantFp8PerTokenKernel {
  QuantFp8PerTokenKernel(const scalar_t* x, c10::Float8_e4m3fn* q, uint8_t* scale, int64_t k)
      : x_(x), q_(q), scale_(scale), k_(k) {}

  void operator()(sycl::nd_item<1> item) const {
    const int64_t row = item.get_group(0);
    const int lid = item.get_local_id(0);
    const int wg = item.get_local_range(0);
    const scalar_t* x = x_ + row * k_;
    float amax = 0.f;
    for (int64_t i = lid; i < k_; i += wg)
      amax = sycl::fmax(amax, sycl::fabs(static_cast<float>(x[i])));
    amax = sycl::reduce_over_group(item.get_group(), amax, sycl::maximum<float>());
    // ceil(log2(v)) from frexp, exactly: v = m * 2^e with m in [0.5, 1).
    const float v = sycl::fmax(amax, 1e-10f) / 448.f;
    int e;
    const float m = sycl::frexp(v, &e);
    const int exponent = (m == 0.5f) ? e - 1 : e;
    const float inv_scale = sycl::ldexp(1.f, -exponent);
    c10::Float8_e4m3fn* q = q_ + row * k_;
    for (int64_t i = lid; i < k_; i += wg)
      q[i] = c10::Float8_e4m3fn(sycl::clamp(static_cast<float>(x[i]) * inv_scale, -448.f, 448.f));
    if (lid == 0) scale_[row] = static_cast<uint8_t>(exponent + 127);
  }

  const scalar_t* x_;
  c10::Float8_e4m3fn* q_;
  uint8_t* scale_;
  int64_t k_;
};

}  // namespace

SGL_KERNEL_EXPORT void deepklox_pack_a_scales(
    const torch::Tensor& a_scale,   // [rows, src_k] or [rows]; 1- or 4-byte elements
    const torch::Tensor& m_counts,  // [num_experts] int32, device
    int64_t scale_k,                // stored entries per row in the surface
    torch::Tensor& surface)         // [surface_len], same element size as a_scale
{
  TORCH_CHECK(a_scale.is_contiguous() && surface.is_contiguous(), "a_scale and surface must be contiguous");
  TORCH_CHECK(m_counts.scalar_type() == at::kInt && m_counts.dim() == 1 && m_counts.is_contiguous());
  TORCH_CHECK(a_scale.element_size() == surface.element_size(), "a_scale and surface element sizes differ");
  TORCH_CHECK(a_scale.dim() == 1 || a_scale.dim() == 2, "a_scale must be [rows] or [rows, scale_k]");
  const int num_experts = m_counts.numel();
  TORCH_CHECK(num_experts > 0 && num_experts <= kMaxExperts, "num_experts must be in [1, ", kMaxExperts, "]");
  const int src_k = a_scale.dim() == 1 ? 1 : a_scale.size(1);
  TORCH_CHECK(src_k == 1 || src_k == scale_k, "a_scale has ", src_k, " entries per row, the surface ", scale_k);
  const int64_t surface_len = surface.numel();
  if (surface_len == 0) return;

  auto queue = at::xpu::getCurrentXPUStream().queue();
  const int64_t groups = (surface_len + kPackWorkGroup - 1) / kPackWorkGroup;
  sycl::range<1> global(groups * kPackWorkGroup), local(kPackWorkGroup);
  const int32_t* counts = m_counts.data_ptr<int32_t>();
  if (a_scale.element_size() == 1) {
    PackAScalesKernel<uint8_t> kernel(
        static_cast<const uint8_t*>(a_scale.data_ptr()),
        counts,
        static_cast<uint8_t*>(surface.data_ptr()),
        surface_len,
        num_experts,
        scale_k,
        src_k);
    sycl_kernel_submit(global, local, queue, kernel);
  } else {
    TORCH_CHECK(a_scale.element_size() == 4, "a_scale must have 1- or 4-byte elements");
    PackAScalesKernel<float> kernel(
        static_cast<const float*>(a_scale.data_ptr()),
        counts,
        static_cast<float*>(surface.data_ptr()),
        surface_len,
        num_experts,
        scale_k,
        src_k);
    sycl_kernel_submit(global, local, queue, kernel);
  }
}

SGL_KERNEL_EXPORT void deepklox_quant_fp8_per_token(
    const torch::Tensor& input,   // [rows, k] bf16 / fp16 / fp32
    torch::Tensor& output_q,      // [rows, k] float8_e4m3fn
    torch::Tensor& output_scale)  // [rows] uint8 E8M0 exponent bytes
{
  TORCH_CHECK(input.dim() == 2 && input.is_contiguous(), "input must be a contiguous [rows, k] tensor");
  TORCH_CHECK(output_q.scalar_type() == at::kFloat8_e4m3fn && output_q.sizes() == input.sizes());
  TORCH_CHECK(output_scale.scalar_type() == at::kByte && output_scale.numel() == input.size(0));
  // The kernel writes both outputs as flat arrays.
  TORCH_CHECK(output_q.is_contiguous() && output_scale.is_contiguous(), "output_q and output_scale must be contiguous");
  const int64_t rows = input.size(0), k = input.size(1);
  if (rows == 0) return;
  auto queue = at::xpu::getCurrentXPUStream().queue();
  const int wg = 256;
  sycl::range<1> global(rows * wg), local(wg);
  AT_DISPATCH_FLOATING_TYPES_V2(input.scalar_type(), "deepklox_quant_fp8_per_token", [&] {
    QuantFp8PerTokenKernel<scalar_t> kernel(
        input.data_ptr<scalar_t>(), output_q.data_ptr<c10::Float8_e4m3fn>(), output_scale.data_ptr<uint8_t>(), k);
    sycl_kernel_submit(global, local, queue, kernel);
  });
}
