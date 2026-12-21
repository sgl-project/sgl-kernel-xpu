#include <ATen/ATen.h>
#include <ATen/MemoryOverlap.h>
#include <c10/xpu/XPUStream.h>
#include <torch/all.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <sycl/sycl.hpp>
#include <type_traits>

#include "Norm.h"
#include "SGLKernelPerf.h"
#include "SYCLHelpers.h"
#include "Utils.h"
#include "VecUtils.h"
#include "sgl_kernel/aligned_vec.h"
#include "sgl_kernel_export.h"

namespace {

// [NB]: Unified 3D-grid row params
//   - maps 2D/3D/4D leading dims onto SYCL nd_range<3>
//   - groups (d0, d1, d2) so row offsets are pure int64 multiply-adds with zero
//     device integer division.
//   - flat tensors fold to (rows, 1, 1) with stride1 and stride2 of 0.
struct RowParams {
  int64_t plane;
  int64_t in_stride0, in_stride1, in_stride2;
  int64_t aux_stride0, aux_stride1, aux_stride2;
};

struct RowLayout {
  int64_t grid_d0, grid_d1, grid_d2;
  RowParams params;

  static RowLayout from_tensors(const at::Tensor& input, const at::Tensor& aux) {
    const int64_t ndim = input.dim();
    const int64_t plane = input.size(-1);
    if (ndim == 2) {
      return {input.size(0), 1, 1, {plane, input.stride(0), 0, 0, aux.stride(0), 0, 0}};
    }
    const int64_t d0 = input.size(0), d1 = input.size(1), d2 = (ndim == 4) ? input.size(2) : 1;
    const int64_t rows = d0 * d1 * d2;
    auto is_flat = [&](const at::Tensor& t) {
      if (ndim == 3) {
        return (d0 == 1) || (t.stride(0) == d1 * t.stride(1));
      }
      return ((d0 == 1) || (t.stride(0) == d1 * d2 * t.stride(2))) && ((d1 == 1) || (t.stride(1) == d2 * t.stride(2)));
    };
    if (is_flat(input) && is_flat(aux)) {
      return {rows, 1, 1, {plane, input.stride(ndim - 2), 0, 0, aux.stride(ndim - 2), 0, 0}};
    }
    const int64_t in_s2 = (ndim == 4) ? input.stride(2) : 0;
    const int64_t aux_s2 = (ndim == 4) ? aux.stride(2) : 0;
    return {d0, d1, d2, {plane, input.stride(0), input.stride(1), in_s2, aux.stride(0), aux.stride(1), aux_s2}};
  }
};

enum class NormKind {
  kRMSNorm,
  kGemmaRMSNorm,
  kFusedAddRMSNorm,
  kGemmaFusedAddRMSNorm,
};

template <NormKind Kind>
struct NormOp;

template <>
struct NormOp<NormKind::kRMSNorm> {
  static constexpr const char* name = "rmsnorm";
  static constexpr bool add_residual = false;
  static constexpr float weight_offset = 0.0f;
  static constexpr double flops_per_elem = 4.0;
};

template <>
struct NormOp<NormKind::kGemmaRMSNorm> {
  static constexpr const char* name = "gemma_rmsnorm";
  static constexpr bool add_residual = false;
  static constexpr float weight_offset = 1.0f;
  static constexpr double flops_per_elem = 5.0;
};

template <>
struct NormOp<NormKind::kFusedAddRMSNorm> {
  static constexpr const char* name = "fused_add_rmsnorm";
  static constexpr bool add_residual = true;
  static constexpr float weight_offset = 0.0f;
  static constexpr double flops_per_elem = 5.0;
};

template <>
struct NormOp<NormKind::kGemmaFusedAddRMSNorm> {
  static constexpr const char* name = "gemma_fused_add_rmsnorm";
  static constexpr bool add_residual = true;
  static constexpr float weight_offset = 1.0f;
  static constexpr double flops_per_elem = 6.0;
};

template <typename scalar_t, typename accscalar_t>
inline scalar_t apply_norm_weight(accscalar_t x, accscalar_t rstd, accscalar_t gamma, accscalar_t weight_offset) {
  return static_cast<scalar_t>(x * rstd * (gamma + weight_offset));
}

// Unified RMSNorm kernel:
// - `!AddResidual`: `x` is read-only input, `aux` is output.
// - `AddResidual`:  `x` is input overwritten in-place with normalized output, `aux` is in-place residual.
// - `ITERS == 0`:   uncached two-pass fallback for large/unbounded rows; `ITERS > 0` caches `ITERS` vectors in
// registers.
// - `weight_offset`: runtime scalar (0.0 for RMSNorm, 1.0 for Gemma) to avoid 2x AOT binaries.
template <typename scalar_t, typename weight_t, int vec_size, int ITERS, bool AddResidual>
struct RMSNormKernel {
  static constexpr bool kCacheInputs = ITERS > 0;
  using accscalar_t = acc_type<scalar_t>;
  using vec_t = aligned_vec<scalar_t, vec_size>;
  static constexpr int kWeightLoadVec =
      (sizeof(weight_t) * vec_size > 16 && vec_size % 2 == 0) ? (vec_size / 2) : vec_size;
  using weight_vec_t = aligned_vec<weight_t, kWeightLoadVec>;

  scalar_t* x;
  scalar_t* aux;
  const weight_t* weight;
  accscalar_t eps;
  accscalar_t weight_offset;
  RowParams params;

  [[sycl::reqd_sub_group_size(at::native::xpu::NUM_REDUCE_STAGES)]] void operator()(sycl::nd_item<3> item) const {
    const int64_t d0 = static_cast<int64_t>(item.get_group(0));
    const int64_t d1 = static_cast<int64_t>(item.get_group(1));
    const int64_t d2 = static_cast<int64_t>(item.get_group(2));
    const int64_t x_off = d0 * params.in_stride0 + d1 * params.in_stride1 + d2 * params.in_stride2;
    const int64_t aux_off = d0 * params.aux_stride0 + d1 * params.aux_stride1 + d2 * params.aux_stride2;

    const int64_t lid = static_cast<int64_t>(item.get_local_id(2));
    const int64_t wg_size = static_cast<int64_t>(item.get_local_range(2));
    const int64_t plane = params.plane;
    scalar_t* out_base = AddResidual ? (x + x_off) : (aux + aux_off);

    auto load_and_acc = [&](int64_t plane_offset, accscalar_t& sum_sq) -> vec_t {
      vec_t x_val = *reinterpret_cast<const vec_t*>(x + x_off + plane_offset);
      if constexpr (AddResidual) {
        vec_t res_val = *reinterpret_cast<const vec_t*>(aux + aux_off + plane_offset);
#pragma unroll
        for (int v = 0; v < vec_size; ++v) {
          x_val[v] = static_cast<scalar_t>(static_cast<accscalar_t>(x_val[v]) + static_cast<accscalar_t>(res_val[v]));
        }
        *reinterpret_cast<vec_t*>(aux + aux_off + plane_offset) = x_val;
      }
#pragma unroll
      for (int v = 0; v < vec_size; ++v) {
        const accscalar_t f = static_cast<accscalar_t>(x_val[v]);
        sum_sq += f * f;
      }
      return x_val;
    };

    auto scale_and_store = [&](int64_t plane_offset, const vec_t& x_val, accscalar_t rstd) {
      vec_t y_val;
      if constexpr (kWeightLoadVec == vec_size) {
        const weight_vec_t gamma_val = *reinterpret_cast<const weight_vec_t*>(weight + plane_offset);
#pragma unroll
        for (int v = 0; v < vec_size; ++v) {
          y_val[v] = apply_norm_weight<scalar_t>(
              static_cast<accscalar_t>(x_val[v]), rstd, static_cast<accscalar_t>(gamma_val[v]), weight_offset);
        }
      } else {
        const weight_vec_t gamma0 = *reinterpret_cast<const weight_vec_t*>(weight + plane_offset);
        const weight_vec_t gamma1 = *reinterpret_cast<const weight_vec_t*>(weight + plane_offset + kWeightLoadVec);
#pragma unroll
        for (int v = 0; v < kWeightLoadVec; ++v) {
          y_val[v] = apply_norm_weight<scalar_t>(
              static_cast<accscalar_t>(x_val[v]), rstd, static_cast<accscalar_t>(gamma0[v]), weight_offset);
          y_val[v + kWeightLoadVec] = apply_norm_weight<scalar_t>(
              static_cast<accscalar_t>(x_val[v + kWeightLoadVec]),
              rstd,
              static_cast<accscalar_t>(gamma1[v]),
              weight_offset);
        }
      }
      *reinterpret_cast<vec_t*>(out_base + plane_offset) = y_val;
    };

    accscalar_t sum_sq = 0;
    vec_t reg[kCacheInputs ? ITERS : 1];

    if constexpr (kCacheInputs) {
#pragma unroll
      for (int it = 0; it < ITERS; ++it) {
        const int64_t plane_offset = (static_cast<int64_t>(it) * wg_size + lid) * vec_size;
        if (plane_offset < plane) {
          reg[it] = load_and_acc(plane_offset, sum_sq);
        }
      }
    } else {
      for (int64_t plane_offset = lid * vec_size; plane_offset < plane; plane_offset += wg_size * vec_size) {
        load_and_acc(plane_offset, sum_sq);
      }
    }

    sum_sq = sycl::reduce_over_group(item.get_group(), sum_sq, sycl::plus<accscalar_t>());
    sum_sq = sum_sq < static_cast<accscalar_t>(0) ? static_cast<accscalar_t>(0) : sum_sq;
    const accscalar_t rstd =
        Numerics<accscalar_t>::rsqrt(sum_sq / static_cast<accscalar_t>(plane) + static_cast<accscalar_t>(eps));

    if constexpr (kCacheInputs) {
#pragma unroll
      for (int it = 0; it < ITERS; ++it) {
        const int64_t plane_offset = (static_cast<int64_t>(it) * wg_size + lid) * vec_size;
        if (plane_offset < plane) {
          scale_and_store(plane_offset, reg[it], rstd);
        }
      }
    } else {
      // Uncached AddResidual reloads the updated sum from `aux` (residual), since `x` still holds the un-summed input.
      const scalar_t* src_base = AddResidual ? (aux + aux_off) : (x + x_off);
      for (int64_t plane_offset = lid * vec_size; plane_offset < plane; plane_offset += wg_size * vec_size) {
        const vec_t x_val = *reinterpret_cast<const vec_t*>(src_base + plane_offset);
        scale_and_store(plane_offset, x_val, rstd);
      }
    }
  }
};

constexpr int kMaxNormCachedIters = 4;

// Cached one-WG-per-row sizing shared across all 4 main RMSNorm entries.
inline int32_t compute_row_wg_size(int64_t batch, int64_t plane, int vec_size) {
  constexpr int kSgSize = at::native::xpu::NUM_REDUCE_STAGES;
  const DeviceId dev_id = current_device_id();
  const auto& info = get_device_info(dev_id);
  const int device_max_wg = static_cast<int>(info.max_work_group_size);
  const int total_resource =
      static_cast<int>(info.max_work_items_per_tile) / static_cast<int>(info.max_sub_group_size) * kSgSize;

  const int64_t plane_vecs = (plane + vec_size - 1) / vec_size;
  const int rows_per_wave = at::native::xpu::wide_rows_per_wave(info);

  // Clamp only for WG sizing heuristic; kernel offsets/strides stay 64-bit (int64_t).
  const int clamped_vecs = static_cast<int>(std::min<int64_t>(plane_vecs, std::numeric_limits<int>::max()));
  const int clamped_batch = static_cast<int>(std::min<int64_t>(batch, std::numeric_limits<int>::max()));
  const int clamped_plane = static_cast<int>(std::min<int64_t>(plane, std::numeric_limits<int>::max()));

  const int max_wg = at::native::xpu::max_workgroup_for_row(device_max_wg, clamped_vecs, clamped_batch, rows_per_wave);
  const int wg = static_cast<int>(std::min<int64_t>(((plane_vecs + kSgSize - 1) / kSgSize) * kSgSize, max_wg));
  // Defined in Norm.h: halves `wg` to fit >= batch/2 concurrent WGs on device while keeping
  // per-item passes <= kMaxNormCachedIters; additionally allow one 512->256 step when iters <= 4
  // so wide-hidden medium batches (e.g. 128x10240/16384) double WG occupancy via ITERS=0 reload
  // without halving 256->128 on 512/1024x8192.
  int out_wg = at::native::xpu::NormConfig::occupancy_limited_workgroup(
      wg, clamped_plane, vec_size, clamped_batch, total_resource, kMaxNormCachedIters);
  if (out_wg == 512 && (total_resource / out_wg) < (clamped_batch >> 1)) {
    const int64_t iters =
        (plane + static_cast<int64_t>(out_wg) * vec_size - 1) / (static_cast<int64_t>(out_wg) * vec_size);
    if (iters <= kMaxNormCachedIters) {
      out_wg >>= 1;
    }
  }
  return out_wg;
}

template <typename scalar_t, typename weight_t, bool AddResidual>
void submit_rmsnorm(
    sycl::queue& queue,
    int vec_size,
    int32_t wg_size,
    scalar_t* x,
    scalar_t* aux,
    const weight_t* weight,
    acc_type<scalar_t> eps,
    acc_type<scalar_t> weight_offset,
    const RowLayout& layout) {
  constexpr int kMaxVec = max_vec_size<scalar_t>();
  const int64_t plane = layout.params.plane;
  const int64_t iters =
      (plane + static_cast<int64_t>(wg_size) * vec_size - 1) / (static_cast<int64_t>(wg_size) * vec_size);
  const sycl::range<3> local_range{1, 1, static_cast<size_t>(wg_size)};
  const sycl::range<3> global_range{
      static_cast<size_t>(layout.grid_d0),
      static_cast<size_t>(layout.grid_d1),
      static_cast<size_t>(layout.grid_d2) * static_cast<size_t>(wg_size)};

#define SUBMIT_RMSNORM_CASE(VEC, ITERS) \
  sycl_kernel_submit(                   \
      global_range,                     \
      local_range,                      \
      queue,                            \
      RMSNormKernel<scalar_t, weight_t, VEC, ITERS, AddResidual>{x, aux, weight, eps, weight_offset, layout.params})

#define DISPATCH_RMSNORM_ITERS(VEC)                  \
  do {                                               \
    if (iters <= 1) {                                \
      SUBMIT_RMSNORM_CASE(VEC, 1);                   \
    } else if (iters <= kMaxNormCachedIters) {       \
      SUBMIT_RMSNORM_CASE(VEC, kMaxNormCachedIters); \
    } else {                                         \
      SUBMIT_RMSNORM_CASE(VEC, 0);                   \
    }                                                \
  } while (0)

  DISPATCH_ALIGNED_VEC_SIZE(kMaxVec, vec_size, [&] {
    if constexpr (VEC_SIZE == 2) {
      TORCH_INTERNAL_ASSERT(false, "Unsupported vector size: ", VEC_SIZE);
    } else {
      DISPATCH_RMSNORM_ITERS(VEC_SIZE);
    }
  });

#undef DISPATCH_RMSNORM_ITERS
#undef SUBMIT_RMSNORM_CASE
}

// Preconditions: x/aux are 2D–4D last-dim contiguous on the same XPU device/dtype, weight is 1D
// last-dim contiguous of size x.size(-1) in x's dtype or fp32. Writable `aux` (output/residual)
// must not contain broadcast/stride-0 internal overlap and `x`/`aux` must not partially overlap
// (unchecked at host to match FlashInfer/SGLang CUDA).
template <NormKind Kind>
void launch_norm(at::Tensor& x, at::Tensor& aux, const at::Tensor& weight, double eps) {
  constexpr const char* kOpName = NormOp<Kind>::name;

  TORCH_CHECK(x.dim() >= 2 && x.dim() <= 4, kOpName, ": input must be 2D, 3D, or 4D, got ", x.dim(), "D");
  CHECK_DIM(1, weight);
  CHECK_EQ(weight.size(0), x.size(-1));
  CHECK_LAST_DIM_CONTIGUOUS(weight);
  CHECK_LAST_DIM_CONTIGUOUS(x);
  CHECK_LAST_DIM_CONTIGUOUS(aux);
  TORCH_CHECK(weight.device() == x.device() && aux.device() == x.device(), kOpName, ": tensors must be on same device");
  CHECK_SAME_SHAPE(aux, x);
  TORCH_CHECK(aux.scalar_type() == x.scalar_type(), kOpName, ": tensor dtypes must match input");

  if (x.numel() == 0) {
    return;
  }

  const int64_t N = x.size(-1);
  const int64_t M = x.numel() / N;
  c10::DeviceGuard guard(x.device());
  auto queue = at::xpu::getCurrentXPUStream().queue();
  const RowLayout layout = RowLayout::from_tensors(x, aux);

#if defined(CUTLASS_SYCL_PROFILING_ENABLED)
  const double flops = NormOp<Kind>::flops_per_elem * static_cast<double>(M) * static_cast<double>(N);
  const double row_bytes = static_cast<double>(M) * static_cast<double>(N) *
                           (static_cast<double>(x.element_size()) + static_cast<double>(aux.element_size()));
  const double bytes = (NormOp<Kind>::add_residual ? 2.0 : 1.0) * row_bytes +
                       static_cast<double>(N) * static_cast<double>(weight.element_size());
  SGL_KERNEL_PERF_SCOPE(kOpName, queue, bytes, flops);
#endif

  AT_DISPATCH_FLOATING_TYPES_V2(x.scalar_type(), kOpName, [&]() {
    using input_t = scalar_t;
    using acc_t = acc_type<input_t>;
    AT_DISPATCH_WEIGHT_TYPES(input_t, weight.scalar_type(), kOpName, [&]() {
      input_t* x_ptr = x.data_ptr<input_t>();
      input_t* aux_ptr = aux.data_ptr<input_t>();
      const weight_t* w_ptr = weight.data_ptr<weight_t>();
      const acc_t weight_offset = static_cast<acc_t>(NormOp<Kind>::weight_offset);
      constexpr int kMaxVec = max_vec_size<input_t>();
      int vec_size = get_vec_size(kMaxVec, {x, aux});
      if constexpr (sizeof(weight_t) > sizeof(input_t)) {
        const int w_vec = get_vec_size<weight_t>({weight});
        if (w_vec < max_vec_size<weight_t>()) {
          vec_size = std::min(vec_size, w_vec);
        }
      } else {
        vec_size = std::min(vec_size, get_vec_size(kMaxVec, {weight}));
      }
      // VEC = 2 is pruned to reduce AOT .so size; keep {1, 4, 8}.
      if (vec_size == 2) {
        vec_size = 1;
      }
      while (vec_size > 1 && (N / vec_size) < at::native::xpu::NUM_REDUCE_STAGES) {
        vec_size = (vec_size == 4) ? 1 : (vec_size >> 1);
      }
      const int32_t wg_size = compute_row_wg_size(M, N, vec_size);
      submit_rmsnorm<input_t, weight_t, NormOp<Kind>::add_residual>(
          queue, vec_size, wg_size, x_ptr, aux_ptr, w_ptr, static_cast<acc_t>(eps), weight_offset, layout);
    });
  });
}

// One work-group per (row, group) pair of group_size elements; weights are loaded together with the input so their
// latency overlaps the reduction.
template <typename scalar_t, int vec_size, int ITERS>
struct GroupedGemmaRMSNormKernel {
  using accscalar_t = acc_type<scalar_t>;
  using vec_t = aligned_vec<scalar_t, vec_size>;

  const scalar_t* input;
  const scalar_t* weight;
  scalar_t* output;
  uint32_t group_size;
  uint32_t num_groups;
  accscalar_t eps;

  [[sycl::reqd_sub_group_size(at::native::xpu::NUM_REDUCE_STAGES)]] void operator()(sycl::nd_item<1> item) const {
    const uint32_t wg = item.get_group(0);
    const uint32_t lid = item.get_local_id(0);
    const uint32_t wg_size = item.get_local_range(0);
    const uint32_t num_vecs = group_size / vec_size;
    const vec_t* x = reinterpret_cast<const vec_t*>(input + static_cast<int64_t>(wg) * group_size);
    vec_t* y = reinterpret_cast<vec_t*>(output + static_cast<int64_t>(wg) * group_size);
    const vec_t* w = reinterpret_cast<const vec_t*>(weight + static_cast<int64_t>(wg % num_groups) * group_size);

    vec_t reg[ITERS];
    vec_t wreg[ITERS];
    accscalar_t sum_sq = 0;
#pragma unroll
    for (int it = 0; it < ITERS; ++it) {
      const uint32_t idx = it * wg_size + lid;
      if (idx < num_vecs) {
        reg[it] = x[idx];
        wreg[it] = w[idx];
#pragma unroll
        for (int i = 0; i < vec_size; ++i) {
          const accscalar_t f = static_cast<accscalar_t>(reg[it][i]);
          sum_sq += f * f;
        }
      }
    }
    sum_sq = sycl::reduce_over_group(item.get_group(), sum_sq, sycl::plus<accscalar_t>());
    const accscalar_t rstd = sycl::rsqrt(sum_sq / static_cast<accscalar_t>(group_size) + eps);
#pragma unroll
    for (int it = 0; it < ITERS; ++it) {
      const uint32_t idx = it * wg_size + lid;
      if (idx < num_vecs) {
        vec_t out;
#pragma unroll
        for (int i = 0; i < vec_size; ++i) {
          out[i] = apply_norm_weight<scalar_t>(
              static_cast<accscalar_t>(reg[it][i]), rstd, static_cast<accscalar_t>(wreg[it][i]), accscalar_t{1.0});
        }
        y[idx] = out;
      }
    }
  }
};

// Past 4 register-cached passes a wider work-group is faster than more passes per thread.
constexpr int kMaxGroupedIters = 4;
constexpr int64_t kMaxGroupedWorkGroupSize = 512;

template <typename scalar_t>
void launch_grouped_gemma_rmsnorm(
    const at::Tensor& input,
    const at::Tensor& weight,
    at::Tensor& output,
    int64_t rows,
    int64_t group_size,
    int64_t num_groups,
    double eps) {
  constexpr int kVec = 16 / sizeof(scalar_t);
  const int64_t vecs = group_size / kVec;
  const int64_t min_iters = div_up<int64_t>(vecs, 256);
  auto queue = at::xpu::getCurrentXPUStream().queue();

#define SUBMIT_GROUPED_GEMMA(ITERS)                                                                          \
  do {                                                                                                       \
    const int64_t wg_size =                                                                                  \
        std::min<int64_t>(kMaxGroupedWorkGroupSize, div_up(div_up(vecs, int64_t{ITERS}), int64_t{16}) * 16); \
    const sycl::range<1> local_range{static_cast<size_t>(wg_size)};                                          \
    const sycl::range<1> global_range{static_cast<size_t>(rows) * static_cast<size_t>(wg_size)};             \
    GroupedGemmaRMSNormKernel<scalar_t, kVec, ITERS> kfn{                                                    \
        input.data_ptr<scalar_t>(),                                                                          \
        weight.data_ptr<scalar_t>(),                                                                         \
        output.data_ptr<scalar_t>(),                                                                         \
        static_cast<uint32_t>(group_size),                                                                   \
        static_cast<uint32_t>(num_groups),                                                                   \
        static_cast<acc_type<scalar_t>>(eps)};                                                               \
    sycl_kernel_submit(global_range, local_range, queue, kfn);                                               \
  } while (0)

  if (min_iters <= 1) {
    SUBMIT_GROUPED_GEMMA(1);
  } else if (min_iters <= 2) {
    SUBMIT_GROUPED_GEMMA(2);
  } else {
    SUBMIT_GROUPED_GEMMA(kMaxGroupedIters);
  }

#undef SUBMIT_GROUPED_GEMMA
}

}  // namespace

namespace at::native::xpu {

SGL_KERNEL_EXPORT void rmsnorm(at::Tensor& output, at::Tensor& input, at::Tensor& weight, double eps) {
  launch_norm<NormKind::kRMSNorm>(input, output, weight, eps);
}

SGL_KERNEL_EXPORT void fused_add_rmsnorm(at::Tensor input, at::Tensor residual, at::Tensor weight, double eps) {
  launch_norm<NormKind::kFusedAddRMSNorm>(input, residual, weight, eps);
}

SGL_KERNEL_EXPORT void gemma_rmsnorm(at::Tensor& output, at::Tensor& input, at::Tensor& weight, double eps) {
  launch_norm<NormKind::kGemmaRMSNorm>(input, output, weight, eps);
}

SGL_KERNEL_EXPORT void
gemma_fused_add_rmsnorm(at::Tensor& input, at::Tensor& residual, at::Tensor& weight, double eps) {
  launch_norm<NormKind::kGemmaFusedAddRMSNorm>(input, residual, weight, eps);
}

// Gemma RMSNorm with the variance computed per group_size slice of the last dim.
SGL_KERNEL_EXPORT void
grouped_gemma_rmsnorm(at::Tensor& output, at::Tensor& input, at::Tensor& weight, double eps, int64_t group_size) {
  CHECK_INPUT(input);
  CHECK_INPUT(weight);
  CHECK_INPUT(output);
  TORCH_CHECK(input.dim() >= 1, "input must have at least 1 dim");
  CHECK_SAME_SHAPE(output, input);
  const auto st = input.scalar_type();
  TORCH_CHECK(st == at::kBFloat16 || st == at::kHalf, "grouped_gemma_rmsnorm supports bfloat16 and float16, got ", st);
  TORCH_CHECK(output.scalar_type() == st, "output dtype must match input");
  TORCH_CHECK(weight.scalar_type() == st, "weight dtype must match input");
  constexpr int64_t kVecElems = 8;
  TORCH_CHECK(group_size > 0 && group_size % kVecElems == 0, "group_size must be a positive multiple of ", kVecElems);
  constexpr int64_t kMaxGroupSize = kMaxGroupedIters * kMaxGroupedWorkGroupSize * kVecElems;
  TORCH_CHECK(
      group_size <= kMaxGroupSize,
      "grouped_gemma_rmsnorm: group_size ",
      group_size,
      " is too large (max ",
      kMaxGroupSize,
      ")");

  const int64_t hidden = input.size(-1);
  TORCH_CHECK(hidden % group_size == 0, "hidden size ", hidden, " must be divisible by group_size ", group_size);
  CHECK_SHAPE(weight, hidden);
  TORCH_CHECK(
      weight.device() == input.device() && output.device() == input.device(),
      "input, weight and output must be on the same device");
  CHECK_ALIGNMENT(16, input);
  CHECK_ALIGNMENT(16, weight);
  CHECK_ALIGNMENT(16, output);

  if (input.numel() == 0) {
    return;
  }
  at::assert_no_partial_overlap(output, input);
  at::assert_no_overlap(output, weight);
  TORCH_CHECK(
      input.numel() <= std::numeric_limits<int32_t>::max(),
      "grouped_gemma_rmsnorm: input is too large (",
      input.numel(),
      " elements)");

  const int64_t M = input.numel() / group_size;
  c10::DeviceGuard guard(input.device());
  AT_DISPATCH_REDUCED_FLOATING_TYPES(st, "grouped_gemma_rmsnorm", [&]() {
    launch_grouped_gemma_rmsnorm<scalar_t>(input, weight, output, M, group_size, hidden / group_size, eps);
  });
}

}  // namespace at::native::xpu
