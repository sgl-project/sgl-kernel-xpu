/***************************************************************************************************
 * Copyright (C) 2025 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *
 * 1. Redistributions of source code must retain the above copyright notice, this
 * list of conditions and the following disclaimer.
 *
 * 2. Redistributions in binary form must reproduce the above copyright notice,
 * this list of conditions and the following disclaimer in the documentation
 * and/or other materials provided with the distribution.
 *
 * 3. Neither the name of the copyright holder nor the names of its
 * contributors may be used to endorse or promote products derived from
 * this software without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
 * DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
 * FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
 * DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
 * SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
 * CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
 * OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 * OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 *
 **************************************************************************************************/
#include <ATen/ATen.h>
#include <c10/xpu/XPUStream.h>
#include <cutlass/float8.h>

#include <algorithm>
#include <sycl/sycl.hpp>

#include "MemoryAccess.h"
#include "SGLKernelPerf.h"
#include "SYCLHelpers.h"
#include "Utils.h"
#include "sgl_kernel_export.h"

// TODO: Remove this when sycl float8 is supported
using cutlass::float_e4m3_t;
using cutlass::float_e5m2_t;

static constexpr int sub_group_size = 32;
constexpr float eps = 1e-8f;

template <typename DST_DTYPE>
struct Fp8Max;
template <>
struct Fp8Max<float_e4m3_t> {
  static constexpr float value = 448.0f;
};
template <>
struct Fp8Max<float_e5m2_t> {
  static constexpr float value = 57344.0f;
};

template <typename T, typename DST_DTYPE, int VEC_SIZE>
class PerTensorQuantFP8Kernel {
 private:
  const T* input_;
  DST_DTYPE* output_;
  const float* scale_;
  int64_t num_elements_;

 public:
  PerTensorQuantFP8Kernel(const T* input, DST_DTYPE* output, const float* scale, int64_t num_elements)
      : input_(input), output_(output), scale_(scale), num_elements_(num_elements) {}

  [[sycl::reqd_sub_group_size(sub_group_size)]] void operator()(sycl::nd_item<1> item) const {
    constexpr float FP8_MAX = Fp8Max<DST_DTYPE>::value;
    const int64_t gid = item.get_global_id(0);
    const int64_t grid_size = item.get_global_range(0);
    const int64_t num_vec_elems = num_elements_ / VEC_SIZE;

    const float scale_val = 1.0f / (*scale_ + eps);
    using vec_type_in = vec_t<T, VEC_SIZE>;

    // Realize fp8 as uint8_t storage as sycl does not have native fp8 type currently
    // TODO: Remove this when sycl float8 is supported
    using output_storage_t = uint8_t;
    using vec_type_out = vec_t<output_storage_t, VEC_SIZE>;

    for (int64_t i = gid; i < num_vec_elems; i += grid_size) {
      const int64_t base_idx = i * VEC_SIZE;
      vec_type_in input_vec;
      input_vec.load(0, sycl::multi_ptr<const T, sycl::access::address_space::global_space>(input_ + base_idx));
      vec_type_out output_vec;

#pragma unroll
      for (int j = 0; j < VEC_SIZE; ++j) {
        // TODO: optimize the scalar multiplication ops
        float val = static_cast<float>(input_vec[j]) * scale_val;
        val = sycl::fmax(-FP8_MAX, sycl::fmin(val, FP8_MAX));
        DST_DTYPE fp8_val = static_cast<DST_DTYPE>(val);
        output_vec[j] = sycl::bit_cast<output_storage_t>(fp8_val);
      }
      // TODO: output_storage_t needs to be changed back to DST_DTYPE during store when fp8 type is supported in sycl
      output_vec.store(
          0,
          sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::yes>(
              reinterpret_cast<output_storage_t*>(output_ + base_idx)));
    }

    const int64_t remaining_start = num_vec_elems * VEC_SIZE;
    for (int64_t idx = remaining_start + gid; idx < num_elements_; idx += grid_size) {
      float val = static_cast<float>(input_[idx]) * scale_val;
      val = sycl::fmax(-FP8_MAX, sycl::fmin(val, FP8_MAX));
      output_[idx] = static_cast<DST_DTYPE>(val);
    }
  }
};

template <typename T, typename DST_DTYPE, int VEC_SIZE>
class PerTensorAbsMaxKernel {
 private:
  const T* input_;
  float* output_;
  int64_t num_elements_;

 public:
  PerTensorAbsMaxKernel(const T* input, float* output, int64_t num_elements)
      : input_(input), output_(output), num_elements_(num_elements) {}

  [[sycl::reqd_sub_group_size(sub_group_size)]] void operator()(sycl::nd_item<1> item) const {
    const int64_t gid = item.get_global_id(0);
    const int64_t grid_size = item.get_global_range(0);
    const int64_t num_vec_elems = num_elements_ / VEC_SIZE;

    using vec_type = vec_t<T, VEC_SIZE>;
    float max_value = 0.0f;

    for (int64_t i = gid; i < num_vec_elems; i += grid_size) {
      const int64_t base_idx = i * VEC_SIZE;
      vec_type input_vec;
      input_vec.load(0, sycl::multi_ptr<const T, sycl::access::address_space::global_space>(input_ + base_idx));

#pragma unroll
      for (int j = 0; j < VEC_SIZE; ++j) {
        const float val = sycl::fabs(static_cast<float>(input_vec[j]));
        max_value = sycl::fmax(max_value, val);
      }
    }

    const int64_t remaining_start = num_vec_elems * VEC_SIZE;
    for (int64_t idx = remaining_start + gid; idx < num_elements_; idx += grid_size) {
      const float val = sycl::fabs(static_cast<float>(input_[idx]));
      max_value = sycl::fmax(max_value, val);
    }

    // Block level max reduction
    max_value = sycl::reduce_over_group(item.get_group(), max_value, sycl::maximum<>());

    // Single thread updates global scale
    if (item.get_local_id(0) == 0) {
      const float local_scale = max_value / Fp8Max<DST_DTYPE>::value;
      sycl::atomic_ref<
          float,
          sycl::memory_order::acq_rel,
          sycl::memory_scope::device,
          sycl::access::address_space::global_space>
          atomic_scale(*output_);

      float global_scale = atomic_scale.load();
      while (global_scale < local_scale && !atomic_scale.compare_exchange_strong(global_scale, local_scale)) {
      }
    }
  }
};

SGL_KERNEL_EXPORT void
sgl_per_tensor_quant_fp8(at::Tensor input, at::Tensor output_q, at::Tensor output_s, bool is_static) {
  CHECK_INPUT(input);
  CHECK_INPUT(output_q);
  CHECK_INPUT(output_s);
  CHECK_DTYPES(input, at::kHalf, at::kBFloat16);
  CHECK_DTYPES(output_q, at::kFloat8_e4m3fn, at::kFloat8_e5m2);
  CHECK_DTYPE(at::kFloat, output_s);

  const int block_size = 256;
  const int64_t num_elements = input.numel();
  const int num_blocks =
      std::min((num_elements + block_size - 1) / block_size, is_static ? (int64_t)4096 : (int64_t)2048);

  auto& Q = dpcppGetCurrentQueue();
  sycl::range<1> global_range(num_blocks * block_size);
  sycl::range<1> local_range(block_size);

#if defined(CUTLASS_SYCL_PROFILING_ENABLED)
  // Per-tensor FP8 quant: one scale/mul per input element. Memory-bound.
  const double flops = static_cast<double>(input.numel());
  const double bytes = static_cast<double>(input.numel()) * static_cast<double>(input.element_size()) +
                       static_cast<double>(output_q.numel()) * static_cast<double>(output_q.element_size()) +
                       static_cast<double>(output_s.numel()) * static_cast<double>(output_s.element_size());
  auto profiling_queue = at::xpu::getCurrentXPUStream().queue();
  SGL_KERNEL_PERF_SCOPE("per_tensor_quant_fp8", profiling_queue, bytes, flops);
#endif

  // The stream queue is in-order, so the quant kernel observes the absmax result
  // without a host sync (keeps the dynamic path XPU-graph capturable).
#define LAUNCH_KERNEL(T, DST_DTYPE, VEC_SIZE)                                           \
  do {                                                                                  \
    if (!is_static) {                                                                   \
      auto kernel = PerTensorAbsMaxKernel<T, DST_DTYPE, VEC_SIZE>(                      \
          static_cast<T*>(input.data_ptr()), output_s.data_ptr<float>(), num_elements); \
      sycl_kernel_submit(global_range, local_range, Q, kernel);                         \
    }                                                                                   \
    auto kernel = PerTensorQuantFP8Kernel<T, DST_DTYPE, VEC_SIZE>(                      \
        static_cast<T*>(input.data_ptr()),                                              \
        static_cast<DST_DTYPE*>(output_q.data_ptr()),                                   \
        output_s.data_ptr<float>(),                                                     \
        num_elements);                                                                  \
    sycl_kernel_submit(global_range, local_range, Q, kernel);                           \
  } while (0)

  const bool is_e5m2 = output_q.scalar_type() == at::ScalarType::Float8_e5m2;
  AT_DISPATCH_REDUCED_FLOATING_TYPES(input.scalar_type(), "sgl_per_tensor_quant_fp8", [&] {
    using sycl_scalar_t = sycl_type_t<scalar_t>;

    int vec_size = preferred_vector_width(dpcppGetDeviceIdOfCurrentQueue(), sizeof(sycl_scalar_t));
    if (is_e5m2) {
      SGL_DISPATCH_VEC_SIZE(vec_size, [&] { LAUNCH_KERNEL(sycl_scalar_t, float_e5m2_t, VEC_SIZE); });
    } else {
      SGL_DISPATCH_VEC_SIZE(vec_size, [&] { LAUNCH_KERNEL(sycl_scalar_t, float_e4m3_t, VEC_SIZE); });
    }
  });

#undef LAUNCH_KERNEL
}
