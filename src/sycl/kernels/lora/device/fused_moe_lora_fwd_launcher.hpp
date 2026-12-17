/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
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
/*!
  \file
  \brief Lifecycle launcher of the fused MoE LoRA kernel (kernel/xe_fused_moe_lora_fwd_kernel.hpp),
         the counterpart of GroupGemmLoraFwd (group_gemm_lora_launcher.hpp) for a kernel composed
         from CuTe-level collectives instead of sycl-tla's GemmUniversal.

  Public surface (mirrors GroupGemmLoraFwd):
    - can_implement(args)     -- static; kernel-level feasibility check
    - initialize(args)        -- build Params (no workspace: the kernel needs none)
    - run(queue)              -- launch on `queue` (the caller's current XPU queue)
    - run(args, queue)        -- initialize + run in one shot
*/

#pragma once

#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <sycl/sycl.hpp>

#include "cutlass/cutlass.h"

namespace at::native::xpu {

template <class Kernel>
struct FusedMoeLoraFwdKernelName;

template <class Kernel_>
class FusedMoeLoraFwdLauncher {
 public:
  using Kernel = Kernel_;
  using Arguments = typename Kernel::Arguments;
  using Params = typename Kernel::Params;

  static cutlass::Status can_implement(Arguments const& args) {
    return Kernel::can_implement(args) ? cutlass::Status::kSuccess : cutlass::Status::kErrorInvalidProblem;
  }

  cutlass::Status initialize(Arguments const& args) {
    params_ = Kernel::to_underlying_arguments(args);
    return cutlass::Status::kSuccess;
  }

  // 16-lane sub-groups (the DPAS layout) and 256 GRF (the accumulators, hoisted h and gathered
  // rows of a sub-group exceed the 128-GRF budget).
  cutlass::Status run(sycl::queue& queue) const {
    namespace syclex = sycl::ext::oneapi::experimental;
    namespace intelex = sycl::ext::intel::experimental;
    const sycl::range<3> local = Kernel::get_block_shape();
    sycl::range<3> global = Kernel::get_grid_shape(params_);
    if (global.size() == 0) {
      return cutlass::Status::kSuccess;
    }
    const Params params = params_;
    syclex::properties props{syclex::sub_group_size<Kernel::kSubgroupSize>, intelex::grf_size<256>};
    queue.submit([&](sycl::handler& h) {
      // float elements keep the SharedStorage float arrays 4-byte aligned.
      sycl::local_accessor<float, 1> smem(sycl::range<1>((Kernel::SharedStorageSize + 3) / 4), h);
      h.parallel_for<FusedMoeLoraFwdKernelName<Kernel>>(
          sycl::nd_range<3>(global, local), props, [=](sycl::nd_item<3> item) {
            Kernel{}(
                params,
                item,
                reinterpret_cast<char*>(smem.template get_multi_ptr<sycl::access::decorated::no>().get()));
          });
    });
    return cutlass::Status::kSuccess;
  }

  cutlass::Status run(Arguments const& args, sycl::queue& queue) {
    cutlass::Status status = initialize(args);
    if (status == cutlass::Status::kSuccess) {
      status = run(queue);
    }
    return status;
  }

 private:
  Params params_{};
};

}  // namespace at::native::xpu
