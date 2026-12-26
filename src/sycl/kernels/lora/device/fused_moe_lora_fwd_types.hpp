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
  \brief Tile-configuration option tags and the assembled type bundle of the fused MoE LoRA
         forward kernel.

  The tile is the rank tile RT (max_lora_rank rounded up to 16 / 32 / 64 / 128): it fixes the
  shrink TiledMma N, the expand K steps and the SLM footprint. Adding a tile is a two-step change
  (mirrors the other LoRA kernels):
    1) Define a new option tag here.
    2) Register (tag name, C++ type) in FusedMoeLoraFwd.cmake and extend the dispatch in
       fused_moe_lora_fwd_dispatch.hpp / FusedMoeLoraFwd.cpp.
  Types<T, BLK_A, BLK_B> is the kernel built from the collectives, for 2D block (true) or
  per-element (false) loads of the LoRA A / B weights; the runner picks BLK_A / BLK_B per call.
*/

#pragma once

#include <ATen/ATen.h>

#include <cute/tensor.hpp>

#include "cutlass/bfloat16.h"
#include "cutlass/half.h"
#include "sycl/kernels/lora/collective/xe_moe_block_tile_scheduler.hpp"
#include "sycl/kernels/lora/collective/xe_moe_expand_mma.hpp"
#include "sycl/kernels/lora/collective/xe_moe_gather_shrink_mma.hpp"
#include "sycl/kernels/lora/collective/xe_moe_route_scatter_add_epilogue.hpp"
#include "sycl/kernels/lora/common/lora_element_type.hpp"
#include "sycl/kernels/lora/device/fused_moe_lora_fwd_launcher.hpp"
#include "sycl/kernels/lora/kernel/xe_fused_moe_lora_fwd_kernel.hpp"

namespace fused_moe_lora_fwd_impl {

template <typename TensorDType, int RT, bool BLK_A, bool BLK_B>
struct FusedMoeLoraFwdTypes {
  using Element = typename at::native::xpu::ToCutlassElementType<TensorDType>::type;
  using TileScheduler = cutlass::lora::collective::MoeBlockTileScheduler;
  using ShrinkMainloop = cutlass::lora::collective::MoeGatherShrinkMma<Element, RT, BLK_A>;
  using ExpandMainloop = cutlass::lora::collective::MoeExpandMma<Element, RT, BLK_B>;
  using Epilogue = cutlass::lora::collective::MoeRouteScatterAddEpilogue<Element, ExpandMainloop::SG_N>;
  using Kernel = cutlass::lora::kernel::XeFusedMoeLoraFwd<TileScheduler, ShrinkMainloop, ExpandMainloop, Epilogue>;
  using Launcher = at::native::xpu::FusedMoeLoraFwdLauncher<Kernel>;
};

// Rank tile RT: one tag per tile registered in FusedMoeLoraFwd.cmake; FusedMoeLoraFwd.cpp picks
// the smallest tile >= max_lora_rank.
template <int RT>
struct FusedMoeLoraTileRank {
  static constexpr int kRankTile = RT;
  template <typename T, bool BLK_A, bool BLK_B>
  using Types = FusedMoeLoraFwdTypes<T, RT, BLK_A, BLK_B>;
};
using FusedMoeLoraTileR16 = FusedMoeLoraTileRank<16>;
using FusedMoeLoraTileR32 = FusedMoeLoraTileRank<32>;
using FusedMoeLoraTileR64 = FusedMoeLoraTileRank<64>;
using FusedMoeLoraTileR128 = FusedMoeLoraTileRank<128>;

}  // namespace fused_moe_lora_fwd_impl
