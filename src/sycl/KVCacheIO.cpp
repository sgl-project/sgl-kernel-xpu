/* Copyright 2025 SGLang Team. All Rights Reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

// KV-cache scatter/gather transfer kernels for XPU (SYCL port of sgl-kernel
// csrc/kvcacheio/transfer.cu).
//
// Layout conventions:
//   lf  = layer-first  [num_layers, num_tokens, item_size]
//   pf  = page-first   [num_tokens, num_layers, item_size]
//         (per-token addressing: base + token * layout_dim + layer * item_size,
//          where layout_dim = num_layers * item_size)
//   ph  = page-head    [num_pages, head_num, page_size, num_layers, head_dim]
//
// pf/ph pools live in pinned host memory (CPU-side eviction/disaggregation
// buffers); the device kernels address them directly over the fabric.  Both
// lf↔pf and lf↔ph layout conversions have on-device kernels here, matching the
// CUDA sgl-kernel API.  The pf_lf/lf_pf variants mirror CUDA transfer_kernel_impl
// with get_global_offset_pf; a Python copy_ fallback (transfer_kv_*_direct_*)
// remains available for the page_first_direct layout.

#include <ATen/ATen.h>

#include <algorithm>
#include <cstdint>
#include <vector>

#include "Device.h"
#include "SGLKernelPerf.h"
#include "SYCLHelpers.h"
#include "Utils.h"
#include "comm/General.h"
#include "sgl_kernel_export.h"

// Sub-group size on Xe2/BMG.  WARP_SIZE in the CUDA source = 32;
// Xe2 sub-group size = 16.  All work-items within one sub-group cooperate
// to copy one token's KV entry.
//
// Cache hints: CUDA uses ld.global.nc (L1 bypass) + st.global.cg (L2 write).
// The XPU equivalent is ESIMD block_load/block_store with cache_hint::streaming.
// Not implemented here because: (a) ESIMD requires a different kernel model
// incompatible with sycl::nd_item; (b) at our working-set sizes (>8 MB) we
// already achieve 50–95% of DRAM peak without them.
static constexpr int64_t XPU_SG_SIZE = 16;

// ---------------------------------------------------------------------------
// Offset helpers – used only by TransferKVPageHeadKernel.
// The standard lf/lf_tbl addressing is inlined directly in TransferKVKernel.
// ---------------------------------------------------------------------------

// Layer-first with pointer table, per-head variant (for lf→ph source path).
static inline const char* get_offset_per_head_lf_tbl(
    const char* /*unused*/,
    const uintptr_t* tbl,
    int64_t layer_id,
    int64_t /*layout_dim*/,
    int64_t page_id,
    int64_t item_size_bytes,
    int64_t head_id,
    int64_t head_num,
    int64_t /*page_size*/,
    int64_t row_stride) {
  return reinterpret_cast<const char*>(tbl[layer_id]) + page_id * row_stride + item_size_bytes / head_num * head_id;
}

// Layer-first contiguous, per-head variant (for ph→lf destination path).
// layer_id is unused because callers pre-slice dst to the correct layer base
// (e.g. dst_k_pool_kernel_ptrs[layer_idx]), so layer_dim is always 0 here.
// This matches the CUDA get_global_offset_per_head_lf with layer_dim=0.
static inline char* get_offset_per_head_lf_mut(
    char* base,
    const uintptr_t* /*unused*/,
    int64_t layer_id,
    int64_t layer_dim,
    int64_t page_id,
    int64_t item_size_bytes,
    int64_t head_id,
    int64_t head_num,
    int64_t /*page_size*/,
    int64_t row_stride) {
  return base + layer_id * layer_dim + page_id * row_stride + item_size_bytes / head_num * head_id;
}

// Page-head layout: [num_pages, head_num, page_size, num_layers, head_dim]
// page_id here is a flat token index.
static inline char* get_offset_ph_mut(
    char* base,
    const uintptr_t* /*unused*/,
    int64_t layer_id,
    int64_t page_dim,
    int64_t page_id,
    int64_t item_size_bytes,
    int64_t head_id,
    int64_t head_num,
    int64_t page_size) {
  const int64_t head_dim_bytes = item_size_bytes / head_num;
  return base + (page_id / page_size) * page_size * page_dim +  // page bucket
         (page_dim / head_num) * head_id * page_size +          // head dim
         (page_id % page_size) * page_dim / head_num +          // slot within page
         layer_id * head_dim_bytes;                             // layer slot
}

// Page-head layout, const variant (for ph→lf source path).
static inline const char* get_offset_ph(
    const char* base,
    const uintptr_t* /*unused*/,
    int64_t layer_id,
    int64_t page_dim,
    int64_t page_id,
    int64_t item_size_bytes,
    int64_t head_id,
    int64_t head_num,
    int64_t page_size) {
  const int64_t head_dim_bytes = item_size_bytes / head_num;
  return base + (page_id / page_size) * page_size * page_dim + (page_dim / head_num) * head_id * page_size +
         (page_id % page_size) * page_dim / head_num + layer_id * head_dim_bytes;
}

// ---------------------------------------------------------------------------
// Kernel functors
// ---------------------------------------------------------------------------

// Standard transfer kernel (lf↔lf and lf_tbl↔lf_tbl).
// One sub-group (XPU_SG_SIZE work-items) handles one token per iteration.
// IsMLA=true: only K is transferred (no separate V tensor).
template <bool IsMLA>
struct TransferKVKernel {
  void operator()(sycl::nd_item<1> item) const {
    const int64_t lane = static_cast<int64_t>(item.get_local_id(0)) % XPU_SG_SIZE;
    const int64_t sg_id =
        static_cast<int64_t>(item.get_local_id(0)) / XPU_SG_SIZE +
        static_cast<int64_t>(item.get_group(0)) * (static_cast<int64_t>(item.get_local_range(0)) / XPU_SG_SIZE);

    for (int64_t i = 0; i < items_per_sg_; ++i) {
      const int64_t item_id = sg_id * items_per_sg_ + i;
      if (item_id >= num_items_) break;

      const int64_t src_page = src_indices_[item_id];
      const int64_t dst_page = dst_indices_[item_id];

      for (int64_t layer = start_layer_; layer < start_layer_ + num_layers_; ++layer) {
        const char* src_k_ptr = src_k_base_ == nullptr
                                    ? reinterpret_cast<const char*>(src_k_tbl_[layer]) + src_page * src_row_stride_
                                    : src_k_base_ + src_page * src_row_stride_;
        char* dst_k_ptr = dst_k_base_ == nullptr
                              ? reinterpret_cast<char*>(dst_k_tbl_[layer]) + dst_page * dst_row_stride_
                              : dst_k_base_ + dst_page * dst_row_stride_;

        const int64_t chunks = item_size_ / static_cast<int64_t>(sizeof(uint64_t));
        const auto* src64 = reinterpret_cast<const uint64_t*>(src_k_ptr);
        auto* dst64 = reinterpret_cast<uint64_t*>(dst_k_ptr);

        if constexpr (!IsMLA) {
          // Interleave K and V loads/stores so both streams are in-flight
          // simultaneously, hiding load latency across the two independent
          // address streams.
          const char* src_v_ptr = src_v_base_ == nullptr
                                      ? reinterpret_cast<const char*>(src_v_tbl_[layer]) + src_page * src_row_stride_
                                      : src_v_base_ + src_page * src_row_stride_;
          char* dst_v_ptr = dst_v_base_ == nullptr
                                ? reinterpret_cast<char*>(dst_v_tbl_[layer]) + dst_page * dst_row_stride_
                                : dst_v_base_ + dst_page * dst_row_stride_;

          const auto* sv64 = reinterpret_cast<const uint64_t*>(src_v_ptr);
          auto* dv64 = reinterpret_cast<uint64_t*>(dst_v_ptr);
          for (int64_t j = lane; j < chunks; j += XPU_SG_SIZE) {
            const uint64_t k_val = src64[j];
            const uint64_t v_val = sv64[j];
            dst64[j] = k_val;
            dv64[j] = v_val;
          }
        } else {
          for (int64_t j = lane; j < chunks; j += XPU_SG_SIZE) {
            dst64[j] = src64[j];
          }
        }
      }
    }
  }

  // K source: either a flat base pointer (single-layer lf) or a layer table.
  const char* src_k_base_;
  char* dst_k_base_;
  const char* src_v_base_;
  char* dst_v_base_;
  const uintptr_t* src_k_tbl_;
  const uintptr_t* dst_k_tbl_;
  const uintptr_t* src_v_tbl_;
  const uintptr_t* dst_v_tbl_;
  const int64_t* src_indices_;
  const int64_t* dst_indices_;
  int64_t start_layer_;
  int64_t num_layers_;
  int64_t num_items_;
  int64_t items_per_sg_;
  int64_t item_size_;
  // Bytes between consecutive rows on each side; >= item_size_ (strided unified-memory pools).
  int64_t src_row_stride_;
  int64_t dst_row_stride_;
};

// Page-first transfer kernel (pf↔lf).
// pf layout:  [num_pages, num_layers, page_size, item_size], addressed as
//   base + page_id * layout_dim + layer_id * item_size
// lf side is the flat/tabled layer-first addressing (base + page_id * item_size,
// or a per-layer pointer table).  Direction is fixed at compile time:
//   IsPfToLf=true : src is pf, dst is lf   (transfer_kv_*_pf_lf)
//   IsPfToLf=false: src is lf, dst is pf   (transfer_kv_*_lf_pf)
// IsMLA=true: only K is transferred (no separate V tensor).
// Mirrors CUDA transfer_kernel_impl with get_global_offset_pf on the pf side.
template <bool IsMLA, bool IsPfToLf>
struct TransferKVPageFirstKernel {
  // pf side: base + page * layout_dim + layer * item_size.
  static inline const char*
  pf_offset(const char* base, int64_t layer, int64_t page, int64_t item_size, int64_t layout_dim) {
    return base + page * layout_dim + layer * item_size;
  }
  // lf side: flat base (base + page * row_stride) or per-layer table.
  static inline const char*
  lf_offset(const char* base, const uintptr_t* tbl, int64_t layer, int64_t page, int64_t row_stride) {
    return base == nullptr ? reinterpret_cast<const char*>(tbl[layer]) + page * row_stride : base + page * row_stride;
  }

  void operator()(sycl::nd_item<1> item) const {
    const int64_t lane = static_cast<int64_t>(item.get_local_id(0)) % XPU_SG_SIZE;
    const int64_t sg_id =
        static_cast<int64_t>(item.get_local_id(0)) / XPU_SG_SIZE +
        static_cast<int64_t>(item.get_group(0)) * (static_cast<int64_t>(item.get_local_range(0)) / XPU_SG_SIZE);

    const int64_t chunks = item_size_ / static_cast<int64_t>(sizeof(uint64_t));

    for (int64_t i = 0; i < items_per_sg_; ++i) {
      const int64_t item_id = sg_id * items_per_sg_ + i;
      if (item_id >= num_items_) break;

      const int64_t src_page = src_indices_[item_id];
      const int64_t dst_page = dst_indices_[item_id];

      for (int64_t layer = start_layer_; layer < start_layer_ + num_layers_; ++layer) {
        const char* src_k_ptr;
        char* dst_k_ptr;
        if constexpr (IsPfToLf) {
          src_k_ptr = pf_offset(src_k_base_, layer, src_page, item_size_, src_layout_dim_);
          dst_k_ptr = const_cast<char*>(lf_offset(dst_k_base_, dst_k_tbl_, layer, dst_page, dst_row_stride_));
        } else {
          src_k_ptr = lf_offset(src_k_base_, src_k_tbl_, layer, src_page, src_row_stride_);
          dst_k_ptr = const_cast<char*>(pf_offset(dst_k_base_, layer, dst_page, item_size_, dst_layout_dim_));
        }

        const auto* src64 = reinterpret_cast<const uint64_t*>(src_k_ptr);
        auto* dst64 = reinterpret_cast<uint64_t*>(dst_k_ptr);

        if constexpr (!IsMLA) {
          const char* src_v_ptr;
          char* dst_v_ptr;
          if constexpr (IsPfToLf) {
            src_v_ptr = pf_offset(src_v_base_, layer, src_page, item_size_, src_layout_dim_);
            dst_v_ptr = const_cast<char*>(lf_offset(dst_v_base_, dst_v_tbl_, layer, dst_page, dst_row_stride_));
          } else {
            src_v_ptr = lf_offset(src_v_base_, src_v_tbl_, layer, src_page, src_row_stride_);
            dst_v_ptr = const_cast<char*>(pf_offset(dst_v_base_, layer, dst_page, item_size_, dst_layout_dim_));
          }
          const auto* sv64 = reinterpret_cast<const uint64_t*>(src_v_ptr);
          auto* dv64 = reinterpret_cast<uint64_t*>(dst_v_ptr);
          for (int64_t j = lane; j < chunks; j += XPU_SG_SIZE) {
            const uint64_t k_val = src64[j];
            const uint64_t v_val = sv64[j];
            dst64[j] = k_val;
            dv64[j] = v_val;
          }
        } else {
          for (int64_t j = lane; j < chunks; j += XPU_SG_SIZE) {
            dst64[j] = src64[j];
          }
        }
      }
    }
  }

  // pf side uses a flat base pointer; lf side may use a base or a layer table.
  const char* src_k_base_;
  char* dst_k_base_;
  const char* src_v_base_;
  char* dst_v_base_;
  const uintptr_t* src_k_tbl_;
  const uintptr_t* dst_k_tbl_;
  const uintptr_t* src_v_tbl_;
  const uintptr_t* dst_v_tbl_;
  const int64_t* src_indices_;
  const int64_t* dst_indices_;
  int64_t start_layer_;
  int64_t num_layers_;
  int64_t num_items_;
  int64_t items_per_sg_;
  int64_t item_size_;
  int64_t src_layout_dim_;
  int64_t dst_layout_dim_;
  // Row strides of the lf side (the pf side steps by layout_dim); >= item_size_.
  int64_t src_row_stride_;
  int64_t dst_row_stride_;
};

// Page-head transfer kernel: loops over heads because each head's data is
// non-contiguous in the page-head layout.
// Direction is fixed to lf→ph (IsLfToPh=true) or ph→lf (false).
template <bool IsLfToPh>
struct TransferKVPageHeadKernel {
  void operator()(sycl::nd_item<1> item) const {
    const int64_t lane = static_cast<int64_t>(item.get_local_id(0)) % XPU_SG_SIZE;
    const int64_t sg_id =
        static_cast<int64_t>(item.get_local_id(0)) / XPU_SG_SIZE +
        static_cast<int64_t>(item.get_group(0)) * (static_cast<int64_t>(item.get_local_range(0)) / XPU_SG_SIZE);

    const int64_t head_dim_bytes = item_size_ / head_num_;

    for (int64_t i = 0; i < items_per_sg_; ++i) {
      const int64_t item_id = sg_id * items_per_sg_ + i;
      if (item_id >= num_items_) break;

      const int64_t src_page = src_indices_[item_id];
      const int64_t dst_page = dst_indices_[item_id];

      for (int64_t layer = start_layer_; layer < start_layer_ + num_layers_; ++layer) {
        for (int64_t head = 0; head < head_num_; ++head) {
          const char* sk;
          char* dk;
          const char* sv;
          char* dv;

          if constexpr (IsLfToPh) {
            // src: lf_tbl per-head  dst: ph
            sk = get_offset_per_head_lf_tbl(
                nullptr, src_k_tbl_, layer, 0, src_page, item_size_, head, head_num_, page_size_, lf_row_stride_);
            dk = get_offset_ph_mut(
                dst_k_base_, nullptr, layer, dst_layout_dim_, dst_page, item_size_, head, head_num_, page_size_);
            sv = get_offset_per_head_lf_tbl(
                nullptr, src_v_tbl_, layer, 0, src_page, item_size_, head, head_num_, page_size_, lf_row_stride_);
            dv = get_offset_ph_mut(
                dst_v_base_, nullptr, layer, dst_layout_dim_, dst_page, item_size_, head, head_num_, page_size_);
          } else {
            // src: ph  dst: lf per-head
            sk = get_offset_ph(
                src_k_base_, nullptr, layer, src_layout_dim_, src_page, item_size_, head, head_num_, page_size_);
            dk = get_offset_per_head_lf_mut(
                dst_k_base_, nullptr, layer, 0, dst_page, item_size_, head, head_num_, page_size_, lf_row_stride_);
            sv = get_offset_ph(
                src_v_base_, nullptr, layer, src_layout_dim_, src_page, item_size_, head, head_num_, page_size_);
            dv = get_offset_per_head_lf_mut(
                dst_v_base_, nullptr, layer, 0, dst_page, item_size_, head, head_num_, page_size_, lf_row_stride_);
          }

          const int64_t chunks = head_dim_bytes / static_cast<int64_t>(sizeof(uint64_t));
          const auto* sk64 = reinterpret_cast<const uint64_t*>(sk);
          auto* dk64 = reinterpret_cast<uint64_t*>(dk);
          const auto* sv64 = reinterpret_cast<const uint64_t*>(sv);
          auto* dv64 = reinterpret_cast<uint64_t*>(dv);
          for (int64_t j = lane; j < chunks; j += XPU_SG_SIZE) {
            dk64[j] = sk64[j];
            dv64[j] = sv64[j];
          }
        }
      }
    }
  }

  const char* src_k_base_;
  char* dst_k_base_;
  const char* src_v_base_;
  char* dst_v_base_;
  const uintptr_t* src_k_tbl_;
  const uintptr_t* dst_k_tbl_;
  const uintptr_t* src_v_tbl_;
  const uintptr_t* dst_v_tbl_;
  const int64_t* src_indices_;
  const int64_t* dst_indices_;
  int64_t start_layer_;
  int64_t num_layers_;
  int64_t num_items_;
  int64_t items_per_sg_;
  int64_t item_size_;
  int64_t src_layout_dim_;
  int64_t dst_layout_dim_;
  int64_t page_size_;
  int64_t head_num_;
  // Row stride of the lf side (src for lf→ph, dst for ph→lf); >= item_size_.
  int64_t lf_row_stride_;
};

// ---------------------------------------------------------------------------
// Launcher helpers
// ---------------------------------------------------------------------------

static int64_t div_up(int64_t x, int64_t y) {
  return (x + y - 1) / y;
}

// 0 selects packed rows (stride == item_size); a strided pool must keep 8-byte aligned rows.
static int64_t resolve_row_stride(int64_t row_stride, int64_t item_size, const char* name) {
  if (row_stride == 0) return item_size;
  TORCH_CHECK(row_stride >= item_size, name, " must be 0 or >= item_size");
  TORCH_CHECK(row_stride % 8 == 0, name, " must be divisible by 8");
  return row_stride;
}

// The pf/ph side of a transfer is addressed by layout_dim, not a row stride, so
// a non-zero stride there would be silently ignored; reject it instead.
static void check_no_row_stride(int64_t row_stride, const char* name) {
  TORCH_CHECK(
      row_stride == 0, name, " must be 0: only the lf side takes a row stride (the pf/ph side uses layout_dim)");
}

// Validate a per-layer pointer table: it must hold exactly num_layers entries
// and be a UInt64 tensor (each element is a raw data_ptr() value).  Reading it
// as a uintptr_t table with a mismatched length or dtype would dereference
// invalid addresses in the kernel.
static void check_layer_ptr_table(const at::Tensor& tbl, int64_t num_layers, const char* name) {
  TORCH_CHECK(tbl.scalar_type() == at::kUInt64, name, " must be a uint64 pointer table");
  TORCH_CHECK(tbl.numel() == num_layers, name, " must have num_layers entries");
  // The kernels read the table on the device as a contiguous array.
  TORCH_CHECK(tbl.is_xpu(), name, " must be on the XPU device");
  TORCH_CHECK(tbl.is_contiguous(), name, " must be contiguous");
}

// Launch the standard (non-page-head) transfer kernel.
// Uses TransferKVKernel<IsMLA>.
template <bool IsMLA>
static void launch_transfer_kv(
    const void* src_k,
    void* dst_k,
    const void* src_v,
    void* dst_v,
    const uintptr_t* src_k_tbl,
    const uintptr_t* dst_k_tbl,
    const uintptr_t* src_v_tbl,
    const uintptr_t* dst_v_tbl,
    const at::Tensor& src_indices,
    const at::Tensor& dst_indices,
    int64_t start_layer,
    int64_t num_layers,
    int64_t item_size,
    int64_t block_quota,
    int64_t sgs_per_wg,
    int64_t src_row_stride,
    int64_t dst_row_stride) {
  TORCH_CHECK(item_size % 8 == 0, "item_size must be divisible by 8");
  src_row_stride = resolve_row_stride(src_row_stride, item_size, "src_row_stride");
  dst_row_stride = resolve_row_stride(dst_row_stride, item_size, "dst_row_stride");
  TORCH_CHECK(sgs_per_wg > 0, "sgs_per_wg must be positive");
  TORCH_CHECK(src_indices.scalar_type() == at::kLong, "src_indices must be int64");
  TORCH_CHECK(dst_indices.scalar_type() == at::kLong, "dst_indices must be int64");
  TORCH_CHECK(src_indices.numel() == dst_indices.numel(), "index count mismatch");

  const int64_t num_items = src_indices.numel();
  if (num_items == 0) return;  // nothing to transfer; avoids div-by-zero below

  // block_quota fixes the total sub-group pool (block_quota * sgs_per_wg
  // sub-groups); num_wgs then scales with the token count up to that pool.
  // A fixed pool of 16*32=512 sub-groups fills all 20 Xe-cores on B580 across
  // the whole token-count range (measured: 5-8x faster than an N-derived quota
  // at N<=1024, which starves the GPU to 1-2 work-groups).  block_quota<=0
  // falls back to this default.
  const int64_t effective_bq = block_quota > 0 ? block_quota : 16;
  const int64_t total_sgs = effective_bq * sgs_per_wg;
  const int64_t items_per_sg = div_up(num_items, total_sgs);
  const int64_t num_wgs = div_up(num_items, items_per_sg * sgs_per_wg);
  const int64_t wg_size = sgs_per_wg * XPU_SG_SIZE;

  TransferKVKernel<IsMLA> kernel{
      .src_k_base_ = static_cast<const char*>(src_k),
      .dst_k_base_ = static_cast<char*>(dst_k),
      .src_v_base_ = static_cast<const char*>(src_v),
      .dst_v_base_ = static_cast<char*>(dst_v),
      .src_k_tbl_ = src_k_tbl,
      .dst_k_tbl_ = dst_k_tbl,
      .src_v_tbl_ = src_v_tbl,
      .dst_v_tbl_ = dst_v_tbl,
      .src_indices_ = src_indices.data_ptr<int64_t>(),
      .dst_indices_ = dst_indices.data_ptr<int64_t>(),
      .start_layer_ = start_layer,
      .num_layers_ = num_layers,
      .num_items_ = num_items,
      .items_per_sg_ = items_per_sg,
      .item_size_ = item_size,
      .src_row_stride_ = src_row_stride,
      .dst_row_stride_ = dst_row_stride,
  };

  sycl_kernel_submit(
      sycl::range<1>(static_cast<size_t>(num_wgs * wg_size)),
      sycl::range<1>(static_cast<size_t>(wg_size)),
      get_current_queue(),
      kernel);
}

// Launch the page-first transfer kernel.  Uses TransferKVPageFirstKernel.
// The pf side is always a flat base pointer; the lf side may be a flat base
// (single layer) or a per-layer pointer table (all layers).
template <bool IsMLA, bool IsPfToLf>
static void launch_transfer_kv_page_first(
    const void* src_k,
    void* dst_k,
    const void* src_v,
    void* dst_v,
    const uintptr_t* src_k_tbl,
    const uintptr_t* dst_k_tbl,
    const uintptr_t* src_v_tbl,
    const uintptr_t* dst_v_tbl,
    const at::Tensor& src_indices,
    const at::Tensor& dst_indices,
    int64_t start_layer,
    int64_t num_layers,
    int64_t item_size,
    int64_t src_layout_dim,
    int64_t dst_layout_dim,
    int64_t block_quota,
    int64_t sgs_per_wg,
    int64_t src_row_stride,
    int64_t dst_row_stride) {
  TORCH_CHECK(item_size % 8 == 0, "item_size must be divisible by 8");
  if constexpr (IsPfToLf) {
    check_no_row_stride(src_row_stride, "src_row_stride");
  } else {
    check_no_row_stride(dst_row_stride, "dst_row_stride");
  }
  src_row_stride = resolve_row_stride(src_row_stride, item_size, "src_row_stride");
  dst_row_stride = resolve_row_stride(dst_row_stride, item_size, "dst_row_stride");
  TORCH_CHECK(sgs_per_wg > 0, "sgs_per_wg must be positive");
  TORCH_CHECK(src_indices.scalar_type() == at::kLong, "src_indices must be int64");
  TORCH_CHECK(dst_indices.scalar_type() == at::kLong, "dst_indices must be int64");
  TORCH_CHECK(src_indices.numel() == dst_indices.numel(), "index count mismatch");

  const int64_t num_items = src_indices.numel();
  if (num_items == 0) return;  // nothing to transfer; avoids div-by-zero below

  const int64_t effective_bq = block_quota > 0 ? block_quota : 16;
  const int64_t total_sgs = effective_bq * sgs_per_wg;
  const int64_t items_per_sg = div_up(num_items, total_sgs);
  const int64_t num_wgs = div_up(num_items, items_per_sg * sgs_per_wg);
  const int64_t wg_size = sgs_per_wg * XPU_SG_SIZE;

  TransferKVPageFirstKernel<IsMLA, IsPfToLf> kernel{
      .src_k_base_ = static_cast<const char*>(src_k),
      .dst_k_base_ = static_cast<char*>(dst_k),
      .src_v_base_ = static_cast<const char*>(src_v),
      .dst_v_base_ = static_cast<char*>(dst_v),
      .src_k_tbl_ = src_k_tbl,
      .dst_k_tbl_ = dst_k_tbl,
      .src_v_tbl_ = src_v_tbl,
      .dst_v_tbl_ = dst_v_tbl,
      .src_indices_ = src_indices.data_ptr<int64_t>(),
      .dst_indices_ = dst_indices.data_ptr<int64_t>(),
      .start_layer_ = start_layer,
      .num_layers_ = num_layers,
      .num_items_ = num_items,
      .items_per_sg_ = items_per_sg,
      .item_size_ = item_size,
      .src_layout_dim_ = src_layout_dim,
      .dst_layout_dim_ = dst_layout_dim,
      .src_row_stride_ = src_row_stride,
      .dst_row_stride_ = dst_row_stride,
  };

  sycl_kernel_submit(
      sycl::range<1>(static_cast<size_t>(num_wgs * wg_size)),
      sycl::range<1>(static_cast<size_t>(wg_size)),
      get_current_queue(),
      kernel);
}

template <bool IsLfToPh>
static void launch_transfer_kv_page_head(
    const void* src_k,
    void* dst_k,
    const void* src_v,
    void* dst_v,
    const uintptr_t* src_k_tbl,
    const uintptr_t* dst_k_tbl,
    const uintptr_t* src_v_tbl,
    const uintptr_t* dst_v_tbl,
    const at::Tensor& src_indices,
    const at::Tensor& dst_indices,
    int64_t num_layers,
    int64_t item_size,
    int64_t src_layout_dim,
    int64_t dst_layout_dim,
    int64_t page_size,
    int64_t head_num,
    int64_t block_quota,
    int64_t sgs_per_wg,
    int64_t start_layer,
    int64_t src_row_stride,
    int64_t dst_row_stride) {
  TORCH_CHECK(item_size % 8 == 0, "item_size must be divisible by 8");
  int64_t lf_row_stride;
  if constexpr (IsLfToPh) {
    check_no_row_stride(dst_row_stride, "dst_row_stride");
    lf_row_stride = resolve_row_stride(src_row_stride, item_size, "src_row_stride");
  } else {
    check_no_row_stride(src_row_stride, "src_row_stride");
    lf_row_stride = resolve_row_stride(dst_row_stride, item_size, "dst_row_stride");
  }
  TORCH_CHECK(head_num > 0, "head_num must be positive");
  TORCH_CHECK(item_size % head_num == 0, "item_size must be divisible by head_num");
  TORCH_CHECK(sgs_per_wg > 0, "sgs_per_wg must be positive");
  TORCH_CHECK(src_indices.scalar_type() == at::kLong, "src_indices must be int64");
  TORCH_CHECK(dst_indices.scalar_type() == at::kLong, "dst_indices must be int64");
  TORCH_CHECK(src_indices.numel() == dst_indices.numel(), "index count mismatch");

  const int64_t num_items = src_indices.numel();
  if (num_items == 0) return;  // nothing to transfer; avoids div-by-zero below

  const int64_t effective_bq = block_quota > 0 ? block_quota : 16;
  const int64_t total_sgs = effective_bq * sgs_per_wg;
  const int64_t items_per_sg = div_up(num_items, total_sgs);
  const int64_t num_wgs = div_up(num_items, items_per_sg * sgs_per_wg);
  const int64_t wg_size = sgs_per_wg * XPU_SG_SIZE;

  TransferKVPageHeadKernel<IsLfToPh> kernel{
      .src_k_base_ = static_cast<const char*>(src_k),
      .dst_k_base_ = static_cast<char*>(dst_k),
      .src_v_base_ = static_cast<const char*>(src_v),
      .dst_v_base_ = static_cast<char*>(dst_v),
      .src_k_tbl_ = src_k_tbl,
      .dst_k_tbl_ = dst_k_tbl,
      .src_v_tbl_ = src_v_tbl,
      .dst_v_tbl_ = dst_v_tbl,
      .src_indices_ = src_indices.data_ptr<int64_t>(),
      .dst_indices_ = dst_indices.data_ptr<int64_t>(),
      .start_layer_ = start_layer,
      .num_layers_ = num_layers,
      .num_items_ = num_items,
      .items_per_sg_ = items_per_sg,
      .item_size_ = item_size,
      .src_layout_dim_ = src_layout_dim,
      .dst_layout_dim_ = dst_layout_dim,
      .page_size_ = page_size,
      .head_num_ = head_num,
      .lf_row_stride_ = lf_row_stride,
  };

  sycl_kernel_submit(
      sycl::range<1>(static_cast<size_t>(num_wgs * wg_size)),
      sycl::range<1>(static_cast<size_t>(wg_size)),
      get_current_queue(),
      kernel);
}

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

// Single-layer, lf→lf, K+V.
SGL_KERNEL_EXPORT void transfer_kv_per_layer(
    const at::Tensor& src_k,
    at::Tensor& dst_k,
    const at::Tensor& src_v,
    at::Tensor& dst_v,
    const at::Tensor& src_indices,
    const at::Tensor& dst_indices,
    int64_t item_size,
    int64_t block_quota,
    int64_t sgs_per_wg,
    int64_t src_row_stride,
    int64_t dst_row_stride) {
  launch_transfer_kv<false>(
      src_k.data_ptr(),
      dst_k.data_ptr(),
      src_v.data_ptr(),
      dst_v.data_ptr(),
      nullptr,
      nullptr,
      nullptr,
      nullptr,
      src_indices,
      dst_indices,
      0,
      1,
      item_size,
      block_quota,
      sgs_per_wg,
      src_row_stride,
      dst_row_stride);
}

// Single-layer, lf→lf, K only (MLA).
SGL_KERNEL_EXPORT void transfer_kv_per_layer_mla(
    const at::Tensor& src,
    at::Tensor& dst,
    const at::Tensor& src_indices,
    const at::Tensor& dst_indices,
    int64_t item_size,
    int64_t block_quota,
    int64_t sgs_per_wg,
    int64_t src_row_stride,
    int64_t dst_row_stride) {
  launch_transfer_kv<true>(
      src.data_ptr(),
      dst.data_ptr(),
      nullptr,
      nullptr,
      nullptr,
      nullptr,
      nullptr,
      nullptr,
      src_indices,
      dst_indices,
      0,
      1,
      item_size,
      block_quota,
      sgs_per_wg,
      src_row_stride,
      dst_row_stride);
}

// All-layers, lf_tbl→lf_tbl, K+V.
SGL_KERNEL_EXPORT void transfer_kv_all_layer(
    const at::Tensor& src_k_layers,
    const at::Tensor& dst_k_layers,
    const at::Tensor& src_v_layers,
    const at::Tensor& dst_v_layers,
    const at::Tensor& src_indices,
    const at::Tensor& dst_indices,
    int64_t item_size,
    int64_t num_layers,
    int64_t block_quota,
    int64_t sgs_per_wg,
    int64_t src_row_stride,
    int64_t dst_row_stride) {
  check_layer_ptr_table(src_k_layers, num_layers, "src_k_layers");
  check_layer_ptr_table(dst_k_layers, num_layers, "dst_k_layers");
  check_layer_ptr_table(src_v_layers, num_layers, "src_v_layers");
  check_layer_ptr_table(dst_v_layers, num_layers, "dst_v_layers");
  launch_transfer_kv<false>(
      nullptr,
      nullptr,
      nullptr,
      nullptr,
      src_k_layers.data_ptr<uintptr_t>(),
      dst_k_layers.data_ptr<uintptr_t>(),
      src_v_layers.data_ptr<uintptr_t>(),
      dst_v_layers.data_ptr<uintptr_t>(),
      src_indices,
      dst_indices,
      0,
      num_layers,
      item_size,
      block_quota,
      sgs_per_wg,
      src_row_stride,
      dst_row_stride);
}

// All-layers, lf_tbl→lf_tbl, K only (MLA).
SGL_KERNEL_EXPORT void transfer_kv_all_layer_mla(
    const at::Tensor& src_layers,
    const at::Tensor& dst_layers,
    const at::Tensor& src_indices,
    const at::Tensor& dst_indices,
    int64_t item_size,
    int64_t num_layers,
    int64_t block_quota,
    int64_t sgs_per_wg,
    int64_t src_row_stride,
    int64_t dst_row_stride) {
  check_layer_ptr_table(src_layers, num_layers, "src_layers");
  check_layer_ptr_table(dst_layers, num_layers, "dst_layers");
  launch_transfer_kv<true>(
      nullptr,
      nullptr,
      nullptr,
      nullptr,
      src_layers.data_ptr<uintptr_t>(),
      dst_layers.data_ptr<uintptr_t>(),
      nullptr,
      nullptr,
      src_indices,
      dst_indices,
      0,
      num_layers,
      item_size,
      block_quota,
      sgs_per_wg,
      src_row_stride,
      dst_row_stride);
}

// All-layers, lf_tbl→ph (page-head destination).
SGL_KERNEL_EXPORT void transfer_kv_all_layer_lf_ph(
    const at::Tensor& src_k_layers,
    at::Tensor& dst_k,
    const at::Tensor& src_v_layers,
    at::Tensor& dst_v,
    const at::Tensor& src_indices,
    const at::Tensor& dst_indices,
    int64_t item_size,
    int64_t dst_layout_dim,
    int64_t num_layers,
    int64_t page_size,
    int64_t head_num,
    int64_t block_quota,
    int64_t sgs_per_wg,
    int64_t src_row_stride,
    int64_t dst_row_stride) {
  check_layer_ptr_table(src_k_layers, num_layers, "src_k_layers");
  check_layer_ptr_table(src_v_layers, num_layers, "src_v_layers");
  launch_transfer_kv_page_head<true>(
      nullptr,
      dst_k.data_ptr(),
      nullptr,
      dst_v.data_ptr(),
      src_k_layers.data_ptr<uintptr_t>(),
      nullptr,
      src_v_layers.data_ptr<uintptr_t>(),
      nullptr,
      src_indices,
      dst_indices,
      num_layers,
      item_size,
      0,
      dst_layout_dim,
      page_size,
      head_num,
      block_quota,
      sgs_per_wg,
      0,
      src_row_stride,
      dst_row_stride);
}

// Single-layer, ph→lf.
// layer_id: which layer slot to read from the page-head source layout.
// dst_k/dst_v already point to the correct layer's contiguous buffer.
SGL_KERNEL_EXPORT void transfer_kv_per_layer_ph_lf(
    const at::Tensor& src_k,
    at::Tensor& dst_k,
    const at::Tensor& src_v,
    at::Tensor& dst_v,
    const at::Tensor& src_indices,
    const at::Tensor& dst_indices,
    int64_t layer_id,
    int64_t item_size,
    int64_t src_layout_dim,
    int64_t page_size,
    int64_t head_num,
    int64_t block_quota,
    int64_t sgs_per_wg,
    int64_t src_row_stride,
    int64_t dst_row_stride) {
  // We launch with start_layer=layer_id, num_layers=1 so the ph offset
  // function reads the correct layer slot from the source.
  launch_transfer_kv_page_head<false>(
      src_k.data_ptr(),
      dst_k.data_ptr(),
      src_v.data_ptr(),
      dst_v.data_ptr(),
      nullptr,
      nullptr,
      nullptr,
      nullptr,
      src_indices,
      dst_indices,
      1,
      item_size,
      src_layout_dim,
      0,
      page_size,
      head_num,
      block_quota,
      sgs_per_wg,
      layer_id,
      src_row_stride,
      dst_row_stride);
}

// Single-layer, pf→lf, K+V.
// src_k/src_v are the page-first pool base pointers; layer_id selects the layer
// slot within each page.  dst_k/dst_v are the contiguous per-layer buffers.
SGL_KERNEL_EXPORT void transfer_kv_per_layer_pf_lf(
    const at::Tensor& src_k,
    at::Tensor& dst_k,
    const at::Tensor& src_v,
    at::Tensor& dst_v,
    const at::Tensor& src_indices,
    const at::Tensor& dst_indices,
    int64_t layer_id,
    int64_t item_size,
    int64_t src_layout_dim,
    int64_t block_quota,
    int64_t sgs_per_wg,
    int64_t src_row_stride,
    int64_t dst_row_stride) {
  launch_transfer_kv_page_first<false, true>(
      src_k.data_ptr(),
      dst_k.data_ptr(),
      src_v.data_ptr(),
      dst_v.data_ptr(),
      nullptr,
      nullptr,
      nullptr,
      nullptr,
      src_indices,
      dst_indices,
      layer_id,
      1,
      item_size,
      src_layout_dim,
      0,
      block_quota,
      sgs_per_wg,
      src_row_stride,
      dst_row_stride);
}

// All-layers, lf_tbl→pf, K+V.
SGL_KERNEL_EXPORT void transfer_kv_all_layer_lf_pf(
    const at::Tensor& src_k_layers,
    at::Tensor& dst_k,
    const at::Tensor& src_v_layers,
    at::Tensor& dst_v,
    const at::Tensor& src_indices,
    const at::Tensor& dst_indices,
    int64_t item_size,
    int64_t dst_layout_dim,
    int64_t num_layers,
    int64_t block_quota,
    int64_t sgs_per_wg,
    int64_t src_row_stride,
    int64_t dst_row_stride) {
  check_layer_ptr_table(src_k_layers, num_layers, "src_k_layers");
  check_layer_ptr_table(src_v_layers, num_layers, "src_v_layers");
  launch_transfer_kv_page_first<false, false>(
      nullptr,
      dst_k.data_ptr(),
      nullptr,
      dst_v.data_ptr(),
      src_k_layers.data_ptr<uintptr_t>(),
      nullptr,
      src_v_layers.data_ptr<uintptr_t>(),
      nullptr,
      src_indices,
      dst_indices,
      0,
      num_layers,
      item_size,
      0,
      dst_layout_dim,
      block_quota,
      sgs_per_wg,
      src_row_stride,
      dst_row_stride);
}

// Single-layer, pf→lf, K only (MLA).
SGL_KERNEL_EXPORT void transfer_kv_per_layer_mla_pf_lf(
    const at::Tensor& src,
    at::Tensor& dst,
    const at::Tensor& src_indices,
    const at::Tensor& dst_indices,
    int64_t layer_id,
    int64_t item_size,
    int64_t src_layout_dim,
    int64_t block_quota,
    int64_t sgs_per_wg,
    int64_t src_row_stride,
    int64_t dst_row_stride) {
  launch_transfer_kv_page_first<true, true>(
      src.data_ptr(),
      dst.data_ptr(),
      nullptr,
      nullptr,
      nullptr,
      nullptr,
      nullptr,
      nullptr,
      src_indices,
      dst_indices,
      layer_id,
      1,
      item_size,
      src_layout_dim,
      0,
      block_quota,
      sgs_per_wg,
      src_row_stride,
      dst_row_stride);
}

// All-layers, lf_tbl→pf, K only (MLA).
SGL_KERNEL_EXPORT void transfer_kv_all_layer_mla_lf_pf(
    const at::Tensor& src_layers,
    at::Tensor& dst,
    const at::Tensor& src_indices,
    const at::Tensor& dst_indices,
    int64_t item_size,
    int64_t dst_layout_dim,
    int64_t num_layers,
    int64_t block_quota,
    int64_t sgs_per_wg,
    int64_t src_row_stride,
    int64_t dst_row_stride) {
  check_layer_ptr_table(src_layers, num_layers, "src_layers");
  launch_transfer_kv_page_first<true, false>(
      nullptr,
      dst.data_ptr(),
      nullptr,
      nullptr,
      src_layers.data_ptr<uintptr_t>(),
      nullptr,
      nullptr,
      nullptr,
      src_indices,
      dst_indices,
      0,
      num_layers,
      item_size,
      0,
      dst_layout_dim,
      block_quota,
      sgs_per_wg,
      src_row_stride,
      dst_row_stride);
}

// ===========================================================================
// HiCache page_unified transfer (XPU counterpart of sglang's
// kernels/ops/kvcache/hicache.py *_page_unified ops).
//
// One host page, in this byte order (sglang mem_cache/pool_host/page_unified.py):
//   MHA: [head_group, layer, 2, page_size, head_in_group, head_dim]   K=0, V=1
//   MLA: [layer, page_size, dim]
// The order is shared with CUDA writers through L3 and pinned by the namespace
// digest "page-unified-v1"; change the work mapping, never the addressing.
//
//   load      (page_unified -> lf, one layer):  TOKEN indices, host/device paired
//   write-back(lf -> page_unified, all layers): PAGE ids, host/device paired
//
// Unlike CUDA, write-back stores straight into the pinned host page instead of
// staging on the device, as the pf/ph kernels above do.
//
// Contract: each op is one kernel on the current queue and returns without
// waiting. Written-back host bytes are visible to the CPU once that queue has
// completed; the caller waits on it (sglang: the write's finish_event) before
// reading them. The op holds no references: the caller keeps every input alive
// until completion, including the layer buffers behind the uint64 pointer
// tables (torch only keeps the table tensors alive). Work units are independent,
// with no barriers or atomics, so correctness doesn't depend on scheduling.
// ===========================================================================

// Byte strides of the page_unified page; MLA is the MHA case with one head group
// and one component.
struct PageUnifiedGeometry {
  int64_t group_bytes;       // one head group's row for one token: the copy unit
  int64_t component_bytes;   // page_size * group_bytes: one K (or V) run
  int64_t layer_bytes;       // components * component_bytes
  int64_t head_group_bytes;  // num_layers * layer_bytes
  int64_t bytes_per_page;    // num_groups * head_group_bytes
};

static PageUnifiedGeometry make_page_unified_geometry(
    int64_t num_layers, int64_t num_groups, int64_t components, int64_t page_size, int64_t group_bytes) {
  const int64_t component_bytes = page_size * group_bytes;
  const int64_t layer_bytes = components * component_bytes;
  const int64_t head_group_bytes = num_layers * layer_bytes;
  return {group_bytes, component_bytes, layer_bytes, head_group_bytes, num_groups * head_group_bytes};
}

// The host page_unified buffer's shape must spell out the geometry; the kernels
// address it by those numbers alone. A geometry argument of -1 is read from the
// shape; any other value is checked against it.
static void check_page_unified_host(
    const at::Tensor& host,
    bool is_mla,
    int64_t& num_layers,
    int64_t& num_groups,
    int64_t& page_size,
    int64_t& group_bytes) {
  // The kernels dereference the pool on the device: pageable CPU memory would
  // fault the GPU (DEVICE_LOST) instead of raising here.
  TORCH_CHECK(
      host.is_xpu() || (host.is_cpu() && host.is_pinned()),
      "page_unified host buffer must be pinned (pin_memory()) or XPU memory");
  TORCH_CHECK(host.is_contiguous(), "page_unified host buffer must be contiguous");
  if (is_mla) {
    TORCH_CHECK(host.dim() == 4, "MLA page_unified host buffer must be [page, layer, page_size, dim]");
  } else {
    TORCH_CHECK(
        host.dim() == 7,
        "MHA page_unified host buffer must be [page, head_group, layer, 2, page_size, head_in_group, head_dim]");
    TORCH_CHECK(host.size(3) == 2, "host buffer K/V dim must be 2");
  }
  const int64_t elem = static_cast<int64_t>(host.element_size());
  const int64_t shape_layers = host.size(is_mla ? 1 : 2);
  const int64_t shape_groups = is_mla ? 1 : host.size(1);
  const int64_t shape_page_size = host.size(is_mla ? 2 : 4);
  const int64_t shape_group_bytes = is_mla ? host.size(3) * elem : host.size(5) * host.size(6) * elem;
  const auto resolve = [](int64_t& value, int64_t from_shape, const char* msg) {
    if (value == -1) value = from_shape;
    TORCH_CHECK(value == from_shape, msg);
  };
  resolve(num_layers, shape_layers, "host buffer layer dim != num_layers");
  resolve(num_groups, shape_groups, "host buffer head_group dim != num_groups");
  resolve(page_size, shape_page_size, "host buffer page_size dim != page_size");
  resolve(
      group_bytes,
      shape_group_bytes,
      is_mla ? "host buffer row bytes != row_bytes" : "host buffer group bytes != group_bytes");
  TORCH_CHECK(num_layers > 0 && num_groups > 0 && page_size > 0, "page_unified dims must be positive");
  // The same 16-byte unit as sglang's PageUnifiedLayout.__post_init__; every host
  // offset is then 16-byte aligned, which the 16-byte copies rely on.
  TORCH_CHECK(group_bytes > 0 && group_bytes % 16 == 0, "group_bytes must be a positive multiple of 16");
  TORCH_CHECK(
      reinterpret_cast<uintptr_t>(host.data_ptr()) % 16 == 0, "page_unified host buffer must be 16-byte aligned");
}

static void check_paired_indices(const at::Tensor& src, const at::Tensor& dst, const char* kind) {
  // int32 or int64, as in CUDA's page_unified ops; both sides must match.
  TORCH_CHECK(src.scalar_type() == at::kInt || src.scalar_type() == at::kLong, kind, " indices must be int32 or int64");
  TORCH_CHECK(src.scalar_type() == dst.scalar_type(), kind, " indices must have the same dtype");
  TORCH_CHECK(src.numel() == dst.numel(), kind, " index count mismatch");
  // The kernel dereferences them; a CPU tensor would be pageable host memory.
  TORCH_CHECK(src.is_xpu() && dst.is_xpu(), kind, " indices must be on the XPU device");
  TORCH_CHECK(src.is_contiguous() && dst.is_contiguous(), kind, " indices must be contiguous");
}

// A load's device destination: an XPU [num_tokens, ...] buffer whose rows are
// packed `row_bytes` and sit `row_stride` bytes apart (stride(0), which is how
// sglang's strided per-layer views carry the unified pool's row stride).
static void check_device_rows(const at::Tensor& t, int64_t row_bytes, int64_t row_stride, const char* name) {
  TORCH_CHECK(t.is_xpu(), name, " must be on the XPU device");
  TORCH_CHECK(t.dim() >= 1, name, " must be [num_tokens, ...]");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(t.data_ptr()) % 8 == 0, name, " must be 8-byte aligned");
  const int64_t elem = static_cast<int64_t>(t.element_size());
  int64_t row_elems = 1;
  for (int64_t d = t.dim() - 1; d >= 1; --d) {
    TORCH_CHECK(t.size(d) == 1 || t.stride(d) == row_elems, name, " rows must be packed");
    row_elems *= t.size(d);
  }
  TORCH_CHECK(row_elems * elem == row_bytes, name, " row is ", row_elems * elem, " bytes, expected ", row_bytes);
  TORCH_CHECK(
      t.size(0) <= 1 || t.stride(0) * elem == row_stride,
      name,
      " rows are ",
      t.stride(0) * elem,
      " bytes apart, expected ",
      row_stride);
}

struct SubGroupLaunch {
  int64_t items_per_sg;
  int64_t num_wgs;
  int64_t wg_size;
};

// Same sizing as launch_transfer_kv: a fixed pool of block_quota * sgs_per_wg
// sub-groups, each taking items_per_sg work units (grid-strided for load,
// a contiguous run for write-back).
static int64_t sub_group_pool(int64_t block_quota, int64_t sgs_per_wg) {
  TORCH_CHECK(sgs_per_wg > 0, "sgs_per_wg must be positive");
  TORCH_CHECK(
      sgs_per_wg * XPU_SG_SIZE <= device_max_work_group_size(),
      "sgs_per_wg * ",
      XPU_SG_SIZE,
      " must not exceed the device's max work-group size (",
      device_max_work_group_size(),
      ")");
  return (block_quota > 0 ? block_quota : 16) * sgs_per_wg;
}

static SubGroupLaunch plan_sub_group_launch(int64_t num_units, int64_t block_quota, int64_t sgs_per_wg) {
  const int64_t items_per_sg = div_up(num_units, sub_group_pool(block_quota, sgs_per_wg));
  return {items_per_sg, div_up(num_units, items_per_sg * sgs_per_wg), sgs_per_wg * XPU_SG_SIZE};
}

template <typename Kernel>
static void submit_sub_group_kernel(const Kernel& kernel, const SubGroupLaunch& launch) {
  sycl_kernel_submit(
      sycl::range<1>(static_cast<size_t>(launch.num_wgs * launch.wg_size)),
      sycl::range<1>(static_cast<size_t>(launch.wg_size)),
      get_current_queue(),
      kernel);
}

// Sub-group copies of n elements of T (uint64_t, or a 16-byte pair when both
// sides are 16-byte aligned). The K/V form loads both before storing either, so
// both reads are in flight.
using Word16 = sycl::vec<uint64_t, 2>;

template <typename T>
static inline void sg_copy(T* dst, const T* src, int64_t n, int64_t lane) {
  for (int64_t w = lane; w < n; w += XPU_SG_SIZE) {
    dst[w] = src[w];
  }
}

template <typename T>
static inline void sg_copy_kv(T* dk, T* dv, const T* src, int64_t v_offset, int64_t n, int64_t lane) {
  for (int64_t w = lane; w < n; w += XPU_SG_SIZE) {
    const T k_val = src[w];
    const T v_val = src[w + v_offset];
    dk[w] = k_val;
    dv[w] = v_val;
  }
}

static inline bool aligned16(const void* a, const void* b, int64_t stride) {
  return ((reinterpret_cast<uintptr_t>(a) | reinterpret_cast<uintptr_t>(b) | static_cast<uintptr_t>(stride)) % 16) == 0;
}

// Load one layer. Work unit = one token: the sub-group copies the token's whole
// device row (all head groups), gathering each group's run from its host block.
template <bool IsMLA, typename IdxT>
struct TransferKVPageUnifiedLoadKernel {
  void operator()(sycl::nd_item<1> item) const {
    const int64_t lane = static_cast<int64_t>(item.get_local_id(0)) % XPU_SG_SIZE;
    const int64_t sg_id =
        static_cast<int64_t>(item.get_local_id(0)) / XPU_SG_SIZE +
        static_cast<int64_t>(item.get_group(0)) * (static_cast<int64_t>(item.get_local_range(0)) / XPU_SG_SIZE);
    const int64_t total_sgs =
        static_cast<int64_t>(item.get_group_range(0)) * (static_cast<int64_t>(item.get_local_range(0)) / XPU_SG_SIZE);
    const int64_t group_words = geo_.group_bytes / static_cast<int64_t>(sizeof(uint64_t));
    const int64_t row_words = num_groups_ * group_words;
    const int64_t v_words = geo_.component_bytes / static_cast<int64_t>(sizeof(uint64_t));

    for (int64_t i = 0; i < items_per_sg_; ++i) {
      // Grid-stride: at any instant neighbouring sub-groups copy neighbouring
      // tokens. Measured faster than contiguous runs per sub-group once tokens
      // outnumber the pool (up to 2x with the pool in device memory).
      const int64_t token_i = sg_id + i * total_sgs;
      if (token_i >= num_tokens_) break;

      const int64_t src_token = src_indices_[token_i];
      const int64_t dst_token = dst_indices_[token_i];
      // page_size is a power of two in practice; shift instead of an emulated divide.
      const int64_t src_page = page_shift_ >= 0 ? src_token >> page_shift_ : src_token / page_size_;
      const int64_t src_slot = src_token - src_page * page_size_;
      const char* host_token =
          host_ + src_page * geo_.bytes_per_page + layer_id_ * geo_.layer_bytes + src_slot * geo_.group_bytes;
      auto* dk64 = reinterpret_cast<uint64_t*>(dst_k_ + dst_token * row_stride_);
      auto* dv64 = reinterpret_cast<uint64_t*>(IsMLA ? nullptr : dst_v_ + dst_token * row_stride_);

      if (group_words >= XPU_SG_SIZE) {
        // One head group at a time: a plain strided loop, as in the pf/ph kernels.
        // MLA (one stream) goes 16 bytes wide when the device row is 16-byte
        // aligned and a group still gives every lane one; the host side always is
        // (checked on launch, and group_bytes is a multiple of 16). MHA keeps 8-byte
        // words: with K and V in flight together, 16-byte words measured slower.
        const bool wide = IsMLA && group_words >= 2 * XPU_SG_SIZE && aligned16(dk64, dk64, row_stride_);
        for (int64_t g = 0; g < num_groups_; ++g) {
          const auto* src64 = reinterpret_cast<const uint64_t*>(host_token + g * geo_.head_group_bytes);
          auto* gk64 = dk64 + g * group_words;
          auto* gv64 = IsMLA ? nullptr : dv64 + g * group_words;
          if constexpr (IsMLA) {
            if (wide) {
              sg_copy(reinterpret_cast<Word16*>(gk64), reinterpret_cast<const Word16*>(src64), group_words / 2, lane);
            } else {
              sg_copy(gk64, src64, group_words, lane);
            }
          } else {
            sg_copy_kv(gk64, gv64, src64, v_words, group_words, lane);
          }
        }
      } else {
        // Groups narrower than a sub-group: walk the whole row so every lane
        // works, tracking (g, w) as j advances instead of dividing per word.
        int64_t g = 0;
        int64_t w = lane;
        while (w >= group_words) {
          w -= group_words;
          ++g;
        }
        for (int64_t j = lane; j < row_words; j += XPU_SG_SIZE) {
          const auto* src64 = reinterpret_cast<const uint64_t*>(host_token + g * geo_.head_group_bytes) + w;
          const uint64_t k_val = src64[0];
          if constexpr (!IsMLA) {
            const uint64_t v_val = src64[v_words];
            dv64[j] = v_val;
          }
          dk64[j] = k_val;
          w += XPU_SG_SIZE;
          while (w >= group_words) {  // group_words >= 2, so at most 8 steps
            w -= group_words;
            ++g;
          }
        }
      }
    }
  }

  const char* host_;
  char* dst_k_;
  char* dst_v_;
  const IdxT* src_indices_;
  const IdxT* dst_indices_;
  PageUnifiedGeometry geo_;
  int64_t layer_id_;
  int64_t num_groups_;
  int64_t page_size_;
  int64_t page_shift_;  // log2(page_size), or -1 if page_size is not a power of two
  int64_t num_tokens_;
  int64_t items_per_sg_;
  int64_t row_stride_;  // device row stride, >= num_groups * group_bytes
};

// Write back all layers. A run is one (page, head_group, layer, component): it is
// contiguous on the host. Each run is split into `chunks_` pieces of whole
// tokens, so that few large runs (a 1-page write-back of 1 head group is 64
// runs of 256 KB) still fill the sub-group pool. Work units are (run, chunk)
// in host byte order; each sub-group takes a contiguous range of them, so with
// one unit per sub-group, neighbouring sub-groups store neighbouring host bytes.
template <bool IsMLA, typename IdxT>
struct TransferKVPageUnifiedBackupKernel {
  void operator()(sycl::nd_item<1> item) const {
    constexpr int64_t kComponents = IsMLA ? 1 : 2;
    const int64_t lane = static_cast<int64_t>(item.get_local_id(0)) % XPU_SG_SIZE;
    const int64_t sg_id =
        static_cast<int64_t>(item.get_local_id(0)) / XPU_SG_SIZE +
        static_cast<int64_t>(item.get_group(0)) * (static_cast<int64_t>(item.get_local_range(0)) / XPU_SG_SIZE);
    const int64_t group_words = geo_.group_bytes / static_cast<int64_t>(sizeof(uint64_t));

    for (int64_t i = 0; i < items_per_sg_; ++i) {
      const int64_t work = sg_id * items_per_sg_ + i;
      if (work >= num_work_) break;
      const int64_t run = work / chunks_;
      const int64_t chunk = work - run * chunks_;

      int64_t rest = run;
      const int64_t c = rest % kComponents;
      rest /= kComponents;
      const int64_t layer = rest % num_layers_;
      rest /= num_layers_;
      const int64_t g = rest % num_groups_;
      const int64_t page_i = rest / num_groups_;

      const int64_t src_page = src_pages_[page_i];
      const int64_t dst_page = dst_pages_[page_i];
      const int64_t t_begin = chunk * tokens_per_chunk_;
      const int64_t num_chunk_tokens = sycl::min(tokens_per_chunk_, page_size_ - t_begin);
      auto* run64 = reinterpret_cast<uint64_t*>(
          host_ + dst_page * geo_.bytes_per_page + g * geo_.head_group_bytes + layer * geo_.layer_bytes +
          c * geo_.component_bytes + t_begin * geo_.group_bytes);
      const uintptr_t* tbl = (IsMLA || c == 0) ? src_k_tbl_ : src_v_tbl_;
      const char* src_rows = reinterpret_cast<const char*>(tbl[layer]) +
                             (src_page * page_size_ + t_begin) * row_stride_ + g * geo_.group_bytes;

      if (group_words >= XPU_SG_SIZE) {
        // The host run is 16-byte aligned; go 16 bytes wide when the device rows are.
        const bool wide = group_words >= 2 * XPU_SG_SIZE && aligned16(src_rows, src_rows, row_stride_);
        for (int64_t t = 0; t < num_chunk_tokens; ++t) {
          const auto* src64 = reinterpret_cast<const uint64_t*>(src_rows + t * row_stride_);
          auto* dst64 = run64 + t * group_words;
          if (wide) {
            sg_copy(reinterpret_cast<Word16*>(dst64), reinterpret_cast<const Word16*>(src64), group_words / 2, lane);
          } else {
            sg_copy(dst64, src64, group_words, lane);
          }
        }
      } else {
        // Word j of the chunk is word w of token t, tracked incrementally as in load.
        int64_t t = 0;
        int64_t w = lane;
        while (w >= group_words) {
          w -= group_words;
          ++t;
        }
        for (int64_t j = lane; j < num_chunk_tokens * group_words; j += XPU_SG_SIZE) {
          run64[j] = reinterpret_cast<const uint64_t*>(src_rows + t * row_stride_)[w];
          w += XPU_SG_SIZE;
          while (w >= group_words) {
            w -= group_words;
            ++t;
          }
        }
      }
    }
  }

  char* host_;
  const uintptr_t* src_k_tbl_;
  const uintptr_t* src_v_tbl_;
  const IdxT* src_pages_;
  const IdxT* dst_pages_;
  PageUnifiedGeometry geo_;
  int64_t num_layers_;
  int64_t num_groups_;
  int64_t page_size_;
  int64_t chunks_;            // pieces per run
  int64_t tokens_per_chunk_;  // the last piece may be shorter
  int64_t num_work_;          // runs * chunks_
  int64_t items_per_sg_;
  int64_t row_stride_;  // device row stride, >= num_groups * group_bytes
};

// Calls fn(IdxT{}) with the indices' element type (int32 or int64, checked).
template <typename Fn>
static void dispatch_index_type(const at::Tensor& indices, Fn&& fn) {
  if (indices.scalar_type() == at::kInt) {
    fn(int32_t{});
  } else {
    fn(int64_t{});
  }
}

template <bool IsMLA>
static void launch_page_unified_load(
    const at::Tensor& host,
    at::Tensor& dst_k,
    at::Tensor* dst_v,
    const at::Tensor& src_indices,
    const at::Tensor& dst_indices,
    int64_t layer_id,
    int64_t num_layers,
    int64_t num_groups,
    int64_t page_size,
    int64_t group_bytes,
    int64_t block_quota,
    int64_t sgs_per_wg,
    int64_t dst_row_stride) {
  check_page_unified_host(host, IsMLA, num_layers, num_groups, page_size, group_bytes);
  check_paired_indices(src_indices, dst_indices, "token");
  TORCH_CHECK(layer_id >= 0 && layer_id < num_layers, "layer_id out of range");
  dst_row_stride = resolve_row_stride(dst_row_stride, num_groups * group_bytes, "dst_row_stride");
  check_device_rows(dst_k, num_groups * group_bytes, dst_row_stride, IsMLA ? "dst" : "dst_k");
  if (dst_v != nullptr) {
    check_device_rows(*dst_v, num_groups * group_bytes, dst_row_stride, "dst_v");
    TORCH_CHECK(dst_v->sizes() == dst_k.sizes(), "dst_v must have the same shape as dst_k");
  }
  // A byte copy: no conversion, so a same-width dtype mismatch would be silent.
  TORCH_CHECK(dst_k.scalar_type() == host.scalar_type(), "device buffer dtype must match the host pool's");
  TORCH_CHECK(dst_v == nullptr || dst_v->scalar_type() == host.scalar_type(), "dst_v dtype must match the host pool's");

  const int64_t num_tokens = src_indices.numel();
  if (num_tokens == 0) return;
  const SubGroupLaunch launch = plan_sub_group_launch(num_tokens, block_quota, sgs_per_wg);
  const auto make_kernel = [&](auto idx) {
    using IdxT = decltype(idx);
    return TransferKVPageUnifiedLoadKernel<IsMLA, IdxT>{
        .host_ = static_cast<const char*>(host.data_ptr()),
        .dst_k_ = static_cast<char*>(dst_k.data_ptr()),
        .dst_v_ = dst_v == nullptr ? nullptr : static_cast<char*>(dst_v->data_ptr()),
        .src_indices_ = src_indices.data_ptr<IdxT>(),
        .dst_indices_ = dst_indices.data_ptr<IdxT>(),
        .geo_ = make_page_unified_geometry(num_layers, num_groups, IsMLA ? 1 : 2, page_size, group_bytes),
        .layer_id_ = layer_id,
        .num_groups_ = num_groups,
        .page_size_ = page_size,
        .page_shift_ = (page_size & (page_size - 1)) == 0 ? static_cast<int64_t>(__builtin_ctzll(page_size)) : -1,
        .num_tokens_ = num_tokens,
        .items_per_sg_ = launch.items_per_sg,
        .row_stride_ = dst_row_stride,
    };
  };
#if defined(CUTLASS_SYCL_PROFILING_ENABLED)
  SGL_KERNEL_PERF_BEGIN(
      perf,
      IsMLA ? "transfer_kv_per_layer_mla_page_unified_lf" : "transfer_kv_per_layer_page_unified_lf",
      get_current_queue());
#endif
  dispatch_index_type(src_indices, [&](auto idx) { submit_sub_group_kernel(make_kernel(idx), launch); });
#if defined(CUTLASS_SYCL_PROFILING_ENABLED)
  // Bytes moved: every token's row, for K and V (MHA) or the one latent (MLA).
  SGL_KERNEL_PERF_END(
      perf, static_cast<double>(num_tokens) * static_cast<double>(num_groups * group_bytes) * (IsMLA ? 1.0 : 2.0), 0.0);
#endif
}

template <bool IsMLA>
static void launch_page_unified_backup(
    const at::Tensor& src_k_layers,
    const at::Tensor* src_v_layers,
    at::Tensor& host,
    const at::Tensor& src_pages,
    const at::Tensor& dst_pages,
    int64_t num_layers,
    int64_t num_groups,
    int64_t page_size,
    int64_t group_bytes,
    int64_t block_quota,
    int64_t sgs_per_wg,
    int64_t src_row_stride) {
  check_page_unified_host(host, IsMLA, num_layers, num_groups, page_size, group_bytes);
  check_paired_indices(src_pages, dst_pages, "page");
  check_layer_ptr_table(src_k_layers, num_layers, IsMLA ? "src_layers" : "src_k_layers");
  if (src_v_layers != nullptr) {
    check_layer_ptr_table(*src_v_layers, num_layers, "src_v_layers");
  }
  src_row_stride = resolve_row_stride(src_row_stride, num_groups * group_bytes, "src_row_stride");

  const int64_t num_runs = src_pages.numel() * num_groups * num_layers * (IsMLA ? 1 : 2);
  if (num_runs == 0) return;
  // Split runs into whole-token chunks so (run, chunk) units fill the pool without
  // exceeding it: rounding up would leave every sub-group two units.
  const int64_t wanted_chunks =
      std::min(page_size, std::max<int64_t>(1, sub_group_pool(block_quota, sgs_per_wg) / num_runs));
  const int64_t tokens_per_chunk = div_up(page_size, wanted_chunks);
  const int64_t chunks = div_up(page_size, tokens_per_chunk);
  const SubGroupLaunch launch = plan_sub_group_launch(num_runs * chunks, block_quota, sgs_per_wg);
  const auto make_kernel = [&](auto idx) {
    using IdxT = decltype(idx);
    return TransferKVPageUnifiedBackupKernel<IsMLA, IdxT>{
        .host_ = static_cast<char*>(host.data_ptr()),
        .src_k_tbl_ = src_k_layers.data_ptr<uintptr_t>(),
        .src_v_tbl_ = src_v_layers == nullptr ? nullptr : src_v_layers->data_ptr<uintptr_t>(),
        .src_pages_ = src_pages.data_ptr<IdxT>(),
        .dst_pages_ = dst_pages.data_ptr<IdxT>(),
        .geo_ = make_page_unified_geometry(num_layers, num_groups, IsMLA ? 1 : 2, page_size, group_bytes),
        .num_layers_ = num_layers,
        .num_groups_ = num_groups,
        .page_size_ = page_size,
        .chunks_ = chunks,
        .tokens_per_chunk_ = tokens_per_chunk,
        .num_work_ = num_runs * chunks,
        .items_per_sg_ = launch.items_per_sg,
        .row_stride_ = src_row_stride,
    };
  };
#if defined(CUTLASS_SYCL_PROFILING_ENABLED)
  SGL_KERNEL_PERF_BEGIN(
      perf,
      IsMLA ? "transfer_kv_all_layer_mla_lf_page_unified" : "transfer_kv_all_layer_lf_page_unified",
      get_current_queue());
#endif
  dispatch_index_type(src_pages, [&](auto idx) { submit_sub_group_kernel(make_kernel(idx), launch); });
#if defined(CUTLASS_SYCL_PROFILING_ENABLED)
  // Bytes moved: every run is one page's worth of one group's rows.
  SGL_KERNEL_PERF_END(perf, static_cast<double>(num_runs) * static_cast<double>(page_size * group_bytes), 0.0);
#endif
}

// Single-layer, page_unified -> lf, K+V. src/dst indices are TOKEN ids.
SGL_KERNEL_EXPORT void transfer_kv_per_layer_page_unified_lf(
    const at::Tensor& src,
    at::Tensor& dst_k,
    at::Tensor& dst_v,
    const at::Tensor& src_indices,
    const at::Tensor& dst_indices,
    int64_t layer_id,
    int64_t num_layers,
    int64_t num_groups,
    int64_t page_size,
    int64_t group_bytes,
    int64_t block_quota,
    int64_t sgs_per_wg,
    int64_t dst_row_stride) {
  launch_page_unified_load<false>(
      src,
      dst_k,
      &dst_v,
      src_indices,
      dst_indices,
      layer_id,
      num_layers,
      num_groups,
      page_size,
      group_bytes,
      block_quota,
      sgs_per_wg,
      dst_row_stride);
}

// All-layers, lf_tbl -> page_unified, K+V. src/dst indices are PAGE ids.
SGL_KERNEL_EXPORT void transfer_kv_all_layer_lf_page_unified(
    const at::Tensor& src_k_layers,
    const at::Tensor& src_v_layers,
    at::Tensor& dst,
    const at::Tensor& src_pages,
    const at::Tensor& dst_pages,
    int64_t num_layers,
    int64_t num_groups,
    int64_t page_size,
    int64_t group_bytes,
    int64_t block_quota,
    int64_t sgs_per_wg,
    int64_t src_row_stride) {
  launch_page_unified_backup<false>(
      src_k_layers,
      &src_v_layers,
      dst,
      src_pages,
      dst_pages,
      num_layers,
      num_groups,
      page_size,
      group_bytes,
      block_quota,
      sgs_per_wg,
      src_row_stride);
}

// Single-layer, page_unified -> lf (MLA). src/dst indices are TOKEN ids.
SGL_KERNEL_EXPORT void transfer_kv_per_layer_mla_page_unified_lf(
    const at::Tensor& src,
    at::Tensor& dst,
    const at::Tensor& src_indices,
    const at::Tensor& dst_indices,
    int64_t layer_id,
    int64_t num_layers,
    int64_t page_size,
    int64_t row_bytes,
    int64_t block_quota,
    int64_t sgs_per_wg,
    int64_t dst_row_stride) {
  launch_page_unified_load<true>(
      src,
      dst,
      nullptr,
      src_indices,
      dst_indices,
      layer_id,
      num_layers,
      1,
      page_size,
      row_bytes,
      block_quota,
      sgs_per_wg,
      dst_row_stride);
}

// All-layers, lf_tbl -> page_unified (MLA). src/dst indices are PAGE ids.
SGL_KERNEL_EXPORT void transfer_kv_all_layer_mla_lf_page_unified(
    const at::Tensor& src_layers,
    at::Tensor& dst,
    const at::Tensor& src_pages,
    const at::Tensor& dst_pages,
    int64_t num_layers,
    int64_t page_size,
    int64_t row_bytes,
    int64_t block_quota,
    int64_t sgs_per_wg,
    int64_t src_row_stride) {
  launch_page_unified_backup<true>(
      src_layers,
      nullptr,
      dst,
      src_pages,
      dst_pages,
      num_layers,
      1,
      page_size,
      row_bytes,
      block_quota,
      sgs_per_wg,
      src_row_stride);
}

// ===========================================================================
// Mamba HiCache transfer (SYCL port of sgl-kernel csrc/kvcacheio/transfer_mamba.cuh,
// i.e. TransferMambaKernel::run_pf_lf / ::run_lf_pf)
//
//   load  (pf→lf): dst[dst_idx[i]]        ← src[src_idx[i], layer_id]
//   backup(lf→pf): dst[dst_idx[i], layer] ← src[layer, src_idx[i]]  (all layers)
//
// Layouts (all contiguous):
//   page_first  : [pool, num_layers, item]  per-page stride = num_layers * item
//   layer_first : [num_layers, pool, item]  per-layer stride = pool * item
//   single-layer: [pool, item]              per-page stride = item
//
// Unlike the KV kernels above (which hard-require item_size % 8 == 0), the copy
// unit is chosen at runtime from pointer and stride alignment, so odd Mamba
// state sizes stay correct.
//
// backup takes the contiguous layer_first tensor plus its per-layer byte stride
// where CUDA takes a uint64 array of per-layer pointers: dereferencing a
// host-built pointer array is not portable across SYCL runtimes.
// ===========================================================================

static constexpr int64_t kMambaWgSize = 256;
// Split an item across work-groups only while each still has enough to amortize
// its launch: at least this many units per work-item.
static constexpr int64_t kMambaMinUnitsPerThread = 8;
// Measured on BMG (160 CUs): 1 leaves the large-item copies short of peak, 4 and
// 8 are within noise, so 4 fills the device while keeping chunks as large (and
// as streaming-friendly) as possible.
static constexpr int64_t kMambaGroupsPerCu = 4;

// Widest power-of-two copy unit (≤ 8B) dividing every address and byte stride,
// so every access stays naturally aligned.  OR-ing the quantities makes the
// lowest set bit the minimum over their individual lowest set bits, which is
// exactly the shared 2-power.
static inline int64_t mamba_copy_width(std::initializer_list<int64_t> byte_quantities) {
  int64_t combined = 0;
  for (int64_t q : byte_quantities)
    combined |= q;
  for (int64_t w : {8, 4, 2}) {
    if ((combined & (w - 1)) == 0) return w;
  }
  return 1;
}

// One work-group per copy unit (item for load, item × layer for backup) leaves
// most of the device idle when items are few and large -- 16 pages of 64Ki
// elements is 16 work-groups on a 160-CU GPU, measurably slower than a plain
// PyTorch indexed copy -- so each unit is split into `chunks` contiguous ranges
// until the grid fills the device.  With enough units to fill it (the common
// HiCache case) this returns chunks == 1.
struct MambaChunking {
  int64_t chunks;
  int64_t units_per_chunk;
};

static MambaChunking mamba_plan_chunks(int64_t num_copy_units, int64_t item_units) {
  const int64_t max_chunks = std::max<int64_t>(1, item_units / (kMambaWgSize * kMambaMinUnitsPerThread));
  const int64_t target_wgs = kMambaGroupsPerCu * device_max_compute_units();
  const int64_t wanted = std::clamp<int64_t>(div_up(target_wgs, num_copy_units), 1, max_chunks);
  if (wanted == 1) return {1, item_units};

  // Round up to a whole work-group stride so every chunk boundary stays
  // cache-line aligned, then recompute the count from the rounded size so no
  // work-group is launched for an entirely empty range.
  const int64_t units_per_chunk = div_up(div_up(item_units, wanted), kMambaWgSize) * kMambaWgSize;
  return {div_up(item_units, units_per_chunk), units_per_chunk};
}

// Load: page_first → single-layer.  Grid = (num_items) × (chunks * kMambaWgSize).
// 2-D rather than flat-and-divided so the hardware supplies both indices:
// recovering (item, chunk) from a flat group id costs an int64 div+mod per
// work-item, which measurably slowed the small-item shapes.
template <typename CopyT>
struct TransferMambaLoadKernel {
  [[sycl::reqd_sub_group_size(XPU_SG_SIZE)]] void operator()(sycl::nd_item<2> item) const {
    const int64_t begin = static_cast<int64_t>(item.get_group(1)) * units_per_chunk_;
    if (begin >= item_units_) return;  // only reachable for a tail chunk
    const int64_t end = sycl::min(begin + units_per_chunk_, item_units_);

    const int64_t item_id = static_cast<int64_t>(item.get_group(0));
    const CopyT* src = src_ + src_indices_[item_id] * src_page_stride_ + layer_id_ * item_units_;
    CopyT* dst = dst_ + dst_indices_[item_id] * item_units_;

    const int64_t stride = static_cast<int64_t>(item.get_local_range(1));
    for (int64_t i = begin + static_cast<int64_t>(item.get_local_id(1)); i < end; i += stride) {
      dst[i] = src[i];
    }
  }

  const CopyT* src_;
  CopyT* dst_;
  const int64_t* src_indices_;
  const int64_t* dst_indices_;
  int64_t layer_id_;
  int64_t item_units_;
  int64_t src_page_stride_;
  int64_t units_per_chunk_;
};

// Backup: layer_first → page_first, all layers.
// Grid = (num_items) × (num_layers) × (chunks * kMambaWgSize), 3-D for the same
// reason the load grid is 2-D.
template <typename CopyT>
struct TransferMambaBackupKernel {
  [[sycl::reqd_sub_group_size(XPU_SG_SIZE)]] void operator()(sycl::nd_item<3> item) const {
    const int64_t begin = static_cast<int64_t>(item.get_group(2)) * units_per_chunk_;
    if (begin >= item_units_) return;  // only reachable for a tail chunk
    const int64_t end = sycl::min(begin + units_per_chunk_, item_units_);

    const int64_t item_id = static_cast<int64_t>(item.get_group(0));
    const int64_t layer = static_cast<int64_t>(item.get_group(1));
    const CopyT* src = src_ + layer * src_layer_stride_ + src_indices_[item_id] * item_units_;
    CopyT* dst = dst_ + dst_indices_[item_id] * dst_page_stride_ + layer * item_units_;

    const int64_t stride = static_cast<int64_t>(item.get_local_range(2));
    for (int64_t i = begin + static_cast<int64_t>(item.get_local_id(2)); i < end; i += stride) {
      dst[i] = src[i];
    }
  }

  const CopyT* src_;
  CopyT* dst_;
  const int64_t* src_indices_;
  const int64_t* dst_indices_;
  int64_t item_units_;
  int64_t src_layer_stride_;
  int64_t dst_page_stride_;
  int64_t units_per_chunk_;
};

template <typename CopyT>
static void launch_mamba_load(
    const void* src,
    void* dst,
    const int64_t* src_indices,
    const int64_t* dst_indices,
    int64_t layer_id,
    int64_t item_bytes,
    int64_t src_page_stride_bytes,
    int64_t num_items) {
  constexpr int64_t kUnit = static_cast<int64_t>(sizeof(CopyT));
  const int64_t item_units = item_bytes / kUnit;
  // Plain locals rather than a structured binding: the SYCL device pass compiles
  // as C++17, where capturing one in the command-group lambda is an extension.
  const MambaChunking plan = mamba_plan_chunks(num_items, item_units);
  const int64_t chunks = plan.chunks;

  TransferMambaLoadKernel<CopyT> kernel{
      .src_ = static_cast<const CopyT*>(src),
      .dst_ = static_cast<CopyT*>(dst),
      .src_indices_ = src_indices,
      .dst_indices_ = dst_indices,
      .layer_id_ = layer_id,
      .item_units_ = item_units,
      .src_page_stride_ = src_page_stride_bytes / kUnit,
      .units_per_chunk_ = plan.units_per_chunk,
  };

  sycl_kernel_submit(
      sycl::range<2>(static_cast<size_t>(num_items), static_cast<size_t>(chunks * kMambaWgSize)),
      sycl::range<2>(1, static_cast<size_t>(kMambaWgSize)),
      get_current_queue(),
      kernel);
}

template <typename CopyT>
static void launch_mamba_backup(
    const void* src,
    void* dst,
    const int64_t* src_indices,
    const int64_t* dst_indices,
    int64_t item_bytes,
    int64_t src_layer_stride_bytes,
    int64_t dst_page_stride_bytes,
    int64_t num_items,
    int64_t num_layers) {
  constexpr int64_t kUnit = static_cast<int64_t>(sizeof(CopyT));
  const int64_t item_units = item_bytes / kUnit;
  const MambaChunking plan = mamba_plan_chunks(num_items * num_layers, item_units);
  const int64_t chunks = plan.chunks;

  TransferMambaBackupKernel<CopyT> kernel{
      .src_ = static_cast<const CopyT*>(src),
      .dst_ = static_cast<CopyT*>(dst),
      .src_indices_ = src_indices,
      .dst_indices_ = dst_indices,
      .item_units_ = item_units,
      .src_layer_stride_ = src_layer_stride_bytes / kUnit,
      .dst_page_stride_ = dst_page_stride_bytes / kUnit,
      .units_per_chunk_ = plan.units_per_chunk,
  };

  sycl_kernel_submit(
      sycl::range<3>(
          static_cast<size_t>(num_items), static_cast<size_t>(num_layers), static_cast<size_t>(chunks * kMambaWgSize)),
      sycl::range<3>(1, 1, static_cast<size_t>(kMambaWgSize)),
      get_current_queue(),
      kernel);
}

// Dispatch on the runtime-chosen copy width.  The unit type carries no
// semantics -- this is a byte copy, not a per-dtype instantiation.
#define _MAMBA_DISPATCH_WIDTH(WIDTH, LAUNCH, ...) \
  switch (WIDTH) {                                \
    case 8:                                       \
      LAUNCH<uint64_t>(__VA_ARGS__);              \
      break;                                      \
    case 4:                                       \
      LAUNCH<uint32_t>(__VA_ARGS__);              \
      break;                                      \
    case 2:                                       \
      LAUNCH<uint16_t>(__VA_ARGS__);              \
      break;                                      \
    default:                                      \
      LAUNCH<uint8_t>(__VA_ARGS__);               \
      break;                                      \
  }

// Shared argument validation for both directions; returns the item count.
static int64_t check_mamba_transfer(
    const at::Tensor& src,
    const at::Tensor& dst,
    const at::Tensor& src_indices,
    const at::Tensor& dst_indices,
    int64_t item_size,
    int64_t layout_dim) {
  TORCH_CHECK(src_indices.scalar_type() == at::kLong, "src_indices must be int64");
  TORCH_CHECK(dst_indices.scalar_type() == at::kLong, "dst_indices must be int64");
  TORCH_CHECK(src_indices.numel() == dst_indices.numel(), "index count mismatch");
  TORCH_CHECK(
      src_indices.device().is_xpu() && dst_indices.device().is_xpu(), "src_indices and dst_indices must be on XPU");
  TORCH_CHECK(src_indices.is_contiguous() && dst_indices.is_contiguous(), "indices must be contiguous");
  // Flat byte addressing assumes both pools are contiguous.
  TORCH_CHECK(src.is_contiguous() && dst.is_contiguous(), "src/dst must be contiguous");
  TORCH_CHECK(item_size > 0, "item_size must be positive");
  TORCH_CHECK(layout_dim >= item_size, "layout_dim must be at least item_size");
  TORCH_CHECK(layout_dim % item_size == 0, "layout_dim must be a whole number of items");
  return src_indices.numel();
}

// Load: page_first → single-layer, one layer slot.
// item_size and src_layout_dim are BYTES (per item, and per page in src).
SGL_KERNEL_EXPORT void transfer_kv_mamba_pf_lf(
    const at::Tensor& src,
    at::Tensor& dst,
    const at::Tensor& src_indices,
    const at::Tensor& dst_indices,
    int64_t layer_id,
    int64_t item_size,
    int64_t src_layout_dim) {
  const int64_t num_items = check_mamba_transfer(src, dst, src_indices, dst_indices, item_size, src_layout_dim);
  if (num_items == 0) return;
  TORCH_CHECK(layer_id >= 0 && layer_id < src_layout_dim / item_size, "layer_id out of range for src_layout_dim");

  const auto src_addr = reinterpret_cast<int64_t>(src.const_data_ptr());
  const auto dst_addr = reinterpret_cast<int64_t>(dst.data_ptr());
  const int64_t width = mamba_copy_width({src_addr, dst_addr, item_size, src_layout_dim});

  _MAMBA_DISPATCH_WIDTH(
      width,
      launch_mamba_load,
      src.const_data_ptr(),
      dst.data_ptr(),
      src_indices.const_data_ptr<int64_t>(),
      dst_indices.const_data_ptr<int64_t>(),
      layer_id,
      item_size,
      src_layout_dim,
      num_items);
}

// Backup: layer_first → page_first, all layers.
// item_size and dst_layout_dim are BYTES (per item, and per page in dst).
SGL_KERNEL_EXPORT void transfer_kv_mamba_lf_pf(
    const at::Tensor& src_layers,
    at::Tensor& dst,
    const at::Tensor& src_indices,
    const at::Tensor& dst_indices,
    int64_t item_size,
    int64_t dst_layout_dim,
    int64_t num_layers) {
  const int64_t num_items = check_mamba_transfer(src_layers, dst, src_indices, dst_indices, item_size, dst_layout_dim);
  TORCH_CHECK(num_layers > 0, "num_layers must be positive");
  TORCH_CHECK(src_layers.dim() >= 1 && src_layers.size(0) == num_layers, "src_layers.size(0) must be num_layers");
  TORCH_CHECK(dst_layout_dim / item_size >= num_layers, "dst_layout_dim must hold num_layers items");
  if (num_items == 0) return;

  const int64_t src_layer_stride = src_layers.stride(0) * src_layers.element_size();
  const auto src_addr = reinterpret_cast<int64_t>(src_layers.const_data_ptr());
  const auto dst_addr = reinterpret_cast<int64_t>(dst.data_ptr());
  const int64_t width = mamba_copy_width({src_addr, dst_addr, item_size, dst_layout_dim, src_layer_stride});

  _MAMBA_DISPATCH_WIDTH(
      width,
      launch_mamba_backup,
      src_layers.const_data_ptr(),
      dst.data_ptr(),
      src_indices.const_data_ptr<int64_t>(),
      dst_indices.const_data_ptr<int64_t>(),
      item_size,
      src_layer_stride,
      dst_layout_dim,
      num_items,
      num_layers);
}

#undef _MAMBA_DISPATCH_WIDTH
