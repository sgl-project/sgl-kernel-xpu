// SPDX-License-Identifier: Apache-2.0
// Host-side checks shared by the Qwen4 MoE decode kernels' entry points.
#pragma once

#include <ATen/ATen.h>
#include <c10/util/Exception.h>
#include <c10/xpu/XPUFunctions.h>

#include <array>
#include <atomic>
#include <cstdint>
#include <sycl/sycl.hpp>

#include "fail_host.hpp"

namespace qwen4_mono {

// ---- device: the 32 Xe cores a launch keeps resident -------------------------------------
// Every launch runs 32 work-groups that wait on each other, one resident per Xe core: on a
// device with fewer cores the waits cannot complete (each wait would only time out).
constexpr int kResidentWorkGroups = 32;

inline int xe_cores_of(int device) {
  const sycl::device& dev = c10::xpu::get_raw_device((c10::DeviceIndex)device);
  if (!dev.has(sycl::aspect::ext_intel_gpu_slices) || !dev.has(sycl::aspect::ext_intel_gpu_subslices_per_slice))
    return 0;
  return (int)(dev.get_info<sycl::ext::intel::info::device::gpu_slices>() *
               dev.get_info<sycl::ext::intel::info::device::gpu_subslices_per_slice>());
}

// cached per device
inline int xe_cores(int device) {
  static std::array<std::atomic<int>, 64> known{};  // 0 unknown, else cores + 1
  if (device < 0 || device >= (int)known.size()) return xe_cores_of(device);
  int v = known[device].load(std::memory_order_relaxed);
  if (v == 0) {
    v = xe_cores_of(device) + 1;
    known[device].store(v, std::memory_order_relaxed);
  }
  return v - 1;
}

inline void require_resident(int device, const char* who) {
  const int cores = xe_cores(device);
  TORCH_CHECK(
      cores >= kResidentWorkGroups,
      who,
      ": xpu:",
      device,
      " has ",
      cores,
      " Xe cores; the kernel keeps ",
      kResidentWorkGroups,
      " work-groups resident (one per Xe core) and needs at least that many");
}

// ---- the full-attention kernels' 64 inputs: dtype of each ----------------------------------
// f fp8 e4m3, s fp32, b bf16, i int32, l int64; r the rotary cos/sin table (30): bf16 for the
// one-row kernel, fp32 for the multi-row kernel (python/sgl_kernel/monokernel/qwen4/ops.py
// FULL_INPUT_NAMES has the names)
constexpr char kFullDtypes[] =
    "fsfsssffss"  //  0..9   projections, scales, k/v scale, routed experts
    "bfsfsbbbfs"  // 10..19  router, shared expert, q/k norm, indexer projection
    "bbbbbbbbbb"  // 20..29  indexer norms, hyper-connection weights
    "rlbbbblbbb"  // 30..39  rope table, axis map, gemma weights, positions, hidden, residual, k cache
    "bblbiiiiii"  // 40..49  v cache, QSA states, sequence metadata
    "llilliiill"  // 50..59  indexer metadata
    "lill";       // 60..63
static_assert(sizeof(kFullDtypes) == 64 + 1, "one dtype per full-attention input");

inline at::ScalarType full_input_dtype(int i, bool multi_row) {
  switch (kFullDtypes[i]) {
    case 'f':
      return at::kFloat8_e4m3fn;
    case 's':
      return at::kFloat;
    case 'b':
      return at::kBFloat16;
    case 'i':
      return at::kInt;
    case 'l':
      return at::kLong;
    default:
      return multi_row ? at::kFloat : at::kBFloat16;
  }
}

inline void check_full_dtype(const at::Tensor& t, int i, bool multi_row, const char* who) {
  const at::ScalarType want = full_input_dtype(i, multi_row);
  TORCH_CHECK(t.scalar_type() == want, who, ": input ", i, " dtype ", t.scalar_type(), " expected ", want);
}

// ---- the routed experts -----------------------------------------------------------------
constexpr int64_t kExperts = 256;

// Routed experts [E][n][k] fp8 e4m3 in Layout-B, the layout the Xe2 MoE GEMMs read
// (sgl_kernel.prepare_moe_weights): strides (n * k, 1, n), i.e. each expert stored as
// k rows of n bytes, 64-B aligned for the 2D block loads. Returns the storage pointer.
inline const uint8_t* routed_experts(const at::Tensor& t, int64_t n, int64_t k, const char* who, const char* name) {
  TORCH_CHECK(
      t.scalar_type() == at::kFloat8_e4m3fn && t.dim() == 3 && t.size(0) == kExperts && t.size(1) == n &&
          t.size(2) == k && t.stride(0) == n * k && t.stride(1) == 1 && t.stride(2) == n &&
          reinterpret_cast<uintptr_t>(t.data_ptr()) % 64 == 0,
      who,
      ": ",
      name,
      " must be e4m3 [",
      kExperts,
      ", ",
      n,
      ", ",
      k,
      "] in Layout-B (strides (",
      n * k,
      ", 1, ",
      n,
      "), 64-B aligned: sgl_kernel.prepare_moe_weights; the qwen4 monokernel ops convert it), got ",
      t.scalar_type(),
      " ",
      t.sizes(),
      " strides ",
      t.strides());
  return static_cast<const uint8_t*>(t.data_ptr());
}

// w13 [E][2 * I][H] and w2 [E][H][I] of the 35B-A3B shapes at TP2
constexpr int64_t kHidden = 2048;
constexpr int64_t kExpertInter = 256;

inline const uint8_t* routed_w13(const at::Tensor& t, const char* who) {
  return routed_experts(t, 2 * kExpertInter, kHidden, who, "mlp.experts.w13_weight");
}
inline const uint8_t* routed_w2(const at::Tensor& t, const char* who) {
  return routed_experts(t, kHidden, kExpertInter, who, "mlp.experts.w2_weight");
}

// ---- fail-stop: the waits' deadline and the host copy of the fail word (fail_host.hpp) -----
// Writes the address of slot `slot` of `host` (pinned int32, kept alive by the caller for the
// instance's lifetime) and the wait deadline into the control block whose fail word is at byte
// `fail_bytes` of `scratch`. Waits for the copy (made once, before the first launch).
inline void link_fail_host(
    sycl::queue& q,
    void* scratch,
    size_t fail_bytes,
    const at::Tensor& host,
    int64_t slot,
    double deadline_s,
    const char* who) {
  TORCH_CHECK(
      host.is_cpu() && host.is_pinned() && host.scalar_type() == at::kInt && host.is_contiguous(),
      who,
      ": the fail words' host copy must be a pinned contiguous int32 CPU tensor");
  TORCH_CHECK(slot >= 0 && slot < host.numel(), who, ": fail slot ", slot, " outside [0, ", host.numel(), ")");
  TORCH_CHECK(deadline_s > 0.0 && deadline_s <= 600.0, who, ": the deadline must be in (0, 600] s, got ", deadline_s);
  static_assert(kDeadlineWord == kFailHostWord + 2, "the address and the deadline are adjacent");
  const uint64_t words[2] = {
      reinterpret_cast<uint64_t>(host.data_ptr<int32_t>() + slot), (uint64_t)(deadline_s * kClockHz)};
  q.memcpy(static_cast<char*>(scratch) + fail_bytes + sizeof(uint32_t) * kFailHostWord, words, sizeof(words)).wait();
}

}  // namespace qwen4_mono
