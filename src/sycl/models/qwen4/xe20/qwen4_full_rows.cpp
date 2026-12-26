// SPDX-License-Identifier: Apache-2.0
// qwen4_full_rows.cpp -- torch ops (sgl_kernel::qwen4_full_rows_*) of the multi-row (2..8 rows)
// decoder_layer_full_decode TP2 mono kernel: one kernel launch per call per rank for a whole
// full-attention decoder layer of the Qwen4 mono decode, at a run-time row count.
// The kernel source (full_rows/full_rows_kernel.hpp) is compiled into THIS translation unit (one
// library per xe20 .cpp); the ops are registered when the library loads
// (python/sgl_kernel/monokernel/qwen4/ops.py loads it), and the layer's mailbox pair is the one the
// runtime's pool (qwen4_full_ipc_*) hands to qwen4_full_rows_init.
// One instance per decoder layer: its own scratch (the launch counter the mailbox epoch comes from, the
// synchronisation counters, the partials), its own mailbox pair; the kernel keeps no process-wide state
// of the instances (DlfdInstance is a launch argument). qwen4_full_rows_init makes the instance and
// returns its handle.
// Production layout: the five fp8 linear weights (qkv_proj, o_proj, shared gate_up, shared down,
// indexer index_qk_proj) are read as the model's own [N, K] row-major storage. They are accepted
// either as that storage tensor or as the framework's view of it (storage.permute(1, 0): shape
// [K, N], strides [1, K]); the storage pointer is passed as is -- no copy, no repack.
#include <ATen/ATen.h>
#include <c10/xpu/XPUFunctions.h>
#include <c10/xpu/XPUStream.h>
#include <torch/all.h>
#include <torch/library.h>

#include <cstdint>
#include <cstring>
#include <limits>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <sycl/ext/oneapi/experimental/prefetch.hpp>
#include <sycl/sycl.hpp>
#include <vector>

// The kernel source defines the global names decoder_layer_full_decode, DlfdInstance, ...; they
// stay private to this library (the 1-row kernel's library defines names of its own).
#pragma GCC visibility push(hidden)
#include "full_rows/full_rows_kernel.hpp"
#include "host_checks.h"
#pragma GCC visibility pop

namespace {

sycl::queue& queue_of(int idx) {
  return c10::xpu::getCurrentXPUStream(idx).queue();
}

constexpr int N_IN = LAYER_N_IN;  // kernel inputs, the order of the 1-row kernel's inputs
constexpr int IN_POS = 36;        // in.positions        [3][rows] int64
constexpr int IN_HID = 37;        // in.hidden_states    [rows][8192] bf16
constexpr int IN_RES = 38;        // state.residual      [rows][8192] bf16, updated IN PLACE
constexpr int IN_SEQ = 44;        // attention seq lens  [batch]
constexpr int IN_TOK2B = 45;      // token -> batch      [rows]
constexpr int IN_SLOT = 46;       // token_slot_table    [rows][slot_stride] int32
constexpr int IN_ISEQ = 47;       // indexer seq lens    [rows]
constexpr int IN_WLOC = 52;       // write locations     [rows]
constexpr int IN_PT = 55;         // decode_page_table   [rows][pt_w] int32
constexpr int IN_DLEN = 56;       // decode_len          [rows]
constexpr int IN_DLPOS = 57;      // decode_last_pos     [rows]
constexpr int IN_RING = 58;       // ring_slots          [rows]
constexpr int IN_OUTLOC = 63;     // out_loc             [rows]
constexpr int64_t kHidden = 8192;

// production-layout fp8 weights: input index -> storage [N, K]
struct WSpec {
  int idx;
  long long n, k;
};
const WSpec kProdW[] = {{0, 4608, 2048}, {2, 2048, 2048}, {11, 512, 2048}, {13, 2048, 256}, {18, 640, 2048}};

bool is_prod_weight(int i, long long* n, long long* k) {
  for (const auto& w : kProdW)
    if (w.idx == i) {
      *n = w.n;
      *k = w.k;
      return true;
    }
  return false;
}

// ---- one kernel instance per decoder layer -----------------------------------------------
struct LayerState {
  at::Tensor scratch;  // the instance's scratch (zeroed once); defined while the instance lives
  size_t scratch_bytes = 0;
  uint32_t* mb_own = nullptr;
  uint32_t* mb_peer = nullptr;
  int max_pt_w = 0;
  int rank = -1;
  int dev = -1;
};
std::vector<LayerState> h_layers;  // by handle; a shut down instance has no scratch

LayerState& layer_state(int64_t handle) {
  TORCH_CHECK(
      handle >= 0 && handle < (int64_t)h_layers.size() && h_layers[handle].scratch.defined(),
      "full rows: no kernel instance with handle ",
      handle);
  return h_layers[handle];
}

int64_t mailbox_bytes() {
  return (int64_t)2 * dlfdm::MR * dlfdm::HS * (int64_t)sizeof(uint32_t);
}
int64_t max_rows() {
  return (int64_t)dlfdm::MR;
}
int64_t num_inputs() {
  return (int64_t)N_IN;
}

// init: makes the instance of one decoder layer. max_pt_w is the widest compressed page table the layer
// will see (its scratch is sized for it); the layer's own mailbox pair (this rank's region, the peer's
// mapping of the same region, from the runtime's pool) is handed to it. COLLECTIVE (both ranks make the
// same instances in the same order, then a host barrier before the first run). Returns the handle.
int64_t init(int64_t max_pt_w, int64_t mb_own, int64_t mb_peer, int64_t rank, int64_t device_index) {
  TORCH_CHECK(rank == 0 || rank == 1, "full rows: bad rank ", rank);
  TORCH_CHECK(mb_own != 0 && mb_peer != 0, "full rows: mailbox pointers not set");
  TORCH_CHECK(mb_own != mb_peer, "full rows: the mailbox pair must be this rank's region and the peer's");
  TORCH_CHECK(max_pt_w > 0, "full rows: bad page-table width ", max_pt_w);
  qwen4_mono::require_resident((int)device_index, "full rows");
  LayerState s;
  s.max_pt_w = (int)max_pt_w;
  s.scratch_bytes = dlfdm::scratch_bytes((int)max_pt_w * dlfdm::CPAGE);
  // zero ONCE: the launch counter (epoch) and the barrier counter start at 0 and live on the device
  s.scratch = at::zeros(
      {(int64_t)s.scratch_bytes},
      at::TensorOptions().dtype(at::kByte).device(c10::Device(c10::DeviceType::XPU, (c10::DeviceIndex)device_index)));
  s.mb_own = (uint32_t*)(uintptr_t)mb_own;
  s.mb_peer = (uint32_t*)(uintptr_t)mb_peer;
  s.rank = (int)rank;
  s.dev = (int)device_index;
  h_layers.push_back(std::move(s));
  return (int64_t)h_layers.size() - 1;
}

// One decode step of a layer on the current XPU stream: exactly one kernel enqueue, no host->device
// copy, no allocation (graph-capture safe).
//   inputs : the 64 tensors in the 1-row kernel's input order (38 state.residual and 39..43 the caches are
//            updated IN PLACE); the cos/sin table (30) is the fp32 production tensor
//   out    : [rows, 8192] bf16, the layer output
//   handle : the layer's instance (qwen4_full_rows_init)
void run(const std::vector<at::Tensor>& inputs, at::Tensor& out, int64_t rank, int64_t handle) {
  LayerState& s = layer_state(handle);
  TORCH_CHECK(rank == s.rank, "full rows run: rank ", rank, " is not the initialized rank ", s.rank);
  TORCH_CHECK((int)inputs.size() == N_IN, "full rows run: expected ", N_IN, " inputs, got ", inputs.size());
  const int dev = out.get_device();
  TORCH_CHECK(out.is_xpu() && dev == s.dev, "full rows run: out must be on xpu:", s.dev);
  const auto& hid = inputs[IN_HID];
  TORCH_CHECK(hid.dim() == 2, "full rows run: in.hidden_states must be [rows][", kHidden, "]");
  const int rows = (int)hid.size(0);
  TORCH_CHECK(
      rows >= 2 && rows <= dlfdm::MR, "full rows run: rows ", rows, " outside the kernel's range [2, ", dlfdm::MR, "]");
  TORCH_CHECK(
      hid.size(1) == kHidden && hid.scalar_type() == at::kBFloat16 && hid.is_contiguous(),
      "full rows run: in.hidden_states must be contiguous bf16 [rows][",
      kHidden,
      "]");
  const auto& res = inputs[IN_RES];
  TORCH_CHECK(
      res.sizes() == hid.sizes() && res.scalar_type() == at::kBFloat16 && res.is_contiguous(),
      "full rows run: state.residual must be contiguous bf16 [rows][",
      kHidden,
      "]");
  TORCH_CHECK(
      out.sizes() == hid.sizes() && out.scalar_type() == at::kBFloat16 && out.is_contiguous(),
      "full rows run: out must be a contiguous bf16 [rows][",
      kHidden,
      "] XPU tensor");
  // the kernel reads positions as a dense [3][rows] int64 block (index a * rows + r)
  const auto& pos = inputs[IN_POS];
  TORCH_CHECK(
      pos.dim() == 2 && pos.size(0) == 3 && pos.size(1) == rows && pos.is_contiguous() &&
          pos.scalar_type() == at::kLong,
      "full rows run: in.positions must be a contiguous int64 [3][rows] tensor");
  TORCH_CHECK(
      inputs[IN_SLOT].dim() == 2 && inputs[IN_SLOT].stride(1) == 1 && inputs[IN_SLOT].size(0) >= rows,
      "full rows run: the token slot table must have unit inner stride and a row per token");
  // the kernel indexes the slot table with 32-bit offsets (rows * stride stays within int32 for the
  // runtime's width of MAX_CONTEXT + 1 and at most 8 rows)
  TORCH_CHECK(
      inputs[IN_SLOT].stride(0) * dlfdm::MR <= std::numeric_limits<int32_t>::max(),
      "full rows run: the token slot table stride is too large");
  const int slot_stride = (int)inputs[IN_SLOT].stride(0);
  const auto& pt = inputs[IN_PT];
  TORCH_CHECK(pt.dim() == 2 && pt.size(0) >= rows && pt.stride(1) == 1, "full rows run: bad decode page table");
  const int pt_w = (int)pt.size(1);
  TORCH_CHECK(pt.stride(0) == pt_w, "full rows run: the decode page table must be row-contiguous");
  TORCH_CHECK(
      pt_w <= s.max_pt_w, "full rows run: decode page-table width ", pt_w, " exceeds this layer's ", s.max_pt_w);
  // per-row metadata the kernel indexes by row
  for (const int i : {IN_TOK2B, IN_ISEQ, IN_WLOC, IN_DLEN, IN_DLPOS, IN_RING, IN_OUTLOC, IN_SEQ})
    TORCH_CHECK(inputs[i].numel() >= rows, "full rows run: input ", i, " has fewer than ", rows, " entries");
  void* ptrs[N_IN];
  for (int i = 0; i < N_IN; ++i) {
    const auto& t = inputs[i];
    TORCH_CHECK(t.is_xpu() && t.get_device() == dev, "full rows run: input ", i, " not on xpu:", dev);
    qwen4_mono::check_full_dtype(t, i, true, "full rows run");
    long long n = 0, k = 0;
    if (i == 6 || i == 7) {
      ptrs[i] =
          (void*)(i == 6 ? qwen4_mono::routed_w13(t, "full rows run") : qwen4_mono::routed_w2(t, "full rows run"));
      continue;
    }
    if (is_prod_weight(i, &n, &k)) {
      // the model's [N, K] storage, or its [K, N] view with strides [1, K]
      const bool storage = t.dim() == 2 && t.size(0) == n && t.size(1) == k && t.is_contiguous();
      const bool view = t.dim() == 2 && t.size(0) == k && t.size(1) == n && t.stride(0) == 1 && t.stride(1) == k;
      TORCH_CHECK(
          storage || view,
          "full rows run: weight input ",
          i,
          " must be the [",
          n,
          ", ",
          k,
          "] row-major storage or its permute(1, 0) view");
    } else if (i != IN_SLOT && i != IN_PT) {
      TORCH_CHECK(t.is_contiguous(), "full rows run: input ", i, " must be contiguous");
    }
    ptrs[i] = t.data_ptr();
  }
  DlfdInstance inst;
  inst.scratch = (uint8_t*)s.scratch.data_ptr();
  inst.scratch_bytes = s.scratch_bytes;
  inst.mb_own = s.mb_own;
  inst.mb_peer = s.mb_peer;
  inst.rows = rows;
  inst.slot_stride = slot_stride;
  inst.slot_width = (int)inputs[IN_SLOT].size(1);
  inst.pt_w = pt_w;
  inst.sc_cap = pt_w * dlfdm::CPAGE;
  inst.sc_stride = (int)dlfdm::sc_alloc_floats(inst.sc_cap);
  decoder_layer_full_decode(queue_of(dev), inst, ptrs, out.data_ptr(), res.data_ptr(), s.rank);
}

// (launches, barrier counter, sticky fail code) of an instance's scratch
std::vector<int64_t> read_ctrl(int64_t handle) {
  LayerState& s = layer_state(handle);
  uint32_t ctl[dlfdm::CTL_FAIL + 1];
  queue_of(s.dev).memcpy(ctl, s.scratch.data_ptr(), sizeof(ctl)).wait();
  return {(int64_t)(ctl[dlfdm::CTL_LAUNCH] / dlfdm::NWG), (int64_t)ctl[dlfdm::CTL_BAR], (int64_t)ctl[dlfdm::CTL_FAIL]};
}

// links an instance's fail word to slot `slot` of its pinned host copy
void link_fail_host(int64_t handle, const at::Tensor& host, int64_t slot, double deadline_s) {
  LayerState& s = layer_state(handle);
  qwen4_mono::link_fail_host(
      queue_of(s.dev),
      s.scratch.data_ptr(),
      sizeof(uint32_t) * dlfdm::CTL_FAIL,
      host,
      slot,
      deadline_s,
      "qwen4_full_rows_link_fail_host");
}

// frees an instance's scratch (the mailbox pool is the caller's)
void shutdown(int64_t handle) {
  LayerState& s = layer_state(handle);
  queue_of(s.dev).wait();
  s = LayerState();
}

}  // namespace

TORCH_LIBRARY_FRAGMENT(sgl_kernel, m) {
  m.def("qwen4_full_rows_mailbox_bytes() -> int");
  m.impl("qwen4_full_rows_mailbox_bytes", c10::DispatchKey::BackendSelect, &mailbox_bytes);
  m.def("qwen4_full_rows_max_rows() -> int");
  m.impl("qwen4_full_rows_max_rows", c10::DispatchKey::BackendSelect, &max_rows);
  m.def("qwen4_full_rows_num_inputs() -> int");
  m.impl("qwen4_full_rows_num_inputs", c10::DispatchKey::BackendSelect, &num_inputs);
  m.def("qwen4_full_rows_init(int max_pt_w, int mb_own, int mb_peer, int rank, int device_index) -> int");
  m.impl("qwen4_full_rows_init", c10::DispatchKey::BackendSelect, &init);
  m.def("qwen4_full_rows_run(Tensor[] inputs, Tensor(a!) out, int rank, int handle) -> ()");
  m.impl("qwen4_full_rows_run", torch::kXPU, &run);
  m.def("qwen4_full_rows_read_ctrl(int handle) -> int[]");
  m.impl("qwen4_full_rows_read_ctrl", c10::DispatchKey::BackendSelect, &read_ctrl);
  m.def("qwen4_full_rows_link_fail_host(int handle, Tensor host, int slot, float deadline_s) -> ()");
  m.impl("qwen4_full_rows_link_fail_host", torch::kCPU, &link_fail_host);
  m.def("qwen4_full_rows_shutdown(int handle) -> ()");
  m.impl("qwen4_full_rows_shutdown", c10::DispatchKey::BackendSelect, &shutdown);
}
