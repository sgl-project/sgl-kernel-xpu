// SPDX-License-Identifier: Apache-2.0
// qwen4_full_decode.cpp -- torch ops (sgl_kernel::qwen4_full_*) of the decoder_layer_full_decode
// TP2 mono kernel (one kernel per call per rank) + the Level Zero IPC helpers its in-kernel
// all-reduce mailbox needs (one region per rank, opened by the peer). The kernel source
// (full/decoder_layer_full_decode.hpp) keeps its global scratch / mailbox state in its own
// translation unit and calls the two host services of full/layer_config.h, so it is compiled into
// THIS translation unit (one library per xe20 .cpp, hidden visibility: the host and the kernel
// cannot be two libraries); the ops are registered when the library loads
// (python/sgl_kernel/monokernel/qwen4/ops.py loads it).
// One state per decoder layer: the kernel keeps its scratch (the launch counter the mailbox epoch comes
// from, the synchronisation counters, the partials), its mailbox pair and its table shapes in
// process-wide globals of its own translation unit (g_scratch, g_mb_own, ...). qwen4_full_init makes
// one instance of them per layer (its own scratch, its own mailbox) and returns its handle; a launch
// binds that instance's copy to the globals right before it enqueues the kernel (the kernel's
// arguments are read at enqueue), so no state one layer's launch leaves is read by another layer's.
// Production layout: the five fp8 linear weights (qkv_proj, o_proj, shared gate_up, shared down,
// indexer index_qk_proj) are read as the model's own [N, K] row-major storage. They are accepted
// either as that storage tensor or as the framework's view of it (storage.permute(1, 0): shape
// [K, N], strides [1, K]); the storage pointer is passed as is -- no copy, no repack.
#include <ATen/ATen.h>
#include <c10/xpu/XPUFunctions.h>
#include <c10/xpu/XPUStream.h>
#include <dlfcn.h>
#include <level_zero/ze_api.h>
#include <torch/all.h>
#include <torch/library.h>
#include <unistd.h>

#include <cstring>
#include <mutex>
#include <sycl/sycl.hpp>
#include <tuple>
#include <vector>

#include "full/decoder_layer_full_decode.hpp"
#include "host_checks.h"

namespace {

struct ZeFns {
  decltype(&zeMemAllocDevice) alloc = nullptr;
  decltype(&zeMemFree) free_ = nullptr;
  decltype(&zeMemGetIpcHandle) get = nullptr;
  decltype(&zeMemOpenIpcHandle) open = nullptr;
  decltype(&zeMemCloseIpcHandle) close_ = nullptr;
  decltype(&zeMemPutIpcHandle) put = nullptr;
  ze_result_t (*fd_from_handle)(ze_context_handle_t, ze_ipc_mem_handle_t, uint64_t*) = nullptr;
  bool ok = false;
};
ZeFns& ze() {
  static ZeFns z;
  static bool tried = false;
  if (!tried) {
    tried = true;
    void* h = dlopen("libze_loader.so.1", RTLD_NOW | RTLD_GLOBAL);
    if (!h) h = dlopen("libze_loader.so", RTLD_NOW | RTLD_GLOBAL);
    TORCH_CHECK(h, "dlfd: cannot dlopen libze_loader");
    z.alloc = (decltype(z.alloc))dlsym(h, "zeMemAllocDevice");
    z.free_ = (decltype(z.free_))dlsym(h, "zeMemFree");
    z.get = (decltype(z.get))dlsym(h, "zeMemGetIpcHandle");
    z.open = (decltype(z.open))dlsym(h, "zeMemOpenIpcHandle");
    z.close_ = (decltype(z.close_))dlsym(h, "zeMemCloseIpcHandle");
    z.put = (decltype(z.put))dlsym(h, "zeMemPutIpcHandle");
    z.fd_from_handle = (decltype(z.fd_from_handle))dlsym(h, "zeMemGetFileDescriptorFromIpcHandleExp");
    z.ok = z.alloc && z.free_ && z.get && z.open && z.close_ && z.put && z.fd_from_handle;
  }
  TORCH_CHECK(
      z.ok,
      "dlfd: Level Zero IPC entry points missing (zeMemGetFileDescriptorFromIpcHandleExp and "
      "zeMemGetIpcHandleFromFileDescriptorExp are needed)");
  return z;
}

ze_context_handle_t zctx() {
  return sycl::get_native<sycl::backend::ext_oneapi_level_zero>(c10::xpu::get_device_context());
}
ze_device_handle_t zdev(int idx) {
  return sycl::get_native<sycl::backend::ext_oneapi_level_zero>(c10::xpu::get_raw_device(idx));
}
sycl::queue& queue_of(int idx) {
  return c10::xpu::getCurrentXPUStream(idx).queue();
}

// the IPC handle travels as a CPU uint8 tensor (the ops' schema has no bytes type)
at::Tensor handle_tensor(const ze_ipc_mem_handle_t& h) {
  at::Tensor t = at::empty({ZE_MAX_IPC_HANDLE_SIZE}, at::TensorOptions().dtype(at::kByte));
  std::memcpy(t.data_ptr(), h.data, ZE_MAX_IPC_HANDLE_SIZE);
  return t;
}
// the fields of the driver's IPC handle the import reads (Linux): the exporter's descriptor and process
constexpr size_t kHandleFd = 0, kHandlePid = 16;
uint64_t handle_fd(const ze_ipc_mem_handle_t& h) {
  uint64_t v;
  std::memcpy(&v, h.data + kHandleFd, sizeof(v));
  return v;
}
uint32_t handle_pid(const ze_ipc_mem_handle_t& h) {
  uint32_t v;
  std::memcpy(&v, h.data + kHandlePid, sizeof(v));
  return v;
}
ze_ipc_mem_handle_t handle_of(const at::Tensor& t) {
  TORCH_CHECK(
      t.device().is_cpu() && t.scalar_type() == at::kByte && t.is_contiguous() && t.numel() == ZE_MAX_IPC_HANDLE_SIZE,
      "dlfd: bad IPC handle");
  ze_ipc_mem_handle_t h{};
  std::memcpy(h.data, t.data_ptr(), ZE_MAX_IPC_HANDLE_SIZE);
  return h;
}

// ---- the state the two host services of the kernel read (set for one init) --------------
constexpr size_t kMailboxBytes = 2 * (size_t)dlfd::HS * sizeof(uint32_t);  // 2 AR regions x HS tagged words
int h_rank = -1, h_dev = -1;
void* h_mb_own = nullptr;         // the mailbox of the instance being made (this rank's, in the IPC allocation)
void* h_mb_peer = nullptr;        // the peer's mailbox of it (its IPC mapping)
long long h_dims[LAYER_N_IN][4];  // run-time shapes for layer_in_dim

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
// A copy of the globals of the kernel's translation unit (g_scratch, g_scratch_bytes, g_mb_own,
// g_mb_peer, g_slot_stride, g_sc_cap) and the page-table width the scratch was sized for.
struct LayerState {
  uint8_t* scratch = nullptr;
  size_t scratch_bytes = 0;
  uint32_t* mb_own = nullptr;
  uint32_t* mb_peer = nullptr;
  int slot_stride = 0;
  int sc_cap = 0;
  int64_t page_table_width = 0;
  int rank = -1;
  int dev = -1;
};
std::vector<LayerState> h_layers;  // by handle; a shut down instance has no scratch

LayerState& layer_state(int64_t handle) {
  TORCH_CHECK(
      handle >= 0 && handle < (int64_t)h_layers.size() && h_layers[handle].scratch,
      "dlfd: no kernel instance with handle ",
      handle);
  return h_layers[handle];
}

// The kernel's globals are one set for the process: init, a launch (bind -> enqueue -> unbind:
// the kernel's arguments are fixed at the enqueue) and a free each hold this lock while they
// use them, so host threads calling the ops at once never see another instance's state.
std::mutex g_bind_mutex;

// bind an instance to the kernel's globals (before its launch or its free)
void bind(const LayerState& s) {
  g_scratch = s.scratch;
  g_scratch_bytes = s.scratch_bytes;
  g_mb_own = s.mb_own;
  g_mb_peer = s.mb_peer;
  g_slot_stride = s.slot_stride;
  g_sc_cap = s.sc_cap;
}
void unbind() {
  g_scratch = nullptr;
  g_scratch_bytes = 0;
  g_mb_own = g_mb_peer = nullptr;
  g_slot_stride = g_sc_cap = 0;
}

int64_t mailbox_bytes() {
  return (int64_t)kMailboxBytes;
}
int64_t num_inputs() {
  return (int64_t)LAYER_N_IN;
}

// returns (ptr, fd, handle); the buffer is zeroed.
std::tuple<int64_t, int64_t, at::Tensor> ipc_alloc(int64_t bytes, int64_t device_index) {
  auto& z = ze();
  const int idx = (int)device_index;
  ze_device_mem_alloc_desc_t d{ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC, nullptr, 0, 0};
  void* p = nullptr;
  TORCH_CHECK(
      z.alloc(zctx(), &d, (size_t)bytes, 4096, zdev(idx), &p) == ZE_RESULT_SUCCESS && p,
      "dlfd: zeMemAllocDevice failed");
  queue_of(idx).memset(p, 0, (size_t)bytes).wait();
  ze_ipc_mem_handle_t h{};
  TORCH_CHECK(z.get(zctx(), p, &h) == ZE_RESULT_SUCCESS, "dlfd: zeMemGetIpcHandle failed");
  uint64_t fd64 = 0;
  TORCH_CHECK(
      z.fd_from_handle(zctx(), h, &fd64) == ZE_RESULT_SUCCESS, "dlfd: zeMemGetFileDescriptorFromIpcHandleExp failed");
  TORCH_CHECK(
      handle_fd(h) == fd64 && handle_pid(h) == (uint32_t)getpid(),
      "dlfd: the driver's IPC handle is not in the known layout (descriptor at byte 0, process id at byte ",
      kHandlePid,
      ")");
  return std::make_tuple((int64_t)(uintptr_t)p, (int64_t)fd64, handle_tensor(h));
}

// maps the peer's region: `handle` is the peer's IPC handle, `local_fd` its descriptor as received
// in this process over a unix socket (SCM_RIGHTS). The handle names the exporter's descriptor and
// process; the import takes the descriptor with pidfd_getfd. Naming this process and the received
// descriptor instead needs no ptrace permission over the peer. Both fields are checked against
// what the exporter sent, so a handle in another layout is refused, not rewritten.
// (zeMemGetIpcHandleFromFileDescriptorExp is no alternative: it accepts only a descriptor that
// this process exported itself.)
int64_t ipc_open(const at::Tensor& handle, int64_t local_fd, int64_t peer_fd, int64_t peer_pid, int64_t device_index) {
  auto& z = ze();
  ze_ipc_mem_handle_t h = handle_of(handle);
  TORCH_CHECK(
      handle_fd(h) == (uint64_t)peer_fd && handle_pid(h) == (uint32_t)peer_pid,
      "dlfd: the peer's IPC handle is not in the known layout (descriptor at byte 0, process id at byte ",
      kHandlePid,
      ")");
  TORCH_CHECK(local_fd >= 0, "dlfd: bad local descriptor");
  const uint64_t fd = (uint64_t)local_fd;
  const uint32_t pid = (uint32_t)getpid();
  std::memcpy(h.data + kHandleFd, &fd, sizeof(fd));
  std::memcpy(h.data + kHandlePid, &pid, sizeof(pid));
  void* p = nullptr;
  const ze_result_t ro = z.open(zctx(), zdev((int)device_index), h, 0, &p);
  TORCH_CHECK(ro == ZE_RESULT_SUCCESS && p, "dlfd: zeMemOpenIpcHandle returned ", (int)ro);
  return (int64_t)(uintptr_t)p;
}

// teardown: a failure is reported, not raised (the process may be exiting)
void ipc_close(int64_t ptr) {
  const ze_result_t r = ze().close_(zctx(), (void*)(uintptr_t)ptr);
  if (r != ZE_RESULT_SUCCESS) TORCH_WARN("dlfd: zeMemCloseIpcHandle returned ", (int)r);
}

void ipc_free(int64_t ptr, const at::Tensor& handle) {
  auto& z = ze();
  ze_ipc_mem_handle_t h = handle_of(handle);
  const ze_result_t rp = z.put(zctx(), h);
  if (rp != ZE_RESULT_SUCCESS) TORCH_WARN("dlfd: zeMemPutIpcHandle returned ", (int)rp);
  const ze_result_t rf = z.free_(zctx(), (void*)(uintptr_t)ptr);
  if (rf != ZE_RESULT_SUCCESS) TORCH_WARN("dlfd: zeMemFree returned ", (int)rf);
}

// init: makes the instance of one decoder layer. The run-time shapes the kernel reads at alloc
// (slot-table stride = inputs[46].size(1), compressed page-table width = inputs[55].size(1)) size
// its own scratch, and the layer's own mailbox pair (this rank's region, the peer's mapping of the
// same region) is handed to it. COLLECTIVE (both ranks make the same instances in the same order,
// then a host barrier before the first run). Returns the instance's handle.
int64_t init(
    int64_t slot_stride,
    int64_t page_table_width,
    int64_t mb_own,
    int64_t mb_peer,
    int64_t rank,
    int64_t device_index) {
  TORCH_CHECK(rank >= 0 && rank < LAYER_TP, "dlfd: bad rank ", rank);
  TORCH_CHECK(mb_own != 0 && mb_peer != 0, "dlfd: mailbox pointers not set");
  TORCH_CHECK(mb_own != mb_peer, "dlfd: the mailbox pair must be this rank's region and the peer's");
  TORCH_CHECK(slot_stride > 0 && page_table_width > 0, "dlfd: bad run-time shapes");
  qwen4_mono::require_resident((int)device_index, "dlfd");
  std::lock_guard<std::mutex> lock(g_bind_mutex);
  h_rank = (int)rank;
  h_dev = (int)device_index;
  sycl::queue& q = queue_of(h_dev);
  h_mb_own = (void*)(uintptr_t)mb_own;
  h_mb_peer = (void*)(uintptr_t)mb_peer;
  for (auto& r : h_dims)
    for (auto& d : r)
      d = -1;
  h_dims[46][0] = 1;
  h_dims[46][1] = slot_stride;
  h_dims[55][0] = 1;
  h_dims[55][1] = page_table_width;
  unbind();
  const int rc = layer_tp_alloc_intermediates(q, h_rank, LAYER_TP);
  TORCH_CHECK(rc >= 0, "dlfd: layer_tp_alloc_intermediates failed rc=", rc);
  LayerState s;
  s.scratch = g_scratch;
  s.scratch_bytes = g_scratch_bytes;
  s.mb_own = g_mb_own;
  s.mb_peer = g_mb_peer;
  s.slot_stride = g_slot_stride;
  s.sc_cap = g_sc_cap;
  s.page_table_width = page_table_width;
  s.rank = h_rank;
  s.dev = h_dev;
  unbind();  // the globals belong to a launch; no layer's scratch stays bound
  h_layers.push_back(s);
  return (int64_t)h_layers.size() - 1;
}

// One decode step of a layer on the current XPU stream: exactly one kernel enqueue, no host->device
// copy, no allocation (graph-capture safe).
//   inputs : the 64 tensors in the kernel's input order (38 state.residual and
//            39..43 the caches are updated IN PLACE)
//   out    : [1, 8192] bf16, the layer output
//   handle : the layer's instance (qwen4_full_init)
void run(const std::vector<at::Tensor>& inputs, at::Tensor& out, int64_t rank, int64_t handle) {
  LayerState& s = layer_state(handle);
  TORCH_CHECK(rank == s.rank, "dlfd.run: rank ", rank, " is not the initialized rank ", s.rank);
  TORCH_CHECK((int)inputs.size() == LAYER_N_IN, "dlfd.run: expected ", LAYER_N_IN, " inputs, got ", inputs.size());
  TORCH_CHECK(
      out.is_xpu() && out.is_contiguous() && out.scalar_type() == at::kBFloat16 && out.numel() == 8192,
      "dlfd.run: out must be a contiguous bf16 [1,8192] XPU tensor");
  // eligibility guard: the shapes the scratch was sized for (the runtime keeps the standard path
  // for anything else)
  TORCH_CHECK(inputs[46].dim() == 2 && inputs[46].size(1) == s.slot_stride, "dlfd.run: slot-table stride changed");
  TORCH_CHECK(inputs[55].dim() == 2 && inputs[55].size(1) == s.page_table_width, "dlfd.run: page-table width changed");
  TORCH_CHECK(inputs[37].numel() == 8192, "dlfd.run: 1-row decode only");
  const int dev = out.get_device();
  TORCH_CHECK(dev == s.dev, "dlfd.run: out on xpu:", dev, ", initialized for xpu:", s.dev);
  void* ptrs[LAYER_N_IN + LAYER_N_OUT];
  for (int i = 0; i < LAYER_N_IN; ++i) {
    const auto& t = inputs[i];
    TORCH_CHECK(t.is_xpu() && t.get_device() == dev, "dlfd.run: input ", i, " not on xpu:", dev);
    qwen4_mono::check_full_dtype(t, i, false, "dlfd.run");
    long long n = 0, k = 0;
    if (i == 6 || i == 7) {
      ptrs[i] = (void*)(i == 6 ? qwen4_mono::routed_w13(t, "dlfd.run") : qwen4_mono::routed_w2(t, "dlfd.run"));
      continue;
    }
    if (is_prod_weight(i, &n, &k)) {
      // the model's [N, K] storage, or its [K, N] view with strides [1, K]
      const bool storage = t.dim() == 2 && t.size(0) == n && t.size(1) == k && t.is_contiguous();
      const bool view = t.dim() == 2 && t.size(0) == k && t.size(1) == n && t.stride(0) == 1 && t.stride(1) == k;
      TORCH_CHECK(
          storage || view,
          "dlfd.run: weight input ",
          i,
          " must be the [",
          n,
          ", ",
          k,
          "] row-major storage or its permute(1, 0) view");
    } else {
      TORCH_CHECK(t.is_contiguous(), "dlfd.run: input ", i, " must be contiguous");
    }
    ptrs[i] = t.data_ptr();
  }
  ptrs[LAYER_N_IN + 0] = out.data_ptr();
  for (int k = 1; k < LAYER_N_OUT; ++k)
    ptrs[LAYER_N_IN + k] = ptrs[37 + k];  // in place of inputs 38..43
  std::lock_guard<std::mutex> lock(g_bind_mutex);
  bind(s);
  layer_tp_run(queue_of(dev), s.rank, LAYER_TP, ptrs, 0);
  unbind();
}

// (launches, barrier counter, sticky fail code) of an instance's scratch
std::vector<int64_t> read_ctrl(int64_t handle) {
  LayerState& s = layer_state(handle);
  uint32_t ctl[48];
  queue_of(s.dev).memcpy(ctl, s.scratch, sizeof(ctl)).wait();
  return {(int64_t)(ctl[dlfd::CTL_LAUNCH] / dlfd::NWG), (int64_t)ctl[dlfd::CTL_BAR], (int64_t)ctl[dlfd::CTL_FAIL]};
}

// links an instance's fail word to slot `slot` of its pinned host copy
void link_fail_host(int64_t handle, const at::Tensor& host, int64_t slot, double deadline_s) {
  LayerState& s = layer_state(handle);
  qwen4_mono::link_fail_host(
      queue_of(s.dev),
      s.scratch,
      sizeof(uint32_t) * dlfd::CTL_FAIL,
      host,
      slot,
      deadline_s,
      "qwen4_full_link_fail_host");
}

// frees an instance's scratch (the mailbox pool is the caller's)
void shutdown(int64_t handle) {
  LayerState& s = layer_state(handle);
  // the scratch is freed below: let the launches that use it finish first
  queue_of(s.dev).wait();
  std::lock_guard<std::mutex> lock(g_bind_mutex);
  bind(s);
  layer_tp_free_intermediates(queue_of(s.dev), s.rank, LAYER_TP);
  unbind();
  s = LayerState();
}

}  // namespace

// ---- host services the kernel calls (full/layer_config.h) ------------------------
extern "C" long long layer_in_dim(int i, int d) {
  if (i < 0 || i >= LAYER_N_IN || d < 0 || d >= 4) return -1;
  return h_dims[i][d];
}

int layer_tp_alloc_symmetric(unsigned long long bytes, void** peers) {
  TORCH_CHECK(h_mb_own && h_mb_peer, "dlfd: mailbox not exchanged before init");
  TORCH_CHECK(kMailboxBytes >= bytes, "dlfd: mailbox too small: ", kMailboxBytes, " < ", bytes);
  queue_of(h_dev).memset(h_mb_own, 0, kMailboxBytes).wait();  // the tagged words start clean on every init
  peers[h_rank] = h_mb_own;
  peers[(h_rank + 1) % LAYER_TP] = h_mb_peer;
  return 0;
}

TORCH_LIBRARY_FRAGMENT(sgl_kernel, m) {
  m.def("qwen4_full_mailbox_bytes() -> int");
  m.impl("qwen4_full_mailbox_bytes", c10::DispatchKey::BackendSelect, &mailbox_bytes);
  m.def("qwen4_full_num_inputs() -> int");
  m.impl("qwen4_full_num_inputs", c10::DispatchKey::BackendSelect, &num_inputs);
  m.def("qwen4_full_ipc_alloc(int bytes, int device_index) -> (int, int, Tensor)");
  m.impl("qwen4_full_ipc_alloc", c10::DispatchKey::BackendSelect, &ipc_alloc);
  m.def("qwen4_full_ipc_open(Tensor handle, int local_fd, int peer_fd, int peer_pid, int device_index) -> int");
  m.impl("qwen4_full_ipc_open", torch::kCPU, &ipc_open);
  m.def("qwen4_full_ipc_close(int ptr) -> ()");
  m.impl("qwen4_full_ipc_close", c10::DispatchKey::BackendSelect, &ipc_close);
  m.def("qwen4_full_ipc_free(int ptr, Tensor handle) -> ()");
  m.impl("qwen4_full_ipc_free", torch::kCPU, &ipc_free);
  m.def(
      "qwen4_full_init(int slot_stride, int page_table_width, int mb_own, int mb_peer, int rank, int device_index) -> "
      "int");
  m.impl("qwen4_full_init", c10::DispatchKey::BackendSelect, &init);
  m.def("qwen4_full_run(Tensor[] inputs, Tensor(a!) out, int rank, int handle) -> ()");
  m.impl("qwen4_full_run", torch::kXPU, &run);
  m.def("qwen4_full_read_ctrl(int handle) -> int[]");
  m.impl("qwen4_full_read_ctrl", c10::DispatchKey::BackendSelect, &read_ctrl);
  m.def("qwen4_full_link_fail_host(int handle, Tensor host, int slot, float deadline_s) -> ()");
  m.impl("qwen4_full_link_fail_host", torch::kCPU, &link_fail_host);
  m.def("qwen4_full_shutdown(int handle) -> ()");
  m.impl("qwen4_full_shutdown", c10::DispatchKey::BackendSelect, &shutdown);
}
