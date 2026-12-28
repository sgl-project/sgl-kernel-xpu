// SPDX-License-Identifier: Apache-2.0
// qwen4_linear_rows.cpp -- torch ops (sgl_kernel::qwen4_linear_rows_*) of the multi-row (rows 1..8)
// decoder_layer_linear_decode TP2 mono kernel: one launch per call per rank for a whole linear-attention
// decoder layer of the Qwen4 mono decode.
// Host code only: the kernel is the separate library sgl-ops-sycl-qwen4_linear_rows_kernel
// (linear_rows/qwen4_linear_rows_kernel.cpp) reached through the C API of linear_rows/mlkr_linear_api.h;
// the ops are registered when the library loads, and the layer's mailbox pair is the one the runtime's
// pool (qwen4_full_ipc_*) hands to qwen4_linear_rows_init.
// One instance per decoder layer: its own scratch (tag counters, health word), its own mailbox pair.
// The kernel reads the model's parameters as the model holds them: the five fp8 linears are accepted as
// the [N, K] row-major storage or as the framework's permute(1, 0) view of it ([K, N], strides [1, K]);
// the storage pointer is passed as is -- no copy, no repack.
#include <ATen/ATen.h>
#include <c10/xpu/XPUFunctions.h>
#include <c10/xpu/XPUStream.h>
#include <torch/all.h>
#include <torch/library.h>

#include <cstdint>
#include <sycl/sycl.hpp>
#include <vector>

#include "host_checks.h"
#include "linear_rows/mlkr_linear_api.h"

namespace {

// expected per-rank shapes (TP2) of the 28 weight inputs, as STORAGE shapes
struct WSpec {
  const char* name;
  std::vector<int64_t> shape;
  at::ScalarType dt;
  bool may_be_transposed_view;
};
const std::vector<WSpec>& weight_specs() {
  static const std::vector<WSpec> s = {
      {"linear_attn.dt_bias", {16}, at::kBFloat16, false},
      {"linear_attn.A_log", {16}, at::kFloat, false},
      {"linear_attn.conv1d.weight", {4096, 1, 4}, at::kBFloat16, false},
      {"linear_attn.in_proj_qkvz.weight", {6144, 2048}, at::kFloat8_e4m3fn, true},
      {"linear_attn.in_proj_qkvz.weight_scale", {6144, 1}, at::kFloat, false},
      {"linear_attn.in_proj_ba.weight", {32, 2048}, at::kFloat8_e4m3fn, true},
      {"linear_attn.in_proj_ba.weight_scale", {32, 1}, at::kFloat, false},
      {"linear_attn.norm.weight", {128}, at::kBFloat16, false},
      {"linear_attn.out_proj.weight", {2048, 2048}, at::kFloat8_e4m3fn, true},
      {"linear_attn.out_proj.weight_scale", {2048, 1}, at::kFloat, false},
      {"mlp.experts.w13_weight", {256, 512, 2048}, at::kFloat8_e4m3fn, false},
      {"mlp.experts.w2_weight", {256, 2048, 256}, at::kFloat8_e4m3fn, false},
      {"mlp.experts.w13_weight_scale", {256}, at::kFloat, false},
      {"mlp.experts.w2_weight_scale", {256}, at::kFloat, false},
      {"mlp.gate.weight", {256, 2048}, at::kBFloat16, false},
      {"mlp.shared_expert.gate_up_proj.weight", {512, 2048}, at::kFloat8_e4m3fn, true},
      {"mlp.shared_expert.gate_up_proj.weight_scale", {512, 1}, at::kFloat, false},
      {"mlp.shared_expert.down_proj.weight", {2048, 256}, at::kFloat8_e4m3fn, true},
      {"mlp.shared_expert.down_proj.weight_scale", {2048, 1}, at::kFloat, false},
      {"mlp.shared_expert_gate.weight", {1, 2048}, at::kBFloat16, false},
      {"attn_hyper_connection.hc_norm.weight", {8192}, at::kBFloat16, false},
      {"attn_hyper_connection.input_mix_weight_down.weight", {256, 8192}, at::kBFloat16, false},
      {"attn_hyper_connection.input_mix_weight_up.weight", {8192, 256}, at::kBFloat16, false},
      {"attn_hyper_connection.block_inject_weight.weight", {4, 8192}, at::kBFloat16, false},
      {"mlp_hyper_connection.hc_norm.weight", {8192}, at::kBFloat16, false},
      {"mlp_hyper_connection.input_mix_weight_down.weight", {256, 8192}, at::kBFloat16, false},
      {"mlp_hyper_connection.input_mix_weight_up.weight", {8192, 256}, at::kBFloat16, false},
      {"mlp_hyper_connection.block_inject_weight.weight", {4, 8192}, at::kBFloat16, false},
  };
  return s;
}

constexpr int kWeights = 28;
constexpr int kIn = 34;  // 28 weights, hidden, positions, residual, conv_state, ssm_state, state_idx
constexpr int IN_HID = 28, IN_POS = 29, IN_RES = 30, IN_CONV = 31, IN_SSM = 32, IN_IDX = 33;

// The kernel reads the [N][K] row-major storage. Accept that storage itself or the framework's permuted
// [K][N] view of it (strides [1, K]) -- never a copy.
void check_weight(const at::Tensor& t, const WSpec& s, int dev) {
  TORCH_CHECK(t.device().is_xpu() && t.device().index() == dev, s.name, ": must be on xpu:", dev);
  TORCH_CHECK(t.scalar_type() == s.dt, s.name, ": dtype ", t.scalar_type(), " expected ", s.dt);
  const auto sz = t.sizes().vec();
  if (sz == s.shape && t.is_contiguous()) return;
  if (s.may_be_transposed_view && t.dim() == 2 && sz[0] == s.shape[1] && sz[1] == s.shape[0] && t.stride(0) == 1 &&
      t.stride(1) == s.shape[1])
    return;
  TORCH_CHECK(
      false,
      s.name,
      ": expected [",
      s.shape,
      "] row-major storage (or its permuted view); got sizes ",
      t.sizes(),
      " strides ",
      t.strides());
}

// ---- one kernel instance per decoder layer -----------------------------------------------
struct LayerState {
  at::Tensor scratch;  // the instance's scratch (zeroed once); defined while the instance lives
  void* mb_own = nullptr;
  void* mb_peer = nullptr;
  int dev = -1;
};
std::vector<LayerState> h_layers;  // by handle; a shut down instance has no scratch

LayerState& layer_state(int64_t handle) {
  TORCH_CHECK(
      handle >= 0 && handle < (int64_t)h_layers.size() && h_layers[handle].scratch.defined(),
      "linear rows: no kernel instance with handle ",
      handle);
  return h_layers[handle];
}

int64_t num_ptrs() {
  return (int64_t)mlkr_linear_num_ptrs();
}
int64_t max_rows() {
  return (int64_t)mlkr_linear_max_rows();
}
int64_t mailbox_bytes() {
  return (int64_t)mlkr_linear_mailbox_bytes();
}

// init: makes the instance of one decoder layer; the layer's own mailbox pair (this rank's region, the
// peer's mapping of the same region, from the runtime's pool) is handed to it. COLLECTIVE (both ranks make
// the same instances in the same order, then a host barrier before the first run). Returns the handle.
int64_t init(int64_t mb_own, int64_t mb_peer, int64_t device_index) {
  TORCH_CHECK(mb_own != 0 && mb_peer != 0, "linear rows: mailbox pointers not set");
  TORCH_CHECK(mb_own != mb_peer, "linear rows: the mailbox pair must be this rank's region and the peer's");
  qwen4_mono::require_resident((int)device_index, "linear rows");
  TORCH_CHECK(mlkr_linear_num_ptrs() == kWeights + 10, "linear rows: the kernel's pointer count changed");
  LayerState s;
  // zero ONCE: the tag counters and the health word live on the device
  s.scratch = at::zeros(
      {(int64_t)mlkr_linear_scratch_bytes()},
      at::TensorOptions().dtype(at::kByte).device(c10::Device(c10::DeviceType::XPU, (c10::DeviceIndex)device_index)));
  s.mb_own = (void*)(uintptr_t)mb_own;
  s.mb_peer = (void*)(uintptr_t)mb_peer;
  s.dev = (int)device_index;
  h_layers.push_back(std::move(s));
  return (int64_t)h_layers.size() - 1;
}

// One decode step of a layer on the current XPU stream: exactly one kernel enqueue, no host->device copy,
// no allocation (graph-capture safe).
//   inputs : weights[28] in weight_specs() order, hidden [R, 8192] bf16, positions (unused by the kernel),
//            residual [R, 8192] bf16, conv_state pool [P, 4096, 3] bf16, ssm_state pool [P, 16, 128, 128]
//            fp32 (residual, conv_state and ssm_state are updated IN PLACE), state_idx int32 [R]
//   out    : [R, 8192] bf16, the layer output
void run(const std::vector<at::Tensor>& inputs, at::Tensor& out, int64_t handle) {
  LayerState& s = layer_state(handle);
  const int dev = s.dev;
  TORCH_CHECK((int)inputs.size() == kIn, "linear rows run: expected ", kIn, " inputs, got ", inputs.size());
  const auto& specs = weight_specs();
  for (int i = 0; i < kWeights; ++i) {
    if (i == 10 || i == 11) {
      TORCH_CHECK(
          inputs[i].device().is_xpu() && inputs[i].device().index() == dev, specs[i].name, ": must be on xpu:", dev);
      if (i == 10)
        qwen4_mono::routed_w13(inputs[i], "linear rows run");
      else
        qwen4_mono::routed_w2(inputs[i], "linear rows run");
      continue;
    }
    check_weight(inputs[i], specs[i], dev);
  }
  auto on_dev = [&](const at::Tensor& t, const char* n) {
    TORCH_CHECK(t.device().is_xpu() && t.device().index() == dev, n, ": must be on xpu:", dev);
  };
  const auto& hidden = inputs[IN_HID];
  const auto& positions = inputs[IN_POS];
  const auto& residual = inputs[IN_RES];
  const auto& conv_state = inputs[IN_CONV];
  const auto& ssm_state = inputs[IN_SSM];
  const auto& state_idx = inputs[IN_IDX];
  on_dev(hidden, "hidden");
  on_dev(positions, "positions");
  on_dev(residual, "residual");
  on_dev(conv_state, "conv_state");
  on_dev(ssm_state, "ssm_state");
  on_dev(state_idx, "state_idx");
  on_dev(out, "out");
  TORCH_CHECK(
      hidden.dim() == 2 && hidden.size(1) == 8192 && hidden.scalar_type() == at::kBFloat16 && hidden.is_contiguous(),
      "hidden: expected contiguous bf16 [R, 8192]");
  const int64_t R = hidden.size(0);
  TORCH_CHECK(R >= 1 && R <= mlkr_linear_max_rows(), "rows ", R, " outside 1..", mlkr_linear_max_rows());
  TORCH_CHECK(
      residual.sizes() == hidden.sizes() && residual.scalar_type() == at::kBFloat16 && residual.is_contiguous(),
      "residual: expected contiguous bf16 [R, 8192] (updated in place)");
  TORCH_CHECK(
      out.sizes() == hidden.sizes() && out.scalar_type() == at::kBFloat16 && out.is_contiguous(),
      "out: expected contiguous bf16 [R, 8192]");
  TORCH_CHECK(
      conv_state.dim() == 3 && conv_state.size(1) == 4096 && conv_state.size(2) == 3 &&
          conv_state.scalar_type() == at::kBFloat16 && conv_state.is_contiguous(),
      "conv_state: expected contiguous bf16 pool [P, 4096, 3] (updated in place)");
  TORCH_CHECK(
      ssm_state.dim() == 4 && ssm_state.size(1) == 16 && ssm_state.size(2) == 128 && ssm_state.size(3) == 128 &&
          ssm_state.scalar_type() == at::kFloat && ssm_state.is_contiguous(),
      "ssm_state: expected contiguous fp32 pool [P, 16, 128, 128] (updated in place)");
  TORCH_CHECK(
      state_idx.dim() == 1 && state_idx.size(0) == R && state_idx.scalar_type() == at::kInt &&
          state_idx.is_contiguous(),
      "state_idx: expected contiguous int32 [R]");
  void* p[kIn + 4];
  for (int i = 0; i < kIn; ++i)
    p[i] = inputs[i].data_ptr();
  p[34] = out.data_ptr();
  p[35] = residual.data_ptr();    // residual.after: in place
  p[36] = conv_state.data_ptr();  // conv_state.after: in place
  p[37] = ssm_state.data_ptr();   // ssm_state.after: in place
  sycl::queue& q = c10::xpu::getCurrentXPUStream(dev).queue();
  const int rc = mlkr_linear_launch(&q, s.scratch.data_ptr(), s.mb_own, s.mb_peer, p, static_cast<int>(R));
  TORCH_CHECK(rc == 0, "mlkr_linear_launch failed rc=", rc);
}

// the sticky bounded-wait code of an instance's scratch (0 = healthy)
int64_t health(int64_t handle) {
  LayerState& s = layer_state(handle);
  sycl::queue& q = c10::xpu::getCurrentXPUStream(s.dev).queue();
  uint32_t h = 0;
  q.memcpy(&h, static_cast<char*>(s.scratch.data_ptr()) + mlkr_linear_health_offset_bytes(), sizeof(h)).wait();
  return (int64_t)h;
}

// links an instance's health word to slot `slot` of its pinned host copy
void link_fail_host(int64_t handle, const at::Tensor& host, int64_t slot, double deadline_s) {
  LayerState& s = layer_state(handle);
  qwen4_mono::link_fail_host(
      c10::xpu::getCurrentXPUStream(s.dev).queue(),
      s.scratch.data_ptr(),
      mlkr_linear_health_offset_bytes(),
      host,
      slot,
      deadline_s,
      "qwen4_linear_rows_link_fail_host");
}

// frees an instance's scratch (the mailbox pool is the caller's)
void shutdown(int64_t handle) {
  LayerState& s = layer_state(handle);
  c10::xpu::getCurrentXPUStream(s.dev).queue().wait();
  s = LayerState();
}

}  // namespace

TORCH_LIBRARY_FRAGMENT(sgl_kernel, m) {
  m.def("qwen4_linear_rows_num_ptrs() -> int");
  m.impl("qwen4_linear_rows_num_ptrs", c10::DispatchKey::BackendSelect, &num_ptrs);
  m.def("qwen4_linear_rows_max_rows() -> int");
  m.impl("qwen4_linear_rows_max_rows", c10::DispatchKey::BackendSelect, &max_rows);
  m.def("qwen4_linear_rows_mailbox_bytes() -> int");
  m.impl("qwen4_linear_rows_mailbox_bytes", c10::DispatchKey::BackendSelect, &mailbox_bytes);
  m.def("qwen4_linear_rows_init(int mb_own, int mb_peer, int device_index) -> int");
  m.impl("qwen4_linear_rows_init", c10::DispatchKey::BackendSelect, &init);
  m.def("qwen4_linear_rows_run(Tensor[] inputs, Tensor(a!) out, int handle) -> ()");
  m.impl("qwen4_linear_rows_run", torch::kXPU, &run);
  m.def("qwen4_linear_rows_health(int handle) -> int");
  m.impl("qwen4_linear_rows_health", c10::DispatchKey::BackendSelect, &health);
  m.def("qwen4_linear_rows_link_fail_host(int handle, Tensor host, int slot, float deadline_s) -> ()");
  m.impl("qwen4_linear_rows_link_fail_host", torch::kCPU, &link_fail_host);
  m.def("qwen4_linear_rows_shutdown(int handle) -> ()");
  m.impl("qwen4_linear_rows_shutdown", c10::DispatchKey::BackendSelect, &shutdown);
}
