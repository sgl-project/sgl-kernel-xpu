// SPDX-License-Identifier: Apache-2.0
// qwen4_linear_decode.cpp -- torch ops (sgl_kernel::qwen4_linear_*) of the doubleGRF
// decoder_layer_linear_decode mono kernel (Qwen4-Exp linear-attention decoder layer reading the
// 4 hyper-connection streams, TP2 decode, 1 row; linear/decoder_layer_linear_decode.cpp, its own
// library, C API linear/mlk_api.h). This library registers the ops when it loads
// (python/sgl_kernel/monokernel/qwen4/ops.py loads it).
//
// Ops:
//   qwen4_linear_run(inputs[34], out, res_after, scratch, mb_own, mb_peer)
//       enqueue ONE kernel on the current XPU stream (no host sync, no allocation:
//       capture-safe as long as every pointer is fixed at capture time).
//       The five fp8 projection weights (inputs 3, 5, 8, 15, 17) are accepted either as
//       SGLang's transposed views (logical [K,N], strides [1,K]; read IN PLACE by the
//       kernel's [N][K] variant, no repack) or contiguous [K,N]; all five must agree.
//       res_after may be inputs[30] (state.residual, written in place).
//       scratch + mailbox: one set per layer instance per rank (no shared state).
//   qwen4_linear_{num_inputs,scratch_floats,mailbox_bytes,health_word_index}
#include <ATen/ATen.h>
#include <c10/xpu/XPUStream.h>
#include <torch/all.h>
#include <torch/library.h>

#include <sycl/sycl.hpp>
#include <vector>

#include "host_checks.h"
#include "linear/mlk_api.h"

namespace {

sycl::queue& cur_queue() {
  return c10::xpu::getCurrentXPUStream().queue();
}

void check_dev(const at::Tensor& t, const char* what) {
  TORCH_CHECK(t.device().is_xpu(), "mlk: ", what, " must be an XPU tensor");
  TORCH_CHECK(t.is_contiguous(), "mlk: ", what, " must be contiguous");
}

// expected (dtype, numel) per input, in mlk_api.h order
struct Spec {
  at::ScalarType dt;
  int64_t numel;
  const char* name;
};
const std::vector<Spec>& specs() {
  static const std::vector<Spec> s = {
      {at::kBFloat16, 16, "dt_bias"},
      {at::kFloat, 16, "A_log"},
      {at::kBFloat16, 4096 * 4, "conv1d.weight"},
      {at::kFloat8_e4m3fn, 2048LL * 6144, "in_proj_qkvz.weight"},
      {at::kFloat, 6144, "in_proj_qkvz.weight_scale"},
      {at::kFloat8_e4m3fn, 2048LL * 32, "in_proj_ba.weight"},
      {at::kFloat, 32, "in_proj_ba.weight_scale"},
      {at::kBFloat16, 128, "norm.weight"},
      {at::kFloat8_e4m3fn, 2048LL * 2048, "out_proj.weight"},
      {at::kFloat, 2048, "out_proj.weight_scale"},
      {at::kFloat8_e4m3fn, 256LL * 512 * 2048, "experts.w13_weight"},
      {at::kFloat8_e4m3fn, 256LL * 2048 * 256, "experts.w2_weight"},
      {at::kFloat, 256, "experts.w13_weight_scale"},
      {at::kFloat, 256, "experts.w2_weight_scale"},
      {at::kBFloat16, 256LL * 2048, "gate.weight"},
      {at::kFloat8_e4m3fn, 2048LL * 512, "shared_expert.gate_up_proj.weight"},
      {at::kFloat, 512, "shared_expert.gate_up_proj.weight_scale"},
      {at::kFloat8_e4m3fn, 256LL * 2048, "shared_expert.down_proj.weight"},
      {at::kFloat, 2048, "shared_expert.down_proj.weight_scale"},
      {at::kBFloat16, 2048, "shared_expert_gate.weight"},
      {at::kBFloat16, 8192, "attn_hc.hc_norm"},
      {at::kBFloat16, 256LL * 8192, "attn_hc.down"},
      {at::kBFloat16, 8192LL * 256, "attn_hc.up"},
      {at::kBFloat16, 4LL * 8192, "attn_hc.inject"},
      {at::kBFloat16, 8192, "mlp_hc.hc_norm"},
      {at::kBFloat16, 256LL * 8192, "mlp_hc.down"},
      {at::kBFloat16, 8192LL * 256, "mlp_hc.up"},
      {at::kBFloat16, 4LL * 8192, "mlp_hc.inject"},
      {at::kBFloat16, 8192, "hidden_states"},
      {at::kLong, 3, "positions"},
      {at::kBFloat16, 8192, "state.residual"},
      {at::kBFloat16, 4096 * 3, "conv_state"},
      {at::kFloat, 16LL * 128 * 128, "ssm_state"},
      {at::kInt, 1, "state_idx"}};
  return s;
}

int64_t num_inputs() {
  return mlk_linear_decode_num_inputs();
}
int64_t scratch_floats() {
  return mlk_linear_decode_scratch_floats();
}
int64_t mailbox_bytes() {
  return mlk_linear_decode_mailbox_bytes();
}
int64_t health_word_index() {
  return mlk_linear_decode_health_word_index();
}

// links the health word of an instance's scratch to slot `slot` of its pinned host copy
void link_fail_host(at::Tensor& scratch, const at::Tensor& host, int64_t slot, double deadline_s) {
  TORCH_CHECK(
      scratch.is_xpu() && scratch.scalar_type() == at::kFloat && scratch.is_contiguous() &&
          scratch.numel() >= mlk_linear_decode_scratch_floats(),
      "qwen4_linear_link_fail_host: scratch must be a contiguous fp32 XPU tensor of qwen4_linear_scratch_floats()");
  qwen4_mono::link_fail_host(
      c10::xpu::getCurrentXPUStream(scratch.get_device()).queue(),
      scratch.data_ptr(),
      sizeof(uint32_t) * (size_t)mlk_linear_decode_health_word_index(),
      host,
      slot,
      deadline_s,
      "qwen4_linear_link_fail_host");
}

void run(
    const std::vector<at::Tensor>& inputs,
    at::Tensor& out,
    at::Tensor& res_after,
    at::Tensor& scratch,
    int64_t mb_own,
    int64_t mb_peer) {
  const auto& sp = specs();
  TORCH_CHECK(
      (int)inputs.size() == mlk_linear_decode_num_inputs() && inputs.size() == sp.size(),
      "mlk: expected ",
      sp.size(),
      " inputs, got ",
      inputs.size());
  std::vector<void*> d(inputs.size());
  // the five fp8 projection weights: logical [K,N]; production = transposed view (strides [1,K])
  constexpr int kProj[5] = {3, 5, 8, 15, 17};
  constexpr int64_t kProjK[5] = {2048, 2048, 2048, 2048, 256};
  constexpr int64_t kProjN[5] = {6144, 32, 2048, 512, 2048};
  int w_nk = -1;
  for (int j = 0; j < 5; ++j) {
    const auto& t = inputs[kProj[j]];
    const char* nm = sp[kProj[j]].name;
    TORCH_CHECK(t.device().is_xpu(), "mlk: ", nm, " must be an XPU tensor");
    TORCH_CHECK(t.scalar_type() == at::kFloat8_e4m3fn, "mlk: ", nm, " must be float8_e4m3fn");
    TORCH_CHECK(
        t.dim() == 2 && t.size(0) == kProjK[j] && t.size(1) == kProjN[j],
        "mlk: ",
        nm,
        " shape ",
        t.sizes(),
        " expected [",
        kProjK[j],
        ", ",
        kProjN[j],
        "]");
    int nk;
    if (t.stride(0) == 1 && t.stride(1) == kProjK[j])
      nk = 1;  // [N][K] in memory (SGLang view)
    else if (t.stride(0) == kProjN[j] && t.stride(1) == 1)
      nk = 0;  // [K][N] contiguous
    else
      TORCH_CHECK(false, "mlk: ", nm, " strides ", t.strides(), " are neither [1,K] nor [N,1]");
    TORCH_CHECK(w_nk < 0 || w_nk == nk, "mlk: the five projection weights must share one layout");
    w_nk = nk;
  }
  for (size_t i = 0; i < inputs.size(); ++i) {
    const auto& t = inputs[i];
    if (i == 29) {  // positions: not read by the kernel (a strided view in production is fine)
      TORCH_CHECK(t.device().is_xpu(), "mlk: positions must be an XPU tensor");
      d[i] = t.data_ptr();
      continue;
    }
    if (i == 10 || i == 11) {  // routed experts, Layout-B (strided), read in place
      TORCH_CHECK(t.device().is_xpu(), "mlk: ", sp[i].name, " must be an XPU tensor");
      d[i] = (void*)(i == 10 ? qwen4_mono::routed_w13(t, "mlk") : qwen4_mono::routed_w2(t, "mlk"));
      continue;
    }
    if (i == 3 || i == 5 || i == 8 || i == 15 || i == 17) {  // checked above, read in place
      d[i] = t.data_ptr();
      continue;
    }
    check_dev(t, sp[i].name);
    TORCH_CHECK(
        t.scalar_type() == sp[i].dt,
        "mlk: input ",
        i,
        " (",
        sp[i].name,
        ") dtype ",
        t.scalar_type(),
        " expected ",
        sp[i].dt);
    // the conv/ssm caches may be whole pools indexed by state_idx: require at least one slot
    if (i == 31 || i == 32) {
      TORCH_CHECK(t.numel() >= sp[i].numel && t.numel() % sp[i].numel == 0, "mlk: ", sp[i].name, " numel ", t.numel());
    } else {
      TORCH_CHECK(
          t.numel() == sp[i].numel,
          "mlk: input ",
          i,
          " (",
          sp[i].name,
          ") numel ",
          t.numel(),
          " expected ",
          sp[i].numel);
    }
    d[i] = t.data_ptr();
  }
  check_dev(out, "out");
  check_dev(res_after, "res_after");
  check_dev(scratch, "scratch");
  TORCH_CHECK(out.scalar_type() == at::kBFloat16 && out.numel() == 8192, "mlk: out must be bf16[1,8192]");
  TORCH_CHECK(
      res_after.scalar_type() == at::kBFloat16 && res_after.numel() == 8192, "mlk: res_after must be bf16[1,8192]");
  TORCH_CHECK(
      scratch.scalar_type() == at::kFloat && scratch.numel() >= mlk_linear_decode_scratch_floats(),
      "mlk: scratch must be f32[",
      mlk_linear_decode_scratch_floats(),
      "]");
  TORCH_CHECK(mb_own != 0 && mb_peer != 0, "mlk: mailbox pointers not set");
  TORCH_CHECK(mb_own != mb_peer, "mlk: the mailbox pair must be this rank's region and the peer's");
  qwen4_mono::require_resident(out.get_device(), "mlk");  // cached per device
  int rc = mlk_linear_decode_run(
      &cur_queue(),
      d.data(),
      out.data_ptr(),
      res_after.data_ptr(),
      scratch.data_ptr<float>(),
      reinterpret_cast<uint64_t*>(mb_own),
      reinterpret_cast<uint64_t*>(mb_peer),
      w_nk);
  TORCH_CHECK(rc == 0, "mlk: mlk_linear_decode_run returned ", rc);
}

}  // namespace

TORCH_LIBRARY_FRAGMENT(sgl_kernel, m) {
  m.def("qwen4_linear_num_inputs() -> int");
  m.impl("qwen4_linear_num_inputs", c10::DispatchKey::BackendSelect, &num_inputs);
  m.def("qwen4_linear_scratch_floats() -> int");
  m.impl("qwen4_linear_scratch_floats", c10::DispatchKey::BackendSelect, &scratch_floats);
  m.def("qwen4_linear_mailbox_bytes() -> int");
  m.impl("qwen4_linear_mailbox_bytes", c10::DispatchKey::BackendSelect, &mailbox_bytes);
  m.def("qwen4_linear_health_word_index() -> int");
  m.impl("qwen4_linear_health_word_index", c10::DispatchKey::BackendSelect, &health_word_index);
  m.def("qwen4_linear_link_fail_host(Tensor(a!) scratch, Tensor host, int slot, float deadline_s) -> ()");
  m.impl("qwen4_linear_link_fail_host", torch::kXPU, &link_fail_host);
  m.def(
      "qwen4_linear_run(Tensor[] inputs, Tensor(a!) out, Tensor(b!) res_after, Tensor(c!) scratch, int mb_own, "
      "int mb_peer) -> ()");
  m.impl("qwen4_linear_run", torch::kXPU, &run);
}
