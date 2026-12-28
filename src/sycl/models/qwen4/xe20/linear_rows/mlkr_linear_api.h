// SPDX-License-Identifier: Apache-2.0
// ============================================================================
// mlkr_linear_api.h -- C entry points of the 256-GRF library
// sgl-ops-sycl-qwen4_linear_rows_kernel (multi-row decoder_layer_linear_decode mono kernel, TP2).
//
// One INSTANCE per decoder layer per rank: the caller owns its scratch
// (mlkr_linear_scratch_bytes(), zero-filled once at creation, never shared
// between instances) and its mailbox (mlkr_linear_mailbox_bytes(), zero-filled,
// allocated so it can be exported over Level Zero IPC to the peer rank). The
// peer pointer is the PEER rank's mailbox of the SAME layer, opened via IPC.
// Both ranks must launch every instance the same number of times, in the same
// order (the in-kernel all-reduce pairs launches by per-row tag counters
// kept in the instance scratch). All counters live in device memory, so a
// launch is XPU-graph capture safe (no per-call host epoch).
//
// ptrs[]: 34 inputs then 4 outputs, in this order:
//   0 dt_bias  1 A_log  2 conv1d.weight  3 in_proj_qkvz.weight [6144][2048] fp8
//   4 qkvz scale  5 in_proj_ba.weight [32][2048] fp8  6 ba scale  7 norm.weight
//   8 out_proj.weight [2048][2048] fp8  9 out scale  10 w13 [256][512][2048] fp8
//   11 w2 [256][2048][256] fp8  12 w13 scale [256]  13 w2 scale [256]
//   14 gate.weight bf16 [256][2048]  15 shared gate_up [512][2048] fp8  16 its scale
//   17 shared down [2048][256] fp8  18 its scale  19 shared_expert_gate [1][2048]
//   20..23 attn HC (hc_norm, down, up, block_inject)  24..27 mlp HC (same)
//   28 hidden_states [R][8192] bf16  29 positions (unused)  30 residual (unused,
//   aliased by output 35)  31 conv_state pool  32 ssm_state pool  33 state_idx [R] i32
//   34 out [R][8192] bf16  35 residual.after (== 30, in place)
//   36 conv_state.after (== 31, in place)  37 ssm_state.after (== 32, in place)
// Weights are read IN PLACE from the production [N][K] row-major storage (the
// framework's [K][N] permuted view is the same storage): no repacked copy.
// ============================================================================
#pragma once
#include <cstddef>
#include <cstdint>

#if defined(_WIN32)
#define MLKR_API __declspec(dllexport)
#else
#define MLKR_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

MLKR_API int mlkr_linear_num_ptrs(void);  // 38
MLKR_API int mlkr_linear_max_rows(void);  // 8
MLKR_API size_t mlkr_linear_scratch_bytes(void);
MLKR_API size_t mlkr_linear_mailbox_bytes(void);
MLKR_API size_t mlkr_linear_health_offset_bytes(void);  // uint32 sticky health word in scratch (0 = healthy)
// queue: a sycl::queue* (the caller's current XPU stream). Returns 0 on submit, <0 on bad args.
MLKR_API int
mlkr_linear_launch(void* queue, void* scratch, void* mailbox_own, void* mailbox_peer, void* const* ptrs, int rows);

#ifdef __cplusplus
}
#endif
