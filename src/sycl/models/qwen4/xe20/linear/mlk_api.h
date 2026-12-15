// SPDX-License-Identifier: Apache-2.0
// mlk_api.h -- C API of the one-row decoder_layer_linear_decode mono kernel library
// (sgl-ops-sycl-decoder_layer_linear_decode, 256 GRF). One call = one SYCL kernel enqueue on
// `queue` (a sycl::queue*), per rank, TP=2.
//
// Inputs d[0..33] (device pointers, in this exact order):
//  0 dt_bias bf16[16]            1 A_log f32[16]            2 conv1d.weight bf16[4096,1,4]
//  3 in_proj_qkvz.weight fp8e4m3 logical [2048(K),6144(N)]   4 its scale f32[6144]
//  5 in_proj_ba.weight fp8 logical [2048,32]                 6 its scale f32[32]
//  7 norm.weight bf16[128]       8 out_proj.weight fp8 logical [2048,2048]  9 its scale f32[2048]
// 10 experts.w13 fp8[256,512,2048]  11 experts.w2 fp8[256,2048,256]
// 12 w13_scale f32[256]          13 w2_scale f32[256]       14 gate.weight bf16[256,2048]
// 15 shared gate_up fp8 logical [2048,512]   16 its scale f32[512]
// 17 shared down fp8 logical [256,2048]      18 its scale f32[2048]
// 19 shared_expert_gate bf16[1,2048]
// 20..23 attn HC: hc_norm bf16[8192], down bf16[256,8192], up bf16[8192,256], inject bf16[4,8192]
// 24..27 mlp HC: same shapes
// 28 hidden_states bf16[1,8192] (the 4 x 2048 HC streams)   29 positions int64[3,1] (unused)
// 30 state.residual bf16[1,8192] (not read; res_after may alias it = in-place write)
// 31 conv_state bf16[*,4096,3] (IN-PLACE)  32 ssm_state f32[*,16,128,128] (IN-PLACE)
// 33 state_idx int32[1] (slot in the conv/ssm pools)
// Outputs: out bf16[1,8192], res_after bf16[1,8192] (pass d[30] to write state.residual in place).
// w_nk: layout of the five fp8 projection weights (3, 5, 8, 15, 17), all the same:
//   1 = physically [N][K] (K contiguous) = SGLang's transposed views (strides [1,K]), read IN
//       PLACE (no repack); 0 = physically [K][N] (N contiguous, a contiguous logical tensor).
// scratch: f32[mlk_linear_decode_scratch_floats()], ONE PER LAYER INSTANCE PER RANK, ZEROED ONCE
//   at setup and kept for the life of the layer (holds the monotonic arrival and all-reduce tag
//   counters in device memory -> graph-capture safe; never re-zero it, never share it between
//   layers).
// mb_own / mb_peer: one symmetric device mailbox of mlk_linear_decode_mailbox_bytes() bytes per
//   layer instance per rank (own allocation, zeroed once), mb_peer = the peer rank's mailbox of
//   the SAME layer opened via Level Zero IPC. Both ranks must issue the same sequence of calls
//   (the kernel spins, bounded, on the peer's words).
// Requirements: all 32 work-groups co-resident (one per Xe core, BMG 32 Xe).
// Returns 0 on enqueue, 1 on a null argument.
#pragma once
#include <stdint.h>
#ifndef MLK_API
#define MLK_API __attribute__((visibility("default")))
#endif
#ifdef __cplusplus
extern "C" {
#endif
MLK_API int mlk_linear_decode_num_inputs(void);
MLK_API long long mlk_linear_decode_scratch_floats(void);
MLK_API long long mlk_linear_decode_mailbox_bytes(void);
MLK_API int mlk_linear_decode_health_word_index(void);
MLK_API int mlk_linear_decode_run(
    void* queue,
    void* const* d,
    void* out,
    void* res_after,
    float* scratch,
    uint64_t* mb_own,
    uint64_t* mb_peer,
    int w_nk);
#ifdef __cplusplus
}
#endif
