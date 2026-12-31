// Runtime-JIT dispatch layer for the bf16 grouped GEMM (MoE) kernel.
//
// Selects a (tile, subgroup-layout, activation, fuse, bias) instantiation of
// GroupGemmXe20LauncherInstance.cpp.in at runtime, compiles it on first use via
// the generic JIT engine, and caches the resolved entry in an O(1) front cache.
// The caller (GroupGemmXe20.cpp) keeps all torch marshalling/validation; here we
// only render+compile+dispatch the heavy kernel, mirroring the compile-time
// dispatch tree in that file.
#pragma once

#include <string>

namespace sgl {
namespace moe_jit {

// Launch the grouped GEMM for the given runtime config. The tile/subgroup-layout
// are selected from (avg_m, gemm_k, gemm_n, fuse_act) exactly as the AOT
// dispatcher does. Returns true on success; on failure fills *err if non-null.
bool grouped_gemm_launch(
    int avg_m,
    int activation_type,  // 0=silu, 1=gelu, 2=swiglu_gpt_oss, 3=relu2
    bool fuse_act,
    bool with_bias,
    void* queue,
    const void* activations,
    const void* weights,
    const void* scales,
    const void* bias,
    void* outputs,
    int gemm_n,
    int gemm_k,
    const int* num_rows_per_expert,
    int num_experts,
    int* workspace,
    float gemm1_alpha,
    float gemm1_limit,
    int ld_b,
    int64_t expert_stride_b,
    int arch = 0,  // sgl::jit::Arch code (0=BMG/Xe20, 1=XE3P/Xe35)
    std::string* err = nullptr);

// Launch the W4A16 (int4 / mxfp4) grouped GEMM. policy_id is selected by
// GroupGemmW4A16Xe20.cpp so JIT uses the exact same avg_m-, gemm_n-, and gemm_k-dependent
// policy as AOT. (ElementS, ElementA) comes from (is_int4, is_fp16), and
// group_size is a runtime arg (not a template param).
bool w4a16_grouped_gemm_launch(
    int policy_id,
    bool is_int4,
    bool is_fp16,
    void* queue,
    const void* activations,
    const void* packed_weights,
    const void* scales,
    const void* zeros,
    const void* bias,
    void* outputs,
    int gemm_n,
    int gemm_k,
    const int* rows_per_expert,
    int total_rows,
    int num_experts,
    int group_size,
    int* atomic_buffer,
    int arch = 0,  // sgl::jit::Arch code (0=BMG/Xe20, 1=XE3P/Xe35)
    std::string* err = nullptr);

// Launch a GGUF grouped GEMM (sycl/kernels/moe/xe20/gguf). format is the formats.hpp
// trait name (gguf_q8_0, gguf_q4_k, gguf_q5_k, gguf_q6_k); weights and p0..p2 are
// its planes, unused ones null; policy_id is selected by GroupGemmGGUFXe20.cpp.
bool gguf_grouped_gemm_launch(
    const char* format,
    int policy_id,
    bool is_fp16,
    void* queue,
    const void* activations,
    const void* weights,
    const void* p0,
    const void* p1,
    const void* p2,
    void* outputs,
    int gemm_n,
    int gemm_k,
    const int* rows_per_expert,
    int total_rows,
    int num_experts,
    int* atomic_buffer,
    int arch = 0,
    std::string* err = nullptr);

// Launch the W8A16 (8-bit weight, 16-bit activation) grouped GEMM. The tile is selected
// from the routed M, GEMM shape, and scalar/block scale layout exactly as in
// GroupGemmW8A16Xe20.cpp.
bool w8a16_grouped_gemm_launch(
    int avg_m,
    int scale_mode,
    void* queue,
    const void* activations,
    const void* weights,
    const void* weight_scales,
    const void* bias,
    void* outputs,
    int gemm_n,
    int gemm_k,
    const int* rows_per_expert,
    int num_experts,
    int* workspace,
    int ld_b,
    int64_t expert_stride_b,
    int64_t expert_stride_s,
    int64_t scale_n_stride,
    int64_t scale_k_stride,
    int group_size,
    int n_block_shift,
    bool scale_is_bf16,
    bool static_scheduler,
    int arch = 0,
    std::string* err = nullptr);

}  // namespace moe_jit
}  // namespace sgl
