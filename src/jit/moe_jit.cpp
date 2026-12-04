#include "jit/moe_jit.h"

#include <cstdint>

#include "jit/jit_arch.h"
#include "jit/sycl_template_jit.h"
#include "sycl/kernels/moe/xe20/bf16/grouped_gemm_dispatch.h"
#include "sycl/kernels/moe/xe20/w8a16/scale_mode.h"

namespace sgl {
namespace moe_jit {

namespace {

using KernelFn = void (*)(
    void*,        // queue_ptr
    const void*,  // activations
    const void*,  // weights
    const void*,  // scales
    const void*,  // bias
    void*,        // outputs
    int,          // gemm_n
    int,          // gemm_k
    const int*,   // num_rows_per_expert
    int,          // num_experts
    int*,         // workspace
    float,        // gemm1_alpha
    float,        // gemm1_limit
    int);         // ld_b

struct TileCfg {
  const char* tile;
  const char* sglayout;
};

// (tile, subgroup layout) strings generated from the SAME per-tile tokens the
// AOT dispatcher (GroupGemmXe20.cpp) pastes into cute Shape<>/Layout<>. Both
// sides consume sgl::moe::SGL_MOE_GG_{SHAPE,LAYOUT}_n, so the tile table is
// defined exactly once (grouped_gemm_dispatch.h).
#define SGL_MOE_STR(...) #__VA_ARGS__
#define SGL_MOE_XSTR(...) SGL_MOE_STR(__VA_ARGS__)
#define SGL_MOE_TILE_ROW(id) {SGL_MOE_XSTR(SGL_MOE_GG_SHAPE_##id), SGL_MOE_XSTR(SGL_MOE_GG_LAYOUT_##id)},
const TileCfg kTiles[sgl::moe::kGroupedGemmNumTiles] = {SGL_MOE_TILE_ROW(0) SGL_MOE_TILE_ROW(1) SGL_MOE_TILE_ROW(
    2) SGL_MOE_TILE_ROW(3) SGL_MOE_TILE_ROW(4) SGL_MOE_TILE_ROW(5) SGL_MOE_TILE_ROW(6)};
#undef SGL_MOE_TILE_ROW
#undef SGL_MOE_XSTR
#undef SGL_MOE_STR

uint64_t pack_key(int tile_id, int act, bool fuse, bool bias, int arch) {
  uint64_t k = static_cast<uint64_t>(arch) & 0xFF;
  k = (k << 8) | (static_cast<uint64_t>(tile_id) & 0xFF);
  k = (k << 8) | (static_cast<uint64_t>(act) & 0xFF);
  k = (k << 1) | (fuse ? 1u : 0u);
  k = (k << 1) | (bias ? 1u : 0u);
  return k;
}

jit::JitFnCache<KernelFn> g_fns("MoE grouped GEMM");

KernelFn resolve(int tile_id, int act, bool fuse, bool bias, int arch, std::string* err) {
  const uint64_t key = pack_key(tile_id, act, fuse, bias, arch);
  auto build = [&](std::string* berr) -> void* {
    const jit::JitConfig& cfg = jit::default_config();
    if (!cfg.valid) {
      *berr = "unavailable: " + cfg.error;
      return nullptr;
    }
    if (cfg.src_root.empty()) {
      *berr = "source template root not resolved";
      return nullptr;
    }

    jit::CompileSpec spec;
    spec.template_path = cfg.src_root + "/sycl/GroupGemmXe20LauncherInstance.cpp.in";
    spec.subs["TILE"] = kTiles[tile_id].tile;
    spec.subs["SGLAYOUT"] = kTiles[tile_id].sglayout;
    spec.subs["ACT_TYPE"] = std::to_string(act);
    spec.subs["FUSE_ACT"] = fuse ? "true" : "false";
    spec.subs["WITH_BIAS"] = bias ? "true" : "false";
    const jit::ArchSpec as = jit::arch_spec(static_cast<jit::Arch>(arch), "-DSGL_MOE_JIT_ENTRY");
    spec.extra_flags = as.extra_flags;
    spec.target = as.target;
    spec.entry_symbol = "sgl_moe_gg_entry";
    spec.name = std::string("group_gemm_xe20_t") + std::to_string(tile_id) + "_a" + std::to_string(act) + "_f" +
                (fuse ? "1" : "0") + "_b" + (bias ? "1" : "0") + "_" + as.suffix;

    return jit::get_or_compile(spec, cfg, berr);
  };
  return g_fns.get(key, build, err);
}

}  // namespace

bool grouped_gemm_launch(
    int avg_m,
    int activation_type,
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
    int arch,
    std::string* err) {
  const int tile_id = sgl::moe::grouped_gemm_select_tile(avg_m, gemm_k, gemm_n, fuse_act);
  // Honor the same per-tile fuse policy the AOT dispatcher uses (single source in
  // grouped_gemm_dispatch.h) so both paths select the identical fuse variant for
  // a given tile; tiles whose fuse is fixed compile only that variant.
  const bool eff_fuse = sgl::moe::grouped_gemm_effective_fuse(tile_id, fuse_act);
  KernelFn fn = resolve(tile_id, activation_type, eff_fuse, with_bias, arch, err);
  if (!fn) return false;
  fn(queue,
     activations,
     weights,
     scales,
     bias,
     outputs,
     gemm_n,
     gemm_k,
     num_rows_per_expert,
     num_experts,
     workspace,
     gemm1_alpha,
     gemm1_limit,
     ld_b);
  return true;
}

// ---------------------------------------------------------------------------
// W4A16 (int4 / mxfp4) grouped GEMM.
// ---------------------------------------------------------------------------

namespace {

using W4A16Fn = void (*)(
    void*,
    const void*,
    const void*,
    const void*,
    const void*,
    const void*,
    void*,
    int,
    int,
    const int*,
    int,
    int,
    int,
    int*);

// Policy id is selected by GroupGemmW4A16Xe20.cpp so AOT and JIT dispatch use
// the same production-tile decision.
const char* w4a16_policy(int policy_id) {
  switch (policy_id) {
    case 0:
      return "w4a16_launch_policy_m_8_n_64";
    case 1:
      return "w4a16_launch_policy_m_16_n_64";
    case 2:
      return "w4a16_launch_policy_m_32_n_64";
    case 3:
      return "w4a16_launch_policy_m_64_n_128";
    case 4:
      return "w4a16_launch_policy_m_64_n_128_skip";
    case 5:
      return "w4a16_launch_policy_m_64_n_256";
    case 6:
      return "w4a16_launch_policy_m_64_n_256_skip";
    default:
      return nullptr;
  }
}

uint64_t pack_w4a16_key(int policy_id, bool is_int4, bool is_fp16, int arch) {
  uint64_t k = static_cast<uint64_t>(arch) & 0xFF;
  k = (k << 8) | (static_cast<uint64_t>(policy_id) & 0xFF);
  k = (k << 1) | (is_int4 ? 1u : 0u);
  k = (k << 1) | (is_fp16 ? 1u : 0u);
  return k;
}

jit::JitFnCache<W4A16Fn> g_w4a16_fns("W4A16 grouped GEMM");

W4A16Fn resolve_w4a16(int policy_id, bool is_int4, bool is_fp16, int arch, std::string* err) {
  const char* policy = w4a16_policy(policy_id);
  if (policy == nullptr) {
    if (err != nullptr) *err = "invalid W4A16 policy id";
    return nullptr;
  }

  const uint64_t key = pack_w4a16_key(policy_id, is_int4, is_fp16, arch);
  auto build = [&](std::string* berr) -> void* {
    const jit::JitConfig& cfg = jit::default_config();
    if (!cfg.valid) {
      *berr = "unavailable: " + cfg.error;
      return nullptr;
    }
    if (cfg.src_root.empty()) {
      *berr = "source template root not resolved";
      return nullptr;
    }

    const char* elem_a = is_fp16 ? "cutlass::half_t" : "cutlass::bfloat16_t";

    jit::CompileSpec spec;
    spec.template_path = cfg.src_root + "/sycl/GroupGemmW4A16Xe20LauncherInstance.cpp.in";
    spec.subs["POLICY"] = policy;
    spec.subs["ELEMENT_A"] = elem_a;
    spec.subs["ELEMENT_S"] = is_int4 ? elem_a : "uint8_t";
    const jit::ArchSpec as = jit::arch_spec(static_cast<jit::Arch>(arch), "-DSGL_W4A16_JIT_ENTRY");
    spec.extra_flags = as.extra_flags;
    spec.target = as.target;
    spec.entry_symbol = "sgl_moe_w4a16_entry";
    spec.name = std::string("group_gemm_w4a16_p") + std::to_string(policy_id) + (is_int4 ? "_int4" : "_mxfp4") +
                (is_fp16 ? "_fp16" : "_bf16") + "_" + as.suffix;

    return jit::get_or_compile(spec, cfg, berr);
  };
  return g_w4a16_fns.get(key, build, err);
}

}  // namespace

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
    int arch,
    std::string* err) {
  W4A16Fn fn = resolve_w4a16(policy_id, is_int4, is_fp16, arch, err);
  if (!fn) return false;
  fn(queue,
     activations,
     packed_weights,
     scales,
     zeros,
     bias,
     outputs,
     gemm_n,
     gemm_k,
     rows_per_expert,
     total_rows,
     num_experts,
     group_size,
     atomic_buffer);
  return true;
}

// ---------------------------------------------------------------------------
// GGUF grouped GEMM (W4A16 kernel with the GGUF weight formats).
// ---------------------------------------------------------------------------

namespace {

using GGUFFn = void (*)(
    void*,
    const void*,
    const void*,
    const void*,
    const void*,
    const void*,
    void*,
    int,
    int,
    const int*,
    int,
    int,
    int*);

int gguf_format_id(const std::string& format) {
  static const char* kFormats[] = {"gguf_q8_0", "gguf_q4_k", "gguf_q5_k", "gguf_q6_k"};
  for (int i = 0; i < 4; ++i) {
    if (format == kFormats[i]) return i;
  }
  return -1;
}

jit::JitFnCache<GGUFFn> g_gguf_fns("GGUF grouped GEMM");

GGUFFn resolve_gguf(const char* format, int policy_id, bool is_fp16, int arch, std::string* err) {
  const char* policy = w4a16_policy(policy_id);
  const int format_id = gguf_format_id(format);
  if (policy == nullptr || format_id < 0) {
    if (err != nullptr) *err = "invalid GGUF format or policy id";
    return nullptr;
  }

  uint64_t key = static_cast<uint64_t>(arch) & 0xFF;
  key = (key << 8) | (static_cast<uint64_t>(policy_id) & 0xFF);
  key = (key << 4) | static_cast<uint64_t>(format_id);
  key = (key << 1) | (is_fp16 ? 1u : 0u);
  auto build = [&](std::string* berr) -> void* {
    const jit::JitConfig& cfg = jit::default_config();
    if (!cfg.valid) {
      *berr = "unavailable: " + cfg.error;
      return nullptr;
    }
    if (cfg.src_root.empty()) {
      *berr = "source template root not resolved";
      return nullptr;
    }

    jit::CompileSpec spec;
    spec.template_path = cfg.src_root + "/sycl/GroupGemmGGUFXe20LauncherInstance.cpp.in";
    spec.subs["FORMAT"] = format;
    spec.subs["POLICY"] = policy;
    spec.subs["ELEMENT_A"] = is_fp16 ? "cutlass::half_t" : "cutlass::bfloat16_t";
    const jit::ArchSpec as = jit::arch_spec(static_cast<jit::Arch>(arch), "-DSGL_GGUF_JIT_ENTRY");
    spec.extra_flags = as.extra_flags;
    spec.target = as.target;
    spec.entry_symbol = "sgl_moe_gguf_entry";
    spec.name = std::string("group_gemm_") + format + "_p" + std::to_string(policy_id) + (is_fp16 ? "_fp16" : "_bf16") +
                "_" + as.suffix;

    return jit::get_or_compile(spec, cfg, berr);
  };
  return g_gguf_fns.get(key, build, err);
}

}  // namespace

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
    int arch,
    std::string* err) {
  GGUFFn fn = resolve_gguf(format, policy_id, is_fp16, arch, err);
  if (!fn) return false;
  fn(queue,
     activations,
     weights,
     p0,
     p1,
     p2,
     outputs,
     gemm_n,
     gemm_k,
     rows_per_expert,
     total_rows,
     num_experts,
     atomic_buffer);
  return true;
}

// ---------------------------------------------------------------------------
// W8A16 grouped GEMM.
// ---------------------------------------------------------------------------

namespace {

using W8A16Fn = void (*)(
    void*, const void*, const void*, const void*, const void*, void*, int, int, const int*, int, int*, int, int, bool);

struct W8A16TileCfg {
  const char* tile;
  const char* sglayout;
};

constexpr W8A16TileCfg kW8A16Tiles[] = {
    {"Shape<_16, _64, _32>", "Layout<Shape<_1, _4, _1>, Stride<_4, _1, _0>>"},
    {"Shape<_32, _64, _32>", "Layout<Shape<_1, _4, _1>, Stride<_4, _1, _0>>"},
    {"Shape<_64, _64, _32>", "Layout<Shape<_2, _4, _1>, Stride<_4, _1, _0>>"},
    {"Shape<_128, _128, _16>", "Layout<Shape<_4, _2, _1>, Stride<_2, _1, _0>>"},
};

int w8a16_tile_id(int avg_m, int gemm_k, int gemm_n, int scale_mode) {
  using moe_w8a16::ScaleMode;
  if (moe_w8a16::is_block_scale_mode(scale_mode)) {
    if (avg_m <= 4) return 0;
    if (avg_m >= 1024 || (avg_m > 128 && gemm_k >= 512 && gemm_n >= 512)) return 3;
    return 1;
  }
  if (avg_m <= 8) return 0;
  if (avg_m <= 32) return 1;
  if (scale_mode == static_cast<int>(ScaleMode::ScalarGateUp) && avg_m <= 64 && gemm_k >= 2048) return 2;
  if (scale_mode == static_cast<int>(ScaleMode::ScalarSingle) && gemm_n <= 2048 && gemm_k >= 1024 && avg_m <= 128)
    return 1;
  if (scale_mode == static_cast<int>(ScaleMode::ScalarSingle) && gemm_n <= 2048 && gemm_k >= 1024 && avg_m <= 512)
    return 2;
  return 3;
}

uint64_t pack_w8a16_key(int tile_id, bool block_scale, int arch) {
  uint64_t key = static_cast<uint64_t>(arch) & 0xFF;
  key = (key << 8) | (static_cast<uint64_t>(tile_id) & 0xFF);
  key = (key << 1) | (block_scale ? 1u : 0u);
  return key;
}

jit::JitFnCache<W8A16Fn> g_w8a16_fns("W8A16 grouped GEMM");

W8A16Fn resolve_w8a16(int tile_id, bool block_scale, int arch, std::string* err) {
  const uint64_t key = pack_w8a16_key(tile_id, block_scale, arch);
  auto build = [&](std::string* build_err) -> void* {
    const jit::JitConfig& cfg = jit::default_config();
    if (!cfg.valid) {
      *build_err = "unavailable: " + cfg.error;
      return nullptr;
    }
    if (cfg.src_root.empty()) {
      *build_err = "source template root not resolved";
      return nullptr;
    }

    jit::CompileSpec spec;
    spec.template_path = cfg.src_root + "/sycl/GroupGemmW8A16Xe20LauncherInstance.cpp.in";
    spec.subs["TILE"] = kW8A16Tiles[tile_id].tile;
    spec.subs["SGLAYOUT"] = kW8A16Tiles[tile_id].sglayout;
    spec.subs["WEIGHT_SCALE_BLOCKED"] = block_scale ? "true" : "false";
    const jit::ArchSpec arch_spec = jit::arch_spec(static_cast<jit::Arch>(arch), "-DSGL_W8A16_JIT_ENTRY");
    spec.extra_flags = arch_spec.extra_flags;
    spec.target = arch_spec.target;
    spec.entry_symbol = "sgl_moe_w8a16_entry";
    spec.name = std::string("group_gemm_w8a16_t") + std::to_string(tile_id) + (block_scale ? "_block_" : "_scalar_") +
                arch_spec.suffix;
    return jit::get_or_compile(spec, cfg, build_err);
  };
  return g_w8a16_fns.get(key, build, err);
}

}  // namespace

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
    bool static_scheduler,
    int arch,
    std::string* err) {
  const int tile_id = w8a16_tile_id(avg_m, gemm_k, gemm_n, scale_mode);
  W8A16Fn fn = resolve_w8a16(tile_id, moe_w8a16::is_block_scale_mode(scale_mode), arch, err);
  if (!fn) return false;
  fn(queue,
     activations,
     weights,
     weight_scales,
     bias,
     outputs,
     gemm_n,
     gemm_k,
     rows_per_expert,
     num_experts,
     workspace,
     ld_b,
     scale_mode,
     static_scheduler);
  return true;
}

}  // namespace moe_jit
}  // namespace sgl
