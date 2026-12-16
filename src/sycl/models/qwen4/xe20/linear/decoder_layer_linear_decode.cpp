// SPDX-License-Identifier: Apache-2.0
// decoder_layer_linear_decode.cpp -- one-row decode kernel of a Qwen4-Exp linear-attention
// (GatedDeltaNet) decoder layer at TP2, built as its own 256-GRF library (sgl-ops-sycl-decoder_layer_linear_decode)
// behind the C API of mlk_api.h (namespace mlk: the kernel, mlk::Instance, mlk::launch; the
// extern "C" entry points at the end of the file).
// ============================================================================
// ONE resident SYCL kernel per rank per call for the whole layer:
//   attn HC mix -> GDN in_proj (fp8 per-token x per-channel) -> conv1d update +
//   gated delta rule (state in registers) -> gated RMSNorm -> out_proj (fp8) ->
//   in-kernel P2P all-reduce #1 -> attn HC combine -> mlp HC mix -> MoE (router,
//   top-8 softmax renorm, routed fp8 experts W8A16, shared expert fp8 per-token,
//   sigmoid shared gate) -> in-kernel P2P all-reduce #2 -> ffn HC combine.
// Input/output: in.hidden_states is the 4 x 2048 hyper-connection stream state; state.residual
// (input 30) is written in place with the layer output. Every read of hidden happens before any
// output write of the same element, so the caller may pass the same buffer for both.
// Weight layout: the five fp8 projections (in_proj_qkvz [2048,6144], in_proj_ba [2048,32],
// out_proj [2048,2048], shared gate_up [2048,512], shared down [256,2048]) are held by SGLang as
// transposed views (strides [1,K]) = physically [N][K], K contiguous. The kernel is a template on
// the weight layout: Kernel<true> reads [N][K] in place (K-slab row segments of 64 B read by a
// lane quad + quad reduce-scatter for the K-split GEMVs, one 256-B row segment per SG instruction
// + sub-group sum for the row-owner GEMVs); Kernel<false> reads a contiguous [K][N] tensor. The
// instance picks the variant from the layout it is bound with, so no repacked copy is needed.
// Activation quant matches Fp8LinearMethod's per_token_group_quant_fp8:
//   s = max(absmax, 1e-10) / 448, q = clamp(x * (1 / s)).
// Grid: 32 WG x 512 work-items (SG16), one WG per Xe core (doubleGRF), all resident.
// Cross-WG hand-offs: one monotonic arrival counter in device memory (target = (prev | 31) + 1
// from the release RMW, no per-call host value). Next-stage weights are preloaded into registers
// after each signal and before the wait. in_proj is streamed as K slabs (64 K rows per WG) into
// per-WG partials; the GDN WGs reduce exactly the channels they need (no extra hand-off).
// MoE: WG 0 selects the top-8 and publishes self-tagged route words that the other WGs poll
// (no grid sync before the routed gate_up); the routed weights follow a fixed-order release.
// All-reduces: push-only tagged 8-byte words [tag16|hi16][tag16|lo16] into the peer's IPC
// mailbox, poll own mailbox, bf16(a + b) (commutative -> ranks byte-identical). AR #1 can use
// its spare lanes to prefetch the next stage's weights into L2. The tag counter lives in device
// memory and is bumped by WG 0 at the end of the call (capture-safe: no per-call host argument).
// All math is in a fixed order, independent of the launch context.
// Per-instance state: scratch (control words, tags, health, hand-off buffers) and mailbox belong
// to an mlk::Instance passed to mlk::launch (no process-wide state in the kernel path).
// Every wait is bounded; a timeout sets a sticky health word.
// SLM is kept < 56 KB: above ~60 KB the local accessor overlapped compiler
// SLM on this toolchain (observed: values read back as 0).
// ============================================================================

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <sycl/ext/oneapi/experimental/prefetch.hpp>
#include <sycl/sycl.hpp>
#include <vector>

#ifndef MLK_STAMPS
#define MLK_STAMPS 0
#endif
#define MLK_STAMP(k)                                                                                         \
  do {                                                                                                       \
    if (MLK_STAMPS && lid == 0 && tagcnt == 420u)                                                            \
      reinterpret_cast<uint64_t*>(scr + OFF_DBG)[g * 32 + (k)] =                                             \
          sycl::ext::oneapi::experimental::clock<sycl::ext::oneapi::experimental::clock_scope::sub_group>(); \
  } while (0)

namespace mlk {

constexpr int NWG = 32;
constexpr int WGS = 512;
constexpr int NSG = WGS / 16;  // 32

constexpr int H = 2048;    // hidden
constexpr int HH = H * 4;  // 8192 (4 HC streams)
constexpr int LR = 256;    // HC low rank
constexpr int NVH = 16, HD = 128;
constexpr int KDIM = 8 * HD;            // 1024
constexpr int VDIM = NVH * HD;          // 2048
constexpr int CONVD = 2 * KDIM + VDIM;  // 4096
constexpr int NQKVZ = CONVD + VDIM;     // 6144
constexpr int TOPK = 8, EI = 256, SI = 256;
constexpr float EPS = 1e-6f;
constexpr float FP8MAX = 448.f;
constexpr uint32_t SPIN_MAX = 1u << 25;

enum {
  I_DT_BIAS = 0,
  I_A_LOG,
  I_CONV_W,
  I_QKVZ_W,
  I_QKVZ_S,
  I_BA_W,
  I_BA_S,
  I_NORM_W,
  I_OUT_W,
  I_OUT_S,
  I_W13,
  I_W2,
  I_W13_S,
  I_W2_S,
  I_GATE_W,
  I_SGU_W,
  I_SGU_S,
  I_SD_W,
  I_SD_S,
  I_SG_W,
  I_AHC_NORM,
  I_AHC_DOWN,
  I_AHC_UP,
  I_AHC_INJ,
  I_MHC_NORM,
  I_MHC_DOWN,
  I_MHC_UP,
  I_MHC_INJ,
  I_HIDDEN,
  I_POS,
  I_RESID,
  I_CONV_STATE,
  I_SSM_STATE,
  I_STATE_IDX  // state.residual = input 30
};

// ---- global scratch layout (floats), private per rank ----------------------
constexpr int CTL_ARR = 0, CTL_TAG = 16, CTL_HEALTH = 32,
              CTL_ROUTE = 48;  // uint32 words, own 64 B lines (route: 8 words)
constexpr int OFF_DOWN1 = 64;
constexpr int OFF_INJ1 = OFF_DOWN1 + 256;
constexpr int OFF_MIX1 = OFF_INJ1 + 128;
constexpr int OFF_BAP = OFF_MIX1 + 2048;  // 32 x 32 ba partials
constexpr int OFF_CORE = OFF_BAP + 1024;  // 2048 bf16-rounded core outputs (16 heads x 128)
constexpr int OFF_Z = OFF_CORE + 2048;    // 2048 z gate inputs
constexpr int OFF_GATED = OFF_Z + 2048;
constexpr int OFF_RES1 = OFF_GATED + 2048;
constexpr int OFF_DOWN2 = OFF_RES1 + 8192;
constexpr int OFF_INJ2 = OFF_DOWN2 + 256;
constexpr int OFF_MIX2 = OFF_INJ2 + 128;
constexpr int OFF_RLOG = OFF_MIX2 + 2048;
constexpr int OFF_SHGU = OFF_RLOG + 256;
constexpr int OFF_ACT = OFF_SHGU + 512;
constexpr int OFF_QP = OFF_ACT + 2048;          // 32 x 6144 qkvz K-slab partials
constexpr int OFF_SHP = OFF_QP + NWG * NQKVZ;   // 32 x 512 shared gate_up K-slab partials
constexpr int OFF_RPART = OFF_SHP + NWG * 512;  // 32 x 256 router partials (WG g's 64 mixed2 cols)
constexpr int OFF_RW = OFF_RPART + NWG * 256;   // 8 route weights (own 256 B region, read after a later sync)
constexpr int OFF_DBG = OFF_RW + 64;
constexpr int SCRATCH_FLOATS = OFF_DBG + 2048;

// ---- SLM layout (floats) ---------------------------------------------------
constexpr int S_NORM = 0;             // 4096 floats = 8192 bf16 normed streams; reused
constexpr int S_H = S_NORM + 4096;    // 2048 hidden (residual stream base)
constexpr int S_X = S_H + 2048;       // 2048 activation / quantized activation
constexpr int S_PART = S_X + 2048;    // 2048 GEMV partials
constexpr int S_RED = S_PART + 2048;  // 128 reductions
constexpr int S_G = S_RED + 128;      // 256
constexpr int S_UP = S_G + 256;       // 256
constexpr int S_Q = S_UP + 256;       // 128
constexpr int S_K = S_Q + 128;        // 128
constexpr int S_V = S_K + 128;        // 128
constexpr int S_CORE = S_V + 128;     // 128
constexpr int S_ATT = S_CORE + 128;   // 64
constexpr int S_RES1 = S_ATT + 64;    // 256 owned res1 (4 streams x 64)
constexpr int S_O = S_RES1 + 256;     // 512 expert outputs (8 x 64)
constexpr int S_TOP = S_O + 512;      // 16: ids (int bits) + weights
constexpr int S_MISC = S_TOP + 16;    // 16
constexpr int SLM_FLOATS = S_MISC + 16;
static_assert(SLM_FLOATS * 4 <= 56 * 1024, "keep SLM below 56 KB");

struct Params {
  const uint16_t* dt_bias;
  const float* A_log;
  const uint16_t* conv_w;
  const uint8_t* qkvz_w;
  const float* qkvz_s;
  const uint8_t* ba_w;
  const float* ba_s;
  const uint16_t* norm_w;
  const uint8_t* out_w;
  const float* out_s;
  const uint8_t* w13;
  const uint8_t* w2;
  const float* w13_s;
  const float* w2_s;
  const uint16_t* gate_w;
  const uint8_t* sgu_w;
  const float* sgu_s;
  const uint8_t* sd_w;
  const float* sd_s;
  const uint16_t* sg_w;
  const uint16_t* ahc_norm;
  const uint16_t* ahc_down;
  const uint16_t* ahc_up;
  const uint16_t* ahc_inj;
  const uint16_t* mhc_norm;
  const uint16_t* mhc_down;
  const uint16_t* mhc_up;
  const uint16_t* mhc_inj;
  const uint16_t* hidden;
  uint16_t* conv_state;
  float* ssm_state;
  const int32_t* state_idx;
  uint16_t* out;
  uint16_t* res_after;
  float* scr;
  uint64_t* mb_own;
  uint64_t* mb_peer;
};

template <class T>
using LP = typename sycl::multi_ptr<T, sycl::access::address_space::local_space, sycl::access::decorated::yes>::pointer;
using u32x4 = sycl::vec<uint32_t, 4>;
using f32x4 = sycl::vec<float, 4>;
using dev_u32 = sycl::atomic_ref<
    uint32_t,
    sycl::memory_order::relaxed,
    sycl::memory_scope::device,
    sycl::access::address_space::global_space>;
using sys_u64 = sycl::atomic_ref<
    uint64_t,
    sycl::memory_order::relaxed,
    sycl::memory_scope::system,
    sycl::access::address_space::global_space>;

inline float bf(float x) {
  return static_cast<float>(sycl::ext::oneapi::bfloat16(x));
}
inline uint16_t bfbits(float x) {
  return sycl::bit_cast<uint16_t>(sycl::ext::oneapi::bfloat16(x));
}
inline float bf2f(uint32_t bits16) {
  return sycl::bit_cast<float>(bits16 << 16);
}
inline float bflo(uint32_t u) {
  return sycl::bit_cast<float>(u << 16);
}
inline float bfhi(uint32_t u) {
  return sycl::bit_cast<float>(u & 0xFFFF0000u);
}
inline float h2f(uint32_t bits) {
  return static_cast<float>(sycl::bit_cast<sycl::half>(static_cast<uint16_t>(bits)));
}
inline float sigm(float x) {
  return 1.f / (1.f + sycl::exp(-x));
}
inline float silu(float x) {
  return x / (1.f + sycl::exp(-x));
}
template <class T>
inline u32x4 ld16(const T* p) {
  return *reinterpret_cast<const u32x4*>(p);
}

// 4 E4M3 bytes -> 4 floats scaled by 2^-8 (exact, subnormals included)
inline void dec4(uint32_t w, float* o) {
  const uint32_t a = ((w & 0x00800080u) << 8) | ((w & 0x007F007Fu) << 7);
  const uint32_t w2 = w >> 8;
  const uint32_t b = ((w2 & 0x00800080u) << 8) | ((w2 & 0x007F007Fu) << 7);
  o[0] = h2f(a & 0xFFFFu);
  o[2] = h2f(a >> 16);
  o[1] = h2f(b & 0xFFFFu);
  o[3] = h2f(b >> 16);
}
inline void dec16(const u32x4& v, float* w) {
  dec4(v[0], w);
  dec4(v[1], w + 4);
  dec4(v[2], w + 8);
  dec4(v[3], w + 12);
}
// float (|v| <= 448) -> nearest E4M3 value (RNE), as float
inline float to_e4m3(float v) {
  const float a = sycl::fabs(v);
  float r;
  if (a < 0.015625f) {
    r = sycl::rint(a * 512.f) * (1.f / 512.f);
  } else {
    uint32_t b = sycl::bit_cast<uint32_t>(a);
    b += 0x7FFFFu + ((b >> 20) & 1u);
    b &= 0xFFF00000u;
    r = sycl::bit_cast<float>(b);
  }
  r = sycl::fmin(r, FP8MAX);
  return sycl::copysign(r, v);
}

inline uint64_t mb_word(uint32_t v, uint32_t tag) {
  const uint64_t t = tag & 0xFFFFu;
  return (t << 48) | (static_cast<uint64_t>(v >> 16) << 32) | (t << 16) | (v & 0xFFFFu);
}
inline bool mb_match(uint64_t w, uint32_t tag) {
  const uint32_t t = tag & 0xFFFFu;
  return static_cast<uint32_t>(w >> 48) == t && (static_cast<uint32_t>(w >> 16) & 0xFFFFu) == t;
}
inline uint32_t mb_val(uint64_t w) {
  return (static_cast<uint32_t>(w >> 32) << 16) | (static_cast<uint32_t>(w) & 0xFFFFu);
}

// L1-uncached (L3-cached) LSC load kept inside a poll loop by the asm memory clobber
// (annotated_ptr UC loads get hoisted out of the loop).
#ifdef __SYCL_DEVICE_ONLY__
extern "C" SYCL_EXTERNAL uint32_t
__builtin_IB_lsc_load_global_uint(__attribute__((opencl_global)) const uint32_t*, int, int);
#endif
inline uint32_t uc_poll(const uint32_t* a) {
#ifdef __SYCL_DEVICE_ONLY__
  const auto gp = sycl::ext::oneapi::experimental::static_address_cast<sycl::access::address_space::global_space>(a);
  asm volatile("" ::: "memory");
  return __builtin_IB_lsc_load_global_uint(gp.get_decorated(), 0, 2);
#else
  return *a;
#endif
}

struct Ctx {
  sycl::nd_item<1> it;
  sycl::sub_group sg;
  LP<float> slm;
  int g, lid, sgid, lane;
  uint32_t* arr;
  uint32_t* health;
};

// In-WG barrier with SLM-only memory semantics: a
// group_barrier also fences global memory and so waits for this thread's outstanding global
// loads, which would serialize the register preloads with every in-stage reduction. Every bar()
// in this kernel only orders SLM traffic; cross-WG global visibility goes through grid_arrive.
inline void bar(const Ctx& c) {
#if defined(__SYCL_DEVICE_ONLY__)
  (void)c;
  __spirv_ControlBarrier(
      __spv::Scope::Workgroup,
      __spv::Scope::Workgroup,
      __spv::MemorySemanticsMask::AcquireRelease | __spv::MemorySemanticsMask::WorkgroupMemory);
#else
  sycl::group_barrier(c.it.get_group());
#endif
}

inline uint32_t grid_arrive(const Ctx& c) {
  sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::device);
  sycl::group_barrier(c.it.get_group());
  uint32_t target = 0;
  if (c.lid == 0) {
    const uint32_t prev = dev_u32(*c.arr).fetch_add(1u, sycl::memory_order::acq_rel);
    target = (prev | (NWG - 1)) + 1;
  }
  return target;
}
inline void grid_wait(const Ctx& c, uint32_t target, uint32_t code) {
  if (c.lid == 0) {
    uint32_t spins = 0;
    while (static_cast<int32_t>(dev_u32(*c.arr).load() - target) < 0) {
      if ((++spins & 255u) == 0) {
        if (dev_u32(*c.health).load() != 0) break;
        if (spins > SPIN_MAX) {
          dev_u32(*c.health).store(code);
          break;
        }
      }
    }
    // No device-scope acquire fence: it would wait for this
    // thread's in-flight preloads and invalidate L1. Safe because every scratch region is 256 B
    // aligned, written once per call before its hand-off and never read by a WG before that
    // hand-off in the same launch, and L1 starts clean every launch.
  }
  bar(c);
}

inline float sg_sum(const Ctx& c, float v) {
  return sycl::reduce_over_group(c.sg, v, sycl::plus<float>());
}

// reduce-scatter of 16 per-lane vectors: on exit lane l holds sum over lanes of v[l]
inline float rs16(const Ctx& c, float* v) {
#pragma unroll
  for (int o = 8, n = 16; o >= 1; o >>= 1, n >>= 1) {
    const bool upper = (c.lane & o) != 0;
#pragma unroll
    for (int i = 0; i < n / 2; ++i) {
      const float send = upper ? v[i] : v[i + n / 2];
      const float keep = upper ? v[i + n / 2] : v[i];
      const float recv = sycl::permute_group_by_xor(c.sg, send, o);
      v[i] = keep + recv;
    }
  }
  return v[0];
}

// reduce-scatter of 4 per-lane values over a lane quad (lanes xor 1, 2): on exit lane l
// holds sum over its quad of v[l & 3]. Used by the [N][K] K-slab GEMVs: in instruction t a quad
// reads one row's 64-B K segment (16 B per lane), so 4 instructions = 4 rows per quad.
inline float rs4(const Ctx& c, float* v) {
#pragma unroll
  for (int o = 2, n = 4; o >= 1; o >>= 1, n >>= 1) {
    const bool upper = (c.lane & o) != 0;
#pragma unroll
    for (int i = 0; i < n / 2; ++i) {
      const float send = upper ? v[i] : v[i + n / 2];
      const float keep = upper ? v[i + n / 2] : v[i];
      const float recv = sycl::permute_group_by_xor(c.sg, send, o);
      v[i] = keep + recv;
    }
  }
  return v[0];
}
// dot of 16 decoded fp8 (x 2^-8) with 16 floats
inline float dot16(const u32x4& w, const float* x) {
  float ww[16];
  dec16(w, ww);
  float a = 0.f;
#pragma unroll
  for (int i = 0; i < 16; ++i)
    a = sycl::fma(ww[i], x[i], a);
  return a;
}
template <class PX>
inline float dot16p(const u32x4& w, PX x) {
  float ww[16];
  dec16(w, ww);
  float a = 0.f;
#pragma unroll
  for (int i = 0; i < 16; ++i)
    a = sycl::fma(ww[i], x[i], a);
  return a;
}

inline float wg_max(const Ctx& c, float v) {
  float m = sycl::reduce_over_group(c.sg, v, sycl::maximum<float>());
  auto red = c.slm + S_RED;
  if (c.lane == 0) red[96 + c.sgid] = m;
  bar(c);
  float r = red[96];
#pragma unroll
  for (int j = 1; j < NSG; ++j)
    r = sycl::fmax(r, red[96 + j]);
  bar(c);
  return r;
}
inline float wg_sum(const Ctx& c, float v) {
  float m = sg_sum(c, v);
  auto red = c.slm + S_RED;
  if (c.lane == 0) red[96 + c.sgid] = m;
  bar(c);
  float r = red[96];
#pragma unroll
  for (int j = 1; j < NSG; ++j)
    r += red[96 + j];
  bar(c);
  return r;
}

// global 2048-vector (floats) -> raw SLM copy + per-token fp8 quant into dst; returns scale
inline float load_quant2048(const Ctx& c, const float* gsrc, LP<float> raw, LP<float> dst) {
  const f32x4 x = *reinterpret_cast<const f32x4*>(gsrc + c.lid * 4);
  float am = sycl::fmax(sycl::fmax(sycl::fabs(x[0]), sycl::fabs(x[1])), sycl::fmax(sycl::fabs(x[2]), sycl::fabs(x[3])));
  if (raw) *reinterpret_cast<LP<f32x4>>(raw + c.lid * 4) = x;
  am = wg_max(c, am);
  const float sc = sycl::fmax(am, 1e-10f) / FP8MAX;  // per_token_group_quant_fp8
  const float isc = 1.f / sc;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float q = x[i] * isc;
    q = sycl::fmin(sycl::fmax(q, -FP8MAX), FP8MAX);
    dst[c.lid * 4 + i] = to_e4m3(q);
  }
  bar(c);
  return sc;
}

// ---- 64-column N-contiguous fp8 GEMV with preloaded weights --------------
// lane: 16 columns (grp = lane&3), K slice ks = sgi*4 + lane/4, rows ks + t*SL.
template <int ITS, int SL>
inline void gemv64_pre(const Ctx& c, const u32x4* w, LP<float> xq, int sgi, LP<float> part) {
  const int grp = c.lane & 3;
  const int ks = sgi * 4 + (c.lane >> 2);
  float acc[16];
#pragma unroll
  for (int i = 0; i < 16; ++i)
    acc[i] = 0.f;
#pragma unroll
  for (int t = 0; t < ITS; ++t) {
    const float x = xq[ks + t * SL];
    float ww[16];
    dec16(w[t], ww);
#pragma unroll
    for (int i = 0; i < 16; ++i)
      acc[i] = sycl::fma(x, ww[i], acc[i]);
  }
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    acc[i] += sycl::permute_group_by_xor(c.sg, acc[i], 4);
    acc[i] += sycl::permute_group_by_xor(c.sg, acc[i], 8);
  }
  if (c.lane < 4) {
#pragma unroll
    for (int i = 0; i < 16; ++i)
      part[sgi * 64 + grp * 16 + i] = acc[i];
  }
}
template <int ITS, int SL>
inline void gemv64_load(const Ctx& c, const uint8_t* W, int ldn, int col0, int sgi, u32x4* w) {
  const int grp = c.lane & 3;
  const int ks = sgi * 4 + (c.lane >> 2);
  const uint8_t* p = W + static_cast<size_t>(ks) * ldn + col0 + grp * 16;
#pragma unroll
  for (int t = 0; t < ITS; ++t)
    w[t] = ld16(p + static_cast<size_t>(t) * SL * ldn);
}

// ---- HC pieces --------------------------------------------------------------
// DOWN weights for this WG: SG j -> row 8g + j/4, K quarter j%4, 16 x 8 bf16 per lane
inline void hc_down_load(const Ctx& c, const uint16_t* Wd, u32x4* w) {
  const int row = 8 * c.g + (c.sgid >> 2);
  const int kq = c.sgid & 3;
  const uint16_t* wr = Wd + static_cast<size_t>(row) * HH + kq * 2048 + c.lane * 8;
#pragma unroll
  for (int t = 0; t < 16; ++t)
    w[t] = ld16(wr + t * 128);
}
// UP weights: SG j -> rows rr = 8j + r (stream rr/64, column 64g + rr%64), 16 bf16 per lane
inline void hc_up_load(const Ctx& c, const uint16_t* Wu, u32x4* w) {
#pragma unroll
  for (int r = 0; r < 8; ++r) {
    const int rr = c.sgid * 8 + r;
    const int s = rr >> 6;
    const int col = 64 * c.g + (rr & 63);
    const uint16_t* wr = Wu + static_cast<size_t>(s * H + col) * LR + c.lane * 16;
    w[2 * r] = ld16(wr);
    w[2 * r + 1] = ld16(wr + 8);
  }
}

// L2 prefetch of this WG's HC UP rows (stream s = lid/128: rows s*H + [64g, +64), 512 B
// each = 32 KB contiguous per stream; WI covers 256 B = 4 lines). Issued after a signal, before
// the wait, in a window where DRAM is otherwise idle; hc_up_load later hits L2.
#ifndef MLK_UPPF
#define MLK_UPPF 1
#endif
inline void hc_up_l2pf(const Ctx& c, const uint16_t* Wu) {
  const int s = c.lid >> 7;
  const uint8_t* b =
      reinterpret_cast<const uint8_t*>(Wu + static_cast<size_t>(s * H + 64 * c.g) * LR) + (c.lid & 127) * 256;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const auto gp =
        sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::yes>(b + i * 64);
    sycl::ext::oneapi::experimental::prefetch(
        gp, 64, sycl::ext::oneapi::experimental::properties{sycl::ext::oneapi::experimental::prefetch_hint_L2});
  }
}

// per-WI norm / inject weights of hc_norm_down (preloaded with the DOWN weights)
inline void hc_norm_pre(const Ctx& c, const uint16_t* nw, const uint16_t* Winj, u32x4& w0, u32x4& w1, uint32_t& winj) {
  const int s = c.lid >> 7;
  const int base = s * H + (c.lid & 127) * 16;
  const int kinj = 256 * c.g + (c.lid & 127) * 2;
  winj = *reinterpret_cast<const uint32_t*>(Winj + static_cast<size_t>(s) * HH + kinj);
  w0 = ld16(nw + base);
  w1 = ld16(nw + base + 8);
}

// rmsnorm of the 4 streams (res(k) gives the bf16 residual as float) into S_NORM (bf16),
// DOWN rows [8g, 8g+8) -> down_out, inject partials over K slice [256g, +256) -> inj_part[g*4+s].
template <class F>
inline void hc_norm_down(
    const Ctx& c,
    F res,
    const u32x4& w0,
    const u32x4& w1,
    const u32x4* wd,
    uint32_t winj,
    float* down_out,
    float* inj_part) {
  LP<uint16_t> norm = reinterpret_cast<LP<uint16_t>>(c.slm + S_NORM);
  auto red = c.slm + S_RED;
  const int s = c.lid >> 7;
  const int base = s * H + (c.lid & 127) * 16;
  const int kinj = 256 * c.g + (c.lid & 127) * 2;
  float v[16];
  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    v[i] = res(i);
    ss = sycl::fma(v[i], v[i], ss);
  }  // res(i) = element base + i
  ss = sg_sum(c, ss);
  if (c.lane == 0) red[c.sgid] = ss;
  bar(c);
  float tot = 0.f;
#pragma unroll
  for (int j = 0; j < 8; ++j)
    tot += red[s * 8 + j];
  const float rs = sycl::rsqrt(tot * (1.f / H) + EPS);
  {
    const uint32_t ww[8] = {w0[0], w0[1], w0[2], w0[3], w1[0], w1[1], w1[2], w1[3]};
    u32x4 o0, o1;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const uint32_t lo = bfbits((v[2 * i] * rs) * (1.f + bflo(ww[i])));
      const uint32_t hi = bfbits((v[2 * i + 1] * rs) * (1.f + bfhi(ww[i])));
      if (i < 4)
        o0[i] = lo | (hi << 16);
      else
        o1[i - 4] = lo | (hi << 16);
    }
    *reinterpret_cast<LP<u32x4>>(norm + base) = o0;
    *reinterpret_cast<LP<u32x4>>(norm + base + 8) = o1;
  }
  bar(c);
  {
    const int kq = c.sgid & 3;
    LP<uint16_t> nr = norm + kq * 2048 + c.lane * 8;
    float acc = 0.f;
#pragma unroll
    for (int t = 0; t < 16; ++t) {
      const u32x4 n = *reinterpret_cast<LP<u32x4>>(nr + t * 128);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        acc = sycl::fma(bflo(wd[t][i]), bflo(n[i]), acc);
        acc = sycl::fma(bfhi(wd[t][i]), bfhi(n[i]), acc);
      }
    }
    acc = sg_sum(c, acc);
    if (c.lane == 0) red[32 + c.sgid] = acc;
  }
  {
    const uint32_t nn = *reinterpret_cast<LP<uint32_t>>(norm + kinj);
    float acc = bflo(winj) * bflo(nn) + bfhi(winj) * bfhi(nn);
    acc = sg_sum(c, acc);
    if (c.lane == 0) red[64 + c.sgid] = acc;
  }
  bar(c);
  if (c.lid < 8) {
    const float d = red[32 + 4 * c.lid] + red[33 + 4 * c.lid] + red[34 + 4 * c.lid] + red[35 + 4 * c.lid];
    down_out[8 * c.g + c.lid] = bf(d);
  } else if (c.lid < 12) {
    const int ss2 = c.lid - 8;
    float a = 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j)
      a += red[64 + ss2 * 8 + j];
    inj_part[c.g * 4 + ss2] = a;
  }
}

// HC UP for the owned 64 hidden columns (all 4 streams) + gated mean -> mixed (bf16-rounded)
template <bool KEEP = false>
inline void hc_up_mix(const Ctx& c, const float* down_in, const u32x4* wu, float* mixed_out, LP<float> keep = nullptr) {
  auto gS = c.slm + S_G;
  auto upS = c.slm + S_UP;
  LP<uint16_t> norm = reinterpret_cast<LP<uint16_t>>(c.slm + S_NORM);
  if (c.lid < LR) gS[c.lid] = bf(silu(down_in[c.lid] * 0.25f));
  bar(c);
  float gv[16];
#pragma unroll
  for (int i = 0; i < 16; ++i)
    gv[i] = gS[c.lane * 16 + i];
  float acc[16];
#pragma unroll
  for (int r = 0; r < 8; ++r) {
    float a = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      a = sycl::fma(bflo(wu[2 * r][i]), gv[2 * i], a);
      a = sycl::fma(bfhi(wu[2 * r][i]), gv[2 * i + 1], a);
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      a = sycl::fma(bflo(wu[2 * r + 1][i]), gv[8 + 2 * i], a);
      a = sycl::fma(bfhi(wu[2 * r + 1][i]), gv[8 + 2 * i + 1], a);
    }
    acc[r] = a;
    acc[8 + r] = 0.f;
  }
  const float rsum = rs16(c, acc);  // lane l < 8 holds row 8*sgid + l
  if (c.lane < 8) upS[c.sgid * 8 + c.lane] = sigm(bf(rsum));
  bar(c);
  if (c.lid < 64) {
    const int col = 64 * c.g + c.lid;
    float m = upS[c.lid] * bf2f(norm[col]);
    m += upS[64 + c.lid] * bf2f(norm[H + col]);
    m += upS[128 + c.lid] * bf2f(norm[2 * H + col]);
    m += upS[192 + c.lid] * bf2f(norm[3 * H + col]);
    const float mv = bf(m * 0.25f);
    mixed_out[col] = mv;
    if constexpr (KEEP) keep[c.lid] = mv;  // owned mixed2 cols for the router partial
  }
}

// in-kernel all-reduce of the WG's 64 owned columns (src[64] bf16-rounded floats in SLM)
// -> dst[64] = bf16(src + peer). region r in {0,1}.
// PF > 0: spare-lane L2 prefetch inside AR #1. After the
// WG's 32 payload work-items have issued their peer stores, the 480 work-items without a payload
// prefetch PF 64 B lines from pf into L2 while the payload lanes poll (compile-time constant ->
// uniform extra SLM barrier, capture safe).
#ifndef MLK_ARPF_LINES
#define MLK_ARPF_LINES 2048
#endif
template <int PF = 0>
inline void allreduce64(
    const Ctx& c,
    const Params& P,
    uint32_t tag,
    int region,
    LP<float> src,
    LP<float> dst,
    uint32_t code,
    const uint8_t* pf = nullptr) {
  const size_t base = static_cast<size_t>(region) * 1024 + c.g * 32;
  if (c.lid < 32) {
    const uint32_t v =
        static_cast<uint32_t>(bfbits(src[2 * c.lid])) | (static_cast<uint32_t>(bfbits(src[2 * c.lid + 1])) << 16);
    sys_u64(P.mb_peer[base + c.lid]).store(mb_word(v, tag));
  }
  if constexpr (PF > 0) {
    bar(c);  // every payload store is issued before the spare lanes start reading
    if (c.lid >= 32) {
      for (int l = c.lid - 32; l < PF; l += WGS - 32) {
        const auto gp =
            sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::yes>(
                pf + static_cast<size_t>(l) * 64);
        sycl::ext::oneapi::experimental::prefetch(
            gp, 64, sycl::ext::oneapi::experimental::properties{sycl::ext::oneapi::experimental::prefetch_hint_L2});
      }
    }
  }
  if (c.lid < 32) {
    uint64_t w = sys_u64(P.mb_own[base + c.lid]).load();
    uint32_t spins = 0;
    while (!mb_match(w, tag)) {
      if ((++spins & 255u) == 0) {
        if (dev_u32(*c.health).load() != 0) break;
        if (spins > SPIN_MAX) {
          dev_u32(*c.health).store(code);
          break;
        }
      }
      w = sys_u64(P.mb_own[base + c.lid]).load();
    }
    const uint32_t pv = mb_val(w);
    dst[2 * c.lid] = bf(src[2 * c.lid] + bflo(pv));
    dst[2 * c.lid + 1] = bf(src[2 * c.lid + 1] + bfhi(pv));
  }
  bar(c);
}

// NK = the five fp8 projection weights are physically [N][K] (K contiguous, SGLang's
// transposed views read in place); !NK = [K][N] (N contiguous, a contiguous logical tensor).
template <bool NK>
struct Kernel {
  Params P;
  sycl::local_accessor<float, 1> slm_acc;

  // 256 GRF per thread: 32 threads x 256 GRF fill one Xe core, so the 32 WGs land on 32 cores.
  auto get(sycl::ext::oneapi::experimental::properties_tag) const {
    return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>};
  }

  [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
    Ctx c{
        it,
        it.get_sub_group(),
        slm_acc.template get_multi_ptr<sycl::access::decorated::yes>().get(),
        static_cast<int>(it.get_group(0)),
        static_cast<int>(it.get_local_id(0)),
        0,
        0,
        reinterpret_cast<uint32_t*>(P.scr) + CTL_ARR,
        reinterpret_cast<uint32_t*>(P.scr) + CTL_HEALTH};
    c.sgid = static_cast<int>(c.sg.get_group_linear_id());
    c.lane = static_cast<int>(c.sg.get_local_linear_id());
    auto slm = c.slm;
    float* scr = P.scr;
    const int g = c.g, lid = c.lid, lane = c.lane, sgid = c.sgid;

    // ---- prologue: tag + health (one reader, broadcast)
    uint32_t tagcnt = 0, hl = 0;
    if (lid == 0) {
      tagcnt = dev_u32(reinterpret_cast<uint32_t*>(scr)[CTL_TAG]).load();
      hl = dev_u32(*c.health).load();
    }
    tagcnt = sycl::group_broadcast(it.get_group(), tagcnt, 0);
    hl = sycl::group_broadcast(it.get_group(), hl, 0);
    if (hl != 0) return;
    MLK_STAMP(0);
    const uint32_t tag = (tagcnt % 65535u) + 1u;
    const int slot = P.state_idx[0];

    u32x4 wreg[16];  // preloaded weights of the next GEMV stage
    hc_down_load(c, P.ahc_down, wreg);
    u32x4 hn0, hn1;
    uint32_t hinj;
    hc_norm_pre(c, P.ahc_norm, P.ahc_inj, hn0, hn1, hinj);

    // the 4 x 2048 stream state as the previous layer wrote it. WI lid normalizes elements
    // [16 lid, +16) (= stream lid/128, the hc_norm_down mapping) and, for lid < 256, keeps its
    // owned residual element (stream lid/64, column 64g + lid%64) for the E1 combine.
    const u32x4 hx0 = ld16(P.hidden + lid * 16);
    const u32x4 hx1 = ld16(P.hidden + lid * 16 + 8);
    const float h_own = lid < 256 ? bf2f(P.hidden[(lid >> 6) * H + 64 * g + (lid & 63)]) : 0.f;
    // GDN: WG g owns v-head vh = g/2, rows half = g%2 (64 of 128); k-head kh = g/4.
    // Channel list (idx): q 0..127, k 128..255, v 256..319 (own 64 rows), z 320..383.
    const int vh = g >> 1, half = g & 1, kh = g >> 2;
    int ch = 0;
    float cs0 = 0.f, cs1 = 0.f, cs2 = 0.f, cw0 = 0.f, cw1 = 0.f, cw2 = 0.f, cw3 = 0.f;
    if (lid < 320) {
      ch = lid < 128 ? kh * HD + lid
                     : (lid < 256 ? KDIM + kh * HD + (lid - 128) : 2 * KDIM + vh * HD + half * 64 + (lid - 256));
      const uint16_t* cs = P.conv_state + (static_cast<size_t>(slot) * CONVD + ch) * 3;
      cs0 = bf2f(cs[0]);
      cs1 = bf2f(cs[1]);
      cs2 = bf2f(cs[2]);
      const uint32_t t01 = *reinterpret_cast<const uint32_t*>(P.conv_w + ch * 4);
      const uint32_t t23 = *reinterpret_cast<const uint32_t*>(P.conv_w + ch * 4 + 2);
      cw0 = bflo(t01);
      cw1 = bfhi(t01);
      cw2 = bflo(t23);
      cw3 = bfhi(t23);
    }
    bar(c);

    // ================= A1: attn HC norm + DOWN + inject partials
    hc_norm_down(
        c,
        [&](int i) {  // element 16 lid + i of the streams (i compile-time after unroll)
          const uint32_t u = i < 8 ? hx0[(i & 7) >> 1] : hx1[(i & 7) >> 1];
          return (i & 1) ? bfhi(u) : bflo(u);
        },
        hn0,
        hn1,
        wreg,
        hinj,
        scr + OFF_DOWN1,
        scr + OFF_INJ1);
    MLK_STAMP(1);
    uint32_t tg = grid_arrive(c);
    hc_up_load(c, P.ahc_up, wreg);
    grid_wait(c, tg, 1);
    MLK_STAMP(2);

    // ================= A2: attn HC UP + mix -> mixed1
    hc_up_mix(c, scr + OFF_DOWN1, wreg, scr + OFF_MIX1);
    MLK_STAMP(3);
    tg = grid_arrive(c);
    // preload: in_proj K slab (first 16 rows), ssm state rows of v-head g
    const int bk0 = 64 * g;
    const int bidx = lid - 384;  // ba workers (lid >= 384)
    u32x4 bba;
    // [N][K]: SG s < 24 owns rows [256 s, +256) of the K slab; instruction t reads row
    // 256 s + 4 t + lane/4, bytes [bk0 + 16 (lane%4), +16): one full 64-B line per lane quad.
    // ba (lid >= 384): row (sgid - 24) * 4 + lane/4, same quarter.
    const uint8_t* qb =
        NK ? P.qkvz_w + static_cast<size_t>(256 * sgid + (lane >> 2)) * H + bk0 + (lane & 3) * 16 : P.qkvz_w;
    if constexpr (NK) {
      if (lid < 384) {
#pragma unroll
        for (int t = 0; t < 16; ++t)
          wreg[t] = ld16(qb + static_cast<size_t>(t) * 4 * H);
      } else {
        bba = ld16(P.ba_w + static_cast<size_t>((sgid - 24) * 4 + (lane >> 2)) * H + bk0 + (lane & 3) * 16);
      }
    } else {
      if (lid < 384) {
#pragma unroll
        for (int r = 0; r < 16; ++r)
          wreg[r] = ld16(P.qkvz_w + static_cast<size_t>(bk0 + r) * NQKVZ + lid * 16);
      } else {
        bba = ld16(P.ba_w + (bk0 + (bidx >> 1)) * 32 + (bidx & 1) * 16);
      }
    }
    float S[16];
    float* stp = P.ssm_state + (static_cast<size_t>(slot) * NVH + vh) * HD * HD + half * 64 * HD;
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      const float* rp = stp + (sgid * 2 + r) * HD + lane * 8;
      const f32x4 a = *reinterpret_cast<const f32x4*>(rp);
      const f32x4 b = *reinterpret_cast<const f32x4*>(rp + 4);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        S[r * 8 + i] = a[i];
        S[r * 8 + 4 + i] = b[i];
      }
    }
    grid_wait(c, tg, 2);
    MLK_STAMP(4);

    // ================= B: GDN in_proj K slab [64g, 64g+64) -> per-WG partials (all 6144 + 32 cols)
    float sxB;
    {
      auto xS = slm + S_X;
      sxB = load_quant2048(c, scr + OFF_MIX1, LP<float>(nullptr), xS);
      if constexpr (NK) {
        // [N][K] in_proj: lane quad = one row's 64-B K segment; group G of 4 instructions
        // -> rs4 -> lane holds row 256 sgid + 16 G + 4 (lane%4) + lane/4 (full K-slab dot).
        if (lid < 384) {
          float xk[16];
#pragma unroll
          for (int i = 0; i < 16; ++i)
            xk[i] = xS[bk0 + (lane & 3) * 16 + i];
          float* dst = scr + OFF_QP + g * NQKVZ + 256 * sgid + 4 * (lane & 3) + (lane >> 2);
#pragma unroll
          for (int G = 0; G < 4; ++G) {
            float p[4];
#pragma unroll
            for (int j = 0; j < 4; ++j)
              p[j] = dot16p(wreg[4 * G + j], xk);
            dst[16 * G] = rs4(c, p);
          }
#pragma unroll 4
          for (int G = 4; G < 16; ++G) {
            u32x4 v[4];
#pragma unroll
            for (int j = 0; j < 4; ++j)
              v[j] = ld16(qb + static_cast<size_t>(4 * G + j) * 4 * H);
            float p[4];
#pragma unroll
            for (int j = 0; j < 4; ++j)
              p[j] = dot16p(v[j], xk);
            dst[16 * G] = rs4(c, p);
          }
        } else {
          // ba: one row per lane quad, quad sum (all 4 lanes hold the row's K-slab dot)
          float a = dot16p(bba, xS + bk0 + (lane & 3) * 16);
          a += sycl::permute_group_by_xor(c.sg, a, 1);
          a += sycl::permute_group_by_xor(c.sg, a, 2);
          if ((lane & 3) == 0) scr[OFF_BAP + g * 32 + (sgid - 24) * 4 + (lane >> 2)] = a;
        }
      } else {
        if (lid < 384) {
          float acc[16];
#pragma unroll
          for (int i = 0; i < 16; ++i)
            acc[i] = 0.f;
#pragma unroll
          for (int r = 0; r < 16; ++r) {
            const float x = xS[bk0 + r];
            float w[16];
            dec16(wreg[r], w);
#pragma unroll
            for (int i = 0; i < 16; ++i)
              acc[i] = sycl::fma(x, w[i], acc[i]);
          }
#pragma unroll 16
          for (int r = 16; r < 64; ++r) {
            const u32x4 v = ld16(P.qkvz_w + static_cast<size_t>(bk0 + r) * NQKVZ + lid * 16);
            const float x = xS[bk0 + r];
            float w[16];
            dec16(v, w);
#pragma unroll
            for (int i = 0; i < 16; ++i)
              acc[i] = sycl::fma(x, w[i], acc[i]);
          }
          float* dst = scr + OFF_QP + g * NQKVZ + lid * 16;
#pragma unroll
          for (int i = 0; i < 4; ++i)
            *reinterpret_cast<f32x4*>(dst + 4 * i) = f32x4(acc[4 * i], acc[4 * i + 1], acc[4 * i + 2], acc[4 * i + 3]);
        } else {
          const float x = xS[bk0 + (bidx >> 1)];
          float w[16];
          dec16(bba, w);
          float acc[16];
#pragma unroll
          for (int i = 0; i < 16; ++i) {
            acc[i] = x * w[i];
            acc[i] += sycl::permute_group_by_xor(c.sg, acc[i], 2);
            acc[i] += sycl::permute_group_by_xor(c.sg, acc[i], 4);
            acc[i] += sycl::permute_group_by_xor(c.sg, acc[i], 8);
          }
          if (lane < 2) {
#pragma unroll
            for (int i = 0; i < 16; ++i)
              slm[S_PART + (sgid - 24) * 32 + lane * 16 + i] = acc[i];
          }
        }
        bar(c);
        if (lid < 32) {
          float a = 0.f;
#pragma unroll
          for (int j = 0; j < 8; ++j)
            a += slm[S_PART + j * 32 + lid];
          scr[OFF_BAP + g * 32 + lid] = a;
        }
      }
    }
    MLK_STAMP(5);
    tg = grid_arrive(c);
    // preload out_proj weights (64 owned cols, 16 rows per lane)
    // C constants: channel quad of this WI, its scales, gating params
    const int cquad0 = (lid >> 2) * 4;
    const int ccb = lid >= 384     ? 0
                    : cquad0 < 128 ? kh * HD + cquad0
                    : cquad0 < 256 ? KDIM + kh * HD + (cquad0 - 128)
                    : cquad0 < 320 ? 2 * KDIM + vh * HD + half * 64 + (cquad0 - 256)
                                   : CONVD + vh * HD + half * 64 + (cquad0 - 320);
    const f32x4 cqs = *reinterpret_cast<const f32x4*>(P.qkvz_s + ccb);
    const float cbs = P.ba_s[vh], cas = P.ba_s[NVH + vh];
    const float cdt = bf2f(P.dt_bias[vh]), calog = P.A_log[vh];
    grid_wait(c, tg, 3);
    MLK_STAMP(6);

    // ================= C: reduce own channels + conv1d update + l2norm + delta rule (all WGs, half a head each)
    {
      auto qS = slm + S_Q;
      auto kS = slm + S_K;
      auto vS = slm + S_V;
      auto red = slm + S_RED;
      auto chS = slm + S_PART;  // 384 reduced channels
      const float* qp = scr + OFF_QP;
      const float osc = 256.f * sxB;
      if (lid < 384) {
        const int gg = lid & 3;
        const int i0 = cquad0;
        const int cb = ccb;
        f32x4 t[8];
#pragma unroll
        for (int j = 0; j < 8; ++j)
          t[j] = *reinterpret_cast<const f32x4*>(qp + (gg * 8 + j) * NQKVZ + cb);
        f32x4 a = t[0];
#pragma unroll
        for (int j = 1; j < 8; ++j)
          a += t[j];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          float v = a[i];
          v += sycl::permute_group_by_xor(c.sg, v, 1);
          v += sycl::permute_group_by_xor(c.sg, v, 2);
          a[i] = v;
        }
        if (gg == 0) {
#pragma unroll
          for (int i = 0; i < 4; ++i)
            chS[i0 + i] = bf(a[i] * osc * cqs[i]);
        }
      } else if (sgid == 31) {
        // b (col vh) and a (col 16+vh): 32 partials over 16 lanes, fixed order
        const float tb = scr[OFF_BAP + lane * 32 + vh] + scr[OFF_BAP + (lane + 16) * 32 + vh];
        const float ta = scr[OFF_BAP + lane * 32 + NVH + vh] + scr[OFF_BAP + (lane + 16) * 32 + NVH + vh];
        const float sb = sg_sum(c, tb), sa = sg_sum(c, ta);
        if (lane == 0) {
          slm[S_MISC + 0] = bf(sb * osc * cbs);
          slm[S_MISC + 1] = bf(sa * osc * cas);
        }
      }
      bar(c);
      float y = 0.f;
      if (lid < 320) {
        const float x = chS[lid];
        float acc = cs0 * cw0;
        acc = sycl::fma(cs1, cw1, acc);
        acc = sycl::fma(cs2, cw2, acc);
        acc = sycl::fma(x, cw3, acc);
        y = bf(silu(acc));
        if (lid >= 256 || (g & 3) == 0) {
          uint16_t* cs = P.conv_state + (static_cast<size_t>(slot) * CONVD + ch) * 3;
          cs[0] = bfbits(cs1);
          cs[1] = bfbits(cs2);
          cs[2] = bfbits(x);
        }
        if (lid < 128)
          qS[lid] = y;
        else if (lid < 256)
          kS[lid - 128] = y;
        else
          vS[lid - 256] = y;
      } else if (lid < 384) {
        scr[OFF_Z + vh * HD + half * 64 + (lid - 320)] = chS[lid];
      }
      const float ssq = sg_sum(c, y * y);
      if (lane == 0) red[sgid] = ssq;
      bar(c);
      float qss = 0.f, kss = 0.f;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        qss += red[j];
        kss += red[8 + j];
      }
      const float qr = sycl::rsqrt(qss + EPS) * 0.08838834764831845f;
      const float kr = sycl::rsqrt(kss + EPS);
      const float beta = sigm(slm[S_MISC + 0]);
      const float xa = slm[S_MISC + 1] + cdt;
      const float sp = xa > 20.f ? xa : sycl::log1p(sycl::exp(xa));
      const float decay = sycl::exp(-sycl::exp(calog) * sp);
      float kv[8], qv[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        kv[i] = kS[lane * 8 + i] * kr;
        qv[i] = qS[lane * 8 + i] * qr;
      }
      float o2[2];
#pragma unroll
      for (int r = 0; r < 2; ++r) {
        const int dl = sgid * 2 + r;
        float ro = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i)
          ro = sycl::fma(S[r * 8 + i], kv[i], ro);
        ro = sg_sum(c, ro);
        const float delta = beta * (vS[dl] - decay * ro);
        float o = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const float sn = sycl::fma(delta, kv[i], decay * S[r * 8 + i]);
          S[r * 8 + i] = sn;
          o = sycl::fma(sn, qv[i], o);
        }
        o2[r] = sg_sum(c, o);
        float* rp = stp + dl * HD + lane * 8;
        *reinterpret_cast<f32x4*>(rp) = f32x4(S[r * 8 + 0], S[r * 8 + 1], S[r * 8 + 2], S[r * 8 + 3]);
        *reinterpret_cast<f32x4*>(rp + 4) = f32x4(S[r * 8 + 4], S[r * 8 + 5], S[r * 8 + 6], S[r * 8 + 7]);
      }
      if (lane < 2) scr[OFF_CORE + vh * HD + half * 64 + sgid * 2 + lane] = bf(lane == 0 ? o2[0] : o2[1]);
    }
    MLK_STAMP(7);
    tg = grid_arrive(c);
    if constexpr (NK) {
      // [N][K] out_proj: SG s owns rows 64g + 2s, +1 (full K = 2048 B each); instruction t
      // reads bytes [256 t + 16 lane, +16) of one row (256 contiguous bytes per SG message).
      const uint8_t* ob = P.out_w + static_cast<size_t>(64 * g + 2 * sgid) * H + lane * 16;
#pragma unroll
      for (int r = 0; r < 2; ++r)
#pragma unroll
        for (int t = 0; t < 8; ++t)
          wreg[r * 8 + t] = ld16(ob + r * H + t * 256);
    } else {
      gemv64_load<16, 128>(c, P.out_w, H, 64 * g, sgid, wreg);
    }
    const uint32_t dn01 = *reinterpret_cast<const uint32_t*>(P.norm_w + (lid * 4) % HD);
    const uint32_t dn23 = *reinterpret_cast<const uint32_t*>(P.norm_w + (lid * 4) % HD + 2);
    const float dos = lid < 64 ? P.out_s[64 * g + lid] : 0.f;
    grid_wait(c, tg, 4);
    MLK_STAMP(8);

    // ================= D: out_proj (64 owned cols, preloaded) + all-reduce #1
    auto attS = slm + S_ATT;
    {
      auto xS = slm + S_X;
      float sx;
      {
        // gated rmsnorm over each v head (32 WIs = 2 SGs per head), then per-token fp8 quant
        const f32x4 cv = *reinterpret_cast<const f32x4*>(scr + OFF_CORE + lid * 4);
        const f32x4 zv = *reinterpret_cast<const f32x4*>(scr + OFF_Z + lid * 4);
        const uint32_t n01 = dn01, n23 = dn23;
        float ss = cv[0] * cv[0];
        ss = sycl::fma(cv[1], cv[1], ss);
        ss = sycl::fma(cv[2], cv[2], ss);
        ss = sycl::fma(cv[3], cv[3], ss);
        ss = sg_sum(c, ss);
        auto red = slm + S_RED;
        if (lane == 0) red[sgid] = ss;
        bar(c);
        const float tot = red[sgid & ~1] + red[sgid | 1];
        const float rs = sycl::rsqrt(tot * (1.f / HD) + EPS);
        const float nw[4] = {bflo(n01), bfhi(n01), bflo(n23), bfhi(n23)};
        float gv[4];
        float am = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          gv[i] = bf((cv[i] * rs * nw[i]) * sigm(zv[i]));
          am = sycl::fmax(am, sycl::fabs(gv[i]));
        }
        am = wg_max(c, am);
        sx = sycl::fmax(am, 1e-10f) / FP8MAX;  // per_token_group_quant_fp8
        const float isx = 1.f / sx;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          float q = gv[i] * isx;
          q = sycl::fmin(sycl::fmax(q, -FP8MAX), FP8MAX);
          xS[lid * 4 + i] = to_e4m3(q);
        }
        bar(c);
      }
      auto part = slm + S_PART;
      if constexpr (NK) {
        float a0 = 0.f, a1 = 0.f;
#pragma unroll
        for (int t = 0; t < 8; ++t) {
          auto xx = xS + t * 256 + lane * 16;
          a0 += dot16p(wreg[t], xx);
          a1 += dot16p(wreg[8 + t], xx);
        }
        a0 = sg_sum(c, a0);
        a1 = sg_sum(c, a1);
        if (lane == 0) {
          part[2 * sgid] = a0;
          part[2 * sgid + 1] = a1;
        }
      } else {
        gemv64_pre<16, 128>(c, wreg, xS, sgid, part);
      }
      bar(c);
      auto pS = slm + S_G;
      if (lid < 64) {
        float a = 0.f;
        if constexpr (NK) {
          a = part[lid];
        } else {
#pragma unroll 8
          for (int j = 0; j < 32; ++j)
            a += part[j * 64 + lid];
        }
        const int n = 64 * g + lid;
        (void)n;
        pS[lid] = bf(a * 256.f * sx * dos);
      }
      bar(c);
      MLK_STAMP(9);
      // this WG's mlp-HC DOWN rows [8g, 8g+8) (8 x 16 KB, read by hc_down_load after the E1 hand-off)
      allreduce64<MLK_ARPF_LINES>(
          c, P, tag, 0, pS, attS, 101, reinterpret_cast<const uint8_t*>(P.mhc_down + static_cast<size_t>(8 * g) * HH));
      MLK_STAMP(10);
    }

    // ================= E1: attn HC combine (owned cols) -> res1
    auto res1S = slm + S_RES1;
    if (lid < 256) {
      const int s = lid >> 6, cc = lid & 63;
      const int col = 64 * g + cc;
      float lg = 0.f;
#pragma unroll 8
      for (int j = 0; j < NWG; ++j)
        lg += scr[OFF_INJ1 + j * 4 + s];
      const float gate = 2.f * sigm(bf(lg) * 0.25f);
      const float r = bf(h_own + attS[cc] * gate);  // stream s, column col of in.hidden_states
      res1S[lid] = r;
      scr[OFF_RES1 + s * H + col] = r;
    }
    MLK_STAMP(11);
    tg = grid_arrive(c);
    hc_down_load(c, P.mhc_down, wreg);
    hc_norm_pre(c, P.mhc_norm, P.mhc_inj, hn0, hn1, hinj);
    if (MLK_UPPF & 1) hc_up_l2pf(c, P.mhc_up);  // DRAM idle through E1/E2 (DOWN is in L2 from AR #1)
    grid_wait(c, tg, 5);
    MLK_STAMP(12);

    // ================= E2: mlp HC norm + DOWN + inject partials
    hc_norm_down(
        c, [&](int i) { return scr[OFF_RES1 + lid * 16 + i]; }, hn0, hn1, wreg, hinj, scr + OFF_DOWN2, scr + OFF_INJ2);
    MLK_STAMP(13);
    tg = grid_arrive(c);
    hc_up_load(c, P.mhc_up, wreg);
    // router slab for the E3 partial: expert lid/2, cols [64g + 32*(lid&1), +32)
    u32x4 rreg[4];
    {
      const uint16_t* wr = P.gate_w + static_cast<size_t>(lid >> 1) * H + 64 * g + (lid & 1) * 32;
#pragma unroll
      for (int t = 0; t < 4; ++t)
        rreg[t] = ld16(wr + t * 8);
    }
    grid_wait(c, tg, 6);
    MLK_STAMP(14);

    // ================= E3: mlp HC UP + mix -> mixed2
    hc_up_mix<true>(c, scr + OFF_DOWN2, wreg, scr + OFF_MIX2, slm + S_ATT);
    bar(c);
    {
      // router partial over the owned 64 mixed2 columns, all 256 experts (fixed order)
      LP<float> mS = slm + S_ATT + (lid & 1) * 32;
      float a = 0.f;
#pragma unroll
      for (int t = 0; t < 4; ++t) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          a = sycl::fma(bflo(rreg[t][i]), mS[t * 8 + 2 * i], a);
          a = sycl::fma(bfhi(rreg[t][i]), mS[t * 8 + 2 * i + 1], a);
        }
      }
      a += sycl::permute_group_by_xor(c.sg, a, 1);
      if ((lid & 1) == 0) scr[OFF_RPART + g * 256 + (lid >> 1)] = a;
    }
    MLK_STAMP(15);
    tg = grid_arrive(c);
    // preload F: shared gate_up K slab [64g, +64), one 16-column block per SG (cols 16*sgid;
    // gate 0..255, up 256..511). WG0's SG0 runs the top-8, so its block (slab 0, cols 0..15) is
    // computed by WG1's SG2 (extra registers wreg[4..7]). The router runs in E3.
    if constexpr (NK) {
      // [N][K] shared gate_up: SG s owns rows [16 s, +16) of the K slab [64g, +64); instruction
      // t reads row 16 s + 4 t + lane/4, bytes [64g + 16 (lane%4), +16). WG1 SG2: rows 0..15, slab 0.
      const uint8_t* sb = P.sgu_w + static_cast<size_t>(16 * sgid + (lane >> 2)) * H + 64 * g + (lane & 3) * 16;
#pragma unroll
      for (int t = 0; t < 4; ++t)
        wreg[t] = ld16(sb + static_cast<size_t>(t) * 4 * H);
      if (g == 1 && sgid == 2) {
        const uint8_t* sb0 = P.sgu_w + static_cast<size_t>(lane >> 2) * H + (lane & 3) * 16;
#pragma unroll
        for (int t = 0; t < 4; ++t)
          wreg[4 + t] = ld16(sb0 + static_cast<size_t>(t) * 4 * H);
      }
    } else {
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        const uint8_t* rp = P.sgu_w + static_cast<size_t>(64 * g + lane * 4 + r) * 512;
        wreg[r] = ld16(rp + sgid * 16);
      }
      if (g == 1 && sgid == 2) {
#pragma unroll
        for (int r = 0; r < 4; ++r)
          wreg[4 + r] = ld16(P.sgu_w + static_cast<size_t>(lane * 4 + r) * 512);
      }
    }
    const uint32_t sgw0 = *reinterpret_cast<const uint32_t*>(P.sg_w + lid * 4);
    const uint32_t sgw1 = *reinterpret_cast<const uint32_t*>(P.sg_w + lid * 4 + 2);
    grid_wait(c, tg, 7);
    MLK_STAMP(16);

    // ================= F: ordered MoE release. WG0: fixed-order router partial sum + top-8 ->
    // self-tagged route words; all WGs: FFN row pack/quant + shared gate_up K-slab (SG >= 16);
    // WG != 0 poll the route words (no grid sync), then routed gate_up (slot g/4, quarter g%4).
    auto xS = slm + S_X;      // mixed2 (bf16 values), kept through F2
    auto xq2 = slm + S_NORM;  // quantized mixed2
    auto top = slm + S_TOP;
    float shg = 0.f;
    float sxF = 0.f;
    const uint32_t rtag = (tagcnt + 1u) & 0xFFFFFFu;  // route-word tag of this launch (device epoch)
    uint32_t* route = reinterpret_cast<uint32_t*>(scr) + CTL_ROUTE;
    {
      if (g <= 1 && lid < 256) {  // WG0 (route) and WG1 (route weights) sum the partials identically
        float a = 0.f;
#pragma unroll 8
        for (int j = 0; j < NWG; ++j)
          a += scr[OFF_RPART + j * 256 + lid];
        slm[S_PART + lid] = bf(a);
      }
      const float sx = load_quant2048(c, scr + OFF_MIX2, xS, xq2);  // its bars order the S_PART writes
      sxF = sx;
      float shp;
      {
        const uint32_t w0 = sgw0, w1 = sgw1;
        float a = bflo(w0) * xS[lid * 4];
        a = sycl::fma(bfhi(w0), xS[lid * 4 + 1], a);
        a = sycl::fma(bflo(w1), xS[lid * 4 + 2], a);
        a = sycl::fma(bfhi(w1), xS[lid * 4 + 3], a);
        shp = a;
      }
      if (g == 0 && sgid == 0) {
        // select the top-8 directly on the bf16 logits (tie order: higher value first, equal -> lower
        // expert index; softmax is monotonic, so the set and order equal those of top-8 over the
        // probabilities), publish, and only then compute the softmax + renormalized weights.
        // order-preserving 32-bit keys: the logits are bf16 values (low 16 fp32 bits zero), so the low
        // 8 bits can carry 255 - expert without losing order; max key = largest logit, ties -> lower
        // expert index. +-0 are merged as a float compare does.
        uint32_t keys[16];
#pragma unroll
        for (int i = 0; i < 16; ++i) {
          const float x = slm[S_PART + lane + 16 * i];
          const uint32_t bits = sycl::bit_cast<uint32_t>(x == 0.f ? 0.f : x);
          const uint32_t ord = bits ^ ((bits >> 31) ? 0xFFFFFFFFu : 0x80000000u);
          keys[i] = (ord & 0xFFFFFF00u) | static_cast<uint32_t>(255 - (lane + 16 * i));
        }
        int isel = 0;
#pragma unroll
        for (int k = 0; k < TOPK; ++k) {
          uint32_t m0 = sycl::max(sycl::max(keys[0], keys[1]), sycl::max(keys[2], keys[3]));
          uint32_t m1 = sycl::max(sycl::max(keys[4], keys[5]), sycl::max(keys[6], keys[7]));
          uint32_t m2 = sycl::max(sycl::max(keys[8], keys[9]), sycl::max(keys[10], keys[11]));
          uint32_t m3 = sycl::max(sycl::max(keys[12], keys[13]), sycl::max(keys[14], keys[15]));
          uint32_t key = sycl::max(sycl::max(m0, m1), sycl::max(m2, m3));
          key = sycl::reduce_over_group(c.sg, key, sycl::maximum<uint32_t>());
#pragma unroll
          for (int i = 0; i < 16; ++i)
            keys[i] = keys[i] == key ? 0u : keys[i];
          if (lane == k) isel = 255 - static_cast<int>(key & 255u);
        }
        if (lane < TOPK) {
          // publish first: the id itself carries the tag (single producer, no flag/fence needed)
          dev_u32(route[lane]).store((rtag << 8) | static_cast<uint32_t>(isel & 255));
          top[lane] = sycl::bit_cast<float>(isel);
        }
      } else {
        if constexpr (NK) {
          // [N][K]: 4 instructions x (4 rows per lane quad) -> rs4 -> lane holds the K-slab dot
          // of row 16 sgid + 4 (lane%4) + lane/4 (the same 16 rows as the [K][N] block of this SG)
          {
            float xk[16];
#pragma unroll
            for (int i = 0; i < 16; ++i)
              xk[i] = xq2[64 * g + (lane & 3) * 16 + i];
            float p[4];
#pragma unroll
            for (int t = 0; t < 4; ++t)
              p[t] = dot16p(wreg[t], xk);
            scr[OFF_SHP + g * 512 + 16 * sgid + 4 * (lane & 3) + (lane >> 2)] = rs4(c, p);
          }
          if (g == 1 && sgid == 2) {
            float xk[16];
#pragma unroll
            for (int i = 0; i < 16; ++i)
              xk[i] = xq2[(lane & 3) * 16 + i];
            float p[4];
#pragma unroll
            for (int t = 0; t < 4; ++t)
              p[t] = dot16p(wreg[4 + t], xk);
            scr[OFF_SHP + 4 * (lane & 3) + (lane >> 2)] = rs4(c, p);
          }
        } else {
          // shared gate_up: one 16-column block of this WG's K slab per SG (fixed order rs16)
          {
            float acc0[16];
#pragma unroll
            for (int i = 0; i < 16; ++i)
              acc0[i] = 0.f;
#pragma unroll
            for (int r = 0; r < 4; ++r) {
              const float x = xq2[64 * g + lane * 4 + r];
              float ww[16];
              dec16(wreg[r], ww);
#pragma unroll
              for (int i = 0; i < 16; ++i)
                acc0[i] = sycl::fma(x, ww[i], acc0[i]);
            }
            const float v0 = rs16(c, acc0);
            scr[OFF_SHP + g * 512 + sgid * 16 + lane] = v0;
          }
          if (g == 1 && sgid == 2) {
            // WG0's SG0 block (slab 0, cols 0..15), same math and order
            float acc0[16];
#pragma unroll
            for (int i = 0; i < 16; ++i)
              acc0[i] = 0.f;
#pragma unroll
            for (int r = 0; r < 4; ++r) {
              const float x = xq2[lane * 4 + r];
              float ww[16];
              dec16(wreg[4 + r], ww);
#pragma unroll
              for (int i = 0; i < 16; ++i)
                acc0[i] = sycl::fma(x, ww[i], acc0[i]);
            }
            const float v0 = rs16(c, acc0);
            scr[OFF_SHP + lane] = v0;
          }
        }
        if (g == 1 && sgid == 1) {
          // softmax over all 256 logits (WG1 computes the route weights)
          float v[16];
#pragma unroll
          for (int i = 0; i < 16; ++i)
            v[i] = slm[S_PART + lane + 16 * i];
          float m = v[0];
#pragma unroll
          for (int i = 1; i < 16; ++i)
            m = sycl::fmax(m, v[i]);
          m = sycl::reduce_over_group(c.sg, m, sycl::maximum<float>());
          float e[16];
          float se = 0.f;
#pragma unroll
          for (int i = 0; i < 16; ++i) {
            e[i] = sycl::exp(v[i] - m);
            se += e[i];
          }
          se = sg_sum(c, se);
          const float inv = 1.f / se;
#pragma unroll
          for (int i = 0; i < 16; ++i)
            slm[S_PART + 256 + lane + 16 * i] = e[i] * inv;
        }
      }
      shg = sigm(wg_sum(c, shp));
      MLK_STAMP(17);
      if (g != 0 && sgid == 0) {
        // route wait (code 120): one SG, L1-uncached polls of the 8 route words, bounded
        uint32_t w = 0, spins = 0;
        while (true) {
          w = lane < TOPK ? uc_poll(route + lane) : (rtag << 8);
          if (sycl::all_of_group(c.sg, (w >> 8) == rtag)) break;
          if ((++spins & 255u) == 0) {
            if (uc_poll(c.health) != 0) break;
            if (spins > SPIN_MAX) {
              if (lane == 0) dev_u32(*c.health).store(120u);
              break;
            }
          }
        }
        if (lane < TOPK)
          top[lane] = sycl::bit_cast<float>(static_cast<int>(w & 255u));  // masked: always a valid expert
      }
      bar(c);
      if (g == 1 && lid < TOPK) {
        // renormalized route weights (probabilities of the selected experts summed in
        // slot order 0..7); written before the F2 -> F3 grid sync, read by every WG after it
        LP<float> eS = slm + S_PART + 256;
        float wsum = 0.f;
#pragma unroll
        for (int k = 0; k < TOPK; ++k)
          wsum += eS[sycl::bit_cast<int>(top[k])];
        scr[OFF_RW + lid] = eS[sycl::bit_cast<int>(top[lid])] / wsum;
      }
    }
    MLK_STAMP(18);
    {
      const int e = g >> 2, qq = g & 3;
      const int id = sycl::bit_cast<int>(top[e]);
      const float s13 = P.w13_s[id] * 256.f;
      const int j0 = 64 * qq + 2 * sgid;
      const uint8_t* we = P.w13 + static_cast<size_t>(id) * 512 * H;
      const uint8_t* r0 = we + static_cast<size_t>(j0) * H + lane * 16;
      const uint8_t* r1 = r0 + H;
      const uint8_t* r2 = we + static_cast<size_t>(EI + j0) * H + lane * 16;
      const uint8_t* r3 = r2 + H;
      float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
#pragma unroll 4
      for (int t = 0; t < 8; ++t) {
        const u32x4 v0 = ld16(r0 + t * 256);
        const u32x4 v1 = ld16(r1 + t * 256);
        const u32x4 v2 = ld16(r2 + t * 256);
        const u32x4 v3 = ld16(r3 + t * 256);
        auto xx = xS + t * 256 + lane * 16;
        float w[16];
        dec16(v0, w);
#pragma unroll
        for (int i = 0; i < 16; ++i)
          a0 = sycl::fma(w[i], xx[i], a0);
        dec16(v1, w);
#pragma unroll
        for (int i = 0; i < 16; ++i)
          a1 = sycl::fma(w[i], xx[i], a1);
        dec16(v2, w);
#pragma unroll
        for (int i = 0; i < 16; ++i)
          a2 = sycl::fma(w[i], xx[i], a2);
        dec16(v3, w);
#pragma unroll
        for (int i = 0; i < 16; ++i)
          a3 = sycl::fma(w[i], xx[i], a3);
      }
      a0 = sg_sum(c, a0);
      a1 = sg_sum(c, a1);
      a2 = sg_sum(c, a2);
      a3 = sg_sum(c, a3);
      if (lane == 0) {
        const float g0 = bf(a0 * s13), g1 = bf(a1 * s13), u0 = bf(a2 * s13), u1 = bf(a3 * s13);
        scr[OFF_ACT + e * EI + j0] = bf(silu(g0) * u0);
        scr[OFF_ACT + e * EI + j0 + 1] = bf(silu(g1) * u1);
      }
    }
    MLK_STAMP(19);
    tg = grid_arrive(c);
    // preload F3: routed down rows (expert slot sgid/4, 16 rows) + shared down (2 rows per lane)
    const int fe = sgid >> 2;
    const int fid = sycl::bit_cast<int>(top[fe]);
    {
      const int n0 = 64 * g + (sgid & 3) * 16;
      const uint8_t* wb = P.w2 + (static_cast<size_t>(fid) * H + n0) * EI + lane * 16;
#pragma unroll
      for (int r = 0; r < 16; ++r)
        wreg[r] = ld16(wb + r * EI);
    }
    u32x4 sdw[2];
    if constexpr (NK) {
      // [N][K] shared down: SG s owns rows 64g + 2s, +1 (K = 256 B each), lane = 16 B of K
      const uint8_t* db = P.sd_w + static_cast<size_t>(64 * g + 2 * sgid) * SI + lane * 16;
      sdw[0] = ld16(db);
      sdw[1] = ld16(db + SI);
    } else {
      gemv64_load<2, 128>(c, P.sd_w, H, 64 * g, sgid, sdw);
    }
    const f32x4 fsgus = *reinterpret_cast<const f32x4*>(P.sgu_s + (lid >> 2) * 4);
    const float fw2s = P.w2_s[fid];
    const float fsds = lid < 64 ? P.sd_s[64 * g + lid] : 0.f;
    grid_wait(c, tg, 9);
    if (lid < TOPK) top[8 + lid] = scr[OFF_RW + lid];  // route weights, written by WG1 before this sync
    MLK_STAMP(20);

    // ================= F3: shared down + routed down (owned 64 cols) + combine + all-reduce #2 + ffn combine
    {
      auto actS = slm + S_NORM;  // 8 x 256 routed acts
      auto shq = slm + S_X;      // 256 quantized shared act
      auto shA = slm + S_G;      // 256 shared act
      auto part = slm + S_PART;
      auto oS = slm + S_O;
      *reinterpret_cast<LP<f32x4>>(actS + lid * 4) = *reinterpret_cast<const f32x4*>(scr + OFF_ACT + lid * 4);
      auto shSU = slm + S_NORM + 2048;  // 512 shared gate_up outputs
      {
        const int quad = lid >> 2, gg = lid & 3;
        f32x4 t[8];
#pragma unroll
        for (int j = 0; j < 8; ++j)
          t[j] = *reinterpret_cast<const f32x4*>(scr + OFF_SHP + (gg * 8 + j) * 512 + quad * 4);
        f32x4 a = t[0];
#pragma unroll
        for (int j = 1; j < 8; ++j)
          a += t[j];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          float v = a[i];
          v += sycl::permute_group_by_xor(c.sg, v, 1);
          v += sycl::permute_group_by_xor(c.sg, v, 2);
          a[i] = v;
        }
        if (gg == 0) {
#pragma unroll
          for (int i = 0; i < 4; ++i)
            shSU[quad * 4 + i] = bf(a[i] * 256.f * sxF * fsgus[i]);
        }
      }
      bar(c);
      float am = 0.f;
      if (lid < SI) {
        const float a = bf(silu(shSU[lid]) * shSU[SI + lid]);
        shA[lid] = a;
        am = sycl::fabs(a);
      }
      am = wg_max(c, am);
      const float sxs = sycl::fmax(am, 1e-10f) / FP8MAX;  // per_token_group_quant_fp8
      const float isxs = 1.f / sxs;
      if (lid < SI) {
        float q = shA[lid] * isxs;
        q = sycl::fmin(sycl::fmax(q, -FP8MAX), FP8MAX);
        shq[lid] = to_e4m3(q);
      }
      {
        float av[16];
#pragma unroll
        for (int i = 0; i < 16; ++i)
          av[i] = actS[fe * EI + lane * 16 + i];
        float vals[16];
#pragma unroll
        for (int r = 0; r < 16; ++r) {
          float w[16];
          dec16(wreg[r], w);
          float a = 0.f;
#pragma unroll
          for (int i = 0; i < 16; ++i)
            a = sycl::fma(w[i], av[i], a);
          vals[r] = a;
        }
        const float r = rs16(c, vals);
        oS[fe * 64 + (sgid & 3) * 16 + lane] = bf(r * 256.f * fw2s);
      }
      bar(c);
      if constexpr (NK) {
        auto xx = shq + lane * 16;
        float a0 = dot16p(sdw[0], xx), a1 = dot16p(sdw[1], xx);
        a0 = sg_sum(c, a0);
        a1 = sg_sum(c, a1);
        if (lane == 0) {
          part[2 * sgid] = a0;
          part[2 * sgid + 1] = a1;
        }
      } else {
        gemv64_pre<2, 128>(c, sdw, shq, sgid, part);
      }
      bar(c);
      auto moeP = slm + S_UP;
      if (lid < 64) {
        float a = 0.f;
        if constexpr (NK) {
          a = part[lid];
        } else {
#pragma unroll 8
          for (int j = 0; j < 32; ++j)
            a += part[j * 64 + lid];
        }
        const int n = 64 * g + lid;
        (void)n;
        const float sh = bf(a * 256.f * sxs * fsds);
        float r = 0.f;
#pragma unroll
        for (int k = 0; k < TOPK; ++k)
          r = sycl::fma(top[8 + k], oS[k * 64 + lid], r);
        r = bf(r);
        moeP[lid] = bf(r + shg * sh);
      }
      bar(c);
      auto moeS = slm + S_CORE;
      MLK_STAMP(21);
      allreduce64(c, P, tag, 1, moeP, moeS, 102);
      MLK_STAMP(22);
      if (lid < 256) {
        const int s = lid >> 6, cc = lid & 63;
        const int col = 64 * g + cc;
        float lg = 0.f;
#pragma unroll 8
        for (int j = 0; j < NWG; ++j)
          lg += scr[OFF_INJ2 + j * 4 + s];
        const float gate = 2.f * sigm(bf(lg) * 0.25f);
        const uint16_t o = bfbits(res1S[lid] + moeS[cc] * gate);
        P.out[s * H + col] = o;
        P.res_after[s * H + col] = o;
      }
    }
    MLK_STAMP(23);
    // WG 0 advances the tag counter (every WG read it before the first hand-off)
    if (g == 0 && lid == 0) dev_u32(reinterpret_cast<uint32_t*>(scr)[CTL_TAG]).store(tagcnt + 1u);
  }
};

// ============================================================================
// per-instance host entry (one Instance per decoder layer per rank)
// ============================================================================
// An Instance owns everything a launch reads or advances besides the layer's tensors:
//   scr     f32[SCRATCH_FLOATS] device scratch, ZEROED ONCE at creation, never again: control
//           words (arrival counter, launch/tag counter, sticky health, route words), hand-off
//           buffers. The tag counter is advanced by the kernel itself (capture-safe).
//   mb_own  this rank's mailbox (MAILBOX_BYTES, zeroed once), mb_peer = the peer's (IPC mapping).
//   w_nk    the layout the five fp8 projection weights are bound with (true = [N][K], i.e. the
//           SGLang transposed views read in place; false = [K][N] contiguous).
// Instances share nothing: two layers' launches never touch each other's counters or mailboxes.
struct Instance {
  float* scr = nullptr;
  uint64_t* mb_own = nullptr;
  uint64_t* mb_peer = nullptr;
  bool w_nk = true;
};
constexpr size_t MAILBOX_BYTES = sizeof(uint64_t) * 2 * 1024;
inline size_t scratch_floats() {
  return SCRATCH_FLOATS;
}

// d: the 34 inputs in mlk_api.h order, then out, res_after (== d[I_RESID] in place),
// conv_state (== d[I_CONV_STATE]), ssm_state (== d[I_SSM_STATE]). One kernel enqueue, no wait.
inline void launch(sycl::queue& q, const Instance& inst, void* const* d) {
  Params P;
  P.dt_bias = static_cast<const uint16_t*>(d[I_DT_BIAS]);
  P.A_log = static_cast<const float*>(d[I_A_LOG]);
  P.conv_w = static_cast<const uint16_t*>(d[I_CONV_W]);
  P.qkvz_w = static_cast<const uint8_t*>(d[I_QKVZ_W]);
  P.qkvz_s = static_cast<const float*>(d[I_QKVZ_S]);
  P.ba_w = static_cast<const uint8_t*>(d[I_BA_W]);
  P.ba_s = static_cast<const float*>(d[I_BA_S]);
  P.norm_w = static_cast<const uint16_t*>(d[I_NORM_W]);
  P.out_w = static_cast<const uint8_t*>(d[I_OUT_W]);
  P.out_s = static_cast<const float*>(d[I_OUT_S]);
  P.w13 = static_cast<const uint8_t*>(d[I_W13]);
  P.w2 = static_cast<const uint8_t*>(d[I_W2]);
  P.w13_s = static_cast<const float*>(d[I_W13_S]);
  P.w2_s = static_cast<const float*>(d[I_W2_S]);
  P.gate_w = static_cast<const uint16_t*>(d[I_GATE_W]);
  P.sgu_w = static_cast<const uint8_t*>(d[I_SGU_W]);
  P.sgu_s = static_cast<const float*>(d[I_SGU_S]);
  P.sd_w = static_cast<const uint8_t*>(d[I_SD_W]);
  P.sd_s = static_cast<const float*>(d[I_SD_S]);
  P.sg_w = static_cast<const uint16_t*>(d[I_SG_W]);
  P.ahc_norm = static_cast<const uint16_t*>(d[I_AHC_NORM]);
  P.ahc_down = static_cast<const uint16_t*>(d[I_AHC_DOWN]);
  P.ahc_up = static_cast<const uint16_t*>(d[I_AHC_UP]);
  P.ahc_inj = static_cast<const uint16_t*>(d[I_AHC_INJ]);
  P.mhc_norm = static_cast<const uint16_t*>(d[I_MHC_NORM]);
  P.mhc_down = static_cast<const uint16_t*>(d[I_MHC_DOWN]);
  P.mhc_up = static_cast<const uint16_t*>(d[I_MHC_UP]);
  P.mhc_inj = static_cast<const uint16_t*>(d[I_MHC_INJ]);
  P.hidden = static_cast<const uint16_t*>(d[I_HIDDEN]);
  constexpr int NI = I_STATE_IDX + 1;  // 34 inputs
  P.out = static_cast<uint16_t*>(d[NI + 0]);
  P.res_after = static_cast<uint16_t*>(d[NI + 1]);   // in place of state.residual
  P.conv_state = static_cast<uint16_t*>(d[NI + 2]);  // in place of cache.conv_state
  P.ssm_state = static_cast<float*>(d[NI + 3]);      // in place of cache.ssm_state
  P.state_idx = static_cast<const int32_t*>(d[I_STATE_IDX]);
  P.scr = inst.scr;
  P.mb_own = inst.mb_own;
  P.mb_peer = inst.mb_peer;
  if (inst.w_nk) {
    q.submit([&](sycl::handler& h) {
      sycl::local_accessor<float, 1> slm(sycl::range<1>(SLM_FLOATS), h);
      h.parallel_for(sycl::nd_range<1>(NWG * WGS, WGS), Kernel<true>{P, slm});
    });
  } else {
    q.submit([&](sycl::handler& h) {
      sycl::local_accessor<float, 1> slm(sycl::range<1>(SLM_FLOATS), h);
      h.parallel_for(sycl::nd_range<1>(NWG * WGS, WGS), Kernel<false>{P, slm});
    });
  }
}

}  // namespace mlk

// ============================================================================
// C API, see mlk_api.h
// ============================================================================
#include "mlk_api.h"

extern "C" {

MLK_API int mlk_linear_decode_num_inputs(void) {
  return mlk::I_STATE_IDX + 1;
}  // 34
MLK_API long long mlk_linear_decode_scratch_floats(void) {
  return (long long)mlk::scratch_floats();
}
MLK_API long long mlk_linear_decode_mailbox_bytes(void) {
  return (long long)mlk::MAILBOX_BYTES;
}
MLK_API int mlk_linear_decode_health_word_index(void) {
  return mlk::CTL_HEALTH;
}

MLK_API int mlk_linear_decode_run(
    void* queue,
    void* const* d,
    void* out,
    void* res_after,
    float* scratch,
    uint64_t* mb_own,
    uint64_t* mb_peer,
    int w_nk) {
  if (!queue || !d || !out || !res_after || !scratch || !mb_own || !mb_peer) return 1;
  sycl::queue& q = *static_cast<sycl::queue*>(queue);
  constexpr int NI = mlk::I_STATE_IDX + 1;
  void* dd[NI + 4];
  for (int i = 0; i < NI; ++i)
    dd[i] = d[i];
  dd[NI + 0] = out;
  dd[NI + 1] = res_after;             // == d[I_RESID] when the caller writes in place
  dd[NI + 2] = d[mlk::I_CONV_STATE];  // in place
  dd[NI + 3] = d[mlk::I_SSM_STATE];   // in place
  mlk::Instance inst;
  inst.scr = scratch;
  inst.mb_own = mb_own;
  inst.mb_peer = mb_peer;
  inst.w_nk = w_nk != 0;
  mlk::launch(q, inst, dd);
  return 0;
}

}  // extern "C"
