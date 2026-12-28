// SPDX-License-Identifier: Apache-2.0
// ============================================================================
// decoder_layer_linear_decode -- multi-row decode kernel (namespace mlkr) of a Qwen4-Exp
// linear-attention decoder layer at TP2, with the plain C entry points declared in
// mlkr_linear_api.h at the end (per-instance state owned by the caller, rows per call).
// Each kernel requests 256 GRF (grf_size property); the build is the bmg AOT one.
// ============================================================================
// Resident mono kernel: ONE kernel per rank per call for a whole Qwen4-Exp linear-attention
// decoder layer at decode with R rows (R <= 8 is a run-time value passed at launch; every
// per-row structure is sized for 8 rows).
// Structure: resident 32 WG x 512 WI doubleGRF grid, monotonic arrival counter hand-offs
// (target = (prev|31)+1), next-stage weight preload after signal / before wait, an ordered
// single-producer MoE route release, push-only in-kernel TP2 all-reduces with tagged 64-bit
// words, fixed bf16 rounding points in every stage, per-instance scratch + mailbox,
// device-side counters (capture safe), bounded waits + sticky health.
// Row handling:
//  (1) every projection is DPAS with the rows as the A matrix padded to 8 (dpas repeat 8),
//      weights as B read IN PLACE from the production [N][K] storage by 2D transposed u32
//      block loads (16 rows x 32 B per message = DPAS-B layout). fp8 E4M3 weights ->
//      fp16 x 2^-8 by bit ops (exact) with even/odd-K DPAS pairs; per-token-quantized
//      activations are E4M3 values (exact in fp16) -> dpas.hf.hf; bf16 weights (HC, router)
//      -> dpas.bf.bf. (The IGC builtins / vISA dpas used here are what the sycl-tla Xe
//      2D-block + DPAS atoms lower to; using them directly avoids a sycl-tla dependency.)
//  (2) MoE over the UNION of the R rows' top-8: WG0 sums router partials, one SG per row
//      runs top-8 + softmax-renorm, builds the ascending union list and the [row][union]
//      route-weight matrix, then releases tagged route words. gate_up tasks (union expert,
//      1/8 of the columns) dealt round-robin to the WGs stream each expert slab ONCE for all
//      rows; the route weight is folded into the down-projection A operand (0 for rows not
//      routed to that expert); down split by output columns (64 per WG), fixed order.
//  (3) GDN stage C: all R rows concurrently, barrier-free. WG g owns (v-head g/2, half g%2);
//      SG s owns row s/4 and v rows 16*(s%4)+lane of the half; each LANE holds one v row's full 128-k
//      fp32 state in registers (16 transposed 2D block loads issued after the B arrive, before the
//      B -> C wait = preload-after-signal). One prologue phase (conv1d + silu for every row, q/k sums
//      of squares, beta / decay per row on SG 20+r) and ONE barrier; then per lane S.k, delta, S update,
//      S.q as in-lane serial dots (k from sub-group broadcasts, folded into scalar-region operands).
//      The updated state is stored AFTER the C -> D arrive (store-after-signal: nobody reads it in
//      this launch), half before and half after D's out_proj weight preload.
//  (4) all-reduces carry R x 64 columns per WG; per-row tag counters (launch[r]),
//      one mailbox region sized for 8 rows (no stale-tag trap across row counts).
//  (5) HC DOWN as K-slab DPAS partials (WG g = K slab [256g,+256)), every WG reduces the
//      32 partials itself; HC UP on the WG's owned 64 columns x 4 streams.
//  (6) stage B in_proj: the 24 streaming SGs keep the next K group's 8 transposed tiles in flight
//      before the current group's DPAS (two register sets ping-pong, group 1 issued at stage B start
//      so it overlaps the quant).
// L2 prefetch is bounded: attn HC UP slab at entry, out_proj slab + rows>=1 GDN state slices after
// the in_proj signal, mlp HC UP + router slab after the E1 signal, AR #1 spare-lane prefetch of the
// mlp HC DOWN slab, ONE task ahead in the routed gate_up loop, next expert in the down loop; bulk
// prefetch of whole stages stalls the issuing WG (SBID tokens). The optional cross-stage prefetch of
// the WG's qkvz slab from row-free SGs during the A2 reduce (QKVZ_PF_AN) / beside the B stream
// (QKVZ_PF_BN) is off by default: an L2 prefetch blocks its issuing SG for about the transfer time,
// so it lengthens A2 about as much as it shortens B.
// The q/k conv taps (read by the 4 WGs of a k head) are staged in scratch during C and copied to
// conv_state in D, after the C->D hand-off. Cross-WG partial sums keep all 32 loads in flight.
// A never-executed block before the prologue (R == 12345) only pads the code layout.
// ============================================================================

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <sycl/ext/oneapi/experimental/prefetch.hpp>
#include <sycl/sycl.hpp>
#include <vector>

#include "../fail_host.hpp"
#include "mlkr_linear_api.h"
#include "sgl_kernel/stage/xe20/xmx.hpp"

namespace mlkr {

constexpr int NWG = 32;
constexpr int WGS = 512;
constexpr int NSG = WGS / 16;  // 32
constexpr int MAXR = 8;

constexpr int H = 2048;    // hidden
constexpr int HH = H * 4;  // 8192 (4 HC streams)
constexpr int LR = 256;    // HC low rank
constexpr int NVH = 16, HD = 128;
constexpr int KDIM = 8 * HD;                // 1024
constexpr int CONVD = 2 * KDIM + NVH * HD;  // 4096
constexpr int NQKVZ = CONVD + NVH * HD;     // 6144
constexpr int TOPK = 8, EI = 256, SI = 256, NE = 256;
constexpr float EPS = 1e-6f;
constexpr float FP8MAX = 448.f;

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
  I_STATE_IDX
};

// ---- scratch: control words (uint32) then float regions, each 256 B aligned ----
constexpr int CTL_ARR = 0, CTL_GEN = 16, CTL_HEALTH = 32, CTL_LAUNCH = 48, CTL_ROUTE = 64;  // route: 64 words
constexpr int OFF_DP1 = 256;                                                                // [32 wg][8 r][256]
constexpr int OFF_INJ1 = OFF_DP1 + NWG * MAXR * 256;                                        // [32][8][4]
constexpr int OFF_MIX1 = OFF_INJ1 + NWG * MAXR * 4;                                         // [8][2048]
constexpr int OFF_QKVZ = OFF_MIX1 + MAXR * H;                                               // [8][6144]
constexpr int OFF_BAP = OFF_QKVZ + MAXR * NQKVZ;                                            // [32][8][32]
constexpr int OFF_CORE = OFF_BAP + NWG * MAXR * 32;                                         // [8][2048]
constexpr int OFF_RES1 = OFF_CORE + MAXR * H;                                               // [8][8192]
constexpr int OFF_DP2 = OFF_RES1 + MAXR * HH;
constexpr int OFF_INJ2 = OFF_DP2 + NWG * MAXR * 256;
constexpr int OFF_MIX2 = OFF_INJ2 + NWG * MAXR * 4;
constexpr int OFF_RPART = OFF_MIX2 + MAXR * H;        // [32][8][256]
constexpr int OFF_RW = OFF_RPART + NWG * MAXR * 256;  // [8][64] route weights per union slot
constexpr int OFF_ACTSH = OFF_RW + MAXR * 64;         // [8][256]
constexpr int OFF_ACTA = OFF_ACTSH + MAXR * 256;      // [64 u][16 steps][64 dwords] fp16 DPAS-A
constexpr int OFF_CQK = OFF_ACTA + 64 * 1024;         // [8 kh][8 r][256 ch][4] uint16 staged q/k conv taps
constexpr int SCRATCH_FLOATS = OFF_CQK + 8 * MAXR * 256 * 2;

// ---- SLM (floats) ----
constexpr int S_A = 0;             // 8192 dwords: DPAS A operand (8 rows x 2048 x 16 bit)
constexpr int S_P = 8192;          // 4096: K-split partials [32 sg][8 r][16]
constexpr int S_M = 12288;         // misc
constexpr int M_RED = S_M + 0;     // 256
constexpr int M_RED2 = S_M + 256;  // 256
constexpr int M_RS = S_M + 512;    // 32 rs[r*4+s]
constexpr int M_SX = S_M + 544;    // 8 in_proj quant scale
constexpr int M_SX2 = S_M + 552;   // 8 out_proj quant scale
constexpr int M_SXF = S_M + 560;   // 8 shared gate_up quant scale
constexpr int M_PW = S_M + 568;    // 8 routed input pow2 scale (inverse)
constexpr int M_SHG = S_M + 576;   // 8 shared gate
constexpr int M_SXS = S_M + 584;   // 8 shared down quant scale
constexpr int M_GATE = S_M + 592;  // 32
constexpr int M_MISC = S_M + 624;  // 16
constexpr int M_TAG = S_M + 640;   // 16
constexpr int M_SRC = S_M + 656;   // 512
constexpr int M_DST = S_M + 1168;  // 512
constexpr int M_UID = S_M + 1680;  // 64
constexpr int S_P2 = S_M + 1792;   // 4096: second K-split partial slot (routed gate_up ping-pong)
constexpr int M_WTAB = M_DST;      // [64 u][8 r] route weight per (union slot, row), F stage only
constexpr int SLM_FLOATS = S_P2 + 4096;
static_assert(SLM_FLOATS * 4 <= 80 * 1024, "keep SLM below 80 KB (one 512-WI WG per Xe core, 32 resident)");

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
  int R;
};

template <class T>
using LP = typename sycl::multi_ptr<T, sycl::access::address_space::local_space, sycl::access::decorated::yes>::pointer;
using u32x4 = sycl::vec<uint32_t, 4>;
using f32x4 = sycl::vec<float, 4>;
#if defined(__clang__)
using UInt8v = uint32_t __attribute__((ext_vector_type(8)));
using UInt4v = uint32_t __attribute__((ext_vector_type(4)));
using Int2v = int __attribute__((ext_vector_type(2)));
using F8v = float __attribute__((ext_vector_type(8)));
#else
// the host compiler pass (g++) parses the kernel too, without ext_vector_type: a stand-in with the
// operations the kernel uses (the device pass never runs it)
template <typename T, int N>
struct hvec {
  T v[N];
  hvec() = default;
  hvec(T x) {
    for (int i = 0; i < N; ++i)
      v[i] = x;
  }
  template <typename... A, typename = std::enable_if_t<(N > 1) && sizeof...(A) == N>>
  hvec(A... a) : v{static_cast<T>(a)...} {}
  T& operator[](int i) {
    return v[i];
  }
  const T& operator[](int i) const {
    return v[i];
  }
};
using UInt8v = hvec<uint32_t, 8>;
using UInt4v = hvec<uint32_t, 4>;
using Int2v = hvec<int, 2>;
using F8v = hvec<float, 8>;
#endif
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
inline uint32_t bfbits(float x) {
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
inline uint32_t hbits(float x) {
  return sycl::bit_cast<uint16_t>(sycl::half(x));
}
inline uint32_t hpack(float a, float b) {
  return hbits(a) | (hbits(b) << 16);
}
inline uint32_t bpack(float a, float b) {
  return bfbits(a) | (bfbits(b) << 16);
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
inline float quant(float x, float isc) {
  return to_e4m3(sycl::fmin(sycl::fmax(x * isc, -FP8MAX), FP8MAX));
}

// E4M3 bytes 0 and 2 (resp. 1 and 3 after >> 8) of a dword -> fp16 pair x 2^-8 (exact)
inline uint32_t ph(uint32_t v) {
  return ((v & 0x00800080u) << 8) | ((v & 0x007F007Fu) << 7);
}

#ifdef __SYCL_DEVICE_ONLY__
extern "C" SYCL_EXTERNAL UInt8v __builtin_IB_subgroup_block_read_flat_transpose_u32_k8(
    intptr_t base, int width_m1, int height_m1, int pitch_m1, Int2v xy);
extern "C" SYCL_EXTERNAL uint32_t
__builtin_IB_lsc_load_global_uint(__attribute__((opencl_global)) const uint32_t*, int, int);
#endif
// 2D transposed block load from a row-major [rows][wbytes] surface: lane l <- row y + l, dwords x .. x+7
inline UInt8v ldT(const void* base, int wbytes, int rows, int x, int y) {
#ifdef __SYCL_DEVICE_ONLY__
  return __builtin_IB_subgroup_block_read_flat_transpose_u32_k8(
      reinterpret_cast<intptr_t>(base), wbytes - 1, rows - 1, wbytes - 1, Int2v{x, y});
#else
  (void)base;
  (void)wbytes;
  (void)rows;
  (void)x;
  (void)y;
  return UInt8v{};
#endif
}
// routed-expert weights (Layout-B, K rows of N bytes): 16 columns n0 + lane x 32 K rows k0 .. +31,
// the same registers as ldT of the [N][K] layout (lane = column, dword i = K k0 + 4i .. +3)
inline UInt8v ldB(const uint8_t* base, int pitch, int rows, int n0, int k0) {
  sycl::uint4 lo, hi;
  sgl_kernel::stage::xe20::ld_kcols(lo, hi, base, pitch, rows, n0, k0);
  return UInt8v{lo[0], lo[1], lo[2], lo[3], hi[0], hi[1], hi[2], hi[3]};
}
inline void dpas_hf(F8v& acc, UInt4v a, UInt8v b) {
#ifdef __SYCL_DEVICE_ONLY__
  asm("{\n.decl DST v_type=G type=f num_elts=128 alias=<%0,0>\n.decl B v_type=G type=UD num_elts=128 "
      "alias=<%2,0>\n.decl A v_type=G type=UD num_elts=64 alias=<%1,0>\n"
      "dpas.hf.hf.8.8 (M1, 16) DST.0 DST.0 B.0 A(0,0)\n}\n"
      : "+rw"(acc)
      : "rw"(a), "rw"(b));
#else
  (void)acc;
  (void)a;
  (void)b;
#endif
}
inline void dpas_bf(F8v& acc, UInt4v a, UInt8v b) {
#ifdef __SYCL_DEVICE_ONLY__
  asm("{\n.decl DST v_type=G type=f num_elts=128 alias=<%0,0>\n.decl B v_type=G type=UD num_elts=128 "
      "alias=<%2,0>\n.decl A v_type=G type=UD num_elts=64 alias=<%1,0>\n"
      "dpas.bf.bf.8.8 (M1, 16) DST.0 DST.0 B.0 A(0,0)\n}\n"
      : "+rw"(acc)
      : "rw"(a), "rw"(b));
#else
  (void)acc;
  (void)a;
  (void)b;
#endif
}
// fp8 chunk (32 K bytes per lane) x A steps (2c, 2c+1)
inline void dpas_fp8(F8v& acc, UInt4v ae, UInt4v ao, UInt8v t) {
  UInt8v be, bo;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    be[j] = ph(t[j]);
    bo[j] = ph(t[j] >> 8);
  }
  dpas_hf(acc, ae, be);
  dpas_hf(acc, ao, bo);
}
inline UInt4v lda(LP<uint32_t> sA, int d, int lane) {
  const u32x4 v = *reinterpret_cast<LP<u32x4>>(sA + d * 64 + lane * 4);
  return UInt4v{v[0], v[1], v[2], v[3]};
}
inline UInt4v ldag(const uint32_t* gA, int d, int lane) {
  const u32x4 v = *reinterpret_cast<const u32x4*>(gA + d * 64 + lane * 4);
  return UInt4v{v[0], v[1], v[2], v[3]};
}
// A-layout dword index of (step d, row r, pair p)
inline int aidx(int d, int r, int p) {
  return d * 64 + (p + 8 * (r & 1)) * 4 + (r >> 1);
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

inline uint32_t uc_poll(const uint32_t* a) {
#ifdef __SYCL_DEVICE_ONLY__
  const auto gp = sycl::ext::oneapi::experimental::static_address_cast<sycl::access::address_space::global_space>(a);
  asm volatile("" ::: "memory");
  return __builtin_IB_lsc_load_global_uint(gp.get_decorated(), 0, 2);
#else
  return *a;
#endif
}

inline void l2pf(const void* p) {
  const auto gp = sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::yes>(
      reinterpret_cast<const uint8_t*>(p));
  sycl::ext::oneapi::experimental::prefetch(
      gp, 64, sycl::ext::oneapi::experimental::properties{sycl::ext::oneapi::experimental::prefetch_hint_L2});
}

// L2 prefetch of nrows rows of row_bytes (multiple of 64) at pitch, lines spread over the WG
inline void pf_rows(int lid, const void* base, int nrows, int row_bytes, size_t pitch) {
  const int lpr = row_bytes / 64;
  const int lines = nrows * lpr;
  const uint8_t* b = reinterpret_cast<const uint8_t*>(base);
  for (int l = lid; l < lines; l += WGS)
    l2pf(b + static_cast<size_t>(l / lpr) * pitch + (l % lpr) * 64);
}

// optional cross-stage L2 prefetch of the WG's in_proj (qkvz) slab, rows [192g, +192) x 2048 K bytes, issued
// ONLY by the role-free sub-groups 28..31 (64 WIs). Groups G0 and G0+1 of both K halves, in the stage-B
// consumption order (group-major): lines l -> (group, row = rem>>3, K half = (rem>>2)&1, 64 B quad = rem&3).
#ifndef QKVZ_PF_AG
#define QKVZ_PF_AG 0  // A2 window: first group prefetched (SG 28..31, during the A2 DOWN-partial reduce, R <= 7)
#endif
#ifndef QKVZ_PF_AN
#define QKVZ_PF_AN 0  // A2 window: number of groups (0 = off)
#endif
#ifndef QKVZ_PF_BG
#define QKVZ_PF_BG 2  // stage B: first group prefetched (SG 28..31, after the in_proj quant, beside the stream)
#endif
#ifndef QKVZ_PF_BN
#define QKVZ_PF_BN 0  // stage B: number of groups (0 = off)
#endif
#ifndef QKVZ_PIPE
#define QKVZ_PIPE 1  // stage B streaming SGs: next group's 8 tiles in flight before this group's DPAS
#endif
// t = issuer index in [0, nt), nt = issuing work-items (whole sub-groups)
inline void qkvz_pf(int t, int nt, const uint8_t* w, int g, int G0, int NG) {
  const uint8_t* base = w + static_cast<size_t>(192 * g) * 2048;
#pragma unroll 1
  for (int Gi = 0; Gi < NG; ++Gi) {
#pragma unroll 1
    for (int l = t; l < 1536; l += nt) {
      const int row = l >> 3, h = (l >> 2) & 1, q = l & 3;
      l2pf(base + static_cast<size_t>(row) * 2048 + 1024 * h + 256 * (G0 + Gi) + 64 * q);
    }
  }
}

struct Ctx {
  sycl::nd_item<1> it;
  sycl::sub_group sg;
  LP<float> slm;
  int g, lid, sgid, lane;
  uint32_t* arr;
  uint32_t* health;
};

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
    uint64_t t0 = 0;
    while (static_cast<int32_t>(dev_u32(*c.arr).load() - target) < 0) {
      if ((++spins & 255u) == 0 && qwen4_mono::wait_gives_up(c.health, t0, code)) break;
    }
    // the polling work-item's device-scope acquire synchronizes with the producers' release
    // (one L1 invalidate a WG); the work-group barrier then orders the data for the others
    sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::device);
  }
  sycl::group_barrier(c.it.get_group());
}
inline float sg_sum(const Ctx& c, float v) {
  return sycl::reduce_over_group(c.sg, v, sycl::plus<float>());
}
inline float sg_max(const Ctx& c, float v) {
  return sycl::reduce_over_group(c.sg, v, sycl::maximum<float>());
}

inline void put_part(LP<float> slm, int sg, int lane, const F8v& acc) {
#pragma unroll
  for (int r = 0; r < MAXR; ++r)
    slm[S_P + (sg * 8 + r) * 16 + lane] = acc[r];
}
inline float get_part(LP<float> slm, int sg, int r, int lane) {
  return slm[S_P + (sg * 8 + r) * 16 + lane];
}
inline void put_part_at(LP<float> slm, int base, int sg, int lane, const F8v& acc) {
#pragma unroll
  for (int r = 0; r < MAXR; ++r)
    slm[base + (sg * 8 + r) * 16 + lane] = acc[r];
}

// per-row quant of 8 x (4 consecutive K at k0 = 4 lid) values held in registers -> fp8-perm A pack
// (K = 2048); per-row scale -> sxo[r]. Rows >= R are zeros.
inline void quant_pack_regs(const Ctx& c, int R, const float (&x)[MAXR][4], LP<float> sxo) {
  auto slm = c.slm;
  LP<uint32_t> sA = reinterpret_cast<LP<uint32_t>>(slm + S_A);
#pragma unroll
  for (int r = 0; r < MAXR; ++r) {
    float am = sycl::fmax(
        sycl::fmax(sycl::fabs(x[r][0]), sycl::fabs(x[r][1])), sycl::fmax(sycl::fabs(x[r][2]), sycl::fabs(x[r][3])));
    am = sg_max(c, am);
    if (c.lane == 0) slm[M_RED + r * 32 + c.sgid] = am;
  }
  bar(c);
  if (c.lid < MAXR) {
    float m = slm[M_RED + c.lid * 32];
#pragma unroll
    for (int j = 1; j < NSG; ++j)
      m = sycl::fmax(m, slm[M_RED + c.lid * 32 + j]);
    sxo[c.lid] = sycl::fmax(m, 1e-10f) / FP8MAX;
  }
  bar(c);
  const int cc = c.lid >> 3, p = c.lid & 7;
#pragma unroll
  for (int r = 0; r < MAXR; ++r) {
    uint32_t e = 0, o = 0;
    if (r < R) {
      const float isc = 1.f / sxo[r];
      e = hpack(quant(x[r][0], isc), quant(x[r][2], isc));
      o = hpack(quant(x[r][1], isc), quant(x[r][3], isc));
    }
    sA[aidx(2 * cc, r, p)] = e;
    sA[aidx(2 * cc + 1, r, p)] = o;
  }
  bar(c);
}

// pow2-scaled fp16 fp8-perm A pack of 8 x 4 bf16 values (W8A16 routed experts); ipw[r] = 1/scale
inline void scaled_pack_regs(const Ctx& c, int R, const float (&x)[MAXR][4], LP<float> ipwo) {
  auto slm = c.slm;
  LP<uint32_t> sA = reinterpret_cast<LP<uint32_t>>(slm + S_A);
#pragma unroll
  for (int r = 0; r < MAXR; ++r) {
    float am = sycl::fmax(
        sycl::fmax(sycl::fabs(x[r][0]), sycl::fabs(x[r][1])), sycl::fmax(sycl::fabs(x[r][2]), sycl::fabs(x[r][3])));
    am = sg_max(c, am);
    if (c.lane == 0) slm[M_RED + r * 32 + c.sgid] = am;
  }
  bar(c);
  if (c.lid < MAXR) {
    float m = slm[M_RED + c.lid * 32];
#pragma unroll
    for (int j = 1; j < NSG; ++j)
      m = sycl::fmax(m, slm[M_RED + c.lid * 32 + j]);
    int sh = 0;
    if (m > 0.f) sh = sycl::clamp(13 - sycl::ilogb(m), -100, 100);
    slm[M_RED2 + c.lid] = sycl::ldexp(1.f, sh);
    ipwo[c.lid] = sycl::ldexp(1.f, -sh);
  }
  bar(c);
  const int cc = c.lid >> 3, p = c.lid & 7;
#pragma unroll
  for (int r = 0; r < MAXR; ++r) {
    uint32_t e = 0, o = 0;
    if (r < R) {
      const float s = slm[M_RED2 + r];
      e = hpack(x[r][0] * s, x[r][2] * s);
      o = hpack(x[r][1] * s, x[r][3] * s);
    }
    sA[aidx(2 * cc, r, p)] = e;
    sA[aidx(2 * cc + 1, r, p)] = o;
  }
  bar(c);
}

// in-kernel all-reduce of R rows x the WG's 64 owned columns (src/dst SLM [r*64 + col])
inline void allreduce_rows(
    const Ctx& c,
    const Params& P,
    int R,
    int phase,
    LP<float> src,
    LP<float> dst,
    uint32_t code,
    const uint8_t* pf = nullptr,
    int pf_lines = 0,
    int pf_pitch = 0,
    int pf_seg_lines = 1) {
  auto slm = c.slm;
  const int r = c.lid >> 5, w = c.lid & 31;
  const bool act = r < R;
  uint32_t tag = 0;
  size_t idx = 0;
  if (act) {
    tag = sycl::bit_cast<uint32_t>(slm[M_TAG + r]);
    idx = static_cast<size_t>(phase * MAXR + r) * 1024 + c.g * 32 + w;
    const uint32_t v = bfbits(src[r * 64 + 2 * w]) | (bfbits(src[r * 64 + 2 * w + 1]) << 16);
    sys_u64(P.mb_peer[idx]).store(mb_word(v, tag));
  }
  if (pf != nullptr) {
    bar(c);
    const int base = 32 * R;
    if (c.lid >= base) {
      for (int l = c.lid - base; l < pf_lines; l += WGS - base) {
        const int seg = l / pf_seg_lines, off = l % pf_seg_lines;
        l2pf(pf + static_cast<size_t>(seg) * pf_pitch + off * 64);
      }
    }
  }
  if (act) {
    uint64_t wv = sys_u64(P.mb_own[idx]).load();
    uint32_t spins = 0;
    uint64_t t0 = 0;
    while (!mb_match(wv, tag)) {
      if ((++spins & 255u) == 0 && qwen4_mono::wait_gives_up(c.health, t0, code)) break;
      wv = sys_u64(P.mb_own[idx]).load();
    }
    const uint32_t pv = mb_val(wv);
    dst[r * 64 + 2 * w] = bf(src[r * 64 + 2 * w] + bflo(pv));
    dst[r * 64 + 2 * w + 1] = bf(src[r * 64 + 2 * w + 1] + bfhi(pv));
  }
  bar(c);
}

// ---- HC DOWN stage: rms stats of all 4 streams, normed K slab [256g,+256) packed as bf16 A,
// inject partials over the slab, DOWN partial [r][256] over the slab (DPAS) ----
// src(r, k): element k of row r (float). bt[8]: preloaded DOWN tiles of this SG.
template <class SRC>
inline void hc_down_stage(
    const Ctx& c,
    int R,
    SRC src,
    const uint16_t* nw,
    const uint16_t* Winj,
    const UInt8v* bt,
    float* dp_out,
    float* inj_out) {
  auto slm = c.slm;
  LP<uint32_t> sA = reinterpret_cast<LP<uint32_t>>(slm + S_A);
  const int g = c.g, lid = c.lid, lane = c.lane, sgid = c.sgid;
  // 1. sum of squares, WI covers elements [16 lid, +16) (stream lid/128)
#pragma unroll
  for (int r = 0; r < MAXR; ++r) {
    if (r < R) {
      float ss = 0.f;
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        const float v = src(r, lid * 16 + i);
        ss = sycl::fma(v, v, ss);
      }
      ss = sg_sum(c, ss);
      if (lane == 0) slm[M_RED + r * 32 + sgid] = ss;
    }
  }
  bar(c);
  if (lid < 32) {
    const int r = lid >> 2, s = lid & 3;
    float rs = 0.f;
    if (r < R) {
      float tot = 0.f;
#pragma unroll
      for (int j = 0; j < 8; ++j)
        tot += slm[M_RED + r * 32 + s * 8 + j];
      rs = sycl::rsqrt(tot * (1.f / H) + EPS);
    }
    slm[M_RS + lid] = rs;
  }
  bar(c);
  // 2. normed slab -> bf16 A pack (K = 256: 16 steps x 64 dwords)
  const int ss0 = g >> 3;
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const int i = lid + h * WGS;
    const int d = i >> 6, l = (i >> 2) & 15, j = i & 3;
    const int row = 2 * j + (l >> 3), p = l & 7;
    const int k = 256 * g + 16 * d + 2 * p;
    uint32_t v = 0;
    if (row < R) {
      const float rs = slm[M_RS + row * 4 + ss0];
      const uint32_t wv = *reinterpret_cast<const uint32_t*>(nw + k);
      v = bpack((src(row, k) * rs) * (1.f + bflo(wv)), (src(row, k + 1) * rs) * (1.f + bfhi(wv)));
    }
    sA[i] = v;
  }
  bar(c);
