// SPDX-License-Identifier: Apache-2.0
// ============================================================================
// decoder_layer_full_decode, TP2, MULTI-ROW (2..8 rows): one full-attention (QSA) decoder layer of the
// Qwen4 MoE decode for a run-time row count R in ONE kernel launch per rank.
//   * grid: 32 WG x 512 work-items (SG16, 256 GRF), all resident; 11 device-scope grid hand-offs; the
//     launch epoch lives on the device (graph-capture safe); both all-reduces run in-kernel over a
//     push-only IPC mailbox of tagged words, summed in rank0 + rank1 order on both ranks.
//   * projections (multi-row GEMV) use sub-group DPAS: MP = pow2ceil(R) (2/4/8) is the repeat count,
//     activations (A) come from SLM, weights (B) are read straight from the model's [N][K] storage,
//     16 output rows per SG, fp32 accumulation and fixed-order K-split partial sums. C qkv + index
//     (f16, 3 K-splits via global partials summed by D/G), H o_proj, shared gate_up / down (W8A8 f16,
//     exact e4m3 -> fp16), routed w13 / w2 (W8A16 bf16, exact e4m3 -> bf16), HC down / up (A, I / B, J;
//     bf16). Router and block_inject use FMA, weight-stationary over the rows (a weight chunk is loaded
//     once into registers and applied to all R rows; per row the one-row kernel's lane order and its
//     single SG reduction).
//   * per-token fp8 activation quant (qkv/index, o_proj, shared gate_up, shared down) has one scale per
//     row; the routed experts follow the serving's W8A16 path (bf16 activations, fp8 weight x
//     per-expert scale, bf16 gate/up, silu_and_mul, bf16 down outputs).
//   * MoE: router + top-8 per row (sub-group per row), then the deterministic ascending union of the
//     rows' experts; w13 as (expert, quarter) tasks dealt over the 32 WGs, w2 per WG on its own 64
//     output columns over the union; each expert's bytes stream once for all rows routed to it;
//     per-row combine in fixed top-k order.
//   * D: 4 WGs per row (q heads | k,v + KV store | index q | pending ring + group compression); a
//     compression reading a ring slot that another row writes in this step takes that row's new key
//     (and rope position), i.e. the post-store state the serving's compress kernel reads.
//   * E: every WG scores a 1/32 slice of every row's compressed blocks, per-(row, WG) histograms.
//   * F: GW = 32 / MP WGs per row; each runs the one-row select (register path <= 8704 blocks, chunked
//     path above) for its row and attends to its 512 / GW blocks. With F_DPAS=1 (default) each F WG
//     takes all of its 64 MP tokens (+ the <= 3 tail tokens on the row's last WG) at once with an
//     exact softmax over the WG's tokens and emits a (max, sum, acc) partial:
//       - QK^T: A = the row's 8 q heads (bf16, [d][h] in SLM, 16-dim k-steps), B = K^T of a 16-token
//         group where lane t reads its own token's 32 B K slice (no repack), C = 8 heads x 16 tokens
//         fp32; QS = 4/2/1 sub-groups per group split d (MP 2/4/8) so all 32 SGs work; the V row slice
//         of each token is L2-prefetched (F_VPF).
//       - softmax: SG (head, token quarter), partial max / sum via SLM (F_SM4), fixed-order combine; P
//         is split into bf16 hi + bf16 residual lo and written as the PV B operand P^T: columns 0..7 =
//         hi of heads 0..7, 8..15 = lo, so one DPAS per V load carries both halves.
//       - PV: A = V^T (lane t reads 8 dims of its own token's V row, no repack), SG s owns dims
//         8 s .. 8 s + 7 over all groups (first V batch in flight across the softmax; SLM-only
//         barriers), hi + lo combined by a lane-xor-8 add. Invalid / padding slots (-1) get score
//         -1e30, p = 0 and zero K / V operands (no load).
//     F_DPAS=0 selects the SIMT path (per-token dot + SG reduce, per-lane PV FMA, 64-token online-
//     softmax chunks).
//   * G merges the GW partials per row in a fixed order, rounds to bf16 before the sigmoid gate.
//   * the cos/sin cache is the framework's fp32 tensor, read bf16-rounded for every rope (q/k as the
//     model's .to(bf16); index q and compressed keys with IDX_ROPE_FP32=0, which matches the model
//     closer than fp32 cos/sin), each product rounded to bf16 before the add (bf16 op semantics).
//   * hand-offs that precede a fixed-address weight stream are split arrive / preload / wait
//     (B's UP, C's first chunk, o_proj, I's DOWN, J's UP; shared gate_up L2-prefetched).
// ============================================================================

#include <sycl/sycl.hpp>
#include <cstdint>
#include <cstdio>
#include <cmath>
#include "layer_config.h"
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <sycl/ext/oneapi/experimental/prefetch.hpp>

#ifndef DLFD_GRF
#define DLFD_GRF 256
#endif
#ifndef IDX_ROPE_FP32
#define IDX_ROPE_FP32 0
#endif
#ifndef CAND_CAP
#define CAND_CAP 4096
#endif
#ifndef DLFD_PROF
#define DLFD_PROF 0
#endif
#if DLFD_PROF
#include <sycl/ext/oneapi/experimental/clock.hpp>
#endif

namespace dlfdm {

constexpr int NWG = 32;
constexpr int WGS = 512;
constexpr int SGS = 16;
constexpr int NSG = WGS / SGS;
constexpr int MR = 8;             // max rows per call

constexpr int HC = 4;
constexpr int HS = 2048;
constexpr int HCN = HC * HS;      // 8192
constexpr int LOWR = 256;
constexpr int NH = 8, HD = 256;
constexpr int QKV_N = 4608;
constexpr int IDX_N = 640;
constexpr int IH = 4, ID = 128;
constexpr int NE = 256, TOPK = 8, EI = 256;
constexpr int BLOCK_TOPK = 512;
constexpr int CPAGE = 16;
constexpr int SEL_E = 17;
constexpr int MAXBLK = WGS * SEL_E;
constexpr int PART_STRIDE = 260;
constexpr int MAXGW = 16;
constexpr float EPS = 1e-6f;
constexpr uint32_t SPIN_LIMIT = 1u << 24;
constexpr int SC_CHUNK = 16;

// ---------------- global scratch layout (bytes) ----------------
constexpr size_t al256(size_t x) { return (x + 255) & ~(size_t)255; }
constexpr size_t OFF_CTRL = 0;
constexpr size_t OFF_G1 = 4096;
constexpr size_t OFF_INJ1 = al256(OFF_G1 + 2 * MR * 256 * 4);   // G1: HC-down K-half partials [2][MR][256] f32
constexpr size_t OFF_MIX1 = al256(OFF_INJ1 + MR * NWG * HC * 4);
constexpr size_t OFF_PC = al256(OFF_MIX1 + MR * HS * 2);       // C K-split partials [3][MR][640 + 4608] f32
constexpr size_t OFF_XSC = al256(OFF_PC + (size_t)3 * MR * (IDX_N + QKV_N) * 4);
constexpr size_t OFF_QH = al256(OFF_XSC + 256);
constexpr size_t OFF_IQ = al256(OFF_QH + MR * HS * 2);
constexpr size_t OFF_PART = al256(OFF_IQ + MR * 512 * 2);
constexpr size_t OFF_ATT = al256(OFF_PART + (size_t)MR * MAXGW * NH * PART_STRIDE * 4);
constexpr size_t OFF_RES2 = al256(OFF_ATT + MR * HS * 2);
constexpr size_t OFF_G2 = al256(OFF_RES2 + MR * HCN * 2);
constexpr size_t OFF_INJ2 = al256(OFF_G2 + 2 * MR * 256 * 4);
constexpr size_t OFF_MIX2 = al256(OFF_INJ2 + MR * NWG * HC * 4);
constexpr size_t OFF_RP = al256(OFF_MIX2 + MR * HS * 2);
constexpr size_t OFF_SGP = al256(OFF_RP + (size_t)MR * NWG * NE * 4);
constexpr size_t OFF_ACT = al256(OFF_SGP + MR * NWG * 4);
constexpr size_t OFF_SGU = al256(OFF_ACT + MR * TOPK * EI * 2);
constexpr size_t OFF_HG = al256(OFF_SGU + MR * 512 * 2);
constexpr size_t OFF_PROF = al256(OFF_HG + (size_t)MR * 256 * NWG * 4);   // u64[32][16] stage stamps (DLFD_PROF)
constexpr size_t OFF_SC = al256(OFF_PROF + NWG * 16 * 8 * 2);

static inline size_t sc_alloc_floats(int cap) {
  const int e = ((cap + WGS - 1) / WGS + SC_CHUNK - 1) / SC_CHUNK * SC_CHUNK;
  size_t n = (size_t)WGS * (size_t)(e > SEL_E ? e : SEL_E);
  if (n < (size_t)cap) n = (size_t)cap;
  return (n + 15) / 16 * 16;
}
static inline size_t scratch_bytes(int cap) { return OFF_SC + (size_t)MR * sc_alloc_floats(cap) * 4 + 4096; }

constexpr int CTL_LAUNCH = 0;
constexpr int CTL_BAR = 16;
constexpr int CTL_FAIL = 32;

// ---------------- SLM layout (floats) ----------------
constexpr int S_BIG = 0;          // 16384: per-row activations / normed streams (bf16 packed) / F scratch
constexpr int S_NW = 16384;       // 2048 : normed own columns [row][4 x 64] (A->B, I->J); K/L row scratch
constexpr int S_MID = 18432;      // 8192 : stage arrays; F candidate list
constexpr int S_SM = 26624;       // 512  : scalars
constexpr int SLM_F = 27136;
// F-stage aliases (one-row kernel names)
constexpr int SA = 0, SX = 8192, SB = 10240, SM = S_SM;
constexpr int SCK = S_MID, SCO = S_MID + CAND_CAP;
static_assert(SCO + CAND_CAP <= S_SM, "candidate list fits");
#ifndef F_DPAS
#define F_DPAS 1
#endif
#ifndef F_VPF
#define F_VPF 1
#endif
#ifndef F_SM4
#define F_SM4 1
#endif
// F (DPAS) aliases: q A-operands [256][8] bf16, score parts [QS][NTOK+16][8] f32, P^T B-operands [33][16][8] u32
constexpr int F_QA = 0, F_SP = 1024, F_PB = F_SP + 4608;
static_assert(F_PB + 33 * 16 * 8 <= S_MID, "F DPAS scratch fits below S_MID");
constexpr int SLM_I = 1024;
constexpr int I_SEL = 0, I_HIST = 512, I_MISC = 768, I_TOK = 900;

struct Ptrs {
  const uint8_t* w_qkv; const float* s_qkv;
  const uint8_t* w_o; const float* s_o;
  const uint8_t* w13; const uint8_t* w2; const float* s13; const float* s2;
  const uint16_t* w_gate;
  const uint8_t* w_sgu; const float* s_sgu;
  const uint8_t* w_sdn; const float* s_sdn;
  const uint16_t* w_sgate;
  const uint16_t* q_norm; const uint16_t* k_norm;
  const uint8_t* w_idx; const float* s_idx;
  const uint16_t* iq_norm; const uint16_t* ik_norm;
  const uint16_t* a_hcn; const uint16_t* a_down; const uint16_t* a_up; const uint16_t* a_inj;
  const uint16_t* m_hcn; const uint16_t* m_down; const uint16_t* m_up; const uint16_t* m_inj;
  const float* cossin; const int64_t* axis_map;
  const int64_t* positions;
  const uint16_t* hidden;
  uint16_t* k_cache; uint16_t* v_cache;
  uint16_t* key_state; int64_t* rope_pos; uint16_t* comp_k;
  const int32_t* a_seqlen; const int32_t* a_tok2b; const int32_t* a_slot;
  const int32_t* i_seqlen;
  const int32_t* write_locs;
  const int32_t* page_table; const int32_t* dec_len; const int32_t* dec_lpos;
  const int64_t* ring_slots; const int64_t* group_locs;
  const int64_t* out_loc;
  uint16_t* out; uint16_t* state;
  uint8_t* scratch;
  uint32_t* mb_own; uint32_t* mb_peer;
  int rank;
  int rows;          // R (run-time)
  int slot_stride;   // token-slot-table row stride
  int pt_w;          // decode-page-table row width
  int sc_cap;        // score capacity per row (blocks)
  int sc_stride;     // floats per row of SC
};

// ---------------- numeric helpers ----------------
static inline float bf2f(uint32_t h) { return sycl::bit_cast<float>(h << 16); }
static inline uint16_t f2bf(float f) {
  uint32_t u = sycl::bit_cast<uint32_t>(f);
  if ((u & 0x7fffffffu) > 0x7f800000u) return 0x7fc0;
  u += 0x7fffu + ((u >> 16) & 1u);
  return (uint16_t)(u >> 16);
}
static inline float rbf(float f) { return bf2f(f2bf(f)); }
static inline void fp8x4(uint32_t w, float* f) {
  const uint32_t e = w & 0x00ff00ffu, o = (w >> 8) & 0x00ff00ffu;
  const uint32_t he = ((e & 0x00800080u) << 8) | ((e & 0x007f007fu) << 7);
  const uint32_t ho = ((o & 0x00800080u) << 8) | ((o & 0x007f007fu) << 7);
  const sycl::vec<float, 2> fe = sycl::bit_cast<sycl::vec<sycl::half, 2>>(he).convert<float>();
  const sycl::vec<float, 2> fv2 = sycl::bit_cast<sycl::vec<sycl::half, 2>>(ho).convert<float>();
  f[0] = fe[0]; f[1] = fv2[0]; f[2] = fe[1]; f[3] = fv2[1];
}
static inline float q_e4m3(float v) {
  float a = sycl::fabs(v);
  if (a < 0.015625f) return sycl::rint(v * 512.0f) * (1.0f / 512.0f);
  uint32_t u = sycl::bit_cast<uint32_t>(v);
  u += 0x7ffffu + ((u >> 20) & 1u);
  u &= 0xfff00000u;
  return sycl::bit_cast<float>(u);
}
static inline float sigm(float x) { return 1.0f / (1.0f + sycl::exp(-x)); }
static inline float silu(float x) { return x / (1.0f + sycl::exp(-x)); }
static inline float round_e2m1(float v) {
  float m = sycl::fabs(v);
  float step = m < 2.0f ? 0.5f : (m < 4.0f ? 1.0f : 2.0f);
  float r = sycl::rint(m / step) * step;
  return v < 0.0f ? -r : r;
}
static inline uint32_t okey(float f) {
  const uint32_t u = sycl::bit_cast<uint32_t>(f);
  return (u >> 31) ? ~u : (u | 0x80000000u);
}

using dev_atomic_u32 = sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                                        sycl::access::address_space::global_space>;
using sys_atomic_u32 = sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::system,
                                        sycl::access::address_space::global_space>;
using loc_atomic_i32 = sycl::atomic_ref<int, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                                        sycl::access::address_space::local_space>;
using v8u16 = sycl::vec<uint16_t, 8>;
using v4u32 = sycl::vec<uint32_t, 4>;

static inline void set_fail(uint32_t* ctrl, uint32_t code) { dev_atomic_u32(ctrl[CTL_FAIL]).store(code); }
#if DLFD_PROF
#define PROF(i) do { if (it.get_local_linear_id() == 0 && tag == 500u) reinterpret_cast<uint64_t*>(P.scratch + OFF_PROF)[it.get_group(0) * 16 + (i)] = sycl::ext::oneapi::experimental::clock<sycl::ext::oneapi::experimental::clock_scope::sub_group>(); } while (0)
#define PROFS(i) do { if (it.get_local_linear_id() == 0 && tag == 500u) reinterpret_cast<uint64_t*>(P.scratch + OFF_PROF + NWG * 16 * 8)[it.get_group(0) * 16 + (i)] = sycl::ext::oneapi::experimental::clock<sycl::ext::oneapi::experimental::clock_scope::sub_group>(); } while (0)
#else
#define PROF(i) do {} while (0)
#define PROFS(i) do {} while (0)
#endif

static inline void grid_sync(sycl::nd_item<1>& it, uint32_t* ctrl, uint32_t code) {
  sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::device);
  sycl::group_barrier(it.get_group());
  if (it.get_local_linear_id() == 0) {
    dev_atomic_u32 c(ctrl[CTL_BAR]);
    uint32_t prev = c.fetch_add(1u, sycl::memory_order::acq_rel);
    uint32_t target = (prev | (uint32_t)(NWG - 1)) + 1u;
    uint32_t spins = 0;
    while ((int32_t)(c.load(sycl::memory_order::acquire) - target) < 0) {
      if (++spins > SPIN_LIMIT) { set_fail(ctrl, code); break; }
    }
  }
  sycl::group_barrier(it.get_group());
  sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::device);
}

static inline void wg_bar(sycl::nd_item<1>& it);
// Split hand-off: arrive = release fence + WG barrier + leader fetch_add; the caller
// then issues the NEXT stage's fixed-address weight loads (register preloads; a release fence would drain
// them, so they come after the arrive), and only then waits. The wait ends with an SLM-only barrier so the
// preloads stay in flight (a WG never reads a hand-off payload line before the wait that publishes it in
// the same launch, so its L1 holds no stale copy; lid 0's acquire poll observed every producer's release).
static inline uint32_t grid_arrive(sycl::nd_item<1>& it, uint32_t* ctrl) {
  sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::device);
  sycl::group_barrier(it.get_group());
  uint32_t target = 0;
  if (it.get_local_linear_id() == 0) {
    dev_atomic_u32 c(ctrl[CTL_BAR]);
    const uint32_t prev = c.fetch_add(1u, sycl::memory_order::acq_rel);
    target = (prev | (uint32_t)(NWG - 1)) + 1u;
  }
  return target;
}
static inline void grid_wait(sycl::nd_item<1>& it, uint32_t* ctrl, uint32_t target, uint32_t code) {
  if (it.get_local_linear_id() == 0) {
    dev_atomic_u32 c(ctrl[CTL_BAR]);
    uint32_t spins = 0;
    while ((int32_t)(c.load(sycl::memory_order::acquire) - target) < 0) {
      if (++spins > SPIN_LIMIT) { set_fail(ctrl, code); break; }
    }
  }
  wg_bar(it);
}
static inline void wg_bar(sycl::nd_item<1>& it) {
#if defined(__SYCL_DEVICE_ONLY__)
  (void)it;
  __spirv_ControlBarrier(__spv::Scope::Workgroup, __spv::Scope::Workgroup,
                         __spv::MemorySemanticsMask::AcquireRelease | __spv::MemorySemanticsMask::WorkgroupMemory);
#else
  sycl::group_barrier(it.get_group());
#endif
}

static inline int wg_excl_scan(sycl::nd_item<1>& it, int v, int* scr) {
  auto sg = it.get_sub_group();
  const int sgid = sg.get_group_linear_id();
  const int lane = sg.get_local_linear_id();
  const int incl = sycl::inclusive_scan_over_group(sg, v, sycl::plus<int>());
  if (lane == SGS - 1) scr[sgid] = incl;
  wg_bar(it);
  int part = (lane < sgid ? scr[lane] : 0) + (lane + 16 < sgid ? scr[lane + 16] : 0);
  part = sycl::reduce_over_group(sg, part, sycl::plus<int>());
  wg_bar(it);
  return part + incl - v;
}

// 16 fp8 weights (one 16 B load) dotted with 16 consecutive floats (raw: value / 256)
static inline float dot16(const v4u32& w4, const float* x) {
  float acc = 0.f;
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    float f[4];
    fp8x4(w4[q], f);
#pragma unroll
    for (int b = 0; b < 4; ++b) acc += x[q * 4 + b] * f[b];
  }
  return acc;
}
// decoded weights (16 floats) dotted with 16 consecutive floats
static inline float dotf16(const float* wf, const float* x) {
  float acc = 0.f;
#pragma unroll
  for (int b = 0; b < 16; ++b) acc += x[b] * wf[b];
  return acc;
}
static inline void dec16(const v4u32& w4, float* wf) {
#pragma unroll
  for (int q = 0; q < 4; ++q) fp8x4(w4[q], wf + q * 4);
}
static inline float dotf16h(const float* wf, const sycl::half* x) {
  const sycl::vec<sycl::half, 8> a = *reinterpret_cast<const sycl::vec<sycl::half, 8>*>(x);
  const sycl::vec<sycl::half, 8> b = *reinterpret_cast<const sycl::vec<sycl::half, 8>*>(x + 8);
  float acc = 0.f;
#pragma unroll
  for (int j = 0; j < 8; ++j) acc += (float)a[j] * wf[j];
#pragma unroll
  for (int j = 0; j < 8; ++j) acc += (float)b[j] * wf[8 + j];
  return acc;
}

// Lane-interleaved SLM layouts (conflict-free: element j of all 16 lanes is contiguous).
// perm16: floats read by lane l as x[256 b + 16 l + j], j < 16  ->  stored at 256 b + 16 j + l.
static inline int perm16(int i) { return (i & ~255) | ((i & 15) << 4) | ((i >> 4) & 15); }
// permb: bf16 read by lane l as x[256 b + 16 l + j] in dword pairs  ->  u16 index 256 b + 32 (j/2) + 2 l + (j&1)
static inline int permb(int i) { return (i & ~255) | (((i >> 1) & 7) << 5) | (((i >> 4) & 15) << 1) | (i & 1); }
// permd: bf16 read by lane l as x[128 b + 8 l + j], j < 8, in dword pairs -> u16 index 128 b + 32 (j/2) + 2 l + (j&1)
static inline int permd(int i) { return (i & ~127) | (((i >> 1) & 3) << 5) | (((i >> 3) & 15) << 1) | (i & 1); }
// 16 decoded weights dotted with a perm16 float slice: x_j at base[16 j + lane]
static inline float dotp16(const float* wf, const float* base, int lane) {
  float acc = 0.f;
#pragma unroll
  for (int j = 0; j < 16; ++j) acc += base[16 * j + lane] * wf[j];
  return acc;
}

// fp4 (e2m1, per-16 e4m3 scale) round trip, the 16 lanes form one block
static inline float fp4_rt(sycl::sub_group sg, float x) {
  float am = sycl::reduce_over_group(sg, sycl::fabs(x), sycl::maximum<float>());
  float sc = sycl::fmin(sycl::fmax(am * (1.0f / 6.0f), 0.001953125f), 448.0f);
  sc = q_e4m3(sc);
  const float v = sycl::fmin(sycl::fmax(x / sc, -6.0f), 6.0f);
  return rbf(round_e2m1(v) * sc);
}

// gemma RMSNorm of heads of hd elements held one per thread (thread lid -> head lid / hd)
static inline float head_norm(sycl::nd_item<1>& it, float x, int hd, float wf, float* S, bool active) {
  auto sg = it.get_sub_group();
  const int sgid = sg.get_group_linear_id();
  const int lane = sg.get_local_linear_id();
  float ss = active ? x * x : 0.f;
  ss = sycl::reduce_over_group(sg, ss, sycl::plus<float>());
  if (lane == 0) S[S_SM + sgid] = ss;
  wg_bar(it);
  float y = 0.f;
  if (active) {
    const int per = hd / SGS;
    const int h0 = (sgid / per) * per;
    float t = 0.f;
    for (int j = 0; j < per; ++j) t += S[S_SM + h0 + j];
    const float r = 1.0f / sycl::sqrt(t / (float)hd + EPS);
    y = rbf((x * r) * (1.0f + wf));
  }
  wg_bar(it);
  return y;
}

// neox MRoPE value of element d (< 64 rotated) of a head held at S[xo + d], with the thread's cos/sin
static inline float rope_bf(const float* S, int xo, int d, float c, float s) {
  const float x = S[xo + d];
  if (d >= 64) return x;
  if (d < 32) return rbf(rbf(x * c) - rbf(S[xo + d + 32] * s));
  return rbf(rbf(x * c) + rbf(S[xo + d - 32] * s));
}
static inline float rope_idx(const float* S, int xo, int d, float c, float s) {
  const float x = S[xo + d];
  if (d >= 64) return x;
#if IDX_ROPE_FP32
  if (d < 32) return rbf(x * c - S[xo + d + 32] * s);
  return rbf(x * c + S[xo + d - 32] * s);
#else
  c = rbf(c); s = rbf(s);
  if (d < 32) return rbf(rbf(x * c) - rbf(S[xo + d + 32] * s));
  return rbf(rbf(x * c) + rbf(S[xo + d - 32] * s));
#endif
}

// per-row dynamic fp8 quant (e4m3) of R bf16 vectors of length n (row pitch n) -> floats at S[dst + r*n]
// (the e4m3 grid values); scales -> S[scd + r]. Max via SG reduce + SLM (order-free).
static inline void quant_rows_f(sycl::nd_item<1>& it, const uint16_t* src, int n, int R, float* S, int dst, int scd) {
  const int lid = it.get_local_linear_id();
  auto sg = it.get_sub_group();
  const int sgid = sg.get_group_linear_id();
  const int lane = sg.get_local_linear_id();
#pragma unroll
  for (int r = 0; r < MR; ++r) {
    if (r < R) {
      float mx = 0.f;
      for (int i = lid; i < n; i += WGS) {
        const float v = bf2f(src[r * n + i]);
        S[dst + r * n + i] = v;
        mx = sycl::fmax(mx, sycl::fabs(v));
      }
      mx = sycl::reduce_over_group(sg, mx, sycl::maximum<float>());
      if (lane == 0) S[S_SM + 256 + r * 32 + sgid] = mx;
    }
  }
  wg_bar(it);
  if (lid < R) {
    float m = S[S_SM + 256 + lid * 32];
    for (int q = 1; q < NSG; ++q) m = sycl::fmax(m, S[S_SM + 256 + lid * 32 + q]);
    S[scd + lid] = sycl::fmax(m / 448.0f, 1e-10f);
  }
  wg_bar(it);
  for (int r = 0; r < R; ++r) {
    const float scale = S[scd + r];
    for (int i = lid; i < n; i += WGS) {
      const float q = sycl::fmin(sycl::fmax(S[dst + r * n + i] / scale, -448.0f), 448.0f);
      S[dst + r * n + i] = q_e4m3(q);
    }
  }
  wg_bar(it);
}
// same, input floats already in S[dst + r*n] (in place)
static inline void quant_rows_inplace(sycl::nd_item<1>& it, int n, int R, float* S, int dst, int scd) {
  const int lid = it.get_local_linear_id();
  auto sg = it.get_sub_group();
  const int sgid = sg.get_group_linear_id();
  const int lane = sg.get_local_linear_id();
#pragma unroll
  for (int r = 0; r < MR; ++r) {
    if (r < R) {
      float mx = 0.f;
      for (int i = lid; i < n; i += WGS) mx = sycl::fmax(mx, sycl::fabs(S[dst + r * n + i]));
      mx = sycl::reduce_over_group(sg, mx, sycl::maximum<float>());
      if (lane == 0) S[S_SM + 256 + r * 32 + sgid] = mx;
    }
  }
  wg_bar(it);
  if (lid < R) {
    float m = S[S_SM + 256 + lid * 32];
    for (int q = 1; q < NSG; ++q) m = sycl::fmax(m, S[S_SM + 256 + lid * 32 + q]);
    S[scd + lid] = sycl::fmax(m / 448.0f, 1e-10f);
  }
  wg_bar(it);
  for (int r = 0; r < R; ++r) {
    const float scale = S[scd + r];
    for (int i = lid; i < n; i += WGS) {
      const float q = sycl::fmin(sycl::fmax(S[dst + r * n + i] / scale, -448.0f), 448.0f);
      S[dst + r * n + i] = q_e4m3(q);
    }
  }
  wg_bar(it);
}
// per-row quant of bf16 rows (pitch n) into halves at H[r*n + i] (exact e4m3 grid values)
static inline void quant_rows_h(sycl::nd_item<1>& it, const uint16_t* src, int n, int R, float* S, sycl::half* H, int scd) {
  const int lid = it.get_local_linear_id();
  auto sg = it.get_sub_group();
  const int sgid = sg.get_group_linear_id();
  const int lane = sg.get_local_linear_id();
#pragma unroll
  for (int r = 0; r < MR; ++r) {
    if (r < R) {
      float mx = 0.f;
      for (int i = lid; i < n; i += WGS) mx = sycl::fmax(mx, sycl::fabs(bf2f(src[r * n + i])));
      mx = sycl::reduce_over_group(sg, mx, sycl::maximum<float>());
      if (lane == 0) S[S_SM + 256 + r * 32 + sgid] = mx;
    }
  }
  wg_bar(it);
  if (lid < R) {
    float m = S[S_SM + 256 + lid * 32];
    for (int q = 1; q < NSG; ++q) m = sycl::fmax(m, S[S_SM + 256 + lid * 32 + q]);
    S[scd + lid] = sycl::fmax(m / 448.0f, 1e-10f);
  }
  wg_bar(it);
  for (int r = 0; r < R; ++r) {
    const float scale = S[scd + r];
    for (int i = lid; i < n; i += WGS) {
      const float q = sycl::fmin(sycl::fmax(bf2f(src[r * n + i]) / scale, -448.0f), 448.0f);
      H[r * n + i] = (sycl::half)q_e4m3(q);
    }
  }
  wg_bar(it);
}

// ---------------- HC stages (A / I and B / J) ----------------
// grouped gemma RMSNorm of every row's 4 x 2048 streams + DOWN (8 rows of [256][8192] per WG) + silu
// -> gout[r][256]; inject logit partials -> injout[r][wg][4]; the WG's own 4 x 64 normed columns of every
// row -> S[S_NW + r*256 + s*64 + c]. Rows are processed 4 at a time (normed rows as bf16 in SLM).
// DOWN weight rows of this SG (row wg*8 + sgid/4, K quarter sgid%4): 16 x 16 B per lane (register preload)
static inline void hc_down_load(sycl::nd_item<1>& it, const uint16_t* wdown, v8u16 (&wv)[16]) {
  auto sg = it.get_sub_group();
  const int sgid = sg.get_group_linear_id();
  const int lane = sg.get_local_linear_id();
  const uint16_t* wr = wdown + (size_t)(it.get_group(0) * 8 + sgid / 4) * HCN + (sgid % 4) * 2048 + lane * 8;
#pragma unroll
  for (int i = 0; i < 16; ++i) wv[i] = *reinterpret_cast<const v8u16*>(wr + i * 128);
}
static inline void hc_norm_down(sycl::nd_item<1>& it, int R, const uint16_t* src, const uint16_t* wn,
                                const uint16_t* wdown, const uint16_t* winj, float* S, uint16_t* gout, float* injout,
                                v8u16 (&wv)[16], bool preloaded) {
  const int lid = it.get_local_linear_id();
  const int wg = it.get_group(0);
  auto sg = it.get_sub_group();
  const int sgid = sg.get_group_linear_id();
  const int lane = sg.get_local_linear_id();
  uint16_t* XN = reinterpret_cast<uint16_t*>(S + S_BIG);   // [4][8192] bf16
  const int k0 = (sgid % 4) * 2048;
  const int base = lid * 16;
  const v8u16* pw = reinterpret_cast<const v8u16*>(wn + base);
  const v8u16 wa = pw[0], wb = pw[1];
  if (!preloaded) hc_down_load(it, wdown, wv);
  v8u16 ia = {0, 0, 0, 0, 0, 0, 0, 0}, ib = ia;
  if (sgid < HC) {
    const v8u16* p = reinterpret_cast<const v8u16*>(winj + (size_t)sgid * HCN + wg * 256 + lane * 16);
    ia = p[0]; ib = p[1];
  }
  const int strm = base / HS;
  const bool owncol = ((base % HS) / 64) == wg;
  const int ncol = strm * 64 + (base % 64);
  for (int g0 = 0; g0 < R; g0 += 4) {
    const int ng = sycl::min(4, R - g0);
#pragma unroll
    for (int rr = 0; rr < 4; ++rr) {
      if (rr < ng) {
        const v8u16* p = reinterpret_cast<const v8u16*>(src + (size_t)(g0 + rr) * HCN + base);
        const v8u16 a = p[0], b = p[1];
        float ss = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) { const float x = bf2f(a[i]); ss += x * x; }
#pragma unroll
        for (int i = 0; i < 8; ++i) { const float x = bf2f(b[i]); ss += x * x; }
        ss = sycl::reduce_over_group(sg, ss, sycl::plus<float>());
        if (lane == 0) S[S_SM + rr * 32 + sgid] = ss;
      }
    }
    wg_bar(it);
    if (lid < 16) {
      const int rr = lid / 4, s = lid % 4;
      if (rr < ng) {
        float t = 0.f;
        for (int j = 0; j < 8; ++j) t += S[S_SM + rr * 32 + s * 8 + j];
        S[S_SM + 128 + rr * 4 + s] = 1.0f / sycl::sqrt(t / (float)HS + EPS);
      }
    }
    wg_bar(it);
#pragma unroll
    for (int rr = 0; rr < 4; ++rr) {
      if (rr < ng) {
        const float rs = S[S_SM + 128 + rr * 4 + strm];
        // re-read (L1) instead of holding 64 floats across the barrier
        const v8u16* p = reinterpret_cast<const v8u16*>(src + (size_t)(g0 + rr) * HCN + base);
        const v8u16 xa = p[0], xb = p[1];
        v8u16 oa, ob;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          oa[i] = f2bf((bf2f(xa[i]) * rs) * (1.0f + bf2f(wa[i])));
          ob[i] = f2bf((bf2f(xb[i]) * rs) * (1.0f + bf2f(wb[i])));
        }
        {
          uint32_t* xw = reinterpret_cast<uint32_t*>(XN + rr * HCN);
#pragma unroll
          for (int m = 0; m < 4; ++m) {
            xw[permd(base + 2 * m) >> 1] = (uint32_t)oa[2 * m] | ((uint32_t)oa[2 * m + 1] << 16);
            xw[permd(base + 8 + 2 * m) >> 1] = (uint32_t)ob[2 * m] | ((uint32_t)ob[2 * m + 1] << 16);
          }
        }
        if (owncol) {
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            S[S_NW + (g0 + rr) * 256 + ncol + i] = bf2f(oa[i]);
            S[S_NW + (g0 + rr) * 256 + ncol + 8 + i] = bf2f(ob[i]);
          }
        }
      }
    }
    wg_bar(it);
    // DOWN: weight chunk i applied to every row of the group
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      float wf[8];
#pragma unroll
      for (int j = 0; j < 8; ++j) wf[j] = bf2f(wv[i][j]);
#pragma unroll
      for (int rr = 0; rr < 4; ++rr) {
        if (rr < ng) {
          const uint32_t* xp = reinterpret_cast<const uint32_t*>(XN + rr * HCN) + (k0 + i * 128) / 2 + lane;
#pragma unroll
          for (int m = 0; m < 4; ++m) {
            const uint32_t x2 = xp[m * 16];
            acc[rr] += sycl::bit_cast<float>(x2 << 16) * wf[2 * m];
            acc[rr] += sycl::bit_cast<float>(x2 & 0xffff0000u) * wf[2 * m + 1];
          }
        }
      }
    }
#pragma unroll
    for (int rr = 0; rr < 4; ++rr) {
      if (rr < ng) {
        const float t = sycl::reduce_over_group(sg, acc[rr], sycl::plus<float>());
        if (lane == 0) S[S_SM + 256 + rr * 32 + sgid] = t;
      }
    }
    if (sgid < HC) {
      const int k = wg * 256 + lane * 16;
#pragma unroll
      for (int rr = 0; rr < 4; ++rr) {
        if (rr < ng) {
          float a2 = 0.f;
#pragma unroll
          for (int j = 0; j < 8; ++j) a2 += bf2f(XN[rr * HCN + permd(k + j)]) * bf2f(ia[j]);
#pragma unroll
          for (int j = 0; j < 8; ++j) a2 += bf2f(XN[rr * HCN + permd(k + 8 + j)]) * bf2f(ib[j]);
          a2 = sycl::reduce_over_group(sg, a2, sycl::plus<float>());
          if (lane == 0) injout[((g0 + rr) * NWG + wg) * HC + sgid] = a2;
        }
      }
    }
    wg_bar(it);
    if (lid < 32) {
      const int rr = lid / 8, l = lid % 8;
      if (rr < ng) {
        const float* pp = S + S_SM + 256 + rr * 32 + l * 4;
        const float d = rbf(pp[0] + pp[1] + pp[2] + pp[3]);
        gout[(g0 + rr) * 256 + wg * 8 + l] = f2bf(silu(d / (float)HC));
      }
    }
    wg_bar(it);
  }
}
