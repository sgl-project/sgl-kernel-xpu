// SPDX-License-Identifier: Apache-2.0
// ============================================================================
// decoder_layer_full_decode -- ONE resident mono kernel per rank per call for a
// whole Qwen4 full-attention (QSA) decoder layer at decode (1 row), TP2, both
// all-reduces done inside the kernel (push-only Level Zero IPC mailbox, tagged
// words).
//
// Grid: 32 WG x 512 work-items (SG16), one WG per Xe core, all resident.
// Stages are separated by device-scope grid hand-offs (monotonic counter,
// cohort target from the fetch_add return value; no host per-call argument).
// Hand-offs that feed a weight-streaming stage are split into grid_arrive /
// grid_wait: the next stage's fixed-address weight rows are issued as register
// preloads after the arrive (its release fence would drain them if issued
// before), and grid_wait ends with an SLM-only barrier so they stay in flight.
// In-stage barriers that order SLM only use wg_bar for the same reason.
// The epoch (mailbox tag) is derived from a device launch counter the kernel
// itself advances -> capture-safe.
//
// Kernel properties: sub_group_size 16, work_group_size 512, grf_size 256
// (one 32-thread WG fills one Xe core; set in code -- a build-level GRF mode
// switch does not reach a plain-SYCL kernel). Scratch holds only activations,
// partials and control words; every weight is read from the input buffers.
//
// Weights: the five fp8 linear weights (qkv_proj, indexer index_qk_proj,
// o_proj, shared gate_up, shared down) are read as the model's own [N][K]
// row-major storage (K contiguous), no repacked or transposed copy. Their
// GEMVs use one sub-group per output row, lanes along K, 16 fp8 per lane per
// load (256 B per SG message, every 64 B line used whole and fetched once),
// lane-private fp32 accumulation, ONE reduce_over_group per row after the K
// loop, then the per-row weight scale and the per-token activation scale.
// Every weight stream is software-pipelined (KL_* loads in flight per thread).
//
//  A  attn HC: grouped gemma RMSNorm (every WG redundantly, SLM), DOWN rows
//     (8 per WG) + silu, inject-logit partials (256 cols per WG)  | sync 1
//  B  attn HC: UP rows of the WG's 64 hidden columns x 4 streams, sigmoid,
//     gate-weighted mean -> mixed                                 | sync 2
//  C  per-token fp8 quant of mixed; the 640 index rows + 4608 qkv rows
//     strided over the 1024 SGs (row G + 1024 i, index rows first in every
//     SG's order, row counts differ by at most one)               | sync 3
//  D  WG0 q gemma norm + mrope; WG1 k norm+mrope+fp4, v fp4, KV store;
//     WG2 index q norm+mrope; WG3 pending ring write + group compression.
//     D's C-independent operands are hoisted into SLM across the A->B and
//     B->C hand-offs                                              | sync 4
//  E  compressed-key MQA scores (relu head-sum), blocks split over WGs; each
//     WG also publishes the top-digit histogram of its own scores | sync 5
//  F  every WG: 4 x 8-bit radix top-512 select (ties -> lower block index),
//     then its 16 selected blocks (+ tail tokens on the last WG): GQA 8:1
//     partial attention, V staged in SLM                          | sync 6
//  G  merge partials (head x 64 dims per WG), bf16, sigmoid gate  | sync 7
//  H  per-token fp8 quant, o_proj rows 64 wg + sgid + 32 i, in-kernel AR#1 on
//     those cols, attn HC combine on those cols -> residual streams | sync 8
//  I  mlp HC: RMSNorm (redundant), DOWN rows, inject partials     | sync 9
//  J  mlp HC: UP -> mixed2 (own cols), router / shared-gate partial dots on
//     the own cols (PRT)                                          | sync 10
//  K  router sum (fixed order), top-8 renormalized softmax as 8 sub-group
//     argmax rounds (ties -> lower expert id), fp8 quant, routed w13
//     (expert = wg/4, quarter = wg%4), shared gate_up rows 16 wg + sgid/2
//     with a 2-SG K-split (interleaved 256 B chunks, fixed-order 2-way add)
//                                                                 | sync 11
//  L  routed w2 + shared down rows 64 wg + sgid + 32 i (K = 256 = one message
//     per row), combine in top-k order, sigmoid shared gate, in-kernel AR#2,
//     ffn HC combine -> out, residual
//
// Top-512 block select (F): pass 1 sums the 32 per-WG histograms published
// by E (exact integer sums, fixed WG order, identical on every WG and rank).
// For len <= WGS * SEL_E (8704 blocks) the keys stay in registers for passes
// 2-4 and the final compaction. Above that (long context, up to 131072 tokens
// and beyond; the score scratch SC is sized at alloc time from the run-time
// decode page-table width) a chunked path streams each thread's contiguous
// score range from global memory in 16-float (64 B) chunks; as soon as a
// pass's pivot bucket fits CAND_CAP it is compacted once into an SLM
// candidate list (key + owner work-item) and the remaining passes run on that
// list; only the final stable index write streams the scores again. Both
// paths select the same set in the same order: all keys above the K-th key,
// ties to the lower block index, output in block-index order.
//
// Numerics: MRoPE follows bf16 op semantics (sgl_kernel
// multimodal_rotary_embedding / torch apply_rotary_emb on bf16) -- each of the
// four products x*cos, x2*sin is rounded to bf16 before the add, for q, k,
// index q and the compressed keys; the fp4 scale is amax * (1/6) as in
// fake_quant_compressed_kv. The token-slot-table row stride is a run-time
// shape.
//
// Compile-time knobs (KL_* stream depths, PF_STEPS, DLFD_*; #ifndef defaults
// below, override by a #define before this point) change only how many loads
// are in flight and where prefetches are issued -- never the reduction order
// or the row ownership -- so every setting gives byte-identical results.
//
// Mailbox words: [bf16 << 16 | tag16] (one 32-bit system-scope store, no
// tear), tag = launch index % 65535 + 1, one region per all-reduce; every
// wait is bounded (sticky fail code in the control block, printed by the free
// hook). DLFD_PROF=1 compiles in per-stage sub-group-clock stamps.
//
// All cross-WG reductions are fixed order -> deterministic; AR sums are
// rank0 + rank1 on both ranks.
// ============================================================================

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <sycl/ext/oneapi/experimental/clock.hpp>
#include <sycl/ext/oneapi/experimental/prefetch.hpp>
#include <sycl/sycl.hpp>

#include "layer_config.h"
#ifndef DLFD_GRF
#define DLFD_GRF 256
#endif
#ifndef DLFD_WAIT_DRAIN
#define DLFD_WAIT_DRAIN 0
#endif
#ifndef DLFD_PF
#define DLFD_PF 1
#endif
#ifndef DLFD_PF_SEL
#define DLFD_PF_SEL 1
#endif
#ifndef DLFD_PF_D_BYTES
#define DLFD_PF_D_BYTES (2u << 20)
#endif
#ifndef DLFD_PF_D
#define DLFD_PF_D 1
#endif
#ifndef DLFD_PROF
#define DLFD_PROF 0
#endif
// DLFD_VERBOSE=1 prints the kernel's shapes at init and its control counters at free
#ifndef DLFD_VERBOSE
#define DLFD_VERBOSE 0
#endif
#ifndef DLFD_PF_D_DELAY
#define DLFD_PF_D_DELAY 0
#endif
#ifndef DLFD_PF_D_AT
#define DLFD_PF_D_AT 0  // 0 = m_up head prefetch in the D->E window; 1 = at the start of F
#endif
#ifndef DLFD_D_HOLD
#define DLFD_D_HOLD 1
#endif
#ifndef DLFD_QSPREAD
#define DLFD_QSPREAD 0  // 1 = one q head per WG on WGs 0,4..10; 0 = all 8 q heads on WG0
#endif

namespace dlfd {

constexpr int NWG = 32;
constexpr int WGS = 512;
constexpr int SGS = 16;
constexpr int NSG = WGS / SGS;

constexpr int HC = 4;
constexpr int HS = 2048;      // hidden per stream
constexpr int HCN = HC * HS;  // 8192
constexpr int LOWR = 256;     // HC low rank
constexpr int NH = 8, HD = 256;
constexpr int QKV_N = 4608;
constexpr int IDX_N = 640;
constexpr int IH = 4, ID = 128;
constexpr int NE = 256, TOPK = 8, EI = 256;  // experts, top-k, expert inter per rank
constexpr int BLOCK_TOPK = 512;
constexpr int CPAGE = 16;
constexpr int SEL_E = 17;  // elements per thread in the selection (capacity 8704)
constexpr int MAXBLK = WGS * SEL_E;
constexpr int PART_STRIDE = 260;  // m, l, pad, pad, o[256]
constexpr float EPS = 1e-6f;

constexpr uint32_t SPIN_LIMIT = 1u << 24;
// software-pipeline lookahead of the weight streams (loads in flight per thread): issuing more
// than the memory queue accepts only stalls the issuing thread, so each stage preloads this many
// inside the hand-off and streams the rest while it computes
#ifndef KL_DOWN
#define KL_DOWN 12
#endif
#ifndef KL_UP
#define KL_UP 4
#endif
#ifndef KL_O
#define KL_O 8
#endif
#ifndef KL_QKV
#define KL_QKV 12
#endif
#ifndef KL_W13
#define KL_W13 1  // rows issued before quant_vec's barrier
#endif
#ifndef KL_W2
#define KL_W2 4
#endif
static_assert(KL_DOWN >= 1 && KL_DOWN <= 16, "KL_DOWN in [1, 16] (16 loads per SG row slice)");
static_assert(KL_UP >= 1 && KL_UP <= 8, "KL_UP in [1, 8] (8 UP rows per SG)");
static_assert(KL_O >= 1 && KL_O <= 16, "KL_O in [1, 16] (16 o_proj rows per SG)");
static_assert(KL_QKV >= 1 && KL_QKV <= 16, "KL_QKV in [1, 16]");
static_assert(KL_W13 >= 1 && KL_W13 <= 4, "KL_W13 in [1, 4] (4 w13 rows per SG)");
static_assert(KL_W2 >= 1 && KL_W2 <= 16, "KL_W2 in [1, 16] (16 w2 rows per SG)");

// ---------------- scratch layout (bytes offsets in one device buffer) -------
constexpr size_t OFF_CTRL = 0;                                     // 4 KB control words
constexpr size_t OFF_G1 = 4096;                                    // u16[256]
constexpr size_t OFF_INJ1 = OFF_G1 + 512;                          // f32[4] (pad 64)
constexpr size_t OFF_MIX1 = OFF_INJ1 + NWG * HC * 4;               // u16[2048]
constexpr size_t OFF_QKV = OFF_MIX1 + 4096;                        // u16[4608]
constexpr size_t OFF_IDX = OFF_QKV + 9216;                         // u16[640]
constexpr size_t OFF_Q = OFF_IDX + 1280;                           // u16[2048]
constexpr size_t OFF_IQ = OFF_Q + 4096;                            // u16[512]
constexpr size_t OFF_PART = OFF_IQ + 1024;                         // f32[32][8][260]
constexpr size_t OFF_ATT = OFF_PART + NWG * NH * PART_STRIDE * 4;  // u16[2048]
constexpr size_t OFF_RES2 = OFF_ATT + 4096;                        // u16[8192]
constexpr size_t OFF_G2 = OFF_RES2 + 16384;                        // u16[256]
constexpr size_t OFF_INJ2 = OFF_G2 + 512;                          // f32[4]
constexpr size_t OFF_MIX2 = OFF_INJ2 + NWG * HC * 4;               // u16[2048]
constexpr size_t OFF_RP = OFF_MIX2 + 4096;                         // f32[32][256]
constexpr size_t OFF_SGP = OFF_RP + NWG * NE * 4;                  // f32[32]
constexpr size_t OFF_ACT = OFF_SGP + 128;                          // u16[8][256]
constexpr size_t OFF_ACTSH = OFF_ACT + 4096;                       // u16[256]
constexpr size_t OFF_PQ = OFF_ACTSH + 1024;                        // f32[4][4608] qkv K-group partials
constexpr size_t OFF_PI = OFF_PQ + 4 * QKV_N * 4;                  // f32[32][640] index K-slice partials
constexpr size_t OFF_XSC = OFF_PI + NWG * IDX_N * 4;               // f32 activation scale of the front projections
constexpr size_t OFF_SGU = OFF_XSC + 64;                           // u16[512] shared gate_up outputs
constexpr size_t OFF_PROF = OFF_SGU + 1024;                        // u64[32][32]
constexpr size_t OFF_HG = OFF_PROF + NWG * 32 * 8 + 4096;          // i32[32][256] per-WG pass-1 score histograms
constexpr size_t OFF_SC = OFF_HG + NWG * 256 * 4;                  // f32[sc_alloc] (run-time sized, 64 B aligned)
constexpr int SC_CHUNK = 16;                                       // floats per chunk in the long-context select
// floats of SC for a capacity of `cap` blocks: every thread's chunk-rounded range stays inside
static inline size_t sc_alloc_floats(int cap) {
  const int e = ((cap + WGS - 1) / WGS + SC_CHUNK - 1) / SC_CHUNK * SC_CHUNK;
  const size_t n = (size_t)WGS * (size_t)(e > SEL_E ? e : SEL_E);
  return n > (size_t)cap ? n : (size_t)cap;
}
static inline size_t scratch_bytes(int cap) {
  return OFF_SC + sc_alloc_floats(cap) * 4 + 4096;
}

// control words (uint32 index into CTRL), each on its own 64 B line
constexpr int CTL_LAUNCH = 0;
constexpr int CTL_BAR = 16;
constexpr int CTL_FAIL = 32;

// ---------------- SLM layout (floats) ----------------
constexpr int SA = 0;          // 8192: normed streams / coldot reduction scratch
constexpr int SX = 8192;       // 2048: activation vector (quantized) / q heads
constexpr int SB = SX + 2048;  // 4096: small per-stage arrays
constexpr int SM = SB + 4096;  // 256 : scalars
constexpr int SCK = SM + 256;  // CAND_CAP: u32 candidate keys of the chunked select
#ifndef CAND_CAP
#define CAND_CAP 4096
#endif
constexpr int SCO = SCK + CAND_CAP;  // CAND_CAP: owner work-item of each candidate
// D-operand hoist region (WGs 0..3 only; no other stage touches it). Filled across the
// A->B and B->C hand-off windows from loads issued one stage earlier, so D reads on-chip data.
constexpr int SP = SCO + CAND_CAP;
constexpr int SP_NW = SP;            // 512 : D norm weight of element d (float of the bf16)
constexpr int SP_SC = SP_NW + 512;   // 2048: per-thread fp8 output-channel scales (WG0: 4 / thread)
constexpr int SP_CS = SP_SC + 2048;  // 64  : MRoPE cos[32] | sin[32] at pos3 (float of the bf16)
constexpr int SP_CG = SP_CS + 64;    // 64  : MRoPE cos | sin at the compress group's position (WG3)
constexpr int SP_KS = SP_CG + 64;    // 512 : key_state rows of group_locs[0..3] (pre-step values, WG3)
constexpr int SP_I = SP_KS + 512;    // 64 ints: [0] out_loc [1] ring [2] write_loc [3..6] group_locs
                                     //          [8..10] group rope position [16..47] axis_map
constexpr int SLM_F = SP_I + 64;
constexpr int NDWG = DLFD_QSPREAD ? 11 : 4;  // work-groups with D work (0..3, + 4..10 q heads)
constexpr int SLM_I = 1024;                  // ints: SEL[512], HIST[256], misc
constexpr int I_SEL = 0, I_HIST = 512, I_MISC = 768, I_TOK = 800;

struct Ptrs {
  const uint8_t* w_qkv;
  const float* s_qkv;
  const uint8_t* w_o;
  const float* s_o;
  const uint8_t* w13;
  const uint8_t* w2;
  const float* s13;
  const float* s2;
  const uint16_t* w_gate;
  const uint8_t* w_sgu;
  const float* s_sgu;
  const uint8_t* w_sdn;
  const float* s_sdn;
  const uint16_t* w_sgate;
  const uint16_t* q_norm;
  const uint16_t* k_norm;
  const uint8_t* w_idx;
  const float* s_idx;
  const uint16_t* iq_norm;
  const uint16_t* ik_norm;
  const uint16_t* a_hcn;
  const uint16_t* a_down;
  const uint16_t* a_up;
  const uint16_t* a_inj;
  const uint16_t* m_hcn;
  const uint16_t* m_down;
  const uint16_t* m_up;
  const uint16_t* m_inj;
  const uint16_t* cossin;
  const int64_t* axis_map;
  const int64_t* positions;
  const uint16_t* hidden;
  uint16_t* k_cache;
  uint16_t* v_cache;
  uint16_t* key_state;
  int64_t* rope_pos;
  uint16_t* comp_k;
  const int32_t* a_seqlen;
  const int32_t* a_tok2b;
  const int32_t* a_slot;
  const int32_t* i_seqlen;
  const int32_t* write_locs;
  const int32_t* page_table;
  const int32_t* dec_len;
  const int32_t* dec_lpos;
  const int64_t* ring_slots;
  const int64_t* group_locs;
  const int64_t* out_loc;
  uint16_t* out;
  uint16_t* state;
  uint8_t* scratch;
  uint32_t* mb_own;
  uint32_t* mb_peer;
  int rank;
  int slot_stride;  // token-slot-table row stride (run-time shape)
  int sc_cap;       // score scratch capacity in blocks (run-time shape)
};

// ---------------- numeric helpers ----------------
static inline float bf2f(uint32_t h) {
  return sycl::bit_cast<float>(h << 16);
}
static inline uint16_t f2bf(float f) {
  uint32_t u = sycl::bit_cast<uint32_t>(f);
  if ((u & 0x7fffffffu) > 0x7f800000u) return 0x7fc0;
  u += 0x7fffu + ((u >> 16) & 1u);
  return (uint16_t)(u >> 16);
}
static inline float rbf(float f) {
  return bf2f(f2bf(f));
}
// e4m3 byte -> value / 256 (exact, via the fp16 bit pattern)
static inline float fp8d(uint32_t b) {
  uint16_t h = (uint16_t)(((b & 0x80u) << 8) | ((b & 0x7fu) << 7));
  return (float)sycl::bit_cast<sycl::half>(h);
}
// 4 e4m3 bytes of one word -> 4 floats (value / 256), byte b -> f[b]
static inline void fp8x4(uint32_t w, float* f) {
  const uint32_t e = w & 0x00ff00ffu, o = (w >> 8) & 0x00ff00ffu;
  const uint32_t he = ((e & 0x00800080u) << 8) | ((e & 0x007f007fu) << 7);
  const uint32_t ho = ((o & 0x00800080u) << 8) | ((o & 0x007f007fu) << 7);
  const sycl::vec<float, 2> fe = sycl::bit_cast<sycl::vec<sycl::half, 2>>(he).convert<float>();
  const sycl::vec<float, 2> fv2 = sycl::bit_cast<sycl::vec<sycl::half, 2>>(ho).convert<float>();
  f[0] = fe[0];
  f[1] = fv2[0];
  f[2] = fe[1];
  f[3] = fv2[1];
}
// round to the e4m3 grid (RNE), input already clamped to [-448, 448]
static inline float q_e4m3(float v) {
  float a = sycl::fabs(v);
  if (a < 0.015625f) return sycl::rint(v * 512.0f) * (1.0f / 512.0f);
  uint32_t u = sycl::bit_cast<uint32_t>(v);
  u += 0x7ffffu + ((u >> 20) & 1u);
  u &= 0xfff00000u;
  return sycl::bit_cast<float>(u);
}
static inline float sigm(float x) {
  return 1.0f / (1.0f + sycl::exp(-x));
}
static inline float silu(float x) {
  return x / (1.0f + sycl::exp(-x));
}
static inline float round_e2m1(float v) {
  float m = sycl::fabs(v);
  float step = m < 2.0f ? 0.5f : (m < 4.0f ? 1.0f : 2.0f);
  float r = sycl::rint(m / step) * step;
  return v < 0.0f ? -r : r;
}

using dev_atomic_u32 = sycl::atomic_ref<
    uint32_t,
    sycl::memory_order::relaxed,
    sycl::memory_scope::device,
    sycl::access::address_space::global_space>;
using sys_atomic_u32 = sycl::atomic_ref<
    uint32_t,
    sycl::memory_order::relaxed,
    sycl::memory_scope::system,
    sycl::access::address_space::global_space>;
using loc_atomic_i32 = sycl::atomic_ref<
    int,
    sycl::memory_order::relaxed,
    sycl::memory_scope::work_group,
    sycl::access::address_space::local_space>;

static inline void set_fail(uint32_t* ctrl, uint32_t code) {
  dev_atomic_u32(ctrl[CTL_FAIL]).store(code);
}

// grid hand-off: all WGs arrive, cohort target from the fetch_add return value
static inline void grid_sync(sycl::nd_item<1>& it, uint32_t* ctrl, uint32_t code) {
  sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::device);
  sycl::group_barrier(it.get_group());
  if (it.get_local_linear_id() == 0) {
    dev_atomic_u32 c(ctrl[CTL_BAR]);
    uint32_t prev = c.fetch_add(1u, sycl::memory_order::acq_rel);
    uint32_t target = (prev | (uint32_t)(NWG - 1)) + 1u;
    uint32_t spins = 0;
    while ((int32_t)(c.load(sycl::memory_order::acquire) - target) < 0) {
      if (++spins > SPIN_LIMIT) {
        set_fail(ctrl, code);
        break;
      }
    }
  }
  sycl::group_barrier(it.get_group());
  sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::device);
}

// In-WG barrier with SLM-only memory semantics:
// sycl::group_barrier also fences global memory, which waits for outstanding global loads and so
// kills register preloads in flight. Used only where the barrier orders SLM traffic alone.
static inline void wg_bar(sycl::nd_item<1>& it) {
#if defined(__SYCL_DEVICE_ONLY__)
  (void)it;
  __spirv_ControlBarrier(
      __spv::Scope::Workgroup,
      __spv::Scope::Workgroup,
      __spv::MemorySemanticsMask::AcquireRelease | __spv::MemorySemanticsMask::WorkgroupMemory);
#else
  sycl::group_barrier(it.get_group());
#endif
}
// Split hand-off: arrive = release fence + WG barrier + leader fetch_add (the signal);
// the caller then issues the NEXT stage's fixed-address weight loads (register preloads), and
// only then waits. A release fence drains the thread's outstanding loads, so preloads must come
// after the arrive, never before it. Same counter and cohort target
// as grid_sync, so arrive+wait and grid_sync can be mixed freely.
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
      if (++spins > SPIN_LIMIT) {
        set_fail(ctrl, code);
        break;
      }
    }
  }
#if DLFD_WAIT_DRAIN
  sycl::group_barrier(it.get_group());
  sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::device);
#else
  // no drain: an SLM-only barrier keeps this WG's register preloads in flight past the wait.
  // Safe without the device acquire fence: a WG
  // never touches a hand-off payload line before the wait that publishes it in the same launch,
  // so its L1 holds no stale copy (L1 starts clean every launch); lid0's acquire poll has
  // already observed every producer's release.
  wg_bar(it);
#endif
}

using v8u16 = sycl::vec<uint16_t, 8>;
using v4u32 = sycl::vec<uint32_t, 4>;

// WG max of v >= 0 over all 512 work-items via SG reduce + SLM + wg_bar (exact: max is
// order-independent). The region S[SM+128..+32) is reused only after the caller's next barrier.
static inline float wg_max(sycl::nd_item<1>& it, float v, float* S) {
  auto sg = it.get_sub_group();
  v = sycl::reduce_over_group(sg, v, sycl::maximum<float>());
  if (sg.get_local_linear_id() == 0) S[SM + 128 + sg.get_group_linear_id()] = v;
  wg_bar(it);
  float m = S[SM + 128];
#pragma unroll
  for (int q = 1; q < NSG; ++q)
    m = sycl::fmax(m, S[SM + 128 + q]);
  return m;
}

// Exclusive WG scan of v (512 work-items) with an SG scan + SLM partials + SLM-only
// barriers (wg_bar), so outstanding global loads/prefetches are not drained. scr: 32 ints.
static inline int wg_excl_scan(sycl::nd_item<1>& it, int v, int* scr) {
  auto sg = it.get_sub_group();
  const int sgid = sg.get_group_linear_id();
  const int lane = sg.get_local_linear_id();
  const int incl = sycl::inclusive_scan_over_group(sg, v, sycl::plus<int>());
  if (lane == SGS - 1) scr[sgid] = incl;
  wg_bar(it);
  int part = (lane < sgid ? scr[lane] : 0) + (lane + 16 < sgid ? scr[lane + 16] : 0);
  part = sycl::reduce_over_group(sg, part, sycl::plus<int>());
  wg_bar(it);  // scr may be reused right after
  return part + incl - v;
}

// L2 (LLC) prefetch of [p, p + bytes): work-item `idx` of `n` takes 64 B lines idx, idx + n, ...
static inline void pf_span(const void* p, size_t bytes, int idx, int n) {
  namespace syclex = sycl::ext::oneapi::experimental;
  for (size_t off = (size_t)idx * 64u; off < bytes; off += (size_t)n * 64u)
    syclex::prefetch((void*)((const uint8_t*)p + off), 64, syclex::properties{syclex::prefetch_hint_L2});
}

// L2 (LLC) prefetch schedule of the fixed-address weights of stages H..L, issued one
// 1 MB step at a time (one 64 B line per work-item, 16384 work-items) at points of D..G where
// DRAM is idle and the issuing threads have few loads queued, so the prefetch does not stall
// them. Steps in consumption order: o_proj 0-3, m_down 4-7, m_up 8-11, router 12, shared
// gate_up 13, shared down 14 (half step).
#ifndef PF_STEPS
#define PF_STEPS 15  // 0 = no hand-off L2 prefetch; 15 = every step (o_proj .. shared down)
#endif
static_assert(PF_STEPS >= 0 && PF_STEPS <= 15, "PF_STEPS in [0, 15]");
static inline void pf_step(const Ptrs& P, int m, int g) {
  namespace syclex = sycl::ext::oneapi::experimental;
  const uint8_t* base;
  size_t off = (size_t)g * 64u;
  if (m < 4) {
    base = P.w_o;
    off += (size_t)m << 20;
  } else if (m < 8) {
    base = reinterpret_cast<const uint8_t*>(P.m_down);
    off += (size_t)(m - 4) << 20;
  } else if (m < 12) {
    base = reinterpret_cast<const uint8_t*>(P.m_up);
    off += (size_t)(m - 8) << 20;
  } else if (m == 12)
    base = reinterpret_cast<const uint8_t*>(P.w_gate);
  else if (m == 13)
    base = P.w_sgu;
  else if (m == 14) {
    base = P.w_sdn;
    if (g >= 8192) return;
  } else
    return;
  syclex::prefetch((void*)(base + off), 64, syclex::properties{syclex::prefetch_hint_L2});
}

// ---------------- WG building blocks ----------------

// Gemma/HC grouped RMSNorm of the 4 x 2048 streams of `src` (bf16) into SLM A
// (bf16-rounded floats). Every WG computes it redundantly.
static inline void hc_norm_wg(sycl::nd_item<1>& it, const uint16_t* src, const uint16_t* w, float* S) {
  const int lid = it.get_local_linear_id();
  auto sg = it.get_sub_group();
  const int sgid = sg.get_group_linear_id();
  const int lane = sg.get_local_linear_id();
  float v[16];
  float ss = 0.f;
  const int base = lid * 16;
  // the norm weight loads are issued together with the activation loads (one round trip)
  const sycl::vec<uint16_t, 8>* pw = reinterpret_cast<const sycl::vec<uint16_t, 8>*>(w + base);
  const sycl::vec<uint16_t, 8> wa = pw[0], wb = pw[1];
  {
    const sycl::vec<uint16_t, 8>* p = reinterpret_cast<const sycl::vec<uint16_t, 8>*>(src + base);
    sycl::vec<uint16_t, 8> a = p[0], b = p[1];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      v[i] = bf2f(a[i]);
      v[8 + i] = bf2f(b[i]);
    }
  }
#pragma unroll
  for (int i = 0; i < 16; ++i)
    ss += v[i] * v[i];
  ss = sycl::reduce_over_group(sg, ss, sycl::plus<float>());
  if (lane == 0) S[SB + sgid] = ss;
  wg_bar(it);
  if (lid < HC) {
    float t = 0.f;
    for (int j = 0; j < 8; ++j)
      t += S[SB + lid * 8 + j];
    S[SM + lid] = 1.0f / sycl::sqrt(t / (float)HS + EPS);
  }
  wg_bar(it);
  const float r = S[SM + base / HS];
  {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      S[SA + base + i] = rbf((v[i] * r) * (1.0f + bf2f(wa[i])));
      S[SA + base + 8 + i] = rbf((v[8 + i] * r) * (1.0f + bf2f(wb[i])));
    }
  }
  wg_bar(it);
}

// HC DOWN weight rows of this SG (row wg*8 + sgid/4, K quarter sgid%4): 16 x 16 B per lane.
// Issued as a register preload (before the norm / inside the previous hand-off).
static inline const uint16_t* hc_down_row(sycl::nd_item<1>& it, const uint16_t* wdown) {
  const int wg = it.get_group(0);
  auto sg = it.get_sub_group();
  const int sgid = sg.get_group_linear_id();
  const int lane = sg.get_local_linear_id();
  const int row = wg * 8 + sgid / 4;
  const int k0 = (sgid % 4) * 2048;
  return wdown + (size_t)row * HCN + k0 + lane * 8;
}
// the first L of the 16 loads (register preload)
template <int L>
static inline void hc_down_load(sycl::nd_item<1>& it, const uint16_t* wdown, v8u16* wv) {
  const uint16_t* wr = hc_down_row(it, wdown);
#pragma unroll
  for (int i = 0; i < L; ++i)
    wv[i] = *reinterpret_cast<const v8u16*>(wr + i * 128);
}

// HC DOWN (8 rows of [256][8192] per WG, 4 SGs per row) + silu -> g (global),
// plus the inject logit of stream wg (WG 0..3). wv = the preloaded DOWN rows.
template <int L>
static inline void hc_down_wg(
    sycl::nd_item<1>& it,
    const uint16_t* wdown,
    v8u16* wv,
    const uint16_t* winj,
    float* S,
    uint16_t* gout,
    float* injout) {
  const int lid = it.get_local_linear_id();
  const int wg = it.get_group(0);
  auto sg = it.get_sub_group();
  const int sgid = sg.get_group_linear_id();
  const int lane = sg.get_local_linear_id();
  // inject rows first (small), then the DOWN stream: rows L.. are issued while rows 0.. are consumed
  sycl::vec<uint16_t, 8> ia = {0, 0, 0, 0, 0, 0, 0, 0}, ib = ia;
  if (sgid < HC) {
    const sycl::vec<uint16_t, 8>* p =
        reinterpret_cast<const sycl::vec<uint16_t, 8>*>(winj + (size_t)sgid * HCN + wg * 256 + lane * 16);
    ia = p[0];
    ib = p[1];
  }
  {
    const int k0 = (sgid % 4) * 2048;
    const uint16_t* wr = hc_down_row(it, wdown);
    float acc = 0.f;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      if (i + L < 16) wv[i + L] = *reinterpret_cast<const v8u16*>(wr + (i + L) * 128);
      const float* xs = S + SA + k0 + lane * 8 + i * 128;
#pragma unroll
      for (int j = 0; j < 8; ++j)
        acc += xs[j] * bf2f(wv[i][j]);
    }
    acc = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
    if (lane == 0) S[SB + sgid] = acc;
  }
  if (sgid < HC) {
    // inject logit partial of stream sgid over k in [256 wg, 256 wg + 256)
    const int k = wg * 256 + lane * 16;
    const sycl::vec<uint16_t, 8> a = ia, b = ib;
    float acc = 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j)
      acc += S[SA + k + j] * bf2f(a[j]);
#pragma unroll
    for (int j = 0; j < 8; ++j)
      acc += S[SA + k + 8 + j] * bf2f(b[j]);
    acc = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
    if (lane == 0) injout[wg * HC + sgid] = acc;
  }
  wg_bar(it);
  if (lid < 8) {
    const float d = rbf(S[SB + lid * 4] + S[SB + lid * 4 + 1] + S[SB + lid * 4 + 2] + S[SB + lid * 4 + 3]);
    gout[wg * 8 + lid] = f2bf(silu(d / (float)HC));
  }
}

// combine gates 2*sigmoid(bf16(sum_w partial)/4) of the 4 streams -> S[SM+dst..+4)
static inline void inj_gates(sycl::nd_item<1>& it, const float* injp, float* S, int dst) {
  const int lid = it.get_local_linear_id();
  if (lid < HC) {
    float t = 0.f;
#pragma unroll
    for (int w = 0; w < NWG; ++w)
      t += injp[w * HC + lid];
    S[SM + dst + lid] = 2.0f * sigm(rbf(t) / (float)HC);
  }
  wg_bar(it);
}

// HC UP for the WG's 64 hidden columns x 4 streams (256 rows of [8192][256]),
// sigmoid, gate-weighted mean over streams. Result (bf16-rounded floats) in
// S[SB+512 .. +64) and written to mixout[64*wg ..].
// HC UP weight rows of this SG (8 rows x 32 B per lane): register preload, issued after
// the previous hand-off's arrive and before its wait (fixed addresses, independent of g).
template <int L>
static inline void hc_up_load(sycl::nd_item<1>& it, const uint16_t* wup, v8u16* a, v8u16* b) {
  const int wg = it.get_group(0);
  auto sg = it.get_sub_group();
  const int sgid = sg.get_group_linear_id();
  const int lane = sg.get_local_linear_id();
#pragma unroll
  for (int r = 0; r < L; ++r) {
    const int j = sgid * 8 + r;  // local row 0..255
    const int R = (j / 64) * HS + wg * 64 + (j % 64);
    const v8u16* p = reinterpret_cast<const v8u16*>(wup + (size_t)R * LOWR + lane * 16);
    a[r] = p[0];
    b[r] = p[1];
  }
}

template <int L>
static inline void hc_up_wg(
    sycl::nd_item<1>& it, const uint16_t* gin, const uint16_t* wup, v8u16* a, v8u16* b, float* S, uint16_t* mixout) {
  const int lid = it.get_local_linear_id();
  const int wg = it.get_group(0);
  auto sg = it.get_sub_group();
  const int sgid = sg.get_group_linear_id();
  const int lane = sg.get_local_linear_id();
  if (lid < LOWR) S[SB + lid] = bf2f(gin[lid]);
  wg_bar(it);
  float gx[16];
#pragma unroll
  for (int j = 0; j < 16; ++j)
    gx[j] = S[SB + lane * 16 + j];
  for (int r0 = 0; r0 < 8; r0 += 8) {
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      if (r + L < 8) {
        const int jn = sgid * 8 + r + L;
        const int Rn = (jn / 64) * HS + wg * 64 + (jn % 64);
        const v8u16* pn = reinterpret_cast<const v8u16*>(wup + (size_t)Rn * LOWR + lane * 16);
        a[r + L] = pn[0];
        b[r + L] = pn[1];
      }
      const int j = sgid * 8 + r0 + r;
      const int R = (j / 64) * HS + wg * 64 + (j % 64);
      float acc = 0.f;
#pragma unroll
      for (int i = 0; i < 8; ++i)
        acc += gx[i] * bf2f(a[r][i]);
#pragma unroll
      for (int i = 0; i < 8; ++i)
        acc += gx[8 + i] * bf2f(b[r][i]);
      acc = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
      if (lane == 0) S[SB + 256 + j] = sigm(rbf(acc)) * S[SA + R];
    }
  }
  wg_bar(it);
  if (lid < 64) {
    const float t = S[SB + 256 + lid] + S[SB + 320 + lid] + S[SB + 384 + lid] + S[SB + 448 + lid];
    const uint16_t m = f2bf(t * 0.25f);
    S[SB + 512 + lid] = bf2f(m);
    mixout[wg * 64 + lid] = m;
  }
  wg_bar(it);
}

// per-token dynamic fp8 quant of a bf16 vector of length n (n = 2048 or 256)
// into S[dst..dst+n) (the e4m3 grid values); returns the scale.
static inline float quant_vec(sycl::nd_item<1>& it, const uint16_t* src, int n, float* S, int dst) {
  const int lid = it.get_local_linear_id();
  float mx = 0.f;
  for (int i = lid; i < n; i += WGS) {
    const float v = bf2f(src[i]);
    S[dst + i] = v;
    mx = sycl::fmax(mx, sycl::fabs(v));
  }
  mx = wg_max(it, mx, S);
  const float scale = sycl::fmax(mx / 448.0f, 1e-10f);
  for (int i = lid; i < n; i += WGS) {
    const float q = sycl::fmin(sycl::fmax(S[dst + i] / scale, -448.0f), 448.0f);
    S[dst + i] = q_e4m3(q);
  }
  wg_bar(it);
  return scale;
}

// 16 fp8 weights (one 16 B load) x one activation value, accumulated into a[16]
static inline void fma16(float* a, const sycl::vec<uint32_t, 4>& w4, float xv) {
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    float f[4];
    fp8x4(w4[q], f);
#pragma unroll
    for (int b = 0; b < 4; ++b)
      a[q * 4 + b] += xv * f[b];
  }
}
// dot of 16 fp8 weights with 16 consecutive activations
static inline float dot16(const sycl::vec<uint32_t, 4>& w4, const float* x) {
  float acc = 0.f;
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    float f[4];
    fp8x4(w4[q], f);
#pragma unroll
    for (int b = 0; b < 4; ++b)
      acc += x[q * 4 + b] * f[b];
  }
  return acc;
}

// rows k = k0 + s + SPL*i (i = 0..) of a 16-column strip at wp (row pitch N),
// k < kend, accumulated into a[16]; loads issued 8 / 4 / 1 at a time.
static inline void strip16(float* a, const uint8_t* wp, int N, int s, int SPL, int kend, const float* S, int xo) {
  int k = s;
  for (; k + 7 * SPL < kend; k += 8 * SPL) {
    sycl::vec<uint32_t, 4> w4[8];
#pragma unroll
    for (int t = 0; t < 8; ++t)
      w4[t] = *reinterpret_cast<const sycl::vec<uint32_t, 4>*>(wp + (size_t)(k + t * SPL) * N);
#pragma unroll
    for (int t = 0; t < 8; ++t)
      fma16(a, w4[t], S[xo + k + t * SPL]);
  }
  for (; k + 3 * SPL < kend; k += 4 * SPL) {
    sycl::vec<uint32_t, 4> w4[4];
#pragma unroll
    for (int t = 0; t < 4; ++t)
      w4[t] = *reinterpret_cast<const sycl::vec<uint32_t, 4>*>(wp + (size_t)(k + t * SPL) * N);
#pragma unroll
    for (int t = 0; t < 4; ++t)
      fma16(a, w4[t], S[xo + k + t * SPL]);
  }
  for (; k < kend; k += SPL) {
    sycl::vec<uint32_t, 4> w4 = *reinterpret_cast<const sycl::vec<uint32_t, 4>*>(wp + (size_t)k * N);
    fma16(a, w4, S[xo + k]);
  }
}

// out[j] = sum_q S[SA + q*nc + j], q < SPL, two-level fixed order (all 512 threads)
static inline void reduce_partials(sycl::nd_item<1>& it, float* S, int nc, int SPL, int out) {
  const int lid = it.get_local_linear_id();
  const int C = WGS / nc;
  const int j = lid % nc, c = lid / nc;
  if (c < C) {
    float t = 0.f;
    for (int q = c; q < SPL; q += C)
      t += S[SA + q * nc + j];
    S[SB + 3072 + c * nc + j] = t;
  }
  wg_bar(it);
  if (lid < nc) {
    float t = 0.f;
    for (int q = 0; q < C; ++q)
      t += S[SB + 3072 + q * nc + lid];
    S[out + lid] = t;
  }
  wg_bar(it);
}

// fp8 [K][N] row-major column GEMV for columns [c0, c0+nc) of this WG (nc % 16
// == 0, nc <= 512). x = S[xo..xo+K) (floats), raw accumulators (the 1/256
// decode factor folded later) -> S[out..out+nc). S[SA..] is the K-split scratch.
template <int VEC>
static inline void
coldot_fp8(sycl::nd_item<1>& it, const uint8_t* W, int N, int K, int c0, int nc, float* S, int xo, int out) {
  static_assert(VEC == 16, "16-column strips only");
  const int lid = it.get_local_linear_id();
  const int U = nc / 16;
  const int SPL = WGS / U;
  const int u = lid % U, s = lid / U;
  float a[16];
#pragma unroll
  for (int i = 0; i < 16; ++i)
    a[i] = 0.f;
  if (s < SPL) {
    strip16(a, W + c0 + u * 16, N, s, SPL, K, S, xo);
#pragma unroll
    for (int i = 0; i < 16; ++i)
      S[SA + s * nc + u * 16 + i] = a[i];
  }
  sycl::group_barrier(it.get_group());
  reduce_partials(it, S, nc, SPL, out);
}

// coldot_fp8 split into a register preload of all NR rows of the thread's 16-column strip
// (issued inside the previous hand-off) and the compute. Same rows, same ascending-k accumulation
// order as strip16 -> bit-identical results. Needs K == NR * (WGS / (nc / 16)).
template <int L>
static inline void coldot_load(sycl::nd_item<1>& it, const uint8_t* W, int N, int c0, int nc, v4u32* w) {
  const int lid = it.get_local_linear_id();
  const int U = nc / 16;
  const int SPL = WGS / U;
  const int u = lid % U, s = lid / U;
  const uint8_t* wp = W + c0 + u * 16;
#pragma unroll
  for (int i = 0; i < L; ++i)
    w[i] = *reinterpret_cast<const v4u32*>(wp + (size_t)(s + SPL * i) * N);
}
// rows L..NR-1 are issued L ahead of their use (software-pipelined stream)
template <int NR, int L>
static inline void
coldot_compute(sycl::nd_item<1>& it, const uint8_t* W, int N, int c0, v4u32* w, int nc, float* S, int xo, int out) {
  const int lid = it.get_local_linear_id();
  const int U = nc / 16;
  const int SPL = WGS / U;
  const int u = lid % U, s = lid / U;
  const uint8_t* wp = W + c0 + u * 16;
  float a[16];
#pragma unroll
  for (int i = 0; i < 16; ++i)
    a[i] = 0.f;
#pragma unroll
  for (int i = 0; i < NR; ++i) {
    if (i + L < NR) w[i + L] = *reinterpret_cast<const v4u32*>(wp + (size_t)(s + SPL * (i + L)) * N);
    fma16(a, w[i], S[xo + s + SPL * i]);
  }
#pragma unroll
  for (int i = 0; i < 16; ++i)
    S[SA + s * nc + u * 16 + i] = a[i];
  wg_bar(it);
  reduce_partials(it, S, nc, SPL, out);
}

// fp8 quant (per-token dynamic, e4m3) of n floats already in S[dst..dst+n)
static inline float quant_inplace(sycl::nd_item<1>& it, int n, float* S, int dst) {
  const int lid = it.get_local_linear_id();
  float mx = 0.f;
  for (int i = lid; i < n; i += WGS)
    mx = sycl::fmax(mx, sycl::fabs(S[dst + i]));
  mx = wg_max(it, mx, S);
  const float scale = sycl::fmax(mx / 448.0f, 1e-10f);
  for (int i = lid; i < n; i += WGS) {
    const float q = sycl::fmin(sycl::fmax(S[dst + i] / scale, -448.0f), 448.0f);
    S[dst + i] = q_e4m3(q);
  }
  wg_bar(it);
  return scale;
}

// gemma rmsnorm of nh heads of hd elements held one per thread (thread lid ->
// head lid/hd), value x; returns bf16-rounded normalized value. hd/16 SGs per head.
static inline float head_norm(sycl::nd_item<1>& it, float x, int hd, const uint16_t* w, int d, float* S, bool active) {
  auto sg = it.get_sub_group();
  const int sgid = sg.get_group_linear_id();
  const int lane = sg.get_local_linear_id();
  float ss = active ? x * x : 0.f;
  ss = sycl::reduce_over_group(sg, ss, sycl::plus<float>());
  if (lane == 0) S[SB + 2048 + sgid] = ss;
  sycl::group_barrier(it.get_group());
  float y = 0.f;
  if (active) {
    const int per = hd / SGS;
    const int h0 = (sgid / per) * per;
    float t = 0.f;
    for (int j = 0; j < per; ++j)
      t += S[SB + 2048 + h0 + j];
    const float r = 1.0f / sycl::sqrt(t / (float)hd + EPS);
    y = rbf((x * r) * (1.0f + bf2f(w[d])));
  }
  return y;
}

// neox mrope on lanes [0,64) of each head; X holds the head values (floats)
// at S[xo + head*hd + d]. pos[3] are the axis positions.
static inline float rope_val(
    const float* S,
    int xo,
    int head,
    int hd,
    int d,
    const uint16_t* cossin,
    const int64_t* axis_map,
    const int64_t* pos3) {
  const float x = S[xo + head * hd + d];
  if (d >= 64) return x;
  const int i = d & 31;
  const int64_t p = pos3[axis_map[i]];
  const float c = bf2f(cossin[(size_t)p * 64 + i]);
  const float s = bf2f(cossin[(size_t)p * 64 + 32 + i]);
  if (d < 32) {
    const float x2 = S[xo + head * hd + d + 32];
    return rbf(rbf(x * c) - rbf(x2 * s));  // bf16 op semantics (each product rounded)
  } else {
    const float x1 = S[xo + head * hd + d - 32];
    return rbf(rbf(x * c) + rbf(x1 * s));
  }
}

// fp4 (e2m1, per-16 e4m3 scale) round trip of one value per lane; the 16 lanes
// of the sub-group form one block.
static inline float fp4_rt(sycl::sub_group sg, float x) {
  float am = sycl::reduce_over_group(sg, sycl::fabs(x), sycl::maximum<float>());
  float sc =
      sycl::fmin(sycl::fmax(am * (1.0f / 6.0f), 0.001953125f), 448.0f);  // amax * (1 / FP4_MAX) as in the reference
  sc = q_e4m3(sc);
  const float v = sycl::fmin(sycl::fmax(x / sc, -6.0f), 6.0f);
  return rbf(round_e2m1(v) * sc);
}

// head_norm / rope_val with the weights and the cos/sin rows already in SLM (same float ops
// and rounding points as head_norm / rope_val; SLM-only barrier since only SLM is ordered)
static inline float head_norm_s(sycl::nd_item<1>& it, float x, int hd, float wf, float* S, bool active) {
  auto sg = it.get_sub_group();
  const int sgid = sg.get_group_linear_id();
  const int lane = sg.get_local_linear_id();
  float ss = active ? x * x : 0.f;
  ss = sycl::reduce_over_group(sg, ss, sycl::plus<float>());
  if (lane == 0) S[SB + 2048 + sgid] = ss;
  wg_bar(it);
  float y = 0.f;
  if (active) {
    const int per = hd / SGS;
    const int h0 = (sgid / per) * per;
    float t = 0.f;
    for (int j = 0; j < per; ++j)
      t += S[SB + 2048 + h0 + j];
    const float r = 1.0f / sycl::sqrt(t / (float)hd + EPS);
    y = rbf((x * r) * (1.0f + wf));
  }
  return y;
}
static inline float rope_val_s(const float* S, int xo, int head, int hd, int d, int cs) {
  const float x = S[xo + head * hd + d];
  if (d >= 64) return x;
  const int i = d & 31;
  const float c = S[cs + i];
  const float s = S[cs + 32 + i];
  if (d < 32) {
    const float x2 = S[xo + head * hd + d + 32];
    return rbf(rbf(x * c) - rbf(x2 * s));
  } else {
    const float x1 = S[xo + head * hd + d - 32];
    return rbf(rbf(x * c) + rbf(x1 * s));
  }
}

static inline uint32_t okey(float f) {
  const uint32_t u = sycl::bit_cast<uint32_t>(f);
  return (u >> 31) ? ~u : (u | 0x80000000u);
}

// in-kernel TP2 all-reduce of the WG's 64 bf16 values (threads 0..63 hold
// `mine`), region `reg`; returns rank0+rank1 (bf16-rounded float).
static inline float
allreduce64(sycl::nd_item<1>& it, const Ptrs& P, uint32_t* ctrl, int reg, uint32_t tag, uint16_t mine, uint32_t code) {
  const int lid = it.get_local_linear_id();
  const int wg = it.get_group(0);
  float res = 0.f;
  if (lid < 64) {
    const int idx = reg * HS + wg * 64 + lid;
    sys_atomic_u32(P.mb_peer[idx]).store(((uint32_t)mine << 16) | tag);
    sys_atomic_u32 own(P.mb_own[idx]);
    uint32_t w = own.load();
    uint32_t spins = 0;
    while ((w & 0xffffu) != tag) {
      if (++spins > SPIN_LIMIT) {
        set_fail(ctrl, code);
        break;
      }
      w = own.load();
    }
    const float o = bf2f(w >> 16), m = bf2f(mine);
    res = rbf(P.rank == 0 ? m + o : o + m);
  }
  return res;
}

#if DLFD_PROF
#define PROF(i)                                                                                              \
  do {                                                                                                       \
    if (it.get_local_linear_id() == 0 && tag == 500u)                                                        \
      reinterpret_cast<uint64_t*>(P.scratch + OFF_PROF)[it.get_group(0) * 32 + (i)] =                        \
          sycl::ext::oneapi::experimental::clock<sycl::ext::oneapi::experimental::clock_scope::sub_group>(); \
  } while (0)
#else
#define PROF(i) \
  do {          \
  } while (0)
#endif
#if DLFD_PROF
#define DBGT(i)                                                                                                        \
  do {                                                                                                                 \
    if (it.get_group(0) == 0 && it.get_local_linear_id() == 0 && tag == 500u)                                          \
      reinterpret_cast<uint32_t*>(P.scratch + OFF_PROF + NWG * 32 * 8)[20 + (i)] =                                     \
          (uint32_t)sycl::ext::oneapi::experimental::clock<sycl::ext::oneapi::experimental::clock_scope::sub_group>(); \
  } while (0)
#else
#define DBGT(i) \
  do {          \
  } while (0)
#endif
#if DLFD_PROF
#define DSTAMP(k)                                                                                            \
  do {                                                                                                       \
    if (it.get_local_linear_id() == 0 && tag == 500u)                                                        \
      reinterpret_cast<uint64_t*>(P.scratch + OFF_PROF + NWG * 32 * 8 + 2048)[it.get_group(0) * 4 + (k)] =   \
          sycl::ext::oneapi::experimental::clock<sycl::ext::oneapi::experimental::clock_scope::sub_group>(); \
  } while (0)
#else
#define DSTAMP(k) \
  do {            \
  } while (0)
#endif
// ============================================================================
static void layer_kernel(sycl::nd_item<1> it, const Ptrs P, float* S, int* SI) {
  const int lid = it.get_local_linear_id();
  const int wg = it.get_group(0);
  auto sg = it.get_sub_group();
  const int sgid = sg.get_group_linear_id();
  const int lane = sg.get_local_linear_id();
  uint8_t* scr = P.scratch;
  uint32_t* ctrl = reinterpret_cast<uint32_t*>(scr + OFF_CTRL);
  uint16_t* G1 = reinterpret_cast<uint16_t*>(scr + OFF_G1);
  float* INJ1 = reinterpret_cast<float*>(scr + OFF_INJ1);
  uint16_t* MIX1 = reinterpret_cast<uint16_t*>(scr + OFF_MIX1);
  uint16_t* QKV = reinterpret_cast<uint16_t*>(scr + OFF_QKV);
  uint16_t* IDX = reinterpret_cast<uint16_t*>(scr + OFF_IDX);
  uint16_t* QH = reinterpret_cast<uint16_t*>(scr + OFF_Q);
  uint16_t* IQ = reinterpret_cast<uint16_t*>(scr + OFF_IQ);
  float* SC = reinterpret_cast<float*>(scr + OFF_SC);
  int* HG = reinterpret_cast<int*>(scr + OFF_HG);
  float* PART = reinterpret_cast<float*>(scr + OFF_PART);
  uint16_t* ATT = reinterpret_cast<uint16_t*>(scr + OFF_ATT);
  uint16_t* RES2 = reinterpret_cast<uint16_t*>(scr + OFF_RES2);
  uint16_t* G2 = reinterpret_cast<uint16_t*>(scr + OFF_G2);
  float* INJ2 = reinterpret_cast<float*>(scr + OFF_INJ2);
  uint16_t* MIX2 = reinterpret_cast<uint16_t*>(scr + OFF_MIX2);
  float* RP = reinterpret_cast<float*>(scr + OFF_RP);
  float* SGP = reinterpret_cast<float*>(scr + OFF_SGP);
  uint16_t* ACT = reinterpret_cast<uint16_t*>(scr + OFF_ACT);
  uint16_t* ACTSH = reinterpret_cast<uint16_t*>(scr + OFF_ACTSH);
  float* PQ = reinterpret_cast<float*>(scr + OFF_PQ);
  float* PI = reinterpret_cast<float*>(scr + OFF_PI);
  float* XSC = reinterpret_cast<float*>(scr + OFF_XSC);
  uint16_t* SGU = reinterpret_cast<uint16_t*>(scr + OFF_SGU);
  // reduced front-projection outputs (bf16-rounded floats)
  auto qkv_val = [&](int c) -> float { return rbf(((PQ[c] * 256.0f) * XSC[0]) * P.s_qkv[c]); };
  auto idx_val = [&](int c) -> float { return rbf(((PI[c] * 256.0f) * XSC[0]) * P.s_idx[c]); };

  // ---- launch epoch (device counter advanced by the kernel itself) ----
  if (lid == 0) {
    const uint32_t prev = dev_atomic_u32(ctrl[CTL_LAUNCH]).fetch_add(1u);
    SI[I_MISC] = (int)((prev / (uint32_t)NWG) % 65535u + 1u);
  }
  sycl::group_barrier(it.get_group());
  const uint32_t tag = (uint32_t)SI[I_MISC];
  const int pf_g = wg * WGS + lid;
  int pf_m = 0;
#define PF_NEXT()                     \
  do {                                \
    if (DLFD_PF && pf_m < PF_STEPS) { \
      pf_step(P, pf_m, pf_g);         \
      ++pf_m;                         \
    }                                 \
  } while (0)

  int64_t pos3[3];
  pos3[0] = P.positions[0];
  pos3[1] = P.positions[1];
  pos3[2] = P.positions[2];

  // ---- D-operand hoist, level 1 (no dependency) -------------------------------------------
  // Issued into registers now (no use until the A->B window, so no stall), stored to SP_* after
  // the A->B arrive (its release fence has drained them by then).
  // DLFD_QSPREAD=1: the 8 q heads of D go to WGs 0, 4..10 (one head each, the same 64 threads x 4
  // values per head as on WG0, so the same reduction order), not all 8 to WG0
  const int qh = wg == 0 ? 0 : ((DLFD_QSPREAD && wg >= 4 && wg < 11) ? wg - 3 : -1);
  const bool dwg = wg < NDWG;
  float h_sc[4] = {0.f, 0.f, 0.f, 0.f};
  uint32_t h_nw = 0;
  int64_t h_iv = 0;
  if (dwg) {
    if (qh >= 0) {
      const int h = DLFD_QSPREAD ? qh : lid / 64, d0 = (lid % 64) * 4;
      if (!DLFD_QSPREAD || lid < 64) {
#pragma unroll
        for (int i = 0; i < 4; ++i)
          h_sc[i] = P.s_qkv[h * 512 + d0 + i];
      }
      if (lid < HD) h_nw = P.q_norm[lid];
    } else if (wg == 1) {
      h_sc[0] = P.s_qkv[4096 + lid];
      if (lid < HD) h_nw = P.k_norm[lid];
    } else if (wg == 2) {
      h_sc[0] = P.s_idx[lid];
      if (lid < ID) h_nw = P.iq_norm[lid];
    } else {
      if (lid < ID) {
        h_sc[0] = P.s_idx[IH * ID + lid];
        h_nw = P.ik_norm[lid];
      }
    }
    if (lid == 256)
      h_iv = P.out_loc[0];
    else if (lid == 257)
      h_iv = P.ring_slots[0];
    else if (lid == 258)
      h_iv = (int64_t)P.write_locs[0];
    else if (lid >= 259 && lid < 263)
      h_iv = P.group_locs[lid - 259];
    else if (lid >= 288 && lid < 320)
      h_iv = P.axis_map[lid - 288];
  }
  int* SPI = reinterpret_cast<int*>(S + SP_I);

  PROF(0);
  // ================= A: attn HC norm + DOWN =================
  {
    // the DOWN rows are issued first, the grouped norm (SLM-only barriers) runs under them
    v8u16 dw[16];
    hc_down_load<KL_DOWN>(it, P.a_down, dw);
    hc_norm_wg(it, P.hidden, P.a_hcn, S);
    hc_down_wg<KL_DOWN>(it, P.a_down, dw, P.a_inj, S, G1, INJ1);
  }
  PROF(1);
  uint32_t h2[4] = {0u, 0u, 0u, 0u};  // level-2 hoist registers (through B)
  int64_t h2p = 0;
  {
    v8u16 ua[8], ub[8];
    const uint32_t tg = grid_arrive(it, ctrl);
    hc_up_load<KL_UP>(it, P.a_up, ua, ub);  // B's UP rows in flight during the hand-off
    if (dwg) {
      // level-1 operands -> SLM (already in registers: drained by the arrive's fence)
      if (qh >= 0) {
#pragma unroll
        for (int i = 0; i < 4; ++i)
          S[SP_SC + lid * 4 + i] = h_sc[i];
      } else {
        S[SP_SC + lid] = h_sc[0];
      }
      if (lid < HD) S[SP_NW + lid] = bf2f(h_nw);
      if (lid >= 256 && lid < 263)
        SPI[lid - 256] = (int)h_iv;
      else if (lid >= 288 && lid < 320)
        SPI[16 + lid - 288] = (int)h_iv;
    }
    grid_wait(it, ctrl, tg, 1);
    PROF(2);
    // level 2 (needs axis_map / group_locs from SLM): cos/sin at pos3, the group's pre-step
    // pending-ring keys and the rope position of its first key; in registers through B
    if (dwg) {
      if (lid >= 288 && lid < 320) {
        const int i = lid - 288;
        const int ax = SPI[16 + i];
        const int64_t p = ax == 0 ? pos3[0] : (ax == 1 ? pos3[1] : pos3[2]);
        h2[0] = P.cossin[(size_t)p * 64 + i];
        h2[1] = P.cossin[(size_t)p * 64 + 32 + i];
      }
      if (wg == 3) {
        if (lid < ID) {
#pragma unroll
          for (int j = 0; j < 4; ++j)
            h2[j] = P.key_state[(size_t)SPI[3 + j] * ID + lid];
        } else if (lid >= 320 && lid < 323) {
          h2p = P.rope_pos[(size_t)SPI[3] * 3 + (lid - 320)];
        }
      }
    }

    // ================= B: attn HC UP + mix =================
    hc_up_wg<KL_UP>(it, G1, P.a_up, ua, ub, S, MIX1);
  }
  PROF(3);

  uint32_t h3c = 0u, h3s = 0u;  // level-3 hoist registers (WG3, through C)
  // ================= C: index + qkv projections, one SG per [N][K] storage row ==========
  {
    // rows of the fused sequence [index 0..639 | qkv 0..4607] (5248 = 5 x 1024 + 128): SG G owns
    // rows G + 1024 i (6 rows for G < 128, else 5), so every SG streams its index row first and
    // at any moment the grid reads ~1024 consecutive 2 KB rows. Each row = 8 x 256 B messages
    // (lane l takes bytes [256 c + 16 l, +16)), flattened into one software-pipelined stream of
    // CNJ loads with CLA in flight; one reduce per row after its 8 chunks.
    constexpr int CROWS = IDX_N + QKV_N;
    constexpr int CR = (CROWS + NWG * NSG - 1) / (NWG * NSG);  // 6
    constexpr int CNJ = CR * 8;
    constexpr int CLA = KL_QKV;
    static_assert(CROWS - (CR - 1) * NWG * NSG > 0 && CLA <= 16, "C ownership");
    const int G = wg * NSG + sgid;
    const bool last = G < CROWS - (CR - 1) * NWG * NSG;  // SG-uniform: owns a CR-th row
    auto crow = [&](int i) -> const uint8_t* {
      const int r = G + NWG * NSG * i;
      return r < IDX_N ? P.w_idx + (size_t)r * HS : P.w_qkv + (size_t)(r - IDX_N) * HS;
    };
    auto cld = [&](int j) -> v4u32 { return *reinterpret_cast<const v4u32*>(crow(j / 8) + (j % 8) * 256 + lane * 16); };
    v4u32 w[CNJ];
    {
      const uint32_t tg = grid_arrive(it, ctrl);
      // C's first CLA weight messages in flight during the hand-off (rows 0..1 always owned)
#pragma unroll
      for (int j = 0; j < CLA; ++j)
        w[j] = cld(j);
      if (dwg) {
        // level-2 operands -> SLM (drained by this arrive's fence)
        if (lid >= 288 && lid < 320) {
          S[SP_CS + (lid - 288)] = bf2f(h2[0]);
          S[SP_CS + 32 + (lid - 288)] = bf2f(h2[1]);
        }
        if (wg == 3) {
          if (lid < ID) {
#pragma unroll
            for (int j = 0; j < 4; ++j)
              S[SP_KS + j * ID + lid] = bf2f(h2[j]);
          } else if (lid >= 320 && lid < 323) {
            // the step writes rope_pos[ring] = pos3 before the compression reads rope_pos[g0]
            const int k = lid - 320;
            const int64_t pk = k == 0 ? pos3[0] : (k == 1 ? pos3[1] : pos3[2]);
            SPI[8 + k] = (int)(SPI[3] == SPI[1] ? pk : h2p);
          }
        }
      }
      grid_wait(it, ctrl, tg, 2);
    }
    PROF(4);
    // level 3 (WG3): cos/sin at the group position; in registers through C, to SLM in D
    if (wg == 3 && lid >= 288 && lid < 320) {
      const int i = lid - 288;
      const int ax = SPI[16 + i];
      const int64_t p = (int64_t)SPI[8 + (ax == 0 ? 0 : (ax == 1 ? 1 : 2))];
      h3c = P.cossin[(size_t)p * 64 + i];
      h3s = P.cossin[(size_t)p * 64 + 32 + i];
    }
    const float xs = quant_vec(it, MIX1, HS, S, SX);
    if (wg == 0 && lid == 0) XSC[0] = xs;
    float acc = 0.f;
#pragma unroll
    for (int j = 0; j < CNJ; ++j) {
      const int jn = j + CLA;
      if (jn < CNJ && (jn / 8 < CR - 1 || last)) w[jn] = cld(jn);
      if (j / 8 < CR - 1 || last) {
        acc += dot16(w[j], S + SX + (j % 8) * 256 + lane * 16);
        if (j % 8 == 7) {
          const float t = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
          acc = 0.f;
          const int r = G + NWG * NSG * (j / 8);
          if (lane == 0) {
            if (r < IDX_N)
              PI[r] = t;
            else
              PQ[r - IDX_N] = t;
          }
        }
      }
    }
  }
  PROF(5);
  grid_sync(it, ctrl, 3);
  PROF(6);

  // ================= D: per-head prep, KV store, indexer ring/compress =====
  // every C-independent operand of D is in SP_* (hoisted across A->B / B->C); D reads only
  // the C partials (L2) and SLM.
  if (qh >= 0) {
    // q heads: 64 threads x 4 values per head (QSPREAD: one head per WG, else 8 heads in WG0)
    const bool act = !DLFD_QSPREAD || lid < 64;
    const int h = DLFD_QSPREAD ? qh : lid / 64, d0 = (lid % 64) * 4;
    const int hs = DLFD_QSPREAD ? 0 : h;  // the head's slot in SX / SB of this WG
    float xv[4];
    float ss = 0.f;
    if (act) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int c = h * 512 + d0 + i;
        xv[i] = rbf(((PQ[c] * 256.0f) * XSC[0]) * S[SP_SC + lid * 4 + i]);
        ss += xv[i] * xv[i];
      }
      ss = sycl::reduce_over_group(sg, ss, sycl::plus<float>());
      if (lane == 0) S[SB + sgid] = ss;
    }
    DSTAMP(0);
    wg_bar(it);
    DSTAMP(1);
    if (act) {
      const float t = S[SB + hs * 4] + S[SB + hs * 4 + 1] + S[SB + hs * 4 + 2] + S[SB + hs * 4 + 3];
      const float r = 1.0f / sycl::sqrt(t / (float)HD + EPS);
#pragma unroll
      for (int i = 0; i < 4; ++i)
        S[SX + hs * HD + d0 + i] = rbf((xv[i] * r) * (1.0f + S[SP_NW + d0 + i]));
    }
    wg_bar(it);
    DSTAMP(2);
    if (act) {
      sycl::vec<uint16_t, 4> qo;
#pragma unroll
      for (int i = 0; i < 4; ++i)
        qo[i] = f2bf(rope_val_s(S, SX, hs, HD, d0 + i, SP_CS));
      DSTAMP(3);
      *reinterpret_cast<sycl::vec<uint16_t, 4>*>(QH + h * HD + d0) = qo;  // one 8 B store (d0 % 4 == 0)
    }
#if DLFD_D_HOLD
    // hold the idle sub-groups here (SLM-only barrier) so their D->E release fences do not
    // occupy the Xe core's load/store pipe while the active ones still read SLM
    wg_bar(it);
#endif
  } else if (wg == 1) {
    // threads 0..255: k (norm, rope, fp4, store); 256..511: v (fp4, store)
    const bool isk = lid < HD;
    const int d = isk ? lid : lid - HD;
    const float x = rbf(((PQ[4096 + lid] * 256.0f) * XSC[0]) * S[SP_SC + lid]);
    const float y = head_norm_s(it, x, HD, S[SP_NW + d], S, isk);
    if (isk) S[SX + d] = y;
    wg_bar(it);
    float val = isk ? rope_val_s(S, SX, 0, HD, d, SP_CS) : x;
    val = fp4_rt(sg, val);
    const int64_t loc = (int64_t)SPI[0];
    if (isk)
      P.k_cache[(size_t)loc * HD + d] = f2bf(val);
    else
      P.v_cache[(size_t)loc * HD + d] = f2bf(val);
  } else if (wg == 2) {
    // index q: 4 heads x 128, one per thread
    const int h = lid / ID, d = lid % ID;
    const float x = rbf(((PI[lid] * 256.0f) * XSC[0]) * S[SP_SC + lid]);
    const float y = head_norm_s(it, x, ID, S[SP_NW + d], S, true);
    S[SX + lid] = y;
    wg_bar(it);
    IQ[lid] = f2bf(rope_val_s(S, SX, h, ID, d, SP_CS));
  } else if (wg == 3) {
    // pending ring write, then group compression (pre-step ring keys from SLM; the slot this step
    // writes takes the new key, bitwise what the reference reads back after its store)
    const int ring = SPI[1];
    const int wl = SPI[2];
    if (lid >= 288 && lid < 320) {
      S[SP_CG + (lid - 288)] = bf2f(h3c);
      S[SP_CG + 32 + (lid - 288)] = bf2f(h3s);
    }
    float pooled = 0.f;
    if (lid < ID) {
      const uint16_t kb = f2bf(rbf(((PI[IH * ID + lid] * 256.0f) * XSC[0]) * S[SP_SC + lid]));
      P.key_state[(size_t)ring * ID + lid] = kb;
      const float kn = bf2f(kb);
      float t = 0.f;
#pragma unroll
      for (int j = 0; j < 4; ++j)
        t += (SPI[3 + j] == ring) ? kn : S[SP_KS + j * ID + lid];
      pooled = rbf(t * 0.25f);
    }
    if (lid < 3) P.rope_pos[(size_t)ring * 3 + lid] = pos3[lid];
    const float y = head_norm_s(it, pooled, ID, lid < ID ? S[SP_NW + lid] : 0.f, S, lid < ID);
    if (lid < ID) S[SX + lid] = y;
    wg_bar(it);
    if (lid < ID) {
      const float o = rope_val_s(S, SX, 0, ID, lid, SP_CG);
      P.comp_k[(size_t)wl * ID + lid] = f2bf(o);
    }
#if DLFD_D_HOLD
    wg_bar(it);
#endif
  }
  PROF(7);
  {
    const uint32_t tg = grid_arrive(it, ctrl);
#if DLFD_PF_D && DLFD_PF_D_AT == 0
    // WGs 4..31 have no D work and wait for WGs 0..3; they L2-prefetch J's
    // m_up's first DLFD_PF_D_BYTES (fixed addresses) after the release, before the wait; sized to
    // what the D window streams without delaying these WGs
    if (wg >= NDWG) {
#if DLFD_PF_D_DELAY > 0
      // hold the prefetch burst back until the D work-groups' C-partial reads are served
      // (a burst queued first delays every D load behind it)
      namespace sx = sycl::ext::oneapi::experimental;
      const uint64_t t0 = sx::clock<sx::clock_scope::sub_group>();
      while (sx::clock<sx::clock_scope::sub_group>() - t0 < (uint64_t)DLFD_PF_D_DELAY) {
      }
#endif
      pf_span(P.m_up, (size_t)DLFD_PF_D_BYTES, (wg - NDWG) * WGS + lid, (NWG - NDWG) * WGS);
    }
#endif
    grid_wait(it, ctrl, tg, 4);
  }
  PROF(8);

  // ================= E: compressed-key MQA scores =================
  const int len = sycl::min(P.dec_len[0], P.sc_cap);
  {
    S[SX + lid] = bf2f(IQ[lid]);
    if (lid < 256) SI[I_HIST + lid] = 0;
    sycl::group_barrier(it.get_group());
    PF_NEXT();
    float qv[IH][8];
#pragma unroll
    for (int h = 0; h < IH; ++h)
#pragma unroll
      for (int j = 0; j < 8; ++j)
        qv[h][j] = S[SX + h * ID + lane * 8 + j];
    const int bpw = (len + NWG - 1) / NWG;
    const int b0 = wg * bpw;
    const int b1 = sycl::min(len, b0 + bpw);
    const float inv = 1.0f / sycl::sqrt((float)ID);
    for (int bb = b0 + sgid; bb < b1; bb += 8 * NSG) {
      sycl::vec<uint16_t, 8> kv[8];
#pragma unroll
      for (int u = 0; u < 8; ++u) {
        const int b = sycl::min(bb + u * NSG, b1 - 1);
        const int page = P.page_table[b / CPAGE];
        const size_t row = (size_t)page * CPAGE + (b % CPAGE);
        kv[u] = *reinterpret_cast<const sycl::vec<uint16_t, 8>*>(P.comp_k + row * ID + lane * 8);
      }
#pragma unroll
      for (int u = 0; u < 8; ++u) {
        const int b = bb + u * NSG;
        float tot = 0.f;
#pragma unroll
        for (int h = 0; h < IH; ++h) {
          float dd = 0.f;
#pragma unroll
          for (int j = 0; j < 8; ++j)
            dd += qv[h][j] * bf2f(kv[u][j]);
          dd = sycl::reduce_over_group(sg, dd, sycl::plus<float>());
          tot += sycl::fmax(dd, 0.0f);
        }
        if (lane == 0 && b < b1) {
          const float scv = tot * inv;
          SC[b] = scv;
          loc_atomic_i32(SI[I_HIST + (int)(okey(scv) >> 24)]).fetch_add(1);
        }
      }
    }
    // publish this WG's pass-1 histogram with the E->F hand-off below
    wg_bar(it);
    if (lid < 256) HG[lid * NWG + wg] = SI[I_HIST + lid];  // [bin][wg]: F reads one bin's 32 counts contiguously
  }
  PROF(9);
  grid_sync(it, ctrl, 5);
#if DLFD_PF_D && DLFD_PF_D_AT == 1
  // alternative placement of the m_up head prefetch: at the start of F (whose top-512 select is
  // latency-bound with light memory traffic) instead of the D window, where the burst queues
  // ahead of the D work-groups' stores and release fences. Same lines, all 32 WGs.
  pf_span(P.m_up, (size_t)DLFD_PF_D_BYTES, wg * WGS + lid, NWG * WGS);
#endif
  PROF(10);
  DBGT(7);

  // ================= F: top-512 select + partial attention =================
  {
    const int K = sycl::min(len, BLOCK_TOPK);
    int* HP = reinterpret_cast<int*>(S + SA);  // 32 private histograms x 256 bins
    // register-resident path (len <= 8704) or chunked path (long context)
    const bool regsel = len <= MAXBLK;
    const int E2 = regsel ? SEL_E : ((len + WGS - 1) / WGS + SC_CHUNK - 1) / SC_CHUNK * SC_CHUNK;
    const int c_beg = lid * E2;
    const int c_end = sycl::min(len, c_beg + E2);
    uint32_t key[SEL_E];
#pragma unroll
    for (int i = 0; i < SEL_E; ++i) {
      const int idx = lid * SEL_E + i;
      key[i] = (regsel && idx < len) ? okey(SC[idx]) : 0u;
    }
    uint32_t prefix = 0, mask = 0;
    int rem = K;
    // chunked-path candidate list (pivot bucket of pass 1, keys in block-index order)
    uint32_t* CK = reinterpret_cast<uint32_t*>(S + SCK);
    int* CO = reinterpret_cast<int*>(S + SCO);
    bool clist = false;
    int ncand = 0, cg0 = 0;
    if (lid == 0) SI[I_MISC + 4] = 0;  // list append counter (ordered by the pass barriers)
    for (int pass = 0; pass < 4; ++pass) {
#pragma unroll
      for (int q = 0; q < DLFD_PF_SEL; ++q)
        PF_NEXT();
      const int shift = 24 - 8 * pass;
      if (pass > 0) {
#pragma unroll
        for (int i = 0; i < 16; ++i)
          HP[sgid * 256 + i * 16 + lane] = 0;
        wg_bar(it);
        int cur = -1, cnt = 0;
        if (regsel) {
#pragma unroll
          for (int i = 0; i < SEL_E; ++i) {
            if (lid * SEL_E + i < len && (key[i] & mask) == prefix) {
              const int b = (int)((key[i] >> shift) & 0xffu);
              if (b == cur) {
                ++cnt;
              } else {
                if (cnt) loc_atomic_i32(HP[sgid * 256 + cur]).fetch_add(cnt);
                cur = b;
                cnt = 1;
              }
            }
          }
        } else if (clist) {
          for (int j = lid; j < ncand; j += WGS) {
            const uint32_t kk = CK[j];
            if ((kk & mask) == prefix) {
              const int b = (int)((kk >> shift) & 0xffu);
              if (b == cur) {
                ++cnt;
              } else {
                if (cnt) loc_atomic_i32(HP[sgid * 256 + cur]).fetch_add(cnt);
                cur = b;
                cnt = 1;
              }
            }
          }
        } else {
          for (int c0 = c_beg; c0 < c_end; c0 += SC_CHUNK) {
            sycl::vec<float, 4> sv[SC_CHUNK / 4];
#pragma unroll
            for (int q = 0; q < SC_CHUNK / 4; ++q)
              sv[q] = *reinterpret_cast<const sycl::vec<float, 4>*>(SC + c0 + q * 4);
#pragma unroll
            for (int i = 0; i < SC_CHUNK; ++i) {
              const uint32_t kk = okey(sv[i / 4][i % 4]);
              if (c0 + i < c_end && (kk & mask) == prefix) {
                const int b = (int)((kk >> shift) & 0xffu);
                if (b == cur) {
                  ++cnt;
                } else {
                  if (cnt) loc_atomic_i32(HP[sgid * 256 + cur]).fetch_add(cnt);
                  cur = b;
                  cnt = 1;
                }
              }
            }
          }
        }
        if (cnt) loc_atomic_i32(HP[sgid * 256 + cur]).fetch_add(cnt);
        wg_bar(it);
      }
      // bins in descending order: thread b -> bin 255-b (16 SGs x 16 bins)
      int hv = 0, incl = 0;
      if (lid < 256) {
        const int bin = 255 - lid;
        if (pass == 0) {
          // pass 1 from E's published per-WG histograms (fixed WG order, exact)
          const sycl::vec<int, 4>* hp4 = reinterpret_cast<const sycl::vec<int, 4>*>(HG + bin * NWG);
          sycl::vec<int, 4> h4[NWG / 4];
#pragma unroll
          for (int q = 0; q < NWG / 4; ++q)
            h4[q] = hp4[q];
#pragma unroll
          for (int q = 0; q < NWG / 4; ++q)
            hv += h4[q][0] + h4[q][1] + h4[q][2] + h4[q][3];
        } else {
#pragma unroll 8
          for (int q = 0; q < NSG; ++q)
            hv += HP[q * 256 + bin];
        }
        incl = sycl::inclusive_scan_over_group(sg, hv, sycl::plus<int>());
        if (lane == SGS - 1) SI[I_MISC + 16 + sgid] = incl;
      }
      wg_bar(it);
      if (lid < 256) {
        for (int q = 0; q < sgid; ++q)
          incl += SI[I_MISC + 16 + q];
      }
      if (lid < 256 && hv > 0 && incl - hv < rem && rem <= incl) {
        SI[I_MISC + 1] = 255 - lid;
        SI[I_MISC + 2] = rem - (incl - hv);
        SI[I_MISC + 3] = hv;
      }
      wg_bar(it);
      prefix |= ((uint32_t)SI[I_MISC + 1]) << shift;
      mask |= 0xffu << shift;
      rem = SI[I_MISC + 2];
      const int bincnt = SI[I_MISC + 3];
#if DLFD_PROF
      if (wg == 0 && lid == 0 && tag == 500u) {
        uint32_t* dbg = reinterpret_cast<uint32_t*>(P.scratch + OFF_PROF + NWG * 32 * 8);
        dbg[pass * 4 + 0] = (uint32_t)bincnt;
        dbg[pass * 4 + 1] = (uint32_t)rem;
        dbg[16] = (uint32_t)(pass + 1);
        dbg[17] = (uint32_t)len;
      }
#endif
      // early exit: every key of the chosen bin is taken -> the masked
      // comparison below selects exactly the same set, in the same order
      const bool done = rem == bincnt;
      wg_bar(it);
      DBGT(pass);
      if (done) break;
      if (pass < 3 && !regsel && !clist && bincnt <= CAND_CAP) {
        // the first pivot bucket that fits is compacted into the SLM list ONCE (uniform
        // decision: bincnt is the same on every work-item). One score stream: keys above the
        // bucket are counted (cg0), bucket keys are appended with their owner work-item. The
        // list order is irrelevant: the radix histograms are order-free, the per-owner final
        // counts are atomics, and the final stable write re-streams the scores in index order.
        for (int c0 = c_beg; c0 < c_end; c0 += SC_CHUNK) {
          sycl::vec<float, 4> sv[SC_CHUNK / 4];
#pragma unroll
          for (int q = 0; q < SC_CHUNK / 4; ++q)
            sv[q] = *reinterpret_cast<const sycl::vec<float, 4>*>(SC + c0 + q * 4);
#pragma unroll
          for (int i = 0; i < SC_CHUNK; ++i) {
            const uint32_t kf = okey(sv[i / 4][i % 4]);
            const uint32_t kk = kf & mask;
            const bool v = c0 + i < c_end;
            cg0 += (v && kk > prefix) ? 1 : 0;
            if (v && kk == prefix) {
              const int w = loc_atomic_i32(SI[I_MISC + 4]).fetch_add(1);
              CK[w] = kf;
              CO[w] = lid;
            }
          }
        }
        ncand = bincnt;
        clist = true;
        wg_bar(it);
      }
    }
    const uint32_t T = prefix;
    const int need_eq = rem;
    int ce = 0, cg = 0;
    if (regsel) {
#pragma unroll
      for (int i = 0; i < SEL_E; ++i) {
        const bool v = lid * SEL_E + i < len;
        cg += (v && (key[i] & mask) > T) ? 1 : 0;
        ce += (v && (key[i] & mask) == T) ? 1 : 0;
      }
    } else if (clist) {
      // keys above the bucket were counted in the compaction stream; the bucket's keys
      // are credited to their owner work-item with SLM atomics (exact counts)
      HP[lid] = 0;
      HP[WGS + lid] = 0;
      wg_bar(it);
      for (int j = lid; j < ncand; j += WGS) {
        const uint32_t kk = CK[j] & mask;
        if (kk > T)
          loc_atomic_i32(HP[CO[j]]).fetch_add(1);
        else if (kk == T)
          loc_atomic_i32(HP[WGS + CO[j]]).fetch_add(1);
      }
      wg_bar(it);
      cg = cg0 + HP[lid];
      ce = HP[WGS + lid];
    } else {
      for (int c0 = c_beg; c0 < c_end; c0 += SC_CHUNK) {
        sycl::vec<float, 4> sv[SC_CHUNK / 4];
#pragma unroll
        for (int q = 0; q < SC_CHUNK / 4; ++q)
          sv[q] = *reinterpret_cast<const sycl::vec<float, 4>*>(SC + c0 + q * 4);
#pragma unroll
        for (int i = 0; i < SC_CHUNK; ++i) {
          const uint32_t kk = okey(sv[i / 4][i % 4]) & mask;
          const bool v = c0 + i < c_end;
          cg += (v && kk > T) ? 1 : 0;
          ce += (v && kk == T) ? 1 : 0;
        }
      }
    }
    DBGT(4);
    // ONE WG scan of the packed (cg, ce) pair. The ties taken before this thread are a
    // greedy prefix, so sum_{t'<t} take_t' = min(need_eq, eq_before): pos is exactly the
    // exclusive scan of (cg + take).
    int eq_before, cg_before;
    if (len < 65536) {
      const int ex = wg_excl_scan(it, (cg << 16) | ce, SI + I_HIST);
      cg_before = ex >> 16;
      eq_before = ex & 0xffff;
    } else {
      eq_before = wg_excl_scan(it, ce, SI + I_HIST);
      cg_before = wg_excl_scan(it, cg, SI + I_HIST);
    }
    // ties taken by this thread: the equal keys of its range are consecutive in index order
    const int take = sycl::max(0, sycl::min(ce, need_eq - eq_before));
    int pos = cg_before + sycl::min(need_eq, eq_before);
    (void)take;
    DBGT(5);
    if (regsel) {
      int er = eq_before;
#pragma unroll
      for (int i = 0; i < SEL_E; ++i) {
        const int idx = lid * SEL_E + i;
        const bool v = idx < len;
        bool sel = v && (key[i] & mask) > T;
        if (v && (key[i] & mask) == T) {
          sel = er < need_eq;
          ++er;
        }
        if (sel) {
          if (pos < BLOCK_TOPK) SI[I_SEL + pos] = idx;
          ++pos;
        }
      }
    } else if (cg + take > 0) {
      int er = eq_before;
      for (int c0 = c_beg; c0 < c_end; c0 += SC_CHUNK) {
        sycl::vec<float, 4> sv[SC_CHUNK / 4];
#pragma unroll
        for (int q = 0; q < SC_CHUNK / 4; ++q)
          sv[q] = *reinterpret_cast<const sycl::vec<float, 4>*>(SC + c0 + q * 4);
#pragma unroll
        for (int i = 0; i < SC_CHUNK; ++i) {
          const uint32_t kk = okey(sv[i / 4][i % 4]) & mask;
          const int idx = c0 + i;
          const bool v = idx < c_end;
          bool sel = v && kk > T;
          if (v && kk == T) {
            sel = er < need_eq;
            ++er;
          }
          if (sel) {
            if (pos < BLOCK_TOPK) SI[I_SEL + pos] = idx;
            ++pos;
          }
        }
      }
    }
    DBGT(6);
#ifdef DLFD_DELAY
    {
      namespace sx = sycl::ext::oneapi::experimental;
      const uint64_t t0 = sx::clock<sx::clock_scope::sub_group>();
      while (sx::clock<sx::clock_scope::sub_group>() - t0 < (uint64_t)DLFD_DELAY) {
      }
    }
#endif
    PROF(11);
    // q heads -> SLM
    {
      const int i0 = lid * 4;
#pragma unroll
      for (int i = 0; i < 4; ++i)
        S[SX + i0 + i] = bf2f(QH[i0 + i]);
    }
    sycl::group_barrier(it.get_group());
    // token list of this WG (slot or -1), 64 block tokens + up to 3 tail tokens
    constexpr int NT = 67;
    const int seq_i = P.i_seqlen[0];
    const int bidx = P.a_tok2b[0];
    const int seq_a = P.a_seqlen[bidx];
    if (lid < NT) {
      int token = -1;
      if (lid < 64) {
        const int bi = wg * 16 + lid / 4;
        if (bi < K) token = SI[I_SEL + bi] * 4 + (lid % 4);
      } else if (wg == NWG - 1) {
        const int visible = P.dec_lpos[0] + 1;
        const int t = (visible / 4) * 4 + (lid - 64);
        if (t < visible) token = t;
      }
      int slot = -1;
      if (token >= 0 && token < seq_i && token < seq_a) slot = P.a_slot[(size_t)bidx * (size_t)P.slot_stride + token];
      SI[I_TOK + lid] = slot;
    }
    sycl::group_barrier(it.get_group());
    // issue the V row loads of the 64 block tokens now (stored to SLM after the scores)
    sycl::vec<uint16_t, 8> vreg[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int c = lid + WGS * i;  // chunk: row c/32, 16 B part c%32
      const int slot = SI[I_TOK + c / 32];
      if (slot >= 0)
        vreg[i] = *reinterpret_cast<const sycl::vec<uint16_t, 8>*>(P.v_cache + (size_t)slot * HD + (c % 32) * 8);
    }
    // scores: SG per token
    for (int t = sgid; t < NT; t += NSG) {
      const int slot = SI[I_TOK + t];
      float sc[NH];
      if (slot >= 0) {
        const sycl::vec<uint16_t, 8>* kp =
            reinterpret_cast<const sycl::vec<uint16_t, 8>*>(P.k_cache + (size_t)slot * HD + lane * 16);
        sycl::vec<uint16_t, 8> ka = kp[0], kb = kp[1];
        float kf[16];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          kf[j] = bf2f(ka[j]);
          kf[8 + j] = bf2f(kb[j]);
        }
#pragma unroll
        for (int h = 0; h < NH; ++h) {
          float dd = 0.f;
#pragma unroll
          for (int j = 0; j < 16; ++j)
            dd += S[SX + h * HD + lane * 16 + j] * kf[j];
          sc[h] = sycl::reduce_over_group(sg, dd, sycl::plus<float>());
        }
      }
      if (lane == 0) {
#pragma unroll
        for (int h = 0; h < NH; ++h)
          S[SB + h * 80 + t] = slot >= 0 ? sc[h] * 0.0625f : -1e30f;
      }
    }
    // V rows -> SLM (as bf16 pairs in the A area)
    uint16_t* VS = reinterpret_cast<uint16_t*>(S + SA);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int c = lid + WGS * i;
      if (SI[I_TOK + c / 32] >= 0)
        *reinterpret_cast<sycl::vec<uint16_t, 8>*>(VS + (c / 32) * HD + (c % 32) * 8) = vreg[i];
    }
    sycl::group_barrier(it.get_group());
    // per-head max / exp / sum: SG h
    if (sgid < NH) {
      const int h = sgid;
      float m = -1e30f;
      for (int t = lane; t < NT; t += SGS)
        m = sycl::fmax(m, S[SB + h * 80 + t]);
      m = sycl::reduce_over_group(sg, m, sycl::maximum<float>());
      float l = 0.f;
      for (int t = lane; t < NT; t += SGS) {
        const float sv = S[SB + h * 80 + t];
        const float p = SI[I_TOK + t] >= 0 ? sycl::exp(sv - m) : 0.f;
        S[SB + 1024 + h * 80 + t] = p;
        l += p;
      }
      l = sycl::reduce_over_group(sg, l, sycl::plus<float>());
      if (lane == 0) {
        S[SM + 16 + h] = m;
        S[SM + 32 + h] = l;
      }
    }
    sycl::group_barrier(it.get_group());
    // PV: thread (head, 4 dims), V from SLM (tail tokens from global)
    {
      const int h = lid / 64, d0 = (lid % 64) * 4;
      float acc[4] = {0.f, 0.f, 0.f, 0.f};
      for (int t = 0; t < 64; ++t) {
        if (SI[I_TOK + t] < 0) continue;
        const float p = S[SB + 1024 + h * 80 + t];
        sycl::vec<uint16_t, 4> vv = *reinterpret_cast<const sycl::vec<uint16_t, 4>*>(VS + t * HD + d0);
#pragma unroll
        for (int j = 0; j < 4; ++j)
          acc[j] += p * bf2f(vv[j]);
      }
      for (int t = 64; t < NT; ++t) {
        const int slot = SI[I_TOK + t];
        if (slot < 0) continue;
        const float p = S[SB + 1024 + h * 80 + t];
        sycl::vec<uint16_t, 4> vv =
            *reinterpret_cast<const sycl::vec<uint16_t, 4>*>(P.v_cache + (size_t)slot * HD + d0);
#pragma unroll
        for (int j = 0; j < 4; ++j)
          acc[j] += p * bf2f(vv[j]);
      }
      float* pp = PART + ((size_t)wg * NH + h) * PART_STRIDE;
#pragma unroll
      for (int j = 0; j < 4; ++j)
        pp[4 + d0 + j] = acc[j];
      if (d0 == 0) {
        pp[0] = S[SM + 16 + h];
        pp[1] = S[SM + 32 + h];
      }
    }
  }
  PROF(12);
  grid_sync(it, ctrl, 6);
  PROF(13);

  // ================= G: merge partials, output gate =================
  {
    const int h = wg / 4;
    if (lid < NWG) {
      const float* pp = PART + ((size_t)lid * NH + h) * PART_STRIDE;
      S[SB + lid] = pp[0];
      S[SB + 32 + lid] = pp[1];
    }
    sycl::group_barrier(it.get_group());
    float M = -1e30f;
#pragma unroll 8
    for (int w = 0; w < NWG; ++w)
      M = sycl::fmax(M, S[SB + w]);
    // thread (dim lid%64, partial group lid/64 of 4 partials)
    const int dl = lid % 64, grp = lid / 64;
    const int d = (wg % 4) * 64 + dl;
    float O = 0.f, L = 0.f;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const int w = grp * 4 + q;
      const float e = sycl::exp(S[SB + w] - M);
      L += e * S[SB + 32 + w];
      O += e * PART[((size_t)w * NH + h) * PART_STRIDE + 4 + d];
    }
    S[SB + 64 + grp * 64 + dl] = O;
    S[SB + 576 + grp * 64 + dl] = L;
    sycl::group_barrier(it.get_group());
    if (lid < 64) {
      float Osum = 0.f, Lt = 0.f;
#pragma unroll
      for (int q = 0; q < 8; ++q) {
        Osum += S[SB + 64 + q * 64 + lid];
        Lt += S[SB + 576 + q * 64 + lid];
      }
      const float attn = rbf(Osum / Lt);
      const float gate = rbf(sigm(qkv_val(h * 512 + 256 + d)));
      ATT[h * HD + d] = f2bf(attn * gate);
    }
  }
  PROF(14);
  v4u32 wo[16];
  float so = 0.f;
  {
    const uint32_t tg = grid_arrive(it, ctrl);
    // o_proj storage rows 64 wg + sgid + 32 i (i = 0, 1), 8 x 256 B messages each: the first
    // KL_O messages in flight during the hand-off
#pragma unroll
    for (int j = 0; j < KL_O; ++j)
      wo[j] = *reinterpret_cast<const v4u32*>(
          P.w_o + (size_t)(wg * 64 + sgid + 32 * (j / 8)) * HS + (j % 8) * 256 + lane * 16);
    if (lid < 64) so = P.s_o[wg * 64 + lid];
    grid_wait(it, ctrl, tg, 7);
  }
  PROF(15);

  // ================= H: o_proj, AR#1, attn HC combine =================
  {
    const float xs = quant_vec(it, ATT, HS, S, SX);
    // what the post-AR combine reads from global (fixed input / stage-A partials) is
    // loaded before the AR, so nothing after the AR waits on memory
    float hres = 0.f, injt = 0.f;
    if (lid < 256) hres = bf2f(P.hidden[(lid / 64) * HS + wg * 64 + (lid % 64)]);
    if (lid < HC) {
#pragma unroll
      for (int w = 0; w < NWG; ++w)
        injt += INJ1[w * HC + lid];
    }
    {
      float acc = 0.f;
#pragma unroll
      for (int j = 0; j < 16; ++j) {
        if (j + KL_O < 16) {
          const int jn = j + KL_O;
          wo[jn] = *reinterpret_cast<const v4u32*>(
              P.w_o + (size_t)(wg * 64 + sgid + 32 * (jn / 8)) * HS + (jn % 8) * 256 + lane * 16);
        }
        acc += dot16(wo[j], S + SX + (j % 8) * 256 + lane * 16);
        if (j % 8 == 7) {
          const float t = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
          acc = 0.f;
          if (lane == 0) S[SB + sgid + 32 * (j / 8)] = t;
        }
      }
      wg_bar(it);
    }
    uint16_t mine = 0;
    if (lid < 64) mine = f2bf(((S[SB + lid] * 256.0f) * xs) * so);
    PROF(16);
    const float tot = allreduce64(it, P, ctrl, 0, tag, mine, 101);
    PROF(17);
    if (lid < 64) S[SB + 64 + lid] = tot;
    if (lid < HC) S[SM + 96 + lid] = 2.0f * sigm(rbf(injt) / (float)HC);
    wg_bar(it);
    if (lid < 256) {
      const int s = lid / 64, c = wg * 64 + (lid % 64);
      const float g = S[SM + 96 + s];
      RES2[s * HS + c] = f2bf(hres + S[SB + 64 + (lid % 64)] * g);
    }
  }
  PROF(18);
  {
    v8u16 dw[16];
    const uint32_t tg = grid_arrive(it, ctrl);
    hc_down_load<KL_DOWN>(it, P.m_down, dw);  // I's DOWN rows in flight during the hand-off
    grid_wait(it, ctrl, tg, 8);
    PROF(19);

    // ================= I: mlp HC norm + DOWN =================
    hc_norm_wg(it, RES2, P.m_hcn, S);
    hc_down_wg<KL_DOWN>(it, P.m_down, dw, P.m_inj, S, G2, INJ2);
  }
  PROF(20);
  {
    v8u16 ua[8], ub[8];
    sycl::vec<uint16_t, 4> wv8[8], wsg = {0, 0, 0, 0};
    const uint32_t tg = grid_arrive(it, ctrl);
    // J's UP rows + the router / shared-gate columns in flight during the hand-off
    hc_up_load<KL_UP>(it, P.m_up, ua, ub);
#pragma unroll
    for (int r = 0; r < 8; ++r)
      wv8[r] =
          *reinterpret_cast<const sycl::vec<uint16_t, 4>*>(P.w_gate + (size_t)(sgid * 8 + r) * HS + wg * 64 + lane * 4);
    if (sgid == 0) wsg = *reinterpret_cast<const sycl::vec<uint16_t, 4>*>(P.w_sgate + wg * 64 + lane * 4);
    grid_wait(it, ctrl, tg, 9);
    PROF(21);

    // ================= J: mlp HC UP + mix, router / shared-gate partials =====
    hc_up_wg<KL_UP>(it, G2, P.m_up, ua, ub, S, MIX2);
    float xm[4];
#pragma unroll
    for (int j = 0; j < 4; ++j)
      xm[j] = S[SB + 512 + lane * 4 + j];
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      float acc = 0.f;
#pragma unroll
      for (int j = 0; j < 4; ++j)
        acc += xm[j] * bf2f(wv8[r][j]);
      acc = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
      if (lane == 0) RP[wg * NE + sgid * 8 + r] = acc;
    }
    if (sgid == 0) {
      const sycl::vec<uint16_t, 4> wv = wsg;
      float acc = 0.f;
#pragma unroll
      for (int j = 0; j < 4; ++j)
        acc += xm[j] * bf2f(wv[j]);
      acc = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
      if (lane == 0) SGP[wg] = acc;
    }
  }
  PROF(22);
  v4u32 wsu[4];
  float ssu = 0.f;
  {
    const uint32_t tg = grid_arrive(it, ctrl);
    // shared gate_up storage row 16 wg + sgid / 2, K-split over the SG pair: half h takes the
    // 256 B chunks h, h + 2, h + 4, h + 6 (fixed addresses, all 4 in flight during the hand-off)
    {
      const uint8_t* gr = P.w_sgu + (size_t)(wg * 16 + sgid / 2) * HS + (sgid % 2) * 256 + lane * 16;
#pragma unroll
      for (int i = 0; i < 4; ++i)
        wsu[i] = *reinterpret_cast<const v4u32*>(gr + i * 512);
    }
    if (lid < 16) ssu = P.s_sgu[wg * 16 + lid];
    grid_wait(it, ctrl, tg, 10);
  }
  PROF(23);

  // ================= K: router, top-8, w13 + shared gate_up =================
  {
    float lg = -1e30f;
    {
      const int ee = lid % NE, hh = lid / NE;
      float rp[NWG / 2];
#pragma unroll
      for (int w = 0; w < NWG / 2; ++w)
        rp[w] = RP[(hh * (NWG / 2) + w) * NE + ee];
      float t = 0.f;
#pragma unroll
      for (int w = 0; w < NWG / 2; ++w)
        t += rp[w];
      S[SB + 3072 + lid] = t;
    }
    sycl::group_barrier(it.get_group());
    if (lid < NE) {
      lg = rbf(S[SB + 3072 + lid] + S[SB + 3072 + NE + lid]);
      S[SB + lid] = lg;
    }
    if (lid == NE) {
      float t = 0.f;
#pragma unroll
      for (int w = 0; w < NWG; ++w)
        t += SGP[w];
      S[SM + 48] = t;
    }
    sycl::group_barrier(it.get_group());
    const float mx = sycl::reduce_over_group(it.get_group(), lg, sycl::maximum<float>());
    const float ex = lid < NE ? sycl::exp(lg - mx) : 0.f;
    const float sum = sycl::reduce_over_group(it.get_group(), ex, sycl::plus<float>());
    if (sgid == 0) {
      // top-8 as 8 sub-group argmax rounds (value desc, ties -> lower expert id); one SG,
      // registers + shuffles only, no serialized SLM reads. Weights: exp(lg - mx) / sum.
      float v[16];
#pragma unroll
      for (int j = 0; j < 16; ++j)
        v[j] = S[SB + lane * 16 + j];
      int mysel = 0;
#pragma unroll
      for (int r = 0; r < TOPK; ++r) {
        float bv = v[0];
        int bj = 0;
#pragma unroll
        for (int j = 1; j < 16; ++j) {
          const bool gt = v[j] > bv;
          bv = gt ? v[j] : bv;
          bj = gt ? j : bj;
        }
        const float m = sycl::reduce_over_group(sg, bv, sycl::maximum<float>());
        const int cand = bv == m ? lane * 16 + bj : (1 << 30);
        const int sel = sycl::reduce_over_group(sg, cand, sycl::minimum<int>());
        if (lane == r) mysel = sel;
        if (lane == sel / 16) {
#pragma unroll
          for (int j = 0; j < 16; ++j)
            v[j] = j == sel % 16 ? -INFINITY : v[j];
        }
      }
      // slot r's expert id and weight, lanes 0..7 in parallel
      if (lane < TOPK) {
        SI[I_MISC + 8 + lane] = mysel;
        S[SM + 64 + lane] = sycl::exp(S[SB + mysel] - mx) / sum;
      }
    }
    sycl::group_barrier(it.get_group());
    if (lid == 0) {
      float t = 0.f;
      for (int k = 0; k < TOPK; ++k)
        t += S[SM + 64 + k];
      S[SM + 80] = t;
    }
    PROF(29);
    // routed gate/up rows of (slot wg/4, quarter wg%4): issued as soon as the expert is
    // known (before the activation quant, whose barriers are SLM-only)
    const int slot = wg / 4, qq = wg % 4;
    const int e = SI[I_MISC + 8 + slot];
    const uint8_t* we = P.w13 + (size_t)e * (2 * EI) * HS;
    const float sc13 = P.s13[e];
    float xs = 0.f;
    auto w13row = [&](int r) {
      const int j = sgid * 4 + r;
      const int row = j < 64 ? (qq * 64 + j) : (EI + qq * 64 + (j - 64));
      return we + (size_t)row * HS + lane * 16;
    };
    for (int r0 = 0; r0 < 4; r0 += 4) {
      sycl::vec<uint32_t, 4> w4[4][8];
#pragma unroll
      for (int r = 0; r < KL_W13; ++r) {
        const uint8_t* wr = w13row(r);
#pragma unroll
        for (int i = 0; i < 8; ++i)
          w4[r][i] = *reinterpret_cast<const sycl::vec<uint32_t, 4>*>(wr + i * 256);
      }
      xs = quant_vec(it, MIX2, HS, S, SX);  // includes an SLM-only barrier
      PROF(30);
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        if (r + KL_W13 < 4) {
          const uint8_t* wr = w13row(r + KL_W13);
#pragma unroll
          for (int i = 0; i < 8; ++i)
            w4[r + KL_W13][i] = *reinterpret_cast<const sycl::vec<uint32_t, 4>*>(wr + i * 256);
        }
        const int j = sgid * 4 + r0 + r;
        float acc = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i)
          acc += dot16(w4[r][i], S + SX + lane * 16 + i * 256);
        acc = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
        if (lane == 0) S[SB + 256 + j] = acc;
      }
    }
    wg_bar(it);
    if (lid < 64) {
      const float sc = sc13;
      const float g = rbf(((S[SB + 256 + lid] * 256.0f) * xs) * sc);
      const float u = rbf(((S[SB + 320 + lid] * 256.0f) * xs) * sc);
      ACT[slot * EI + qq * 64 + lid] = f2bf(silu(g) * u);
    }
    PROF(31);
    // shared expert gate_up: 16 cols per WG (preloaded rows)
    {
      float acc = 0.f;
#pragma unroll
      for (int i = 0; i < 4; ++i)
        acc += dot16(wsu[i], S + SX + (sgid % 2) * 256 + i * 512 + lane * 16);
      acc = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
      if (lane == 0) S[SB + 640 + sgid] = acc;
      wg_bar(it);
      // fixed-order 2-way add (half 0 + half 1), identical on every WG and rank
      if (lid < 16) SGU[wg * 16 + lid] = f2bf((((S[SB + 640 + 2 * lid] + S[SB + 641 + 2 * lid]) * 256.0f) * xs) * ssu);
    }
  }
  PROF(24);
  // L's weights (experts known since K) and the post-AR operands, in flight during the hand-off
  v4u32 w2r[16], wsd[2];
  float s2e[TOPK], ssd = 0.f, rres = 0.f, injt2 = 0.f;
  {
    const uint32_t tg = grid_arrive(it, ctrl);
#pragma unroll
    for (int r = 0; r < KL_W2; ++r) {
      const int j = sgid * 16 + r;  // 0..511
      const int k = j / 64, n = wg * 64 + (j % 64);
      const int e = SI[I_MISC + 8 + k];
      w2r[r] = *reinterpret_cast<const v4u32*>(P.w2 + ((size_t)e * HS + n) * EI + lane * 16);
    }
    // shared down storage rows 64 wg + sgid + 32 i: K = 256 = one 256 B message per row
#pragma unroll
    for (int i = 0; i < 2; ++i)
      wsd[i] = *reinterpret_cast<const v4u32*>(P.w_sdn + (size_t)(wg * 64 + sgid + 32 * i) * EI + lane * 16);
    if (lid < 64) {
#pragma unroll
      for (int k = 0; k < TOPK; ++k)
        s2e[k] = P.s2[SI[I_MISC + 8 + k]];
      ssd = P.s_sdn[wg * 64 + lid];
    }
    if (lid < 256) rres = bf2f(RES2[(lid / 64) * HS + wg * 64 + (lid % 64)]);
    if (lid < HC) {
#pragma unroll
      for (int w = 0; w < NWG; ++w)
        injt2 += INJ2[w * HC + lid];
    }
    grid_wait(it, ctrl, tg, 11);
  }
  PROF(25);

  // ================= L: down projections, combine, AR#2, ffn HC combine ====
  {
    const float s2 = quant_vec(it, ACT, TOPK * EI, S, SX);  // per-tensor over the 8 rows
    if (lid < EI) S[SB + 1024 + lid] = rbf(silu(bf2f(SGU[lid])) * bf2f(SGU[EI + lid]));
    wg_bar(it);
    const float s3 = quant_inplace(it, EI, S, SB + 1024);
    // routed w2: 8 experts x own 64 rows (preloaded)
    for (int r0 = 0; r0 < 16; r0 += 16) {
      v4u32* w4 = w2r;
#pragma unroll
      for (int r = 0; r < 16; ++r) {
        if (r + KL_W2 < 16) {
          const int jn = sgid * 16 + r + KL_W2;
          const int en = SI[I_MISC + 8 + jn / 64];
          w4[r + KL_W2] =
              *reinterpret_cast<const v4u32*>(P.w2 + ((size_t)en * HS + wg * 64 + (jn % 64)) * EI + lane * 16);
        }
        const int j = sgid * 16 + r0 + r;
        const int k = j / 64;
        float acc = dot16(w4[r], S + SX + k * EI + lane * 16);
        acc = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
        if (lane == 0) S[SB + 1536 + j] = acc;
      }
    }
    wg_bar(it);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      float acc = dot16(wsd[i], S + SB + 1024 + lane * 16);
      acc = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
      if (lane == 0) S[SB + 1280 + sgid + 32 * i] = acc;
    }
    wg_bar(it);
    uint16_t mine = 0;
    if (lid < 64) {
      float routed = 0.f;
#pragma unroll
      for (int k = 0; k < TOPK; ++k) {
        const float wk = S[SM + 64 + k] / S[SM + 80];
        const float d = rbf(((S[SB + 1536 + k * 64 + lid] * 256.0f) * s2) * s2e[k]);
        routed += wk * d;
      }
      routed = rbf(routed);
      const float sh = rbf(((S[SB + 1280 + lid] * 256.0f) * s3) * ssd);
      const float gt = sigm(S[SM + 48]);
      mine = f2bf(routed + gt * sh);
    }
    PROF(26);
    const float tot = allreduce64(it, P, ctrl, 1, tag, mine, 102);
    PROF(27);
    if (lid < 64) S[SB + 64 + lid] = tot;
    if (lid < HC) S[SM + 96 + lid] = 2.0f * sigm(rbf(injt2) / (float)HC);
    wg_bar(it);
    if (lid < 256) {
      const int s = lid / 64, c = wg * 64 + (lid % 64);
      const float g = S[SM + 96 + s];
      const float r = rres;
      const uint16_t o = f2bf(r + S[SB + 64 + (lid % 64)] * g);
      P.out[s * HS + c] = o;
      P.state[s * HS + c] = o;
    }
  }
  PROF(28);
}

}  // namespace dlfd

// ============================================================================
// Host side (one process per rank). One kernel launch per call per rank; the
// layer's host services are declared in layer_config.h.
// ============================================================================
class decoder_layer_full_decode_k;

namespace {
uint8_t* g_scratch = nullptr;  // control words (launch counter = epoch), activations, partials, SC
size_t g_scratch_bytes = 0;
uint32_t* g_mb_own = nullptr;   // this rank's mailbox (2 AR regions x 2048 words), zeroed once
uint32_t* g_mb_peer = nullptr;  // the peer's mailbox (Level Zero IPC mapping)
int g_slot_stride = 0;
int g_sc_cap = 0;
}  // namespace

// The layer's kernel entry, exported plainly (layer_tp_run calls it).
void decoder_layer_full_decode(sycl::queue& q, void* const* in, void* out, void* state, int rank) {
  dlfd::Ptrs P;
  P.w_qkv = (const uint8_t*)in[0];
  P.s_qkv = (const float*)in[1];
  P.w_o = (const uint8_t*)in[2];
  P.s_o = (const float*)in[3];
  P.w13 = (const uint8_t*)in[6];
  P.w2 = (const uint8_t*)in[7];
  P.s13 = (const float*)in[8];
  P.s2 = (const float*)in[9];
  P.w_gate = (const uint16_t*)in[10];
  P.w_sgu = (const uint8_t*)in[11];
  P.s_sgu = (const float*)in[12];
  P.w_sdn = (const uint8_t*)in[13];
  P.s_sdn = (const float*)in[14];
  P.w_sgate = (const uint16_t*)in[15];
  P.q_norm = (const uint16_t*)in[16];
  P.k_norm = (const uint16_t*)in[17];
  P.w_idx = (const uint8_t*)in[18];
  P.s_idx = (const float*)in[19];
  P.iq_norm = (const uint16_t*)in[20];
  P.ik_norm = (const uint16_t*)in[21];
  P.a_hcn = (const uint16_t*)in[22];
  P.a_down = (const uint16_t*)in[23];
  P.a_up = (const uint16_t*)in[24];
  P.a_inj = (const uint16_t*)in[25];
  P.m_hcn = (const uint16_t*)in[26];
  P.m_down = (const uint16_t*)in[27];
  P.m_up = (const uint16_t*)in[28];
  P.m_inj = (const uint16_t*)in[29];
  P.cossin = (const uint16_t*)in[30];
  P.axis_map = (const int64_t*)in[31];
  P.positions = (const int64_t*)in[36];
  P.hidden = (const uint16_t*)in[37];
  P.k_cache = (uint16_t*)in[39];
  P.v_cache = (uint16_t*)in[40];
  P.key_state = (uint16_t*)in[41];
  P.rope_pos = (int64_t*)in[42];
  P.comp_k = (uint16_t*)in[43];
  P.a_seqlen = (const int32_t*)in[44];
  P.a_tok2b = (const int32_t*)in[45];
  P.a_slot = (const int32_t*)in[46];
  P.i_seqlen = (const int32_t*)in[47];
  P.write_locs = (const int32_t*)in[52];
  P.page_table = (const int32_t*)in[55];
  P.dec_len = (const int32_t*)in[56];
  P.dec_lpos = (const int32_t*)in[57];
  P.ring_slots = (const int64_t*)in[58];
  P.group_locs = (const int64_t*)in[59];
  P.out_loc = (const int64_t*)in[63];
  P.out = (uint16_t*)out;
  P.state = (uint16_t*)state;  // in place of state.residual (input 38)
  P.scratch = g_scratch;
  P.mb_own = g_mb_own;
  P.mb_peer = g_mb_peer;
  P.rank = rank;
  P.slot_stride = g_slot_stride;
  P.sc_cap = g_sc_cap;
  q.submit([&](sycl::handler& h) {
    sycl::local_accessor<float, 1> slmf(sycl::range<1>(dlfd::SLM_F), h);
    sycl::local_accessor<int, 1> slmi(sycl::range<1>(dlfd::SLM_I), h);
    namespace syclex = sycl::ext::oneapi::experimental;
    syclex::properties kprops{
        syclex::sub_group_size<16>,
        syclex::work_group_size<dlfd::WGS>,
        sycl::ext::intel::experimental::grf_size<DLFD_GRF>};
    h.parallel_for<decoder_layer_full_decode_k>(
        sycl::nd_range<1>(dlfd::NWG * dlfd::WGS, dlfd::WGS), kprops, [=](sycl::nd_item<1> it) {
          float* S = &slmf[0];
          int* SI = &slmi[0];
          dlfd::layer_kernel(it, P, S, SI);
        });
  });
}

void layer_tp_run(sycl::queue& q, int rank, int world, void** dev_ptrs, int n) {
  (void)world;
  (void)n;
  // outputs: [0] out; [1..6] in place of inputs 38..43 (state.residual and the caches)
  decoder_layer_full_decode(q, dev_ptrs, dev_ptrs[LAYER_N_IN + 0], dev_ptrs[LAYER_N_IN + 1], rank);
}

int layer_tp_alloc_intermediates(sycl::queue& q, int rank, int world) {
  // resident grid: one WG per Xe core, all 32 must be co-resident
  const unsigned cu = q.get_device().get_info<sycl::info::device::max_compute_units>();
  (void)cu;
#if DLFD_VERBOSE
  printf(
      "DLFD: rank %d compute units %u (resident grid needs %d Xe cores x %d threads)\n",
      rank,
      cu,
      dlfd::NWG,
      dlfd::WGS / dlfd::SGS);
#endif
  // run-time shapes: slot-table row stride, compressed page-table width
  g_slot_stride = (int)layer_in_dim(46, 1);
  const long long pt_w = layer_in_dim(55, 1);
  g_sc_cap = (int)(pt_w * dlfd::CPAGE);
  if (g_slot_stride <= 0 || pt_w <= 0) {
    fprintf(stderr, "DLFD: bad run-time shapes\n");
    return -1;
  }
  g_scratch_bytes = dlfd::scratch_bytes(g_sc_cap);
  g_scratch = (uint8_t*)sycl::malloc_device(g_scratch_bytes, q);
  q.memset(g_scratch, 0, g_scratch_bytes).wait();  // once: the launch counter (epoch) starts at 0
  void* peers[8] = {nullptr};
  layer_tp_alloc_symmetric((unsigned long long)(2 * dlfd::HS * sizeof(uint32_t)), peers);  // collective
  g_mb_own = (uint32_t*)peers[rank];
  g_mb_peer = (uint32_t*)peers[(rank + 1) % world];
#if DLFD_VERBOSE
  printf("DLFD: rank %d slot_stride %d sc_cap %d scratch %zu B\n", rank, g_slot_stride, g_sc_cap, g_scratch_bytes);
#endif
  return 2;
}

void layer_tp_free_intermediates(sycl::queue& q, int rank, int world) {
  (void)world;
  if (g_scratch) {
#if DLFD_VERBOSE
    uint32_t ctl[48];
    q.memcpy(ctl, g_scratch, sizeof(ctl)).wait();
    printf(
        "DLFD_CTRL: rank %d launches %u bar %u fail %u\n",
        rank,
        ctl[dlfd::CTL_LAUNCH] / dlfd::NWG,
        ctl[dlfd::CTL_BAR],
        ctl[dlfd::CTL_FAIL]);
#endif
#if DLFD_PROF
    {
      uint64_t pr[32 * 32];
      q.memcpy(pr, g_scratch + dlfd::OFF_PROF, sizeof(pr)).wait();
      const int ids[] = {0,  1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 12, 13, 14, 15,
                         16, 17, 18, 19, 20, 21, 22, 23, 29, 30, 31, 24, 25, 26, 27, 28};
      for (int k = 0; k + 1 < 32; ++k) {
        double mn = 1e30, mx = 0, av = 0;
        for (int w = 0; w < 32; ++w) {
          double d = (double)(pr[w * 32 + ids[k + 1]] - pr[w * 32 + ids[k]]);
          av += d / 32;
          mn = d < mn ? d : mn;
          mx = d > mx ? d : mx;
        }
        printf("DLFD_STAMP rank %d seg %d->%d avg %.0f min %.0f max %.0f\n", rank, ids[k], ids[k + 1], av, mn, mx);
      }
      uint64_t ds[64];
      q.memcpy(ds, g_scratch + dlfd::OFF_PROF + dlfd::NWG * 32 * 8 + 2048, sizeof(ds)).wait();
      for (int w = 0; w < dlfd::NDWG; ++w)
        printf(
            "DLFD_DWG rank %d wg %d D(6->7) %lld | 6->s0 %lld s0->s1 %lld s1->s2 %lld s2->s3 %lld s3->7 %lld\n",
            rank,
            w,
            (long long)(pr[w * 32 + 7] - pr[w * 32 + 6]),
            (long long)(ds[w * 4 + 0] - pr[w * 32 + 6]),
            (long long)(ds[w * 4 + 1] - ds[w * 4 + 0]),
            (long long)(ds[w * 4 + 2] - ds[w * 4 + 1]),
            (long long)(ds[w * 4 + 3] - ds[w * 4 + 2]),
            (long long)(pr[w * 32 + 7] - ds[w * 4 + 3]));
      double tot = 0;
      for (int w = 0; w < 32; ++w)
        tot += (double)(pr[w * 32 + 28] - pr[w * 32 + 0]) / 32;
      printf("DLFD_STAMP rank %d total %.0f\n", rank, tot);
      uint32_t dbg[32];
      q.memcpy(dbg, g_scratch + dlfd::OFF_PROF + dlfd::NWG * 32 * 8, sizeof(dbg)).wait();
      printf(
          "DLFD_SELT rank %d pass0 %d pass1 %d pass2 %d pass3 %d cnt %d scans %d write %d\n",
          rank,
          (int)(dbg[20] - dbg[27]),
          (int)(dbg[21] - dbg[20]),
          (int)(dbg[22] - dbg[21]),
          (int)(dbg[23] - dbg[22]),
          (int)(dbg[24] - dbg[23]),
          (int)(dbg[25] - dbg[24]),
          (int)(dbg[26] - dbg[25]));
      printf(
          "DLFD_SEL rank %d len %u passes %u bin/rem %u/%u %u/%u %u/%u %u/%u\n",
          rank,
          dbg[17],
          dbg[16],
          dbg[0],
          dbg[1],
          dbg[4],
          dbg[5],
          dbg[8],
          dbg[9],
          dbg[12],
          dbg[13]);
    }
#endif
    sycl::free(g_scratch, q);
    g_scratch = nullptr;
  }
}
