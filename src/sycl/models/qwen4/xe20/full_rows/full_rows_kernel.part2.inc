// SPDX-License-Identifier: Apache-2.0

// HC UP for the WG's 64 hidden columns x 4 streams of every row, sigmoid gate x normed, mean of the
// 4 streams -> mixout[r][wg*64 + c] (bf16) and S[S_MID + 4096 + r*64 + c] (float of the bf16).
static inline void hc_up_load(sycl::nd_item<1>& it, const uint16_t* wup, v8u16 (&a)[8], v8u16 (&b)[8]) {
  auto sg = it.get_sub_group();
  const int sgid = sg.get_group_linear_id();
  const int lane = sg.get_local_linear_id();
  const int wg = it.get_group(0);
#pragma unroll
  for (int r8 = 0; r8 < 8; ++r8) {
    const int j = sgid * 8 + r8;
    const int Rr = (j / 64) * HS + wg * 64 + (j % 64);
    const v8u16* p = reinterpret_cast<const v8u16*>(wup + (size_t)Rr * LOWR + lane * 16);
    a[r8] = p[0];
    b[r8] = p[1];
  }
}
static inline void
hc_up(sycl::nd_item<1>& it, int R, const uint16_t* gin, v8u16 (&a)[8], v8u16 (&b)[8], float* S, uint16_t* mixout) {
  const int lid = it.get_local_linear_id();
  const int wg = it.get_group(0);
  auto sg = it.get_sub_group();
  const int sgid = sg.get_group_linear_id();
  const int lane = sg.get_local_linear_id();
  for (int idx = lid; idx < R * 256; idx += WGS)
    S[S_MID + (idx & ~255) + perm16(idx & 255)] = bf2f(gin[idx]);
  wg_bar(it);
#pragma unroll
  for (int r8 = 0; r8 < 8; ++r8) {
    const int j = sgid * 8 + r8;
    float wf[16];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      wf[i] = bf2f(a[r8][i]);
      wf[8 + i] = bf2f(b[r8][i]);
    }
#pragma unroll
    for (int r = 0; r < MR; ++r) {
      if (r < R) {
        float acc = dotp16(wf, S + S_MID + r * 256, lane);
        acc = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
        if (lane == 0) S[S_MID + 2048 + r * 256 + j] = sigm(rbf(acc)) * S[S_NW + r * 256 + j];
      }
    }
  }
  wg_bar(it);
  for (int idx = lid; idx < R * 64; idx += WGS) {
    const int r = idx / 64, c = idx % 64;
    const float* pp = S + S_MID + 2048 + r * 256 + c;
    const float t = pp[0] + pp[64] + pp[128] + pp[192];
    const uint16_t m = f2bf(t * 0.25f);
    S[S_MID + 4096 + r * 64 + c] = bf2f(m);
    mixout[r * HS + wg * 64 + c] = m;
  }
  wg_bar(it);
}

// in-kernel TP2 all-reduce of the WG's 64 columns of every row; threads lid < 64*R hold `mine`
// (row lid/64, column lid%64). Region reg holds MR rows x 2048 words. Returns rank0 + rank1.
static inline float allreduce_rows(
    sycl::nd_item<1>& it, const Ptrs& P, uint32_t* ctrl, int reg, uint32_t tag, uint16_t mine, int R, uint32_t code) {
  const int lid = it.get_local_linear_id();
  const int wg = it.get_group(0);
  float res = 0.f;
  if (lid < 64 * R) {
    const int r = lid / 64, c = lid % 64;
    const int idx = (reg * MR + r) * HS + wg * 64 + c;
    sys_atomic_u32(P.mb_peer[idx]).store(((uint32_t)mine << 16) | tag);
    sys_atomic_u32 own(P.mb_own[idx]);
    uint32_t w = own.load();
    uint32_t spins = 0;
    uint64_t t0 = 0;
    while ((w & 0xffffu) != tag) {
      if ((++spins & 255u) == 0 && qwen4_mono::wait_gives_up(ctrl + CTL_FAIL, t0, code)) break;
      w = own.load();
    }
    const float o = bf2f(w >> 16), m = bf2f(mine);
    res = rbf(P.rank == 0 ? m + o : o + m);
  }
  return res;
}

using v8u32 = sycl::vec<uint32_t, 8>;
// routed-expert weights (Layout-B, K rows of N bytes): 16 columns n0 + lane x 32 K rows k0 .. +31, the
// same registers as a lane's 32 B load of its row in the [N][K] layout (dword i = K k0 + 4i .. +3)
static inline v8u32 ldB(const uint8_t* base, int pitch, int rows, int n0, int k0) {
  sycl::uint4 lo, hi;
  sgl_kernel::stage::xe20::ld_kcols(lo, hi, base, pitch, rows, n0, k0);
  return v8u32(lo[0], lo[1], lo[2], lo[3], hi[0], hi[1], hi[2], hi[3]);
}
// 16 decoded weights dotted with 16 bf16 held as 8 packed dwords (element 2m = low half)
static inline float dot_bf(const float* wf, const uint32_t* xr) {
  float acc = 0.f;
#pragma unroll
  for (int m = 0; m < 8; ++m) {
    acc += sycl::bit_cast<float>(xr[m] << 16) * wf[2 * m];
    acc += sycl::bit_cast<float>(xr[m] & 0xffff0000u) * wf[2 * m + 1];
  }
  return acc;
}
// NRW fp8 weight rows of K = 2048 (8 chunks of 256 B; lane l takes bytes [256 c + 16 l, +16)), applied to the
// bf16 activation rows XB + r * 2048 (SLM) of every row r in rmask: chunk-outer, so each activation slice is
// loaded into registers once and used by all NRW weight rows; the next chunk's weights are in flight while
// the current one is consumed. acc[i][r] += w_i . x_r (raw: weight value / 256).
template <int NRW>
static inline void gemv_pre(const uint8_t* const (&wr)[NRW], int nrow, int lane, v4u32 (&wc)[NRW]) {
#pragma unroll
  for (int i = 0; i < NRW; ++i)
    if (i < nrow) wc[i] = *reinterpret_cast<const v4u32*>(wr[i] + lane * 16);
}
template <int NRW, int MP>
static inline void gemv_run(
    const uint8_t* const (&wr)[NRW],
    int nrow,
    const uint16_t* XB,
    const uint32_t (&rmr)[NRW],
    int lane,
    v4u32 (&wc)[NRW],
    float (&acc)[NRW][MP]) {
  uint32_t rmask = 0;
#pragma unroll
  for (int i = 0; i < NRW; ++i)
    rmask |= rmr[i];
  v4u32 wn[NRW];
#pragma unroll
  for (int c = 0; c < 8; ++c) {
    if (c < 7) {
#pragma unroll
      for (int i = 0; i < NRW; ++i)
        if (i < nrow) wn[i] = *reinterpret_cast<const v4u32*>(wr[i] + (c + 1) * 256 + lane * 16);
    }
    if constexpr (MP <= 2) {
      // activations unpacked to fp32 once per chunk, reused by all NRW weight rows
      float xf[MP][16];
#pragma unroll
      for (int r = 0; r < MP; ++r) {
        if ((rmask >> r) & 1u) {
          const uint32_t* xp = reinterpret_cast<const uint32_t*>(XB) + r * (HS / 2) + c * 128 + lane;
#pragma unroll
          for (int m = 0; m < 8; ++m) {
            const uint32_t x2 = xp[m * 16];
            xf[r][2 * m] = sycl::bit_cast<float>(x2 << 16);
            xf[r][2 * m + 1] = sycl::bit_cast<float>(x2 & 0xffff0000u);
          }
        }
      }
#pragma unroll
      for (int i = 0; i < NRW; ++i) {
        if (i < nrow) {
          float wf[16];
          dec16(wc[i], wf);
#pragma unroll
          for (int r = 0; r < MP; ++r)
            if ((rmr[i] >> r) & 1u) acc[i][r] += dotf16(wf, xf[r]);
        }
      }
    } else {
      uint32_t xr[MP][8];
#pragma unroll
      for (int r = 0; r < MP; ++r) {
        if ((rmask >> r) & 1u) {
          const uint32_t* xp = reinterpret_cast<const uint32_t*>(XB) + r * (HS / 2) + c * 128 + lane;
#pragma unroll
          for (int m = 0; m < 8; ++m)
            xr[r][m] = xp[m * 16];
        }
      }
#pragma unroll
      for (int i = 0; i < NRW; ++i) {
        if (i < nrow) {
          float wf[16];
          dec16(wc[i], wf);
#pragma unroll
          for (int r = 0; r < MP; ++r)
            if ((rmr[i] >> r) & 1u) acc[i][r] += dot_bf(wf, xr[r]);
        }
      }
    }
    if (c < 7) {
#pragma unroll
      for (int i = 0; i < NRW; ++i)
        wc[i] = wn[i];
    }
  }
}
template <int NRW, int MP>
static inline void gemv2048m(
    const uint8_t* const (&wr)[NRW],
    int nrow,
    const uint16_t* XB,
    const uint32_t (&rmr)[NRW],
    int lane,
    float (&acc)[NRW][MP]) {
  v4u32 wc[NRW];
  gemv_pre<NRW>(wr, nrow, lane, wc);
  gemv_run<NRW, MP>(wr, nrow, XB, rmr, lane, wc, acc);
}
template <int NRW, int MP>
static inline void gemv2048p(
    const uint8_t* const (&wr)[NRW],
    int nrow,
    const uint16_t* XB,
    uint32_t rmask,
    int lane,
    v4u32 (&wc)[NRW],
    float (&acc)[NRW][MP]) {
  uint32_t rmr[NRW];
#pragma unroll
  for (int i = 0; i < NRW; ++i)
    rmr[i] = rmask;
  gemv_run<NRW, MP>(wr, nrow, XB, rmr, lane, wc, acc);
}
// per-row dynamic fp8 quant of bf16 rows (pitch n) -> bf16 of the e4m3 grid value (exact) at XB[r*n + i]
static inline void
quant_rows_b(sycl::nd_item<1>& it, const uint16_t* src, int n, int R, float* S, uint16_t* XB, int scd) {
  const int lid = it.get_local_linear_id();
  auto sg = it.get_sub_group();
  const int sgid = sg.get_group_linear_id();
  const int lane = sg.get_local_linear_id();
  for (int r = 0; r < R; ++r) {
    float mx = 0.f;
    for (int i = lid; i < n; i += WGS)
      mx = sycl::fmax(mx, sycl::fabs(bf2f(src[r * n + i])));
    mx = sycl::reduce_over_group(sg, mx, sycl::maximum<float>());
    if (lane == 0) S[S_SM + 256 + r * 32 + sgid] = mx;
  }
  wg_bar(it);
  if (lid < R) {
    float m = S[S_SM + 256 + lid * 32];
    for (int q = 1; q < NSG; ++q)
      m = sycl::fmax(m, S[S_SM + 256 + lid * 32 + q]);
    S[scd + lid] = sycl::fmax(m / 448.0f, 1e-10f);
  }
  wg_bar(it);
  for (int r = 0; r < R; ++r) {
    const float scale = S[scd + r];
    for (int i = lid; i < n; i += WGS) {
      const float q = sycl::fmin(sycl::fmax(bf2f(src[r * n + i]) / scale, -448.0f), 448.0f);
      XB[r * n + permb(i)] = f2bf(q_e4m3(q));
    }
  }
  wg_bar(it);
}

// ============================================================================
// DPAS GEMV engine: activations = A (MP rows, rows >= R zero), weights = B (16 output rows per SG,
// lane n = output row n, read straight from the production [N][K] K-contiguous storage), fp32 accumulate.
//   A in SLM ("AK" layout): u16 AK[kpos * MP + m]; lane l of k-block kb loads the MP halves at kpos = 16 kb + l.
//   fp8 weights: a lane's 32 B = two k-blocks; the bit-only e4m3 decode yields k pairs {0,2},{1,3} per dword,
//   so the A side stores element k at kpos = kperm(k) (swap of k bits 0/1; self-inverse) -> no shuffles.
//   W8A8 (qkv/index, o_proj, shared gate_up/down): exact e4m3 -> fp16 (x 2^-8, folded into the x256 scale),
//   activations = e4m3 grid values in fp16 (exact), f16 DPAS. W8A16 routed experts: e4m3 -> bf16 exactly
//   (via the exact fp16 value; subnormals renormalized by the conversion), bf16 activations, bf16 DPAS.
//   HC (bf16 x bf16): natural k order (bf16 rows are already VNNI pairs).
// ============================================================================
constexpr int CROWS_ = IDX_N + QKV_N;  // 5248 combined C rows
#if defined(__clang__)
typedef short dpas_s2 __attribute__((ext_vector_type(2)));
typedef short dpas_s4 __attribute__((ext_vector_type(4)));
typedef short dpas_s8 __attribute__((ext_vector_type(8)));
typedef int dpas_i8 __attribute__((ext_vector_type(8)));
typedef float dpas_f2 __attribute__((ext_vector_type(2)));
typedef float dpas_f4 __attribute__((ext_vector_type(4)));
typedef float dpas_f8 __attribute__((ext_vector_type(8)));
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
  T& operator[](int i) {
    return v[i];
  }
  const T& operator[](int i) const {
    return v[i];
  }
};
typedef hvec<short, 2> dpas_s2;
typedef hvec<short, 4> dpas_s4;
typedef hvec<short, 8> dpas_s8;
typedef hvec<int, 8> dpas_i8;
typedef hvec<float, 2> dpas_f2;
typedef hvec<float, 4> dpas_f4;
typedef hvec<float, 8> dpas_f8;
#endif
}  // namespace dlfdm
#ifdef __SYCL_DEVICE_ONLY__
SYCL_EXTERNAL dlfdm::dpas_f8
intel_sub_group_f16_f16_matrix_mad_k16(dlfdm::dpas_s8 a, dlfdm::dpas_i8 b, dlfdm::dpas_f8 acc);
SYCL_EXTERNAL dlfdm::dpas_f4
intel_sub_group_f16_f16_matrix_mad_k16(dlfdm::dpas_s4 a, dlfdm::dpas_i8 b, dlfdm::dpas_f4 acc);
SYCL_EXTERNAL dlfdm::dpas_f2
intel_sub_group_f16_f16_matrix_mad_k16(dlfdm::dpas_s2 a, dlfdm::dpas_i8 b, dlfdm::dpas_f2 acc);
SYCL_EXTERNAL dlfdm::dpas_f8
intel_sub_group_bf16_bf16_matrix_mad_k16(dlfdm::dpas_s8 a, dlfdm::dpas_i8 b, dlfdm::dpas_f8 acc);
SYCL_EXTERNAL dlfdm::dpas_f4
intel_sub_group_bf16_bf16_matrix_mad_k16(dlfdm::dpas_s4 a, dlfdm::dpas_i8 b, dlfdm::dpas_f4 acc);
SYCL_EXTERNAL dlfdm::dpas_f2
intel_sub_group_bf16_bf16_matrix_mad_k16(dlfdm::dpas_s2 a, dlfdm::dpas_i8 b, dlfdm::dpas_f2 acc);
#else
inline dlfdm::dpas_f8 intel_sub_group_f16_f16_matrix_mad_k16(dlfdm::dpas_s8, dlfdm::dpas_i8, dlfdm::dpas_f8 c) {
  return c;
}
inline dlfdm::dpas_f4 intel_sub_group_f16_f16_matrix_mad_k16(dlfdm::dpas_s4, dlfdm::dpas_i8, dlfdm::dpas_f4 c) {
  return c;
}
inline dlfdm::dpas_f2 intel_sub_group_f16_f16_matrix_mad_k16(dlfdm::dpas_s2, dlfdm::dpas_i8, dlfdm::dpas_f2 c) {
  return c;
}
inline dlfdm::dpas_f8 intel_sub_group_bf16_bf16_matrix_mad_k16(dlfdm::dpas_s8, dlfdm::dpas_i8, dlfdm::dpas_f8 c) {
  return c;
}
inline dlfdm::dpas_f4 intel_sub_group_bf16_bf16_matrix_mad_k16(dlfdm::dpas_s4, dlfdm::dpas_i8, dlfdm::dpas_f4 c) {
  return c;
}
inline dlfdm::dpas_f2 intel_sub_group_bf16_bf16_matrix_mad_k16(dlfdm::dpas_s2, dlfdm::dpas_i8, dlfdm::dpas_f2 c) {
  return c;
}
#endif
namespace dlfdm {
template <int MP>
struct DT;
template <>
struct DT<2> {
  typedef dpas_s2 A;
  typedef dpas_f2 C;
};
template <>
struct DT<4> {
  typedef dpas_s4 A;
  typedef dpas_f4 C;
};
template <>
struct DT<8> {
  typedef dpas_s8 A;
  typedef dpas_f8 C;
};
template <int MP>
static inline typename DT<MP>::A lda(const uint16_t* p) {
  return *reinterpret_cast<const typename DT<MP>::A*>(p);
}
template <int MP>
static inline typename DT<MP>::C mma_h(typename DT<MP>::A a, dpas_i8 b, typename DT<MP>::C c) {
  return intel_sub_group_f16_f16_matrix_mad_k16(a, b, c);
}
template <int MP>
static inline typename DT<MP>::C mma_b(typename DT<MP>::A a, dpas_i8 b, typename DT<MP>::C c) {
  return intel_sub_group_bf16_bf16_matrix_mad_k16(a, b, c);
}
static inline int kperm(int k) {
  return (k & ~3) | ((k & 1) << 1) | ((k >> 1) & 1);
}
static inline uint32_t e4m3x2_h(uint32_t e) {
  return ((e & 0x00800080u) << 8) | ((e & 0x007f007fu) << 7);
}
// fp16 pair (exact e4m3 values x 2^-8, <= 4 significant bits) -> bf16 pair, exact
static inline uint32_t h2bf(uint32_t hp) {
  const sycl::vec<float, 2> f = sycl::bit_cast<sycl::vec<sycl::half, 2>>(hp).convert<float>();
  return (sycl::bit_cast<uint32_t>(f[0]) >> 16) | (sycl::bit_cast<uint32_t>(f[1]) & 0xffff0000u);
}
// a lane's 32 fp8 bytes (k-blocks 2p, 2p+1 of its row) -> two f16 B operands (kperm order)
static inline void bh_fp8(const v8u32& w, dpas_i8& b0, dpas_i8& b1) {
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    b0[2 * q] = (int)e4m3x2_h(w[q] & 0x00ff00ffu);
    b0[2 * q + 1] = (int)e4m3x2_h((w[q] >> 8) & 0x00ff00ffu);
    b1[2 * q] = (int)e4m3x2_h(w[4 + q] & 0x00ff00ffu);
    b1[2 * q + 1] = (int)e4m3x2_h((w[4 + q] >> 8) & 0x00ff00ffu);
  }
}
// same, bf16 B operands
static inline void bb_fp8(const v8u32& w, dpas_i8& b0, dpas_i8& b1) {
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    b0[2 * q] = (int)h2bf(e4m3x2_h(w[q] & 0x00ff00ffu));
    b0[2 * q + 1] = (int)h2bf(e4m3x2_h((w[q] >> 8) & 0x00ff00ffu));
    b1[2 * q] = (int)h2bf(e4m3x2_h(w[4 + q] & 0x00ff00ffu));
    b1[2 * q + 1] = (int)h2bf(e4m3x2_h((w[4 + q] >> 8) & 0x00ff00ffu));
  }
}
static inline dpas_i8 bnat(const v8u32& w) {
  dpas_i8 b;
#pragma unroll
  for (int j = 0; j < 8; ++j)
    b[j] = (int)w[j];
  return b;
}
static inline uint16_t hbits(float v) {
  return sycl::bit_cast<uint16_t>((sycl::half)v);
}
// store MP u16 (one k position, all rows) at AK + kp*MP
template <int MP>
static inline void st_ak(uint16_t* AK, int kp, const uint16_t (&v)[MP]) {
  typename DT<MP>::A a;
#pragma unroll
  for (int m = 0; m < MP; ++m)
    a[m] = (short)v[m];
  *reinterpret_cast<typename DT<MP>::A*>(AK + kp * MP) = a;
}
// per-row dynamic fp8 quant of R bf16 rows (pitch n) -> e4m3 grid values as fp16 in AK (kperm order, rows >= R
// zero); scales -> S[scd + r]
template <int MP>
static inline void
quant_rows_ak(sycl::nd_item<1>& it, const uint16_t* src, int n, int R, float* S, uint16_t* AK, int scd) {
  const int lid = it.get_local_linear_id();
  auto sg = it.get_sub_group();
  const int sgid = sg.get_group_linear_id();
  const int lane = sg.get_local_linear_id();
  for (int r = 0; r < R; ++r) {
    float mx = 0.f;
    for (int i = lid; i < n; i += WGS)
      mx = sycl::fmax(mx, sycl::fabs(bf2f(src[r * n + i])));
    mx = sycl::reduce_over_group(sg, mx, sycl::maximum<float>());
    if (lane == 0) S[S_SM + 256 + r * 32 + sgid] = mx;
  }
  wg_bar(it);
  if (lid < R) {
    float m = S[S_SM + 256 + lid * 32];
    for (int q = 1; q < NSG; ++q)
      m = sycl::fmax(m, S[S_SM + 256 + lid * 32 + q]);
    S[scd + lid] = sycl::fmax(m / 448.0f, 1e-10f);
  }
  wg_bar(it);
  float inv[MP];
#pragma unroll
  for (int r = 0; r < MP; ++r)
    inv[r] = r < R ? S[scd + r] : 1.0f;
  for (int i = lid; i < n; i += WGS) {
    uint16_t v[MP];
#pragma unroll
    for (int r = 0; r < MP; ++r) {
      v[r] = 0;
      if (r < R) {
        const float q = sycl::fmin(sycl::fmax(bf2f(src[r * n + i]) / inv[r], -448.0f), 448.0f);
        v[r] = hbits(q_e4m3(q));
      }
    }
    st_ak<MP>(AK, kperm(i), v);
  }
  wg_bar(it);
}

// stream np 32 B pairs of the lane's fp8 weight row through DPAS: pair i is half (i & 1) of the 64 B quad
// q0 + qstep * (i >> 1) (k-blocks 2p, 2p+1 with p = 2 quad + (i & 1)), so a split always reads whole 64 B lines;
// wa holds the first 4 pairs (preloaded by the caller, see pidx); groups of 4 double-buffered.
static inline int pidx(int q0, int qstep, int i) {
  return 2 * (q0 + qstep * (i >> 1)) + (i & 1);
}
template <int MP, bool BF>
static inline void gemv_pairs(
    const uint8_t* wrow,
    int p0,
    int pstep,
    int np,
    const uint16_t* AK,
    v8u32 (&wa)[4],
    typename DT<MP>::C& acc,
    int lane) {
  v8u32 wb[4];
  for (int g = 0; g < np; g += 4) {
    if (g + 4 < np) {
#pragma unroll
      for (int q = 0; q < 4; ++q)
        wb[q] = *reinterpret_cast<const v8u32*>(wrow + (size_t)pidx(p0, pstep, sycl::min(g + 4 + q, np - 1)) * 32);
    }
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      if (g + q < np) {
        const int pp = pidx(p0, pstep, g + q);
        dpas_i8 b0, b1;
        if constexpr (BF)
          bb_fp8(wa[q], b0, b1);
        else
          bh_fp8(wa[q], b0, b1);
        const typename DT<MP>::A a0 = lda<MP>(AK + ((2 * pp) * 16 + lane) * MP);
        const typename DT<MP>::A a1 = lda<MP>(AK + ((2 * pp + 1) * 16 + lane) * MP);
        if constexpr (BF) {
          acc = mma_b<MP>(a0, b0, acc);
          acc = mma_b<MP>(a1, b1, acc);
        } else {
          acc = mma_h<MP>(a0, b0, acc);
          acc = mma_h<MP>(a1, b1, acc);
        }
      }
    }
    if (g + 4 < np) {
#pragma unroll
      for (int q = 0; q < 4; ++q)
        wa[q] = wb[q];
    }
  }
}

// K = 2048 activation prologue from registers (one global pass): thread holds k = 4 lid .. 4 lid + 3 of every row;
// optional exact bf16 copy -> AKB; per-row dynamic fp8 quant (e4m3 grid values as fp16) -> AKQ; scales -> S[scd + r]
template <int MP, bool BFCOPY>
static inline void
quant2048_ak(sycl::nd_item<1>& it, const uint16_t* src, int R, float* S, uint16_t* AKQ, int scd, uint16_t* AKB) {
  const int lid = it.get_local_linear_id();
  auto sg = it.get_sub_group();
  const int sgid = sg.get_group_linear_id();
  const int lane = sg.get_local_linear_id();
  const int i0 = lid * 4;
  uint16_t xv[4][MP];
#pragma unroll
  for (int r = 0; r < MP; ++r) {
    sycl::vec<uint16_t, 4> v4 = {0, 0, 0, 0};
    if (r < R) v4 = *reinterpret_cast<const sycl::vec<uint16_t, 4>*>(src + r * HS + i0);
#pragma unroll
    for (int j = 0; j < 4; ++j)
      xv[j][r] = v4[j];
  }
  if constexpr (BFCOPY) {
#pragma unroll
    for (int j = 0; j < 4; ++j)
      st_ak<MP>(AKB, kperm(i0 + j), xv[j]);
  }
#pragma unroll
  for (int r = 0; r < MP; ++r) {
    if (r < R) {
      float mx = 0.f;
#pragma unroll
      for (int j = 0; j < 4; ++j)
        mx = sycl::fmax(mx, sycl::fabs(bf2f(xv[j][r])));
      mx = sycl::reduce_over_group(sg, mx, sycl::maximum<float>());
      if (lane == 0) S[S_SM + 256 + r * 32 + sgid] = mx;
    }
  }
  wg_bar(it);
  if (lid < R) {
    float m = S[S_SM + 256 + lid * 32];
    for (int q = 1; q < NSG; ++q)
      m = sycl::fmax(m, S[S_SM + 256 + lid * 32 + q]);
    S[scd + lid] = sycl::fmax(m / 448.0f, 1e-10f);
  }
  wg_bar(it);
  float sc[MP];
#pragma unroll
  for (int r = 0; r < MP; ++r)
    sc[r] = r < R ? S[scd + r] : 1.0f;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    uint16_t v[MP];
#pragma unroll
    for (int r = 0; r < MP; ++r) {
      v[r] = 0;
      if (r < R) v[r] = hbits(q_e4m3(sycl::fmin(sycl::fmax(bf2f(xv[j][r]) / sc[r], -448.0f), 448.0f)));
    }
    st_ak<MP>(AKQ, kperm(i0 + j), v);
  }
  wg_bar(it);
}

// ---------------- HC stages, DPAS (A / I and B / J) ----------------
// DOWN [256][8192] bf16: WG w -> tile tt = w % 16 (rows 16 tt + lane), K half h = w / 16 (streams 2h, 2h+1);
// SG s takes k-blocks s + 32 i (i < 8) of the half; 32 K-split partials summed in a fixed order in SLM.
static inline void hc_down_load_d(sycl::nd_item<1>& it, const uint16_t* wdown, v8u32 (&wv)[8]) {
  auto sg = it.get_sub_group();
  const int sgid = sg.get_group_linear_id();
  const int lane = sg.get_local_linear_id();
  const int wg = it.get_group(0);
  const uint16_t* wr = wdown + (size_t)((wg % 16) * 16 + lane) * HCN + (wg / 16) * 4096 + sgid * 16;
#pragma unroll
  for (int i = 0; i < 8; ++i)
    wv[i] = *reinterpret_cast<const v8u32*>(wr + i * 512);
}
// grouped gemma RMSNorm (group 2048) of every row's 4 streams; the normed K half -> AK (bf16, natural order);
// DOWN partial (half h) -> gpart[h][r][256]; inject logit partials -> injout[r][wg][4]; the WG's own 4 x 64
// normed columns of every row -> S[S_NW + r*256 + s*64 + c].
template <int MP>
static inline void hc_norm_down_d(
    sycl::nd_item<1>& it,
    int R,
    const uint16_t* src,
    const uint16_t* wn,
    const uint16_t* winj,
    float* S,
    float* gpart,
    float* injout,
    v8u32 (&wv)[8]) {
  const int lid = it.get_local_linear_id();
  const int wg = it.get_group(0);
  auto sg = it.get_sub_group();
  const int sgid = sg.get_group_linear_id();
  const int lane = sg.get_local_linear_id();
  const int h = wg / 16, tt = wg % 16;
  uint16_t* AK = reinterpret_cast<uint16_t*>(S + S_BIG);  // [4096][MP] bf16
  float* PP = S + S_MID;                                  // [32][MP][16] partials
  const int base = lid * 16;
  v8u16 ia = {0, 0, 0, 0, 0, 0, 0, 0}, ib = ia;
  if (sgid < HC) {
    const v8u16* p = reinterpret_cast<const v8u16*>(winj + (size_t)sgid * HCN + wg * 256 + lane * 16);
    ia = p[0];
    ib = p[1];
  }
  // sum of squares per (row, stream): thread covers 16 elements of all 8192
#pragma unroll
  for (int r = 0; r < MP; ++r) {
    if (r < R) {
      const v8u16* p = reinterpret_cast<const v8u16*>(src + (size_t)r * HCN + base);
      const v8u16 a = p[0], b = p[1];
      float ss = 0.f;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float x = bf2f(a[i]);
        ss += x * x;
      }
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float x = bf2f(b[i]);
        ss += x * x;
      }
      ss = sycl::reduce_over_group(sg, ss, sycl::plus<float>());
      if (lane == 0) S[S_SM + r * 32 + sgid] = ss;
    }
  }
  wg_bar(it);
  if (lid < 4 * R) {
    const int r = lid / 4, s = lid % 4;
    float t = 0.f;
    for (int j = 0; j < 8; ++j)
      t += S[S_SM + r * 32 + s * 8 + j];
    S[S_SM + 256 + r * 4 + s] = 1.0f / sycl::sqrt(t / (float)HS + EPS);
  }
  wg_bar(it);
  {
    // normed K half: thread takes 8 consecutive k of the half
    const int kk = lid * 8;
    const int kg = h * 4096 + kk;
    const int strm = kg / HS;
    const v8u16 w8 = *reinterpret_cast<const v8u16*>(wn + kg);
    uint16_t vv[8][MP];
#pragma unroll
    for (int r = 0; r < MP; ++r) {
      if (r < R) {
        const float rs = S[S_SM + 256 + r * 4 + strm];
        const v8u16 x8 = *reinterpret_cast<const v8u16*>(src + (size_t)r * HCN + kg);
#pragma unroll
        for (int j = 0; j < 8; ++j)
          vv[j][r] = f2bf((bf2f(x8[j]) * rs) * (1.0f + bf2f(w8[j])));
      } else {
#pragma unroll
        for (int j = 0; j < 8; ++j)
          vv[j][r] = 0;
      }
    }
#pragma unroll
    for (int j = 0; j < 8; ++j)
      st_ak<MP>(AK, kk + j, vv[j]);
  }
  for (int idx = lid; idx < R * 256; idx += WGS) {
    const int r = idx / 256, s = (idx % 256) / 64, c = idx % 64;
    const int k = s * HS + wg * 64 + c;
    const float rs = S[S_SM + 256 + r * 4 + s];
    S[S_NW + r * 256 + s * 64 + c] = bf2f(f2bf((bf2f(src[(size_t)r * HCN + k]) * rs) * (1.0f + bf2f(wn[k]))));
  }
  wg_bar(it);
  // DOWN: 8 k-blocks of this SG
  {
    typename DT<MP>::C acc = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int kb = sgid + 32 * i;
      acc = mma_b<MP>(lda<MP>(AK + (kb * 16 + lane) * MP), bnat(wv[i]), acc);
    }
#pragma unroll
    for (int m = 0; m < MP; ++m)
      PP[(sgid * MP + m) * 16 + lane] = acc[m];
  }
  // inject logit partials: k = 256 wg + 16 lane + j lies in this WG's half
  if (sgid < HC) {
    const int kl = 256 * tt + lane * 16;
#pragma unroll
    for (int r = 0; r < MP; ++r) {
      if (r < R) {
        float a2 = 0.f;
#pragma unroll
        for (int j = 0; j < 8; ++j)
          a2 += bf2f(AK[(kl + j) * MP + r]) * bf2f(ia[j]);
#pragma unroll
        for (int j = 0; j < 8; ++j)
          a2 += bf2f(AK[(kl + 8 + j) * MP + r]) * bf2f(ib[j]);
        a2 = sycl::reduce_over_group(sg, a2, sycl::plus<float>());
        if (lane == 0) injout[(r * NWG + wg) * HC + sgid] = a2;
      }
    }
  }
  wg_bar(it);
  if (lid < 16 * R) {
    const int r = lid / 16, n = lid % 16;
    float t = 0.f;
#pragma unroll 8
    for (int s = 0; s < 32; ++s)
      t += PP[(s * MP + r) * 16 + n];
    gpart[(h * MR + r) * 256 + tt * 16 + n] = t;
  }
}
