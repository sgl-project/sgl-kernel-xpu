// SPDX-License-Identifier: Apache-2.0
#if F_DPAS
// ---- DPAS partial attention: all of this WG's tokens at once, exact softmax over the WG ----
// 16-token groups; QK^T = q[8 heads] (A, from SLM) x K^T (B: lane t reads its own token's 32 B K slice,
// no repack), QS sub-groups per group split d; scores -> SLM; per-head max / exp / sum (SG h); P^T as
// the PV B operand (columns 0..7 = bf16 hi of heads 0..7, 8..15 = the bf16 residual lo), V^T as the
// A operand (lane t reads 8 dims of its own token's V row, no repack): SG s owns dims 8 s .. 8 s + 7.
constexpr int NTOK = 64 * MP;                        // 4 * BPW (GW = 32 / MP)
constexpr int G16 = NTOK / 16;                       // full groups (8 | 16 | 32)
constexpr int QS = MP == 2 ? 4 : (MP == 4 ? 2 : 1);  // sub-groups per group in QK (G16 * QS = 32)
constexpr int KST = 16 / QS;                         // 16-dim k-steps per QK part
constexpr int NGT = NTOK + 16;                       // token capacity incl. the tail group
const int seq_i = P.i_seqlen[r];
const int bidx = P.a_tok2b[r];
const int seq_a = P.a_seqlen[bidx];
const int visible = P.dec_lpos[r] + 1;
const bool tailw = wi == GW - 1;
const int NG = G16 + (tailw ? 1 : 0);
int* TK = reinterpret_cast<int*>(S + S_MID);
uint16_t* QA = reinterpret_cast<uint16_t*>(S + F_QA);  // [d][h] bf16
float* SPc = S + F_SP;                                 // [qs][t][h] f32 score parts
uint32_t* PB = reinterpret_cast<uint32_t*>(S + F_PB);  // [g][n][8] P^T k-pairs
sycl::group_barrier(it.get_group());                   // SEL complete, candidate list free
for (int t = lid; t < NGT; t += WGS) {                 // the tail group's slots are -1 outside the row's last WG
  int token = -1;
  if (t < NTOK) {
    const int bi = wi * BPW + t / 4;
    if (bi < K) token = SI[I_SEL + bi] * 4 + (t % 4);
  } else if (tailw) {
    const int tt = (visible / 4) * 4 + (t - NTOK);
    if (t - NTOK < 3 && tt < visible) token = tt;
  }
  int slot = -1;
  if (token >= 0 && token < seq_i && token < seq_a && token < P.slot_width)
    slot = P.a_slot[(size_t)bidx * (size_t)P.slot_stride + token];
  TK[t] = slot;
}
{
  const sycl::vec<uint16_t, 4> q4 = *reinterpret_cast<const sycl::vec<uint16_t, 4>*>(QH + r * HS + lid * 4);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int i = lid * 4 + j;
    QA[(i % HD) * NH + i / HD] = q4[j];
  }
}
sycl::group_barrier(it.get_group());
// ---- QK^T ----
for (int task = sgid; task < NG * QS; task += NSG) {
  const int g = task / QS, qs = task % QS;
  const int slot = TK[g * 16 + lane];
  const uint16_t* krow = P.k_cache + (size_t)(slot >= 0 ? slot : 0) * HD + qs * KST * 16;
  dpas_f8 acc = 0.f;
#if F_VPF
  if (slot >= 0) {
    namespace syclex = sycl::ext::oneapi::experimental;
    const uint16_t* vrow = P.v_cache + (size_t)slot * HD + qs * (HD / QS);
#pragma unroll
    for (int c = 0; c < HD * 2 / QS / 64; ++c)
      syclex::prefetch((void*)(vrow + c * 32), 64, syclex::properties{syclex::prefetch_hint_L2});
  }
#endif
  constexpr int KB = KST < 8 ? KST : 8;
#pragma unroll
  for (int k0 = 0; k0 < KST; k0 += KB) {
    v8u32 kb[KB];
#pragma unroll
    for (int j = 0; j < KB; ++j) {
      kb[j] = v8u32(0u);
      if (slot >= 0) kb[j] = *reinterpret_cast<const v8u32*>(krow + (k0 + j) * 16);
    }
#pragma unroll
    for (int j = 0; j < KB; ++j) {
      const dpas_s8 a = *reinterpret_cast<const dpas_s8*>(QA + ((qs * KST + k0 + j) * 16 + lane) * NH);
      acc = mma_b<8>(a, bnat(kb[j]), acc);
    }
  }
  *reinterpret_cast<dpas_f8*>(SPc + ((size_t)qs * NGT + g * 16 + lane) * NH) = acc;
}
// first V batch of this SG's PV in flight across the softmax (SLM-only barriers below keep it in flight)
const int d0 = sgid * 8;
constexpr int VB = 8;
dpas_s8 va[VB];
#pragma unroll
for (int j = 0; j < VB; ++j) {
  const int slot = TK[j * 16 + lane];
  va[j] = dpas_s8(0);
  if (slot >= 0) va[j] = *reinterpret_cast<const dpas_s8*>(P.v_cache + (size_t)slot * HD + d0);
}
wg_bar(it);
#if F_SM4
// ---- softmax over the WG's tokens: SG (head sgid % 8, token quarter sgid / 8); partial max / sum in SLM ----
{
  constexpr int TQ = NGT / 4;
  const int h = sgid % NH, qq = sgid / NH;
  float m = -1e30f;
#pragma unroll
  for (int u = 0; u < (TQ + SGS - 1) / SGS; ++u) {
    const int tl = u * SGS + lane;
    if (tl < TQ) {
      const int t = qq * TQ + tl;
      float sc = SPc[(size_t)t * NH + h];
#pragma unroll
      for (int qs = 1; qs < QS; ++qs)
        sc += SPc[((size_t)qs * NGT + t) * NH + h];
      sc = TK[t] >= 0 ? sc * 0.0625f : -1e30f;
      SPc[(size_t)t * NH + h] = sc;
      m = sycl::fmax(m, sc);
    }
  }
  m = sycl::reduce_over_group(sg, m, sycl::maximum<float>());
  if (lane == 0) S[SM + 128 + qq * NH + h] = m;
  wg_bar(it);
  m = sycl::fmax(
      sycl::fmax(S[SM + 128 + h], S[SM + 128 + NH + h]),
      sycl::fmax(S[SM + 128 + 2 * NH + h], S[SM + 128 + 3 * NH + h]));
  float l = 0.f;
#pragma unroll
  for (int u = 0; u < (TQ / 2 + SGS - 1) / SGS; ++u) {
    const int pl = u * SGS + lane;
    if (pl < TQ / 2) {
      const int pi = qq * (TQ / 2) + pl;
      const int t0 = 2 * pi;
      const float p0 = TK[t0] >= 0 ? sycl::exp(SPc[(size_t)t0 * NH + h] - m) : 0.f;
      const float p1 = TK[t0 + 1] >= 0 ? sycl::exp(SPc[(size_t)(t0 + 1) * NH + h] - m) : 0.f;
      l += p0 + p1;
      const uint32_t h0 = f2bf(p0), h1 = f2bf(p1);
      const uint32_t l0 = f2bf(p0 - bf2f(h0)), l1 = f2bf(p1 - bf2f(h1));
      const int g = pi / 8, i = pi % 8;
      PB[(g * 16 + h) * 8 + i] = h0 | (h1 << 16);
      PB[(g * 16 + 8 + h) * 8 + i] = l0 | (l1 << 16);
    }
  }
  l = sycl::reduce_over_group(sg, l, sycl::plus<float>());
  if (lane == 0) S[SM + 160 + qq * NH + h] = l;
  if (qq == 0 && lane == 0) S[SM + 48 + h] = m;
}
wg_bar(it);
if (lid < NH)
  S[SM + 64 + lid] =
      (S[SM + 160 + lid] + S[SM + 160 + NH + lid]) + (S[SM + 160 + 2 * NH + lid] + S[SM + 160 + 3 * NH + lid]);
#else
// ---- softmax over the WG's tokens: SG h = head h ----
if (sgid < NH) {
  const int h = sgid;
  float m = -1e30f;
  for (int t = lane; t < NG * 16; t += SGS) {
    float sc = SPc[(size_t)t * NH + h];
#pragma unroll
    for (int qs = 1; qs < QS; ++qs)
      sc += SPc[((size_t)qs * NGT + t) * NH + h];
    sc = TK[t] >= 0 ? sc * 0.0625f : -1e30f;
    SPc[(size_t)t * NH + h] = sc;
    m = sycl::fmax(m, sc);
  }
  m = sycl::reduce_over_group(sg, m, sycl::maximum<float>());
  float l = 0.f;
  for (int pi = lane; pi < NG * 8; pi += SGS) {
    const int t0 = 2 * pi;
    const float p0 = TK[t0] >= 0 ? sycl::exp(SPc[(size_t)t0 * NH + h] - m) : 0.f;
    const float p1 = TK[t0 + 1] >= 0 ? sycl::exp(SPc[(size_t)(t0 + 1) * NH + h] - m) : 0.f;
    l += p0 + p1;
    const uint32_t h0 = f2bf(p0), h1 = f2bf(p1);
    const uint32_t l0 = f2bf(p0 - bf2f(h0)), l1 = f2bf(p1 - bf2f(h1));
    const int g = pi / 8, i = pi % 8;
    PB[(g * 16 + h) * 8 + i] = h0 | (h1 << 16);
    PB[(g * 16 + 8 + h) * 8 + i] = l0 | (l1 << 16);
  }
  l = sycl::reduce_over_group(sg, l, sycl::plus<float>());
  if (lane == 0) {
    S[SM + 48 + h] = m;
    S[SM + 64 + h] = l;
  }
}
wg_bar(it);
#endif
// ---- PV: SG sgid owns dims 8 sgid .. 8 sgid + 7 over all groups ----
{
  dpas_f8 acc = 0.f;
#pragma unroll
  for (int g0 = 0; g0 < G16; g0 += VB) {
    dpas_s8 vn[VB];
    if (g0 + VB < G16) {
#pragma unroll
      for (int j = 0; j < VB; ++j) {
        const int slot = TK[(g0 + VB + j) * 16 + lane];
        vn[j] = dpas_s8(0);
        if (slot >= 0) vn[j] = *reinterpret_cast<const dpas_s8*>(P.v_cache + (size_t)slot * HD + d0);
      }
    }
#pragma unroll
    for (int j = 0; j < VB; ++j) {
      const v8u32 pb = *reinterpret_cast<const v8u32*>(PB + ((g0 + j) * 16 + lane) * 8);
      acc = mma_b<8>(va[j], bnat(pb), acc);
    }
    if (g0 + VB < G16) {
#pragma unroll
      for (int j = 0; j < VB; ++j)
        va[j] = vn[j];
    }
  }
  if (tailw) {
    const int slot = TK[G16 * 16 + lane];
    dpas_s8 va = dpas_s8(0);
    if (slot >= 0) va = *reinterpret_cast<const dpas_s8*>(P.v_cache + (size_t)slot * HD + d0);
    const v8u32 pb = *reinterpret_cast<const v8u32*>(PB + (G16 * 16 + lane) * 8);
    acc = mma_b<8>(va, bnat(pb), acc);
  }
  sycl::vec<float, 8> o;
#pragma unroll
  for (int m = 0; m < 8; ++m)
    o[m] = acc[m] + sycl::permute_group_by_xor(sg, acc[m], 8);
  if (lane < NH) {
    float* pp = PART + (((size_t)r * MAXGW + wi) * NH + lane) * PART_STRIDE;
    *reinterpret_cast<sycl::vec<float, 4>*>(pp + 4 + d0) = o.lo();
    *reinterpret_cast<sycl::vec<float, 4>*>(pp + 8 + d0) = o.hi();
    if (sgid == 0) {
      pp[0] = S[SM + 48 + lane];
      pp[1] = S[SM + 64 + lane];
    }
  }
}
#else
if (lid < NH) {
  S[SM + 48 + lid] = -1e30f;
  S[SM + 64 + lid] = 0.f;
}
constexpr int NT = 67;
const int seq_i = P.i_seqlen[r];
const int bidx = P.a_tok2b[r];
const int seq_a = P.a_seqlen[bidx];
const int visible = P.dec_lpos[r] + 1;
const int NTOK = 4 * BPW;
int* TK = reinterpret_cast<int*>(S + S_MID);
sycl::group_barrier(it.get_group());  // SEL complete, candidate list free
for (int t = lid; t < NTOK + 3; t += WGS) {
  int token = -1;
  if (t < NTOK) {
    const int bi = wi * BPW + t / 4;
    if (bi < K) token = SI[I_SEL + bi] * 4 + (t % 4);
  } else if (wi == GW - 1) {
    const int tt = (visible / 4) * 4 + (t - NTOK);
    if (tt < visible) token = tt;
  }
  int slot = -1;
  if (token >= 0 && token < seq_i && token < seq_a && token < P.slot_width)
    slot = P.a_slot[(size_t)bidx * (size_t)P.slot_stride + token];
  TK[t] = slot;
}
sycl::group_barrier(it.get_group());
auto tslot = [&](int ch, int t) -> int { return t < 64 ? TK[ch * 64 + t] : (ch == NCH - 1 ? TK[NTOK + t - 64] : -1); };
// q of the 8 heads in registers (bf16 pairs; lane l: dims 16 l .. 16 l + 15 of every head)
uint32_t qr[NH][8];
{
  const uint32_t* qp = reinterpret_cast<const uint32_t*>(QH + r * HS);
#pragma unroll
  for (int h = 0; h < NH; ++h) {
    const v8u32 t8 = *reinterpret_cast<const v8u32*>(qp + h * (HD / 2) + lane * 8);
#pragma unroll
    for (int m = 0; m < 8; ++m)
      qr[h][m] = t8[m];
  }
}
const int hh = lid / 64, d0 = (lid % 64) * 4;
float oacc[4] = {0.f, 0.f, 0.f, 0.f};
uint16_t* VS = reinterpret_cast<uint16_t*>(S + SA);
v8u16 vreg[4], kra[3], krb[3];
auto issue = [&](int ch) {
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int c = lid + WGS * i;
    const int slot = TK[ch * 64 + c / 32];
    if (slot >= 0) vreg[i] = *reinterpret_cast<const v8u16*>(P.v_cache + (size_t)slot * HD + (c % 32) * 8);
  }
#pragma unroll
  for (int q = 0; q < 3; ++q) {
    const int t = sgid + NSG * q;
    if (t < NT) {
      const int slot = tslot(ch, t);
      if (slot >= 0) {
        const v8u16* kp = reinterpret_cast<const v8u16*>(P.k_cache + (size_t)slot * HD + lane * 16);
        kra[q] = kp[0];
        krb[q] = kp[1];
      }
    }
  }
};
issue(0);
for (int ch = 0; ch < NCH; ++ch) {
#pragma unroll
  for (int q = 0; q < 3; ++q) {
    const int t = sgid + NSG * q;
    if (t < NT) {
      const int slot = tslot(ch, t);
      float sc[NH];
      if (slot >= 0) {
        float kf[16];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          kf[j] = bf2f(kra[q][j]);
          kf[8 + j] = bf2f(krb[q][j]);
        }
#pragma unroll
        for (int h = 0; h < NH; ++h) {
          float dd = 0.f;
#pragma unroll
          for (int m = 0; m < 8; ++m) {
            dd += sycl::bit_cast<float>(qr[h][m] << 16) * kf[2 * m];
            dd += sycl::bit_cast<float>(qr[h][m] & 0xffff0000u) * kf[2 * m + 1];
          }
          sc[h] = sycl::reduce_over_group(sg, dd, sycl::plus<float>());
        }
      }
      if (lane == 0) {
#pragma unroll
        for (int h = 0; h < NH; ++h)
          S[SB + h * 80 + t] = slot >= 0 ? sc[h] * 0.0625f : -1e30f;
      }
    }
  }
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int c = lid + WGS * i;
    const v8u16 z = {0, 0, 0, 0, 0, 0, 0, 0};
    *reinterpret_cast<v8u16*>(VS + (c / 32) * HD + (c % 32) * 8) = TK[ch * 64 + c / 32] >= 0 ? vreg[i] : z;
  }
  sycl::group_barrier(it.get_group());
  if (ch + 1 < NCH) issue(ch + 1);
  if (sgid < NH) {
    const int h = sgid;
    float m = -1e30f;
    for (int t = lane; t < NT; t += SGS)
      m = sycl::fmax(m, S[SB + h * 80 + t]);
    m = sycl::reduce_over_group(sg, m, sycl::maximum<float>());
    const float mo = S[SM + 48 + h];
    const float mn = sycl::fmax(mo, m);
    const float alpha = sycl::exp(mo - mn);
    float l = 0.f;
    for (int t = lane; t < NT; t += SGS) {
      const float sv = S[SB + h * 80 + t];
      const float p = tslot(ch, t) >= 0 ? sycl::exp(sv - mn) : 0.f;
      S[SB + 1024 + h * 80 + t] = p;
      l += p;
    }
    l = sycl::reduce_over_group(sg, l, sycl::plus<float>());
    if (lane == 0) {
      S[SM + 16 + h] = alpha;
      S[SM + 48 + h] = mn;
      S[SM + 64 + h] = S[SM + 64 + h] * alpha + l;
    }
  }
  sycl::group_barrier(it.get_group());
  {
    const float alpha = S[SM + 16 + hh];
#pragma unroll
    for (int j = 0; j < 4; ++j)
      oacc[j] *= alpha;
#pragma unroll 8
    for (int t = 0; t < 64; ++t) {
      const float p = S[SB + 1024 + hh * 80 + t];
      const sycl::vec<uint16_t, 4> vv = *reinterpret_cast<const sycl::vec<uint16_t, 4>*>(VS + t * HD + d0);
#pragma unroll
      for (int j = 0; j < 4; ++j)
        oacc[j] += p * bf2f(vv[j]);
    }
    if (ch == NCH - 1) {
      for (int t = 64; t < NT; ++t) {
        const int slot = tslot(ch, t);
        if (slot < 0) continue;
        const float p = S[SB + 1024 + hh * 80 + t];
        const sycl::vec<uint16_t, 4> vv =
            *reinterpret_cast<const sycl::vec<uint16_t, 4>*>(P.v_cache + (size_t)slot * HD + d0);
#pragma unroll
        for (int j = 0; j < 4; ++j)
          oacc[j] += p * bf2f(vv[j]);
      }
    }
  }
  sycl::group_barrier(it.get_group());
}
float* pp = PART + (((size_t)r * MAXGW + wi) * NH + hh) * PART_STRIDE;
#pragma unroll
for (int j = 0; j < 4; ++j)
  pp[4 + d0 + j] = oacc[j];
if (d0 == 0) {
  pp[0] = S[SM + 48 + hh];
  pp[1] = S[SM + 64 + hh];
}
#endif
}
}
grid_sync(it, ctrl, 6);

// ================= G: merge partials per row, output gate =================
{
  const int h = wg / 4;
  const int r = lid / 64, dl = lid % 64;
  if (r < R) {
    const int d = (wg % 4) * 64 + dl;
    float M = -1e30f;
    for (int w = 0; w < GW; ++w)
      M = sycl::fmax(M, PART[(((size_t)r * MAXGW + w) * NH + h) * PART_STRIDE]);
    float O = 0.f, L = 0.f;
    for (int w = 0; w < GW; ++w) {
      const float* pp = PART + (((size_t)r * MAXGW + w) * NH + h) * PART_STRIDE;
      const float e = sycl::exp(pp[0] - M);
      L += e * pp[1];
      O += e * pp[4 + d];
    }
    const float attn = rbf(O / L);
    const int c = h * 512 + 256 + d;
    const float gv = rbf(((pcv(r, IDX_N + c) * 256.0f) * XSC[r]) * P.s_qkv[c]);
    const float gate = rbf(sigm(gv));
    ATT[r * HS + h * HD + d] = f2bf(attn * gate);
  }
}
// o_proj (DPAS): WG rows wg*64 + 16 (sgid / 8) + lane, K split 8 (pairs ks + 8 i, i < 8)
const int oks = sgid % 8;
const uint8_t* owr = P.w_o + (size_t)(wg * 64 + (sgid / 8) * 16 + lane) * HS;
v8u32 owa[4];
{
  const uint32_t tg = grid_arrive(it, ctrl);
#pragma unroll
  for (int q = 0; q < 4; ++q)
    owa[q] = *reinterpret_cast<const v8u32*>(owr + (size_t)pidx(oks, 8, q) * 32);  // in flight
  grid_wait(it, ctrl, tg, 7);
}

// ================= H: o_proj, AR#1, attn HC combine =================
{
  uint16_t* AK = reinterpret_cast<uint16_t*>(S + S_BIG);
  quant2048_ak<MP, false>(it, ATT, R, S, AK, S_SM + 64, nullptr);
  {
    float* PP = S + S_MID + 4096;  // [32][MP][16]
    typename DT<MP>::C acc = 0.f;
    gemv_pairs<MP, false>(owr, oks, 8, 8, AK, owa, acc, lane);
#pragma unroll
    for (int m = 0; m < MP; ++m)
      PP[(sgid * MP + m) * 16 + lane] = acc[m];
    wg_bar(it);
    for (int idx = lid; idx < R * 64; idx += WGS) {
      const int r = idx / 64, c = idx % 64, t4 = c / 16, n = c % 16;
      float t = 0.f;
#pragma unroll
      for (int k = 0; k < 8; ++k)
        t += PP[((t4 * 8 + k) * MP + r) * 16 + n];
      S[S_MID + r * 64 + c] = t;
    }
  }
  if (lid < NWG * HC && lid / HC < R) {
    // inject gates of row lid/4, stream lid%4 (sum over the 32 WG partials, fixed order)
    const int r = lid / HC, s = lid % HC;
    float t = 0.f;
    for (int w = 0; w < NWG; ++w)
      t += INJ1[(r * NWG + w) * HC + s];
    S[S_SM + 160 + r * HC + s] = 2.0f * sigm(rbf(t) / (float)HC);
  }
  wg_bar(it);
  uint16_t mine = 0;
  if (lid < 64 * R) {
    const int r = lid / 64, c = lid % 64;
    mine = f2bf(((S[S_MID + r * 64 + c] * 256.0f) * S[S_SM + 64 + r]) * P.s_o[wg * 64 + c]);
  }
  const float tot = allreduce_rows(it, P, ctrl, 0, tag, mine, R, 101);
  if (lid < 64 * R) S[S_MID + 1024 + lid] = tot;
  wg_bar(it);
  for (int idx = lid; idx < R * 256; idx += WGS) {
    const int r = idx / 256, s = (idx % 256) / 64, cl = idx % 64, c = wg * 64 + cl;
    const float hres = bf2f(P.hidden[(size_t)r * HCN + s * HS + c]);
    RES2[r * HCN + s * HS + c] = f2bf(hres + S[S_MID + 1024 + r * 64 + cl] * S[S_SM + 160 + r * HC + s]);
  }
}
{
  v8u32 wv[8];
  {
    const uint32_t tg = grid_arrive(it, ctrl);
    hc_down_load_d(it, P.m_down, wv);  // I's DOWN rows in flight during the hand-off
    grid_wait(it, ctrl, tg, 8);
  }

  // ================= I: mlp HC norm + DOWN =================
  hc_norm_down_d<MP>(it, R, RES2, P.m_hcn, P.m_inj, S, G2, INJ2, wv);
}
v8u32 juw[8];
{
  const uint32_t tg = grid_arrive(it, ctrl);
  hc_up_load_d(it, P.m_up, juw);  // J's UP rows in flight during the hand-off
  grid_wait(it, ctrl, tg, 9);
}

// ================= J: mlp HC UP + mix, router / shared-gate partials =====
{
  hc_up_d<MP>(it, R, G2, juw, S, MIX2);
  sycl::vec<uint16_t, 4> wv8[8], wsg = {0, 0, 0, 0};
#pragma unroll
  for (int r8 = 0; r8 < 8; ++r8)
    wv8[r8] =
        *reinterpret_cast<const sycl::vec<uint16_t, 4>*>(P.w_gate + (size_t)(sgid * 8 + r8) * HS + wg * 64 + lane * 4);
  if (sgid == 0) wsg = *reinterpret_cast<const sycl::vec<uint16_t, 4>*>(P.w_sgate + wg * 64 + lane * 4);
#pragma unroll
  for (int r = 0; r < MR; ++r) {
    if (r < R) {
      float xm[4];
#pragma unroll
      for (int j = 0; j < 4; ++j)
        xm[j] = S[S_MID + 4096 + r * 64 + lane * 4 + j];
#pragma unroll
      for (int r8 = 0; r8 < 8; ++r8) {
        float acc = 0.f;
#pragma unroll
        for (int j = 0; j < 4; ++j)
          acc += xm[j] * bf2f(wv8[r8][j]);
        acc = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
        if (lane == 0) RP[((size_t)r * NWG + wg) * NE + sgid * 8 + r8] = acc;
      }
      if (sgid == 0) {
        float acc = 0.f;
#pragma unroll
        for (int j = 0; j < 4; ++j)
          acc += xm[j] * bf2f(wsg[j]);
        acc = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
        if (lane == 0) SGP[r * NWG + wg] = acc;
      }
    }
  }
}
{
  // the shared gate_up rows are L2-prefetched in the hand-off and loaded at their use
  namespace syclex = sycl::ext::oneapi::experimental;
  const uint32_t tg = grid_arrive(it, ctrl);
  const uint8_t* gr = P.w_sgu + (size_t)(wg * 16 + lane) * HS + sgid * 64;
#pragma unroll
  for (int i = 0; i < 1; ++i)
    syclex::prefetch((void*)(gr + i * 1024), 64, syclex::properties{syclex::prefetch_hint_L2});
  grid_wait(it, ctrl, tg, 10);
}

// ================= K: router, top-8, expert union, routed w13 + shared gate_up =================
int* RS = SI;                 // [64 union slots][MR] -> slot k of row r for that expert, or -1
int* UL = SI + 512;           // union expert ids (ascending)
int* SEL = SI + I_MISC + 32;  // [MR][8] expert ids
{
  // router logits per row: two fixed-order halves of 16 WG partials, then their sum (as one-row)
  for (int idx = lid; idx < R * 512; idx += WGS) {
    const int r = idx / 512, rem = idx % 512, ee = rem % NE, hh = rem / NE;
    float t = 0.f;
#pragma unroll
    for (int w = 0; w < NWG / 2; ++w)
      t += RP[((size_t)r * NWG + hh * (NWG / 2) + w) * NE + ee];
    S[S_BIG + idx] = t;
  }
  if (lid < R) {
    float t = 0.f;
    for (int w = 0; w < NWG; ++w)
      t += SGP[lid * NWG + w];
    S[S_SM + 72 + lid] = t;
  }
  wg_bar(it);
  for (int idx = lid; idx < R * NE; idx += WGS) {
    const int r = idx / NE, e = idx % NE;
    S[S_BIG + 4096 + idx] = rbf(S[S_BIG + r * 512 + e] + S[S_BIG + r * 512 + NE + e]);
  }
  wg_bar(it);
  if (sgid < R) {
    const int r = sgid;
    float v[16];
#pragma unroll
    for (int j = 0; j < 16; ++j)
      v[j] = S[S_BIG + 4096 + r * NE + lane * 16 + j];
    float mx = v[0];
#pragma unroll
    for (int j = 1; j < 16; ++j)
      mx = sycl::fmax(mx, v[j]);
    mx = sycl::reduce_over_group(sg, mx, sycl::maximum<float>());
    float sm = 0.f;
#pragma unroll
    for (int j = 0; j < 16; ++j)
      sm += sycl::exp(v[j] - mx);
    sm = sycl::reduce_over_group(sg, sm, sycl::plus<float>());
    int mysel = 0;
#pragma unroll
    for (int k = 0; k < TOPK; ++k) {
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
      if (lane == k) mysel = sel;
      if (lane == sel / 16) {
#pragma unroll
        for (int j = 0; j < 16; ++j)
          v[j] = j == sel % 16 ? -INFINITY : v[j];
      }
    }
    if (lane < TOPK) {
      SEL[r * 8 + lane] = mysel;
      S[S_SM + 80 + r * 8 + lane] = sycl::exp(S[S_BIG + 4096 + r * NE + mysel] - mx) / sm;
    }
  }
  wg_bar(it);
  // expert union (ascending ids), per (union slot, row) the row's slot index
  int flag = 0;
  if (lid < NE) {
    for (int r = 0; r < R; ++r)
      for (int k = 0; k < TOPK; ++k)
        flag |= (SEL[r * 8 + k] == lid) ? 1 : 0;
  }
  const int upos = wg_excl_scan(it, flag, SI + I_MISC + 100);
  if (flag) UL[upos] = lid;
  if (lid == NE - 1) SI[I_MISC + 5] = upos + flag;
  if (lid < R) {
    float t = 0.f;
    for (int k = 0; k < TOPK; ++k)
      t += S[S_SM + 80 + lid * 8 + k];
    S[S_SM + 144 + lid] = t;
  }
  wg_bar(it);
  const int NU = SI[I_MISC + 5];
  for (int idx = lid; idx < NU * MR; idx += WGS) {
    const int u = idx / MR, r = idx % MR;
    int ks = -1;
    if (r < R) {
      const int e = UL[u];
      for (int k = 0; k < TOPK; ++k)
        ks = (SEL[r * 8 + k] == e) ? k : ks;
    }
    RS[idx] = ks;
  }
  // routed w13 rounds of this WG (see below): the first two rounds in flight from here on
  const int NR = 4 * ((4 * NU - wg + NWG - 1) / NWG);  // rounds of this WG (>= 4: NU >= 8)
  const int ks13 = sgid % 16;
  auto w13ld = [&](int rd, v8u32(&w)[4]) {
    const int r = sycl::min(rd, NR - 1);
    const int gr = wg + NWG * (r / 4);  // (union expert gr / 4, 64 columns from 64 (gr % 4)), K quarter r % 4
    const uint8_t* we = P.w13 + (size_t)UL[gr / 4] * (2 * EI) * HS;
    sycl::uint4 t4[4][2];
    sgl_kernel::stage::xe20::ld_kcols4(
        t4, we, 2 * EI, HS, (sgid / 16) * EI + 64 * (gr % 4), (16 * (r % 4) + ks13) * 32);
#pragma unroll
    for (int t = 0; t < 4; ++t)
      w[t] =
          v8u32(t4[t][0][0], t4[t][0][1], t4[t][0][2], t4[t][0][3], t4[t][1][0], t4[t][1][1], t4[t][1][2], t4[t][1][3]);
  };
  v8u32 w13A[4], w13B[4];
  w13ld(0, w13A);
  w13ld(1, w13B);
  // activations: MIX2 rows as bf16 (routed, W8A16) and their per-row fp8 quant as fp16 (shared), AK layout
  uint16_t* AKQ = reinterpret_cast<uint16_t*>(S + S_BIG);         // [2048][MP] f16 (kperm)
  uint16_t* AKB = reinterpret_cast<uint16_t*>(S + S_BIG + 8192);  // [2048][MP] bf16 (kperm)
  quant2048_ak<MP, true>(it, MIX2, R, S, AKQ, S_SM + 64, AKB);    // ends with a barrier (RS / AKB visible)

  // shared expert gate_up (DPAS): the WG's 16 rows wg*16 + lane, K split 32 (pairs sgid, sgid + 32)
  {
    float* PP = S + S_MID;  // [32][MP][16]
    const uint8_t* gwr = P.w_sgu + (size_t)(wg * 16 + lane) * HS;
    v8u32 gwa[4];
    gwa[0] = *reinterpret_cast<const v8u32*>(gwr + (size_t)pidx(sgid, 32, 0) * 32);
    gwa[1] = *reinterpret_cast<const v8u32*>(gwr + (size_t)pidx(sgid, 32, 1) * 32);
    typename DT<MP>::C acc = 0.f;
    gemv_pairs<MP, false>(gwr, sgid, 32, 2, AKQ, gwa, acc, lane);
#pragma unroll
    for (int m = 0; m < MP; ++m)
      PP[(sgid * MP + m) * 16 + lane] = acc[m];
    wg_bar(it);
    if (lid < 16 * R) {
      const int r = lid / 16, l = lid % 16;
      float t = 0.f;
#pragma unroll 8
      for (int k = 0; k < 32; ++k)
        t += PP[(k * MP + r) * 16 + l];
      const float ssu = P.s_sgu[wg * 16 + l];
      SGU[r * 512 + wg * 16 + l] = f2bf(((t * 256.0f) * S[S_SM + 64 + r]) * ssu);
    }
    wg_bar(it);
  }
  // routed w13 (DPAS, W8A16 bf16) in whole 64-B column lines: group g = gate columns 64 (g % 4) .. +63 of union
  // expert g / 4 and the same up columns; WG w owns the groups w + 32 i (the WGs read whole rows of the experts
  // together); a round is one group x one K quarter: SG (gate | up, K split ks) takes K chunk 16 q + ks of the 4 column
  // tiles in one load; the SG's 4 partial sums are kept over the group's 4 rounds, then reduced over the 16 K splits
  // tile by tile
  {
    float* PP = S + S_MID + 4096;  // [32][MP][16]
    typename DT<MP>::C acc[4];
#pragma unroll
    for (int t = 0; t < 4; ++t)
      acc[t] = 0.f;
    auto round = [&](int rd, v8u32(&w)[4]) {
      const int pp = 16 * (rd % 4) + ks13;
      const typename DT<MP>::A a0 = lda<MP>(AKB + ((2 * pp) * 16 + lane) * MP);
      const typename DT<MP>::A a1 = lda<MP>(AKB + ((2 * pp + 1) * 16 + lane) * MP);
#pragma unroll
      for (int t = 0; t < 4; ++t) {
        dpas_i8 b0, b1;
        bb_fp8(w[t], b0, b1);
        acc[t] = mma_b<MP>(a0, b0, acc[t]);
        acc[t] = mma_b<MP>(a1, b1, acc[t]);
      }
      if (rd + 2 < NR) w13ld(rd + 2, w);  // two rounds ahead, in flight during the epilogues
      if (rd % 4 == 3) {
        const int gr = wg + NWG * (rd / 4);
        const int u = gr / 4;
        const float sc13 = P.s13[UL[u]];
#pragma unroll
        for (int t = 0; t < 4; ++t) {
#pragma unroll
          for (int m = 0; m < MP; ++m)
            PP[(sgid * MP + m) * 16 + lane] = acc[t][m];
          wg_bar(it);
          // epilogue: (row r, column l of tile t) -> ACT[r][slot][64 (g % 4) + 16 t + l] = silu(g) * up
          if (lid < 16 * R) {
            const int r = lid / 16, l = lid % 16;
            const int kr = RS[u * MR + r];
            if (kr >= 0) {
              float g = 0.f, up = 0.f;
#pragma unroll
              for (int k = 0; k < 16; ++k) {
                g += PP[(k * MP + r) * 16 + l];
                up += PP[((16 + k) * MP + r) * 16 + l];
              }
              ACT[(r * TOPK + kr) * EI + 64 * (gr % 4) + 16 * t + l] =
                  f2bf(silu(rbf((g * 256.0f) * sc13)) * rbf((up * 256.0f) * sc13));
            }
          }
          wg_bar(it);
        }
#pragma unroll
        for (int t = 0; t < 4; ++t)
          acc[t] = 0.f;
      }
    };
    for (int rd = 0; rd < NR; rd += 2) {
      round(rd, w13A);
      round(rd + 1, w13B);
    }
  }
}
v8u32 w2pre[4];
{
  const uint32_t tg = grid_arrive(it, ctrl);
  const int NU = SI[I_MISC + 5];
  if (sgid <
      4 * NU) {  // the SG's first w2 task (u = sgid / 4, tile sgid % 4), first half, in flight during the hand-off
    const uint8_t* we = P.w2 + (size_t)UL[sgid / 4] * HS * EI;
#pragma unroll
    for (int q = 0; q < 4; ++q)
      w2pre[q] = ldB(we, HS, EI, wg * 64 + (sgid % 4) * 16, q * 32);
  }
  grid_wait(it, ctrl, tg, 11);
}

// ================= L: down projections, combine, AR#2, ffn HC combine ====
{
  const int NU = SI[I_MISC + 5];
  // routed activations of every (row, slot) as bf16 (kperm), dword pairs: lane l of pair p reads k-blocks 2p, 2p+1
  uint16_t* AKL = reinterpret_cast<uint16_t*>(S + S_BIG);
  constexpr int ZR = MR * TOPK * EI;  // u16 offset of a zero row (rows not routed to the expert)
  for (int idx = lid; idx < R * TOPK * EI; idx += WGS) {
    const int rk = idx / EI, i = idx % EI, kp = kperm(i), kb = kp / 16, l = kp % 16;
    AKL[rk * EI + (kb >> 1) * 32 + l * 2 + (kb & 1)] = ACT[idx];
  }
  if (lid < EI) AKL[ZR + lid] = 0;
  // shared: silu_and_mul (bf16), then per-row fp8 quant
  for (int idx = lid; idx < R * EI; idx += WGS) {
    const int r = idx / EI, i = idx % EI;
    S[S_MID + r * EI + i] = rbf(silu(bf2f(SGU[r * 512 + i])) * bf2f(SGU[r * 512 + EI + i]));
  }
  // shared down weights: rows wg*64 + 16 (sgid / 8) + lane, K split 8 (pair sgid % 8), loaded ahead of the w2 stream
  const int sks = sgid % 8;
  const uint8_t* swr = P.w_sdn + (size_t)(wg * 64 + (sgid / 8) * 16 + lane) * EI;
  v8u32 swa[1];
  swa[0] = *reinterpret_cast<const v8u32*>(swr + (size_t)sks * 32);
  wg_bar(it);
  quant_rows_inplace(it, EI, R, S, S_MID, S_SM + 64);
  uint16_t* A_KS = reinterpret_cast<uint16_t*>(S + S_BIG + 8320);  // [256][MP] f16 (kperm)
  if (lid < EI) {
    uint16_t v[MP];
#pragma unroll
    for (int r = 0; r < MP; ++r)
      v[r] = r < R ? hbits(S[S_MID + r * EI + lid]) : (uint16_t)0;
    st_ak<MP>(A_KS, kperm(lid), v);
  }
  // routed w2 (DPAS, W8A16 bf16): tasks (union expert u, own column tile t), j = 4 u + t, SG takes j = sgid + 32 i;
  // a task = 16 rows x K 256 (8 pairs), streamed as two halves of 4 pairs, the next half in flight
  {
    const int nT = (4 * NU - sgid + NSG - 1) / NSG;
    auto w2ld = [&](int i, int half, v8u32(&w)[4]) {
      const int j = sgid + NSG * sycl::min(i, nT - 1);
      const int u = j / 4, t = j % 4;
      const uint8_t* we = P.w2 + (size_t)UL[u] * HS * EI;
#pragma unroll
      for (int q = 0; q < 4; ++q)
        w[q] = ldB(we, HS, EI, wg * 64 + t * 16, half * 128 + q * 32);
    };
    const uint32_t* A32 = reinterpret_cast<const uint32_t*>(AKL);
    v8u32 wa[4], wb[4];
#pragma unroll
    for (int q = 0; q < 4; ++q)
      wa[q] = w2pre[q];
    typename DT<MP>::C acc = 0.f;
    for (int hh = 0; hh < 2 * nT; ++hh) {
      const int ti = hh >> 1, half = hh & 1;
      if (hh + 1 < 2 * nT) w2ld((hh + 1) >> 1, (hh + 1) & 1, wb);
      const int j = sgid + NSG * ti;
      const int u = j / 4, t = j % 4;
      int offm[MP];
#pragma unroll
      for (int m = 0; m < MP; ++m) {
        const int km = m < R ? RS[u * MR + m] : -1;
        offm[m] = (km >= 0 ? (m * TOPK + km) * EI : ZR) / 2 + lane;
      }
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const int pp = half * 4 + q;
        dpas_i8 b0, b1;
        bb_fp8(wa[q], b0, b1);
        typename DT<MP>::A a0, a1;
#pragma unroll
        for (int m = 0; m < MP; ++m) {
          const uint32_t d = A32[offm[m] + pp * 16];
          a0[m] = (short)(d & 0xffffu);
          a1[m] = (short)(d >> 16);
        }
        acc = mma_b<MP>(a0, b0, acc);
        acc = mma_b<MP>(a1, b1, acc);
      }
      if (half) {
#pragma unroll
        for (int m = 0; m < MP; ++m) {
          if (m < R) {
            const int km = RS[u * MR + m];
            if (km >= 0) S[S_MID + 2048 + (m * TOPK + km) * 64 + t * 16 + lane] = acc[m];
          }
        }
        acc = 0.f;
      }
      if (hh + 1 < 2 * nT) {
#pragma unroll
        for (int q = 0; q < 4; ++q)
          wa[q] = wb[q];
      }
    }
  }
  // shared down (DPAS, W8A8 f16): 4 tiles x K split 8, fixed-order partial sum
  wg_bar(it);  // A_KS visible
  {
    float* PP = S + S_BIG + 12288;  // [32][MP][16]
    typename DT<MP>::C acc = 0.f;
