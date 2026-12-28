// SPDX-License-Identifier: Apache-2.0
// 3. inject partials: row lid/64, slab-relative K [4 (lid%64), +4)
{
  const int r = lid >> 6, kk0 = 4 * (lid & 63);
  float a[4] = {0.f, 0.f, 0.f, 0.f};
  if (r < R) {
    float nv[4];
#pragma unroll
    for (int q = 0; q < 2; ++q) {
      const int kk = kk0 + 2 * q;
      const uint32_t u = sA[aidx(kk >> 4, r, (kk & 15) >> 1)];
      nv[2 * q] = bflo(u);
      nv[2 * q + 1] = bfhi(u);
    }
#pragma unroll
    for (int s2 = 0; s2 < 4; ++s2) {
      const uint16_t* wi = Winj + static_cast<size_t>(s2) * HH + 256 * g + kk0;
      const uint32_t w01 = *reinterpret_cast<const uint32_t*>(wi);
      const uint32_t w23 = *reinterpret_cast<const uint32_t*>(wi + 2);
      float t = bflo(w01) * nv[0];
      t = sycl::fma(bfhi(w01), nv[1], t);
      t = sycl::fma(bflo(w23), nv[2], t);
      t = sycl::fma(bfhi(w23), nv[3], t);
      a[s2] = t;
    }
  }
#pragma unroll
  for (int s2 = 0; s2 < 4; ++s2) {
    const float t = sg_sum(c, a[s2]);
    if (lane == 0) slm[M_RED2 + sgid * 4 + s2] = t;
  }
}
// 4. DOWN partial via DPAS: SG j -> n-tile j%16, K half j/16 (8 steps)
{
  const int h = sgid >> 4;
  F8v acc = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i)
    dpas_bf(acc, lda(sA, 8 * h + i, lane), bt[i]);
  put_part(slm, sgid, lane, acc);
}
bar(c);
if (lid < 4 * R) {
  const int r = lid >> 2, s2 = lid & 3;
  const float t = slm[M_RED2 + (4 * r) * 4 + s2] + slm[M_RED2 + (4 * r + 1) * 4 + s2] +
                  slm[M_RED2 + (4 * r + 2) * 4 + s2] + slm[M_RED2 + (4 * r + 3) * 4 + s2];
  inj_out[(g * MAXR + r) * 4 + s2] = t;
}
if (sgid < 16) {
#pragma unroll
  for (int r = 0; r < MAXR; ++r) {
    if (r < R) {
      const float v = get_part(slm, sgid, r, lane) + get_part(slm, sgid + 16, r, lane);
      dp_out[(g * MAXR + r) * 256 + 16 * sgid + lane] = v;
    }
  }
}
}
// DOWN tiles of this SG for the K slab of WG g
inline void hc_down_load(const Ctx& c, const uint16_t* Wd, UInt8v* bt) {
  const int t = c.sgid & 15, h = c.sgid >> 4;
#pragma unroll
  for (int i = 0; i < 8; ++i)
    bt[i] = ldT(Wd, HH * 2, LR, (256 * c.g + 16 * (8 * h + i)) / 2, 16 * t);
}
// UP tiles: n-tile t = sgid%16 -> stream t/4, rows s*2048 + 64g + 16 (t%4); K half sgid/16
inline void hc_up_load(const Ctx& c, const uint16_t* Wu, UInt8v* bt) {
  const int t = c.sgid & 15, h = c.sgid >> 4;
  const int row0 = (t >> 2) * H + 64 * c.g + 16 * (t & 3);
#pragma unroll
  for (int i = 0; i < 8; ++i)
    bt[i] = ldT(Wu, LR * 2, HH, (16 * (8 * h + i)) / 2, row0);
}

// ---- HC UP stage: reduce DOWN partials -> silu gates (bf16 A), UP (DPAS) -> sigmoid gates,
// gated mean of the 4 normed streams for the owned 64 columns -> mix_out[r][col] ----
template <bool ROUTER, class SRC>
inline void hc_up_stage(
    const Ctx& c,
    int R,
    SRC src,
    const float* dp_in,
    const uint16_t* nw,
    const UInt8v* bt,
    float* mix_out,
    const UInt8v* rt,
    float* rpart,
    const uint8_t* qpf = nullptr) {
  auto slm = c.slm;
  LP<uint32_t> sA = reinterpret_cast<LP<uint32_t>>(slm + S_A);
  const int g = c.g, lid = c.lid, lane = c.lane, sgid = c.sgid;
  {
    const int r = lid >> 6, n0 = 4 * (lid & 63);
    float gv[4] = {0.f, 0.f, 0.f, 0.f};
    if (r < R) {
      f32x4 v[NWG];
#pragma unroll
      for (int j = 0; j < NWG; ++j)
        v[j] = *reinterpret_cast<const f32x4*>(dp_in + (j * MAXR + r) * 256 + n0);
      f32x4 a = v[0];
#pragma unroll
      for (int j = 1; j < NWG; ++j)
        a += v[j];
#pragma unroll
      for (int i = 0; i < 4; ++i)
        gv[i] = bf(silu(bf(a[i]) * 0.25f));
    }
    // optional (QKVZ_PF_AN): the row-free upper SGs (sgid >= max(16, 4R)) stream the next stage's in_proj slab into L2
    // while the reduce (L2-latency bound) keeps DRAM idle. None at R = 8.
    if (QKVZ_PF_AN > 0 && qpf != nullptr) {
      const int s0 = R * 4 > 16 ? R * 4 : 16;
      if (sgid >= s0) qkvz_pf(lid - 16 * s0, WGS - 16 * s0, qpf, g, QKVZ_PF_AG, QKVZ_PF_AN);
    }
    const int d = n0 >> 4, p = (n0 & 15) >> 1;
    sA[aidx(d, r, p)] = r < R ? bpack(gv[0], gv[1]) : 0u;
    sA[aidx(d, r, p + 1)] = r < R ? bpack(gv[2], gv[3]) : 0u;
  }
  bar(c);
  {
    const int h = sgid >> 4;
    F8v acc = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i)
      dpas_bf(acc, lda(sA, 8 * h + i, lane), bt[i]);
    put_part(slm, sgid, lane, acc);
  }
  bar(c);
  if (sgid < 16) {
    float u[MAXR];
#pragma unroll
    for (int r = 0; r < MAXR; ++r)
      u[r] = sigm(bf(get_part(slm, sgid, r, lane) + get_part(slm, sgid + 16, r, lane)));
#pragma unroll
    for (int r = 0; r < MAXR; ++r)
      slm[S_P + (sgid * 8 + r) * 16 + lane] = u[r];
  }
  bar(c);
  {
    const int r = lid >> 6, cc = lid & 63;
    const int col = 64 * g + cc;
    float mv = 0.f;
    if (r < R) {
      float m = 0.f;
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        const int t = 4 * s + (cc >> 4);
        const float up = slm[S_P + (t * 8 + r) * 16 + (cc & 15)];
        const float rs = slm[M_RS + r * 4 + s];
        const float nv = bf((src(r, s * H + col) * rs) * (1.f + bf2f(nw[s * H + col])));
        if (s == 0)
          m = up * nv;
        else
          m += up * nv;
      }
      mv = bf(m * 0.25f);
      mix_out[r * H + col] = mv;
    }
    if constexpr (ROUTER) {
      LP<uint16_t> sA16 = reinterpret_cast<LP<uint16_t>>(slm + S_A);
      sA16[aidx(cc >> 4, r, (cc & 15) >> 1) * 2 + (cc & 1)] = static_cast<uint16_t>(r < R ? bfbits(mv) : 0u);
    }
  }
  if constexpr (ROUTER) {
    bar(c);
    const int t = sgid & 15, h = sgid >> 4;
    F8v acc = 0.f;
    dpas_bf(acc, lda(sA, 2 * h, lane), rt[0]);
    dpas_bf(acc, lda(sA, 2 * h + 1, lane), rt[1]);
    put_part(slm, sgid, lane, acc);
    bar(c);
    if (sgid < 16) {
#pragma unroll
      for (int r = 0; r < MAXR; ++r)
        if (r < R)
          rpart[(g * MAXR + r) * 256 + 16 * t + lane] =
              get_part(slm, sgid, r, lane) + get_part(slm, sgid + 16, r, lane);
    }
  }
}

struct Kernel {
  Params P;
  sycl::local_accessor<float, 1> slm_acc;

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
    LP<uint32_t> sA = reinterpret_cast<LP<uint32_t>>(slm + S_A);
    float* scr = P.scr;
    uint32_t* ctl = reinterpret_cast<uint32_t*>(scr);
    const int g = c.g, lid = c.lid, lane = c.lane, sgid = c.sgid;
    const int R = P.R;

    // code layout pad (never executed: R <= 8)
    if (R == 12345) {
#pragma unroll
      for (int i = 0; i < 48; ++i)
        scr[OFF_CQK + ((i * 37 + lid) & 255)] = static_cast<float>(i * lid + g);
    }
    // ---- prologue: generation, health, per-row tags (one reader, SLM broadcast)
    if (lid == 0) {
      slm[M_TAG + 8] = sycl::bit_cast<float>(dev_u32(ctl[CTL_GEN]).load());
      slm[M_TAG + 9] = sycl::bit_cast<float>(dev_u32(*c.health).load());
    }
    if (lid < MAXR) {
      const uint32_t lc = dev_u32(ctl[CTL_LAUNCH + lid]).load();
      slm[M_TAG + lid] = sycl::bit_cast<float>((lc % 65535u) + 1u);
    }
    UInt8v bt[8];
    hc_down_load(c, P.ahc_down, bt);
#pragma unroll
    for (int s4 = 0; s4 < 4; ++s4)
      pf_rows(lid, P.ahc_up + static_cast<size_t>(s4 * H + 64 * g) * LR, 1, 64 * LR * 2, 0);
    // GDN ownership: v-head vh = g/2, rows half = g%2; k-head kh = g/4. WI lid < 320 owns one conv channel.
    // The q/k taps are shared by the 4 WGs of a k head: stage C only READS conv_state for q/k; the first WG
    // of the head stages the new q/k taps in scratch and copies them to conv_state in stage D (after the
    // C -> D hand-off, i.e. after every read). v taps are private to the WG and updated in place in C.
    const int vh = g >> 1, half = g & 1, kh = g >> 2;
    const int ch = lid < 128
                       ? kh * HD + lid
                       : (lid < 256 ? KDIM + kh * HD + (lid - 128) : 2 * KDIM + vh * HD + half * 64 + (lid - 256));
    bar(c);
    const uint32_t gen = sycl::bit_cast<uint32_t>(slm[M_TAG + 8]);
    if (sycl::bit_cast<uint32_t>(slm[M_TAG + 9]) != 0u) return;

    // ================= A1: attn HC norm + DOWN partial + inject partials
    hc_down_stage(
        c,
        R,
        [&](int r, int k) { return bf2f(P.hidden[r * HH + k]); },
        P.ahc_norm,
        P.ahc_inj,
        bt,
        scr + OFF_DP1,
        scr + OFF_INJ1);
    uint32_t tg = grid_arrive(c);
    hc_up_load(c, P.ahc_up, bt);
    grid_wait(c, tg, 1);

    // ================= A2: attn HC UP + mix -> mixed1
    hc_up_stage<false>(
        c,
        R,
        [&](int r, int k) { return bf2f(P.hidden[r * HH + k]); },
        scr + OFF_DP1,
        P.ahc_norm,
        bt,
        scr + OFF_MIX1,
        nullptr,
        nullptr,
        P.qkvz_w);
    tg = grid_arrive(c);
    // preload B: in_proj tiles (SG < 24: n-tile sgid/2, K half sgid%2, first 8 chunks), ba tile (SG 24..27)
    const int qt = sgid >> 1, qh = sgid & 1;
    const int qn0 = 192 * g + 16 * qt;
    float qsc = 0.f;
    if (sgid < 24) {
#pragma unroll
      for (int i = 0; i < 8; ++i)
        bt[i] = ldT(P.qkvz_w, H, NQKVZ, (1024 * qh + 32 * i) / 4, qn0);
      qsc = P.qkvz_s[qn0 + lane];
    } else if (sgid < 28) {
      const int tt = (sgid - 24) & 1, cc = (sgid - 24) >> 1;
      bt[0] = ldT(P.ba_w, H, 32, (64 * g + 32 * cc) / 4, 16 * tt);
    }
    float cw0 = 0.f, cw1 = 0.f, cw2 = 0.f, cw3 = 0.f;
    if (lid < 320) {
      const uint32_t t01 = *reinterpret_cast<const uint32_t*>(P.conv_w + ch * 4);
      const uint32_t t23 = *reinterpret_cast<const uint32_t*>(P.conv_w + ch * 4 + 2);
      cw0 = bflo(t01);
      cw1 = bfhi(t01);
      cw2 = bflo(t23);
      cw3 = bfhi(t23);
    }
    grid_wait(c, tg, 2);

    // ================= B: GDN in_proj (qkvz: WG g owns columns [192g, +192); ba: K slab [64g, +64) partials)
    {
      float x[MAXR][4];
#pragma unroll
      for (int r = 0; r < MAXR; ++r) {
        if (r < R) {
          const f32x4 v = *reinterpret_cast<const f32x4*>(scr + OFF_MIX1 + r * H + lid * 4);
#pragma unroll
          for (int i = 0; i < 4; ++i)
            x[r][i] = v[i];
        } else {
#pragma unroll
          for (int i = 0; i < 4; ++i)
            x[r][i] = 0.f;
        }
      }
#if QKVZ_PIPE
      // group 1 in flight across the quant (SLM-only barriers do not wait for it)
      UInt8v tq[8];
      if (sgid < 24) {
#pragma unroll
        for (int i = 0; i < 8; ++i)
          tq[i] = ldT(P.qkvz_w, H, NQKVZ, (1024 * qh + 256 + 32 * i) / 4, qn0);
      }
#endif
      quant_pack_regs(c, R, x, slm + M_SX);
#if QKVZ_PIPE
      if (sgid < 24) {
        // two register sets ping-pong: bt = groups 0, 2; tq = groups 1, 3. Each load is issued one group
        // ahead of the DPAS that consumes it.
        F8v acc = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int ca = 32 * qh + i;
          dpas_fp8(acc, lda(sA, 2 * ca, lane), lda(sA, 2 * ca + 1, lane), bt[i]);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i)
          bt[i] = ldT(P.qkvz_w, H, NQKVZ, (1024 * qh + 512 + 32 * i) / 4, qn0);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int ca = 32 * qh + 8 + i;
          dpas_fp8(acc, lda(sA, 2 * ca, lane), lda(sA, 2 * ca + 1, lane), tq[i]);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i)
          tq[i] = ldT(P.qkvz_w, H, NQKVZ, (1024 * qh + 768 + 32 * i) / 4, qn0);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int ca = 32 * qh + 16 + i;
          dpas_fp8(acc, lda(sA, 2 * ca, lane), lda(sA, 2 * ca + 1, lane), bt[i]);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int ca = 32 * qh + 24 + i;
          dpas_fp8(acc, lda(sA, 2 * ca, lane), lda(sA, 2 * ca + 1, lane), tq[i]);
        }
        put_part(slm, sgid, lane, acc);
      } else if (sgid < 28) {
        const int cc = (sgid - 24) >> 1;
        const int ca = 2 * g + cc;
        F8v acc = 0.f;
        dpas_fp8(acc, lda(sA, 2 * ca, lane), lda(sA, 2 * ca + 1, lane), bt[0]);
        put_part(slm, sgid, lane, acc);
      }
      if (QKVZ_PF_BN > 0 && sgid >= 24) qkvz_pf(lid - 384, 128, P.qkvz_w, g, QKVZ_PF_BG, QKVZ_PF_BN);
#else
      if (sgid < 24) {
        F8v acc = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int ca = 32 * qh + i;
          dpas_fp8(acc, lda(sA, 2 * ca, lane), lda(sA, 2 * ca + 1, lane), bt[i]);
        }
#pragma unroll 1
        for (int G = 1; G < 4; ++G) {
          UInt8v t[8];
#pragma unroll
          for (int i = 0; i < 8; ++i)
            t[i] = ldT(P.qkvz_w, H, NQKVZ, (1024 * qh + 256 * G + 32 * i) / 4, qn0);
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            const int ca = 32 * qh + 8 * G + i;
            dpas_fp8(acc, lda(sA, 2 * ca, lane), lda(sA, 2 * ca + 1, lane), t[i]);
          }
        }
        put_part(slm, sgid, lane, acc);
      } else if (sgid < 28) {
        const int cc = (sgid - 24) >> 1;
        const int ca = 2 * g + cc;
        F8v acc = 0.f;
        dpas_fp8(acc, lda(sA, 2 * ca, lane), lda(sA, 2 * ca + 1, lane), bt[0]);
        put_part(slm, sgid, lane, acc);
      }
#endif
      bar(c);
      if (sgid < 24 && qh == 0) {
#pragma unroll
        for (int r = 0; r < MAXR; ++r) {
          if (r < R) {
            const float v = get_part(slm, sgid, r, lane) + get_part(slm, sgid + 1, r, lane);
            scr[OFF_QKVZ + r * NQKVZ + qn0 + lane] = bf(v * 256.f * slm[M_SX + r] * qsc);
          }
        }
      } else if (sgid == 24 || sgid == 25) {
        const int tt = sgid - 24;
#pragma unroll
        for (int r = 0; r < MAXR; ++r)
          if (r < R)
            scr[OFF_BAP + (g * MAXR + r) * 32 + 16 * tt + lane] =
                get_part(slm, sgid, r, lane) + get_part(slm, sgid + 2, r, lane);
      }
    }
    tg = grid_arrive(c);
    pf_rows(lid, P.out_w + static_cast<size_t>(64 * g) * H, 1, 64 * H, 0);
    // ---- preload-after-signal for stage C (issued after the B arrive, before the B -> C wait):
    // SG s owns row cr = s/4 and the WG half's v rows 16*(s%4) + lane; each LANE holds its v row's full
    // 128-k fp32 state in registers (16 transposed 2D block loads: lane l <- state row l, 8 dwords each).
    const int cr = sgid >> 2, cq = sgid & 3;
    const bool cown = cr < R;
    float* cstp = P.ssm_state;
    UInt8v st[16];
    if (cown) {
      cstp = P.ssm_state + (static_cast<size_t>(P.state_idx[cr]) * NVH + vh) * HD * HD + (half * 64 + 16 * cq) * HD;
#pragma unroll
      for (int m = 0; m < 16; ++m)
        st[m] = ldT(cstp, HD * 4, 16, 8 * m, 0);
    }
    // conv taps of every row (conv_state is not written before stage C of this call)
    float cx0[MAXR], cx1[MAXR], cx2[MAXR];
#pragma unroll
    for (int r = 0; r < MAXR; ++r) {
      cx0[r] = 0.f;
      cx1[r] = 0.f;
      cx2[r] = 0.f;
    }
    if (lid < 320) {
#pragma unroll
      for (int r = 0; r < MAXR; ++r) {
        if (r < R) {
          const uint16_t* cs = P.conv_state + (static_cast<size_t>(P.state_idx[r]) * CONVD + ch) * 3;
          cx0[r] = bf2f(cs[0]);
          cx1[r] = bf2f(cs[1]);
          cx2[r] = bf2f(cs[2]);
        }
      }
    }
    const float cbs = P.ba_s[vh], cas = P.ba_s[NVH + vh];
    const float cdt = bf2f(P.dt_bias[vh]), calog = P.A_log[vh];
    grid_wait(c, tg, 3);

    // ================= C: all R rows at once. Prologue (one WG phase, ONE barrier): conv1d update + silu for
    // every row (WI lid < 320 = one channel), per-row q/k sums of squares, per-row beta / decay (SG 20 + r).
    // Recurrence: barrier-free, every SG its own row and 16 v columns, lane = one v row's 128-k state.
    {
      LP<float> qS = slm + S_P, kS = slm + S_P + MAXR * 128,
                vS = slm + S_P + 2 * MAXR * 128;  // [8][128] [8][128] [8][64]
      if (lid < 320) {
#pragma unroll
        for (int r = 0; r < MAXR; ++r) {
          if (r < R) {
            const float x = scr[OFF_QKVZ + r * NQKVZ + ch];
            float acc = cx0[r] * cw0;
            acc = sycl::fma(cx1[r], cw1, acc);
            acc = sycl::fma(cx2[r], cw2, acc);
            acc = sycl::fma(x, cw3, acc);
            const float y = bf(silu(acc));
            if (lid >= 256) {
              uint16_t* cs = P.conv_state + (static_cast<size_t>(P.state_idx[r]) * CONVD + ch) * 3;
              cs[0] = static_cast<uint16_t>(bfbits(cx1[r]));
              cs[1] = static_cast<uint16_t>(bfbits(cx2[r]));
              cs[2] = static_cast<uint16_t>(bfbits(x));
              vS[r * 64 + lid - 256] = y;
            } else {
              if ((g & 3) == 0) {
                uint16_t* sq = reinterpret_cast<uint16_t*>(scr + OFF_CQK) + ((kh * MAXR + r) * 256 + lid) * 4;
                sq[0] = static_cast<uint16_t>(bfbits(cx1[r]));
                sq[1] = static_cast<uint16_t>(bfbits(cx2[r]));
                sq[2] = static_cast<uint16_t>(bfbits(x));
              }
              if (lid < 128)
                qS[r * 128 + lid] = y;
              else
                kS[r * 128 + lid - 128] = y;
            }
            const float ssq = sg_sum(c, y * y);
            if (lane == 0) slm[M_RED + r * 32 + sgid] = ssq;
          }
        }
      } else if (sgid >= 20 && sgid - 20 < R) {
        const int r = sgid - 20;
        const float osc = 256.f * slm[M_SX + r];
        const float tb = scr[OFF_BAP + (lane * MAXR + r) * 32 + vh] + scr[OFF_BAP + ((lane + 16) * MAXR + r) * 32 + vh];
        const float ta =
            scr[OFF_BAP + (lane * MAXR + r) * 32 + NVH + vh] + scr[OFF_BAP + ((lane + 16) * MAXR + r) * 32 + NVH + vh];
        const float sb = sg_sum(c, tb), sa = sg_sum(c, ta);
        if (lane == 0) {
          const float beta = sigm(bf(sb * osc * cbs));
          const float xa = bf(sa * osc * cas) + cdt;
          const float sp = xa > 20.f ? xa : sycl::log1p(sycl::exp(xa));
          slm[M_MISC + r] = beta;
          slm[M_MISC + 8 + r] = sycl::exp(-sycl::exp(calog) * sp);
        }
      }
      bar(c);
      if (cown) {
        const int r = cr;
        float qss = 0.f, kss = 0.f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          qss += slm[M_RED + r * 32 + j];
          kss += slm[M_RED + r * 32 + 8 + j];
        }
        const float qr = sycl::rsqrt(qss + EPS) * 0.08838834764831845f;
        const float kr = sycl::rsqrt(kss + EPS);
        const float beta = slm[M_MISC + r], decay = slm[M_MISC + 8 + r];
        const float vv = vS[r * 64 + 16 * cq + lane];
        float kq[8], qq[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          kq[i] = kS[r * 128 + lane * 8 + i] * kr;
          qq[i] = qS[r * 128 + lane * 8 + i] * qr;
        }
        // ro = S . k  (k index = 8m + i: lane m of kq, element i)
        float p0 = 0.f, p1 = 0.f, p2 = 0.f, p3 = 0.f;
#pragma unroll
        for (int m = 0; m < 16; ++m) {
          p0 = sycl::fma(sycl::bit_cast<float>(st[m][0]), sycl::group_broadcast(c.sg, kq[0], m), p0);
          p1 = sycl::fma(sycl::bit_cast<float>(st[m][1]), sycl::group_broadcast(c.sg, kq[1], m), p1);
          p2 = sycl::fma(sycl::bit_cast<float>(st[m][2]), sycl::group_broadcast(c.sg, kq[2], m), p2);
          p3 = sycl::fma(sycl::bit_cast<float>(st[m][3]), sycl::group_broadcast(c.sg, kq[3], m), p3);
          p0 = sycl::fma(sycl::bit_cast<float>(st[m][4]), sycl::group_broadcast(c.sg, kq[4], m), p0);
          p1 = sycl::fma(sycl::bit_cast<float>(st[m][5]), sycl::group_broadcast(c.sg, kq[5], m), p1);
          p2 = sycl::fma(sycl::bit_cast<float>(st[m][6]), sycl::group_broadcast(c.sg, kq[6], m), p2);
          p3 = sycl::fma(sycl::bit_cast<float>(st[m][7]), sycl::group_broadcast(c.sg, kq[7], m), p3);
        }
        const float ro = (p0 + p1) + (p2 + p3);
        const float delta = beta * (vv - decay * ro);
        float o0 = 0.f, o1 = 0.f, o2 = 0.f, o3 = 0.f;
#pragma unroll
        for (int m = 0; m < 16; ++m) {
          float sn[8];
#pragma unroll
          for (int i = 0; i < 8; ++i)
            sn[i] = sycl::fma(delta, sycl::group_broadcast(c.sg, kq[i], m), decay * sycl::bit_cast<float>(st[m][i]));
          o0 = sycl::fma(sn[0], sycl::group_broadcast(c.sg, qq[0], m), o0);
          o1 = sycl::fma(sn[1], sycl::group_broadcast(c.sg, qq[1], m), o1);
          o2 = sycl::fma(sn[2], sycl::group_broadcast(c.sg, qq[2], m), o2);
          o3 = sycl::fma(sn[3], sycl::group_broadcast(c.sg, qq[3], m), o3);
          o0 = sycl::fma(sn[4], sycl::group_broadcast(c.sg, qq[4], m), o0);
          o1 = sycl::fma(sn[5], sycl::group_broadcast(c.sg, qq[5], m), o1);
          o2 = sycl::fma(sn[6], sycl::group_broadcast(c.sg, qq[6], m), o2);
          o3 = sycl::fma(sn[7], sycl::group_broadcast(c.sg, qq[7], m), o3);
#pragma unroll
          for (int i = 0; i < 8; ++i)
            st[m][i] = sycl::bit_cast<uint32_t>(sn[i]);
        }
        scr[OFF_CORE + r * H + vh * HD + half * 64 + 16 * cq + lane] = bf((o0 + o1) + (o2 + o3));
      }
    }
    tg = grid_arrive(c);
    // store-after-signal: the updated state is read by nobody in this launch, so its write-back is issued
    // after the C -> D arrive (whose release fence would otherwise wait for 4-8 MB of stores) and drains
    // under the D wait / out_proj. First half of the state, then D's weight preload, then the second half
    // (keeps the live registers at ~128 + 64 and puts the D weights ahead of half the stores).
    float* const srp = cstp + lane * HD;
    if (cown) {
#pragma unroll
      for (int m = 0; m < 8; ++m) {
        *reinterpret_cast<u32x4*>(srp + 8 * m) = u32x4(st[m][0], st[m][1], st[m][2], st[m][3]);
        *reinterpret_cast<u32x4*>(srp + 8 * m + 4) = u32x4(st[m][4], st[m][5], st[m][6], st[m][7]);
      }
    }
    // preload D: out_proj tiles (SG j: n-tile j%4, K slice j/4 of 256 bytes)
    const int otile = sgid & 3, oks = sgid >> 2;
#pragma unroll
    for (int i = 0; i < 8; ++i)
      bt[i] = ldT(P.out_w, H, H, (256 * oks + 32 * i) / 4, 64 * g + 16 * otile);
    const uint32_t dn01 = *reinterpret_cast<const uint32_t*>(P.norm_w + (lid * 4) % HD);
    const uint32_t dn23 = *reinterpret_cast<const uint32_t*>(P.norm_w + (lid * 4) % HD + 2);
    const float dos = sgid < 4 ? P.out_s[64 * g + 16 * sgid + lane] : 0.f;
    if (cown) {
#pragma unroll
      for (int m = 8; m < 16; ++m) {
        *reinterpret_cast<u32x4*>(srp + 8 * m) = u32x4(st[m][0], st[m][1], st[m][2], st[m][3]);
        *reinterpret_cast<u32x4*>(srp + 8 * m + 4) = u32x4(st[m][4], st[m][5], st[m][6], st[m][7]);
      }
    }
    grid_wait(c, tg, 4);

    // ================= D: gated rmsnorm (per row, per v head) + per-row quant + out_proj + AR #1
    if ((g & 3) == 0 && lid < 256) {
      const uint16_t* st = reinterpret_cast<const uint16_t*>(scr + OFF_CQK);
      for (int r = 0; r < R; ++r) {
        uint16_t* cs = P.conv_state + (static_cast<size_t>(P.state_idx[r]) * CONVD + ch) * 3;
        const uint16_t* sv = st + ((kh * MAXR + r) * 256 + lid) * 4;
        cs[0] = sv[0];
        cs[1] = sv[1];
        cs[2] = sv[2];
      }
    }
    {
      float x[MAXR][4];
      float cvr[MAXR][4];
#pragma unroll
      for (int r = 0; r < MAXR; ++r) {
        float ss = 0.f;
        if (r < R) {
          const f32x4 cv = *reinterpret_cast<const f32x4*>(scr + OFF_CORE + r * H + lid * 4);
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            cvr[r][i] = cv[i];
            ss = sycl::fma(cv[i], cv[i], ss);
          }
        } else {
#pragma unroll
          for (int i = 0; i < 4; ++i)
            cvr[r][i] = 0.f;
        }
        ss = sg_sum(c, ss);
        if (lane == 0) slm[M_RED + r * 32 + sgid] = ss;
      }
      bar(c);
      const float nw[4] = {bflo(dn01), bfhi(dn01), bflo(dn23), bfhi(dn23)};
#pragma unroll
      for (int r = 0; r < MAXR; ++r) {
        if (r < R) {
          const float tot = slm[M_RED + r * 32 + (sgid & ~1)] + slm[M_RED + r * 32 + (sgid | 1)];
          const float rs = sycl::rsqrt(tot * (1.f / HD) + EPS);
          const f32x4 zv = *reinterpret_cast<const f32x4*>(scr + OFF_QKVZ + r * NQKVZ + CONVD + lid * 4);
#pragma unroll
          for (int i = 0; i < 4; ++i)
            x[r][i] = bf((cvr[r][i] * rs * nw[i]) * sigm(zv[i]));
        } else {
#pragma unroll
          for (int i = 0; i < 4; ++i)
            x[r][i] = 0.f;
        }
      }
      bar(c);
      quant_pack_regs(c, R, x, slm + M_SX2);
      F8v acc = 0.f;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int ca = 8 * oks + i;
        dpas_fp8(acc, lda(sA, 2 * ca, lane), lda(sA, 2 * ca + 1, lane), bt[i]);
      }
      put_part(slm, sgid, lane, acc);
      bar(c);
      if (sgid < 4) {
#pragma unroll
        for (int r = 0; r < MAXR; ++r) {
          float v = get_part(slm, sgid, r, lane);
#pragma unroll
          for (int k = 1; k < 8; ++k)
            v += get_part(slm, sgid + 4 * k, r, lane);
          slm[M_SRC + r * 64 + 16 * sgid + lane] = bf(v * 256.f * slm[M_SX2 + r] * dos);
        }
      }
      bar(c);
