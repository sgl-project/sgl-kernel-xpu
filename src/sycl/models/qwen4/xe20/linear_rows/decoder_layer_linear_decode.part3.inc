// SPDX-License-Identifier: Apache-2.0
      // AR #1; spare lanes L2-prefetch this WG's mlp-HC DOWN K slab (256 rows x 512 B, pitch 16 KB)
      allreduce_rows(c, P, R, 0, slm + M_SRC, slm + M_DST, 101,
                     reinterpret_cast<const uint8_t*>(P.mhc_down + 256 * g), 256 * 8, HH * 2, 8);
    }

    MLKR_STAMP(10);
    // ================= E1: attn HC combine (owned cols) -> res1
    if (lid < 4 * R) {
      const int r = lid >> 2, s = lid & 3;
      float lv[NWG];
#pragma unroll
      for (int j = 0; j < NWG; ++j) lv[j] = scr[OFF_INJ1 + (j * MAXR + r) * 4 + s];
      float lg = 0.f;
#pragma unroll
      for (int j = 0; j < NWG; ++j) lg += lv[j];
      slm[M_GATE + lid] = 2.f * sigm(bf(lg) * 0.25f);
    }
    bar(c);
    if (lid < 256) {
      const int s = lid >> 6, cc = lid & 63;
      for (int r = 0; r < R; ++r) {
        const float h = bf2f(P.hidden[r * HH + s * H + 64 * g + cc]);
        scr[OFF_RES1 + r * HH + s * H + 64 * g + cc] = bf(h + slm[M_DST + r * 64 + cc] * slm[M_GATE + r * 4 + s]);
      }
    }
    tg = grid_arrive(c);
    MLKR_STAMP(11);
    hc_down_load(c, P.mhc_down, bt);
#pragma unroll
    for (int s4 = 0; s4 < 4; ++s4) pf_rows(lid, P.mhc_up + static_cast<size_t>(s4 * H + 64 * g) * LR, 1, 64 * LR * 2, 0);
    pf_rows(lid, P.gate_w + 64 * g, NE, 128, H * 2);
    grid_wait(c, tg, 5);

    MLKR_STAMP(12);
    // ================= E2: mlp HC norm + DOWN + inject partials
    hc_down_stage(c, R, [&](int r, int k) { return scr[OFF_RES1 + r * HH + k]; }, P.mhc_norm, P.mhc_inj, bt,
                  scr + OFF_DP2, scr + OFF_INJ2);
    tg = grid_arrive(c);
    MLKR_STAMP(13);
    hc_up_load(c, P.mhc_up, bt);
    if (g >= 1 && g <= 8) {
      pf_rows(lid, P.sgu_w + static_cast<size_t>(32 * (g - 1)) * H, 1, 32 * H, 0);
      pf_rows(lid, P.sgu_w + static_cast<size_t>(256 + 32 * (g - 1)) * H, 1, 32 * H, 0);
    }
    pf_rows(lid, P.sd_w + static_cast<size_t>(64 * g) * SI, 1, 64 * SI, 0);
    UInt8v rt[2];
    {
      const int t = sgid & 15, h = sgid >> 4;
#pragma unroll
      for (int i = 0; i < 2; ++i) rt[i] = ldT(P.gate_w, H * 2, NE, (64 * g + 16 * (2 * h + i)) / 2, 16 * t);
    }
    grid_wait(c, tg, 6);

    MLKR_STAMP(14);
    // ================= E3: mlp HC UP + mix -> mixed2, router partial over the owned 64 columns
    hc_up_stage<true>(c, R, [&](int r, int k) { return scr[OFF_RES1 + r * HH + k]; }, scr + OFF_DP2, P.mhc_norm, bt,
                      scr + OFF_MIX2, rt, scr + OFF_RPART);
    tg = grid_arrive(c);
    MLKR_STAMP(15);
    // preload F: shared gate_up task tiles (WG 1..8 own shared part p = g-1)
    const int ftile = sgid & 3, fks = sgid >> 2;
    const bool has_sh = g >= 1 && g <= 8;
    const int shp = g - 1;
    const int sh_n0 = ftile < 2 ? 32 * shp + 16 * ftile : 256 + 32 * shp + 16 * (ftile - 2);
    if (has_sh) {
#pragma unroll
      for (int i = 0; i < 8; ++i) bt[i] = ldT(P.sgu_w, H, 512, (256 * fks + 32 * i) / 4, sh_n0);
    }
    const uint32_t sgw0 = *reinterpret_cast<const uint32_t*>(P.sg_w + lid * 4);
    const uint32_t sgw1 = *reinterpret_cast<const uint32_t*>(P.sg_w + lid * 4 + 2);
    grid_wait(c, tg, 7);

    MLKR_STAMP(16);
    // ================= F: ordered MoE release (WG0: router sum, per-row top-8, union, route weights),
    // all WGs: mixed2 quant/pack, shared gate; shared gate_up tasks (WG 1..8); routed gate_up tasks
    const uint32_t rtag = (gen + 1u) & 0x1FFFFu;
    uint32_t* route = ctl + CTL_ROUTE;
    LP<int> uidS = reinterpret_cast<LP<int>>(slm + M_UID);
    if (g == 0) {
      {
        const int r = lid >> 6, e4 = 4 * (lid & 63);
        if (r < R) {
          f32x4 v[NWG];
#pragma unroll
          for (int j = 0; j < NWG; ++j) v[j] = *reinterpret_cast<const f32x4*>(scr + OFF_RPART + (j * MAXR + r) * 256 + e4);
          f32x4 a = v[0];
#pragma unroll
          for (int j = 1; j < NWG; ++j) a += v[j];
#pragma unroll
          for (int i = 0; i < 4; ++i) slm[S_P + r * 256 + e4 + i] = bf(a[i]);
        }
      }
      bar(c);
      MLKR_STAMP(26);
      LP<float> probS = slm + S_A;                      // [8][256] softmax probabilities
      LP<int> topS = reinterpret_cast<LP<int>>(slm + S_P + 2048);   // [8][8] ids
      LP<float> twS = slm + S_P + 2112;                 // [8][8] renormalized weights
      if (sgid < R) {
        const int r = sgid;
        uint32_t keys[16];
        float v[16];
#pragma unroll
        for (int i = 0; i < 16; ++i) {
          const float xx = slm[S_P + r * 256 + lane + 16 * i];
          v[i] = xx;
          const uint32_t bits = sycl::bit_cast<uint32_t>(xx == 0.f ? 0.f : xx);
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
          for (int i = 0; i < 16; ++i) keys[i] = keys[i] == key ? 0u : keys[i];
          if (lane == k) isel = 255 - static_cast<int>(key & 255u);
        }
        float m = v[0];
#pragma unroll
        for (int i = 1; i < 16; ++i) m = sycl::fmax(m, v[i]);
        m = sg_max(c, m);
        float e[16];
        float se = 0.f;
#pragma unroll
        for (int i = 0; i < 16; ++i) { e[i] = sycl::exp(v[i] - m); se += e[i]; }
        se = sg_sum(c, se);
        const float inv = 1.f / se;
#pragma unroll
        for (int i = 0; i < 16; ++i) probS[r * 256 + lane + 16 * i] = e[i] * inv;
        if (lane < TOPK) topS[r * 8 + lane] = isel;
        sycl::group_barrier(c.sg);
        if (lane < TOPK) {
          float wsum = 0.f;
#pragma unroll
          for (int k = 0; k < TOPK; ++k) wsum += probS[r * 256 + topS[r * 8 + k]];
          twS[r * 8 + lane] = probS[r * 256 + isel] / wsum;
        }
      }
      bar(c);
      MLKR_STAMP(27);
      // union of the R rows' selections, ascending expert id
      int flag = 0;
      if (lid < NE) {
        for (int q = 0; q < 8 * R; ++q) flag |= (topS[q] == lid) ? 1 : 0;
      }
      const int spos = sycl::exclusive_scan_over_group(c.sg, flag, sycl::plus<int>());
      const int stot = sycl::reduce_over_group(c.sg, flag, sycl::plus<int>());
      if (lane == 0 && sgid < 16) slm[M_RED2 + sgid] = sycl::bit_cast<float>(stot);
      // per-row ids / weights for the consumers (they match ids themselves)
      if (lid < 8 * R) {
        scr[OFF_RW + lid] = sycl::bit_cast<float>(topS[lid]);
        scr[OFF_RW + 64 + lid] = twS[lid];
      }
      bar(c);
      int base = 0, U = 0;
#pragma unroll
      for (int j = 0; j < 16; ++j) {
        const int t = sycl::bit_cast<int>(slm[M_RED2 + j]);
        base += j < sgid ? t : 0;
        U += t;
      }
      if (flag) uidS[base + spos] = lid;
      if (lid == 0) slm[M_MISC + 4] = sycl::bit_cast<float>(U);
      MLKR_STAMP(28);
      sycl::group_barrier(it.get_group());
      sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::device);
      if (lid < U) dev_u32(route[lid]).store((rtag << 15) | (static_cast<uint32_t>(U) << 8) | static_cast<uint32_t>(uidS[lid]));
    }
    MLKR_STAMP(17);
    // every WG: mixed2 rows, shared gate, quant pack for the shared expert
    float xm[MAXR][4];
#pragma unroll
    for (int r = 0; r < MAXR; ++r) {
      if (r < R) {
        const f32x4 v = *reinterpret_cast<const f32x4*>(scr + OFF_MIX2 + r * H + lid * 4);
#pragma unroll
        for (int i = 0; i < 4; ++i) xm[r][i] = v[i];
      } else {
#pragma unroll
        for (int i = 0; i < 4; ++i) xm[r][i] = 0.f;
      }
    }
#pragma unroll
    for (int r = 0; r < MAXR; ++r) {
      float a = bflo(sgw0) * xm[r][0];
      a = sycl::fma(bfhi(sgw0), xm[r][1], a);
      a = sycl::fma(bflo(sgw1), xm[r][2], a);
      a = sycl::fma(bfhi(sgw1), xm[r][3], a);
      a = sg_sum(c, a);
      if (lane == 0) slm[M_RED2 + r * 32 + sgid] = a;
    }
    bar(c);
    if (lid < MAXR) {
      float a = 0.f;
#pragma unroll
      for (int j = 0; j < NSG; ++j) a += slm[M_RED2 + lid * 32 + j];
      slm[M_SHG + lid] = sigm(a);
    }
    if (has_sh) {
      quant_pack_regs(c, R, xm, slm + M_SXF);
      F8v acc = 0.f;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int ca = 8 * fks + i;
        dpas_fp8(acc, lda(sA, 2 * ca, lane), lda(sA, 2 * ca + 1, lane), bt[i]);
      }
      put_part(slm, sgid, lane, acc);
      bar(c);
      if (sgid < 2) {
        const int ng = 32 * shp + 16 * sgid + lane;
        const float sgs = P.sgu_s[ng], sus = P.sgu_s[256 + ng];
#pragma unroll
        for (int r = 0; r < MAXR; ++r) {
          if (r < R) {
            float gs = 0.f, us = 0.f;
#pragma unroll
            for (int k = 0; k < 8; ++k) { gs += get_part(slm, sgid + 4 * k, r, lane); us += get_part(slm, sgid + 2 + 4 * k, r, lane); }
            const float sxf = slm[M_SXF + r];
            const float gv = bf(gs * 256.f * sxf * sgs), uv = bf(us * 256.f * sxf * sus);
            scr[OFF_ACTSH + r * 256 + ng] = bf(silu(gv) * uv);
          }
        }
      }
      bar(c);
    }
    MLKR_STAMP(18);
    // route wait (code 120) for WG != 0: one SG, L1-uncached polls, bounded
    if (g != 0 && sgid == 0) {
      uint32_t spins = 0;
      int Uw = 0;
      uint32_t w[4];
      while (true) {
#pragma unroll
        for (int q = 0; q < 4; ++q) w[q] = uc_poll(route + lane + 16 * q);
        const uint32_t w0 = sycl::group_broadcast(c.sg, w[0], 0);
        bool ok = (w0 >> 15) == rtag;
        Uw = static_cast<int>((w0 >> 8) & 127u);
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          const int idx = lane + 16 * q;
          if (idx < Uw && (w[q] >> 15) != rtag) ok = false;
        }
        if (sycl::all_of_group(c.sg, ok)) break;
        if ((++spins & 255u) == 0) {
          if (uc_poll(c.health) != 0) { Uw = 0; break; }
          if (spins > SPIN_MAX) { if (lane == 0) dev_u32(*c.health).store(120u); Uw = 0; break; }
        }
      }
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const int idx = lane + 16 * q;
        if (idx < Uw) uidS[idx] = static_cast<int>(w[q] & 255u);
      }
      if (lane == 0) slm[M_MISC + 4] = sycl::bit_cast<float>(Uw);
    }
    scaled_pack_regs(c, R, xm, slm + M_PW);   // its barriers publish uidS / U (route wait done)
    if (lid < 128) slm[M_SRC + lid] = scr[OFF_RW + lid];   // per-row top ids (bits) / weights, published before the route words
    bar(c);
    const int U = sycl::bit_cast<int>(slm[M_MISC + 4]);
    {   // route-weight table wtab[u][r] (0 where row r did not pick union expert u)
      const int u = lid >> 3, r = lid & 7;
      float w = 0.f;
      if (u < U && r < R) {
        const int id = uidS[u];
#pragma unroll
        for (int k = 0; k < TOPK; ++k) w = sycl::bit_cast<int>(slm[M_SRC + r * 8 + k]) == id ? slm[M_SRC + 64 + r * 8 + k] : w;
      }
      slm[M_WTAB + lid] = w;
    }
    bar(c);
    MLKR_STAMP(19);
    // routed gate_up tasks: task i = (union slot i/8, part i%8), WG (9 + i) % 32
    {
      uint16_t* acta16 = reinterpret_cast<uint16_t*>(scr + OFF_ACTA);
      int tk = 0;
#pragma unroll 1
      for (int i = (g + NWG - 9) % NWG; i < 8 * U; i += NWG) {
        const int u = i >> 3, p = i & 7;
        const int id = uidS[u];
        const uint8_t* we = P.w13 + static_cast<size_t>(id) * 512 * H;
        const int n0 = ftile < 2 ? 32 * p + 16 * ftile : 256 + 32 * p + 16 * (ftile - 2);
        UInt8v t[8];
#pragma unroll
        for (int q = 0; q < 8; ++q) t[q] = ldT(we, H, 512, (256 * fks + 32 * q) / 4, n0);
        if (i + NWG < 8 * U) {   // L2 prefetch of the next task's slab (4 messages per thread)
          const int i2 = i + NWG;
          const uint8_t* we2 = P.w13 + static_cast<size_t>(uidS[i2 >> 3]) * 512 * H;
          pf_rows(lid, we2 + static_cast<size_t>(32 * (i2 & 7)) * H, 1, 32 * H, 0);
          pf_rows(lid, we2 + static_cast<size_t>(256 + 32 * (i2 & 7)) * H, 1, 32 * H, 0);
        }
        const float s13 = sgid < 16 ? P.w13_s[id] * 256.f : 0.f;
        F8v acc = 0.f;
#pragma unroll
        for (int q = 0; q < 8; ++q) {
          const int ca = 8 * fks + q;
          dpas_fp8(acc, lda(sA, 2 * ca, lane), lda(sA, 2 * ca + 1, lane), t[q]);
        }
        // ping-pong partial slot: slot (task parity) is rewritten two tasks later, after the next
        // task's barrier, which every epilogue lane of this task has passed -> one barrier per task
        const int pbase = (tk & 1) ? S_P2 : S_P;
        put_part_at(slm, pbase, sgid, lane, acc);
        bar(c);
        if (sgid < 16) {   // all-SG epilogue: SG = (column half h, row r), lane = column
          const int h = sgid & 1, r = sgid >> 1;
          const int o = 16 * h + lane;                 // K position inside the down chunk p
          const int e = o & 1, hh = (o >> 1) & 1, pp = o >> 2;
          float a = 0.f;
          if (r < R) {
            float gs = 0.f, us = 0.f;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
              gs += slm[pbase + ((h + 4 * k) * 8 + r) * 16 + lane];
              us += slm[pbase + ((h + 2 + 4 * k) * 8 + r) * 16 + lane];
            }
            const float ip = slm[M_PW + r] * s13;
            const float gv = bf(gs * ip), uv = bf(us * ip);
            a = bf(silu(gv) * uv) * slm[M_WTAB + u * 8 + r];
          }
          acta16[(static_cast<size_t>(u) * 1024 + aidx(2 * p + e, r, pp)) * 2 + hh] = static_cast<uint16_t>(hbits(a));
        }
        ++tk;
      }
    }
    {   // L2 prefetch of the first 8 union experts' down rows of this WG (64 rows x 256 B each)
      const int u0 = sgid >> 2;
      if (u0 < U && lane < 16) {
        const uint8_t* wb = P.w2 + (static_cast<size_t>(uidS[u0]) * H + 64 * g + 16 * (sgid & 3) + lane) * EI;
#pragma unroll
        for (int q = 0; q < 4; ++q) l2pf(wb + 64 * q);
      }
    }
    tg = grid_arrive(c);
    MLKR_STAMP(20);
    // preload F3: shared down tiles (SG < 4: n-tile sgid, K 256 = 8 chunks)
    if (sgid < 4) {
#pragma unroll
      for (int i = 0; i < 8; ++i) bt[i] = ldT(P.sd_w, SI, H, 8 * i, 64 * g + 16 * sgid);
    }
    const float fsds = sgid < 4 ? P.sd_s[64 * g + 16 * sgid + lane] : 0.f;
    grid_wait(c, tg, 9);

    MLKR_STAMP(21);
    // ================= F3: shared down + routed down (owned 64 cols, all union experts) + AR #2 + ffn combine
    {
      // shared act quant -> fp8-perm A pack (K = 256)
      {
        const int r = lid >> 6, q4 = lid & 63;
        float xv[4] = {0.f, 0.f, 0.f, 0.f};
        if (r < R) {
          const f32x4 v = *reinterpret_cast<const f32x4*>(scr + OFF_ACTSH + r * 256 + 4 * q4);
#pragma unroll
          for (int i = 0; i < 4; ++i) xv[i] = v[i];
        }
        float am = sycl::fmax(sycl::fmax(sycl::fabs(xv[0]), sycl::fabs(xv[1])), sycl::fmax(sycl::fabs(xv[2]), sycl::fabs(xv[3])));
        am = sg_max(c, am);
        if (lane == 0) slm[M_RED + sgid] = am;
        bar(c);
        const float m = sycl::fmax(sycl::fmax(slm[M_RED + 4 * r], slm[M_RED + 4 * r + 1]), sycl::fmax(slm[M_RED + 4 * r + 2], slm[M_RED + 4 * r + 3]));
        const float sxs = sycl::fmax(m, 1e-10f) / FP8MAX;
        if ((lid & 63) == 0) slm[M_SXS + r] = sxs;
        const float isc = 1.f / sxs;
        const int cc = q4 >> 3, p = q4 & 7;
        sA[aidx(2 * cc, r, p)] = r < R ? hpack(quant(xv[0], isc), quant(xv[2], isc)) : 0u;
        sA[aidx(2 * cc + 1, r, p)] = r < R ? hpack(quant(xv[1], isc), quant(xv[3], isc)) : 0u;
        bar(c);
      }
      F8v accsh = 0.f;
      if (sgid < 4) {
#pragma unroll
        for (int i = 0; i < 8; ++i) dpas_fp8(accsh, lda(sA, 2 * i, lane), lda(sA, 2 * i + 1, lane), bt[i]);
      }
      // routed down: SG j -> n-tile j%4, union slots u = j/4, +8, ...
      F8v oacc = 0.f;
      {
        const int t = sgid & 3, eg = sgid >> 2;
        const uint32_t* acta = reinterpret_cast<const uint32_t*>(scr + OFF_ACTA);
#pragma unroll 1
        for (int u = eg; u < U; u += 8) {
          const int id = uidS[u];
          const uint8_t* wb = P.w2 + static_cast<size_t>(id) * H * EI;
          UInt8v tt[8];
#pragma unroll
          for (int i = 0; i < 8; ++i) tt[i] = ldT(wb, EI, H, 8 * i, 64 * g + 16 * t);
          if (u + 8 < U) {   // next expert of this SG: its 16 rows x 256 B
            const uint8_t* wn = P.w2 + (static_cast<size_t>(uidS[u + 8]) * H + 64 * g + 16 * t + lane) * EI;
#pragma unroll
            for (int q = 0; q < 4; ++q) l2pf(wn + 64 * q);
          }
          const float s2 = P.w2_s[id] * 256.f;
          const uint32_t* ga = acta + static_cast<size_t>(u) * 1024;
          F8v a = 0.f;
#pragma unroll
          for (int i = 0; i < 8; ++i) dpas_fp8(a, ldag(ga, 2 * i, lane), ldag(ga, 2 * i + 1, lane), tt[i]);
#pragma unroll
          for (int r = 0; r < MAXR; ++r) oacc[r] = sycl::fma(a[r], s2, oacc[r]);
        }
      }
    MLKR_STAMP(22);
      put_part(slm, sgid, lane, oacc);
      bar(c);
      if (sgid < 4) {
#pragma unroll
        for (int r = 0; r < MAXR; ++r) {
          float v = get_part(slm, sgid, r, lane);
#pragma unroll
          for (int k = 1; k < 8; ++k) v += get_part(slm, sgid + 4 * k, r, lane);
          const float rr = bf(v);
          const float sh = bf(accsh[r] * 256.f * slm[M_SXS + r] * fsds);
          slm[M_SRC + r * 64 + 16 * sgid + lane] = bf(rr + slm[M_SHG + r] * sh);
        }
      }
      bar(c);
    MLKR_STAMP(23);
      allreduce_rows(c, P, R, 1, slm + M_SRC, slm + M_DST, 102);
    MLKR_STAMP(24);
      if (lid < 4 * R) {
        const int r = lid >> 2, s = lid & 3;
        float lv[NWG];
#pragma unroll
        for (int j = 0; j < NWG; ++j) lv[j] = scr[OFF_INJ2 + (j * MAXR + r) * 4 + s];
        float lg = 0.f;
#pragma unroll
        for (int j = 0; j < NWG; ++j) lg += lv[j];
        slm[M_GATE + lid] = 2.f * sigm(bf(lg) * 0.25f);
      }
      bar(c);
      if (lid < 256) {
        const int s = lid >> 6, cc = lid & 63;
        const int col = 64 * g + cc;
#pragma unroll
        for (int r = 0; r < MAXR; ++r) {
          if (r < R) {
            const float r1 = scr[OFF_RES1 + r * HH + s * H + col];   // this WG's own E1 write
            const uint16_t o = static_cast<uint16_t>(bfbits(r1 + slm[M_DST + r * 64 + cc] * slm[M_GATE + r * 4 + s]));
            P.out[r * HH + s * H + col] = o;
            P.res_after[r * HH + s * H + col] = o;
          }
        }
      }
    }
    MLKR_STAMP(25);
    // WG 0 advances the generation and the per-row launch counters (every WG read them in its prologue)
    if (g == 0) {
      if (lid == 0) dev_u32(ctl[CTL_GEN]).store(gen + 1u);
      if (lid < R) {
        const uint32_t lc = dev_u32(ctl[CTL_LAUNCH + lid]).load();
        dev_u32(ctl[CTL_LAUNCH + lid]).store(lc + 1u);
      }
    }
  }
};

// ---- per-instance host state (one instance per decoder layer per rank) ----
struct Instance {
  float* scr = nullptr;
  uint64_t* mb_own = nullptr;
  uint64_t* mb_peer = nullptr;
  int R = 0;
};
constexpr size_t MAILBOX_BYTES = sizeof(uint64_t) * 2 * MAXR * 1024;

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
  constexpr int NI = I_STATE_IDX + 1;   // 34 inputs
  P.out = static_cast<uint16_t*>(d[NI + 0]);
  P.res_after = static_cast<uint16_t*>(d[NI + 1]);
  P.conv_state = static_cast<uint16_t*>(d[NI + 2]);
  P.ssm_state = static_cast<float*>(d[NI + 3]);
  P.state_idx = static_cast<const int32_t*>(d[I_STATE_IDX]);
  P.scr = inst.scr;
  P.mb_own = inst.mb_own;
  P.mb_peer = inst.mb_peer;
  P.R = inst.R;
  q.submit([&](sycl::handler& h) {
    sycl::local_accessor<float, 1> slm(sycl::range<1>(SLM_FLOATS), h);
    h.parallel_for(sycl::nd_range<1>(NWG * WGS, WGS), Kernel{P, slm});
  });
}

}  // namespace mlkr

// ============================================================================
// C entry points (see mlkr_linear_api.h; no process-wide state)
// ============================================================================
extern "C" {

MLKR_API int mlkr_linear_num_ptrs(void) { return mlkr::I_STATE_IDX + 1 + 4; }
MLKR_API int mlkr_linear_max_rows(void) { return mlkr::MAXR; }
MLKR_API size_t mlkr_linear_scratch_bytes(void) { return sizeof(float) * static_cast<size_t>(mlkr::SCRATCH_FLOATS); }
MLKR_API size_t mlkr_linear_mailbox_bytes(void) { return mlkr::MAILBOX_BYTES; }
MLKR_API size_t mlkr_linear_health_offset_bytes(void) { return sizeof(uint32_t) * static_cast<size_t>(mlkr::CTL_HEALTH); }

MLKR_API int mlkr_linear_launch(void* queue, void* scratch, void* mailbox_own, void* mailbox_peer,
                                void* const* ptrs, int rows) {
  if (!queue || !scratch || !mailbox_own || !mailbox_peer || !ptrs) return -1;
  if (rows < 1 || rows > mlkr::MAXR) return -2;
  mlkr::Instance inst;
  inst.scr = static_cast<float*>(scratch);
  inst.mb_own = static_cast<uint64_t*>(mailbox_own);
  inst.mb_peer = static_cast<uint64_t*>(mailbox_peer);
  inst.R = rows;
  mlkr::launch(*static_cast<sycl::queue*>(queue), inst, ptrs);
  return 0;
}

}  // extern "C"
