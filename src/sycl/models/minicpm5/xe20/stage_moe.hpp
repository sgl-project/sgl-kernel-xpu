// SPDX-License-Identifier: Apache-2.0
#pragma once

template <int Columns, int N, int K>
inline void load_expert_chunk(uint32_t (&out)[2][Columns / 2], const uint8_t* weight, int column, int k) {
  load_expert_tile<Columns, N, K>(out[0], weight, column, k);
  load_expert_tile<Columns, N, K>(out[1], weight, column, k + 32);
}

template <int Rows, bool Half>
inline void reference_mm_kn32_a(Float8& result, const uint32_t* weight, const UInt4& a0, const UInt4& a1) {
  const auto expand = [](uint32_t code) {
    if constexpr (Half)
      return finite_fp8_half_pair(code);
    else
      return half_pair_to_bf16(finite_fp8_half_pair(code));
  };
  UInt8 even, odd;
#pragma unroll
  for (int p = 0; p < 4; ++p) {
    even[2 * p] = expand(weight[p]);
    even[2 * p + 1] = expand(weight[p] >> 16);
    odd[2 * p] = expand(weight[4 + p]);
    odd[2 * p + 1] = expand(weight[4 + p] >> 16);
  }
  dpas_rows<Rows, Half>(result, a0, even);
  dpas_rows<Rows, Half>(result, a1, odd);
}

template <int Rows, bool Half = false>
inline void reference_mm_kn32(Float8& result, const uint32_t* weight, const uint32_t* packed, int k, int lane) {
  reference_mm_kn32_a<Rows, Half>(
      result, weight, projection_a<Rows>(packed, k / 16, lane), projection_a<Rows>(packed, k / 16 + 1, lane));
}

inline uint32_t rescale_expert_pair(uint32_t value, float scale) {
  return pack_scaled_half(
      sycl::bit_cast<scalar_t>(uint16_t(value)), sycl::bit_cast<scalar_t>(uint16_t(value >> 16)), scale);
}

template <int Rows, int I>
inline size_t expert_range_base() {
  return size_t(Top * Rows) * Rows * (I / 2);
}

template <int Rows, int I>
inline void
publish_expert_range(sycl::sub_group sg, uint32_t* packed, uint32_t values, int expert_index, int row, int column) {
  // Each of the 16 lanes contributes a BF16 pair from the same row.
  const uint32_t bits = values & 0x7fff7fffu;
  const uint32_t lo = bits & 0xffffu, hi = bits >> 16;
  const uint32_t minimum =
      sycl::reduce_over_group(sg, sycl::min(lo ? lo : 0x7f80u, hi ? hi : 0x7f80u), sycl::minimum<uint32_t>());
  const uint32_t maximum = sycl::reduce_over_group(sg, sycl::max(lo, hi), sycl::maximum<uint32_t>());
  if (sg.get_local_linear_id() == 0) {
    const size_t index = (size_t(expert_index) * Rows + row) * (I / 32) + column / 32;
    packed[expert_range_base<Rows, I>() + index] = minimum | (maximum << 16);
  }
}

template <int Rows, int I>
inline bool expert_down_scales(sycl::sub_group sg, const uint32_t* ranges, Float8& scales) {
  static_assert(I / 32 <= 16);
  const int lane = sg.get_local_linear_id();
  bool valid = true;
#pragma unroll
  for (int row = 0; row < Rows; ++row) {
    const uint32_t tile = lane < I / 32 ? ranges[row * (I / 32) + lane] : 0x7f80u;
    const uint32_t minimum = sycl::reduce_over_group(sg, tile & 0xffffu, sycl::minimum<uint32_t>());
    const uint32_t maximum = sycl::reduce_over_group(sg, tile >> 16, sycl::maximum<uint32_t>());
    scales[row] = row_half_scale(minimum, maximum);
    valid &= scales[row] != 0.f;
  }
  return valid;
}

template <int Rows, bool Half>
inline UInt4 expert_down_a(const uint32_t* packed, int tile, int lane, const Float8& scales) {
  UInt4 value = projection_a<Rows>(packed, tile, lane);
  if constexpr (Half) {
#pragma unroll
    for (int word = 0; word < (Rows + 1) / 2; ++word)
      value[word] = rescale_expert_pair(value[word], scales[operand_row(lane, word) % Rows]);
  }
  return value;
}

template <int Rows>
inline bool pack_expert_activations(
    sycl::nd_item<1> item, const scalar_t* input, uint32_t* packed, float* scale_storage, Float8& restore) {
  static_assert(Subgroups % Rows == 0);
  constexpr int Stripes = Subgroups / Rows;
  const auto sg = item.get_sub_group();
  const int s = sg.get_group_linear_id(), lane = sg.get_local_linear_id();
  const int row = s / Stripes, first_pair = (s % Stripes) * 16 + lane;
  auto* ranges = reinterpret_cast<uint32_t*>(scale_storage);
  uint32_t minimum = 0x7f80u, maximum = 0;
  for (int pair = first_pair; pair < H / 2; pair += Stripes * 16) {
    const auto* x = input + row * H + pair * 2;
    const uint32_t bits = pack16(x[0], x[1]);
    packed[(pair / 8 * Rows + row) * 8 + pair % 8] = bits;
    const uint32_t lo = bits & 0x7fffu, hi = (bits >> 16) & 0x7fffu;
    minimum = sycl::min(minimum, sycl::min(lo ? lo : 0x7f80u, hi ? hi : 0x7f80u));
    maximum = sycl::max(maximum, sycl::max(lo, hi));
  }
  minimum = sycl::reduce_over_group(sg, minimum, sycl::minimum<uint32_t>());
  maximum = sycl::reduce_over_group(sg, maximum, sycl::maximum<uint32_t>());
  if (lane == 0) ranges[s] = minimum | (maximum << 16);
  wg_bar(item.get_group());

  Float8 scales{};
  bool half = true;
#pragma unroll
  for (int r = 0; r < Rows; ++r) {
    uint32_t low = 0x7f80u, high = 0;
#pragma unroll
    for (int stripe = lane; stripe < Stripes; stripe += 16) {
      const uint32_t range = ranges[r * Stripes + stripe];
      low = sycl::min(low, range & 0xffffu);
      high = sycl::max(high, range >> 16);
    }
    low = sycl::reduce_over_group(sg, low, sycl::minimum<uint32_t>());
    high = sycl::reduce_over_group(sg, high, sycl::maximum<uint32_t>());
    scales[r] = row_half_scale(low, high);
    half &= scales[r] != 0.f;
    restore[r] = scales[r] != 0.f ? fp8_restore(scales[r]) : 1.f;
  }
  if (half)
    for (int pair = first_pair; pair < H / 2; pair += Stripes * 16) {
      auto& word = packed[(pair / 8 * Rows + row) * 8 + pair % 8];
      const uint32_t bits = word;
      word = pack_scaled_half(
          sycl::bit_cast<scalar_t>(uint16_t(bits)), sycl::bit_cast<scalar_t>(uint16_t(bits >> 16)), scales[row]);
    }
  wg_bar(item.get_group());
  return half;
}

template <int Rows, bool Preselected = false, bool IgnorePadding = false>
inline void reference_expert_union(
    sycl::nd_item<1> item,
    Workspace work,
    int* selected,
    int* experts,
    int* choices,
    int* count,
    const int64_t* slots) {
  const int lid = item.get_local_linear_id();
  auto sg = item.get_sub_group();
  const int lane = sg.get_local_linear_id();
  if constexpr (!Preselected)
    if (lid < Rows * Top) selected[lid] = work.experts[lid];
  wg_bar(item.get_group());
  if (sg.get_group_linear_id() == 0) {
    uint32_t mask = 0;
#pragma unroll
    for (int j = 0; j < Rows * Top; ++j)
      if ((!IgnorePadding || slots[j / Top] >= 0) && selected[j] / 16 == lane) mask |= 1u << (selected[j] % 16);
    const int size = sycl::popcount(mask);
    int pos = sycl::exclusive_scan_over_group(sg, size, sycl::plus<int>());
    if (lane == 15) count[0] = pos + size;
#pragma unroll
    for (int bit = 0; bit < 16; ++bit)
      if ((mask >> bit) & 1u) experts[pos++] = lane * 16 + bit;
  }
  wg_bar(item.get_group());
  for (int index = lid; index < count[0] * Rows; index += Local) {
    const int u = index / Rows, r = index % Rows;
    int choice = -1;
#pragma unroll
    for (int k = 0; k < Top; ++k)
      if ((!IgnorePadding || slots[r] >= 0) && selected[r * Top + k] == experts[u]) choice = k;
    choices[index] = choice;
  }
  wg_bar(item.get_group());
}

template <int TP, int Rows>
constexpr bool WideMoeGateUp = (TP == 1 && Rows > 2) || (TP == 2 && Rows == 8);

template <int Rows, bool IgnorePadding>
inline void reference_expert_union_indexed(
    sycl::nd_item<1> item,
    const int* selected,
    int* experts,
    int* choices,
    int* count,
    const int64_t* slots,
    int* row_choices) {
  static_assert(E % 16 == 0 && E <= Local && E / 16 <= 16);
  const int lid = item.get_local_linear_id();
  auto sg = item.get_sub_group();
  const int s = sg.get_group_linear_id(), lane = sg.get_local_linear_id();
  // Index each row by expert ID, then compact the active experts in ID order.
  int* subgroup_offsets = row_choices + Rows * E;
  for (int i = lid; i < Rows * E; i += Local)
    row_choices[i] = -1;
  wg_bar(item.get_group());
  if (lid < Rows * Top) {
    const int row = lid / Top;
    if (!IgnorePadding || slots[row] >= 0) row_choices[row * E + selected[lid]] = lid % Top;
  }
  wg_bar(item.get_group());
  int selected_choices[Rows];
  bool active = false;
  if (lid < E) {
#pragma unroll
    for (int row = 0; row < Rows; ++row) {
      selected_choices[row] = row_choices[row * E + lid];
      active |= selected_choices[row] >= 0;
    }
  }
  const int pos = sycl::exclusive_scan_over_group(sg, int(active), sycl::plus<int>());
  if (lane == 15 && s < E / 16) subgroup_offsets[s] = pos + int(active);
  wg_bar(item.get_group());
  if (s == 0) {
    const int size = lane < E / 16 ? subgroup_offsets[lane] : 0;
    const int offset = sycl::exclusive_scan_over_group(sg, size, sycl::plus<int>());
    if (lane < E / 16) subgroup_offsets[lane] = offset;
    if (lane == 15) count[0] = offset + size;
  }
  wg_bar(item.get_group());
  if (active) {
    const int index = subgroup_offsets[s] + pos;
    experts[index] = lid;
#pragma unroll
    for (int row = 0; row < Rows; ++row)
      choices[index * Rows + row] = selected_choices[row];
  }
  wg_bar(item.get_group());
}

template <int TP, int Rows, int TileColumns = 64, bool AlternatePartial = false>
inline void reference_moe_gateup_wide(
    sycl::nd_item<1> item,
    Weights weights,
    Workspace work,
    const scalar_t* input,
    uint32_t* packed,
    float* partial,
    const int* experts,
    const int* choices,
    int count) {
  static_assert(WideMoeGateUp<TP, Rows>);
  constexpr int I = 512 / TP;
  constexpr bool ScaleRows = Rows == 8 || (TP == 1 && Rows == 4 && !AlternatePartial);
  // Wider batches amortize the work-group barriers across more output tiles.
  constexpr int KParts = Rows >= 6 ? 8 : 16;
  constexpr int Span = H / KParts, Blocks = Span / 32;
  static_assert(TileColumns == 64 || TileColumns == 32 || TileColumns == 16);
  constexpr int Outputs = TileColumns / 16;
  constexpr int PartialWords = Subgroups * Outputs * Rows * 16;
  static_assert(!AlternatePartial || (TP == 1 && Rows == 4));
  constexpr int TileGroups = Subgroups / (2 * KParts);
  constexpr int GroupColumns = TileGroups * TileColumns, Columns = I / GroupColumns;
  static_assert(Subgroups % (2 * KParts) == 0 && I % GroupColumns == 0);
  const int wg = item.get_group_linear_id(), lid = item.get_local_linear_id();
  auto sg = item.get_sub_group();
  const int s = sg.get_group_linear_id(), lane = sg.get_local_linear_id();
  const int tile_group = s / (2 * KParts), gu = (s / KParts) % 2, ks = s % KParts;
  Float8 restore{};
  bool use_half = false;
  if constexpr (ScaleRows) {
    use_half = pack_expert_activations<Rows>(item, input, packed, partial, restore);
  } else {
    pack_projection_input<Rows, H>(item, input, H, packed);
    wg_bar(item.get_group());
  }
  auto* activations = reinterpret_cast<uint32_t*>(work.gate_up_partial);
  const int tasks = count * Columns;
  auto source = [&](int task) { return weights.w13 + size_t(experts[task / Columns]) * H * 2 * I; };
  auto column = [&](int task) { return gu * I + task % Columns * GroupColumns + tile_group * TileColumns; };
  uint32_t registers[2][TileColumns / 2];
  if (wg < tasks) load_expert_chunk<TileColumns, 2 * I, H>(registers, source(wg), column(wg), ks * Span);
  const auto run = [&]<bool Half>() {
    for (int task = wg; task < tasks; task += Groups) {
      const int u = task / Columns, n0 = task % Columns * GroupColumns, e = experts[u];
      float* task_partial = partial;
      if constexpr (AlternatePartial) task_partial += ((task / Groups) & 1) * PartialWords;
      Float8 out[Outputs]{};
#pragma unroll 1
      for (int block = 0; block < Blocks; block += 2) {
#pragma unroll
        for (int k = 0; k < 2; ++k) {
          const int offset = block + k;
#pragma unroll
          for (int col = 0; col < Outputs; ++col)
            reference_mm_kn32<Rows, Half>(out[col], registers[k] + col * 8, packed, ks * Span + offset * 32, lane);
        }
        if (block + 2 < Blocks)
          load_expert_chunk<TileColumns, 2 * I, H>(registers, source(task), column(task), ks * Span + (block + 2) * 32);
        else if (task + Groups < tasks)
          load_expert_chunk<TileColumns, 2 * I, H>(registers, source(task + Groups), column(task + Groups), ks * Span);
      }
#pragma unroll
      for (int tile = 0; tile < Outputs; ++tile)
#pragma unroll
        for (int r = 0; r < Rows; ++r)
          task_partial[((s * Outputs + tile) * Rows + r) * 16 + lane] = out[tile][r];
      wg_bar(item.get_group());
      if (lid < Rows * (GroupColumns / 2)) {
        const int r = lid / (GroupColumns / 2), col = lid % (GroupColumns / 2) * 2;
        scalar_t value[2] = {scalar_t(0.f), scalar_t(0.f)};
        if (r < Rows && choices[u * Rows + r] >= 0) {
          float gates[2]{}, ups[2]{};
          if constexpr (WideMoeGateUp<TP, Rows>) {
#pragma unroll
            for (int k = 0; k < KParts; ++k)
#pragma unroll
              for (int half = 0; half < 2; ++half) {
                const int c = (col + half) % TileColumns;
                const int group = (col + half) / TileColumns * (2 * KParts);
                gates[half] += task_partial[(((group + k) * Outputs + c / 16) * Rows + r) * 16 + c % 16];
                ups[half] += task_partial[(((group + KParts + k) * Outputs + c / 16) * Rows + r) * 16 + c % 16];
              }
          }
#pragma unroll
          for (int half = 0; half < 2; ++half) {
            float g = 0.f, up = 0.f;
            if constexpr (WideMoeGateUp<TP, Rows>) {
              g = gates[half];
              up = ups[half];
            } else {
              const int c = (col + half) % TileColumns;
              const int group = (col + half) / TileColumns * (2 * KParts);
#pragma unroll
              for (int k = 0; k < KParts; ++k) {
                g += task_partial[(((group + k) * Outputs + c / 16) * Rows + r) * 16 + c % 16];
                up += task_partial[(((group + KParts + k) * Outputs + c / 16) * Rows + r) * 16 + c % 16];
              }
            }
            if constexpr (Half) {
              g *= restore[r];
              up *= restore[r];
            }
            g = float(scalar_t(g * weights.w13_scale[e]));
            up = float(scalar_t(up * weights.w13_scale[e]));
            value[half] = scalar_t(g / (1.f + sycl::exp(-g)) * up);
          }
        }
        const int c = n0 + col;
        const size_t index = size_t(u) * (I / 16) * Rows * 8 + (c / 16 * Rows + r) * 8 + c % 16 / 2;
        const uint32_t packed_pair = pack16(value[0], value[1]);
        activations[index] = packed_pair;
        if constexpr (Rows == 1 || Rows == 8) {
          static_assert(GroupColumns % 32 == 0);
          publish_expert_range<Rows, I>(sg, activations, packed_pair, u, r, c);
        }
      }
      // Task t+1 publishes through its producer barrier before task t+2
      // can reuse the plane read by task t. Phase 9 publishes the final GU pack.
      if constexpr (!AlternatePartial) wg_bar(item.get_group());
    }
  };
  if constexpr (ScaleRows) {
    if (use_half) {
      run.template operator()<true>();
      return;
    }
  }
  run.template operator()<false>();
}

template <int TP, int Rows, bool AlternatePartial = false>
inline void reference_moe_gateup(
    sycl::nd_item<1> item,
    Weights weights,
    Workspace work,
    uint32_t* packed,
    float* partial,
    const int* experts,
    const int* choices,
    int count) {
  constexpr int I = 512 / TP;
  constexpr bool ScaleRows = Rows == 1 || (TP == 2 && Rows == 2);
  constexpr int KParts = Rows <= 2 ? 8 : 16;
  constexpr bool PipeWeightTiles = TP == 1 && Rows == 1 && Groups == FullGrid::NWG;
  constexpr int Span = H / KParts, Blocks = Span / 32;
  // Wider Layout-B tiles reuse the N cache line and amortize the K-part reduction.
  constexpr int TileColumns = Rows <= 2 ? 64 : 32;
  constexpr int Outputs = TileColumns / 16;
  constexpr int TileGroups = Subgroups / (2 * KParts);
  constexpr int GroupColumns = TileGroups * TileColumns, Columns = I / GroupColumns;
  constexpr int PartialWords = Subgroups * Outputs * Rows * 16;
  static_assert(Subgroups % (2 * KParts) == 0 && I % GroupColumns == 0);
  static_assert(
      !AlternatePartial || (TP == 2 && Rows == 8 && PartialWords * sizeof(float) <= Rows * H * sizeof(scalar_t)));
  const int wg = item.get_group_linear_id(), lid = item.get_local_linear_id();
  auto sg = item.get_sub_group();
  const int s = sg.get_group_linear_id(), lane = sg.get_local_linear_id();
  const int tile_group = s / (2 * KParts), gu = (s / KParts) % 2, ks = s % KParts;
  constexpr bool PrefetchWeights =
      TP == 2 && Rows == 1 && Groups == FullGrid::NWG && std::is_same_v<scalar_t, sycl::ext::oneapi::bfloat16>;
  Float8 restore{};
  bool use_half = false;
  const auto pack_input = [&]() {
    if constexpr (ScaleRows) {
      use_half = pack_expert_activations<Rows>(item, work.normed, packed, partial, restore);
    } else {
      pack_projection_input<Rows, H>(item, work.normed, H, packed);
      wg_bar(item.get_group());
    }
  };
  if constexpr (!PrefetchWeights) pack_input();
  auto* activations = reinterpret_cast<uint32_t*>(work.gate_up_partial);
  const int tasks = count * Columns;
  auto source = [&](int task) { return weights.w13 + size_t(experts[task / Columns]) * H * 2 * I; };
  auto column = [&](int task) { return gu * I + task % Columns * GroupColumns + tile_group * TileColumns; };
  uint32_t registers[2][TileColumns / 2];
  if (wg < tasks) load_expert_chunk<TileColumns, 2 * I, H>(registers, source(wg), column(wg), ks * Span);
  if constexpr (PrefetchWeights) pack_input();
  const auto run = [&]<bool Half>() {
    for (int task = wg; task < tasks; task += Groups) {
      const int u = task / Columns, n0 = task % Columns * GroupColumns, e = experts[u];
      float* task_partial = partial;
      if constexpr (AlternatePartial) task_partial += ((task / Groups) & 1) * PartialWords;
      Float8 out[Outputs]{};
#pragma unroll 1
      for (int block = 0; block < Blocks; block += 2) {
#pragma unroll
        for (int k = 0; k < 2; ++k) {
          const int offset = block + k;
#pragma unroll
          for (int col = 0; col < Outputs; ++col)
            reference_mm_kn32<Rows, Half>(out[col], registers[k] + col * 8, packed, ks * Span + offset * 32, lane);
          if constexpr (PipeWeightTiles) {
            // Reload the consumed tile while the other tile feeds DPAS.
            if (block + 2 < Blocks)
              load_expert_tile<TileColumns, 2 * I, H>(
                  registers[k], source(task), column(task), ks * Span + (block + 2 + k) * 32);
            else if (task + Groups < tasks)
              load_expert_tile<TileColumns, 2 * I, H>(
                  registers[k], source(task + Groups), column(task + Groups), ks * Span + k * 32);
          }
        }
        if constexpr (!PipeWeightTiles) {
          if (block + 2 < Blocks)
            load_expert_chunk<TileColumns, 2 * I, H>(
                registers, source(task), column(task), ks * Span + (block + 2) * 32);
          else if (task + Groups < tasks)
            load_expert_chunk<TileColumns, 2 * I, H>(
                registers, source(task + Groups), column(task + Groups), ks * Span);
        }
      }
#pragma unroll
      for (int tile = 0; tile < Outputs; ++tile)
#pragma unroll
        for (int r = 0; r < Rows; ++r)
          task_partial[((s * Outputs + tile) * Rows + r) * 16 + lane] = out[tile][r];
      wg_bar(item.get_group());
      if (lid < Rows * (GroupColumns / 2)) {
        const int r = lid / (GroupColumns / 2), col = lid % (GroupColumns / 2) * 2;
        scalar_t value[2] = {scalar_t(0.f), scalar_t(0.f)};
        if (r < Rows && choices[u * Rows + r] >= 0) {
#pragma unroll
          for (int half = 0; half < 2; ++half) {
            const int c = (col + half) % TileColumns;
            const int group = (col + half) / TileColumns * (2 * KParts);
            float g = 0.f, up = 0.f;
#pragma unroll
            for (int k = 0; k < KParts; ++k) {
              g += task_partial[(((group + k) * Outputs + c / 16) * Rows + r) * 16 + c % 16];
              up += task_partial[(((group + KParts + k) * Outputs + c / 16) * Rows + r) * 16 + c % 16];
            }
            if constexpr (Half) {
              g *= restore[r];
              up *= restore[r];
            }
            g = float(scalar_t(g * weights.w13_scale[e]));
            up = float(scalar_t(up * weights.w13_scale[e]));
            value[half] = scalar_t(g / (1.f + sycl::exp(-g)) * up);
          }
        }
        const int c = n0 + col;
        const size_t index = size_t(u) * (I / 16) * Rows * 8 + (c / 16 * Rows + r) * 8 + c % 16 / 2;
        const uint32_t packed_pair = pack16(value[0], value[1]);
        activations[index] = packed_pair;
        if constexpr (Rows == 1 || Rows == 8) {
          static_assert(GroupColumns % 32 == 0);
          publish_expert_range<Rows, I>(sg, activations, packed_pair, u, r, c);
        }
      }
      // The producer barrier of task t+1 closes task t's reads before t+2
      // reuses that plane. Phase 9 still releases the final global activation.
      if constexpr (!AlternatePartial) wg_bar(item.get_group());
    }
  };
  if constexpr (ScaleRows) {
    if (use_half) {
      run.template operator()<true>();
      return;
    }
  }
  run.template operator()<false>();
}

template <int TP, int Rows, int TileColumns, bool Half>
inline void reference_moe_down_two_rows(
    Weights weights,
    const uint32_t* input,
    uint32_t (&blocks)[2][TileColumns / 2],
    int expert,
    int column,
    int lane,
    int row0,
    int row1,
    int live,
    const int* choices,
    scalar_t* local_output,
    const Float8& scales) {
  constexpr int I = 512 / TP;
  const auto* weight = weights.w2 + size_t(expert) * I * H;
  Float8 out[TileColumns / 16]{};
  for (int first = 0; first < I; first += 64) {
#pragma unroll
    for (int t = 0; t < 2; ++t) {
      const int k = first + t * 32;
      UInt4 a0{}, a1{};
      const int row = lane < 8 ? row0 : row1;
      a0[0] = input[(k / 16 * Rows + row) * 8 + lane % 8];
      a1[0] = input[((k / 16 + 1) * Rows + row) * 8 + lane % 8];
      if constexpr (Half) {
        a0[0] = rescale_expert_pair(a0[0], scales[row]);
        a1[0] = rescale_expert_pair(a1[0], scales[row]);
      }
#pragma unroll
      for (int col = 0; col < TileColumns / 16; ++col) {
        reference_mm_kn32_a<2, Half>(out[col], blocks[t] + col * 8, a0, a1);
      }
    }
    if (first + 64 < I) load_expert_chunk<TileColumns, H, I>(blocks, weight, column, first + 64);
  }
  // This only compacts independent DPAS rows. Keep the original K order,
  // scale, per-expert rounding and original row/top-k output locations.
#pragma unroll
  for (int r = 0; r < 2; ++r)
    if (r < live) {
      const int row = r == 0 ? row0 : row1;
#pragma unroll
      for (int col = 0; col < TileColumns / 16; ++col)
        local_output[(row * Top + choices[row]) * 64 + column % 64 + col * 16 + lane] =
            scalar_t((Half ? out[col][r] * fp8_restore(scales[row]) : out[col][r]) * weights.w2_scale[expert]);
    }
}

template <int TP, int Rows, bool IgnorePadding, bool CompactExperts>
inline bool reference_moe_down(
    sycl::nd_item<1> item,
    Weights weights,
    Workspace work,
    const float* routing,
    const int* experts,
    const int* choices,
    int count,
    scalar_t* local_output,
    float (&routed)[2],
    float* partial,
    Step step,
    uint32_t call) {
  constexpr int I = 512 / TP;
  static_assert(Top * 64 <= H);
  const int wg = item.get_group_linear_id();
  auto sg = item.get_sub_group();
  const int s = sg.get_group_linear_id(), lane = sg.get_local_linear_id();
  const auto* activations = reinterpret_cast<const uint32_t*>(work.gate_up_partial);
  const auto* ranges = activations + expert_range_base<Rows, I>();
  constexpr int Parts = Rows == 1 ? 2 : 1;
  constexpr int Span = I / Parts;
  const int initial = s / Parts, begin = (s % Parts) * Span;
#if defined(MINICPM5_MONO_BF16_FP8_HALF_ENABLED)
  constexpr int CacheLines = 1;
#else
  constexpr int CacheLines = 2;
#endif
  constexpr int WgColumns = 64, TileColumns = WgColumns;
  constexpr int Outputs = TileColumns / 16;
  uint32_t blocks[CacheLines][2][TileColumns / 2];
  const auto down_weight = [&](int u) { return weights.w2 + size_t(experts[u]) * I * H; };
  if (initial < count) load_expert_chunk<TileColumns, H, I>(blocks[0], down_weight(initial), wg * WgColumns, begin);
  constexpr bool LeaderAcquire = true;
  constexpr bool CompactRows = CompactExperts && Rows > 4;
  if (!grid_wait<Groups * Local, LeaderAcquire>(item, step.control, 9, call, step.health)) return false;

  constexpr bool PipeDownTiles = TP == 1 && Rows == 1 && Groups == FullGrid::NWG;
  const auto run_tile = [&]<bool Half>(
                            Float8(&out)[Outputs],
                            const uint8_t* weight,
                            const uint32_t* input,
                            int column,
                            int first_k,
                            int last_k,
                            const Float8& scales) {
#pragma unroll
    for (int line = 1; line < CacheLines; ++line)
      load_expert_chunk<TileColumns, H, I>(blocks[line], weight, column, first_k + line * 64);
    for (int first = first_k; first < last_k; first += 64 * CacheLines) {
#pragma unroll
      for (int line = 0; line < CacheLines; ++line) {
        const int k = first + line * 64;
#pragma unroll
        for (int slice = 0; slice < 2; ++slice) {
          const int tile = (k + slice * 32) / 16;
          const auto a0 = expert_down_a<Rows, Half>(input, tile, lane, scales);
          const auto a1 = expert_down_a<Rows, Half>(input, tile + 1, lane, scales);
#pragma unroll
          for (int col = 0; col < Outputs; ++col)
            reference_mm_kn32_a<Rows, Half>(out[col], blocks[line][slice] + col * 8, a0, a1);
          if constexpr (PipeDownTiles)
            if (k + 64 * CacheLines < last_k)
              load_expert_tile<TileColumns, H, I>(
                  blocks[line][slice], weight, column, k + 64 * CacheLines + slice * 32);
        }
        if constexpr (!PipeDownTiles)
          if (k + 64 * CacheLines < last_k)
            load_expert_chunk<TileColumns, H, I>(blocks[line], weight, column, k + 64 * CacheLines);
      }
    }
  };
  if constexpr (Rows == 1) {
    const auto* weight = down_weight(initial);
    const auto* input = activations + size_t(initial) * (I / 16) * Rows * 8;
    Float8 scales{};
    const bool use_half = expert_down_scales<Rows, I>(sg, ranges + size_t(initial) * Rows * (I / 32), scales);
    const float restore = use_half ? fp8_restore(scales[0]) : 1.f;
#pragma unroll 1
    for (int offset = 0; offset < WgColumns; offset += TileColumns) {
      const int column = wg * WgColumns + offset;
      if (offset) load_expert_chunk<TileColumns, H, I>(blocks[0], weight, column, begin);
      Float8 out[Outputs]{};
      if (use_half)
        run_tile.template operator()<true>(out, weight, input, column, begin, begin + Span, scales);
      else
        run_tile.template operator()<false>(out, weight, input, column, begin, begin + Span, scales);
#pragma unroll
      for (int col = 0; col < Outputs; ++col)
        partial[s * WgColumns + offset + col * 16 + lane] = out[col][0] * restore;
    }
    wg_bar(item.get_group());
    for (int index = item.get_local_linear_id(); index < Top * WgColumns; index += Local) {
      const int u = index / WgColumns, col = index % WgColumns;
      const float value = partial[2 * u * WgColumns + col] + partial[(2 * u + 1) * WgColumns + col];
      local_output[choices[u] * WgColumns + col] = scalar_t(value * weights.w2_scale[experts[u]]);
    }
  } else {
    for (int u = s; u < count; u += Subgroups) {
      const int e = experts[u];
      const auto* weight = down_weight(u);
      const auto* input = activations + size_t(u) * (I / 16) * Rows * 8;
      Float8 scales{};
      bool use_half = false;
      if constexpr (Rows == 8) use_half = expert_down_scales<Rows, I>(sg, ranges + size_t(u) * Rows * (I / 32), scales);
      uint32_t mask = 0;
      if constexpr (CompactRows) {
#pragma unroll
        for (int r = 0; r < Rows; ++r)
          if (choices[u * Rows + r] >= 0) mask |= 1u << r;
      }
#pragma unroll 1
      for (int offset = 0; offset < WgColumns; offset += TileColumns) {
        const int column = wg * WgColumns + offset;
        if (offset) load_expert_chunk<TileColumns, H, I>(blocks[0], weight, column, 0);
        if constexpr (CompactRows) {
          const int live = sycl::popcount(mask);
          if (live <= 2) {
            const int row0 = sycl::ctz(mask);
            const uint32_t rest = mask & (mask - 1);
            const int row1 = rest ? sycl::ctz(rest) : row0;
            if (use_half)
              reference_moe_down_two_rows<TP, Rows, TileColumns, true>(
                  weights,
                  input,
                  blocks[0],
                  e,
                  column,
                  lane,
                  row0,
                  row1,
                  live,
                  choices + u * Rows,
                  local_output,
                  scales);
            else
              reference_moe_down_two_rows<TP, Rows, TileColumns, false>(
                  weights,
                  input,
                  blocks[0],
                  e,
                  column,
                  lane,
                  row0,
                  row1,
                  live,
                  choices + u * Rows,
                  local_output,
                  scales);
            continue;
          }
        }
        Float8 out[Outputs]{};
        if (use_half)
          run_tile.template operator()<true>(out, weight, input, column, 0, I, scales);
        else
          run_tile.template operator()<false>(out, weight, input, column, 0, I, scales);
#pragma unroll
        for (int r = 0; r < Rows; ++r)
          if (choices[u * Rows + r] >= 0)
#pragma unroll
            for (int col = 0; col < Outputs; ++col)
              local_output[(r * Top + choices[u * Rows + r]) * WgColumns + offset + col * 16 + lane] =
                  scalar_t((use_half ? out[col][r] * fp8_restore(scales[r]) : out[col][r]) * weights.w2_scale[e]);
      }
      if (u + Subgroups < count)
        load_expert_chunk<TileColumns, H, I>(blocks[0], down_weight(u + Subgroups), wg * WgColumns, 0);
    }
  }
  // Reuse norm SLM after expert GEMMs. Preserve each expert's BF16 output
  // and the top-k accumulation order before shared-down reuses this storage.
  wg_bar(item.get_group());
  const int lid = item.get_local_linear_id();
  if (lid < Rows * 32) {
    const int r = lid / 32, pair = lid % 32;
    float values[2]{};
    // Padding has no expert outputs in the opt-in masked union. Do not read
    // its unwritten SLM entries; live rows retain the original top-k order.
    const bool live = !IgnorePadding || step.slots[r] >= 0;
    for (int k = 0; k < Top && live; ++k)
#pragma unroll
      for (int j = 0; j < 2; ++j)
        values[j] += routing[r * Top + k] * float(local_output[(r * Top + k) * 64 + 2 * pair + j]);
#pragma unroll
    for (int j = 0; j < 2; ++j)
      routed[j] = float(scalar_t(values[j]));
  }
  wg_bar(item.get_group());
  return true;
}
