// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "projection_input.hpp"
#include "runtime.hpp"

namespace sgl_kernel::minicpm5::xe20::MINICPM5_MONO_NAMESPACE {

#include "stage_norm.hpp"

inline bool row_metadata_valid(
    int length,
    int64_t position,
    int64_t slot,
    int block_size,
    int64_t cache_blocks,
    int64_t block_table_cols,
    int64_t rope_cache_rows) {
  if (slot == -1) return true;
  return slot >= 0 && block_size > 0 && cache_blocks > 0 && slot / block_size < cache_blocks && length > 0 &&
         length <= MaxContext && position == int64_t(length) - 1 && position < rope_cache_rows &&
         (int64_t(length) + block_size - 1) / block_size <= block_table_cols;
}

inline void rotary_pair(const Step& step, int row, int dim, scalar_t& cs, scalar_t& sn) {
  const int64_t position = step.positions[row];
  if (step.slots[row] < 0 || position < 0 || position >= step.rope_cache_rows) {
    cs = scalar_t(1.f);
    sn = scalar_t(0.f);
    return;
  }
  const auto offset = position * D + dim;
  cs = step.rope_cache[offset];
  sn = step.rope_cache[offset + D / 2];
}

inline float fp8(uint8_t value) {
  return sycl::bit_cast<float>(uint32_t(fp8_bits(value)) << 16);
}

// Issue the next 16-byte row load before computing the current block. The
// same weight registers feed all rows; BF16 inputs keep their full range.
template <int Rows, int K>
inline void
projection(sycl::sub_group sg, const uint8_t* weight, const scalar_t* input, int input_stride, float (&result)[Rows]) {
  const int lane = sg.get_local_linear_id();
  for (int r = 0; r < Rows; ++r)
    result[r] = 0.f;
  sycl::uint4 current = *reinterpret_cast<const sycl::uint4*>(weight + lane * 16);
  for (int offset = lane * 16; offset < K; offset += 256) {
    sycl::uint4 next;
    if (offset + 256 < K) next = *reinterpret_cast<const sycl::uint4*>(weight + offset + 256);
    auto bytes = sycl::bit_cast<sycl::vec<uint8_t, 16>>(current);
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      const float w = fp8(bytes[j]);
#pragma unroll
      for (int r = 0; r < Rows; ++r)
        result[r] += w * float(input[r * input_stride + offset + j]);
    }
    if (offset + 256 < K) current = next;
  }
#pragma unroll
  for (int r = 0; r < Rows; ++r)
    result[r] = sycl::reduce_over_group(sg, result[r], sycl::plus<float>());
}

// clang-format off
#include "stage_projection.hpp"
#include "stage_attention.hpp"
#include "stage_moe.hpp"
#ifndef MINICPM5_MONO_REDUCED_GRID
#include "stage_router.hpp"
#endif
// clang-format on

// DPAS QK uses the eight GQA queries as matrix rows. The FP32 online softmax
// and PV accumulation reuse each loaded value vector across those queries.
template <int TP, int Rows>
inline void matrix_attention(sycl::nd_item<1> item, Workspace work, Step step) {
  constexpr int Q = 32 / TP, KV = 2 / TP;
  constexpr int QKV = 2 * Q * D + 2 * KV * D;
  auto sg = item.get_sub_group();
  const int lane = sg.get_local_linear_id();
  const int wg = item.get_group_linear_id();
  for (int job = sg.get_group_linear_id(); job < Rows * KV * 2; job += Subgroups) {
    const int r = job / (KV * 2), kvh = job / 2 % KV;
    const int head = kvh * 16 + (job % 2) * 8;
    const int length = step.slots[r] < 0 ? 0 : step.lengths[r];
    const int chunk = (length + Groups - 1) / Groups;
    const int begin = wg * chunk, end = sycl::min(begin + chunk, length);
    Float8 maximum, denominator{};
    Float8 values[8] = {};
    int offsets[8];
#pragma unroll
    for (int h = 0; h < 8; ++h) {
      maximum[h] = -INFINITY;
      offsets[h] = r * QKV + (head + h) * 2 * D;
    }
    for (int tile = begin; tile < end; tile += 16) {
      const int t = tile + lane;
      int64_t key_offset = 0;
      if (t < end) {
        const int block = step.blocks[r * step.block_table_stride + t / step.block_size];
        key_offset = int64_t(block) * step.cache_block_stride + kvh * step.cache_head_stride +
                     (t % step.block_size) * step.cache_token_stride;
      }
      Float8 scores{};
      for (int k = 0; k < D; k += 16) {
        UInt8 keys;
#pragma unroll
        for (int p = 0; p < 8; ++p)
          keys[p] =
              t < end ? pack16(step.key_cache[key_offset + k + 2 * p], step.key_cache[key_offset + k + 2 * p + 1]) : 0u;
        dpas16(scores, input_tile<8>(lane, work.qkv, k, offsets), keys);
      }
      Float8 probabilities;
#pragma unroll
      for (int h = 0; h < 8; ++h) {
        const float score = t < end ? scores[h] * 0.08838834764831844f : -INFINITY;
        const float block_max = sycl::reduce_over_group(sg, score, sycl::maximum<float>());
        const float next = sycl::max(maximum[h], block_max);
        const float old = sycl::exp(maximum[h] - next);
        probabilities[h] = sycl::exp(score - next);
        denominator[h] = denominator[h] * old + sycl::reduce_over_group(sg, probabilities[h], sycl::plus<float>());
        maximum[h] = next;
#pragma unroll
        for (int d = 0; d < 8; ++d)
          values[h][d] *= old;
      }
      for (int token = 0; token < 16 && tile + token < end; ++token) {
        const int pos = tile + token;
        const int block = step.blocks[r * step.block_table_stride + pos / step.block_size];
        const int64_t offset = int64_t(block) * step.cache_block_stride + kvh * step.cache_head_stride +
                               (pos % step.block_size) * step.cache_token_stride;
        float loaded[8];
#pragma unroll
        for (int d = 0; d < 8; ++d)
          loaded[d] = float(step.value_cache[offset + lane * 8 + d]);
#pragma unroll
        for (int h = 0; h < 8; ++h) {
          const float p = sycl::select_from_group(sg, probabilities[h], token);
#pragma unroll
          for (int d = 0; d < 8; ++d)
            values[h][d] += p * loaded[d];
        }
      }
    }
#pragma unroll
    for (int h = 0; h < 8; ++h) {
      const size_t offset = ((size_t(r) * Groups + wg) * Q + head + h) * (D + 2);
#pragma unroll
      for (int d = 0; d < 8; ++d)
        work.attention_partial[offset + lane * 8 + d] = values[h][d];
      if (lane == 0) {
        work.attention_partial[offset + D] = maximum[h];
        work.attention_partial[offset + D + 1] = denominator[h];
      }
    }
  }
}

template <int TP, int Rows, bool Dense>
class Layer;
class VerifyAttentionFrontLayer;
class VerifyAttentionTailLayer;
template <int TP>
class VerifyAttentionFrontRankedLayer;
template <int TP>
class VerifyAttentionTailRankedLayer;
template <int TP, int Rows>
class OrdinaryAttentionFrontLayer;
template <int TP, int Rows>
class OrdinaryAttentionTailLayer;
enum class LayerInput {
  Full,
  VerifyAttentionFront,
  VerifyAttentionTail,
  OrdinaryAttentionFront,
  OrdinaryAttentionTail
};

inline int expert_choice(const int* experts, int row, int expert) {
  for (int k = 0; k < Top; ++k)
    if (experts[row * Top + k] == expert) return k;
  return -1;
}

inline bool first_expert(const int* experts, int position) {
  for (int i = 0; i < position; ++i)
    if (experts[i] == experts[position]) return false;
  return true;
}

template <int TP, int Rows, bool Dense, LayerInput Input = LayerInput::Full>
void launch(sycl::queue& queue, Weights weights, Workspace work, Step step) {
  static constexpr int Q = 32 / TP, KV = 2 / TP, QDim = Q * D;
  static constexpr int QKV = 2 * QDim + 2 * KV * D;
  static constexpr int I = 512 / TP, DenseI = 8192 / TP;
  static constexpr int PairLanes = Rows * PairsPerGroup;
  // Router partials reuse the dead attention buffer, including in the
  // smaller non-reference-attention allocation accepted by the host ABI.
  static_assert(Groups * Rows * E <= MaxRows * Groups * Q * (D + 2));
  static constexpr int IS = DenseI > (Top + 1) * I ? DenseI : (Top + 1) * I;
  static constexpr int KParts = 8;
#ifndef MINICPM5_MONO_REDUCED_GRID
  static constexpr bool Matrix = true;
#else
  static constexpr bool Matrix = Rows > 1;
#endif
#ifndef MINICPM5_MONO_REDUCED_GRID
  static constexpr bool LocalProjection = Matrix;
  static constexpr bool LocalSharedActivation = Matrix && !Dense;
#else
  static constexpr bool LocalProjection = false;
  static constexpr bool LocalSharedActivation = false;
#endif
#ifndef MINICPM5_MONO_REDUCED_GRID
  static constexpr bool LocalDown = LocalProjection;
  static constexpr bool LocalSelection = Matrix;
#else
  static constexpr bool LocalDown = LocalProjection && Dense;
  static constexpr bool LocalSelection = false;
#endif
  // A work-group per row avoids redundant routing for wider launches.
  static constexpr bool WideRows = !Dense && LocalSelection && (TP == 1 ? Rows >= 3 : Rows == 8);
  static constexpr bool CompactExperts = WideRows && (TP == 2 || Rows < 8);
  static constexpr bool VerifyFront = Input == LayerInput::VerifyAttentionFront;
  static constexpr bool VerifyTail = Input == LayerInput::VerifyAttentionTail;
  static constexpr bool OrdinaryFront = Input == LayerInput::OrdinaryAttentionFront;
  static constexpr bool OrdinaryTail = Input == LayerInput::OrdinaryAttentionTail;
  static constexpr bool AttentionFront = VerifyFront || OrdinaryFront;
  static constexpr bool AttentionTail = VerifyTail || OrdinaryTail;
  static constexpr bool FixedVerifyPages = VerifyFront || VerifyTail;
  static_assert(
      !(VerifyFront || VerifyTail) ||
      ((TP == 1 || TP == 2) && Rows == 8 && !Dense && FixedVerifyPages && Groups == FullGrid::NWG));
  static_assert(
      !(OrdinaryFront || OrdinaryTail) ||
      (TP == 2 && Rows >= 4 && !Dense && !FixedVerifyPages && Groups == FullGrid::NWG));
  static constexpr bool SingleRowRouter = TP == 1 && Rows == 1 && LocalSelection;
  // Publish Top16 from one WG per row on the intermediate TP2 widths.
  // Keep the fused Rows4 fallback's register-heavy projection independent.
  static constexpr bool DistributedRouter = TP == 2 && Rows >= 2 && Rows < 8 && !Dense && LocalSelection &&
                                            (Rows != 4 || OrdinaryTail) && Groups == FullGrid::NWG;
  static constexpr bool RowRouter = WideRows || SingleRowRouter || DistributedRouter;
  static constexpr bool InlineKV = Rows == 1 || WideRows || DistributedRouter;
  static constexpr bool B1Tail = TP == 2 && Rows == 1 && LocalProjection;
  static constexpr bool B1Prt = B1Tail && !Dense;
  static constexpr bool DelaySharedGateUp = FixedVerifyPages || (RowRouter && LocalSharedActivation && !B1Prt);

  // A single device acquire is propagated to every payload reader by the
  // global/local WG barrier in grid_wait, including multirow consumers.
  static constexpr bool GroupAcquire = LocalProjection;
  static constexpr bool BatchedQkvPreload = TP == 2 && Rows == 4 && LocalProjection;
  static constexpr bool BatchedPrPreload = BatchedQkvPreload && !OrdinaryFront && !OrdinaryTail;
  static constexpr int BatchedProjectionChunks = 16;
  static constexpr int OutputProjectionChunks = BatchedProjectionChunks;
  static_assert(!B1Prt || Groups * (E + 512) <= MaxRows * Groups * Q * (D + 2));
  static constexpr int QkvTilesPerGroup = (QKV / 16 + Groups - 1) / Groups;
  static constexpr int QkvParts = TP == 2 && Rows == 1 && !Dense && Groups == FullGrid::NWG ? 16 : 8;
  // Balanced QKV reuses normalization storage for FP32 K partials.
  static constexpr int CanonicalQkvExtra = Rows == 1 && LocalProjection ? QkvTilesPerGroup * QkvParts * 16 * 2 - H : 0;
  static constexpr bool ShareVerifyKv = VerifyFront;
  using NormStorage = std::conditional_t<ShareVerifyKv, UInt4, scalar_t>;
  constexpr int NormRatio = sizeof(NormStorage) / sizeof(scalar_t);
  static_assert((Rows * H + CanonicalQkvExtra) % NormRatio == 0);
  queue.submit([&](sycl::handler& cgh) {
    sycl::local_accessor<NormStorage, 1> normed((Rows * H + CanonicalQkvExtra) / NormRatio, cgh);
    // Reuse norm scalars for the B1 rotary table, then the chunk plan.
    constexpr int NormWords = Rows == 1 ? D + 4 : Rows * (Subgroups + 1) + 3;
    sycl::local_accessor<float, 1> norms(NormWords, cgh);
#ifndef MINICPM5_MONO_REDUCED_GRID
    constexpr int QWords = Rows * KV * 2 * (D / 16) * 16 * 4;
    constexpr int MergeWords = Rows * AttentionChunks<TP, Rows>::Slots + Rows +
                               (Rows == 1 ? AttentionChunks<TP, Rows>::Slots + Subgroups + 1 : 0);
    constexpr int AttentionWords = QWords > MergeWords ? QWords : MergeWords;
    constexpr int PackedWords = QDim / 16 * Rows * 8;
    // B1 routed down reduces two partitions for every expert in this SLM.
    constexpr int DownWords = Rows == 1 && !Dense ? Subgroups * 64 : 0;
    // Wide gate/up keeps four output tiles per subgroup for every row.
    constexpr bool WideGateUpTp2 = TP == 2 && Rows == 8;
    constexpr int GateUpWords = !Dense && (Rows <= 2 || WideGateUpTp2) ? Subgroups * Rows * 64 : 0;
    constexpr int MoeWords = DownWords > GateUpWords ? DownWords : GateUpWords;
    constexpr int ProjectionWords = PackedWords > MoeWords ? PackedWords : MoeWords;
    constexpr int StandardWords = AttentionWords > ProjectionWords ? AttentionWords : ProjectionWords;
#ifndef MINICPM5_MONO_REDUCED_GRID
    constexpr int KvStagingWords = FixedVerifyPages && TP == 1 && Rows == 8 ? 4 * SharedKvTileWords : 0;
#else
    constexpr int KvStagingWords = 0;
#endif
    constexpr int TemporaryWords = StandardWords > KvStagingWords ? StandardWords : KvStagingWords;
    sycl::local_accessor<UInt4, 1> attention_slm((TemporaryWords + 3) / 4, cgh);
#endif
#ifndef MINICPM5_MONO_REDUCED_GRID
    sycl::local_accessor<int, 1> selected(Rows * Top, cgh);
    sycl::local_accessor<int, 1> union_experts(Rows * Top, cgh);
    sycl::local_accessor<int, 1> union_choices(Rows * Top * Rows, cgh);
    sycl::local_accessor<int, 1> union_count(1, cgh);
#endif
    sycl::ext::oneapi::experimental::properties properties{sycl::ext::intel::experimental::grf_size<256>};
    using VerifyFrontKernel =
        std::conditional_t<TP == 1, VerifyAttentionFrontLayer, VerifyAttentionFrontRankedLayer<TP>>;
    using VerifyTailKernel = std::conditional_t<TP == 1, VerifyAttentionTailLayer, VerifyAttentionTailRankedLayer<TP>>;
    using FrontKernel = std::conditional_t<OrdinaryFront, OrdinaryAttentionFrontLayer<TP, Rows>, VerifyFrontKernel>;
    using TailKernel = std::conditional_t<OrdinaryTail, OrdinaryAttentionTailLayer<TP, Rows>, VerifyTailKernel>;
    using Kernel = std::conditional_t<
        AttentionFront,
        FrontKernel,
        std::conditional_t<AttentionTail, TailKernel, Layer<TP, Rows, Dense>>>;
    cgh.parallel_for<Kernel>(
        sycl::nd_range<1>(Groups * Local, Local),
        properties,
        [weights,
         work,
         step,
         normed,
         norms
#ifndef MINICPM5_MONO_REDUCED_GRID
         ,
         attention_slm
#endif
#ifndef MINICPM5_MONO_REDUCED_GRID
         ,
         selected,
         union_experts,
         union_choices,
         union_count
#endif
    ](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
          const int lid = item.get_local_linear_id();
          const int wg = item.get_group_linear_id();
          const int global = wg * Local + lid;
          const int pair_row = lid / PairsPerGroup;
          const int pair_col = 2 * (wg * PairsPerGroup + lid % PairsPerGroup);
          const bool owns_pair = lid < PairLanes && pair_col < H;
          auto sg = item.get_sub_group();
          const int lane = sg.get_local_linear_id();
          // Spread even a short DPAS tile range over all resident groups.
          // Group-major IDs put the 128 output-projection tiles on only four
          // of the 32 groups, leaving the other Xe cores waiting at the grid
          // hand-off. Subgroup-major IDs retain unique ownership and the same
          // per-output accumulation order.
          const int sid = sg.get_group_linear_id() * Groups + wg;
#ifndef MINICPM5_MONO_REDUCED_GRID
          float routed[2];
#endif
          if (launch_failed(item, step)) return;
          const uint32_t call = uc_load32(step.control + Epoch) + 1u;
          auto* norm_data =
              reinterpret_cast<scalar_t*>(normed.template get_multi_ptr<sycl::access::decorated::no>().get());
          const auto* x = norm_data;
#ifndef MINICPM5_MONO_REDUCED_GRID
          auto* reference_storage =
              reinterpret_cast<uint32_t*>(attention_slm.template get_multi_ptr<sycl::access::decorated::no>().get());
          auto* reduction_storage =
              reinterpret_cast<float*>(normed.template get_multi_ptr<sycl::access::decorated::no>().get());
#endif
          sycl::uint4 b1_output_raw[2][B1Tail ? 8 : 1];
          sycl::uint4 batched_output_raw[BatchedPrPreload ? OutputProjectionChunks : 1];
          sycl::uint4 b1_router_raw[B1Prt ? 4 : 1], b1_shared_raw[B1Prt ? 4 : 1];
#ifndef MINICPM5_MONO_REDUCED_GRID
          UInt8 router_first[2];
#endif
          // The attention front already validated metadata for its tail.
          if constexpr (!AttentionTail) {
            for (int r = global; r < Rows; r += Groups * Local) {
              const int64_t slot = step.slots[r];
              const int length = step.lengths[r];
              if (!row_metadata_valid(
                      length,
                      step.positions[r],
                      slot,
                      step.block_size,
                      step.cache_blocks,
                      step.block_table_cols,
                      step.rope_cache_rows)) {
                fail(step.control, 3, 12, call, global, step.health);
                continue;
              }
              if (slot < 0) continue;
              const int current = step.blocks[r * step.block_table_stride + (length - 1) / step.block_size];
              if (slot != int64_t(current) * step.block_size + (length - 1) % step.block_size)
                fail(step.control, 3, 12, call, global, step.health);
              for (int other = 0; other < r; ++other)
                if (step.slots[other] == slot) fail(step.control, 3, 12, call, global, step.health);
            }
            // Page entries are independent. Keep row/slot checks above, and
            // distribute the table scan instead of serializing it on each row.
            constexpr bool VerifySharedPages = FixedVerifyPages && TP == 1 && Groups == FullGrid::NWG;
            const bool shared_pages = VerifySharedPages && step.block_table_stride == 0;
            for (int r = 0; r < (shared_pages ? 1 : Rows); ++r) {
              int length = step.lengths[r];
              if (shared_pages) {
                // Row validation has its own checks above. Bound this read
                // even while another work-group is reporting a bad row.
                length = 0;
#pragma unroll
                for (int i = 0; i < Rows; ++i)
                  if (step.slots[i] >= 0) length = sycl::max(length, step.lengths[i]);
              } else if (
                  step.slots[r] < 0 || !row_metadata_valid(
                                           length,
                                           step.positions[r],
                                           step.slots[r],
                                           step.block_size,
                                           step.cache_blocks,
                                           step.block_table_cols,
                                           step.rope_cache_rows)) {
                continue;
              }
              const int pages =
                  shared_pages
                      ? int(sycl::min((int64_t(length) + step.block_size - 1) / step.block_size, step.block_table_cols))
                      : (length + step.block_size - 1) / step.block_size;
              for (int b = global; b < pages; b += Groups * Local) {
                const int block = step.blocks[r * step.block_table_stride + b];
                if (block < 0 || block >= step.cache_blocks) fail(step.control, 3, 12, call, global, step.health);
              }
            }
            // QKV only uses activations and weights. Phase 0 publishes
            // validation before any WG uses rotary or KV addresses.
            if constexpr (!LocalProjection) {
              if (!grid_barrier_handoff<GroupAcquire>(item, step.control, 12, call, step.health)) return;
            }
#ifndef MINICPM5_MONO_REDUCED_GRID
            if (wg == 0 && lid < Rows * KV * 2) Flag(step.control[Epoch + 16 + lid]).store(0);
#endif
            sycl::uint4 batched_qkv_raw[BatchedQkvPreload ? BatchedProjectionChunks : 1];
            if constexpr (BatchedQkvPreload) reference_batched_projection_preload(item, weights.qkv, batched_qkv_raw);
            reference_norm<Rows, true, TP == 2>(
                item,
                step.hidden,
                step.residual,
                weights.input_norm,
                norm_data,
                norms.template get_multi_ptr<sycl::access::decorated::no>().get(),
                step.slots);
            wg_bar(item.get_group());
            {
#ifndef MINICPM5_MONO_REDUCED_GRID
              reference_projection_nk<
                  Rows,
                  H,
                  QKV,
                  H,
                  -1,
                  false,
                  BatchedQkvPreload,
                  BatchedQkvPreload,
                  Rows == 1,
                  QkvParts>(
                  item,
                  weights.qkv,
                  x,
                  H,
                  work.qkv,
                  QKV,
                  weights.qkv_scale,
                  reference_storage,
                  reduction_storage,
                  nullptr,
                  0,
                  nullptr,
                  batched_qkv_raw);
#else
              if constexpr (Matrix) {
                int offsets[Rows];
                for (int r = 0; r < Rows; ++r)
                  offsets[r] = r * H;
                for (int tile = sid; tile < QKV / 16; tile += Groups * Subgroups) {
                  const auto out = projection_nk<Rows, H>(sg, weights.qkv + size_t(tile * 16) * H, x, offsets);
                  for (int r = 0; r < Rows; ++r)
                    work.qkv[r * QKV + tile * 16 + lane] = scalar_t(out[r] * weights.qkv_scale[tile * 16 + lane]);
                }
              } else {
                for (int n = sid; n < QKV; n += Groups * Subgroups) {
                  float out[Rows];
                  projection<Rows, H>(sg, weights.qkv + size_t(n) * H, x, H, out);
                  if (lane == 0)
                    for (int r = 0; r < Rows; ++r)
                      work.qkv[r * QKV + n] = scalar_t(out[r] * weights.qkv_scale[n]);
                }
              }
#endif
              if constexpr (Rows == 1) {
                grid_signal(item, step.control, 0, call, step.health);
                // Only rotary owners need this WG-local table. Its construction
                // does not consume QKV and can overlap the global hand-off.
                if (wg * Local < (Q + KV) * (D / 2) && lid < D / 2) {
                  scalar_t cs, sn;
                  rotary_pair(step, 0, lid, cs, sn);
                  norms[lid] = float(cs);
                  norms[D / 2 + lid] = float(sn);
                }
                if (!grid_wait<(Q + KV) * (D / 2), GroupAcquire>(item, step.control, 0, call, step.health)) return;
              } else {
                if (!grid_barrier_handoff<GroupAcquire>(item, step.control, 0, call, step.health)) return;
              }

              // One thread owns both halves of a NeoX rotary pair.
              for (int pair = global; pair < Rows * (Q + KV) * (D / 2); pair += Groups * Local) {
                const int r = pair / ((Q + KV) * (D / 2));
                const int h = pair / (D / 2) % (Q + KV), d = pair % (D / 2);
                const int base = r * QKV + (h < Q ? h * 2 * D : 2 * QDim + (h - Q) * D);
                scalar_t cs, sn;
                if constexpr (Rows == 1) {
                  cs = scalar_t(norms[d]);
                  sn = scalar_t(norms[D / 2 + d]);
                } else {
                  rotary_pair(step, r, d, cs, sn);
                }
                const float a = float(work.qkv[base + d]);
                const float b = float(work.qkv[base + d + D / 2]);
                const scalar_t first = scalar_t(a * float(cs) - b * float(sn));
                const scalar_t second = scalar_t(b * float(cs) + a * float(sn));
                work.qkv[base + d] = first;
                work.qkv[base + d + D / 2] = second;
                if constexpr (InlineKV) {
                  // The K-pair owner also owns these cache elements. V is ready
                  // from phase0; no cross-WG rotary-to-cache wait is needed.
                  const int64_t slot = step.slots[r];
                  if (h >= Q && slot >= 0) {
                    const int kvh = h - Q;
                    const int64_t offset = (slot / step.block_size) * step.cache_block_stride +
                                           kvh * step.cache_head_stride +
                                           (slot % step.block_size) * step.cache_token_stride;
                    step.key_cache[offset + d] = first;
                    step.key_cache[offset + d + D / 2] = second;
                    const int value = r * QKV + 2 * QDim + KV * D + kvh * D + d;
                    step.value_cache[offset + d] = work.qkv[value];
                    step.value_cache[offset + d + D / 2] = work.qkv[value + D / 2];
                  }
                }
              }
              if constexpr (!InlineKV) {
                if (!grid_barrier_handoff<GroupAcquire>(item, step.control, 1, call, step.health)) return;
                for (int v = global; v < Rows * KV * D; v += Groups * Local) {
                  const int r = v / (KV * D), h = v / D % KV, d = v % D;
                  const int64_t slot = step.slots[r];
                  if (slot < 0) continue;
                  const int64_t offset = (slot / step.block_size) * step.cache_block_stride +
                                         h * step.cache_head_stride +
                                         (slot % step.block_size) * step.cache_token_stride;
                  step.key_cache[offset + d] = work.qkv[r * QKV + 2 * QDim + h * D + d];
                  step.value_cache[offset + d] = work.qkv[r * QKV + 2 * QDim + KV * D + h * D + d];
                }
              }
              if (!grid_barrier_handoff<GroupAcquire>(item, step.control, 2, call, step.health)) return;

#ifndef MINICPM5_MONO_REDUCED_GRID
              auto* chunk_plan =
                  reinterpret_cast<int*>(norms.template get_multi_ptr<sycl::access::decorated::no>().get());
              constexpr bool VerifyProbabilityPack = FixedVerifyPages && Groups == FullGrid::NWG;
              static_assert(!ShareVerifyKv || Rows * H * sizeof(scalar_t) >= 2 * SharedKvTileWords * sizeof(uint32_t));
              reference_attention<TP, Rows, true, FixedVerifyPages, VerifyProbabilityPack, ShareVerifyKv>(
                  item, work, step, reference_storage, chunk_plan, reinterpret_cast<uint32_t*>(norm_data));
#else
              matrix_attention<TP, Rows>(item, work, step);
#endif
              if constexpr (B1Tail) {
                // Signal attention, preload O weights, then wait for the merge.
                grid_signal(item, step.control, 3, call, step.health);
                reference_b1_output_preload(item, weights.out, b1_output_raw);
                if (!grid_wait<Groups * Local, GroupAcquire>(item, step.control, 3, call, step.health)) return;
              } else if constexpr (BatchedPrPreload) {
                // PR signal -> full O preload -> wait -> attention merge.
                grid_signal(item, step.control, 3, call, step.health);
                reference_batched_projection_preload<OutputProjectionChunks, QDim>(
                    item, weights.out, batched_output_raw);
                if (!grid_wait<Groups * Local, GroupAcquire>(item, step.control, 3, call, step.health)) return;
              } else if (!grid_barrier_handoff<GroupAcquire>(item, step.control, 3, call, step.health)) {
                return;
              }
#ifndef MINICPM5_MONO_REDUCED_GRID
              constexpr bool ParallelFixedPageMerge = VerifyProbabilityPack && TP == 1;
              reference_attention_merge<TP, Rows, true, ParallelFixedPageMerge>(
                  item, work, step, reinterpret_cast<float*>(reference_storage), chunk_plan);
#else
              for (int v = global; v < Rows * QDim; v += Groups * Local) {
                const int r = v / QDim, h = v / D % Q, d = v % D;
                float maximum = -INFINITY, denominator = 0.f, numerator = 0.f;
                for (int g = 0; g < Groups; ++g)
                  maximum =
                      sycl::max(maximum, work.attention_partial[((size_t(r) * Groups + g) * Q + h) * (D + 2) + D]);
                for (int g = 0; g < Groups; ++g) {
                  const size_t off = ((size_t(r) * Groups + g) * Q + h) * (D + 2);
                  const float p = maximum == -INFINITY ? 0.f : sycl::exp(work.attention_partial[off + D] - maximum);
                  numerator += p * work.attention_partial[off + d];
                  denominator += p * work.attention_partial[off + D + 1];
                }
                const float gate = float(work.qkv[r * QKV + h * 2 * D + D + d]);
                const scalar_t value = scalar_t(denominator > 0 ? numerator / denominator : 0.f);
                work.attention[v] = scalar_t(float(value) * float(scalar_t(1.f / (1.f + sycl::exp(-gate)))));
              }
#endif
            }
            // A separate tail consumes the attention output after the front completes.
            if constexpr (AttentionFront) return;
            // Output weights are independent of the attention merge. Load them
            // after publishing this WG, before waiting for the other producers.
            if constexpr (LocalProjection)
              grid_signal(item, step.control, 4, call, step.health);
            else if (!grid_barrier_handoff<GroupAcquire>(item, step.control, 4, call, step.health))
              return;
          }
          const auto* attention = work.attention;
          if constexpr (B1Prt) {
            reference_b1_router_preload(item, weights, b1_router_raw);
            reference_b1_shared_preload(item, weights, b1_shared_raw);
          }
#ifndef MINICPM5_MONO_REDUCED_GRID
          if constexpr (B1Tail) {
            if (!reference_b1_output_gemv(
                    item,
                    b1_output_raw,
                    attention,
                    weights.out_scale,
                    reference_storage,
                    norms.template get_multi_ptr<sycl::access::decorated::no>().get(),
                    step,
                    call))
              return;
          } else {
            if (!reference_projection_nk < Rows,
                QDim,
                H,
                QDim,
                AttentionTail ? -1 : 4,
                false,
                BatchedPrPreload,
                BatchedPrPreload > (item,
                                    weights.out,
                                    attention,
                                    QDim,
                                    step.res_out,
                                    H,
                                    weights.out_scale,
                                    reference_storage,
                                    reduction_storage,
                                    step.control,
                                    call,
                                    step.health,
                                    batched_output_raw))
              return;
          }
#else
          for (int job = sid; job < H / (Matrix ? 16 : 1); job += Groups * Subgroups) {
            const int n = Matrix ? job * 16 + lane : job;
            float out[Rows];
            if constexpr (Matrix) {
              int offsets[Rows];
              for (int r = 0; r < Rows; ++r)
                offsets[r] = r * QDim;
              const auto result =
                  projection_nk<Rows, QDim>(sg, weights.out + size_t(job * 16) * QDim, attention, offsets);
              for (int r = 0; r < Rows; ++r)
                out[r] = result[r];
            } else {
              projection<Rows, QDim>(sg, weights.out + size_t(n) * QDim, attention, QDim, out);
            }
            if (Matrix || lane == 0)
              for (int r = 0; r < Rows; ++r) {
                step.res_out[r * H + n] = scalar_t(out[r] * weights.out_scale[n]);
              }
          }
#endif
          // Pair consumers read columns produced by other work-items. The
          // reference assigns all 64 columns to this WG; fallback
          // projections scatter ownership across WGs and still require a
          // grid hand-off.
          if constexpr (LocalProjection) {
            if constexpr (B1Tail)
              wg_bar(item.get_group());
            else
              sycl::group_barrier(item.get_group());
          } else {
            if (!grid_barrier_handoff<GroupAcquire>(item, step.control, 13, call, step.health)) return;
          }
          // The reference projection assigns this WG its contiguous 64
          // columns. Each producer exchanges them directly with its peer WG.
          if (owns_pair) {
            const int r = pair_row, col = pair_col;
            const int n = r * H + col;
            float first, second;
            if constexpr (B1Tail) {
              first = norms[2 * lid];
              second = norms[2 * lid + 1];
            } else {
              first = float(step.res_out[n]);
              second = float(step.res_out[n + 1]);
            }
            if (reduce_pair<TP, Rows>(first, second, 0, r, col, call, step)) {
              const bool active = step.slots[r] >= 0;
              const float values[2] = {first, second};
#pragma unroll
              for (int j = 0; j < 2; ++j) {
                const float residual =
                    active ? float(scalar_t(
                                 float(step.hidden[n + j]) + (step.residual ? float(step.residual[n + j]) : 0.f)))
                           : 0.f;
                step.res_out[n + j] = scalar_t(float(scalar_t(values[j])) + residual);
              }
            }
          }
          if constexpr (B1Tail || LocalProjection)
            grid_signal<PairLanes>(item, step.control, 5, call, step.health);
          else
            grid_signal(item, step.control, 5, call, step.health);
#ifndef MINICPM5_MONO_REDUCED_GRID
          if constexpr (!Dense && Matrix && !B1Prt) reference_router_preload<Rows>(item, weights, router_first);
#endif
          if (!grid_wait<Groups * Local, GroupAcquire>(item, step.control, 5, call, step.health)) return;
          reference_norm<Rows, false, TP == 2>(
              item,
              step.res_out,
              nullptr,
              weights.post_norm,
              norm_data,
              norms.template get_multi_ptr<sycl::access::decorated::no>().get(),
              step.slots);
          wg_bar(item.get_group());
          for (int r = 0; r < Rows; ++r)
            for (int n = wg * 2 * PairsPerGroup + lid; n < sycl::min(H, (wg + 1) * 2 * PairsPerGroup); n += Local)
              work.normed[r * H + n] = norm_data[r * H + n];
          wg_bar(item.get_group());
          if constexpr (!Dense) {
#ifndef MINICPM5_MONO_REDUCED_GRID
            if constexpr (Matrix) {
              if constexpr (B1Prt)
                reference_b1_router_partial(item, work, x, b1_router_raw);
              else
                reference_router_partial<Rows>(item, weights, work, x, reference_storage, router_first);
            } else
#endif
            {
              for (int e = sid; e < E; e += Groups * Subgroups) {
                float logits[Rows] = {};
                for (int n = lane; n < H; n += 16) {
                  const float w = float(weights.router[e * H + n]);
#pragma unroll
                  for (int r = 0; r < Rows; ++r)
                    logits[r] += w * float(x[r * H + n]);
                }
                for (int r = 0; r < Rows; ++r) {
                  const float v = sycl::reduce_over_group(sg, logits[r], sycl::plus<float>());
                  if (lane == 0 && step.slots[r] >= 0) {
                    if (!sycl::isfinite(v) || !sycl::isfinite(weights.bias[e]))
                      fail(step.control, 4, 7, call, global, step.health);
                    work.router[r * E + e] = 1.f / (1.f + sycl::exp(-v));
                  }
                }
              }
            }
          }
          constexpr int SharedI = Dense ? DenseI : I;
          const uint8_t* shared = Dense ? weights.w13 : weights.shared13;
          const auto scale = Dense ? weights.dense13_scale : weights.shared13_scale;
#ifndef MINICPM5_MONO_REDUCED_GRID
          const auto shared_gateup = [&]() {
            reference_shared_gateup<Rows, SharedI>(
                item, shared, x, H, work.intermediate + Top * I, IS, scale, reference_storage, reduction_storage);
          };
          if constexpr (B1Prt) {
            reference_b1_shared_partial(item, work, x, b1_shared_raw);
          } else if constexpr (LocalSharedActivation) {
            if constexpr (!DelaySharedGateUp) shared_gateup();
          } else {
            reference_projection_nk<Rows, H, 2 * SharedI>(
                item, shared, x, H, work.expert_out, (Top + 1) * H, scale, reference_storage, reduction_storage);
          }
#else
          for (int job = sid; job < SharedI / (Matrix ? 16 : 1); job += Groups * Subgroups) {
            const int n = Matrix ? job * 16 + lane : job;
            float gate[Rows], up[Rows];
            if constexpr (Matrix) {
              int offsets[Rows];
              for (int r = 0; r < Rows; ++r)
                offsets[r] = r * H;
              const auto g = projection_nk<Rows, H>(sg, shared + size_t(job * 16) * H, x, offsets);
              const auto u = projection_nk<Rows, H>(sg, shared + size_t(SharedI + job * 16) * H, x, offsets);
              for (int r = 0; r < Rows; ++r) {
                gate[r] = g[r];
                up[r] = u[r];
              }
            } else {
              projection<Rows, H>(sg, shared + size_t(n) * H, x, H, gate);
              projection<Rows, H>(sg, shared + size_t(SharedI + n) * H, x, H, up);
            }
            if (Matrix || lane == 0)
              for (int r = 0; r < Rows; ++r) {
                const float g = float(scalar_t(gate[r] * scale[n])), u = float(scalar_t(up[r] * scale[SharedI + n]));
                work.intermediate[r * IS + (Dense ? 0 : Top * I) + n] = scalar_t(g / (1.f + sycl::exp(-g)) * u);
              }
          }
#endif
          if (!grid_barrier_handoff<GroupAcquire>(item, step.control, 6, call, step.health)) return;
          if constexpr (B1Prt) reference_b1_shared_finish(item, weights, work);
#ifndef MINICPM5_MONO_REDUCED_GRID
          if constexpr (!Dense && Matrix) {
            if (!reference_router_finish < Rows,
                TP == 2 && Rows == 1,
                RowRouter > (item, weights, work, step, call, reinterpret_cast<float*>(reference_storage)))
              return;
          }
#endif
#ifndef MINICPM5_MONO_REDUCED_GRID
          if constexpr (!LocalSharedActivation) {
            for (int v = global; v < Rows * SharedI; v += Groups * Local) {
              const int r = v / SharedI, n = v % SharedI;
              const float g = float(work.expert_out[r * (Top + 1) * H + n]);
              const float u = float(work.expert_out[r * (Top + 1) * H + SharedI + n]);
              work.intermediate[r * IS + (Dense ? 0 : Top * I) + n] = scalar_t(g / (1.f + sycl::exp(-g)) * u);
            }
            if (!grid_barrier_handoff<GroupAcquire>(item, step.control, 14, call, step.health)) return;
          }
#endif
          if constexpr (!Dense) {
            bool selection_ok = true;
#ifndef MINICPM5_MONO_REDUCED_GRID
            auto* local_selected = selected.template get_multi_ptr<sycl::access::decorated::no>().get();
            auto* local_routing = norms.template get_multi_ptr<sycl::access::decorated::no>().get();
            static_assert(NormWords >= Rows * Top);
#endif
#ifndef MINICPM5_MONO_REDUCED_GRID
            if constexpr (RowRouter) {
              static_assert(TemporaryWords >= Rows * E + 4 * RouterSortSize);
              if (wg < Rows)
                reference_router_select_row(
                    item,
                    weights,
                    work,
                    step,
                    call,
                    reinterpret_cast<float*>(reference_storage) + wg * E,
                    reinterpret_cast<uint64_t*>(reference_storage + Rows * E));
            } else
#endif
                if ((LocalSelection || wg == 0) && sg.get_group_linear_id() < Rows) {
              const int r = sg.get_group_linear_id();
              if (step.slots[r] < 0) {
                if (lane < Top) {
#ifndef MINICPM5_MONO_REDUCED_GRID
                  if constexpr (LocalSelection) {
                    local_selected[r * Top + lane] = lane;
                    local_routing[r * Top + lane] = 0.f;
                  }
#endif
                  if (wg == 0) {
                    work.experts[r * Top + lane] = lane;
                    work.routing[r * Top + lane] = 0.f;
                  }
                }
              } else {
                const float* scores = work.router;
#ifndef MINICPM5_MONO_REDUCED_GRID
                if constexpr (Matrix) scores = reinterpret_cast<const float*>(reference_storage);
#endif
                float selection[10];
#pragma unroll
                for (int j = 0; j < 10; ++j)
                  selection[j] = scores[r * E + lane * 10 + j] + weights.bias[lane * 10 + j];
                float total = 0.f;
                for (int k = 0; k < Top; ++k) {
                  float best = -INFINITY;
                  int index = E;
#pragma unroll
                  for (int j = 0; j < 10; ++j)
                    if (selection[j] > best) {
                      best = selection[j];
                      index = lane * 10 + j;
                    }
                  const float value = sycl::reduce_over_group(sg, best, sycl::maximum<float>());
                  const int chosen = sycl::reduce_over_group(sg, best == value ? index : E, sycl::minimum<int>());
                  if (chosen >= E) {
                    fail(step.control, 4, 7, call, global, step.health);
                    selection_ok = false;
                    break;
                  }
#pragma unroll
                  for (int j = 0; j < 10; ++j)
                    if (lane * 10 + j == chosen) selection[j] = -INFINITY;
                  const float unbiased = scores[r * E + chosen];
                  total += unbiased;
                  if (lane == 0) {
#ifndef MINICPM5_MONO_REDUCED_GRID
                    if constexpr (LocalSelection && !RowRouter) {
                      local_selected[r * Top + k] = chosen;
                      local_routing[r * Top + k] = unbiased;
                    } else
#endif
                    {
                      work.experts[r * Top + k] = chosen;
                      work.routing[r * Top + k] = unbiased;
                    }
                  }
                }
                if (!(total > 0.f) || !sycl::isfinite(total)) {
                  selection_ok = false;
                  fail(step.control, 4, 7, call, global, step.health);
                }
                if (lane == 0 && total > 0.f)
                  for (int k = 0; k < Top; ++k) {
#ifndef MINICPM5_MONO_REDUCED_GRID
                    if constexpr (LocalSelection && !RowRouter) {
                      local_routing[r * Top + k] *= 3.66f / total;
                      if (wg == 0) {
                        work.experts[r * Top + k] = local_selected[r * Top + k];
                        work.routing[r * Top + k] = local_routing[r * Top + k];
                      }
                    } else
#endif
                      work.routing[r * Top + k] *= 3.66f / total;
                  }
              }
            }
            if constexpr (LocalSelection && !RowRouter) {
              if (!sycl::all_of_group(item.get_group(), selection_ok)) return;
#ifndef MINICPM5_MONO_REDUCED_GRID
            } else if constexpr (DelaySharedGateUp) {
              static_assert(LocalSharedActivation && GroupAcquire);
              // Routing and shared activation have independent outputs.
              // Publish Top16 first so other WGs can start expert gate/up.
              // Phase 9 publishes both activation paths before down.
              grid_signal(item, step.control, 7, call, step.health);
              shared_gateup();
              if (!grid_wait<Groups * Local, true>(item, step.control, 7, call, step.health)) return;
#endif
            } else {
              if (!grid_barrier_handoff<GroupAcquire>(item, step.control, 7, call, step.health)) return;
            }
#ifndef MINICPM5_MONO_REDUCED_GRID
            if constexpr (RowRouter) {
              if (lid < Rows * Top) {
                local_selected[lid] = work.experts[lid];
                local_routing[lid] = work.routing[lid];
              }
              wg_bar(item.get_group());
            }
            const auto local_experts = union_experts.template get_multi_ptr<sycl::access::decorated::no>().get();
            const auto local_choices = union_choices.template get_multi_ptr<sycl::access::decorated::no>().get();
            const auto local_count = union_count.template get_multi_ptr<sycl::access::decorated::no>().get();
            constexpr bool IndexExperts = WideRows || DistributedRouter;
            if constexpr (SingleRowRouter || (TP == 2 && Rows == 1 && Groups == FullGrid::NWG)) {
              // The selected experts already form the complete union.
              if (lid < Top) {
                local_experts[lid] = local_selected[lid];
                local_choices[lid] = lid;
              }
              if (lid == 0) local_count[0] = Top;
              wg_bar(item.get_group());
            } else if constexpr (IndexExperts) {
              static_assert(TemporaryWords >= Rows * E + E / 16);
              // Ordinary selection reads router scores from this SLM.
              if constexpr (!RowRouter) wg_bar(item.get_group());
              reference_expert_union_indexed<Rows>(
                  item,
                  local_selected,
                  local_experts,
                  local_choices,
                  local_count,
                  reinterpret_cast<int*>(reference_storage));
            } else {
              reference_expert_union<Rows>(item, local_selected, local_experts, local_choices, local_count);
            }
            if constexpr (WideMoeGateUp<TP, Rows>) {
              static_assert(TemporaryWords >= Subgroups * Rows * WideMoeGateUpColumns);
              reference_moe_gateup_wide<TP, Rows>(
                  item,
                  weights,
                  work,
                  work.normed,
                  reinterpret_cast<uint32_t*>(reduction_storage),
                  reinterpret_cast<float*>(reference_storage),
                  local_experts,
                  local_choices,
                  local_count[0]);
            } else {
              reference_moe_gateup<TP, Rows>(
                  item,
                  weights,
                  work,
                  Rows <= 2 ? reinterpret_cast<uint32_t*>(reduction_storage) : reference_storage,
                  Rows <= 2 ? reinterpret_cast<float*>(reference_storage) : reduction_storage,
                  local_experts,
                  local_choices,
                  local_count[0]);
            }
            grid_signal(item, step.control, 9, call, step.health);
            if (!reference_moe_down<TP, Rows, CompactExperts>(
                    item,
                    weights,
                    work,
                    local_routing,
                    local_experts,
                    local_choices,
                    local_count[0],
                    reinterpret_cast<scalar_t*>(reduction_storage),
                    routed,
                    reinterpret_cast<float*>(reference_storage),
                    step,
                    call))
              return;
#else
            if constexpr (Matrix) {
              const int expert_jobs = Rows * Top;
              // Deal the union of all rows' experts once. Results retain
              // per-expert BF16 rounding before routing weights are applied.
              for (int job = sid; job < expert_jobs * (I / 16) * KParts; job += Groups * Subgroups) {
                const int part = job % KParts;
                const int tile = job / KParts % (I / 16);
                const int position = job / (KParts * (I / 16));
                if (!first_expert(work.experts, position)) continue;
                const int expert = work.experts[position];
                int offsets[Rows];
                for (int r = 0; r < Rows; ++r)
                  offsets[r] = r * H;
                const auto* weight = weights.w13 + size_t(expert) * H * 2 * I;
                const auto gate = projection_layout_b<Rows, H, 2 * I>(
                    sg, weight, tile * 16, work.normed, offsets, part * (H / KParts), (part + 1) * (H / KParts));
                const auto up = projection_layout_b<Rows, H, 2 * I>(
                    sg, weight, I + tile * 16, work.normed, offsets, part * (H / KParts), (part + 1) * (H / KParts));
                for (int r = 0; r < Rows; ++r) {
                  const int chosen = expert_choice(work.experts, r, expert);
                  if (chosen < 0) continue;
                  const size_t base = ((size_t(r) * Top + chosen) * (2 * I) + tile * 16 + lane) * KParts + part;
                  work.gate_up_partial[base] = gate[r];
                  work.gate_up_partial[base + size_t(I) * KParts] = up[r];
                }
              }
            } else {
              // K partitions load adjacent expert output columns on each lane.
              for (int job = sid; job < Top * (I / 64) * KParts; job += Groups * Subgroups) {
                const int part = job % KParts, tile = job / KParts % (I / 64);
                const int chosen = job / (KParts * (I / 64));
                const int col = tile * 64 + lane * 4;
                for (int r = 0; r < Rows; ++r) {
                  const int expert = work.experts[r * Top + chosen];
                  float gate[4] = {}, up[4] = {};
                  for (int n = part * (H / KParts); n < (part + 1) * (H / KParts); ++n) {
                    const size_t base = (size_t(expert) * H + n) * (2 * I) + col;
                    const float value = float(work.normed[r * H + n]);
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                      gate[j] += fp8(weights.w13[base + j]) * value;
                      up[j] += fp8(weights.w13[base + I + j]) * value;
                    }
                  }
#pragma unroll
                  for (int j = 0; j < 4; ++j) {
                    const size_t base = ((size_t(r) * Top + chosen) * (2 * I) + col + j) * KParts + part;
                    work.gate_up_partial[base] = gate[j];
                    work.gate_up_partial[base + size_t(I) * KParts] = up[j];
                  }
                }
              }
            }
            if (!grid_barrier_handoff<GroupAcquire>(item, step.control, 8, call, step.health)) return;
            for (int v = global; v < Rows * Top * I; v += Groups * Local) {
              const int r = v / (Top * I), k = v / I % Top, n = v % I;
              const size_t base = ((size_t(r) * Top + k) * (2 * I) + n) * KParts;
              float g = 0.f, u = 0.f;
              for (int part = 0; part < KParts; ++part) {
                g += work.gate_up_partial[base + part];
                u += work.gate_up_partial[base + size_t(I) * KParts + part];
              }
              const float sc = weights.w13_scale[work.experts[r * Top + k]];
              g = float(scalar_t(g * sc));
              u = float(scalar_t(u * sc));
              work.intermediate[r * IS + k * I + n] = scalar_t(g / (1.f + sycl::exp(-g)) * u);
            }
            if (!grid_barrier_handoff<GroupAcquire>(item, step.control, 9, call, step.health)) return;
            if constexpr (Matrix) {
              const int expert_jobs = Rows * Top;
              for (int job = sid; job < expert_jobs * (H / 16); job += Groups * Subgroups) {
                const int position = job / (H / 16);
                const int column = job % (H / 16) * 16;
                if (!first_expert(work.experts, position)) continue;
                const int expert = work.experts[position];
                int offsets[Rows], choices[Rows];
                for (int r = 0; r < Rows; ++r) {
                  choices[r] = expert_choice(work.experts, r, expert);
                  offsets[r] = choices[r] < 0 ? -1 : r * IS + choices[r] * I;
                }
                const auto result = projection_layout_b<Rows, I, H>(
                    sg, weights.w2 + size_t(expert) * I * H, column, work.intermediate, offsets);
                for (int r = 0; r < Rows; ++r)
                  if (choices[r] >= 0)
                    work.expert_out[(r * (Top + 1) + choices[r]) * H + column + lane] =
                        scalar_t(result[r] * weights.w2_scale[expert]);
              }
            } else {
              for (int job = sid; job < Top * (H / 64); job += Groups * Subgroups) {
                const int k = job / (H / 64), col = job % (H / 64) * 64 + lane * 4;
                for (int r = 0; r < Rows; ++r) {
                  const int expert = work.experts[r * Top + k];
                  float result[4] = {};
                  for (int n = 0; n < I; ++n) {
                    const size_t off = (size_t(expert) * I + n) * H + col;
                    const float value = float(work.intermediate[r * IS + k * I + n]);
#pragma unroll
                    for (int j = 0; j < 4; ++j)
                      result[j] += fp8(weights.w2[off + j]) * value;
                  }
#pragma unroll
                  for (int j = 0; j < 4; ++j)
                    work.expert_out[(r * (Top + 1) + k) * H + col + j] = scalar_t(result[j] * weights.w2_scale[expert]);
                }
              }
            }
#endif
          }
          const uint8_t* down = Dense ? weights.w2 : weights.shared2;
          const auto down_scale = Dense ? weights.dense2_scale : weights.shared2_scale;
#ifndef MINICPM5_MONO_REDUCED_GRID
          reference_projection_nk<Rows, SharedI, H, QDim>(
              item,
              down,
              work.intermediate + (Dense ? 0 : Top * I),
              IS,
              work.expert_out + Top * H,
              (Top + 1) * H,
              down_scale,
              reference_storage,
              reduction_storage);
#else
          for (int job = sid; job < H / (Matrix ? 16 : 1); job += Groups * Subgroups) {
            const int n = Matrix ? job * 16 + lane : job;
            float out[Rows];
            if constexpr (Matrix) {
              int offsets[Rows];
              for (int r = 0; r < Rows; ++r)
                offsets[r] = r * IS + (Dense ? 0 : Top * I);
              const auto result =
                  projection_nk<Rows, SharedI>(sg, down + size_t(job * 16) * SharedI, work.intermediate, offsets);
              for (int r = 0; r < Rows; ++r)
                out[r] = result[r];
            } else {
              projection<Rows, SharedI>(
                  sg, down + size_t(n) * SharedI, work.intermediate + (Dense ? 0 : Top * I), IS, out);
            }
            if (Matrix || lane == 0)
              for (int r = 0; r < Rows; ++r)
                work.expert_out[(r * (Top + 1) + Top) * H + n] = scalar_t(out[r] * down_scale[n]);
          }
#endif
          if constexpr (LocalDown) {
            // All expert and shared down results for these 64 columns were
            // produced by this WG. Only its own work-items need visibility.
            sycl::group_barrier(item.get_group());
          } else {
            if (!grid_barrier_handoff<GroupAcquire>(item, step.control, 10, call, step.health)) return;
          }
          const int r = pair_row, col = pair_col;
          float values[2]{};
          if (owns_pair && step.slots[r] >= 0) {
#pragma unroll
            for (int j = 0; j < 2; ++j) {
              float local = float(work.expert_out[(r * (Top + 1) + Top) * H + col + j]);
              if constexpr (!Dense) {
#ifndef MINICPM5_MONO_REDUCED_GRID
                if constexpr (Matrix) {
                  local = float(scalar_t(routed[j] + local));
                } else
#endif
                {
                  float sum = 0.f;
                  for (int k = 0; k < Top; ++k)
                    sum += work.routing[r * Top + k] * float(work.expert_out[(r * (Top + 1) + k) * H + col + j]);
                  local = float(scalar_t(float(scalar_t(sum)) + local));
                }
              }
              values[j] = local;
            }
          }
          bool reduced = true;
          if (owns_pair) {
            reduced = reduce_pair<TP, Rows>(values[0], values[1], 1, r, col, call, step);
          }
          if (owns_pair && reduced) {
            step.output[r * H + col] = scalar_t(values[0]);
            step.output[r * H + col + 1] = scalar_t(values[1]);
          }
          finish_launch(item, step, call);
        });
  });
}

}  // namespace sgl_kernel::minicpm5::xe20::MINICPM5_MONO_NAMESPACE
