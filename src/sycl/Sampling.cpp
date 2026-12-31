#include "comm/Sampling.h"

#include <ATen/ATen.h>
#include <ATen/xpu/XPUGeneratorImpl.h>
#include <c10/core/DeviceGuard.h>
#include <c10/xpu/XPUStream.h>
#include <torch/all.h>

#include <cstdint>
#include <limits>
#include <optional>
#include <sycl/sycl.hpp>

#include "SGLKernelPerf.h"
#include "SYCLHelpers.h"
#include "Utils.h"
#include "VecUtils.h"
#include "comm/Random.h"
#include "sgl_kernel/aligned_vec.h"
#include "sgl_kernel_export.h"

/* [NB]: Sampling & Renorm operators (1 WG=1024 / 32 SG=32 per row).
 *
 * 1. top_k_top_p_sampling_from_probs:
 *    probs [B, V] -> output [B]; joint rejection sampling, aligned_vec<float, VEC_SIZE>.
 * 2. min_p_sampling_from_probs:
 *    probs [B, V] -> output [B]; max-scaled pivot rejection sampling, aligned_vec<float, VEC_SIZE>.
 * 3. top_p_renorm_probs:
 *    probs [B, V] -> renorm_probs [B, V]; 4-round 8-bit radix histogram select, aligned_vec<float, VEC_SIZE>.
 * 4. top_k_renorm_probs:
 *    probs [B, V] (fp32/fp16/bf16) -> renorm_probs [B, V]; radix select + 16B aligned_vec<scalar_t,
 *    16/sizeof(scalar_t)>.
 *
 * SLM bank-conflict avoidance (renorm histograms, 32 KiB exact / 32 banks x 4B):
 * - XOR-swizzle per-SG bins as `bucket ^ (sg_id & 31)` (inverse `bin ^ (s & 31)` on reduce) to spread cross-SG hits
 *   across banks without adding padding that would cross the 4 KiB SLM allocation granule.
 * - Round 0 merges lanes in-SG (`reduce_over_group` / `group_ballot` + `popcount`) and writes its exclusive slice
 *   with plain `+=` instead of per-element SLM atomics.
 */

#if defined(CUTLASS_SYCL_PROFILING_ENABLED)
#define SAMPLING_PERF_SCOPE(name, queue, in_t, out_t, flops_expr)                             \
  SGL_KERNEL_PERF_SCOPE(                                                                      \
      name,                                                                                   \
      queue,                                                                                  \
      static_cast<double>((in_t).numel()) * static_cast<double>((in_t).element_size()) +      \
          static_cast<double>((out_t).numel()) * static_cast<double>((out_t).element_size()), \
      (flops_expr))
#else
#define SAMPLING_PERF_SCOPE(name, queue, in_t, out_t, flops_expr) (void)0
#endif

namespace {

constexpr uint32_t kSamplingWgSize = 1024;
constexpr uint32_t kSamplingSubGroupSize = 32;
constexpr int kTopKTopPMaxRounds = 32;

//----------------- joint top-k / top-p rejection sampling --------------------//
// One work-group processes one request row.

template <uint32_t VEC_SIZE, bool DETERMINISTIC>
struct TopKTopPSamplingKernel : public __SYCL_KER_CONFIG_CONVENTION__ {
  static constexpr uint32_t kWgSize = kSamplingWgSize;
  static constexpr uint32_t kNumWarps = kWgSize / kSamplingSubGroupSize;
  static constexpr int kMaxRounds = kTopKTopPMaxRounds;

  const float* probs;
  int32_t* output;
  const int64_t* maybe_indices;
  const int32_t* maybe_top_k_arr;
  const float* maybe_top_p_arr;
  int top_k_val;
  float top_p_val;
  int batch_size;
  int vocab_size;
  uint64_t philox_seed;
  uint64_t philox_offset;

  sycl::local_accessor<float, 1> smem_prefix_sum_;

  void sycl_ker_config_convention(sycl::handler& cgh) {
    smem_prefix_sum_ = sycl::local_accessor<float, 1>(sycl::range<1>(kNumWarps), cgh);
  }

  TopKTopPSamplingKernel(
      const float* probs,
      int32_t* output,
      const int64_t* maybe_indices,
      const int32_t* maybe_top_k_arr,
      const float* maybe_top_p_arr,
      int top_k_val,
      float top_p_val,
      int batch_size,
      int vocab_size,
      uint64_t philox_seed,
      uint64_t philox_offset)
      : probs(probs),
        output(output),
        maybe_indices(maybe_indices),
        maybe_top_k_arr(maybe_top_k_arr),
        maybe_top_p_arr(maybe_top_p_arr),
        top_k_val(top_k_val),
        top_p_val(top_p_val),
        batch_size(batch_size),
        vocab_size(vocab_size),
        philox_seed(philox_seed),
        philox_offset(philox_offset) {}

  [[sycl::reqd_sub_group_size(kSamplingSubGroupSize)]]
  void operator()(sycl::nd_item<1> item) const {
    auto grp = item.get_group();
    const uint32_t bx = item.get_group(0);
    if (bx >= static_cast<uint32_t>(batch_size)) return;

    const uint32_t tx = item.get_local_id(0);
    const uint32_t d = static_cast<uint32_t>(vocab_size);
    const int32_t d_int = static_cast<int32_t>(d);
    const uint32_t row_idx = (maybe_indices != nullptr) ? static_cast<uint32_t>(maybe_indices[bx]) : bx;
    const int64_t row_offset = static_cast<int64_t>(row_idx) * static_cast<int64_t>(d);

    const int k = (maybe_top_k_arr != nullptr) ? static_cast<int>(maybe_top_k_arr[bx]) : top_k_val;
    const float p = (maybe_top_p_arr != nullptr) ? maybe_top_p_arr[bx] : top_p_val;

    const uint32_t num_chunks = div_up(d, kWgSize * VEC_SIZE);
    using vec_in = aligned_vec<float, VEC_SIZE>;

    float low = 0.0f, high = 1.0f;
    float q = 1.0f;
    int32_t result_id = 0;

    for (int round = 0; round < kMaxRounds; ++round) {
      int32_t sampled_id = d_int;
      int32_t last_valid = -1;

      const float u = sgl::random::philox_uniform(philox_seed, philox_offset, bx, static_cast<uint32_t>(round)) * q;

      auto pred = [low](float x) { return x > low; };
      float aggregate = 0.0f;
      for (uint32_t i = 0; i < num_chunks; ++i) {
        vec_in v{};
        const uint32_t col = (i * kWgSize + tx) * VEC_SIZE;
        if (col < d) {
          v = vec_in::load(probs + row_offset + col);
        }
        sgl::sampling::device_sampling_from_prob<float, VEC_SIZE, kWgSize, DETERMINISTIC>(
            item, grp, tx, i, d, pred, u, v, aggregate, sampled_id, last_valid, smem_prefix_sum_);
        if (aggregate > u) break;
      }

      if (sampled_id == d_int) {
        sampled_id = last_valid;
        if (last_valid == -1) {
          if (tx == 0) output[bx] = 0;
          return;
        }
      }
      result_id = sampled_id;

      const float pivot_0 = probs[row_offset + sampled_id];
      const float pivot_1 = (pivot_0 + high) * 0.5f;

      float tsum0 = 0.0f, tsum1 = 0.0f;
      int tcnt0 = 0, tcnt1 = 0;
      for (uint32_t i = 0; i < num_chunks; ++i) {
        const uint32_t col_base = (i * kWgSize + tx) * VEC_SIZE;
        vec_in v{};
        if (col_base < d) {
          v = vec_in::load(probs + row_offset + col_base);
        }
#pragma unroll
        for (uint32_t j = 0; j < VEC_SIZE; ++j) {
          if (col_base + j < d) {
            const float x = v[j];
            if (x > pivot_0) {
              tsum0 += x;
              ++tcnt0;
            }
            if (x > pivot_1) {
              tsum1 += x;
              ++tcnt1;
            }
          }
        }
      }
      const float sum0 = sycl::reduce_over_group(grp, tsum0, sycl::plus<float>());
      const float sum1 = sycl::reduce_over_group(grp, tsum1, sycl::plus<float>());
      const int cnt0 = sycl::reduce_over_group(grp, tcnt0, sycl::plus<int>());
      const int cnt1 = sycl::reduce_over_group(grp, tcnt1, sycl::plus<int>());

      if (cnt0 < k && sum0 < p) {
        break;
      } else if (cnt1 < k && sum1 < p) {
        low = pivot_0;
        high = pivot_1;
        q = sum0;
      } else {
        low = pivot_1;
        q = sum1;
      }

      if (!(low < high)) break;
    }

    if (tx == 0) output[bx] = result_id;
  }
};

//----------------- min-p rejection sampling --------------------//
// One work-group processes one request row.

template <typename scalar_t, uint32_t VEC_SIZE, bool DETERMINISTIC>
struct MinPSamplingKernel : public __SYCL_KER_CONFIG_CONVENTION__ {
  static constexpr uint32_t kWgSize = kSamplingWgSize;
  static constexpr uint32_t kNumWarps = kWgSize / kSamplingSubGroupSize;

  const scalar_t* probs;
  int32_t* output;
  const int64_t* maybe_indices;
  const float* maybe_min_p_arr;
  float min_p_val;
  int batch_size;
  int vocab_size;
  uint64_t philox_seed;
  uint64_t philox_offset;

  sycl::local_accessor<float, 1> smem_prefix_sum_;

  void sycl_ker_config_convention(sycl::handler& cgh) {
    smem_prefix_sum_ = sycl::local_accessor<float, 1>(sycl::range<1>(kNumWarps), cgh);
  }

  MinPSamplingKernel(
      const scalar_t* probs,
      int32_t* output,
      const int64_t* maybe_indices,
      const float* maybe_min_p_arr,
      float min_p_val,
      int batch_size,
      int vocab_size,
      uint64_t philox_seed,
      uint64_t philox_offset)
      : probs(probs),
        output(output),
        maybe_indices(maybe_indices),
        maybe_min_p_arr(maybe_min_p_arr),
        min_p_val(min_p_val),
        batch_size(batch_size),
        vocab_size(vocab_size),
        philox_seed(philox_seed),
        philox_offset(philox_offset) {}

  [[sycl::reqd_sub_group_size(kSamplingSubGroupSize)]]
  void operator()(sycl::nd_item<1> item) const {
    auto grp = item.get_group();
    const uint32_t bx = item.get_group(0);
    if (bx >= static_cast<uint32_t>(batch_size)) return;

    const uint32_t tx = item.get_local_id(0);
    const uint32_t d = static_cast<uint32_t>(vocab_size);
    const uint32_t row_idx = (maybe_indices != nullptr) ? static_cast<uint32_t>(maybe_indices[bx]) : bx;

    const float p = (maybe_min_p_arr != nullptr) ? maybe_min_p_arr[bx] : min_p_val;

    const float max_val = sgl::sampling::get_max_value<scalar_t, VEC_SIZE, kWgSize>(grp, probs, row_idx, tx, d);
    const float pivot = p * max_val;

    const int64_t row_offset = static_cast<int64_t>(row_idx) * static_cast<int64_t>(d);
    using vec_in = aligned_vec<scalar_t, VEC_SIZE>;
    float threadlocal_aggregate_gt_pivot = 0.0f;
#pragma unroll
    for (uint32_t i = 0; i < div_up(d, kWgSize * VEC_SIZE); ++i) {
      vec_in v{};
      const uint32_t col = (i * kWgSize + tx) * VEC_SIZE;
      if (col < d) {
        v = vec_in::load(probs + row_offset + col);
      }
#pragma unroll
      for (uint32_t j = 0; j < VEC_SIZE; ++j) {
        const float x = static_cast<float>(v[j]);
        threadlocal_aggregate_gt_pivot += sycl::select(0.0f, x, x >= pivot);
      }
    }

    const float aggregate_gt_pivot = sycl::reduce_over_group(grp, threadlocal_aggregate_gt_pivot, sycl::plus<float>());

    int32_t sampled_id = static_cast<int32_t>(d);
    int32_t last_valid_id = -1;

    const float u = sgl::random::philox_uniform(philox_seed, philox_offset, bx, /*round=*/0) * aggregate_gt_pivot;

    float aggregate = 0.0f;
#pragma unroll
    for (uint32_t i = 0; i < div_up(d, kWgSize * VEC_SIZE); ++i) {
      vec_in v{};
      const uint32_t col = (i * kWgSize + tx) * VEC_SIZE;
      if (col < d) {
        v = vec_in::load(probs + row_offset + col);
      }
      auto pred = [pivot](float x) { return x >= pivot; };
      sgl::sampling::device_sampling_from_prob<scalar_t, VEC_SIZE, kWgSize, DETERMINISTIC>(
          item, grp, tx, i, d, pred, u, v, aggregate, sampled_id, last_valid_id, smem_prefix_sum_);
      if (aggregate > u) {
        break;
      }
    }

    if (tx == 0) {
      if (sampled_id == static_cast<int32_t>(d)) {
        sampled_id = last_valid_id;
      }
      output[bx] = (sampled_id == -1) ? 0 : sampled_id;
    }
  }
};

//----------------- radix traits for bit-pattern transformation --------------------//

template <typename T>
struct RadixTraits;

template <>
struct RadixTraits<float> {
  using scalar_t = float;
  using OrderedType = uint32_t;
  static constexpr uint32_t kRadixBits = 8;
  static constexpr uint32_t kRadix = 1u << kRadixBits;
  static constexpr uint32_t kNumRounds = 4;

  static inline OrderedType to_ordered(float val) {
    const uint32_t bits = sycl::bit_cast<uint32_t>(val);
    return (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
  }

  static inline float from_ordered(OrderedType ordered) {
    const uint32_t bits = (ordered & 0x80000000u) ? (ordered ^ 0x80000000u) : ~ordered;
    return sycl::bit_cast<float>(bits);
  }
};

template <>
struct RadixTraits<sycl::half> {
  using scalar_t = sycl::half;
  using OrderedType = uint16_t;
  static constexpr uint32_t kRadixBits = 8;
  static constexpr uint32_t kRadix = 256;
  static constexpr uint32_t kNumRounds = 2;

  static inline OrderedType to_ordered(sycl::half val) {
    const uint16_t bits = sycl::bit_cast<uint16_t>(val);
    return (bits & 0x8000u) ? ~bits : (bits ^ 0x8000u);
  }

  static inline sycl::half from_ordered(OrderedType ordered) {
    const uint16_t bits = (ordered & 0x8000u) ? (ordered ^ 0x8000u) : ~ordered;
    return sycl::bit_cast<sycl::half>(bits);
  }
};

template <>
struct RadixTraits<sycl::ext::oneapi::bfloat16> {
  using scalar_t = sycl::ext::oneapi::bfloat16;
  using OrderedType = uint16_t;
  static constexpr uint32_t kRadixBits = 8;
  static constexpr uint32_t kRadix = 256;
  static constexpr uint32_t kNumRounds = 2;

  static inline OrderedType to_ordered(sycl::ext::oneapi::bfloat16 val) {
    const uint16_t bits = sycl::bit_cast<uint16_t>(val);
    return (bits & 0x8000u) ? ~bits : (bits ^ 0x8000u);
  }

  static inline sycl::ext::oneapi::bfloat16 from_ordered(OrderedType ordered) {
    const uint16_t bits = (ordered & 0x8000u) ? (ordered ^ 0x8000u) : ~ordered;
    return sycl::bit_cast<sycl::ext::oneapi::bfloat16>(bits);
  }
};

//----------------- top-p renorm radix-select kernel --------------------//
// One work-group processes one row.

template <uint32_t kVecSize>
struct TopPRenormProbsRadixWG : public __SYCL_KER_CONFIG_CONVENTION__ {
  using Traits = RadixTraits<float>;
  using Vec = aligned_vec<float, kVecSize>;
  static constexpr uint32_t kWgSize = kSamplingWgSize;
  static constexpr uint32_t kRadixBits = Traits::kRadixBits;
  static constexpr uint32_t kRadix = Traits::kRadix;
  static constexpr uint32_t kNumRounds = Traits::kNumRounds;
  static constexpr uint32_t kSubGroupSize = kSamplingSubGroupSize;
  static constexpr uint32_t kNumHistCopies = kWgSize / kSubGroupSize;
  static constexpr uint32_t kHistElems = kNumHistCopies * kRadix;
  static_assert(kNumHistCopies == kSubGroupSize && kSubGroupSize == 32);

  const float* probs;
  float* renorm_probs;
  const float* maybe_top_p_arr;
  float top_p_val;
  int batch_size;
  int vocab_size;

  sycl::local_accessor<float, 1> sg_hist_;
  sycl::local_accessor<uint32_t, 1> prefix_;
  sycl::local_accessor<float, 1> mass_excl_;
  sycl::local_accessor<float, 1> mass_incl_;

  void sycl_ker_config_convention(sycl::handler& cgh) {
    sg_hist_ = sycl::local_accessor<float, 1>(sycl::range<1>(kHistElems), cgh);
    prefix_ = sycl::local_accessor<uint32_t, 1>(sycl::range<1>(1), cgh);
    mass_excl_ = sycl::local_accessor<float, 1>(sycl::range<1>(1), cgh);
    mass_incl_ = sycl::local_accessor<float, 1>(sycl::range<1>(1), cgh);
  }

  TopPRenormProbsRadixWG(
      const float* probs,
      float* renorm_probs,
      const float* maybe_top_p_arr,
      float top_p_val,
      int batch_size,
      int vocab_size)
      : probs(probs),
        renorm_probs(renorm_probs),
        maybe_top_p_arr(maybe_top_p_arr),
        top_p_val(top_p_val),
        batch_size(batch_size),
        vocab_size(vocab_size) {}

  [[sycl::reqd_sub_group_size(kSubGroupSize)]]
  void operator()(sycl::nd_item<1> item) const {
    auto grp = item.get_group();
    const uint32_t row_idx = item.get_group(0);
    if (row_idx >= static_cast<uint32_t>(batch_size)) return;

    const uint32_t tid = item.get_local_id(0);
    const uint32_t vocab_u32 = static_cast<uint32_t>(vocab_size);
    const int64_t row_offset = static_cast<int64_t>(row_idx) * static_cast<int64_t>(vocab_u32);
    const uint32_t num_vec_elems = vocab_u32 / kVecSize;
    const uint32_t vec_tail_start = num_vec_elems * kVecSize;

    const float p = maybe_top_p_arr ? maybe_top_p_arr[row_idx] : top_p_val;

    if (p >= 1.0f) {
      float thread_sum = 0.0f;
#pragma unroll 2
      for (uint32_t i = tid; i < num_vec_elems; i += kWgSize) {
        const Vec v = Vec::load(probs + row_offset + i * kVecSize);
#pragma unroll
        for (uint32_t j = 0; j < kVecSize; ++j) {
          thread_sum += v[j];
        }
      }
      for (uint32_t col = vec_tail_start + tid; col < vocab_u32; col += kWgSize) {
        thread_sum += probs[row_offset + col];
      }

      const float row_sum = sycl::reduce_over_group(grp, thread_sum, sycl::plus<float>());
      const float normalizer = (row_sum <= 1e-8f) ? 1.0f : sycl::native::recip(row_sum);
      write_scaled(
          tid,
          row_offset,
          vocab_u32,
          num_vec_elems,
          vec_tail_start,
          -std::numeric_limits<float>::infinity(),
          normalizer);
      return;
    }

    sycl::sub_group sg = item.get_sub_group();
    const uint32_t sg_id = sg.get_group_id()[0];
    const uint32_t hist_copy = sg_id % kNumHistCopies;
    const uint32_t hist_base = hist_copy * kRadix;
    const uint32_t swizzle_mask = hist_copy & 31u;

    if (tid == 0) {
      prefix_[0] = 0u;
      mass_excl_[0] = 0.0f;
      mass_incl_[0] = 1.0f;
    }
    sycl::group_barrier(item.get_group());

    for (uint32_t round = 0; round < kNumRounds; ++round) {
      const uint32_t cur_prefix = prefix_[0];
      const float mass_above = mass_excl_[0];
      const uint32_t shift = 32u - (round + 1u) * kRadixBits;
      const uint32_t prefix_mask = (round == 0u) ? 0u : (~0u << (32u - round * kRadixBits));

      for (uint32_t i = tid; i < kHistElems; i += kWgSize) {
        sg_hist_[i] = 0.0f;
      }
      sycl::group_barrier(item.get_group());

      if (round == 0u) {
        histogram_pass<true>(
            sg,
            tid,
            row_offset,
            vocab_u32,
            num_vec_elems,
            vec_tail_start,
            cur_prefix,
            prefix_mask,
            shift,
            hist_base,
            swizzle_mask);
      } else {
        histogram_pass<false>(
            sg,
            tid,
            row_offset,
            vocab_u32,
            num_vec_elems,
            vec_tail_start,
            cur_prefix,
            prefix_mask,
            shift,
            hist_base,
            swizzle_mask);
      }
      sycl::group_barrier(item.get_group());

      for (uint32_t bin = tid; bin < kRadix; bin += kWgSize) {
        float total = sg_hist_[bin];
        for (uint32_t s = 1; s < kNumHistCopies; ++s) {
          total += sg_hist_[s * kRadix + (bin ^ (s & 31u))];
        }
        sg_hist_[bin] = total;
      }
      sycl::group_barrier(item.get_group());

      if (tid == 0) {
        uint32_t chosen = 0u;
        float suffix = 0.0f;
        for (int bin = static_cast<int>(kRadix) - 1; bin >= 0; --bin) {
          suffix += sg_hist_[bin];
          if (mass_above + suffix >= p) {
            chosen = static_cast<uint32_t>(bin);
            break;
          }
        }
        prefix_[0] = cur_prefix | (chosen << shift);
        mass_excl_[0] = mass_above + (suffix - sg_hist_[chosen]);
        mass_incl_[0] = mass_above + suffix;
      }
      sycl::group_barrier(item.get_group());
    }

    const float pivot = Traits::from_ordered(prefix_[0]);
    const float nucleus = mass_incl_[0];
    const float normalizer = sycl::native::recip((nucleus > 1e-8f) ? nucleus : 1e-8f);

    write_scaled(tid, row_offset, vocab_u32, num_vec_elems, vec_tail_start, pivot, normalizer);
  }

  template <bool kBallot>
  inline void histogram_pass(
      sycl::sub_group sg,
      uint32_t tid,
      int64_t row_offset,
      uint32_t vocab_u32,
      uint32_t num_vec_elems,
      uint32_t vec_tail_start,
      uint32_t cur_prefix,
      uint32_t prefix_mask,
      uint32_t shift,
      uint32_t hist_base,
      uint32_t swizzle_mask) const {
    const uint32_t vec_iters = div_up(num_vec_elems, kWgSize);
    for (uint32_t it = 0; it < vec_iters; ++it) {
      const uint32_t i = it * kWgSize + tid;
      Vec v{};
      if (i < num_vec_elems) {
        v = Vec::load(probs + row_offset + i * kVecSize);
      }
#pragma unroll
      for (uint32_t j = 0; j < kVecSize; ++j) {
        accumulate<kBallot>(
            sg, i < num_vec_elems ? v[j] : 0.0f, cur_prefix, prefix_mask, shift, hist_base, swizzle_mask);
      }
    }
    const uint32_t tail_iters = div_up(vocab_u32 - vec_tail_start, kWgSize);
    for (uint32_t it = 0; it < tail_iters; ++it) {
      const uint32_t col = vec_tail_start + it * kWgSize + tid;
      accumulate<kBallot>(
          sg,
          col < vocab_u32 ? probs[row_offset + col] : 0.0f,
          cur_prefix,
          prefix_mask,
          shift,
          hist_base,
          swizzle_mask);
    }
  }

  template <bool kBallot>
  inline void accumulate(
      sycl::sub_group sg,
      float val,
      uint32_t cur_prefix,
      uint32_t prefix_mask,
      uint32_t shift,
      uint32_t hist_base,
      uint32_t swizzle_mask) const {
    const uint32_t ordered = Traits::to_ordered(val);
    const bool active = (ordered & prefix_mask) == cur_prefix;

    if constexpr (!kBallot) {
      if (active && val != 0.0f) {
        const uint32_t bucket = (ordered >> shift) & (kRadix - 1u);
        sycl::atomic_ref<
            float,
            sycl::memory_order::relaxed,
            sycl::memory_scope::work_group,
            sycl::access::address_space::local_space>(sg_hist_[hist_base + (bucket ^ swizzle_mask)])
            .fetch_add(val);
      }
      return;
    } else {
      constexpr uint32_t kSentinel = ~0u;
      uint32_t bucket = active ? ((ordered >> shift) & (kRadix - 1u)) : kSentinel;

      for (uint32_t lead = sycl::reduce_over_group(sg, bucket, sycl::minimum<uint32_t>()); lead != kSentinel;
           lead = sycl::reduce_over_group(sg, bucket, sycl::minimum<uint32_t>())) {
        const bool mine = (bucket == lead);
        const float bucket_sum = sycl::reduce_over_group(sg, mine ? val : 0.0f, sycl::plus<float>());
        // Each sub-group owns its histogram slice exclusively, so plain += is race-free.
        if (sg.leader()) {
          sg_hist_[hist_base + (lead ^ swizzle_mask)] += bucket_sum;
        }
        if (mine) bucket = kSentinel;
      }
    }
  }

  inline void write_scaled(
      uint32_t tid,
      int64_t row_offset,
      uint32_t vocab_u32,
      uint32_t num_vec_elems,
      uint32_t vec_tail_start,
      float pivot,
      float normalizer) const {
#pragma unroll 2
    for (uint32_t i = tid; i < num_vec_elems; i += kWgSize) {
      const Vec v = Vec::load(probs + row_offset + i * kVecSize);
      Vec out;
#pragma unroll
      for (uint32_t j = 0; j < kVecSize; ++j) {
        const float val = v[j];
        out[j] = (val >= pivot) ? val * normalizer : 0.0f;
      }
      out.store(renorm_probs + row_offset + i * kVecSize);
    }
    for (uint32_t col = vec_tail_start + tid; col < vocab_u32; col += kWgSize) {
      const float val = probs[row_offset + col];
      renorm_probs[row_offset + col] = (val >= pivot) ? val * normalizer : 0.0f;
    }
  }
};

//----------------- top-k renorm single-WG kernel --------------------//

template <typename scalar_t>
struct TopKRenormProbsWG : public __SYCL_KER_CONFIG_CONVENTION__ {
  using Traits = RadixTraits<scalar_t>;
  using OrderedType = typename Traits::OrderedType;
  static constexpr uint32_t kOrderedBits = sizeof(OrderedType) * 8;
  static constexpr uint32_t kWgSize = kSamplingWgSize;
  static constexpr uint32_t kRadix = Traits::kRadix;
  static constexpr uint32_t kNumRounds = Traits::kNumRounds;
  static constexpr uint32_t kSubGroupSize = kSamplingSubGroupSize;
  static constexpr uint32_t kNumSubGroups = kWgSize / kSubGroupSize;
  static constexpr uint32_t kVecSize = 16 / sizeof(scalar_t);
  using Vec = aligned_vec<scalar_t, kVecSize>;
  static_assert(kNumSubGroups == kSubGroupSize && kSubGroupSize == 32);

  const scalar_t* probs;
  scalar_t* renorm_probs;
  const int64_t* maybe_top_k_arr;
  int top_k_val;
  int batch_size;
  int vocab_size;

  sycl::local_accessor<uint32_t, 1> subgroup_hist_;
  sycl::local_accessor<uint32_t, 1> scalars_;
  sycl::local_accessor<float, 1> block_sum_;

  void sycl_ker_config_convention(sycl::handler& cgh) {
    subgroup_hist_ = sycl::local_accessor<uint32_t, 1>(sycl::range<1>(kNumSubGroups * kRadix), cgh);
    scalars_ = sycl::local_accessor<uint32_t, 1>(sycl::range<1>(2), cgh);
    block_sum_ = sycl::local_accessor<float, 1>(sycl::range<1>(kNumSubGroups), cgh);
  }

  TopKRenormProbsWG(
      const scalar_t* probs,
      scalar_t* renorm_probs,
      const int64_t* maybe_top_k_arr,
      int top_k_val,
      int batch_size,
      int vocab_size)
      : probs(probs),
        renorm_probs(renorm_probs),
        maybe_top_k_arr(maybe_top_k_arr),
        top_k_val(top_k_val),
        batch_size(batch_size),
        vocab_size(vocab_size) {}

  [[sycl::reqd_sub_group_size(kSubGroupSize)]]
  void operator()(sycl::nd_item<1> item) const {
    const uint32_t row_idx = item.get_group(0);
    if (row_idx >= static_cast<uint32_t>(batch_size)) return;

    const uint32_t tid = item.get_local_id(0);
    const uint32_t vocab_u32 = static_cast<uint32_t>(vocab_size);

    uint32_t k = maybe_top_k_arr ? static_cast<uint32_t>(maybe_top_k_arr[row_idx]) : static_cast<uint32_t>(top_k_val);
    if (k > vocab_u32) k = vocab_u32;

    const int64_t row_offset = static_cast<int64_t>(row_idx) * static_cast<int64_t>(vocab_u32);
    const scalar_t* probs_row = probs + row_offset;
    scalar_t* renorm_row = renorm_probs + row_offset;
    const bool vec_aligned = (vocab_u32 % kVecSize == 0) &&
                             (reinterpret_cast<uintptr_t>(probs_row) % alignof(Vec) == 0) &&
                             (reinterpret_cast<uintptr_t>(renorm_row) % alignof(Vec) == 0);
    const uint32_t num_vec_elems = vocab_u32 / kVecSize;

    sycl::sub_group sg = item.get_sub_group();
    const uint32_t sg_id = sg.get_group_id()[0];
    const uint32_t sg_lid = sg.get_local_id()[0];

    float pivot = -std::numeric_limits<float>::infinity();
    if (k < vocab_u32) {
      if (tid == 0) {
        scalars_[0] = 0u;
        scalars_[1] = k;
      }
      sycl::group_barrier(item.get_group());

      for (uint32_t round = 0u; round < kNumRounds; ++round) {
        const uint32_t prefix = scalars_[0];
        const uint32_t remaining_k = scalars_[1];
        const uint32_t shift = kOrderedBits - (round + 1u) * Traits::kRadixBits;

        const OrderedType prefix_mask =
            (round == 0) ? OrderedType(0)
                         : static_cast<OrderedType>(~OrderedType(0) << (kOrderedBits - round * Traits::kRadixBits));

        for (uint32_t i = tid; i < kNumSubGroups * kRadix; i += kWgSize) {
          subgroup_hist_[i] = 0u;
        }
        sycl::group_barrier(item.get_group());

        const uint32_t hist_base = sg_id * kRadix;
        const uint32_t swizzle_mask = sg_id & 31u;

        if (vec_aligned) {
          if (round == 0u) {
            constexpr uint32_t kSentinel = ~0u;
            const uint32_t vec_iters = div_up(num_vec_elems, kWgSize);
            for (uint32_t it = 0; it < vec_iters; ++it) {
              const uint32_t i = it * kWgSize + tid;
              const bool inb = i < num_vec_elems;
              Vec v{};
              if (inb) {
                v = Vec::load(probs_row + i * kVecSize);
              }
#pragma unroll
              for (uint32_t j = 0; j < kVecSize; ++j) {
                uint32_t bucket = inb ? ((Traits::to_ordered(v[j]) >> shift) & 0xFFu) : kSentinel;
                for (uint32_t lead = sycl::reduce_over_group(sg, bucket, sycl::minimum<uint32_t>()); lead != kSentinel;
                     lead = sycl::reduce_over_group(sg, bucket, sycl::minimum<uint32_t>())) {
                  const bool mine = (bucket == lead);
                  uint32_t mask_bits = 0u;
                  sycl::ext::oneapi::group_ballot(sg, mine).extract_bits(mask_bits);
                  // Each sub-group owns its histogram slice exclusively, so plain += is race-free.
                  if (sg_lid == 0) {
                    subgroup_hist_[hist_base + (lead ^ swizzle_mask)] +=
                        static_cast<uint32_t>(sycl::popcount(mask_bits));
                  }
                  if (mine) bucket = kSentinel;
                }
              }
            }
          } else {
            for (uint32_t i = tid; i < num_vec_elems; i += kWgSize) {
              const Vec v = Vec::load(probs_row + i * kVecSize);
#pragma unroll
              for (uint32_t j = 0; j < kVecSize; ++j) {
                const OrderedType ordered = Traits::to_ordered(v[j]);
                if ((ordered & prefix_mask) == static_cast<OrderedType>(prefix)) {
                  const uint32_t bucket = (ordered >> shift) & 0xFFu;
                  sycl::atomic_ref<
                      uint32_t,
                      sycl::memory_order::relaxed,
                      sycl::memory_scope::work_group,
                      sycl::access::address_space::local_space>(subgroup_hist_[hist_base + (bucket ^ swizzle_mask)])
                      .fetch_add(1u);
                }
              }
            }
          }
        } else {
          for (uint32_t col = tid; col < vocab_u32; col += kWgSize) {
            const OrderedType ordered = Traits::to_ordered(probs_row[col]);
            if ((ordered & prefix_mask) == static_cast<OrderedType>(prefix)) {
              const uint32_t bucket = (ordered >> shift) & 0xFFu;
              sycl::atomic_ref<
                  uint32_t,
                  sycl::memory_order::relaxed,
                  sycl::memory_scope::work_group,
                  sycl::access::address_space::local_space>(subgroup_hist_[hist_base + (bucket ^ swizzle_mask)])
                  .fetch_add(1u);
            }
          }
        }
        sycl::group_barrier(item.get_group());

        for (uint32_t bin = tid; bin < kRadix; bin += kWgSize) {
          uint32_t total = subgroup_hist_[bin];
          for (uint32_t s = 1; s < kNumSubGroups; ++s) {
            total += subgroup_hist_[s * kRadix + (bin ^ (s & 31u))];
          }
          subgroup_hist_[bin] = total;
        }
        sycl::group_barrier(item.get_group());

        if (tid == 0) {
          uint32_t bucket = 0u;
          uint32_t suffix = 0u;
          for (int i = kRadix - 1; i >= 0; --i) {
            suffix += subgroup_hist_[i];
            if (suffix >= remaining_k) {
              bucket = static_cast<uint32_t>(i);
              break;
            }
          }
          const uint32_t count_above = suffix - subgroup_hist_[bucket];
          scalars_[0] = prefix | (bucket << shift);
          scalars_[1] = remaining_k - count_above;
        }
        sycl::group_barrier(item.get_group());
      }

      pivot = static_cast<float>(Traits::from_ordered(static_cast<OrderedType>(scalars_[0])));
    }

    float thread_sum = 0.0f;
    if (vec_aligned) {
      for (uint32_t i = tid; i < num_vec_elems; i += kWgSize) {
        const Vec v = Vec::load(probs_row + i * kVecSize);
#pragma unroll
        for (uint32_t j = 0; j < kVecSize; ++j) {
          const float val = static_cast<float>(v[j]);
          thread_sum += sycl::select(0.0f, val, val >= pivot);
        }
      }
    } else {
      for (uint32_t col = tid; col < vocab_u32; col += kWgSize) {
        const float val = static_cast<float>(probs_row[col]);
        thread_sum += sycl::select(0.0f, val, val >= pivot);
      }
    }

    // Sum the per-sub-group partials in a fixed order so the result is bit-reproducible.
    const float warp_sum = sycl::reduce_over_group(sg, thread_sum, sycl::plus<float>());
    if (sg_lid == 0) block_sum_[sg_id] = warp_sum;
    sycl::group_barrier(item.get_group());
    const float block_sum = sycl::reduce_over_group(sg, block_sum_[sg_lid], sycl::plus<float>());

    const float inv_sum = (block_sum > 0.0f) ? (1.0f / block_sum) : 0.0f;

    if (vec_aligned) {
      for (uint32_t i = tid; i < num_vec_elems; i += kWgSize) {
        const Vec v = Vec::load(probs_row + i * kVecSize);
        Vec out;
#pragma unroll
        for (uint32_t j = 0; j < kVecSize; ++j) {
          const float val = static_cast<float>(v[j]);
          out[j] = static_cast<scalar_t>(sycl::select(0.0f, val * inv_sum, val >= pivot));
        }
        out.store(renorm_row + i * kVecSize);
      }
    } else {
      for (uint32_t col = tid; col < vocab_u32; col += kWgSize) {
        const float val = static_cast<float>(probs_row[col]);
        renorm_row[col] = static_cast<scalar_t>(sycl::select(0.0f, val * inv_sum, val >= pivot));
      }
    }
  }
};

}  // namespace

SGL_KERNEL_EXPORT void top_k_top_p_sampling_from_probs(
    at::Tensor probs,
    at::Tensor output,
    std::optional<at::Tensor> maybe_indices,
    std::optional<at::Tensor> maybe_top_k_arr,
    int64_t top_k_val,
    std::optional<at::Tensor> maybe_top_p_arr,
    double top_p_val,
    bool deterministic,
    std::optional<at::Generator> gen) {
  CHECK_INPUT(2, at::kFloat, probs);
  CHECK_INPUT(1, at::kInt, output);
  CHECK_SAME_DEVICE(probs, output);

  const int64_t batch_size = output.size(0);
  const int64_t vocab_size = probs.size(1);

  // Not bounds-checked (would need a device sync per call, violating OP-1):
  // caller must ensure maybe_indices values lie within [0, probs.size(0)).
  const int64_t* indices_ptr = nullptr;
  if (maybe_indices.has_value()) {
    CHECK_INPUT((*maybe_indices));
    CHECK_DTYPE(at::kLong, (*maybe_indices));
    CHECK_SAME_DEVICE(probs, (*maybe_indices));
    TORCH_CHECK(maybe_indices->size(0) == batch_size, "maybe_indices size must match batch_size");
    indices_ptr = maybe_indices->data_ptr<int64_t>();
  } else {
    TORCH_CHECK(
        probs.size(0) == batch_size, "probs.size(0) must match output.size(0) when maybe_indices is not provided");
  }

  const int32_t* top_k_ptr = nullptr;
  if (maybe_top_k_arr.has_value()) {
    CHECK_INPUT(1, at::kInt, (*maybe_top_k_arr));
    CHECK_SAME_DEVICE(probs, (*maybe_top_k_arr));
    TORCH_CHECK(maybe_top_k_arr->size(0) == batch_size, "maybe_top_k_arr size must match batch_size");
    top_k_ptr = maybe_top_k_arr->data_ptr<int32_t>();
  } else {
    TORCH_CHECK(top_k_val > 0 && top_k_val <= vocab_size, "top_k_val must be within (0, vocab_size]");
  }

  const float* top_p_ptr = nullptr;
  if (maybe_top_p_arr.has_value()) {
    CHECK_INPUT(1, at::kFloat, (*maybe_top_p_arr));
    CHECK_SAME_DEVICE(probs, (*maybe_top_p_arr));
    TORCH_CHECK(maybe_top_p_arr->size(0) == batch_size, "maybe_top_p_arr size must match batch_size");
    top_p_ptr = maybe_top_p_arr->data_ptr<float>();
  } else {
    TORCH_CHECK(top_p_val > 0.0 && top_p_val <= 1.0, "top_p_val must be within (0, 1]");
  }

  if (batch_size == 0) return;
  TORCH_CHECK(vocab_size > 0, "vocab_size must be positive");

  c10::DeviceGuard guard(probs.device());
  auto generator = at::get_generator_or_default<at::XPUGeneratorImpl>(gen, at::xpu::detail::getDefaultXPUGenerator());
  uint64_t philox_seed, philox_offset;
  {
    std::lock_guard<std::mutex> lock(generator->mutex_);
    auto philox = generator->philox_engine_inputs(static_cast<uint64_t>(kTopKTopPMaxRounds));
    philox_seed = philox.first;
    philox_offset = philox.second;
  }

  auto& queue = at::xpu::getCurrentXPUStream().queue();

  SAMPLING_PERF_SCOPE(
      "top_k_top_p_sampling_from_probs",
      queue,
      probs,
      output,
      3.0 * static_cast<double>(batch_size) * static_cast<double>(vocab_size));

  const size_t local_size = kSamplingWgSize;
  const size_t global_size = static_cast<size_t>(batch_size) * local_size;

  DISPATCH_ALIGNED_VEC_SIZE_NO_VEC2(4, get_vec_size<float>({probs}), [&] {
    SGL_DISPATCH_BOOL(deterministic, DETERMINISTIC, [&] {
      sycl_kernel_submit(
          global_size,
          local_size,
          queue,
          TopKTopPSamplingKernel<VEC_SIZE, DETERMINISTIC>(
              probs.data_ptr<float>(),
              output.data_ptr<int32_t>(),
              indices_ptr,
              top_k_ptr,
              top_p_ptr,
              static_cast<int>(top_k_val),
              static_cast<float>(top_p_val),
              static_cast<int>(batch_size),
              static_cast<int>(vocab_size),
              philox_seed,
              philox_offset));
    });
  });
}

SGL_KERNEL_EXPORT void min_p_sampling_from_probs(
    const at::Tensor& probs,
    at::Tensor& output,
    const std::optional<at::Tensor>& maybe_indices,
    const std::optional<at::Tensor>& maybe_min_p_arr,
    double min_p_val,
    bool deterministic,
    const std::optional<at::Generator>& gen) {
  CHECK_INPUT(2, at::kFloat, probs);
  CHECK_INPUT(1, at::kInt, output);
  CHECK_SAME_DEVICE(probs, output);

  const int64_t batch_size = output.size(0);
  const int64_t vocab_size = probs.size(1);

  // Not bounds-checked (would need a device sync per call, violating OP-1):
  // caller must ensure maybe_indices values lie within [0, probs.size(0)).
  const int64_t* indices_ptr = nullptr;
  if (maybe_indices.has_value()) {
    const at::Tensor& indices = maybe_indices.value();
    CHECK_INPUT(indices);
    CHECK_DTYPE(at::kLong, indices);
    CHECK_SAME_DEVICE(probs, indices);
    TORCH_CHECK(indices.size(0) == batch_size, "maybe_indices size must match batch_size");
    indices_ptr = indices.data_ptr<int64_t>();
  } else {
    TORCH_CHECK(
        probs.size(0) == batch_size, "probs.size(0) must match output.size(0) when maybe_indices is not provided");
  }

  const float* min_p_ptr = nullptr;
  if (maybe_min_p_arr.has_value()) {
    const at::Tensor& min_p_arr = maybe_min_p_arr.value();
    CHECK_INPUT(1, at::kFloat, min_p_arr);
    CHECK_SAME_DEVICE(probs, min_p_arr);
    TORCH_CHECK(min_p_arr.size(0) == batch_size, "maybe_min_p_arr size must match batch_size");
    min_p_ptr = min_p_arr.data_ptr<float>();
  } else {
    TORCH_CHECK(min_p_val >= 0.0 && min_p_val <= 1.0, "min_p_val must be within [0, 1]");
  }

  if (batch_size == 0) return;
  TORCH_CHECK(vocab_size > 0, "vocab_size must be positive");

  c10::DeviceGuard guard(probs.device());
  auto generator = at::get_generator_or_default<at::XPUGeneratorImpl>(gen, at::xpu::detail::getDefaultXPUGenerator());
  uint64_t philox_seed, philox_offset;
  {
    std::lock_guard<std::mutex> lock(generator->mutex_);
    auto philox = generator->philox_engine_inputs(1);
    philox_seed = philox.first;
    philox_offset = philox.second;
  }

  auto& queue = at::xpu::getCurrentXPUStream().queue();

  SAMPLING_PERF_SCOPE("min_p_sampling", queue, probs, output, 0.0);

  const size_t local_size = kSamplingWgSize;
  const size_t global_size = static_cast<size_t>(batch_size) * local_size;

  DISPATCH_ALIGNED_VEC_SIZE_NO_VEC2(4, get_vec_size<float>({probs}), [&] {
    SGL_DISPATCH_BOOL(deterministic, DETERMINISTIC, [&] {
      sycl_kernel_submit(
          global_size,
          local_size,
          queue,
          MinPSamplingKernel<float, VEC_SIZE, DETERMINISTIC>(
              probs.data_ptr<float>(),
              output.data_ptr<int32_t>(),
              indices_ptr,
              min_p_ptr,
              static_cast<float>(min_p_val),
              static_cast<int>(batch_size),
              static_cast<int>(vocab_size),
              philox_seed,
              philox_offset));
    });
  });
}

SGL_KERNEL_EXPORT void top_p_renorm_probs(
    const at::Tensor& probs,
    at::Tensor& renorm_probs,
    const std::optional<at::Tensor>& maybe_top_p_arr,
    double top_p_val) {
  CHECK_INPUT(2, at::kFloat, probs);
  CHECK_INPUT(2, at::kFloat, renorm_probs);
  CHECK_SAME_DEVICE(probs, renorm_probs);
  CHECK_SAME_SHAPE(probs, renorm_probs);

  if (maybe_top_p_arr.has_value()) {
    CHECK_INPUT(1, at::kFloat, (*maybe_top_p_arr));
    CHECK_SAME_DEVICE(probs, (*maybe_top_p_arr));
    TORCH_CHECK(maybe_top_p_arr->size(0) == probs.size(0), "maybe_top_p_arr size must match batch_size");
  } else {
    TORCH_CHECK(top_p_val > 0.0 && top_p_val <= 1.0, "top_p_val must be in (0, 1]");
  }

  const int64_t batch_size = probs.size(0);
  const int64_t vocab_size = probs.size(1);
  if (batch_size == 0 || vocab_size == 0) return;

  c10::DeviceGuard guard(probs.device());
  auto& queue = at::xpu::getCurrentXPUStream().queue();
  const float* maybe_top_p_ptr = maybe_top_p_arr.has_value() ? maybe_top_p_arr->data_ptr<float>() : nullptr;

  SAMPLING_PERF_SCOPE("top_p_renorm_probs", queue, probs, renorm_probs, 0.0);

  const size_t local_size = kSamplingWgSize;
  const size_t global_size = static_cast<size_t>(batch_size) * local_size;

  DISPATCH_ALIGNED_VEC_SIZE_NO_VEC2(4, get_vec_size<float>({probs, renorm_probs}, /*has_tail=*/true), [&] {
    sycl_kernel_submit(
        global_size,
        local_size,
        queue,
        TopPRenormProbsRadixWG<VEC_SIZE>(
            probs.data_ptr<float>(),
            renorm_probs.data_ptr<float>(),
            maybe_top_p_ptr,
            static_cast<float>(top_p_val),
            static_cast<int>(batch_size),
            static_cast<int>(vocab_size)));
  });
}

SGL_KERNEL_EXPORT void top_k_renorm_probs(
    const at::Tensor& probs,
    at::Tensor& renorm_probs,
    const std::optional<at::Tensor>& maybe_top_k_arr,
    int64_t top_k_val) {
  CHECK_INPUT(2, probs);
  CHECK_DTYPES(probs, at::kFloat, at::kHalf, at::kBFloat16);
  CHECK_INPUT(2, probs.scalar_type(), renorm_probs);
  CHECK_SAME_DEVICE(probs, renorm_probs);
  CHECK_SAME_SHAPE(probs, renorm_probs);

  if (maybe_top_k_arr.has_value()) {
    CHECK_INPUT(1, at::kLong, (*maybe_top_k_arr));
    CHECK_SAME_DEVICE(probs, (*maybe_top_k_arr));
    TORCH_CHECK(maybe_top_k_arr->size(0) == probs.size(0), "maybe_top_k_arr size must match batch_size");
  } else {
    TORCH_CHECK(top_k_val > 0, "top_k_val must be positive");
  }

  const int64_t batch_size = probs.size(0);
  const int64_t vocab_size = probs.size(1);
  if (batch_size == 0 || vocab_size == 0) return;

  c10::DeviceGuard guard(probs.device());
  auto& queue = at::xpu::getCurrentXPUStream().queue();
  const int64_t* maybe_top_k_ptr = maybe_top_k_arr.has_value() ? maybe_top_k_arr->data_ptr<int64_t>() : nullptr;

  SAMPLING_PERF_SCOPE("top_k_renorm_probs", queue, probs, renorm_probs, 0.0);

  const size_t local_size = kSamplingWgSize;
  const size_t global_size = static_cast<size_t>(batch_size) * local_size;

  SYCL_DISPATCH_FLOATING_TYPES_V2(probs.scalar_type(), "top_k_renorm_probs", [&] {
    sycl_kernel_submit(
        global_size,
        local_size,
        queue,
        TopKRenormProbsWG<scalar_t>(
            reinterpret_cast<const scalar_t*>(probs.data_ptr()),
            reinterpret_cast<scalar_t*>(renorm_probs.data_ptr()),
            maybe_top_k_ptr,
            static_cast<int>(top_k_val),
            static_cast<int>(batch_size),
            static_cast<int>(vocab_size)));
  });
}

#undef SAMPLING_PERF_SCOPE
