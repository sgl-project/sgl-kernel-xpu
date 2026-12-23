#pragma once

#include <cstdint>
#include <sycl/sycl.hpp>

#include "../SYCLHelpers.h"
#include "../Utils.h"
#include "sgl_kernel/aligned_vec.h"

namespace sgl::sampling {

template <typename scalar_t, uint32_t VEC_SIZE, uint32_t kWgSize, typename Group>
inline float get_max_value(const Group& grp, const scalar_t* probs, uint32_t row_idx, uint32_t tx, uint32_t d) {
  const int64_t row_offset = static_cast<int64_t>(row_idx) * static_cast<int64_t>(d);
  using vec_in = aligned_vec<scalar_t, VEC_SIZE>;
  float thread_max = 0.0f;
  for (uint32_t i = 0; i < div_up(d, kWgSize * VEC_SIZE); ++i) {
    vec_in v{};
    const uint32_t col = (i * kWgSize + tx) * VEC_SIZE;
    if (col < d) {
      v = vec_in::load(probs + row_offset + col);
    }
#pragma unroll
    for (uint32_t j = 0; j < VEC_SIZE; ++j) {
      thread_max = sycl::max(thread_max, static_cast<float>(v[j]));
    }
  }
  return sycl::reduce_over_group(grp, thread_max, sycl::maximum<float>());
}

// Slower than `sycl::exclusive_scan_over_group` but deterministic.
// When kWgSize == 32 (single sub-group per row), executes purely in registers with 0 SLM and 0 WG barriers.
template <uint32_t VEC_SIZE, uint32_t kWgSize, typename Item, typename SmemPtr>
inline void deterministic_inclusive_sum(
    const Item& item,
    uint32_t tx,
    const float (&in_data)[VEC_SIZE],
    float (&out_data)[VEC_SIZE],
    const SmemPtr& smem_prefix_sum) {
  constexpr uint32_t WARP_SIZE = 32;
  constexpr uint32_t NUM_WARPS = kWgSize / WARP_SIZE;
  auto sg = item.get_sub_group();

  float thread_data[VEC_SIZE];
  float thread_sum = 0.0f;
#pragma unroll
  for (uint32_t j = 0; j < VEC_SIZE; ++j) {
    thread_sum += in_data[j];
    thread_data[j] = thread_sum;
  }
  float thread_exclusive_prefix_sum = thread_sum;

#pragma unroll
  for (uint32_t offset = 1; offset < WARP_SIZE; offset *= 2) {
    const float tmp = sycl::shift_group_right(sg, thread_exclusive_prefix_sum, offset);
    if ((tx + 1) % (offset * 2) == 0) {
      thread_exclusive_prefix_sum += tmp;
    }
  }
  const float warp_sum = sycl::select_from_group(sg, thread_exclusive_prefix_sum, WARP_SIZE - 1);
  if (tx % WARP_SIZE == WARP_SIZE - 1) {
    thread_exclusive_prefix_sum = 0.0f;
  }
#pragma unroll
  for (uint32_t offset = WARP_SIZE / 2; offset >= 1; offset /= 2) {
    const float tmp = sycl::permute_group_by_xor(sg, thread_exclusive_prefix_sum, offset);
    if ((tx + 1) % (offset * 2) == 0) {
      thread_exclusive_prefix_sum += tmp;
    } else if ((tx + 1) % (offset * 2) == offset) {
      thread_exclusive_prefix_sum = tmp;
    }
  }

  if constexpr (NUM_WARPS == 1) {
#pragma unroll
    for (uint32_t j = 0; j < VEC_SIZE; ++j) {
      out_data[j] = thread_exclusive_prefix_sum + thread_data[j];
    }
    return;
  } else {
    if (tx % WARP_SIZE == 0) {
      smem_prefix_sum[tx / WARP_SIZE] = warp_sum;
    }
    sycl::group_barrier(item.get_group());

    if (tx < WARP_SIZE) {
      float warp_exclusive_prefix_sum = (tx < NUM_WARPS) ? smem_prefix_sum[tx] : 0.0f;
#pragma unroll
      for (uint32_t offset = 1; offset < WARP_SIZE; offset *= 2) {
        const float tmp = sycl::shift_group_right(sg, warp_exclusive_prefix_sum, offset);
        if ((tx + 1) % (offset * 2) == 0) {
          warp_exclusive_prefix_sum += tmp;
        }
      }
      if (tx % WARP_SIZE == WARP_SIZE - 1) {
        warp_exclusive_prefix_sum = 0.0f;
      }
#pragma unroll
      for (uint32_t offset = WARP_SIZE / 2; offset >= 1; offset /= 2) {
        const float tmp = sycl::permute_group_by_xor(sg, warp_exclusive_prefix_sum, offset);
        if ((tx + 1) % (offset * 2) == 0) {
          warp_exclusive_prefix_sum += tmp;
        } else if ((tx + 1) % (offset * 2) == offset) {
          warp_exclusive_prefix_sum = tmp;
        }
      }
      if (tx < NUM_WARPS) {
        smem_prefix_sum[tx] = warp_exclusive_prefix_sum;
      }
    }
    sycl::group_barrier(item.get_group());

    const float warp_prefix = smem_prefix_sum[tx / WARP_SIZE];
#pragma unroll
    for (uint32_t j = 0; j < VEC_SIZE; ++j) {
      out_data[j] = warp_prefix + thread_exclusive_prefix_sum + thread_data[j];
    }
  }
}

template <
    typename scalar_t,
    uint32_t VEC_SIZE,
    uint32_t kWgSize,
    bool DETERMINISTIC,
    typename Item,
    typename Group,
    typename Predicate,
    typename SmemPtr>
inline void device_sampling_from_prob(
    const Item& item,
    const Group& grp,
    uint32_t tx,
    uint32_t i,
    uint32_t d,
    Predicate pred,
    float u,
    const aligned_vec<scalar_t, VEC_SIZE>& probs_vec,
    float& aggregate,
    int32_t& sampled_id,
    int32_t& last_valid_id,
    const SmemPtr& smem_prefix_sum) {
  const uint32_t col_base = (i * kWgSize + tx) * VEC_SIZE;
  const int32_t d_int = static_cast<int32_t>(d);

  bool valid[VEC_SIZE];
  float prob_greater_than_threshold[VEC_SIZE];
  float local_prefix[VEC_SIZE];
  float running = 0.0f;
  int32_t thread_last_valid = -1;
#pragma unroll
  for (uint32_t j = 0; j < VEC_SIZE; ++j) {
    const bool inb = col_base + j < d;
    const float x = inb ? static_cast<float>(probs_vec[j]) : 0.0f;
    valid[j] = inb && pred(x);
    prob_greater_than_threshold[j] = valid[j] ? x : 0.0f;
    running += prob_greater_than_threshold[j];
    local_prefix[j] = running;
    if (valid[j]) {
      thread_last_valid = static_cast<int32_t>(col_base + j);
    }
  }
  const float thread_total = running;

  const float aggregate_local = sycl::reduce_over_group(grp, thread_total, sycl::plus<float>());

  if (aggregate + aggregate_local > u) {
    float inclusive_cdf[VEC_SIZE];
    if constexpr (DETERMINISTIC) {
      deterministic_inclusive_sum<VEC_SIZE, kWgSize>(
          item, tx, prob_greater_than_threshold, inclusive_cdf, smem_prefix_sum);
    } else {
      const float thread_excl = sycl::exclusive_scan_over_group(grp, thread_total, sycl::plus<float>());
#pragma unroll
      for (uint32_t j = 0; j < VEC_SIZE; ++j) {
        inclusive_cdf[j] = thread_excl + local_prefix[j];
      }
    }

    int32_t thread_sampled = d_int;
#pragma unroll
    for (uint32_t j = 0; j < VEC_SIZE; ++j) {
      if (valid[j] && (aggregate + inclusive_cdf[j] > u)) {
        thread_sampled = static_cast<int32_t>(col_base + j);
        break;
      }
    }
    const int32_t chunk_sampled = sycl::reduce_over_group(grp, thread_sampled, sycl::minimum<int32_t>());
    if (chunk_sampled < d_int) {
      sampled_id = chunk_sampled;
    } else {
      const int32_t chunk_last = sycl::reduce_over_group(grp, thread_last_valid, sycl::maximum<int32_t>());
      if (chunk_last > last_valid_id) {
        last_valid_id = chunk_last;
      }
    }
  } else {
    const int32_t chunk_last = sycl::reduce_over_group(grp, thread_last_valid, sycl::maximum<int32_t>());
    if (chunk_last > last_valid_id) {
      last_valid_id = chunk_last;
    }
  }

  aggregate += aggregate_local;
}

}  // namespace sgl::sampling
