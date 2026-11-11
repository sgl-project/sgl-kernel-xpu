// SPDX-License-Identifier: Apache-2.0
// Route remap behind remap_hidden_states: counts the routes of every local
// expert, ranks them, and copies each token row (and its MX block scales) to
// the rows of its routed experts. Ported from the Muse-Spark remap_hidden_states
// design with the same control flow, constants and launch thresholds. Internal
// header: included only by MoERemapHiddenStates.cpp, so nothing here is exported.
#pragma once

#include <ATen/ATen.h>
#include <c10/xpu/XPUStream.h>
#include <torch/all.h>

#include <sycl/sycl.hpp>

#include "SYCLHelpers.h"

// Kernel names are class types in this namespace, which keeps them distinct
// from the Muse-Spark reference kernels when both libraries are loaded in a process.
namespace sgl_kernel {
namespace moe {

// Global -> local expert id. A negative id marks a route that goes to no
// expert (padding, or an unrouted token, e.g. in vLLM's profile run); it must
// stay -1 and must not index expert_map (expert_map[-1] reads out of bounds).
// The tensor map preserves vLLM's arbitrary EP placement. The range form
// handles SGLang's contiguous local shard without creating a per-forward map.
struct ExpertMapping {
  const int* data;
  int total_experts;
  int local_experts;
  int local_start;
};

static inline int to_local_expert_id(int global_expert_id, ExpertMapping expert_map) {
  if (global_expert_id < 0) {
    return -1;
  }
  if (expert_map.data != nullptr) {
    return global_expert_id < expert_map.total_experts ? expert_map.data[global_expert_id] : -1;
  }
  const int local = global_expert_id - expert_map.local_start;
  return local >= 0 && local < expert_map.local_experts ? local : -1;
}

// Exclusive prefix sums of counts[0, n) and of round_up_4(counts[0, n)) into
// raw[0 .. n] and pad[0 .. n] (SLM, pad may be null); index n holds the
// totals. Each work-item takes one contiguous chunk and a single group scan
// runs over both chunk sums packed into 64 bits, instead of two joint scans
// that each walk the n + 1 entries one work-group-sized chunk at a time (4
// chunk passes each for 512 experts and a 160-wide group). The sums are exact,
// so the result is the same. Ends with a group barrier.
//
// plan (needs pad): also writes the GEMMs' decode plan (greedy::PlanRecord).
constexpr int kPlanRowBits = 21;

inline void expert_prefix_scan(
    const sycl::nd_item<1>& item, const int* counts, const int n, int32_t* raw, int32_t* pad, int* plan = nullptr) {
  const int lid = item.get_local_id(0);
  const int lr = item.get_local_range(0);
  const int per = (n + lr - 1) / lr;
  const int begin = sycl::min(n, lid * per);
  const int end = sycl::min(n, begin + per);
  constexpr uint64_t kMask = (uint64_t(1) << kPlanRowBits) - 1;
  const int pad_shift = plan != nullptr ? kPlanRowBits : 32;
  uint64_t sum = 0;
  for (int i = begin; i < end; ++i) {
    const uint32_t c = counts[i];
    raw[i] = c;
    sum += (static_cast<uint64_t>((c + 3) & ~3u) << pad_shift) | c;
    if (plan != nullptr) sum += uint64_t(c > 0) << (2 * kPlanRowBits);
  }
  const uint64_t excl = sycl::exclusive_scan_over_group(item.get_group(), sum, sycl::plus<uint64_t>());
  uint32_t r, p;
  int slot = 0;
  if (plan != nullptr) {
    r = static_cast<uint32_t>(excl & kMask);
    p = static_cast<uint32_t>((excl >> kPlanRowBits) & kMask);
    slot = static_cast<int>(excl >> (2 * kPlanRowBits));
  } else {
    r = static_cast<uint32_t>(excl);
    p = static_cast<uint32_t>(excl >> 32);
  }
  // Every work-item rewrites only its own chunk, so no barrier is needed
  // between the staging store above and this pass.
  for (int i = begin; i < end; ++i) {
    const uint32_t c = raw[i];
    raw[i] = r;
    if (pad != nullptr) {
      pad[i] = p;
    }
    if (plan != nullptr && c > 0) {
      reinterpret_cast<sycl::vec<int, 4>*>(plan)[slot++] = sycl::vec<int, 4>(i, int(r), int(p), int(c));
    }
    r += c;
    p += (c + 3) & ~3u;
  }
  if (lid == lr - 1) {
    raw[n] = r;
    if (pad != nullptr) {
      pad[n] = p;
    }
    if (plan != nullptr) {
      plan[4 * n] = slot;
      plan[4 * n + 1] = 0;  // w2's tile counter (shared_plan_counter)
    }
  }
  sycl::group_barrier(item.get_group());
}

class RowsPerExpertCount : public __SYCL_KER_CONFIG_CONVENTION__ {
 public:
  RowsPerExpertCount(
      ExpertMapping expert_map,
      int* rows_per_expert,
      void* topk_ids,
      bool is_topk_ids_int32,
      int* unpermuted_row_to_permuted_row,
      const int num_rows,
      const int TopK,
      const int local_experts_num)
      : expert_map(expert_map),
        rows_per_expert(rows_per_expert),
        topk_ids(topk_ids),
        is_topk_ids_int32(is_topk_ids_int32),
        unpermuted_row_to_permuted_row(unpermuted_row_to_permuted_row),
        num_rows(num_rows),
        TopK(TopK),
        local_experts_num(local_experts_num) {}

  static constexpr int GroupWorkItem = 256;
  static constexpr int WARP_SIZE = 32;

  static inline sycl::nd_range<1> get_nd_range(const int num_rows, const int TopK) {
    int group_nums = (num_rows * TopK + GroupWorkItem - 1) / GroupWorkItem;
    sycl::range<1> local(GroupWorkItem);
    sycl::range<1> group(group_nums);
    return sycl::nd_range<1>(local * group, local);
  }

  void sycl_ker_config_convention(sycl::handler& cgh) {
    local_counts = sycl::local_accessor<int32_t, 1>(sycl::range<1>(local_experts_num), cgh);
  }

  void operator() [[sycl::reqd_sub_group_size(WARP_SIZE)]] (sycl::nd_item<1> item) const {
    auto global_id = item.get_global_linear_id();
    auto local_id = item.get_local_id(0);
    auto local_range = item.get_local_range(0);

    // ===== Phase 1: init SLM =====
    for (int i = local_id; i < local_experts_num; i += local_range) {
      local_counts[i] = 0;
    }
    sycl::group_barrier(item.get_group());

    // ===== Phase 2: local atomic =====
    if (global_id < num_rows * TopK) {
      int global_expert_id = is_topk_ids_int32 ? reinterpret_cast<int32_t*>(topk_ids)[global_id]
                                               : reinterpret_cast<int64_t*>(topk_ids)[global_id];
      int local_expert_id = to_local_expert_id(global_expert_id, expert_map);

      if (local_expert_id == -1) {
        unpermuted_row_to_permuted_row[global_id] = -1;
      } else {
        auto local_atomic = sycl::atomic_ref<
            int,
            sycl::memory_order_relaxed,
            sycl::memory_scope_work_group,
            sycl::access::address_space::local_space>(local_counts[local_expert_id]);
        int local_old = local_atomic.fetch_add(1);

        unpermuted_row_to_permuted_row[global_id] = local_old;
      }
    }

    sycl::group_barrier(item.get_group());

    // ===== Phase 3: global atomic =====
    for (int i = local_id; i < local_experts_num; i += local_range) {
      int count = local_counts[i];
      if (count > 0) {
        auto global_atomic = sycl::atomic_ref<
            int,
            sycl::memory_order_relaxed,
            sycl::memory_scope_device,
            sycl::access::address_space::global_space>(rows_per_expert[i]);
        int base = global_atomic.fetch_add(count);
        local_counts[i] = base;
      }
    }

    sycl::group_barrier(item.get_group());

    // ===== Phase 4: fix unpermuted_row_to_permuted_row =====
    if (global_id < num_rows * TopK) {
      int global_expert_id = is_topk_ids_int32 ? reinterpret_cast<int32_t*>(topk_ids)[global_id]
                                               : reinterpret_cast<int64_t*>(topk_ids)[global_id];
      int local_expert_id = to_local_expert_id(global_expert_id, expert_map);

      if (local_expert_id != -1) {
        // local_old + base_offset = global_offset
        unpermuted_row_to_permuted_row[global_id] += local_counts[local_expert_id];
      }
    }
  }

 private:
  ExpertMapping expert_map;
  int* rows_per_expert;
  void* topk_ids;
  bool is_topk_ids_int32;
  int* unpermuted_row_to_permuted_row;
  const int num_rows;
  const int TopK;
  const int local_experts_num;
  sycl::local_accessor<int32_t, 1> local_counts;
};

class ExpertCumsum : public __SYCL_KER_CONFIG_CONVENTION__ {
 public:
  ExpertCumsum(
      int* rows_per_expert, int* expert_cumsum, const int local_experts_num, int* expert_scale_desc, int* expert_plan)
      : rows_per_expert(rows_per_expert),
        expert_cumsum(expert_cumsum),
        local_experts_num(local_experts_num),
        expert_scale_desc(expert_scale_desc),
        expert_plan(expert_plan) {}

  static constexpr int GroupWorkItem = 256;
  static constexpr int WARP_SIZE = 16;
  static constexpr int EXCLUSIVE_SIZE = 1024;

  static inline sycl::nd_range<1> get_nd_range(const int local_experts_num) {
    int local_num = WARP_SIZE;
    while (local_num < local_experts_num && local_num < GroupWorkItem) {
      local_num <<= 1;
    }
    sycl::range<1> local(local_num);
    sycl::range<1> group(1);
    return sycl::nd_range<1>(local * group, local);
  }

  void sycl_ker_config_convention(sycl::handler& cgh) {
    slm = sycl::local_accessor<int32_t, 1>(sycl::range<1>(2 * (local_experts_num + 1)), cgh);
  }

  void operator() [[sycl::reqd_sub_group_size(WARP_SIZE)]] (sycl::nd_item<1> item) const {
    auto local_id = item.get_local_id(0);
    auto local_range = item.get_local_range(0);

    int32_t* expert_cumsum_ptr = static_cast<int32_t*>(slm.template get_multi_ptr<sycl::access::decorated::no>().get());

    // Second SLM region: exclusive prefix sum of round_up_4(rows_per_expert),
    // i.e. the per-expert base row of the padded MN-major scale surface. Only
    // populated when that layout is requested.
    const bool padded_scales = expert_scale_desc != nullptr;
    const int desc_len = local_experts_num + 1;
    int32_t* expert_pad_cumsum_ptr = expert_cumsum_ptr + desc_len;

    expert_prefix_scan(
        item,
        rows_per_expert,
        local_experts_num,
        expert_cumsum_ptr,
        padded_scales ? expert_pad_cumsum_ptr : nullptr,
        padded_scales ? expert_plan : nullptr);

    for (int i = local_id; i < local_experts_num; i += local_range) {
      expert_cumsum[i] = expert_cumsum_ptr[i + 1];
    }

    if (padded_scales) {
      for (int i = local_id; i < desc_len; i += local_range) {
        expert_scale_desc[i] = expert_cumsum_ptr[i];
        expert_scale_desc[desc_len + i] = expert_pad_cumsum_ptr[i];
      }
    }
  }

 private:
  sycl::local_accessor<int32_t, 1> slm;
  int* rows_per_expert;
  int* expert_cumsum;
  const int local_experts_num;
  int* expert_scale_desc;
  int* expert_plan;
};

// Publish immutable copy destinations before the bandwidth-bound phase. This
// avoids a workgroup barrier in every route-copy group protecting the in-place
// transition from local expert offsets to global row offsets.
class FinalizeRowMapping {
 public:
  ExpertMapping expert_map;
  int* row_mapping;
  int* inverse_mapping;  // sorted row -> token (scale remap), optional
  int* route_mapping;    // sorted row -> route (fused restore), optional
  const int* expert_cumsum;
  const void* topk_ids;
  bool ids_int32;
  int topk;

  void operator()(sycl::id<1> id) const {
    const int route = id[0];
    const int global_expert =
        ids_int32 ? static_cast<const int32_t*>(topk_ids)[route] : static_cast<const int64_t*>(topk_ids)[route];
    const int expert = to_local_expert_id(global_expert, expert_map);
    const int offset = expert < 0 ? -1 : row_mapping[route] + (expert == 0 ? 0 : expert_cumsum[expert - 1]);
    row_mapping[route] = offset;
    if (inverse_mapping && offset >= 0) inverse_mapping[offset] = route / topk;
    if (route_mapping && offset >= 0) route_mapping[offset] = route;
  }
};

template <typename TA, typename TS, int TopK>
class RemapHiddenStates {
 public:
  RemapHiddenStates(
      TA* hidden_states,
      TS* hidden_states_scales,
      TA* remapped_hidden_states,
      TS* remapped_hidden_states_scales,
      int* unpermuted_row_to_permuted_row,
      const int hidden_size,
      const int block_k,
      int* expert_scale_desc)
      : hidden_states(hidden_states),
        hidden_states_scales(hidden_states_scales),
        remapped_hidden_states(remapped_hidden_states),
        remapped_hidden_states_scales(remapped_hidden_states_scales),
        unpermuted_row_to_permuted_row(unpermuted_row_to_permuted_row),
        hidden_size(hidden_size),
        block_k(block_k),
        expert_scale_desc(expert_scale_desc) {}

  static constexpr int GroupWorkItem = 256;
  static constexpr int WARP_SIZE = 32;
  static constexpr int ElemsPerItem = sizeof(float) * 4 / sizeof(TA);
  static constexpr int CopyWords = 4;
  static constexpr int CopyElemsPerItem = CopyWords * sizeof(uint32_t) / sizeof(TA);

  static inline sycl::nd_range<3> get_nd_range(const int num_rows, const int hidden_size) {
    int local_num = GroupWorkItem;
    if (local_num * CopyElemsPerItem > hidden_size) {
      local_num = sycl::max(
          WARP_SIZE, ((hidden_size + CopyElemsPerItem * WARP_SIZE - 1) / (CopyElemsPerItem * WARP_SIZE)) * WARP_SIZE);
    }
    sycl::range<3> local(1, 1, local_num);
    // Byte-light elements (fp8) are bound by load-message count: one group per
    // source token, reading it once and fanning the TopK stores out, minimises
    // loads. Byte-heavy elements (bf16/fp16) are write-bandwidth bound and need
    // the memory-level parallelism of one group per route (num_rows * TopK);
    // re-reading the source per route is free because siblings hit cache.
    if constexpr (sizeof(TA) == 1) {
      sycl::range<3> group(1, 1, num_rows);
      return sycl::nd_range<3>(local * group, local);
    } else {
      sycl::range<3> group(1, 1, num_rows * TopK);
      return sycl::nd_range<3>(local * group, local);
    }
  }

  void operator() [[sycl::reqd_sub_group_size(WARP_SIZE)]] (sycl::nd_item<3> item) const {
    auto local_id = item.get_local_id(2);
    auto local_range = item.get_local_range(2);
    auto group_id = item.get_group(2);
    auto subgroup = item.get_sub_group();

    if constexpr (sizeof(TA) == 1) {
      // Byte-light element (fp8): one group per source token reads the token
      // once and fans the copy out to all TopK destination rows. fp8 is bound
      // by load-message count, so reading once (num_rows loads instead of
      // num_rows * TopK) is the win; loop_count is 1 at typical hidden sizes,
      // so each destination is still written in a single contiguous store.
      const int row = group_id;
      int output_row[TopK];
      bool any_live = false;
#pragma unroll
      for (int i = 0; i < TopK; ++i) {
        output_row[i] = unpermuted_row_to_permuted_row[row * TopK + i];
        any_live |= (output_row[i] >= 0);
      }
      if (!any_live) return;

      int stride = local_range * ElemsPerItem;
      int copy_stride = local_range * CopyElemsPerItem;
      int loop_count = (hidden_size + copy_stride - 1) / copy_stride;

      for (int l = 0; l < loop_count; ++l) {
        const int subgroup_start = l * copy_stride + (local_id / WARP_SIZE) * WARP_SIZE * CopyElemsPerItem;
        if (subgroup_start + WARP_SIZE * CopyElemsPerItem <= hidden_size) {
          using CopyVector = sycl::vec<uint32_t, CopyWords>;
          namespace syclex = sycl::ext::oneapi::experimental;
          constexpr auto properties =
              syclex::properties{syclex::contiguous_memory, syclex::alignment<sizeof(CopyVector)>};
          CopyVector values;
          const auto* source = reinterpret_cast<const uint32_t*>(
              hidden_states + row * static_cast<int64_t>(hidden_size) + subgroup_start);
          syclex::group_load(subgroup, source, values, properties);
#pragma unroll
          for (int i = 0; i < TopK; ++i) {
            if (output_row[i] < 0) continue;
            auto* destination = reinterpret_cast<uint32_t*>(
                remapped_hidden_states + output_row[i] * static_cast<int64_t>(hidden_size) + subgroup_start);
            syclex::group_store(subgroup, values, destination, properties);
          }
          continue;
        }
        using load_type = sycl::vec<TA, ElemsPerItem>;
#pragma unroll
        for (int v = 0; v < CopyElemsPerItem / ElemsPerItem; ++v) {
          const int offset = subgroup_start + (local_id % WARP_SIZE + v * WARP_SIZE) * ElemsPerItem;
          if (offset >= hidden_size) continue;
          load_type data =
              *reinterpret_cast<load_type*>(hidden_states + row * static_cast<int64_t>(hidden_size) + offset);
#pragma unroll
          for (int i = 0; i < TopK; ++i) {
            if (output_row[i] < 0) continue;
            *reinterpret_cast<load_type*>(
                remapped_hidden_states + output_row[i] * static_cast<int64_t>(hidden_size) + offset) = data;
          }
        }
      }

      if (hidden_states_scales != nullptr && remapped_hidden_states_scales != nullptr) {
        int64_t scaled_hidden_size = hidden_size / block_k;

        if (expert_scale_desc == nullptr) {
          loop_count = (scaled_hidden_size + stride - 1) / stride;

          for (int l = 0; l < loop_count; ++l) {
            int start_id = l * stride + local_id * ElemsPerItem;
            int remained_elems = scaled_hidden_size - start_id;

            if (remained_elems >= ElemsPerItem) {
              using load_type = sycl::vec<TS, ElemsPerItem>;
              load_type data;
              data = *(reinterpret_cast<load_type*>(hidden_states_scales + row * scaled_hidden_size + start_id));
#pragma unroll
              for (int i = 0; i < TopK; ++i) {
                if (output_row[i] < 0) continue;
                *(reinterpret_cast<load_type*>(
                    remapped_hidden_states_scales + output_row[i] * scaled_hidden_size + start_id)) = data;
              }
            } else if (remained_elems > 0) {
              TS data[ElemsPerItem];
#pragma unroll
              for (int e = 0; e < remained_elems; ++e) {
                data[e] = hidden_states_scales[row * scaled_hidden_size + start_id + e];
              }

#pragma unroll
              for (int i = 0; i < TopK; ++i) {
                if (output_row[i] < 0) continue;
#pragma unroll
                for (int e = 0; e < remained_elems; ++e) {
                  remapped_hidden_states_scales[output_row[i] * scaled_hidden_size + start_id + e] = data[e];
                }
              }
            }
          }
        }
      }
    } else {
      // Byte-heavy element (bf16/fp16): one group per route (num_rows * TopK
      // groups). These are write-bandwidth bound, and the memory-level
      // parallelism of TopK x more groups is what saturates write bandwidth;
      // re-reading the source per route is effectively free because sibling
      // routes hit cache. Folding routes into a per-token fan-out (fewer
      // groups) is what regressed bf16.
      const int row = group_id / TopK;
      const int output_row = unpermuted_row_to_permuted_row[group_id];
      if (output_row < 0) return;

      int stride = local_range * ElemsPerItem;
      int copy_stride = local_range * CopyElemsPerItem;
      int loop_count = (hidden_size + copy_stride - 1) / copy_stride;

      for (int l = 0; l < loop_count; ++l) {
        const int subgroup_start = l * copy_stride + (local_id / WARP_SIZE) * WARP_SIZE * CopyElemsPerItem;
        if (subgroup_start + WARP_SIZE * CopyElemsPerItem <= hidden_size) {
          using CopyVector = sycl::vec<uint32_t, CopyWords>;
          namespace syclex = sycl::ext::oneapi::experimental;
          constexpr auto properties =
              syclex::properties{syclex::contiguous_memory, syclex::alignment<sizeof(CopyVector)>};
          CopyVector values;
          const auto* source = reinterpret_cast<const uint32_t*>(
              hidden_states + row * static_cast<int64_t>(hidden_size) + subgroup_start);
          auto* destination = reinterpret_cast<uint32_t*>(
              remapped_hidden_states + output_row * static_cast<int64_t>(hidden_size) + subgroup_start);
          syclex::group_load(subgroup, source, values, properties);
          syclex::group_store(subgroup, values, destination, properties);
          continue;
        }
        using load_type = sycl::vec<TA, ElemsPerItem>;
#pragma unroll
        for (int v = 0; v < CopyElemsPerItem / ElemsPerItem; ++v) {
          const int offset = subgroup_start + (local_id % WARP_SIZE + v * WARP_SIZE) * ElemsPerItem;
          if (offset >= hidden_size) continue;
          load_type data =
              *reinterpret_cast<load_type*>(hidden_states + row * static_cast<int64_t>(hidden_size) + offset);
          *reinterpret_cast<load_type*>(
              remapped_hidden_states + output_row * static_cast<int64_t>(hidden_size) + offset) = data;
        }
      }

      if (hidden_states_scales != nullptr && remapped_hidden_states_scales != nullptr) {
        int64_t scaled_hidden_size = hidden_size / block_k;

        if (expert_scale_desc == nullptr) {
          loop_count = (scaled_hidden_size + stride - 1) / stride;

          for (int l = 0; l < loop_count; ++l) {
            int start_id = l * stride + local_id * ElemsPerItem;
            int remained_elems = scaled_hidden_size - start_id;

            if (remained_elems >= ElemsPerItem) {
              using load_type = sycl::vec<TS, ElemsPerItem>;
              load_type data;
              data = *(reinterpret_cast<load_type*>(hidden_states_scales + row * scaled_hidden_size + start_id));
              *(reinterpret_cast<load_type*>(
                  remapped_hidden_states_scales + output_row * scaled_hidden_size + start_id)) = data;
            } else if (remained_elems > 0) {
              TS data[ElemsPerItem];
#pragma unroll
              for (int e = 0; e < remained_elems; ++e) {
                data[e] = hidden_states_scales[row * scaled_hidden_size + start_id + e];
              }

#pragma unroll
              for (int e = 0; e < remained_elems; ++e) {
                remapped_hidden_states_scales[output_row * scaled_hidden_size + start_id + e] = data[e];
              }
            }
          }
        }
      }
    }
  }

 private:
  TA* hidden_states;
  TS* hidden_states_scales;
  TA* remapped_hidden_states;
  TS* remapped_hidden_states_scales;
  int* unpermuted_row_to_permuted_row;
  const int hidden_size;
  const int block_k;
  int* expert_scale_desc;
};

// Fused 2-kernel path (RowsPerExpertCount + this). Computes the expert cumsum
// in SLM and scatters the padded MN-major scales directly, avoiding the
// ExpertCumsum and ScaleRemap launches of the split path. Preferred for small
// row counts where those extra launches dominate.
//
// LocalCount (up to LocalCountMaxPairs pairs, i.e. decode): a single kernel.
// Every work-group counts all num_rows * TopK pairs itself in SLM and ranks
// its own pairs within their expert in flat pair order (a stable counting
// sort, so all work-groups agree without a global pass), and work-group 0
// writes the whole rows_per_expert. This removes the RowsPerExpertCount
// launch and the zero-fill rows_per_expert needs before it. Its work grows
// with the pair count, so past 512 pairs the count kernel is cheaper (512
// experts, top-10: 6.6 us against 1.9 + 5.6 us at 10 pairs; about even at
// 480 pairs).
template <typename TA, typename TS, int TopK, bool LocalCount = false>
class RemapHiddenStatesFused : public __SYCL_KER_CONFIG_CONVENTION__ {
 public:
  RemapHiddenStatesFused(
      TA* hidden_states,
      TS* hidden_states_scales,
      TA* remapped_hidden_states,
      TS* remapped_hidden_states_scales,
      ExpertMapping expert_map,
      int* unpermuted_row_to_permuted_row,
      int* permuted_row_to_route,
      int* rows_per_expert,
      void* topk_ids,
      bool is_topk_ids_int32,
      const int num_rows,
      const int hidden_size,
      const int block_k,
      const int total_experts_num,
      const int local_experts_num,
      int* expert_scale_desc,
      int* expert_plan)
      : hidden_states(hidden_states),
        hidden_states_scales(hidden_states_scales),
        remapped_hidden_states(remapped_hidden_states),
        remapped_hidden_states_scales(remapped_hidden_states_scales),
        expert_map(expert_map),
        unpermuted_row_to_permuted_row(unpermuted_row_to_permuted_row),
        permuted_row_to_route(permuted_row_to_route),
        rows_per_expert(rows_per_expert),
        topk_ids(topk_ids),
        is_topk_ids_int32(is_topk_ids_int32),
        num_rows(num_rows),
        hidden_size(hidden_size),
        block_k(block_k),
        total_experts_num(total_experts_num),
        local_experts_num(local_experts_num),
        expert_scale_desc(expert_scale_desc),
        expert_plan(expert_plan) {}

  static constexpr int GroupWorkItem = 256;
  static constexpr int WARP_SIZE = 16;
  static constexpr int ElemsPerItem = sizeof(float) * 4 / sizeof(TA);
  static constexpr int EXCLUSIVE_SIZE = 1024;
  static constexpr int LocalCountMaxPairs = 512;

  static inline sycl::nd_range<1> get_nd_range(const int num_rows, const int hidden_size) {
    int local_num = GroupWorkItem;
    if (local_num * ElemsPerItem > hidden_size) {
      local_num = (hidden_size + ElemsPerItem - 1) / ElemsPerItem;
    }
    sycl::range<1> local(local_num);
    sycl::range<1> group(num_rows);
    return sycl::nd_range<1>(local * group, local);
  }

  // int32 SLM entries: the two prefix tables, plus for LocalCount the local
  // expert of every pair and the ranks of this row's pairs.
  static inline int slm_size(const int num_rows, const int local_experts_num) {
    return 2 * (local_experts_num + 1) + (LocalCount ? num_rows * TopK + TopK : 0);
  }

  void sycl_ker_config_convention(sycl::handler& cgh) {
    slm = sycl::local_accessor<int32_t, 1>(sycl::range<1>(slm_size(num_rows, local_experts_num)), cgh);
  }

  void operator() [[sycl::reqd_sub_group_size(WARP_SIZE)]] (sycl::nd_item<1> item) const {
    auto local_id = item.get_local_id(0);
    auto local_range = item.get_local_range(0);
    auto group_id = item.get_group(0);

    int32_t* expert_cumsum_ptr = static_cast<int32_t*>(slm.template get_multi_ptr<sycl::access::decorated::no>().get());

    // Second SLM region: exclusive prefix sum of round_up_4(rows_per_expert),
    // i.e. the per-expert base row of the padded MN-major scale surface. Only
    // populated when that layout is requested.
    const bool padded_scales = expert_scale_desc != nullptr;
    const int desc_len = local_experts_num + 1;
    int32_t* expert_pad_cumsum_ptr = expert_cumsum_ptr + desc_len;
    // LocalCount only: local expert of every pair, ranks of this row's pairs.
    int32_t* pair_expert = expert_pad_cumsum_ptr + desc_len;
    int32_t* pair_rank = pair_expert + num_rows * TopK;

    // Everything that does not depend on the expert prefixes (this row's
    // expert ids and in-expert ranks, the first hidden chunk and the first
    // scales) is loaded before the scan so that those loads overlap it.
    int row = group_id;
    int global_expert_id[TopK];
    int local_expert_id[TopK];

    if (is_topk_ids_int32) {
      auto topk_ids_32 = reinterpret_cast<int32_t*>(topk_ids);
#pragma unroll
      for (int i = 0; i < TopK; ++i) {
        global_expert_id[i] = topk_ids_32[row * TopK + i];
      }
    } else {
      auto topk_ids_64 = reinterpret_cast<int64_t*>(topk_ids);
#pragma unroll
      for (int i = 0; i < TopK; ++i) {
        global_expert_id[i] = topk_ids_64[row * TopK + i];
      }
    }

    int local_row[TopK];
    if constexpr (!LocalCount) {
#pragma unroll
      for (int i = 0; i < TopK; ++i) {
        local_row[i] = unpermuted_row_to_permuted_row[row * TopK + i];
      }
    }

#pragma unroll
    for (int i = 0; i < TopK; ++i) {
      local_expert_id[i] = to_local_expert_id(global_expert_id[i], expert_map);
    }

    using load_type = sycl::vec<TA, ElemsPerItem>;
    auto hidden_states_base = hidden_states + row * static_cast<int64_t>(hidden_size) + local_id * ElemsPerItem;
    const int stride = local_range * ElemsPerItem;
    const bool has_first = local_id * ElemsPerItem < hidden_size;
    load_type first;
    if (has_first) {
      first = *(reinterpret_cast<load_type*>(hidden_states_base));
    }

    const bool with_scales = hidden_states_scales != nullptr && remapped_hidden_states_scales != nullptr;
    const int64_t scaled_hidden_size = with_scales ? hidden_size / block_k : 0;
    const bool has_first_scale = with_scales && padded_scales && local_id < scaled_hidden_size;
    TS first_scale{};
    if (has_first_scale) {
      first_scale = hidden_states_scales[row * scaled_hidden_size + local_id];
    }

    if constexpr (LocalCount) {
      const int pairs = num_rows * TopK;
      for (int i = local_id; i < local_experts_num; i += local_range) {
        expert_cumsum_ptr[i] = 0;
      }
      for (int q = local_id; q < pairs; q += local_range) {
        const int g = is_topk_ids_int32 ? reinterpret_cast<int32_t*>(topk_ids)[q]
                                        : static_cast<int>(reinterpret_cast<int64_t*>(topk_ids)[q]);
        pair_expert[q] = to_local_expert_id(g, expert_map);
      }
      sycl::group_barrier(item.get_group());
      for (int q = local_id; q < pairs; q += local_range) {
        const int e = pair_expert[q];
        if (e != -1) {
          sycl::atomic_ref<
              int,
              sycl::memory_order_relaxed,
              sycl::memory_scope_work_group,
              sycl::access::address_space::local_space>(expert_cumsum_ptr[e])
              .fetch_add(1);
        }
      }
      // Rank of this row's pair i: the earlier pairs of the same expert. One
      // sub-group per pair. A work-group narrower than WARP_SIZE (small
      // hidden sizes) has a partial sub-group, so stride by its real size.
      auto sg = item.get_sub_group();
      const int sg_id = sg.get_group_linear_id();
      const int n_sg = sg.get_group_linear_range();
      const int lane = sg.get_local_linear_id();
      const int lanes = sg.get_local_linear_range();
      for (int i = sg_id; i < TopK; i += n_sg) {
        const int p = row * TopK + i;
        const int e = pair_expert[p];
        int cnt = 0;
        for (int q = lane; q < p; q += lanes) {
          cnt += pair_expert[q] == e;
        }
        cnt = sycl::reduce_over_group(sg, cnt, sycl::plus<int>());
        if (lane == 0) {
          pair_rank[i] = cnt;
        }
      }
      sycl::group_barrier(item.get_group());
    }

    // LocalCount scans the SLM counts in place.
    // Group 0 also writes the plan.
    expert_prefix_scan(
        item,
        LocalCount ? expert_cumsum_ptr : rows_per_expert,
        local_experts_num,
        expert_cumsum_ptr,
        padded_scales ? expert_pad_cumsum_ptr : nullptr,
        padded_scales && group_id == 0 ? expert_plan : nullptr);

    // Every work-group computes the same prefixes; group 0 publishes them so
    // that downstream consumers need neither a scan kernel nor a reorder pass.
    // Row 0 is the source row prefix, row 1 the padded scale row prefix;
    // per-expert row counts and leading dimensions are the successive
    // differences.
    if (group_id == 0) {
      if (padded_scales) {
        for (int i = local_id; i < desc_len; i += local_range) {
          expert_scale_desc[i] = expert_cumsum_ptr[i];
          expert_scale_desc[desc_len + i] = expert_pad_cumsum_ptr[i];
        }
      }
      if constexpr (LocalCount) {
        for (int i = local_id; i < local_experts_num; i += local_range) {
          rows_per_expert[i] = expert_cumsum_ptr[i + 1] - expert_cumsum_ptr[i];
        }
      }
    }
    if constexpr (LocalCount) {
#pragma unroll
      for (int i = 0; i < TopK; ++i) {
        local_row[i] = pair_rank[i];
      }
    }

    int rows_offset[TopK];
    int scale_block_off[TopK];
    int scale_block_ld[TopK];
    int scale_block_rows[TopK];
#pragma unroll
    for (int i = 0; i < TopK; ++i) {
      const int e = local_expert_id[i];
      if (e != -1) {
        rows_offset[i] = local_row[i] + expert_cumsum_ptr[e];
        if (padded_scales) {
          scale_block_off[i] = expert_pad_cumsum_ptr[e];
          scale_block_ld[i] = expert_pad_cumsum_ptr[e + 1] - expert_pad_cumsum_ptr[e];
          scale_block_rows[i] = expert_cumsum_ptr[e + 1] - expert_cumsum_ptr[e];
        } else {
          scale_block_off[i] = 0;
          scale_block_ld[i] = 0;
          scale_block_rows[i] = 0;
        }
      } else {
        rows_offset[i] = -1;
        scale_block_off[i] = 0;
        scale_block_ld[i] = 0;
        scale_block_rows[i] = 0;
      }
    }

    TA* remapped_hidden_states_base[TopK];
#pragma unroll
    for (int i = 0; i < TopK; ++i) {
      remapped_hidden_states_base[i] =
          remapped_hidden_states + rows_offset[i] * static_cast<int64_t>(hidden_size) + local_id * ElemsPerItem;
    }

    if (has_first) {
#pragma unroll
      for (int i = 0; i < TopK; ++i) {
        if (rows_offset[i] == -1) continue;
        *(reinterpret_cast<load_type*>(remapped_hidden_states_base[i])) = first;
      }
    }
    int loop_count = (hidden_size + stride - 1) / stride;
    for (int l = 1; l < loop_count; ++l) {
      if (l * stride + local_id * ElemsPerItem < hidden_size) {
        load_type data = *(reinterpret_cast<load_type*>(hidden_states_base + l * stride));
#pragma unroll
        for (int i = 0; i < TopK; ++i) {
          if (rows_offset[i] == -1) continue;
          *(reinterpret_cast<load_type*>(remapped_hidden_states_base[i] + l * stride)) = data;
        }
      }
    }

    if (with_scales) {
      if (padded_scales) {
        // Scatter directly into the per-expert MN-major, M-padded-to-4 surface
        // consumed by the mxfp grouped-GEMM mainloop, so no separate reorder
        // pass is needed. Element (m_local, k) of expert e lives at
        //   pad_prefix[e] * scale_k + k * round_up_4(rows[e]) + m_local
        for (int k = local_id; k < scaled_hidden_size; k += local_range) {
          TS data = k == local_id ? first_scale : hidden_states_scales[row * scaled_hidden_size + k];
#pragma unroll
          for (int i = 0; i < TopK; ++i) {
            if (rows_offset[i] == -1) continue;
            int64_t dst = static_cast<int64_t>(scale_block_off[i]) * scaled_hidden_size +
                          static_cast<int64_t>(k) * scale_block_ld[i] + local_row[i];
            remapped_hidden_states_scales[dst] = data;
            // The expert's last row also zeroes the column's M padding, so
            // the surface needs no zero fill before this kernel.
            if (local_row[i] == scale_block_rows[i] - 1) {
              for (int m = scale_block_rows[i]; m < scale_block_ld[i]; ++m) {
                remapped_hidden_states_scales[dst + (m - local_row[i])] = TS(0);
              }
            }
          }
        }
      } else {
        loop_count = (scaled_hidden_size + stride - 1) / stride;

        for (int l = 0; l < loop_count; ++l) {
          int start_id = l * stride + local_id * ElemsPerItem;
          int remained_elems = scaled_hidden_size - start_id;

          if (remained_elems >= ElemsPerItem) {
            using scale_load_type = sycl::vec<TS, ElemsPerItem>;
            scale_load_type data;
            data = *(reinterpret_cast<scale_load_type*>(hidden_states_scales + row * scaled_hidden_size + start_id));
#pragma unroll
            for (int i = 0; i < TopK; ++i) {
              int offset = rows_offset[i];
              if (offset == -1) continue;
              *(reinterpret_cast<scale_load_type*>(
                  remapped_hidden_states_scales + offset * scaled_hidden_size + start_id)) = data;
            }
          } else if (remained_elems > 0) {
            TS data[ElemsPerItem];
#pragma unroll
            for (int e = 0; e < remained_elems; ++e) {
              data[e] = hidden_states_scales[row * scaled_hidden_size + start_id + e];
            }

#pragma unroll
            for (int i = 0; i < TopK; ++i) {
              int offset = rows_offset[i];
              if (offset == -1) continue;
#pragma unroll
              for (int e = 0; e < remained_elems; ++e) {
                remapped_hidden_states_scales[offset * scaled_hidden_size + start_id + e] = data[e];
              }
            }
          }
        }
      }
    }

    if (local_id == 0) {
#pragma unroll
      for (int i = 0; i < TopK; ++i) {
        unpermuted_row_to_permuted_row[row * TopK + i] = rows_offset[i];
        if (permuted_row_to_route != nullptr && rows_offset[i] >= 0) {
          permuted_row_to_route[rows_offset[i]] = row * TopK + i;
        }
      }
    }
  }

 private:
  sycl::local_accessor<int32_t, 1> slm;
  TA* hidden_states;
  TS* hidden_states_scales;
  TA* remapped_hidden_states;
  TS* remapped_hidden_states_scales;
  ExpertMapping expert_map;
  int* unpermuted_row_to_permuted_row;
  int* permuted_row_to_route;
  int* rows_per_expert;
  void* topk_ids;
  bool is_topk_ids_int32;
  const int num_rows;
  const int hidden_size;
  const int block_k;
  const int total_experts_num;
  const int local_experts_num;
  int* expert_scale_desc;
  int* expert_plan;
};

template <typename TS>
class ScaleRemap {
 public:
  ScaleRemap(
      TS* hidden_states_scales,
      TS* remapped_hidden_states_scales,
      int* permuted_to_unpermuted_row,
      int* rows_per_expert,
      int* expert_scale_desc,
      const int64_t scaled_hidden_size,
      const int local_experts_num)
      : hidden_states_scales(hidden_states_scales),
        remapped_hidden_states_scales(remapped_hidden_states_scales),
        permuted_to_unpermuted_row(permuted_to_unpermuted_row),
        rows_per_expert(rows_per_expert),
        expert_scale_desc(expert_scale_desc),
        scaled_hidden_size(scaled_hidden_size),
        local_experts_num(local_experts_num) {}

  static constexpr int GroupWorkItem = 64;
  static constexpr int WARP_SIZE = 16;
  // Rows (m) each work-item transposes per column, matches a 16-byte vector.
  static constexpr int ScaleElemsPerItem = sizeof(float) * 4 / sizeof(TS);
  // Columns (k) handled by one work-group. Reading KBlock contiguous scales of
  // a gathered row at once amortizes the per-row gather across KBlock columns
  // (the whole row shares a cache line) instead of touching it one byte per
  // pass. Kept small so the (expert, k-block) grid stays highly parallel.
  static constexpr int KBlock = 4;

  static inline sycl::nd_range<1> get_nd_range(const int64_t scaled_hidden_size, const int local_experts_num) {
    int64_t k_blocks = (scaled_hidden_size + KBlock - 1) / KBlock;
    sycl::range<1> local(GroupWorkItem);
    sycl::range<1> group(static_cast<size_t>(k_blocks) * local_experts_num);
    return sycl::nd_range<1>(local * group, local);
  }

  void operator() [[sycl::reqd_sub_group_size(WARP_SIZE)]] (sycl::nd_item<1> item) const {
    auto local_id = item.get_local_id(0);
    auto local_range = item.get_local_range(0);
    int64_t group_id = static_cast<int64_t>(item.get_group(0));

    int64_t k_blocks = (scaled_hidden_size + KBlock - 1) / KBlock;
    int kb = static_cast<int>(group_id % k_blocks);
    int e = static_cast<int>(group_id / k_blocks);
    int k0 = kb * KBlock;
    int k_cnt = KBlock;
    if (scaled_hidden_size - k0 < KBlock) {
      k_cnt = static_cast<int>(scaled_hidden_size - k0);
    }

    const int desc_len = local_experts_num + 1;
    int raw_base = expert_scale_desc[e];
    int pad_base = expert_scale_desc[desc_len + e];
    int rows_e = rows_per_expert[e];
    int ld = (rows_e + 3) & ~3;

    if (rows_e == 0) return;

    int64_t pad_col_base = static_cast<int64_t>(pad_base) * scaled_hidden_size;
    const bool row_stride_aligned = (scaled_hidden_size % KBlock == 0);

    int m_stride = local_range * ScaleElemsPerItem;
    for (int m_start = local_id * ScaleElemsPerItem; m_start < rows_e; m_start += m_stride) {
      int remained = rows_e - m_start;
      int m_cnt = remained >= ScaleElemsPerItem ? ScaleElemsPerItem : remained;

      // Gather the source row indices for this m-tile once; reused by every
      // column in the k-block.
      int orig_row[ScaleElemsPerItem];
#pragma unroll
      for (int mi = 0; mi < ScaleElemsPerItem; ++mi) {
        if (mi < m_cnt) {
          orig_row[mi] = permuted_to_unpermuted_row[raw_base + m_start + mi];
        }
      }

      if (m_cnt == ScaleElemsPerItem && k_cnt == KBlock) {
        // Fast path: one wide load pulls KBlock contiguous scales per gathered
        // row (amortizing the gather), transpose in registers, then write each
        // column back coalesced along m.
        using read_type = sycl::vec<TS, KBlock>;
        using write_type = sycl::vec<TS, ScaleElemsPerItem>;
        read_type rows[ScaleElemsPerItem];
        if (row_stride_aligned) {
#pragma unroll
          for (int mi = 0; mi < ScaleElemsPerItem; ++mi) {
            rows[mi] = *(reinterpret_cast<read_type*>(
                hidden_states_scales + static_cast<int64_t>(orig_row[mi]) * scaled_hidden_size + k0));
          }
        } else {
#pragma unroll
          for (int mi = 0; mi < ScaleElemsPerItem; ++mi) {
            int64_t src = static_cast<int64_t>(orig_row[mi]) * scaled_hidden_size + k0;
#pragma unroll
            for (int kk = 0; kk < KBlock; ++kk) {
              rows[mi][kk] = hidden_states_scales[src + kk];
            }
          }
        }
#pragma unroll
        for (int kk = 0; kk < KBlock; ++kk) {
          write_type w;
#pragma unroll
          for (int mi = 0; mi < ScaleElemsPerItem; ++mi) {
            w[mi] = rows[mi][kk];
          }
          *(reinterpret_cast<write_type*>(
              remapped_hidden_states_scales + pad_col_base + static_cast<int64_t>(k0 + kk) * ld + m_start)) = w;
        }
      } else {
        // Tail: partial m-tile or partial k-block, scalar fallback.
        for (int kk = 0; kk < k_cnt; ++kk) {
          int64_t dst_col_base = pad_col_base + static_cast<int64_t>(k0 + kk) * ld;
          for (int mi = 0; mi < m_cnt; ++mi) {
            remapped_hidden_states_scales[dst_col_base + m_start + mi] =
                hidden_states_scales[static_cast<int64_t>(orig_row[mi]) * scaled_hidden_size + k0 + kk];
          }
          // Only the tile holding the expert's last row reaches here with
          // padding after it; zero it so no fill is needed beforehand.
          if (m_start + m_cnt == rows_e) {
            for (int m = rows_e; m < ld; ++m) {
              remapped_hidden_states_scales[dst_col_base + m] = TS(0);
            }
          }
        }
      }
    }
  }

 private:
  TS* hidden_states_scales;
  TS* remapped_hidden_states_scales;
  int* permuted_to_unpermuted_row;
  int* rows_per_expert;
  int* expert_scale_desc;
  const int64_t scaled_hidden_size;
  const int local_experts_num;
};

template <typename TA, typename TS, int TopK>
void RemapHiddenStatesLauncher(
    TA* hidden_states,
    TS* hidden_states_scales,
    TA* remapped_hidden_states,
    TS* remapped_hidden_states_scales,
    ExpertMapping expert_map,
    int* rows_per_expert,
    int* expert_cumsum,
    int* unpermuted_row_to_permuted_row,
    int* permuted_to_unpermuted_row,
    int* permuted_row_to_route,
    void* topk_ids,
    bool is_topk_ids_int32,
    const int num_rows,
    const int hidden_size,
    const int block_k,
    const int total_experts_num,
    const int local_experts_num,
    int* expert_scale_desc,
    int* expert_plan,
    bool use_split,
    sycl::queue& queue) {
  TORCH_CHECK(
      (local_experts_num <= ExpertCumsum::EXCLUSIVE_SIZE), "local_experts_num exceeds the maximum supported number");
  TORCH_CHECK(
      (hidden_size % RemapHiddenStates<TA, TS, TopK>::ElemsPerItem == 0),
      "hidden_size must be divisible by ElemsPerItem");

  // rows_per_expert is an output: every path below writes all of it, so the
  // caller need not zero it.
  if (num_rows == 0) {
    queue.memset(rows_per_expert, 0, local_experts_num * sizeof(int));
    if (expert_scale_desc != nullptr) {
      queue.memset(expert_scale_desc, 0, 2 * (local_experts_num + 1) * sizeof(int));
    }
    if (expert_plan != nullptr) {
      queue.memset(expert_plan + 4 * local_experts_num, 0, 2 * sizeof(int));
    }
    return;
  }

  using LocalCountKernel = RemapHiddenStatesFused<TA, TS, TopK, true>;
  if (!use_split && num_rows * TopK <= LocalCountKernel::LocalCountMaxPairs) {
    const auto nd_range = LocalCountKernel::get_nd_range(num_rows, hidden_size);
    sycl_kernel_submit(
        nd_range.get_global_range(),
        nd_range.get_local_range(),
        queue,
        LocalCountKernel{
            hidden_states,
            hidden_states_scales,
            remapped_hidden_states,
            remapped_hidden_states_scales,
            expert_map,
            unpermuted_row_to_permuted_row,
            permuted_row_to_route,
            rows_per_expert,
            topk_ids,
            is_topk_ids_int32,
            num_rows,
            hidden_size,
            block_k,
            total_experts_num,
            local_experts_num,
            expert_scale_desc,
            expert_plan});
    return;
  }

  queue.memset(rows_per_expert, 0, local_experts_num * sizeof(int));
  const auto count_range = RowsPerExpertCount::get_nd_range(num_rows, TopK);
  sycl_kernel_submit(
      count_range.get_global_range(),
      count_range.get_local_range(),
      queue,
      RowsPerExpertCount{
          expert_map,
          rows_per_expert,
          topk_ids,
          is_topk_ids_int32,
          unpermuted_row_to_permuted_row,
          num_rows,
          TopK,
          local_experts_num});

  if (!use_split) {
    // Fused 2-kernel path: compute the cumsum in SLM and scatter scales inline,
    // avoiding the split path's prefix, mapping, and scale-remap launches.
    using FusedKernel = RemapHiddenStatesFused<TA, TS, TopK>;
    const auto nd_range = FusedKernel::get_nd_range(num_rows, hidden_size);
    sycl_kernel_submit(
        nd_range.get_global_range(),
        nd_range.get_local_range(),
        queue,
        FusedKernel{
            hidden_states,
            hidden_states_scales,
            remapped_hidden_states,
            remapped_hidden_states_scales,
            expert_map,
            unpermuted_row_to_permuted_row,
            permuted_row_to_route,
            rows_per_expert,
            topk_ids,
            is_topk_ids_int32,
            num_rows,
            hidden_size,
            block_k,
            total_experts_num,
            local_experts_num,
            expert_scale_desc,
            expert_plan});
    return;
  }

  const auto cumsum_range = ExpertCumsum::get_nd_range(local_experts_num);
  sycl_kernel_submit(
      cumsum_range.get_global_range(),
      cumsum_range.get_local_range(),
      queue,
      ExpertCumsum{rows_per_expert, expert_cumsum, local_experts_num, expert_scale_desc, expert_plan});

  sycl_kernel_submit(
      sycl::range<1>(num_rows * TopK),
      queue,
      FinalizeRowMapping{
          expert_map,
          unpermuted_row_to_permuted_row,
          permuted_to_unpermuted_row,
          permuted_row_to_route,
          expert_cumsum,
          topk_ids,
          is_topk_ids_int32,
          TopK});

  const auto copy_range = RemapHiddenStates<TA, TS, TopK>::get_nd_range(num_rows, hidden_size);
  sycl_kernel_submit(
      copy_range.get_global_range(),
      copy_range.get_local_range(),
      queue,
      RemapHiddenStates<TA, TS, TopK>{
          hidden_states,
          hidden_states_scales,
          remapped_hidden_states,
          remapped_hidden_states_scales,
          unpermuted_row_to_permuted_row,
          hidden_size,
          block_k,
          expert_scale_desc});

  if (expert_scale_desc != nullptr) {
    int64_t scaled_hidden_size = hidden_size / block_k;
    const auto scale_range = ScaleRemap<TS>::get_nd_range(scaled_hidden_size, local_experts_num);
    sycl_kernel_submit(
        scale_range.get_global_range(),
        scale_range.get_local_range(),
        queue,
        ScaleRemap<TS>{
            hidden_states_scales,
            remapped_hidden_states_scales,
            permuted_to_unpermuted_row,
            rows_per_expert,
            expert_scale_desc,
            scaled_hidden_size,
            local_experts_num});
  }
}

}  // namespace moe
}  // namespace sgl_kernel
