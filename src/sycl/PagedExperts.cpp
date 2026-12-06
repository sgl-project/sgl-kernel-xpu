// Paged experts (SGLang --enable-paged-experts): the per-step residency decision and the expert
// page-in for a layer whose experts live in a pinned host store with K resident GPU slots. Same
// contract as SGLang's CUDA kernels (python/sglang/kernels/jit/csrc/moe/paged_experts.cuh), plan
// for plan. The gather reads the plan's length on the device and neither syncs with the host, so a
// captured decode step pages experts in replay.

#include <ATen/ATen.h>
#include <c10/xpu/XPUStream.h>
#include <torch/all.h>

#include <cstdint>
#include <limits>
#include <sycl/sycl.hpp>

#include "SYCLHelpers.h"
#include "Utils.h"
#include "sgl_kernel_export.h"

namespace {

constexpr int kDecideThreads = 256;
constexpr int kDecideSubGroupSize = 16;
constexpr int kGatherThreads = 256;
// Below every slot (>= 0) and the -1 of a missing expert while T < 2**30 - 1: an entry marks its
// missing expert with `entry - kMark`, the first entry's mark staying.
constexpr int kMark = 1 << 30;
constexpr int64_t kNotCandidate = std::numeric_limits<int64_t>::max();

// Work-items share state only through local memory, and each global value one reads is staged there
// before the first barrier (the step by work-item 0 alone), so barriers fence local memory only.
inline void local_barrier(sycl::nd_item<1> item) {
  item.barrier(sycl::access::fence_space::local_space);
}

inline int64_t next_power_of_two(int64_t x) {
  int64_t p = 1;
  while (p < x)
    p <<= 1;
  return p;
}

// One work-group, the state staged in local memory. The serial definition (each missing expert, in
// entry order, evicts the least recently used slot the step does not use) is computed in parallel:
// an eviction stamps only its own victim, so the k-th distinct missing expert takes the k-th
// candidate slot in (last use, slot) order, which a bitonic sort of the slots' keys gives.
struct PagedExpertsDecideKernel : public __SYCL_KER_CONFIG_CONVENTION__ {
  PagedExpertsDecideKernel(
      const int32_t* topk,
      const float* weights,
      int T,
      int E,
      int K,
      int P,
      int32_t* step,
      int32_t* slot_expert,
      int32_t* expert_slot,
      int32_t* slot_lastuse,
      int32_t* src,
      int32_t* dst,
      int32_t* count,
      int32_t* run_ids,
      float* run_w)
      : topk_(topk),
        weights_(weights),
        T_(T),
        E_(E),
        K_(K),
        P_(P),
        step_(step),
        slot_expert_(slot_expert),
        expert_slot_(expert_slot),
        slot_lastuse_(slot_lastuse),
        src_(src),
        dst_(dst),
        count_(count),
        run_ids_(run_ids),
        run_w_(run_w) {}

  // expert_slot[E], slot_expert[K], slot_lastuse[K], topk[T], page-ins[K], the step (int32), then
  // the sort keys [P] (int64, P: K up to a power of two).
  static int64_t local_bytes(int64_t T, int64_t E, int64_t K, int64_t P) {
    return (E + 3 * K + T + 1) * static_cast<int64_t>(sizeof(int32_t)) + P * static_cast<int64_t>(sizeof(int64_t));
  }

  void sycl_ker_config_convention(sycl::handler& cgh) {
    state_ = sycl::local_accessor<int32_t, 1>(sycl::range<1>(E_ + 3 * K_ + T_ + 1), cgh);
    keys_ = sycl::local_accessor<int64_t, 1>(sycl::range<1>(P_), cgh);
  }

  // Bitonic, ascending, by the whole work-group.
  void sort_keys(sycl::nd_item<1> item, int64_t* keys) const {
    const int tid = item.get_local_id(0);
    const int threads = item.get_local_range(0);
    for (int width = 2; width <= P_; width <<= 1) {
      for (int stride = width >> 1; stride > 0; stride >>= 1) {
        for (int t = tid; t < P_ / 2; t += threads) {
          const int lo = 2 * t - (t & (stride - 1));
          const int64_t a = keys[lo], b = keys[lo + stride];
          if ((a > b) == ((lo & width) == 0)) {
            keys[lo] = b;
            keys[lo + stride] = a;
          }
        }
        local_barrier(item);
      }
    }
  }

  [[sycl::reqd_sub_group_size(kDecideSubGroupSize)]] void operator()(sycl::nd_item<1> item) const {
    int32_t* s_expert_slot = state_.get_multi_ptr<sycl::access::decorated::no>().get();
    int32_t* s_slot_expert = s_expert_slot + E_;
    int32_t* s_lastuse = s_slot_expert + K_;
    int32_t* s_topk = s_lastuse + K_;
    int32_t* s_pagein = s_topk + T_;
    int32_t* s_now = s_pagein + K_;
    int64_t* s_keys = keys_.get_multi_ptr<sycl::access::decorated::no>().get();

    const auto group = item.get_group();
    const int tid = item.get_local_id(0);
    const int threads = item.get_local_range(0);

    for (int i = tid; i < K_; i += threads) {
      s_slot_expert[i] = slot_expert_[i];
      s_lastuse[i] = slot_lastuse_[i];
    }
    for (int i = tid; i < E_; i += threads)
      s_expert_slot[i] = expert_slot_[i];
    for (int i = tid; i < T_; i += threads)
      s_topk[i] = topk_[i];
    if (tid == 0) s_now[0] = *step_ + 1;
    local_barrier(item);
    const int now = s_now[0];

    // Stamp the slots of the resident experts the step uses; mark each missing one.
    for (int i = tid; i < T_; i += threads) {
      const int e = s_topk[i];
      if (e < 0 || e >= E_) continue;
      const int s = s_expert_slot[e];
      if (s >= 0) {
        s_lastuse[s] = now;
      } else {
        sycl::atomic_ref<
            int32_t,
            sycl::memory_order::relaxed,
            sycl::memory_scope::work_group,
            sycl::access::address_space::local_space>(s_expert_slot[e])
            .fetch_min(i - kMark);
      }
    }
    local_barrier(item);

    // The page-ins: each missing expert at its first entry, in entry order.
    auto first = [&](int i) {
      const int e = i < T_ ? s_topk[i] : -1;
      return (e >= 0 && e < E_ && s_expert_slot[e] == i - kMark) ? 1 : 0;
    };
    int n = 0;
    for (int i = tid; i < T_; i += threads)
      n += first(i);
    n = sycl::reduce_over_group(group, n, sycl::plus<int>());
    if (n > 0) {  // most decode steps page nothing
      for (int base = 0, pos = 0; base < T_; base += threads) {
        const int f = first(base + tid);
        const int at = pos + sycl::exclusive_scan_over_group(group, f, sycl::plus<int>());
        if (f) s_pagein[at] = s_topk[base + tid];
        pos += sycl::reduce_over_group(group, f, sycl::plus<int>());
      }

      // The victims: the first candidate slots (unused this step) in (last use, slot) order.
      int candidates = 0;
      for (int s = tid; s < P_; s += threads) {
        const bool candidate = s < K_ && s_lastuse[s] != now;
        candidates += candidate ? 1 : 0;
        s_keys[s] = candidate ? static_cast<int64_t>(s_lastuse[s]) * (int64_t{1} << 32) + s : kNotCandidate;
      }
      candidates = sycl::reduce_over_group(group, candidates, sycl::plus<int>());
      local_barrier(item);
      sort_keys(item, s_keys);

      // Evict, then page in. Fewer candidates than page-ins (a step stamped past its counter)
      // leaves the rest missing, as the serial definition skips them.
      const int planned = sycl::min(n, candidates);
      for (int j = tid; j < planned; j += threads) {
        const int old = s_slot_expert[static_cast<int>(s_keys[j] & 0xffffffff)];
        if (old >= 0) s_expert_slot[old] = -1;
      }
      local_barrier(item);
      for (int j = tid; j < n; j += threads) {
        const int e = s_pagein[j];
        if (j >= planned) {
          s_expert_slot[e] = -1;
          continue;
        }
        const int v = static_cast<int>(s_keys[j] & 0xffffffff);
        s_slot_expert[v] = e;
        s_expert_slot[e] = v;
        s_lastuse[v] = now;
        src_[j] = e;
        dst_[j] = v;
      }
      n = planned;
      local_barrier(item);
    }
    if (tid == 0) {
      *count_ = n;
      *step_ = now;
    }

    for (int i = tid; i < T_; i += threads) {
      const int e = s_topk[i];
      const int s = (e < 0 || e >= E_) ? -1 : s_expert_slot[e];
      run_ids_[i] = s >= 0 ? s : 0;
      run_w_[i] = s >= 0 ? weights_[i] : 0.f;
    }
    // Without a page-in both slot maps are as staged: only the resident experts' last uses moved.
    if (n > 0) {
      for (int i = tid; i < K_; i += threads)
        slot_expert_[i] = s_slot_expert[i];
      for (int i = tid; i < E_; i += threads)
        expert_slot_[i] = s_expert_slot[i];
    }
    for (int i = tid; i < K_; i += threads)
      slot_lastuse_[i] = s_lastuse[i];
  }

  const int32_t* topk_;
  const float* weights_;
  int T_, E_, K_, P_;
  int32_t* step_;
  int32_t* slot_expert_;
  int32_t* expert_slot_;
  int32_t* slot_lastuse_;
  int32_t* src_;
  int32_t* dst_;
  int32_t* count_;
  int32_t* run_ids_;
  float* run_w_;
  sycl::local_accessor<int32_t, 1> state_;
  sycl::local_accessor<int64_t, 1> keys_;
};

// Rows src[i] of the store at `host` into rows dst[i] of the table at `gpu`, `row` units each.
template <typename Unit>
inline void copy_rows(
    int64_t host,
    int64_t gpu,
    int64_t row,
    const int32_t* src,
    const int32_t* dst,
    int n,
    int64_t tid,
    int64_t stride) {
  for (int i = 0; i < n; ++i) {
    const Unit* from = reinterpret_cast<const Unit*>(host) + static_cast<int64_t>(src[i]) * row;
    Unit* to = reinterpret_cast<Unit*>(gpu) + static_cast<int64_t>(dst[i]) * row;
    for (int64_t j = tid; j < row; j += stride)
      to[j] = from[j];
  }
}

struct PagedExpertsGatherKernel {
  void operator()(sycl::nd_item<1> item) const {
    const int n = *count_;
    if (n == 0) return;  // most decode steps page nothing
    const int64_t tid = item.get_global_linear_id();
    const int64_t stride = item.get_global_range(0);
    for (int p = 0; p < P_; ++p) {
      const int64_t host = hosts_[p], gpu = gpus_[p], bytes = row_bytes_[p];
      // Each tensor in the widest unit its row size and both base addresses allow.
      const int64_t align = host | gpu | bytes;
      if ((align & 15) == 0) {
        copy_rows<sycl::vec<uint32_t, 4>>(host, gpu, bytes / 16, src_, dst_, n, tid, stride);
      } else if ((align & 7) == 0) {
        copy_rows<uint64_t>(host, gpu, bytes / 8, src_, dst_, n, tid, stride);
      } else if ((align & 3) == 0) {
        copy_rows<uint32_t>(host, gpu, bytes / 4, src_, dst_, n, tid, stride);
      } else if ((align & 1) == 0) {
        copy_rows<uint16_t>(host, gpu, bytes / 2, src_, dst_, n, tid, stride);
      } else {
        copy_rows<uint8_t>(host, gpu, bytes, src_, dst_, n, tid, stride);
      }
    }
  }

  const int64_t* hosts_;
  const int64_t* gpus_;
  const int64_t* row_bytes_;
  int P_;
  const int32_t* src_;
  const int32_t* dst_;
  const int32_t* count_;
};

}  // namespace

// Makes every expert in topk [T] (int32 routed ids, outside [0, E) = padding, T <= K) resident in
// the K slots, LRU: keeps the resident ones and gives each missing one, in entry order, the least
// recently used slot the step does not use (lowest slot on ties). Moves the residency state in place
// (step [1], slot_expert and slot_lastuse [K], expert_slot [E]; all int32), writes the page-in plan
// to src / dst [K] (expert -> slot) and its length to count [1], and each entry's slot and weight
// (from weights [T] float32) to run_ids [T] int32 / run_w [T] float32; padding gets slot 0, weight 0.
SGL_KERNEL_EXPORT void paged_experts_decide(
    const at::Tensor& topk,
    const at::Tensor& weights,
    at::Tensor& step,
    at::Tensor& slot_expert,
    at::Tensor& expert_slot,
    at::Tensor& slot_lastuse,
    at::Tensor& src,
    at::Tensor& dst,
    at::Tensor& count,
    at::Tensor& run_ids,
    at::Tensor& run_w) {
  const int64_t T = topk.numel(), E = expert_slot.numel(), K = slot_expert.numel();
  CHECK_INPUT(1, at::kInt, topk);
  CHECK_INPUT(1, at::kFloat, weights);
  CHECK_INPUT(1, at::kInt, step);
  CHECK_INPUT(1, at::kInt, slot_expert);
  CHECK_INPUT(1, at::kInt, expert_slot);
  CHECK_INPUT(1, at::kInt, slot_lastuse);
  CHECK_INPUT(1, at::kInt, src);
  CHECK_INPUT(1, at::kInt, dst);
  CHECK_INPUT(1, at::kInt, count);
  CHECK_INPUT(1, at::kInt, run_ids);
  CHECK_INPUT(1, at::kFloat, run_w);
  for (const at::Tensor& t : {weights, step, slot_expert, expert_slot, slot_lastuse, src, dst, count, run_ids, run_w})
    TORCH_CHECK(t.device() == topk.device(), "paged_experts_decide: every tensor must be on ", topk.device());
  CHECK_SHAPE(weights, T);
  CHECK_SHAPE(run_ids, T);
  CHECK_SHAPE(run_w, T);
  CHECK_SHAPE(slot_lastuse, K);
  CHECK_SHAPE(src, K);
  CHECK_SHAPE(dst, K);
  CHECK_SHAPE(step, 1);
  CHECK_SHAPE(count, 1);
  // Every routed entry needs its own slot, at worst.
  TORCH_CHECK(T <= K, "paged_experts_decide needs at most K=", K, " routed entries, got ", T);
  // The state is staged in one work-group's local memory.
  const int64_t P = next_power_of_two(K);
  const int64_t local_bytes = PagedExpertsDecideKernel::local_bytes(T, E, K, P);
  TORCH_CHECK(
      local_bytes <= dpcppLocalMemSize(topk.device().index()),
      "paged_experts_decide: E=",
      E,
      ", K=",
      K,
      ", T=",
      T,
      " need ",
      local_bytes,
      " bytes of local memory, more than the device has");

  auto queue = at::xpu::getCurrentXPUStream().queue();
  PagedExpertsDecideKernel kernel(
      topk.data_ptr<int32_t>(),
      weights.data_ptr<float>(),
      static_cast<int>(T),
      static_cast<int>(E),
      static_cast<int>(K),
      static_cast<int>(P),
      step.data_ptr<int32_t>(),
      slot_expert.data_ptr<int32_t>(),
      expert_slot.data_ptr<int32_t>(),
      slot_lastuse.data_ptr<int32_t>(),
      src.data_ptr<int32_t>(),
      dst.data_ptr<int32_t>(),
      count.data_ptr<int32_t>(),
      run_ids.data_ptr<int32_t>(),
      run_w.data_ptr<float>());
  sycl_kernel_submit(kDecideThreads, kDecideThreads, queue, kernel);
}

// Copies expert src[i] into slot dst[i] for i < count[0] (read on the device), for each of the P
// paged tensors: hosts / gpus / row_bytes [P] int64 hold the device-readable address of its expert
// store (USM host memory, E rows), the address of its K-slot GPU table, and its bytes per expert.
// Any row size and alignment; the caller keeps src / dst within the stores and tables. The grid is
// `blocks` work-groups: a copy beside compute takes fewer.
SGL_KERNEL_EXPORT void paged_experts_gather(
    const at::Tensor& hosts,
    at::Tensor& gpus,
    const at::Tensor& row_bytes,
    const at::Tensor& src,
    const at::Tensor& dst,
    const at::Tensor& count,
    int64_t blocks) {
  const int64_t P = hosts.numel();
  CHECK_INPUT(1, at::kLong, hosts);
  CHECK_INPUT(1, at::kLong, gpus);
  CHECK_INPUT(1, at::kLong, row_bytes);
  CHECK_INPUT(1, at::kInt, src);
  CHECK_INPUT(1, at::kInt, dst);
  CHECK_INPUT(1, at::kInt, count);
  for (const at::Tensor& t : {gpus, row_bytes, src, dst, count})
    TORCH_CHECK(t.device() == hosts.device(), "paged_experts_gather: every tensor must be on ", hosts.device());
  CHECK_SHAPE(gpus, P);
  CHECK_SHAPE(row_bytes, P);
  CHECK_SHAPE(dst, src.numel());
  CHECK_SHAPE(count, 1);
  TORCH_CHECK(blocks >= 1 && blocks <= 4096, "paged_experts_gather: blocks out of range: ", blocks);

  auto queue = at::xpu::getCurrentXPUStream().queue();
  PagedExpertsGatherKernel kernel{
      hosts.data_ptr<int64_t>(),
      gpus.data_ptr<int64_t>(),
      row_bytes.data_ptr<int64_t>(),
      static_cast<int>(P),
      src.data_ptr<int32_t>(),
      dst.data_ptr<int32_t>(),
      count.data_ptr<int32_t>()};
  sycl_kernel_submit(blocks * kGatherThreads, kGatherThreads, queue, kernel);
}
