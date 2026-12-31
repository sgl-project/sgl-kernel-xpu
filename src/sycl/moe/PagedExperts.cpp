// Paged experts (SGLang --enable-paged-experts): the per-step residency decision and the expert
// page-in for a layer whose experts live in a pinned host store with K resident GPU slots. Same
// contract as SGLang's CUDA kernels (python/sglang/kernels/jit/csrc/moe/paged_experts.cuh), plan
// for plan. The gather reads the plan's length on the device and neither syncs with the host, so a
// captured decode step pages experts in replay.

#include <ATen/ATen.h>
#include <c10/xpu/XPUStream.h>
#include <torch/all.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <sycl/sycl.hpp>
#include <unordered_map>

#include "sgl_kernel_export.h"
#include "sycl/SYCLHelpers.h"
#include "sycl/Utils.h"

namespace {

constexpr int kDecideThreads = 256;
constexpr int kDecideSubGroupSize = 16;
// B60: 256 makes an empty plan (most steps) slower and no copy faster.
constexpr int kGatherThreads = 128;
// Below every slot (>= 0) and the -1 of a missing expert while T < 2**30 - 1: an entry marks its
// missing expert with `entry - kMark`, the first entry's mark staying.
constexpr int kMark = 1 << 30;

using SubGroup = sycl::sub_group;

// Work-items share state only through local memory: each global value one reads is staged there
// before the first barrier, and each global location is written by one work-item (a stamped slot's
// last use: by atomic stores of one value), so barriers fence local memory only.
inline void local_barrier(sycl::nd_item<1> item) {
  item.barrier(sycl::access::fence_space::local_space);
}

inline int ceil_div(int a, int b) {
  return (a + b - 1) / b;
}

inline int round_up(int a, int b) {
  return ceil_div(a, b) * b;
}

// The first entries among the first `chunks` sub-group chunks of the entries, from their ballots.
inline int count_firsts(SubGroup sg, const uint32_t* ballots, int chunks) {
  const int lane = sg.get_local_linear_id();
  int n = 0;
  for (int c = 0; c < chunks; c += kDecideSubGroupSize)
    n += c + lane < chunks ? sycl::popcount(ballots[c + lane]) : 0;
  return sycl::reduce_over_group(sg, n, sycl::plus<int>());
}

// One work-group, the state staged in local memory. The step is a chain of short phases, so it costs
// what its barriers and dependent loads do: two barriers, four when it pages, and no work-group
// collective (one costs as much as several barriers). The serial definition (each missing expert, in
// entry order, evicts the least recently used slot the step does not use) is computed in parallel:
// an eviction stamps only its own victim, so the k-th distinct missing expert takes the candidate
// slot of rank k in (last use, slot) order.
struct PagedExpertsDecideKernel : public __SYCL_KER_CONFIG_CONVENTION__ {
  PagedExpertsDecideKernel(
      const int32_t* topk,
      const float* weights,
      int T,
      int E,
      int K,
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
        step_(step),
        slot_expert_(slot_expert),
        expert_slot_(expert_slot),
        slot_lastuse_(slot_lastuse),
        src_(src),
        dst_(dst),
        count_(count),
        run_ids_(run_ids),
        run_w_(run_w) {}

  // expert_slot[E], slot_expert[K], slot_lastuse[K up to a multiple of 16], the candidates by rank
  // [K], topk[T], the first entries' ballots [T / 16], the step, whether an expert is missing and the
  // page-ins (int32), then weights[T] (float).
  static int64_t local_ints(int64_t T, int64_t E, int64_t K) {
    return E + 2 * K + round_up(K, kDecideSubGroupSize) + T + ceil_div(T, kDecideSubGroupSize) + 3;
  }
  static int64_t local_floats(int64_t T) {
    return T > 0 ? T : 1;  // a local accessor holds at least one element
  }
  static int64_t local_bytes(int64_t T, int64_t E, int64_t K) {
    return local_ints(T, E, K) * static_cast<int64_t>(sizeof(int32_t)) +
           local_floats(T) * static_cast<int64_t>(sizeof(float));
  }

  void sycl_ker_config_convention(sycl::handler& cgh) {
    state_ = sycl::local_accessor<int32_t, 1>(sycl::range<1>(local_ints(T_, E_, K_)), cgh);
    weights_local_ = sycl::local_accessor<float, 1>(sycl::range<1>(local_floats(T_)), cgh);
  }

  // s_rank[r]: the candidate slot (unused this step) of rank r by (last use, slot). A slot counts the
  // candidates before it, 16 slots' last uses at a time broadcast within the sub-group, with one
  // 32-bit compare each (a slot in an earlier chunk ties into it, so the limit there is `mine + 1`),
  // then the ties from the earlier lanes of its own chunk. The other slots' last uses are INT_MAX,
  // below no limit (a last use is a step, below INT_MAX).
  void rank_candidates(SubGroup sg, int threads, int now, const int32_t* s_lastuse, int32_t* s_rank) const {
    constexpr int kNone = std::numeric_limits<int>::max();
    const int lane = sg.get_local_linear_id();
    const int slots = round_up(K_, kDecideSubGroupSize);  // the padding's last use is `now`
    for (int base = sg.get_group_linear_id() * kDecideSubGroupSize; base < slots; base += threads) {
      const int used = s_lastuse[base + lane];
      const int mine = used != now ? used : kNone - 1;  // a non-candidate's count is not used
      int rank = 0;
      for (int k0 = 0; k0 < slots; k0 += kDecideSubGroupSize) {
        const int t = s_lastuse[k0 + lane];
        const int theirs = t != now ? t : kNone;
        const int limit = k0 < base ? mine + 1 : mine;
#pragma unroll
        for (int l = 0; l < kDecideSubGroupSize; ++l)
          rank += sycl::select_from_group(sg, theirs, l) < limit ? 1 : 0;
      }
      // Bit l: lane l is before this one (a compare per lane against the lane id runs out of flags).
      // Ties compare last uses: a stamped lane's is `now`, never a candidate's.
      const uint32_t before = (1u << lane) - 1u;
#pragma unroll
      for (int l = 0; l < kDecideSubGroupSize; ++l)
        rank += ((before >> l) & 1u) & (sycl::select_from_group(sg, used, l) == used ? 1u : 0u);
      if (used != now && base + lane < K_) s_rank[rank] = base + lane;
    }
  }

  [[sycl::reqd_sub_group_size(kDecideSubGroupSize)]] void operator()(sycl::nd_item<1> item) const {
    int32_t* s_expert_slot = state_.get_multi_ptr<sycl::access::decorated::no>().get();
    int32_t* s_slot_expert = s_expert_slot + E_;
    int32_t* s_lastuse = s_slot_expert + K_;
    int32_t* s_rank = s_lastuse + round_up(K_, kDecideSubGroupSize);
    int32_t* s_topk = s_rank + K_;
    uint32_t* s_ballots = reinterpret_cast<uint32_t*>(s_topk + T_);
    int32_t* s_now = s_topk + T_ + ceil_div(T_, kDecideSubGroupSize);
    int32_t* s_missing = s_now + 1;
    int32_t* s_pageins = s_now + 2;
    float* s_weights = weights_local_.get_multi_ptr<sycl::access::decorated::no>().get();

    const SubGroup sg = item.get_sub_group();
    const int tid = item.get_local_id(0);
    const int threads = item.get_local_range(0);
    const int lane = sg.get_local_linear_id();
    const int sg_base = sg.get_group_linear_id() * kDecideSubGroupSize;

    // One loop, every load before the stores, so a work-item waits for its loads once.
    const int step = tid == 0 ? *step_ : 0;
    for (int i = tid; i < sycl::max(E_, K_); i += threads) {
      int se = 0, used = 0, es = 0, e = 0;
      float w = 0.f;
      if (i < K_) {
        se = slot_expert_[i];
        used = slot_lastuse_[i];
      }
      if (i < E_) es = expert_slot_[i];
      if (i < T_) {
        e = topk_[i];
        w = weights_[i];
      }
      if (i < K_) {
        s_slot_expert[i] = se;
        s_lastuse[i] = used;
        s_rank[i] = -1;
      }
      if (i < E_) s_expert_slot[i] = es;
      if (i < T_) {
        s_topk[i] = e;
        s_weights[i] = w;
      }
    }
    if (tid == 0) {
      s_now[0] = step + 1;
      s_missing[0] = 0;
      s_pageins[0] = 0;
    }
    local_barrier(item);
    const int now = s_now[0];

    for (int i = K_ + tid; i < round_up(K_, kDecideSubGroupSize); i += threads)
      s_lastuse[i] = now;
    // Stamp the slots of the resident experts the step uses, which keep them: their entries' outputs
    // are final (padding: slot 0, weight 0), and the entries are dropped. Mark each missing expert.
    // Entries routed to one expert run this together: they read its slot while others mark it, or all
    // stamp its slot with `now`, so those accesses are atomic.
    using LocalRef = sycl::atomic_ref<
        int32_t,
        sycl::memory_order::relaxed,
        sycl::memory_scope::work_group,
        sycl::access::address_space::local_space>;
    using GlobalRef = sycl::atomic_ref<
        int32_t,
        sycl::memory_order::relaxed,
        sycl::memory_scope::work_group,
        sycl::access::address_space::global_space>;
    for (int i = tid; i < T_; i += threads) {
      const int e = s_topk[i];
      const int s = (e < 0 || e >= E_) ? 0 : LocalRef(s_expert_slot[e]).load();
      if (s >= 0) {
        const bool routed = e >= 0 && e < E_;
        if (routed) {
          LocalRef(s_lastuse[s]).store(now);
          GlobalRef(slot_lastuse_[s]).store(now);
        }
        run_ids_[i] = s;
        run_w_[i] = routed ? s_weights[i] : 0.f;
        s_topk[i] = -1;  // done
      } else {
        LocalRef(s_expert_slot[e]).fetch_min(i - kMark);
        LocalRef(s_missing[0]).store(1);
      }
    }
    local_barrier(item);
    if (s_missing[0] == 0) {  // most decode steps page nothing
      if (tid == 0) {
        *count_ = 0;
        *step_ = now;
      }
      return;
    }

    rank_candidates(sg, threads, now, s_lastuse, s_rank);
    // The page-ins: each missing expert at its first entry, in entry order.
    for (int base = sg_base; base < T_; base += threads) {
      const int i = base + lane;
      const int e = i < T_ ? s_topk[i] : -1;
      const bool first = e >= 0 && s_expert_slot[e] == i - kMark;
      uint32_t ballot = 0;
      sycl::ext::oneapi::group_ballot(sg, first).extract_bits(ballot);
      if (lane == 0) {
        s_ballots[base / kDecideSubGroupSize] = ballot;
        LocalRef(s_pageins[0]).fetch_add(sycl::popcount(ballot));
      }
    }
    local_barrier(item);
    // Page-in j takes the candidate of rank j; with fewer candidates than page-ins (a step stamped
    // past its counter) the rest stay missing, as the serial definition skips them. A victim's expert
    // is not routed this step (its slot would be stamped), so no page-in: evictions and page-ins write
    // different entries, and only the page-ins' local entries are read again.
    for (int base = sg_base; base < T_; base += threads) {
      const int i = base + lane;
      const uint32_t ballot = s_ballots[base / kDecideSubGroupSize];
      const int j =
          count_firsts(sg, s_ballots, base / kDecideSubGroupSize) + sycl::popcount(ballot & ((1u << lane) - 1u));
      if (i >= T_ || !((ballot >> lane) & 1u)) continue;
      const int e = s_topk[i];
      const int v = s_rank[j];
      s_expert_slot[e] = v;  // -1: stays missing
      if (v < 0) continue;
      const int old = s_slot_expert[v];
      if (old >= 0) expert_slot_[old] = -1;
      slot_expert_[v] = e;
      expert_slot_[e] = v;
      slot_lastuse_[v] = now;
      src_[j] = e;
      dst_[j] = v;
    }
    if (tid == 0) {
      int n = s_pageins[0];
      while (n > 0 && s_rank[n - 1] < 0)  // the candidates are ranks 0, 1, ...
        --n;
      *count_ = n;
      *step_ = now;
    }
    local_barrier(item);
    for (int i = tid; i < T_; i += threads) {  // the missing experts' entries
      const int e = s_topk[i];
      if (e < 0) continue;
      const int s = s_expert_slot[e];
      run_ids_[i] = s >= 0 ? s : 0;
      run_w_[i] = s >= 0 ? s_weights[i] : 0.f;
    }
  }

  const int32_t* topk_;
  const float* weights_;
  int T_, E_, K_;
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
  sycl::local_accessor<float, 1> weights_local_;
};

// Rows src[i] of the store at `host` into rows dst[i] of the table at `gpu`, `row` units each, for
// i = first, first + step, ... < n.
template <typename Unit>
inline void copy_rows(
    int64_t host,
    int64_t gpu,
    int64_t row,
    const int32_t* src,
    const int32_t* dst,
    int first,
    int step,
    int n,
    int64_t tid,
    int64_t stride) {
  for (int i = first; i < n; i += step) {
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
    // A team of work-groups per row (one work-group past as many rows as work-groups), the teams on
    // different rows at once: a row's copy waits on host memory, so rows one after another would
    // wait n times.
    const int groups = item.get_group_range(0), group = item.get_group(0);
    const int team = n < groups ? groups / n : 1;
    const int first = group / team, step = groups / team;
    const int64_t local = item.get_local_range(0);
    const int64_t tid = (group % team) * local + item.get_local_id(0);
    const int64_t stride = team * local;
    for (int p = 0; p < P_; ++p) {
      const int64_t host = hosts_[p], gpu = gpus_[p], bytes = row_bytes_[p];
      // Each tensor in the widest unit its row size and both base addresses allow.
      const int64_t align = host | gpu | bytes;
      if ((align & 15) == 0) {
        copy_rows<sycl::vec<uint32_t, 4>>(host, gpu, bytes / 16, src_, dst_, first, step, n, tid, stride);
      } else if ((align & 7) == 0) {
        copy_rows<uint64_t>(host, gpu, bytes / 8, src_, dst_, first, step, n, tid, stride);
      } else if ((align & 3) == 0) {
        copy_rows<uint32_t>(host, gpu, bytes / 4, src_, dst_, first, step, n, tid, stride);
      } else if ((align & 1) == 0) {
        copy_rows<uint16_t>(host, gpu, bytes / 2, src_, dst_, first, step, n, tid, stride);
      } else {
        copy_rows<uint8_t>(host, gpu, bytes, src_, dst_, first, step, n, tid, stride);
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

// The most work-items a decide work-group can hold: the kernel's own limit, which its register
// allocation sets (1024 on a B60), not the device's. Cached: the query builds a kernel bundle.
int64_t decide_max_threads(at::DeviceIndex device) {
  static thread_local std::unordered_map<at::DeviceIndex, int64_t> limits;
  auto it = limits.find(device);
  if (it == limits.end())
    it = limits.emplace(device, device_max_work_group_size<PagedExpertsDecideKernel>(device)).first;
  return it->second;
}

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
  const int64_t local_bytes = PagedExpertsDecideKernel::local_bytes(T, E, K);
  TORCH_CHECK(
      local_bytes <= device_local_mem_size(topk.device().index()),
      "paged_experts_decide: E=",
      E,
      ", K=",
      K,
      ", T=",
      T,
      " need ",
      local_bytes,
      " bytes of local memory, more than the device has");

  auto queue = at::xpu::getCurrentXPUStream(topk.device().index()).queue();
  PagedExpertsDecideKernel kernel(
      topk.data_ptr<int32_t>(),
      weights.data_ptr<float>(),
      static_cast<int>(T),
      static_cast<int>(E),
      static_cast<int>(K),
      step.data_ptr<int32_t>(),
      slot_expert.data_ptr<int32_t>(),
      expert_slot.data_ptr<int32_t>(),
      slot_lastuse.data_ptr<int32_t>(),
      src.data_ptr<int32_t>(),
      dst.data_ptr<int32_t>(),
      count.data_ptr<int32_t>(),
      run_ids.data_ptr<int32_t>(),
      run_w.data_ptr<float>());
  // Each slot ranks against every slot, so more slots take more work-items: from 256, doubled until
  // they cover K or reach the kernel's own limit.
  const int64_t limit = decide_max_threads(topk.device().index());
  int64_t threads = std::min<int64_t>(kDecideThreads, limit);
  while (threads < K && 2 * threads <= limit)
    threads *= 2;
  sycl_kernel_submit(threads, threads, queue, kernel);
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

  auto queue = at::xpu::getCurrentXPUStream(hosts.device().index()).queue();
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
