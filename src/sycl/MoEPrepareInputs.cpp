#include <ATen/ATen.h>
#include <c10/util/Float8_e4m3fn.h>
#include <c10/xpu/XPUStream.h>
#include <torch/all.h>

#include <algorithm>
#include <limits>
#include <sycl/sycl.hpp>
#include <tuple>
#include <unordered_map>

#include "SGLKernelPerf.h"
#include "SYCLHelpers.h"
#include "Utils.h"
#include "sgl_kernel_export.h"

constexpr int block_size = 128;

template <typename T>
struct compute_problem_sizes_sycl_K_T {
  compute_problem_sizes_sycl_K_T(
      const T* topk_ids,
      T* problem_sizes1,
      T* problem_sizes2,
      T* atomic_buffer,
      const uint32_t num_experts,
      const uint32_t topk_length,
      const uint32_t n,
      const uint32_t k,
      const uint32_t max_tokens_per_expert)
      : topk_ids_(topk_ids),
        problem_sizes1_(problem_sizes1),
        problem_sizes2_(problem_sizes2),
        atomic_buffer_(atomic_buffer),
        num_experts_(num_experts),
        topk_length_(topk_length),
        n_(n),
        k_(k),
        max_tokens_per_expert_(max_tokens_per_expert) {}

  void operator()(sycl::nd_item<1> item) const {
    int thread_id = item.get_local_linear_id();
    int expert_id = item.get_group(0);

    // thread_id < topk_length_ is always true for all launched threads because
    // the WG size is min(max_wg_size, topk_length) (see compute_problem_sizes_sycl_impl).
    T occurrences = 0;
    for (int i = thread_id; i < topk_length_; i += max_tokens_per_expert_) {
      occurrences += (topk_ids_[i] == expert_id);
    }

    // Use work-group reduction instead of an atomic accumulation so that the
    // caller does not need to pre-zero the atomic_buffer (expert_offsets) array.
    T final_occurrences = sycl::reduce_over_group(item.get_group(), occurrences, sycl::plus<T>());

    if (thread_id == 0) {
      // Write per-expert token count so compute_expert_offsets can read it.
      atomic_buffer_[expert_id] = final_occurrences;
      problem_sizes1_[expert_id * 3] = final_occurrences;
      problem_sizes1_[expert_id * 3 + 1] = static_cast<int32_t>(2 * n_);
      problem_sizes1_[expert_id * 3 + 2] = static_cast<int32_t>(k_);
      problem_sizes2_[expert_id * 3] = final_occurrences;
      problem_sizes2_[expert_id * 3 + 1] = static_cast<int32_t>(k_);
      problem_sizes2_[expert_id * 3 + 2] = static_cast<int32_t>(n_);
    }
  }

  const T* topk_ids_;
  T* problem_sizes1_;
  T* problem_sizes2_;
  T* atomic_buffer_;
  const uint32_t num_experts_;
  const uint32_t topk_length_;
  const uint32_t n_;
  const uint32_t k_;
  const uint32_t max_tokens_per_expert_;
};

template <typename T>
void compute_problem_sizes_sycl_impl(
    const torch::Tensor& topk_ids,
    torch::Tensor& problem_sizes1,
    torch::Tensor& problem_sizes2,
    torch::Tensor& expert_offsets,
    const uint32_t num_experts,
    const uint32_t n,
    const uint32_t k) {
  const T* topk_ptr = static_cast<const T*>(topk_ids.data_ptr());
  T* problem_sizes1_ptr = static_cast<T*>(problem_sizes1.data_ptr());
  T* problem_sizes2_ptr = static_cast<T*>(problem_sizes2.data_ptr());
  T* atomic_buffer = static_cast<T*>(expert_offsets.data_ptr());

  auto stream = at::xpu::getCurrentXPUStream();
  auto queue = stream.queue();

  using Kernel = compute_problem_sizes_sycl_K_T<T>;

  const uint32_t topk_length = topk_ids.numel();
  auto dev_id = topk_ids.device().index();
  uint32_t max_wg_size = dpcppMaxWorkGroupSize(dev_id);
  uint32_t max_tokens_per_expert = static_cast<uint32_t>(sycl::min(max_wg_size, topk_length));

  sycl::range<1> global_range{num_experts * max_tokens_per_expert};
  sycl::range<1> local_range{max_tokens_per_expert};

  Kernel task(
      topk_ptr,
      problem_sizes1_ptr,
      problem_sizes2_ptr,
      atomic_buffer,
      num_experts,
      topk_length,
      n,
      k,
      max_tokens_per_expert);

  sycl_kernel_submit(global_range, local_range, queue, task);

  return;
}

template <typename T, int BLOCK_SIZE>
struct compute_expert_blockscale_offsets_sycl_K_T {
  compute_expert_blockscale_offsets_sycl_K_T(
      const T* problem_sizes1, T* expert_offsets, T* blockscale_offsets, T* atomic_buffer, const T num_experts)
      : problem_sizes1_(problem_sizes1),
        expert_offsets_(expert_offsets),
        blockscale_offsets_(blockscale_offsets),
        atomic_buffer_(atomic_buffer),
        num_experts_(num_experts) {}

  void operator()([[maybe_unused]] sycl::nd_item<1> item) const {
    T tot_offset = 0;
    T tot_rounded_offset = 0;
    expert_offsets_[0] = 0;
    blockscale_offsets_[0] = 0;
    for (int i = 0; i < num_experts_; ++i) {
      atomic_buffer_[i] = tot_offset;
      T num_tokens = problem_sizes1_[i * 3];
      T rounded_num_tokens = div_up(num_tokens, static_cast<T>(BLOCK_SIZE)) * BLOCK_SIZE;  // align to block_size
      tot_offset += num_tokens;
      tot_rounded_offset += rounded_num_tokens;
      expert_offsets_[i + 1] = tot_offset;
      blockscale_offsets_[i + 1] = tot_rounded_offset;
    }
  }

  const T* problem_sizes1_;
  T* expert_offsets_;
  T* blockscale_offsets_;
  T* atomic_buffer_;
  const uint32_t num_experts_;
};

template <typename T>
void compute_expert_blockscale_offsets_sycl_impl(
    torch::Tensor& problem_sizes1,
    torch::Tensor& expert_offsets,
    const torch::Tensor& blockscale_offsets,
    torch::Tensor& atomic_buffer,
    const uint32_t num_experts) {
  const T* problem_sizes1_ptr = static_cast<const T*>(problem_sizes1.data_ptr());
  T* expert_offsets_ptr = static_cast<T*>(expert_offsets.data_ptr());
  T* blockscale_offsets_ptr = static_cast<T*>(blockscale_offsets.data_ptr());
  T* atomic_buffer_ptr = static_cast<T*>(atomic_buffer.data_ptr());

  auto stream = at::xpu::getCurrentXPUStream();
  auto queue = stream.queue();

  using Kernel = compute_expert_blockscale_offsets_sycl_K_T<T, block_size>;

  Kernel task(problem_sizes1_ptr, expert_offsets_ptr, blockscale_offsets_ptr, atomic_buffer_ptr, num_experts);

  sycl_kernel_submit(1, 1, queue, task);
  return;
}

template <typename T>
struct compute_expert_offsets_sycl_k_T {
  compute_expert_offsets_sycl_k_T(T* expert_offsets, T* atomic_buffer, const uint32_t num_experts)
      : expert_offsets_(expert_offsets), atomic_buffer_(atomic_buffer), num_experts_(num_experts) {}

  void operator()(sycl::nd_item<1> it) const {
    int lid = it.get_local_id(0);
    T x = (lid < num_experts_) ? expert_offsets_[lid] : 0;
    T scanned = exclusive_scan_over_group(it.get_group(), x, sycl::plus<T>());
    if (lid < num_experts_) atomic_buffer_[lid] = scanned;
  }

  T* expert_offsets_;
  T* atomic_buffer_;
  const uint32_t num_experts_;
};

template <typename T>
void compute_expert_offsets_sycl_impl(
    torch::Tensor& expert_offsets, torch::Tensor& atomic_buffer, const uint32_t num_experts) {
  T* expert_offsets_ptr = static_cast<T*>(expert_offsets.data_ptr());
  T* atomic_buffer_ptr = static_cast<T*>(atomic_buffer.data_ptr());

  auto stream = at::xpu::getCurrentXPUStream();
  auto queue = stream.queue();

  using Kernel = compute_expert_offsets_sycl_k_T<T>;

  Kernel task(expert_offsets_ptr, atomic_buffer_ptr, num_experts);

  sycl_kernel_submit(num_experts, num_experts, queue, task);
  return;
}

template <typename T>
struct compute_arg_sorts_sycl_K_T {
  compute_arg_sorts_sycl_K_T(
      const T* topk_ids,
      T* input_permutation,
      T* output_permutation,
      T* atomic_buffer,
      const int32_t topk_length,
      const int32_t topk)
      : topk_ids_(topk_ids),
        input_permutation_(input_permutation),
        output_permutation_(output_permutation),
        atomic_buffer_(atomic_buffer),
        topk_length_(topk_length),
        topk_(topk) {}

  // One thread per token-expert pair. Device-scope atomic on per-expert counter
  // (atomic_buffer[e] pre-loaded with expert start offsets by compute_expert_offsets).
  // O(topk_length) total work vs the previous O(num_experts * topk_length) scan.
  void operator()(sycl::nd_item<1> item) const {
    int i = item.get_global_id(0);
    if (i >= topk_length_) return;

    T expert = topk_ids_[i];
    // Expert-parallel callers mark non-local experts with -1: drop them.
    if (expert < 0) {
      output_permutation_[i] = -1;
      return;
    }

    sycl::atomic_ref<
        T,
        sycl::memory_order::relaxed,
        sycl::memory_scope::device,
        sycl::access::address_space::global_space>
        counter(atomic_buffer_[expert]);

    T pos = counter.fetch_add(1);
    input_permutation_[pos] = i / topk_;
    output_permutation_[i] = pos;
  }

  const T* topk_ids_;
  T* input_permutation_;
  T* output_permutation_;
  T* atomic_buffer_;
  const uint32_t topk_length_;
  const uint32_t topk_;
};

// Kernel 1: Per-WG SLM histogram → device atomic flush → per-element global offset
// SLM is dynamically sized at runtime based on num_experts (no compile-time limit)
template <typename T>
struct compute_arg_sorts_count_sycl_K_T : public __SYCL_KER_CONFIG_CONVENTION__ {
  compute_arg_sorts_count_sycl_K_T(
      const T* topk_ids,
      T* local_offsets,
      T* global_counts,
      const uint32_t topk_length,
      const uint32_t num_experts,
      const uint32_t wg_size)
      : topk_ids_(topk_ids),
        local_offsets_(local_offsets),
        global_counts_(global_counts),
        topk_length_(topk_length),
        num_experts_(num_experts),
        wg_size_(wg_size) {}

  void sycl_ker_config_convention(sycl::handler& cgh) {
    // Dynamic SLM allocation based on actual num_experts at runtime
    slm_ = sycl::local_accessor<T, 1>(num_experts_, cgh);
  }

  [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> item) const {
    int gid = item.get_global_id(0);
    int lid = item.get_local_id(0);
    const T expert = gid < (int)topk_length_ ? topk_ids_[gid] : static_cast<T>(-1);

    // ===== Phase 1: Zero SLM histogram =====
    for (int e = lid; e < (int)num_experts_; e += wg_size_)
      slm_[e] = static_cast<T>(0);
    sycl::group_barrier(item.get_group());

    // ===== Phase 2: Accumulate into SLM histogram, store per-element local offset =====
    if (expert >= 0) {
      sycl::atomic_ref<
          T,
          sycl::memory_order::relaxed,
          sycl::memory_scope::work_group,
          sycl::access::address_space::local_space>
          local_cnt(slm_[expert]);
      T local_old = local_cnt.fetch_add(static_cast<T>(1));
      // Store this element's offset within its WG's expert bucket
      local_offsets_[gid] = local_old;
    }
    sycl::group_barrier(item.get_group());

    // ===== Phase 3: Flush SLM histogram to global counts =====
    // Store this WG's base offset back into SLM for Phase 4
    for (int e = lid; e < (int)num_experts_; e += wg_size_) {
      T count = slm_[e];
      if (count > static_cast<T>(0)) {
        sycl::atomic_ref<
            T,
            sycl::memory_order::relaxed,
            sycl::memory_scope::device,
            sycl::access::address_space::global_space>
            g_cnt(global_counts_[e]);
        T wg_start = g_cnt.fetch_add(count);
        slm_[e] = wg_start;
      } else {
        slm_[e] = static_cast<T>(0);
      }
    }
    sycl::group_barrier(item.get_group());

    // ===== Phase 4: Fix per-element offset to be global =====
    // local_offsets[gid] += this WG's base for that expert
    if (expert >= 0) {
      local_offsets_[gid] += slm_[expert];
    }
  }

  const T* topk_ids_;
  T* local_offsets_;
  T* global_counts_;
  const uint32_t topk_length_;
  const uint32_t num_experts_;
  const uint32_t wg_size_;
  mutable sycl::local_accessor<T, 1> slm_;
};

// Kernel 2: Simple scatter using precomputed per-element offsets
// No SLM, no atomics — pure gather/scatter
template <typename T>
struct compute_arg_sorts_scatter_sycl_K_T {
  compute_arg_sorts_scatter_sycl_K_T(
      const T* topk_ids,
      const T* local_offsets,
      const T* expert_base_offsets,
      T* input_permutation,
      T* output_permutation,
      const uint32_t topk_length,
      const uint32_t topk)
      : topk_ids_(topk_ids),
        local_offsets_(local_offsets),
        expert_base_offsets_(expert_base_offsets),
        input_permutation_(input_permutation),
        output_permutation_(output_permutation),
        topk_length_(topk_length),
        topk_(topk) {}

  [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> item) const {
    int gid = item.get_global_id(0);

    if (gid < (int)topk_length_) {
      T expert = topk_ids_[gid];
      if (expert < 0) {
        output_permutation_[gid] = -1;
        return;
      }
      // Final position = expert's base (from prefix-sum) + this element's global offset
      T pos = expert_base_offsets_[expert] + local_offsets_[gid];

      input_permutation_[pos] = static_cast<T>(gid / topk_);
      output_permutation_[gid] = pos;
    }
  }

  const T* topk_ids_;
  const T* local_offsets_;
  const T* expert_base_offsets_;
  T* input_permutation_;
  T* output_permutation_;
  const uint32_t topk_length_;
  const uint32_t topk_;
};

template <typename T>
void compute_arg_sorts_sycl_impl(
    const torch::Tensor& topk_ids,
    torch::Tensor& input_permutation,
    torch::Tensor& output_permutation,
    torch::Tensor& atomic_buffer,  // holds expert prefix-sum offsets from compute_expert_offsets
    const uint32_t num_experts) {
  // Guard dynamic SLM allocation based on the histogram element size.
  // Each expert uses sizeof(T) bytes in the SLM histogram.
  [[maybe_unused]] constexpr uint32_t MAX_EXPERTS_SLM = 1024;
  constexpr uint32_t SLM_BYTES_PER_WG = 64 * 1024;  // Xe2 (B60) SLM per work-group
  const uint32_t max_experts_slm = SLM_BYTES_PER_WG / static_cast<uint32_t>(sizeof(T));
  TORCH_CHECK(
      num_experts <= max_experts_slm,
      "compute_arg_sorts: num_experts (",
      num_experts,
      ") exceeds SLM capacity (",
      max_experts_slm,
      " experts for sizeof(T)=",
      sizeof(T),
      ")");

  const T* topk_ids_ptr = static_cast<const T*>(topk_ids.data_ptr());
  T* input_permutation_ptr = static_cast<T*>(input_permutation.data_ptr());
  T* output_permutation_ptr = static_cast<T*>(output_permutation.data_ptr());

  const uint32_t topk_length = topk_ids.numel();
  const uint32_t topk = static_cast<uint32_t>(topk_ids.size(1));
  auto dev_id = topk_ids.device().index();

  uint32_t wg_size = static_cast<uint32_t>(std::min((uint32_t)dpcppMaxWorkGroupSize(dev_id), topk_length));
  uint32_t num_wgs = (topk_length + wg_size - 1) / wg_size;

  auto stream = at::xpu::getCurrentXPUStream();
  auto queue = stream.queue();

  sycl::range<1> global_range{(size_t)num_wgs * wg_size};
  sycl::range<1> local_range{wg_size};

// Note: this value is tuned for BMG. For decode step with less tokens, the old kernel is better. We need to tune
// this value for other hardwares in the future.
#define THRESHOLD 768
  if (topk_length < THRESHOLD) {
    T* atomic_buffer_ptr = static_cast<T*>(atomic_buffer.data_ptr());
    using Kernel = compute_arg_sorts_sycl_K_T<T>;
    Kernel task(topk_ids_ptr, input_permutation_ptr, output_permutation_ptr, atomic_buffer_ptr, topk_length, topk);
    sycl_kernel_submit(global_range, local_range, queue, task);

  } else {
    T* expert_base_offsets_ptr = static_cast<T*>(atomic_buffer.data_ptr());
    auto options = torch::TensorOptions().dtype(topk_ids.dtype()).device(topk_ids.device());

    // Per-element global offset buffer
    torch::Tensor local_offsets = torch::empty({(int64_t)topk_length}, options);
    // Device-wide running count per expert (must start at 0)
    torch::Tensor global_counts = torch::zeros({(int64_t)num_experts}, options);

    T* local_offsets_ptr = static_cast<T*>(local_offsets.data_ptr());
    T* global_counts_ptr = static_cast<T*>(global_counts.data_ptr());

    // Kernel 1: SLM histogram per WG → device atomic flush → per-element global offset
    // sycl_ker_config_convention allocates SLM dynamically based on num_experts
    using K1 = compute_arg_sorts_count_sycl_K_T<T>;
    K1 k1(topk_ids_ptr, local_offsets_ptr, global_counts_ptr, topk_length, num_experts, wg_size);
    sycl_kernel_submit(global_range, local_range, queue, k1);

    // Kernel 2: Simple scatter — no atomics, no SLM
    // Implicit in-order queue ordering guarantees kernel 1 is complete
    using K2 = compute_arg_sorts_scatter_sycl_K_T<T>;
    K2 k2(
        topk_ids_ptr,
        local_offsets_ptr,
        expert_base_offsets_ptr,
        input_permutation_ptr,
        output_permutation_ptr,
        topk_length,
        topk);
    sycl_kernel_submit(global_range, local_range, queue, k2);
  }
#undef THRESHOLD
}

SGL_KERNEL_EXPORT void prepare_moe_input(
    const torch::Tensor& topk_ids,
    torch::Tensor& expert_offsets,
    const std::optional<torch::Tensor>& blockscale_offsets,
    torch::Tensor& problem_sizes1,
    torch::Tensor& problem_sizes2,
    torch::Tensor& input_permutation,
    torch::Tensor& output_permutation,
    const int64_t num_experts,
    const int64_t n,
    const int64_t k) {
  TORCH_CHECK(topk_ids.scalar_type() == problem_sizes1.scalar_type(), "problem_sizes1 must have same type as topk_ids");
  TORCH_CHECK(topk_ids.scalar_type() == expert_offsets.scalar_type(), "expert_offsets must have same type as topk_ids");
  TORCH_CHECK(topk_ids.scalar_type() == problem_sizes2.scalar_type(), "problem_sizes2 must have same type as topk_ids");
  TORCH_CHECK(
      topk_ids.scalar_type() == input_permutation.scalar_type(), "input_permutation must have same type as topk_ids");
  TORCH_CHECK(
      topk_ids.scalar_type() == output_permutation.scalar_type(), "output_permutation must have same type as topk_ids");

#if defined(CUTLASS_SYCL_PROFILING_ENABLED)
  auto profiling_queue = at::xpu::getCurrentXPUStream().queue();
  SGL_KERNEL_PERF_BEGIN(perf, "prepare_moe_input", profiling_queue);
#endif

  AT_DISPATCH_INDEX_TYPES(topk_ids.scalar_type(), "prepare_moe_input", [&] {
    auto options_type = torch::TensorOptions().dtype(topk_ids.dtype()).device(topk_ids.device());
    torch::Tensor atomic_buffer = torch::empty(num_experts + 1, options_type);

    compute_problem_sizes_sycl_impl<index_t>(
        topk_ids, problem_sizes1, problem_sizes2, expert_offsets, num_experts, n, k);

    if (blockscale_offsets.has_value()) {
      compute_expert_blockscale_offsets_sycl_impl<index_t>(
          problem_sizes1, expert_offsets, blockscale_offsets.value(), atomic_buffer, num_experts);
    } else {
      compute_expert_offsets_sycl_impl<index_t>(expert_offsets, atomic_buffer, num_experts);
    }

    compute_arg_sorts_sycl_impl<index_t>(topk_ids, input_permutation, output_permutation, atomic_buffer, num_experts);
  });

#if defined(CUTLASS_SYCL_PROFILING_ENABLED)
  // Memory-bound: 3 passes over topk_ids for counting, offsets, and sort.
  const double numel = static_cast<double>(topk_ids.numel());
  const double flops = 3.0 * numel;
  const double bytes =
      3.0 * numel * static_cast<double>(topk_ids.element_size()) + static_cast<double>(num_experts) * 4.0;
  SGL_KERNEL_PERF_END(perf, bytes, flops);
#endif
  return;
}

template <typename IndexType, typename ScalarT>
struct PrepareMoeInputSmall : public __SYCL_KER_CONFIG_CONVENTION__ {
  // TODO: Add benchmarked WG/max-route specializations when this path is
  // enabled beyond BMG; select among static variants using device capabilities.
  static constexpr int WGSize = 256;
  static constexpr int MaxRoutes = 64;
  static constexpr int ElementsPerVector = 8;
  static constexpr int RequiredSubGroupSize = 16;

  static_assert(WGSize % RequiredSubGroupSize == 0);
  static_assert(MaxRoutes <= WGSize);
  static_assert(ElementsPerVector * sizeof(ScalarT) == 16);

  PrepareMoeInputSmall(
      const ScalarT* input,
      const IndexType* topk_ids,
      int32_t* expert_counts,
      int32_t* output_permutation,
      ScalarT* output,
      int32_t num_experts,
      int32_t input_rows,
      int32_t topk,
      int32_t hidden_dim)
      : input_(input),
        topk_ids_(topk_ids),
        expert_counts_(expert_counts),
        output_permutation_(output_permutation),
        output_(output),
        num_experts_(num_experts),
        input_rows_(input_rows),
        topk_(topk),
        hidden_dim_(hidden_dim) {}

  void sycl_ker_config_convention(sycl::handler& cgh) {
    route_positions_ = sycl::local_accessor<int32_t, 1>(MaxRoutes + 1, cgh);
    local_counts_ = sycl::local_accessor<int32_t, 1>(num_experts_, cgh);
  }

  [[sycl::reqd_sub_group_size(RequiredSubGroupSize)]] void operator()(sycl::nd_item<1> item) const {
    int local_id = item.get_local_linear_id();
    for (int expert = local_id; expert < num_experts_; expert += WGSize) {
      expert_counts_[expert] = 0;
      local_counts_[expert] = 0;
    }
    sycl::group_barrier(item.get_group());

    if (input_rows_ == 1) {
      if (local_id == 0) {
        int32_t order[16];
        for (int rank = 0; rank < topk_; ++rank) {
          order[rank] = rank;
        }
        for (int rank = 1; rank < topk_; ++rank) {
          int32_t current = order[rank];
          int insert_at = rank;
          while (insert_at > 0 && topk_ids_[order[insert_at - 1]] > topk_ids_[current]) {
            order[insert_at] = order[insert_at - 1];
            --insert_at;
          }
          order[insert_at] = current;
        }
        int32_t destination = 0;
        for (int rank = 0; rank < topk_; ++rank) {
          int32_t route = order[rank];
          int32_t expert = static_cast<int32_t>(topk_ids_[route]);
          if (expert < 0) {
            route_positions_[route] = -1;
            output_permutation_[route] = -1;
            continue;
          }
          ++expert_counts_[expert];
          route_positions_[route] = destination;
          output_permutation_[route] = destination;
          ++destination;
        }
        route_positions_[MaxRoutes] = destination;
      }
      sycl::group_barrier(item.get_group());

      using Vector = sycl::vec<uint16_t, ElementsPerVector>;
      auto input_vectors = reinterpret_cast<const Vector*>(input_);
      auto output_vectors = reinterpret_cast<Vector*>(output_);
      int vector_count = hidden_dim_ % ElementsPerVector == 0 ? hidden_dim_ / ElementsPerVector : 0;
      // Every valid destination contains the same single input row. The sorting
      // thread already packed them into [0, valid_routes), so no per-route
      // validity checks or position reloads are needed in either copy loop.
      const int valid_routes = route_positions_[MaxRoutes];
      for (int vector_id = local_id; vector_id < vector_count; vector_id += WGSize) {
        Vector value = input_vectors[vector_id];
        for (int route = 0; route < valid_routes; ++route) {
          output_vectors[route * vector_count + vector_id] = value;
        }
      }
      for (int column = vector_count * ElementsPerVector + local_id; column < hidden_dim_; column += WGSize) {
        ScalarT value = input_[column];
        for (int route = 0; route < valid_routes; ++route) {
          output_[route * hidden_dim_ + column] = value;
        }
      }
      return;
    }

    int route_count = topk_ * input_rows_;
    // Expert-parallel callers mark non-local experts with -1: drop them.
    if (local_id < route_count && topk_ids_[local_id] >= 0) {
      int32_t expert = static_cast<int32_t>(topk_ids_[local_id]);
      sycl::atomic_ref<
          int32_t,
          sycl::memory_order::relaxed,
          sycl::memory_scope::work_group,
          sycl::access::address_space::local_space>
          count(local_counts_[expert]);
      count.fetch_add(1);
    }
    sycl::group_barrier(item.get_group());

    if (local_id == 0) {
      int32_t offset = 0;
      for (int expert = 0; expert < num_experts_; ++expert) {
        int32_t count = local_counts_[expert];
        expert_counts_[expert] = count;
        local_counts_[expert] = offset;
        offset += count;
      }
    }
    sycl::group_barrier(item.get_group());

    if (local_id < route_count) {
      int32_t expert = static_cast<int32_t>(topk_ids_[local_id]);
      int32_t destination = -1;
      if (expert >= 0) {
        destination = local_counts_[expert];
        for (int route = 0; route < local_id; ++route) {
          destination += static_cast<int32_t>(topk_ids_[route]) == expert;
        }
      }
      route_positions_[local_id] = destination;
      output_permutation_[local_id] = destination;
    }
    sycl::group_barrier(item.get_group());

    using Vector = sycl::vec<uint16_t, ElementsPerVector>;
    auto input_vectors = reinterpret_cast<const Vector*>(input_);
    auto output_vectors = reinterpret_cast<Vector*>(output_);
    int vector_count = hidden_dim_ % ElementsPerVector == 0 ? hidden_dim_ / ElementsPerVector : 0;
    // Preserve route-major whole-WG copies when the vectors tile exactly; use
    // smaller tiles otherwise to avoid idle lanes on partial vector batches.
    const bool whole_wg = vector_count >= WGSize && vector_count % WGSize == 0;
    const int copy_threads = whole_wg ? WGSize : RequiredSubGroupSize;
    const int routes_per_wg = whole_wg ? 1 : WGSize / RequiredSubGroupSize;
    const int lane = whole_wg ? local_id : local_id % RequiredSubGroupSize;
    for (int route = whole_wg ? 0 : local_id / RequiredSubGroupSize; route < route_count; route += routes_per_wg) {
      const int32_t destination = route_positions_[route];
      if (destination < 0) continue;
      const int source_row = route / topk_;
      for (int vector_id = lane; vector_id < vector_count; vector_id += copy_threads) {
        output_vectors[destination * vector_count + vector_id] = input_vectors[source_row * vector_count + vector_id];
      }
      for (int column = vector_count * ElementsPerVector + lane; column < hidden_dim_; column += copy_threads) {
        output_[destination * hidden_dim_ + column] = input_[source_row * hidden_dim_ + column];
      }
    }
  }

  const ScalarT* input_;
  const IndexType* topk_ids_;
  int32_t* expert_counts_;
  int32_t* output_permutation_;
  ScalarT* output_;
  int32_t num_experts_;
  int32_t input_rows_;
  int32_t topk_;
  int32_t hidden_dim_;
  mutable sycl::local_accessor<int32_t, 1> route_positions_;
  mutable sycl::local_accessor<int32_t, 1> local_counts_;
};

template <typename Kernel>
size_t prepare_moe_input_small_local_memory_capacity(at::DeviceIndex device_index) {
  static thread_local std::unordered_map<at::DeviceIndex, size_t> capacity_by_device;
  auto cached = capacity_by_device.find(device_index);
  if (cached != capacity_by_device.end()) {
    return cached->second;
  }

  auto* properties = at::xpu::getDeviceProperties(device_index);
  TORCH_CHECK(
      std::find(properties->sub_group_sizes.begin(), properties->sub_group_sizes.end(), Kernel::RequiredSubGroupSize) !=
          properties->sub_group_sizes.end(),
      "prepare_moe_input_small requires subgroup size ",
      Kernel::RequiredSubGroupSize);
  TORCH_CHECK(
      dpcppMaxWorkGroupSize<Kernel>(device_index) >= Kernel::WGSize,
      "prepare_moe_input_small requires work-group size ",
      Kernel::WGSize);
  return capacity_by_device.emplace(device_index, properties->local_mem_size).first->second;
}

SGL_KERNEL_EXPORT void prepare_moe_input_small(
    const torch::Tensor& input,
    const torch::Tensor& topk_ids,
    torch::Tensor& expert_counts,
    torch::Tensor& output_permutation,
    torch::Tensor& output) {
  CHECK_INPUT(2, at::kBFloat16, input);
  CHECK_INPUT(2, topk_ids);
  CHECK_SHAPE(topk_ids, input.size(0), topk_ids.size(1));
  TORCH_CHECK(topk_ids.size(1) > 0 && topk_ids.size(1) <= 16, "topk must be in [1, 16]");
  TORCH_CHECK(
      topk_ids.numel() <= (PrepareMoeInputSmall<int32_t, c10::BFloat16>::MaxRoutes), "routed rows must be <= 64");
  CHECK_INPUT(1, at::kInt, expert_counts);
  TORCH_CHECK(expert_counts.numel() > 0, "expert_counts must be non-empty");
  CHECK_INPUT(1, at::kInt, output_permutation);
  CHECK_INPUT(2, input.scalar_type(), output);
  TORCH_CHECK(
      input.device() == topk_ids.device() && input.device() == expert_counts.device() &&
          input.device() == output_permutation.device() && input.device() == output.device(),
      "all tensors must be on the same device");
  CHECK_SHAPE(output, topk_ids.numel(), input.size(1));
  CHECK_SHAPE(output_permutation, topk_ids.numel());
  TORCH_CHECK(
      expert_counts.numel() <= std::numeric_limits<int32_t>::max() &&
          input.size(0) <= std::numeric_limits<int32_t>::max() && input.size(1) <= std::numeric_limits<int32_t>::max(),
      "expert count and input dimensions must fit in int32");

  auto queue = at::xpu::getCurrentXPUStream().queue();

#if defined(CUTLASS_SYCL_PROFILING_ENABLED)
  SGL_KERNEL_PERF_BEGIN(perf, "prepare_moe_input_small", queue);
#endif

  AT_DISPATCH_INDEX_TYPES(topk_ids.scalar_type(), "prepare_moe_input_small", [&] {
    using Kernel = PrepareMoeInputSmall<index_t, c10::BFloat16>;
    const size_t local_memory_capacity = prepare_moe_input_small_local_memory_capacity<Kernel>(input.device().index());
    const size_t required_local_memory =
        (static_cast<size_t>(Kernel::MaxRoutes + 1) + static_cast<size_t>(expert_counts.numel())) * sizeof(int32_t);
    TORCH_CHECK(
        required_local_memory <= local_memory_capacity,
        "prepare_moe_input_small requires ",
        required_local_memory,
        " bytes of local memory");
    Kernel task(
        input.const_data_ptr<c10::BFloat16>(),
        topk_ids.const_data_ptr<index_t>(),
        expert_counts.mutable_data_ptr<int32_t>(),
        output_permutation.mutable_data_ptr<int32_t>(),
        output.mutable_data_ptr<c10::BFloat16>(),
        static_cast<int32_t>(expert_counts.numel()),
        static_cast<int32_t>(input.size(0)),
        static_cast<int32_t>(topk_ids.size(1)),
        static_cast<int32_t>(input.size(1)));
    sycl_kernel_submit(Kernel::WGSize, Kernel::WGSize, queue, task);
  });

#if defined(CUTLASS_SYCL_PROFILING_ENABLED)
  // Compact-and-scatter over topk_ids; treat as memory-bound over input+output.
  const double numel_input = static_cast<double>(input.numel());
  const double numel_output = static_cast<double>(output.numel());
  const double flops = 2.0 * static_cast<double>(topk_ids.numel());
  const double bytes = numel_input * static_cast<double>(input.element_size()) +
                       numel_output * static_cast<double>(output.element_size()) +
                       static_cast<double>(topk_ids.numel()) * static_cast<double>(topk_ids.element_size());
  SGL_KERNEL_PERF_END(perf, bytes, flops);
#endif
}

template <typename map_t, bool QVectorized, bool ScalesVectorized>
struct ShuffleRowsWithScalesKernel {
  static constexpr uint32_t WGSize = (QVectorized || ScalesVectorized) ? 64 : 256;
  static constexpr int64_t VectorBytes = 16;

  ShuffleRowsWithScalesKernel(
      const uint8_t* q,
      const uint8_t* scales,
      uint8_t* q_out,
      uint8_t* scales_out,
      const map_t* dst2src,
      int64_t num_src_rows,
      int64_t q_row_bytes,
      int64_t scale_row_bytes)
      : q_(q),
        scales_(scales),
        q_out_(q_out),
        scales_out_(scales_out),
        dst2src_(dst2src),
        num_src_rows_(num_src_rows),
        q_row_bytes_(q_row_bytes),
        scale_row_bytes_(scale_row_bytes) {}

  template <bool Vectorized>
  void copy_row(const uint8_t* input, uint8_t* output, int64_t row_bytes, int64_t lid, bool valid_src) const {
    if constexpr (Vectorized) {
      using Vector = sycl::vec<uint32_t, 4>;
      const auto* input_vectors = reinterpret_cast<const Vector*>(input);
      auto* output_vectors = reinterpret_cast<Vector*>(output);
      for (int64_t vector_id = lid; vector_id < row_bytes / VectorBytes; vector_id += WGSize) {
        output_vectors[vector_id] = valid_src ? input_vectors[vector_id] : Vector(0);
      }
    } else {
      for (int64_t byte_id = lid; byte_id < row_bytes; byte_id += WGSize) {
        output[byte_id] = valid_src ? input[byte_id] : static_cast<uint8_t>(0);
      }
    }
  }

  [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> item) const {
    const int64_t dst_row = static_cast<int64_t>(item.get_group(0));
    const int64_t lid = static_cast<int64_t>(item.get_local_linear_id());

    const int64_t src_row = static_cast<int64_t>(dst2src_[dst_row]);
    const bool valid_src = (src_row >= 0) && (src_row < num_src_rows_);

    const int64_t dst_q_base = dst_row * q_row_bytes_;
    const int64_t dst_scale_base = dst_row * scale_row_bytes_;
    const int64_t safe_src_row = valid_src ? src_row : 0;
    copy_row<QVectorized>(q_ + safe_src_row * q_row_bytes_, q_out_ + dst_q_base, q_row_bytes_, lid, valid_src);
    copy_row<ScalesVectorized>(
        scales_ + safe_src_row * scale_row_bytes_, scales_out_ + dst_scale_base, scale_row_bytes_, lid, valid_src);
  }

  const uint8_t* q_;
  const uint8_t* scales_;
  uint8_t* q_out_;
  uint8_t* scales_out_;
  const map_t* dst2src_;
  int64_t num_src_rows_;
  int64_t q_row_bytes_;
  int64_t scale_row_bytes_;
};

template <typename map_t>
std::tuple<torch::Tensor, torch::Tensor> shuffle_rows_with_scales_impl(
    const torch::Tensor& q, const torch::Tensor& scales, const torch::Tensor& dst2src, int64_t num_dst_rows) {
  auto q_out = torch::empty({num_dst_rows, q.size(1)}, q.options());
  auto scales_out = torch::empty({num_dst_rows, scales.size(1)}, scales.options());

  if (num_dst_rows == 0) {
    return {q_out, scales_out};
  }

  const auto* q_ptr = static_cast<const uint8_t*>(q.data_ptr());
  const auto* scales_ptr = static_cast<const uint8_t*>(scales.data_ptr());
  auto* q_out_ptr = static_cast<uint8_t*>(q_out.data_ptr());
  auto* scales_out_ptr = static_cast<uint8_t*>(scales_out.data_ptr());
  const auto* map_ptr = static_cast<const map_t*>(dst2src.data_ptr());

  const int64_t q_row_bytes = q.size(1) * q.element_size();
  const int64_t scale_row_bytes = scales.size(1) * scales.element_size();

  auto stream = at::xpu::getCurrentXPUStream();
  auto queue = stream.queue();

  const auto launch = [&]<bool QVectorized, bool ScalesVectorized>() {
    using Kernel = ShuffleRowsWithScalesKernel<map_t, QVectorized, ScalesVectorized>;
    sycl::range<1> global_range{static_cast<size_t>(num_dst_rows) * Kernel::WGSize};
    sycl::range<1> local_range{Kernel::WGSize};
    Kernel task(q_ptr, scales_ptr, q_out_ptr, scales_out_ptr, map_ptr, q.size(0), q_row_bytes, scale_row_bytes);
    sycl_kernel_submit(global_range, local_range, queue, task);
  };
  constexpr int64_t VectorBytes = ShuffleRowsWithScalesKernel<map_t, true, true>::VectorBytes;
  const auto can_vectorize = [](const void* input, const void* output, int64_t row_bytes) {
    return row_bytes % VectorBytes == 0 && reinterpret_cast<uintptr_t>(input) % VectorBytes == 0 &&
           reinterpret_cast<uintptr_t>(output) % VectorBytes == 0;
  };
  const bool q_vectorized = can_vectorize(q_ptr, q_out_ptr, q_row_bytes);
  const bool scales_vectorized = can_vectorize(scales_ptr, scales_out_ptr, scale_row_bytes);
  if (q_vectorized) {
    if (scales_vectorized)
      launch.template operator()<true, true>();
    else
      launch.template operator()<true, false>();
  } else {
    if (scales_vectorized)
      launch.template operator()<false, true>();
    else
      launch.template operator()<false, false>();
  }
  return {q_out, scales_out};
}

SGL_KERNEL_EXPORT std::tuple<torch::Tensor, torch::Tensor> shuffle_rows_with_scales(
    const torch::Tensor& q, const torch::Tensor& scales, const torch::Tensor& dst2src_map, int64_t num_dst_rows) {
  TORCH_CHECK(q.dim() == 2, "q must be 2D");
  TORCH_CHECK(scales.dim() == 2, "scales must be 2D");
  TORCH_CHECK(q.is_contiguous(), "q must be contiguous");
  TORCH_CHECK(scales.is_contiguous(), "scales must be contiguous");
  TORCH_CHECK(q.element_size() == 1, "q must be a 1-byte dtype");
  TORCH_CHECK(q.size(0) == scales.size(0), "q/scales row count mismatch");
  TORCH_CHECK(dst2src_map.dim() == 1, "dst2src_map must be 1D");
  TORCH_CHECK(dst2src_map.is_contiguous(), "dst2src_map must be contiguous");
  TORCH_CHECK(
      dst2src_map.scalar_type() == at::kInt || dst2src_map.scalar_type() == at::kLong,
      "dst2src_map must be int32 or int64");
  TORCH_CHECK(num_dst_rows >= 0, "num_dst_rows must be non-negative");
  TORCH_CHECK(
      dst2src_map.numel() >= num_dst_rows, "dst2src_map holds ", dst2src_map.numel(), " rows, need ", num_dst_rows);
  TORCH_CHECK(
      q.device() == scales.device() && q.device() == dst2src_map.device(),
      "q, scales, and dst2src_map must share the same device");

  if (dst2src_map.scalar_type() == at::kInt) {
    return shuffle_rows_with_scales_impl<int32_t>(q, scales, dst2src_map, num_dst_rows);
  }
  return shuffle_rows_with_scales_impl<int64_t>(q, scales, dst2src_map, num_dst_rows);
}

// Scatter kernel: 1 WG per source token, reads token once, scatters to topk destinations.
// Equivalent to IPEX MoEScatter but uses precomputed src2dst_map (c_map / output_permutation).
template <typename T, bool SingleVector>
struct ScatterTokensToExperts {
  static constexpr int WGSize = 256;
  static constexpr int ElemsPerItem = sizeof(float) * 4 / sizeof(T);  // 4 for bf16/fp16, 16 for fp8
  static constexpr int Stride = WGSize * ElemsPerItem;
  static constexpr int MAX_TOPK = 16;

  // Use uint8_t storage for FP8 types since SYCL doesn't natively support FP8 vectors
  using storage_t = std::conditional_t<std::is_same_v<T, c10::Float8_e4m3fn>, uint8_t, T>;

  ScatterTokensToExperts(
      const T* input, T* output, const int32_t* src2dst_map, const int32_t topk, const int32_t hidden_dim)
      : input_(input), output_(output), src2dst_map_(src2dst_map), topk_(topk), hidden_dim_(hidden_dim) {}

  [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> item) const {
    int token_id = item.get_group(0);
    int local_id = item.get_local_linear_id();

    // Single-vector rows leave work-items idle; let them exit early.
    if constexpr (SingleVector) {
      if (local_id * ElemsPerItem >= hidden_dim_) return;
    }

    // Load topk destination row indices for this token (loop-invariant)
    int dst_rows[MAX_TOPK];
    for (int k = 0; k < topk_ && k < MAX_TOPK; ++k) {
      dst_rows[k] = src2dst_map_[token_id * topk_ + k];
    }

    // Source base pointer (sequential, coalesced reads)
    const T* src_base = input_ + token_id * hidden_dim_ + local_id * ElemsPerItem;

    using vec_t = sycl::vec<storage_t, ElemsPerItem>;
    if constexpr (SingleVector) {
      vec_t data = *(reinterpret_cast<const vec_t*>(reinterpret_cast<const storage_t*>(src_base)));
      for (int k = 0; k < topk_ && k < MAX_TOPK; ++k) {
        if (dst_rows[k] < 0) continue;
        T* dst = output_ + dst_rows[k] * hidden_dim_ + local_id * ElemsPerItem;
        *(reinterpret_cast<vec_t*>(reinterpret_cast<storage_t*>(dst))) = data;
      }
    } else {
      // Keep each input vector resident while broadcasting to the routes. Loop
      // interchange rereads it once per expert and regresses wide-row traffic.
      const int loop_count = (hidden_dim_ + Stride - 1) / Stride;
      for (int loop = 0; loop < loop_count; ++loop) {
        if (loop * Stride + local_id * ElemsPerItem < hidden_dim_) {
          vec_t data = *(reinterpret_cast<const vec_t*>(reinterpret_cast<const storage_t*>(src_base + loop * Stride)));
          for (int k = 0; k < topk_ && k < MAX_TOPK; ++k) {
            if (dst_rows[k] < 0) continue;
            T* dst = output_ + dst_rows[k] * hidden_dim_ + local_id * ElemsPerItem + loop * Stride;
            *(reinterpret_cast<vec_t*>(reinterpret_cast<storage_t*>(dst))) = data;
          }
        }
      }
    }
  }

  const T* input_;
  T* output_;
  const int32_t* src2dst_map_;
  const int32_t topk_;
  const int32_t hidden_dim_;
};

template <typename T>
void scatter_tokens_to_experts_impl(
    const torch::Tensor& input_tensor, const torch::Tensor& src2dst_map, torch::Tensor& output_tensor) {
  auto input = reinterpret_cast<T*>(input_tensor.data_ptr());
  auto src2dst = reinterpret_cast<const int32_t*>(src2dst_map.data_ptr());
  auto output = reinterpret_cast<T*>(output_tensor.data_ptr());

  uint32_t num_tokens = input_tensor.size(0);
  uint32_t num_dest_rows = output_tensor.size(0);
  uint32_t hidden_dim = input_tensor.size(1);
  int32_t topk = static_cast<int32_t>(num_dest_rows / num_tokens);

  auto stream = at::xpu::getCurrentXPUStream();
  auto queue = stream.queue();

  const auto launch = [&]<bool SingleVector>() {
    using Kernel = ScatterTokensToExperts<T, SingleVector>;
    sycl::range<1> global_range{num_tokens * Kernel::WGSize};
    sycl::range<1> local_range{Kernel::WGSize};
    Kernel task(input, output, src2dst, topk, hidden_dim);
    sycl_kernel_submit(global_range, local_range, queue, task);
  };
  // Compaction pays off when at least half the work-items would be inactive.
  // Fully occupied rows retain the original broadcast loop.
  if (hidden_dim <= ScatterTokensToExperts<T, true>::Stride / 2)
    launch.template operator()<true>();
  else
    launch.template operator()<false>();
}

SGL_KERNEL_EXPORT void scatter_tokens_to_experts(
    const torch::Tensor& input_tensor, const torch::Tensor& src2dst_map, torch::Tensor& output_tensor) {
  TORCH_CHECK(
      input_tensor.scalar_type() == output_tensor.scalar_type(),
      "Input and output tensors must have the same data type");

#if defined(CUTLASS_SYCL_PROFILING_ENABLED)
  auto profiling_queue = at::xpu::getCurrentXPUStream().queue();
  SGL_KERNEL_PERF_BEGIN(perf, "scatter_tokens_to_experts", profiling_queue);
#endif

  // Handle FP8 type separately
  if (input_tensor.scalar_type() == at::ScalarType::Float8_e4m3fn) {
    scatter_tokens_to_experts_impl<c10::Float8_e4m3fn>(input_tensor, src2dst_map, output_tensor);
  } else {
    SYCL_DISPATCH_FLOATING_TYPES_V2(input_tensor.scalar_type(), "scatter_tokens_to_experts_impl", [&]() {
      scatter_tokens_to_experts_impl<scalar_t>(input_tensor, src2dst_map, output_tensor);
    });
  }

#if defined(CUTLASS_SYCL_PROFILING_ENABLED)
  // Pure permutation: no flops, memory-bound on input + output.
  const double numel_in = static_cast<double>(input_tensor.numel());
  const double numel_out = static_cast<double>(output_tensor.numel());
  const double flops = 0.0;
  const double bytes = numel_in * static_cast<double>(input_tensor.element_size()) +
                       numel_out * static_cast<double>(output_tensor.element_size()) +
                       static_cast<double>(src2dst_map.numel()) * static_cast<double>(src2dst_map.element_size());
  SGL_KERNEL_PERF_END(perf, bytes, flops);
#endif
}

template <typename T, typename T1, bool APPLY_ROUTED_SCALING, bool CompactRoutes>
struct ApplyShuffleMulSum {
  static constexpr int WGSize = 256;
  static constexpr int ElemsPerItem = sizeof(float) * 4 / sizeof(T);  // 4 for bf16/fp16
  static constexpr int Stride = WGSize * ElemsPerItem;
  static constexpr int MAX_TOPK = 16;

  ApplyShuffleMulSum(
      const T* input,
      T* output,
      const int32_t* dst2src_map,
      const T1* factors,
      const int32_t topk,
      const int32_t hidden_dim,
      float routed_scaling_factor)
      : input_(input),
        output_(output),
        dst2src_map_(dst2src_map),
        factors_(factors),
        topk_(topk),
        hidden_dim_(hidden_dim),
        routed_scaling_factor_(routed_scaling_factor) {}

  [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> item) const {
    int out_tkn_id = item.get_group(0);
    int local_id = item.get_local_linear_id();

    if (local_id * ElemsPerItem >= hidden_dim_) return;

    // When selected, compact routes before the column loop without changing
    // accumulation order. Fully dropped tokens still write zero output vectors.
    int src_indices[MAX_TOPK];
    float weights[MAX_TOPK];
    int valid_routes = 0;
    for (int k = 0; k < topk_ && k < MAX_TOPK; ++k) {
      const int source = static_cast<int>(dst2src_map_[out_tkn_id * topk_ + k]);
      if constexpr (CompactRoutes) {
        if (source >= 0) {
          src_indices[valid_routes] = source;
          weights[valid_routes] = (factors_ != nullptr) ? static_cast<float>(factors_[out_tkn_id * topk_ + k]) : 1.0f;
          ++valid_routes;
        }
      } else {
        src_indices[k] = source;
        weights[k] = (factors_ != nullptr) ? static_cast<float>(factors_[out_tkn_id * topk_ + k]) : 1.0f;
      }
    }

    // Row offsets in int64: rows * hidden_dim exceeds int32 for large prefill chunks.
    T* dst_base = output_ + static_cast<int64_t>(out_tkn_id) * hidden_dim_ + local_id * ElemsPerItem;
    const int loop_count = (hidden_dim_ + Stride - 1) / Stride;

    for (int loop = 0; loop < loop_count; ++loop) {
      if (loop * Stride + local_id * ElemsPerItem < hidden_dim_) {
        // Float accumulator for better precision and perf
        sycl::vec<float, ElemsPerItem> acc;
        for (int j = 0; j < ElemsPerItem; ++j)
          acc[j] = 0.0f;

        const int route_count = CompactRoutes ? valid_routes : sycl::min(topk_, MAX_TOPK);
        for (int k = 0; k < route_count; ++k) {
          if constexpr (!CompactRoutes) {
            if (src_indices[k] < 0) continue;
          }
          const T* src =
              input_ + static_cast<int64_t>(src_indices[k]) * hidden_dim_ + local_id * ElemsPerItem + loop * Stride;
          using vec_t = sycl::vec<T, ElemsPerItem>;
          vec_t reg = *(reinterpret_cast<const vec_t*>(src));
          for (int j = 0; j < ElemsPerItem; ++j) {
            if constexpr (APPLY_ROUTED_SCALING) {
              acc[j] += static_cast<float>(reg[j]) * weights[k] * routed_scaling_factor_;
            } else {
              acc[j] += static_cast<float>(reg[j]) * weights[k];
            }
          }
        }

        using vec_t = sycl::vec<T, ElemsPerItem>;
        vec_t store;
        for (int j = 0; j < ElemsPerItem; ++j) {
          store[j] = static_cast<T>(acc[j]);
        }
        *(reinterpret_cast<vec_t*>(dst_base + loop * Stride)) = store;
      }
    }
  }
  const T* input_;
  T* output_;
  const int32_t* dst2src_map_;
  const T1* factors_;
  const int32_t topk_;
  const int32_t hidden_dim_;
  float routed_scaling_factor_;
};

template <typename T, typename T1, bool APPLY_ROUTED_SCALING>
void apply_shuffle_mul_sum_impl(
    const T* input,
    T* output,
    const int32_t* dst2src_map,
    const T1* factors,
    const uint32_t out_tkns,
    const uint32_t out_hidden_dims,
    const int topk,
    float routed_scaling_factor) {
  auto stream = at::xpu::getCurrentXPUStream();
  auto queue = stream.queue();

  const auto launch = [&]<bool CompactRoutes>() {
    using Kernel = ApplyShuffleMulSum<T, T1, APPLY_ROUTED_SCALING, CompactRoutes>;
    sycl::range<1> global_range{out_tkns * Kernel::WGSize};
    sycl::range<1> local_range{Kernel::WGSize};
    Kernel task(input, output, dst2src_map, factors, topk, out_hidden_dims, routed_scaling_factor);
    sycl_kernel_submit(global_range, local_range, queue, task);
  };
  constexpr int Stride = ApplyShuffleMulSum<T, T1, APPLY_ROUTED_SCALING, true>::Stride;
  // Compaction removes repeated checks for wide rows and avoids work for narrow
  // rows. On a fully occupied single-vector row, it only adds setup overhead.
  if (out_hidden_dims > Stride || out_hidden_dims <= Stride / 2)
    launch.template operator()<true>();
  else
    launch.template operator()<false>();
  return;
}

SGL_KERNEL_EXPORT void apply_shuffle_mul_sum(
    const torch::Tensor& input,
    torch::Tensor& output,
    const torch::Tensor& permutation,
    double routed_scaling_factor,
    const std::optional<torch::Tensor>& factors) {
  int m = output.size(0);
  if (m == 0) return;
  TORCH_CHECK(permutation.size(0) % m == 0, "apply_shuffle_mul_sum: permutation must have output rows * topk entries");
  int topk = int(permutation.size(0) / m);
  TORCH_CHECK(topk >= 1 && topk <= 16, "apply_shuffle_mul_sum supports topk in [1, 16], got ", topk);
  bool use_routed_scaling = routed_scaling_factor != 1.0f;

#if defined(CUTLASS_SYCL_PROFILING_ENABLED)
  auto profiling_queue = at::xpu::getCurrentXPUStream().queue();
  SGL_KERNEL_PERF_BEGIN(perf, "apply_shuffle_mul_sum", profiling_queue);
#endif

  AT_DISPATCH_FLOATING_TYPES_V2(input.scalar_type(), "apply_shuffle_mul_sum", [&] {
    using input_t = sycl_type_t<scalar_t>;
    const auto factors_dtype = factors.has_value() ? factors->scalar_type() : input.scalar_type();

    AT_DISPATCH_WEIGHT_TYPES(scalar_t, factors_dtype, "apply_shuffle_mul_sum factors", [&] {
      using factors_t = sycl_type_t<weight_t>;
      const auto* factors_ptr = factors.has_value() ? reinterpret_cast<const factors_t*>(factors->data_ptr()) : nullptr;

      SGL_DISPATCH_BOOL(use_routed_scaling, APPLY_ROUTED_SCALING, [&] {
        apply_shuffle_mul_sum_impl<input_t, factors_t, APPLY_ROUTED_SCALING>(
            reinterpret_cast<const input_t*>(input.data_ptr()),
            reinterpret_cast<input_t*>(output.data_ptr()),
            permutation.data_ptr<int32_t>(),
            factors_ptr,
            output.size(0),
            output.size(1),
            topk,
            routed_scaling_factor);
      });
    });
  });

#if defined(CUTLASS_SYCL_PROFILING_ENABLED)
  // apply_shuffle_mul_sum: for each output row, weighted sum of topk source rows into hidden_dim.
  const int hidden_dim = output.size(1);
  const double flops = 3.0 * static_cast<double>(m) * static_cast<double>(hidden_dim) * static_cast<double>(topk) +
                       static_cast<double>(m) * static_cast<double>(hidden_dim);
  const double bytes =
      static_cast<double>(input.numel()) * static_cast<double>(input.element_size()) +
      static_cast<double>(output.numel()) * static_cast<double>(output.element_size()) +
      static_cast<double>(permutation.numel()) * static_cast<double>(permutation.element_size()) +
      (factors.has_value() ? static_cast<double>(factors->numel()) * static_cast<double>(factors->element_size())
                           : 0.0);
  SGL_KERNEL_PERF_END(perf, bytes, flops);
#endif
  return;
}
