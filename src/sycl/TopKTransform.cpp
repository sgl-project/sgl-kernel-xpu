#include <ATen/ATen.h>
#include <c10/core/DeviceGuard.h>
#include <c10/xpu/XPUStream.h>
#include <torch/all.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <optional>
#include <sycl/sycl.hpp>
#include <type_traits>

#include "SGLKernelPerf.h"
#include "SYCLHelpers.h"
#include "Utils.h"
#include "dsa_topk/topk_dsa.hpp"
#include "dsa_topk/topk_prefill_medium.hpp"
#include "sgl_kernel_export.h"

namespace {
// Shared-memory staging buffers are sized for the largest supported topk.
constexpr int kMaxTopK = 2048;
constexpr std::array<int, 2> kSupportedTopK = {512, kMaxTopK};
constexpr int kThreadsPerBlock = 1024;
constexpr int kRadix = 256;
constexpr int kHistPad = 128;  // padding so suffix-sum can read [tx + j] safely
constexpr int kHistStride = kRadix + kHistPad;
constexpr int kSmemInputBytes = 32 * 1024;  // 32 KB for ping-pong index buffer
constexpr int kSmemInputSize = kSmemInputBytes / (2 * sizeof(int32_t));

bool is_supported_topk(int64_t topk) {
  return std::find(kSupportedTopK.begin(), kSupportedTopK.end(), topk) != kSupportedTopK.end();
}

std::string get_supported_topk_str() {
  std::string s;
  for (int topk : kSupportedTopK) {
    if (!s.empty()) s += " or ";
    s += std::to_string(topk);
  }
  return s;
}

inline uint8_t convert_to_uint8(float x) {
  sycl::half h = static_cast<sycl::half>(x);
  uint16_t bits = sycl::bit_cast<uint16_t>(h);
  uint16_t key = (bits & 0x8000u) ? static_cast<uint16_t>(~bits) : static_cast<uint16_t>(bits | 0x8000u);
  return static_cast<uint8_t>(key >> 8);
}

inline uint32_t convert_to_uint32(float x) {
  uint32_t bits = sycl::bit_cast<uint32_t>(x);
  return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
}

using LocalAtomic = sycl::atomic_ref<
    int32_t,
    sycl::memory_order::relaxed,
    sycl::memory_scope::work_group,
    sycl::access::address_space::local_space>;

inline int32_t lm_atomic_add(int32_t& v, int32_t delta) {
  return LocalAtomic(v).fetch_add(delta);
}

inline int wg_reserve(sycl::nd_item<1>& item, int32_t& counter, int want) {
  auto g = item.get_group();
  const int my_off = sycl::exclusive_scan_over_group(g, want, sycl::plus<int>());
  const int wg_total = sycl::reduce_over_group(g, want, sycl::plus<int>());
  int wg_base = 0;
  if (item.get_local_id(0) == 0 && wg_total > 0) {
    wg_base = LocalAtomic(counter).fetch_add(wg_total);
  }
  wg_base = sycl::group_broadcast(g, wg_base, 0);
  return wg_base + my_off;
}

inline int wg_reserve_dec(sycl::nd_item<1>& item, int32_t& counter, int want) {
  auto g = item.get_group();
  const int my_off = sycl::exclusive_scan_over_group(g, want, sycl::plus<int>());
  const int wg_total = sycl::reduce_over_group(g, want, sycl::plus<int>());
  int wg_base = 0;
  if (item.get_local_id(0) == 0 && wg_total > 0) {
    wg_base = LocalAtomic(counter).fetch_add(-wg_total);
  }
  wg_base = sycl::group_broadcast(g, wg_base, 0);
  return wg_base - my_off;
}

inline void run_cumsum(sycl::nd_item<1>& item, int32_t* s_histogram_buf /* [2][kHistStride] */) {
  const int tx = static_cast<int>(item.get_local_id(0));
#pragma unroll 8
  for (int i = 0; i < 8; ++i) {
    const int j = 1 << i;
    const int k = i & 1;
    if (tx < kRadix) {
      int32_t value = s_histogram_buf[k * kHistStride + tx];
      if (tx < kRadix - j) {
        value += s_histogram_buf[k * kHistStride + tx + j];
      }
      s_histogram_buf[(k ^ 1) * kHistStride + tx] = value;
    }
    item.barrier(sycl::access::fence_space::local_space);
  }
}

inline void
radix_topk(sycl::nd_item<1>& item, const float* input, int32_t* index, int row_start, int length, int topk = kMaxTopK) {
  auto g = item.get_group();

  int32_t* s_histogram_buf = *sycl::ext::oneapi::group_local_memory_for_overwrite<int32_t[2 * kHistStride]>(g);
  int32_t& s_counter = *sycl::ext::oneapi::group_local_memory_for_overwrite<int32_t>(g);
  int32_t& s_threshold_bin_id = *sycl::ext::oneapi::group_local_memory_for_overwrite<int32_t>(g);
  int32_t* s_num_input = *sycl::ext::oneapi::group_local_memory_for_overwrite<int32_t[2]>(g);
  int32_t& s_last_remain = *sycl::ext::oneapi::group_local_memory_for_overwrite<int32_t>(g);
  int32_t& s_topk = *sycl::ext::oneapi::group_local_memory_for_overwrite<int32_t>(g);
  int32_t* s_input_idx = *sycl::ext::oneapi::group_local_memory_for_overwrite<int32_t[2 * kSmemInputSize]>(g);

  const int tx = static_cast<int>(item.get_local_id(0));

  if (tx < kRadix + 1) {
    s_histogram_buf[tx] = 0;
    s_histogram_buf[kHistStride + tx] = 0;
  }
  if (tx == 0) {
    s_topk = topk;
  }
  item.barrier(sycl::access::fence_space::local_space);

  for (int idx = tx; idx < length; idx += kThreadsPerBlock) {
    const int bin = static_cast<int>(convert_to_uint8(input[idx + row_start]));
    LocalAtomic(s_histogram_buf[bin]).fetch_add(1);
  }
  item.barrier(sycl::access::fence_space::local_space);

  run_cumsum(item, s_histogram_buf);

  const int topk_cur_stage1 = s_topk;
  if (tx < kRadix && s_histogram_buf[tx] > topk_cur_stage1 && s_histogram_buf[tx + 1] <= topk_cur_stage1) {
    s_threshold_bin_id = tx;
    s_num_input[0] = 0;
    s_counter = 0;
  }
  item.barrier(sycl::access::fence_space::local_space);

  int threshold_bin = s_threshold_bin_id;
  if (tx == 0) {
    s_topk = s_topk - s_histogram_buf[threshold_bin + 1];
  }
  item.barrier(sycl::access::fence_space::local_space);

  const int n_iters_full = (length + kThreadsPerBlock - 1) / kThreadsPerBlock;

  if (s_topk == 0) {
    for (int it = 0; it < n_iters_full; ++it) {
      const int idx = it * kThreadsPerBlock + tx;
      const bool valid = (idx < length);
      int bin = -1;
      if (valid) {
        bin = static_cast<int>(convert_to_uint8(input[idx + row_start]));
      }
      const int want = (valid && bin > threshold_bin) ? 1 : 0;
      const int pos = wg_reserve(item, s_counter, want);
      if (want) {
        index[pos] = idx;
      }
    }
    item.barrier(sycl::access::fence_space::local_space);
    return;
  }

  if (tx < kRadix + 1) {
    s_histogram_buf[tx] = 0;
  }
  item.barrier(sycl::access::fence_space::local_space);

  for (int it = 0; it < n_iters_full; ++it) {
    const int idx = it * kThreadsPerBlock + tx;
    const bool valid = (idx < length);
    float raw = 0.0f;
    int bin = -1;
    if (valid) {
      raw = input[idx + row_start];
      bin = static_cast<int>(convert_to_uint8(raw));
    }
    const int want_out = (valid && bin > threshold_bin) ? 1 : 0;
    const int want_stash = (valid && bin == threshold_bin) ? 1 : 0;

    const int out_pos = wg_reserve(item, s_counter, want_out);
    if (want_out) {
      index[out_pos] = idx;
    }

    const int stash_pos = wg_reserve(item, s_num_input[0], want_stash);
    if (want_stash && stash_pos < kSmemInputSize) {
      s_input_idx[0 * kSmemInputSize + stash_pos] = idx;
      const uint32_t b32 = convert_to_uint32(raw);
      const int sub_bin = static_cast<int>((b32 >> 24) & 0xFFu);
      LocalAtomic(s_histogram_buf[sub_bin]).fetch_add(1);
    }
  }
  item.barrier(sycl::access::fence_space::local_space);

#pragma unroll 4
  for (int round = 0; round < 4; ++round) {
    const int r_idx = round & 1;

    const int raw_num = s_num_input[r_idx];
    const int num_input = (raw_num < kSmemInputSize) ? raw_num : kSmemInputSize;

    run_cumsum(item, s_histogram_buf);

    const int topk_cur = s_topk;
    if (tx < kRadix && s_histogram_buf[tx] > topk_cur && s_histogram_buf[tx + 1] <= topk_cur) {
      s_threshold_bin_id = tx;
      s_num_input[r_idx ^ 1] = 0;
      s_last_remain = topk_cur - s_histogram_buf[tx + 1];
    }
    item.barrier(sycl::access::fence_space::local_space);

    threshold_bin = s_threshold_bin_id;
    // Update s_topk (single-thread write + barrier).
    if (tx == 0) {
      s_topk = s_topk - s_histogram_buf[threshold_bin + 1];
    }
    item.barrier(sycl::access::fence_space::local_space);

    const int offset = 24 - round * 8;
    const int iter_count = (num_input + kThreadsPerBlock - 1) / kThreadsPerBlock;

    if (s_topk == 0) {
      for (int it = 0; it < iter_count; ++it) {
        const int i = it * kThreadsPerBlock + tx;
        const bool valid = (i < num_input);
        int idx = 0;
        int bin = -1;
        if (valid) {
          idx = s_input_idx[r_idx * kSmemInputSize + i];
          bin = static_cast<int>((convert_to_uint32(input[idx + row_start]) >> offset) & 0xFFu);
        }
        const int want = (valid && bin > threshold_bin) ? 1 : 0;
        const int pos = wg_reserve(item, s_counter, want);
        if (want) {
          index[pos] = idx;
        }
      }
      item.barrier(sycl::access::fence_space::local_space);
      break;
    }

    if (tx < kRadix + 1) {
      s_histogram_buf[tx] = 0;
    }
    item.barrier(sycl::access::fence_space::local_space);

    for (int it = 0; it < iter_count; ++it) {
      const int i = it * kThreadsPerBlock + tx;
      const bool valid = (i < num_input);
      int idx = 0;
      float raw = 0.0f;
      int bin = -1;
      if (valid) {
        idx = s_input_idx[r_idx * kSmemInputSize + i];
        raw = input[idx + row_start];
        bin = static_cast<int>((convert_to_uint32(raw) >> offset) & 0xFFu);
      }
      const int want_out = (valid && bin > threshold_bin) ? 1 : 0;
      const int out_pos = wg_reserve(item, s_counter, want_out);
      if (want_out) {
        index[out_pos] = idx;
      }

      if (round == 3) {
        const int want_last = (valid && bin == threshold_bin) ? 1 : 0;
        const int last_pos = wg_reserve_dec(item, s_last_remain, want_last);
        if (want_last && last_pos > 0) {
          index[topk - last_pos] = idx;
        }
      } else {
        const int want_stash = (valid && bin == threshold_bin) ? 1 : 0;
        const int stash_pos = wg_reserve(item, s_num_input[r_idx ^ 1], want_stash);
        if (want_stash && stash_pos < kSmemInputSize) {
          s_input_idx[(r_idx ^ 1) * kSmemInputSize + stash_pos] = idx;
          const uint32_t b32 = convert_to_uint32(raw);
          const int sub_bin = static_cast<int>((b32 >> (offset - 8)) & 0xFFu);
          LocalAtomic(s_histogram_buf[sub_bin]).fetch_add(1);
        }
      }
    }
    item.barrier(sycl::access::fence_space::local_space);
  }
}

inline void trivial_topk(sycl::nd_item<1>& item, int32_t* indices, int length, int topk = kMaxTopK) {
  const int tx = static_cast<int>(item.get_local_id(0));
  for (int i = tx; i < topk; i += kThreadsPerBlock) {
    indices[i] = (i < length) ? i : -1;
  }
}

inline void trivial_topk_transform(
    sycl::nd_item<1>& item, int length, int32_t* dst_page_entry, const int32_t* src_page_entry, int topk = kMaxTopK) {
  const int tx = static_cast<int>(item.get_local_id(0));
  for (int i = tx; i < topk; i += kThreadsPerBlock) {
    dst_page_entry[i] = (i < length) ? src_page_entry[i] : -1;
  }
}

inline void trivial_topk_transform_ragged(
    sycl::nd_item<1>& item, int length, int32_t* dst_indices_entry, int32_t offset, int topk = kMaxTopK) {
  const int tx = static_cast<int>(item.get_local_id(0));
  for (int i = tx; i < topk; i += kThreadsPerBlock) {
    dst_indices_entry[i] = (i < length) ? (i + offset) : -1;
  }
}

inline void trivial_topk_transform_paged(
    sycl::nd_item<1>& item,
    int length,
    int topk,
    int32_t* dst_page_entry,
    const int32_t* src_page_entry,
    int32_t* dst_raw_entry,
    int page_bits) {
  const int32_t page_mask = (1 << page_bits) - 1;
  const int tx = static_cast<int>(item.get_local_id(0));
  for (int i = tx; i < topk; i += kThreadsPerBlock) {
    if (i < length) {
      const int32_t page_id = src_page_entry[i >> page_bits];
      dst_page_entry[i] = (page_id << page_bits) | (i & page_mask);
      if (dst_raw_entry) dst_raw_entry[i] = i;
    } else {
      dst_page_entry[i] = -1;
      if (dst_raw_entry) dst_raw_entry[i] = -1;
    }
  }
}

struct FastTopKParams {
  const float* input;
  const int32_t* row_starts;
  int32_t* indices;
  const int32_t* lengths;
  int64_t input_stride;
};

FastTopKParams get_params(
    const at::Tensor& score,
    const at::Tensor& lengths,
    std::optional<at::Tensor> row_starts_opt = std::nullopt,
    std::optional<at::Tensor> indices_opt = std::nullopt) {
  CHECK_LAST_DIM_CONTIGUOUS_INPUT(2, at::kFloat, score);
  const auto B = score.size(0);
  if (row_starts_opt.has_value()) {
    const auto& row_starts = row_starts_opt.value();
    CHECK_INPUT(1, at::kInt, row_starts);
    CHECK_SHAPE(row_starts, B);
  }
  CHECK_INPUT(1, at::kInt, lengths);
  CHECK_SHAPE(lengths, B);

  int32_t* indices_ptr = nullptr;
  if (indices_opt.has_value()) {
    const auto& indices = indices_opt.value();
    CHECK_INPUT(2, at::kInt, indices);
    CHECK_SHAPE(indices, B, indices.size(1));
    TORCH_CHECK(is_supported_topk(indices.size(1)), "topk (indices.size(1)) must be ", get_supported_topk_str());
    indices_ptr = indices.data_ptr<int32_t>();
  }

  FastTopKParams params{};
  params.input = score.data_ptr<float>();
  params.row_starts = row_starts_opt.has_value() ? row_starts_opt->data_ptr<int32_t>() : nullptr;
  params.indices = indices_ptr;
  params.lengths = lengths.data_ptr<int32_t>();
  params.input_stride = score.stride(0);
  return params;
}

struct FastTopKDsaKernel : public __SYCL_KER_CONFIG_CONVENTION__ {
  FastTopKParams params;
  int topk;
  sycl::local_accessor<sgl_kernel::dsa_topk::Smem, 1> smem;

  FastTopKDsaKernel(const FastTopKParams& p, int k) : params(p), topk(k) {}

  void sycl_ker_config_convention(sycl::handler& cgh) {
    smem = sycl::local_accessor<sgl_kernel::dsa_topk::Smem, 1>(1, cgh);
  }

  [[sycl::reqd_sub_group_size(32)]] void operator()(sycl::nd_item<1> item) const {
    const int64_t bid = static_cast<int64_t>(item.get_group(0));
    const int row_start = params.row_starts ? params.row_starts[bid] : 0;
    const int length = params.lengths[bid];
    int32_t* indice = params.indices + bid * topk;
    const float* score = params.input + bid * params.input_stride;

    if (length <= topk) {
      trivial_topk(item, indice, length, topk);
    } else {
      sgl_kernel::dsa_topk::TopKProblem problem{
          score + row_start, indice, static_cast<uint32_t>(topk), static_cast<uint32_t>(length)};
      sgl_kernel::dsa_topk::select(item, problem, &smem[0]);
    }
  }
};

struct FastTopKMediumPrefillKernel : public __SYCL_KER_CONFIG_CONVENTION__ {
  FastTopKParams params;
  int topk;
  sycl::local_accessor<sgl_kernel::prefill_topk::Scratch, 1> smem;

  FastTopKMediumPrefillKernel(const FastTopKParams& p, int k) : params(p), topk(k) {}

  void sycl_ker_config_convention(sycl::handler& cgh) {
    smem = sycl::local_accessor<sgl_kernel::prefill_topk::Scratch, 1>(1, cgh);
  }

  [[sycl::reqd_sub_group_size(32)]] void operator()(sycl::nd_item<3> item) const {
    const int64_t row = item.get_group(0);
    const int start = params.row_starts ? params.row_starts[row] : 0;
    const float* input = params.input + row * params.input_stride + start;
    sgl_kernel::prefill_topk::select(item, input, params.lengths[row], params.indices + row * topk, smem[0], topk);
  }
};

struct FastTopKTransformFusedDecodeKernel : public __SYCL_KER_CONFIG_CONVENTION__ {
  FastTopKParams params;
  int32_t* dst_page_table;
  const int32_t* src_page_table;
  int64_t src_stride;

  sycl::local_accessor<int32_t, 1> s_indices_;

  FastTopKTransformFusedDecodeKernel(const FastTopKParams& p, int32_t* dst, const int32_t* src, int64_t stride)
      : params(p), dst_page_table(dst), src_page_table(src), src_stride(stride) {}

  void sycl_ker_config_convention(sycl::handler& cgh) {
    s_indices_ = sycl::local_accessor<int32_t, 1>(kMaxTopK, cgh);
  }

  [[sycl::reqd_sub_group_size(32)]] void operator()(sycl::nd_item<1> item) const {
    const int64_t bid = static_cast<int64_t>(item.get_group(0));
    const int tid = static_cast<int>(item.get_local_id(0));
    const int length = params.lengths[bid];
    const int32_t* src_entry = src_page_table + bid * src_stride;
    int32_t* dst_entry = dst_page_table + bid * kMaxTopK;
    const float* score = params.input + bid * params.input_stride;

    if (length <= kMaxTopK) {
      trivial_topk_transform(item, length, dst_entry, src_entry);
      return;
    }

    int32_t* s_idx = s_indices_.get_multi_ptr<sycl::access::decorated::no>().get();

    radix_topk(item, score, s_idx, /*row_start=*/0, length);

    static_assert(kMaxTopK == 2 * kThreadsPerBlock, "kMaxTopK must be 2 * kThreadsPerBlock");
    const int i0 = tid;
    const int i1 = tid + kThreadsPerBlock;
    const int p0 = s_idx[i0];
    const int p1 = s_idx[i1];
    dst_entry[i0] = src_entry[p0];
    dst_entry[i1] = src_entry[p1];
  }
};

struct FastTopKTransformFusedPrefillKernel : public __SYCL_KER_CONFIG_CONVENTION__ {
  FastTopKParams params;
  int32_t* dst_page_table;
  const int32_t* src_page_table;
  int64_t src_stride;
  const int32_t* cu_seqlens_q;
  int64_t prefill_bs;

  sycl::local_accessor<int32_t, 1> s_indices_;
  sycl::local_accessor<int32_t, 1> s_src_row_;  // [1] selected src row id

  FastTopKTransformFusedPrefillKernel(
      const FastTopKParams& p, int32_t* dst, const int32_t* src, int64_t stride, const int32_t* cu_q, int64_t pbs)
      : params(p), dst_page_table(dst), src_page_table(src), src_stride(stride), cu_seqlens_q(cu_q), prefill_bs(pbs) {}

  void sycl_ker_config_convention(sycl::handler& cgh) {
    s_indices_ = sycl::local_accessor<int32_t, 1>(kMaxTopK, cgh);
    s_src_row_ = sycl::local_accessor<int32_t, 1>(1, cgh);
  }

  [[sycl::reqd_sub_group_size(32)]] void operator()(sycl::nd_item<1> item) const {
    const int64_t bid = static_cast<int64_t>(item.get_group(0));
    const int tid = static_cast<int>(item.get_local_id(0));
    const int length = params.lengths[bid];
    const int row_start = params.row_starts ? params.row_starts[bid] : 0;
    int32_t* dst_entry = dst_page_table + bid * kMaxTopK;
    const float* score = params.input + bid * params.input_stride;

    int32_t* s_src_row = s_src_row_.get_multi_ptr<sycl::access::decorated::no>().get();

    if (tid == 0) {
      s_src_row[0] = 0;
    }
    item.barrier(sycl::access::fence_space::local_space);

    if (prefill_bs <= kThreadsPerBlock) {
      if (tid < prefill_bs) {
        if (bid >= cu_seqlens_q[tid] && bid < cu_seqlens_q[tid + 1]) {
          s_src_row[0] = tid;
        }
      }
    } else {
      for (int64_t i = tid; i < prefill_bs; i += kThreadsPerBlock) {
        if (bid >= cu_seqlens_q[i] && bid < cu_seqlens_q[i + 1]) {
          s_src_row[0] = static_cast<int32_t>(i);
        }
      }
    }
    item.barrier(sycl::access::fence_space::local_space);

    const int32_t* src_entry = src_page_table + s_src_row[0] * src_stride;

    if (length <= kMaxTopK) {
      trivial_topk_transform(item, length, dst_entry, src_entry);
      return;
    }

    int32_t* s_idx = s_indices_.get_multi_ptr<sycl::access::decorated::no>().get();

    radix_topk(item, score, s_idx, row_start, length);

    static_assert(kMaxTopK == 2 * kThreadsPerBlock, "kMaxTopK must be 2 * kThreadsPerBlock");
    const int i0 = tid;
    const int i1 = tid + kThreadsPerBlock;
    const int p0 = s_idx[i0];
    const int p1 = s_idx[i1];
    dst_entry[i0] = src_entry[p0];
    dst_entry[i1] = src_entry[p1];
  }
};

struct FastTopKTransformRaggedFusedKernel : public __SYCL_KER_CONFIG_CONVENTION__ {
  FastTopKParams params;
  int32_t* topk_indices_ragged;
  const int32_t* topk_indices_offset;

  sycl::local_accessor<int32_t, 1> s_indices_;

  FastTopKTransformRaggedFusedKernel(const FastTopKParams& p, int32_t* out, const int32_t* off)
      : params(p), topk_indices_ragged(out), topk_indices_offset(off) {}

  void sycl_ker_config_convention(sycl::handler& cgh) {
    s_indices_ = sycl::local_accessor<int32_t, 1>(kMaxTopK, cgh);
  }

  [[sycl::reqd_sub_group_size(32)]] void operator()(sycl::nd_item<1> item) const {
    const int64_t bid = static_cast<int64_t>(item.get_group(0));
    const int tid = static_cast<int>(item.get_local_id(0));
    const int row_start = params.row_starts ? params.row_starts[bid] : 0;
    const int length = params.lengths[bid];
    int32_t* dst_entry = topk_indices_ragged + bid * kMaxTopK;
    const float* score = params.input + bid * params.input_stride;
    const int32_t offset = topk_indices_offset[bid];

    if (length <= kMaxTopK) {
      trivial_topk_transform_ragged(item, length, dst_entry, offset);
      return;
    }

    int32_t* s_idx = s_indices_.get_multi_ptr<sycl::access::decorated::no>().get();

    radix_topk(item, score, s_idx, row_start, length);

    static_assert(kMaxTopK == 2 * kThreadsPerBlock, "kMaxTopK must be 2 * kThreadsPerBlock");
    const int i0 = tid;
    const int i1 = tid + kThreadsPerBlock;
    dst_entry[i0] = s_idx[i0] + offset;
    dst_entry[i1] = s_idx[i1] + offset;
  }
};

struct TopKTransformPagedKernel : public __SYCL_KER_CONFIG_CONVENTION__ {
  const float* score;
  const int32_t* seq_lens;
  const int32_t* page_tables;
  int32_t* out_page_indices;
  int32_t* out_raw_indices;
  int64_t score_row_stride;
  int64_t page_table_row_stride;
  int page_bits;
  int topk;

  sycl::local_accessor<int32_t, 1> s_indices_;

  TopKTransformPagedKernel(
      const float* score,
      const int32_t* seq_lens,
      const int32_t* page_tables,
      int32_t* out_page_indices,
      int32_t* out_raw_indices,
      int64_t score_row_stride,
      int64_t page_table_row_stride,
      int page_bits,
      int topk)
      : score(score),
        seq_lens(seq_lens),
        page_tables(page_tables),
        out_page_indices(out_page_indices),
        out_raw_indices(out_raw_indices),
        score_row_stride(score_row_stride),
        page_table_row_stride(page_table_row_stride),
        page_bits(page_bits),
        topk(topk) {}

  void sycl_ker_config_convention(sycl::handler& cgh) {
    s_indices_ = sycl::local_accessor<int32_t, 1>(kMaxTopK, cgh);
  }

  [[sycl::reqd_sub_group_size(32)]] void operator()(sycl::nd_item<1> item) const {
    const int64_t bid = static_cast<int64_t>(item.get_group(0));
    const int tid = static_cast<int>(item.get_local_id(0));
    const int length = seq_lens[bid];
    const int32_t* src_pt = page_tables ? (page_tables + bid * page_table_row_stride) : nullptr;
    int32_t* dst_pi = out_page_indices + bid * static_cast<int64_t>(topk);
    int32_t* dst_ri = out_raw_indices ? (out_raw_indices + bid * static_cast<int64_t>(topk)) : nullptr;
    const float* row_score = score + bid * score_row_stride;

    if (length <= topk) {
      if (src_pt) {
        trivial_topk_transform_paged(item, length, topk, dst_pi, src_pt, dst_ri, page_bits);
      } else {
        trivial_topk(item, dst_pi, length, topk);
      }
      return;
    }

    int32_t* s_idx = s_indices_.get_multi_ptr<sycl::access::decorated::no>().get();

    radix_topk(item, row_score, s_idx, /*row_start=*/0, length, topk);

    const int32_t page_mask = (1 << page_bits) - 1;
    for (int i = tid; i < topk; i += kThreadsPerBlock) {
      const int p = s_idx[i];
      if (src_pt) {
        const int32_t page_id = src_pt[p >> page_bits];
        dst_pi[i] = (page_id << page_bits) | (p & page_mask);
        if (dst_ri) dst_ri[i] = p;
      } else {
        dst_pi[i] = p;
      }
    }
  }
};

// One row's candidate columns for the DSA top-k: column i scores position
// blocks[i / block_size] * block_size + i % block_size; -inf when its block is
// -1 or the position is past min(length, width). Writes positions straight to
// the output, -1 for picks of -inf (and so of non-candidate) columns.
template <typename score_t>
struct BlockCandidates {
  const score_t* scores;  // the row
  const int32_t* blocks;  // the row's candidate block ids
  int32_t* out;           // the row's output positions
  uint32_t topk;
  uint32_t seq_len;  // candidate columns, up to the last live block
  int64_t score_col_stride;
  int64_t limit;  // min(length, width)
  int block_size;
  int block_shift;  // log2(block_size), -1 when not a power of two

  float score(int64_t pos) const {
    return pos < 0 ? -std::numeric_limits<float>::infinity() : static_cast<float>(scores[pos * score_col_stride]);
  }
  int64_t position(uint32_t i) const {
    const uint32_t slot = block_shift >= 0 ? i >> block_shift : i / block_size;
    const uint32_t offset = block_shift >= 0 ? i & (block_size - 1) : i % block_size;
    const int32_t block = blocks[slot];
    const int64_t pos = static_cast<int64_t>(block) * block_size + offset;
    return block < 0 || pos >= limit ? -1 : pos;
  }
  float load(uint32_t i) const {
    return score(position(i));
  }
  void write(uint32_t slot, uint32_t idx, float value) const {
    out[slot] = value == -std::numeric_limits<float>::infinity() ? -1 : static_cast<int32_t>(position(idx));
  }
  // One block per thread: its id is read once and its scores are contiguous.
  template <typename F>
  void for_each(const sycl::nd_item<1>& item, F&& fn) const {
    const uint32_t slots = seq_len / block_size;
    [[maybe_unused]] const bool vec4 =
        score_col_stride == 1 && block_size % 4 == 0 && (reinterpret_cast<uintptr_t>(scores) & 0xF) == 0;
    for (uint32_t s = item.get_local_linear_id(); s < slots; s += kThreadsPerBlock) {
      const int32_t block = blocks[s];
      const int64_t base = static_cast<int64_t>(block) * block_size;
      int j = 0;
      if constexpr (std::is_same_v<score_t, float>) {
        if (vec4 && block >= 0) {
          for (; j + 4 <= block_size && base + j + 4 <= limit; j += 4) {
            const auto v = *reinterpret_cast<const sycl::vec<float, 4>*>(scores + base + j);
#pragma unroll
            for (int e = 0; e < 4; ++e)
              fn(v[e], s * block_size + j + e);
          }
        }
      }
      for (; j < block_size; ++j) {
        const int64_t pos = block < 0 || base + j >= limit ? -1 : base + j;
        fn(score(pos), s * block_size + j);
      }
    }
  }
};

template <typename score_t>
struct TopKAmongBlocksKernel : public __SYCL_KER_CONFIG_CONVENTION__ {
  const score_t* scores;
  const int32_t* lengths;
  const int32_t* blocks;
  int32_t* output;
  int64_t score_row_stride;
  int64_t score_col_stride;
  int64_t width;
  int block_count;
  int block_size;
  int block_shift;
  int topk;
  sycl::local_accessor<sgl_kernel::dsa_topk::Smem, 1> smem;

  TopKAmongBlocksKernel(
      const score_t* scores,
      const int32_t* lengths,
      const int32_t* blocks,
      int32_t* output,
      int64_t score_row_stride,
      int64_t score_col_stride,
      int64_t width,
      int block_count,
      int block_size,
      int block_shift,
      int topk)
      : scores(scores),
        lengths(lengths),
        blocks(blocks),
        output(output),
        score_row_stride(score_row_stride),
        score_col_stride(score_col_stride),
        width(width),
        block_count(block_count),
        block_size(block_size),
        block_shift(block_shift),
        topk(topk) {}

  void sycl_ker_config_convention(sycl::handler& cgh) {
    smem = sycl::local_accessor<sgl_kernel::dsa_topk::Smem, 1>(1, cgh);
  }

  [[sycl::reqd_sub_group_size(32)]] void operator()(sycl::nd_item<1> item) const {
    const int64_t row = item.get_group(0);
    const int tid = item.get_local_id(0);
    const int32_t* row_blocks = blocks + row * block_count;
    // Trailing -1 blocks hold only -inf columns: stop the row at its last live block.
    int live = 0;
    for (int s = tid; s < block_count; s += kThreadsPerBlock)
      if (row_blocks[s] >= 0) live = s + 1;
    live = sycl::reduce_over_group(item.get_group(), live, sycl::maximum<int>());

    BlockCandidates<score_t> problem{
        scores + row * score_row_stride,
        row_blocks,
        output + row * topk,
        static_cast<uint32_t>(topk),
        static_cast<uint32_t>(live) * static_cast<uint32_t>(block_size),
        score_col_stride,
        sycl::min(static_cast<int64_t>(lengths[row]), width),
        block_size,
        block_shift};
    if (problem.seq_len <= problem.topk) {
      for (uint32_t i = tid; i < problem.topk; i += kThreadsPerBlock)
        problem.write(i, i, i < problem.seq_len ? problem.load(i) : -std::numeric_limits<float>::infinity());
    } else {
      sgl_kernel::dsa_topk::select(item, problem, &smem[0]);
    }
  }
};

// A whole row as the candidates, column i being position i: the DSA top-k of
// fast_topk for any k, with -1 for picks of -inf columns.
template <typename score_t>
struct RowCandidates {
  const score_t* scores;  // the row
  int32_t* out;           // the row's output positions
  uint32_t topk;
  uint32_t seq_len;  // min(length, width)
  int64_t score_col_stride;

  float load(uint32_t i) const {
    return static_cast<float>(scores[static_cast<int64_t>(i) * score_col_stride]);
  }
  void write(uint32_t slot, uint32_t idx, float value) const {
    out[slot] = value == -std::numeric_limits<float>::infinity() ? -1 : static_cast<int32_t>(idx);
  }
  template <typename F>
  void for_each(const sycl::nd_item<1>& item, F&& fn) const {
    if constexpr (std::is_same_v<score_t, float>) {
      if (score_col_stride == 1) {
        sgl_kernel::dsa_topk::for_each_input(item, scores, seq_len, fn);
        return;
      }
    }
    for (uint32_t i = item.get_local_linear_id(); i < seq_len; i += kThreadsPerBlock)
      fn(load(i), i);
  }
};

template <typename score_t>
struct TopKAmongRowKernel : public __SYCL_KER_CONFIG_CONVENTION__ {
  const score_t* scores;
  const int32_t* lengths;
  int32_t* output;
  int64_t score_row_stride;
  int64_t score_col_stride;
  int64_t width;
  int topk;
  sycl::local_accessor<sgl_kernel::dsa_topk::Smem, 1> smem;

  TopKAmongRowKernel(
      const score_t* scores,
      const int32_t* lengths,
      int32_t* output,
      int64_t score_row_stride,
      int64_t score_col_stride,
      int64_t width,
      int topk)
      : scores(scores),
        lengths(lengths),
        output(output),
        score_row_stride(score_row_stride),
        score_col_stride(score_col_stride),
        width(width),
        topk(topk) {}

  void sycl_ker_config_convention(sycl::handler& cgh) {
    smem = sycl::local_accessor<sgl_kernel::dsa_topk::Smem, 1>(1, cgh);
  }

  [[sycl::reqd_sub_group_size(32)]] void operator()(sycl::nd_item<1> item) const {
    const int64_t row = item.get_group(0);
    const int64_t length = sycl::clamp(static_cast<int64_t>(lengths[row]), int64_t{0}, width);
    RowCandidates<score_t> problem{
        scores + row * score_row_stride,
        output + row * topk,
        static_cast<uint32_t>(topk),
        static_cast<uint32_t>(length),
        score_col_stride};
    if (problem.seq_len <= problem.topk) {
      for (uint32_t i = item.get_local_id(0); i < problem.topk; i += kThreadsPerBlock)
        problem.write(i, i, i < problem.seq_len ? problem.load(i) : -std::numeric_limits<float>::infinity());
    } else {
      sgl_kernel::dsa_topk::select(item, problem, &smem[0]);
    }
  }
};

struct TopKTransformRaggedKernel : public __SYCL_KER_CONFIG_CONVENTION__ {
  const float* score;
  const int32_t* seq_lens;
  const int32_t* row_starts;
  const int32_t* out_offsets;
  int32_t* topk_indices;
  int64_t score_row_stride;
  int topk;

  sycl::local_accessor<int32_t, 1> s_indices_;

  TopKTransformRaggedKernel(
      const float* score,
      const int32_t* seq_lens,
      const int32_t* row_starts,
      const int32_t* out_offsets,
      int32_t* topk_indices,
      int64_t score_row_stride,
      int topk)
      : score(score),
        seq_lens(seq_lens),
        row_starts(row_starts),
        out_offsets(out_offsets),
        topk_indices(topk_indices),
        score_row_stride(score_row_stride),
        topk(topk) {}

  void sycl_ker_config_convention(sycl::handler& cgh) {
    s_indices_ = sycl::local_accessor<int32_t, 1>(kMaxTopK, cgh);
  }

  [[sycl::reqd_sub_group_size(32)]] void operator()(sycl::nd_item<1> item) const {
    const int64_t bid = static_cast<int64_t>(item.get_group(0));
    const int row_start = row_starts ? row_starts[bid] : 0;
    const int length = seq_lens[bid];
    const int32_t offset = out_offsets[bid];
    int32_t* dst_entry = topk_indices + bid * static_cast<int64_t>(topk);
    const float* row_score = score + bid * score_row_stride;

    if (length <= topk) {
      trivial_topk_transform_ragged(item, length, dst_entry, offset, topk);
      return;
    }

    int32_t* s_idx = s_indices_.get_multi_ptr<sycl::access::decorated::no>().get();

    radix_topk(item, row_score, s_idx, row_start, length, topk);

    const int tid = static_cast<int>(item.get_local_id(0));
    for (int i = tid; i < topk; i += kThreadsPerBlock) {
      dst_entry[i] = s_idx[i] + offset;
    }
  }
};

}  // namespace

SGL_KERNEL_EXPORT at::Tensor
fast_topk(const at::Tensor& score, const at::Tensor& lengths, int64_t topk, std::optional<at::Tensor> row_starts_opt) {
  CHECK_INPUT(2, score);
  TORCH_CHECK(is_supported_topk(topk), "fast_topk only supports topk=", get_supported_topk_str());

  at::Tensor indices = at::empty({score.size(0), topk}, score.options().dtype(at::kInt));
  const auto params = get_params(score, lengths, row_starts_opt, indices);
  const int64_t B = score.size(0);

  auto stream = at::xpu::getCurrentXPUStream();
  auto& queue = stream.queue();

  // Many short rows, or rows dominated by ties, go to the 128-thread kernel;
  // otherwise a 1024-thread work-group per row has the lowest latency.
  const int64_t width = score.size(1);
  const int64_t min_batch = width <= 2048 ? 256 : width <= 6144 ? 2048 : 4096;
  if (B >= min_batch && width <= sgl_kernel::prefill_topk::kRowCapacity) {
    constexpr int threads = sgl_kernel::prefill_topk::kThreads;
    sycl_kernel_submit(
        sycl::range<3>(static_cast<size_t>(B) * threads, 1, 1),
        sycl::range<3>(threads, 1, 1),
        queue,
        FastTopKMediumPrefillKernel(params, static_cast<int>(topk)));
    return indices;
  }
  sycl_kernel_submit(
      sycl::range<1>(static_cast<size_t>(B) * kThreadsPerBlock),
      sycl::range<1>(kThreadsPerBlock),
      queue,
      FastTopKDsaKernel(params, static_cast<int>(topk)));
  return indices;
}

SGL_KERNEL_EXPORT at::Tensor fast_topk_transform_fused(
    const at::Tensor& score,
    const at::Tensor& lengths,
    const at::Tensor& src_page_table,
    const at::Tensor& cu_seqlens_q,
    int64_t topk,
    std::optional<at::Tensor> row_starts_opt) {
  CHECK_INPUT(2, score);
  TORCH_CHECK(topk == kMaxTopK, "fast_topk_transform_fused only supports topk=", kMaxTopK);

  const auto params = get_params(score, lengths, row_starts_opt);
  const int64_t B = score.size(0);

  CHECK_LAST_DIM_CONTIGUOUS_INPUT(2, at::kInt, src_page_table);
  CHECK_INPUT(1, at::kInt, cu_seqlens_q);

  const int64_t prefill_bs = cu_seqlens_q.size(0) - 1;
  CHECK_SHAPE(src_page_table, prefill_bs, src_page_table.size(1));
  TORCH_CHECK(prefill_bs <= B);

  at::Tensor dst_page_table = at::empty({B, kMaxTopK}, score.options().dtype(at::kInt));

  auto stream = at::xpu::getCurrentXPUStream();
  auto& queue = stream.queue();
  const int64_t src_stride = src_page_table.stride(0);

  const bool is_decode = !row_starts_opt.has_value() && prefill_bs == B;
  if (is_decode) {
    FastTopKTransformFusedDecodeKernel kernel(
        params, dst_page_table.data_ptr<int32_t>(), src_page_table.data_ptr<int32_t>(), src_stride);
    sycl_kernel_submit(
        sycl::range<1>(static_cast<size_t>(B) * kThreadsPerBlock), sycl::range<1>(kThreadsPerBlock), queue, kernel);
  } else {
    FastTopKTransformFusedPrefillKernel kernel(
        params,
        dst_page_table.data_ptr<int32_t>(),
        src_page_table.data_ptr<int32_t>(),
        src_stride,
        cu_seqlens_q.data_ptr<int32_t>(),
        prefill_bs);
    sycl_kernel_submit(
        sycl::range<1>(static_cast<size_t>(B) * kThreadsPerBlock), sycl::range<1>(kThreadsPerBlock), queue, kernel);
  }
  return dst_page_table;
}

SGL_KERNEL_EXPORT at::Tensor fast_topk_transform_ragged_fused(
    const at::Tensor& score,
    const at::Tensor& lengths,
    const at::Tensor& topk_indices_offset,
    int64_t topk,
    std::optional<at::Tensor> row_starts_opt) {
  CHECK_INPUT(2, score);
  TORCH_CHECK(topk == kMaxTopK, "fast_topk_transform_ragged_fused only supports topk=", kMaxTopK);

  const auto params = get_params(score, lengths, row_starts_opt);
  const int64_t B = score.size(0);
  CHECK_INPUT(1, at::kInt, topk_indices_offset);
  CHECK_SHAPE(topk_indices_offset, B);

  at::Tensor topk_indices_ragged = at::empty({B, kMaxTopK}, score.options().dtype(at::kInt));

  auto stream = at::xpu::getCurrentXPUStream();
  auto& queue = stream.queue();

  FastTopKTransformRaggedFusedKernel kernel(
      params, topk_indices_ragged.data_ptr<int32_t>(), topk_indices_offset.data_ptr<int32_t>());
  sycl_kernel_submit(
      sycl::range<1>(static_cast<size_t>(B) * kThreadsPerBlock), sycl::range<1>(kThreadsPerBlock), queue, kernel);
  return topk_indices_ragged;
}

namespace {
struct PagedArgs {
  at::Tensor seq_lens;
  int64_t topk;
  int page_bits;
};

PagedArgs check_topk_transform_paged_args(
    const at::Tensor& scores,
    const at::Tensor& seq_lens,
    const std::optional<at::Tensor>& page_tables_opt,
    const at::Tensor& out_page_indices,
    int64_t page_size,
    const std::optional<at::Tensor>& out_raw_indices_opt) {
  CHECK_LAST_DIM_CONTIGUOUS_INPUT(2, at::kFloat, scores);

  const int64_t B = scores.size(0);

  at::Tensor seq_lens_flat = seq_lens;
  if (seq_lens_flat.dim() == 2) {
    TORCH_CHECK(seq_lens_flat.size(1) == 1, "2-D seq_lens must have size(1) == 1");
    seq_lens_flat = seq_lens_flat.squeeze(-1);
  }
  CHECK_INPUT(1, at::kInt, seq_lens_flat);
  CHECK_SHAPE(seq_lens_flat, B);

  if (page_tables_opt.has_value()) {
    const auto& page_tables = page_tables_opt.value();
    CHECK_LAST_DIM_CONTIGUOUS_INPUT(2, at::kInt, page_tables);
    CHECK_SHAPE(page_tables, B, page_tables.size(1));
  }

  CHECK_INPUT(2, at::kInt, out_page_indices);
  CHECK_SHAPE(out_page_indices, B, out_page_indices.size(1));
  const int64_t topk = out_page_indices.size(1);
  TORCH_CHECK(0 < topk && topk <= kMaxTopK, "topk (out_page_indices.size(1)) must be in (0, ", kMaxTopK, "]");
  TORCH_CHECK(page_size > 0, "page_size must be positive");
  TORCH_CHECK((page_size & (page_size - 1)) == 0, "page_size must be a power of 2");

  if (out_raw_indices_opt.has_value()) {
    const auto& out_raw_indices = out_raw_indices_opt.value();
    CHECK_INPUT(2, at::kInt, out_raw_indices);
    CHECK_SHAPE(out_raw_indices, B, topk);
  }
  return {seq_lens_flat, topk, __builtin_ctzll(static_cast<uint64_t>(page_size))};
}

int64_t check_topk_transform_ragged_args(
    const at::Tensor& scores,
    const at::Tensor& seq_lens,
    const at::Tensor& out_indices,
    const at::Tensor& out_offsets,
    const std::optional<at::Tensor>& row_starts_opt) {
  CHECK_LAST_DIM_CONTIGUOUS_INPUT(2, at::kFloat, scores);

  const int64_t B = scores.size(0);

  CHECK_INPUT(1, at::kInt, seq_lens);
  CHECK_SHAPE(seq_lens, B);

  CHECK_INPUT(1, at::kInt, out_offsets);
  CHECK_SHAPE(out_offsets, B);

  if (row_starts_opt.has_value()) {
    const auto& row_starts = row_starts_opt.value();
    CHECK_INPUT(1, at::kInt, row_starts);
    CHECK_SHAPE(row_starts, B);
  }

  CHECK_INPUT(2, at::kInt, out_indices);
  CHECK_SHAPE(out_indices, B, out_indices.size(1));
  const int64_t topk = out_indices.size(1);
  TORCH_CHECK(0 < topk && topk <= kMaxTopK, "topk (out_indices.size(1)) must be in (0, ", kMaxTopK, "]");
  return topk;
}

// Writes fast_topk positions as the radix transform kernels do: pool slots through
// the row's page table into out_pages, positions plus offsets into out_raw; -1
// stays -1.
template <int kVec>
struct WriteSelectionKernel {
  using Vec = sycl::vec<int32_t, kVec>;
  const int32_t* positions;
  const int32_t* page_table;
  const int32_t* offsets;
  int32_t* out_pages;
  int32_t* out_raw;
  int64_t page_stride;
  int page_bits;
  int64_t topk;

  void operator()(sycl::nd_item<2> item) const {
    const int64_t row = static_cast<int64_t>(item.get_global_id(0));
    const int64_t i = row * topk + static_cast<int64_t>(item.get_global_id(1)) * kVec;
    const Vec p = *reinterpret_cast<const Vec*>(positions + i);
    if (out_pages) {
      const int32_t page_mask = (1 << page_bits) - 1;
      const int32_t* table = page_table + row * page_stride;
      Vec slot;
#pragma unroll
      for (int v = 0; v < kVec; ++v)
        slot[v] = p[v] < 0 ? -1 : (table[p[v] >> page_bits] << page_bits) | (p[v] & page_mask);
      *reinterpret_cast<Vec*>(out_pages + i) = slot;
    }
    if (out_raw) {
      const int32_t offset = offsets ? offsets[row] : 0;
      Vec raw;
#pragma unroll
      for (int v = 0; v < kVec; ++v)
        raw[v] = p[v] < 0 ? -1 : p[v] + offset;
      *reinterpret_cast<Vec*>(out_raw + i) = raw;
    }
  }
};

void write_selection(
    const at::Tensor& positions,
    const int32_t* page_table,
    int64_t page_stride,
    int page_bits,
    const int32_t* offsets,
    int32_t* out_pages,
    int32_t* out_raw) {
  const int64_t topk = positions.size(1);
  const auto aligned = [](const void* p) { return p == nullptr || reinterpret_cast<uintptr_t>(p) % 16 == 0; };
  auto launch = [&](auto vec_tag) {
    constexpr int kVec = decltype(vec_tag)::value;
    // topk is 512 or 2048, so whole work-groups tile each row.
    const size_t cols = static_cast<size_t>(topk / kVec);
    sycl_kernel_submit(
        sycl::range<2>(static_cast<size_t>(positions.size(0)), cols),
        sycl::range<2>(1, std::min<size_t>(cols, 256)),
        at::xpu::getCurrentXPUStream().queue(),
        WriteSelectionKernel<kVec>{
            positions.data_ptr<int32_t>(), page_table, offsets, out_pages, out_raw, page_stride, page_bits, topk});
  };
  if (aligned(positions.data_ptr()) && aligned(out_pages) && aligned(out_raw)) {
    launch(std::integral_constant<int, 4>{});
  } else {
    launch(std::integral_constant<int, 1>{});
  }
}

// The DSA kernels behind fast_topk replace the radix select for these inputs.
bool use_fast_topk(const at::Tensor& scores, int64_t topk) {
  return is_supported_topk(topk) && scores.size(0) > 0 && scores.is_contiguous();
}

void topk_transform_paged_launch(
    const at::Tensor& scores,
    const at::Tensor& seq_lens,
    std::optional<at::Tensor> page_tables_opt,
    at::Tensor& out_page_indices,
    int64_t page_size,
    std::optional<at::Tensor> out_raw_indices_opt,
    bool allow_fast_topk) {
  const auto args = check_topk_transform_paged_args(
      scores, seq_lens, page_tables_opt, out_page_indices, page_size, out_raw_indices_opt);
  const int64_t B = scores.size(0);
  int32_t* out_raw_ptr = out_raw_indices_opt.has_value() ? out_raw_indices_opt->data_ptr<int32_t>() : nullptr;

  if (allow_fast_topk && page_tables_opt.has_value() && use_fast_topk(scores, args.topk)) {
    const auto positions = fast_topk(scores, args.seq_lens, args.topk, std::nullopt);
    write_selection(
        positions,
        page_tables_opt->data_ptr<int32_t>(),
        page_tables_opt->stride(0),
        args.page_bits,
        nullptr,
        out_page_indices.data_ptr<int32_t>(),
        out_raw_ptr);
    return;
  }

  auto stream = at::xpu::getCurrentXPUStream();
  auto& queue = stream.queue();

  TopKTransformPagedKernel kernel(
      scores.data_ptr<float>(),
      args.seq_lens.data_ptr<int32_t>(),
      page_tables_opt.has_value() ? page_tables_opt->data_ptr<int32_t>() : nullptr,
      out_page_indices.data_ptr<int32_t>(),
      out_raw_ptr,
      scores.stride(0),
      page_tables_opt.has_value() ? page_tables_opt->stride(0) : 0,
      args.page_bits,
      static_cast<int>(args.topk));
  sycl_kernel_submit(
      sycl::range<1>(static_cast<size_t>(B) * kThreadsPerBlock), sycl::range<1>(kThreadsPerBlock), queue, kernel);
}

}  // namespace

SGL_KERNEL_EXPORT void topk_transform(
    const at::Tensor& scores,
    const at::Tensor& seq_lens,
    const at::Tensor& page_tables,
    at::Tensor& out_page_indices,
    int64_t page_size,
    std::optional<at::Tensor> out_raw_indices_opt) {
#if defined(CUTLASS_SYCL_PROFILING_ENABLED)
  auto profiling_queue = at::xpu::getCurrentXPUStream().queue();
  SGL_KERNEL_PERF_BEGIN(perf, "topk_transform", profiling_queue);
#endif
  topk_transform_paged_launch(
      scores, seq_lens, page_tables, out_page_indices, page_size, out_raw_indices_opt, /*allow_fast_topk=*/true);
#if defined(CUTLASS_SYCL_PROFILING_ENABLED)
  const double flops = 2.0 * static_cast<double>(scores.numel());
  const double bytes =
      static_cast<double>(scores.numel()) * static_cast<double>(scores.element_size()) +
      static_cast<double>(out_page_indices.numel()) * static_cast<double>(out_page_indices.element_size());
  SGL_KERNEL_PERF_END(perf, bytes, flops);
#endif
}

SGL_KERNEL_EXPORT at::Tensor topk_among_blocks(
    const at::Tensor& scores,
    const at::Tensor& lengths,
    const std::optional<at::Tensor>& blocks_opt,
    int64_t topk,
    int64_t block_size) {
  CHECK_DEVICE(scores);
  CHECK_DIM(2, scores);
  TORCH_CHECK(scores.device() == lengths.device(), "inputs must share a device");
  TORCH_CHECK(
      scores.scalar_type() == at::kFloat || scores.scalar_type() == at::kHalf || scores.scalar_type() == at::kBFloat16,
      "scores must be float32, float16, or bfloat16");
  CHECK_INPUT(lengths);
  CHECK_SHAPE(lengths, scores.size(0));
  TORCH_CHECK(
      lengths.scalar_type() == at::kInt || lengths.scalar_type() == at::kLong, "lengths must be int32 or int64");
  constexpr int64_t kIntMax = std::numeric_limits<int>::max();
  // int32 ids and lengths in the kernel; only int64 inputs pay a conversion.
  const auto lengths_i32 = lengths.scalar_type() == at::kInt ? lengths : lengths.clamp(0, kIntMax).to(at::kInt);
  const int64_t max_loop_extent = kIntMax - (kThreadsPerBlock - 1);
  TORCH_CHECK(topk >= 0 && topk <= max_loop_extent, "invalid topk");
  const c10::DeviceGuard guard(scores.device());
  auto output = at::empty({scores.size(0), topk}, scores.options().dtype(at::kInt));
  auto& queue = c10::xpu::getCurrentXPUStream().queue();

  if (!blocks_opt.has_value()) {
    TORCH_CHECK(scores.size(1) <= max_loop_extent, "too many candidate positions");
    if (scores.size(0) == 0 || topk == 0) return output;
    if (scores.size(1) == 0) return output.fill_(-1);
    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, scores.scalar_type(), "topk_among_blocks", [&] {
      TopKAmongRowKernel<scalar_t> kernel(
          scores.data_ptr<scalar_t>(),
          lengths_i32.data_ptr<int32_t>(),
          output.data_ptr<int32_t>(),
          scores.stride(0),
          scores.stride(1),
          scores.size(1),
          static_cast<int>(topk));
      sycl_kernel_submit(
          sycl::range<1>(static_cast<size_t>(scores.size(0)) * kThreadsPerBlock),
          sycl::range<1>(kThreadsPerBlock),
          queue,
          kernel);
    });
    return output;
  }

  const at::Tensor& blocks = *blocks_opt;
  TORCH_CHECK(scores.device() == blocks.device(), "inputs must share a device");
  CHECK_INPUT(blocks);
  CHECK_DIM(2, blocks);
  TORCH_CHECK(blocks.scalar_type() == at::kInt || blocks.scalar_type() == at::kLong, "blocks must be int32 or int64");
  TORCH_CHECK(blocks.size(0) == scores.size(0), "blocks.size(0) must equal scores.size(0)");
  const auto blocks_i32 = blocks.scalar_type() == at::kInt ? blocks : blocks.clamp(-1, kIntMax).to(at::kInt);
  TORCH_CHECK(block_size > 0 && block_size <= kIntMax, "invalid block_size");
  TORCH_CHECK(blocks.size(1) <= max_loop_extent / block_size, "too many candidate positions");
  if (scores.size(0) == 0 || topk == 0) return output;
  if (scores.size(1) == 0 || blocks.size(1) == 0) return output.fill_(-1);
  const int block_shift =
      (block_size & (block_size - 1)) == 0 ? __builtin_ctzll(static_cast<uint64_t>(block_size)) : -1;
  AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, scores.scalar_type(), "topk_among_blocks", [&] {
    TopKAmongBlocksKernel<scalar_t> kernel(
        scores.data_ptr<scalar_t>(),
        lengths_i32.data_ptr<int32_t>(),
        blocks_i32.data_ptr<int32_t>(),
        output.data_ptr<int32_t>(),
        scores.stride(0),
        scores.stride(1),
        scores.size(1),
        static_cast<int>(blocks.size(1)),
        static_cast<int>(block_size),
        block_shift,
        static_cast<int>(topk));
    sycl_kernel_submit(
        sycl::range<1>(static_cast<size_t>(scores.size(0)) * kThreadsPerBlock),
        sycl::range<1>(kThreadsPerBlock),
        queue,
        kernel);
  });
  return output;
}

SGL_KERNEL_EXPORT void topk_transform_paged(
    const at::Tensor& scores,
    const at::Tensor& seq_lens,
    std::optional<at::Tensor> page_tables_opt,
    at::Tensor& out_page_indices,
    int64_t page_size,
    const at::Tensor& metadata) {
  (void)metadata;
#if defined(CUTLASS_SYCL_PROFILING_ENABLED)
  auto profiling_queue = at::xpu::getCurrentXPUStream().queue();
  SGL_KERNEL_PERF_BEGIN(perf, "topk_transform_paged", profiling_queue);
#endif
  topk_transform_paged_launch(
      scores, seq_lens, page_tables_opt, out_page_indices, page_size, std::nullopt, /*allow_fast_topk=*/false);
#if defined(CUTLASS_SYCL_PROFILING_ENABLED)
  const double flops = 2.0 * static_cast<double>(scores.numel());
  const double bytes =
      static_cast<double>(scores.numel()) * static_cast<double>(scores.element_size()) +
      static_cast<double>(out_page_indices.numel()) * static_cast<double>(out_page_indices.element_size());
  SGL_KERNEL_PERF_END(perf, bytes, flops);
#endif
}

SGL_KERNEL_EXPORT void topk_transform_ragged(
    const at::Tensor& scores,
    const at::Tensor& seq_lens,
    at::Tensor& out_indices,
    const at::Tensor& out_offsets,
    std::optional<at::Tensor> row_starts_opt) {
  const int64_t topk = check_topk_transform_ragged_args(scores, seq_lens, out_indices, out_offsets, row_starts_opt);
  const int64_t B = scores.size(0);

  if (use_fast_topk(scores, topk)) {
    const auto positions = fast_topk(scores, seq_lens, topk, row_starts_opt);
    write_selection(
        positions, nullptr, 0, 0, out_offsets.data_ptr<int32_t>(), nullptr, out_indices.data_ptr<int32_t>());
    return;
  }

  auto stream = at::xpu::getCurrentXPUStream();
  auto& queue = stream.queue();

  TopKTransformRaggedKernel kernel(
      scores.data_ptr<float>(),
      seq_lens.data_ptr<int32_t>(),
      row_starts_opt.has_value() ? row_starts_opt->data_ptr<int32_t>() : nullptr,
      out_offsets.data_ptr<int32_t>(),
      out_indices.data_ptr<int32_t>(),
      scores.stride(0),
      static_cast<int>(topk));
  sycl_kernel_submit(
      sycl::range<1>(static_cast<size_t>(B) * kThreadsPerBlock), sycl::range<1>(kThreadsPerBlock), queue, kernel);
}
