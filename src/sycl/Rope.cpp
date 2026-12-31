#include <ATen/ATen.h>
#include <ATen/Parallel.h>
#include <c10/xpu/XPUStream.h>
#include <torch/all.h>

#include <cstdint>
#include <optional>
#include <sycl/sycl.hpp>
#include <vector>

#include "SGLKernelPerf.h"
#include "SYCLHelpers.h"
#include "Utils.h"
#include "comm/General.h"
#include "comm/Numerics.h"
#include "sgl_kernel_export.h"

namespace at::native::xpu {

namespace {

template <typename scalar_t, bool is_neox>
inline void apply_rotary_pair(scalar_t* data, float cos_val, float sin_val, int64_t rot_idx, int64_t half_dim) {
  int64_t x_idx, y_idx;
  if constexpr (is_neox) {
    x_idx = rot_idx;
    y_idx = rot_idx + half_dim;
  } else {
    x_idx = 2 * rot_idx;
    y_idx = x_idx + 1;
  }
  const float x = static_cast<float>(data[x_idx]);
  const float y = static_cast<float>(data[y_idx]);
  data[x_idx] = static_cast<scalar_t>(x * cos_val - y * sin_val);
  data[y_idx] = static_cast<scalar_t>(x * sin_val + y * cos_val);
}

template <typename scalar_t, bool is_neox>
struct RotaryEmbeddingBatched {
  void operator()(sycl::nd_item<1> item) const {
    const int64_t token_id = static_cast<int64_t>(item.get_group(0));
    const int32_t start_idx = static_cast<int32_t>(item.get_local_id(0));
    const int64_t pos = positions_[token_id];
    const scalar_t* cos_cache = cos_sin_cache_ + pos * rot_dim_;
    const int32_t embed_dim = static_cast<int32_t>(rot_dim_ / 2);
    const scalar_t* sin_cache = cos_cache + embed_dim;
    scalar_t* query_base = query_ + token_id * query_stride_;
    scalar_t* key_base = key_ + token_id * key_stride_;
    const int32_t q_num = static_cast<int32_t>(num_heads_) * embed_dim;
    const int32_t k_num = static_cast<int32_t>(num_kv_heads_) * embed_dim;
    const int32_t local_range = static_cast<int32_t>(item.get_local_range(0));

    for (int32_t i = start_idx; i < q_num; i += local_range) {
      const int32_t head_id = i / embed_dim;
      const int32_t rot_offset = i % embed_dim;
      apply_rotary_pair<scalar_t, is_neox>(
          query_base + static_cast<int64_t>(head_id) * head_size_,
          static_cast<float>(cos_cache[rot_offset]),
          static_cast<float>(sin_cache[rot_offset]),
          rot_offset,
          embed_dim);
    }

    for (int32_t i = start_idx; i < k_num; i += local_range) {
      const int32_t head_id = i / embed_dim;
      const int32_t rot_offset = i % embed_dim;
      apply_rotary_pair<scalar_t, is_neox>(
          key_base + static_cast<int64_t>(head_id) * head_size_,
          static_cast<float>(cos_cache[rot_offset]),
          static_cast<float>(sin_cache[rot_offset]),
          rot_offset,
          embed_dim);
    }
  }

  const int64_t* positions_;
  const scalar_t* cos_sin_cache_;
  scalar_t* query_;
  scalar_t* key_;
  int64_t num_heads_;
  int64_t num_kv_heads_;
  int64_t query_stride_;
  int64_t key_stride_;
  int64_t head_size_;
  int64_t rot_dim_;
};

template <typename T, bool is_neox>
struct FusedDSRotaryEmbeddingQK {
  static constexpr int sg_size = 16;

  static inline sycl::nd_range<3>
  get_nd_range(const int64_t batch, const int64_t q_num_head, const int64_t k_num_head) {
    const int64_t sg_per_heads = divup(q_num_head + k_num_head, sg_size);
    sycl::range<3> local(1, sg_per_heads, sg_size);
    sycl::range<3> global(batch, sg_per_heads, sg_size);
    return sycl::nd_range<3>(global, local);
  }

  void rotary_emb_kern(const int64_t position, const T* pe, const T* cache, T* res) const {
    const int64_t half_rotary_dim = rotary_dim / 2;
    const int64_t cache_idx = position * rotary_dim;
    const T* cos_cache_offset = &cache[cache_idx];
    const T* sin_cache_offset = cos_cache_offset + half_rotary_dim;
    if constexpr (is_neox) {
      for (int64_t i = 0; i < half_rotary_dim; ++i) {
        const int64_t j = i + half_rotary_dim;
        const float cv = static_cast<float>(cos_cache_offset[i]);
        const float sv = static_cast<float>(sin_cache_offset[i]);
        const float x = static_cast<float>(pe[i]);
        const float y = static_cast<float>(pe[j]);
        res[i] = static_cast<T>(x * cv - y * sv);
        res[j] = static_cast<T>(y * cv + x * sv);
      }
    } else {
      for (int64_t h = 0; h < half_rotary_dim; ++h) {
        const float cv = static_cast<float>(cos_cache_offset[h]);
        const float sv = static_cast<float>(sin_cache_offset[h]);
        const float x = static_cast<float>(pe[2 * h]);
        const float y = static_cast<float>(pe[2 * h + 1]);
        res[2 * h] = static_cast<T>(x * cv - y * sv);
        res[2 * h + 1] = static_cast<T>(y * cv + x * sv);
      }
    }
  }

  [[sycl::reqd_sub_group_size(sg_size)]] void operator()(sycl::nd_item<3> idx) const {
    const int64_t batch_idx = static_cast<int64_t>(idx.get_global_id(0));
    const int64_t sg_idx = static_cast<int64_t>(idx.get_local_id(1));
    const int64_t local_id = static_cast<int64_t>(idx.get_global_id(2));
    const int64_t head_idx = sg_idx * sg_size + local_id;
    const int64_t qo_idx = batch_idx * q_num_head * head_size + head_idx * head_size;
    const int64_t ko_idx = batch_idx * k_num_head * head_size + (head_idx - q_num_head) * head_size;
    const int64_t qi_idx = batch_idx * q_batch_d + head_idx * q_num_head_d;
    const int64_t ki_idx = batch_idx * k_batch_d + (head_idx - q_num_head) * k_num_head_d;
    if (head_idx < q_num_head) {
      rotary_emb_kern(positions[batch_idx], &query[qi_idx], cos_sin_cache, &query_out[qo_idx]);
    } else if (head_idx < q_num_head + k_num_head) {
      rotary_emb_kern(positions[batch_idx], &key[ki_idx], cos_sin_cache, &key_out[ko_idx]);
    }
  }

  const int64_t* positions;
  const T* query;
  const T* key;
  const T* cos_sin_cache;
  T* query_out;
  T* key_out;
  int64_t batch;
  int64_t q_num_head;
  int64_t k_num_head;
  int64_t head_size;
  int64_t rotary_dim;
  int64_t q_num_head_d;
  int64_t q_batch_d;
  int64_t k_num_head_d;
  int64_t k_batch_d;
};

void rotary_embedding_2D_kernel_impl(
    const at::Tensor& positions,
    const at::Tensor& query,
    const at::Tensor& key,
    int64_t head_size,
    const at::Tensor& cos_sin_cache,
    bool is_neox,
    int64_t rot_dim) {
  const int64_t num_tokens = positions.view(-1).size(0);
  if (num_tokens == 0) {
    return;
  }
  const int64_t num_heads = query.size(-1) / head_size;
  const int64_t num_kv_heads = key.size(-1) / head_size;
  const int64_t embed_dim = rot_dim / 2;
  TORCH_CHECK(
      num_heads * embed_dim <= INT32_MAX && num_kv_heads * embed_dim <= INT32_MAX,
      "rotary_embedding_2D: per-token rotary extent exceeds int32");
  const int64_t query_stride = query.stride(-2);
  const int64_t key_stride = key.stride(-2);
  auto& queue = get_current_queue();
  const auto dev_id = current_device_id();
  const int64_t max_wg_size = device_max_work_group_size(dev_id);
  const int64_t num_eus = device_eu_count(dev_id);
  int64_t group_size = std::min(max_wg_size, query.size(-1));
  if (num_tokens >= num_eus) {
    group_size = std::min<int64_t>(std::min<int64_t>(num_heads * rot_dim / 2, 512), max_wg_size);
  }

  AT_DISPATCH_FLOATING_TYPES_V2(query.scalar_type(), "rotary_embedding_2D_kernel_impl", [&]() {
    SGL_DISPATCH_BOOL(is_neox, IS_NEOX, [&]() {
      RotaryEmbeddingBatched<scalar_t, IS_NEOX> kernel{
          positions.data_ptr<int64_t>(),
          cos_sin_cache.data_ptr<scalar_t>(),
          query.data_ptr<scalar_t>(),
          key.data_ptr<scalar_t>(),
          num_heads,
          num_kv_heads,
          query_stride,
          key_stride,
          head_size,
          rot_dim};
      sycl_kernel_submit(
          sycl::range<1>(static_cast<size_t>(num_tokens * group_size)),
          sycl::range<1>(static_cast<size_t>(group_size)),
          queue,
          kernel);
    });
  });
}

std::tuple<at::Tensor, at::Tensor> rotary_embedding_3D_kernel_impl(
    const at::Tensor& positions,
    const at::Tensor& query,
    const at::Tensor& key,
    const at::Tensor& cos_sin_cache,
    int64_t rotary_dim,
    bool is_neox_style) {
  auto query_out = at::empty_like(query);
  auto key_out = at::empty_like(key);
  if (query.numel() == 0 && key.numel() == 0) {
    return {query_out, key_out};
  }

  const int64_t batch = query.size(0);
  const int64_t q_num_head = query.size(1);
  const int64_t head_size = query.size(2);
  const int64_t k_num_head = key.size(1);
  TORCH_CHECK(cos_sin_cache.size(1) == head_size, "Rotary dim doesn't match query head_size");
  TORCH_CHECK(cos_sin_cache.size(1) == key.size(2), "Rotary dim doesn't match key head_size");
  TORCH_CHECK(rotary_dim == head_size, "rotary_dim (", rotary_dim, ") should be equal to head_size (", head_size, ")");
  TORCH_CHECK(rotary_dim > 0 && rotary_dim % 2 == 0, "rotary_dim must be positive and even");

  auto& queue = get_current_queue();
  SYCL_DISPATCH_FLOATING_TYPES_V2(query.scalar_type(), "rotary_embedding_3D_kernel_impl", [&]() {
    SGL_DISPATCH_BOOL(is_neox_style, IS_NEOX, [&]() {
      using Kernel = FusedDSRotaryEmbeddingQK<scalar_t, IS_NEOX>;
      Kernel task{
          positions.data_ptr<int64_t>(),
          static_cast<const scalar_t*>(query.data_ptr()),
          static_cast<const scalar_t*>(key.data_ptr()),
          static_cast<const scalar_t*>(cos_sin_cache.data_ptr()),
          static_cast<scalar_t*>(query_out.data_ptr()),
          static_cast<scalar_t*>(key_out.data_ptr()),
          batch,
          q_num_head,
          k_num_head,
          head_size,
          rotary_dim,
          query.stride(1),
          query.stride(0),
          key.stride(1),
          key.stride(0)};
      auto range = Kernel::get_nd_range(batch, q_num_head, k_num_head);
      sycl_kernel_submit(range.get_global_range(), range.get_local_range(), queue, task);
    });
  });

  return {query_out, key_out};
}

constexpr int kMRopeSgSize = 32;

template <typename scalar_t, bool is_neox>
struct MRoPEKernel {
  [[sycl::reqd_sub_group_size(kMRopeSgSize)]]
  void operator()(sycl::nd_item<2> item) const {
    const int64_t token_id = static_cast<int64_t>(item.get_global_id(0));
    const int64_t rot = static_cast<int64_t>(item.get_global_id(1));

    if (token_id >= num_tokens_ || rot >= half_rotary_dim_) {
      return;
    }

    const int64_t t_pos = positions_[token_id];
    const int64_t h_pos = positions_[positions_stride_ + token_id];
    const int64_t w_pos = positions_[2 * positions_stride_ + token_id];

    bool h_mask = false, w_mask = false;
    if (is_interleaved_) {
      h_mask = ((rot % 3) == 1) && (rot < 3 * section_h_);
      w_mask = ((rot % 3) == 2) && (rot < 3 * section_w_);
    } else {
      const int64_t t_end = section_t_;
      const int64_t h_end = t_end + section_h_;
      h_mask = (t_end <= rot) && (rot < h_end);
      w_mask = (h_end <= rot) && (rot < half_rotary_dim_);
    }

    const int64_t chosen_pos = h_mask ? h_pos : (w_mask ? w_pos : t_pos);
    const int64_t cache_base = chosen_pos * rotary_dim_;

    float cos_v, sin_v;
    if (cache_is_fp32_) {
      const auto* cache = static_cast<const float*>(cos_sin_cache_);
      cos_v = cache[cache_base + rot];
      sin_v = cache[cache_base + rot + half_rotary_dim_];
    } else {
      const auto* cache = static_cast<const scalar_t*>(cos_sin_cache_);
      cos_v = static_cast<float>(cache[cache_base + rot]);
      sin_v = static_cast<float>(cache[cache_base + rot + half_rotary_dim_]);
    }

    const int64_t max_heads = (num_q_heads_ > num_k_heads_) ? num_q_heads_ : num_k_heads_;
    for (int64_t head_id = 0; head_id < max_heads; ++head_id) {
      if (head_id < num_q_heads_) {
        apply_rotary_pair<scalar_t, is_neox>(
            query_ + token_id * q_stride_ + head_id * head_size_, cos_v, sin_v, rot, half_rotary_dim_);
      }
      if (head_id < num_k_heads_) {
        apply_rotary_pair<scalar_t, is_neox>(
            key_ + token_id * k_stride_ + head_id * head_size_, cos_v, sin_v, rot, half_rotary_dim_);
      }
    }
  }

  scalar_t* query_;
  scalar_t* key_;
  const void* cos_sin_cache_;
  const int64_t* positions_;
  int64_t q_stride_;
  int64_t k_stride_;
  int64_t positions_stride_;
  int64_t num_tokens_;
  int64_t num_q_heads_;
  int64_t num_k_heads_;
  int64_t head_size_;
  int64_t rotary_dim_;
  int64_t half_rotary_dim_;
  int64_t section_t_;
  int64_t section_h_;
  int64_t section_w_;
  bool cache_is_fp32_;
  bool is_interleaved_;
};

}  // namespace

SGL_KERNEL_EXPORT std::tuple<at::Tensor, at::Tensor> rotary_embedding(
    at::Tensor& positions,
    at::Tensor& query,
    at::Tensor& key,
    int64_t head_size,
    at::Tensor& cos_sin_cache,
    bool is_neox) {
  const auto input_dim = query.dim();
  const int64_t rotary_dim = cos_sin_cache.size(1);
  TORCH_CHECK(
      input_dim == 2 || input_dim == 3,
      " Query/Key must be 2D [num_tokens, num_heads*head_size] or 3D [num_tokens, num_heads, head_size] tensor");

  SGL_PERF_SCOPE(
      "rope",
      get_current_queue(),
      2.0 * static_cast<double>(query.numel()) * query.element_size() +
          2.0 * static_cast<double>(key.numel()) * key.element_size() +
          static_cast<double>(cos_sin_cache.numel()) * cos_sin_cache.element_size(),
      0.0);

  if (input_dim == 2) {
    rotary_embedding_2D_kernel_impl(positions, query, key, head_size, cos_sin_cache, is_neox, rotary_dim);
    return {query, key};
  }
  return rotary_embedding_3D_kernel_impl(positions, query, key, cos_sin_cache, rotary_dim, is_neox);
}

SGL_KERNEL_EXPORT void multimodal_rotary_embedding(
    at::Tensor& query,
    at::Tensor& key,
    const at::Tensor& cos_sin_cache,
    const at::Tensor& positions,
    const std::vector<int64_t>& mrope_section,
    int64_t head_size,
    int64_t rotary_dim,
    bool mrope_interleaved,
    bool mrope_interleaved_glm,
    bool is_neox_style,
    [[maybe_unused]] const std::optional<at::Tensor>& axis_map) {
  CHECK_LAST_DIM_CONTIGUOUS_INPUT(2, query);
  CHECK_LAST_DIM_CONTIGUOUS_INPUT(2, key);
  CHECK_DTYPES(query, at::kFloat, at::kHalf, at::kBFloat16);
  TORCH_CHECK(key.scalar_type() == query.scalar_type(), "query and key must have the same dtype");
  CHECK_INPUT(2, cos_sin_cache);
  TORCH_CHECK(
      cos_sin_cache.scalar_type() == at::kFloat || cos_sin_cache.scalar_type() == query.scalar_type(),
      "cos_sin_cache must be float32 or have the query dtype");
  CHECK_INPUT(2, at::kLong, positions);
  TORCH_CHECK(mrope_section.size() == 3, "mrope_section must have 3 elements [t, h, w]");

  const int64_t section_t = mrope_section[0];
  const int64_t section_h = mrope_section[1];
  const int64_t section_w = mrope_section[2];
  TORCH_CHECK(section_t >= 0 && section_h >= 0 && section_w >= 0, "mrope_section values must be non-negative");
  if (!mrope_interleaved) {
    TORCH_CHECK(
        section_t + section_h + section_w == rotary_dim / 2,
        "for non-interleaved mrope, sum(mrope_section) must equal rotary_dim/2");
  }

  const int64_t num_tokens = query.size(0);
  TORCH_CHECK(key.size(0) == num_tokens, "query and key token count mismatch");
  TORCH_CHECK(positions.size(0) == 3, "positions first dimension must be 3");
  TORCH_CHECK(positions.size(1) == num_tokens, "positions second dimension must equal num_tokens");
  TORCH_CHECK(mrope_interleaved_glm == false, "glm style rope is not supported");

  const int64_t num_q_heads = query.size(1) / head_size;
  const int64_t num_k_heads = key.size(1) / head_size;
  if (num_tokens == 0 || (num_q_heads == 0 && num_k_heads == 0)) {
    return;
  }

  SGL_PERF_SCOPE(
      "multimodal_rotary_embedding",
      get_current_queue(),
      2.0 * static_cast<double>(num_tokens) * num_q_heads * rotary_dim * query.element_size() +
          2.0 * static_cast<double>(num_tokens) * num_k_heads * rotary_dim * key.element_size() +
          static_cast<double>(num_tokens) * rotary_dim * cos_sin_cache.element_size(),
      4.0 * static_cast<double>(num_tokens) * (num_q_heads + num_k_heads) * rotary_dim);

  const int64_t half_rotary_dim = rotary_dim / 2;
  const int64_t local_rotary_dim = RoundUp(half_rotary_dim, static_cast<int64_t>(kMRopeSgSize));
  const int64_t global_rotary_dim = RoundUp(half_rotary_dim, local_rotary_dim);
  const bool cache_is_fp32 = (cos_sin_cache.scalar_type() == at::kFloat);

  AT_DISPATCH_FLOATING_TYPES_V2(query.scalar_type(), "multimodal_rotary_embedding", [&] {
    SGL_DISPATCH_BOOL(is_neox_style, IS_NEOX, [&] {
      MRoPEKernel<scalar_t, IS_NEOX> kernel{
          query.data_ptr<scalar_t>(),
          key.data_ptr<scalar_t>(),
          cos_sin_cache.data_ptr(),
          positions.data_ptr<int64_t>(),
          query.stride(0),
          key.stride(0),
          positions.stride(0),
          num_tokens,
          num_q_heads,
          num_k_heads,
          head_size,
          rotary_dim,
          half_rotary_dim,
          section_t,
          section_h,
          section_w,
          cache_is_fp32,
          mrope_interleaved};
      sycl_kernel_submit(
          sycl::range<2>(static_cast<size_t>(num_tokens), static_cast<size_t>(global_rotary_dim)),
          sycl::range<2>(1, static_cast<size_t>(local_rotary_dim)),
          get_current_queue(),
          kernel);
    });
  });
}

}  // namespace at::native::xpu
