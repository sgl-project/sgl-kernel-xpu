#pragma once

#include <torch/all.h>

#include <cstdint>
#include <limits>
#include <sycl/sycl.hpp>

#include "../SYCLHelpers.h"
#include "../Utils.h"
#include "gdn_attn_utils.h"
#include "sgl_kernel/aligned_vec.h"

namespace gdn {

static constexpr int pack_sub_group_size = 16;
static constexpr int pack_sub_groups_per_wg = 16;
static constexpr int pack_wg_size = pack_sub_group_size * pack_sub_groups_per_wg;
static constexpr int pack_vec_size = 8;

// Fused prefill input packer for the standalone chunk GDN path.
//
// In a single kernel launch (no host<->device sync, no torch::zeros, no
// .contiguous() copies), this kernel:
//   1. Resolves each 64-token chunk's (sequence, local_chunk) directly from
//      query_start_loc.
//   2. Gathers strided q/k, computes L2-norm in registers (with q scaled by
//      1/sqrt(head_k_dim)), and writes to 64-aligned out_q/out_k.
//   3. Gathers strided v into 64-aligned out_v.
//   4. Gathers strided b/a, applies sigmoid to b, casts both to fp32, and
//      transposes to head-major [num_v_heads, total_virtual_seqlen].
//   5. Zero-fills per-sequence padding tails within each sequence's last chunk
//      so all output buffers can be allocated with torch::empty().
template <typename T, bool VecAligned>
struct ChunkPackInputsKernel {
  const T* q;
  const T* k;
  const T* v;
  const T* b;
  const T* a;
  const int* query_start_loc;
  T* out_q;
  T* out_k;
  T* out_v;
  float* out_beta;
  float* out_alpha;
  int64_t q_stride_0;
  int64_t q_stride_1;
  int64_t k_stride_0;
  int64_t k_stride_1;
  int64_t v_stride_0;
  int64_t v_stride_1;
  int64_t b_stride_0;
  int64_t b_stride_1;
  int64_t a_stride_0;
  int64_t a_stride_1;
  int batch_size;
  int total_virtual_seqlen;
  int num_k_heads;
  int num_v_heads;
  int head_k_dim;
  int head_v_dim;

  [[sycl::reqd_sub_group_size(pack_sub_group_size)]] void operator()(sycl::nd_item<3> item) const {
    const int chunk_id = static_cast<int>(item.get_group(0));
    const int task_id = static_cast<int>(item.get_group(1));
    const int local_id = static_cast<int>(item.get_local_linear_id());
    auto sg = item.get_sub_group();
    const int sg_id = static_cast<int>(sg.get_group_linear_id());
    const int sg_local_id = static_cast<int>(sg.get_local_linear_id());

    int pre_chunks = 0;
    int seq_start = 0;
    int seq_len = 0;
    int local_chunk_id = 0;
    bool found = false;
    for (int b_idx = 0; b_idx < batch_size; ++b_idx) {
      const int s = query_start_loc[b_idx];
      const int e = query_start_loc[b_idx + 1];
      const int len = e - s;
      const int nchunks = (len + chunk_size_xe2 - 1) / chunk_size_xe2;
      if (chunk_id < pre_chunks + nchunks) {
        seq_start = s;
        seq_len = len;
        local_chunk_id = chunk_id - pre_chunks;
        found = true;
        break;
      }
      pre_chunks += nchunks;
    }
    if (!found) {
      return;
    }

    const int chunk_base_in_seq = local_chunk_id * chunk_size_xe2;
    const int chunk_base_out = chunk_id * chunk_size_xe2;

    using vec_t = aligned_vec<T, pack_vec_size>;

    if (task_id < num_k_heads) {
      const int k_head = task_id;
      const float q_scale = sycl::rsqrt(static_cast<float>(head_k_dim));
      const int num_vec = head_k_dim / pack_vec_size;

      for (int local_t = sg_id; local_t < chunk_size_xe2; local_t += pack_sub_groups_per_wg) {
        const int pos_in_seq = chunk_base_in_seq + local_t;
        const int out_slot = chunk_base_out + local_t;
        T* out_q_ptr = out_q + (static_cast<int64_t>(out_slot) * num_k_heads + k_head) * head_k_dim;
        T* out_k_ptr = out_k + (static_cast<int64_t>(out_slot) * num_k_heads + k_head) * head_k_dim;

        if (pos_in_seq < seq_len) {
          const int64_t in_tok = static_cast<int64_t>(seq_start) + static_cast<int64_t>(pos_in_seq);
          const T* in_q_ptr = q + in_tok * q_stride_0 + static_cast<int64_t>(k_head) * q_stride_1;
          const T* in_k_ptr = k + in_tok * k_stride_0 + static_cast<int64_t>(k_head) * k_stride_1;

          if constexpr (VecAligned) {
            if (num_vec == pack_sub_group_size) {
              // Fast path for head_k_dim == 128: single-pass register L2-norm.
              vec_t q_vec = reinterpret_cast<const vec_t*>(in_q_ptr)[sg_local_id];
              vec_t k_vec = reinterpret_cast<const vec_t*>(in_k_ptr)[sg_local_id];
              float q_sum = 0.0f;
              float k_sum = 0.0f;
#pragma unroll
              for (int e = 0; e < pack_vec_size; ++e) {
                float qv = static_cast<float>(q_vec.val[e]);
                float kv = static_cast<float>(k_vec.val[e]);
                q_sum += qv * qv;
                k_sum += kv * kv;
              }
              q_sum = sycl::reduce_over_group(sg, q_sum, sycl::plus<>());
              k_sum = sycl::reduce_over_group(sg, k_sum, sycl::plus<>());
              const float q_inv = sycl::rsqrt(q_sum + l2norm_eps) * q_scale;
              const float k_inv = sycl::rsqrt(k_sum + l2norm_eps);
#pragma unroll
              for (int e = 0; e < pack_vec_size; ++e) {
                q_vec.val[e] = static_cast<T>(static_cast<float>(q_vec.val[e]) * q_inv);
                k_vec.val[e] = static_cast<T>(static_cast<float>(k_vec.val[e]) * k_inv);
              }
              reinterpret_cast<vec_t*>(out_q_ptr)[sg_local_id] = q_vec;
              reinterpret_cast<vec_t*>(out_k_ptr)[sg_local_id] = k_vec;
            } else {
              float q_sum = 0.0f;
              float k_sum = 0.0f;
              for (int v_idx = sg_local_id; v_idx < num_vec; v_idx += pack_sub_group_size) {
                vec_t q_vec = reinterpret_cast<const vec_t*>(in_q_ptr)[v_idx];
                vec_t k_vec = reinterpret_cast<const vec_t*>(in_k_ptr)[v_idx];
#pragma unroll
                for (int e = 0; e < pack_vec_size; ++e) {
                  float qv = static_cast<float>(q_vec.val[e]);
                  float kv = static_cast<float>(k_vec.val[e]);
                  q_sum += qv * qv;
                  k_sum += kv * kv;
                }
              }
              q_sum = sycl::reduce_over_group(sg, q_sum, sycl::plus<>());
              k_sum = sycl::reduce_over_group(sg, k_sum, sycl::plus<>());
              const float q_inv = sycl::rsqrt(q_sum + l2norm_eps) * q_scale;
              const float k_inv = sycl::rsqrt(k_sum + l2norm_eps);
              for (int v_idx = sg_local_id; v_idx < num_vec; v_idx += pack_sub_group_size) {
                vec_t q_vec = reinterpret_cast<const vec_t*>(in_q_ptr)[v_idx];
                vec_t k_vec = reinterpret_cast<const vec_t*>(in_k_ptr)[v_idx];
#pragma unroll
                for (int e = 0; e < pack_vec_size; ++e) {
                  q_vec.val[e] = static_cast<T>(static_cast<float>(q_vec.val[e]) * q_inv);
                  k_vec.val[e] = static_cast<T>(static_cast<float>(k_vec.val[e]) * k_inv);
                }
                reinterpret_cast<vec_t*>(out_q_ptr)[v_idx] = q_vec;
                reinterpret_cast<vec_t*>(out_k_ptr)[v_idx] = k_vec;
              }
            }
          } else {
            float q_sum = 0.0f;
            float k_sum = 0.0f;
            for (int d = sg_local_id; d < head_k_dim; d += pack_sub_group_size) {
              float qv = static_cast<float>(in_q_ptr[d]);
              float kv = static_cast<float>(in_k_ptr[d]);
              q_sum += qv * qv;
              k_sum += kv * kv;
            }
            q_sum = sycl::reduce_over_group(sg, q_sum, sycl::plus<>());
            k_sum = sycl::reduce_over_group(sg, k_sum, sycl::plus<>());
            const float q_inv = sycl::rsqrt(q_sum + l2norm_eps) * q_scale;
            const float k_inv = sycl::rsqrt(k_sum + l2norm_eps);
            for (int d = sg_local_id; d < head_k_dim; d += pack_sub_group_size) {
              out_q_ptr[d] = static_cast<T>(static_cast<float>(in_q_ptr[d]) * q_inv);
              out_k_ptr[d] = static_cast<T>(static_cast<float>(in_k_ptr[d]) * k_inv);
            }
          }
        } else {
          if constexpr (VecAligned) {
            vec_t zero_vec;
#pragma unroll
            for (int e = 0; e < pack_vec_size; ++e) {
              zero_vec.val[e] = static_cast<T>(0.0f);
            }
            for (int v_idx = sg_local_id; v_idx < num_vec; v_idx += pack_sub_group_size) {
              reinterpret_cast<vec_t*>(out_q_ptr)[v_idx] = zero_vec;
              reinterpret_cast<vec_t*>(out_k_ptr)[v_idx] = zero_vec;
            }
          } else {
            for (int d = sg_local_id; d < head_k_dim; d += pack_sub_group_size) {
              out_q_ptr[d] = static_cast<T>(0.0f);
              out_k_ptr[d] = static_cast<T>(0.0f);
            }
          }
        }
      }
    } else {
      const int v_head = task_id - num_k_heads;
      const int num_vec = head_v_dim / pack_vec_size;

      for (int local_t = sg_id; local_t < chunk_size_xe2; local_t += pack_sub_groups_per_wg) {
        const int pos_in_seq = chunk_base_in_seq + local_t;
        const int out_slot = chunk_base_out + local_t;
        T* out_v_ptr = out_v + (static_cast<int64_t>(out_slot) * num_v_heads + v_head) * head_v_dim;

        if (pos_in_seq < seq_len) {
          const int64_t in_tok = static_cast<int64_t>(seq_start) + static_cast<int64_t>(pos_in_seq);
          const T* in_v_ptr = v + in_tok * v_stride_0 + static_cast<int64_t>(v_head) * v_stride_1;
          if constexpr (VecAligned) {
            for (int v_idx = sg_local_id; v_idx < num_vec; v_idx += pack_sub_group_size) {
              reinterpret_cast<vec_t*>(out_v_ptr)[v_idx] = reinterpret_cast<const vec_t*>(in_v_ptr)[v_idx];
            }
          } else {
            for (int d = sg_local_id; d < head_v_dim; d += pack_sub_group_size) {
              out_v_ptr[d] = in_v_ptr[d];
            }
          }
        } else {
          if constexpr (VecAligned) {
            vec_t zero_vec;
#pragma unroll
            for (int e = 0; e < pack_vec_size; ++e) {
              zero_vec.val[e] = static_cast<T>(0.0f);
            }
            for (int v_idx = sg_local_id; v_idx < num_vec; v_idx += pack_sub_group_size) {
              reinterpret_cast<vec_t*>(out_v_ptr)[v_idx] = zero_vec;
            }
          } else {
            for (int d = sg_local_id; d < head_v_dim; d += pack_sub_group_size) {
              out_v_ptr[d] = static_cast<T>(0.0f);
            }
          }
        }
      }

      if (local_id < chunk_size_xe2) {
        const int pos_in_seq = chunk_base_in_seq + local_id;
        const int out_slot = chunk_base_out + local_id;
        const int64_t gate_out_idx = static_cast<int64_t>(v_head) * total_virtual_seqlen + out_slot;
        if (pos_in_seq < seq_len) {
          const int64_t in_tok = static_cast<int64_t>(seq_start) + static_cast<int64_t>(pos_in_seq);
          const float b_val = static_cast<float>(b[in_tok * b_stride_0 + static_cast<int64_t>(v_head) * b_stride_1]);
          const float a_val = static_cast<float>(a[in_tok * a_stride_0 + static_cast<int64_t>(v_head) * a_stride_1]);
          out_beta[gate_out_idx] = 1.0f / (1.0f + sycl::exp(-b_val));
          out_alpha[gate_out_idx] = a_val;
        } else {
          out_beta[gate_out_idx] = 0.0f;
          out_alpha[gate_out_idx] = 0.0f;
        }
      }
    }
  }
};

template <typename T>
void chunk_pack_inputs_launch(
    sycl::queue& queue,
    const torch::Tensor& q,
    const torch::Tensor& k,
    const torch::Tensor& v,
    const torch::Tensor& b,
    const torch::Tensor& a,
    const torch::Tensor& query_start_loc,
    torch::Tensor& out_q,
    torch::Tensor& out_k,
    torch::Tensor& out_v,
    torch::Tensor& out_beta,
    torch::Tensor& out_alpha) {
  TORCH_CHECK(query_start_loc.size(0) - 1 <= std::numeric_limits<int>::max(), "batch_size exceeds int32 range");
  TORCH_CHECK(out_q.size(0) <= std::numeric_limits<int>::max(), "total_virtual_seqlen exceeds int32 range");
  const int batch_size = static_cast<int>(query_start_loc.size(0) - 1);
  const int total_virtual_seqlen = static_cast<int>(out_q.size(0));
  const int max_chunks = total_virtual_seqlen / chunk_size_xe2;
  if (max_chunks <= 0 || batch_size <= 0) {
    return;
  }

  const int num_k_heads = static_cast<int>(q.size(1));
  const int num_v_heads = static_cast<int>(v.size(1));
  const int head_k_dim = static_cast<int>(q.size(2));
  const int head_v_dim = static_cast<int>(v.size(2));

  constexpr int vec_bytes = sizeof(T) * pack_vec_size;
  auto is_vec_aligned = [&](const torch::Tensor& t) {
    return (reinterpret_cast<uintptr_t>(t.data_ptr()) & (vec_bytes - 1)) == 0 &&
           (t.stride(0) & (pack_vec_size - 1)) == 0 && (t.stride(1) & (pack_vec_size - 1)) == 0 && t.stride(2) == 1;
  };
  const bool vec_aligned = is_vec_aligned(q) && is_vec_aligned(k) && is_vec_aligned(v) &&
                           ((reinterpret_cast<uintptr_t>(out_q.data_ptr()) & (vec_bytes - 1)) == 0) &&
                           ((reinterpret_cast<uintptr_t>(out_k.data_ptr()) & (vec_bytes - 1)) == 0) &&
                           ((reinterpret_cast<uintptr_t>(out_v.data_ptr()) & (vec_bytes - 1)) == 0) &&
                           ((head_k_dim & (pack_vec_size - 1)) == 0) && ((head_v_dim & (pack_vec_size - 1)) == 0);

  sycl::range<3> local(1, 1, pack_wg_size);
  sycl::range<3> global(max_chunks, num_k_heads + num_v_heads, 1);

  auto submit = [&](auto vec_tag) {
    constexpr bool kVec = decltype(vec_tag)::value;
    ChunkPackInputsKernel<T, kVec> kernel{
        reinterpret_cast<const T*>(q.data_ptr()),
        reinterpret_cast<const T*>(k.data_ptr()),
        reinterpret_cast<const T*>(v.data_ptr()),
        reinterpret_cast<const T*>(b.data_ptr()),
        reinterpret_cast<const T*>(a.data_ptr()),
        reinterpret_cast<const int*>(query_start_loc.data_ptr()),
        reinterpret_cast<T*>(out_q.data_ptr()),
        reinterpret_cast<T*>(out_k.data_ptr()),
        reinterpret_cast<T*>(out_v.data_ptr()),
        reinterpret_cast<float*>(out_beta.data_ptr()),
        reinterpret_cast<float*>(out_alpha.data_ptr()),
        q.stride(0),
        q.stride(1),
        k.stride(0),
        k.stride(1),
        v.stride(0),
        v.stride(1),
        b.stride(0),
        b.stride(1),
        a.stride(0),
        a.stride(1),
        batch_size,
        total_virtual_seqlen,
        num_k_heads,
        num_v_heads,
        head_k_dim,
        head_v_dim,
    };
    sycl_kernel_submit(global * local, local, queue, kernel);
  };

  if (vec_aligned) {
    submit(std::true_type{});
  } else {
    submit(std::false_type{});
  }
}

inline void chunk_pack_inputs(
    sycl::queue& queue,
    const torch::Tensor& q,
    const torch::Tensor& k,
    const torch::Tensor& v,
    const torch::Tensor& b,
    const torch::Tensor& a,
    const torch::Tensor& query_start_loc,
    torch::Tensor& out_q,
    torch::Tensor& out_k,
    torch::Tensor& out_v,
    torch::Tensor& out_beta,
    torch::Tensor& out_alpha) {
  const auto q_in = q.stride(2) == 1 ? q : q.contiguous();
  const auto k_in = k.stride(2) == 1 ? k : k.contiguous();
  const auto v_in = v.stride(2) == 1 ? v : v.contiguous();
  const auto qsl_in = query_start_loc.contiguous();

  TORCH_CHECK(
      q_in.scalar_type() == at::kBFloat16, "chunk_pack_inputs only supports bfloat16, got ", q_in.scalar_type());
  chunk_pack_inputs_launch<sycl::ext::oneapi::bfloat16>(
      queue, q_in, k_in, v_in, b, a, qsl_in, out_q, out_k, out_v, out_beta, out_alpha);
}

}  // namespace gdn
