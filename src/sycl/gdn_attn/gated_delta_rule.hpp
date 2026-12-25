#pragma once

#include <torch/all.h>

#include <limits>
#include <sycl/sycl.hpp>

#include "../SYCLHelpers.h"

namespace gdn {
static constexpr int sub_group_size = 32;
template <typename T, typename StateT, int k_bucket_size>
struct gated_delta_rule_kernel {
 public:
  // Each WG is exactly one sub-group (32 threads). The 8 v-dim slices that a
  // 256-thread WG used to handle are now independent WGs, giving the GPU
  // hardware more scheduling freedom and higher occupancy at small batch sizes.
  static constexpr int group_size = 32;
  static constexpr int sg_per_group = group_size / sub_group_size;  // == 1
  static constexpr int v_dim_per_sg = 4;
  static constexpr int v_dim_per_group = v_dim_per_sg * sg_per_group;
  static constexpr float eps = 0.000001;

  gated_delta_rule_kernel(
      T* core_attn_out,
      const T* q,
      const T* k,
      const T* v,
      const T* b,
      const T* a,
      const int64_t q_stride_0,
      const int64_t q_stride_1,
      const int64_t k_stride_0,
      const int64_t k_stride_1,
      const int64_t v_stride_0,
      const int64_t v_stride_1,
      const int64_t b_stride_0,
      const int64_t b_stride_1,
      const int64_t a_stride_0,
      const int64_t a_stride_1,
      const float* A_log,
      const T* dt_bias,
      StateT* ssm_state,
      const int64_t ssm_state_stride_0,
      const int* query_start_loc,
      const int* token_indx,
      const int* cache_indices,
      const bool* has_initial_state,
      const int* num_accepted_tokens,
      const int batch_size,
      const int total_seqlen,
      const int num_k_heads,
      const int head_k_dim,
      const int num_v_heads,
      const int head_v_dim)
      : core_attn_out(core_attn_out),
        q(q),
        k(k),
        v(v),
        b(b),
        a(a),
        q_stride_0(q_stride_0),
        q_stride_1(q_stride_1),
        k_stride_0(k_stride_0),
        k_stride_1(k_stride_1),
        v_stride_0(v_stride_0),
        v_stride_1(v_stride_1),
        b_stride_0(b_stride_0),
        b_stride_1(b_stride_1),
        a_stride_0(a_stride_0),
        a_stride_1(a_stride_1),
        A_log(A_log),
        dt_bias(dt_bias),
        ssm_state(ssm_state),
        ssm_state_stride_0(ssm_state_stride_0),
        query_start_loc(query_start_loc),
        token_indx(token_indx),
        cache_indices(cache_indices),
        has_initial_state(has_initial_state),
        num_accepted_tokens(num_accepted_tokens),
        batch_size(batch_size),
        total_seqlen(total_seqlen),
        num_k_heads(num_k_heads),
        head_k_dim(head_k_dim),
        num_v_heads(num_v_heads),
        head_v_dim(head_v_dim) {}

  static inline sycl::nd_range<3> get_nd_range(const int batch_size, const int num_v_heads, const int head_v_dim) {
    int num_v_bucket = (head_v_dim + v_dim_per_group - 1) / v_dim_per_group;
    sycl::range<3> local(1, 1, group_size);
    sycl::range<3> global(batch_size, num_v_heads, num_v_bucket);
    return sycl::nd_range<3>(global * local, local);
  }

  static inline float act_sigmoid(float& x) {
    return 1.0f / (1.0f + sycl::exp(-x));
  }

  static inline float act_softplus(float& x, float beta = 1.0f, float threshold = 20.0f) {
    if (beta * x < threshold) {
      return sycl::log(1.0f + sycl::exp(beta * x)) / beta;
    } else
      return x;
  }

  [[sycl::reqd_sub_group_size(sub_group_size)]] void operator()(sycl::nd_item<3> item) const {
    int batch_id = item.get_group(0);
    int num_v_heads_id = item.get_group(1);
    int v_bucket_id = item.get_group(2);

    auto sg = item.get_sub_group();
    int sg_id = sg.get_group_id();
    int sg_local_id = sg.get_local_id();

    // assume num_v_heads is always bigger than num_k_heads
    int kv_ratio = num_v_heads / num_k_heads;
    int head_v_dim_id = v_bucket_id * v_dim_per_group + sg_id * v_dim_per_sg;

    if (head_v_dim_id >= head_v_dim) {
      return;
    }

    const float scale = 1.0f / sycl::sqrt(float(head_k_dim));
    float A_log_local = A_log[num_v_heads_id];
    float dt_bias_local = dt_bias[num_v_heads_id];
    A_log_local = -sycl::exp(A_log_local);

    float state_local[v_dim_per_sg * k_bucket_size];
    float q_local[k_bucket_size];
    float k_local[k_bucket_size];
    float v_local[v_dim_per_sg];

    StateT* ssm_state_ptr = ssm_state + static_cast<int64_t>(cache_indices[batch_id]) * ssm_state_stride_0;

    // load state
    if (has_initial_state == nullptr || has_initial_state[batch_id]) {
#pragma unroll
      for (int j = 0; j < v_dim_per_sg; ++j) {
#pragma unroll
        for (int i = 0; i < k_bucket_size; ++i) {
          state_local[j * k_bucket_size + i] =
              static_cast<float>(ssm_state_ptr
                                     [num_v_heads_id * head_k_dim * head_v_dim + (k_bucket_size * sg_local_id + i) +
                                      (head_v_dim_id + j) * head_k_dim]);
        }
      }
    } else {
#pragma unroll
      for (int i = 0; i < k_bucket_size; ++i) {
#pragma unroll
        for (int j = 0; j < v_dim_per_sg; ++j) {
          state_local[i * v_dim_per_sg + j] = 0.0f;
        }
      }
    }

    int seq_start_offset = query_start_loc[batch_id];
    int seq_end_offset = query_start_loc[batch_id + 1];

    // The state of each token is calculated iteratively.
    // Strength-reduce per-token pointer arithmetic: hoist base + head/lane
    // offsets outside the loop and step by stride_0 to avoid 64-bit multiplies
    // in the hot loop.
    const int64_t qk_head_id = num_v_heads_id / kv_ratio;
    const T* b_ptr =
        b + static_cast<int64_t>(seq_start_offset) * b_stride_0 + static_cast<int64_t>(num_v_heads_id) * b_stride_1;
    const T* a_ptr =
        a + static_cast<int64_t>(seq_start_offset) * a_stride_0 + static_cast<int64_t>(num_v_heads_id) * a_stride_1;
    const T* q_row =
        q + static_cast<int64_t>(seq_start_offset) * q_stride_0 + qk_head_id * q_stride_1 + k_bucket_size * sg_local_id;
    const T* k_row =
        k + static_cast<int64_t>(seq_start_offset) * k_stride_0 + qk_head_id * k_stride_1 + k_bucket_size * sg_local_id;
    const T* v_row = v + static_cast<int64_t>(seq_start_offset) * v_stride_0 +
                     static_cast<int64_t>(num_v_heads_id) * v_stride_1 + head_v_dim_id;
    for (int t = seq_start_offset; t < seq_end_offset;
         ++t, b_ptr += b_stride_0, a_ptr += a_stride_0, q_row += q_stride_0, k_row += k_stride_0, v_row += v_stride_0) {
      // act beta(t), g(t)
      float b_local = *b_ptr;
      float beta = act_sigmoid(b_local);
      float a_local = *a_ptr + dt_bias_local;
      float g = sycl::exp(A_log_local * act_softplus(a_local));

      float q_sum = 0.0f;
      float k_sum = 0.0f;
// load q(t), k(t) and l2norm
#pragma unroll
      for (int i = 0; i < k_bucket_size; ++i) {
        q_local[i] = q_row[i];
        k_local[i] = k_row[i];
        q_sum += q_local[i] * q_local[i];
        k_sum += k_local[i] * k_local[i];
      }
      q_sum = sycl::reduce_over_group(sg, q_sum, sycl::plus<>());
      k_sum = sycl::reduce_over_group(sg, k_sum, sycl::plus<>());
      q_sum += eps;
      k_sum += eps;
#pragma unroll
      for (int i = 0; i < k_bucket_size; ++i) {
        q_local[i] /= sycl::sqrt(q_sum);
        q_local[i] *= scale;
        k_local[i] /= sycl::sqrt(k_sum);
      }

      float kv_mem[v_dim_per_sg];
#pragma unroll
      for (int i = 0; i < v_dim_per_sg; ++i) {
        kv_mem[i] = 0.0f;
      }

#pragma unroll
      for (int j = 0; j < v_dim_per_sg; ++j) {
#pragma unroll
        for (int i = 0; i < k_bucket_size; ++i) {
          state_local[j * k_bucket_size + i] *= g;
          kv_mem[j] += state_local[j * k_bucket_size + i] * k_local[i];
        }
      }
#pragma unroll
      for (int i = 0; i < v_dim_per_sg; ++i) {
        kv_mem[i] = sycl::reduce_over_group(sg, kv_mem[i], sycl::plus<>());
      }

#pragma unroll
      for (int i = 0; i < v_dim_per_sg; ++i) {
        v_local[i] = v_row[i];
      }
      float delta[v_dim_per_sg];
#pragma unroll
      for (int i = 0; i < v_dim_per_sg; ++i) {
        delta[i] = (v_local[i] - kv_mem[i]) * beta;
      }

      float res[v_dim_per_sg];
#pragma unroll
      for (int i = 0; i < v_dim_per_sg; ++i) {
        res[i] = 0.0f;
      }
#pragma unroll
      for (int j = 0; j < v_dim_per_sg; ++j) {
#pragma unroll
        for (int i = 0; i < k_bucket_size; ++i) {
          // get S(t)
          state_local[j * k_bucket_size + i] += k_local[i] * delta[j];
          // get O(t)
          res[j] += state_local[j * k_bucket_size + i] * q_local[i];
        }
      }
#pragma unroll
      for (int i = 0; i < v_dim_per_sg; ++i) {
        res[i] = sycl::reduce_over_group(sg, res[i], sycl::plus<>());
      }

      // store O(t) -- core_attn_out is the GLOBAL active buffer; remap
      // local token id `t` through token_indx if it was provided.
      if (sg_local_id == 0) {
        const int global_t = (token_indx != nullptr) ? token_indx[t] : t;
#pragma unroll
        for (int i = 0; i < v_dim_per_sg; ++i) {
          core_attn_out[global_t * num_v_heads * head_v_dim + num_v_heads_id * head_v_dim + head_v_dim_id + i] = res[i];
        }
      }
    }

// update state
#pragma unroll
    for (int j = 0; j < v_dim_per_sg; ++j) {
#pragma unroll
      for (int i = 0; i < k_bucket_size; ++i) {
        ssm_state_ptr
            [num_v_heads_id * head_k_dim * head_v_dim + (k_bucket_size * sg_local_id + i) +
             (head_v_dim_id + j) * head_k_dim] = static_cast<StateT>(state_local[j * k_bucket_size + i]);
      }
    }
  }

 private:
  T* core_attn_out;
  const T* q;
  const T* k;
  const T* v;
  const T* b;
  const T* a;
  const int64_t q_stride_0;
  const int64_t q_stride_1;
  const int64_t k_stride_0;
  const int64_t k_stride_1;
  const int64_t v_stride_0;
  const int64_t v_stride_1;
  const int64_t b_stride_0;
  const int64_t b_stride_1;
  const int64_t a_stride_0;
  const int64_t a_stride_1;
  const float* A_log;
  const T* dt_bias;
  StateT* ssm_state;
  const int64_t ssm_state_stride_0;
  const int* query_start_loc;
  const int* token_indx;
  const int* cache_indices;
  const bool* has_initial_state;
  const int* num_accepted_tokens;
  const int batch_size;
  const int total_seqlen;
  const int num_k_heads;
  const int head_k_dim;
  const int num_v_heads;
  const int head_v_dim;
};

// -----------------------------------------------------------------------------
// Spec-decoding kernel: every spec sequence contributes exactly
// `num_spec_tokens` (== num_speculative_tokens + 1) tokens, laid out
// contiguously inside q/k/v/b/a (which are LOCAL buffers of size
// `num_spec_decodes * num_spec_tokens`).
//
// - The initial SSM state for sequence n is read from cache slot
//   `cache_indices[n, num_accepted_tokens[n] - 1]` (the last accepted token of
//   the previous step). When num_accepted_tokens[n] is 0 we fall back to col 0
//   (matches the rejection-sampler invariant that the bonus token is always
//   accepted, so this branch is defensive only).
// - After processing every local token t, the new SSM state is written into
//   `cache_indices[n, t]`, mirroring the Triton kernel's per-step writeback
//   used to support multiple rollback positions on the next iteration.
// - `core_attn_out` is the GLOBAL active buffer; we route writes through
//   `token_indx`, which maps a local token index back to its global position.
// -----------------------------------------------------------------------------
template <typename T, typename StateT, int k_bucket_size>
struct gated_delta_rule_spec_kernel {
 public:
  // Each WG is exactly one sub-group (32 threads). See gated_delta_rule_kernel
  // for the rationale (no inter-SG communication, higher occupancy).
  static constexpr int group_size = 32;
  static constexpr int sg_per_group = group_size / sub_group_size;  // == 1
  static constexpr int v_dim_per_sg = 4;
  static constexpr int v_dim_per_group = v_dim_per_sg * sg_per_group;
  static constexpr float eps = 0.000001;

  gated_delta_rule_spec_kernel(
      T* core_attn_out,
      const T* q,
      const T* k,
      const T* v,
      const T* b,
      const T* a,
      const float* A_log,
      const T* dt_bias,
      StateT* ssm_state,
      const int ssm_state_stride_0,
      const int* token_indx,
      const int* cache_indices,
      const int cache_indices_stride_0,
      const int* num_accepted_tokens,
      const int num_spec_decodes,
      const int num_spec_tokens,
      const int num_k_heads,
      const int head_k_dim,
      const int num_v_heads,
      const int head_v_dim)
      : core_attn_out(core_attn_out),
        q(q),
        k(k),
        v(v),
        b(b),
        a(a),
        A_log(A_log),
        dt_bias(dt_bias),
        ssm_state(ssm_state),
        ssm_state_stride_0(ssm_state_stride_0),
        token_indx(token_indx),
        cache_indices(cache_indices),
        cache_indices_stride_0(cache_indices_stride_0),
        num_accepted_tokens(num_accepted_tokens),
        num_spec_decodes(num_spec_decodes),
        num_spec_tokens(num_spec_tokens),
        num_k_heads(num_k_heads),
        head_k_dim(head_k_dim),
        num_v_heads(num_v_heads),
        head_v_dim(head_v_dim) {}

  static inline sycl::nd_range<3>
  get_nd_range(const int num_spec_decodes, const int num_v_heads, const int head_v_dim) {
    int num_v_bucket = (head_v_dim + v_dim_per_group - 1) / v_dim_per_group;
    sycl::range<3> local(1, 1, group_size);
    sycl::range<3> global(num_spec_decodes, num_v_heads, num_v_bucket);
    return sycl::nd_range<3>(global * local, local);
  }

  static inline float act_sigmoid(float& x) {
    return 1.0f / (1.0f + sycl::exp(-x));
  }

  static inline float act_softplus(float& x, float beta = 1.0f, float threshold = 20.0f) {
    if (beta * x < threshold) {
      return sycl::log(1.0f + sycl::exp(beta * x)) / beta;
    } else
      return x;
  }

  [[sycl::reqd_sub_group_size(sub_group_size)]] void operator()(sycl::nd_item<3> item) const {
    int batch_id = item.get_group(0);
    int num_v_heads_id = item.get_group(1);
    int v_bucket_id = item.get_group(2);

    auto sg = item.get_sub_group();
    int sg_id = sg.get_group_id();
    int sg_local_id = sg.get_local_id();

    int kv_ratio = num_v_heads / num_k_heads;
    int head_v_dim_id = v_bucket_id * v_dim_per_group + sg_id * v_dim_per_sg;
    if (head_v_dim_id >= head_v_dim) {
      return;
    }

    const float scale = 1.0f / sycl::sqrt(float(head_k_dim));
    float A_log_local = A_log[num_v_heads_id];
    float dt_bias_local = dt_bias[num_v_heads_id];
    A_log_local = -sycl::exp(A_log_local);

    float state_local[v_dim_per_sg * k_bucket_size];
    float q_local[k_bucket_size];
    float k_local[k_bucket_size];
    float v_local[v_dim_per_sg];

    // -- Load initial state ---------------------------------------------------
    // init_col = num_accepted_tokens[batch_id] - 1 (clamped to >= 0).
    int init_col = num_accepted_tokens[batch_id] - 1;
    if (init_col < 0) init_col = 0;
    const int init_state_idx = cache_indices[batch_id * cache_indices_stride_0 + init_col];
    const StateT* init_state_ptr = ssm_state + static_cast<int64_t>(init_state_idx) * ssm_state_stride_0;
#pragma unroll
    for (int j = 0; j < v_dim_per_sg; ++j) {
#pragma unroll
      for (int i = 0; i < k_bucket_size; ++i) {
        state_local[j * k_bucket_size + i] =
            static_cast<float>(init_state_ptr
                                   [num_v_heads_id * head_k_dim * head_v_dim + (k_bucket_size * sg_local_id + i) +
                                    (head_v_dim_id + j) * head_k_dim]);
      }
    }

    // -- Iterate over the num_spec_tokens tokens of this sequence -------------
    for (int t_local = 0; t_local < num_spec_tokens; ++t_local) {
      // Local token index inside q/k/v/b/a (which were sized
      // num_spec_decodes * num_spec_tokens and ordered by
      // spec_query_start_loc).
      const int t = batch_id * num_spec_tokens + t_local;

      float b_local = b[t * num_v_heads + num_v_heads_id];
      float beta = act_sigmoid(b_local);
      float a_local = a[t * num_v_heads + num_v_heads_id] + dt_bias_local;
      float g = sycl::exp(A_log_local * act_softplus(a_local));

      float q_sum = 0.0f;
      float k_sum = 0.0f;
#pragma unroll
      for (int i = 0; i < k_bucket_size; ++i) {
        q_local[i] =
            q[t * num_k_heads * head_k_dim + (num_v_heads_id / kv_ratio) * head_k_dim +
              (k_bucket_size * sg_local_id + i)];
        k_local[i] =
            k[t * num_k_heads * head_k_dim + (num_v_heads_id / kv_ratio) * head_k_dim +
              (k_bucket_size * sg_local_id + i)];
        q_sum += q_local[i] * q_local[i];
        k_sum += k_local[i] * k_local[i];
      }
      q_sum = sycl::reduce_over_group(sg, q_sum, sycl::plus<>());
      k_sum = sycl::reduce_over_group(sg, k_sum, sycl::plus<>());
      q_sum += eps;
      k_sum += eps;
#pragma unroll
      for (int i = 0; i < k_bucket_size; ++i) {
        q_local[i] /= sycl::sqrt(q_sum);
        q_local[i] *= scale;
        k_local[i] /= sycl::sqrt(k_sum);
      }

      float kv_mem[v_dim_per_sg];
#pragma unroll
      for (int i = 0; i < v_dim_per_sg; ++i) {
        kv_mem[i] = 0.0f;
      }
#pragma unroll
      for (int j = 0; j < v_dim_per_sg; ++j) {
#pragma unroll
        for (int i = 0; i < k_bucket_size; ++i) {
          state_local[j * k_bucket_size + i] *= g;
          kv_mem[j] += state_local[j * k_bucket_size + i] * k_local[i];
        }
      }
#pragma unroll
      for (int i = 0; i < v_dim_per_sg; ++i) {
        kv_mem[i] = sycl::reduce_over_group(sg, kv_mem[i], sycl::plus<>());
      }

#pragma unroll
      for (int i = 0; i < v_dim_per_sg; ++i) {
        v_local[i] = v[t * num_v_heads * head_v_dim + num_v_heads_id * head_v_dim + head_v_dim_id + i];
      }
      float delta[v_dim_per_sg];
#pragma unroll
      for (int i = 0; i < v_dim_per_sg; ++i) {
        delta[i] = (v_local[i] - kv_mem[i]) * beta;
      }

      float res[v_dim_per_sg];
#pragma unroll
      for (int i = 0; i < v_dim_per_sg; ++i) {
        res[i] = 0.0f;
      }
#pragma unroll
      for (int j = 0; j < v_dim_per_sg; ++j) {
#pragma unroll
        for (int i = 0; i < k_bucket_size; ++i) {
          state_local[j * k_bucket_size + i] += k_local[i] * delta[j];
          res[j] += state_local[j * k_bucket_size + i] * q_local[i];
        }
      }
#pragma unroll
      for (int i = 0; i < v_dim_per_sg; ++i) {
        res[i] = sycl::reduce_over_group(sg, res[i], sycl::plus<>());
      }

      // Write O(t) to GLOBAL core_attn_out via token_indx remap.
      if (sg_local_id == 0) {
        const int global_t = (token_indx != nullptr) ? token_indx[t] : t;
#pragma unroll
        for (int i = 0; i < v_dim_per_sg; ++i) {
          core_attn_out[global_t * num_v_heads * head_v_dim + num_v_heads_id * head_v_dim + head_v_dim_id + i] = res[i];
        }
      }

      // Write the new SSM state back to this token's dedicated cache slot,
      // so that the next forward can pick the right rollback column based on
      // num_accepted_tokens.
      const int final_state_idx = cache_indices[batch_id * cache_indices_stride_0 + t_local];
      StateT* final_state_ptr = ssm_state + static_cast<int64_t>(final_state_idx) * ssm_state_stride_0;
#pragma unroll
      for (int j = 0; j < v_dim_per_sg; ++j) {
#pragma unroll
        for (int i = 0; i < k_bucket_size; ++i) {
          final_state_ptr
              [num_v_heads_id * head_k_dim * head_v_dim + (k_bucket_size * sg_local_id + i) +
               (head_v_dim_id + j) * head_k_dim] = static_cast<StateT>(state_local[j * k_bucket_size + i]);
        }
      }
    }
  }

 private:
  T* core_attn_out;
  const T* q;
  const T* k;
  const T* v;
  const T* b;
  const T* a;
  const float* A_log;
  const T* dt_bias;
  StateT* ssm_state;
  const int ssm_state_stride_0;
  const int* token_indx;
  const int* cache_indices;
  const int cache_indices_stride_0;
  const int* num_accepted_tokens;
  const int num_spec_decodes;
  const int num_spec_tokens;
  const int num_k_heads;
  const int head_k_dim;
  const int num_v_heads;
  const int head_v_dim;
};

// ---------------------------------------------------------------------------
// Verify-mode (speculative-decode target_verify) recurrent kernel.
//
// Unlike `gated_delta_rule_spec_kernel` above (which indexes the COMMITTED
// state pool with a 2D `[num_spec_decodes, num_speculative_tokens + 1]` index
// and a `num_accepted_tokens` column selector -- the vLLM-style convention),
// this kernel follows SGLang's native `target_verify` contract, i.e. the same
// convention already used by the Triton / KDA recurrent verify kernels
// (`fused_sigmoid_gating_delta_rule_update` in
// `sglang/kernels/ops/attention/fla/fused_sigmoid_gating_recurrent.py`):
//   - `cache_indices` is a plain 1D `[num_spec_decodes]` index into the
//     COMMITTED `ssm_state` pool (same convention as decode/extend), used only
//     to SEED this round's initial state. It is never written back to: the
//     round's real outcome (how many draft tokens got accepted) isn't known
//     until after sampling, so the committed pool must stay untouched here.
//   - Every draft position's post-update state is snapshotted into a
//     dedicated scratch buffer, `intermediate_states_buffer`
//     (`[scratch_rows, cache_steps, num_v_heads, head_v_dim, head_k_dim]`,
//     contiguous), at row `intermediate_state_indices[batch_id]`. The caller
//     commits the accepted-length row into the committed pool afterwards
//     (SGLang's `update_mamba_state_after_mtp_verify`), once acceptance is
//     known -- mirroring how Triton/KDA verify already works, and reusing
//     the same scratch pool/indices SGLang already builds for them.
//   - `retrieve_parent_token` (optional) supports EAGLE tree-shaped drafts:
//     for step `t_local != 0`, the state is reloaded from the parent
//     position's own snapshot (within the same request's scratch row)
//     instead of carried forward sequentially. `nullptr` selects the fast
//     chain-only path (register-carried state, no extra scratch reload).
// Inputs are read through `(stride_0, stride_1)` row stepping with a required
// unit inner stride (`stride(2) == 1`), the same contract as the sibling
// `gated_delta_rule_kernel`: the launcher makes only `stride(2) != 1` inputs
// contiguous, and every pointer is hoisted outside the token loop and advanced
// by `stride_0`, so the hot loop carries no 64-bit stride multiplies and a
// single kernel template serves both contiguous and strided callers.
template <typename T, typename StateT, typename index_t, int k_bucket_size>
struct gated_delta_rule_verify_kernel {
 public:
  static constexpr int group_size = 32;
  static constexpr int sg_per_group = group_size / sub_group_size;  // == 1
  static constexpr int v_dim_per_sg = 4;
  static constexpr int v_dim_per_group = v_dim_per_sg * sg_per_group;
  static constexpr float eps = 0.000001;

  gated_delta_rule_verify_kernel(
      T* core_attn_out,
      const T* q,
      const int64_t q_stride_0,
      const int64_t q_stride_1,
      const T* k,
      const int64_t k_stride_0,
      const int64_t k_stride_1,
      const T* v,
      const int64_t v_stride_0,
      const int64_t v_stride_1,
      const T* b,
      const int64_t b_stride_0,
      const int64_t b_stride_1,
      const T* a,
      const int64_t a_stride_0,
      const int64_t a_stride_1,
      const float* A_log,
      const T* dt_bias,
      const StateT* ssm_state,
      const int64_t ssm_state_stride_0,
      const int* token_indx,
      const int* cache_indices,
      StateT* intermediate_states_buffer,
      const int64_t intermediate_states_stride_0,
      const int* intermediate_state_indices,
      const index_t* retrieve_parent_token,
      const int num_spec_decodes,
      const int num_spec_tokens,
      const int num_k_heads,
      const int head_k_dim,
      const int num_v_heads,
      const int head_v_dim)
      : core_attn_out(core_attn_out),
        q(q),
        q_stride_0(q_stride_0),
        q_stride_1(q_stride_1),
        k(k),
        k_stride_0(k_stride_0),
        k_stride_1(k_stride_1),
        v(v),
        v_stride_0(v_stride_0),
        v_stride_1(v_stride_1),
        b(b),
        b_stride_0(b_stride_0),
        b_stride_1(b_stride_1),
        a(a),
        a_stride_0(a_stride_0),
        a_stride_1(a_stride_1),
        A_log(A_log),
        dt_bias(dt_bias),
        ssm_state(ssm_state),
        ssm_state_stride_0(ssm_state_stride_0),
        token_indx(token_indx),
        cache_indices(cache_indices),
        intermediate_states_buffer(intermediate_states_buffer),
        intermediate_states_stride_0(intermediate_states_stride_0),
        intermediate_state_indices(intermediate_state_indices),
        retrieve_parent_token(retrieve_parent_token),
        num_spec_decodes(num_spec_decodes),
        num_spec_tokens(num_spec_tokens),
        num_k_heads(num_k_heads),
        head_k_dim(head_k_dim),
        num_v_heads(num_v_heads),
        head_v_dim(head_v_dim) {}

  static inline sycl::nd_range<3>
  get_nd_range(const int num_spec_decodes, const int num_v_heads, const int head_v_dim) {
    int num_v_bucket = (head_v_dim + v_dim_per_group - 1) / v_dim_per_group;
    sycl::range<3> local(1, 1, group_size);
    sycl::range<3> global(num_spec_decodes, num_v_heads, num_v_bucket);
    return sycl::nd_range<3>(global * local, local);
  }

  static inline float act_sigmoid(float& x) {
    return 1.0f / (1.0f + sycl::exp(-x));
  }

  static inline float act_softplus(float& x, float beta = 1.0f, float threshold = 20.0f) {
    if (beta * x < threshold) {
      return sycl::log(1.0f + sycl::exp(beta * x)) / beta;
    } else
      return x;
  }

  [[sycl::reqd_sub_group_size(sub_group_size)]] void operator()(sycl::nd_item<3> item) const {
    int batch_id = item.get_group(0);
    int num_v_heads_id = item.get_group(1);
    int v_bucket_id = item.get_group(2);

    auto sg = item.get_sub_group();
    int sg_id = sg.get_group_id();
    int sg_local_id = sg.get_local_id();

    int kv_ratio = num_v_heads / num_k_heads;
    int head_v_dim_id = v_bucket_id * v_dim_per_group + sg_id * v_dim_per_sg;
    if (head_v_dim_id >= head_v_dim) {
      return;
    }

    const float scale = 1.0f / sycl::sqrt(float(head_k_dim));
    float A_log_local = A_log[num_v_heads_id];
    float dt_bias_local = dt_bias[num_v_heads_id];
    A_log_local = -sycl::exp(A_log_local);

    float state_local[v_dim_per_sg * k_bucket_size];
    float q_local[k_bucket_size];
    float k_local[k_bucket_size];
    float v_local[v_dim_per_sg];

    // -- Seed from the COMMITTED pool (read-only; never written back here) ---
    // One int64_t row offset shared by the seed / parent / snapshot reads and
    // writes below, so none of them multiply head ids in 32-bit.
    const int64_t state_row_off = static_cast<int64_t>(num_v_heads_id) * head_k_dim * head_v_dim +
                                  (k_bucket_size * sg_local_id) + static_cast<int64_t>(head_v_dim_id) * head_k_dim;
    const int seed_idx = cache_indices[batch_id];
    const StateT* seed_state_ptr = ssm_state + static_cast<int64_t>(seed_idx) * ssm_state_stride_0;
#pragma unroll
    for (int j = 0; j < v_dim_per_sg; ++j) {
#pragma unroll
      for (int i = 0; i < k_bucket_size; ++i) {
        state_local[j * k_bucket_size + i] = static_cast<float>(seed_state_ptr[state_row_off + i + j * head_k_dim]);
      }
    }

    // Per-request scratch row this batch element snapshots into.
    const int cache_row = intermediate_state_indices[batch_id];
    StateT* scratch_base = intermediate_states_buffer + static_cast<int64_t>(cache_row) * intermediate_states_stride_0;
    const int64_t step_stride = static_cast<int64_t>(num_v_heads) * head_k_dim * head_v_dim;

    // Hoist every per-token input pointer out of the token loop and advance it
    // by stride_0 (the `gated_delta_rule_kernel` pattern), so the hot loop has
    // no 64-bit stride multiplies. The host entry guarantees stride(2) == 1.
    const int k_head = num_v_heads_id / kv_ratio;
    const int64_t t_base = static_cast<int64_t>(batch_id) * num_spec_tokens;
    const T* b_ptr = b + t_base * b_stride_0 + static_cast<int64_t>(num_v_heads_id) * b_stride_1;
    const T* a_ptr = a + t_base * a_stride_0 + static_cast<int64_t>(num_v_heads_id) * a_stride_1;
    const T* q_row = q + t_base * q_stride_0 + static_cast<int64_t>(k_head) * q_stride_1 + k_bucket_size * sg_local_id;
    const T* k_row = k + t_base * k_stride_0 + static_cast<int64_t>(k_head) * k_stride_1 + k_bucket_size * sg_local_id;
    const T* v_row = v + t_base * v_stride_0 + static_cast<int64_t>(num_v_heads_id) * v_stride_1 + head_v_dim_id;

    // -- Iterate over the num_spec_tokens tokens of this sequence -------------
    for (int t_local = 0; t_local < num_spec_tokens; ++t_local,
             b_ptr += b_stride_0,
             a_ptr += a_stride_0,
             q_row += q_stride_0,
             k_row += k_stride_0,
             v_row += v_stride_0) {
      // Tree attention: reload the parent step's snapshot from this
      // request's own scratch row instead of carrying state_local forward.
      // step_idx == 0 always keeps the seeded state above.
      if (retrieve_parent_token != nullptr && t_local != 0) {
        int parent_step = static_cast<int>(retrieve_parent_token[batch_id * num_spec_tokens + t_local]);
        if (parent_step >= 0) {
          const StateT* parent_ptr = scratch_base + static_cast<int64_t>(parent_step) * step_stride;
#pragma unroll
          for (int j = 0; j < v_dim_per_sg; ++j) {
#pragma unroll
            for (int i = 0; i < k_bucket_size; ++i) {
              state_local[j * k_bucket_size + i] = static_cast<float>(parent_ptr[state_row_off + i + j * head_k_dim]);
            }
          }
        }
      }

      const int t = batch_id * num_spec_tokens + t_local;

      float b_local = static_cast<float>(*b_ptr);
      float a_local = static_cast<float>(*a_ptr);
      float beta = act_sigmoid(b_local);
      a_local += dt_bias_local;
      float g = sycl::exp(A_log_local * act_softplus(a_local));

      float q_sum = 0.0f;
      float k_sum = 0.0f;
#pragma unroll
      for (int i = 0; i < k_bucket_size; ++i) {
        q_local[i] = q_row[i];
        k_local[i] = k_row[i];
        q_sum += q_local[i] * q_local[i];
        k_sum += k_local[i] * k_local[i];
      }
      q_sum = sycl::reduce_over_group(sg, q_sum, sycl::plus<>());
      k_sum = sycl::reduce_over_group(sg, k_sum, sycl::plus<>());
      q_sum += eps;
      k_sum += eps;
#pragma unroll
      for (int i = 0; i < k_bucket_size; ++i) {
        q_local[i] /= sycl::sqrt(q_sum);
        q_local[i] *= scale;
        k_local[i] /= sycl::sqrt(k_sum);
      }

      float kv_mem[v_dim_per_sg];
#pragma unroll
      for (int i = 0; i < v_dim_per_sg; ++i) {
        kv_mem[i] = 0.0f;
      }
#pragma unroll
      for (int j = 0; j < v_dim_per_sg; ++j) {
#pragma unroll
        for (int i = 0; i < k_bucket_size; ++i) {
          state_local[j * k_bucket_size + i] *= g;
          kv_mem[j] += state_local[j * k_bucket_size + i] * k_local[i];
        }
      }
#pragma unroll
      for (int i = 0; i < v_dim_per_sg; ++i) {
        kv_mem[i] = sycl::reduce_over_group(sg, kv_mem[i], sycl::plus<>());
      }

#pragma unroll
      for (int i = 0; i < v_dim_per_sg; ++i) {
        v_local[i] = v_row[i];
      }
      float delta[v_dim_per_sg];
#pragma unroll
      for (int i = 0; i < v_dim_per_sg; ++i) {
        delta[i] = (v_local[i] - kv_mem[i]) * beta;
      }

      float res[v_dim_per_sg];
#pragma unroll
      for (int i = 0; i < v_dim_per_sg; ++i) {
        res[i] = 0.0f;
      }
#pragma unroll
      for (int j = 0; j < v_dim_per_sg; ++j) {
#pragma unroll
        for (int i = 0; i < k_bucket_size; ++i) {
          state_local[j * k_bucket_size + i] += k_local[i] * delta[j];
          res[j] += state_local[j * k_bucket_size + i] * q_local[i];
        }
      }
#pragma unroll
      for (int i = 0; i < v_dim_per_sg; ++i) {
        res[i] = sycl::reduce_over_group(sg, res[i], sycl::plus<>());
      }

      // Write O(t) to GLOBAL core_attn_out via token_indx remap.
      if (sg_local_id == 0) {
        const int global_t = (token_indx != nullptr) ? token_indx[t] : t;
        const int64_t out_off = static_cast<int64_t>(global_t) * num_v_heads * head_v_dim +
                                static_cast<int64_t>(num_v_heads_id) * head_v_dim + head_v_dim_id;
#pragma unroll
        for (int i = 0; i < v_dim_per_sg; ++i) {
          core_attn_out[out_off + i] = res[i];
        }
      }

      // Snapshot this step's post-update state into the scratch buffer (NOT
      // the committed pool -- see the struct-level comment above).
      StateT* step_ptr = scratch_base + static_cast<int64_t>(t_local) * step_stride;
#pragma unroll
      for (int j = 0; j < v_dim_per_sg; ++j) {
#pragma unroll
        for (int i = 0; i < k_bucket_size; ++i) {
          step_ptr[state_row_off + i + j * head_k_dim] = static_cast<StateT>(state_local[j * k_bucket_size + i]);
        }
      }
    }
  }

 private:
  T* core_attn_out;
  const T* q;
  const int64_t q_stride_0;
  const int64_t q_stride_1;
  const T* k;
  const int64_t k_stride_0;
  const int64_t k_stride_1;
  const T* v;
  const int64_t v_stride_0;
  const int64_t v_stride_1;
  const T* b;
  const int64_t b_stride_0;
  const int64_t b_stride_1;
  const T* a;
  const int64_t a_stride_0;
  const int64_t a_stride_1;
  const float* A_log;
  const T* dt_bias;
  const StateT* ssm_state;
  const int64_t ssm_state_stride_0;
  const int* token_indx;
  const int* cache_indices;
  StateT* intermediate_states_buffer;
  const int64_t intermediate_states_stride_0;
  const int* intermediate_state_indices;
  const index_t* retrieve_parent_token;
  const int num_spec_decodes;
  const int num_spec_tokens;
  const int num_k_heads;
  const int head_k_dim;
  const int num_v_heads;
  const int head_v_dim;
};

template <typename T, typename StateT, typename index_t, int k_bucket_size>
void kernel_launcher_verify(
    sycl::queue& queue,
    T* core_attn_out,
    const T* q,
    const int64_t q_stride_0,
    const int64_t q_stride_1,
    const T* k,
    const int64_t k_stride_0,
    const int64_t k_stride_1,
    const T* v,
    const int64_t v_stride_0,
    const int64_t v_stride_1,
    const T* b,
    const int64_t b_stride_0,
    const int64_t b_stride_1,
    const T* a,
    const int64_t a_stride_0,
    const int64_t a_stride_1,
    const float* A_log,
    const T* dt_bias,
    const StateT* ssm_state,
    const int64_t ssm_state_stride_0,
    const int* token_indx,
    const int* cache_indices,
    StateT* intermediate_states_buffer,
    const int64_t intermediate_states_stride_0,
    const int* intermediate_state_indices,
    const index_t* retrieve_parent_token,
    const int num_spec_decodes,
    const int num_spec_tokens,
    const int num_k_heads,
    const int head_k_dim,
    const int num_v_heads,
    const int head_v_dim) {
  using KERNEL = gated_delta_rule_verify_kernel<T, StateT, index_t, k_bucket_size>;
  auto range = KERNEL::get_nd_range(num_spec_decodes, num_v_heads, head_v_dim);
  assert(head_v_dim % KERNEL::v_dim_per_group == 0);
  queue.submit([&](sycl::handler& cgh) {
    KERNEL task(
        core_attn_out,
        q,
        q_stride_0,
        q_stride_1,
        k,
        k_stride_0,
        k_stride_1,
        v,
        v_stride_0,
        v_stride_1,
        b,
        b_stride_0,
        b_stride_1,
        a,
        a_stride_0,
        a_stride_1,
        A_log,
        dt_bias,
        ssm_state,
        ssm_state_stride_0,
        token_indx,
        cache_indices,
        intermediate_states_buffer,
        intermediate_states_stride_0,
        intermediate_state_indices,
        retrieve_parent_token,
        num_spec_decodes,
        num_spec_tokens,
        num_k_heads,
        head_k_dim,
        num_v_heads,
        head_v_dim);
    cgh.parallel_for(range, task);
  });
}

// Speculative-decode target_verify entry point, using SGLang's native
// convention -- see `gated_delta_rule_verify_kernel` above for the full
// contract. Never mutates `ssm_state` (the committed pool); only writes
// per-draft-token snapshots into `intermediate_states_buffer`.
void gated_delta_rule_verify(
    sycl::queue& queue,
    torch::Tensor& core_attn_out,                     // [num_spec_decodes * num_spec_tokens,
                                                      // num_v_heads, head_v_dim]
    const torch::Tensor& q,                           // [num_spec_decodes * num_spec_tokens,
                                                      // num_k_heads, head_k_dim]
    const torch::Tensor& k,                           // same shape as q
    const torch::Tensor& v,                           // [.., num_v_heads, head_v_dim]
    const torch::Tensor& b,                           // [.., num_v_heads]
    const torch::Tensor& a,                           // [.., num_v_heads]
    const torch::Tensor& A_log,                       // [num_v_heads]
    const torch::Tensor& dt_bias,                     // [num_v_heads]
    const torch::Tensor& ssm_state,                   // committed pool, [cache_batch_size,
                                                      // num_v_heads, head_v_dim, head_k_dim];
                                                      // read-only, never written here
    const torch::Tensor& cache_indices,               // [num_spec_decodes], row into ssm_state
    torch::Tensor& intermediate_states_buffer,        // [scratch_rows, cache_steps, num_v_heads,
                                                      // head_v_dim, head_k_dim]
    const torch::Tensor& intermediate_state_indices,  // [num_spec_decodes], row into the buffer above
    const int64_t cache_steps,
    const std::optional<torch::Tensor>& token_indx,               // [num_spec_decodes * num_spec_tokens] or None
    const std::optional<torch::Tensor>& retrieve_parent_token) {  // [num_spec_decodes, num_spec_tokens] or None
  TORCH_CHECK(cache_indices.dim() == 1, "cache_indices must be 1D of shape [num_spec_decodes]");
  TORCH_CHECK(
      intermediate_state_indices.dim() == 1, "intermediate_state_indices must be 1D of shape [num_spec_decodes]");
  TORCH_CHECK(cache_indices.dtype() == torch::kInt32, "cache_indices must be int32");
  TORCH_CHECK(cache_indices.is_xpu() && cache_indices.is_contiguous(), "cache_indices must be a contiguous XPU tensor");
  TORCH_CHECK(intermediate_state_indices.dtype() == torch::kInt32, "intermediate_state_indices must be int32");
  TORCH_CHECK(
      intermediate_state_indices.is_xpu() && intermediate_state_indices.is_contiguous(),
      "intermediate_state_indices must be a contiguous XPU tensor");
  TORCH_CHECK(
      intermediate_states_buffer.is_xpu() && intermediate_states_buffer.is_contiguous(),
      "intermediate_states_buffer must be a contiguous XPU tensor");
  TORCH_CHECK(
      intermediate_states_buffer.dim() == 5,
      "intermediate_states_buffer must be 5D of shape [scratch_rows, cache_steps, "
      "num_v_heads, head_v_dim, head_k_dim]");
  TORCH_CHECK(
      intermediate_states_buffer.size(1) == cache_steps, "intermediate_states_buffer.size(1) must equal cache_steps");

  TORCH_CHECK(
      q.is_xpu() && k.device() == q.device() && v.device() == q.device() && b.device() == q.device() &&
          a.device() == q.device() && A_log.device() == q.device() && dt_bias.device() == q.device() &&
          ssm_state.device() == q.device() && core_attn_out.device() == q.device() &&
          cache_indices.device() == q.device() && intermediate_states_buffer.device() == q.device() &&
          intermediate_state_indices.device() == q.device(),
      "all tensors must be on the same XPU device");
  TORCH_CHECK(q.dim() == 3 && k.sizes() == q.sizes() && v.dim() == 3, "q, k, v must be 3D and k must match q");
  TORCH_CHECK(
      v.size(0) == q.size(0) && b.dim() == 2 && a.dim() == 2 && b.size(0) == q.size(0) && a.size(0) == q.size(0) &&
          b.size(1) == v.size(1) && a.size(1) == v.size(1),
      "v, b, a must match q's token count; b and a must be [tokens, num_v_heads]");
  TORCH_CHECK(
      core_attn_out.is_contiguous() && core_attn_out.dim() == 3 && core_attn_out.size(1) == v.size(1) &&
          core_attn_out.size(2) == v.size(2),
      "core_attn_out must be contiguous [>= tokens, num_v_heads, head_v_dim]");
  TORCH_CHECK(
      ssm_state.dim() == 4 && ssm_state.size(0) > 0 && ssm_state[0].is_contiguous() && ssm_state.size(1) == v.size(1) &&
          ssm_state.size(2) == v.size(2) && ssm_state.size(3) == q.size(2),
      "ssm_state must be [cache_batch_size, num_v_heads, head_v_dim, head_k_dim] with contiguous rows");
  TORCH_CHECK(
      intermediate_states_buffer.size(2) == v.size(1) && intermediate_states_buffer.size(3) == v.size(2) &&
          intermediate_states_buffer.size(4) == q.size(2),
      "intermediate_states_buffer must be [scratch_rows, cache_steps, num_v_heads, head_v_dim, head_k_dim]");
  TORCH_CHECK(
      A_log.dim() == 1 && A_log.size(0) == v.size(1) && dt_bias.dim() == 1 && dt_bias.size(0) == v.size(1),
      "A_log and dt_bias must be 1D of shape [num_v_heads]");
  const auto act_dtype = core_attn_out.scalar_type();
  TORCH_CHECK(
      act_dtype == at::kBFloat16 || act_dtype == at::kHalf || act_dtype == at::kFloat,
      "core_attn_out dtype must be bfloat16, float16, or float32, but got ",
      act_dtype);
  TORCH_CHECK(
      q.scalar_type() == act_dtype && k.scalar_type() == act_dtype && v.scalar_type() == act_dtype &&
          b.scalar_type() == act_dtype && a.scalar_type() == act_dtype,
      "q, k, v, b, a must match core_attn_out dtype (",
      act_dtype,
      ")");

  TORCH_CHECK(q.size(0) <= std::numeric_limits<int>::max(), "token count exceeds int32 range");
  const int num_spec_decodes = cache_indices.size(0);
  TORCH_CHECK(intermediate_state_indices.size(0) == num_spec_decodes);
  TORCH_CHECK(num_spec_decodes > 0 && q.size(0) % num_spec_decodes == 0);
  const int num_spec_tokens = q.size(0) / num_spec_decodes;
  TORCH_CHECK(
      num_spec_tokens <= cache_steps,
      "num_spec_tokens (draft window length) must not exceed cache_steps "
      "(intermediate_states_buffer capacity per row)");
  TORCH_CHECK(core_attn_out.size(0) >= q.size(0), "core_attn_out must hold every token");
  if (token_indx.has_value()) {
    TORCH_CHECK(
        token_indx->device() == q.device() && token_indx->dim() == 1 && token_indx->size(0) == q.size(0) &&
            token_indx->scalar_type() == at::kInt,
        "token_indx must be a 1D int32 XPU tensor of shape [tokens]");
  }

  const int num_k_heads = q.size(1);
  const int head_k_dim = q.size(2);
  const int num_v_heads = v.size(1);
  const int head_v_dim = v.size(2);
  const int64_t ssm_state_stride_0 = ssm_state.stride(0);
  const int64_t intermediate_states_stride_0 = intermediate_states_buffer.stride(0);

  if (retrieve_parent_token.has_value()) {
    TORCH_CHECK(
        retrieve_parent_token->dtype() == torch::kInt32 || retrieve_parent_token->dtype() == torch::kInt64,
        "retrieve_parent_token must be int32 or int64");
    TORCH_CHECK(
        retrieve_parent_token->is_xpu() && retrieve_parent_token->device() == q.device(),
        "retrieve_parent_token must be an XPU tensor on the same device as q");
    TORCH_CHECK(
        retrieve_parent_token->dim() == 2 && retrieve_parent_token->size(0) == num_spec_decodes &&
            retrieve_parent_token->size(1) == num_spec_tokens,
        "retrieve_parent_token must be [num_spec_decodes, num_spec_tokens]");
    TORCH_CHECK(retrieve_parent_token->is_contiguous(), "retrieve_parent_token must be contiguous");
  }

  TORCH_CHECK(
      num_k_heads > 0 && num_v_heads > 0 && num_v_heads % num_k_heads == 0,
      "num_v_heads must be a positive multiple of num_k_heads");
  TORCH_CHECK(head_v_dim > 0 && head_v_dim % 4 == 0, "head_v_dim must be positive and divisible by 4");
  TORCH_CHECK(A_log.scalar_type() == at::kFloat, "A_log dtype must be float32, but got ", A_log.scalar_type());
  TORCH_CHECK(
      dt_bias.scalar_type() == core_attn_out.scalar_type(),
      "dt_bias dtype must match core_attn_out dtype (bfloat16/float16/float32), but "
      "got dt_bias=",
      dt_bias.scalar_type(),
      ", core_attn_out=",
      core_attn_out.scalar_type());
  TORCH_CHECK(
      intermediate_states_buffer.scalar_type() == ssm_state.scalar_type(),
      "intermediate_states_buffer dtype must match ssm_state dtype");

  TORCH_CHECK(head_k_dim > 0 && head_k_dim % sub_group_size == 0, "head_k_dim must be positive and divisible by 32");
  const int k_bucket_size = head_k_dim / sub_group_size;

  if (num_spec_tokens == 0) {
    return;
  }

  const auto A_log_in = A_log.contiguous();
  const auto dt_bias_in = dt_bias.contiguous();
  std::optional<torch::Tensor> token_indx_in =
      token_indx.has_value() ? std::optional<torch::Tensor>(token_indx->contiguous()) : std::nullopt;

  // Contract: q/k/v are read with unit inner stride, and only `stride(0)` /
  // `stride(1)` are honoured (the `gated_delta_rule_kernel` contract). A
  // caller passing `stride(2) != 1` is made contiguous here, which is the only
  // case that still copies; b/a accept arbitrary 2D strides with zero copies.
  // The ternary skips `contiguous()` whenever `stride(2) == 1`, so the
  // strided target-verify views from SGLang stay copy-free.
  const auto q_in = (q.stride(2) == 1) ? q : q.contiguous();
  const auto k_in = (k.stride(2) == 1) ? k : k.contiguous();
  const auto v_in = (v.stride(2) == 1) ? v : v.contiguous();

#define VERIFY_KERNEL_LAUNCHER(scalar_t, state_scalar_t, k_bucket_size)                                \
  kernel_launcher_verify<scalar_t, state_scalar_t, index_scalar_t, k_bucket_size>(                     \
      queue,                                                                                           \
      reinterpret_cast<scalar_t*>(core_attn_out.data_ptr()),                                           \
      reinterpret_cast<const scalar_t*>(q_in.data_ptr()),                                              \
      q_in.stride(0),                                                                                  \
      q_in.stride(1),                                                                                  \
      reinterpret_cast<const scalar_t*>(k_in.data_ptr()),                                              \
      k_in.stride(0),                                                                                  \
      k_in.stride(1),                                                                                  \
      reinterpret_cast<const scalar_t*>(v_in.data_ptr()),                                              \
      v_in.stride(0),                                                                                  \
      v_in.stride(1),                                                                                  \
      reinterpret_cast<const scalar_t*>(b.data_ptr()),                                                 \
      b.stride(0),                                                                                     \
      b.stride(1),                                                                                     \
      reinterpret_cast<const scalar_t*>(a.data_ptr()),                                                 \
      a.stride(0),                                                                                     \
      a.stride(1),                                                                                     \
      reinterpret_cast<const float*>(A_log_in.data_ptr()),                                             \
      reinterpret_cast<const scalar_t*>(dt_bias_in.data_ptr()),                                        \
      reinterpret_cast<const state_scalar_t*>(ssm_state.data_ptr()),                                   \
      ssm_state_stride_0,                                                                              \
      token_indx_in.has_value() ? reinterpret_cast<int*>(token_indx_in->data_ptr()) : nullptr,         \
      reinterpret_cast<int*>(cache_indices.data_ptr()),                                                \
      reinterpret_cast<state_scalar_t*>(intermediate_states_buffer.data_ptr()),                        \
      intermediate_states_stride_0,                                                                    \
      reinterpret_cast<int*>(intermediate_state_indices.data_ptr()),                                   \
      retrieve_parent_token.has_value() ? retrieve_parent_token->data_ptr<index_scalar_t>() : nullptr, \
      num_spec_decodes,                                                                                \
      num_spec_tokens,                                                                                 \
      num_k_heads,                                                                                     \
      head_k_dim,                                                                                      \
      num_v_heads,                                                                                     \
      head_v_dim);

#define VERIFY_BUCKET_DISPATCH(scalar_t, state_scalar_t, k_bucket_size)                 \
  switch (k_bucket_size) {                                                              \
    case 1:                                                                             \
      VERIFY_KERNEL_LAUNCHER(scalar_t, state_scalar_t, 1)                               \
      break;                                                                            \
    case 2:                                                                             \
      VERIFY_KERNEL_LAUNCHER(scalar_t, state_scalar_t, 2)                               \
      break;                                                                            \
    case 4:                                                                             \
      VERIFY_KERNEL_LAUNCHER(scalar_t, state_scalar_t, 4)                               \
      break;                                                                            \
    case 8:                                                                             \
      VERIFY_KERNEL_LAUNCHER(scalar_t, state_scalar_t, 8)                               \
      break;                                                                            \
    default:                                                                            \
      TORCH_CHECK(false, "unsupported head_k_dim-derived bucket size ", k_bucket_size); \
  }

#define VERIFY_DISPATCH_STATE_DTYPE(scalar_t)                                                                    \
  do {                                                                                                           \
    if (ssm_state.scalar_type() == at::kFloat) {                                                                 \
      using state_scalar_t = float;                                                                              \
      VERIFY_BUCKET_DISPATCH(scalar_t, state_scalar_t, k_bucket_size)                                            \
    } else if (ssm_state.scalar_type() == at::kBFloat16) {                                                       \
      using state_scalar_t = sycl::ext::oneapi::bfloat16;                                                        \
      VERIFY_BUCKET_DISPATCH(scalar_t, state_scalar_t, k_bucket_size)                                            \
    } else if (ssm_state.scalar_type() == at::kHalf) {                                                           \
      using state_scalar_t = sycl::half;                                                                         \
      VERIFY_BUCKET_DISPATCH(scalar_t, state_scalar_t, k_bucket_size)                                            \
    } else {                                                                                                     \
      TORCH_CHECK(false, "ssm_state dtype must be float32/float16/bfloat16, but got ", ssm_state.scalar_type()); \
    }                                                                                                            \
  } while (0)

  auto launch_for_index = [&](auto index_value) {
    using index_scalar_t = decltype(index_value);
    if (act_dtype == at::kBFloat16) {
      using scalar_t = sycl::ext::oneapi::bfloat16;
      VERIFY_DISPATCH_STATE_DTYPE(scalar_t);
    } else if (act_dtype == at::kHalf) {
      using scalar_t = sycl::half;
      VERIFY_DISPATCH_STATE_DTYPE(scalar_t);
    } else if (act_dtype == at::kFloat) {
      using scalar_t = float;
      VERIFY_DISPATCH_STATE_DTYPE(scalar_t);
    } else {
      // Unreachable: act_dtype was validated above. Kept guarded so a future
      // dtype added to the check above cannot silently run as float.
      TORCH_CHECK(false, "unsupported core_attn_out dtype ", act_dtype);
    }
  };
  if (retrieve_parent_token.has_value() && retrieve_parent_token->scalar_type() == at::kLong) {
    launch_for_index(int64_t{});
  } else {
    launch_for_index(int32_t{});
  }
#undef VERIFY_DISPATCH_STATE_DTYPE
#undef VERIFY_BUCKET_DISPATCH
#undef VERIFY_KERNEL_LAUNCHER
}

template <typename T, typename StateT, int k_bucket_size>
void kernel_launcher(
    sycl::queue& queue,
    T* core_attn_out,
    const T* q,
    const T* k,
    const T* v,
    const T* b,
    const T* a,
    const int64_t q_stride_0,
    const int64_t q_stride_1,
    const int64_t k_stride_0,
    const int64_t k_stride_1,
    const int64_t v_stride_0,
    const int64_t v_stride_1,
    const int64_t b_stride_0,
    const int64_t b_stride_1,
    const int64_t a_stride_0,
    const int64_t a_stride_1,
    const float* A_log,
    const T* dt_bias,
    StateT* ssm_state,
    const int64_t ssm_state_stride_0,
    const int* query_start_loc,
    const int* token_indx,
    const int* cache_indices,
    const bool* has_initial_state,
    const int* num_accepted_tokens,
    const int batch_size,
    const int total_seqlen,
    const int num_k_heads,
    const int head_k_dim,
    const int num_v_heads,
    const int head_v_dim) {
  using KERNEL = gated_delta_rule_kernel<T, StateT, k_bucket_size>;
  auto range = KERNEL::get_nd_range(batch_size, num_v_heads, head_v_dim);
  assert(head_v_dim % KERNEL::v_dim_per_group == 0);
  KERNEL task(
      core_attn_out,
      q,
      k,
      v,
      b,
      a,
      q_stride_0,
      q_stride_1,
      k_stride_0,
      k_stride_1,
      v_stride_0,
      v_stride_1,
      b_stride_0,
      b_stride_1,
      a_stride_0,
      a_stride_1,
      A_log,
      dt_bias,
      ssm_state,
      ssm_state_stride_0,
      query_start_loc,
      token_indx,
      cache_indices,
      has_initial_state,
      num_accepted_tokens,
      batch_size,
      total_seqlen,
      num_k_heads,
      head_k_dim,
      num_v_heads,
      head_v_dim);
  sycl_kernel_submit(range.get_global_range(), range.get_local_range(), queue, task);
}

template <typename T, typename StateT, int k_bucket_size>
void kernel_launcher_spec(
    sycl::queue& queue,
    T* core_attn_out,
    const T* q,
    const T* k,
    const T* v,
    const T* b,
    const T* a,
    const float* A_log,
    const T* dt_bias,
    StateT* ssm_state,
    const int ssm_state_stride_0,
    const int* token_indx,
    const int* cache_indices,
    const int cache_indices_stride_0,
    const int* num_accepted_tokens,
    const int num_spec_decodes,
    const int num_spec_tokens,
    const int num_k_heads,
    const int head_k_dim,
    const int num_v_heads,
    const int head_v_dim) {
  using KERNEL = gated_delta_rule_spec_kernel<T, StateT, k_bucket_size>;
  auto range = KERNEL::get_nd_range(num_spec_decodes, num_v_heads, head_v_dim);
  assert(head_v_dim % KERNEL::v_dim_per_group == 0);
  KERNEL task(
      core_attn_out,
      q,
      k,
      v,
      b,
      a,
      A_log,
      dt_bias,
      ssm_state,
      ssm_state_stride_0,
      token_indx,
      cache_indices,
      cache_indices_stride_0,
      num_accepted_tokens,
      num_spec_decodes,
      num_spec_tokens,
      num_k_heads,
      head_k_dim,
      num_v_heads,
      head_v_dim);
  sycl_kernel_submit(range.get_global_range(), range.get_local_range(), queue, task);
}

void gated_delta_rule(
    sycl::queue& queue,
    torch::Tensor& core_attn_out,                             // [total_seqlen, num_v_heads, head_v_dim]
    const torch::Tensor& q,                                   // [total_seqlen, num_k_heads, head_k_dim]
    const torch::Tensor& k,                                   // [total_seqlen, num_k_heads, head_k_dim]
    const torch::Tensor& v,                                   // [total_seqlen, num_v_heads, head_v_dim]
    const torch::Tensor& b,                                   // [total_seqlen, num_v_heads]
    const torch::Tensor& a,                                   // [total_seqlen, num_v_heads]
    const torch::Tensor& A_log,                               // [num_v_heads]
    const torch::Tensor& dt_bias,                             // [num_v_heads]
    torch::Tensor& ssm_state,                                 // [cache_batch_size, num_v_heads, head_v_dim, head_k_dim]
    const std::optional<torch::Tensor>& query_start_loc,      // [batch_size + 1]
    const std::optional<torch::Tensor>& token_indx,           // [num_virtual_tokens] or None
    const std::optional<torch::Tensor>& cache_indices,        // [batch_size]
    const std::optional<torch::Tensor>& has_initial_state,    // [batch_size] or None
    const std::optional<torch::Tensor>& num_accepted_tokens,  // [batch_size] or None
    const int num_prefills,
    const int num_decodes,
    const int num_spec_decodes) {
  TORCH_CHECK(query_start_loc.has_value() && cache_indices.has_value());
  TORCH_CHECK(core_attn_out.is_contiguous(), "core_attn_out must be contiguous");
  TORCH_CHECK(
      ssm_state.dim() == 4 && ssm_state.size(0) > 0 && ssm_state.size(1) == v.size(1) &&
          ssm_state.size(2) == v.size(2) && ssm_state.size(3) == q.size(2) && ssm_state[0].is_contiguous(),
      "ssm_state must be 4D with contiguous per-batch slices");
  TORCH_CHECK(
      query_start_loc->dim() == 1 && query_start_loc->size(0) >= 1 && query_start_loc->scalar_type() == at::kInt,
      "query_start_loc must be a 1D int32 tensor");
  TORCH_CHECK(cache_indices->scalar_type() == at::kInt, "cache_indices must be int32");
  if (token_indx.has_value()) {
    TORCH_CHECK(
        token_indx->dim() == 1 && token_indx->size(0) == q.size(0) && token_indx->scalar_type() == at::kInt,
        "token_indx must be a 1D int32 tensor");
  }
  if (has_initial_state.has_value()) {
    TORCH_CHECK(
        has_initial_state->dim() == 1 && has_initial_state->scalar_type() == at::kBool,
        "has_initial_state must be a 1D bool tensor, got dim=",
        has_initial_state->dim(),
        ", dtype=",
        has_initial_state->scalar_type());
  }

  const auto qsl_in = query_start_loc->contiguous();
  const auto cache_indices_in = cache_indices->contiguous();
  std::optional<torch::Tensor> token_indx_in =
      token_indx.has_value() ? std::optional<torch::Tensor>(token_indx->contiguous()) : std::nullopt;
  std::optional<torch::Tensor> has_init_in =
      has_initial_state.has_value() ? std::optional<torch::Tensor>(has_initial_state->contiguous()) : std::nullopt;
  const auto A_log_in = A_log.contiguous();
  const auto dt_bias_in = dt_bias.contiguous();

  // Spec path is selected when num_accepted_tokens is provided. In that case
  // cache_indices is the 2D spec_state_indices_tensor of shape
  // [num_spec_decodes, num_speculative_tokens + 1]; otherwise it is the 1D
  // non_spec_state_indices_tensor.
  const bool is_spec = num_accepted_tokens.has_value();

  TORCH_CHECK(q.size(0) <= std::numeric_limits<int>::max(), "total_seqlen exceeds int32 range");
  TORCH_CHECK(qsl_in.size(0) - 1 <= std::numeric_limits<int>::max(), "batch_size exceeds int32 range");
  int batch_size = static_cast<int>(qsl_in.size(0) - 1);
  if (num_prefills == 0 && num_decodes > 0) {
    batch_size = num_decodes;
  }
  TORCH_CHECK(qsl_in.size(0) >= static_cast<int64_t>(batch_size) + 1, "query_start_loc must cover every sequence");
  TORCH_CHECK(
      !has_init_in.has_value() || has_init_in->size(0) >= batch_size, "has_initial_state must cover every sequence");
  const int total_seqlen = static_cast<int>(q.size(0));
  TORCH_CHECK(
      q.size(1) <= std::numeric_limits<int>::max() && q.size(2) <= std::numeric_limits<int>::max() &&
          v.size(1) <= std::numeric_limits<int>::max() && v.size(2) <= std::numeric_limits<int>::max(),
      "head counts and dimensions exceed int32 range");
  const int num_k_heads = static_cast<int>(q.size(1));
  const int head_k_dim = static_cast<int>(q.size(2));
  const int num_v_heads = static_cast<int>(v.size(1));
  const int head_v_dim = static_cast<int>(v.size(2));
  const int64_t ssm_state_stride_0 = ssm_state.stride(0);

  int num_spec_tokens = 0;
  int cache_indices_stride_0 = 0;
  if (is_spec) {
    TORCH_CHECK(cache_indices_in.dim() == 2);
    TORCH_CHECK(cache_indices_in.size(0) == num_spec_decodes);
    num_spec_tokens = cache_indices_in.size(1);
    cache_indices_stride_0 = cache_indices_in.stride(0);
    TORCH_CHECK(num_accepted_tokens->size(0) == num_spec_decodes);
    TORCH_CHECK(ssm_state_stride_0 <= std::numeric_limits<int>::max(), "ssm_state stride(0) exceeds int32 range");
  } else {
    TORCH_CHECK(cache_indices_in.dim() == 1, "cache_indices must be a 1D int32 tensor");
    TORCH_CHECK(cache_indices_in.size(0) >= batch_size, "cache_indices must cover every sequence");
  }

  TORCH_CHECK(num_k_heads > 0 && num_v_heads > 0 && num_v_heads % num_k_heads == 0);
  TORCH_CHECK(head_v_dim > 0 && head_v_dim % 4 == 0, "head_v_dim must be positive and divisible by 4");
  TORCH_CHECK(A_log_in.scalar_type() == at::kFloat, "A_log dtype must be float32, but got ", A_log_in.scalar_type());
  const auto act_dtype = core_attn_out.scalar_type();
  TORCH_CHECK(
      q.scalar_type() == act_dtype && k.scalar_type() == act_dtype && v.scalar_type() == act_dtype &&
          b.scalar_type() == act_dtype && a.scalar_type() == act_dtype && dt_bias_in.scalar_type() == act_dtype,
      "q, k, v, b, a, dt_bias must match core_attn_out dtype (",
      act_dtype,
      ")");

  TORCH_CHECK(head_k_dim % sub_group_size == 0);
  const int k_bucket_size = head_k_dim / sub_group_size;

  // Non-spec kernel indexes q/k/v via (stride(0), stride(1)) and requires only
  // unit inner stride; b/a accept arbitrary 2D strides with zero copies.
  const auto q_in = (!is_spec && q.stride(2) == 1) ? q : q.contiguous();
  const auto k_in = (!is_spec && k.stride(2) == 1) ? k : k.contiguous();
  const auto v_in = (!is_spec && v.stride(2) == 1) ? v : v.contiguous();
  const auto b_in = is_spec ? b.contiguous() : b;
  const auto a_in = is_spec ? a.contiguous() : a;

#define KERNEL_LAUNCHER(scalar_t, state_scalar_t, k_bucket_size)                                 \
  if (is_spec) {                                                                                 \
    kernel_launcher_spec<scalar_t, state_scalar_t, k_bucket_size>(                               \
        queue,                                                                                   \
        reinterpret_cast<scalar_t*>(core_attn_out.data_ptr()),                                   \
        reinterpret_cast<scalar_t*>(q_in.data_ptr()),                                            \
        reinterpret_cast<scalar_t*>(k_in.data_ptr()),                                            \
        reinterpret_cast<scalar_t*>(v_in.data_ptr()),                                            \
        reinterpret_cast<scalar_t*>(b_in.data_ptr()),                                            \
        reinterpret_cast<scalar_t*>(a_in.data_ptr()),                                            \
        reinterpret_cast<float*>(A_log_in.data_ptr()),                                           \
        reinterpret_cast<scalar_t*>(dt_bias_in.data_ptr()),                                      \
        reinterpret_cast<state_scalar_t*>(ssm_state.data_ptr()),                                 \
        static_cast<int>(ssm_state_stride_0),                                                    \
        token_indx_in.has_value() ? reinterpret_cast<int*>(token_indx_in->data_ptr()) : nullptr, \
        reinterpret_cast<int*>(cache_indices_in.data_ptr()),                                     \
        cache_indices_stride_0,                                                                  \
        reinterpret_cast<int*>(num_accepted_tokens->data_ptr()),                                 \
        num_spec_decodes,                                                                        \
        num_spec_tokens,                                                                         \
        num_k_heads,                                                                             \
        head_k_dim,                                                                              \
        num_v_heads,                                                                             \
        head_v_dim);                                                                             \
  } else {                                                                                       \
    kernel_launcher<scalar_t, state_scalar_t, k_bucket_size>(                                    \
        queue,                                                                                   \
        reinterpret_cast<scalar_t*>(core_attn_out.data_ptr()),                                   \
        reinterpret_cast<scalar_t*>(q_in.data_ptr()),                                            \
        reinterpret_cast<scalar_t*>(k_in.data_ptr()),                                            \
        reinterpret_cast<scalar_t*>(v_in.data_ptr()),                                            \
        reinterpret_cast<scalar_t*>(b_in.data_ptr()),                                            \
        reinterpret_cast<scalar_t*>(a_in.data_ptr()),                                            \
        q_in.stride(0),                                                                          \
        q_in.stride(1),                                                                          \
        k_in.stride(0),                                                                          \
        k_in.stride(1),                                                                          \
        v_in.stride(0),                                                                          \
        v_in.stride(1),                                                                          \
        b_in.stride(0),                                                                          \
        b_in.stride(1),                                                                          \
        a_in.stride(0),                                                                          \
        a_in.stride(1),                                                                          \
        reinterpret_cast<float*>(A_log_in.data_ptr()),                                           \
        reinterpret_cast<scalar_t*>(dt_bias_in.data_ptr()),                                      \
        reinterpret_cast<state_scalar_t*>(ssm_state.data_ptr()),                                 \
        ssm_state_stride_0,                                                                      \
        reinterpret_cast<int*>(qsl_in.data_ptr()),                                               \
        token_indx_in.has_value() ? reinterpret_cast<int*>(token_indx_in->data_ptr()) : nullptr, \
        reinterpret_cast<int*>(cache_indices_in.data_ptr()),                                     \
        has_init_in.has_value() ? reinterpret_cast<bool*>(has_init_in->data_ptr()) : nullptr,    \
        /*num_accepted_tokens=*/nullptr,                                                         \
        batch_size,                                                                              \
        total_seqlen,                                                                            \
        num_k_heads,                                                                             \
        head_k_dim,                                                                              \
        num_v_heads,                                                                             \
        head_v_dim);                                                                             \
  }

#define BUCKET_DISPATCH(scalar_t, state_scalar_t, k_bucket_size) \
  switch (k_bucket_size) {                                       \
    case 1:                                                      \
      KERNEL_LAUNCHER(scalar_t, state_scalar_t, 1)               \
      break;                                                     \
    case 2:                                                      \
      KERNEL_LAUNCHER(scalar_t, state_scalar_t, 2)               \
      break;                                                     \
    case 4:                                                      \
      KERNEL_LAUNCHER(scalar_t, state_scalar_t, 4)               \
      break;                                                     \
    case 8:                                                      \
      KERNEL_LAUNCHER(scalar_t, state_scalar_t, 8)               \
      break;                                                     \
    default:                                                     \
      TORCH_CHECK(false);                                        \
  }

#define DISPATCH_STATE_DTYPE(scalar_t)                                                                           \
  do {                                                                                                           \
    if (ssm_state.scalar_type() == at::kFloat) {                                                                 \
      using state_scalar_t = float;                                                                              \
      BUCKET_DISPATCH(scalar_t, state_scalar_t, k_bucket_size)                                                   \
    } else if (ssm_state.scalar_type() == at::kBFloat16) {                                                       \
      using state_scalar_t = sycl::ext::oneapi::bfloat16;                                                        \
      BUCKET_DISPATCH(scalar_t, state_scalar_t, k_bucket_size)                                                   \
    } else if (ssm_state.scalar_type() == at::kHalf) {                                                           \
      using state_scalar_t = sycl::half;                                                                         \
      BUCKET_DISPATCH(scalar_t, state_scalar_t, k_bucket_size)                                                   \
    } else {                                                                                                     \
      TORCH_CHECK(false, "ssm_state dtype must be float32/float16/bfloat16, but got ", ssm_state.scalar_type()); \
    }                                                                                                            \
  } while (0)

  if (core_attn_out.scalar_type() == at::kBFloat16) {
    using scalar_t = sycl::ext::oneapi::bfloat16;
    DISPATCH_STATE_DTYPE(scalar_t);
  } else if (core_attn_out.scalar_type() == at::kHalf) {
    using scalar_t = sycl::half;
    DISPATCH_STATE_DTYPE(scalar_t);
  } else {
    using scalar_t = float;
    DISPATCH_STATE_DTYPE(scalar_t);
  }
#undef DISPATCH_STATE_DTYPE
#undef BUCKET_DISPATCH
#undef KERNEL_LAUNCHER
}

}  // namespace gdn
