// BF16-native RMSNorm fusions for DiT blocks (Z-Image): the eager chain runs every op in BF16 with a rounding
// after each, and the fused kernels reproduce that order so they replace the chain without changing its numerics.
//   rmsnorm_scale:                          out = rms_norm(x) * scale
//   rmsnorm_tanh_gate_residual:             out = residual + tanh(gate) * rms_norm(x)
//   rmsnorm_tanh_gate_residual_rmsnorm_scale: y = residual + tanh(gate) * rms_norm(x); z = rms_norm'(y) * scale'
// with rms_norm(x) = ((x * rsqrt(mean(x^2) + eps)) * weight), each product rounded to BF16.
//
// The mean is where a fused kernel usually departs from eager: torch-xpu sums the squares in FP32 in a fixed order,
// and a different order moves a few rounded means (and so a few rstd) by one step. Rows whose hidden is a multiple of
// 256 (and at least 32 of them) therefore take RMSNormExactKernel, which reproduces that order (see its comment);
// other shapes take RMSNormScaleGateKernel, whose sum order is its own.
//
// fp32_norm=true is the same chain as eager runs it under torch.autocast (the diffusion pipelines' default): pow and
// rsqrt upcast, so the norm is FP32 end to end and rounds once to BF16 (hidden a multiple of 128; torch-xpu sums FP32
// squares 4 per work-item). It exists only as RMSNormExactKernel<Mode, true, ...>.

#include <ATen/ATen.h>
#include <c10/core/DeviceGuard.h>
#include <c10/xpu/XPUStream.h>
#include <torch/all.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <sycl/sycl.hpp>
#include <tuple>
#include <vector>

#include "SYCLHelpers.h"
#include "Utils.h"
#include "sgl_kernel_export.h"

namespace at::native::xpu {

namespace {

template <typename T>
struct KernelTag {
  using type = T;
};

using bf16 = sycl::ext::oneapi::bfloat16;

constexpr int kSubGroupSize = 16;
constexpr int kThreadsPerBlock = 256;
constexpr int kMaxHidden = 8192;

// torch-xpu's reduction of a BF16 [rows, hidden] tensor over the last dim (measured on an Xe2 (BMG) dGPU,
// torch 2.14.0+xpu by probing the summation tree): one sub-group of 32 work-items per row, work-item t reads the 8 BF16
// values [t*8, t*8+8) of every 256-element chunk. It keeps one FP32 accumulator per value, adding the chunks in order,
// then adds the 8 accumulators left to right, and the 32 work-item sums pair up as a tree: (0,1), (2,3), ... then
// (01,23), ... The mean is that sum times 1/hidden. Valid for hidden % 256 == 0 and at least kExactMinRows rows;
// below that torch-xpu picks a different reduction.
constexpr int kExactLanes = 32;
constexpr int kExactVec = 8;
constexpr int kExactChunk = kExactLanes * kExactVec;
constexpr int kExactRowsPerGroup = 8;
constexpr int kExactMinRows = 32;
// Below this many rows the one-sub-group-per-row launch leaves most of the device idle, so a row is shared by the 8
// sub-groups of a work-group instead: each reduces the whole row (the order is fixed, so it cannot be split) and then
// normalizes every 8th chunk.
constexpr int kExactSplitRowsBelow = 1024;

inline float round_bf16(float v) {
  return static_cast<float>(static_cast<bf16>(v));
}

enum class Mode { kScale, kGateResidual, kGateResidualScale };

// One work-group per row; the row stays in registers between the reductions.
template <Mode kMode, int kVecSize>
class RMSNormScaleGateKernel {
 public:
  using Vec = vec_t<bf16, kVecSize>;
  static constexpr int kMaxVecsPerThread = kMaxHidden / (kThreadsPerBlock * kVecSize);

  RMSNormScaleGateKernel(
      bf16* out,
      bf16* out_next,
      const bf16* x,
      const bf16* weight,
      const bf16* modulation,  // scale (kScale) or gate (the residual modes)
      const bf16* residual,
      const bf16* next_weight,
      const bf16* next_scale,
      uint32_t num_rows,
      uint32_t hidden,
      uint32_t rows_per_modulation,
      uint32_t next_rows_per_modulation,
      float eps)
      : out_(out),
        out_next_(out_next),
        x_(x),
        weight_(weight),
        modulation_(modulation),
        residual_(residual),
        next_weight_(next_weight),
        next_scale_(next_scale),
        num_rows_(num_rows),
        hidden_(hidden),
        rows_per_modulation_(rows_per_modulation),
        next_rows_per_modulation_(next_rows_per_modulation),
        eps_(eps) {}

  [[sycl::reqd_sub_group_size(kSubGroupSize)]] void operator()(::sycl::nd_item<1> item) const {
    const uint32_t row = static_cast<uint32_t>(item.get_group(0));
    if (row >= num_rows_) return;
    const uint32_t tid = static_cast<uint32_t>(item.get_local_id(0));
    const uint32_t num_vecs = hidden_ / kVecSize;
    const size_t row_base = static_cast<size_t>(row) * hidden_;
    const bf16* mod_row = modulation_ + static_cast<size_t>(row / rows_per_modulation_) * hidden_;

    float vals[kMaxVecsPerThread][kVecSize];
    const float rstd = row_rstd(item, x_ + row_base, tid, num_vecs, vals);

    float next_vals[kMaxVecsPerThread][kVecSize];
    float next_square_sum = 0.0f;
#pragma unroll
    for (int j = 0; j < kMaxVecsPerThread; ++j) {
      const uint32_t i = tid + static_cast<uint32_t>(j) * kThreadsPerBlock;
      if (i >= num_vecs) continue;
      const size_t col = static_cast<size_t>(i) * kVecSize;
      const Vec wv = *reinterpret_cast<const Vec*>(weight_ + col);
      const Vec mv = *reinterpret_cast<const Vec*>(mod_row + col);
      Vec rv, ov;
      if constexpr (kMode != Mode::kScale) rv = *reinterpret_cast<const Vec*>(residual_ + row_base + col);
#pragma unroll
      for (int v = 0; v < kVecSize; ++v) {
        const float norm = round_bf16(round_bf16(vals[j][v] * rstd) * static_cast<float>(wv[v]));
        float result;
        if constexpr (kMode == Mode::kScale) {
          result = round_bf16(norm * static_cast<float>(mv[v]));
        } else {
          const float gated = round_bf16(round_bf16(sycl::tanh(static_cast<float>(mv[v]))) * norm);
          result = round_bf16(static_cast<float>(rv[v]) + gated);
        }
        ov[v] = static_cast<bf16>(result);
        if constexpr (kMode == Mode::kGateResidualScale) {
          next_vals[j][v] = result;
          next_square_sum += round_bf16(result * result);
        }
      }
      *reinterpret_cast<Vec*>(out_ + row_base + col) = ov;
    }

    if constexpr (kMode == Mode::kGateResidualScale) {
      const float mean_square = round_bf16(
          ::sycl::reduce_over_group(item.get_group(), next_square_sum, ::sycl::plus<float>()) /
          static_cast<float>(hidden_));
      const float next_rstd = round_bf16(::sycl::rsqrt(round_bf16(mean_square + eps_)));
      const bf16* next_scale_row = next_scale_ + static_cast<size_t>(row / next_rows_per_modulation_) * hidden_;
#pragma unroll
      for (int j = 0; j < kMaxVecsPerThread; ++j) {
        const uint32_t i = tid + static_cast<uint32_t>(j) * kThreadsPerBlock;
        if (i >= num_vecs) continue;
        const size_t col = static_cast<size_t>(i) * kVecSize;
        const Vec wv = *reinterpret_cast<const Vec*>(next_weight_ + col);
        const Vec sv = *reinterpret_cast<const Vec*>(next_scale_row + col);
        Vec zv;
#pragma unroll
        for (int v = 0; v < kVecSize; ++v) {
          const float norm = round_bf16(round_bf16(next_vals[j][v] * next_rstd) * static_cast<float>(wv[v]));
          zv[v] = static_cast<bf16>(round_bf16(norm * static_cast<float>(sv[v])));
        }
        *reinterpret_cast<Vec*>(out_next_ + row_base + col) = zv;
      }
    }
  }

 private:
  // Loads the row into `vals` (as float) and returns rsqrt(mean(x^2) + eps), every step rounded to BF16.
  float row_rstd(
      const ::sycl::nd_item<1>& item,
      const bf16* x_row,
      uint32_t tid,
      uint32_t num_vecs,
      float (&vals)[kMaxVecsPerThread][kVecSize]) const {
    float square_sum = 0.0f;
#pragma unroll
    for (int j = 0; j < kMaxVecsPerThread; ++j) {
      const uint32_t i = tid + static_cast<uint32_t>(j) * kThreadsPerBlock;
      if (i < num_vecs) {
        const Vec xv = *reinterpret_cast<const Vec*>(x_row + static_cast<size_t>(i) * kVecSize);
#pragma unroll
        for (int v = 0; v < kVecSize; ++v) {
          const float val = static_cast<float>(xv[v]);
          vals[j][v] = val;
          square_sum += round_bf16(val * val);
        }
      }
    }
    const float mean_square = round_bf16(
        ::sycl::reduce_over_group(item.get_group(), square_sum, ::sycl::plus<float>()) / static_cast<float>(hidden_));
    return round_bf16(::sycl::rsqrt(round_bf16(mean_square + eps_)));
  }

  bf16* out_;
  bf16* out_next_;
  const bf16* x_;
  const bf16* weight_;
  const bf16* modulation_;
  const bf16* residual_;
  const bf16* next_weight_;
  const bf16* next_scale_;
  uint32_t num_rows_;
  uint32_t hidden_;
  uint32_t rows_per_modulation_;
  uint32_t next_rows_per_modulation_;
  float eps_;
};

// One sub-group per row (8 rows per work-group); the row is reduced with sub-group shuffles. The row is read again for
// the elementwise pass instead of being held in registers, so hidden up to kMaxHidden costs no extra registers, and the
// second reduction of the chained mode re-reads the `out` it just wrote (a cache hit; fusing it into the first pass
// measured no faster at the Z-Image shapes).
// kTanhTable (gate modes with 8 rows per work-group, i.e. not split_row_): tanh(gate) depends on the column only, so it
// is computed once per work-group into local memory (each sub-group a share of the chunks) instead of once per row:
// 1.4x faster at 3600 rows. It is a separate instantiation because the local memory and barrier slow the few-row
// launches down by 5-10% even when unused.
// BF16 tanh(gate) of one modulation row, 16-byte aligned for the vector accesses.
struct alignas(16) TanhTable {
  bf16 values[kMaxHidden];
};

template <Mode kMode, bool kFp32Norm, bool kTanhTable>
class RMSNormExactKernel {
  static_assert(!kTanhTable || kMode != Mode::kScale);

 public:
  // The reduction reads 16 bytes of its input dtype per work-item: 8 BF16 squares, or 4 FP32 squares.
  static constexpr int kVec = kFp32Norm ? 4 : 8;
  static constexpr int kChunk = kExactLanes * kVec;
  using Vec = vec_t<bf16, kVec>;

  RMSNormExactKernel(
      bf16* out,
      bf16* out_next,
      const bf16* x,
      const bf16* weight,
      const bf16* modulation,
      const bf16* residual,
      const bf16* next_weight,
      const bf16* next_scale,
      uint32_t num_rows,
      uint32_t hidden,
      uint32_t rows_per_modulation,
      uint32_t next_rows_per_modulation,
      float eps,
      float inv_hidden,
      bool split_row)
      : out_(out),
        out_next_(out_next),
        x_(x),
        weight_(weight),
        modulation_(modulation),
        residual_(residual),
        next_weight_(next_weight),
        next_scale_(next_scale),
        num_rows_(num_rows),
        hidden_(hidden),
        rows_per_modulation_(rows_per_modulation),
        next_rows_per_modulation_(next_rows_per_modulation),
        eps_(eps),
        inv_hidden_(inv_hidden),
        split_row_(split_row) {}

  [[sycl::reqd_sub_group_size(kExactLanes)]] void operator()(::sycl::nd_item<1> item) const {
    const auto sg = item.get_sub_group();
    const uint32_t sg_id = static_cast<uint32_t>(sg.get_group_linear_id());
    const uint32_t group = static_cast<uint32_t>(item.get_group(0));
    const uint32_t row = split_row_ ? group : group * kExactRowsPerGroup + sg_id;
    const bool active = row < num_rows_;  // the last work-group can have idle sub-groups; they still reach the barrier
    // The chunks this sub-group normalizes: all of them, or every kExactRowsPerGroup-th one starting at its own.
    const uint32_t first_chunk = split_row_ ? sg_id : 0;
    const uint32_t chunk_step = split_row_ ? kExactRowsPerGroup : 1;
    const uint32_t lane = static_cast<uint32_t>(sg.get_local_linear_id());
    const uint32_t chunks = hidden_ / kChunk;
    const size_t row_base = static_cast<size_t>(row) * hidden_;
    const size_t lane_base = static_cast<size_t>(lane) * kVec;

    // tanh(gate) once per work-group, when all 8 rows of the group use the same gate row (else each sub-group computes
    // it for its own row, as without the table).
    bf16* tanh_gate = nullptr;
    bool tanh_cached = false;
    if constexpr (kTanhTable) {
      tanh_gate = (*::sycl::ext::oneapi::group_local_memory_for_overwrite<TanhTable>(item.get_group())).values;
      const uint32_t first_row = group * kExactRowsPerGroup;
      const uint32_t last_row = ::sycl::min(first_row + kExactRowsPerGroup, num_rows_) - 1;
      tanh_cached = first_row / rows_per_modulation_ == last_row / rows_per_modulation_;
      if (tanh_cached) {
        const bf16* gate_row = modulation_ + static_cast<size_t>(first_row / rows_per_modulation_) * hidden_;
        for (uint32_t c = sg_id; c < chunks; c += kExactRowsPerGroup) {
          const size_t col = static_cast<size_t>(c) * kChunk + lane_base;
          const Vec gv = *reinterpret_cast<const Vec*>(gate_row + col);
          Vec tv;
#pragma unroll
          for (int v = 0; v < kVec; ++v)
            tv[v] = static_cast<bf16>(sycl::tanh(static_cast<float>(gv[v])));
          *reinterpret_cast<Vec*>(tanh_gate + col) = tv;
        }
      }
    }

    const float rstd = active ? rstd_of(sg, x_ + row_base + lane_base, chunks) : 0.0f;
    // Every sub-group reads all chunks, which the others filled: the work-group fence orders those local writes before
    // the reads (uniform: tanh_cached is the same for the whole work-group, and no work-item has returned).
    if constexpr (kTanhTable) {
      if (tanh_cached) ::sycl::group_barrier(item.get_group(), ::sycl::memory_scope::work_group);
    }
    if (!active) return;
    const bf16* mod_row = modulation_ + static_cast<size_t>(row / rows_per_modulation_) * hidden_;

#pragma unroll 4
    for (uint32_t c = first_chunk; c < chunks; c += chunk_step) {
      const size_t col = static_cast<size_t>(c) * kChunk + lane_base;
      const Vec xv = *reinterpret_cast<const Vec*>(x_ + row_base + col);
      const Vec wv = *reinterpret_cast<const Vec*>(weight_ + col);
      Vec mv, rv, ov, tv;  // mv: scale (kScale); rv, tv: residual and tanh(gate) (the gate modes)
      if constexpr (kMode == Mode::kScale) {
        mv = *reinterpret_cast<const Vec*>(mod_row + col);
      } else {
        rv = *reinterpret_cast<const Vec*>(residual_ + row_base + col);
        if (tanh_cached) {
          tv = *reinterpret_cast<const Vec*>(tanh_gate + col);
        } else {
          const Vec gv = *reinterpret_cast<const Vec*>(mod_row + col);
#pragma unroll
          for (int v = 0; v < kVec; ++v)
            tv[v] = static_cast<bf16>(sycl::tanh(static_cast<float>(gv[v])));
        }
      }
#pragma unroll
      for (int v = 0; v < kVec; ++v) {
        const float norm = normalize(static_cast<float>(xv[v]), rstd, static_cast<float>(wv[v]));
        float result;
        if constexpr (kMode == Mode::kScale) {
          result = round_bf16(norm * static_cast<float>(mv[v]));
        } else {
          const float gated = round_bf16(static_cast<float>(tv[v]) * norm);
          result = round_bf16(static_cast<float>(rv[v]) + gated);
        }
        ov[v] = static_cast<bf16>(result);
      }
      *reinterpret_cast<Vec*>(out_ + row_base + col) = ov;
    }

    if constexpr (kMode == Mode::kGateResidualScale) {
      // The second norm reads the whole row of `out`, which the other sub-groups of this work-group wrote. In
      // split_row_ mode the row is the group id, so all work-items of the group get here (none returned above) and the
      // barrier is uniform. Its work-group fence orders those global writes before the reads below; no other group
      // touches the row.
      if (split_row_) ::sycl::group_barrier(item.get_group(), ::sycl::memory_scope::work_group);
      const float next_rstd = rstd_of(sg, out_ + row_base + lane_base, chunks);
      const bf16* next_scale_row = next_scale_ + static_cast<size_t>(row / next_rows_per_modulation_) * hidden_;
#pragma unroll 4
      for (uint32_t c = first_chunk; c < chunks; c += chunk_step) {
        const size_t col = static_cast<size_t>(c) * kChunk + lane_base;
        const Vec yv = *reinterpret_cast<const Vec*>(out_ + row_base + col);
        const Vec wv = *reinterpret_cast<const Vec*>(next_weight_ + col);
        const Vec sv = *reinterpret_cast<const Vec*>(next_scale_row + col);
        Vec zv;
#pragma unroll
        for (int v = 0; v < kVec; ++v) {
          const float norm = normalize(static_cast<float>(yv[v]), next_rstd, static_cast<float>(wv[v]));
          zv[v] = static_cast<bf16>(round_bf16(norm * static_cast<float>(sv[v])));
        }
        *reinterpret_cast<Vec*>(out_next_ + row_base + col) = zv;
      }
    }
  }

 private:
  // x * rstd * w: BF16 steps like the BF16 eager chain, or FP32 steps with one rounding like the chain under autocast.
  static float normalize(float x, float rstd, float w) {
    if constexpr (kFp32Norm) {
      volatile float scaled = x * rstd;  // keep the two FP32 products apart, as the two eager kernels
      return round_bf16(scaled * w);
    } else {
      return round_bf16(round_bf16(x * rstd) * w);
    }
  }

  // rsqrt(mean(row^2) + eps), the sum in torch-xpu's order; BF16 chain: every step rounded to BF16; FP32 chain: none.
  // `lane_row` points at this work-item's first value of chunk 0.
  float rstd_of(const ::sycl::sub_group& sg, const bf16* lane_row, uint32_t chunks) const {
#pragma clang fp contract(off)
    float acc[kVec];
#pragma unroll
    for (int v = 0; v < kVec; ++v)
      acc[v] = 0.0f;
#pragma unroll 4
    for (uint32_t c = 0; c < chunks; ++c) {
      const Vec xv = *reinterpret_cast<const Vec*>(lane_row + static_cast<size_t>(c) * kChunk);
#pragma unroll
      for (int v = 0; v < kVec; ++v) {
        const float val = static_cast<float>(xv[v]);
        acc[v] += kFp32Norm ? val * val : round_bf16(val * val);
      }
    }
    float sum = acc[0];
#pragma unroll
    for (int v = 1; v < kVec; ++v)
      sum += acc[v];
      // Adding the lane xor-partner at distances 1, 2, 4, 8, 16 gives every lane the tree sum (an FP32 add commutes).
#pragma unroll
    for (int mask = 1; mask < kExactLanes; mask <<= 1)
      sum += ::sycl::permute_group_by_xor(sg, sum, mask);
    if constexpr (kFp32Norm) {
      // Separate roundings, as the eager mean, add and rsqrt kernels: no fused multiply-add of sum * 1/hidden + eps.
      volatile float mean_square = sum * inv_hidden_;  // volatile: keep the multiply and the add apart
      const float shifted = mean_square + eps_;
      return ::sycl::rsqrt(shifted);
    } else {
      const float mean_square = round_bf16(sum * inv_hidden_);
      return round_bf16(::sycl::rsqrt(round_bf16(mean_square + eps_)));
    }
  }

  bf16* out_;
  bf16* out_next_;
  const bf16* x_;
  const bf16* weight_;
  const bf16* modulation_;
  const bf16* residual_;
  const bf16* next_weight_;
  const bf16* next_scale_;
  uint32_t num_rows_;
  uint32_t hidden_;
  uint32_t rows_per_modulation_;
  uint32_t next_rows_per_modulation_;
  float eps_;
  float inv_hidden_;  // 1/hidden rounded once on the host: the factor torch's mean multiplies the sum by
  bool split_row_;
};

// The widest vector width that divides hidden and every operand's alignment (all operands are BF16).
int32_t select_vec_size(int64_t hidden, const std::vector<const void*>& operands) {
  int32_t vec_size = (hidden % 8 == 0) ? 8 : (hidden % 4 == 0) ? 4 : (hidden % 2 == 0) ? 2 : 1;
  while (vec_size > 1) {
    bool aligned = true;
    for (const void* p : operands) {
      if (reinterpret_cast<uintptr_t>(p) % static_cast<uintptr_t>(vec_size * sizeof(bf16)) != 0) {
        aligned = false;
        break;
      }
    }
    if (aligned) break;
    vec_size /= 2;
  }
  return vec_size;
}

struct LaunchArgs {
  void* out;
  void* out_next;
  const void* x;
  const void* weight;
  const void* modulation;
  const void* residual;
  const void* next_weight;
  const void* next_scale;
  int64_t num_rows;
  int64_t hidden;
  int64_t rows_per_modulation;
  int64_t next_rows_per_modulation;
  int32_t vec_size;
  float eps;
  bool exact;      // RMSNormExactKernel: torch-xpu's summation order
  bool fp32_norm;  // the norm in FP32 with one rounding (the eager chain under autocast), only with `exact`
};

template <Mode kMode>
void launch(::sycl::queue& queue, const LaunchArgs& a) {
  if (a.exact) {
    const bool split_row = a.num_rows < kExactSplitRowsBelow;
    const size_t groups = split_row ? static_cast<size_t>(a.num_rows)
                                    : (static_cast<size_t>(a.num_rows) + kExactRowsPerGroup - 1) / kExactRowsPerGroup;
    const auto submit = [&](auto kernel_tag) {
      using Kernel = typename decltype(kernel_tag)::type;
      sycl_kernel_submit(
          groups * (kExactLanes * kExactRowsPerGroup),
          kExactLanes * kExactRowsPerGroup,
          queue,
          Kernel(
              static_cast<bf16*>(a.out),
              static_cast<bf16*>(a.out_next),
              static_cast<const bf16*>(a.x),
              static_cast<const bf16*>(a.weight),
              static_cast<const bf16*>(a.modulation),
              static_cast<const bf16*>(a.residual),
              static_cast<const bf16*>(a.next_weight),
              static_cast<const bf16*>(a.next_scale),
              static_cast<uint32_t>(a.num_rows),
              static_cast<uint32_t>(a.hidden),
              static_cast<uint32_t>(a.rows_per_modulation),
              static_cast<uint32_t>(a.next_rows_per_modulation),
              a.eps,
              1.0f / static_cast<float>(a.hidden),
              split_row));
    };
    if constexpr (kMode != Mode::kScale) {
      if (!split_row) {
        if (a.fp32_norm) {
          submit(KernelTag<RMSNormExactKernel<kMode, true, true>>{});
        } else {
          submit(KernelTag<RMSNormExactKernel<kMode, false, true>>{});
        }
        return;
      }
    }
    if (a.fp32_norm) {
      submit(KernelTag<RMSNormExactKernel<kMode, true, false>>{});
    } else {
      submit(KernelTag<RMSNormExactKernel<kMode, false, false>>{});
    }
    return;
  }
  DISPATCH_ALIGNED_VEC_SIZE(max_vec_size<bf16>(), a.vec_size, [&] {
    sycl_kernel_submit(
        static_cast<size_t>(a.num_rows) * kThreadsPerBlock,
        kThreadsPerBlock,
        queue,
        RMSNormScaleGateKernel<kMode, VEC_SIZE>(
            static_cast<bf16*>(a.out),
            static_cast<bf16*>(a.out_next),
            static_cast<const bf16*>(a.x),
            static_cast<const bf16*>(a.weight),
            static_cast<const bf16*>(a.modulation),
            static_cast<const bf16*>(a.residual),
            static_cast<const bf16*>(a.next_weight),
            static_cast<const bf16*>(a.next_scale),
            static_cast<uint32_t>(a.num_rows),
            static_cast<uint32_t>(a.hidden),
            static_cast<uint32_t>(a.rows_per_modulation),
            static_cast<uint32_t>(a.next_rows_per_modulation),
            a.eps));
  });
}

// x is [..., hidden]; the modulation (scale or gate) is [..., hidden] that broadcasts over x's leading dims as in
// PyTorch (right-aligned), restricted to what a row index can express: after left-padding with 1s to x's rank, a prefix
// of the leading dims equals x's and the rest are 1 ([batch, 1, hidden] for x [batch, seq, hidden]). Row r of x then
// uses modulation row r / rows_per_modulation. Layouts like [1, seq, hidden] (broadcast over batch) are rejected, not
// mis-indexed. An empty x takes any broadcastable modulation (the launch is skipped).
int64_t rows_per_modulation(const torch::Tensor& x, const torch::Tensor& modulation, const char* op, const char* name) {
  CHECK_INPUT(modulation);
  CHECK_DTYPE(at::kBFloat16, modulation);
  const int64_t hidden = x.size(-1);
  TORCH_CHECK(
      modulation.dim() >= 1 && modulation.dim() <= x.dim() && modulation.size(-1) == hidden,
      op,
      ": ",
      name,
      " must end in hidden (",
      hidden,
      ") and have at most x's rank, got ",
      modulation.sizes(),
      " for x ",
      x.sizes());
  const int64_t pad = x.dim() - modulation.dim();
  int64_t rows = 1;
  bool broadcast = false;  // from the first leading dim where the modulation has size 1 and x does not
  for (int64_t d = 0; d + 1 < x.dim(); ++d) {
    const int64_t m = d < pad ? 1 : modulation.size(d - pad);
    TORCH_CHECK(
        broadcast ? m == 1 : (m == x.size(d) || m == 1),
        op,
        ": ",
        name,
        " ",
        modulation.sizes(),
        " must match x ",
        x.sizes(),
        " on leading dims and then be 1 (like [batch, 1, hidden]); other broadcast layouts are not supported");
    if (broadcast || m != x.size(d)) {
      broadcast = true;
      rows *= x.size(d);
    }
  }
  return rows;
}

void check_row_operand(
    const torch::Tensor& x, const torch::Tensor& weight, double eps, bool fp32_norm, const char* op) {
  CHECK_INPUT(x);
  CHECK_DTYPE(at::kBFloat16, x);
  TORCH_CHECK(x.dim() >= 2, op, ": x must have at least 2 dims, got ", x.sizes());
  const int64_t hidden = x.size(-1);
  TORCH_CHECK(hidden > 0 && hidden <= kMaxHidden, op, ": hidden must be in [1, ", kMaxHidden, "], got ", hidden);
  // The kernels index rows with 32-bit work-group ids; element offsets are 64-bit.
  TORCH_CHECK(
      x.numel() / hidden <= std::numeric_limits<int32_t>::max(),
      op,
      ": x has too many rows (",
      x.numel() / hidden,
      "), at most ",
      std::numeric_limits<int32_t>::max());
  // Checked here, not with the launch, so that an empty x is validated like any other.
  TORCH_CHECK(
      !fp32_norm || hidden % (kExactLanes * 4) == 0,
      op,
      ": fp32_norm needs hidden to be a multiple of ",
      kExactLanes * 4,
      ", got ",
      hidden);
  CHECK_INPUT(weight);
  CHECK_DTYPE(at::kBFloat16, weight);
  TORCH_CHECK(weight.numel() == hidden && weight.dim() == 1, op, ": weight must be [hidden], got ", weight.sizes());
  TORCH_CHECK(weight.device() == x.device(), op, ": weight must be on the device of x");
  TORCH_CHECK(std::isfinite(eps) && eps > 0.0, op, ": eps must be positive and finite, got ", eps);
}

// RMSNormExactKernel needs aligned operands, hidden a multiple of the reduction chunk (256 BF16 values, or 128 for the
// FP32 chain), and enough rows for torch-xpu to use the reduction it reproduces. The FP32 chain has no other
// implementation, so its alignment is checked instead of falling back (its hidden is checked at the op entry).
bool use_exact_order(
    int64_t rows, int64_t hidden, const std::vector<const void*>& operands, bool fp32_norm, const char* op) {
  const int64_t vec = fp32_norm ? 4 : kExactVec;
  const bool shape_ok = hidden % (kExactLanes * vec) == 0 && (fp32_norm || rows >= kExactMinRows);
  bool aligned = true;
  for (const void* p : operands) {
    aligned = aligned && reinterpret_cast<uintptr_t>(p) % (vec * sizeof(bf16)) == 0;
  }
  if (fp32_norm) {
    TORCH_CHECK(aligned, op, ": fp32_norm needs every operand ", vec * sizeof(bf16), "-byte aligned");
  }
  return shape_ok && aligned;
}

LaunchArgs make_args(
    const torch::Tensor& x,
    const torch::Tensor& weight,
    const torch::Tensor& modulation,
    int64_t modulation_stride,
    const void* residual,
    void* out,
    void* out_next,
    const void* next_weight,
    const void* next_scale,
    int64_t next_stride,
    double eps,
    bool fp32_norm,
    const char* op) {
  std::vector<const void*> operands = {x.data_ptr(), weight.data_ptr(), modulation.data_ptr(), out};
  if (residual) operands.push_back(residual);
  if (out_next) operands.push_back(out_next);
  if (next_weight) operands.push_back(next_weight);
  if (next_scale) operands.push_back(next_scale);
  const int64_t hidden = x.size(-1);
  return {
      out,
      out_next,
      x.data_ptr(),
      weight.data_ptr(),
      modulation.data_ptr(),
      residual,
      next_weight,
      next_scale,
      x.numel() / hidden,
      hidden,
      modulation_stride,
      next_stride,
      select_vec_size(hidden, operands),
      static_cast<float>(eps),
      use_exact_order(x.numel() / hidden, hidden, operands, fp32_norm, op),
      fp32_norm};
}

}  // namespace

SGL_KERNEL_EXPORT torch::Tensor rmsnorm_scale(
    const torch::Tensor& x, const torch::Tensor& weight, const torch::Tensor& scale, double eps, bool fp32_norm) {
  check_row_operand(x, weight, eps, fp32_norm, "rmsnorm_scale");
  TORCH_CHECK(scale.device() == x.device(), "rmsnorm_scale: scale must be on the device of x");
  const int64_t stride = rows_per_modulation(x, scale, "rmsnorm_scale", "scale");
  c10::DeviceGuard guard(x.device());
  torch::Tensor out = at::empty_like(x);
  if (x.numel() == 0) return out;
  const LaunchArgs args = make_args(
      x, weight, scale, stride, nullptr, out.data_ptr(), nullptr, nullptr, nullptr, 1, eps, fp32_norm, "rmsnorm_scale");
  launch<Mode::kScale>(at::xpu::getCurrentXPUStream().queue(), args);
  return out;
}

SGL_KERNEL_EXPORT torch::Tensor rmsnorm_tanh_gate_residual(
    const torch::Tensor& x,
    const torch::Tensor& gate,
    const torch::Tensor& residual,
    const torch::Tensor& weight,
    double eps,
    bool fp32_norm) {
  check_row_operand(x, weight, eps, fp32_norm, "rmsnorm_tanh_gate_residual");
  CHECK_INPUT(residual);
  CHECK_DTYPE(at::kBFloat16, residual);
  CHECK_SAME_SHAPE(residual, x);
  TORCH_CHECK(
      gate.device() == x.device() && residual.device() == x.device(),
      "rmsnorm_tanh_gate_residual: gate and residual must be on the device of x");
  const int64_t stride = rows_per_modulation(x, gate, "rmsnorm_tanh_gate_residual", "gate");
  c10::DeviceGuard guard(x.device());
  torch::Tensor out = at::empty_like(x);
  if (x.numel() == 0) return out;
  const LaunchArgs args = make_args(
      x,
      weight,
      gate,
      stride,
      residual.data_ptr(),
      out.data_ptr(),
      nullptr,
      nullptr,
      nullptr,
      1,
      eps,
      fp32_norm,
      "rmsnorm_tanh_gate_residual");
  launch<Mode::kGateResidual>(at::xpu::getCurrentXPUStream().queue(), args);
  return out;
}

SGL_KERNEL_EXPORT std::tuple<torch::Tensor, torch::Tensor> rmsnorm_tanh_gate_residual_rmsnorm_scale(
    const torch::Tensor& x,
    const torch::Tensor& gate,
    const torch::Tensor& residual,
    const torch::Tensor& weight,
    const torch::Tensor& next_weight,
    const torch::Tensor& next_scale,
    double eps,
    bool fp32_norm) {
  check_row_operand(x, weight, eps, fp32_norm, "rmsnorm_tanh_gate_residual_rmsnorm_scale");
  CHECK_INPUT(residual);
  CHECK_DTYPE(at::kBFloat16, residual);
  CHECK_SAME_SHAPE(residual, x);
  CHECK_INPUT(next_weight);
  CHECK_DTYPE(at::kBFloat16, next_weight);
  TORCH_CHECK(
      next_weight.numel() == x.size(-1) && next_weight.dim() == 1,
      "rmsnorm_tanh_gate_residual_rmsnorm_scale: next_weight must be [hidden], got ",
      next_weight.sizes());
  for (const torch::Tensor* t : {&gate, &residual, &next_weight, &next_scale}) {
    TORCH_CHECK(
        t->device() == x.device(), "rmsnorm_tanh_gate_residual_rmsnorm_scale: all operands must be on the device of x");
  }
  const int64_t stride = rows_per_modulation(x, gate, "rmsnorm_tanh_gate_residual_rmsnorm_scale", "gate");
  const int64_t next_stride =
      rows_per_modulation(x, next_scale, "rmsnorm_tanh_gate_residual_rmsnorm_scale", "next_scale");
  c10::DeviceGuard guard(x.device());
  torch::Tensor out = at::empty_like(x);
  torch::Tensor out_next = at::empty_like(x);
  if (x.numel() == 0) return {out, out_next};
  const LaunchArgs args = make_args(
      x,
      weight,
      gate,
      stride,
      residual.data_ptr(),
      out.data_ptr(),
      out_next.data_ptr(),
      next_weight.data_ptr(),
      next_scale.data_ptr(),
      next_stride,
      eps,
      fp32_norm,
      "rmsnorm_tanh_gate_residual_rmsnorm_scale");
  launch<Mode::kGateResidualScale>(at::xpu::getCurrentXPUStream().queue(), args);
  return {out, out_next};
}

}  // namespace at::native::xpu
