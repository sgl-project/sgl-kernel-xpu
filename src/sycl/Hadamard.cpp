#include <ATen/ATen.h>
#include <c10/core/DeviceGuard.h>
#include <c10/xpu/XPUStream.h>
#include <torch/all.h>

#include <algorithm>
#include <cstdint>
#include <sycl/sycl.hpp>
#include <type_traits>

#include "Device.h"
#include "SGLKernelPerf.h"
#include "SYCLHelpers.h"
#include "Utils.h"
#include "VecUtils.h"
#include "sgl_kernel/aligned_vec.h"
#include "sgl_kernel_export.h"

namespace at::native::xpu {

namespace {

constexpr int kMinLogN = 3;
constexpr int kSubGroupSize = 32;
constexpr int kSlmWGThreads = 256;

constexpr int hadamard_ceil_log2(int val) {
  int log = 0;
  int p = 1;
  while (p < val) {
    p <<= 1;
    ++log;
  }
  return log;
}

constexpr int kLogSubGroupSize = hadamard_ceil_log2(kSubGroupSize);

template <int K>
inline void fwht_inplace(float* v) {
#pragma unroll
  for (int h = 1; h < K; h <<= 1) {
#pragma unroll
    for (int i = 0; i < K; i += 2 * h) {
#pragma unroll
      for (int j = 0; j < h; ++j) {
        const float a = v[i + j];
        const float b = v[i + j + h];
        v[i + j] = a + b;
        v[i + j + h] = a - b;
      }
    }
  }
}

template <int kElemsPerLane, int... Stages>
inline void xor_fwht_stages_impl(
    sycl::sub_group sg, int lane_id, int log_lanes_per_row, float* vals, std::integer_sequence<int, Stages...>) {
  (
      [&] {
        if (Stages < log_lanes_per_row) {
          constexpr int kMask = 1 << Stages;
          const bool upper = (lane_id & kMask) != 0;
#pragma unroll
          for (int i = 0; i < kElemsPerLane; ++i) {
            const float other = sycl::permute_group_by_xor(sg, vals[i], kMask);
            vals[i] = upper ? (other - vals[i]) : (vals[i] + other);
          }
        }
      }(),
      ...);
}

template <int kElemsPerLane, int kMaxStages>
inline void xor_fwht_stages(sycl::sub_group sg, int lane_id, int log_lanes_per_row, float* vals) {
  xor_fwht_stages_impl<kElemsPerLane>(
      sg, lane_id, log_lanes_per_row, vals, std::make_integer_sequence<int, kMaxStages>{});
}

template <typename T, int kElems>
inline void load_vec_16b(const T* ptr, int64_t col_base, float* dst) {
  constexpr int kVec = max_vec_size<T>();
  static_assert(kElems % kVec == 0, "kElems must be a multiple of 16B vector width");
  constexpr int kNV = kElems / kVec;
#pragma unroll
  for (int v = 0; v < kNV; ++v) {
    const auto vec = *reinterpret_cast<const aligned_vec<T, kVec>*>(ptr + col_base + v * kVec);
#pragma unroll
    for (int i = 0; i < kVec; ++i) {
      dst[v * kVec + i] = static_cast<float>(vec[i]);
    }
  }
}

template <typename T, int kElems>
inline void store_vec_16b(T* ptr, int64_t col_base, const float* src, float scale) {
  constexpr int kVec = max_vec_size<T>();
  static_assert(kElems % kVec == 0, "kElems must be a multiple of 16B vector width");
  constexpr int kNV = kElems / kVec;
#pragma unroll
  for (int v = 0; v < kNV; ++v) {
    aligned_vec<T, kVec> vec;
#pragma unroll
    for (int i = 0; i < kVec; ++i) {
      vec[i] = static_cast<T>(src[v * kVec + i] * scale);
    }
    *reinterpret_cast<aligned_vec<T, kVec>*>(ptr + col_base + v * kVec) = vec;
  }
}

template <typename T, int kElems>
inline void load_vec_or_tail(const T* ptr, int64_t col_base, int64_t valid_cols, bool aligned_16b, float* dst) {
  if (aligned_16b && col_base + kElems <= valid_cols) {
    load_vec_16b<T, kElems>(ptr, col_base, dst);
  } else {
    // Cold unaligned/tail path: keep rolled to avoid inflating every subgroup kernel's AOT binary.
#pragma unroll 1
    for (int i = 0; i < kElems; ++i) {
      const int64_t col = col_base + i;
      dst[i] = (col < valid_cols) ? static_cast<float>(ptr[col]) : 0.0f;
    }
  }
}

template <typename T, int kElems>
inline void
store_vec_or_tail(T* ptr, int64_t col_base, int64_t valid_cols, bool aligned_16b, const float* src, float scale) {
  if (aligned_16b && col_base + kElems <= valid_cols) {
    store_vec_16b<T, kElems>(ptr, col_base, src, scale);
  } else {
    // Cold unaligned/tail path: keep rolled to avoid inflating every subgroup kernel's AOT binary.
#pragma unroll 1
    for (int i = 0; i < kElems; ++i) {
      const int64_t col = col_base + i;
      if (col < valid_cols) {
        ptr[col] = static_cast<T>(src[i] * scale);
      }
    }
  }
}

// Register-only sub-group FWHT (0 SLM, 0 workgroup barriers).
// Handles N <= 512 directly, as well as Pass 1 (512-pt row chunks -> float32 workspace)
// for 2-pass large-N transforms via `log_chunks_per_batch`.
template <typename InT, typename OutT, int kElemsPerLane>
struct HadamardSubGroupKernel {
  const InT* x;
  OutT* out;
  int64_t x_batch_stride;
  int64_t out_batch_stride;
  int64_t total_rows;
  int64_t dim_og;
  int log_chunks_per_batch;
  int log_lanes_per_row;
  int lanes_per_row;
  int rows_per_sg;
  int sgs_per_wg;
  float scale;
  bool in_aligned;
  bool out_aligned;

  [[sycl::reqd_sub_group_size(kSubGroupSize)]] void operator()(sycl::nd_item<1> item) const {
    const auto sg = item.get_sub_group();
    const int sg_id = static_cast<int>(sg.get_group_linear_id());
    const int lane_id = static_cast<int>(sg.get_local_linear_id());

    const int64_t sg_global_id = static_cast<int64_t>(item.get_group(0)) * sgs_per_wg + sg_id;
    const int row_in_sg = lane_id >> log_lanes_per_row;
    const int lane_in_row = lane_id & (lanes_per_row - 1);
    const int64_t row_id = sg_global_id * rows_per_sg + row_in_sg;
    const bool active = row_id < total_rows;

    const int64_t batch_id = row_id >> log_chunks_per_batch;
    const int64_t chunk_id = row_id & ((int64_t{1} << log_chunks_per_batch) - 1);
    const int64_t chunk_col_offset = chunk_id * (lanes_per_row * kElemsPerLane);
    const int64_t local_col = static_cast<int64_t>(lane_in_row) * kElemsPerLane;

    const InT* xp = nullptr;
    OutT* op = nullptr;
    int64_t valid_cols = 0;
    int64_t out_valid_cols = 0;

    float vals[kElemsPerLane];
    if (active) {
      xp = x + batch_id * x_batch_stride + chunk_col_offset;
      valid_cols = std::max<int64_t>(0, dim_og - chunk_col_offset);
      load_vec_or_tail<InT, kElemsPerLane>(xp, local_col, valid_cols, in_aligned, vals);
    } else {
#pragma unroll
      for (int i = 0; i < kElemsPerLane; ++i) {
        vals[i] = 0.0f;
      }
    }

    fwht_inplace<kElemsPerLane>(vals);
    xor_fwht_stages<kElemsPerLane, kLogSubGroupSize>(sg, lane_id, log_lanes_per_row, vals);

    if (active) {
      op = out + batch_id * out_batch_stride + chunk_col_offset;
      out_valid_cols = (log_chunks_per_batch > 0) ? (lanes_per_row * kElemsPerLane) : dim_og;
      store_vec_or_tail<OutT, kElemsPerLane>(op, local_col, out_valid_cols, out_aligned, vals, scale);
    }
  }
};

// Swizzle intra-SG index to avoid 32-way SLM bank conflicts on both stride-kElemsPerThread
// writes (across 32 lanes) and unit-stride reads (across 32 consecutive threads).
template <int kElemsPerThread>
inline int slm_swizzle(int idx) {
  static_assert(kElemsPerThread <= kSubGroupSize, "kElemsPerThread must be <= kSubGroupSize for bijection");
  return idx ^ ((idx >> 5) & (kElemsPerThread - 1));
}

// Factorized 1-pass SLM kernel for exact power-of-2 16B-aligned rows (N in {1024, 2048, 4096, 8192}):
// Each of the kNumSGs (= kWGThreads / 32) SG=32 sub-groups processes kChunksPerSG sequential tiles of
// kTileElems*32 (keeping live registers <= 16 floats/thread), then a bank-conflict-free radix-kNumBlocks
// SLM pass across the blocks (2 barriers total).
template <typename T, int kN, int kWGThreads = kSlmWGThreads, int kChunksPerSG = 1>
struct HadamardSlmKernel : public __SYCL_KER_CONFIG_CONVENTION__ {
  static constexpr int kNumSGs = kWGThreads / kSubGroupSize;
  static constexpr int kNumBlocks = kNumSGs * kChunksPerSG;
  static constexpr int kSubRow = kN / kNumBlocks;
  static constexpr int kTileElems = kSubRow / kSubGroupSize;
  static constexpr int kRounds = kSubRow / kWGThreads;

  static_assert(kWGThreads % kSubGroupSize == 0, "kWGThreads must be a multiple of sub-group size");
  static_assert(kN % kNumBlocks == 0, "kN must be divisible by kNumBlocks");
  static_assert(kSubRow % kSubGroupSize == 0, "kSubRow must be divisible by sub-group size");
  static_assert(kSubRow % kWGThreads == 0, "kSubRow must be divisible by kWGThreads");
  static_assert((kTileElems & (kTileElems - 1)) == 0 && kTileElems > 0, "kTileElems must be a power of two");
  static_assert(kTileElems <= kSubGroupSize, "kTileElems must be <= kSubGroupSize for slm_swizzle bijection");
  static_assert((kNumBlocks & (kNumBlocks - 1)) == 0 && kNumBlocks > 0, "kNumBlocks must be a power of two");
  static_assert(kTileElems % max_vec_size<T>() == 0, "kTileElems must be a multiple of 16B vector width");

  const T* x;
  T* out;
  int64_t x_batch_stride;
  int64_t out_batch_stride;
  float scale;
  sycl::local_accessor<float, 1> slm;

  HadamardSlmKernel(const T* x_, T* out_, int64_t x_stride_, int64_t out_stride_, float scale_)
      : x(x_), out(out_), x_batch_stride(x_stride_), out_batch_stride(out_stride_), scale(scale_), slm() {}

  void sycl_ker_config_convention(sycl::handler& cgh) {
    slm = sycl::local_accessor<float, 1>(sycl::range<1>(kN), cgh);
  }

  [[sycl::reqd_sub_group_size(kSubGroupSize)]] void operator()(sycl::nd_item<1> item) const {
    const int64_t batch_id = static_cast<int64_t>(item.get_group(0));
    const auto sg = item.get_sub_group();
    const int sg_id = static_cast<int>(sg.get_group_linear_id());
    const int lane_id = static_cast<int>(sg.get_local_linear_id());
    const int tid = sg_id * kSubGroupSize + lane_id;

    float* smem = slm.template get_multi_ptr<sycl::access::decorated::no>().get();
    const T* xp = x + batch_id * x_batch_stride;
    T* op = out + batch_id * out_batch_stride;

    const int local_base = lane_id * kTileElems;

    for (int c = 0; c < kChunksPerSG; ++c) {
      const int block_id = c * kNumSGs + sg_id;
      const int global_base = block_id * kSubRow + local_base;

      float vals[kTileElems];
      load_vec_16b<T, kTileElems>(xp, global_base, vals);

      fwht_inplace<kTileElems>(vals);
      xor_fwht_stages<kTileElems, kLogSubGroupSize>(sg, lane_id, kLogSubGroupSize, vals);

      float* blk_smem = smem + block_id * kSubRow;
#pragma unroll
      for (int i = 0; i < kTileElems; ++i) {
        blk_smem[slm_swizzle<kTileElems>(local_base + i)] = vals[i];
      }
    }
    sycl::group_barrier(item.get_group());

    for (int r = 0; r < kRounds; ++r) {
      const int g = r * kWGThreads + tid;
      const int swz_g = slm_swizzle<kTileElems>(g);
      float col_vals[kNumBlocks];
#pragma unroll
      for (int b = 0; b < kNumBlocks; ++b) {
        col_vals[b] = smem[b * kSubRow + swz_g];
      }
      fwht_inplace<kNumBlocks>(col_vals);
#pragma unroll
      for (int b = 0; b < kNumBlocks; ++b) {
        smem[b * kSubRow + swz_g] = col_vals[b];
      }
    }
    sycl::group_barrier(item.get_group());

    for (int c = 0; c < kChunksPerSG; ++c) {
      const int block_id = c * kNumSGs + sg_id;
      const int global_base = block_id * kSubRow + local_base;
      float* blk_smem = smem + block_id * kSubRow;
      float vals[kTileElems];
#pragma unroll
      for (int i = 0; i < kTileElems; ++i) {
        vals[i] = blk_smem[slm_swizzle<kTileElems>(local_base + i)];
      }
      store_vec_16b<T, kTileElems>(op, global_base, vals, scale);
    }
  }
};

// Generic SLM fallback for non-power-of-2 or unaligned rows with N in [1024, 8192].
template <typename T>
struct HadamardSlmFallbackKernel : public __SYCL_KER_CONFIG_CONVENTION__ {
  static constexpr int kWGThreads = kSlmWGThreads;

  const T* x;
  T* out;
  int64_t x_batch_stride;
  int64_t out_batch_stride;
  int64_t dim_og;
  int padded_dim;
  int log_N;
  float scale;
  sycl::local_accessor<float, 1> slm;

  HadamardSlmFallbackKernel(
      const T* x_,
      T* out_,
      int64_t x_stride_,
      int64_t out_stride_,
      int64_t dim_og_,
      int padded_dim_,
      int log_N_,
      float scale_)
      : x(x_),
        out(out_),
        x_batch_stride(x_stride_),
        out_batch_stride(out_stride_),
        dim_og(dim_og_),
        padded_dim(padded_dim_),
        log_N(log_N_),
        scale(scale_),
        slm() {}

  void sycl_ker_config_convention(sycl::handler& cgh) {
    slm = sycl::local_accessor<float, 1>(sycl::range<1>(padded_dim), cgh);
  }

  void operator()(sycl::nd_item<1> item) const {
    const int64_t batch_id = static_cast<int64_t>(item.get_group(0));
    const int tid = static_cast<int>(item.get_local_id(0));
    float* smem = slm.template get_multi_ptr<sycl::access::decorated::no>().get();

    const T* xp = x + batch_id * x_batch_stride;
    T* op = out + batch_id * out_batch_stride;

    // Cold fallback operating directly on SLM with runtime log_N/padded_dim (no register-array indexing
    // to promote); keep loops rolled to prevent partial unrolling from bloating AOT .so size and GRF usage.
#pragma unroll 1
    for (int i = tid; i < padded_dim; i += kWGThreads) {
      smem[i] = (i < dim_og) ? static_cast<float>(xp[i]) : 0.0f;
    }
    sycl::group_barrier(item.get_group());

#pragma unroll 1
    for (int s = 0; s < log_N; ++s) {
      const int h = 1 << s;
      const int mask_lo = h - 1;
#pragma unroll 1
      for (int k = tid; k < padded_dim / 2; k += kWGThreads) {
        const int i = ((k & ~mask_lo) << 1) | (k & mask_lo);
        const int j = i | h;
        const float a = smem[i];
        const float b = smem[j];
        smem[i] = a + b;
        smem[j] = a - b;
      }
      sycl::group_barrier(item.get_group());
    }

#pragma unroll 1
    for (int i = tid; i < dim_og; i += kWGThreads) {
      op[i] = static_cast<T>(smem[i] * scale);
    }
  }
};

// Pass 2 of 2-pass FWHT for N = kRows * 512 (kRows in {32, 64}).
// Each WG (256 threads = 8 SGs) processes a [kRows, 32] tile with 8 threads per column:
// only kRows/8 floats live in registers (4 or 8), 0 SLM bank conflicts, 2 barriers.
template <typename OutT, int kRows>
struct HadamardCol2PassKernel : public __SYCL_KER_CONFIG_CONVENTION__ {
  static constexpr int kPass1Width = 512;
  static constexpr int kTileCols = 32;
  static constexpr int kTilesPerBatch = kPass1Width / kTileCols;  // 16
  static constexpr int kThreadsPerCol = 8;
  static constexpr int kLogThreadsPerCol = hadamard_ceil_log2(kThreadsPerCol);
  static constexpr int kElemsPerThread = kRows / kThreadsPerCol;  // 4 or 8
  static constexpr int kSlmRowStride = kRows + 1;                 // odd -> bank-conflict-free
  static constexpr int kSlmFloats = kTileCols * kSlmRowStride;

  static_assert(kRows % kThreadsPerCol == 0, "kRows must be a multiple of kThreadsPerCol");
  static_assert(
      (kElemsPerThread & (kElemsPerThread - 1)) == 0 && kElemsPerThread > 0, "kElemsPerThread must be a power of two");

  const float* ws;
  OutT* out;
  int64_t out_batch_stride;
  int64_t dim_og;
  float scale;
  sycl::local_accessor<float, 1> slm;

  HadamardCol2PassKernel(const float* ws_, OutT* out_, int64_t out_stride_, int64_t dim_og_, float scale_)
      : ws(ws_), out(out_), out_batch_stride(out_stride_), dim_og(dim_og_), scale(scale_), slm() {}

  void sycl_ker_config_convention(sycl::handler& cgh) {
    slm = sycl::local_accessor<float, 1>(sycl::range<1>(kSlmFloats), cgh);
  }

  [[sycl::reqd_sub_group_size(kSubGroupSize)]] void operator()(sycl::nd_item<1> item) const {
    const int64_t wg_id = static_cast<int64_t>(item.get_group(0));
    const int64_t batch_id = wg_id / kTilesPerBatch;
    const int tile_id = static_cast<int>(wg_id - batch_id * kTilesPerBatch);

    const auto sg = item.get_sub_group();
    const int sg_id = static_cast<int>(sg.get_group_linear_id());
    const int lane_id = static_cast<int>(sg.get_local_linear_id());
    const int tid = sg_id * kSubGroupSize + lane_id;

    float* smem = slm.template get_multi_ptr<sycl::access::decorated::no>().get();
    const int global_col = tile_id * kTileCols + lane_id;
    const float* ws_base = ws + batch_id * (static_cast<int64_t>(kRows) * kPass1Width) + global_col;

#pragma unroll
    for (int i = 0; i < kElemsPerThread; ++i) {
      const int r = sg_id * kElemsPerThread + i;
      smem[lane_id * kSlmRowStride + r] = ws_base[static_cast<int64_t>(r) * kPass1Width];
    }
    sycl::group_barrier(item.get_group());

    const int my_col = tid >> 3;
    const int my_r_grp = tid & 7;
    const int r_base = my_r_grp * kElemsPerThread;
    float* col_smem = smem + my_col * kSlmRowStride + r_base;

    float vals[kElemsPerThread];
#pragma unroll
    for (int i = 0; i < kElemsPerThread; ++i) {
      vals[i] = col_smem[i];
    }

    fwht_inplace<kElemsPerThread>(vals);
    xor_fwht_stages<kElemsPerThread, kLogThreadsPerCol>(sg, my_r_grp, kLogThreadsPerCol, vals);

#pragma unroll
    for (int i = 0; i < kElemsPerThread; ++i) {
      col_smem[i] = vals[i];
    }
    sycl::group_barrier(item.get_group());

    OutT* op = out + batch_id * out_batch_stride;
#pragma unroll
    for (int i = 0; i < kElemsPerThread; ++i) {
      const int r = sg_id * kElemsPerThread + i;
      const int64_t out_col = static_cast<int64_t>(r) * kPass1Width + global_col;
      if (out_col < dim_og) {
        op[out_col] = static_cast<OutT>(smem[lane_id * kSlmRowStride + r] * scale);
      }
    }
  }
};

template <typename InT, typename OutT, int kElemsPerLane>
inline void launch_subgroup_kernel(
    sycl::queue& q,
    const InT* x,
    OutT* out,
    int64_t x_batch_stride,
    int64_t out_batch_stride,
    int64_t batch,
    int64_t dim_og,
    int log_chunks_per_batch,
    int row_size,
    float scale,
    bool in_aligned,
    bool out_aligned) {
  const int64_t total_rows = batch << log_chunks_per_batch;
  TORCH_INTERNAL_ASSERT(
      row_size % kElemsPerLane == 0,
      "row_size (",
      row_size,
      ") must be divisible by kElemsPerLane (",
      kElemsPerLane,
      ")");
  const int lanes_per_row = row_size / kElemsPerLane;
  TORCH_INTERNAL_ASSERT(
      lanes_per_row >= 1 && lanes_per_row <= kSubGroupSize && (lanes_per_row & (lanes_per_row - 1)) == 0,
      "lanes_per_row must be a power of two in [1, ",
      kSubGroupSize,
      "], got ",
      lanes_per_row);
  const int log_lanes_per_row = hadamard_ceil_log2(lanes_per_row);
  const int rows_per_sg = kSubGroupSize / lanes_per_row;
  const int64_t total_sgs = (total_rows + rows_per_sg - 1) / rows_per_sg;

  // Spread small grids across Xe-cores with 1 SG/WG; pack 8 SGs/WG once saturated.
  const int64_t subslice_count = get_device_info().gpu_subslice_count;
  const int sgs_per_wg = (total_sgs < subslice_count * 2) ? 1 : 8;
  const int64_t num_wgs = (total_sgs + sgs_per_wg - 1) / sgs_per_wg;
  const int wg_threads = sgs_per_wg * kSubGroupSize;

  HadamardSubGroupKernel<InT, OutT, kElemsPerLane> ker{
      x,
      out,
      x_batch_stride,
      out_batch_stride,
      total_rows,
      dim_og,
      log_chunks_per_batch,
      log_lanes_per_row,
      lanes_per_row,
      rows_per_sg,
      sgs_per_wg,
      scale,
      in_aligned,
      out_aligned};
  sycl_kernel_submit(num_wgs * wg_threads, static_cast<int64_t>(wg_threads), q, ker);
}

template <typename T, int kN, int kWGThreads = kSlmWGThreads, int kChunksPerSG = 1>
inline void launch_slm_kernel(
    sycl::queue& q, const T* x, T* out, int64_t x_batch_stride, int64_t out_batch_stride, int64_t batch, float scale) {
  HadamardSlmKernel<T, kN, kWGThreads, kChunksPerSG> ker(x, out, x_batch_stride, out_batch_stride, scale);
  sycl_kernel_submit(batch * kWGThreads, static_cast<int64_t>(kWGThreads), q, ker);
}

template <typename OutT, int kRows>
inline void launch_2pass_col_kernel(
    sycl::queue& q, const float* ws, OutT* out, int64_t out_batch_stride, int64_t batch, int64_t dim_og, float scale) {
  constexpr int kTilesPerBatch = HadamardCol2PassKernel<OutT, kRows>::kTilesPerBatch;
  const int64_t total_wgs = batch * kTilesPerBatch;
  HadamardCol2PassKernel<OutT, kRows> ker(ws, out, out_batch_stride, dim_og, scale);
  sycl_kernel_submit(total_wgs * kSlmWGThreads, static_cast<int64_t>(kSlmWGThreads), q, ker);
}

constexpr int64_t kMax2PassWsFloats = 16LL * 1024 * 1024;  // 64 MiB fp32 workspace cap

template <typename T, int kRows, int kLogChunks>
inline void launch_2pass_chunked(
    sycl::queue& q,
    const T* x,
    T* out,
    int64_t x_batch_stride,
    int64_t out_batch_stride,
    int64_t batch,
    int64_t dim_og,
    float scale,
    bool in_aligned,
    const c10::TensorOptions& ws_opts) {
  constexpr int64_t kPaddedDim = int64_t{kRows} * 512;
  const int64_t max_chunk = std::max<int64_t>(1, kMax2PassWsFloats / kPaddedDim);
  const int64_t ws_rows = std::min(batch, max_chunk);
  at::Tensor ws = at::empty({ws_rows, kPaddedDim}, ws_opts);
  float* ws_ptr = ws.data_ptr<float>();

  // Pass 1 -> Pass 2 (RAW) and chunk i Pass 2 -> chunk i+1 Pass 1 (WAR) share `ws`
  // via PyTorch XPU's in-order stream queue (`get_current_queue()`).
  for (int64_t b0 = 0; b0 < batch; b0 += ws_rows) {
    const int64_t cur_batch = std::min(ws_rows, batch - b0);
    launch_subgroup_kernel<T, float, 16>(
        q,
        x + b0 * x_batch_stride,
        ws_ptr,
        x_batch_stride,
        kPaddedDim,
        cur_batch,
        dim_og,
        kLogChunks,
        512,
        1.0f,
        in_aligned,
        true);
    launch_2pass_col_kernel<T, kRows>(
        q, ws_ptr, out + b0 * out_batch_stride, out_batch_stride, cur_batch, dim_og, scale);
  }
}

template <typename T>
inline void hadamard_dispatch(
    sycl::queue& q,
    const at::Tensor& x_flat,
    at::Tensor& out_flat,
    int64_t batch,
    int64_t dim_og,
    int log_N,
    float scale,
    bool in_aligned,
    bool out_aligned) {
  const T* x = reinterpret_cast<const T*>(x_flat.data_ptr());
  T* out = reinterpret_cast<T*>(out_flat.data_ptr());
  const int64_t x_batch_stride = x_flat.stride(0);
  const int64_t out_batch_stride = out_flat.stride(0);
  const int padded_dim = 1 << log_N;

  constexpr int kVec = max_vec_size<T>();                   // 8 for fp16/bf16, 4 for fp32
  constexpr int kMaxSubGroupDirect = kSubGroupSize * kVec;  // 256 for fp16/bf16, 128 for fp32

  if (padded_dim <= kMaxSubGroupDirect) {
    launch_subgroup_kernel<T, T, kVec>(
        q, x, out, x_batch_stride, out_batch_stride, batch, dim_og, 0, padded_dim, scale, in_aligned, out_aligned);
    return;
  }

  if (padded_dim == 256 && sizeof(T) == 4) {
    launch_subgroup_kernel<T, T, 8>(
        q, x, out, x_batch_stride, out_batch_stride, batch, dim_og, 0, 256, scale, in_aligned, out_aligned);
    return;
  }

  if (padded_dim == 512) {
    launch_subgroup_kernel<T, T, 16>(
        q, x, out, x_batch_stride, out_batch_stride, batch, dim_og, 0, 512, scale, in_aligned, out_aligned);
    return;
  }

  if (log_N >= 10 && log_N <= 13) {
    if (!in_aligned || !out_aligned || dim_og != padded_dim) {
      HadamardSlmFallbackKernel<T> ker(x, out, x_batch_stride, out_batch_stride, dim_og, padded_dim, log_N, scale);
      sycl_kernel_submit(
          batch * HadamardSlmFallbackKernel<T>::kWGThreads,
          static_cast<int64_t>(HadamardSlmFallbackKernel<T>::kWGThreads),
          q,
          ker);
      return;
    }
    switch (log_N) {
      case 10:
        launch_slm_kernel<T, 1024, 128>(q, x, out, x_batch_stride, out_batch_stride, batch, scale);
        break;
      case 11:
        launch_slm_kernel<T, 2048, 256>(q, x, out, x_batch_stride, out_batch_stride, batch, scale);
        break;
      case 12:
        launch_slm_kernel<T, 4096, 256>(q, x, out, x_batch_stride, out_batch_stride, batch, scale);
        break;
      case 13:
        launch_slm_kernel<T, 8192, 256, 2>(q, x, out, x_batch_stride, out_batch_stride, batch, scale);
        break;
    }
    return;
  }

  switch (log_N) {
    case 14:
      launch_2pass_chunked<T, 32, 5>(
          q,
          x,
          out,
          x_batch_stride,
          out_batch_stride,
          batch,
          dim_og,
          scale,
          in_aligned,
          x_flat.options().dtype(at::kFloat));
      break;
    case 15:
      launch_2pass_chunked<T, 64, 6>(
          q,
          x,
          out,
          x_batch_stride,
          out_batch_stride,
          batch,
          dim_og,
          scale,
          in_aligned,
          x_flat.options().dtype(at::kFloat));
      break;
    default:
      // Unreachable: hadamard_transform validates dim_og in [1, 32768] (log_N in [3, 15]).
      TORCH_CHECK(false, "hadamard_transform: unsupported log_N=", log_N);
  }
}

}  // anonymous namespace

SGL_KERNEL_EXPORT at::Tensor hadamard_transform(const at::Tensor& input, double scale) {
  CHECK_INPUT(input);
  TORCH_CHECK(input.dim() >= 1, "hadamard_transform: input must have at least 1 dimension");
  CHECK_DTYPES(input, at::ScalarType::Float, at::ScalarType::Half, at::ScalarType::BFloat16);

  const int64_t dim_og = input.size(-1);
  TORCH_CHECK(dim_og > 0 && dim_og <= 32768, "hadamard_transform: last dim must be in [1, 32768], got ", dim_og);

  const c10::DeviceGuard device_guard(input.device());

  const auto shapes_og = input.sizes().vec();
  at::Tensor x_flat = input.view({-1, dim_og});
  at::Tensor out = at::empty(shapes_og, input.options());
  at::Tensor out_flat = out.view({-1, dim_og});

  const int log_N = std::max(kMinLogN, hadamard_ceil_log2(static_cast<int>(dim_og)));
  const int64_t batch = x_flat.size(0);

  {
#if defined(CUTLASS_SYCL_PROFILING_ENABLED)
    const double flops =
        static_cast<double>(batch) * static_cast<double>(int64_t{1} << log_N) * static_cast<double>(log_N + 1);
    const double bytes = 2.0 * static_cast<double>(input.numel()) * static_cast<double>(input.element_size());
    auto profiling_queue = at::xpu::getCurrentXPUStream().queue();
    SGL_KERNEL_PERF_SCOPE("hadamard", profiling_queue, bytes, flops);
#endif

    if (batch > 0) {
      const float scale_f = static_cast<float>(scale);
      auto& q = get_current_queue();

      SYCL_DISPATCH_FLOATING_TYPES_V2(x_flat.scalar_type(), "hadamard_transform", [&]() {
        constexpr int kVec = max_vec_size<scalar_t>();
        const bool in_aligned = (get_vec_size<scalar_t>({x_flat}, /*has_tail=*/true) == kVec);
        const bool out_aligned = (get_vec_size<scalar_t>({out_flat}, /*has_tail=*/true) == kVec);
        hadamard_dispatch<scalar_t>(q, x_flat, out_flat, batch, dim_og, log_N, scale_f, in_aligned, out_aligned);
      });
    }
  }

  return out;
}

}  // namespace at::native::xpu
