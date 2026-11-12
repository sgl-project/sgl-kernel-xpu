// SPDX-License-Identifier: Apache-2.0
/*
 * SYCL kernel for per-token group quantization to MXFP4 (E2M1) format.
 *
 * MXFP4 follows the OpenCompute MX (Microscaling) format specification:
 * - Data type: E2M1 (4-bit float with 2-bit exponent, 1-bit mantissa)
 * - Block size: 32 elements per scale factor
 * - Scale format: UE8M0 (unsigned 8-bit exponent-only, no mantissa)
 *
 * E2M1 representable values (magnitude): 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0
 * With sign bit, we have 16 total values.
 *
 * Bit layout of E2M1:
 *   Bit 3: Sign (0 = positive, 1 = negative)
 *   Bits 0-2: Magnitude index (0-7)
 *
 * Two FP4 values are packed into a single uint8_t:
 *   - Lower nibble (bits 0-3): First value
 *   - Upper nibble (bits 4-7): Second value
 *
 * Rounding: Per OCP MX spec (section 5.3.3), FP4 conversion uses
 * roundTiesToEven — at midpoints between representable values, the
 * value with even mantissa (mantissa bit = 0) is chosen.
 */

#include <ATen/ATen.h>
#include <ATen/TensorUtils.h>
#include <c10/xpu/XPUStream.h>
#include <torch/all.h>

#include <cmath>
#include <limits>
#include <sycl/sycl.hpp>

#include "SGLKernelPerf.h"
#include "SYCLHelpers.h"
#include "Utils.h"
#include "sgl_kernel_export.h"

namespace at::native::xpu {

constexpr float FLOAT4_E2M1_MAX = 6.0f;

// Work-group size of every launch. A multiple of the required sub-group size
// (32), so every work-group is made of whole sub-groups.
constexpr int kQuantWorkGroupSize = 256;

// Reduce `val` across the WIDTH consecutive sub-group lanes that own one
// quantization group. The caller derives a work-item's group and lane from its
// sub-group position, so a group is a WIDTH-aligned span of lanes of one
// sub-group; the xor butterfly never crosses a group boundary and WIDTH must not
// exceed the sub-group size. With more than one lane per group every work-item of
// the sub-group must call this; with one lane it is a no-op.
template <int WIDTH, typename T>
inline T QuantGroupReduceMaxFP4(T val, sycl::sub_group sg) {
  static_assert(WIDTH >= 1 && (WIDTH & (WIDTH - 1)) == 0, "WIDTH must be a power of two");
#pragma unroll
  for (int mask = WIDTH / 2; mask > 0; mask >>= 1) {
    val = sycl::fmax(val, sycl::permute_group_by_xor(sg, val, mask));
  }
  return val;
}

// E2M1 format (4-bit float): 1 sign bit, 2 exponent bits, 1 mantissa bit
// Encoding: exp=00 (subnormal), exp=01/10/11 (normal with bias=1)
// Result: bits[3]=sign, bits[2:1]=exponent, bits[0]=mantissa
//
// Representable values and their codes:
//   0.0 -> 0b000   (subnormal, m=0, even)
//   0.5 -> 0b001   (subnormal, m=1, odd)
//   1.0 -> 0b010   (e=01, m=0, even)
//   1.5 -> 0b011   (e=01, m=1, odd)
//   2.0 -> 0b100   (e=10, m=0, even)
//   3.0 -> 0b101   (e=10, m=1, odd)
//   4.0 -> 0b110   (e=11, m=0, even)
//   6.0 -> 0b111   (e=11, m=1, odd)
//
// RoundTiesToEven: At exact midpoints between two representable values,
// we round to the one whose mantissa bit is 0 (even).
//
// Midpoints and their rounding targets:
//   0.25  -> midpoint of (0.0, 0.5)  -> round to 0.0  (m=0, even)
//   0.75  -> midpoint of (0.5, 1.0)  -> round to 1.0  (m=0, even)
//   1.25  -> midpoint of (1.0, 1.5)  -> round to 1.0  (m=0, even)
//   1.75  -> midpoint of (1.5, 2.0)  -> round to 2.0  (m=0, even)
//   2.5   -> midpoint of (2.0, 3.0)  -> round to 2.0  (m=0, even)
//   3.5   -> midpoint of (3.0, 4.0)  -> round to 4.0  (m=0, even)
//   5.0   -> midpoint of (4.0, 6.0)  -> round to 4.0  (m=0, even)
inline uint8_t quantize_to_e2m1(float val) {
  uint8_t sign = (val < 0.0f) ? 1 : 0;
  float abs_val = sycl::fabs(val);

  // Branchless form of the interval ladder: the magnitude code is the number of
  // interval bounds `abs_val` has passed. The bounds are the midpoints between
  // consecutive representable magnitudes, and the comparison at each one is
  // strict or non-strict exactly so that a tie lands on the even-mantissa side
  // (roundTiesToEven, OCP MX 5.3.3):
  //
  //   code  1  2     3     4    5     6    7
  //   at   >.25 >=.75 >1.25 >=1.75 >2.5 >=3.5 >5.0
  //
  // e.g. 0.25 -> 0 (even), 0.75 -> 2 i.e. 1.0 (even), 2.5 -> 4 i.e. 2.0 (even).
  // This replaces an 8-way branch chain evaluated once per element; the packed
  // loop below calls it VEC_SIZE times per work item.
  const uint8_t code = static_cast<uint8_t>(
      static_cast<int>(abs_val > 0.25f) + static_cast<int>(abs_val >= 0.75f) + static_cast<int>(abs_val > 1.25f) +
      static_cast<int>(abs_val >= 1.75f) + static_cast<int>(abs_val > 2.5f) + static_cast<int>(abs_val >= 3.5f) +
      static_cast<int>(abs_val > 5.0f));

  return (sign << 3) | code;
}

// Use SYCL native vector type for efficient loading
template <typename T, uint32_t N>
using vec_t = sycl::vec<T, N>;

// SiLU(gate) * up in fp32, the product the secondary-input fusion quantizes.
inline float silu_mul_fp32(float gate, float up) {
  return gate / (1.0f + sycl::exp(-gate)) * up;
}

// Where the quantizer's activation comes from.
//   PLAIN      quantize `input`.
//   SECONDARY  gate in `input`, up in a same-shaped `input_secondary`; quantize the
//              fp32 product silu(gate) * up.
//   FUSED      `input` rows are [gate | up] halves of width 2 * hidden (the merged
//              gate/up GEMM output); quantize silu(gate) * up rounded once to the
//              input dtype, the value a separate `silu_and_mul` hands to the
//              quantizer.
enum class FP4Source : int { PLAIN = 0, SECONDARY = 1, FUSED = 2 };

// The two launches the MoE path makes get kernels with every decision
// compile-time: the source, the gather, the `scale_map` redirect and the
// product rounding. NONE leaves them to `GENERAL`.
//   GATHER_SCALE_MAP  `row_map` gather + `scale_map`, FP16/BF16 input
//   FUSED_SCALE_MAP   `fuse_silu_and_mul` + `scale_map`, FP16/BF16 input
enum class FP4Route : int { NONE = 0, GATHER_SCALE_MAP = 1, FUSED_SCALE_MAP = 2 };

// `LANES_PER_GROUP` work items cooperate on one quantization group, each moving
// `GROUP_SIZE / LANES_PER_GROUP` elements as whole 16-byte vectors. With one lane
// a lane owns a whole group: the shared-exponent math and the absmax reduction
// are per-group, so spreading a group over N lanes repeats that arithmetic N
// times and adds N-1 sub-group permutes. One lane per group also makes the packed
// output a single 16-byte store. Small surfaces are the exception; see
// `fp4_quant_lanes_per_group`.
//
// Besides the element type and the lane count, `GENERAL` and `DENSE_SECONDARY`
// are compile-time parameters. The plain launch (dense input, row-major scales)
// compiles without any of the indexing below, so it costs what a dedicated
// kernel would. `DENSE_SECONDARY` does the same for a launch with an
// `input_secondary` operand of the same shape and row-major scales: the up
// operand is then always loaded and nothing is indexed. The source, the row
// gather, the column-major scales and the `scale_map` redirect are uniform per
// launch and branch at run time inside the `GENERAL` kernel, which keeps the
// number of instantiations (and the library) small. The routes are the exception:
// 2 dtypes x 2 lane counts x (gather with int32 or int64 `row_map`, fused) = 12
// more kernels.
template <
    typename T,
    int GROUP_SIZE,
    int LANES_PER_GROUP,
    bool GENERAL,
    bool DENSE_SECONDARY = false,
    FP4Route ROUTE = FP4Route::NONE,
    typename IndexTy = int64_t>
struct PerTokenGroupQuantFP4Kernel : public __SYCL_KER_CONFIG_CONVENTION__ {
  static constexpr uint32_t VEC_SIZE = 16 / sizeof(T);
  static constexpr int32_t THREADS_PER_GROUP = LANES_PER_GROUP;
  static constexpr uint32_t ELEMS_PER_LANE = GROUP_SIZE / LANES_PER_GROUP;
  static constexpr uint32_t VECS_PER_LANE = ELEMS_PER_LANE / VEC_SIZE;
  static constexpr uint32_t PACKED_BYTES = ELEMS_PER_LANE / 2;
  static_assert(GROUP_SIZE % LANES_PER_GROUP == 0, "a group must split evenly across its lanes");
  static_assert(ELEMS_PER_LANE % VEC_SIZE == 0, "a lane's share must be a whole number of 16-byte loads");
  static_assert(
      THREADS_PER_GROUP >= 1 && (THREADS_PER_GROUP & (THREADS_PER_GROUP - 1)) == 0,
      "THREADS_PER_GROUP must be a power of two for the sub-group butterfly");
  static_assert(THREADS_PER_GROUP <= 32, "a group must fit inside one sub-group");
  static_assert(!(GENERAL && DENSE_SECONDARY), "DENSE_SECONDARY is its own instantiation, not a GENERAL mode");
  static_assert(
      !(GENERAL && ROUTE != FP4Route::NONE) && !(DENSE_SECONDARY && ROUTE != FP4Route::NONE),
      "a route is its own instantiation, not a GENERAL or DENSE_SECONDARY mode");
  static constexpr bool kGatherRoute = ROUTE == FP4Route::GATHER_SCALE_MAP;
  static constexpr bool kFusedRoute = ROUTE == FP4Route::FUSED_SCALE_MAP;
  static constexpr int GROUPS_PER_WORK_GROUP = kQuantWorkGroupSize / THREADS_PER_GROUP;

  // Launch-uniform description of the surface.
  struct Params {
    const T* input;
    const T* up_base;     // `input_secondary`, or `input + hidden` for FUSED
    const void* row_map;  // gather: output row r reads input row row_map[r]
    uint8_t* output_q;
    uint8_t* output_s;
    const int32_t* scale_map;
    int num_groups;
    int row_groups;  // quantization groups per output row
    float eps;
    int num_tokens_per_expert;  // column-major scale layout
    int64_t input_row_stride;   // elements between input rows (2 * hidden for FUSED)
    FP4Source source;
    bool row_map_is_int64;
    bool column_major;
  };

  explicit PerTokenGroupQuantFP4Kernel(const Params& p) : p(p) {}

  // One 16-byte load. Loading the 2-byte elements through `sycl::vec<T>::load`
  // is lowered to one 2-byte message per element.
  static vec_t<T, VEC_SIZE> load_vec16(const T* ptr) {
    static_assert(sizeof(vec_t<T, VEC_SIZE>) == 16, "load_vec16 moves exactly 16 bytes");
    vec_t<uint32_t, 4> raw;
    raw.load(
        0,
        sycl::multi_ptr<const uint32_t, sycl::access::address_space::global_space>(
            reinterpret_cast<const uint32_t*>(ptr)));
    return sycl::bit_cast<vec_t<T, VEC_SIZE>>(raw);
  }

  void sycl_ker_config_convention([[maybe_unused]] sycl::handler& cgh) {}

  [[sycl::reqd_sub_group_size(32)]] void operator()(sycl::nd_item<1> item) const {
    // The cooperating lanes of a group must be xor-neighbours of one sub-group,
    // and SYCL does not say how `local_id` maps to sub-group lanes. Take the
    // position from the sub-group ids instead: the sub-group's index in the
    // work-group times its width, plus the lane. Lane counts divide the
    // sub-group width, so a group never straddles two sub-groups.
    const sycl::sub_group sg = item.get_sub_group();
    // With one lane per group no two work-items cooperate, so any distinct
    // position per work-item will do and the plain local id is used.
    int position;
    if constexpr (THREADS_PER_GROUP == 1) {
      position = static_cast<int>(item.get_local_id(0));
    } else {
      position = static_cast<int>(sg.get_group_linear_id() * sg.get_max_local_range()[0] + sg.get_local_linear_id());
    }
    const int local_group_id = position / THREADS_PER_GROUP;
    const int lane_id = position % THREADS_PER_GROUP;

    // The grid is rounded up to whole work-groups, so trailing groups are out of
    // range. They, and the pad / skipped rows below, still run the group
    // reduction (it is a sub-group collective every lane must reach) with an
    // absmax of eps, and only skip their loads and stores.
    const int64_t global_group_id = static_cast<int64_t>(item.get_group(0)) * GROUPS_PER_WORK_GROUP + local_group_id;
    const bool in_range = global_group_id < p.num_groups;

    // `global_group_id` enumerates the groups of the dense output surface.
    const int64_t out_group_offset = global_group_id * GROUP_SIZE;
    const bool gather = kGatherRoute || (GENERAL && p.row_map != nullptr);
    const bool fused = kFusedRoute || (GENERAL && p.source == FP4Source::FUSED);
    const bool column_major = GENERAL && p.column_major;
    const bool has_scale_map = kGatherRoute || kFusedRoute || (GENERAL && p.scale_map != nullptr);
    const bool indexed = gather || fused || column_major || has_scale_map;

    int64_t row = 0;
    int64_t g = 0;
    if (indexed && in_range) {
      row = global_group_id / p.row_groups;
      g = global_group_id - row * p.row_groups;
    }

    // A pad row is one whose `row_map` entry is negative or whose `scale_map`
    // row count is negative.
    bool pad = false;
    int64_t src_row = row;
    if (gather && in_range) {
      if constexpr (kGatherRoute) {
        src_row = static_cast<int64_t>(static_cast<const IndexTy*>(p.row_map)[row]);
      } else {
        src_row = p.row_map_is_int64 ? static_cast<const int64_t*>(p.row_map)[row]
                                     : static_cast<int64_t>(static_cast<const int32_t*>(p.row_map)[row]);
      }
      pad = src_row < 0;
    }

    // Scales are row-major by default: one byte per output group. With
    // `column_major` the (token, group) pair is stored with stride 1 along
    // tokens. A `scale_map` names, per row, the (first row, row count) of the
    // expert block holding it, and the scales go to the per-expert MN-major
    // surface the Xe3.5 MXFP grouped GEMM reads:
    //   out[start * G + g * rows + (row - start)]
    // where `rows` is the block's padded row count. A negative count marks
    // padding, and a count of 0 marks buffer slack nothing reads, so the row is
    // skipped entirely.
    bool skip = !in_range;
    uint8_t* scale_output = p.output_s + global_group_id;
    if (column_major && in_range) {
      // transpose -> flatten -> reshape of a (num_tokens, row_groups) table
      const int64_t flat_idx = row + g * p.num_tokens_per_expert;
      const int64_t output_token_idx = flat_idx / p.row_groups;
      const int64_t output_group_idx = flat_idx % p.row_groups;
      scale_output = p.output_s + (output_token_idx + output_group_idx * p.num_tokens_per_expert);
    }
    if (has_scale_map && in_range) {
      const int64_t start = p.scale_map[2 * row];
      const int64_t rows = p.scale_map[2 * row + 1];
      skip = rows == 0;
      scale_output = p.output_s + start * p.row_groups + g * sycl::abs(rows) + (row - start);
      pad = pad || rows < 0;
    }

    // A pad row's GEMM output is discarded, so it stores only a zero scale: no
    // source row is read and no packed values are written. (Zero-filling the
    // packed values too costs up to 2% at 64-row alignment on a prefill and more
    // when pad rows dominate, and nothing reads them.)
    const bool active = !skip && !pad;

    // With one lane per group there is no sub-group collective below, so an
    // inactive work-item can leave right away; with more lanes it must first
    // join the reduction (see the `!active` exit after it).
    if constexpr (THREADS_PER_GROUP == 1) {
      if (!active) {
        if (!skip) *scale_output = 0;  // pad row: zero scale, q untouched
        return;
      }
    }

    // Output is packed FP4 (2 values per byte), so the offset is halved.
    uint8_t* out_ptr = p.output_q + (out_group_offset / 2) + lane_id * PACKED_BYTES;
    int64_t in_group_offset = out_group_offset;
    if (gather || fused) {
      in_group_offset = src_row * p.input_row_stride + g * GROUP_SIZE;
    }
    const T* gate_ptr = p.input + in_group_offset + lane_id * ELEMS_PER_LANE;
    // SECONDARY: dense, same offset as the output surface. FUSED: the up half
    // sits `hidden` elements after the gate half of the same row.
    const T* up_ptr = p.up_base + in_group_offset + lane_id * ELEMS_PER_LANE;
    const bool has_up = DENSE_SECONDARY || kFusedRoute || (GENERAL && p.source != FP4Source::PLAIN);
    const bool round_product = fused;

    using vec_type = vec_t<T, VEC_SIZE>;

    float vals[ELEMS_PER_LANE];
#pragma unroll
    for (uint32_t j = 0; j < ELEMS_PER_LANE; ++j)
      vals[j] = 0.0f;
    float local_absmax = p.eps;
    if (THREADS_PER_GROUP == 1 || active) {  // one lane: inactive items already left
#pragma unroll
      for (uint32_t v = 0; v < VECS_PER_LANE; ++v) {
        const vec_type gate_vec = load_vec16(gate_ptr + v * VEC_SIZE);
        vec_type up_vec;
        if (has_up) {
          up_vec = load_vec16(up_ptr + v * VEC_SIZE);
        }
#pragma unroll
        for (uint32_t j = 0; j < VEC_SIZE; ++j) {
          float val = static_cast<float>(gate_vec[j]);
          if (has_up) {
            val = silu_mul_fp32(val, static_cast<float>(up_vec[j]));
            if (round_product) val = static_cast<float>(static_cast<T>(val));
          }
          vals[v * VEC_SIZE + j] = val;
          local_absmax = sycl::fmax(local_absmax, sycl::fabs(val));
        }
      }
    }

    // Reduce across the threads in the quantization group to find the maximum.
    // Every work-item reaches this, including inactive ones (absmax == eps).
    local_absmax = QuantGroupReduceMaxFP4<THREADS_PER_GROUP>(local_absmax, sg);

    if (!active) {
      if (!skip && lane_id == 0) *scale_output = 0;  // pad row: zero scale, q untouched
      return;
    }

    // Shared exponent per OCP MX spec / Microsoft micro-scaling:
    //   shared_exp = floor(log2(absmax)) - E2M1_EMAX
    // where E2M1_EMAX = 2.  eps already lower-limits local_absmax.
    // floor(log2(absmax)) is read from the fp32 exponent field, which is
    // exact. An fp32 log2 rounds up to k for the absmax just below 2^k when
    // k >= 3 or k <= -2 (log2(8 - 2^-21) == 3.0f), which picks a scale twice
    // too large.
    // A subnormal absmax has field 0 and gives -127 - 2, clamped to -127 like
    // its true floor(log2) (< -126). Inf keeps the old saturated 127.
    const int exponent_field = static_cast<int>((sycl::bit_cast<uint32_t>(local_absmax) >> 23) & 0xffu);
    const int floor_log2 = exponent_field == 0xff ? 129 : exponent_field - 127;
    int clamped_exponent = sycl::clamp(floor_log2 - 2, -127, 127);
    float scale_value = sycl::ldexp(1.0f, clamped_exponent);

    if (lane_id == 0) {
      // Store scale as UE8M0: exponent + 127 bias
      *scale_output = static_cast<uint8_t>(clamped_exponent + 127);
    }

    const float inv_scale = 1.0f / scale_value;

    // Quantize and pack: two E2M1 nibbles per byte, one vector store per lane.
    vec_t<uint8_t, PACKED_BYTES> packed;
#pragma unroll
    for (uint32_t j = 0; j < ELEMS_PER_LANE; j += 2) {
      uint8_t q0 = quantize_to_e2m1(vals[j] * inv_scale);
      uint8_t q1 = quantize_to_e2m1(vals[j + 1] * inv_scale);
      // Pack: first value in lower nibble, second in upper nibble
      // No masking needed: quantize_to_e2m1 returns values in [0, 15]
      packed[j / 2] = q0 | (q1 << 4);
    }
    packed.store(
        0, sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::yes>(out_ptr));
  }

 private:
  Params p;
};

// Lanes per quantization group, picked from CRI timing sweeps over dtype
// (BF16/FP16/FP32), row width (1024..7168) and 8..65536 rows. A lane owns
// 32 / lanes elements as whole 16-byte vectors. Few groups cannot fill the GPU
// with one lane per group, so small surfaces spread each group over the widest
// split (4 lanes, 8 for FP32), then 2 lanes. Large surfaces keep one lane,
// since extra lanes repeat the per-group exponent math. The SiLU modes read
// two operands per group and keep the widest split longer. Gather mode
// (`row_map`) keeps its own BF16 128-group-row rule, with its first near-tie
// at 255/256 rows. Lanes stay within a row for `scale_map` masking.
static int fp4_quant_lanes_per_group(
    int64_t num_groups, int64_t row_groups, int64_t element_size, bool bf16_input, bool gather, bool two_operands) {
  // Widest split whose per-lane share is still whole 16-byte vectors: 4 lanes
  // for 2-byte inputs (8 elements per vector), 8 for FP32 (4 per vector).
  const int widest = element_size == 4 ? 8 : 4;
  if (gather) {
    constexpr int64_t kMaxGatherGroups4Lanes = 255 * 128;
    return bf16_input && row_groups == 128 && num_groups <= kMaxGatherGroups4Lanes ? 4 : 1;
  }
  if (two_operands) {
    constexpr int64_t kMaxGroupsWidest = 262144;
    return num_groups <= kMaxGroupsWidest ? widest : 1;
  }
  constexpr int64_t kMaxPlainGroupsWidest = 16384;
  constexpr int64_t kMaxPlainGroups2Lanes = 131072;
  return num_groups <= kMaxPlainGroupsWidest ? widest : (num_groups <= kMaxPlainGroups2Lanes ? 2 : 1);
}

// `scale_map` is an optional [rows, 2] int32 (block start, block rows) table
// redirecting each output row's scales; see the kernel. Offsets are not bounds-checked on the host
// (they are device data), so the caller sizes `output_s` for the surface it names.
static const int32_t* checked_scale_map(const std::optional<at::Tensor>& scale_map, int64_t rows, const char* op) {
  if (!scale_map.has_value()) return nullptr;
  const at::Tensor& m = *scale_map;
  TORCH_CHECK(m.device().is_xpu() && m.is_contiguous(), op, ": scale_map must be a contiguous XPU tensor");
  TORCH_CHECK(m.scalar_type() == at::kInt, op, ": scale_map must be int32, got ", m.scalar_type());
  TORCH_CHECK(
      m.dim() == 2 && m.size(0) == rows && m.size(1) == 2,
      op,
      ": scale_map must have shape [",
      rows,
      ", 2], got ",
      m.sizes());
  return m.data_ptr<int32_t>();
}

SGL_KERNEL_EXPORT void sgl_per_token_group_quant_fp4(
    torch::Tensor input,
    torch::Tensor output_q,
    torch::Tensor output_s,
    int64_t group_size,
    double eps,
    std::optional<torch::Tensor> input_secondary,
    const std::optional<at::Tensor>& scale_map,
    const std::optional<at::Tensor>& row_map,
    bool fuse_silu_and_mul) {
  CHECK_CONTIGUOUS(input);
  CHECK_CONTIGUOUS(output_q);

  TORCH_CHECK(group_size == 32, "sgl_per_token_group_quant_fp4: group_size must be 32 for MXFP4, got ", group_size);

  CHECK_DTYPES(input, at::ScalarType::Half, at::ScalarType::BFloat16, at::ScalarType::Float);
  CHECK_DTYPE(at::ScalarType::Byte, output_q);
  CHECK_DTYPE(at::ScalarType::Byte, output_s);

  TORCH_CHECK(input.dim() >= 1, "input must have at least 1 dimension");
  TORCH_CHECK(
      input.size(-1) % group_size == 0,
      "sgl_per_token_group_quant_fp4: last dimension of input (",
      input.size(-1),
      ") must be divisible by group_size (",
      group_size,
      ")");
  // The kernel reads `input` (and `input_secondary`) with explicit 16-byte vector
  // loads (`load_vec16`). Every offset it adds to the base is a multiple of 16
  // bytes: a group starts a multiple of 32 elements in (the row width is a multiple
  // of 32, and of 64 for the fused up half), a lane adds a multiple of 8
  // (2-byte) or 4 (4-byte) elements, and a gathered or fused row stride is a
  // multiple of the width. So a 16-byte aligned base keeps every load aligned.
  TORCH_CHECK(
      input.numel() == 0 || reinterpret_cast<uintptr_t>(input.data_ptr()) % 16 == 0,
      "sgl_per_token_group_quant_fp4: input data pointer must be 16-byte aligned");

  const bool has_secondary = input_secondary.has_value();
  const bool gather = row_map.has_value();
  const at::Tensor row_map_t = gather ? *row_map : at::Tensor();
  TORCH_CHECK(
      !(fuse_silu_and_mul && (has_secondary || gather)),
      "sgl_per_token_group_quant_fp4: fuse_silu_and_mul cannot be combined with input_secondary or row_map");
  TORCH_CHECK(
      !(gather && has_secondary), "sgl_per_token_group_quant_fp4: row_map cannot be combined with input_secondary");

  // Fusion validation
  if (has_secondary) {
    const auto& input_sec = input_secondary.value();
    CHECK_CONTIGUOUS(input_sec);
    CHECK_SAME_SHAPE(input_sec, input);
    CHECK_DTYPE(input.scalar_type(), input_sec);
    CHECK_EQ(input_sec.device(), input.device());
    TORCH_CHECK(
        input_sec.numel() == 0 || reinterpret_cast<uintptr_t>(input_sec.data_ptr()) % 16 == 0,
        "sgl_per_token_group_quant_fp4: input_secondary data pointer must be 16-byte aligned");
  }

  // Width of an output row, in elements. `fuse_silu_and_mul` rows hold the gate
  // and the up half, so the output row is half as wide as the input row.
  int64_t out_width = input.size(-1);
  if (fuse_silu_and_mul) {
    TORCH_CHECK(
        input.dim() == 2 && input.size(1) % (2 * group_size) == 0,
        "sgl_per_token_group_quant_fp4: fuse_silu_and_mul needs a 2D input whose width is a multiple of 2 * "
        "group_size, "
        "got shape ",
        input.sizes());
    out_width = input.size(1) / 2;
  }
  int64_t num_rows = input.numel() / std::max<int64_t>(input.size(-1), 1);
  const int64_t groups_per_row = out_width / group_size;

  // Row gather: output row r quantizes input row `row_map[r]` (a negative entry
  // is a pad row), so the output has `row_map.numel()` rows rather than input's.
  if (gather) {
    constexpr const char* op = "sgl_per_token_group_quant_fp4 (row_map)";
    TORCH_CHECK(
        input.scalar_type() != at::ScalarType::Float, op, ": input dtype must be Float16 or BFloat16, got Float32");
    TORCH_CHECK(input.dim() == 2 && input.size(1) > 0, op, ": input must be 2D with a positive width");
    TORCH_CHECK(
        row_map_t.device().is_xpu() && row_map_t.is_contiguous() && row_map_t.dim() == 1,
        op,
        ": row_map must be a contiguous 1D XPU tensor");
    TORCH_CHECK(
        row_map_t.scalar_type() == at::kInt || row_map_t.scalar_type() == at::kLong,
        op,
        ": row_map dtype must be Int32 or Int64, got ",
        row_map_t.scalar_type());
    TORCH_CHECK(
        row_map_t.device() == input.device() && output_q.device() == input.device() &&
            output_s.device() == input.device(),
        op,
        ": all tensors must be on the same XPU");
    TORCH_CHECK(
        output_q.dim() == 2 && output_s.dim() == 2 && output_s.is_contiguous(),
        op,
        ": output_q and output_s must be contiguous 2D tensors");
    num_rows = row_map_t.numel();
    TORCH_CHECK(
        output_q.size(0) == num_rows && output_q.size(1) == input.size(1) / 2,
        op,
        ": output_q must have shape [",
        num_rows,
        ", ",
        input.size(1) / 2,
        "], got ",
        output_q.sizes());
    TORCH_CHECK(
        output_s.size(0) == num_rows && output_s.size(1) == groups_per_row,
        op,
        ": output_s must have shape [",
        num_rows,
        ", ",
        groups_per_row,
        "], got ",
        output_s.sizes());
    if (num_rows == 0) return;
    TORCH_CHECK(input.size(0) > 0, op, ": input must have at least one row when row_map is nonempty");
    TORCH_CHECK(num_rows <= std::numeric_limits<int>::max() / groups_per_row, op, ": output surface is too large");
  }

  // A gathered source is only indexed with 64-bit offsets; its output size is
  // bounded above instead.
  TORCH_CHECK(
      gather || num_rows * groups_per_row <= std::numeric_limits<int>::max(),
      "sgl_per_token_group_quant_fp4: input is too large");
  const int num_groups = static_cast<int>(num_rows * groups_per_row);

  // Output should be half the size (2 FP4 values per byte)
  CHECK_EQ(output_q.numel(), static_cast<int64_t>(num_groups) * group_size / 2);
  CHECK_EQ(output_s.numel(), num_groups);
  if (num_groups == 0) return;  // nothing to quantize; a zero-sized launch is invalid

  // Column-major scales: stride(tokens) < stride(groups), e.g. stride(-2) < stride(-1)
  const bool is_column_major = (output_s.dim() >= 2) && (output_s.stride(-2) < output_s.stride(-1));
  const int num_tokens_per_expert = is_column_major ? static_cast<int>(output_s.size(-2)) : 1;

  TORCH_CHECK(
      !(gather && is_column_major),
      "sgl_per_token_group_quant_fp4: row_map cannot be combined with column-major scales");
  TORCH_CHECK(
      !(scale_map.has_value() && is_column_major),
      "sgl_per_token_group_quant_fp4: scale_map cannot be combined with column-major scales");

  const int32_t* scale_map_ptr = checked_scale_map(scale_map, num_rows, "sgl_per_token_group_quant_fp4");

  // eps <= 0 falls back to the documented 1e-10 absmax floor.
  float eps_f = static_cast<float>(eps);
  if (eps_f <= 0.0f) {
    eps_f = 1e-10f;
  }

  auto queue = dpcppGetCurrentQueue();
  // Anything but a dense, row-major-scale launch needs the indexed kernel. A
  // second operand with such scales needs no indexing either; its own
  // instantiation keeps the loads unconditional, which the run-time source
  // switch of the indexed kernel would make conditional.
  const bool indexed_scales = is_column_major || scale_map_ptr != nullptr;
  const bool dense_secondary = has_secondary && !indexed_scales;
  const bool general = !dense_secondary && (has_secondary || fuse_silu_and_mul || gather || indexed_scales);
  const bool two_operands = has_secondary || fuse_silu_and_mul;
  // The MoE launches. FP32 stays on the indexed kernel (gather is 2-byte only).
  const bool gather_scale_map = gather && scale_map_ptr != nullptr;
  const bool fused_scale_map = fuse_silu_and_mul && scale_map_ptr != nullptr && input.element_size() == 2;
  const bool routed = gather_scale_map || fused_scale_map;
  const int lanes = fp4_quant_lanes_per_group(
      num_groups,
      groups_per_row,
      input.element_size(),
      input.scalar_type() == at::ScalarType::BFloat16,
      gather,
      two_operands);

#if defined(CUTLASS_SYCL_PROFILING_ENABLED)
  const double flops = static_cast<double>(input.numel());
  const double bytes = static_cast<double>(input.numel()) * static_cast<double>(input.element_size()) +
                       static_cast<double>(output_q.numel()) * static_cast<double>(output_q.element_size()) +
                       static_cast<double>(output_s.numel()) * static_cast<double>(output_s.element_size());
  auto profiling_queue = at::xpu::getCurrentXPUStream().queue();
  SGL_KERNEL_PERF_SCOPE("per_token_group_quant_fp4", profiling_queue, bytes, flops);
#endif

// Every launch uses fixed 256-item work-groups (whole sub-groups) and the grid is
// rounded up; the kernel masks the tail, so the sub-group butterfly in
// `QuantGroupReduceMaxFP4` always sees full sub-groups. With one lane per group
// there is no collective, and inactive work-items leave early.
#define LAUNCH_FP4_KERNEL_IMPL(T, LANES, GENERAL, DENSE_SECONDARY, ROUTE, INDEX_T)                                    \
  do {                                                                                                                \
    using Kernel = PerTokenGroupQuantFP4Kernel<T, 32, LANES, GENERAL, DENSE_SECONDARY, ROUTE, INDEX_T>;               \
    const int num_blocks = (num_groups + Kernel::GROUPS_PER_WORK_GROUP - 1) / Kernel::GROUPS_PER_WORK_GROUP;          \
    constexpr int num_threads = kQuantWorkGroupSize;                                                                  \
    typename Kernel::Params params{};                                                                                 \
    params.input = static_cast<const T*>(input.data_ptr());                                                           \
    params.up_base = has_secondary ? static_cast<const T*>(input_secondary.value().data_ptr())                        \
                                   : params.input + (fuse_silu_and_mul ? out_width : 0);                              \
    params.row_map = gather ? row_map_t.data_ptr() : nullptr;                                                         \
    params.output_q = static_cast<uint8_t*>(output_q.data_ptr());                                                     \
    params.output_s = static_cast<uint8_t*>(output_s.data_ptr());                                                     \
    params.scale_map = scale_map_ptr;                                                                                 \
    params.num_groups = num_groups;                                                                                   \
    params.row_groups = static_cast<int>(groups_per_row);                                                             \
    params.eps = eps_f;                                                                                               \
    params.num_tokens_per_expert = num_tokens_per_expert;                                                             \
    params.input_row_stride = input.size(-1);                                                                         \
    params.source = fuse_silu_and_mul ? FP4Source::FUSED : (has_secondary ? FP4Source::SECONDARY : FP4Source::PLAIN); \
    params.row_map_is_int64 = gather && row_map_t.scalar_type() == at::kLong;                                         \
    params.column_major = is_column_major;                                                                            \
    auto kernel = Kernel(params);                                                                                     \
    sycl_kernel_submit(                                                                                               \
        sycl::range<1>(static_cast<size_t>(num_blocks) * num_threads), sycl::range<1>(num_threads), queue, kernel);   \
  } while (0)

// 2-byte inputs split a group over at most 4 lanes (8 elements per 16-byte
// vector), FP32 over at most 8; `fp4_quant_lanes_per_group` returns nothing wider.
#define LAUNCH_FP4_KERNEL_LANES(T, GENERAL, DENSE_SECONDARY)                                 \
  do {                                                                                       \
    constexpr int kWidest = sizeof(T) == 4 ? 8 : 4;                                          \
    if (lanes == kWidest) {                                                                  \
      LAUNCH_FP4_KERNEL_IMPL(T, kWidest, GENERAL, DENSE_SECONDARY, FP4Route::NONE, int64_t); \
    } else if (lanes == 2) {                                                                 \
      LAUNCH_FP4_KERNEL_IMPL(T, 2, GENERAL, DENSE_SECONDARY, FP4Route::NONE, int64_t);       \
    } else {                                                                                 \
      LAUNCH_FP4_KERNEL_IMPL(T, 1, GENERAL, DENSE_SECONDARY, FP4Route::NONE, int64_t);       \
    }                                                                                        \
  } while (0)

// The routed launches only see FP16/BF16 (a 2-byte input splits a group over 1
// or 4 lanes there; the heuristic returns nothing else for them).
#define LAUNCH_FP4_ROUTE(T, ROUTE, INDEX_T)                                                                \
  do {                                                                                                     \
    TORCH_CHECK(lanes == 1 || lanes == 4, "sgl_per_token_group_quant_fp4: unexpected lane count ", lanes); \
    if (lanes == 4) {                                                                                      \
      LAUNCH_FP4_KERNEL_IMPL(T, 4, false, false, FP4Route::ROUTE, INDEX_T);                                \
    } else {                                                                                               \
      LAUNCH_FP4_KERNEL_IMPL(T, 1, false, false, FP4Route::ROUTE, INDEX_T);                                \
    }                                                                                                      \
  } while (0)

#define LAUNCH_FP4_ROUTED_KERNEL(T)                     \
  do {                                                  \
    if (gather_scale_map) {                             \
      if (row_map_t.scalar_type() == at::kLong) {       \
        LAUNCH_FP4_ROUTE(T, GATHER_SCALE_MAP, int64_t); \
      } else {                                          \
        LAUNCH_FP4_ROUTE(T, GATHER_SCALE_MAP, int32_t); \
      }                                                 \
    } else {                                            \
      LAUNCH_FP4_ROUTE(T, FUSED_SCALE_MAP, int64_t);    \
    }                                                   \
  } while (0)

#define LAUNCH_FP4_KERNEL(T)                    \
  do {                                          \
    if (dense_secondary) {                      \
      LAUNCH_FP4_KERNEL_LANES(T, false, true);  \
    } else if (general) {                       \
      LAUNCH_FP4_KERNEL_LANES(T, true, false);  \
    } else {                                    \
      LAUNCH_FP4_KERNEL_LANES(T, false, false); \
    }                                           \
  } while (0)

  // Dispatch based on input type
  if (input.scalar_type() == at::ScalarType::Half) {
    if (routed) {
      LAUNCH_FP4_ROUTED_KERNEL(sycl::half);
    } else {
      LAUNCH_FP4_KERNEL(sycl::half);
    }
  } else if (input.scalar_type() == at::ScalarType::BFloat16) {
    if (routed) {
      LAUNCH_FP4_ROUTED_KERNEL(sycl::ext::oneapi::bfloat16);
    } else {
      LAUNCH_FP4_KERNEL(sycl::ext::oneapi::bfloat16);
    }
  } else if (input.scalar_type() == at::ScalarType::Float) {
    LAUNCH_FP4_KERNEL(float);
  }

#undef LAUNCH_FP4_ROUTED_KERNEL
#undef LAUNCH_FP4_ROUTE
#undef LAUNCH_FP4_KERNEL
#undef LAUNCH_FP4_KERNEL_LANES
#undef LAUNCH_FP4_KERNEL_IMPL
}

}  // namespace at::native::xpu
