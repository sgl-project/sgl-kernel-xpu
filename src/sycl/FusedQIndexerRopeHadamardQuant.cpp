#include <ATen/ATen.h>
#include <c10/xpu/XPUStream.h>
#include <torch/all.h>

#include <cstdint>
#include <sycl/sycl.hpp>

#include "Fp4Utils.h"
#include "QuantUtils.h"
#include "SGLKernelPerf.h"
#include "SYCLHelpers.h"
#include "Utils.h"
#include "sgl_kernel_export.h"

namespace {

namespace fp4_utils = at::native::xpu::fp4;

constexpr int kSubGroupSize = 32;  // one warp on XPU/SYCL
constexpr int kFp8WorkgroupSize = 128;
constexpr int kFp4WorkgroupSize = 256;
constexpr int kHeadDim = 128;
constexpr int kRopeDim = 64;
constexpr int kVecSize = 4;
constexpr int kRopeSize = kRopeDim / kVecSize;
constexpr int kFp4BlockSize = kHeadDim / 2;
constexpr int kFp4GroupSize = 32;
constexpr int kFp4NumGroups = kHeadDim / kFp4GroupSize;
constexpr float kHadamardScale = 0.08838834764831845f;  // 1/sqrt(128)

// Quantizes one 32-element group (1 value per lane across the warp) to UE8M0 +
// E2M1 FP4 and pairs adjacent even/odd lane 4-bit codes into one byte.
template <typename SubGroup>
inline void
quantize_pack_fp4_group(const SubGroup& sg, float val, int64_t lane_id, uint8_t& out_scale, int8_t& out_packed) {
  const float abs_max = sycl::reduce_over_group(sg, sycl::fabs(val), sycl::maximum<float>());
  const uint8_t scale = at::native::xpu::castToUE8M0(sycl::fmax(1.0e-4f, abs_max) / 6.0f);
  const uint8_t code = fp4_utils::encode_e2m1_ties_to_zero(val * at::native::xpu::invScaleUE8M0(scale));
  const uint8_t code_peer = sycl::permute_group_by_xor(sg, code, 1);
  out_scale = scale;
  if ((lane_id & 1) == 0) {
    out_packed = static_cast<int8_t>((code & 0x0F) | ((code_peer & 0x0F) << 4));
  }
}

template <typename scalar_t, typename index_t, bool IsFp4>
struct FusedQIndexerRopeHadamardKernel {
  const scalar_t* q_input;
  void* q_out;
  uint8_t* q_scale;  // FP4 only
  const scalar_t* weight;
  float* weights_out;
  const float* rope_cache;
  const index_t* positions;
  int64_t weight_stride_batch;
  int64_t total_works;
  int64_t num_heads;
  int warps_per_block;
  float weight_scale;

  [[sycl::reqd_sub_group_size(kSubGroupSize)]] void operator()(sycl::nd_item<1> item) const {
    const uint32_t local_id = static_cast<uint32_t>(item.get_local_id(0));
    const uint32_t warp_id = local_id / static_cast<uint32_t>(kSubGroupSize);
    const int64_t lane_id = static_cast<int64_t>(local_id % static_cast<uint32_t>(kSubGroupSize));
    const uint32_t work_id_u32 =
        static_cast<uint32_t>(item.get_group(0)) * static_cast<uint32_t>(warps_per_block) + warp_id;
    if (work_id_u32 >= static_cast<uint32_t>(total_works)) {
      return;
    }

    const auto sg = item.get_sub_group();
    const uint32_t num_heads_u32 = static_cast<uint32_t>(num_heads);
    const uint32_t batch_id_u32 = work_id_u32 / num_heads_u32;
    const uint32_t head_id_u32 = work_id_u32 - batch_id_u32 * num_heads_u32;
    const int64_t work_id = static_cast<int64_t>(work_id_u32);
    const int64_t batch_id = static_cast<int64_t>(batch_id_u32);
    const int64_t head_id = static_cast<int64_t>(head_id_u32);
    const scalar_t* input_ptr = q_input + work_id * kHeadDim;
    const int64_t position = static_cast<int64_t>(positions[batch_id]);
    const float* freq_row = rope_cache + position * kRopeDim;

    if constexpr (!IsFp4) {
      uint8_t* output_row = static_cast<uint8_t*>(q_out) + work_id * kHeadDim;
      const float weight_val = static_cast<float>(weight[batch_id * weight_stride_batch + head_id]);

      float data[kVecSize];
#pragma unroll
      for (int i = 0; i < kVecSize; ++i) {
        data[i] = static_cast<float>(input_ptr[lane_id * kVecSize + i]);
      }

      if (lane_id >= (kSubGroupSize - kRopeSize)) {
        const int64_t rope_lane = lane_id - (kSubGroupSize - kRopeSize);
        const float* f = freq_row + rope_lane * kVecSize;
        const float x_real = data[0], x_imag = data[1];
        const float y_real = data[2], y_imag = data[3];
        data[0] = x_real * f[0] - x_imag * f[1];
        data[1] = x_real * f[1] + x_imag * f[0];
        data[2] = y_real * f[2] - y_imag * f[3];
        data[3] = y_real * f[3] + y_imag * f[2];
      }

      {
        const float x0 = data[0] + data[1];
        const float x1 = data[0] - data[1];
        const float x2 = data[2] + data[3];
        const float x3 = data[2] - data[3];
        data[0] = x0 + x2;
        data[1] = x1 + x3;
        data[2] = x0 - x2;
        data[3] = x1 - x3;
      }

#pragma unroll
      for (int mask = 1; mask < kSubGroupSize; mask <<= 1) {
#pragma unroll
        for (int i = 0; i < kVecSize; ++i) {
          const float other = sycl::permute_group_by_xor(sg, data[i], mask);
          data[i] = (lane_id & mask) ? (other - data[i]) : (data[i] + other);
        }
      }

#pragma unroll
      for (int i = 0; i < kVecSize; ++i) {
        data[i] *= kHadamardScale;
      }

      float local_max = sycl::fabs(data[0]);
#pragma unroll
      for (int i = 1; i < kVecSize; ++i) {
        local_max = sycl::fmax(local_max, sycl::fabs(data[i]));
      }
      const float abs_max = sycl::reduce_over_group(sg, local_max, sycl::maximum<float>());
      const float scale = sycl::fmax(1e-4f, abs_max) / at::native::xpu::kFp8E4m3Max;
      const float inv_scale = 1.0f / scale;

      const uint32_t q0 = at::native::xpu::cvt_float_to_fp8_e4m3(data[0] * inv_scale);
      const uint32_t q1 = at::native::xpu::cvt_float_to_fp8_e4m3(data[1] * inv_scale);
      const uint32_t q2 = at::native::xpu::cvt_float_to_fp8_e4m3(data[2] * inv_scale);
      const uint32_t q3 = at::native::xpu::cvt_float_to_fp8_e4m3(data[3] * inv_scale);
      uint8_t* dst = output_row + lane_id * kVecSize;
      if ((reinterpret_cast<uintptr_t>(dst) & 3u) == 0) {
        *reinterpret_cast<uint32_t*>(dst) = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
      } else {
        dst[0] = static_cast<uint8_t>(q0);
        dst[1] = static_cast<uint8_t>(q1);
        dst[2] = static_cast<uint8_t>(q2);
        dst[3] = static_cast<uint8_t>(q3);
      }

      if (lane_id == 0) {
        weights_out[work_id] = weight_val * weight_scale * scale;
      }
    } else {
      auto* q_fp4 = static_cast<int8_t*>(q_out);
      float x0 = static_cast<float>(input_ptr[lane_id]);
      float x1 = static_cast<float>(input_ptr[lane_id + kSubGroupSize]);
      float x2 = static_cast<float>(input_ptr[lane_id + 2 * kSubGroupSize]);
      float x3 = static_cast<float>(input_ptr[lane_id + 3 * kSubGroupSize]);

      const bool is_even_lane = (lane_id & 1) == 0;
      const int64_t rope_pair = lane_id / 2;
      const float x2_peer = sycl::permute_group_by_xor(sg, x2, 1);
      const float x3_peer = sycl::permute_group_by_xor(sg, x3, 1);
      const float x2_real = is_even_lane ? x2 : x2_peer;
      const float x2_imag = is_even_lane ? x2_peer : x2;
      const float x3_real = is_even_lane ? x3 : x3_peer;
      const float x3_imag = is_even_lane ? x3_peer : x3;
      const float x2_cos = freq_row[2 * rope_pair];
      const float x2_sin = freq_row[2 * rope_pair + 1];
      const float x3_cos = freq_row[kRopeDim / 2 + 2 * rope_pair];
      const float x3_sin = freq_row[kRopeDim / 2 + 2 * rope_pair + 1];
      const float x2_rot_real = static_cast<float>(static_cast<scalar_t>(x2_real * x2_cos - x2_imag * x2_sin));
      const float x2_rot_imag = static_cast<float>(static_cast<scalar_t>(x2_real * x2_sin + x2_imag * x2_cos));
      const float x3_rot_real = static_cast<float>(static_cast<scalar_t>(x3_real * x3_cos - x3_imag * x3_sin));
      const float x3_rot_imag = static_cast<float>(static_cast<scalar_t>(x3_real * x3_sin + x3_imag * x3_cos));
      x2 = is_even_lane ? x2_rot_real : x2_rot_imag;
      x3 = is_even_lane ? x3_rot_real : x3_rot_imag;

      float sum0 = x0 + x2;
      float sum1 = x1 + x3;
      float diff0 = x0 - x2;
      float diff1 = x1 - x3;
#pragma unroll
      for (uint32_t mask = 1; mask <= 16; mask <<= 1) {
        const float sum0_other = sycl::permute_group_by_xor(sg, sum0, mask);
        const float sum1_other = sycl::permute_group_by_xor(sg, sum1, mask);
        const float diff0_other = sycl::permute_group_by_xor(sg, diff0, mask);
        const float diff1_other = sycl::permute_group_by_xor(sg, diff1, mask);
        sum0 = (lane_id & mask) ? (sum0_other - sum0) : (sum0 + sum0_other);
        sum1 = (lane_id & mask) ? (sum1_other - sum1) : (sum1 + sum1_other);
        diff0 = (lane_id & mask) ? (diff0_other - diff0) : (diff0 + diff0_other);
        diff1 = (lane_id & mask) ? (diff1_other - diff1) : (diff1 + diff1_other);
      }
      const float vals[kFp4NumGroups] = {
          static_cast<float>(static_cast<scalar_t>((sum0 + sum1) * kHadamardScale)),
          static_cast<float>(static_cast<scalar_t>((sum0 - sum1) * kHadamardScale)),
          static_cast<float>(static_cast<scalar_t>((diff0 + diff1) * kHadamardScale)),
          static_cast<float>(static_cast<scalar_t>((diff0 - diff1) * kHadamardScale))};

      uint8_t scales[kFp4NumGroups];
      int8_t packed[kFp4NumGroups];
#pragma unroll
      for (int g = 0; g < kFp4NumGroups; ++g) {
        quantize_pack_fp4_group(sg, vals[g], lane_id, scales[g], packed[g]);
      }

      if (lane_id == 0) {
#pragma unroll
        for (int g = 0; g < kFp4NumGroups; ++g) {
          q_scale[work_id * kFp4NumGroups + g] = scales[g];
        }
        weights_out[work_id] = static_cast<float>(weight[work_id]) * weight_scale;
      }
      if (is_even_lane) {
        const int64_t row_offset = work_id * kFp4BlockSize + lane_id / 2;
#pragma unroll
        for (int g = 0; g < kFp4NumGroups; ++g) {
          q_fp4[row_offset + g * 16] = packed[g];
        }
      }
    }
  }
};

}  // namespace

SGL_KERNEL_EXPORT void fused_q_indexer_rope_hadamard_quant(
    const at::Tensor& q_input,
    at::Tensor& q_fp8,
    const at::Tensor& weight,
    at::Tensor& weights_out,
    double weight_scale,
    const at::Tensor& rope_cache,
    const at::Tensor& positions) {
  CHECK_INPUT(3, q_input);
  CHECK_DTYPES(q_input, at::kFloat, at::kHalf, at::kBFloat16);
  CHECK_INPUT(3, at::kFloat8_e4m3fn, q_fp8);
  CHECK_INPUT(2, q_input.scalar_type(), weight);
  CHECK_INPUT(3, at::kFloat, weights_out);
  CHECK_INPUT(2, at::kFloat, rope_cache);
  CHECK_INPUT(1, positions);
  CHECK_DTYPES(positions, at::kInt, at::kLong);

  const int64_t batch_size = q_input.size(0);
  const int64_t num_heads = q_input.size(1);
  CHECK_SHAPE(q_input, batch_size, num_heads, kHeadDim);
  CHECK_SAME_SHAPE(q_input, q_fp8);
  CHECK_SHAPE(weight, batch_size, num_heads);
  CHECK_SHAPE(weights_out, batch_size, num_heads, 1);
  CHECK_SHAPE(rope_cache, rope_cache.size(0), kRopeDim);
  CHECK_SHAPE(positions, batch_size);

  if (batch_size == 0 || num_heads == 0) {
    return;
  }

  const int64_t total_works = batch_size * num_heads;
  TORCH_CHECK(
      total_works <= static_cast<int64_t>(UINT32_MAX),
      "fused_q_indexer_rope_hadamard_quant: (batch_size * num_heads) exceeds uint32 range");
  auto queue = at::xpu::getCurrentXPUStream().queue();

  SGL_PERF_SCOPE(
      "fused_q_indexer_rope_hadamard_quant",
      queue,
      static_cast<double>(batch_size) * num_heads * kHeadDim * (q_input.element_size() + 1.0) +
          static_cast<double>(batch_size) * num_heads * (weight.element_size() + 4.0) +
          static_cast<double>(batch_size) * kRopeDim * rope_cache.element_size(),
      static_cast<double>(batch_size) * num_heads * (4.0 * kRopeDim + 16.0 * kHeadDim));

  constexpr int kWarpsPerBlock = kFp8WorkgroupSize / kSubGroupSize;
  const int64_t num_blocks = (total_works + kWarpsPerBlock - 1) / kWarpsPerBlock;

  SYCL_DISPATCH_FLOATING_TYPES_V2(q_input.scalar_type(), "fused_q_indexer_rope_hadamard_quant", [&]() {
    AT_DISPATCH_INDEX_TYPES(positions.scalar_type(), "fused_q_indexer_rope_hadamard_quant", [&]() {
      FusedQIndexerRopeHadamardKernel<scalar_t, index_t, false> kernel{
          static_cast<const scalar_t*>(q_input.data_ptr()),
          q_fp8.data_ptr(),
          nullptr,
          static_cast<const scalar_t*>(weight.data_ptr()),
          weights_out.data_ptr<float>(),
          rope_cache.data_ptr<float>(),
          positions.data_ptr<index_t>(),
          weight.stride(0),
          total_works,
          num_heads,
          kWarpsPerBlock,
          static_cast<float>(weight_scale)};
      sycl_kernel_submit(
          sycl::range<1>(static_cast<size_t>(num_blocks * kFp8WorkgroupSize)),
          sycl::range<1>(kFp8WorkgroupSize),
          queue,
          kernel);
    });
  });
}

SGL_KERNEL_EXPORT std::tuple<at::Tensor, at::Tensor, at::Tensor> fused_q_indexer_rope_hadamard_fp4_quant(
    const at::Tensor& q_input,
    const at::Tensor& weight,
    double weight_scale,
    const at::Tensor& freqs_cis,
    const at::Tensor& positions) {
  const at::Tensor rope_cache =
      freqs_cis.is_complex() ? at::view_as_real(freqs_cis).flatten(-2).contiguous() : freqs_cis;
  CHECK_INPUT(3, q_input);
  CHECK_DTYPES(q_input, at::kHalf, at::kBFloat16);
  CHECK_INPUT(2, q_input.scalar_type(), weight);
  CHECK_INPUT(2, at::kFloat, rope_cache);
  CHECK_INPUT(1, positions);
  CHECK_DTYPES(positions, at::kInt, at::kLong);
  const int64_t batch = q_input.size(0);
  const int64_t heads = q_input.size(1);
  CHECK_SHAPE(q_input, batch, heads, kHeadDim);
  CHECK_SHAPE(weight, batch, heads);
  CHECK_SHAPE(rope_cache, rope_cache.size(0), kRopeDim);
  CHECK_SHAPE(positions, batch);

  at::Tensor q_fp4 = at::empty({batch, heads, kFp4BlockSize}, q_input.options().dtype(at::kChar));
  at::Tensor q_sf = at::empty({batch, heads}, q_input.options().dtype(at::kInt));
  at::Tensor q_scale = q_sf.view(at::kByte).view({batch, heads, kFp4NumGroups});
  at::Tensor weights_out = at::empty({batch, heads, 1}, q_input.options().dtype(at::kFloat));
  if (q_input.numel() == 0) {
    return {q_fp4, q_sf, weights_out};
  }

  const int64_t total_works = batch * heads;
  TORCH_CHECK(
      total_works <= static_cast<int64_t>(UINT32_MAX),
      "fused_q_indexer_rope_hadamard_fp4_quant: (batch * heads) exceeds uint32 range");
  constexpr int kWarpsPerBlock = kFp4WorkgroupSize / kSubGroupSize;
  const int64_t num_blocks = (total_works + kWarpsPerBlock - 1) / kWarpsPerBlock;
  auto queue = at::xpu::getCurrentXPUStream().queue();

  SYCL_DISPATCH_FLOATING_TYPES_V1(q_input.scalar_type(), "fused_q_indexer_rope_hadamard_fp4_quant", [&]() {
    AT_DISPATCH_INDEX_TYPES(positions.scalar_type(), "fused_q_indexer_rope_hadamard_fp4_quant", [&]() {
      FusedQIndexerRopeHadamardKernel<scalar_t, index_t, true> kernel{
          static_cast<const scalar_t*>(q_input.data_ptr()),
          q_fp4.data_ptr(),
          q_scale.data_ptr<uint8_t>(),
          static_cast<const scalar_t*>(weight.data_ptr()),
          weights_out.data_ptr<float>(),
          rope_cache.data_ptr<float>(),
          positions.data_ptr<index_t>(),
          weight.stride(0),
          total_works,
          heads,
          kWarpsPerBlock,
          static_cast<float>(weight_scale)};
      sycl_kernel_submit(
          sycl::range<1>(static_cast<size_t>(num_blocks * kFp4WorkgroupSize)),
          sycl::range<1>(kFp4WorkgroupSize),
          queue,
          kernel);
    });
  });
  return {q_fp4, q_sf, weights_out};
}
