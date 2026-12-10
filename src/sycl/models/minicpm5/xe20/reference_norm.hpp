// SPDX-License-Identifier: Apache-2.0
#pragma once

// Compute all rows with BF16 residual rounding and a fixed reduction order.
enum class NormOutput { RowMajor, PackedProjection };

template <int Rows, bool RoundResidual, bool B1Workgroup = false, NormOutput Output = NormOutput::RowMajor>
inline void reference_norm(
    sycl::nd_item<1> item,
    const scalar_t* input,
    const scalar_t* residual,
    const scalar_t* weight,
    scalar_t* output,
    float* partial,
    const int64_t* slots,
    uint32_t* packed = nullptr) {
  static_assert(H == Local * 4 && Rows <= 8);
  const int lid = item.get_local_linear_id();
  if constexpr (Rows == 1 && B1Workgroup) {
    static_assert(Output == NormOutput::RowMajor);
    // The single-row path keeps four residual values in registers
    // and performs one work-group reduction.
    const bool active = slots[0] >= 0;
    float value[4], sum = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int k = lid * 4 + i;
      value[i] = active ? float(input[k]) : 0.f;
      if constexpr (RoundResidual)
        if (active && residual) value[i] = float(scalar_t(value[i] + float(residual[k])));
      sum += value[i] * value[i];
    }
    sum = sycl::reduce_over_group(item.get_group(), sum, sycl::plus<float>());
    const float scale = sycl::rsqrt(sum / H + 1e-6f);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int k = lid * 4 + i;
      output[k] = scalar_t(value[i] * scale * float(weight[k]));
    }
    return;
  }
  const auto sg = item.get_sub_group();
  const int s = sg.get_group_linear_id(), lane = sg.get_local_linear_id();
#pragma unroll 1
  for (int r = 0; r < Rows; ++r) {
    const bool active = slots[r] >= 0;
    float sum = 0.f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int index = r * H + lid * 4 + j;
      float value = active ? float(input[index]) : 0.f;
      if constexpr (RoundResidual)
        if (active && residual) value = float(scalar_t(value + float(residual[index])));
      output[index] = scalar_t(value);
      sum += value * value;
    }
    sum = sycl::reduce_over_group(sg, sum, sycl::plus<float>());
    if (lane == 0) partial[r * Subgroups + s] = sum;
  }
  wg_bar(item.get_group());
  if (lid < Rows) {
    float sum = 0.f;
#pragma unroll 1
    for (int i = 0; i < Subgroups; ++i)
      sum += partial[lid * Subgroups + i];
    partial[Rows * Subgroups + lid] = sycl::rsqrt(sum / H + 1e-6f);
  }
  wg_bar(item.get_group());
#pragma unroll 1
  for (int r = 0; r < Rows; ++r) {
    const float scale = partial[Rows * Subgroups + r];
    if constexpr (Output == NormOutput::PackedProjection) {
      const int column = lid * 4;
      const int index = (column / 16 * Rows + r) * 8 + column % 16 / 2;
      const auto normalized = [&](int k) { return scalar_t(float(output[r * H + k]) * scale * float(weight[k])); };
      packed[index] = pack16(normalized(column), normalized(column + 1));
      packed[index + 1] = pack16(normalized(column + 2), normalized(column + 3));
    } else {
#pragma unroll
      for (int j = 0; j < 4; ++j)
        output[r * H + lid * 4 + j] = scalar_t(float(output[r * H + lid * 4 + j]) * scale * float(weight[lid * 4 + j]));
    }
  }
}
