// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "runtime.hpp"

namespace sgl_kernel::minicpm5::xe20::MINICPM5_MONO_NAMESPACE {

template <int Rows, int K, bool Permuted = false>
inline void pack_projection_input(sycl::nd_item<1> item, const scalar_t* input, int64_t stride, uint32_t* packed) {
  for (int index = item.get_local_linear_id(); index < (K / 16) * Rows * 8; index += Local) {
    const int row = index / 8 % Rows, tile = index / (Rows * 8);
    const int pair = 2 * (index % 8);
    const int position = Permuted ? (pair & ~3) | ((pair >> 1) & 1) : pair;
    const int column = tile * 16 + position;
    packed[index] = pack16(input[row * stride + column], input[row * stride + column + (Permuted ? 2 : 1)]);
  }
}

template <int Rows>
inline UInt4 projection_a(const uint32_t* packed, int tile, int lane) {
  UInt4 result{};
  // DPAS consumes a subgroup matrix. Keep operand loads converged: repeat1
  // ignores the second row, whose lanes can safely mirror row0 here.
#pragma unroll
  for (int word = 0; word < (Rows + 1) / 2; ++word) {
    const int row = operand_row(lane, word) % Rows;
    result[word] = packed[tile * Rows * 8 + row * 8 + lane % 8];
  }
  return result;
}

}  // namespace sgl_kernel::minicpm5::xe20::MINICPM5_MONO_NAMESPACE
