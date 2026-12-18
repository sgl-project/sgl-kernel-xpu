#pragma once

#include <cstdint>
#include <sycl/sycl.hpp>

namespace at::native::xpu {

inline uint8_t castToUE8M0(float x) {
  uint32_t bits = sycl::bit_cast<uint32_t>(x);
  uint32_t exp = (bits >> 23) & 0xFF;
  uint32_t round_up = (bits & 0x7FFFFF) != 0 ? 1 : 0;
  return static_cast<uint8_t>(exp + round_up);
}

inline float invScaleUE8M0(uint8_t ue8m0) {
  if (ue8m0 >= 254) return 0.0f;
  uint32_t inv_exp = 254 - ue8m0;
  uint32_t inv_bits = inv_exp << 23;
  return sycl::bit_cast<float>(inv_bits);
}

// Fast branchless IEEE-754 FP32 -> FP8 E4M3FN (round-to-nearest-even) for
// finite inputs already clamped to [-448.0f, 448.0f].
inline uint8_t cvt_float_to_fp8_e4m3(float x) {
  const uint32_t bits = sycl::bit_cast<uint32_t>(x);
  const uint32_t sign = (bits >> 24) & 0x80u;
  const uint32_t abs_bits = bits & 0x7FFFFFFFu;
  const uint32_t sub = sycl::bit_cast<uint32_t>(sycl::bit_cast<float>(abs_bits) + 16384.0f) - 0x46800000u;
  const uint32_t norm = ((abs_bits - 0x3C000000u) + 0x0007FFFFu + ((abs_bits >> 20) & 1u)) >> 20;
  const uint32_t body = (abs_bits < 0x3C800000u) ? sub : norm;
  return static_cast<uint8_t>(sign | body);
}

}  // namespace at::native::xpu
