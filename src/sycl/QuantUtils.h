#pragma once

#include <cutlass/float8.h>

#include <cstdint>
#include <sycl/sycl.hpp>
#include <type_traits>

namespace at::native::xpu {

constexpr float kFp8E4m3Max = 448.0f;

// TODO(Xe35): On Xe35 (SYCL_INTEL_TARGET >= 35), consider switching to cute::Xe_Quantize_Optimized
// (native HF->E4M3 fcvt). Xe2 has no hardware FP8 fcvt instruction, so software conversion is required.
template <typename OutT = uint8_t>
inline OutT cvt_float_to_fp8_e4m3(float x) {
  x = sycl::fmax(sycl::fmin(x, kFp8E4m3Max), -kFp8E4m3Max);
  const cutlass::float_e4m3_t fp8 = static_cast<cutlass::float_e4m3_t>(x);
  if constexpr (std::is_same_v<OutT, cutlass::float_e4m3_t>) {
    return fp8;
  } else {
    return sycl::bit_cast<OutT>(fp8);
  }
}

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

// Biased exponent of the ue8m0 scale 2^ceil(log2(amax / 448)) for amax >= 0, i.e.
// castToUE8M0(amax / 448) without the division, which fast-math may turn into an
// inexact reciprocal multiply: 448 = 1.75 * 2^8, so the quotient's exponent is amax's
// minus 8, plus one when amax's mantissa exceeds 1.75. Callers clamp the result.
inline int32_t castToUE8M0DivFp8E4M3Max(float amax) {
  const uint32_t bits = sycl::bit_cast<uint32_t>(amax);
  return static_cast<int32_t>(bits >> 23) - 8 + static_cast<int32_t>((bits & 0x7FFFFFu) > 0x600000u);
}

// Branchless fp32 -> float8_e4m3fn bits, round to nearest even, saturating at +-448;
// NaN / inf are not handled. Bit-exact with torch's `.to(torch.float8_e4m3fn)`.
inline uint8_t castToFp8E4M3RN(float x) {
  const uint32_t bits = sycl::bit_cast<uint32_t>(x);
  const uint32_t sign = (bits >> 24) & 0x80u;
  const uint32_t abs_bits = sycl::min(bits & 0x7FFFFFFFu, 0x43E00000u);
  const uint32_t sub = sycl::bit_cast<uint32_t>(sycl::bit_cast<float>(abs_bits) + 16384.0f) - 0x46800000u;
  const uint32_t norm = ((abs_bits - 0x3C000000u) + 0x0007FFFFu + ((abs_bits >> 20) & 1u)) >> 20;
  const uint32_t body = (abs_bits < 0x3C800000u) ? sub : norm;
  return static_cast<uint8_t>(sign | body);
}

}  // namespace at::native::xpu
