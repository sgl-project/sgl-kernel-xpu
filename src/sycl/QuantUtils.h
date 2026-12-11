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

}  // namespace at::native::xpu
