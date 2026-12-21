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

// Biased exponent of the ue8m0 scale 2^ceil(log2(amax / 448)) for amax >= 0, i.e.
// castToUE8M0(amax / 448) without the division, which fast-math may turn into an
// inexact reciprocal multiply: 448 = 1.75 * 2^8, so the quotient's exponent is amax's
// minus 8, plus one when amax's mantissa exceeds 1.75. Callers clamp the result.
inline int32_t castToUE8M0DivFp8E4M3Max(float amax) {
  const uint32_t bits = sycl::bit_cast<uint32_t>(amax);
  return static_cast<int32_t>(bits >> 23) - 8 + static_cast<int32_t>((bits & 0x7FFFFFu) > 0x600000u);
}

// fp32 -> float8_e4m3fn bits, round to nearest even, saturating at +-448; NaN / inf
// are not handled. Bit-exact with torch's `.to(torch.float8_e4m3fn)`. Integer-only:
// the hardware converts only from fp16 / bf16 (fp32 -> fp16 -> e4m3 rounds twice),
// and cutlass::float_e4m3_t's branchy software path made the FlashMLA KV store
// ~2x slower.
inline uint8_t castToFp8E4M3RN(float x) {
  const uint32_t bits = sycl::bit_cast<uint32_t>(x);
  const uint8_t sign = static_cast<uint8_t>((bits >> 24) & 0x80u);
  const uint32_t a = bits & 0x7FFFFFFFu;
  if (a >= 0x43E00000u) {  // |x| >= 448
    return sign | 0x7Eu;
  }
  const int32_t exp = static_cast<int32_t>(a >> 23) - 127;
  const uint32_t mant = a & 0x7FFFFFu;
  uint32_t code = 0;
  if (exp >= -6) {
    // Normal: keep 3 mantissa bits; a carry out of the mantissa bumps the exponent.
    const uint32_t q = mant >> 20;
    const uint32_t rem = mant & 0xFFFFFu;
    code = ((static_cast<uint32_t>(exp + 7) << 3) | q) + ((rem > 0x80000u) || (rem == 0x80000u && (q & 1u)));
  } else if (exp >= -126) {
    // Subnormal e4m3, multiples of 2^-9: x * 2^9 = (mant | 1 << 23) * 2^(exp - 14).
    const int32_t shift = 14 - exp;  // >= 21
    if (shift < 32) {
      const uint32_t m = mant | 0x800000u;
      const uint32_t q = m >> shift;
      const uint32_t rem = m & ((1u << shift) - 1u);
      const uint32_t half = 1u << (shift - 1);
      code = q + ((rem > half) || (rem == half && (q & 1u)));
    }
  }
  return sign | static_cast<uint8_t>(code);
}

}  // namespace at::native::xpu
