#pragma once

#include <ATen/Dispatch_v2.h>
#include <ATen/xpu/XPUContext.h>

#include <algorithm>
#include <cstdint>
#include <iterator>
#include <stdexcept>
#include <type_traits>

#include "Device.h"
#include "VecUtils.h"
#include "jit/jit_arch.h"  // sgl::jit::Arch, consumed by arch_profile()

#define SYCL_MAX_SUB_GROUP_SIZE device_max_sub_group_size()

#define CHECK_DEVICE(x) TORCH_CHECK(x.is_xpu(), #x " must be on XPU")
#define CHECK_SHAPE(x, ...) \
  TORCH_CHECK(x.sizes() == c10::ArrayRef<int64_t>({__VA_ARGS__}), #x " must have shape (" #__VA_ARGS__ ")")
#define CHECK_CONTIGUOUS(x) TORCH_CHECK(x.is_contiguous(), #x " must be contiguous")
#define CHECK_LAST_DIM_CONTIGUOUS(x) \
  TORCH_CHECK((x).dim() > 0 && (x).stride(-1) == 1, #x " must be contiguous at last dimension")
#define CHECK_DIM(d, x) TORCH_CHECK((x).dim() == (d), #x " must be a " #d "D tensor")

// Fast divmod using uint32_t when numerator fits in 32 bits (avoids slow 64-bit
// software division on Xe GPUs while preserving full int64_t safety).
// Precondition: num >= 0 && den > 0 && den <= UINT32_MAX; when fits_u32 is true, num <= UINT32_MAX.
inline void divmod_idx(int64_t num, int64_t den, bool fits_u32, int64_t& q, int64_t& r) {
  if (fits_u32) {
    const uint32_t n32 = static_cast<uint32_t>(num);
    const uint32_t d32 = static_cast<uint32_t>(den);
    q = static_cast<int64_t>(n32 / d32);
    r = static_cast<int64_t>(n32 % d32);
  } else {
    q = num / den;
    r = num % den;
  }
}

inline bool is_ptr_aligned(const void* ptr, size_t alignment) {
  return (reinterpret_cast<std::uintptr_t>(ptr) % alignment) == 0;
}

// CHECK_ALIGNMENT(positive byte constant, tensor): checks the base pointer only.
#define CHECK_ALIGNMENT(bytes, x) \
  TORCH_CHECK(is_ptr_aligned((x).data_ptr(), (bytes)), #x " must be ", (bytes), "-byte aligned")

#define CHECK_DTYPE(dtype, x) \
  TORCH_CHECK((x).scalar_type() == (dtype), #x " must have dtype ", (dtype), ", got ", (x).scalar_type())

// CHECK_DTYPES(tensor, dtype1, dtype2, ...)
#define CHECK_DTYPES(x, ...)                                                                \
  [&] {                                                                                     \
    const at::ScalarType _allowed[] = {__VA_ARGS__};                                        \
    const auto _actual = (x).scalar_type();                                                 \
    TORCH_CHECK(                                                                            \
        std::find(std::begin(_allowed), std::end(_allowed), _actual) != std::end(_allowed), \
        #x " must have dtype ",                                                             \
        c10::ArrayRef<at::ScalarType>(_allowed),                                            \
        ", got ",                                                                           \
        _actual);                                                                           \
  }()

#define SGL_CHECK_INPUT_SELECT(_1, _2, _3, CHECK, ...) CHECK
#define SGL_CHECK_INPUT_1(CONTIGUOUS, x) \
  do {                                   \
    CHECK_DEVICE(x);                     \
    CONTIGUOUS(x);                       \
  } while (0)
#define SGL_CHECK_INPUT_2(CONTIGUOUS, d, x) \
  do {                                      \
    CHECK_DIM(d, x);                        \
    SGL_CHECK_INPUT_1(CONTIGUOUS, x);       \
  } while (0)
#define SGL_CHECK_INPUT_3(CONTIGUOUS, d, dtype, x) \
  do {                                             \
    SGL_CHECK_INPUT_2(CONTIGUOUS, d, x);           \
    CHECK_DTYPE(dtype, x);                         \
  } while (0)
// CHECK_INPUT(tensor) / CHECK_INPUT(dim, tensor) / CHECK_INPUT(dim, dtype, tensor)
#define CHECK_INPUT(...)                                                                       \
  SGL_CHECK_INPUT_SELECT(__VA_ARGS__, SGL_CHECK_INPUT_3, SGL_CHECK_INPUT_2, SGL_CHECK_INPUT_1) \
  (CHECK_CONTIGUOUS, __VA_ARGS__)
// CHECK_LAST_DIM_CONTIGUOUS_INPUT(tensor) / (dim, tensor) / (dim, dtype, tensor)
#define CHECK_LAST_DIM_CONTIGUOUS_INPUT(...)                                                   \
  SGL_CHECK_INPUT_SELECT(__VA_ARGS__, SGL_CHECK_INPUT_3, SGL_CHECK_INPUT_2, SGL_CHECK_INPUT_1) \
  (CHECK_LAST_DIM_CONTIGUOUS, __VA_ARGS__)

template <typename... Tensors>
inline bool all_same_device(const at::Tensor& first, const Tensors&... rest) {
  const auto dev = first.device();
  return ((rest.device() == dev) && ...);
}

#define CHECK_SAME_DEVICE(first, ...) \
  TORCH_CHECK(all_same_device((first), __VA_ARGS__), #first ", " #__VA_ARGS__ " must be on the same device")

#define CHECK_SAME_SHAPE(a, b) \
  TORCH_CHECK(                 \
      (a).sizes() == (b).sizes(), #a " and " #b " must have the same shape, got ", (a).sizes(), " vs ", (b).sizes())
#define CHECK_EQ(a, b) TORCH_CHECK((a) == (b), "CHECK_EQ(" #a ", " #b ") failed. ", a, " vs ", b)

// Use AT_DISPATCH_* for ATen/c10 types; SYCL_DISPATCH_* only when kernel
// operations require SYCL types (e.g. sycl::vec), not merely because it runs on XPU.
// Project helper: FP32/FP16/BF16, no Double, no SYCL type mapping.
#define AT_DISPATCH_FLOATING_TYPES_V2(TYPE, NAME, ...) \
  AT_DISPATCH_V2(TYPE, NAME, AT_WRAP(__VA_ARGS__), at::kFloat, at::kHalf, at::kBFloat16)

// INPUT_T is an ATen/c10 type; weight_t is INPUT_T or float, not an independent dtype dispatch.
// Other weight dtypes throw. TYPE is evaluated once; callback returns stay inside this expression.
#define AT_DISPATCH_WEIGHT_TYPES(INPUT_T, TYPE, NAME, ...)                                                            \
  [&]() -> decltype(auto) {                                                                                           \
    const auto _weight_type = TYPE;                                                                                   \
    if (_weight_type == c10::CppTypeToScalarType<INPUT_T>::value) {                                                   \
      using weight_t = INPUT_T;                                                                                       \
      return (__VA_ARGS__)();                                                                                         \
    }                                                                                                                 \
    TORCH_CHECK(                                                                                                      \
        _weight_type == at::kFloat, NAME, ": weight dtype must match input dtype or be float32, got ", _weight_type); \
    using weight_t = float;                                                                                           \
    return (__VA_ARGS__)();                                                                                           \
  }()

template <typename T>
struct sycl_type {
  using type = T;
};

template <>
struct sycl_type<at::Half> {
  using type = sycl::half;
};

template <>
struct sycl_type<at::BFloat16> {
  using type = sycl::ext::oneapi::bfloat16;
};

template <typename T>
using sycl_type_t = typename sycl_type<T>::type;

#define SYCL_DISPATCH_BODY(...)                  \
  AT_WRAP([&] {                                  \
    using sycl_scalar_t = sycl_type_t<scalar_t>; \
    return [&] {                                 \
      using scalar_t = sycl_scalar_t;            \
      return (__VA_ARGS__)();                    \
    }();                                         \
  })

// FP16/BF16.
#define SYCL_DISPATCH_FLOATING_TYPES_V1(TYPE, NAME, ...) \
  AT_DISPATCH_REDUCED_FLOATING_TYPES(TYPE, NAME, SYCL_DISPATCH_BODY(__VA_ARGS__))

// FP32/FP16/BF16.
#define SYCL_DISPATCH_FLOATING_TYPES_V2(TYPE, NAME, ...) \
  AT_DISPATCH_FLOATING_TYPES_V2(TYPE, NAME, SYCL_DISPATCH_BODY(__VA_ARGS__))

// FP64/FP32/FP16/BF16.
#define SYCL_DISPATCH_FLOATING_TYPES_V3(TYPE, NAME, ...) \
  AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, TYPE, NAME, SYCL_DISPATCH_BODY(__VA_ARGS__))

#define SGL_DISPATCH_BOOL(BOOL_V, BOOL_NAME, ...)        \
  [&]() -> decltype(auto) {                              \
    if (BOOL_V) {                                        \
      [[maybe_unused]] constexpr bool BOOL_NAME = true;  \
      return (__VA_ARGS__)();                            \
    } else {                                             \
      [[maybe_unused]] constexpr bool BOOL_NAME = false; \
      return (__VA_ARGS__)();                            \
    }                                                    \
  }()

#define SGL_DISPATCH_BOOL2(BOOL_V1, BOOL_NAME1, BOOL_V2, BOOL_NAME2, ...) \
  SGL_DISPATCH_BOOL(                                                      \
      BOOL_V1, BOOL_NAME1, [&]() -> decltype(auto) { return SGL_DISPATCH_BOOL(BOOL_V2, BOOL_NAME2, __VA_ARGS__); })

#define SGL_DISPATCH_BOOL3(BOOL_V1, BOOL_NAME1, BOOL_V2, BOOL_NAME2, BOOL_V3, BOOL_NAME3, ...) \
  SGL_DISPATCH_BOOL(BOOL_V1, BOOL_NAME1, [&]() -> decltype(auto) {                             \
    return SGL_DISPATCH_BOOL2(BOOL_V2, BOOL_NAME2, BOOL_V3, BOOL_NAME3, __VA_ARGS__);          \
  })

#define _SGL_DISPATCH_VEC_CASE(W, ...)   \
  if constexpr (_max_vec >= (W)) {       \
    if (_vec == (W)) {                   \
      constexpr uint32_t VEC_SIZE = (W); \
      return (__VA_ARGS__)();            \
    }                                    \
  }

// Dispatch VEC over power-of-two widths in [1, MAX_VEC], pruning widths above MAX_VEC at compile time.
// Wrapped in a generic lambda taking integral_constant so _max_vec is value-dependent and
// discarded `if constexpr` branches do not instantiate unreachable SYCL kernels ([stmt.if]/2).
#define DISPATCH_ALIGNED_VEC_SIZE(MAX_VEC, VEC, ...)                                      \
  [&](auto _max_vec_tag) {                                                                \
    constexpr uint32_t _max_vec = decltype(_max_vec_tag)::value;                          \
    static_assert(                                                                        \
        _max_vec >= 1 && _max_vec <= 16 && (_max_vec & (_max_vec - 1)) == 0,              \
        "MAX_VEC must be a power of two in [1, 16]");                                     \
    const auto _vec = (VEC);                                                              \
    _SGL_DISPATCH_VEC_CASE(16, __VA_ARGS__)                                               \
    _SGL_DISPATCH_VEC_CASE(8, __VA_ARGS__)                                                \
    _SGL_DISPATCH_VEC_CASE(4, __VA_ARGS__)                                                \
    _SGL_DISPATCH_VEC_CASE(2, __VA_ARGS__)                                                \
    _SGL_DISPATCH_VEC_CASE(1, __VA_ARGS__)                                                \
    TORCH_CHECK(false, "Unsupported vector size: ", _vec, " (max_vec = ", _max_vec, ")"); \
  }(std::integral_constant<uint32_t, (MAX_VEC)>{})

#define _SGL_DISPATCH_VEC_CASE_NO2(MAX_VEC, W, ...) \
  if constexpr ((MAX_VEC) >= (W)) {                 \
    if constexpr (_max_vec >= (W)) {                \
      if (_vec == (W)) {                            \
        constexpr uint32_t VEC_SIZE = (W);          \
        return (__VA_ARGS__)();                     \
      }                                             \
    }                                               \
  }

// Variant of DISPATCH_ALIGNED_VEC_SIZE that prunes VEC_SIZE == 2 (clamping 2 -> 1)
// and guards MAX_VEC at outer template substitution time as well.
#define DISPATCH_ALIGNED_VEC_SIZE_NO_VEC2(MAX_VEC, VEC, ...)                              \
  [&](auto _max_vec_tag) {                                                                \
    constexpr uint32_t _max_vec = decltype(_max_vec_tag)::value;                          \
    static_assert(                                                                        \
        _max_vec >= 1 && _max_vec <= 16 && (_max_vec & (_max_vec - 1)) == 0,              \
        "MAX_VEC must be a power of two in [1, 16]");                                     \
    const auto _raw_vec = (VEC);                                                          \
    const auto _vec = (_raw_vec == 2) ? decltype(_raw_vec)(1) : _raw_vec;                 \
    _SGL_DISPATCH_VEC_CASE_NO2(MAX_VEC, 16, __VA_ARGS__)                                  \
    _SGL_DISPATCH_VEC_CASE_NO2(MAX_VEC, 8, __VA_ARGS__)                                   \
    _SGL_DISPATCH_VEC_CASE_NO2(MAX_VEC, 4, __VA_ARGS__)                                   \
    _SGL_DISPATCH_VEC_CASE_NO2(MAX_VEC, 1, __VA_ARGS__)                                   \
    TORCH_CHECK(false, "Unsupported vector size: ", _vec, " (max_vec = ", _max_vec, ")"); \
  }(std::integral_constant<uint32_t, (MAX_VEC)>{})

#define CUTLASS_CHECK(status)                                                       \
  {                                                                                 \
    cutlass::Status error = status;                                                 \
    TORCH_CHECK(error == cutlass::Status::kSuccess, cutlassGetStatusString(error)); \
  }

// BF16 MoE grouped-GEMM tile-selection cutoff. Python mirrors this threshold
// when choosing the BF16 fused-activation path; update both when retuning.
constexpr int64_t MOE_GROUPED_GEMM_SMALL_WEIGHT_THRESHOLD = int64_t(4096) * 4096;

static inline void barrier() {
  // Compiler + hardware memory fence for work-group–level synchronization.
  asm volatile("lsc_fence.ugm.none.group\n" ::: "memory");
  asm volatile("barrier\n" ::: "memory");
}

// Runtime-JIT architecture code (== static_cast<int>(sgl::jit::Arch); the value
// selects the arch_profile used when compiling a kernel). Returned as int so
// callers pass it straight into the launch entry points.
static inline int jit_arch_code(DeviceId device_index = -1) {
  if (is_bmg(device_index)) {
    return static_cast<int>(sgl::jit::Arch::BMG);
  }
  // if (is_xe3p(device_index)) {
  //   return static_cast<int>(sgl::jit::Arch::XE3P);  // Xe35, when JIT profile is enabled
  // }
  // Unknown architecture: fail loudly instead of silently compiling BMG
  // device code, which would produce wrong results at runtime.
  TORCH_CHECK(
      false,
      "Runtime-JIT does not support this XPU architecture yet. "
      "Set SGLANG_DISABLE_SYCL_JIT=1 or rebuild with USE_SYCL_JIT=OFF to "
      "use the AOT kernels.");
  return static_cast<int>(sgl::jit::Arch::BMG);  // unreachable
}

template <typename T, typename std::enable_if<std::is_integral<T>::value, int>::type = 0>
inline T div_up(T x, T y) {
  return (x + y - 1) / y;
}

// Reciprocal with zero check. If x is zero, return zero; else return 1/x.
template <typename T>
inline T safe_recip(T x) {
  const auto nz = (x != T(0));
  const T safe_d = sycl::select(T(1), x, nz);
  const T inv = sycl::native::recip(safe_d);
  return sycl::select(T(0), inv, nz);
}
