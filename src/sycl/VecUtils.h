#pragma once

#include <ATen/core/Tensor.h>
#include <c10/util/Exception.h>

#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <optional>

// Compile-time per-work-item vector load/store width limit in bytes (128-bit).
// Kept compile-time rather than queried at runtime because kernel dispatch sets
// and template instantiations are bounded by this width, and driver-reported
// preferred_vector_width does not reliably reflect optimal LSC vector width
// (e.g. float reports 1 on B60). Gate by SYCL_INTEL_TARGET here if a future
// architecture widens this alongside its kernel dispatch sets.
inline constexpr int kArchMaxVecBytes = 16;

inline constexpr int max_vec_size_for_bytes(size_t elem_size) {
  return static_cast<int>(kArchMaxVecBytes / elem_size);
}

template <typename T>
inline constexpr int max_vec_size() {
  return max_vec_size_for_bytes(sizeof(T));
}

// Helper for std::initializer_list to accept both `at::Tensor` and `std::optional<at::Tensor>`.
struct OptTensorRef {
  const at::Tensor* ptr = nullptr;
  OptTensorRef() = default;
  OptTensorRef(const at::Tensor& t) : ptr(t.defined() ? &t : nullptr) {}
  OptTensorRef(const std::optional<at::Tensor>& t) : ptr(t && t->defined() ? &*t : nullptr) {}
};

// Largest power-of-two V <= max_vec such that for every defined tensor:
//   1. ndim > 0 and innermost stride is 1 when size(-1) > 1;
//   2. data_ptr is aligned to V * element_size bytes;
//   3. all outer strides (dim < ndim - 1 with size(dim) > 1) are multiples of V;
//   4. when has_tail is false, innermost size(-1) is a multiple of V (covering 1D and batch == 1).
// Falls back to 1 when no wider width is valid.
inline int get_vec_size(int max_vec, std::initializer_list<OptTensorRef> tensors, bool has_tail = false) {
  TORCH_INTERNAL_ASSERT(
      max_vec >= 1 && (max_vec & (max_vec - 1)) == 0, "max_vec must be a positive power of two, got ", max_vec);
  int v = max_vec;
  for (const OptTensorRef& ref : tensors) {
    if (v <= 1) return 1;
    const at::Tensor* t = ref.ptr;
    if (t == nullptr) continue;

    const int64_t ndim = t->dim();
    if (ndim == 0 || (t->size(ndim - 1) > 1 && t->stride(ndim - 1) != 1)) return 1;

    const uintptr_t addr = reinterpret_cast<uintptr_t>(t->data_ptr());
    const size_t elem_size = t->element_size();
    while (v > 1 && addr % (v * elem_size) != 0)
      v >>= 1;

    uint64_t mask = !has_tail ? static_cast<uint64_t>(t->size(ndim - 1)) : 0;
    for (int64_t d = 0; d < ndim - 1; ++d) {
      if (t->size(d) > 1) mask |= static_cast<uint64_t>(t->stride(d));
    }
    while (v > 1 && (mask & (v - 1)) != 0)
      v >>= 1;
  }
  return v > 1 ? v : 1;
}

template <typename T>
inline int get_vec_size(std::initializer_list<OptTensorRef> tensors, bool has_tail = false) {
  return get_vec_size(max_vec_size<T>(), tensors, has_tail);
}
