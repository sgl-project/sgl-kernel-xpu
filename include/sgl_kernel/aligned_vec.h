#pragma once

#include <cstdint>

// Fixed-size aligned array for wide vector loads/stores; sizeof(T) * N must be a
// power of two, and pointer alignment and bounds remain the caller's responsibility.
template <typename T, int N>
struct alignas(sizeof(T) * N) aligned_vec {
  static constexpr int kSize = N;
  static constexpr int kBytes = sizeof(T) * N;

  T val[N];

  T& operator[](int index) {
    return val[index];
  }

  const T& operator[](int index) const {
    return val[index];
  }

  static inline aligned_vec fill(T v) {
    aligned_vec out;
#pragma unroll
    for (int i = 0; i < N; ++i) {
      out.val[i] = v;
    }
    return out;
  }

  static inline aligned_vec zero() {
    aligned_vec out{};
    return out;
  }

  template <typename U>
  static inline aligned_vec cast_from(const U* src) {
    aligned_vec out;
#pragma unroll
    for (int i = 0; i < N; ++i) {
      out.val[i] = static_cast<T>(src[i]);
    }
    return out;
  }

  static inline aligned_vec load(const T* ptr) {
    return *reinterpret_cast<const aligned_vec*>(ptr);
  }

  inline void store(T* ptr) const {
    *reinterpret_cast<aligned_vec*>(ptr) = *this;
  }
};

static_assert(sizeof(aligned_vec<float, 4>) == 16 && alignof(aligned_vec<float, 4>) == 16);
static_assert(sizeof(aligned_vec<uint8_t, 16>) == 16 && alignof(aligned_vec<uint8_t, 16>) == 16);
static_assert(sizeof(aligned_vec<int8_t, 16>) == 16 && alignof(aligned_vec<int8_t, 16>) == 16);
static_assert(sizeof(aligned_vec<uint16_t, 8>) == 16 && alignof(aligned_vec<uint16_t, 8>) == 16);

template <typename T, int N>
inline aligned_vec<T, N> load_aligned(const T* ptr) {
  return aligned_vec<T, N>::load(ptr);
}

template <typename T, int N>
inline void store_aligned(T* ptr, const aligned_vec<T, N>& v) {
  v.store(ptr);
}
