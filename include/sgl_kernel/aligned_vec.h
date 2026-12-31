#pragma once

#include <cstdint>

// Fixed-size aligned array for wide vector loads/stores; sizeof(T) * N must be a
// power of two, and pointer alignment and bounds remain the caller's responsibility.
template <typename T, int N>
struct alignas(sizeof(T) * N) aligned_vec {
  T val[N];

  T& operator[](int index) {
    return val[index];
  }

  const T& operator[](int index) const {
    return val[index];
  }

  static inline aligned_vec zero() {
    aligned_vec out{};
    return out;
  }

  static inline aligned_vec fill(T v) {
    aligned_vec out;
#pragma unroll
    for (int i = 0; i < N; ++i) {
      out.val[i] = v;
    }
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

  template <typename U>
  inline aligned_vec<U, N> cast() const {
    aligned_vec<U, N> out;
#pragma unroll
    for (int i = 0; i < N; ++i) {
      out.val[i] = static_cast<U>(val[i]);
    }
    return out;
  }

  static inline aligned_vec load(const T* ptr) {
    if constexpr (sizeof(T) * N == 16) {
      using raw_t = uint32_t __attribute__((vector_size(16)));
      return __builtin_bit_cast(aligned_vec, *reinterpret_cast<const raw_t*>(ptr));
    } else {
      return *reinterpret_cast<const aligned_vec*>(ptr);
    }
  }

  inline void store(T* ptr) const {
    if constexpr (sizeof(T) * N == 16) {
      using raw_t = uint32_t __attribute__((vector_size(16)));
      *reinterpret_cast<raw_t*>(ptr) = __builtin_bit_cast(raw_t, *this);
    } else {
      *reinterpret_cast<aligned_vec*>(ptr) = *this;
    }
  }

  inline aligned_vec& operator+=(const aligned_vec& rhs) {
#pragma unroll
    for (int i = 0; i < N; ++i) {
      val[i] += rhs.val[i];
    }
    return *this;
  }

  inline aligned_vec operator+(const aligned_vec& rhs) const {
    aligned_vec out;
#pragma unroll
    for (int i = 0; i < N; ++i) {
      out.val[i] = val[i] + rhs.val[i];
    }
    return out;
  }

  inline aligned_vec operator*(const aligned_vec& rhs) const {
    aligned_vec out;
#pragma unroll
    for (int i = 0; i < N; ++i) {
      out.val[i] = val[i] * rhs.val[i];
    }
    return out;
  }

  static inline aligned_vec fma(const aligned_vec& a, const aligned_vec& b, const aligned_vec& c) {
    aligned_vec out;
#pragma unroll
    for (int i = 0; i < N; ++i) {
      out.val[i] = a.val[i] * b.val[i] + c.val[i];
    }
    return out;
  }

  template <typename Fn>
  inline aligned_vec apply(Fn&& fn) const {
    aligned_vec out;
#pragma unroll
    for (int i = 0; i < N; ++i) {
      out.val[i] = fn(val[i]);
    }
    return out;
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
