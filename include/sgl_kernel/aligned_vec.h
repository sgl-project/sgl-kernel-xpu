#pragma once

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
};

static_assert(sizeof(aligned_vec<float, 4>) == 16 && alignof(aligned_vec<float, 4>) == 16);
