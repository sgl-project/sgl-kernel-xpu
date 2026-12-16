#pragma once

#include <cstdint>
#include <sycl/sycl.hpp>
#include <type_traits>

namespace sgl_sycl {

// Subgroup XOR butterfly reduction with compile-time constant masks (16, 8, 4, 2, 1)
// so IGC lowers each shuffle to a single hardware register swizzle.
// Reduces across a power-of-2 logical group of `width` lanes (width in [1, 32]).
template <typename Op, typename State>
inline void subgroup_reduce_xor(sycl::sub_group sg, State& state, int width = 32) {
  auto step = [&](auto mask_tag) {
    constexpr uint32_t kMask = decltype(mask_tag)::value;
    if (width > static_cast<int>(kMask)) {
      State other = Op::shuffle(sg, state, kMask);
      Op::combine(state, other);
    }
  };
  step(std::integral_constant<uint32_t, 16>{});
  step(std::integral_constant<uint32_t, 8>{});
  step(std::integral_constant<uint32_t, 4>{});
  step(std::integral_constant<uint32_t, 2>{});
  step(std::integral_constant<uint32_t, 1>{});
}

// Strided subgroup XOR butterfly reduction across lanes spaced by `stride` (power of 2 in [1, 32]),
// using masks 16, 8, ..., stride (e.g., reducing across G groups when each group spans `stride` lanes).
template <typename Op, typename State>
inline void subgroup_reduce_xor_strided(sycl::sub_group sg, State& state, int stride) {
  auto step = [&](auto mask_tag) {
    constexpr uint32_t kMask = decltype(mask_tag)::value;
    if (stride <= static_cast<int>(kMask)) {
      State other = Op::shuffle(sg, state, kMask);
      Op::combine(state, other);
    }
  };
  step(std::integral_constant<uint32_t, 16>{});
  step(std::integral_constant<uint32_t, 8>{});
  step(std::integral_constant<uint32_t, 4>{});
  step(std::integral_constant<uint32_t, 2>{});
  step(std::integral_constant<uint32_t, 1>{});
}

// Scalar max reduction trait.
struct MaxOp {
  static inline float shuffle(sycl::sub_group sg, float v, uint32_t mask) {
    return sycl::permute_group_by_xor(sg, v, mask);
  }
  static inline void combine(float& a, float b) {
    a = sycl::fmax(a, b);
  }
};

// Scalar sum reduction trait.
struct SumOp {
  static inline float shuffle(sycl::sub_group sg, float v, uint32_t mask) {
    return sycl::permute_group_by_xor(sg, v, mask);
  }
  static inline void combine(float& a, float b) {
    a += b;
  }
};

// Top-2 largest values reduction trait (maintains top1 >= top2).
struct Top2State {
  float top1;
  float top2;
};

struct Top2Op {
  static inline Top2State shuffle(sycl::sub_group sg, Top2State s, uint32_t mask) {
    return {sycl::permute_group_by_xor(sg, s.top1, mask), sycl::permute_group_by_xor(sg, s.top2, mask)};
  }
  static inline void combine(Top2State& a, Top2State b) {
    const float new1 = sycl::fmax(a.top1, b.top1);
    a.top2 = sycl::fmax(sycl::fmin(a.top1, b.top1), sycl::fmax(a.top2, b.top2));
    a.top1 = new1;
  }
};

// ArgMax reduction trait with lower-index tie-breaking.
struct ArgMaxState {
  float val;
  int idx;
};

struct ArgMaxOp {
  static inline ArgMaxState shuffle(sycl::sub_group sg, ArgMaxState s, uint32_t mask) {
    return {sycl::permute_group_by_xor(sg, s.val, mask), sycl::permute_group_by_xor(sg, s.idx, mask)};
  }
  static inline void combine(ArgMaxState& a, ArgMaxState b) {
    if (b.val > a.val || (b.val == a.val && b.idx < a.idx)) {
      a = b;
    }
  }
};

// ArgMax reduction trait carrying an auxiliary payload (e.g., unbiased weight alongside biased score).
struct WeightedArgMaxState {
  float val;
  float weight;
  int idx;
};

struct WeightedArgMaxOp {
  static inline WeightedArgMaxState shuffle(sycl::sub_group sg, WeightedArgMaxState s, uint32_t mask) {
    return {
        sycl::permute_group_by_xor(sg, s.val, mask),
        sycl::permute_group_by_xor(sg, s.weight, mask),
        sycl::permute_group_by_xor(sg, s.idx, mask)};
  }
  static inline void combine(WeightedArgMaxState& a, WeightedArgMaxState b) {
    if (b.val > a.val || (b.val == a.val && b.idx < a.idx)) {
      a = b;
    }
  }
};

}  // namespace sgl_sycl
