// SPDX-License-Identifier: Apache-2.0
//
// Xe2 DPAS and 2D block-load primitives of the decode stages.
#pragma once
#include "sgl_kernel/stage/xe20/common.hpp"

namespace sgl_kernel::stage::xe20 {

// ---- Xe2 DPAS + 2D block loads (inline vISA / IGC builtins, as the sycl-tla
// arch primitives): joint_matrix element access (get_wi_data) does not build
// with IGC 2.38.
#if defined(__clang__)
typedef float v8f __attribute__((ext_vector_type(8)));
typedef unsigned int v8u __attribute__((ext_vector_type(8)));
typedef unsigned int v16u __attribute__((ext_vector_type(16)));
typedef unsigned int v32u __attribute__((ext_vector_type(32)));
typedef unsigned int v4u __attribute__((ext_vector_type(4)));
typedef int v2i __attribute__((ext_vector_type(2)));
#else
// the host compiler pass (g++) parses the kernels too: a stand-in with the
// operations they use
template <typename T, int N>
struct hvec {
  T v[N];
  hvec() = default;
  explicit hvec(T x) {
    for (int i = 0; i < N; ++i)
      v[i] = x;
  }
  T& operator[](int i) {
    return v[i];
  }
  const T& operator[](int i) const {
    return v[i];
  }
  hvec& operator+=(const hvec& o) {
    for (int i = 0; i < N; ++i)
      v[i] += o.v[i];
    return *this;
  }
  hvec operator*(T s) const {
    hvec r;
    for (int i = 0; i < N; ++i)
      r.v[i] = v[i] * s;
    return r;
  }
};
using v8f = hvec<float, 8>;
using v8u = hvec<unsigned int, 8>;
using v16u = hvec<unsigned int, 16>;
using v32u = hvec<unsigned int, 32>;
using v4u = hvec<unsigned int, 4>;
using v2i = hvec<int, 2>;
#endif
#ifdef __SYCL_DEVICE_ONLY__
extern "C" SYCL_EXTERNAL v8u __builtin_IB_subgroup_block_read_flat_transpose_u32_k8(
    intptr_t base, int width_m1, int height_m1, int pitch_m1, v2i xy);
extern "C" SYCL_EXTERNAL v8u __builtin_IB_subgroup_block_read_flat_transform_u16_k16(
    intptr_t base, int width_m1, int height_m1, int pitch_m1, v2i xy);
extern "C" SYCL_EXTERNAL v8u __builtin_IB_subgroup_block_read_flat_transform_u8_k32(
    intptr_t base, int width_m1, int height_m1, int pitch_m1, v2i xy);
extern "C" SYCL_EXTERNAL v16u __builtin_IB_subgroup_block_read_flat_transform_u8_k32v2(
    intptr_t base, int width_m1, int height_m1, int pitch_m1, v2i xy);
extern "C" SYCL_EXTERNAL v32u __builtin_IB_subgroup_block_read_flat_transform_u8_k32v4(
    intptr_t base, int width_m1, int height_m1, int pitch_m1, v2i xy);
#endif
// Routed-expert weights in Layout-B (sgl_kernel.prepare_moe_weights, as the
// Xe2 MoE GEMMs read them): an expert's fp8 [N][K] matrix stored as K rows of
// N bytes. 16 columns n0 + lane x 32 K rows k0 .. +31 -> lo, hi: this lane's
// column, K k0 .. +15 and k0 + 16 .. +31 (byte i of a dword = K row 4 * dword
// + i), the same registers as two 16-B loads of a row of the [N][K] layout.
// base: the expert's matrix (64-B aligned), pitch: N bytes, rows: K.
inline void ld_kcols(sycl::uint4& lo, sycl::uint4& hi, const uint8_t* base, int pitch, int rows, int n0, int k0) {
#ifdef __SYCL_DEVICE_ONLY__
  const v8u r = __builtin_IB_subgroup_block_read_flat_transform_u8_k32(
      (intptr_t)base, pitch - 1, rows - 1, pitch - 1, v2i{n0, k0});
  lo = sycl::uint4(r[0], r[1], r[2], r[3]);
  hi = sycl::uint4(r[4], r[5], r[6], r[7]);
#else
  (void)base;
  (void)pitch;
  (void)rows;
  (void)n0;
  (void)k0;
  lo = hi = sycl::uint4(0u);
#endif
}
// as ld_kcols for two adjacent 16-column tiles (n0 .. +31) in one load (32 B
// a K row): a0, a1 = tile n0 (K k0 .. +15, +16 .. +31), b0, b1 = tile n0 + 16
inline void ld_kcols2(
    sycl::uint4& a0,
    sycl::uint4& a1,
    sycl::uint4& b0,
    sycl::uint4& b1,
    const uint8_t* base,
    int pitch,
    int rows,
    int n0,
    int k0) {
#ifdef __SYCL_DEVICE_ONLY__
  const v16u r = __builtin_IB_subgroup_block_read_flat_transform_u8_k32v2(
      (intptr_t)base, pitch - 1, rows - 1, pitch - 1, v2i{n0, k0});
  a0 = sycl::uint4(r[0], r[1], r[2], r[3]);
  a1 = sycl::uint4(r[4], r[5], r[6], r[7]);
  b0 = sycl::uint4(r[8], r[9], r[10], r[11]);
  b1 = sycl::uint4(r[12], r[13], r[14], r[15]);
#else
  (void)base;
  (void)pitch;
  (void)rows;
  (void)n0;
  (void)k0;
  a0 = a1 = b0 = b1 = sycl::uint4(0u);
#endif
}
// d[8 rows x 16 cols] (lane = column, element i = row i) += a[8 x 16 half] .
// b[16 x 16 half]
//   a: dpas A layout, lane l element j = (A[2j + l/8][2(l%8)], A[2j +
//   l/8][2(l%8) + 1]) b: VNNI, lane n element p = (B[2p][n], B[2p + 1][n])
inline void dpas_hf(v8f& d, const v4u& a, const v8u& b) {
#ifdef __SYCL_DEVICE_ONLY__
  asm("{\n"
      ".decl DST     v_type=G type=f num_elts=128 alias=<%0,0>\n"
      ".decl SRC1_UD v_type=G type=UD num_elts=128 alias=<%2,0>\n"
      ".decl SRC2_UD v_type=G type=UD num_elts=64 alias=<%1,0>\n"
      "dpas.hf.hf.8.8 (M1, 16) DST.0 DST.0 SRC1_UD.0 SRC2_UD(0,0)\n"
      "}\n"
      : "+rw"(d)
      : "rw"(a), "rw"(b));
#else
  (void)d;
  (void)a;
  (void)b;
#endif
}
// the same for DT operands (attention: q, P, K and V in the KV cache dtype)
template <typename DT>
inline void dpas16(v8f& d, const v4u& a, const v8u& b) {
  if constexpr (std::is_same_v<DT, half>) {
    dpas_hf(d, a, b);
  } else {
#ifdef __SYCL_DEVICE_ONLY__
    asm("{\n"
        ".decl DST     v_type=G type=f num_elts=128 alias=<%0,0>\n"
        ".decl SRC1_UD v_type=G type=UD num_elts=128 alias=<%2,0>\n"
        ".decl SRC2_UD v_type=G type=UD num_elts=64 alias=<%1,0>\n"
        "dpas.bf.bf.8.8 (M1, 16) DST.0 DST.0 SRC1_UD.0 SRC2_UD(0,0)\n"
        "}\n"
        : "+rw"(d)
        : "rw"(a), "rw"(b));
#else
    (void)d;
    (void)a;
    (void)b;
#endif
  }
}

// as ld_kcols for four adjacent 16-column tiles (n0 .. +63: a whole 64-B line
// of every K row) in one load: w[t][0], w[t][1] = tile n0 + 16 t
inline void ld_kcols4(sycl::uint4 (&w)[4][2], const uint8_t* base, int pitch, int rows, int n0, int k0) {
#ifdef __SYCL_DEVICE_ONLY__
  const v32u r = __builtin_IB_subgroup_block_read_flat_transform_u8_k32v4(
      (intptr_t)base, pitch - 1, rows - 1, pitch - 1, v2i{n0, k0});
#pragma unroll
  for (int t = 0; t < 4; ++t) {
    w[t][0] = sycl::uint4(r[8 * t], r[8 * t + 1], r[8 * t + 2], r[8 * t + 3]);
    w[t][1] = sycl::uint4(r[8 * t + 4], r[8 * t + 5], r[8 * t + 6], r[8 * t + 7]);
  }
#else
  (void)base;
  (void)pitch;
  (void)rows;
  (void)n0;
  (void)k0;
  for (int t = 0; t < 4; ++t)
    w[t][0] = w[t][1] = sycl::uint4(0u);
#endif
}

}  // namespace sgl_kernel::stage::xe20
