#pragma once

// Framework launch-policy layer for the byte-identical fmha-cri W4A16 kernel.
//
// The copied kernel policy header deliberately contains only the upstream policy
// menu plus its generic w4a16_tile building block.  This file keeps production
// tile/scheduling choices in the framework adapter, so importing a new kernel
// revision never requires editing the authoritative kernel source.

#include <cstdint>

#include "sycl/kernels/moe/xe20/w4a16/gemm_xe2_policy.hpp"

namespace moe_w4a16 {

template <class KernelPolicy, int StealChunk_, int PrefetchDist_, bool RowExtend_, bool SkipPaddedN_>
class w4a16_launch_policy : public KernelPolicy {
 public:
  static constexpr int StealChunk = StealChunk_;
  static constexpr int PrefetchDist = PrefetchDist_;
  static constexpr bool RowExtend = RowExtend_;
  static constexpr bool SkipPaddedN = SkipPaddedN_;
};

// Decode-size tiles use the shallow prefetch that fmha-cri measures for the
// small-M band.  The 32-row policy retains its imported split-barrier trait.
using w4a16_launch_policy_m_8_n_64 = w4a16_launch_policy<w4a16_policy_m_8_n_64, 1, 3, false, false>;
using w4a16_launch_policy_m_16_n_64 = w4a16_launch_policy<w4a16_policy_m_16_n_64, 1, 3, false, false>;
using w4a16_launch_policy_m_32_n_64 = w4a16_launch_policy<w4a16_policy_m_32_n_64, 1, 3, false, false>;

// Production prefill tiles from fmha-cri's registry.  SG_N=16 gives one DPAS
// N block per subgroup and avoids the ragged-M cost of multiple M subgroups.
using w4a16_launch_policy_m_64_n_128 = w4a16_launch_policy<w4a16_tile<64, 128, 1, 8>, 4, 2, true, false>;
using w4a16_launch_policy_m_64_n_128_skip = w4a16_launch_policy<w4a16_tile<64, 128, 1, 8>, 4, 2, true, true>;
using w4a16_launch_policy_m_64_n_256 = w4a16_launch_policy<w4a16_tile<64, 256, 1, 16>, 1, 2, true, false>;
using w4a16_launch_policy_m_64_n_256_skip = w4a16_launch_policy<w4a16_tile<64, 256, 1, 16>, 1, 2, true, true>;

// Host-side choice among the launch policies above, shared by the W4A16 and GGUF
// grouped GEMMs. fmha-cri's production registry keeps one M subgroup in the
// large-M tiles, so an irregular expert tail never leaves an entire subgroup
// doing masked work. The 256-wide variant wins long-K GEMM1 except where N
// padding outweighs its measured peak advantage; short-K GEMM2 uses the
// 128-wide variant.
constexpr float kW4A16PeakN256 = 82.9f;
constexpr float kW4A16PeakN128 = 75.6f;
constexpr int kW4A16ShortK = 1024;

inline int64_t w4a16_round_up(int64_t value, int64_t multiple) {
  return (value + multiple - 1) / multiple * multiple;
}

inline bool w4a16_want_nskip(int64_t gemm_n, int64_t tile_n) {
  const int64_t tail = gemm_n % tile_n;
  return tail != 0 && tail <= tile_n / 2;
}

// Returns the index of the policy in the order declared above.
inline int select_w4a16_policy_id(int64_t avg_m, int64_t gemm_n, int64_t gemm_k) {
  if (avg_m <= 8) return 0;
  if (avg_m <= 16) return 1;
  if (avg_m <= 32) return 2;

  if (gemm_k <= kW4A16ShortK) {
    return w4a16_want_nskip(gemm_n, 128) ? 4 : 3;
  }

  const float fill_n256 = static_cast<float>(gemm_n) / w4a16_round_up(gemm_n, 256);
  const float fill_n128 = static_cast<float>(gemm_n) / w4a16_round_up(gemm_n, 128);
  if (kW4A16PeakN256 * fill_n256 >= kW4A16PeakN128 * fill_n128) {
    return w4a16_want_nskip(gemm_n, 256) ? 6 : 5;
  }
  return w4a16_want_nskip(gemm_n, 128) ? 4 : 3;
}

// The work-group tile (M, N) of each policy id.
template <class... Policies>
struct w4a16_policy_tiles {
  static constexpr int m[] = {decltype(cute::size<0>(typename Policies::WGTile{}))::value...};
  static constexpr int n[] = {decltype(cute::size<1>(typename Policies::WGTile{}))::value...};
};
using w4a16_launch_policy_tiles = w4a16_policy_tiles<
    w4a16_launch_policy_m_8_n_64,
    w4a16_launch_policy_m_16_n_64,
    w4a16_launch_policy_m_32_n_64,
    w4a16_launch_policy_m_64_n_128,
    w4a16_launch_policy_m_64_n_128_skip,
    w4a16_launch_policy_m_64_n_256,
    w4a16_launch_policy_m_64_n_256_skip>;

}  // namespace moe_w4a16
