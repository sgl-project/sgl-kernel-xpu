/***************************************************************************************************
 * Copyright 2026 SGLang Team
 * SPDX-License-Identifier: Apache-2.0
 **************************************************************************************************/

// Grouped BF16 GEMM for expert-sorted MoE rows at prefill row counts.
//
// Each workgroup computes one 256x256 output tile of one expert with 4x4
// subgroups holding 64x64 fp32 accumulators, which needs 512 GRF (see
// BuildOnLinux.cmake). The mainloop is the L1-prefetch loop of
// bf16_gemm_nt_prefill.cpp applied per expert: a workgroup finds its expert
// with a sub-group cooperative scan over rows_per_expert, then the tile order,
// prefetch depth, barrier cadence and the write-back-through-L1 store are the
// measured dense-GEMM settings.
//
// A one-workgroup prefix kernel turns rows_per_expert into per-expert
// workgroup and row prefixes (workspace); each GEMM workgroup then finds its
// expert with a guess plus a short neighbour walk instead of a 256-entry scan
// (the scan cost about 3 us per workgroup, 3-7% of a B8 call). The grid is
// one workgroup per tile: hardware dispatch order keeps adjacent tiles
// concurrent, which the 32 MiB device cache depends on. Inside an
// expert, tiles are rastered in blocks of GroupM tile groups x N tiles with
// M inner, so workgroups sharing a B strip are adjacent and A strips are
// re-read within a short window (as in bf16_gemm_nt_prefill.cpp).
//
// Expert remainders (rows % 256) do not get a padded 256-row tile. The
// remainder is cut into 64-row chunks, and one "tail" workgroup computes those
// chunks for several N tiles at once: subgroup row s takes chunk (s % chunks)
// of N tile (s / chunks), through per-subgroup views of the A and D tensors
// whose 256-row tile window is shifted so that the subgroup's own 64 rows land
// on its chunk. The tail workgroup is scheduled right after the expert's full
// tiles for the same N strips, so it reuses their B strips from cache. A
// remainder above 128 rows keeps a padded 256-row tile (a 3-chunk tail would
// idle a subgroup row anyway). The padded compute per expert drops from an
// average of 128 rows to about 48.
// A packed tail gives each subgroup-row group its own B strip. Fused GEMM1
// prefetches all parts of each strip within that group instead of distributing
// one strip's prefetch across subgroup rows that now use different N tiles.
//
// Fused SiLU * mul (GEMM1): the caller interleaves the gate and up rows of
// w13 in 32-row blocks (gate 0-31, up 0-31, gate 32-63, ...), so each
// subgroup's 64 accumulator columns hold 32 gate columns and their 32 up
// columns on the same lanes. The epilogue rounds both to the output type,
// applies silu(gate) * up with the torch rounding points, and stores a
// 256x128 tile of the [rows, N / 2] output through a half-width C layout.
//
// Fused row restore (GEMM2 + restore_moe_rows): the output is the unsorted
// [routes, N] tensor and each sorted row goes to output row row_dest[row].
// The DPAS accumulator layout gives every lane one column per 16-column
// atom, so lane l of a subgroup column holds, per row, columns
// {l, l + 16, l + 32, l + 48} of its 64. The caller permutes the weights' N
// rows inside each 64-row block (position 16 i + l holds column 4 l + i), so
// those four accumulators are output columns 4 l + {0, 1, 2, 3} and a tile row
// leaves the subgroup as one contiguous 128-byte store to its destination
// row, without cross-lane shuffles. Destinations below zero (routes without a
// local expert) are skipped; zero_unrouted_moe_rows zeroes those rows.
//
// Weights are [E, N, K]; the K-major production layout uses transposed d32
// block loads, an N-major view (packed [E, K, N] transposed) uses VNNI loads.
// Rows beyond a view's height are zero-filled by the 2D block loads and
// dropped by the 2D block stores (or the row predicate of the scatter store).

#define SYCL_INTEL_TARGET 35

#include <ATen/ATen.h>
#include <c10/core/DeviceGuard.h>
#include <c10/xpu/XPUStream.h>
#include <torch/all.h>

#include <cstdlib>
#include <cute/tensor.hpp>

#include "cutlass/cutlass.h"
#include "cutlass/device_kernel.h"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "sgl_kernel_export.h"

namespace {

using namespace cute;

// Sub-group cooperative integer scans; callers are in sub-group-uniform
// control flow. The host pass sees a sub-group of one work-item.
struct SubgroupScan {
  static constexpr int Width = 16;
#if defined(__SYCL_DEVICE_ONLY__)
  CUTLASS_DEVICE static auto sub_group() {
    return sycl::ext::oneapi::this_work_item::get_sub_group();
  }
  CUTLASS_DEVICE static int lane() {
    return int(sub_group().get_local_linear_id());
  }
  CUTLASS_DEVICE static int inclusive_sum(int value) {
    return sycl::inclusive_scan_over_group(sub_group(), value, sycl::plus<int>());
  }
  CUTLASS_DEVICE static int min(int value) {
    return sycl::reduce_over_group(sub_group(), value, sycl::minimum<int>());
  }
  CUTLASS_DEVICE static int broadcast(int value, int from) {
    return sycl::select_from_group(sub_group(), value, from);
  }
#else
  static int lane() {
    return 0;
  }
  static int inclusive_sum(int value) {
    return value;
  }
  static int min(int value) {
    return value;
  }
  static int broadcast(int value, int) {
    return value;
  }
#endif
};

// Epilogue variants: plain tile store, silu(gate) * up (GEMM1), or the
// row-scattering store of the fused restore (GEMM2), see the file comment.
enum class PrefillEpilogue { kStore, kSiluMul, kScatterRows };

template <class Element_, bool KMajorB_, int TilesPerWorkgroup_, PrefillEpilogue Epilogue_ = PrefillEpilogue::kStore>
struct GroupedPrefillConfig {
  using Element = Element_;
  static constexpr bool KMajorB = KMajorB_;
  static constexpr bool FuseSiluMul = Epilogue_ == PrefillEpilogue::kSiluMul;
  static constexpr bool ScatterRows = Epilogue_ == PrefillEpilogue::kScatterRows;
  static constexpr int TileM = 256;
  static constexpr int TileN = 256;
  static constexpr int TileK = 32;
  static constexpr int ChunkRows = 64;  // one subgroup row
  static constexpr int SubgroupRows = TileM / ChunkRows;
  // Vertically adjacent tiles computed by one workgroup (shared B strip);
  // pays off for short K, see bf16_gemm_nt_prefill.cpp.
  static constexpr int TilesPerWorkgroup = TilesPerWorkgroup_;
  // Prefetch depth and barrier cadence measured on the dense Muse prefill
  // projections; deeper prefetch thrashes L1 at this tile.
  static constexpr int PrefetchStages = 2;
  static constexpr int BarrierEvery = 4;
  // Tile groups along M per raster block (4 x 256 rows: one Muse expert).
  static constexpr int GroupM = 4;
  using TileShape = Shape<Int<TileM>, Int<TileN>, Int<TileK>>;
  using SubgroupLayout = Layout<Shape<Int<SubgroupRows>, _4, _1>, Stride<_4, _1, _0>>;
  using TiledMma =
      typename TiledMMAHelper<MMA_Atom<XE_DPAS_TT<8, float, Element>>, Layout<TileShape>, SubgroupLayout>::TiledMMA;
  // Half-width C layout for the fused SiLU * mul output (256 x 128 per tile,
  // 64 x 32 per subgroup): the same lanes and rows as the first two 16-column
  // atoms of the full accumulator.
  using FusedTileShape = Shape<Int<TileM>, Int<TileN / 2>, Int<TileK>>;
  using FusedTiledMma =
      typename TiledMMAHelper<MMA_Atom<XE_DPAS_TT<8, float, Element>>, Layout<FusedTileShape>, SubgroupLayout>::
          TiledMMA;
};

struct GroupedPrefillParams {
  const void* a;
  const void* b;
  void* d;
  const int* rows_per_expert;
  int experts;
  int n;
  int k;
  bool chunk_tails;  // false: every remainder gets a padded 256-row tile
  // [total_wgs, wg_prefix[experts + 1], row_prefix[experts + 1]] written by
  // the prefix kernel.
  int* workspace;
  // kScatterRows: output row of each sorted row (< 0: not written); `d` is
  // then the [routes, N] output.
  const int* row_dest;
};

template <class Config>
struct GroupedPrefillGemm {
  using Element = typename Config::Element;
  using TiledMma = typename Config::TiledMma;
  using TileShape = typename Config::TileShape;
  using Params = GroupedPrefillParams;
  static constexpr int TileM = Config::TileM;
  static constexpr int TileN = Config::TileN;
  static constexpr int TileK = Config::TileK;
  static constexpr int ChunkRows = Config::ChunkRows;
  static constexpr int SubgroupRows = Config::SubgroupRows;
  static constexpr int TilesPerWorkgroup = Config::TilesPerWorkgroup;
  static constexpr int PrefetchStages = Config::PrefetchStages;
  static constexpr int BarrierEvery = Config::BarrierEvery;
  static constexpr int GroupM = Config::GroupM;
  static constexpr bool FuseSiluMul = Config::FuseSiluMul;
  static constexpr bool ScatterRows = Config::ScatterRows;
  // Output columns per tile and per subgroup column.
  static constexpr int OutTileN = FuseSiluMul ? TileN / 2 : TileN;
  static constexpr int SubgroupCols = TileN / 4;  // 4 subgroup columns
  static constexpr int MaxThreadsPerBlock = decltype(size(TiledMma{}))::value;

  // silu(gate) * up with the torch rounding points: gate and up rounded to the
  // output type, silu rounded, product rounded.
  CUTLASS_DEVICE static Element silu_mul(float gate_acc, float up_acc) {
    const float gate = float(Element(gate_acc));
    const float up = float(Element(up_acc));
    const float silu = float(Element(gate / (1.0f + sycl::exp(-gate))));
    return Element(silu * up);
  }

  // Two accumulators rounded to the output type, packed low / high.
  CUTLASS_DEVICE static uint32_t pack_pair(float low, float high) {
    return uint32_t(Element(low).raw()) | (uint32_t(Element(high).raw()) << 16);
  }

  struct SharedStorage {};
  static constexpr int SharedStorageSize = 0;

  // How an expert's rows split into full 256-row tiles and a chunked tail.
  struct Tiling {
    int full;        // 256-row tiles (including a padded tile for a long remainder)
    int rem;         // rows in the chunked tail, 0 when there is none
    int chunks;      // 64-row chunks in the tail (0, 1 or 2)
    int groups_m;    // tile groups along M (TilesPerWorkgroup tiles each)
    int n_per_tail;  // N tiles one tail workgroup covers
    int tail_wgs;    // tail workgroups for the expert
  };

  CUTLASS_HOST_DEVICE static Tiling tiling(int rows, int tiles_n, bool chunk_tails) {
    Tiling t;
    t.full = rows / TileM;
    t.rem = rows - t.full * TileM;
    t.chunks = 0;
    if (t.rem > 0) {
      const int chunks = cutlass::ceil_div(t.rem, ChunkRows);
      if (chunk_tails && chunks <= SubgroupRows / 2) {
        t.chunks = chunks;
      } else {
        t.full += 1;
        t.rem = 0;
      }
    }
    t.groups_m = cutlass::ceil_div(t.full, TilesPerWorkgroup);
    t.n_per_tail = t.chunks ? SubgroupRows / t.chunks : tiles_n;
    t.tail_wgs = t.chunks ? cutlass::ceil_div(tiles_n, t.n_per_tail) : 0;
    return t;
  }

  CUTLASS_HOST_DEVICE static int workgroups_for(int rows, int tiles_n, bool chunk_tails) {
    const Tiling t = tiling(rows, tiles_n, chunk_tails);
    return t.groups_m * tiles_n + t.tail_wgs;
  }

  // One unit of work: TilesPerWorkgroup vertical tiles of an expert, or a
  // tail workgroup's chunk set. `view_*` describe this subgroup's 256-row
  // window into the expert's rows (see the file comment).
  struct Work {
    int expert;
    int64_t view_base;  // first row of the window, in rows of A / D
    int view_rows;      // valid rows in the window
    int first_m;        // first 256-row tile of the window to compute
    int tiles_m;        // tiles in the window
    int n_coord;
    int tail_chunks;  // subgroup rows sharing a B strip; 0 for a normal tile
    bool store;
  };

  // Map a linear work index to its expert and tile. Experts come from the
  // prefix kernel's output: guess proportionally, then walk to the expert
  // whose range holds `item`.
  CUTLASS_DEVICE static Work decode(Params const& params, int item, int tiles_n, int sg_row) {
    const int* ws = params.workspace;
    const int total = ws[0];
    const int* wg_prefix = ws + 1;
    const int* row_prefix = ws + 2 + params.experts;
    int expert = cute::min(int(int64_t(item) * params.experts / total), params.experts - 1);
    while (wg_prefix[expert + 1] <= item) {
      ++expert;
    }
    while (wg_prefix[expert] > item) {
      --expert;
    }
    const int rows_e = params.rows_per_expert[expert];
    const int local = item - wg_prefix[expert];

    // Tile order inside the expert: m-blocks of GroupM tile groups outer,
    // n-blocks of n_per_tail N tiles inner, m inner within a block so the
    // workgroups sharing a B strip are adjacent. The last m-block's n-blocks
    // each end with the tail workgroup for the same N strips. All blocks but
    // the last in each dimension are full, so the divisions index directly.
    const Tiling t = tiling(rows_e, tiles_n, params.chunk_tails);
    const int m_blocks = cute::max(1, cutlass::ceil_div(t.groups_m, GroupM));
    const int bm = cute::min(local / (GroupM * tiles_n), m_blocks - 1);
    const int in_mblock = local - bm * GroupM * tiles_n;
    const int band_m = t.groups_m - bm * GroupM < GroupM ? t.groups_m - bm * GroupM : GroupM;
    const int tail_here = (t.chunks && bm == m_blocks - 1) ? 1 : 0;
    const int block = band_m * t.n_per_tail + tail_here;
    const int bn = in_mblock / block;
    const int in_block = in_mblock % block;
    const int band_n = cute::min(t.n_per_tail, tiles_n - bn * t.n_per_tail);

    Work w;
    w.expert = expert;
    w.view_base = row_prefix[expert];
    w.view_rows = rows_e;
    w.first_m = 0;
    w.tiles_m = t.full;
    w.tail_chunks = 0;
    w.store = true;
    if (in_block < band_m * band_n) {
      w.first_m = (bm * GroupM + in_block % band_m) * TilesPerWorkgroup;
      w.n_coord = bn * t.n_per_tail + in_block / band_m;
    } else {
      // Tail workgroup: subgroup row s computes chunk (s % chunks) of N tile
      // (s / chunks). Shift the window so tile rows [64 s, 64 s + 64) are the
      // chunk's rows; rows past the chunk are zero-filled / dropped.
      // With one N tile all subgroup rows still use the same B strip.
      w.tail_chunks = band_n > 1 ? t.chunks : 0;
      const int chunk = sg_row % t.chunks;
      const int n_local = sg_row / t.chunks;
      w.store = n_local < band_n;
      w.n_coord = bn * t.n_per_tail + cute::min(n_local, band_n - 1);
      const int chunk_rows = cute::min(ChunkRows, t.rem - chunk * ChunkRows);
      w.view_base += int64_t(t.full) * TileM + int64_t(chunk - sg_row) * ChunkRows;
      w.view_rows = sg_row * ChunkRows + chunk_rows;
      w.tiles_m = 1;
    }
    return w;
  }

  // The default prefetch copy partitions one B tile across all 16 subgroups.
  // A packed tail changes n_coord by subgroup row, so only 4 or 8 subgroups
  // share each B tile. Reassign the remaining prefetch partitions to those
  // subgroups, preserving the original packed-tail compute and raster.
  template <class Prefetch, class BTensor>
  CUTLASS_DEVICE static void
  prefetch_b_strip(Prefetch& copy_b, BTensor const& gB, Work const& w, int thread_idx, int k) {
    if constexpr (FuseSiluMul) {
      if (w.tail_chunks) {
        if (!w.store) return;  // active groups prefetch their own complete strip
        const int sg_row = (thread_idx / SubgroupScan::Width) / 4;
        const int sg_col = (thread_idx / SubgroupScan::Width) % 4;
        const int lane = thread_idx % SubgroupScan::Width;
        for (int row = sg_row % w.tail_chunks; row < SubgroupRows; row += w.tail_chunks) {
          const int prefetch_thread = (row * 4 + sg_col) * SubgroupScan::Width + lane;
          auto partition = copy_b.get_slice(prefetch_thread).partition_S(gB);
          prefetch(copy_b, partition(_, _, _, k));
        }
        return;
      }
    }
    auto partition = copy_b.get_slice(thread_idx).partition_S(gB);
    prefetch(copy_b, partition(_, _, _, k));
  }

  // Destination rows of this lane's share of a subgroup's 64 tile rows (row
  // lane + 16 j), loaded before the mainloop so the epilogue has them.
  // Rows beyond the view and idle tail subgroups get -1.
  struct RowDest {
    int dest[4];
  };
  CUTLASS_DEVICE static RowDest load_row_dest(Params const& params, Work const& w, int m_coord, int sg_row, int lane) {
    RowDest r;
    const int row0 = m_coord * TileM + sg_row * ChunkRows;
    CUTLASS_PRAGMA_UNROLL
    for (int j = 0; j < 4; ++j) {
      const int row = row0 + lane + SubgroupScan::Width * j;
      r.dest[j] = (w.store && row < w.view_rows) ? params.row_dest[w.view_base + row] : -1;
    }
    return r;
  }

  // Row-scattering store of a subgroup's 64x64 accumulators: row (mi, v) of
  // the fragment goes to output row dest[row], columns 4 lane + {0..3} of the
  // subgroup's 64-column block (see the file comment on the weight
  // permutation). The destination is sub-group uniform, so the branch and
  // the 128-byte store are too.
  template <class Accumulators>
  CUTLASS_DEVICE static void
  scatter_rows(Params const& params, Accumulators const& acc, RowDest const& rd, int n_coord, int sg_col, int lane) {
    static_assert(decltype(size<0>(acc))::value == 8, "DPAS atom holds 8 rows per lane");
    static_assert(decltype(size<2>(acc))::value == 4, "four 16-column atoms per subgroup");
    const int col = n_coord * TileN + sg_col * SubgroupCols + 4 * lane;
    if (col >= params.n) return;  // N % 64 == 0: uniform per subgroup
    Element* out = static_cast<Element*>(params.d) + col;
    using Packed = sycl::vec<uint32_t, 2>;
    CUTLASS_PRAGMA_UNROLL
    for (int mi = 0; mi < size<1>(acc); ++mi) {
      CUTLASS_PRAGMA_UNROLL
      for (int v = 0; v < size<0>(acc); ++v) {
        const int row = mi * size<0>(acc) + v;
        const int dest = SubgroupScan::broadcast(rd.dest[row / SubgroupScan::Width], row % SubgroupScan::Width);
        if (dest < 0) continue;
        const Packed packed{pack_pair(acc(v, mi, 0), acc(v, mi, 1)), pack_pair(acc(v, mi, 2), acc(v, mi, 3))};
        // Plain LSC store: L1 write-back / L3 uncached and L1 streaming hints
        // through annotated_ptr measured the same (7.33-7.39 ms at B8).
        *reinterpret_cast<Packed*>(out + int64_t(dest) * params.n) = packed;
      }
    }
  }

  CUTLASS_DEVICE
  void operator()(Params const& params, char* /*smem_buf*/) {
    const int tiles_n = cutlass::ceil_div(params.n, TileN);
    const int thread_idx = int(ThreadIdxX());
    // Subgroup (m, n) position in the 4x4 layout: id = 4 * row + column.
    const int sg_row = (thread_idx / SubgroupScan::Width) / 4;
    const int sg_col = (thread_idx / SubgroupScan::Width) % 4;
    const int lane = thread_idx % SubgroupScan::Width;
    const int total = params.workspace[0];
    const int N = params.n;
    const int K = params.k;
    const int OutN = FuseSiluMul ? N / 2 : N;
    const int k_tiles = cutlass::ceil_div(K, TileK);
    auto blk_shape = TileShape{};
    TiledMma tiled_mma;
    auto thr_mma = tiled_mma.get_slice(thread_idx);
    // The store-side MMA layout: half width when the epilogue fuses SiLU * mul.
    using StoreMma = std::conditional_t<FuseSiluMul, typename Config::FusedTiledMma, TiledMma>;
    StoreMma store_mma;
    auto thr_store = store_mma.get_slice(thread_idx);
    auto out_tile = Shape<Int<TileM>, Int<OutTileN>>{};
    constexpr SPIRVScope barrier_scope = ScopeWorkgroup;
    Tensor cB = make_identity_tensor(make_shape(N, K, 1));

    auto tensors_for = [&](Work const& w) {
      const Element* a_ptr = static_cast<const Element*>(params.a) + w.view_base * int64_t(K);
      const Element* b_ptr = static_cast<const Element*>(params.b) + int64_t(w.expert) * int64_t(N) * int64_t(K);
      Element* d_ptr = static_cast<Element*>(params.d) + w.view_base * int64_t(OutN);
      Tensor mA =
          make_tensor(make_gmem_ptr(a_ptr), make_layout(make_shape(w.view_rows, K), make_stride(int64_t(K), _1{})));
      auto mB = [&] {
        if constexpr (Config::KMajorB) {
          return make_tensor(make_gmem_ptr(b_ptr), make_layout(make_shape(N, K), make_stride(int64_t(K), _1{})));
        } else {
          return make_tensor(make_gmem_ptr(b_ptr), make_layout(make_shape(N, K), make_stride(_1{}, int64_t(N))));
        }
      }();
      Tensor mD = make_tensor(
          make_gmem_ptr(d_ptr), make_layout(make_shape(w.view_rows, OutN), make_stride(int64_t(OutN), _1{})));
      return cute::make_tuple(mA, mB, mD);
    };

    // First PrefetchStages k-tiles of tile (m_coord, w.n_coord) through the
    // given prefetch copies, so a tile's first loads hit L1.
    auto prefetch_tile_start = [&](auto& prefetch_a, auto& prefetch_b, Work const& w, int m_coord) {
      Tensor cA = make_identity_tensor(make_shape(w.view_rows, K, 1));
      Tensor gA = local_tile(cA, select<0, 2>(blk_shape), make_coord(m_coord, _, 0));
      Tensor gB = local_tile(cB, select<1, 2>(blk_shape), make_coord(w.n_coord, _, 0));
      auto pAgA = prefetch_a.get_slice(thread_idx).partition_S(gA);
      CUTLASS_PRAGMA_UNROLL
      for (int p = 0; p < PrefetchStages; ++p) {
        if (p < k_tiles) {
          prefetch(prefetch_a, pAgA(_, _, _, p));
          prefetch_b_strip(prefetch_b, gB, w, thread_idx, p);
        }
      }
    };
    // One work item per workgroup; surplus workgroups of the grid bound exit.
    // (A persistent grid of 2 x Xe-core workgroups striding over the items
    // measured 3x slower on GEMM1: the dispatch-order locality is lost.)
    const int item = int(BlockIdxX());
    if (item < total) {
      const Work w = decode(params, item, tiles_n, sg_row);
      const int M = w.view_rows;
      auto ts = tensors_for(w);
      auto mA = get<0>(ts);
      auto mB = get<1>(ts);
      auto mD = get<2>(ts);
      Tensor cA = make_identity_tensor(make_shape(M, K, 1));
      Tensor gB = local_tile(cB, select<1, 2>(blk_shape), make_coord(w.n_coord, _, 0));

      auto copy_a = make_block_2d_copy_A(TiledMma{}, mA);
      auto copy_b = make_block_2d_copy_B(TiledMma{}, mB);
      auto thr_copy_a = copy_a.get_slice(thread_idx);
      auto thr_copy_b = copy_b.get_slice(thread_idx);
      auto tCrB = thr_mma.partition_sg_fragment_B(gB(_, _, 0));
      auto tBrB = thr_copy_b.partition_sg_fragment_D(gB(_, _, 0));
      Tensor tBgB = thr_copy_b.partition_S(gB);
      auto prefetch_a = make_block_2d_prefetch(copy_a);
      auto prefetch_b = make_block_2d_prefetch(copy_b);

      // Round to the output type and store through L1 but not L3, leaving L3
      // to the A and B strips the block reuses.
      auto copy_d = make_block_2d_copy_D<XeStoreCachePolicy::kWB_UC_UC>(store_mma, mD);
      Tensor cD = make_identity_tensor(make_shape(M, OutN));

      prefetch_tile_start(prefetch_a, prefetch_b, w, w.first_m);

      CUTLASS_PRAGMA_NO_UNROLL
      for (int t_idx = 0; t_idx < TilesPerWorkgroup; ++t_idx) {
        const int m_coord = w.first_m + t_idx;
        if (m_coord >= w.tiles_m) {
          break;
        }
        Tensor gA = local_tile(cA, select<0, 2>(blk_shape), make_coord(m_coord, _, 0));
        auto tCrA = thr_mma.partition_sg_fragment_A(gA(_, _, 0));
        auto tArA = thr_copy_a.partition_sg_fragment_D(gA(_, _, 0));
        Tensor tAgA = thr_copy_a.partition_S(gA);
        auto pAgA = prefetch_a.get_slice(thread_idx).partition_S(gA);
        Tensor accumulators = partition_fragment_C(tiled_mma, take<0, 2>(blk_shape));
        clear(accumulators);
        RowDest row_dest;
        if constexpr (ScatterRows) {
          row_dest = load_row_dest(params, w, m_coord, sg_row, lane);
        }

        auto step = [&](int k) {
          copy(copy_a, tAgA(_, _, _, k), tArA);
          copy(copy_b, tBgB(_, _, _, k), tBrB);
          if (k + PrefetchStages < k_tiles) {
            prefetch(prefetch_a, pAgA(_, _, _, k + PrefetchStages));
            prefetch_b_strip(prefetch_b, gB, w, thread_idx, k + PrefetchStages);
          }
          reorder(tArA, tCrA);
          reorder(tBrB, tCrB);
          cute::gemm(tiled_mma, tCrA, tCrB, accumulators);
        };
        int k = 0;
        for (; k + BarrierEvery <= k_tiles; k += BarrierEvery) {
          barrier_arrive(barrier_scope);
          CUTLASS_PRAGMA_UNROLL
          for (int u = 0; u < BarrierEvery; ++u) {
            step(k + u);
          }
          barrier_wait(barrier_scope);
        }
        for (; k < k_tiles; ++k) {
          step(k);
        }

        if (t_idx + 1 < TilesPerWorkgroup && m_coord + 1 < w.tiles_m) {
          prefetch_tile_start(prefetch_a, prefetch_b, w, m_coord + 1);
        }
        if constexpr (ScatterRows) {
          if (w.store) {
            scatter_rows(params, accumulators, row_dest, w.n_coord, sg_col, lane);
          }
        } else if (w.store) {
          Tensor gD = local_tile(cD, out_tile, make_coord(m_coord, w.n_coord));
          Tensor tCgD = thr_store.partition_C(gD);
          Tensor out_acc = partition_fragment_C(store_mma, out_tile);
          auto tCrD = make_fragment_like<Element>(out_acc);
          if constexpr (FuseSiluMul) {
            // (V, MMA_M, MMA_N): gate in the first half of the N atoms, up in
            // the second half, same lane and row.
            constexpr int HalfN = decltype(size<2>(out_acc))::value;
            static_assert(HalfN * 2 == decltype(size<2>(accumulators))::value, "fused output is half the N atoms");
            CUTLASS_PRAGMA_UNROLL
            for (int mi = 0; mi < size<1>(accumulators); ++mi) {
              CUTLASS_PRAGMA_UNROLL
              for (int nj = 0; nj < HalfN; ++nj) {
                CUTLASS_PRAGMA_UNROLL
                for (int v = 0; v < size<0>(accumulators); ++v) {
                  tCrD(v, mi, nj) = silu_mul(accumulators(v, mi, nj), accumulators(v, mi, nj + HalfN));
                }
              }
            }
          } else {
            CUTLASS_PRAGMA_UNROLL
            for (int i = 0; i < size(accumulators); ++i) {
              tCrD(i) = Element(accumulators(i));
            }
          }
          copy(copy_d, tCrD, tCgD);
        }
      }
    }
  }
};

// One sub-group computes the per-expert workgroup and row prefixes into the
// workspace: ws[0] = total workgroups, ws[1 + e] = first workgroup of expert e
// (e = 0..experts), ws[2 + experts + e] = first row of expert e.
template <class Config>
struct GroupedPrefillPrefix {
  using Gemm = GroupedPrefillGemm<Config>;
  using Params = GroupedPrefillParams;
  static constexpr int MaxThreadsPerBlock = SubgroupScan::Width;
  struct SharedStorage {};
  static constexpr int SharedStorageSize = 0;

  CUTLASS_DEVICE
  void operator()(Params const& params, char* /*smem_buf*/) {
    const int tiles_n = cutlass::ceil_div(params.n, Config::TileN);
    const int lane = SubgroupScan::lane();
    int* wg_prefix = params.workspace + 1;
    int* row_prefix = params.workspace + 2 + params.experts;
    int wg_base = 0;
    int row_base = 0;
    for (int g0 = 0; g0 < params.experts; g0 += SubgroupScan::Width) {
      const int g = g0 + lane;
      const int rows = g < params.experts ? params.rows_per_expert[g] : 0;
      const int wgs = g < params.experts ? Gemm::workgroups_for(rows, tiles_n, params.chunk_tails) : 0;
      const int incl_wg = SubgroupScan::inclusive_sum(wgs);
      const int incl_rows = SubgroupScan::inclusive_sum(rows);
      if (g < params.experts) {
        wg_prefix[g] = wg_base + incl_wg - wgs;
        row_prefix[g] = row_base + incl_rows - rows;
      }
      wg_base += SubgroupScan::broadcast(incl_wg, SubgroupScan::Width - 1);
      row_base += SubgroupScan::broadcast(incl_rows, SubgroupScan::Width - 1);
    }
    if (lane == 0) {
      params.workspace[0] = wg_base;
      wg_prefix[params.experts] = wg_base;
      row_prefix[params.experts] = row_base;
    }
  }
};

template <class Kernel>
void launch_kernel(sycl::queue& queue, const GroupedPrefillParams& params, int64_t grid) {
  TORCH_CHECK(grid > 0 && grid <= INT32_MAX, "moe_grouped_mm_prefill: grid too large");
  const compat::dim3 sycl_grid(static_cast<unsigned>(grid), 1, 1);
  const compat::dim3 sycl_block(Kernel::MaxThreadsPerBlock, 1, 1);
  namespace sycl_exp = sycl::ext::oneapi::experimental;
#if !defined(SYCL_EXT_ONEAPI_WORK_GROUP_SCRATCH_MEMORY)
  using namespace compat::experimental;
  launch<cutlass::device_kernel<Kernel>, sycl::detail::auto_name, false>(
      launch_policy{sycl_grid, sycl_block, local_mem_size{0}, kernel_properties{sycl_exp::sub_group_size<16>}},
      queue,
      params);
#else
  compat::experimental::kernel_properties kernel_props{sycl_exp::sub_group_size<16>};
  compat::experimental::launch_properties launch_props{sycl_exp::work_group_scratch_size(0)};
  compat::experimental::launch_policy policy{sycl_grid, sycl_block, launch_props, kernel_props};
  compat::experimental::launch<cutlass::device_kernel<Kernel>, Kernel, false>(policy, queue, params);
#endif
}

template <class Config>
void launch_grouped_prefill(sycl::queue& queue, const GroupedPrefillParams& params, int64_t total_rows) {
  // Upper bound on sum_e workgroups_for(rows_e): ceil(ceil(M / 256) / tpw) is
  // ceil(M / (256 tpw)), so every expert adds at most one partial tile group,
  // plus at most tiles_n / 2 tail workgroups (tails have 1 or 2 chunks).
  // Surplus workgroups exit after reading the total.
  const int tiles_n = cutlass::ceil_div(params.n, Config::TileN);
  const int64_t groups_bound =
      cutlass::ceil_div(total_rows, int64_t(Config::TileM) * Config::TilesPerWorkgroup) + int64_t(params.experts);
  const int64_t tails_bound = params.chunk_tails ? int64_t(params.experts) * cutlass::ceil_div(tiles_n, 2) : 0;
  const int64_t grid = groups_bound * tiles_n + tails_bound;
  launch_kernel<GroupedPrefillPrefix<Config>>(queue, params, 1);
  launch_kernel<GroupedPrefillGemm<Config>>(queue, params, grid);
}

template <class Element, bool KMajorB, PrefillEpilogue Epilogue>
void dispatch_grouped_prefill_tpw(
    sycl::queue& queue, const GroupedPrefillParams& params, int64_t total_rows, int tiles_per_wg) {
  if (tiles_per_wg == 2) {
    launch_grouped_prefill<GroupedPrefillConfig<Element, KMajorB, 2, Epilogue>>(queue, params, total_rows);
  } else {
    launch_grouped_prefill<GroupedPrefillConfig<Element, KMajorB, 1, Epilogue>>(queue, params, total_rows);
  }
}

template <class Element, bool KMajorB>
void dispatch_grouped_prefill(
    sycl::queue& queue,
    const GroupedPrefillParams& params,
    int64_t total_rows,
    int tiles_per_wg,
    PrefillEpilogue epilogue) {
  switch (epilogue) {
    case PrefillEpilogue::kSiluMul:
      dispatch_grouped_prefill_tpw<Element, KMajorB, PrefillEpilogue::kSiluMul>(
          queue, params, total_rows, tiles_per_wg);
      break;
    case PrefillEpilogue::kScatterRows:
      dispatch_grouped_prefill_tpw<Element, KMajorB, PrefillEpilogue::kScatterRows>(
          queue, params, total_rows, tiles_per_wg);
      break;
    default:
      dispatch_grouped_prefill_tpw<Element, KMajorB, PrefillEpilogue::kStore>(queue, params, total_rows, tiles_per_wg);
  }
}

int env_override(const char* name, int fallback) {
  const char* value = std::getenv(name);
  return value && *value ? std::atoi(value) : fallback;
}

// Shared fast-path gate and launch of the two entry points. `row_dest` is
// the kScatterRows destination map (output is then [routes, N]).
bool launch_prefill(
    torch::Tensor& output,
    const torch::Tensor& activations,
    const torch::Tensor& weights,
    const torch::Tensor& rows_per_expert,
    int64_t min_avg_rows,
    PrefillEpilogue epilogue,
    const int* row_dest) {
  const int64_t experts = weights.size(0);
  const int64_t n = weights.size(1);
  const int64_t k = weights.size(2);
  const int64_t total_rows = activations.size(0);
  if (total_rows == 0 || experts <= 0 || n % 32 != 0 || k % 32 != 0) return false;
  // Fused SiLU * mul interleaves gate/up in 32-row blocks and the row scatter
  // permutes columns in 64-column blocks: N is a multiple of 64.
  if (epilogue != PrefillEpilogue::kStore && n % 64 != 0) return false;
  if (total_rows / experts < min_avg_rows) return false;
  if (n > INT32_MAX || k > INT32_MAX || total_rows > INT32_MAX || experts > INT32_MAX) return false;
  const bool k_major = weights.stride(2) == 1 && weights.stride(1) == k;
  const bool n_major = weights.stride(1) == 1 && weights.stride(2) == n;
  if (!(k_major || n_major) || weights.stride(0) != n * k) return false;
  if (!activations.is_contiguous() || !output.is_contiguous() || !rows_per_expert.is_contiguous()) return false;
  TORCH_CHECK(rows_per_expert.scalar_type() == at::kInt && rows_per_expert.numel() == experts);
  const int64_t out_n = epilogue == PrefillEpilogue::kSiluMul ? n / 2 : n;
  TORCH_CHECK(activations.size(1) == k && output.size(1) == out_n, "moe_grouped_mm_prefill: output shape mismatch");
  TORCH_CHECK(
      epilogue == PrefillEpilogue::kScatterRows || output.size(0) == total_rows,
      "moe_grouped_mm_prefill: output shape mismatch");

  // Short K pairs two vertical tiles per workgroup (shared B strip), as in
  // bf16_gemm_nt_prefill.cpp. SGL_MOE_PREFILL_TPW and SGL_MOE_PREFILL_TAIL
  // (1: chunked tails, 0: padded 256-row tiles) override for tuning.
  const int tiles_per_wg = env_override("SGL_MOE_PREFILL_TPW", k <= 2048 ? 2 : 1);
  const int chunk_tails = env_override("SGL_MOE_PREFILL_TAIL", 1);
  TORCH_CHECK(tiles_per_wg == 1 || tiles_per_wg == 2, "SGL_MOE_PREFILL_TPW must be 1 or 2");
  TORCH_CHECK(chunk_tails == 0 || chunk_tails == 1, "SGL_MOE_PREFILL_TAIL must be 0 or 1");

  const at::DeviceGuard guard(activations.device());
  sycl::queue& queue = at::xpu::getCurrentXPUStream(activations.device().index()).queue();
  // Prefix workspace, stream-ordered through the caching allocator.
  at::Tensor workspace = at::empty({2 * experts + 3}, rows_per_expert.options());
  GroupedPrefillParams params{
      activations.data_ptr(),
      weights.data_ptr(),
      output.data_ptr(),
      rows_per_expert.data_ptr<int>(),
      static_cast<int>(experts),
      static_cast<int>(n),
      static_cast<int>(k),
      chunk_tails == 1,
      workspace.data_ptr<int>(),
      row_dest};
  if (activations.scalar_type() == at::kBFloat16) {
    if (k_major) {
      dispatch_grouped_prefill<cutlass::bfloat16_t, true>(queue, params, total_rows, tiles_per_wg, epilogue);
    } else {
      dispatch_grouped_prefill<cutlass::bfloat16_t, false>(queue, params, total_rows, tiles_per_wg, epilogue);
    }
  } else {
    return false;
  }
  return true;
}

}  // namespace

// Returns false when the shape is outside this kernel's fast path so the
// caller can fall back: bf16, K and N multiples of 32 (N a multiple of 64 with
// an epilogue), and at least `min_avg_rows` rows per expert.
//   gate_up_interleaved: output is [rows, N / 2] = silu(gate) * up of weights
//     whose gate/up rows are interleaved in 32-row blocks.
//   row_dest: output is [routes, N] and sorted row r goes to output row
//     row_dest[r] (negative: skipped); the weights' N rows must be permuted
//     within 64-row blocks, see sgl_kernel.restore_gemm_column_permutation.
SGL_KERNEL_EXPORT bool moe_grouped_mm_prefill_xe35(
    torch::Tensor& output,
    const torch::Tensor& activations,
    const torch::Tensor& weights,
    const torch::Tensor& rows_per_expert,
    int64_t min_avg_rows,
    bool gate_up_interleaved,
    const std::optional<at::Tensor>& row_dest) {
  TORCH_CHECK(!(gate_up_interleaved && row_dest.has_value()), "gate_up_interleaved and row_dest are exclusive");
  if (row_dest.has_value()) {
    TORCH_CHECK(
        row_dest->scalar_type() == at::kInt && row_dest->is_contiguous() && row_dest->numel() == activations.size(0),
        "row_dest must be a contiguous int32 tensor with one entry per sorted row");
  }
  return launch_prefill(
      output,
      activations,
      weights,
      rows_per_expert,
      min_avg_rows,
      gate_up_interleaved ? PrefillEpilogue::kSiluMul
                          : (row_dest.has_value() ? PrefillEpilogue::kScatterRows : PrefillEpilogue::kStore),
      row_dest.has_value() ? row_dest->data_ptr<int>() : nullptr);
}

#undef SYCL_INTEL_TARGET
