#define CUTE_ENABLE_XE_BLOCK_2D_ASSERT

#include <ATen/ATen.h>
#include <c10/core/DeviceGuard.h>
#include <c10/xpu/XPUStream.h>
#include <torch/all.h>

#include <cstdint>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <sycl/sycl.hpp>

#include "Utils.h"
#include "cute/tensor.hpp"
#include "cutlass/gemm/collective/xe_mma_blockscaled_scale_traits.hpp"
#include "cutlass/numeric_types.h"
#include "sgl_kernel_export.h"

namespace {

using namespace cute;

constexpr int64_t kHeadDim = 128;
constexpr int64_t kPackedDim = kHeadDim / 2;
constexpr int64_t kGroupSize = 32;
constexpr int64_t kNumGroups = kHeadDim / kGroupSize;
constexpr int64_t kCacheBytesPerToken = kPackedDim + kNumGroups;

struct Fp4PagedMqaLogitsXe35Kernel {
  using Element = cutlass::float_e2m1_t;
  using Scale = cutlass::float_ue8m0_t;
  using Tile = Shape<_32, _64, _64>;
  using Subgroups = Layout<Shape<_1, _4, _1>, Stride<_4, _1, _0>>;
  using Mma = typename TiledMMAHelper<MMA_Atom<XE_BDPAS_TT<8, float, Element>>, Layout<Tile>, Subgroups>::TiledMMA;

  static constexpr int kBlockHeads = 32;
  static constexpr int kBlockTokens = 64;
  static constexpr int kTileK = 64;
  static constexpr int kSubgroupSize = 16;
  static constexpr int kThreads = size(Mma{});
  static constexpr int kSgM = 32;
  static constexpr int kSgN = 16;
  using ScaleCopyA = typename cutlass::gemm::collective::ScaleCopyTraits<Scale, 2, kSgM>::Type;
  using ScaleCopyB = typename cutlass::gemm::collective::ScaleCopyTraits<Scale, 2, kSgN>::Type;
  using ScaleBlockA = Shape<Int<ScaleCopyA::AtomHeight>, Int<ScaleCopyA::AtomWidth / ScaleCopyA::BlockCount>>;
  using ScaleBlockB = Shape<Int<ScaleCopyB::AtomHeight>, Int<ScaleCopyB::AtomWidth / ScaleCopyB::BlockCount>>;

  const uint8_t* q;
  const uint8_t* q_scales;
  const uint8_t* cache;
  const float* weights;
  const int32_t* seq_lens;
  const int32_t* block_tables;
  float* output;
  int64_t heads;
  int64_t page_size;
  int64_t max_blocks;
  int64_t max_seq_len;
  int64_t tiles_per_page;

  // Assemble BDPAS's scale-register layout from the token-major cache/Q
  // scales, without transposing them into an MN-major temporary tensor.
  template <class CopyOp, int SgMN, class Fragment, class Tensor>
  CUTLASS_DEVICE static void
  load_scales(Fragment& fragment, const Tensor& scales, int64_t mn_base, int k_base, int64_t mn_extent, int lane) {
    constexpr int block_width = CopyOp::AtomWidth / CopyOp::BlockCount;
    constexpr int block_size = CopyOp::AtomHeight * block_width;
    constexpr int values = CopyOp::AtomHeight * CopyOp::AtomWidth / kSubgroupSize;
    constexpr int tiles = ceil_div(SgMN, CopyOp::AtomWidth);
    CUTE_UNROLL
    for (int tile = 0; tile < tiles; ++tile) {
      CUTE_UNROLL
      for (int value = 0; value < values; ++value) {
        const int linear = lane + kSubgroupSize * value;
        const int block = linear / block_size;
        const int offset = linear % block_size;
        const int64_t mn = mn_base + tile * CopyOp::AtomWidth + block * block_width + offset % block_width;
        const int k = k_base + offset / block_width;
        fragment(value, tile, 0) = mn < mn_extent ? scales(mn, k) : Scale(0);
      }
    }
  }

  void operator()(sycl::nd_item<2> item) const {
    const int64_t batch = item.get_group(0);
    const int64_t tile = item.get_group(1);
    const int64_t logical_page = tile / tiles_per_page;
    const int64_t page_offset = (tile % tiles_per_page) * kBlockTokens;
    const int64_t start = logical_page * page_size + page_offset;
    const int tid = item.get_local_id(1);
    const int lane = tid % kSubgroupSize;
    const int subgroup_n = (tid / kSubgroupSize) * kSgN;
    const int64_t token = start + subgroup_n + lane;
    if (start >= max_seq_len) return;
    if (start >= seq_lens[batch]) {
      if (token < max_seq_len && page_offset + subgroup_n + lane < page_size)
        output[batch * max_seq_len + token] = 0.0f;
      return;
    }

    const int32_t physical_page = block_tables[batch * max_blocks + logical_page];
    const uint8_t* page = cache + static_cast<int64_t>(physical_page) * page_size * kCacheBytesPerToken;
    // Each page contains a packed-payload plane followed by a UE8M0 scale plane.
    auto keys = make_tensor(
        reinterpret_cast<const Element*>(page),
        make_layout(make_shape(page_size, kHeadDim), make_stride(kHeadDim, _1{})));
    auto key_scales = make_tensor(
        reinterpret_cast<const Scale*>(page + page_size * kPackedDim),
        make_layout(make_shape(page_size, kNumGroups), make_stride(kNumGroups, _1{})));
    auto queries = make_tensor(
        reinterpret_cast<const Element*>(q + batch * heads * kPackedDim),
        make_layout(make_shape(heads, kHeadDim), make_stride(kHeadDim, _1{})));
    auto query_scales = make_tensor(
        reinterpret_cast<const Scale*>(q_scales + batch * heads * kNumGroups),
        make_layout(make_shape(heads, kNumGroups), make_stride(kNumGroups, _1{})));

    Mma mma;
    auto thr_mma = mma.get_slice(tid);
    auto cQ = make_identity_tensor(queries.shape());
    auto cK = make_identity_tensor(keys.shape());
    auto gQ = local_tile(cQ, select<0, 2>(Tile{}), make_coord(_, _));
    auto gK = local_tile(cK, select<1, 2>(Tile{}), make_coord(page_offset / kBlockTokens, _));
    auto copy_q = make_block_2d_copy_A(mma, queries);
    auto copy_k = make_block_2d_copy_B(mma, keys);
    auto thr_copy_q = copy_q.get_slice(tid);
    auto thr_copy_k = copy_k.get_slice(tid);
    auto src_q = thr_copy_q.partition_S(gQ);
    auto src_k = thr_copy_k.partition_S(gK);
    auto loaded_q = thr_copy_q.partition_sg_fragment_D(gQ(_, _, 0, 0));
    auto loaded_k = thr_copy_k.partition_sg_fragment_D(gK(_, _, 0));
    auto frag_q = thr_mma.partition_sg_fragment_A(gQ(_, _, 0, 0));
    auto frag_k = thr_mma.partition_sg_fragment_B(gK(_, _, 0));
    auto accum = partition_fragment_C(mma, select<0, 1>(Tile{}));
    auto coords = thr_mma.partition_C(make_identity_tensor(select<0, 1>(Tile{})));
    static_assert(size<2>(decltype(accum.layout()){}) == 1);

    auto scale_q = make_tensor<Scale>(
        Layout<Shape<Int<ScaleCopyA::AtomHeight * ScaleCopyA::AtomWidth / kSubgroupSize>, _1, _1>>{});
    auto scale_k = make_tensor<Scale>(
        Layout<Shape<Int<ScaleCopyB::AtomHeight * ScaleCopyB::AtomWidth / kSubgroupSize>, _1, _1>>{});
    using ScaleVectorQ = intel::vector_t<Scale, decltype(size(scale_q))::value>;
    using ScaleVectorK = intel::vector_t<Scale, decltype(size(scale_k))::value>;
    auto [m_offsets, n_offsets, qk_offsets, kk_offsets] = cutlass::gemm::collective::make_scaled_offsets<
        decltype(size<1>(frag_q.shape()))::value,
        decltype(size<1>(frag_k.shape()))::value,
        decltype(size<2>(frag_q.shape()))::value,
        get<2>(typename Mma::Shape_MNK{}),
        kGroupSize,
        ScaleBlockA,
        ScaleBlockB>();

    float score = 0.0f;
    for (int64_t head_tile = 0; head_tile < ceil_div(heads, kBlockHeads); ++head_tile) {
      clear(accum);
      CUTE_UNROLL
      for (int k = 0; k < kHeadDim / kTileK; ++k) {
        load_scales<ScaleCopyA, kSgM>(scale_q, query_scales, head_tile * kBlockHeads, k * 2, heads, lane);
        load_scales<ScaleCopyB, kSgN>(scale_k, key_scales, page_offset + subgroup_n, k * 2, page_size, lane);
        copy(copy_q, src_q(_, _, _, head_tile, k), loaded_q);
        copy(copy_k, src_k(_, _, _, k), loaded_k);
        reorder(loaded_q, frag_q);
        reorder(loaded_k, frag_k);
        auto scales_q = make_tensor(
            recast<ScaleVectorQ>(scale_q).data(),
            make_layout(Shape<_1, decltype(size<1>(frag_q.shape())), _1>{}, Stride<_1, _0, _0>{}));
        auto scales_k = make_tensor(
            recast<ScaleVectorK>(scale_k).data(),
            make_layout(Shape<_1, decltype(size<1>(frag_k.shape())), _1>{}, Stride<_1, _0, _0>{}));
        gemm(
            mma,
            make_zip_tensor(frag_q, scales_q, m_offsets, qk_offsets),
            make_zip_tensor(frag_k, scales_k, n_offsets, kk_offsets),
            accum);
      }
      CUTE_UNROLL
      for (int i = 0; i < size(accum); ++i) {
        const int64_t head = head_tile * kBlockHeads + get<0>(coords(i));
        if (head < heads) score += sycl::fmax(accum(i), 0.0f) * weights[batch * heads + head];
      }
    }
    if (token < max_seq_len && page_offset + subgroup_n + lane < page_size)
      output[batch * max_seq_len + token] = token < seq_lens[batch] ? score : 0.0f;
  }
};

}  // namespace

SGL_KERNEL_EXPORT torch::Tensor fp4_paged_mqa_logits(
    const torch::Tensor& q_fp4_input,
    const torch::Tensor& q_scale_input,
    const torch::Tensor& kv_cache,
    const torch::Tensor& weights,
    const torch::Tensor& seq_lens,
    const torch::Tensor& block_tables,
    const std::optional<torch::Tensor>& schedule_metadata,
    int64_t max_seq_len,
    bool clean_logits) {
  (void)schedule_metadata;
  (void)clean_logits;
  auto q_fp4 = q_fp4_input;
  auto q_scale = q_scale_input;
  CHECK_INPUT(q_fp4);
  CHECK_INPUT(q_scale);
  if (q_fp4.scalar_type() == at::kChar) q_fp4 = q_fp4.view(at::kByte);
  if (q_scale.scalar_type() != at::kByte) {
    TORCH_CHECK(q_scale.dim() > 0, "q_scale must have at least one dimension");
    const int64_t heads = q_scale.size(-1);
    TORCH_CHECK(heads > 0, "q_scale head dimension must be positive");
    auto q_scale_bytes = q_scale.view(at::kByte);
    TORCH_CHECK(
        q_scale_bytes.size(-1) % heads == 0, "q_scale byte representation must be divisible by its head dimension");
    std::vector<int64_t> q_scale_shape(q_scale.sizes().begin(), q_scale.sizes().end() - 1);
    q_scale_shape.push_back(heads);
    q_scale_shape.push_back(q_scale_bytes.size(-1) / heads);
    q_scale = q_scale_bytes.reshape(q_scale_shape);
  }
  if (q_fp4.dim() == 4) q_fp4 = q_fp4.squeeze(1);
  if (q_scale.dim() == 4) q_scale = q_scale.squeeze(1);
  CHECK_INPUT(kv_cache);
  CHECK_INPUT(weights);
  CHECK_INPUT(seq_lens);
  CHECK_INPUT(block_tables);
  for (const auto& tensor : {q_scale, kv_cache, weights, seq_lens, block_tables})
    TORCH_CHECK(tensor.device() == q_fp4.device(), "all inputs must be on the same XPU device");
  TORCH_CHECK(q_fp4.dim() == 3 && q_scale.dim() == 3, "q_fp4/q_scale must be [B,H,D]");
  TORCH_CHECK(q_fp4.size(2) == kPackedDim && q_scale.size(2) == kNumGroups, "invalid FP4 Q shape");
  TORCH_CHECK(q_scale.size(0) == q_fp4.size(0) && q_scale.size(1) == q_fp4.size(1), "Q scale shape mismatch");
  TORCH_CHECK(
      kv_cache.dim() == 4 && kv_cache.size(2) == 1 && kv_cache.size(3) == kCacheBytesPerToken,
      "kv_cache must be [pages,page,1,68]");
  TORCH_CHECK(
      weights.dim() == 2 && weights.size(0) == q_fp4.size(0) && weights.size(1) == q_fp4.size(1),
      "weights must be [B,H]");
  TORCH_CHECK(
      q_fp4.scalar_type() == at::kByte && q_scale.scalar_type() == at::kByte && kv_cache.scalar_type() == at::kByte,
      "FP4 buffers must be uint8");
  TORCH_CHECK(weights.scalar_type() == at::kFloat, "weights must be float32");
  TORCH_CHECK(
      seq_lens.scalar_type() == at::kInt && block_tables.scalar_type() == at::kInt,
      "seq_lens/block_tables must be int32");
  TORCH_CHECK(seq_lens.numel() == q_fp4.size(0), "seq_lens must have B elements");
  TORCH_CHECK(block_tables.dim() == 2 && block_tables.size(0) == q_fp4.size(0), "block_tables shape mismatch");
  const int64_t page_size = kv_cache.size(1);
  TORCH_CHECK(page_size > 0 && page_size % 16 == 0, "Xe35 FP4 page_size must be a positive multiple of 16");
  TORCH_CHECK(
      max_seq_len > 0 && block_tables.size(1) >= (max_seq_len - 1) / page_size + 1,
      "block table does not cover max_seq_len");

  const c10::DeviceGuard device_guard(q_fp4.device());
  auto output = torch::empty({q_fp4.size(0), max_seq_len}, q_fp4.options().dtype(torch::kFloat32));
  if (q_fp4.numel() == 0) return output.zero_();
  TORCH_CHECK(
      reinterpret_cast<uintptr_t>(q_fp4.data_ptr()) % 64 == 0 &&
          reinterpret_cast<uintptr_t>(kv_cache.data_ptr()) % 64 == 0,
      "Xe35 FP4 Q and KV cache must be 64-byte aligned");
  const int64_t tiles_per_page =
      (page_size + Fp4PagedMqaLogitsXe35Kernel::kBlockTokens - 1) / Fp4PagedMqaLogitsXe35Kernel::kBlockTokens;
  const int64_t pages = (max_seq_len - 1) / page_size + 1;
  Fp4PagedMqaLogitsXe35Kernel kernel{
      q_fp4.data_ptr<uint8_t>(),
      q_scale.data_ptr<uint8_t>(),
      kv_cache.data_ptr<uint8_t>(),
      weights.data_ptr<float>(),
      seq_lens.data_ptr<int32_t>(),
      block_tables.data_ptr<int32_t>(),
      output.data_ptr<float>(),
      q_fp4.size(1),
      page_size,
      block_tables.size(1),
      max_seq_len,
      tiles_per_page};
  auto& queue = c10::xpu::getCurrentXPUStream().queue();
  queue.submit([&](sycl::handler& cgh) {
    constexpr int threads = Fp4PagedMqaLogitsXe35Kernel::kThreads;
    syclex::properties properties{syclex::sub_group_size<16>, sycl::ext::intel::experimental::grf_size<128>};
    cgh.parallel_for(
        sycl::nd_range<2>(sycl::range<2>(q_fp4.size(0), pages * tiles_per_page * threads), sycl::range<2>(1, threads)),
        properties,
        kernel);
  });
  return output;
}
