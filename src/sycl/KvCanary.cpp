// Ports of SGLang's CUDA kv-canary kernels (python/sglang/kernels/jit/csrc/kv_canary/). Nothing here
// reads device memory on the host, so every launch can be captured in an XPU graph.

#include <ATen/ATen.h>
#include <c10/core/DeviceGuard.h>

#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <limits>

#include "SGLKernelPerf.h"
#include "SYCLHelpers.h"
#include "Utils.h"
#include "comm/General.h"
#include "sgl_kernel_export.h"

namespace at::native::xpu {

namespace kv_canary {

constexpr uint64_t kCanaryChainAnchor = 0xC0FFEE1234567890ULL;

// Slot 0 is reserved for padded-token dummy writes and req_to_token is zero-initialized, so a 0 slot
// is never treated as a real KV slot.
constexpr int64_t kTokenToKvSlotPadding = 0;

constexpr int kCanaryFieldsPerSlot = 4;
constexpr int kCanaryFieldToken = 0;
constexpr int kCanaryFieldPosition = 1;
constexpr int kCanaryFieldPrevHash = 2;
constexpr int kCanaryFieldRealKvHash = 3;

constexpr int kViolationFields = 8;
constexpr int kViolationFieldKernelKind = 0;
constexpr int kViolationFieldSlotIdx = 1;
constexpr int kViolationFieldPosition = 2;
constexpr int kViolationFieldStoredToken = 3;
constexpr int kViolationFieldExpectedToken = 4;
constexpr int kViolationFieldStoredChainHash = 5;
constexpr int kViolationFieldExpectedAux = 6;
constexpr int kViolationFieldFailReasonBits = 7;

constexpr int64_t kVerifyChainHashMismatch = 1LL << 0;
constexpr int64_t kVerifyPositionMismatch = 1LL << 1;
constexpr int64_t kVerifyRealKvHashMismatch = 1LL << 2;
constexpr int64_t kWriteTokenMismatch = 1LL << 3;
constexpr int64_t kWritePositionMismatch = 1LL << 4;
constexpr int64_t kVerifyTokenMismatch = 1LL << 5;

constexpr int32_t kRealKvHashModeNone = 0;
constexpr int32_t kRealKvHashModePartial = 1;
constexpr int32_t kRealKvHashModeAll = 2;

constexpr int kMaxRealKvSources = 4;
constexpr int kRealKvSourceFieldsPerEntry = 3;
constexpr int kRealKvSourceFieldPageSize = 0;
constexpr int kRealKvSourceFieldNumBytesPerToken = 1;
constexpr int kRealKvSourceFieldReadBytes = 2;

// Slot, row and position indices come from device tensors, so the host cannot check them without a
// sync. Out of range means SGLang's own bookkeeping is broken (its torch reference raises IndexError),
// so the kernels abort instead of touching memory outside the tensor. SYCL_KERNEL_ASSERT is PyTorch's
// c10 macro, live in release builds; it aborts on the host after the kernel ends, so every site also
// skips the access.
constexpr int64_t kVerifyGroupSize = 512;
constexpr int64_t kVerifyGroups = 64;
constexpr int64_t kPlanEntriesGroupSize = 128;
constexpr int64_t kPlanEntriesGroupsPerComputeUnit = 8;
// One work-group per request, as CUDA uses one block per request. The chain hash is serial, but each
// slot's real-KV hash is not, so the whole work-group folds those in parallel.
constexpr int64_t kWriteGroupSize = 128;

template <typename T>
inline T atomic_add(T* ptr, T value) {
  sycl::
      atomic_ref<T, sycl::memory_order::relaxed, sycl::memory_scope::device, sycl::access::address_space::global_space>
          ref(*ptr);
  return ref.fetch_add(value);
}

struct RealKvSourceHandle {
  const uint8_t* tensor;
  int64_t row_stride_bytes;
  int32_t page_size;
  int32_t num_bytes_per_token;
  int32_t read_bytes;
  bool words_aligned;
};

struct RealKvSources {
  RealKvSourceHandle sources[kMaxRealKvSources];
  int32_t num_sources;
  int32_t mode;
};

inline uint64_t splitmix64(uint64_t x) {
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
  return x ^ (x >> 31);
}

inline uint64_t splitmix64_mix3(uint64_t a, uint64_t b, uint64_t c) {
  uint64_t h = splitmix64(a);
  h = splitmix64(h ^ b);
  h = splitmix64(h ^ c);
  return h;
}

inline uint64_t real_kv_fold_one_source(const RealKvSourceHandle& src, int64_t slot_idx, int32_t mode) {
  const int64_t effective_read_bytes = (mode == kRealKvHashModePartial) ? 16 : src.read_bytes;
  const int64_t row = slot_idx / src.page_size;
  const int64_t col_within_page = slot_idx % src.page_size;
  // Row stride and token width are multiples of 16, so only the base can break 8-byte alignment;
  // SGLang allows that (a sliced KV view), so such sources load word by word through memcpy.
  const uint8_t* base = src.tensor + row * src.row_stride_bytes + col_within_page * src.num_bytes_per_token;
  uint64_t acc = 0ULL;
  for (int64_t byte_offset = 0; byte_offset < effective_read_bytes; byte_offset += 16) {
    uint64_t words[2];
    if (src.words_aligned) {
      const uint64_t* aligned = reinterpret_cast<const uint64_t*>(base + byte_offset);
      words[0] = aligned[0];
      words[1] = aligned[1];
    } else {
      std::memcpy(words, base + byte_offset, sizeof(words));
    }
    acc = splitmix64(acc ^ words[0]);
    acc = splitmix64(acc ^ words[1]);
  }
  return acc;
}

inline uint64_t real_kv_fold_sources(const RealKvSources& s, int64_t slot_idx) {
  if (s.mode == kRealKvHashModeNone || s.num_sources <= 0) {
    return 0ULL;
  }
  uint64_t acc = 0ULL;
  for (int i = 0; i < s.num_sources; ++i) {
    acc = splitmix64(acc ^ real_kv_fold_one_source(s.sources[i], slot_idx, s.mode));
  }
  return acc;
}

struct ViolationSink {
  int64_t* ring;
  int32_t* write_index;
  int32_t ring_capacity;
  int32_t kernel_kind;
};

inline void record_violation(
    const ViolationSink& sink,
    int64_t slot_idx,
    int64_t position,
    int64_t stored_token,
    int64_t expected_token,
    int64_t stored_chain_hash,
    int64_t expected_aux,
    int64_t fail_reason_bits) {
  // The index is zeroed once and only grows, so it goes negative only if a caller seeds it so or it
  // wraps past INT32_MAX; the ring is full by then, so drop the row instead of writing below the ring.
  const int32_t seq = atomic_add<int32_t>(sink.write_index, 1);
  if (seq >= 0 && seq < sink.ring_capacity) {
    int64_t* dst = sink.ring + static_cast<int64_t>(seq) * kViolationFields;
    dst[kViolationFieldKernelKind] = static_cast<int64_t>(sink.kernel_kind);
    dst[kViolationFieldSlotIdx] = slot_idx;
    dst[kViolationFieldPosition] = position;
    dst[kViolationFieldStoredToken] = stored_token;
    dst[kViolationFieldExpectedToken] = expected_token;
    dst[kViolationFieldStoredChainHash] = stored_chain_hash;
    dst[kViolationFieldExpectedAux] = expected_aux;
    dst[kViolationFieldFailReasonBits] = fail_reason_bits;
  }
}

inline int64_t canary_load_field(const uint8_t* buf, int64_t slot_idx, int64_t slot_stride_bytes, int field) {
  return reinterpret_cast<const int64_t*>(buf + slot_idx * slot_stride_bytes)[field];
}

inline void canary_store_field(uint8_t* buf, int64_t slot_idx, int64_t slot_stride_bytes, int field, int64_t value) {
  reinterpret_cast<int64_t*>(buf + slot_idx * slot_stride_bytes)[field] = value;
}

// Relaxed is enough because the only reader of this field is a later kernel launch, and the launch
// boundary makes the store visible.
inline void
canary_store_field_atomic(uint8_t* buf, int64_t slot_idx, int64_t slot_stride_bytes, int field, int64_t value) {
  sycl::atomic_ref<
      int64_t,
      sycl::memory_order::relaxed,
      sycl::memory_scope::device,
      sycl::access::address_space::global_space>
      ref(reinterpret_cast<int64_t*>(buf + slot_idx * slot_stride_bytes)[field]);
  ref.store(value);
}

inline uint64_t compute_slot_hash(const uint8_t* canary_buf, int64_t slot_stride_bytes, int64_t source_slot_idx) {
  if (source_slot_idx < 0) {
    return splitmix64(kCanaryChainAnchor);
  }
  const int64_t token = canary_load_field(canary_buf, source_slot_idx, slot_stride_bytes, kCanaryFieldToken);
  const int64_t position = canary_load_field(canary_buf, source_slot_idx, slot_stride_bytes, kCanaryFieldPosition);
  const int64_t prev_hash = canary_load_field(canary_buf, source_slot_idx, slot_stride_bytes, kCanaryFieldPrevHash);
  return splitmix64_mix3(
      static_cast<uint64_t>(prev_hash), static_cast<uint64_t>(token), static_cast<uint64_t>(position));
}

inline int32_t find_req_id(const int64_t* verify_offsets, int32_t bs_padded, int64_t tid) {
  int32_t lo = 0;
  int32_t hi = bs_padded;
  while (hi - lo > 1) {
    const int32_t mid = (lo + hi) >> 1;
    if (verify_offsets[mid] <= tid) {
      lo = mid;
    } else {
      hi = mid;
    }
  }
  return lo;
}

inline int64_t swa_translate(const int64_t* lut, int64_t lut_len, int64_t raw_slot) {
  if (raw_slot < 0) {
    return raw_slot;
  }
  int64_t safe = raw_slot;
  if (lut_len > 0 && safe >= lut_len) {
    safe = lut_len - 1;
  }
  return lut[safe];
}

struct PlanEntriesKernel {
  void operator()(sycl::nd_item<1> item) const {
    const int64_t total_verify = verify_offsets[bs_padded];
    if (total_verify <= 0 || *verify_enable == 0) {
      return;
    }
    // The offsets kernel clears verify_enable whenever total_verify exceeds verify_capacity, so this
    // only fires if that contract breaks. Abort like CUDA's __trap(), from one work-item so the error
    // prints once.
    if (total_verify > verify_capacity) {
      if (item.get_global_linear_id() == 0) {
        SYCL_KERNEL_ASSERT(
            total_verify <= verify_capacity && "kv-canary plan_entries: total_verify exceeds verify_capacity");
      }
      return;
    }

    const int64_t stride = static_cast<int64_t>(item.get_global_range(0));
    for (int64_t tid = static_cast<int64_t>(item.get_global_linear_id()); tid < total_verify; tid += stride) {
      const int32_t req_id = find_req_id(verify_offsets, bs_padded, tid);
      const int64_t entry_idx = tid - verify_offsets[req_id];

      const int64_t rp = req_pool_indices[req_id];
      const int64_t prefix_len = prefix_lens[req_id];
      const int64_t window_start =
          (swa_window_size > 0) ? (prefix_len - swa_window_size > 0 ? prefix_len - swa_window_size : 0) : 0;
      const int64_t out_position = window_start + entry_idx;
      if (rp < 0 || rp >= req_to_token_rows || out_position < 0 || out_position >= req_to_token_stride0) {
        SYCL_KERNEL_ASSERT(
            rp >= 0 && rp < req_to_token_rows && out_position >= 0 && out_position < req_to_token_stride0 &&
            "kv-canary plan_entries: request row or position is outside req_to_token");
        continue;
      }

      const int64_t row_base = rp * req_to_token_stride0;
      const int64_t slot_raw = static_cast<int64_t>(req_to_token[row_base + out_position]);
      const int64_t out_slot = has_swa_lut ? swa_translate(full_to_swa_lut, lut_len, slot_raw) : slot_raw;

      int64_t out_prev_slot = -1;
      if (out_position > 0) {
        const int64_t prev_raw = static_cast<int64_t>(req_to_token[row_base + out_position - 1]);
        out_prev_slot = has_swa_lut ? swa_translate(full_to_swa_lut, lut_len, prev_raw) : prev_raw;
      }

      int64_t out_expected_input_id = -1;
      if (has_expected_token_pool) {
        const int64_t sot_pos = out_position + kv_token_id_vs_position_offset;
        if (sot_pos >= 0 && sot_pos < expected_tokens_valid_lens[req_id]) {
          if (rp >= expected_tokens_rows || sot_pos >= expected_tokens_stride0) {
            SYCL_KERNEL_ASSERT(
                rp < expected_tokens_rows && sot_pos < expected_tokens_stride0 &&
                "kv-canary plan_entries: expected-token index is outside req_to_verify_expected_tokens");
            continue;
          }
          out_expected_input_id = static_cast<int64_t>(expected_tokens[rp * expected_tokens_stride0 + sot_pos]);
        }
      }

      out_verify_slot_indices[tid] = out_slot;
      out_verify_expected_tokens[tid] = out_expected_input_id;
      out_verify_expected_positions[tid] = out_position;
      out_verify_prev_slot_indices[tid] = out_prev_slot;
    }
  }

  const int64_t* req_pool_indices;
  const int64_t* prefix_lens;
  const int32_t* req_to_token;
  const int64_t* full_to_swa_lut;
  const int64_t* verify_offsets;
  const int32_t* verify_enable;
  const int32_t* expected_tokens;
  const int64_t* expected_tokens_valid_lens;
  int64_t* out_verify_slot_indices;
  int64_t* out_verify_expected_tokens;
  int64_t* out_verify_expected_positions;
  int64_t* out_verify_prev_slot_indices;
  int32_t bs_padded;
  int64_t verify_capacity;
  int64_t req_to_token_rows;
  int64_t req_to_token_stride0;
  int64_t expected_tokens_rows;
  int64_t expected_tokens_stride0;
  int64_t lut_len;
  int32_t kv_token_id_vs_position_offset;
  int32_t swa_window_size;
  bool has_swa_lut;
  bool has_expected_token_pool;
};

struct VerifyKernel {
  void operator()(sycl::nd_item<1> item) const {
    const int64_t tid = static_cast<int64_t>(item.get_global_linear_id());
    const int64_t stride = static_cast<int64_t>(item.get_global_range(0));

    if (tid == 0) {
      atomic_add<int64_t>(kernel_run_counter, 1);
    }
    if (*verify_enable == 0) {
      return;
    }

    const int64_t active = sycl::min(static_cast<int64_t>(*verify_num_valid), static_cast<int64_t>(verify_capacity));

    uint32_t local_active_count = 0;
    for (int64_t entry_idx = tid; entry_idx < active; entry_idx += stride) {
      ++local_active_count;

      const int64_t slot_idx = verify_slot_indices[entry_idx];
      const int64_t expected_position = verify_expected_positions[entry_idx];
      const int64_t prev_slot_idx = verify_prev_slot_indices[entry_idx];
      const int64_t expected_input_id = check_expected_token ? verify_expected_tokens[entry_idx] : -1;

      if (slot_idx == kTokenToKvSlotPadding) {
        continue;
      }
      // A negative prev slot is the chain anchor, so only its upper end needs a bound.
      if (slot_idx < 0 || slot_idx >= num_slots || prev_slot_idx >= num_slots) {
        SYCL_KERNEL_ASSERT(
            slot_idx >= 0 && slot_idx < num_slots && prev_slot_idx < num_slots &&
            "kv-canary verify: slot index is outside canary_buf");
        continue;
      }

      const int64_t stored_token = canary_load_field(canary_buf, slot_idx, slot_stride_bytes, kCanaryFieldToken);
      const int64_t stored_position = canary_load_field(canary_buf, slot_idx, slot_stride_bytes, kCanaryFieldPosition);
      const int64_t stored_chain_hash =
          canary_load_field(canary_buf, slot_idx, slot_stride_bytes, kCanaryFieldPrevHash);
      const int64_t stored_real_kv_hash =
          canary_load_field(canary_buf, slot_idx, slot_stride_bytes, kCanaryFieldRealKvHash);

      const bool prev_reachable = (prev_slot_idx != kTokenToKvSlotPadding);
      const int64_t expected_chain_hash =
          prev_reachable ? static_cast<int64_t>(compute_slot_hash(canary_buf, slot_stride_bytes, prev_slot_idx))
                         : stored_chain_hash;
      const int64_t expected_real_kv_hash = static_cast<int64_t>(real_kv_fold_sources(sources, slot_idx));

      int64_t fail_reason_bits = 0;
      if (prev_reachable && stored_chain_hash != expected_chain_hash) {
        fail_reason_bits |= kVerifyChainHashMismatch;
      }
      if (check_expected_token && expected_input_id != -1 && stored_token != expected_input_id) {
        fail_reason_bits |= kVerifyTokenMismatch;
      }
      if (stored_position != expected_position) {
        fail_reason_bits |= kVerifyPositionMismatch;
      }
      if (stored_real_kv_hash != expected_real_kv_hash) {
        fail_reason_bits |= kVerifyRealKvHashMismatch;
      }

      if (fail_reason_bits != 0) {
        record_violation(
            sink,
            slot_idx,
            stored_position,
            stored_token,
            expected_input_id,
            stored_chain_hash,
            expected_chain_hash,
            fail_reason_bits);
      }
    }

    // One atomic per sub-group instead of per work-item, as CUDA does per warp.
    const auto sg = item.get_sub_group();
    const uint32_t sg_active_count = sycl::reduce_over_group(sg, local_active_count, sycl::plus<uint32_t>());
    if (sg.leader() && sg_active_count != 0u) {
      atomic_add<int64_t>(slot_run_counter, static_cast<int64_t>(sg_active_count));
    }
  }

  const uint8_t* canary_buf;
  int64_t num_slots;
  int64_t slot_stride_bytes;
  const int64_t* verify_slot_indices;
  const int64_t* verify_expected_tokens;
  const int64_t* verify_expected_positions;
  const int64_t* verify_prev_slot_indices;
  const int32_t* verify_num_valid;
  const int32_t* verify_enable;
  int32_t verify_capacity;
  ViolationSink sink;
  int64_t* slot_run_counter;
  int64_t* kernel_run_counter;
  RealKvSources sources;
  bool check_expected_token;
};

struct WriteKernel {
  void operator()(sycl::nd_item<1> item) const {
    const int64_t r = static_cast<int64_t>(item.get_group(0));
    const int64_t lid = static_cast<int64_t>(item.get_local_id(0));
    const int64_t group_size = static_cast<int64_t>(item.get_local_range(0));

    if (r == 0 && lid == 0) {
      atomic_add<int64_t>(kernel_run_counter, 1);
    }
    // At least one work-group is launched, so also stop at the plan's capacity.
    if (r >= write_req_capacity || r >= static_cast<int64_t>(*write_num_valid_reqs)) {
      return;
    }

    const int64_t entry_start = write_offsets[r];
    const int64_t entry_end = write_offsets[r + 1];
    if (entry_end <= entry_start) {
      return;
    }
    if (entry_start < 0 || entry_end > num_tokens) {
      if (lid == 0) {
        SYCL_KERNEL_ASSERT(
            entry_start >= 0 && entry_end <= num_tokens && "kv-canary write: write_offsets run past input_ids");
      }
      return;
    }
    const int64_t entry_count = entry_end - entry_start;
    const int64_t seed_slot_idx = write_seed_slot_indices[r];
    if (seed_slot_idx >= num_slots) {
      if (lid == 0) {
        SYCL_KERNEL_ASSERT(seed_slot_idx < num_slots && "kv-canary write: seed slot is outside canary_buf");
      }
      return;
    }

    // The chain below never reads the real-KV field, so these stores need no barrier. A slot repeated in
    // one request is stored by several work-items, hence the atomic store.
    const bool fold_real_kv = sources.mode != kRealKvHashModeNone && sources.num_sources > 0;
    if (fold_real_kv) {
      for (int64_t entry_offset = lid; entry_offset < entry_count; entry_offset += group_size) {
        const int64_t slot = out_cache_loc[entry_start + entry_offset];
        // An out-of-range slot is reported by the chain loop below, which sees every slot.
        if (slot >= 0 && slot < num_slots) {
          canary_store_field_atomic(
              canary_buf,
              slot,
              slot_stride_bytes,
              kCanaryFieldRealKvHash,
              static_cast<int64_t>(real_kv_fold_sources(sources, slot)));
        }
      }
    }
    if (lid != 0) {
      return;
    }

    uint64_t running_prev_hash = compute_slot_hash(canary_buf, slot_stride_bytes, seed_slot_idx);

    // Assumes EAGLE topk=1 (a linear chain); a draft tree would give siblings the same position.
    const bool do_chain_position_assert = (seed_slot_idx >= 0) && (*enable_chain_position_assert != 0);
    int64_t running_prev_position = 0;
    if (do_chain_position_assert) {
      running_prev_position = canary_load_field(canary_buf, seed_slot_idx, slot_stride_bytes, kCanaryFieldPosition);
    }

    int64_t entries_written = 0;
    bool slot_out_of_range = false;
    for (int64_t entry_offset = 0; entry_offset < entry_count; ++entry_offset) {
      const int64_t entry_idx = entry_start + entry_offset;
      const int64_t slot = out_cache_loc[entry_idx];
      if (slot < 0) {
        continue;
      }
      if (slot >= num_slots) {
        slot_out_of_range = true;
        continue;
      }
      ++entries_written;

      const int64_t token = input_ids[entry_idx];
      const int64_t position = positions[entry_idx];

      if (enable_write_input_assert) {
        const int64_t expected_token = expected_input_tokens[entry_idx];
        const int64_t expected_position = expected_input_positions[entry_idx];
        int64_t mismatch_bits = 0;
        if (token != expected_token) {
          mismatch_bits |= kWriteTokenMismatch;
        }
        if (position != expected_position) {
          mismatch_bits |= kWritePositionMismatch;
        }
        if (mismatch_bits != 0) {
          record_violation(
              sink,
              slot,
              position,
              token,
              expected_token,
              static_cast<int64_t>(running_prev_hash),
              expected_position,
              mismatch_bits);
        }
      }

      if (do_chain_position_assert) {
        const int64_t expected_position_chain = running_prev_position + 1;
        if (position != expected_position_chain) {
          record_violation(
              sink,
              slot,
              position,
              token,
              token,
              static_cast<int64_t>(running_prev_hash),
              expected_position_chain,
              kWritePositionMismatch);
        }
        running_prev_position = position;
      }

      canary_store_field(canary_buf, slot, slot_stride_bytes, kCanaryFieldToken, token);
      canary_store_field(canary_buf, slot, slot_stride_bytes, kCanaryFieldPosition, position);
      canary_store_field(
          canary_buf, slot, slot_stride_bytes, kCanaryFieldPrevHash, static_cast<int64_t>(running_prev_hash));
      if (!fold_real_kv) {
        canary_store_field(canary_buf, slot, slot_stride_bytes, kCanaryFieldRealKvHash, 0);
      }

      running_prev_hash =
          splitmix64_mix3(running_prev_hash, static_cast<uint64_t>(token), static_cast<uint64_t>(position));
    }

    // Asserting after the loop keeps the assert call out of the serial chain.
    SYCL_KERNEL_ASSERT(!slot_out_of_range && "kv-canary write: out_cache_loc slot is outside canary_buf");
    atomic_add<int64_t>(slot_run_counter, entries_written);
  }

  uint8_t* canary_buf;
  int64_t num_slots;
  int64_t slot_stride_bytes;
  const int64_t* write_offsets;
  const int64_t* write_seed_slot_indices;
  const int32_t* write_num_valid_reqs;
  int64_t write_req_capacity;
  int64_t num_tokens;
  const int64_t* input_ids;
  const int64_t* positions;
  const int64_t* out_cache_loc;
  bool enable_write_input_assert;
  const int64_t* expected_input_tokens;
  const int64_t* expected_input_positions;
  ViolationSink sink;
  int64_t* slot_run_counter;
  int64_t* kernel_run_counter;
  const int32_t* enable_chain_position_assert;
  RealKvSources sources;
};

constexpr uint64_t kCanaryInfoSamplingDigestSalt = 1ULL;
constexpr int64_t kInfoGroupSize = 128;

struct InfoKernel {
  void operator()(sycl::nd_item<1> item) const {
    const int64_t flat = static_cast<int64_t>(item.get_global_linear_id());
    if (flat >= num_rows * num_draft_tokens) {
      return;
    }
    const int64_t row = flat / num_draft_tokens;
    const int64_t col = flat % num_draft_tokens;
    if (accept_lens != nullptr && col >= accept_lens[row]) {
      out[flat] = 0;
      return;
    }
    const int64_t slot = out_cache_loc[flat];
    if (slot < 0) {
      out[flat] = 0;
      return;
    }
    if (slot >= num_slots) {
      SYCL_KERNEL_ASSERT(slot < num_slots && "kv-canary info: out_cache_loc slot is outside canary_buf");
      out[flat] = 0;
      return;
    }
    uint64_t sampling = splitmix64(kCanaryChainAnchor ^ kCanaryInfoSamplingDigestSalt);
    sampling = splitmix64(sampling ^ static_cast<uint64_t>(sycl::bit_cast<uint32_t>(temperatures[row])));
    sampling = splitmix64(sampling ^ static_cast<uint64_t>(sycl::bit_cast<uint32_t>(top_ps[row])));
    sampling = splitmix64(sampling ^ static_cast<uint64_t>(static_cast<int64_t>(top_ks[row])));
    sampling = splitmix64(sampling ^ static_cast<uint64_t>(sycl::bit_cast<uint32_t>(min_ps[row])));
    const uint64_t prefix = compute_slot_hash(canary_buf, slot_stride_bytes, slot);
    const uint64_t token = static_cast<uint64_t>(static_cast<int64_t>(next_token_ids[flat]));
    out[flat] = static_cast<int64_t>(splitmix64_mix3(prefix, token, sampling));
  }

  const uint8_t* canary_buf;
  int64_t num_slots;
  int64_t slot_stride_bytes;
  const int64_t* out_cache_loc;
  const int32_t* next_token_ids;
  const int32_t* accept_lens;
  const float* temperatures;
  const float* top_ps;
  const int32_t* top_ks;
  const float* min_ps;
  int64_t* out;
  int64_t num_rows;
  int64_t num_draft_tokens;
};

inline void check_same_device(const at::Device& device, std::initializer_list<const at::Tensor*> tensors) {
  for (const at::Tensor* t : tensors) {
    TORCH_CHECK(t->device() == device, "kv_canary: all tensors must be on ", device, ", got ", t->device());
  }
}

inline int32_t checked_int32(int64_t value, const char* name) {
  TORCH_CHECK(
      value >= std::numeric_limits<int32_t>::min() && value <= std::numeric_limits<int32_t>::max(),
      "kv_canary: ",
      name,
      " must fit in int32, got ",
      value);
  return static_cast<int32_t>(value);
}

inline void check_xpu_1d(const at::Tensor& t, at::ScalarType dtype, const char* name) {
  TORCH_CHECK(t.is_xpu(), "kv_canary: ", name, " must be on XPU");
  TORCH_CHECK(t.dim() == 1, "kv_canary: ", name, " must be 1-D, got ", t.dim(), "-D");
  TORCH_CHECK(t.scalar_type() == dtype, "kv_canary: ", name, " must be ", dtype, ", got ", t.scalar_type());
  TORCH_CHECK(t.is_contiguous(), "kv_canary: ", name, " must be contiguous");
}

inline void check_xpu_scalar(const at::Tensor& t, at::ScalarType dtype, const char* name) {
  check_xpu_1d(t, dtype, name);
  TORCH_CHECK(t.size(0) == 1, "kv_canary: ", name, " must have shape [1], got ", t.sizes());
}

inline void check_canary_buf(const at::Tensor& canary_buf) {
  TORCH_CHECK(canary_buf.is_xpu(), "kv_canary: canary_buf must be on XPU");
  TORCH_CHECK(canary_buf.dim() == 2, "kv_canary: canary_buf must be 2-D [num_slots, slot_stride_bytes]");
  TORCH_CHECK(canary_buf.scalar_type() == at::kByte, "kv_canary: canary_buf must be uint8");
  TORCH_CHECK(canary_buf.is_contiguous(), "kv_canary: canary_buf must be contiguous");
  TORCH_CHECK(
      reinterpret_cast<uintptr_t>(canary_buf.data_ptr()) % sizeof(int64_t) == 0 &&
          canary_buf.size(1) % static_cast<int64_t>(sizeof(int64_t)) == 0,
      "kv_canary: canary_buf base and slot_stride_bytes must be 8-byte aligned");
  TORCH_CHECK(
      canary_buf.size(1) >= static_cast<int64_t>(kCanaryFieldsPerSlot * sizeof(int64_t)),
      "kv_canary: slot_stride_bytes must hold at least ",
      kCanaryFieldsPerSlot * sizeof(int64_t),
      " bytes per slot, got ",
      canary_buf.size(1));
}

inline ViolationSink
make_sink(const at::Tensor& violation_ring, const at::Tensor& violation_write_index, int64_t kernel_kind) {
  TORCH_CHECK(violation_ring.is_xpu(), "kv_canary: violation_ring must be on XPU");
  TORCH_CHECK(
      violation_ring.dim() == 2 && violation_ring.size(1) == kViolationFields,
      "kv_canary: violation_ring must have shape [ring_capacity, ",
      kViolationFields,
      "], got ",
      violation_ring.sizes());
  TORCH_CHECK(violation_ring.scalar_type() == at::kLong, "kv_canary: violation_ring must be int64");
  TORCH_CHECK(violation_ring.is_contiguous(), "kv_canary: violation_ring must be contiguous");
  check_xpu_scalar(violation_write_index, at::kInt, "violation_write_index");
  TORCH_CHECK(
      violation_ring.size(0) <= std::numeric_limits<int32_t>::max(),
      "kv_canary: ring_capacity must fit in int32, got ",
      violation_ring.size(0));
  ViolationSink sink{};
  sink.ring = violation_ring.data_ptr<int64_t>();
  sink.write_index = violation_write_index.data_ptr<int32_t>();
  sink.ring_capacity = static_cast<int32_t>(violation_ring.size(0));
  sink.kernel_kind = checked_int32(kernel_kind, "kernel_kind");
  return sink;
}

inline RealKvSources make_sources(
    const at::Tensor& real_kv_buf_0,
    const at::Tensor& real_kv_buf_1,
    const at::Tensor& real_kv_buf_2,
    const at::Tensor& real_kv_buf_3,
    const at::Tensor& real_kv_source_params,
    int64_t num_sources,
    int64_t real_kv_hash_mode,
    int64_t num_slots) {
  TORCH_CHECK(
      num_sources >= 0 && num_sources <= kMaxRealKvSources,
      "kv_canary: num_sources must be in [0, ",
      kMaxRealKvSources,
      "], got ",
      num_sources);
  TORCH_CHECK(
      real_kv_hash_mode == kRealKvHashModeNone || real_kv_hash_mode == kRealKvHashModePartial ||
          real_kv_hash_mode == kRealKvHashModeAll,
      "kv_canary: unknown real_kv_hash_mode ",
      real_kv_hash_mode);
  // A small host table filled from Python dataclasses, as in the CUDA ABI.
  TORCH_CHECK(real_kv_source_params.is_cpu(), "kv_canary: real_kv_source_params must be a CPU tensor");
  TORCH_CHECK(
      real_kv_source_params.scalar_type() == at::kInt && real_kv_source_params.is_contiguous() &&
          real_kv_source_params.dim() == 2 && real_kv_source_params.size(0) == kMaxRealKvSources &&
          real_kv_source_params.size(1) == kRealKvSourceFieldsPerEntry,
      "kv_canary: real_kv_source_params must be a contiguous int32 [",
      kMaxRealKvSources,
      ", ",
      kRealKvSourceFieldsPerEntry,
      "] tensor");

  const at::Tensor* bufs[kMaxRealKvSources] = {&real_kv_buf_0, &real_kv_buf_1, &real_kv_buf_2, &real_kv_buf_3};
  const int32_t* params = real_kv_source_params.data_ptr<int32_t>();
  RealKvSources s{};
  for (int i = 0; i < kMaxRealKvSources; ++i) {
    const at::Tensor& buf = *bufs[i];
    TORCH_CHECK(buf.is_xpu(), "kv_canary: real_kv_buf_", i, " must be on XPU");
    TORCH_CHECK(
        buf.dim() == 2 && buf.scalar_type() == at::kByte && buf.stride(1) == 1,
        "kv_canary: real_kv_buf_",
        i,
        " must be a 2-D uint8 tensor with packed rows");
    s.sources[i].tensor = buf.data_ptr<uint8_t>();
    s.sources[i].row_stride_bytes = buf.stride(0);
    s.sources[i].page_size = params[i * kRealKvSourceFieldsPerEntry + kRealKvSourceFieldPageSize];
    s.sources[i].num_bytes_per_token = params[i * kRealKvSourceFieldsPerEntry + kRealKvSourceFieldNumBytesPerToken];
    s.sources[i].read_bytes = params[i * kRealKvSourceFieldsPerEntry + kRealKvSourceFieldReadBytes];
    s.sources[i].words_aligned = reinterpret_cast<uintptr_t>(s.sources[i].tensor) % sizeof(uint64_t) == 0;
    if (i < num_sources) {
      const RealKvSourceHandle& src = s.sources[i];
      TORCH_CHECK(src.page_size >= 1, "kv_canary: real_kv source ", i, " page_size must be >= 1");
      TORCH_CHECK(
          src.num_bytes_per_token > 0 && src.num_bytes_per_token % 16 == 0,
          "kv_canary: real_kv source ",
          i,
          " num_bytes_per_token must be a positive multiple of 16, got ",
          src.num_bytes_per_token);
      TORCH_CHECK(
          src.read_bytes > 0 && src.read_bytes % 16 == 0 && src.read_bytes <= src.num_bytes_per_token,
          "kv_canary: real_kv source ",
          i,
          " read_bytes must be a positive multiple of 16 <= num_bytes_per_token, got ",
          src.read_bytes);
      TORCH_CHECK(
          src.row_stride_bytes % 16 == 0, "kv_canary: real_kv source ", i, " row stride must be a multiple of 16");
      TORCH_CHECK(
          buf.size(1) >= static_cast<int64_t>(src.page_size) * src.num_bytes_per_token,
          "kv_canary: real_kv source ",
          i,
          " row is ",
          buf.size(1),
          " bytes but page_size x num_bytes_per_token needs ",
          static_cast<int64_t>(src.page_size) * src.num_bytes_per_token);
      // The kernels bound every slot by num_slots, so this also bounds the row each slot maps to.
      TORCH_CHECK(
          (num_slots + src.page_size - 1) / src.page_size <= buf.size(0),
          "kv_canary: real_kv source ",
          i,
          " has ",
          buf.size(0),
          " rows but ",
          num_slots,
          " canary slots need ",
          (num_slots + src.page_size - 1) / src.page_size);
    }
  }
  s.num_sources = static_cast<int32_t>(num_sources);
  s.mode = static_cast<int32_t>(real_kv_hash_mode);
  return s;
}

}  // namespace kv_canary

SGL_KERNEL_EXPORT void kv_canary_plan_entries(
    const at::Tensor& req_pool_indices,
    const at::Tensor& prefix_lens,
    const at::Tensor& req_to_token,
    const std::optional<at::Tensor>& full_to_swa_index_mapping,
    const at::Tensor& verify_offsets_scratch,
    const at::Tensor& verify_enable,
    const std::optional<at::Tensor>& req_to_verify_expected_tokens,
    const std::optional<at::Tensor>& req_to_verify_expected_tokens_valid_lens,
    at::Tensor& out_verify_slot_indices,
    at::Tensor& out_verify_expected_tokens,
    at::Tensor& out_verify_expected_positions,
    at::Tensor& out_verify_prev_slot_indices,
    int64_t kv_token_id_vs_position_offset,
    int64_t swa_window_size) {
  using namespace kv_canary;
  check_xpu_1d(req_pool_indices, at::kLong, "req_pool_indices");
  check_xpu_1d(prefix_lens, at::kLong, "prefix_lens");
  TORCH_CHECK(prefix_lens.size(0) == req_pool_indices.size(0), "kv_canary: prefix_lens must match req_pool_indices");
  check_xpu_1d(verify_offsets_scratch, at::kLong, "verify_offsets_scratch");
  check_xpu_scalar(verify_enable, at::kInt, "verify_enable");
  check_xpu_1d(out_verify_slot_indices, at::kLong, "out_verify_slot_indices");
  const int64_t verify_capacity = out_verify_slot_indices.size(0);
  for (const at::Tensor* t :
       {&out_verify_expected_tokens, &out_verify_expected_positions, &out_verify_prev_slot_indices}) {
    check_xpu_1d(*t, at::kLong, "out_verify_*");
    TORCH_CHECK(t->size(0) == verify_capacity, "kv_canary: every out_verify_* tensor must have verify_capacity rows");
  }
  TORCH_CHECK(req_to_token.is_xpu() && req_to_token.dim() == 2, "kv_canary: req_to_token must be a 2-D XPU tensor");
  TORCH_CHECK(req_to_token.scalar_type() == at::kInt, "kv_canary: req_to_token must be int32");
  TORCH_CHECK(req_to_token.is_contiguous(), "kv_canary: req_to_token must be contiguous");

  const bool has_swa_lut = full_to_swa_index_mapping.has_value();
  const bool has_expected_token_pool = req_to_verify_expected_tokens.has_value();
  TORCH_CHECK(
      !has_expected_token_pool || req_to_verify_expected_tokens_valid_lens.has_value(),
      "kv_canary: req_to_verify_expected_tokens_valid_lens must be set when req_to_verify_expected_tokens is set");

  const int64_t bs_padded = req_pool_indices.size(0);
  TORCH_CHECK(
      verify_offsets_scratch.size(0) >= bs_padded + 1,
      "kv_canary: verify_offsets_scratch length must be >= bs_padded + 1");
  // find_req_id adds two int32 indices, so keep their sum in range.
  TORCH_CHECK(
      bs_padded <= std::numeric_limits<int32_t>::max() / 2, "kv_canary: bs_padded is too large, got ", bs_padded);

  PlanEntriesKernel kernel{};
  kernel.req_pool_indices = req_pool_indices.data_ptr<int64_t>();
  kernel.prefix_lens = prefix_lens.data_ptr<int64_t>();
  kernel.req_to_token = req_to_token.data_ptr<int32_t>();
  kernel.verify_offsets = verify_offsets_scratch.data_ptr<int64_t>();
  kernel.verify_enable = verify_enable.data_ptr<int32_t>();
  kernel.out_verify_slot_indices = out_verify_slot_indices.data_ptr<int64_t>();
  kernel.out_verify_expected_tokens = out_verify_expected_tokens.data_ptr<int64_t>();
  kernel.out_verify_expected_positions = out_verify_expected_positions.data_ptr<int64_t>();
  kernel.out_verify_prev_slot_indices = out_verify_prev_slot_indices.data_ptr<int64_t>();
  kernel.bs_padded = static_cast<int32_t>(bs_padded);
  kernel.verify_capacity = verify_capacity;
  kernel.req_to_token_rows = req_to_token.size(0);
  kernel.req_to_token_stride0 = req_to_token.size(1);
  kernel.kv_token_id_vs_position_offset =
      checked_int32(kv_token_id_vs_position_offset, "kv_token_id_vs_position_offset");
  kernel.swa_window_size = checked_int32(swa_window_size, "swa_window_size");
  kernel.has_swa_lut = has_swa_lut;
  kernel.has_expected_token_pool = has_expected_token_pool;
  if (has_swa_lut) {
    const at::Tensor& lut = full_to_swa_index_mapping.value();
    check_xpu_1d(lut, at::kLong, "full_to_swa_index_mapping");
    // swa_translate clamps to the last entry, as CUDA does, so it needs at least one.
    TORCH_CHECK(lut.size(0) > 0, "kv_canary: full_to_swa_index_mapping must not be empty");
    kernel.full_to_swa_lut = lut.data_ptr<int64_t>();
    kernel.lut_len = lut.size(0);
  }
  if (has_expected_token_pool) {
    const at::Tensor& pool = req_to_verify_expected_tokens.value();
    TORCH_CHECK(
        pool.is_xpu() && pool.dim() == 2 && pool.scalar_type() == at::kInt && pool.is_contiguous(),
        "kv_canary: req_to_verify_expected_tokens must be a contiguous 2-D int32 XPU tensor");
    const at::Tensor& valid_lens = req_to_verify_expected_tokens_valid_lens.value();
    check_xpu_1d(valid_lens, at::kLong, "req_to_verify_expected_tokens_valid_lens");
    TORCH_CHECK(
        valid_lens.size(0) == bs_padded,
        "kv_canary: req_to_verify_expected_tokens_valid_lens must have bs_padded rows");
    kernel.expected_tokens = pool.data_ptr<int32_t>();
    kernel.expected_tokens_rows = pool.size(0);
    kernel.expected_tokens_stride0 = pool.size(1);
    kernel.expected_tokens_valid_lens = valid_lens.data_ptr<int64_t>();
  }

  const at::Device device = req_pool_indices.device();
  check_same_device(
      device,
      {&prefix_lens,
       &req_to_token,
       &verify_offsets_scratch,
       &verify_enable,
       &out_verify_slot_indices,
       &out_verify_expected_tokens,
       &out_verify_expected_positions,
       &out_verify_prev_slot_indices});
  if (has_swa_lut) {
    check_same_device(device, {&full_to_swa_index_mapping.value()});
  }
  if (has_expected_token_pool) {
    check_same_device(
        device, {&req_to_verify_expected_tokens.value(), &req_to_verify_expected_tokens_valid_lens.value()});
  }
  if (bs_padded == 0) {
    return;
  }
  c10::DeviceGuard guard(device);
  auto& queue = get_current_queue();
#if defined(CUTLASS_SYCL_PROFILING_ENABLED)
  SGL_KERNEL_PERF_SCOPE("kv_canary_plan_entries", queue, static_cast<double>(verify_capacity) * 44.0, 0.0);
#endif
  const int64_t num_groups = device_max_compute_units() * kPlanEntriesGroupsPerComputeUnit;
  sycl_kernel_submit(num_groups * kPlanEntriesGroupSize, kPlanEntriesGroupSize, queue, kernel);
}

SGL_KERNEL_EXPORT void kv_canary_verify(
    const at::Tensor& canary_buf,
    const at::Tensor& verify_slot_indices,
    const at::Tensor& verify_expected_tokens,
    const at::Tensor& verify_expected_positions,
    const at::Tensor& verify_prev_slot_indices,
    const at::Tensor& verify_num_valid,
    const at::Tensor& verify_enable,
    int64_t kernel_kind,
    at::Tensor& violation_ring,
    at::Tensor& violation_write_index,
    at::Tensor& slot_run_counter,
    at::Tensor& kernel_run_counter,
    const at::Tensor& real_kv_buf_0,
    const at::Tensor& real_kv_buf_1,
    const at::Tensor& real_kv_buf_2,
    const at::Tensor& real_kv_buf_3,
    const at::Tensor& real_kv_source_params,
    int64_t num_sources,
    int64_t real_kv_hash_mode,
    bool check_verify_expected_token) {
  using namespace kv_canary;
  check_canary_buf(canary_buf);
  check_xpu_1d(verify_slot_indices, at::kLong, "verify_slot_indices");
  const int64_t verify_capacity = verify_slot_indices.size(0);
  for (const at::Tensor* t : {&verify_expected_tokens, &verify_expected_positions, &verify_prev_slot_indices}) {
    check_xpu_1d(*t, at::kLong, "verify_*");
    TORCH_CHECK(t->size(0) == verify_capacity, "kv_canary: every verify_* tensor must have verify_capacity rows");
  }
  TORCH_CHECK(
      verify_capacity <= std::numeric_limits<int32_t>::max(),
      "kv_canary: verify_capacity must fit in int32, got ",
      verify_capacity);
  check_xpu_scalar(verify_num_valid, at::kInt, "verify_num_valid");
  check_xpu_scalar(verify_enable, at::kInt, "verify_enable");
  check_xpu_scalar(slot_run_counter, at::kLong, "slot_run_counter");
  check_xpu_scalar(kernel_run_counter, at::kLong, "kernel_run_counter");

  VerifyKernel kernel{};
  kernel.canary_buf = canary_buf.data_ptr<uint8_t>();
  kernel.num_slots = canary_buf.size(0);
  kernel.slot_stride_bytes = canary_buf.size(1);
  kernel.verify_slot_indices = verify_slot_indices.data_ptr<int64_t>();
  kernel.verify_expected_tokens = verify_expected_tokens.data_ptr<int64_t>();
  kernel.verify_expected_positions = verify_expected_positions.data_ptr<int64_t>();
  kernel.verify_prev_slot_indices = verify_prev_slot_indices.data_ptr<int64_t>();
  kernel.verify_num_valid = verify_num_valid.data_ptr<int32_t>();
  kernel.verify_enable = verify_enable.data_ptr<int32_t>();
  kernel.verify_capacity = static_cast<int32_t>(verify_capacity);
  kernel.sink = make_sink(violation_ring, violation_write_index, kernel_kind);
  kernel.slot_run_counter = slot_run_counter.data_ptr<int64_t>();
  kernel.kernel_run_counter = kernel_run_counter.data_ptr<int64_t>();
  kernel.sources = make_sources(
      real_kv_buf_0,
      real_kv_buf_1,
      real_kv_buf_2,
      real_kv_buf_3,
      real_kv_source_params,
      num_sources,
      real_kv_hash_mode,
      canary_buf.size(0));
  kernel.check_expected_token = check_verify_expected_token;

  const at::Device device = canary_buf.device();
  check_same_device(
      device,
      {&verify_slot_indices,
       &verify_expected_tokens,
       &verify_expected_positions,
       &verify_prev_slot_indices,
       &verify_num_valid,
       &verify_enable,
       &violation_ring,
       &violation_write_index,
       &slot_run_counter,
       &kernel_run_counter,
       &real_kv_buf_0,
       &real_kv_buf_1,
       &real_kv_buf_2,
       &real_kv_buf_3});
  c10::DeviceGuard guard(device);
  auto& queue = get_current_queue();
#if defined(CUTLASS_SYCL_PROFILING_ENABLED)
  SGL_KERNEL_PERF_SCOPE("kv_canary_verify", queue, static_cast<double>(verify_capacity) * 96.0, 0.0);
#endif
  const int64_t group_size = std::min<int64_t>(kVerifyGroupSize, device_max_work_group_size());
  sycl_kernel_submit(kVerifyGroups * group_size, group_size, queue, kernel);
}

SGL_KERNEL_EXPORT void kv_canary_write(
    at::Tensor& canary_buf,
    const at::Tensor& write_offsets,
    const at::Tensor& write_seed_slot_indices,
    const at::Tensor& write_num_valid_reqs,
    const at::Tensor& input_ids,
    const at::Tensor& positions,
    const at::Tensor& out_cache_loc,
    int64_t kernel_kind,
    bool enable_write_input_assert,
    const std::optional<at::Tensor>& expected_input_tokens,
    const std::optional<at::Tensor>& expected_input_positions,
    at::Tensor& violation_ring,
    at::Tensor& violation_write_index,
    at::Tensor& slot_run_counter,
    at::Tensor& kernel_run_counter,
    const at::Tensor& enable_chain_position_assert,
    const at::Tensor& real_kv_buf_0,
    const at::Tensor& real_kv_buf_1,
    const at::Tensor& real_kv_buf_2,
    const at::Tensor& real_kv_buf_3,
    const at::Tensor& real_kv_source_params,
    int64_t num_sources,
    int64_t real_kv_hash_mode) {
  using namespace kv_canary;
  check_canary_buf(canary_buf);
  check_xpu_1d(write_seed_slot_indices, at::kLong, "write_seed_slot_indices");
  const int64_t write_req_capacity = write_seed_slot_indices.size(0);
  check_xpu_1d(write_offsets, at::kLong, "write_offsets");
  TORCH_CHECK(
      write_offsets.size(0) == write_req_capacity + 1,
      "kv_canary: write_offsets.size(0) must equal write_req_capacity + 1 (",
      write_req_capacity + 1,
      "), got ",
      write_offsets.size(0));
  check_xpu_scalar(write_num_valid_reqs, at::kInt, "write_num_valid_reqs");
  check_xpu_1d(input_ids, at::kLong, "input_ids");
  const int64_t num_tokens = input_ids.size(0);
  for (const at::Tensor* t : {&positions, &out_cache_loc}) {
    check_xpu_1d(*t, at::kLong, "positions/out_cache_loc");
    TORCH_CHECK(t->size(0) == num_tokens, "kv_canary: positions and out_cache_loc must match input_ids");
  }
  TORCH_CHECK(
      enable_write_input_assert == expected_input_tokens.has_value(),
      "kv_canary: expected_input_tokens presence must match enable_write_input_assert");
  TORCH_CHECK(
      enable_write_input_assert == expected_input_positions.has_value(),
      "kv_canary: expected_input_positions presence must match enable_write_input_assert");
  check_xpu_scalar(slot_run_counter, at::kLong, "slot_run_counter");
  check_xpu_scalar(kernel_run_counter, at::kLong, "kernel_run_counter");
  check_xpu_scalar(enable_chain_position_assert, at::kInt, "enable_chain_position_assert");

  WriteKernel kernel{};
  kernel.canary_buf = canary_buf.data_ptr<uint8_t>();
  kernel.num_slots = canary_buf.size(0);
  kernel.slot_stride_bytes = canary_buf.size(1);
  kernel.write_offsets = write_offsets.data_ptr<int64_t>();
  kernel.write_seed_slot_indices = write_seed_slot_indices.data_ptr<int64_t>();
  kernel.write_num_valid_reqs = write_num_valid_reqs.data_ptr<int32_t>();
  kernel.write_req_capacity = write_req_capacity;
  kernel.num_tokens = num_tokens;
  kernel.input_ids = input_ids.data_ptr<int64_t>();
  kernel.positions = positions.data_ptr<int64_t>();
  kernel.out_cache_loc = out_cache_loc.data_ptr<int64_t>();
  kernel.enable_write_input_assert = enable_write_input_assert;
  if (enable_write_input_assert) {
    const at::Tensor& tokens = expected_input_tokens.value();
    const at::Tensor& expected_positions = expected_input_positions.value();
    check_xpu_1d(tokens, at::kLong, "expected_input_tokens");
    check_xpu_1d(expected_positions, at::kLong, "expected_input_positions");
    TORCH_CHECK(
        tokens.size(0) == num_tokens && expected_positions.size(0) == num_tokens,
        "kv_canary: expected input tensors must match input_ids");
    kernel.expected_input_tokens = tokens.data_ptr<int64_t>();
    kernel.expected_input_positions = expected_positions.data_ptr<int64_t>();
  }
  kernel.sink = make_sink(violation_ring, violation_write_index, kernel_kind);
  kernel.slot_run_counter = slot_run_counter.data_ptr<int64_t>();
  kernel.kernel_run_counter = kernel_run_counter.data_ptr<int64_t>();
  kernel.enable_chain_position_assert = enable_chain_position_assert.data_ptr<int32_t>();
  kernel.sources = make_sources(
      real_kv_buf_0,
      real_kv_buf_1,
      real_kv_buf_2,
      real_kv_buf_3,
      real_kv_source_params,
      num_sources,
      real_kv_hash_mode,
      canary_buf.size(0));

  const at::Device device = canary_buf.device();
  check_same_device(
      device,
      {&write_offsets,
       &write_seed_slot_indices,
       &write_num_valid_reqs,
       &input_ids,
       &positions,
       &out_cache_loc,
       &violation_ring,
       &violation_write_index,
       &slot_run_counter,
       &kernel_run_counter,
       &enable_chain_position_assert,
       &real_kv_buf_0,
       &real_kv_buf_1,
       &real_kv_buf_2,
       &real_kv_buf_3});
  if (enable_write_input_assert) {
    check_same_device(device, {&expected_input_tokens.value(), &expected_input_positions.value()});
  }
  c10::DeviceGuard guard(device);
  auto& queue = get_current_queue();
#if defined(CUTLASS_SYCL_PROFILING_ENABLED)
  SGL_KERNEL_PERF_SCOPE("kv_canary_write", queue, static_cast<double>(num_tokens) * 56.0, 0.0);
#endif
  // At least one work-group so kernel_run_counter is bumped even when the plan has no capacity.
  const int64_t group_size = std::min<int64_t>(kWriteGroupSize, device_max_work_group_size());
  sycl_kernel_submit(std::max<int64_t>(write_req_capacity, 1) * group_size, group_size, queue, kernel);
}

SGL_KERNEL_EXPORT void kv_canary_info(
    const at::Tensor& canary_buf,
    const at::Tensor& out_cache_loc,
    const at::Tensor& next_token_ids,
    const at::Tensor& accept_lens,
    int64_t has_accept_lens,
    const at::Tensor& temperatures,
    const at::Tensor& top_ps,
    const at::Tensor& top_ks,
    const at::Tensor& min_ps,
    at::Tensor& out) {
  using namespace kv_canary;
  check_canary_buf(canary_buf);
  for (const at::Tensor* t : std::initializer_list<const at::Tensor*>{&out_cache_loc, &next_token_ids, &out}) {
    TORCH_CHECK(t->is_xpu(), "kv_canary: out_cache_loc/next_token_ids/out must be on XPU");
    TORCH_CHECK(t->dim() == 2, "kv_canary: out_cache_loc/next_token_ids/out must be 2-D [num_rows, num_draft_tokens]");
    TORCH_CHECK(t->is_contiguous(), "kv_canary: out_cache_loc/next_token_ids/out must be contiguous");
  }
  TORCH_CHECK(
      next_token_ids.sizes() == out_cache_loc.sizes() && out.sizes() == out_cache_loc.sizes(),
      "kv_canary: out_cache_loc, next_token_ids and out must have the same shape");
  TORCH_CHECK(out_cache_loc.scalar_type() == at::kLong, "kv_canary: out_cache_loc must be int64");
  TORCH_CHECK(next_token_ids.scalar_type() == at::kInt, "kv_canary: next_token_ids must be int32");
  TORCH_CHECK(out.scalar_type() == at::kLong, "kv_canary: out must be int64");
  const int64_t num_rows = out_cache_loc.size(0);
  const int64_t num_draft_tokens = out_cache_loc.size(1);
  check_xpu_1d(temperatures, at::kFloat, "temperatures");
  check_xpu_1d(top_ps, at::kFloat, "top_ps");
  check_xpu_1d(top_ks, at::kInt, "top_ks");
  check_xpu_1d(min_ps, at::kFloat, "min_ps");
  for (const at::Tensor* t : {&temperatures, &top_ps, &top_ks, &min_ps}) {
    TORCH_CHECK(t->size(0) == num_rows, "kv_canary: sampling params must have num_rows entries");
  }
  if (has_accept_lens != 0) {
    check_xpu_1d(accept_lens, at::kInt, "accept_lens");
    TORCH_CHECK(accept_lens.size(0) == num_rows, "kv_canary: accept_lens must have num_rows entries");
  }

  const at::Device device = canary_buf.device();
  check_same_device(device, {&out_cache_loc, &next_token_ids, &temperatures, &top_ps, &top_ks, &min_ps, &out});
  if (has_accept_lens != 0) {
    check_same_device(device, {&accept_lens});
  }
  const int64_t total = num_rows * num_draft_tokens;
  if (total == 0) {
    return;
  }

  InfoKernel kernel{};
  kernel.canary_buf = canary_buf.data_ptr<uint8_t>();
  kernel.num_slots = canary_buf.size(0);
  kernel.slot_stride_bytes = canary_buf.size(1);
  kernel.out_cache_loc = out_cache_loc.data_ptr<int64_t>();
  kernel.next_token_ids = next_token_ids.data_ptr<int32_t>();
  kernel.accept_lens = has_accept_lens != 0 ? accept_lens.data_ptr<int32_t>() : nullptr;
  kernel.temperatures = temperatures.data_ptr<float>();
  kernel.top_ps = top_ps.data_ptr<float>();
  kernel.top_ks = top_ks.data_ptr<int32_t>();
  kernel.min_ps = min_ps.data_ptr<float>();
  kernel.out = out.data_ptr<int64_t>();
  kernel.num_rows = num_rows;
  kernel.num_draft_tokens = num_draft_tokens;

  c10::DeviceGuard guard(device);
  auto& queue = get_current_queue();
#if defined(CUTLASS_SYCL_PROFILING_ENABLED)
  SGL_KERNEL_PERF_SCOPE("kv_canary_info", queue, static_cast<double>(total) * 52.0, 0.0);
#endif
  const int64_t num_groups = (total + kInfoGroupSize - 1) / kInfoGroupSize;
  sycl_kernel_submit(num_groups * kInfoGroupSize, kInfoGroupSize, queue, kernel);
}

}  // namespace at::native::xpu
