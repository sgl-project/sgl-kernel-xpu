// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cmath>
#include <cstdint>
#include <sycl/ext/intel/experimental/cache_control_properties.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <sycl/ext/oneapi/bfloat16.hpp>
#include <sycl/ext/oneapi/experimental/clock.hpp>
#include <sycl/ext/oneapi/experimental/group_load_store.hpp>
#include <sycl/sycl.hpp>
#include <type_traits>

#include "arguments.hpp"
#include "dpas.hpp"
#include "sgl_kernel/stage/xe20/p2p_mailbox.hpp"
#include "shape.hpp"

// Launch geometry, grid handoffs and peer mailboxes shared by target and draft.
namespace sgl_kernel::minicpm5::xe20::MINICPM5_MONO_NAMESPACE {
constexpr int H = Shape::hidden, E = Shape::experts, Top = Shape::topk, D = Shape::head_dim;
#ifdef MINICPM5_MONO_REDUCED_GRID
using Geometry = ReducedGrid;
#else
using Geometry = FullGrid;
#endif
constexpr int Groups = Geometry::NWG, Local = Geometry::WGS;
constexpr int Subgroups = Local / 16, MaxRows = Shape::max_rows, Phases = Shape::phases;
// The final group of the 20-group grid owns fewer hidden pairs.
constexpr int PairsPerGroup = (H / 2 + Groups - 1) / Groups;
static_assert(MaxRows * PairsPerGroup <= Local);
constexpr int Epoch = Phases * 16, Failed = Epoch + 1;
constexpr int FailureKind = Failed + 1, FailurePhase = Failed + 2;
constexpr int FailureCall = Failed + 3, FailureObserved = Failed + 4;
constexpr int DeadlineMillis = Epoch + 6;
constexpr int FailureLayer = Epoch + 7;

inline uint64_t wait_cycles(const uint32_t* control) {
  // Xe2's subgroup clock is measured in cycles. Only the slow path reads
  // the caller's per-layer timeout.
  const auto millis = control[DeadlineMillis];
  return uint64_t(millis ? millis : 2000) * 2'800'000ull;
}
using Weights = WeightPointers<scalar_t>;
using Workspace = WorkspacePointers<scalar_t>;
using Step = StepPointers<scalar_t>;

using Flag = stage::xe20::cnt_ref;
using stage::xe20::mb_match;
using stage::xe20::mb_put;
using stage::xe20::mb_ref;
using stage::xe20::mb_val;
using stage::xe20::mb_word;
using stage::xe20::uc_load32;
using stage::xe20::wg_bar;

inline uint64_t clock_now() {
  return sycl::ext::oneapi::experimental::clock<sycl::ext::oneapi::experimental::clock_scope::sub_group>();
}

// The subgroup clock can move backwards around the first graph capture.
// Keep accumulated progress across that sample to avoid unsigned underflow.
inline uint64_t advance_wait_clock(uint64_t current, uint64_t& previous, uint64_t elapsed) {
  if (current >= previous) elapsed += current - previous;
  previous = current;
  return elapsed;
}

inline bool wait_expired(uint64_t& previous, uint64_t& elapsed, const uint32_t* control) {
  elapsed = advance_wait_clock(clock_now(), previous, elapsed);
  return elapsed > wait_cycles(control);
}

inline bool failed(uint32_t* control, uint32_t* health) {
  return Flag(control[Failed]).load() || (health && Flag(health[0]).load());
}

inline bool launch_failed(sycl::nd_item<1> item, const Step& step) {
  const bool leader_failed = item.get_local_linear_id() == 0 && failed(step.control, step.health);
  return sycl::group_broadcast(item.get_group(), leader_failed, 0);
}

inline void fail(
    uint32_t* control,
    uint32_t kind,
    uint32_t phase,
    uint32_t call,
    uint32_t observed,
    uint32_t* health = nullptr,
    int wait_phase = -1) {
  if (health) {
    const uint32_t point = (kind << 4) | (uint32_t(wait_phase < 0 ? phase : wait_phase) & 15u);
    const uint32_t code = (control[FailureLayer] << 8) | point;
    uint32_t healthy = 0;
    Flag(health[0]).compare_exchange_strong(healthy, code);
  }
  uint32_t expected = 0;
  if (Flag(control[Failed]).compare_exchange_strong(expected, 1)) {
    Flag(control[FailureKind]).store(kind);
    Flag(control[FailurePhase]).store(phase);
    Flag(control[FailureCall]).store(call);
    Flag(control[FailureObserved]).store(observed);
  }
}

inline void finish_launch(sycl::nd_item<1> item, const Step& step, uint32_t call) {
  constexpr int Completion = 11;
  const int lid = item.get_local_linear_id();
  // Collect every lane's writes and failures before the leader arrives.
  sycl::group_barrier(item.get_group(), sycl::memory_scope::work_group);
  bool complete = false;
  if (lid == 0) {
    const uint32_t count = Flag(step.control[Completion * 16]).fetch_add(1, sycl::memory_order::acq_rel) + 1;
    complete = count == Groups * call && !failed(step.control, step.health);
  }
  // A WG that aborted cannot complete the count. The last healthy arrival
  // publishes the epoch after all waiters have left their earlier phases.
  if (!sycl::group_broadcast(item.get_group(), complete, 0)) return;
  if (lid < Phases && lid != Completion) step.control[lid * 16] = Groups * call;
  if (lid == 0) Flag(step.control[Epoch]).store(call, sycl::memory_order::release);
}

template <int LocalWriters = Local>
inline void grid_signal(
    sycl::nd_item<1> item,
    uint32_t* control,
    int phase,
    [[maybe_unused]] uint32_t call,
    [[maybe_unused]] uint32_t* health = nullptr) {
  // Every actual global writer releases before the leader publishes the WG.
  // Read-only lanes need not drain unrelated preloads at this handoff.
  static_assert(LocalWriters > 0 && LocalWriters <= Local);
  if constexpr (LocalWriters == Local) {
    sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::device);
  } else if (item.get_local_linear_id() < LocalWriters) {
    sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::device);
  }
  wg_bar(item.get_group());
  if (item.get_local_linear_id() == 0) Flag(control[phase * 16]).fetch_add(1, sycl::memory_order::release);
}

template <int GlobalReaders = Groups * Local, bool LeaderAcquire = false>
inline bool grid_wait(sycl::nd_item<1> item, uint32_t* control, int phase, uint32_t call, uint32_t* health = nullptr) {
  // Match reference wait_for: one polling lane per WG, relaxed polls, and
  // health/clock checks only on the slow path. An acquire on every poll
  // invalidates L1 repeatedly and stalls the entire persistent grid.
  if (item.get_local_linear_id() == 0) {
    uint64_t previous = clock_now(), elapsed = 0;
    uint32_t polls = 0;
    while (int32_t(Flag(control[phase * 16]).load(sycl::memory_order::relaxed) - Groups * call) < 0) {
      if (++polls % 256 == 0 && (Flag(control[Failed]).load() || (health && Flag(health[0]).load()) ||
                                 wait_expired(previous, elapsed, control))) {
        fail(control, 1, phase, call, Flag(control[phase * 16]).load(), health);
        break;
      }
    }
  }
  static_assert(GlobalReaders >= 0 && GlobalReaders <= Groups * Local);
  if constexpr (LeaderAcquire) {
    // Counter release-sequence -> leader device acquire -> WG barrier.
    // The barrier covers global AND local memory, propagating the acquired
    // producer writes to all consumers; it is not the SLM-only wg_bar.
    if (item.get_local_linear_id() == 0) sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::device);
    sycl::group_barrier(item.get_group(), sycl::memory_scope::work_group);
  } else {
    wg_bar(item.get_group());
    static_assert(GlobalReaders >= 0 && GlobalReaders <= Groups * Local);
    // Reused global scratch requires a consumer acquire. The default covers
    // every work-item. Two callers prove a smaller payload-reader set: B1
    // rotary owners after QKV, and no payload readers after final completion.
    // Every WG leader still acquires before checking the shared health flags.
    if constexpr (GlobalReaders == Groups * Local) {
      sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::device);
    } else if (item.get_local_linear_id() == 0 || item.get_global_linear_id() < GlobalReaders) {
      sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::device);
    }
  }
  // Every producer has completed before this point. Read the sticky health
  // once per work-group and broadcast it instead of issuing 512 RMW loads
  // and acquire invalidations against the same cache line.
  bool healthy = false;
  if (item.get_local_linear_id() == 0)
    healthy = Flag(control[Failed]).load(sycl::memory_order::relaxed) == 0 &&
              (!health || Flag(health[0]).load(sycl::memory_order::relaxed) == 0);
  return sycl::group_broadcast(item.get_group(), healthy, 0);
}

inline bool
grid_barrier(sycl::nd_item<1> item, uint32_t* control, int phase, uint32_t call, uint32_t* health = nullptr) {
  grid_signal(item, control, phase, call, health);
  return grid_wait(item, control, phase, call, health);
}

template <bool LeaderAcquire>
inline bool
grid_barrier_handoff(sycl::nd_item<1> item, uint32_t* control, int phase, uint32_t call, uint32_t* health = nullptr) {
  if constexpr (LeaderAcquire) {
    grid_signal(item, control, phase, call, health);
    return grid_wait<Groups * Local, true>(item, control, phase, call, health);
  } else {
    return grid_barrier(item, control, phase, call, health);
  }
}

inline bool receive_word_slow(
    uint64_t* pointer, uint32_t tag, uint32_t* control, uint32_t offset, uint32_t* health, uint64_t& value, int phase) {
  uint64_t previous = clock_now(), elapsed = 0;
  for (uint32_t polls = 1;; ++polls) {
    value = mb_ref(*pointer).load();
    if (mb_match(value, tag)) return true;
    if (polls % 256 == 0 && (failed(control, health) || wait_expired(previous, elapsed, control))) {
      fail(control, 2, offset, tag, uint32_t(value >> 48) | (uint32_t((value >> 16) & 0xffffu) << 16), health, phase);
      return false;
    }
  }
}

// Both local partials are already rounded to the activation dtype and fit
// losslessly in one tagged mailbox word.
template <int TP, int Rows>
inline bool reduce_pair(float& first, float& second, int phase, int row, int col, uint32_t tag, const Step& step) {
  const bool active = step.slots[row] >= 0;
  if (!active) first = second = 0.f;
  if constexpr (TP == 2) {
    const size_t offset = (size_t(phase) * Rows + row) * (H / 2) + col / 2;
    // Each width advances its epoch after all matching peer reductions.
    // A stalled peer triggers the deadline at the first unmatched word.
    // Padding participates with zeros so a reactivated row never sees an old
    // tag after the 16-bit tag wraps.
    const uint32_t payload = pack16(scalar_t(first), scalar_t(second));
    mb_put(step.peer + offset, mb_word(payload, tag));
    auto* mine = step.mailbox + offset;
    uint64_t word = mb_ref(*mine).load();
    if (!mb_match(word, tag) && !receive_word_slow(mine, tag, step.control, offset, step.health, word, phase))
      return false;
    if (active) {
      const uint32_t peer = mb_val(word);
      first += float(sycl::bit_cast<scalar_t>(uint16_t(peer)));
      second += float(sycl::bit_cast<scalar_t>(uint16_t(peer >> 16)));
    }
  }
  return true;
}

template <int Rows>
inline bool
reduce_pairs(sycl::nd_item<1> item, float& first, float& second, int phase, uint32_t call, const Step& step) {
  const int id = item.get_local_linear_id();
  const int col = 2 * (item.get_group_linear_id() * PairsPerGroup + id % PairsPerGroup);
  bool ok = true;
  if (id < Rows * PairsPerGroup && col < H) {
    const int row = id / PairsPerGroup;
    ok = reduce_pair<2, Rows>(first, second, phase, row, col, call, step);
    if (ok && step.slots[row] >= 0 && !(sycl::isfinite(first) && sycl::isfinite(second))) {
      fail(step.control, 5, phase, call, row * H + col, step.health);
      ok = false;
    }
  }
  return sycl::all_of_group(item.get_group(), ok);
}

}  // namespace sgl_kernel::minicpm5::xe20::MINICPM5_MONO_NAMESPACE
