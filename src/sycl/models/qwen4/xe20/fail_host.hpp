// SPDX-License-Identifier: Apache-2.0
// The bounded waits of the Qwen4 decode kernels and the host copy of their fail word.
//
// An instance's control block (in its scratch) holds, from its fail word F:
//   F      the code of the first wait that gave up (0: none; sticky),
//   F+2..3 the address of a pinned host int32 that gets the same code (0: none),
//   F+4..5 the wait deadline in cycles of the sub-group clock (0: the default),
// F+2..5 written once after the instance is made. A wait polls; every 256 polls it
// asks wait_gives_up, which ends it when the instance already failed (every
// later wait of the step exits after 256 polls) or when the deadline passed
// since its slow path began. The host sees a failure through the host copy,
// without a device sync, also while a graph is replayed.
#pragma once

#include <cstdint>
#include <sycl/ext/oneapi/experimental/clock.hpp>
#include <sycl/sycl.hpp>

namespace qwen4_mono {

// uint32 words from the fail word to the host address and to the deadline
constexpr int kFailHostWord = 2;
constexpr int kDeadlineWord = 4;
// the sub-group clock, about 2.8 GHz on Xe2 (B70)
constexpr double kClockHz = 2.8e9;
// 2 s, the default of SGLANG_XPU_MONO_DEADLINE_S
constexpr uint64_t kDefaultWaitCycles = (uint64_t)(2.0 * kClockHz);

using fail_ref = sycl::atomic_ref<
    uint32_t,
    sycl::memory_order::relaxed,
    sycl::memory_scope::device,
    sycl::access::address_space::global_space>;
using word64_ref = sycl::atomic_ref<
    uint64_t,
    sycl::memory_order::relaxed,
    sycl::memory_scope::device,
    sycl::access::address_space::global_space>;
using host_ref = sycl::atomic_ref<
    uint32_t,
    sycl::memory_order::relaxed,
    sycl::memory_scope::system,
    sycl::access::address_space::global_space>;

// records `code` as the instance's failure if it is the first one, also in the host copy
inline void report_fail(uint32_t* fail, uint32_t code) {
  uint32_t none = 0;
  if (!fail_ref(*fail).compare_exchange_strong(none, code)) return;
  const uint64_t host = word64_ref(*reinterpret_cast<uint64_t*>(fail + kFailHostWord)).load();
  if (host != 0) host_ref(*reinterpret_cast<uint32_t*>(host)).store(code);
}

// asked every 256 polls of a wait (t0 = 0 when the wait begins): true when the wait gives up
inline bool wait_gives_up(uint32_t* fail, uint64_t& t0, uint32_t code) {
  if (fail_ref(*fail).load() != 0) return true;
  const uint64_t now =
      sycl::ext::oneapi::experimental::clock<sycl::ext::oneapi::experimental::clock_scope::sub_group>();
  // the sub-group clock is per hardware thread slot: a preempted and resumed
  // thread may read an earlier value; the deadline restarts then
  if (t0 == 0 || (int64_t)(now - t0) < 0) {
    t0 = now;
    return false;
  }
  const uint64_t limit = word64_ref(*reinterpret_cast<uint64_t*>(fail + kDeadlineWord)).load();
  if (now - t0 <= (limit != 0 ? limit : kDefaultWaitCycles)) return false;
  report_fail(fail, code);
  return true;
}

}  // namespace qwen4_mono
