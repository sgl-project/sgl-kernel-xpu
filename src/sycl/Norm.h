#pragma once

#include <algorithm>
#include <cstdint>

#include "Device.h"

namespace at::native::xpu {

constexpr int NUM_REDUCE_STAGES = 16;

// Workgroup cap for a one-workgroup-per-row norm. A bf16 row of 8192 needs 1024 lanes, so the
// default cap forces two passes. A 1024-lane workgroup at sub-group size 16 needs 64 hardware
// threads, a whole Xe-core on Xe2, so one wide pass wins only while every row fits in a single wave;
// past that it adds a wave. Measured on Arc Pro B60 (20 Xe-cores): -26% device time at 1-20 rows.
constexpr int kDefaultRowWorkgroupCap = 512;
constexpr int kWideRowWorkgroupCap = 1024;

// How many kWideRowWorkgroupCap-lane workgroups the device holds at once; 20 on Arc Pro B60.
inline int wide_rows_per_wave(const DeviceInfo& info) {
  const int64_t threads_per_core = info.gpu_eu_count_per_subslice * info.gpu_hw_threads_per_eu;
  const int64_t threads_per_workgroup = kWideRowWorkgroupCap / NUM_REDUCE_STAGES;
  return static_cast<int>(info.gpu_subslice_count * (threads_per_core / threads_per_workgroup));
}

inline int max_workgroup_for_row(int device_max_wg, int plane_vecs, int batch, int rows_per_wave) {
  const bool wide_removes_a_pass = plane_vecs > kDefaultRowWorkgroupCap;
  const bool fits_one_wave = batch <= rows_per_wave;
  return std::min(
      device_max_wg, (wide_removes_a_pass && fits_one_wave) ? kWideRowWorkgroupCap : kDefaultRowWorkgroupCap);
}

// Reduce WG size to improve occupancy: only when the device cannot concurrently
// hold half the batch at the current WG size. Floor at 4 subgroups (64
// work-items) to maintain adequate per-row reduction throughput — below
// this each WG has too few SIMD threads to utilize XVEs effectively.
inline int occupancy_limited_workgroup(
    int workgroup_size, int wg_plane, int vec_size, int batch, int total_resource, int max_cached_iters) {
  int iters = (wg_plane + workgroup_size * vec_size - 1) / (workgroup_size * vec_size);
  while ((iters << 1) <= max_cached_iters && (total_resource / workgroup_size) < (batch >> 1) &&
         (workgroup_size >> 1) >= NUM_REDUCE_STAGES * 4) {
    workgroup_size = workgroup_size >> 1;
    iters = (wg_plane + workgroup_size * vec_size - 1) / (workgroup_size * vec_size);
  }
  return std::max(workgroup_size, NUM_REDUCE_STAGES);
}

}  // namespace at::native::xpu
