#pragma once

// [NB]: Runtime XPU device capability and hardware-property queries
//
// - `Multi-platform`: a single release binary supports multiple Intel GPU
//   architectures (e.g. Xe2/BMG, Xe3P/CRI) and SKUs by querying actual device
//   properties at runtime instead of hardcoding per-SKU constants.
//
// - `Cached once per device`: each device's DeviceInfo is queried once on first
//   use; all single-property helpers read from the cached record.
//
// - `Multi-device`: indexed by DeviceId (defaults to the current XPU device) and
//   lazily initialized per device so unused devices are not touched.
//
// - `Thread-safe`: per-device initialization is guarded by std::once_flag /
//   std::call_once; subsequent reads are lock-free on immutable fields.
//

#include <ATen/xpu/XPUContext.h>
#include <c10/util/Exception.h>
#include <c10/xpu/XPUFunctions.h>
#include <c10/xpu/XPUStream.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <sycl/sycl.hpp>
#include <tuple>
#include <vector>

namespace syclex = sycl::ext::oneapi::experimental;

using DeviceId = at::DeviceIndex;

inline DeviceId current_device_id() {
  return at::xpu::current_device();
}

inline sycl::queue& get_current_queue() {
  return at::xpu::getCurrentXPUStream().queue();
}

struct DeviceInfo {
  syclex::architecture arch = syclex::architecture::unknown;
  int64_t major = 0;
  int64_t minor = 0;
  int64_t max_work_group_size = 0;
  int64_t max_sub_group_size = 0;
  int64_t min_sub_group_size = 0;
  int64_t max_compute_units = 0;
  int64_t gpu_eu_count = 0;
  int64_t gpu_eu_count_per_subslice = 0;
  int64_t gpu_subslice_count = 1;
  int64_t gpu_eu_simd_width = 0;
  int64_t gpu_hw_threads_per_eu = 0;
  int64_t max_work_items_per_tile = 0;
  int64_t max_work_items_per_eu = 0;
  int64_t local_mem_size = 0;
  size_t global_mem_size = 0;
  bool has_atomic64 = false;
};

namespace detail {

inline std::tuple<int64_t, int64_t> arch_to_capability(syclex::architecture arch) {
  switch (arch) {
    case syclex::architecture::intel_gpu_bmg_g21:
    case syclex::architecture::intel_gpu_bmg_g31:
      return {2, 0};
// Need oneAPI 2026.2 or later to support `architecture::intel_gpu_cri`. Check the release
// (__INTEL_LLVM_COMPILER) rather than the build date (__SYCL_COMPILER_VERSION): 2026.1.x
// patch releases (e.g. 2026.1.3, 20260724) are built later but still lack this enum.
// The host compiler (g++) uses the release number extracted by CMake from icpx.
#if __INTEL_LLVM_COMPILER >= 20260200 || \
    (!defined(__INTEL_LLVM_COMPILER) && SGL_INTEL_LLVM_COMPILER_VERSION >= 20260200)
    case syclex::architecture::intel_gpu_cri:
      return {3, 5};
#endif
    default:
      return {0, 0};
  }
}

inline DeviceInfo query_device_info(DeviceId dev_id) {
  DeviceInfo info;
  auto raw_device = c10::xpu::get_raw_device(dev_id);
  info.arch = raw_device.get_info<syclex::info::device::architecture>();
  std::tie(info.major, info.minor) = arch_to_capability(info.arch);

  const auto* dev_prop = at::xpu::getDeviceProperties(dev_id);
  info.max_work_group_size = dev_prop->max_work_group_size;

  int64_t max_sg = 0;
  int64_t min_sg = dev_prop->max_work_group_size;
  for (auto sg : dev_prop->sub_group_sizes) {
    if (sg > max_sg) max_sg = sg;
    if (sg < min_sg) min_sg = sg;
  }
  info.max_sub_group_size = max_sg;
  info.min_sub_group_size = min_sg;

  info.max_compute_units = dev_prop->max_compute_units;
  info.gpu_eu_count = dev_prop->gpu_eu_count;
  info.gpu_eu_count_per_subslice = dev_prop->gpu_eu_count_per_subslice;
  info.gpu_subslice_count = (info.gpu_eu_count_per_subslice > 0)
                                ? std::max<int64_t>(1, info.gpu_eu_count / info.gpu_eu_count_per_subslice)
                                : 1;
  info.gpu_eu_simd_width = dev_prop->gpu_eu_simd_width;
  info.gpu_hw_threads_per_eu = dev_prop->gpu_hw_threads_per_eu;
  info.max_work_items_per_eu = info.max_sub_group_size * info.gpu_hw_threads_per_eu;
  info.max_work_items_per_tile = info.gpu_eu_count * info.max_work_items_per_eu;
  info.local_mem_size = dev_prop->local_mem_size;
  info.global_mem_size = dev_prop->global_mem_size;
  info.has_atomic64 = dev_prop->has_atomic64;
  return info;
}

inline void init_device_info(DeviceInfo* slot, DeviceId dev_id) {
  *slot = query_device_info(dev_id);
}

}  // namespace detail

// Per-device lazy-initialized cache (thread-safe via std::once_flag).
inline const DeviceInfo& get_device_info(DeviceId dev_id = -1) {
  if (dev_id == -1) {
    dev_id = current_device_id();
  }
  const auto count = c10::xpu::device_count();
  TORCH_CHECK(dev_id >= 0 && dev_id < count, "Invalid XPU device id: ", dev_id);

  static std::vector<DeviceInfo> infos(static_cast<size_t>(count));
  static std::unique_ptr<std::once_flag[]> flags = std::make_unique<std::once_flag[]>(static_cast<size_t>(count));
  // Pass &infos[dev_id] explicitly rather than referencing the local static
  // inside a lambda: libstdc++ emits std::call_once's _Prepare_execution::_FUN
  // as a global weak symbol, so across multiple -fvisibility=hidden .so files
  // the linker can interpose _FUN from another .so whose local `infos` vector
  // has not been initialized yet.
  std::call_once(flags[dev_id], detail::init_device_info, &infos[dev_id], dev_id);
  return infos[dev_id];
}

inline syclex::architecture get_device_architecture(DeviceId dev_id = -1) {
  return get_device_info(dev_id).arch;
}

inline std::tuple<int64_t, int64_t> get_device_capability(DeviceId dev_id = -1) {
  const auto& info = get_device_info(dev_id);
  if (info.major == 0 && info.minor == 0) {
    throw std::runtime_error("Unsupported XPU architecture.");
  }
  return {info.major, info.minor};
}

inline bool is_bmg(DeviceId dev_id = -1) {
  const auto& info = get_device_info(dev_id);
  return info.major == 2 && info.minor == 0;
}

inline bool is_xe3p(DeviceId dev_id = -1) {
  const auto& info = get_device_info(dev_id);
  return info.major == 3 && info.minor == 5;
}

template <class KernelClass>
inline int64_t device_max_work_group_size(DeviceId dev_id = -1) {
  if (dev_id == -1) {
    dev_id = current_device_id();
  }
  auto q = c10::xpu::getCurrentXPUStream(dev_id).queue();
  auto ctx = q.get_context();
  auto dev = q.get_device();

  auto kid = ::sycl::get_kernel_id<KernelClass>();
  auto kbundle = ::sycl::get_kernel_bundle<::sycl::bundle_state::executable>(ctx, {kid});

  ::sycl::kernel k = kbundle.get_kernel(kid);
  return k.get_info<::sycl::info::kernel_device_specific::work_group_size>(dev);
}

template <class KernelClass>
inline int64_t device_max_work_group_size(KernelClass /*kfn*/, DeviceId dev_id = -1) {
  return device_max_work_group_size<KernelClass>(dev_id);
}

inline int64_t device_max_work_group_size(DeviceId dev_id = -1) {
  return get_device_info(dev_id).max_work_group_size;
}

inline int64_t device_max_sub_group_size(DeviceId dev_id = -1) {
  return get_device_info(dev_id).max_sub_group_size;
}

inline int64_t device_min_sub_group_size(DeviceId dev_id = -1) {
  return get_device_info(dev_id).min_sub_group_size;
}

inline int64_t device_max_compute_units(DeviceId dev_id = -1) {
  return get_device_info(dev_id).max_compute_units;
}

inline int64_t device_eu_count(DeviceId dev_id = -1) {
  return get_device_info(dev_id).gpu_eu_count;
}

inline int64_t device_eu_count_per_subslice(DeviceId dev_id = -1) {
  return get_device_info(dev_id).gpu_eu_count_per_subslice;
}

inline int64_t device_subslice_count(DeviceId dev_id = -1) {
  return get_device_info(dev_id).gpu_subslice_count;
}

inline int64_t device_eu_simd_width(DeviceId dev_id = -1) {
  return get_device_info(dev_id).gpu_eu_simd_width;
}

inline int64_t device_hw_threads_per_eu(DeviceId dev_id = -1) {
  return get_device_info(dev_id).gpu_hw_threads_per_eu;
}

inline bool device_has_atomic64(DeviceId dev_id = -1) {
  return get_device_info(dev_id).has_atomic64;
}

inline int64_t device_max_work_items_per_tile(DeviceId dev_id = -1) {
  return get_device_info(dev_id).max_work_items_per_tile;
}

inline int64_t device_max_work_items_per_eu(DeviceId dev_id = -1) {
  return get_device_info(dev_id).max_work_items_per_eu;
}

inline size_t device_global_mem_size(DeviceId dev_id = -1) {
  return get_device_info(dev_id).global_mem_size;
}

inline int64_t device_local_mem_size(DeviceId dev_id = -1) {
  return get_device_info(dev_id).local_mem_size;
}
