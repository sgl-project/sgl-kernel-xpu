#pragma once

#include <c10/util/Exception.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <mutex>
#include <sycl/sycl.hpp>
#include <type_traits>
#include <vector>

namespace at::native::xpu {

template <int HeadDim>
inline std::array<float, HeadDim / 2>
qk_rope_frequencies(float base, int rotary_dim, float factor, float low, float high) {
  std::array<float, HeadDim / 2> frequencies{};
  for (int half_dim = 0; half_dim < rotary_dim / 2; ++half_dim) {
    double frequency = std::pow(static_cast<double>(base), -2.0 * half_dim / rotary_dim);
    if (factor != 1.0f) {
      const double high_adjusted = std::fabs(low - high) <= 1e-6f ? static_cast<double>(high) + 0.001 : high;
      const double ramp = std::clamp((2.0 * half_dim - low) / (high_adjusted - low), 0.0, 1.0);
      frequency = (frequency / factor) * (1.0 - ramp) + frequency * ramp;
    }
    frequencies[half_dim] = static_cast<float>(frequency);
  }
  return frequencies;
}

struct QKRopeFrequencyTable {
  sycl::context context;
  sycl::device device;
  std::array<float, 4> parameters;
  int rotary_dim;
  float* data;

  QKRopeFrequencyTable(const sycl::queue& queue, std::array<float, 4> parameters, int rotary_dim)
      : context(queue.get_context()),
        device(queue.get_device()),
        parameters(parameters),
        rotary_dim(rotary_dim),
        data(sycl::malloc_shared<float>(rotary_dim / 2, device, context)) {
    TORCH_CHECK(data != nullptr, "Failed to allocate QK RoPE frequency table");
    const auto values =
        qk_rope_frequencies<256>(parameters[0], rotary_dim, parameters[1], parameters[2], parameters[3]);
    std::copy_n(values.data(), rotary_dim / 2, data);
  }

  bool matches(const sycl::queue& queue, const std::array<float, 4>& requested, int dim) const {
    return rotary_dim == dim && parameters == requested && context == queue.get_context() &&
           device == queue.get_device();
  }
};

// Distinct (base, factor, low, high, rotary_dim) sets seen by a process are few
// (one per model); past this bound the kernels compute the frequencies inline.
// The cache is intentionally leaked: at most this many tables of <= 128 floats
// live until process exit, where the driver reclaims them. Freeing them from a
// static destructor could call into the SYCL / Level Zero runtime after it has
// already been torn down.
constexpr size_t kMaxCachedFrequencyTables = 64;

inline const float*
qk_rope_cached_frequencies(const sycl::queue& queue, float base, int rotary_dim, float factor, float low, float high) {
  // A norm-only call (rotary_dim == 0) rotates nothing and has no frequencies
  // to cache; the kernels never read them, so take the inline-storage path.
  if (rotary_dim < 2) return nullptr;
  if (!queue.get_device().has(sycl::aspect::usm_shared_allocations)) return nullptr;
  const std::array<float, 4> parameters{base, factor, low, high};
  static std::mutex mutex;
  static auto* const tables = new std::vector<QKRopeFrequencyTable*>();
  thread_local const QKRopeFrequencyTable* last = nullptr;
  if (last && last->matches(queue, parameters, rotary_dim)) return last->data;
  std::lock_guard<std::mutex> lock(mutex);
  for (const QKRopeFrequencyTable* table : *tables) {
    if (table->matches(queue, parameters, rotary_dim)) {
      last = table;
      return table->data;
    }
  }
  if (tables->size() >= kMaxCachedFrequencyTables) return nullptr;
  auto* table = new QKRopeFrequencyTable(queue, parameters, rotary_dim);
  tables->push_back(table);
  last = table;
  return table->data;
}

template <int HeadDim, bool UseTable>
using QKRopeFrequencyStorage = std::conditional_t<UseTable, const float*, std::array<float, HeadDim / 2>>;

template <int HeadDim, bool UseTable>
inline QKRopeFrequencyStorage<HeadDim, UseTable>
qk_rope_frequency_storage(const float* table, float base, int rotary_dim, float factor, float low, float high) {
  if constexpr (UseTable)
    return table;
  else
    return qk_rope_frequencies<HeadDim>(base, rotary_dim, factor, low, high);
}

}  // namespace at::native::xpu
