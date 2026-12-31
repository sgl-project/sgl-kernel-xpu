cmake_minimum_required(VERSION 3.19.2)
project(sgl_kernel)

set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_CXX_STANDARD 20)

set(ATen_XPU_SYCL_XE20)
set(ATen_XPU_SYCL_XE35)
set(ATen_XPU_SYCL_COMMON)

# Torch
find_package(Python3 COMPONENTS Interpreter Development.Module ${SKBUILD_SABI_COMPONENT} REQUIRED)

execute_process(
  COMMAND ${Python3_EXECUTABLE}
          -c "import torch; print(torch.utils.cmake_prefix_path)"
  OUTPUT_VARIABLE TORCH_PY_PREFIX
  OUTPUT_STRIP_TRAILING_WHITESPACE
  RESULT_VARIABLE TORCH_PY_PREFIX_RESULT
)

# Under pip build isolation `import torch` fails, but scikit-build-core still puts
# the interpreter's site-packages on CMAKE_PREFIX_PATH, so find_package(Torch)
# can locate it without the hint.
if(TORCH_PY_PREFIX_RESULT EQUAL 0 AND NOT TORCH_PY_PREFIX STREQUAL "")
  message(STATUS "Torch cmake prefix: ${TORCH_PY_PREFIX}")
  list(APPEND CMAKE_PREFIX_PATH ${TORCH_PY_PREFIX}/Torch)
else()
  message(STATUS "Could not import torch with ${Python3_EXECUTABLE}; "
                 "searching CMAKE_PREFIX_PATH for Torch instead")
endif()
find_package(Torch REQUIRED)


set(SGL_OPS_XPU_ROOT ${PROJECT_SOURCE_DIR})
list(APPEND CMAKE_MODULE_PATH ${SGL_OPS_XPU_ROOT}/cmake/Modules)

# DPCPP SYCL target device.
# Possible values: bmg (Xe2), cri (Xe3P)
# To change during pip install:
#   pip install -v -e . --config-settings=cmake.define.DPCPP_SYCL_TARGET=cri
set(DPCPP_SYCL_TARGET "" CACHE STRING
    "dpcpp target device (bmg | cri). Leave empty to auto-detect from device.")

include(${SGL_OPS_XPU_ROOT}/cmake/SYCL.cmake)
include(${SGL_OPS_XPU_ROOT}/cmake/BuildFlags.cmake)

if(EXISTS "/proc/meminfo")
  option(SGL_BUILD_MEMORY_MONITOR "Track build memory and guard host OOM" ON)
  set(SGL_BUILD_MEM_FILE_LIMIT_GIB "4" CACHE STRING "Per-file compile RSS threshold in GiB")
  option(SGL_BUILD_MEM_FILE_LIMIT_FATAL "Fail the build if a single file's peak RSS reaches SGL_BUILD_MEM_FILE_LIMIT_GIB" ON)
  set(SGL_BUILD_MEM_GUARD_AVAIL_GIB "0.5" CACHE STRING "Kill compile when MemAvailable drops below this GiB" FORCE)
  set(SGL_BUILD_MEM_GUARD_USED_PCT "99" CACHE STRING "Kill compile when system used memory reaches this percent" FORCE)
else()
  option(SGL_BUILD_MEMORY_MONITOR "Track build memory and guard host OOM" OFF)
endif()

if(SGL_BUILD_MEMORY_MONITOR)
  set(SGL_BUILD_MEM_DIR ${CMAKE_BINARY_DIR}/mem_monitor)
  file(MAKE_DIRECTORY ${SGL_BUILD_MEM_DIR})
  set(SGL_BUILD_MEM_RECORDS ${SGL_BUILD_MEM_DIR}/compile_mem.jsonl)
  set(SGL_BUILD_MEM_START_TS_FILE ${SGL_BUILD_MEM_DIR}/build_start_epoch.txt)
  file(REMOVE ${SGL_BUILD_MEM_RECORDS})
  execute_process(
    COMMAND ${Python3_EXECUTABLE} -c "import pathlib,time; pathlib.Path(r\"${SGL_BUILD_MEM_START_TS_FILE}\").write_text(str(time.time()))"
  )

  set(SGL_BUILD_MEM_LAUNCHER
    ${Python3_EXECUTABLE}
    ${PROJECT_SOURCE_DIR}/tools/memory/compiler_launcher.py
    --db ${SGL_BUILD_MEM_RECORDS}
    --file-limit-gib ${SGL_BUILD_MEM_FILE_LIMIT_GIB}
    --guard-avail-gib ${SGL_BUILD_MEM_GUARD_AVAIL_GIB}
    --guard-used-pct ${SGL_BUILD_MEM_GUARD_USED_PCT}
  )
  if(SGL_BUILD_MEM_FILE_LIMIT_FATAL)
    list(APPEND SGL_BUILD_MEM_LAUNCHER --file-limit-fatal)
  endif()

  set(CMAKE_C_COMPILER_LAUNCHER ${SGL_BUILD_MEM_LAUNCHER})
  set(CMAKE_CXX_COMPILER_LAUNCHER ${SGL_BUILD_MEM_LAUNCHER})

  message(STATUS "Build memory monitor enabled (per-file limit=${SGL_BUILD_MEM_FILE_LIMIT_GIB}GiB fatal=${SGL_BUILD_MEM_FILE_LIMIT_FATAL}, guard avail=${SGL_BUILD_MEM_GUARD_AVAIL_GIB}GiB, guard used=${SGL_BUILD_MEM_GUARD_USED_PCT}%)")
endif()

# Prepended to the icpx call for each SYCL object, e.g. -DSGL_SYCL_COMPILER_LAUNCHER=ccache.
set(SGL_SYCL_COMPILER_LAUNCHER "" CACHE STRING "Launcher for SYCL object compiles (e.g. ccache)")

include(FetchContent)

# SYCL support in cutlass
add_compile_definitions(CUTLASS_ENABLE_SYCL)
# Propagate CUTLASS SYCL profiling flag so that any sgl-kernel-xpu kernel guarded
# by `#if defined(CUTLASS_SYCL_PROFILING_ENABLED)` compiles in its GPU_Clock timer
# and report_kernel_perf() call. This is the compile-time switch that enables the
# time / bandwidth / TFLOPS printout in every instrumented kernel entry point.
if(CUTLASS_SYCL_PROFILING_ENABLED)
  add_compile_definitions(CUTLASS_SYCL_PROFILING_ENABLED)
endif()
set(CUTLASS_ENABLE_SYCL ON CACHE BOOL "Enable SYCL in the cutlass" FORCE)
set(CUTLASS_ENABLE_BENCHMARKS  OFF CACHE BOOL "Remove benchmark to avoid cmake version issue in google benchmark" FORCE)
set(CUTLASS_ENABLE_HEADERS_ONLY ON CACHE BOOL "Enable headers only mode in cutlass" FORCE)

# Set SYCL_INTEL_TARGET based on DPCPP_SYCL_TARGET:
#   Xe2  (BMG) = 20
#   Xe3P (CRI) = 35
if(DPCPP_SYCL_TARGET MATCHES "bmg")
  add_compile_definitions(SYCL_INTEL_TARGET=20)
elseif(DPCPP_SYCL_TARGET MATCHES "cri")
  add_compile_definitions(SYCL_INTEL_TARGET=35)
  add_compile_definitions(__SYCL_TARGET_INTEL_GPU_CRI__)
else()
  message(FATAL_ERROR
    "Unsupported DPCPP_SYCL_TARGET: ${DPCPP_SYCL_TARGET}. "
    "Must be one of: bmg, cri.")
endif()

# Binaries install into a per-architecture subpackage so two builds can be
# merged into one wheel (see scripts/build_fat_wheel.sh); _arch.py picks one at
# import time. The probe itself stays at the package root.
if(DPCPP_SYCL_TARGET MATCHES "bmg")
  set(SGL_ARCH_PKG_DIR "sgl_kernel/_xe20")
elseif(DPCPP_SYCL_TARGET MATCHES "cri")
  set(SGL_ARCH_PKG_DIR "sgl_kernel/_xe35")
endif()
message(STATUS "Installing architecture binaries into: ${SGL_ARCH_PKG_DIR}")

# cutlass — the pinned sycl-tla commit is no longer on any branch, so a git clone
# cannot check it out; fetch its source archive by SHA instead.
set(CUTLASS_SYCL_COMMIT "7b56b936b87f799f80dde60c2fd8d11c1128cebb")
set(CUTLASS_SYCL_SHA256 "820b1953977156f12c48d5555a951f3dde2adaaf499612a1f9fe61b91e73fd22")
if(NOT DPCPP_SYCL_TARGET MATCHES "bmg|cri")
  message(FATAL_ERROR
      "Unsupported DPCPP_SYCL_TARGET: ${DPCPP_SYCL_TARGET}. "
      "Must be one of: bmg, cri.")
endif()

FetchContent_Declare(
    repo-cutlass-sycl
    URL      "https://codeload.github.com/intel/sycl-tla/tar.gz/${CUTLASS_SYCL_COMMIT}"
    URL_HASH SHA256=${CUTLASS_SYCL_SHA256}
)
FetchContent_MakeAvailable(repo-cutlass-sycl)


include_directories(
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)
# -isystem: CuTe/sycl-tla emit ~10M warnings that are not actionable here and
# would otherwise drown out (and, under SGL_WERROR, break) first-party code.
include_directories(SYSTEM
    ${repo-cutlass-sycl_SOURCE_DIR}/include
    ${repo-cutlass-sycl_SOURCE_DIR}/tools/util/include
)

# Every third-party header root, in one list. The SYCL kernel libraries are not
# built by CMake's own compile rules but by the custom FindSYCL wrapper, which
# flattens a target's INCLUDE_DIRECTORIES property into plain -I and so silently
# drops the SYSTEM marking set above and in src/cmake/BuildOnLinux.cmake. FindSYCL
# forwards this list to run_sycl.cmake, which re-applies it as -isystem on both
# the device and the -fsycl-host-compiler passes. Keep it in sync with the
# SYSTEM target_include_directories() calls in src/cmake/BuildOnLinux.cmake.
set(SGL_SYSTEM_INCLUDE_DIRS
    ${repo-cutlass-sycl_SOURCE_DIR}/include
    ${repo-cutlass-sycl_SOURCE_DIR}/tools/util/include
    ${SYCL_INCLUDE_DIR}
    ${TORCH_INCLUDE_DIRS}
    ${Python3_INCLUDE_DIRS}
)

add_subdirectory(${SGL_OPS_XPU_ROOT}/src)

# Install JIT kernel headers for sglang JIT compilation
install(DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/include/sgl_kernel/jit_kernel
        DESTINATION sgl_kernel/include/sgl_kernel
        FILES_MATCHING PATTERN "*.hpp")
# The decode stage library, for JIT kernels that fuse stages
install(DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/include/sgl_kernel/stage
        DESTINATION sgl_kernel/include/sgl_kernel
        FILES_MATCHING PATTERN "*.hpp")
install(FILES ${CMAKE_CURRENT_SOURCE_DIR}/include/sgl_kernel/aligned_vec.h
        DESTINATION sgl_kernel/include/sgl_kernel)

if(SGL_BUILD_MEMORY_MONITOR)
  install(CODE
    "execute_process(COMMAND \"${Python3_EXECUTABLE}\" \"${PROJECT_SOURCE_DIR}/tools/memory/report_peaks.py\" --db \"${SGL_BUILD_MEM_RECORDS}\" --limit-gib \"${SGL_BUILD_MEM_FILE_LIMIT_GIB}\" --start-epoch-file \"${SGL_BUILD_MEM_START_TS_FILE}\")")
endif()
