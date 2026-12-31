# ATen XPU sources

# Feature toggles. When a feature is turned OFF, the corresponding kernels are
# neither compiled (their source/generated files are filtered out below) nor
# registered as torch ops (guarded by matching macros in torch_extension_sycl.cc).
#   USE_MOE  -> MoE kernels
#   USE_FMHA -> flash attention (fwd / mha_fwd)
#   USE_GDN  -> Gated DeltaNet attention kernels
#   USE_MLA  -> MLA decode/prefill/sparse-decode kernels
#   USE_QSA  -> QSA attention and MQA (Xe2 only) and indexer preparation (Xe2 and Xe3)
#   USE_MLA_SPARSE_FUSED -> fused (single-pass) sparse-MLA-decode kernel (optimization track)
#   USE_MONO_DECODE -> model-specific mono decode layer kernels (Xe2 only)
#
# Defaults are set in the option() declarations below. Each toggle can be set either as a CMake option
# (-DUSE_MOE=OFF) or, for convenience with `pip install`, via an environment
# variable of the same name (e.g. `USE_MOE=OFF pip install -v .` or
# `USE_MOE=0 pip install -v .`). Both `OFF` and `0` (case-insensitive) disable a
# feature; the environment variable takes precedence when set.
option(USE_MOE "Build MoE kernels" ON)
option(USE_FMHA "Build flash attention kernels" ON)
option(USE_GDN "Build Gated DeltaNet attention kernels" ON)
option(USE_MLA "Build MLA kernels" ON)
option(USE_QSA "Build Xe2 BF16 QSA sparse attention" ON)
# The fused (single-pass) sparse-MLA-decode kernel is the optimization track; the
# 2-stage kernel is the shipping runtime default. Building the fused variant is
# opt-in so default/CI builds don't pay for its extra instantiations. Turning it
# OFF also pins the runtime dispatch to the 2-stage path (see below) so the fused
# launchers are never referenced.
option(USE_MLA_SPARSE_FUSED "Build the fused (single-pass) sparse MLA decode kernel (optimization track)" OFF)
# The Xe2 mono decode kernels are opt-in.
option(USE_MONO_DECODE "Build the Xe2 mono decode layer kernels" OFF)
# Master runtime-JIT switch (opt-in, default OFF). When ON, kernels that support
# runtime codegen (currently FMHA decode/prefill) are compiled on demand via
# src/jit instead of being instantiated ahead of time. Enable with USE_SYCL_JIT=ON
# (or 1 / On) as a CMake option or environment variable.
option(USE_SYCL_JIT "Enable runtime-JIT kernels (opt-in; drops their AOT .so instances)" OFF)

foreach(_toggle USE_MOE USE_FMHA USE_GDN USE_MLA USE_QSA USE_MLA_SPARSE_FUSED USE_MONO_DECODE USE_SYCL_JIT)
    if(DEFINED ENV{${_toggle}} AND NOT "$ENV{${_toggle}}" STREQUAL "")
        # Normalize the env value so 1 / On / ON / on / true / yes all enable and
        # 0 / Off / OFF / false / no disable, independent of CMake's if(<string>)
        # constant quirks.
        string(TOUPPER "$ENV{${_toggle}}" _toggle_val)
        if(_toggle_val MATCHES "^(1|ON|YES|TRUE|Y)$")
            set(${_toggle} ON)
        elseif(_toggle_val MATCHES "^(0|OFF|NO|FALSE|N)$")
            set(${_toggle} OFF)
        else()
            message(FATAL_ERROR
                "Invalid value for ${_toggle}: '$ENV{${_toggle}}' "
                "(expected one of 1/ON/On/true/yes or 0/OFF/Off/false/no)")
        endif()
    endif()
endforeach()

message(STATUS "USE_MOE=${USE_MOE}")
message(STATUS "USE_FMHA=${USE_FMHA}")
message(STATUS "USE_GDN=${USE_GDN}")
message(STATUS "USE_MLA=${USE_MLA}")
message(STATUS "USE_QSA=${USE_QSA}")
message(STATUS "USE_MLA_SPARSE_FUSED=${USE_MLA_SPARSE_FUSED}")
message(STATUS "USE_MONO_DECODE=${USE_MONO_DECODE}")
message(STATUS "USE_SYCL_JIT=${USE_SYCL_JIT}")

if(USE_MOE)
    add_compile_definitions(USE_MOE)
endif()
# Value-level input checks (index ranges, monotonic seg_indptr, permutation
# bijectivity, offset tables) each force a device -> host sync, which dominates
# small decode ops, so they are compiled only into RelWithDebInfo builds:
# SKBUILD_CMAKE_BUILD_TYPE=RelWithDebInfo pip install -e . --no-build-isolation -v
# Shape / dtype checks are always on.
if(CMAKE_BUILD_TYPE STREQUAL "RelWithDebInfo")
    add_compile_definitions(SGL_KERNEL_DEBUG_CHECKS)
    message(STATUS "Value-level input checks: ON (${CMAKE_BUILD_TYPE})")
endif()
if(USE_FMHA)
    add_compile_definitions(USE_FMHA)
endif()
if(USE_GDN)
    add_compile_definitions(USE_GDN)
endif()
if(USE_FMHA AND USE_SYCL_JIT)
    # Route decode/prefill dispatch (flash_attentionXe20.cpp) through the runtime-JIT
    # path; the AOT FMHA instances are not generated (see include() guard below).
    add_compile_definitions(USE_FMHA_JIT)
endif()
if(USE_MOE AND USE_SYCL_JIT)
    # Route the bf16 grouped GEMM dispatch (GroupGemmXe20.cpp) through the
    # runtime-JIT path; its AOT instances are not generated.
    add_compile_definitions(USE_MOE_JIT)
endif()
if(USE_MLA AND USE_SYCL_JIT)
    # Route the MLA decode dispatch (mla_decode.cpp) through the runtime-JIT path.
    add_compile_definitions(USE_MLA_JIT)
endif()
if(USE_FMHA AND USE_SYCL_JIT)
    # Route the GDN chunk delta-rule dispatch (chunk_gated_delta_rule) through the
    # runtime-JIT path; its per-dtype kernel_launcher instances are not compiled
    # ahead of time (GDN shares the USE_FMHA toggle).
    add_compile_definitions(USE_GDN_JIT)
endif()
if(USE_MLA)
    add_compile_definitions(USE_MLA)
endif()
# The mono decode kernels are Xe2 code (DPAS shapes, 2D block loads, 256-GRF
# resident work-groups).
if(USE_MONO_DECODE AND DPCPP_SYCL_TARGET MATCHES "bmg")
    add_compile_definitions(USE_MONO_DECODE)
endif()
if(USE_QSA AND DPCPP_SYCL_TARGET MATCHES "bmg")
    add_compile_definitions(USE_QSA)
endif()
# The QSA preparation kernels are plain SYCL and shared by Xe2 and Xe3.
if(USE_QSA)
    add_compile_definitions(USE_QSA_PREPARE)
endif()
if(USE_MLA_SPARSE_FUSED)
    add_compile_definitions(USE_MLA_SPARSE_FUSED)
else()
    # Fused kernel not built -> force the runtime dispatch to the 2-stage path so
    # mla_sparse_decode.cpp never references the (uncompiled) fused launchers.
    add_compile_definitions(SGLANG_USE_SPARSE_MLA_2STAGE=1)
endif()

file(GLOB_RECURSE device_cpp "sycl/*.cpp" "sycl/*.sycl")
file(GLOB host_cpp "./*.cpp" "./*.cc")

# Filter out source files belonging to disabled features BEFORE splitting them
# into common/Xe20 buckets. The disabled base sources (flash_attentionXe20.cpp,
# mla_*.cpp) are non-Xe20 and would otherwise land in device_cpp_common, which
# is never filtered; removing them from device_cpp up front is the only way to
# keep them out of the build.
if(NOT USE_FMHA)
    list(FILTER device_cpp EXCLUDE REGEX "/flash_attentionXe[0-9]+\\.cpp$")
elseif(DPCPP_SYCL_TARGET MATCHES "cri")
    list(FILTER device_cpp EXCLUDE REGEX "/flash_attentionXe20\\.cpp$")
else()
    list(FILTER device_cpp EXCLUDE REGEX "/flash_attentionXe35\\.cpp$")
endif()
if(NOT USE_GDN)
    list(FILTER device_cpp EXCLUDE REGEX "/gdn_attention\\.cpp$")
    list(FILTER device_cpp EXCLUDE REGEX "/gdn_attn/chunk_gated_delta_rule\\.cpp$")
    list(FILTER device_cpp EXCLUDE REGEX "/gdn_attn_workspace\\.cpp$")
endif()
if(NOT USE_MLA)
    list(FILTER device_cpp EXCLUDE REGEX "/mla_(decode|prefill|sparse_decode|sparse_prefill)\\.cpp$")
endif()
if(NOT USE_QSA OR NOT DPCPP_SYCL_TARGET MATCHES "bmg")
    list(FILTER device_cpp EXCLUDE REGEX "/QSASparseAttentionXe20\\.cpp$")
    list(FILTER device_cpp EXCLUDE REGEX "/QSAMqaXe20\\.cpp$")
endif()
if(NOT USE_QSA)
    list(FILTER device_cpp EXCLUDE REGEX "/QSAPrepare\\.cpp$")
endif()
if(NOT USE_MONO_DECODE OR NOT DPCPP_SYCL_TARGET MATCHES "bmg")
    list(FILTER device_cpp EXCLUDE REGEX "/models/qwen35/")
    list(FILTER device_cpp EXCLUDE REGEX "/models/minicpm5/")
    list(FILTER device_cpp EXCLUDE REGEX "/models/qwen4/")
endif()
if(NOT USE_MOE)
    list(FILTER device_cpp EXCLUDE REGEX "/(GroupGemm(Xe20|W4A16Xe20|W8A16Xe20|Int8W8A8Xe20)|MoE(Align|PrepareInputs|Sum|_fused_gate)|PagedExperts)\\.cpp$")
    list(FILTER device_cpp EXCLUDE REGEX "/xe35/(GroupGemm|GroupGemmMxfp4W4A16|blockwise_moe_mxfp4|blockwise_moe_mxfp8)\\.cpp$")
endif()

# BMG only
set(device_cpp_xe20)
# CRI only
set(device_cpp_xe35)
# common SYCL kernels
set(device_cpp_common)

foreach(file ${device_cpp})
    get_filename_component(fname ${file} NAME)

    # Classify by filename suffix (e.g. Kernel.Xe35.cpp) or by parent
    # directory path containing /Xe20/ or /Xe35/.
    if(fname MATCHES "Xe20\\.(cpp|sycl)$" OR file MATCHES "/xe20/")
        list(APPEND device_cpp_xe20 ${file})
    elseif(fname MATCHES "Xe35\\.(cpp|sycl)$" OR file MATCHES "/xe35/")
        list(APPEND device_cpp_xe35 ${file})
    else()
        list(APPEND device_cpp_common ${file})
    endif()

endforeach()

include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/SGEMMLoraAFwd.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/SGEMMLoraBFwd.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/QKVLoraBFwd.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/GateUpLoraBFwd.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/ChunkedSgmvLoraShrinkFwd.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/ChunkedSgmvLoraExpandFwd.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/FusedMoeLoraFwd.cmake)
if(USE_FMHA)
    if(NOT USE_SYCL_JIT AND NOT DPCPP_SYCL_TARGET MATCHES "cri")
        include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/FMHADecodeXe20.cmake)
        include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/FMHAPrefillXe20.cmake)
    endif()
    if(DPCPP_SYCL_TARGET MATCHES "cri")
        # TODO: Add Xe35 attention JIT dispatch before disabling these AOT instances with USE_SYCL_JIT.
        include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/FMHADecodeXe35.cmake)
        include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/FMHAPrefillXe35.cmake)
    endif()
endif()
if(USE_MLA)
    if(NOT USE_SYCL_JIT)
        include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/MlaDecodeXe20.cmake)
        include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/MlaPrefillXe20.cmake)
        include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/MlaSparseDecodeXe20.cmake)
        include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/MlaSparsePrefillXe20.cmake)
        include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/MlaDecodeXe35.cmake)
        include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/MlaPrefillXe35.cmake)
        include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/MlaSparseDecodeXe35.cmake)
        include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/MlaSparsePrefillXe35.cmake)
    endif()
endif()
if(USE_MOE)
    if(NOT USE_SYCL_JIT)
        include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/GroupGemmXe20.cmake)
        include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/GroupGemmW4A16Xe20.cmake)
        include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/GroupGemmW8A16Xe20.cmake)
    endif()
    # Xe3 (CRI) does not participate in the runtime-JIT path (Xe3 AOT
    # instances are always built when USE_MOE is on).
    include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/GroupGemmXe35.cmake)
    include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/GroupGemmMxfp4W4A16Xe35.cmake)
endif()


message(STATUS "BMG files: ${device_cpp_xe20}")
message(STATUS "CRI files: ${device_cpp_xe35}")
message(STATUS "Common files: ${device_cpp_common}")

# Ship the headers + templates the runtime-JIT kernels need to compile: the sgl
# source-header tree (so quote-includes like "sycl/kernels/..." resolve) plus the
# *.cpp.in templates and the CUTLASS-SYCL headers. These are text (highly
# compressible) and replace the precompiled FMHA / grouped-GEMM .so instances.
if(USE_SYCL_JIT)
    install(DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/sycl
            DESTINATION sgl_kernel/include/sgl_src
            FILES_MATCHING PATTERN "*.hpp" PATTERN "*.h" PATTERN "*.cpp.in")
    # sycl/Utils.h quote-includes "jit/jit_arch.h"; ship the JIT host headers so
    # they resolve against the sgl_src include root during the on-demand compile.
    install(DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/jit
            DESTINATION sgl_kernel/include/sgl_src
            FILES_MATCHING PATTERN "*.hpp" PATTERN "*.h")
    if(DEFINED repo-cutlass-sycl_SOURCE_DIR)
        install(DIRECTORY ${repo-cutlass-sycl_SOURCE_DIR}/include/
                DESTINATION sgl_kernel/include/cutlass_sycl/include)
        install(DIRECTORY ${repo-cutlass-sycl_SOURCE_DIR}/tools/util/include/
                DESTINATION sgl_kernel/include/cutlass_sycl/tools/util/include)
    else()
        message(WARNING "repo-cutlass-sycl_SOURCE_DIR not set; FMHA JIT headers "
                        "will not be packaged. Set SGL_JIT_CUTLASS_INCLUDE at runtime.")
    endif()
endif()

list(APPEND ATen_XPU_CPP_SRCS ${host_cpp})
list(APPEND ATen_XPU_SYCL_COMMON ${device_cpp_common})
list(APPEND ATen_XPU_SYCL_XE20 ${device_cpp_xe20})
list(APPEND ATen_XPU_SYCL_XE35 ${device_cpp_xe35})

set(ATen_XPU_CPP_SRCS ${ATen_XPU_CPP_SRCS} PARENT_SCOPE)
set(ATen_XPU_SYCL_COMMON ${ATen_XPU_SYCL_COMMON} PARENT_SCOPE)
set(ATen_XPU_SYCL_XE20 ${ATen_XPU_SYCL_XE20} PARENT_SCOPE)
set(ATen_XPU_SYCL_XE35 ${ATen_XPU_SYCL_XE35} PARENT_SCOPE)

include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/BuildOnLinux.cmake)

# The Qwen4 mono decode ops (sgl_kernel::qwen4_full_*, qwen4_linear_*, qwen4_full_rows_*,
# qwen4_linear_rows_*) are registered by the host-op libraries; monokernel/qwen4/ops.py loads them
# (nothing in common_ops refers to them, so --as-needed would not keep them as dependencies). The
# full-attention kernels (full/decoder_layer_full_decode.hpp, full_rows/full_rows_kernel.hpp) are compiled
# into their host-op libraries (qwen4_full_decode.cpp, qwen4_full_rows.cpp: the kernel keeps its
# scratch and mailbox state in its own translation unit and calls the host's services, and a library
# per .cpp has hidden symbols); each linear kernel is its own library behind its C API
# (linear/mlk_api.h, linear_rows/mlkr_linear_api.h) which its host-op library links.
if(TARGET sgl-ops-sycl-qwen4_linear_decode)
    target_link_libraries(sgl-ops-sycl-qwen4_linear_decode PUBLIC sgl-ops-sycl-decoder_layer_linear_decode)
endif()
if(TARGET sgl-ops-sycl-qwen4_linear_rows)
    target_link_libraries(sgl-ops-sycl-qwen4_linear_rows PUBLIC sgl-ops-sycl-qwen4_linear_rows_kernel)
endif()
