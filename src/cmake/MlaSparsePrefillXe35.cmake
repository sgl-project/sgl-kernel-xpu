# Generate Sparse MLA prefill kernel instantiation files for DeepSeek V4 (Xe35/CRI).
# Mirrors MlaSparsePrefillXe20.cmake but targets the xe35 arch bucket: each TU
# includes the xe35 device stack and pins SYCL_INTEL_TARGET=35. These land in
# device_cpp_xe35 and are compiled only when DPCPP_SYCL_TARGET matches "cri".
# The prefill 2-stage path reuses the decode 2-stage device stack (only the
# Stage-1 gather companion differs).

# Single authoritative dtype list (see MlaSparseDecodeXe35.cmake): the C++ query type
# is derived from ELEM_TAG in the loop, so there is no second list to keep index-aligned.
set(MLA_SPARSE_PREFILL_ELEM_TAGS bf16)

set(MLA_SPARSE_PREFILL_2STAGE_TEMPLATE
    "${CMAKE_CURRENT_SOURCE_DIR}/sycl/mla/mla_sparse_prefill_2stage_kernel.cpp.in")

# The 2-stage template generates one TU per (ELEM_TAG, D_QK, B_H, HAS_ATTN_SINK),
# mirroring the sparse MLA decode path. D_QK is the QK head dim (prefill supports
# {512, 576}) and B_H the sparse analog of page size: together they key the Stage-2
# config; HAS_ATTN_SINK selects the sink epilogue variant. One variant per object file
# bounds per-file compilation memory (avoids the build OOM guard -- one sink variant
# per file instead of both). The op dispatches dtype, then D_QK, then B_H, then the
# runtime attn_sink flag.
set(MLA_SPARSE_PREFILL_2STAGE_D_QK 512 576)
set(MLA_SPARSE_PREFILL_2STAGE_B_H 8 32 64)
set(MLA_SPARSE_PREFILL_2STAGE_HAS_ATTN_SINK 0 1)

foreach(ELEM_TAG ${MLA_SPARSE_PREFILL_ELEM_TAGS})
    # Derive the C++ query type from the tag (no second list to keep in sync).
    if(ELEM_TAG STREQUAL "half")
        set(ELEM_SYCL_TYPE "sycl::half")
    elseif(ELEM_TAG STREQUAL "bf16")
        set(ELEM_SYCL_TYPE "sycl::ext::oneapi::bfloat16")
    else()
        message(FATAL_ERROR "Unknown MLA_SPARSE_PREFILL_ELEM_TAG '${ELEM_TAG}' (expected half or bf16)")
    endif()

    # Two-stage: one TU per (ELEM_TAG, D_QK, B_H, HAS_ATTN_SINK).
    foreach(D_QK ${MLA_SPARSE_PREFILL_2STAGE_D_QK})
        foreach(B_H ${MLA_SPARSE_PREFILL_2STAGE_B_H})
            foreach(HAS_ATTN_SINK ${MLA_SPARSE_PREFILL_2STAGE_HAS_ATTN_SINK})
                set(ARCH_TAG xe35)
                set(SYCL_TARGET 35)
                set(GENERATED_FILE_2STAGE
                    "${CMAKE_CURRENT_BINARY_DIR}/sycl/mla_sparse_prefill_2stage_kernel_${ELEM_TAG}_${D_QK}_${B_H}_${HAS_ATTN_SINK}_${ARCH_TAG}.cpp")
                configure_file(${MLA_SPARSE_PREFILL_2STAGE_TEMPLATE} ${GENERATED_FILE_2STAGE} @ONLY)
                list(APPEND device_cpp_xe35 ${GENERATED_FILE_2STAGE})
            endforeach()
        endforeach()
    endforeach()
endforeach()
