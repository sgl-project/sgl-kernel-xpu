set(FMHA_XE35_PAGED_HEAD_DIMS 64 128 256)
set(FMHA_XE35_NOPAGE_HEAD_DIMS 64 72 96 128)
set(FMHA_XE35_ELEM_TAGS bf16 fp8_e4m3 fp8_e5m2)

set(FMHA_XE35_PREFILL_TEMPLATE "${CMAKE_CURRENT_SOURCE_DIR}/sycl/flash_attn/xe35/flash_attention_prefill_kernel.cpp.in")
set(FMHA_XE35_PREFILL_NOPAGE_TEMPLATE
    "${CMAKE_CURRENT_SOURCE_DIR}/sycl/flash_attn/xe35/flash_attention_prefill_nopage_kernel.cpp.in")

foreach(HEAD_DIM ${FMHA_XE35_PAGED_HEAD_DIMS})
    foreach(ELEM_TAG ${FMHA_XE35_ELEM_TAGS})
        if(ELEM_TAG STREQUAL "bf16")
            set(ELEM_TYPE "cutlass::bfloat16_t")
        elseif(ELEM_TAG STREQUAL "fp8_e4m3")
            set(ELEM_TYPE "cutlass::float_e4m3_t")
        else()
            set(ELEM_TYPE "cutlass::float_e5m2_t")
        endif()
        set(GENERATED_PREFILL_FILE
            "${CMAKE_CURRENT_BINARY_DIR}/sycl/flash_attentionXe35_prefill_${HEAD_DIM}_${ELEM_TAG}.cpp")
        configure_file(${FMHA_XE35_PREFILL_TEMPLATE} ${GENERATED_PREFILL_FILE} @ONLY)
        list(APPEND device_cpp_xe35 ${GENERATED_PREFILL_FILE})
    endforeach()
endforeach()

foreach(HEAD_DIM ${FMHA_XE35_NOPAGE_HEAD_DIMS})
    # Non-paged (contiguous ragged KV) variants are compiled as separate
    # translation units so each object instantiates a single head dimension.
    set(GENERATED_PREFILL_NOPAGE_FILE
        "${CMAKE_CURRENT_BINARY_DIR}/sycl/flash_attentionXe35_prefill_nopage_${HEAD_DIM}.cpp")
    configure_file(${FMHA_XE35_PREFILL_NOPAGE_TEMPLATE} ${GENERATED_PREFILL_NOPAGE_FILE} @ONLY)
    list(APPEND device_cpp_xe35 ${GENERATED_PREFILL_NOPAGE_FILE})
endforeach()
