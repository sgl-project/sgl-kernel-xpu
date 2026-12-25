set(GROUP_GEMM_GGUF_XE20_TEMPLATE "${CMAKE_CURRENT_SOURCE_DIR}/sycl/GroupGemmGGUFXe20LauncherInstance.cpp.in")
set(GROUP_GEMM_GGUF_XE20_GEN_DIR "${CMAKE_CURRENT_BINARY_DIR}/generated/group_gemm_gguf_xe20")
set(GROUP_GEMM_GGUF_XE20_INST_SRCS)
file(MAKE_DIRECTORY ${GROUP_GEMM_GGUF_XE20_GEN_DIR})

function(add_group_gemm_gguf_xe20_inst FORMAT POLICY ELEMENT_A ACT_TAG)
    set(GEN_SRC "${GROUP_GEMM_GGUF_XE20_GEN_DIR}/GroupGemmGGUFXe20_inst_${FORMAT}_${POLICY}_${ACT_TAG}.cpp")
    configure_file(${GROUP_GEMM_GGUF_XE20_TEMPLATE} ${GEN_SRC} @ONLY)
    list(APPEND GROUP_GEMM_GGUF_XE20_INST_SRCS ${GEN_SRC})
    set(GROUP_GEMM_GGUF_XE20_INST_SRCS ${GROUP_GEMM_GGUF_XE20_INST_SRCS} PARENT_SCOPE)
endfunction()

# Same policy registry as the W4A16 grouped GEMM; select_policy_id() in
# GroupGemmGGUFXe20.cpp picks one per call. 4 formats x 7 policies x 2 activation dtypes = 56 units.
foreach(format gguf_q8_0 gguf_q4_k gguf_q5_k gguf_q6_k)
    foreach(policy
            w4a16_launch_policy_m_8_n_64
            w4a16_launch_policy_m_16_n_64
            w4a16_launch_policy_m_32_n_64
            w4a16_launch_policy_m_64_n_128
            w4a16_launch_policy_m_64_n_128_skip
            w4a16_launch_policy_m_64_n_256
            w4a16_launch_policy_m_64_n_256_skip)
        add_group_gemm_gguf_xe20_inst(${format} ${policy} "cutlass::bfloat16_t" "bf16")
        add_group_gemm_gguf_xe20_inst(${format} ${policy} "cutlass::half_t" "fp16")
    endforeach()
endforeach()

list(APPEND device_cpp_xe20 ${GROUP_GEMM_GGUF_XE20_INST_SRCS})
