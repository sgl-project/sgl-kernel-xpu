# Generate the fused MoE LoRA forward kernel instantiation files.
# Each (ELEM_TAG, TILE_TAG) combination is compiled as a separate translation unit so the
# instantiations build in parallel, matching the convention of the other LoRA kernels (see
# ChunkedSgmvLoraShrinkFwd.cmake). Each unit holds the four 2D-block / per-element weight paths
# the runner picks from (fused_moe_lora_fwd_runner.hpp).
#
# To add a new tile, register both a tag name in FUSED_MOE_LORA_FWD_TILE_TAGS and the matching
# C++ option-tag type in FUSED_MOE_LORA_FWD_TILE_TYPES here, define that option tag in
# fused_moe_lora_fwd_types.hpp, and extend the dispatch in fused_moe_lora_fwd_dispatch.hpp /
# FusedMoeLoraFwd.cpp.

set(FUSED_MOE_LORA_FWD_TEMPLATE "${CMAKE_CURRENT_SOURCE_DIR}/sycl/lora/fused_moe_lora_fwd_kernel.cpp.in")
set(FUSED_MOE_LORA_FWD_GEN_DIR "${CMAKE_CURRENT_BINARY_DIR}/generated/fused_moe_lora_fwd")
set(FUSED_MOE_LORA_FWD_INST_SRCS)
file(MAKE_DIRECTORY ${FUSED_MOE_LORA_FWD_GEN_DIR})

# Data-type axis (fp16 / bf16).
set(FUSED_MOE_LORA_FWD_ELEM_TAGS half bf16)
set(FUSED_MOE_LORA_FWD_ELEM_TORCH_TYPES "at::Half" "at::BFloat16")

# Tile-configuration axis: the rank tile (max_lora_rank rounded up). Each tag maps to an
# option-tag type defined in fused_moe_lora_fwd_types.hpp.
set(FUSED_MOE_LORA_FWD_TILE_TAGS r16 r32 r64 r128)
set(FUSED_MOE_LORA_FWD_TILE_TYPES
    "fused_moe_lora_fwd_impl::FusedMoeLoraTileR16"
    "fused_moe_lora_fwd_impl::FusedMoeLoraTileR32"
    "fused_moe_lora_fwd_impl::FusedMoeLoraTileR64"
    "fused_moe_lora_fwd_impl::FusedMoeLoraTileR128")

list(LENGTH FUSED_MOE_LORA_FWD_ELEM_TAGS _num_elems)
math(EXPR _num_elems "${_num_elems} - 1")
list(LENGTH FUSED_MOE_LORA_FWD_TILE_TAGS _num_tiles)
math(EXPR _num_tiles "${_num_tiles} - 1")

foreach(_ei RANGE ${_num_elems})
    list(GET FUSED_MOE_LORA_FWD_ELEM_TAGS ${_ei} ELEM_TAG)
    list(GET FUSED_MOE_LORA_FWD_ELEM_TORCH_TYPES ${_ei} ELEM_TORCH_TYPE)

    foreach(_ti RANGE ${_num_tiles})
        list(GET FUSED_MOE_LORA_FWD_TILE_TAGS ${_ti} TILE_TAG)
        list(GET FUSED_MOE_LORA_FWD_TILE_TYPES ${_ti} TILE_TYPE)

        set(GEN_SRC "${FUSED_MOE_LORA_FWD_GEN_DIR}/fused_moe_lora_fwd_kernel_${ELEM_TAG}_${TILE_TAG}.cpp")
        configure_file(${FUSED_MOE_LORA_FWD_TEMPLATE} ${GEN_SRC} @ONLY)
        list(APPEND FUSED_MOE_LORA_FWD_INST_SRCS ${GEN_SRC})
    endforeach()
endforeach()

list(APPEND ATen_XPU_SYCL_XE20 ${FUSED_MOE_LORA_FWD_INST_SRCS})
list(APPEND ATen_XPU_SYCL_XE35 ${FUSED_MOE_LORA_FWD_INST_SRCS})
