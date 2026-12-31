set(GROUP_GEMM_W8A16_XE20_TEMPLATE "${CMAKE_CURRENT_SOURCE_DIR}/sycl/moe/xe20/GroupGemmW8A16LauncherInstance.cpp.in")
set(GROUP_GEMM_W8A16_XE20_GEN_DIR "${CMAKE_CURRENT_BINARY_DIR}/generated/group_gemm_w8a16_xe20")
set(GROUP_GEMM_W8A16_XE20_INST_SRCS)
file(MAKE_DIRECTORY ${GROUP_GEMM_W8A16_XE20_GEN_DIR})

function(add_group_gemm_w8a16_xe20_inst TILE_M TILE_N TILE_K SG_SHAPE SG_STRIDE)
    set(TILE "Shape<${TILE_M}, ${TILE_N}, ${TILE_K}>")
    set(SGLAYOUT "Layout<Shape<${SG_SHAPE}>, Stride<${SG_STRIDE}>>")
    set(GEN_SRC
        "${GROUP_GEMM_W8A16_XE20_GEN_DIR}/GroupGemmW8A16Xe20_inst_${TILE_M}_${TILE_N}_${TILE_K}.cpp")
    configure_file(${GROUP_GEMM_W8A16_XE20_TEMPLATE} ${GEN_SRC} @ONLY)
    set(GROUP_GEMM_W8A16_XE20_INST_SRCS ${GROUP_GEMM_W8A16_XE20_INST_SRCS} ${GEN_SRC} PARENT_SCOPE)
endfunction()

# Unified W8A16 FP8/MXFP8 tile menu: scalar ([E] / [E, 1] / [E, 2]), 128x128 block,
# and 1x32 MXFP8 scales are dispatched at runtime inside one kernel per tile
# (4 AOT instances total, down from 7 split scalar/block instances).
add_group_gemm_w8a16_xe20_inst("_16" "_64" "_32" "_1, _4, _1" "_4, _1, _0")
add_group_gemm_w8a16_xe20_inst("_32" "_64" "_32" "_1, _4, _1" "_4, _1, _0")
add_group_gemm_w8a16_xe20_inst("_64" "_128" "_32" "_2, _4, _1" "_4, _1, _0")
add_group_gemm_w8a16_xe20_inst("_128" "_128" "_32" "_4, _4, _1" "_4, _1, _0")

list(APPEND ATen_XPU_SYCL_XE20 ${GROUP_GEMM_W8A16_XE20_INST_SRCS})
