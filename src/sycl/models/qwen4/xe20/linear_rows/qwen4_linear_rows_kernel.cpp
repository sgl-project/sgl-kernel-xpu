// SPDX-License-Identifier: Apache-2.0
// Multi-row (2..8 rows) linear-attention decoder-layer kernel of the Qwen4 mono decode, built as a
// library of its own behind the C API of mlkr_linear_api.h (the host-op library
// qwen4_linear_rows.cpp links it).
//
// The kernel source is kept as consecutive fragments; this translation unit includes them in
// order.
#include "decoder_layer_linear_decode.part1.inc"
#include "decoder_layer_linear_decode.part2.inc"
#include "decoder_layer_linear_decode.part3.inc"
