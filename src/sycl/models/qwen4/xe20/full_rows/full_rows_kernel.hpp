// SPDX-License-Identifier: Apache-2.0
// Multi-row (2..8 rows) full-attention decoder-layer kernel of the Qwen4 mono decode.
//
// The kernel source is split into consecutive fragments; this header includes them in order. It defines namespace dlfdm
// (the kernel), DlfdInstance and decoder_layer_full_decode() in the global namespace, so it is included by exactly one
// translation unit (qwen4_full_rows.cpp).
#pragma once

#include "full_rows_kernel.part1.inc"
#include "full_rows_kernel.part2.inc"
#include "full_rows_kernel.part3.inc"
#include "full_rows_kernel.part4.inc"
#include "full_rows_kernel.part5.inc"
