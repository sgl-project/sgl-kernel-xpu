// SPDX-License-Identifier: Apache-2.0
#pragma once
// ============================================================================
// Layer configuration for the full-attention decoder layer kernel
// (decoder_layer_full_decode.hpp). It declares the layer's host services the
// kernel uses; they are implemented in qwen4_full_decode.cpp:
//   LAYER_N_IN                    -- number of inputs (in the ops' input order)
//   layer_in_dim(input, dim)      -- run-time shape of an input (set by the host
//                                  from the call site's tensors before alloc)
//   layer_tp_alloc_symmetric()    -- this rank's mailbox + the peer's IPC mapping,
//                                  pre-exchanged by the Python runtime
// ============================================================================
#define LAYER_N_IN 64
#define LAYER_N_OUT 7
#define LAYER_TP 2

extern "C" long long layer_in_dim(int input, int dim);
int layer_tp_alloc_symmetric(unsigned long long bytes, void** peers);
