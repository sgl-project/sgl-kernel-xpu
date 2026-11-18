# Installing deepklox

sgl-kernel-xpu can run some ops on [deepklox](https://github.com/intel-innersource/applications.ai.gpu.deepklox) kernels when `USE_DEEPKLOX=1` is set. deepklox runs on Xe3P (CRI) only. `install_deepklox.sh` builds it into the active Python environment, using the torch that is already installed there.

## Usage

Activate the environment that has torch for XPU and sgl-kernel-xpu (pip or uv), then run:

```bash
bash install_deepklox.sh
```

The script:

1. Clones deepklox to `../applications.ai.gpu.deepklox` if that directory does not exist yet. Cloning needs access to intel-innersource.
2. Uninstalls any deepklox already in the environment.
3. Builds and installs the kernel groups that sgl-kernel-xpu uses, with `DEEPKLOX_MHA_SYCL_TLA=0`.
4. Checks the installed version and the built kernel groups.

## Options

| Variable | Default | Meaning |
| --- | --- | --- |
| `DEEPKLOX_DIR` | `../applications.ai.gpu.deepklox` | deepklox checkout; cloned if missing |
| `DEEPKLOX_REF` | current HEAD | commit or branch to build |
| `DEEPKLOX_REPO` | intel-innersource deepklox | repository to clone |
| `PIP_TOOL` | `auto` | `pip` or `uv`; `auto` uses pip if the environment has it, otherwise uv |
| `CLEAN` | `1` | `0` keeps the previous `build/` directory |
| `MAX_JOBS`, `SYCL_THREADS` | auto | lower them (for example `4` and `2`) if the build runs out of memory |

Example:

```bash
DEEPKLOX_REF=99482491 MAX_JOBS=4 bash install_deepklox.sh
```

## Enable deepklox in sgl-kernel-xpu

```bash
export USE_DEEPKLOX=1
```

**Always deepklox** (no native kernel, flag not needed):

| Module | Ops |
| --- | --- |
| mHC | `mhc_pre_delayed`, `mhc_fused_post_pre_delayed` |
| HC | `hc_silu`, `hc_gate_mix`, `hc_combine` |
| SageAttention V3 (Xe3P only, needs deepklox with PR #450; `tensor_layout` defaults to `"NHD"`, deepklox's is `"HND"`) | `sageattn_v3` (MXFP4 QK and PV), `sageattn_v3_hybrid` (MXFP4 QK, MXFP8 PV) |
| Weight prepack | `prepack_moe_weights_xe3`, `prepack_moe_weight_scales_xe3`, `prepack_causal_conv1d_weight` |

**deepklox when the flag is on** (native kernel otherwise):

| Module | Ops |
| --- | --- |
| FA | `flash_attn_with_kvcache`, `flash_attn_varlen_func` |
| Sparse MLA | `flash_mla_with_kvcache`, `flash_mla_sparse_fwd` |
| mHC | `mhc_pre`, `mhc_post`, `fused_hc_head`, `mhc_fused_post_pre` |
| GDN | `gated_delta_rule`, `gated_delta_rule_verify` (linear draft chains), `causal_conv1d_fn_xpu`, `causal_conv1d_update_xpu` |
| QSA | `qsa_sparse_attention`, `qsa_mqa_prefill`, `qsa_mqa_decode` |
| Indexer | `fp4_paged_mqa_logits`, `fp8_paged_mqa_logits` |
| MoE GEMM | `fused_experts` (bf16, per-tensor FP8), `cutlass_fused_experts_fp8` (MXFP8, FP8 block), `cutlass_fused_experts_mxfp4` (MXFP4); Xe3, no bias. `fused_experts` forwards MXFP8, FP8 block and MXFP4 to the cutlass wrappers |

### Weight prepack

With the flag on, MoE and conv1d read their weights in deepklox's layout. The caller packs them once, at weight-load time, with the prepack APIs; the compute ops never pack anything.

- MoE: pack `w1` and `w2` with `prepack_moe_weights_xe3` and their scales with `prepack_moe_weight_scales_xe3`, then pass the packed tensors to `fused_experts` or `cutlass_fused_experts_*`. The packed weights keep their shape and dtype; the packed scales are 1D. The entry points raise if they get unpacked scale grids, or bf16 weights that did not come from `prepack_moe_weights_xe3` (bf16 has no scales, so the returned tensor is marked; pass it, not a copy). For sglang's transposed FP8 layout, pack the un-transposed weights.
- FP8 block, MXFP8 and per-tensor FP8 all take `float8_e4m3fn` weights and `use_fp8_w8a8=True` (`cutlass_fused_experts_fp8` takes FP8 block and MXFP8, with `use_mxfp8`). The scale grid picks the format: float32 `[E, ceil(N/128), K/128]` for FP8 block, E8M0 `[E, N, K/32]` for MXFP8 and E8M0 `[E]` for per-tensor FP8. E8M0 scales may be uint8 exponent bytes or `torch.float8_e8m0fnu`. MXFP8 quantizes activations per group of 32 and requires `K % 32 == 0` for both GEMMs.
- conv1d: pack the `[dim, W]` conv weight with `prepack_causal_conv1d_weight` and pass the result as `weight_tap_major` to `causal_conv1d_fn_xpu` and `causal_conv1d_update_xpu`, next to the original `weight`. The native kernels ignore it. Without it, deepklox transposes the weight on every call. Pack it again whenever the weight changes.

Packing a weight twice gives wrong results.

The native QSA kernels are built for BMG only, so on CRI the QSA ops run only on deepklox.

The FP4 indexer uses deepklox's `fp8_fp4_paged_mqa_logits` entry point,
preserving packed query/scales layouts and returning FP32 logits. The FP8
indexer uses `fp8_paged_mqa_logits`; non-paged `fp8_mqa_logits` is unchanged.
Both paged APIs retain their existing parameter names and defaults. Their
DeepKloX paths ignore `schedule_metadata` and use `clean_logits=False`;
the public `clean_logits` argument is retained for compatibility.
With the flag off, the existing native kernels and their arguments are unchanged.

## Tests

See [tests/deepklox/README.md](tests/deepklox/README.md).
