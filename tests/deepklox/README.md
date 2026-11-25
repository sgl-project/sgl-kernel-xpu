# deepklox integration tests

Tests for the sgl-kernel-xpu ops that run on deepklox. See [README_deepklox.md](../../README_deepklox.md) for installing deepklox and for which ops use it.

## Run

Install sgl-kernel-xpu and deepklox (`bash install_deepklox.sh`) in the active environment, on an Xe3P (CRI) device. Then run:

```bash
bash tests/deepklox/run_deepklox_tests.sh
```

The script tests the installed packages. Logs go to `tests/deepklox/logs/<time>/`, and `SUMMARY.txt` there has one line per run.

| Variable | Meaning |
| --- | --- |
| `RUNS="numerics moe_deepklox"` | run only these runs |
| `PYTEST_EXTRA="-x"` | extra pytest arguments |
| `LOG_DIR=/some/dir` | where to write the logs |
| `MOE_FULL=1` | run all of `test_moe_gemm.py` in `native`, not the sample |

To see whether MoE calls reach deepklox, add `PYTEST_EXTRA="-o log_cli=true --log-cli-level=WARNING"` and look for the prepack warning.

## Runs

| Run | `USE_DEEPKLOX` | What it checks |
| --- | --- | --- |
| `deepklox_api` | set by the tests | FA flag routing and argument guards, native/deepklox signature parity, how GDN/conv/QSA calls map onto deepklox, `mhc_post` results |
| `contract` | - | signatures of the deepklox-only ops (delayed mHC, HC) and the SageAttention V3 API (NHD default, argument forwarding, deepklox signature parity) |
| `numerics` | 1 (set by the tests) | GDN, conv1d, QSA, mHC, HC, SageAttention V3 and the DSv4.1 `v41_new` KV insert results against torch references |
| `moe_deepklox` | 1 | MoE on deepklox: `fused_experts` (bf16, per-tensor FP8, and the forwarding) and `cutlass_fused_experts_*` (MXFP8, FP8 block, MXFP4) end to end, scale packing; the cutlass wrappers' activations on both backends |
| `native` | 0 | the existing UTs of every op the integration touches |
| `existing_on_deepklox` | 1 | the existing UTs of the ops with a deepklox backend |

Expected failures in `existing_on_deepklox`:

- FA prefill: deepklox's prefill returns wrong results.
- FA decode with attention sinks and a sliding window that masks some keys returns NaN rows (seen at `head_dim` 64; every cache length tried except those with `length % 64` of 1 or 2). In `test_flash_attn_decode_kvcache` only the few cases whose random window and lengths land there fail. Repro: `repro_deepklox_decode_sink_nan.py` in the deepklox workspace.
- Cases in the existing MoE tests that reach deepklox (FP8 block, MXFP8 with `K % 32 == 0`, and MXFP4 with `K % 128 == 0`, all without bias) fail if they pass unpacked weights and scale grids. With the flag on, `fused_experts` requires them prepacked at load time (see [Weight prepack](../../README_deepklox.md#weight-prepack)). FP8 with bias has no Xe3 path at all.
- `test_fused_experts_mxfp4_dsv4_shapes.py` also fails if sglang is not installed, since its reference comes from sglang.
- `test_causal_conv1d.py`: with the flag on, conv1d always runs on deepklox, and its Xe3P kernels serve only bf16 `x`, vLLM's conv-state layout (channel stride 1), `dim` a multiple of 32 above 64, single-token or varlen updates, and the packed varlen layout for prefill (`query_start_loc`, pad slot -1). The native tests use other dtypes and layouts, so they fail with the flag on. The SGLang integration is expected to call conv1d in the layout deepklox serves.

## Files

| File | Covers |
| --- | --- |
| `test_flash_attn_deepklox_api.py` | `flash_attn_with_kvcache`, `flash_attn_varlen_func` |
| `test_deepklox_api_parity.py` | native and deepklox signatures for FA, MLA, mHC, GDN, conv1d and QSA |
| `test_deepklox_backends.py` | how `gated_delta_rule(_verify)`, `causal_conv1d_*_xpu` and the QSA ops map onto deepklox (CPU, fake deepklox) |
| `test_mhc_deepklox.py` | `mhc_post` |
| `test_deepklox_gdn_numerics.py` | `gated_delta_rule`, `gated_delta_rule_verify`, `causal_conv1d_fn_xpu`, `causal_conv1d_update_xpu` (with and without `prepack_causal_conv1d_weight`) |
| `test_deepklox_qsa_numerics.py` | `qsa_sparse_attention`, `qsa_mqa_prefill`, `qsa_mqa_decode` |
| `test_deepklox_hc_ops.py` | delayed mHC and HC contracts |
| `test_deepklox_mhc_numerics.py` | delayed mHC, `fused_hc_head`, `mhc_fused_post_pre` |
| `test_deepklox_hc_numerics.py` | HC results |
| `test_sage_attn_api.py` | `sageattn_v3`, `sageattn_v3_hybrid`: argument forwarding (incl. `hmt`), NHD default, device check left to deepklox, deepklox signature parity |
| `test_deepklox_sage_attn_numerics.py` | `sageattn_v3`, `sageattn_v3_hybrid` results and LSE against fp32 SDPA |
| `test_dsv41_kv_insert_deepklox.py` | `fused_k_norm_rope_flashmla(layout="v41_new")` (RMSNorm + deepklox `fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert`): dispatch and bytes against a torch reference |
| `test_moe_deepklox.py` | `prepack_moe_weights_xe3`, `prepack_moe_weight_scales_xe3`, `fused_experts` on deepklox |
