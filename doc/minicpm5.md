# MiniCPM5 monokernel on Xe2

`USE_MONO_DECODE` defaults to `OFF`. Build with
`--config-settings=cmake.define.USE_MONO_DECODE=ON` and
`--config-settings=cmake.define.DPCPP_SYCL_TARGET=bmg` to include the MiniCPM5 ops.
Use an SGLang checkout with native MiniCPM5 support and
`--enable-xpu-monokernel`. Serve with `--dtype bfloat16 --quantization fp8`,
`--attention-backend intel_xpu --disable-shared-experts-fusion`, and a
64- or 128-token BF16 KV page. TP2 needs `SYS_PTRACE` when the host restricts ptrace.
If you restrict plugin discovery with `SGLANG_PLUGINS`, include the shared
`xpu_monokernel` entry point.

The target decoder accepts BF16 activations and one to eight physical token rows.
SGLang uses online FP8 weights, with per-output-channel linear scales and one
scale per expert matrix. The provider uses `prepare_moe_weights` before binding
the layer descriptors so decode and grouped GEMM share the same Xe2 Layout-B
expert weights. The logical shape is `[E,N,K]` with contiguous N columns.
Decode and DSpark target verification share the layer entry point. The optional
DSpark draft accelerates seven-query steps with BF16 activations and
BF16 or scaled FP8 projections. Other draft configurations use the standard
SGLang path.

SGLang enables the provider on devices with at least 32 Xe cores. Set
`SGLANG_XPU_MONO_WORK_GROUPS=20` on such a device to exercise the 20-work-group
B60 target for functional testing. This mode uses SGLang's standard DSpark draft.
On physical B60, the serving provider stays disabled. The reduced grid uses a
scalar single-row expert path for functional testing.

Run the tests and benchmarks from the repository root.

```bash
python -m pytest -q tests/minicpm5 -k 'not test_tp2'
FI_TCP_IFACE=lo torchrun --standalone --nproc-per-node=2 -m pytest -q tests/minicpm5/test_decode.py -k test_tp2
FI_TCP_IFACE=lo torchrun --standalone --nproc-per-node=2 -m pytest -q tests/minicpm5/test_draft.py
python benchmark/bench_minicpm5_decode.py
FI_TCP_IFACE=lo torchrun --standalone --nproc-per-node=2 benchmark/bench_minicpm5_decode.py --rows 8 --verify-context 32763
```

The tests generate weights locally and compare the fused output and KV updates
with an independent PyTorch FP32 reference. The 32-work-group target and draft
coverage requires 32 Xe cores per device. Run the two distributed commands on
two such devices for full-grid TP2 coverage.
