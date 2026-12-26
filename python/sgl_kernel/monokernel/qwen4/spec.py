"""The XPU monokernel spec of Qwen4 MoE (block-free per-channel FP8, hyper-connection
streams, QSA full attention and gated-delta linear attention, TP2 on two Xe2 GPUs
with 32 Xe cores): plain decode steps of 1 to 8 rows run one mono kernel per decoder
layer, every layer of the model (full or linear attention, the embedding widened into
the streams for layer 0, the PLE embedding added for the PLE layer); a 1-row step
runs the one-row kernels, a step of 2 to 8 rows the multi-row kernels of the same
layer kinds (the row count is a run-time value of the launch). A step the kernels do not serve (a context above
MAX_CONTEXT, more than 8 rows, a prefill, a speculative step) runs the model's own
forward for all its layers, decided per step (see runtime.MonoQwen4.can_run_step)."""

from typing import Any

import torch

from sglang.kernels.plugin_kernels.xpu.spec import (
    MONOKERNEL_API_VERSION,
    DeviceLimits,
    MonoSpec,
    Numerics,
    NumericsKind,
    Requirements,
)

from . import ops

# The shapes the kernels are written for (the text config of the model)
TEXT_CONFIG = {
    "hidden_size": 2048,
    "full_attention_interval": 4,
    "hc_count": 4,
    "hc_lowrank": 256,
    "num_attention_heads": 16,
    "num_key_value_heads": 2,
    "head_dim": 256,
    "linear_num_key_heads": 16,
    "linear_num_value_heads": 32,
    "linear_key_head_dim": 128,
    "linear_value_head_dim": 128,
    "linear_conv_kernel_dim": 4,
    "indexer_n_heads": 4,
    "indexer_kv_heads": 1,
    "indexer_head_dim": 128,
    "indexer_compress_ratio": 4,
    "indexer_budget": 2048,
    "num_experts": 256,
    "num_experts_per_tok": 8,
    "moe_intermediate_size": 512,
    "shared_expert_intermediate_size": 512,
    "partial_rotary_factor": 0.25,
    "rms_norm_eps": 1e-06,
    "hidden_act": "silu",
}
# The full-attention kernel always rounds K and V through fp4. SGLang does so for
# checkpoints normalized from these model types (the loaded config's
# source_model_type) unless the KV cache is fp4_e4m3_block16, which the
# kv_cache_dtype check excludes.
KV_FP4_SOURCE_MODEL_TYPES = ("qwen4_moe", "qwen4")
ROPE_THETA = 10_000_000
# The context the kernels are written for: 131072 cached tokens and the one being
# decoded. The token-slot table stride and the compressed page-table width are
# run-time shapes of the full kernel. The runtime lowers it (never raises it) with
# the env SGLANG_XPU_MONO_MAX_CONTEXT, and a step above it runs the model's own
# forward, so a server whose context length is above it still enables the kernels.
MAX_CONTEXT = 131072
# decoder layers the runtime serves (one kernel, scratch and mailbox each)
MAX_LAYERS = 100
# the rows of a decode step the kernels serve: 1 (the one-row kernels) and 2 to 8 (the
# multi-row kernels, whose row count is a run-time value)
WIDTHS = (1, 2, 3, 4, 5, 6, 7, 8)
ISA = "xe2"


# Adapted from monokernel/qwen3_5/spec.py: text_config, the RoPE and dtype helpers
# and the server-config checks of config_disable_reasons.
def text_config(hf_config: Any) -> Any:
    return getattr(hf_config, "text_config", None) or hf_config


def _rope_dicts(tc: Any) -> list:
    """The RoPE dicts of the config (``rope_parameters`` in transformers 5,
    ``rope_scaling`` before), as SGLang's get_rope_config reads them."""
    return [
        d
        for d in (
            getattr(tc, "rope_parameters", None),
            getattr(tc, "rope_scaling", None),
        )
        if isinstance(d, dict) and d
    ]


def _rope_theta(tc: Any):
    params = (_rope_dicts(tc) or [{}])[0]
    return params.get("rope_theta", getattr(tc, "rope_theta", None))


def _rope_scaling_types(tc: Any) -> list:
    """The RoPE types other than 'default'. The kernels compute the plain
    frequencies of theta only."""
    types = []
    for d in _rope_dicts(tc):
        kind = d.get("rope_type", d.get("type"))
        if kind not in (None, "default"):
            types.append(str(kind))
    return types


_DTYPES = {
    "bfloat16": "bfloat16",
    "bf16": "bfloat16",
    "float16": "float16",
    "half": "float16",
    "fp16": "float16",
}


def _dtype_name(value: Any):
    """'bfloat16' / 'float16' for the spellings of a dtype (str or torch.dtype),
    else None."""
    return _DTYPES.get(str(value).removeprefix("torch.").lower())


def _model_dtype(cfg: Any, hf_config: Any) -> str:
    """The dtype the model runs in: the server argument, or for 'auto' the
    checkpoint's; bfloat16 when neither is known."""
    named = _dtype_name(getattr(cfg, "dtype", "auto"))
    if named:
        return named
    tc = text_config(hf_config)
    for conf in (hf_config, tc):
        for attr in ("dtype", "torch_dtype"):
            named = _dtype_name(getattr(conf, attr, None))
            if named:
                return named
    return "bfloat16"


def config_disable_reasons(cfg: Any, hf_config: Any) -> list:
    """Checks on the resolved server arguments and the HF config that
    Requirements cannot state. The server's context length is not one: a request
    above MAX_CONTEXT runs the model's own forward, step by step."""
    tc = text_config(hf_config)
    reasons = [
        f"config.{key} {getattr(tc, key, None)!r} is not {want!r}"
        for key, want in TEXT_CONFIG.items()
        if getattr(tc, key, None) != want
    ]
    source = getattr(tc, "source_model_type", None)
    if source not in KV_FP4_SOURCE_MODEL_TYPES:
        reasons.append(
            f"config.source_model_type {source!r} is not one of {KV_FP4_SOURCE_MODEL_TYPES} (no K/V fp4 round trip)"
        )
    layers = getattr(tc, "num_hidden_layers", None)
    if not layers or layers < 1 or layers > MAX_LAYERS:
        reasons.append(
            f"config.num_hidden_layers {layers!r} (one kernel per layer, 1 to {MAX_LAYERS})"
        )
    if _rope_theta(tc) != ROPE_THETA:
        reasons.append(f"rope_theta {_rope_theta(tc)!r} is not {ROPE_THETA}")
    scaled = _rope_scaling_types(tc)
    if scaled:
        reasons.append(
            f"rope_type {scaled} is not 'default' (the kernels compute unscaled RoPE only)"
        )
    if getattr(cfg, "speculative_algorithm", None) is not None:
        reasons.append(
            "speculative decoding (the kernels serve plain decode steps of 1 to 8 rows)"
        )
    dtype = _model_dtype(cfg, hf_config)
    if dtype != "bfloat16":
        reasons.append(f"dtype {dtype} is not bfloat16 (the kernels run bfloat16 only)")
    kv = str(getattr(cfg, "kv_cache_dtype", "auto"))
    if kv != "auto" and _dtype_name(kv) != dtype:
        reasons.append(
            f"kv_cache_dtype {kv!r} must be 'auto' or the model dtype {dtype!r} (one dtype for activations and the KV cache)"
        )
    return reasons


def model_disable_reasons(model: torch.nn.Module, hf_config: Any, copies: dict) -> list:
    """Per-rank checks of the loaded model (the kernels check every tensor again
    at registration)."""
    if not ops.is_available():
        return [
            "this sgl-kernel-xpu build has no mono decode kernels (USE_MONO_DECODE)"
        ]
    device = next(model.parameters()).device
    if not ops.is_supported(device):
        return [f"{device} is not an Xe2 GPU with 32 Xe cores"]
    from .runtime import kernel_kinds, layer_modules

    try:
        layers = layer_modules(model)
        kinds = kernel_kinds(layers)
    except Exception as e:  # noqa: BLE001
        return [f"unexpected model structure: {type(e).__name__}: {e}"]
    reasons = []
    if not any(kinds):
        reasons.append("no decoder layer has a kernel (every layer is captured)")
    for i, (layer, kind) in enumerate(zip(layers, kinds)):
        if kind is None:
            continue
        experts = layer.mlp.experts
        if experts.w13_weight.dtype != torch.float8_e4m3fn:
            reasons.append(f"layer {i}: the routed experts are not FP8")
            break
    return reasons


def build(model, hf_config, context):
    from .runtime import MonoQwen4

    return MonoQwen4(model, hf_config, context)


SPEC = MonoSpec(
    name="qwen4_moe_35b_a3b_fp8",
    devices={ISA: DeviceLimits(widths=WIDTHS, tp_sizes=(2,), resident_blocks=32)},
    features=frozenset(),
    requires=Requirements(
        dtypes=frozenset({"bfloat16"}),
        attention_backends=frozenset({"qsa"}),
        server_args={
            "kv_cache_dtype": frozenset({"auto", "bfloat16"}),
        },
    ),
    numerics=Numerics(
        kind=NumericsKind.TOLERANCE,
        bounds={"layer.hidden.cosine": 0.999, "layer.residual.cosine": 0.9999},
    ),
    model_disable_reasons=model_disable_reasons,
    config_disable_reasons=config_disable_reasons,
    build=build,
    api_version=MONOKERNEL_API_VERSION,
)
