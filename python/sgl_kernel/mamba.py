from enum import Enum
from typing import NamedTuple, Optional, Union

import torch
from sgl_kernel.deepklox_flag import use_deepklox_api
from sgl_kernel.deepklox_utils import import_deepklox


class ConvStateLayout(str, Enum):
    """Supported logical layouts for causal-convolution state."""

    STANDARD = "standard"
    CHANNEL_CONTIGUOUS = "channel_contiguous"


class CausalConv1dKernelPlan(NamedTuple):
    """Weight and state requirements selected for a causal-convolution device."""

    prepack_weights: bool
    state_layout: ConvStateLayout


_DEFAULT_CAUSAL_CONV1D_KERNEL_PLAN = CausalConv1dKernelPlan(
    prepack_weights=False,
    state_layout=ConvStateLayout.STANDARD,
)


def get_causal_conv1d_kernel_plan(
    device: Optional[Union[torch.device, str]] = None,
) -> CausalConv1dKernelPlan:
    """Return causal-convolution requirements for the requested device."""
    if device is None:
        if not torch.xpu.is_available():
            return _DEFAULT_CAUSAL_CONV1D_KERNEL_PLAN
        device_index = torch.xpu.current_device()
    else:
        device = torch.device(device)
        if device.type != "xpu" or not torch.xpu.is_available():
            return _DEFAULT_CAUSAL_CONV1D_KERNEL_PLAN
        device_index = (
            device.index if device.index is not None else torch.xpu.current_device()
        )

    architecture = torch.xpu.get_device_properties(device_index).architecture
    if architecture >> 30 >= 30 and use_deepklox_api():
        return CausalConv1dKernelPlan(
            prepack_weights=True,
            state_layout=ConvStateLayout.CHANNEL_CONTIGUOUS,
        )
    return _DEFAULT_CAUSAL_CONV1D_KERNEL_PLAN


def _causal_conv1d_fn_xpu_legacy(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    conv_states: Optional[torch.Tensor] = None,
    query_start_loc: Optional[torch.Tensor] = None,
    cache_indices: Optional[torch.Tensor] = None,
    has_initial_state: Optional[torch.Tensor] = None,
    activation: Optional[str] = "silu",
    pad_slot_id: int = -1,
    weight_tap_major: Optional[torch.Tensor] = None,
    **kwargs,
):
    """weight_tap_major: from prepack_causal_conv1d_weight; read only by the
    deepklox backend."""
    _ = weight_tap_major, kwargs
    torch.ops.sgl_kernel.causal_conv1d_fwd(
        x,
        weight,
        bias,
        conv_states,
        query_start_loc,
        cache_indices,
        has_initial_state,
        activation in ["silu", "swish"],
        pad_slot_id,
    )
    return x


def _causal_conv1d_update_xpu_legacy(
    x: torch.Tensor,
    conv_state: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    activation: Optional[str] = None,
    cache_seqlens: Optional[torch.Tensor] = None,
    conv_state_indices: Optional[torch.Tensor] = None,
    pad_slot_id: int = -1,
    weight_tap_major: Optional[torch.Tensor] = None,
):
    """weight_tap_major: from prepack_causal_conv1d_weight; read only by the
    deepklox backend."""
    _ = weight_tap_major
    unsqueeze = x.dim() == 2
    if unsqueeze:
        x = x.unsqueeze(-1)

    torch.ops.sgl_kernel.causal_conv1d_update(
        x,
        conv_state,
        weight,
        bias,
        activation in ["silu", "swish"],
        cache_seqlens,
        conv_state_indices,
        pad_slot_id,
    )
    if unsqueeze:
        x = x.squeeze(-1)
    return x


def causal_conv1d_update_verify_xpu(
    x: torch.Tensor,
    conv_state: torch.Tensor,
    weight: torch.Tensor,
    intermediate_conv_window: torch.Tensor,
    intermediate_state_indices: torch.Tensor,
    retrieve_next_token: Optional[torch.Tensor] = None,
    retrieve_next_sibling: Optional[torch.Tensor] = None,
    retrieve_parent_token: Optional[torch.Tensor] = None,
    bias: Optional[torch.Tensor] = None,
    activation: Optional[str] = None,
    cache_indices: Optional[torch.Tensor] = None,
    pad_slot_id: int = -1,
    **kwargs,
):
    """GDN target-verify conv1d update (speculative decoding).

    x: (batch, dim, cache_steps) -- not modified in-place.
    conv_state: (num_cache_lines, dim, width-1), read-only (seeds ancestor
        history for each sequence's tree root).
    intermediate_conv_window: (scratch_rows, cache_steps, dim, width-1),
        written with every draft token's post-update window.
    retrieve_next_token / retrieve_next_sibling: optional first-child/next-sibling
        tree links (batch, cache_steps), int32 or int64 with matching dtype.
    retrieve_parent_token: matching tree index dtype, written with parent
        indices. Omit all three for an implicit linear draft chain.
    """
    _ = kwargs
    return torch.ops.sgl_kernel.causal_conv1d_update_verify(
        x,
        conv_state,
        weight,
        bias,
        activation in ["silu", "swish"],
        cache_indices,
        intermediate_conv_window,
        intermediate_state_indices,
        retrieve_next_token,
        retrieve_next_sibling,
        retrieve_parent_token,
        pad_slot_id,
    )


# ---------------------------------------------------------------------------
# deepklox backends of causal_conv1d_fn_xpu / causal_conv1d_update_xpu,
# selected with USE_DEEPKLOX. Same parameters and in-place results as the
# native ops.
# ---------------------------------------------------------------------------

# deepklox's conv ops take a q/k/v head layout of the channels, which the
# native API does not carry. Without L2 norm the conv is per channel, so any
# layout its Xe3P kernels accept gives the same result: q and k one head of
# _DEEPKLOX_CONV_HEAD channels each, v the rest.
_DEEPKLOX_CONV_HEAD = 32


def _deepklox_conv_heads(dim: int) -> dict:
    if dim % _DEEPKLOX_CONV_HEAD or dim <= 2 * _DEEPKLOX_CONV_HEAD:
        raise NotImplementedError(
            f"causal conv1d: deepklox needs dim to be a multiple of "
            f"{_DEEPKLOX_CONV_HEAD} above {2 * _DEEPKLOX_CONV_HEAD}, got {dim}"
        )
    return dict(
        num_q_heads=1,
        num_k_heads=1,
        num_v_heads=1,
        head_q_dim=_DEEPKLOX_CONV_HEAD,
        head_k_dim=_DEEPKLOX_CONV_HEAD,
        head_v_dim=dim - 2 * _DEEPKLOX_CONV_HEAD,
    )


def prepack_causal_conv1d_weight(weight: torch.Tensor) -> torch.Tensor:
    """Pack a conv weight for the deepklox conv kernels.

    Call once at weight-load time, when causal_conv1d_fn_xpu and
    causal_conv1d_update_xpu will run on deepklox (USE_DEEPKLOX=1), and pass
    the result as their weight_tap_major next to the original weight. The
    Xe3P kernels read the weight tap-major, [W, dim]; without it they
    transpose weight on every call. Pack again whenever weight changes.

    Args:
        weight: [dim, W] conv weight.

    Returns:
        [W, dim] (deepklox.prepack_causal_conv1d_weight).
    """
    return import_deepklox().prepack_causal_conv1d_weight(weight)


def maybe_prepack_causal_conv1d_weight(
    weight: torch.Tensor,
    *,
    plan: CausalConv1dKernelPlan,
) -> Optional[torch.Tensor]:
    """Return the packed weight selected by the plan, or None when unneeded."""
    if not plan.prepack_weights:
        return None
    return prepack_causal_conv1d_weight(weight)


def _check_deepklox_pad_slot(pad_slot_id: int) -> None:
    if pad_slot_id != -1:
        raise NotImplementedError(
            f"causal conv1d: deepklox skips only slot -1, got pad_slot_id={pad_slot_id}"
        )


def _causal_conv1d_fn_xpu_deepklox(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    conv_states: Optional[torch.Tensor] = None,
    query_start_loc: Optional[torch.Tensor] = None,
    cache_indices: Optional[torch.Tensor] = None,
    has_initial_state: Optional[torch.Tensor] = None,
    activation: Optional[str] = "silu",
    pad_slot_id: int = -1,
    weight_tap_major: Optional[torch.Tensor] = None,
    **kwargs,
):
    """Same contract as `_causal_conv1d_fn_xpu_legacy` (writes the result into
    `x` and returns it), for the packed varlen layout: `x` is [dim, tokens]
    and `query_start_loc` is required."""
    _ = kwargs
    if query_start_loc is None:
        raise NotImplementedError(
            "causal_conv1d_fn_xpu: deepklox supports only the packed varlen "
            "layout; pass query_start_loc"
        )
    _check_deepklox_pad_slot(pad_slot_id)
    dim = x.shape[0]
    # The Xe3P prefill kernel reads token-major x (channels stride 1) and
    # returns its result split by head.
    x_in = x if x.stride(0) == 1 else x.t().contiguous().t()
    q, k, v = import_deepklox().causal_conv1d_fn(
        x_in,
        weight,
        bias,
        activation,
        conv_states,
        cache_indices,
        has_initial_state,
        query_start_loc,
        apply_qkv_split=True,
        weight_tap_major=weight_tap_major,
        **_deepklox_conv_heads(dim),
    )
    x.copy_(torch.cat([q.flatten(1), k.flatten(1), v.flatten(1)], dim=1).t())
    return x


def _causal_conv1d_update_xpu_deepklox(
    x: torch.Tensor,
    conv_state: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    activation: Optional[str] = None,
    cache_seqlens: Optional[torch.Tensor] = None,
    conv_state_indices: Optional[torch.Tensor] = None,
    pad_slot_id: int = -1,
    weight_tap_major: Optional[torch.Tensor] = None,
):
    """Same contract as `_causal_conv1d_update_xpu_legacy` (writes the result
    into `x` and returns it). x is [batch, dim] or [batch, dim, seqlen]."""
    if cache_seqlens is not None:
        raise NotImplementedError(
            "causal_conv1d_update_xpu: cache_seqlens (circular conv state) is "
            "not supported by deepklox"
        )
    _check_deepklox_pad_slot(pad_slot_id)
    dim = x.shape[1]
    # deepklox takes [batch, dim] or token-major [batch, seqlen, dim].
    x_in = x.contiguous() if x.dim() == 2 else x.transpose(1, 2).contiguous()
    y = import_deepklox().causal_conv1d_update(
        x_in,
        conv_state,
        weight,
        bias,
        activation,
        conv_state_indices,
        weight_tap_major=weight_tap_major,
        **_deepklox_conv_heads(dim),
    )
    x.copy_(y if x.dim() == 2 else y.transpose(1, 2))
    return x


def causal_conv1d_fn_xpu(*args, **kwargs):
    """Prefill causal conv1d; see `_causal_conv1d_fn_xpu_legacy`. Native
    kernel by default, deepklox's with `use_deepklox_api()`."""
    impl = (
        _causal_conv1d_fn_xpu_deepklox
        if use_deepklox_api()
        else _causal_conv1d_fn_xpu_legacy
    )
    return impl(*args, **kwargs)


def causal_conv1d_update_xpu(*args, **kwargs):
    """Decode causal conv1d; see `_causal_conv1d_update_xpu_legacy`. Native
    kernel by default, deepklox's with `use_deepklox_api()`."""
    impl = (
        _causal_conv1d_update_xpu_deepklox
        if use_deepklox_api()
        else _causal_conv1d_update_xpu_legacy
    )
    return impl(*args, **kwargs)


def qwen4_short_conv_state(
    state: torch.Tensor,
    state_indices: torch.Tensor,
    x: torch.Tensor,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Qwen3.8-Flash-Next PLE decode short-conv state step.

    Returns ``conv_input = cat([state[state_indices], x.unsqueeze(-1)], dim=-1)`` and advances
    ``state[state_indices]`` in place to ``conv_input[:, :, 1:]``. Slot 0 is the CUDA-graph
    padding slot: it may repeat and is never written. Other slots must be unique.

    state: [slots, C, L] bfloat16 or float16 with 1 <= L <= 16, contiguous.
    state_indices: [N] int64.
    x: [N, C] with the same dtype as state.
    out: optional [N, C, L + 1] output; must not overlap state or x.
    """
    if out is None:
        out = torch.empty(
            (x.shape[0], x.shape[1], state.shape[2] + 1),
            dtype=x.dtype,
            device=state.device,
        )
    torch.ops.sgl_kernel.qwen4_short_conv_state(out, state, state_indices, x)
    return out


def qwen4_verify_conv(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    state: torch.Tensor,
    state_indices: torch.Tensor,
    valid: torch.Tensor,
    width: int,
    dilation: int,
    intermediate: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Qwen3.8-Flash-Next PLE short convolution for a target-verify step.

    Returns ``residual + silu(conv1d(cat([state[state_indices], x_r.T]), weight))`` per request,
    zeroed where ``valid`` is false. state is not modified.

    x, residual: [R * W, C] bfloat16, contiguous, with 1 <= W <= 32.
    weight: [C, 1, K] bfloat16 depthwise kernel with (K - 1) * dilation == L.
    state: [slots, C, L] bfloat16 or float32 (any strides).
    state_indices: [R] int32 or int64.
    valid: [R * W] bool.
    intermediate: optional [>=R, >=W, C, L] bfloat16 or float32 buffer; row [r, s] receives the
        conv window after step s (zero for invalid steps).
    """
    output = torch.empty_like(x)
    torch.ops.sgl_kernel.qwen4_verify_conv(
        output,
        intermediate,
        x,
        residual,
        weight,
        state,
        state_indices,
        valid,
        width,
        dilation,
    )
    return output
