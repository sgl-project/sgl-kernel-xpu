from typing import Optional, Tuple

import torch
from sgl_kernel.deepklox_flag import DEEPKLOX_API_ENV_VAR, use_deepklox_api
from sgl_kernel.deepklox_utils import import_deepklox

# Runtime flag (shared across all deepklox-ported kernel families, see
# sgl_kernel/deepklox_flag.py) that selects between sgl-kernel-xpu's own
# native mhc kernels (default) and applications.ai.gpu.deepklox's mhc
# kernels, called directly via `from deepklox import mhc_pre, mhc_post` --
# a real integration of deepklox's own compiled kernel (a single fused
# `_C.mhc_pre` launch, unlike sgl-kernel-xpu's own mhc_pre which composes
# hc_pre_gemm_sqr_sum + hc_pre_big_fuse), not a Python-level
# re-implementation on top of sgl-kernel-xpu's own kernels. `deepklox`
# must be installed for the deepklox path to work; existing callers are
# unaffected until they opt in.


def hc_split_sinkhorn(
    mixes: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    hc_mult: int = 4,
    sinkhorn_iters: int = 20,
    eps: float = 1e-6,
    pre: Optional[torch.Tensor] = None,
    post: Optional[torch.Tensor] = None,
    comb: Optional[torch.Tensor] = None,
):
    orig_shape = mixes.shape
    if mixes.dtype != torch.float32:
        raise TypeError(
            "hc_split_sinkhorn requires mixes to be float32, " f"got {mixes.dtype}"
        )
    if hc_mult <= 0:
        raise ValueError(f"hc_mult must be positive, got {hc_mult}")
    if hc_mult != 4:
        raise ValueError(
            "hc_split_sinkhorn currently supports only hc_mult=4 "
            "(kernel is specialized/unrolled for this value), "
            f"got hc_mult={hc_mult}"
        )
    if sinkhorn_iters != 20:
        raise ValueError(
            "hc_split_sinkhorn currently supports only sinkhorn_iters=20 "
            "(kernel is specialized/unrolled for this value), "
            f"got sinkhorn_iters={sinkhorn_iters}"
        )
    if mixes.ndim < 1:
        raise ValueError("mixes must have at least 1 dimension")

    col_size = (2 + hc_mult) * hc_mult
    if mixes.shape[-1] != col_size:
        raise ValueError(
            "Invalid mixes shape for hc_split_sinkhorn: "
            f"expected last dimension {col_size} for hc_mult={hc_mult}, "
            f"got {mixes.shape[-1]} (shape={tuple(mixes.shape)})"
        )
    if mixes.numel() % col_size != 0:
        raise ValueError(
            "mixes.numel() must be divisible by col_size in hc_split_sinkhorn: "
            f"numel={mixes.numel()}, col_size={col_size}"
        )

    T = mixes.numel() // col_size

    flat = mixes.view(T, col_size)
    hc_scale_c = hc_scale.to(device=mixes.device, dtype=torch.float32)
    hc_base_c = hc_base.to(device=mixes.device, dtype=torch.float32)

    pre_flat = (
        torch.empty((T, hc_mult), device=mixes.device, dtype=torch.float32)
        if pre is None
        else pre.to(device=mixes.device, dtype=torch.float32).view(T, hc_mult)
    )
    post_flat = (
        torch.empty((T, hc_mult), device=mixes.device, dtype=torch.float32)
        if post is None
        else post.to(device=mixes.device, dtype=torch.float32).view(T, hc_mult)
    )
    comb_flat = (
        torch.empty((T, hc_mult, hc_mult), device=mixes.device, dtype=torch.float32)
        if comb is None
        else comb.to(device=mixes.device, dtype=torch.float32).view(T, hc_mult, hc_mult)
    )

    torch.ops.sgl_kernel.hc_split_sinkhorn.default(
        flat,
        hc_scale_c,
        hc_base_c,
        pre_flat,
        post_flat,
        comb_flat,
        hc_mult,
        sinkhorn_iters,
        float(eps),
    )

    leading = orig_shape[:-1]
    return (
        pre_flat.view(*leading, hc_mult),
        post_flat.view(*leading, hc_mult),
        comb_flat.view(*leading, hc_mult, hc_mult),
    )


def hc_pre_big_fuse(
    gemm_out_mul: torch.Tensor,
    gemm_out_sqrsum: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    residual_flat: torch.Tensor,
    post_mix: torch.Tensor,
    comb_mix: torch.Tensor,
    layer_input: torch.Tensor,
    hc_mult: int = 4,
    sinkhorn_iters: int = 20,
    n_splits: int = 1,
    rms_eps: float = 1e-5,
    hc_pre_eps: float = 1e-6,
    hc_sinkhorn_eps: float = 1e-6,
    hc_post_mult_value: float = 2.0,
    norm_weight: Optional[torch.Tensor] = None,
    norm_eps: float = 1e-6,
):
    if hc_mult != 4:
        raise ValueError(
            f"hc_pre_big_fuse currently supports only hc_mult=4, got {hc_mult}"
        )
    if sinkhorn_iters != 20:
        raise ValueError(
            f"hc_pre_big_fuse currently supports only sinkhorn_iters=20, got {sinkhorn_iters}"
        )

    hc_scale_c = hc_scale.to(device=gemm_out_mul.device, dtype=torch.float32)
    hc_base_c = hc_base.to(device=gemm_out_mul.device, dtype=torch.float32)
    norm_weight_arg = (
        norm_weight.to(device=gemm_out_mul.device, dtype=torch.bfloat16)
        if norm_weight is not None
        else None
    )
    norm_eps_arg = float(norm_eps) if norm_weight is not None else None

    torch.ops.sgl_kernel.hc_pre_big_fuse.default(
        gemm_out_mul,
        gemm_out_sqrsum,
        hc_scale_c,
        hc_base_c,
        residual_flat,
        post_mix,
        comb_mix,
        layer_input,
        hc_mult,
        sinkhorn_iters,
        n_splits,
        float(rms_eps),
        float(hc_pre_eps),
        float(hc_sinkhorn_eps),
        float(hc_post_mult_value),
        norm_weight_arg,
        norm_eps_arg,
    )


def hc_post(
    x: torch.Tensor,
    residual: torch.Tensor,
    post_layer_mix: torch.Tensor,
    comb_res_mix: torch.Tensor,
) -> torch.Tensor:
    out = torch.empty_like(residual)
    torch.ops.sgl_kernel.hc_post.default(x, residual, post_layer_mix, comb_res_mix, out)
    return out


def hc_pre_gemm_sqr_sum(
    C: torch.Tensor,
    sqr_sum: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
) -> None:
    torch.ops.sgl_kernel.hc_pre_gemm_sqr_sum.default(C, sqr_sum, A, B)


def _mhc_pre_n_splits_pre(num_tokens: int) -> int:
    return 32 if num_tokens <= 2048 else 1


def _mhc_pre_legacy(
    residual: torch.Tensor,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    rms_eps: float = 1e-6,
    hc_pre_eps: float = 1e-6,
    hc_sinkhorn_eps: float = 1e-6,
    hc_post_mult_value: float = 2.0,
    sinkhorn_repeat: int = 20,
    n_splits: Optional[int] = None,
    n_splits_pre: Optional[int] = None,
    norm_weight: Optional[torch.Tensor] = None,
    norm_eps: float = 1e-6,
):
    if residual.dim() != 3:
        raise ValueError(
            f"residual must be [T, hc_mult, D] (3 dimensions), got {residual.dim()} "
            f"(shape={tuple(residual.shape)})"
        )
    num_tokens = residual.size(0)
    hc_mult = residual.size(1)
    hidden_size = residual.size(2)
    if hc_mult != 4:
        raise ValueError(f"mhc_pre currently supports only hc_mult=4, got {hc_mult}")
    hc_hidden = hc_mult * hidden_size
    hc_mult3 = (2 + hc_mult) * hc_mult

    if fn.size(0) != hc_mult3 or fn.size(1) != hc_hidden:
        raise ValueError(f"fn must be [{hc_mult3}, {hc_hidden}], got {tuple(fn.shape)}")

    if n_splits is not None and n_splits != 1:
        raise ValueError(f"mhc_pre requires n_splits==1, got {n_splits}")
    if n_splits_pre is None:
        n_splits_pre = _mhc_pre_n_splits_pre(num_tokens)

    device = residual.device

    A = residual.reshape(num_tokens, hc_hidden)

    gemm_out_mul = torch.empty(
        n_splits_pre, num_tokens, hc_mult3, dtype=torch.float32, device=device
    )
    gemm_out_sqrsum = torch.empty(
        n_splits_pre, num_tokens, dtype=torch.float32, device=device
    )
    hc_pre_gemm_sqr_sum(gemm_out_mul, gemm_out_sqrsum, A, fn)

    post_mix = torch.empty(num_tokens, hc_mult, dtype=torch.float32, device=device)
    comb_mix = torch.empty(
        num_tokens, hc_mult, hc_mult, dtype=torch.float32, device=device
    )
    layer_input = torch.empty(
        num_tokens, hidden_size, dtype=torch.bfloat16, device=device
    )

    hc_pre_big_fuse(
        gemm_out_mul,
        gemm_out_sqrsum,
        hc_scale,
        hc_base,
        residual,
        post_mix,
        comb_mix,
        layer_input,
        hc_mult=hc_mult,
        sinkhorn_iters=sinkhorn_repeat,
        n_splits=n_splits_pre,
        rms_eps=rms_eps,
        hc_pre_eps=hc_pre_eps,
        hc_sinkhorn_eps=hc_sinkhorn_eps,
        hc_post_mult_value=hc_post_mult_value,
        norm_weight=norm_weight,
        norm_eps=norm_eps,
    )

    return post_mix, comb_mix, layer_input


# ---------------------------------------------------------------------------
# API integration with applications.ai.gpu.deepklox (gated behind
# `use_deepklox_api()`, see the flag defined above). Calls deepklox's own
# compiled `deepklox` package directly.
# ---------------------------------------------------------------------------


def _import_deepklox_mhc():
    try:
        from deepklox import mhc_post, mhc_pre
    except ImportError as e:
        raise ImportError(
            f"{DEEPKLOX_API_ENV_VAR} is enabled but the `deepklox` package "
            "(applications.ai.gpu.deepklox) is not installed. Install it, or "
            "disable the deepklox mhc API."
        ) from e
    return mhc_pre, mhc_post


def _mhc_post_legacy(
    x: torch.Tensor,
    residual: torch.Tensor,
    post_layer_mix: torch.Tensor,
    comb_res_mix: torch.Tensor,
) -> torch.Tensor:
    return hc_post(x, residual, post_layer_mix, comb_res_mix)


def _mhc_post_deepklox(
    x: torch.Tensor,
    residual: torch.Tensor,
    post_layer_mix: torch.Tensor,
    comb_res_mix: torch.Tensor,
) -> torch.Tensor:
    """Same signature as `_mhc_post_legacy`; calls
    applications.ai.gpu.deepklox's own mhc_post directly."""
    _, deepklox_mhc_post = _import_deepklox_mhc()
    return deepklox_mhc_post(x, residual, post_layer_mix, comb_res_mix)


def _mhc_pre_deepklox(
    residual: torch.Tensor,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    rms_eps: float = 1e-6,
    hc_pre_eps: float = 1e-6,
    hc_sinkhorn_eps: float = 1e-6,
    hc_post_mult_value: float = 2.0,
    sinkhorn_repeat: int = 20,
    n_splits: Optional[int] = None,
    n_splits_pre: Optional[int] = None,
    norm_weight: Optional[torch.Tensor] = None,
    norm_eps: float = 1e-6,
):
    """Same signature as `_mhc_pre_legacy`; calls
    applications.ai.gpu.deepklox's own mhc_pre directly (a single
    fused kernel launch, unlike sgl-kernel-xpu's own mhc_pre which composes
    hc_pre_gemm_sqr_sum + hc_pre_big_fuse).

    The fused RMSNorm (`norm_weight`/`norm_eps`) is forwarded to deepklox;
    like legacy, `norm_weight` is moved to bf16 on the residual's device,
    which is what deepklox's kernel requires. `n_splits`/`n_splits_pre` are
    accepted only so callers passing the default/no-op values don't hit a
    bare `TypeError` -- deepklox has no split control, so non-default values
    raise NotImplementedError instead of being silently dropped.
    """
    if n_splits is not None and n_splits != 1:
        raise NotImplementedError(
            "mhc_pre: n_splits is not supported by deepklox's mhc_pre"
        )
    if n_splits_pre is not None:
        raise NotImplementedError(
            "mhc_pre: n_splits_pre is not supported by deepklox's mhc_pre"
        )
    if norm_weight is not None:
        norm_weight = norm_weight.to(device=residual.device, dtype=torch.bfloat16)
    deepklox_mhc_pre, _ = _import_deepklox_mhc()
    post_mix, comb_mix, layer_input = deepklox_mhc_pre(
        residual,
        fn,
        hc_scale,
        hc_base,
        rms_eps,
        hc_pre_eps,
        hc_sinkhorn_eps,
        hc_post_mult_value,
        sinkhorn_repeat,
        norm_weight=norm_weight,
        norm_eps=(
            1e-6 if norm_eps is None else norm_eps
        ),  # callers pass None without a norm
    )
    # deepklox's own mhc_pre (csrc/mhc/mhc_pre.cpp) returns post_mix reshaped
    # to (*outer_shape, hc_mult, 1) -- a trailing singleton dim that
    # sgl-kernel-xpu's own _mhc_pre_legacy does not have (its post_mix is
    # (*outer_shape, hc_mult)). Squeeze it here so the public mhc_pre()
    # dispatcher presents one consistent return shape regardless of which
    # path (legacy/deepklox) is active -- callers shouldn't see the shape
    # change depending on USE_DEEPKLOX. comb_mix/layer_input already match
    # legacy's shapes as-is, no adjustment needed for those.
    return post_mix.squeeze(-1), comb_mix, layer_input


def mhc_pre(*args, **kwargs):
    """Dispatches to the deepklox-ported or legacy sgl-kernel-xpu mhc_pre
    implementation depending on `use_deepklox_api()`. Both take the same
    parameters; on the deepklox path non-default `n_splits` / `n_splits_pre`
    raise NotImplementedError (deepklox has no split control)."""
    impl = _mhc_pre_deepklox if use_deepklox_api() else _mhc_pre_legacy
    return impl(*args, **kwargs)


def mhc_post(*args, **kwargs):
    """Dispatches to the deepklox-ported or legacy sgl-kernel-xpu mhc_post
    implementation depending on `use_deepklox_api()`. Both take the same
    parameters `(x, residual, post_layer_mix, comb_res_mix)`."""
    impl = _mhc_post_deepklox if use_deepklox_api() else _mhc_post_legacy
    return impl(*args, **kwargs)


# ---------------------------------------------------------------------------
# fused_hc_head and mhc_fused_post_pre: native ops with a deepklox backend
# behind the same flag. The native schemas (torch_extension_sycl.cc) are the
# API; the deepklox path adapts its own argument names and output shapes.
# ---------------------------------------------------------------------------


def _fused_hc_head_legacy(
    x: torch.Tensor,
    hc_fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    norm_eps: float,
    hc_eps: float,
) -> torch.Tensor:
    return torch.ops.sgl_kernel.fused_hc_head.default(
        x, hc_fn, hc_scale, hc_base, norm_eps, hc_eps
    )


def _fused_hc_head_deepklox(
    x: torch.Tensor,
    hc_fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    norm_eps: float,
    hc_eps: float,
) -> torch.Tensor:
    """Same signature and result as `_fused_hc_head_legacy`; deepklox's
    hc_head_fused writes into a caller-provided output."""
    if x.dtype != torch.bfloat16:
        raise NotImplementedError(
            f"fused_hc_head: deepklox supports bfloat16 only, got {x.dtype}"
        )
    out = torch.empty(x.shape[0], x.shape[2], dtype=x.dtype, device=x.device)
    import_deepklox().hc_head_fused(
        x, hc_fn, hc_scale, hc_base, out, rms_eps=norm_eps, hc_eps=hc_eps
    )
    return out


def fused_hc_head(*args, **kwargs):
    """DeepSeek V4 mHC head: collapse the [T, hc_mult, hidden] residual
    streams into [T, hidden]. Native kernel by default, deepklox's
    hc_head_fused with `use_deepklox_api()`."""
    impl = _fused_hc_head_deepklox if use_deepklox_api() else _fused_hc_head_legacy
    return impl(*args, **kwargs)


def _mhc_fused_post_pre_legacy(
    x: torch.Tensor,
    residual: torch.Tensor,
    post_layer_mix: torch.Tensor,
    comb_res_mix: torch.Tensor,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    rms_eps: float = 1e-6,
    hc_pre_eps: float = 1e-6,
    hc_sinkhorn_eps: float = 1e-6,
    hc_post_mult_value: float = 2.0,
    sinkhorn_repeat: int = 20,
    n_splits: int = 0,
    norm_weight: Optional[torch.Tensor] = None,
    norm_eps: Optional[float] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return torch.ops.sgl_kernel.mhc_fused_post_pre.default(
        x,
        residual,
        post_layer_mix,
        comb_res_mix,
        fn,
        hc_scale,
        hc_base,
        rms_eps,
        hc_pre_eps,
        hc_sinkhorn_eps,
        hc_post_mult_value,
        sinkhorn_repeat,
        n_splits,
        norm_weight,
        norm_eps,
    )


def _mhc_fused_post_pre_deepklox(
    x: torch.Tensor,
    residual: torch.Tensor,
    post_layer_mix: torch.Tensor,
    comb_res_mix: torch.Tensor,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    rms_eps: float = 1e-6,
    hc_pre_eps: float = 1e-6,
    hc_sinkhorn_eps: float = 1e-6,
    hc_post_mult_value: float = 2.0,
    sinkhorn_repeat: int = 20,
    n_splits: int = 0,
    norm_weight: Optional[torch.Tensor] = None,
    norm_eps: Optional[float] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Same signature and result shapes as `_mhc_fused_post_pre_legacy`.
    deepklox has no split control, so a non-zero `n_splits` raises."""
    if n_splits:
        raise NotImplementedError(
            "mhc_fused_post_pre: n_splits is not supported by deepklox"
        )
    if norm_weight is not None:
        norm_weight = norm_weight.to(device=residual.device, dtype=torch.bfloat16)
    (
        residual_cur,
        post_mix,
        comb_mix,
        layer_input,
    ) = import_deepklox().mhc_fused_post_pre(
        x,
        residual,
        post_layer_mix,
        comb_res_mix,
        fn,
        hc_scale,
        hc_base,
        rms_eps,
        hc_pre_eps,
        hc_sinkhorn_eps,
        hc_post_mult_value,
        sinkhorn_repeat,
        norm_weight=norm_weight,
        norm_eps=1e-6 if norm_eps is None else norm_eps,
    )
    return residual_cur, post_mix, comb_mix, layer_input


def mhc_fused_post_pre(*args, **kwargs):
    """DeepSeek V4 mHC post of one sublayer fused with the next sublayer's
    pre. Native kernel by default, deepklox's with `use_deepklox_api()`."""
    impl = (
        _mhc_fused_post_pre_deepklox
        if use_deepklox_api()
        else _mhc_fused_post_pre_legacy
    )
    return impl(*args, **kwargs)


# ---------------------------------------------------------------------------
# DeepSeek V4.1 delayed mHC. sgl-kernel-xpu has no native kernel for these
# ops, so they follow deepklox's API and always run deepklox's kernels.
# ---------------------------------------------------------------------------


def mhc_pre_delayed(
    residual: torch.Tensor,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    rms_eps: float,
    hc_pre_eps: float,
    hc_sinkhorn_eps: float,
    hc_post_mult_value: float,
    sinkhorn_repeat: int,
    pre_mix: Optional[torch.Tensor] = None,
    norm_weight: Optional[torch.Tensor] = None,
    norm_eps: float = 1e-06,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run the mHC pre block for DeepSeek V4.1 delayed mHC.

    See ``deepklox.mhc_pre_delayed`` for the full contract.
    """
    return import_deepklox().mhc_pre_delayed(
        residual=residual,
        fn=fn,
        hc_scale=hc_scale,
        hc_base=hc_base,
        rms_eps=rms_eps,
        hc_pre_eps=hc_pre_eps,
        hc_sinkhorn_eps=hc_sinkhorn_eps,
        hc_post_mult_value=hc_post_mult_value,
        sinkhorn_repeat=sinkhorn_repeat,
        pre_mix=pre_mix,
        norm_weight=norm_weight,
        norm_eps=norm_eps,
    )


def mhc_fused_post_pre_delayed(
    x: torch.Tensor,
    residual: torch.Tensor,
    post_layer_mix: torch.Tensor,
    comb_res_mix: torch.Tensor,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    rms_eps: float,
    hc_pre_eps: float,
    hc_sinkhorn_eps: float,
    hc_post_mult_value: float,
    sinkhorn_repeat: int,
    pre_mix: Optional[torch.Tensor] = None,
    norm_weight: Optional[torch.Tensor] = None,
    norm_eps: float = 1e-06,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run mHC post followed by the next delayed mHC pre.

    See ``deepklox.mhc_fused_post_pre_delayed`` for the full contract.
    """
    return import_deepklox().mhc_fused_post_pre_delayed(
        x=x,
        residual=residual,
        post_layer_mix=post_layer_mix,
        comb_res_mix=comb_res_mix,
        fn=fn,
        hc_scale=hc_scale,
        hc_base=hc_base,
        rms_eps=rms_eps,
        hc_pre_eps=hc_pre_eps,
        hc_sinkhorn_eps=hc_sinkhorn_eps,
        hc_post_mult_value=hc_post_mult_value,
        sinkhorn_repeat=sinkhorn_repeat,
        pre_mix=pre_mix,
        norm_weight=norm_weight,
        norm_eps=norm_eps,
    )
