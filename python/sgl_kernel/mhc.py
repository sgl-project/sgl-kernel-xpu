from typing import Optional, Tuple

import torch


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


def mhc_pre(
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


def mhc_post(
    x: torch.Tensor,
    residual: torch.Tensor,
    post_layer_mix: torch.Tensor,
    comb_res_mix: torch.Tensor,
) -> torch.Tensor:
    """DeepSeek V4 mHC post: ``comb_res_mix^T @ residual + post_layer_mix * x``."""
    return hc_post(x, residual, post_layer_mix, comb_res_mix)


# ---------------------------------------------------------------------------
# DeepSeek V4.1 delayed mHC. The layer input collapses the residual streams with
# the pre-mix carried from the previous sublayer instead of this block's own.
# ---------------------------------------------------------------------------

_HC_MULT = 4


def _mhc_mixes_torch(
    residual: torch.Tensor,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    rms_eps: float,
    hc_pre_eps: float,
    hc_sinkhorn_eps: float,
    hc_post_mult_value: float,
    sinkhorn_repeat: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(post_mix [T, hc, 1], comb_mix [T, hc, hc], pre_mix [T, hc])`` in fp32."""
    hc = _HC_MULT
    num_tokens, _, hidden_size = residual.shape
    x = residual.reshape(num_tokens, hc * hidden_size).float()
    mixes = torch.matmul(x, fn.float().t())
    sqrsum = x.square().sum(dim=-1, keepdim=True)
    mixes = mixes * torch.rsqrt(sqrsum / (hc * hidden_size) + rms_eps)

    pre_mix = torch.sigmoid(mixes[:, :hc] * hc_scale[0] + hc_base[:hc]) + hc_pre_eps
    post_mix = (
        torch.sigmoid(mixes[:, hc : 2 * hc] * hc_scale[1] + hc_base[hc : 2 * hc])
        * hc_post_mult_value
    )
    comb_logits = mixes[:, 2 * hc :].view(num_tokens, hc, hc) * hc_scale[2] + hc_base[
        2 * hc :
    ].view(1, hc, hc)
    comb_mix = torch.softmax(comb_logits, dim=-1) + hc_sinkhorn_eps
    comb_mix = comb_mix / (comb_mix.sum(dim=-2, keepdim=True) + hc_sinkhorn_eps)
    for _ in range(int(sinkhorn_repeat) - 1):
        comb_mix = comb_mix / (comb_mix.sum(dim=-1, keepdim=True) + hc_sinkhorn_eps)
        comb_mix = comb_mix / (comb_mix.sum(dim=-2, keepdim=True) + hc_sinkhorn_eps)
    return post_mix.view(num_tokens, hc, 1), comb_mix, pre_mix


def _mhc_delayed_collapse_torch(
    residual: torch.Tensor,
    pre_mix: Optional[torch.Tensor],
    norm_weight: Optional[torch.Tensor],
    norm_eps: float,
) -> torch.Tensor:
    """Layer input from the carried ``pre_mix``, or residual stream 0 without one
    (model entry); optionally RMS-normed. Returns bf16 ``[T, hidden]``."""
    x = residual.float()
    if pre_mix is None:
        layer_input = x[:, 0].to(torch.bfloat16)
    else:
        layer_input = torch.sum(pre_mix.float().unsqueeze(-1) * x, dim=1).to(
            torch.bfloat16
        )
    if norm_weight is not None:
        xf = layer_input.float()
        inv_rms = torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + norm_eps)
        layer_input = (xf * inv_rms * norm_weight.float()).to(torch.bfloat16)
    return layer_input


def _check_delayed_args(residual: torch.Tensor, pre_mix: Optional[torch.Tensor]):
    if residual.dim() != 3 or residual.shape[1] != _HC_MULT:
        raise ValueError(
            f"residual must be [T, {_HC_MULT}, D], got {tuple(residual.shape)}"
        )
    if pre_mix is not None and tuple(pre_mix.shape) != tuple(residual.shape[:2]):
        raise ValueError(
            f"pre_mix must be {tuple(residual.shape[:2])}, got {tuple(pre_mix.shape)}"
        )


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

    Returns ``(post_mix [T, hc, 1], comb_mix [T, hc, hc], layer_input [T, D],
    next_pre_mix [T, hc])``. ``layer_input`` collapses the streams with the fp32
    ``pre_mix`` ``[T, hc]`` carried from the previous sublayer, or selects
    residual stream 0 when ``pre_mix`` is None (model entry). ``next_pre_mix`` is
    this block's own pre-mix.
    """
    # TODO(deepklox): torch reference implementation; will be implemented with
    # DeepKlox mhc_pre_delayed (one fused kernel).
    _check_delayed_args(residual, pre_mix)
    post_mix, comb_mix, next_pre_mix = _mhc_mixes_torch(
        residual,
        fn,
        hc_scale,
        hc_base,
        rms_eps,
        hc_pre_eps,
        hc_sinkhorn_eps,
        hc_post_mult_value,
        sinkhorn_repeat,
    )
    layer_input = _mhc_delayed_collapse_torch(residual, pre_mix, norm_weight, norm_eps)
    return post_mix, comb_mix, layer_input, next_pre_mix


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

    Returns ``(residual, post_mix, comb_mix, layer_input, next_pre_mix)``;
    ``pre_mix`` follows :func:`mhc_pre_delayed`. The mixes are computed from the
    fp32 post residual and ``layer_input`` from the returned bf16 one.
    """
    # TODO(deepklox): torch reference implementation; will be implemented with
    # DeepKlox mhc_fused_post_pre_delayed (one fused kernel).
    _check_delayed_args(residual, pre_mix)
    post_residual = (
        torch.einsum("...ij,...ih->...jh", comb_res_mix.float(), residual.float())
        + post_layer_mix.float().view(*residual.shape[:2], 1) * x.unsqueeze(-2).float()
    )
    residual_cur = post_residual.to(torch.bfloat16)
    post_mix, comb_mix, next_pre_mix = _mhc_mixes_torch(
        post_residual,
        fn,
        hc_scale,
        hc_base,
        rms_eps,
        hc_pre_eps,
        hc_sinkhorn_eps,
        hc_post_mult_value,
        sinkhorn_repeat,
    )
    layer_input = _mhc_delayed_collapse_torch(
        residual_cur, pre_mix, norm_weight, norm_eps
    )
    return residual_cur, post_mix, comb_mix, layer_input, next_pre_mix
