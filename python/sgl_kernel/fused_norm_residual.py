from typing import Optional, Tuple

import torch


def fused_norm_residual(
    branch: torch.Tensor,
    stream: torch.Tensor,
    post_eps: float,
    pre_eps: float,
    post_norm_is_input_scale: bool = False,
    post_weight: Optional[torch.Tensor] = None,
    pre_weight: Optional[torch.Tensor] = None,
    alpha: Optional[torch.Tensor] = None,
    beta: Optional[torch.Tensor] = None,
    want_router: bool = False,
    pre_norm_bf16: bool = False,
    output: Optional[torch.Tensor] = None,
    new_stream_out: Optional[torch.Tensor] = None,
    router_out: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    r"""Fused post-norm, gated residual add and pre-norm.

    Computes, per row of the ``[M, H]`` inputs (fp32 arithmetic)::

        normed_branch = bf16(RMSNorm(branch; post_weight, post_eps))
        new_stream    = alpha * stream + beta * normed_branch
        output        = bf16(RMSNorm(new_stream; pre_weight, pre_eps))

    Parameters
    ----------
    branch: torch.Tensor
        bf16 ``[M, H]``, contiguous; ``H`` divisible by 8 and at most 32768.
    stream: torch.Tensor
        fp32 ``[M, H]``, contiguous.
    post_eps, pre_eps: float
        Epsilons of the post-norm and the pre-norm.
    post_norm_is_input_scale: bool
        Apply ``post_weight`` to the branch (rounded to bf16) before the post-norm
        instead of after it. Ignored when ``post_weight`` is None.
    post_weight: Optional[torch.Tensor]
        bf16 ``[H]``; None selects an unweighted post-norm.
    pre_weight, alpha, beta: torch.Tensor
        bf16 ``[H]`` pre-norm weight and fp32 ``[H]`` residual coefficients. They
        are optional in the upstream sglang signature but required by the XPU
        kernel; ``None`` raises ``ValueError``.
    want_router: bool
        Also return ``output`` widened to fp32 in ``router_out``.
    pre_norm_bf16: bool
        Round ``new_stream`` to bf16 for the pre-norm input.
    output, new_stream_out, router_out: Optional[torch.Tensor]
        Preallocated outputs (bf16 / fp32 / fp32, shape ``[M, H]``); allocated
        when None. They must not overlap each other or any input.

    Returns
    -------
    ``(output, new_stream, router_out)``; ``router_out`` is None unless
    ``want_router``.
    """
    if pre_weight is None or alpha is None or beta is None:
        raise ValueError(
            "fused_norm_residual: pre_weight, alpha and beta are required on XPU"
        )
    if output is None:
        output = torch.empty_like(branch)
    if new_stream_out is None:
        new_stream_out = torch.empty_like(stream)
    if want_router:
        if router_out is None:
            router_out = torch.empty_like(stream)
    else:
        router_out = None
    torch.ops.sgl_kernel.fused_norm_residual(
        branch,
        stream,
        pre_weight,
        alpha,
        beta,
        output,
        new_stream_out,
        float(post_eps),
        float(pre_eps),
        post_weight,
        post_norm_is_input_scale,
        pre_norm_bf16,
        router_out,
    )
    return output, new_stream_out, router_out
