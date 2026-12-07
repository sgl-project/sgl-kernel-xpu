import sys

import pytest
import torch
from sgl_kernel import moe_finalize_with_rmsnorm

# moe_finalize_with_rmsnorm: gather + weight-first per-row RMSNorm + weighted
# sum, for the Muse-Spark-Open configuration (BF16, hidden 4096, FP32 weights).

B = torch.bfloat16
HIDDEN = 4096


def _rmsnorm_finalize_reference(gemm2, weights, mapping, norm_weight, eps):
    """Float64 reference with the kernel's skip and permutation semantics: a
    slot with a negative index contributes nothing, even if its row is NaN.
    Returns the correctly rounded result and the float64 value it rounds from,
    plus a bound on the error of an FP32 evaluation of the same expression."""
    tokens, topk = weights.shape
    indices = mapping.view(tokens, topk)
    w = norm_weight.double()
    exact = torch.empty(tokens, gemm2.shape[1], dtype=torch.float64)
    bound = torch.empty(tokens, gemm2.shape[1], dtype=torch.float64)
    for start in range(0, tokens, 256):
        idx = indices[start : start + 256]
        valid = idx >= 0
        rows = gemm2[idx.clamp_min(0)].double() * w
        normalized = rows * torch.rsqrt(rows.square().mean(-1, keepdim=True) + eps)
        routing = torch.where(valid, weights[start : start + 256].double(), 0)
        # Select rather than mask by a zero weight: a skipped slot's row may be NaN.
        terms = torch.where(valid.unsqueeze(-1), normalized * routing.unsqueeze(-1), 0)
        exact[start : start + 256] = terms.sum(1)
        bound[start : start + 256] = terms.abs().sum(1)
    return exact.to(gemm2.dtype), exact, bound * FP32_ERROR_BOUND


# Bound on the FP32 evaluation error relative to the sum of the absolute terms
# (products, the RMS reduction over 4096 elements, rsqrt and the top-k
# accumulation). The worst excess measured over up to 32768 tokens is
# 2.7 * 2**-24; the bound is 8 * 2**-24.
FP32_ERROR_BOUND = 2.0**-21


def _check_rmsnorm_finalize(actual, reference):
    """Tolerance: |actual - float64 result| <= half an output ulp + the FP32
    error bound. Away from cancellation the bound is far below an ulp, so this
    allows only a 1-ulp flip where the exact value lies next to a rounding
    boundary; where a sum cancels to far below its terms the bound dominates.
    Flips from the correctly rounded value must be rare."""
    expected, exact, bound = reference
    assert torch.isfinite(actual).all()
    inf = torch.tensor(float("inf"), dtype=actual.dtype)
    up = torch.nextafter(actual, inf).double() - actual.double()
    down = actual.double() - torch.nextafter(actual, -inf).double()
    half_ulp = torch.maximum(up.abs(), down.abs()) / 2
    error = (actual.double() - exact).abs()
    assert (
        error <= half_ulp + bound
    ).all(), f"max excess {(error - half_ulp - bound).max().item():.8g}"
    # A flip needs the exact value within the FP32 error of a boundary: its
    # probability scales with 2**-23 / eps(dtype). Measured 6e-5 for BF16.
    flip_fraction = 16 * 2.0**-23 / torch.finfo(actual.dtype).eps
    changed = (actual != expected).sum().item()
    assert changed <= max(
        4, actual.numel() * flip_fraction
    ), f"{changed}/{actual.numel()} elements differ from the correctly rounded value"


def _rmsnorm_finalize(x, weights, mapping, gain, output, eps=1e-8):
    moe_finalize_with_rmsnorm(
        gemm2_output=x,
        expert_weights=weights,
        expanded_idx_to_permuted_idx=mapping,
        rms_norm_weight=gain,
        output=output,
        topk=weights.shape[1],
        hidden_dim=output.shape[1],
        eps=eps,
        weight_first=True,
    )


def _finalize_operands(seed, tokens, topk, rows, skip=0.0, stride=HIDDEN):
    generator = torch.Generator().manual_seed(seed)
    x = torch.randn(rows, stride, generator=generator).to(B)
    weights = torch.rand(tokens, topk, generator=generator)
    mapping = torch.randperm(rows, generator=generator)[: tokens * topk].to(torch.int32)
    mapping[torch.rand(tokens * topk, generator=generator) < skip] = -1
    norm_weight = (1 + torch.randn(HIDDEN, generator=generator) * 0.2).to(B)
    return x, weights, mapping, norm_weight


def _run_and_check_finalize(x, weights, mapping, gain, eps=1e-8):
    tokens = weights.shape[0]
    reference = _rmsnorm_finalize_reference(x[:, :HIDDEN], weights, mapping, gain, eps)
    output = torch.full((tokens, HIDDEN), float("nan"), dtype=B, device="xpu")
    _rmsnorm_finalize(
        x.xpu()[:, :HIDDEN], weights.xpu(), mapping.xpu(), gain.xpu(), output, eps
    )
    _check_rmsnorm_finalize(output.cpu(), reference)
    return output


@pytest.mark.parametrize(
    "tokens,topk,extra,skip",
    [
        (1, 8, 0, 0.0),
        (8, 8, 3, 0.25),  # decode
        (32, 8, 0, 0.125),  # largest few-token (latency-bound) grid
        (33, 8, 0, 0.125),  # smallest bandwidth-bound grid
        (2048, 8, 0, 0.0),  # prefill
        (8192, 8, 0, 0.0),
        (8, 3, 0, 0.0),  # top-k other than 8
        (8, 10, 0, 0.25),
        (40, 5, 2, 0.25),
    ],
)
def test_moe_finalize_with_rmsnorm_shapes(tokens, topk, extra, skip):
    x, weights, mapping, gain = _finalize_operands(
        7, tokens, topk, tokens * topk + extra, skip
    )
    _run_and_check_finalize(x, weights, mapping, gain)


def test_moe_finalize_with_rmsnorm_cancellation():
    """Cancelling row pairs leave sums far below their terms, where the result
    is only as good as the FP32 evaluation, which the check's bound covers."""
    generator = torch.Generator().manual_seed(23)
    x = torch.randn(64, HIDDEN, generator=generator).to(B)
    x[1::2] = -x[::2] + torch.randn(32, HIDDEN, generator=generator).to(B) * 0.01
    weights = torch.full((8, 8), 0.125)
    mapping = torch.randperm(64, generator=generator).to(torch.int32)
    gain = (1 + torch.randn(HIDDEN, generator=generator) * 0.2).to(B)
    reference = _rmsnorm_finalize_reference(x, weights, mapping, gain, 1e-8)
    output = torch.empty((8, HIDDEN), dtype=B, device="xpu")
    _rmsnorm_finalize(x.xpu(), weights.xpu(), mapping.xpu(), gain.xpu(), output)
    _check_rmsnorm_finalize(output.cpu(), reference)


def test_moe_finalize_with_rmsnorm_padded_input_strided_output():
    """The GEMM output may be wider than hidden and the output a row-strided view."""
    tokens, topk, padded = 8, 8, 4224
    x, weights, mapping, gain = _finalize_operands(
        11, tokens, topk, tokens * topk, 0.125, stride=padded
    )
    device_x = x.xpu()
    device_x[:, HIDDEN:] = float("inf")  # padding must never enter the RMS
    reference = _rmsnorm_finalize_reference(x[:, :HIDDEN], weights, mapping, gain, 1e-8)
    storage = torch.full((tokens, HIDDEN + 128), -7.0, dtype=B, device="xpu")
    _rmsnorm_finalize(
        device_x[:, :HIDDEN],
        weights.xpu(),
        mapping.xpu(),
        gain.xpu(),
        storage[:, :HIDDEN],
    )
    _check_rmsnorm_finalize(storage[:, :HIDDEN].cpu(), reference)
    assert (storage[:, HIDDEN:].cpu() == -7.0).all(), "wrote past the output row"


def test_moe_finalize_with_rmsnorm_empty_inputs():
    gain = torch.ones(HIDDEN, dtype=B, device="xpu")
    # No tokens.
    output = torch.empty((0, HIDDEN), dtype=B, device="xpu")
    _rmsnorm_finalize(
        torch.empty((0, HIDDEN), dtype=B, device="xpu"),
        torch.empty((0, 8), device="xpu"),
        torch.empty(0, dtype=torch.int32, device="xpu"),
        gain,
        output,
    )
    # A rank whose experts got no hits has no GEMM output rows at all.
    output = torch.full((8, HIDDEN), float("nan"), dtype=B, device="xpu")
    _rmsnorm_finalize(
        torch.empty((0, HIDDEN), dtype=B, device="xpu"),
        torch.rand(8, 8, device="xpu"),
        torch.full((64,), -1, dtype=torch.int32, device="xpu"),
        gain,
        output,
    )
    assert (output.cpu() == 0).all()


def test_moe_finalize_with_rmsnorm_row_offsets_beyond_int32():
    tokens, topk = 8, 8
    first = 2**31 // HIDDEN + 5
    device_x = torch.empty((first + tokens * topk, HIDDEN), dtype=B, device="xpu")
    x, weights, mapping, gain = _finalize_operands(5, tokens, topk, tokens * topk)
    device_x[first:] = x.xpu()
    reference = _rmsnorm_finalize_reference(x, weights, mapping, gain, 1e-8)
    output = torch.empty((tokens, HIDDEN), dtype=B, device="xpu")
    _rmsnorm_finalize(
        device_x, weights.xpu(), (mapping + first).xpu(), gain.xpu(), output
    )
    _check_rmsnorm_finalize(output.cpu(), reference)


def _finalize_args():
    tokens, topk = 2, 8
    return dict(
        gemm2_output=torch.randn(tokens * topk, HIDDEN, device="xpu").bfloat16(),
        expert_weights=torch.rand(tokens, topk, device="xpu"),
        expanded_idx_to_permuted_idx=torch.arange(
            tokens * topk, dtype=torch.int32, device="xpu"
        ),
        rms_norm_weight=torch.ones(HIDDEN, dtype=B, device="xpu"),
        output=torch.empty(tokens, HIDDEN, dtype=B, device="xpu"),
        topk=topk,
        hidden_dim=HIDDEN,
        eps=1e-8,
        weight_first=True,
    )


@pytest.mark.parametrize(
    "mutate,message",
    [
        (lambda a: a.update(weight_first=False), "weight_first=True only"),
        (lambda a: a.update(hidden_dim=2048), "hidden_dim 4096 only"),
        (
            lambda a: a.update(gemm2_output=a["gemm2_output"].half()),
            "gemm2_output must be bfloat16",
        ),
        (lambda a: a.update(output=a["output"].half()), "output must match"),
        (
            lambda a: a.update(rms_norm_weight=a["rms_norm_weight"].half()),
            "rms_norm_weight must match",
        ),
        (
            lambda a: a.update(
                expanded_idx_to_permuted_idx=a["expanded_idx_to_permuted_idx"].long()
            ),
            "must be int32",
        ),
        (
            lambda a: a.update(expert_weights=a["expert_weights"].bfloat16()),
            "expert_weights must be float32",
        ),
        (
            lambda a: a.update(expert_weights=a["expert_weights"].t().contiguous().t()),
            "expert_weights must be contiguous",
        ),
        (
            lambda a: a.update(expert_weights=a["expert_weights"][:1]),
            "tokens \\* topk",
        ),
        (
            lambda a: a.update(
                gemm2_output=a["gemm2_output"]
                .flatten()[4 : 4 + 15 * HIDDEN]
                .view(15, HIDDEN)
            ),
            "16-byte aligned",
        ),
        (
            lambda a: a.update(gemm2_output=a["gemm2_output"].t().contiguous().t()),
            "contiguous rows",
        ),
        (lambda a: a.update(gemm2_output=a["gemm2_output"].cpu()), "XPU tensor"),
        (lambda a: a.update(topk=0), "topk must be positive"),
    ],
)
def test_moe_finalize_with_rmsnorm_rejects_invalid_inputs(mutate, message):
    args = _finalize_args()
    mutate(args)
    with pytest.raises(RuntimeError, match=message):
        moe_finalize_with_rmsnorm(**args)


def _routed_rows(n, distribution, generator):
    """Expert output rows drawn from `distribution`."""
    shape = (n, HIDDEN)
    if distribution == "normal":
        x = torch.randn(shape, generator=generator)
    elif distribution == "near-zero":  # mean square far below eps
        x = torch.randn(shape, generator=generator) * 1e-6
    elif distribution == "eps-scale":  # mean square ~ eps
        x = torch.randn(shape, generator=generator) * 1e-4
    elif distribution == "huge":  # sum of squares near the FP32 maximum
        x = torch.randn(shape, generator=generator) * 2.0**55
    else:
        raise ValueError(distribution)
    return x.to(B)


def _routed_operands(tokens, seed, distribution="normal", ep_rank=None):
    """Top-8 of 256 experts with expert blocks padded to 4 rows. The padding
    is never written (NaN), as in a torch.empty GEMM output. With `ep_rank`
    set, the rank owns experts [64 * ep_rank, 64 * ep_rank + 64) of an EP4
    group: slots routed elsewhere map to -1 and have no GEMM output row, and
    the first two tokens are routed to non-local experts only."""
    topk, experts, alignment, local_experts = 8, 256, 4, 64
    generator = torch.Generator().manual_seed(seed)
    scores = torch.rand(tokens, experts, generator=generator)
    flat = scores.topk(topk, dim=-1).indices
    if ep_rank is None:
        local = torch.ones(tokens * topk, dtype=torch.bool)
        flat = flat.flatten()
    else:
        flat[:2] = (
            ep_rank + 1 + torch.arange(topk) % 3
        ) % 4 * local_experts + torch.arange(topk) * 5
        flat = flat.flatten()
        local = flat // local_experts == ep_rank
    local_ids = flat[local]
    counts = torch.bincount(local_ids, minlength=experts)
    padded = (counts + alignment - 1) // alignment * alignment
    starts = torch.cumsum(padded, 0) - padded
    order = torch.argsort(local_ids, stable=True)
    sorted_ids = local_ids[order]
    rank = torch.arange(order.numel()) - (torch.cumsum(counts, 0) - counts)[sorted_ids]
    local_rows = torch.empty(order.numel(), dtype=torch.int32)
    local_rows[order] = (starts[sorted_ids] + rank).to(torch.int32)
    mapping = torch.full((flat.numel(),), -1, dtype=torch.int32)
    mapping[local] = local_rows
    x = torch.full((int(padded.sum()), HIDDEN), float("nan"), dtype=B)
    for start in range(0, local_rows.numel(), 32768):
        rows = local_rows[start : start + 32768].long()
        x[rows] = _routed_rows(rows.numel(), distribution, generator)
    weights = torch.rand(tokens, topk, generator=generator)
    weights = weights / weights.sum(-1, keepdim=True)
    gain = (1 + torch.randn(HIDDEN, generator=generator) * 0.1).to(B)
    return x, weights, mapping, gain


@pytest.mark.parametrize("distribution", ["near-zero", "eps-scale", "huge"])
def test_moe_finalize_with_rmsnorm_extreme_scales(distribution):
    x, weights, mapping, gain = _routed_operands(8, 41, distribution)
    _run_and_check_finalize(x, weights, mapping, gain)


@pytest.mark.parametrize("tokens,ep_rank", [(8, 0), (8, 1), (8, 2), (8, 3), (2048, 2)])
def test_moe_finalize_with_rmsnorm_expert_parallel_skips(tokens, ep_rank):
    """EP4 rank of 256 experts (64 local): ~75% of the slots are non-local (-1),
    their rows are unwritten (NaN), and tokens 0 and 1 have no local slot at
    all, so their output rows are exactly zero."""
    x, weights, mapping, gain = _routed_operands(tokens, 71, ep_rank=ep_rank)
    slots = mapping.view(tokens, -1)
    assert (slots[:2] < 0).all()
    assert 0.6 < (mapping < 0).float().mean() < 0.9
    output = _run_and_check_finalize(x, weights, mapping, gain)
    assert (output[(slots < 0).all(1)].cpu() == 0).all()
    assert (output[:2].cpu() == 0).all()


@pytest.mark.parametrize("tokens", [8, 2048])
def test_moe_finalize_with_rmsnorm_deterministic_and_grid_independent(tokens):
    x, weights, mapping, gain = _routed_operands(tokens, 67)

    def run(n):
        output = torch.empty((n, HIDDEN), dtype=B, device="xpu")
        _rmsnorm_finalize(
            x.xpu(), weights[:n].xpu(), mapping[: n * 8].xpu(), gain.xpu(), output
        )
        return output

    first = run(tokens)
    assert torch.equal(run(tokens), first)
    # A token reduces in the same order whatever the grid size.
    assert torch.equal(run(8), first[:8])


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
