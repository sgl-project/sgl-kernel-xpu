"""Tests for sgl_kernel.fused_norm_residual (post-norm, gated residual, pre-norm).

The op follows the sglang fused_norm_residual semantics in fp32:
    normed_branch = bf16(RMSNorm_post(branch))         (input-scale mode rounds
                                                        branch * post_weight to bf16 first)
    new_stream    = alpha * stream + beta * normed_branch        (fp32)
    output        = bf16(RMSNorm_pre(new_stream or its bf16 round))
    router_out    = float32(output)
References: an exact float64 computation with the same rounding points, and the
unfused torch fp32 formula.
"""

import sys

import pytest
import sgl_kernel
import torch
import utils

device = utils.get_device()

POST_EPS = 1e-8
PRE_EPS = 1e-5
HIDDEN = 8192
GATE_TEMPERATURE = 0.3
GATE_EPS = 1e-3
REFERENCE_CHUNK = 512
# A fp32 post-norm value within this relative distance of a bf16 midpoint may
# legitimately round to either neighbour.
MIDPOINT_BAND = 4e-6


def round_bfloat16(values):
    """Round an FP64 tensor directly to BF16, without an FP32 double rounding."""
    high = values.float()
    midpoint = ((high.view(torch.int32) & 0xFFFF) == 0x8000) & (values != high.double())
    if midpoint.any():
        direction = torch.where(
            values[midpoint] > high[midpoint].double(), float("inf"), float("-inf")
        ).float()
        high[midpoint] = torch.nextafter(high[midpoint], direction)
    return high.bfloat16()


def bf16_ulp(values):
    """Spacing of bf16 numbers at the magnitude of ``values`` (float64 in/out)."""
    _, exponent = torch.frexp(values.double())
    return torch.exp2(torch.clamp(exponent.double() - 8, min=-133))


def float32_scalar(value):
    return torch.tensor(value, dtype=torch.float32).double()


def reference_exact(branch, stream, p, pre_norm_bf16):
    """Float64 reference with the kernel's rounding points.

    Returns (output bf16, new_stream fp32, post-norm bf16 value, per-element
    gain of the pre-norm, alternative new_streams): the alternatives use the other bf16 neighbour of the post-norm value, which fp32
    arithmetic may select next to a rounding midpoint.
    """
    post_weight = p["post_weight"]
    x = branch.double()
    if post_weight is not None and p["post_norm_is_input_scale"]:
        x = round_bfloat16(x * post_weight.double()).double()
    rstd = torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + float32_scalar(POST_EPS))
    normed = x * rstd
    if post_weight is not None and not p["post_norm_is_input_scale"]:
        normed = normed * post_weight.double()

    def new_stream_of(normed_bf16):
        return (
            p["alpha"].double() * stream.double()
            + p["beta"].double() * normed_bf16.double()
        ).float()

    normed_bf16 = round_bfloat16(normed)
    new_stream = new_stream_of(normed_bf16)
    alternatives = [
        new_stream_of(round_bfloat16(normed * (1 + MIDPOINT_BAND))),
        new_stream_of(round_bfloat16(normed * (1 - MIDPOINT_BAND))),
    ]
    pre_input = new_stream.bfloat16().double() if pre_norm_bf16 else new_stream.double()
    pre_rstd = torch.rsqrt(
        pre_input.square().mean(dim=-1, keepdim=True) + float32_scalar(PRE_EPS)
    )
    gain = pre_rstd * p["pre_weight"].double().abs()
    output = round_bfloat16(pre_input * pre_rstd * p["pre_weight"].double())
    return output, new_stream, normed_bf16, gain, alternatives


def reference_upstream_fp32(branch, stream, p, pre_norm_bf16):
    """Unfused torch fp32 formula of sglang's fused_norm_residual (forward_native)."""
    post_weight = p["post_weight"]
    x = branch.float()
    if post_weight is not None and p["post_norm_is_input_scale"]:
        x = (x * post_weight.float()).bfloat16().float()
    rstd = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + POST_EPS)
    normed = x * rstd
    if post_weight is not None and not p["post_norm_is_input_scale"]:
        normed = normed * post_weight.float()
    normed = normed.bfloat16().float()
    new_stream = p["alpha"].float() * stream.float() + p["beta"].float() * normed
    pre_input = new_stream.bfloat16().float() if pre_norm_bf16 else new_stream
    pre_rstd = torch.rsqrt(pre_input.pow(2).mean(dim=-1, keepdim=True) + PRE_EPS)
    output = (pre_input * pre_rstd * p["pre_weight"].float()).bfloat16()
    return output, new_stream


def new_stream_tolerance(p, stream, normed_hint):
    """Error bound of fp32 alpha * stream + beta * normed: two fp32 roundings
    (the beta product and the sum), each at most one ulp of the larger addend."""
    largest = torch.maximum(
        (p["alpha"].double() * stream.double()).abs(),
        (p["beta"].double() * normed_hint.double()).abs(),
    )
    return 2**-22 * largest + 2**-149


def max_diff_to_candidates(actual, candidates):
    err = (actual.double() - candidates[0].double()).abs()
    for c in candidates[1:]:
        err = torch.minimum(err, (actual.double() - c.double()).abs())
    return err


def run_op(branch_cpu, stream_cpu, p, pre_norm_bf16, want_router):
    """Run on XPU; returns CPU (output, new_stream, router_out or None)."""
    kwargs = {
        "post_weight": (
            None if p["post_weight"] is None else p["post_weight"].to(device)
        ),
        "pre_weight": p["pre_weight"].to(device),
        "alpha": p["alpha"].to(device),
        "beta": p["beta"].to(device),
    }
    branch, stream = branch_cpu.to(device), stream_cpu.to(device)
    output, new_stream, router_out = sgl_kernel.fused_norm_residual(
        branch,
        stream,
        POST_EPS,
        PRE_EPS,
        p["post_norm_is_input_scale"],
        want_router=want_router,
        pre_norm_bf16=pre_norm_bf16,
        **kwargs,
    )
    torch.xpu.synchronize()
    if branch_cpu.shape[0] <= 4096:
        # The op must not write its inputs (skipped for long shapes: D2H cost).
        assert torch.equal(branch.cpu(), branch_cpu)
        assert torch.equal(stream.cpu(), stream_cpu)
    assert (router_out is not None) == want_router
    return (
        output.cpu(),
        new_stream.cpu(),
        None if router_out is None else router_out.cpu(),
    )


def check_against_references(branch_cpu, stream_cpu, p, pre_norm_bf16, want_router):
    output, new_stream, router_out = run_op(
        branch_cpu, stream_cpu, p, pre_norm_bf16, want_router
    )
    rows = branch_cpu.shape[0]
    assert output.dtype == torch.bfloat16 and new_stream.dtype == torch.float32
    assert torch.isfinite(output.float()).all() and torch.isfinite(new_stream).all()
    for start in range(0, rows, REFERENCE_CHUNK):
        sl = slice(start, start + REFERENCE_CHUNK)
        b, s = branch_cpu[sl], stream_cpu[sl]
        ref_output, ref_stream, ref_normed, gain, alternatives = reference_exact(
            b, s, p, pre_norm_bf16
        )
        up_output, up_stream = reference_upstream_fp32(b, s, p, pre_norm_bf16)

        # new_stream: within the fp32 error bound of the float64 result (or of
        # the other bf16 neighbour of a near-midpoint post-norm value).
        tol = new_stream_tolerance(p, s, ref_normed)
        err = max_diff_to_candidates(new_stream[sl], [ref_stream] + alternatives)
        assert (err <= tol).all(), (
            f"new_stream mismatch rows {start}+: "
            f"{int((err > tol).sum())} elements, max err {float(err.max()):.3e}"
        )
        err = max_diff_to_candidates(new_stream[sl], [up_stream] + alternatives)
        assert (err <= tol).all(), "new_stream differs from the torch fp32 formula"
        # output: 2 bf16 ulp, plus the new_stream uncertainty (fp32 error and the
        # near-midpoint neighbours) scaled through the pre-norm; cancellation in
        # new_stream is amplified in relative terms.
        shift = torch.maximum(
            (alternatives[0].double() - ref_stream.double()).abs(),
            (alternatives[1].double() - ref_stream.double()).abs(),
        )
        for expected in (ref_output, up_output):
            err = (output[sl].double() - expected.double()).abs()
            bound = 2 * bf16_ulp(expected) + 2 * gain * (tol + shift)
            if pre_norm_bf16:
                # new_stream at a bf16 midpoint may round to either neighbour.
                bound = bound + gain * bf16_ulp(ref_stream)
            assert (
                err <= bound
            ).all(), f"output mismatch rows {start}+: max err {float(err.max()):.3e}"
    if want_router:
        assert torch.equal(router_out, output.float())
    return output, new_stream


def residual_coefficients(gate):
    """Norm-preserving residual coefficients alpha, beta (fp32 [H]) from a gate."""
    w = gate.float().reshape(-1) / GATE_TEMPERATURE
    beta = torch.sigmoid(w)
    alpha = torch.sqrt(torch.clamp(torch.sigmoid(-w) * (1.0 + beta), min=GATE_EPS))
    return alpha.contiguous(), beta.contiguous()


def effective_gain(weight):
    """Zero-centred gamma plus gain centre 1.0, computed and stored in BF16."""
    return (weight.bfloat16() + 1.0).bfloat16().contiguous()


def serving_params(seed, post_mode):
    """Norm gains and gate coefficients like a trained [8192] decoder boundary."""
    gen = torch.Generator().manual_seed(seed)

    def gain():
        w = 0.05 * torch.randn(HIDDEN, generator=gen)
        # Effective gain exactly zero on a few channels, large on a few others.
        w[torch.randperm(HIDDEN, generator=gen)[:16]] = -1.0
        w[torch.randperm(HIDDEN, generator=gen)[:16]] = 7.0
        return effective_gain(w.bfloat16())

    def gate():
        g = 0.5 * torch.randn(HIDDEN, generator=gen)
        # Saturated gates: beta -> 0/1 and alpha hits the sqrt(eps) clamp.
        g[:8] = 10.0
        g[8:16] = -10.0
        return g

    pre_weight, post_gain = gain(), gain()
    alpha, beta = residual_coefficients(gate())
    return {
        "post_weight": None if post_mode == "none" else post_gain,
        "pre_weight": pre_weight,
        "alpha": alpha,
        "beta": beta,
        "post_norm_is_input_scale": post_mode == "input_scale",
    }


def random_params(hidden, post_mode):
    return {
        "post_weight": (
            None if post_mode == "none" else torch.randn(hidden, dtype=torch.bfloat16)
        ),
        "pre_weight": torch.randn(hidden, dtype=torch.bfloat16),
        "alpha": torch.rand(hidden, dtype=torch.float32),
        "beta": torch.rand(hidden, dtype=torch.float32),
        "post_norm_is_input_scale": post_mode == "input_scale",
    }


def student_t(shape, df, gen):
    """Heavy-tailed Student-t with integer df, seeded through ``gen``."""
    normal = torch.randn(shape, generator=gen)
    chi2 = torch.randn((df, *shape), generator=gen).square().sum(dim=0)
    return normal / torch.sqrt(chi2 / df)


def make_inputs(rows, distribution, seed):
    """CPU (branch BF16, FP32 stream) pair for the named data distribution."""
    gen = torch.Generator().manual_seed(seed)
    shape = (rows, HIDDEN)
    if distribution == "normal":
        branch = torch.randn(shape, generator=gen)
        stream = 8.0 * torch.randn(shape, generator=gen)
    elif distribution == "uniform":
        branch = 4.0 * torch.rand(shape, generator=gen) - 2.0
        stream = 20.0 * torch.rand(shape, generator=gen) - 10.0
    elif distribution == "student_t":
        branch = student_t(shape, 3, gen)
        stream = 4.0 * student_t(shape, 3, gen)
    elif distribution == "outlier_channels":
        branch = torch.randn(shape, generator=gen)
        stream = torch.randn(shape, generator=gen)
        channels = torch.randperm(HIDDEN, generator=gen)[:12]
        branch[:, channels] *= 2000.0
        stream[:, channels] *= 3.0e4
    elif distribution == "near_zero":
        # Mean squares sit at the eps values, so both eps terms matter.
        branch = 1e-4 * torch.randn(shape, generator=gen)
        stream = 3.16e-3 * torch.randn(shape, generator=gen)
    elif distribution == "large_stream":
        scale = 10.0 ** (4.0 + 2.0 * torch.rand(rows, 1, generator=gen))
        branch = torch.randn(shape, generator=gen)
        stream = scale * torch.randn(shape, generator=gen)
    elif distribution == "mixed_rows":
        branch = torch.randn(shape, generator=gen)
        stream = 8.0 * torch.randn(shape, generator=gen)
        kind = torch.arange(rows) % 8
        branch[kind == 0] = 0.0  # all-zero branch row
        stream[kind == 1] = 0.0  # zero stream row
        branch[kind == 2] = 3.0  # constant rows
        stream[kind == 2] = -1.5
        branch[kind == 3] *= 2.0**-130  # BF16 subnormal branch
        stream[kind == 4] *= 1.0e6
        branch[kind == 5] *= 1.0e4
        stream[kind == 6] *= 1.0e-6
        branch[kind == 7] = 0.0
        stream[kind == 7] = 0.0
    else:
        raise ValueError(distribution)
    return branch.bfloat16().contiguous(), stream.float().contiguous()


def check_mixed_rows_exact(branch, stream, p, new_stream, output):
    kind = torch.arange(branch.shape[0]) % 8
    # Zero branch: normed branch is exactly 0, so new_stream = fp32(alpha * stream).
    zero_branch = kind == 0
    expected = (p["alpha"].double() * stream[zero_branch].double()).float()
    assert torch.equal(new_stream[zero_branch], expected)
    both_zero = kind == 7
    assert torch.equal(new_stream[both_zero], torch.zeros_like(stream[both_zero]))
    assert torch.all(output[both_zero].float() == 0)


def test_round_bfloat16_reference_midpoints():
    midpoint = 1.30859375
    values = torch.tensor(
        [midpoint - 2**-40, midpoint, midpoint + 2**-40], dtype=torch.float64
    )
    expected = torch.tensor([1.3046875, 1.3125, 1.3125], dtype=torch.bfloat16)
    torch.testing.assert_close(round_bfloat16(values), expected, rtol=0, atol=0)
    torch.testing.assert_close(round_bfloat16(-values), -expected, rtol=0, atol=0)


def test_fp32_fma_boundary():
    # alpha * stream + beta * normed with a single rounding: (1+u)(1-u) - 1 = -u^2.
    branch = -torch.ones(1, 8, dtype=torch.bfloat16, device=device)
    stream = torch.full((1, 8), 1 - 2**-23, dtype=torch.float32, device=device)
    alpha = torch.full((8,), 1 + 2**-23, dtype=torch.float32, device=device)
    beta = torch.ones_like(alpha)
    pre = torch.ones(8, dtype=torch.bfloat16, device=device)
    _, new_stream, _ = sgl_kernel.fused_norm_residual(
        branch, stream, POST_EPS, PRE_EPS, pre_weight=pre, alpha=alpha, beta=beta
    )
    torch.testing.assert_close(
        new_stream.cpu(), torch.full((1, 8), -(2**-46)), rtol=0, atol=0
    )


# (rows, hidden_size, post_mode, pre_norm_bf16, want_router). H=8200 needs one
# vector beyond a full 1024-lane pass and rows=385 borders a workgroup-size
# change; the H=8192 rows 8 / 32768 entries are the decode and prefill shapes.
VALUE_CASES = [
    (1, 4096, "none", False, True),
    (37, 4096, "weight", True, False),
    (257, 4096, "input_scale", False, True),
    (1, 8192, "input_scale", True, True),
    (37, 8192, "none", True, False),
    (257, 8192, "weight", False, False),
    (1, 16384, "weight", False, True),
    (37, 16384, "input_scale", True, False),
    (257, 16384, "none", False, True),
    (385, 8200, "none", True, False),
    (8, 8192, "none", False, True),
    (8, 8192, "weight", True, True),
    (8, 8192, "input_scale", False, False),
    (32768, 8192, "none", True, False),
    (32768, 8192, "weight", False, False),
    (32768, 8192, "input_scale", True, True),
]


@pytest.mark.parametrize(
    "rows, hidden_size, post_mode, pre_norm_bf16, want_router", VALUE_CASES
)
def test_values(rows, hidden_size, post_mode, pre_norm_bf16, want_router):
    torch.manual_seed(1234 + rows)
    branch = torch.randn(rows, hidden_size, dtype=torch.bfloat16)
    stream = torch.randn(rows, hidden_size, dtype=torch.float32)
    p = random_params(hidden_size, post_mode)
    check_against_references(branch, stream, p, pre_norm_bf16, want_router)


# (rows, distribution, post_mode, pre_norm_bf16, want_router): every distribution
# at row counts around the 512-row workgroup boundary.
DISTRIBUTION_CASES = [
    (1, "normal", "none", False, True),
    (511, "normal", "weight", True, True),
    (513, "normal", "input_scale", False, False),
    (8, "uniform", "input_scale", True, True),
    (512, "uniform", "none", False, False),
    (513, "uniform", "weight", True, False),
    (1, "student_t", "weight", False, True),
    (511, "student_t", "input_scale", True, True),
    (512, "student_t", "none", True, False),
    (8, "outlier_channels", "none", True, True),
    (512, "outlier_channels", "weight", False, False),
    (513, "outlier_channels", "input_scale", False, False),
    (1, "near_zero", "input_scale", False, True),
    (511, "near_zero", "none", True, True),
    (513, "near_zero", "weight", True, False),
    (8, "large_stream", "weight", True, True),
    (511, "large_stream", "input_scale", False, True),
    (512, "large_stream", "none", False, False),
    (8, "mixed_rows", "none", False, True),
    (511, "mixed_rows", "weight", True, True),
    (513, "mixed_rows", "input_scale", True, False),
    (512, "mixed_rows", "input_scale", False, False),
    (4096, "normal", "weight", False, False),
    (4096, "mixed_rows", "none", False, False),
    (28672, "large_stream", "input_scale", False, False),
    (28672, "mixed_rows", "weight", False, False),
]


@pytest.mark.parametrize(
    "rows, distribution, post_mode, pre_norm_bf16, want_router", DISTRIBUTION_CASES
)
def test_distributions(rows, distribution, post_mode, pre_norm_bf16, want_router):
    p = serving_params(7, post_mode)
    branch, stream = make_inputs(rows, distribution, seed=rows * 31)
    output, new_stream = check_against_references(
        branch, stream, p, pre_norm_bf16, want_router
    )
    if distribution == "mixed_rows":
        check_mixed_rows_exact(branch, stream, p, new_stream, output)


def test_zero_rows_exact():
    # Zero branch and zero stream must give exactly zero (eps keeps rstd finite).
    branch = torch.zeros(8, HIDDEN, dtype=torch.bfloat16)
    stream = torch.zeros(8, HIDDEN, dtype=torch.float32)
    for post_mode in ("none", "weight", "input_scale"):
        p = serving_params(3, post_mode)
        output, new_stream, router_out = run_op(branch, stream, p, False, True)
        assert torch.equal(output.float(), torch.zeros_like(stream))
        assert torch.equal(new_stream, stream)
        assert torch.equal(router_out, torch.zeros_like(stream))


def test_zero_gain_channels():
    # An effective gain of exactly 0 gives +-0 output channels; with an input
    # scale the zero-gain branch channels contribute nothing to new_stream.
    p = serving_params(5, "input_scale")
    branch, stream = make_inputs(8, "normal", seed=5)
    output, new_stream = check_against_references(branch, stream, p, False, False)
    zero_pre = p["pre_weight"] == 0
    assert zero_pre.any()
    assert torch.all(output[:, zero_pre].float() == 0)
    zero_post = p["post_weight"] == 0
    assert zero_post.any()
    expected = (p["alpha"][zero_post].double() * stream[:, zero_post].double()).float()
    assert torch.equal(new_stream[:, zero_post], expected)


@pytest.mark.parametrize(
    "rows, distribution",
    [
        (1, "normal"),
        (8, "large_stream"),
        (511, "outlier_channels"),
        (512, "normal"),
        (513, "large_stream"),
        (4096, "outlier_channels"),
        (28672, "normal"),
    ],
)
def test_two_boundaries(rows, distribution):
    """One decoder layer: unweighted post-norm boundary, then the input-scale one."""
    attn, ffn = serving_params(11, "none"), serving_params(12, "input_scale")
    attn_branch, stream = make_inputs(rows, distribution, seed=rows + 1)
    _, stream = check_against_references(attn_branch, stream, attn, False, rows < 512)
    ffn_branch, _ = make_inputs(rows, distribution, seed=rows + 2)
    check_against_references(ffn_branch, stream, ffn, False, False)


@pytest.mark.parametrize(
    "rows, post_mode", [(8, "none"), (513, "input_scale"), (4096, "none")]
)
def test_deterministic(rows, post_mode):
    p = serving_params(13, post_mode)
    branch, stream = make_inputs(rows, "outlier_channels", seed=rows)
    first = run_op(branch, stream, p, True, True)
    for _ in range(3):
        again = run_op(branch, stream, p, True, True)
        for a, b in zip(first, again):
            assert torch.equal(a, b)


@pytest.mark.parametrize("post_mode", ["none", "input_scale"])
def test_batch_invariant(post_mode):
    # Per-row results must not depend on M (decode M=8 vs extend M=513/1).
    p = serving_params(17, post_mode)
    branch, stream = make_inputs(513, "mixed_rows", seed=17)
    full = run_op(branch, stream, p, False, True)
    for rows in (1, 8, 511, 512):
        part = run_op(
            branch[:rows].contiguous(), stream[:rows].contiguous(), p, False, True
        )
        for a, b in zip(part, full):
            assert torch.equal(a, b[:rows])
    single = run_op(
        branch[300:301].contiguous(), stream[300:301].contiguous(), p, False, True
    )
    for a, b in zip(single, full):
        assert torch.equal(a, b[300:301])


def test_outputs_returned_and_reused():
    p = serving_params(19, "weight")
    branch, stream = make_inputs(8, "normal", seed=19)
    kwargs = {
        k: p[k].to(device) for k in ("post_weight", "pre_weight", "alpha", "beta")
    }
    branch, stream = branch.to(device), stream.to(device)
    output = torch.empty_like(branch)
    new_stream = torch.empty_like(stream)
    router = torch.empty_like(stream)
    got = sgl_kernel.fused_norm_residual(
        branch,
        stream,
        POST_EPS,
        PRE_EPS,
        output=output,
        new_stream_out=new_stream,
        router_out=router,
        want_router=True,
        **kwargs,
    )
    assert got[0] is output and got[1] is new_stream and got[2] is router
    fresh = sgl_kernel.fused_norm_residual(
        branch, stream, POST_EPS, PRE_EPS, want_router=False, **kwargs
    )
    assert fresh[2] is None
    assert torch.equal(fresh[0], output) and torch.equal(fresh[1], new_stream)
    assert torch.equal(router, output.float())
    # router_out is ignored (and not written) without want_router.
    untouched = torch.full_like(stream, 7.0)
    ignored = sgl_kernel.fused_norm_residual(
        branch, stream, POST_EPS, PRE_EPS, router_out=untouched, **kwargs
    )
    assert ignored[2] is None and torch.all(untouched == 7.0)


def test_empty_batch():
    p = serving_params(23, "none")
    branch = torch.empty(0, HIDDEN, dtype=torch.bfloat16, device=device)
    stream = torch.empty(0, HIDDEN, dtype=torch.float32, device=device)
    output, new_stream, router = sgl_kernel.fused_norm_residual(
        branch,
        stream,
        POST_EPS,
        PRE_EPS,
        pre_weight=p["pre_weight"].to(device),
        alpha=p["alpha"].to(device),
        beta=p["beta"].to(device),
        want_router=True,
    )
    assert output.shape == new_stream.shape == router.shape == (0, HIDDEN)


def test_argument_validation():
    p = serving_params(29, "weight")
    h = 64
    branch = torch.randn(4, h, device=device, dtype=torch.bfloat16)
    stream = torch.randn(4, h, device=device, dtype=torch.float32)
    base = {
        "pre_weight": torch.randn(h, device=device, dtype=torch.bfloat16),
        "alpha": torch.rand(h, device=device),
        "beta": torch.rand(h, device=device),
    }

    def call(branch=branch, stream=stream, **overrides):
        kwargs = dict(base)
        kwargs.update(overrides)
        return sgl_kernel.fused_norm_residual(
            branch, stream, POST_EPS, PRE_EPS, **kwargs
        )

    call()  # the baseline arguments are valid
    for name in ("pre_weight", "alpha", "beta"):
        with pytest.raises(ValueError):
            call(**{name: None})
    # dtype / shape / layout errors
    with pytest.raises(RuntimeError):
        call(stream=stream.bfloat16())
    with pytest.raises(RuntimeError):
        call(branch=branch.float())
    with pytest.raises(RuntimeError):
        call(stream=stream[:, :32].contiguous())
    with pytest.raises(RuntimeError):
        call(alpha=base["alpha"][:32])
    with pytest.raises(RuntimeError):
        call(pre_weight=base["pre_weight"].float())
    with pytest.raises(RuntimeError):
        call(post_weight=torch.randn(32, device=device, dtype=torch.bfloat16))
    with pytest.raises(RuntimeError):
        call(output=torch.empty(4, h, device=device, dtype=torch.float32))
    with pytest.raises(RuntimeError):
        call(new_stream_out=torch.empty(4, h, device=device, dtype=torch.bfloat16))
    with pytest.raises(RuntimeError):
        call(
            branch=torch.randn(4, 60, device=device, dtype=torch.bfloat16),
            stream=torch.randn(4, 60, device=device),
        )
    with pytest.raises(RuntimeError):
        call(branch=branch.t().contiguous().t(), stream=stream)
    # a 4-byte offset breaks the 32-byte alignment of the vector accesses
    shifted = torch.randn(4 * h + 8, device=device)[1 : 4 * h + 1].view(4, h)
    with pytest.raises(RuntimeError):
        call(stream=shifted)
    # outputs may not overlap inputs or each other, exactly or partially
    with pytest.raises(RuntimeError):
        call(new_stream_out=stream)
    with pytest.raises(RuntimeError):
        call(output=branch)
    buf = torch.randn(4 * h + 8, device=device)
    overlapping_stream = buf[: 4 * h].view(4, h)
    with pytest.raises(RuntimeError):
        call(stream=overlapping_stream, new_stream_out=buf[8 : 4 * h + 8].view(4, h))
    with pytest.raises(RuntimeError):
        call(
            want_router=True,
            new_stream_out=buf[: 4 * h].view(4, h),
            router_out=buf[8 : 4 * h + 8].view(4, h),
        )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
