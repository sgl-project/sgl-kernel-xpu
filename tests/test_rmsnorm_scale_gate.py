"""Correctness and contract checks for the BF16-native RMSNorm scale / tanh-gate residual fusions.

Values are compared with zero tolerance against the eager BF16 chain on the same XPU (`torch.equal` semantics, not raw
bits). Rows with hidden % 256 == 0 and at least 32 rows are required to equal eager exactly (the kernel reproduces
torch-xpu's reduction order); other shapes are checked to BF16 tolerance.

None of the ops takes an index operand, so there is no index-out-of-bounds case; the bounds that exist are the
row-broadcast of scale/gate (rows of x per modulation row), covered by the modulation-layout tests, and the row count
(32-bit group ids), covered by the too-many-rows test. Element offsets past 2^31 need ~14 GB of device memory and are
not in the suite.
"""

import pytest
import torch
from sgl_kernel import (
    rmsnorm_scale,
    rmsnorm_tanh_gate_residual,
    rmsnorm_tanh_gate_residual_rmsnorm_scale,
)
from utils import assert_matches_eager_norm

pytestmark = pytest.mark.arch("xe20")

EPS = 1e-5


def eager_norm(x, weight, eps=EPS):
    """The BF16 chain the fused ops replace: no FP32 upcast, a rounding after every op."""
    return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps) * weight


def eager_scale(x, weight, scale):
    return eager_norm(x, weight) * scale


def eager_gate_residual(x, gate, residual, weight):
    return residual + torch.tanh(gate) * eager_norm(x, weight)


def autocast_norm(x, weight, eps=EPS):
    """ZImageRMSNorm under torch.autocast: pow / rsqrt upcast, the products promote, one rounding back to BF16."""
    out = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (out * weight).to(x.dtype)


def autocast_scale(x, weight, scale):
    with torch.autocast("xpu", dtype=torch.bfloat16):
        return autocast_norm(x, weight) * scale


def autocast_gate_residual(x, gate, residual, weight):
    with torch.autocast("xpu", dtype=torch.bfloat16):
        return residual + torch.tanh(gate) * autocast_norm(x, weight)


def make(batch, seq_len, hidden, magnitude=1.0):
    x = (torch.randn(batch, seq_len, hidden, device="xpu") * magnitude).bfloat16()
    residual = torch.randn(batch, seq_len, hidden, device="xpu").bfloat16()
    weight = (torch.randn(hidden, device="xpu") * 0.5 + 1).bfloat16()
    next_weight = (torch.randn(hidden, device="xpu") * 0.5 + 1).bfloat16()
    gate = torch.randn(batch, 1, hidden, device="xpu").bfloat16()
    scale = (1 + torch.randn(batch, 1, hidden, device="xpu") * 0.3).bfloat16()
    return x, gate, residual, weight, next_weight, scale


# Tolerance of the shapes the exact path does not take. Their FP32 sum of squares is added in another order, which
# moves a BF16-rounded mean (so rstd) by one BF16 step (2^-7 of the value) in the rare row whose sum sits next to a
# rounding tie; that step reaches the whole row and the following BF16 roundings (x*rstd, *w, *scale) add up to half a
# step each: 4 steps = 2^-5. Scanning 1.1e9 elements per op, the worst error was 0.54 of this bound (and 5-14
# elements were outside the earlier 1e-2).
BF16_STEP = 2.0**-7
TOLERANCE = 4 * BF16_STEP


def assert_matches_eager(actual, expected):
    torch.testing.assert_close(actual, expected, rtol=TOLERANCE, atol=TOLERANCE)


# Shapes outside the exact path (hidden not a multiple of 256, or fewer than 32 rows): BF16 tolerance only.
CASES = [
    (1, 1, 96),
    (1, 33, 130),
    (2, 17, 3840),
    (1, 7, 8192),
    (1, 31, 3840),
    (4, 1, 6144),
]
# Shapes the kernel must reproduce eager on bit for bit: (batch, seq_len); rows = batch * seq_len >= 32.
EXACT_ROWS = [
    (1, 32),
    (1, 33),
    (2, 50),
    (1, 1000),
    (1, 3600),
    (1, 3632),
    (2, 2304),
    (1, 4608),
    # 1027 rows: the last work-group has idle sub-groups; 2 x 1030: its rows straddle two gate rows (see the kernel)
    (1, 1027),
    (2, 1030),
]
EXACT_HIDDEN = [256, 512, 1024, 2048, 3072, 3840, 4096, 5120, 6144, 8192]
# Z-Image-Turbo 1280x720: 3600 image tokens, text padded to a multiple of 32, hidden 3840.
ZIMAGE_ROWS = [(1, 32), (1, 64), (1, 512), (1, 3600), (1, 3632), (1, 4096)]


def assert_exact(actual, expected):
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def make_with_outliers(batch, seq_len, hidden):
    x, gate, residual, weight, next_weight, scale = make(batch, seq_len, hidden, 2.0)
    x[..., ::97] *= 40
    x[:, 3::7, 5] = 1000
    return x, gate, residual, weight, next_weight, scale


@pytest.mark.parametrize("batch,seq_len,hidden", CASES)
@pytest.mark.parametrize("magnitude", [1.0, 30.0])
def test_rmsnorm_scale(batch, seq_len, hidden, magnitude):
    torch.manual_seed(hidden + seq_len)
    x, _, _, weight, _, scale = make(batch, seq_len, hidden, magnitude)
    out = rmsnorm_scale(x, weight, scale, EPS)
    assert out.dtype == torch.bfloat16 and out.shape == x.shape
    assert_matches_eager(out, eager_scale(x, weight, scale))


@pytest.mark.parametrize("batch,seq_len,hidden", CASES)
@pytest.mark.parametrize("magnitude", [1.0, 30.0])
def test_rmsnorm_tanh_gate_residual(batch, seq_len, hidden, magnitude):
    torch.manual_seed(hidden + seq_len + 1)
    x, gate, residual, weight, _, _ = make(batch, seq_len, hidden, magnitude)
    out = rmsnorm_tanh_gate_residual(x, gate, residual, weight, EPS)
    assert out.dtype == torch.bfloat16 and out.shape == x.shape
    assert_matches_eager(out, eager_gate_residual(x, gate, residual, weight))


@pytest.mark.parametrize("batch,seq_len,hidden", CASES)
def test_chain(batch, seq_len, hidden):
    torch.manual_seed(hidden + seq_len + 2)
    x, gate, residual, weight, next_weight, scale = make(batch, seq_len, hidden)
    y, z = rmsnorm_tanh_gate_residual_rmsnorm_scale(
        x, gate, residual, weight, next_weight, scale, EPS
    )
    y_ref = eager_gate_residual(x, gate, residual, weight)
    assert_matches_eager(y, y_ref)
    # z follows from the kernel's own y, so the second norm is checked on its input
    assert_matches_eager(z, eager_scale(y, next_weight, scale))
    # the chain's first output is the standalone op's result
    torch.testing.assert_close(
        y, rmsnorm_tanh_gate_residual(x, gate, residual, weight, EPS), rtol=0, atol=0
    )


def test_2d_rows_with_shared_modulation():
    """Rows [rows, hidden] with one modulation row shared by all of them."""
    torch.manual_seed(21)
    x = torch.randn(257, 640, device="xpu").bfloat16()
    weight = (torch.randn(640, device="xpu") * 0.5 + 1).bfloat16()
    scale = (1 + torch.randn(1, 640, device="xpu") * 0.3).bfloat16()
    assert_matches_eager(rmsnorm_scale(x, weight, scale), eager_scale(x, weight, scale))


def test_modulation_rows_follow_the_batch():
    """Row r uses modulation row r // (x_rows // modulation_rows): each batch element its own scale."""
    torch.manual_seed(22)
    x, _, _, weight, _, scale = make(3, 5, 256)
    out = rmsnorm_scale(x, weight, scale)
    for b in range(3):
        assert_matches_eager(out[b], eager_scale(x[b], weight, scale[b]))


def test_unaligned_views_use_a_narrower_vector_width():
    torch.manual_seed(23)
    buffer = torch.randn(1 + 9 * 512, device="xpu").bfloat16()
    x = buffer[1:].view(1, 9, 512)  # one element past a 16-byte boundary
    weight = (torch.randn(512, device="xpu") * 0.5 + 1).bfloat16()
    scale = (1 + torch.randn(1, 1, 512, device="xpu") * 0.3).bfloat16()
    assert_matches_eager(rmsnorm_scale(x, weight, scale), eager_scale(x, weight, scale))


def test_inputs_are_not_modified():
    x, gate, residual, weight, next_weight, scale = make(2, 5, 256)
    tensors = (x, gate, residual, weight, next_weight, scale)
    copies = [t.clone() for t in tensors]
    rmsnorm_tanh_gate_residual_rmsnorm_scale(
        x, gate, residual, weight, next_weight, scale
    )
    for original, copy in zip(tensors, copies):
        assert torch.equal(original, copy)


def test_runs_on_the_current_stream():
    """The op reads data produced on the current stream; the consumer sees its result in stream order."""
    torch.manual_seed(24)
    side = torch.xpu.Stream()
    x, gate, residual, weight, _, scale = make(1, 4096, 3840)
    with torch.xpu.stream(side):
        x = x * 2 + 1  # produced on `side`
        out = rmsnorm_scale(x, weight, scale)
        total = out.float().sum()
    torch.xpu.synchronize()
    expected = eager_scale(x, weight, scale).float().sum()
    torch.testing.assert_close(total, expected, rtol=1e-2, atol=1.0)


@pytest.mark.parametrize("hidden", EXACT_HIDDEN)
@pytest.mark.parametrize("batch,seq_len", EXACT_ROWS)
def test_bit_exact_vs_eager_all_ops(batch, seq_len, hidden):
    torch.manual_seed(hidden * 7 + seq_len)
    for maker in (make, make_with_outliers):
        x, gate, residual, weight, next_weight, scale = maker(batch, seq_len, hidden)
        assert_exact(
            rmsnorm_scale(x, weight, scale, EPS), eager_scale(x, weight, scale)
        )
        y_ref = eager_gate_residual(x, gate, residual, weight)
        assert_exact(rmsnorm_tanh_gate_residual(x, gate, residual, weight, EPS), y_ref)
        y, z = rmsnorm_tanh_gate_residual_rmsnorm_scale(
            x, gate, residual, weight, next_weight, scale, EPS
        )
        assert_exact(y, y_ref)
        assert_exact(z, eager_scale(y_ref, next_weight, scale))


@pytest.mark.parametrize("batch,seq_len", ZIMAGE_ROWS)
def test_bit_exact_zimage_shapes_many_seeds(batch, seq_len):
    """Hidden 3840 with many different rows: a reduction-order mismatch shows up in a few rows of millions."""
    for seed in range(8):
        torch.manual_seed(1000 + seed)
        x, gate, residual, weight, next_weight, scale = make(
            batch, seq_len, 3840, 0.1 * 4**seed
        )
        assert_exact(
            rmsnorm_scale(x, weight, scale, EPS), eager_scale(x, weight, scale)
        )
        y, z = rmsnorm_tanh_gate_residual_rmsnorm_scale(
            x, gate, residual, weight, next_weight, scale, EPS
        )
        y_ref = eager_gate_residual(x, gate, residual, weight)
        assert_exact(y, y_ref)
        assert_exact(z, eager_scale(y_ref, next_weight, scale))


def test_bit_exact_when_the_mean_sits_on_a_bf16_tie():
    """Row sums whose exact mean is the midpoint of two BF16 values: the result depends on how the mean is scaled.

    2532 values of 0.5 and 1308 of 0.75 give sum(x^2) = 1368.75, so mean = 1368.75 / 3840 = 0.3564453125, exactly between
    two BF16 numbers. torch multiplies the FP32 sum by FP32(1/3840) (a hair above the tie, rounds up); a kernel that
    divides, or whose compiler turns the multiply into a division, rounds to even instead.
    """
    torch.manual_seed(61)
    hidden, rows = 3840, 64
    base = torch.cat([torch.full((2532,), 0.5), torch.full((1308,), 0.75)])
    x = (
        torch.stack([base[torch.randperm(hidden)] for _ in range(rows)])
        .bfloat16()
        .to("xpu")
    )
    x = x.view(1, rows, hidden)
    _, gate, residual, weight, next_weight, scale = make(1, rows, hidden)
    assert_exact(rmsnorm_scale(x, weight, scale, EPS), eager_scale(x, weight, scale))
    y, z = rmsnorm_tanh_gate_residual_rmsnorm_scale(
        x, gate, residual, weight, next_weight, scale, EPS
    )
    assert_exact(y, eager_gate_residual(x, gate, residual, weight))


def test_bit_exact_each_batch_uses_its_own_modulation():
    torch.manual_seed(31)
    x, gate, residual, weight, next_weight, scale = make(3, 40, 3840)
    assert_exact(rmsnorm_scale(x, weight, scale, EPS), eager_scale(x, weight, scale))
    assert_exact(
        rmsnorm_tanh_gate_residual(x, gate, residual, weight, EPS),
        eager_gate_residual(x, gate, residual, weight),
    )


@pytest.mark.parametrize("hidden", [256, 3840])
@pytest.mark.parametrize("shape_prefix", [(0,), (2, 0), (0, 5)])
def test_empty_input(shape_prefix, hidden):
    x = torch.empty(*shape_prefix, hidden, device="xpu", dtype=torch.bfloat16)
    weight = torch.ones(hidden, device="xpu", dtype=torch.bfloat16)
    mod = torch.ones(1, hidden, device="xpu", dtype=torch.bfloat16)
    out = rmsnorm_scale(x, weight, mod, EPS)
    assert out.shape == x.shape and out.dtype == torch.bfloat16
    out = rmsnorm_tanh_gate_residual(x, mod, x, weight, EPS)
    assert out.shape == x.shape
    y, z = rmsnorm_tanh_gate_residual_rmsnorm_scale(x, mod, x, weight, weight, mod, EPS)
    assert y.shape == x.shape and z.shape == x.shape


def test_empty_x_with_an_empty_modulation():
    """Eager broadcasts [0, 1, H] against an empty [0, S, H]; so do the ops."""
    hidden = 256
    x = torch.empty(0, 5, hidden, device="xpu", dtype=torch.bfloat16)
    weight = torch.ones(hidden, device="xpu", dtype=torch.bfloat16)
    mod = torch.empty(0, 1, hidden, device="xpu", dtype=torch.bfloat16)
    assert rmsnorm_scale(x, weight, mod, EPS).shape == x.shape
    assert rmsnorm_tanh_gate_residual(x, mod, x, weight, EPS).shape == x.shape
    y, z = rmsnorm_tanh_gate_residual_rmsnorm_scale(x, mod, x, weight, weight, mod, EPS)
    assert y.shape == x.shape and z.shape == x.shape
    # a non-empty x must not pass an empty modulation
    full = torch.ones(2, 5, hidden, device="xpu", dtype=torch.bfloat16)
    with pytest.raises((RuntimeError, ValueError), match="leading dims"):
        rmsnorm_scale(full, weight, mod, EPS)


# (x shape, modulation shape): the layouts a row index expresses, which equal PyTorch broadcasting
MODULATION_OK = [
    ((2, 64, 256), (2, 1, 256)),
    ((2, 64, 256), (1, 1, 256)),
    ((2, 64, 256), (256,)),
    ((64, 256), (1, 256)),
    ((64, 256), (64, 256)),
    ((4, 6, 8, 256), (4, 1, 1, 256)),
    ((4, 6, 8, 256), (4, 6, 1, 256)),
    ((2, 64, 256), (2, 64, 256)),
]
# a broadcast over a leading dim before a non-1 one ([1, seq, H] on [batch, seq, H]) would be mis-indexed
MODULATION_REJECTED = [
    ((2, 64, 256), (1, 64, 256)),
    ((2, 64, 256), (64, 256)),
    ((4, 6, 8, 256), (1, 6, 8, 256)),
    ((4, 6, 8, 256), (4, 1, 8, 256)),
    ((64, 256), (1, 1, 256)),  # more dims than x: eager's result would be 3-D
    ((2, 64, 256), (3, 1, 256)),
]


@pytest.mark.parametrize("x_shape,mod_shape", MODULATION_OK)
def test_modulation_layouts_equal_pytorch_broadcasting(x_shape, mod_shape):
    torch.manual_seed(sum(x_shape) + sum(mod_shape))
    x = torch.randn(*x_shape, device="xpu").bfloat16()
    weight = (torch.randn(256, device="xpu") * 0.5 + 1).bfloat16()
    scale = (1 + torch.randn(*mod_shape, device="xpu") * 0.3).bfloat16()
    assert_exact(rmsnorm_scale(x, weight, scale, EPS), eager_scale(x, weight, scale))


@pytest.mark.parametrize("x_shape,mod_shape", MODULATION_REJECTED)
def test_modulation_layouts_that_would_be_mis_indexed_are_rejected(x_shape, mod_shape):
    x = torch.randn(*x_shape, device="xpu").bfloat16()
    weight = torch.ones(256, device="xpu", dtype=torch.bfloat16)
    mod = torch.ones(*mod_shape, device="xpu", dtype=torch.bfloat16)
    for call in (
        lambda: rmsnorm_scale(x, weight, mod, EPS),
        lambda: rmsnorm_tanh_gate_residual(x, mod, x, weight, EPS),
        lambda: rmsnorm_tanh_gate_residual_rmsnorm_scale(
            x, mod, x, weight, weight, mod, EPS
        ),
    ):
        with pytest.raises((RuntimeError, ValueError), match="leading dims|at most"):
            call()


def test_rejects_more_rows_than_32_bit_group_ids():
    if torch.xpu.mem_get_info()[0] < 12 * 2**30:
        pytest.skip("needs ~4.3 GB for the input and a few GB of headroom")
    x = torch.empty(2**31, 1, device="xpu", dtype=torch.bfloat16)
    one = torch.ones(1, device="xpu", dtype=torch.bfloat16)
    with pytest.raises((RuntimeError, ValueError), match="too many rows"):
        rmsnorm_scale(x, one, one.view(1, 1), EPS)


@pytest.mark.parametrize("fp32_norm", [False, True])
@pytest.mark.parametrize("seq_len", [1, 32, 1027, 3600])
def test_xpu_graph_capture_and_replay(seq_len, fp32_norm):
    """The ops allocate their outputs and submit on the current stream with no host sync: they capture, and a replay
    on new data in the same buffers equals the eager op on that data."""

    def fresh(seed):
        torch.manual_seed(seed)
        return make(1, seq_len, 3840)

    def run(args):
        x, gate, residual, weight, next_weight, scale = args
        y, z = rmsnorm_tanh_gate_residual_rmsnorm_scale(
            x, gate, residual, weight, next_weight, scale, EPS, fp32_norm
        )
        return (
            rmsnorm_scale(x, weight, scale, EPS, fp32_norm),
            rmsnorm_tanh_gate_residual(x, gate, residual, weight, EPS, fp32_norm),
            y,
            z,
        )

    static = list(fresh(0))
    run(static)  # warm-up outside the capture
    torch.xpu.synchronize()
    graph = torch.xpu.XPUGraph()
    with torch.xpu.graph(graph):
        captured = run(static)
    new = fresh(1)
    for dst, src in zip(static, new):
        dst.copy_(src)
    graph.replay()
    torch.xpu.synchronize()
    for got, want in zip(captured, run(new)):
        assert_exact(got, want)


def test_non_finite_rows_follow_eager():
    """inf / nan in a row spread the same way as in eager (mean -> inf or nan), and other rows are untouched."""
    torch.manual_seed(51)
    x, _, _, weight, _, scale = make(1, 64, 3840)
    x[0, 3, 7] = float("inf")
    x[0, 9, 100] = float("nan")
    out = rmsnorm_scale(x, weight, scale, EPS)
    ref = eager_scale(x, weight, scale)
    torch.testing.assert_close(out, ref, rtol=0, atol=0, equal_nan=True)


def valid_args(hidden=128, rows=(2, 8), eps=EPS):
    x, gate, residual, weight, next_weight, scale = make(rows[0], rows[1], hidden)
    return dict(
        x=x,
        gate=gate,
        residual=residual,
        weight=weight,
        next_weight=next_weight,
        scale=scale,
        eps=eps,
    )


CALLS = {
    "scale": lambda a, **k: rmsnorm_scale(
        a["x"], a["weight"], a["scale"], a["eps"], **k
    ),
    "gate": lambda a, **k: rmsnorm_tanh_gate_residual(
        a["x"], a["gate"], a["residual"], a["weight"], a["eps"], **k
    ),
    "chain": lambda a, **k: rmsnorm_tanh_gate_residual_rmsnorm_scale(
        a["x"],
        a["gate"],
        a["residual"],
        a["weight"],
        a["next_weight"],
        a["scale"],
        a["eps"],
        **k,
    ),
}
EVERY = ("scale", "gate", "chain")


def _noncontiguous(t, last):
    base = torch.zeros(*t.shape[:-1], last * 2, device=t.device, dtype=t.dtype)
    return base[..., ::2]


# (id, ops that must reject, builder of the ONE changed condition -> overrides, expected message)
def _cases():
    a = valid_args()
    x, gate, residual, weight, next_weight, scale = (
        a[k] for k in ("x", "gate", "residual", "weight", "next_weight", "scale")
    )
    cpu = lambda t: t.cpu()
    return [
        ("x-dtype", EVERY, dict(x=x.float()), "x must have dtype"),
        ("x-not-contiguous", EVERY, dict(x=x.transpose(0, 1)), "x must be contiguous"),
        ("x-rank-1", EVERY, dict(x=x.view(-1)), "at least 2 dims"),
        ("x-cpu", EVERY, dict(x=cpu(x)), "must be on XPU"),
        ("weight-dtype", EVERY, dict(weight=weight.float()), "weight must have dtype"),
        (
            "weight-numel",
            EVERY,
            dict(weight=weight[:64].contiguous()),
            "weight must be",
        ),
        ("weight-rank-2", EVERY, dict(weight=weight.view(1, -1)), "weight must be"),
        ("weight-cpu", EVERY, dict(weight=cpu(weight)), "must be on"),
        ("eps-zero", EVERY, dict(eps=0.0), "eps must be positive"),
        ("eps-negative", EVERY, dict(eps=-1e-5), "eps must be positive"),
        ("eps-nan", EVERY, dict(eps=float("nan")), "eps must be positive"),
        ("eps-inf", EVERY, dict(eps=float("inf")), "eps must be positive"),
        (
            "scale-dtype",
            ("scale", "chain"),
            dict(scale=scale.float()),
            "modulation must have dtype",
        ),
        (
            "scale-hidden",
            ("scale", "chain"),
            dict(scale=scale[..., :64].contiguous()),
            "must end in hidden",
        ),
        (
            "scale-rows",
            ("scale", "chain"),
            dict(scale=torch.zeros(3, 1, 128, device="xpu", dtype=torch.bfloat16)),
            "leading dims",
        ),
        ("scale-cpu", ("scale", "chain"), dict(scale=cpu(scale)), "must be on"),
        (
            "scale-not-contiguous",
            ("scale", "chain"),
            dict(scale=_noncontiguous(scale, 128)),
            "must be contiguous",
        ),
        (
            "gate-dtype",
            ("gate", "chain"),
            dict(gate=gate.float()),
            "modulation must have dtype",
        ),
        (
            "gate-hidden",
            ("gate", "chain"),
            dict(gate=gate[..., :64].contiguous()),
            "must end in hidden",
        ),
        (
            "gate-rows",
            ("gate", "chain"),
            dict(gate=torch.zeros(3, 1, 128, device="xpu", dtype=torch.bfloat16)),
            "leading dims",
        ),
        ("gate-cpu", ("gate", "chain"), dict(gate=cpu(gate)), "must be on"),
        (
            "residual-dtype",
            ("gate", "chain"),
            dict(residual=residual.float()),
            "residual must have dtype",
        ),
        (
            "residual-shape",
            ("gate", "chain"),
            dict(residual=residual[:, :4].contiguous()),
            "same shape",
        ),
        ("residual-cpu", ("gate", "chain"), dict(residual=cpu(residual)), "must be on"),
        (
            "residual-not-contiguous",
            ("gate", "chain"),
            dict(residual=residual.transpose(0, 1)),
            "must be contiguous|same shape",
        ),
        (
            "next-weight-dtype",
            ("chain",),
            dict(next_weight=next_weight.float()),
            "next_weight must have dtype",
        ),
        (
            "next-weight-numel",
            ("chain",),
            dict(next_weight=next_weight[:64].contiguous()),
            "next_weight must be",
        ),
        (
            "next-weight-cpu",
            ("chain",),
            dict(next_weight=cpu(next_weight)),
            "must be on",
        ),
    ]


NEGATIVE = [(c[0], op, c[2], c[3]) for c in _cases() for op in c[1]]


@pytest.mark.parametrize(
    "name,op,override,message", NEGATIVE, ids=[f"{n}-{o}" for n, o, _, _ in NEGATIVE]
)
def test_rejects_one_bad_condition(name, op, override, message):
    """Each case starts from a valid call and changes exactly one thing; the same call without it succeeds."""
    args = valid_args()
    CALLS[op](args)  # the unmodified call is valid
    args.update(override)
    with pytest.raises((RuntimeError, ValueError), match=message):
        CALLS[op](args)


@pytest.mark.parametrize("hidden", [0, 8193])
@pytest.mark.parametrize("op", EVERY)
def test_rejects_hidden_out_of_range(op, hidden):
    args = valid_args(hidden=hidden)
    with pytest.raises((RuntimeError, ValueError), match="hidden must be in"):
        CALLS[op](args)


def test_the_largest_hidden_is_accepted():
    args = valid_args(hidden=8192, rows=(1, 33))
    out = rmsnorm_scale(args["x"], args["weight"], args["scale"], EPS)
    assert_exact(out, eager_scale(args["x"], args["weight"], args["scale"]))


@pytest.mark.parametrize("hidden", [256, 384, 640, 1920, 3840, 4096, 6144, 8192])
@pytest.mark.parametrize("batch,seq_len", EXACT_ROWS)
def test_fp32_norm_bit_exact_vs_autocast_eager(batch, seq_len, hidden):
    """fp32_norm=True is the chain as eager runs it under autocast: FP32 norm, one rounding, BF16 `* scale`.

    Bit-exact on torch < 2.16; from 2.16 within utils.assert_matches_eager_norm's rounding bounds.
    """
    torch.manual_seed(hidden * 11 + seq_len)
    for maker in (make, make_with_outliers):
        x, gate, residual, weight, next_weight, scale = maker(batch, seq_len, hidden)
        assert_matches_eager_norm(
            rmsnorm_scale(x, weight, scale, EPS, fp32_norm=True),
            autocast_scale(x, weight, scale),
        )
        y_ref = autocast_gate_residual(x, gate, residual, weight)
        assert_matches_eager_norm(
            rmsnorm_tanh_gate_residual(x, gate, residual, weight, EPS, fp32_norm=True),
            y_ref,
            after_add=True,
        )
        y, z = rmsnorm_tanh_gate_residual_rmsnorm_scale(
            x, gate, residual, weight, next_weight, scale, EPS, fp32_norm=True
        )
        assert_matches_eager_norm(y, y_ref, after_add=True)
        # z follows from the kernel's own y, so the second norm is checked on its input
        assert_matches_eager_norm(z, autocast_scale(y, next_weight, scale))


@pytest.mark.parametrize(
    "seq_len,hidden", [(1, 3840), (7, 3840), (31, 3840), (2048, 128)]
)
def test_fp32_norm_outside_the_exact_shapes_is_close_to_autocast_eager(seq_len, hidden):
    """Fewer than 32 rows, or a single 128-wide chunk: torch-xpu reduces differently, so only rounding-level agreement."""
    torch.manual_seed(71)
    x, _, _, weight, _, scale = make(1, seq_len, hidden)
    assert_matches_eager(
        rmsnorm_scale(x, weight, scale, EPS, fp32_norm=True),
        autocast_scale(x, weight, scale),
    )


def test_fp32_norm_differs_from_the_bf16_chain():
    """The two chains are different arithmetic: the flag is not a no-op."""
    torch.manual_seed(72)
    x, _, _, weight, _, scale = make(1, 256, 3840)
    assert not torch.equal(
        rmsnorm_scale(x, weight, scale, EPS, fp32_norm=True),
        rmsnorm_scale(x, weight, scale, EPS),
    )


@pytest.mark.parametrize("op", EVERY)
def test_fp32_norm_rejects_hidden_not_a_multiple_of_128(op):
    args = valid_args(hidden=130)
    CALLS[op](args)  # the BF16 chain takes any hidden
    with pytest.raises((RuntimeError, ValueError), match="multiple of 128"):
        CALLS[op](args, fp32_norm=True)


@pytest.mark.parametrize("op", EVERY)
def test_fp32_norm_rejects_misaligned_operands(op):
    args = valid_args(hidden=256, rows=(1, 33))
    args["x"] = torch.randn(1 + 33 * 256, device="xpu").bfloat16()[1:].view(1, 33, 256)
    CALLS[op](args)  # the BF16 chain handles an unaligned view
    with pytest.raises((RuntimeError, ValueError), match="aligned"):
        CALLS[op](args, fp32_norm=True)


@pytest.mark.parametrize("rows", [0, 4])
@pytest.mark.parametrize("op", EVERY)
def test_fp32_norm_hidden_is_checked_for_empty_x_too(op, rows):
    args = valid_args(hidden=130, rows=(1, 4))
    if rows == 0:
        args["x"] = args["x"][:, :0]
        args["residual"] = args["residual"][:, :0]
    CALLS[op](args)  # the BF16 chain takes it
    with pytest.raises((RuntimeError, ValueError), match="multiple of 128"):
        CALLS[op](args, fp32_norm=True)
