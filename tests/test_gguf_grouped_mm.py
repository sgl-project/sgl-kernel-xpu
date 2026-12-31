import numpy as np
import pytest
import torch
from gguf_utils import (
    BLOCK_BYTES,
    BLOCK_VALUES,
    FORMATS,
    assert_matmul_close,
    at_byte_offset,
    op,
    prepare,
    random_raw,
)

pytestmark = [
    pytest.mark.skipif(not torch.xpu.is_available(), reason="XPU required"),
    pytest.mark.arch("xe20"),
]


def grouped_op(fmt):
    return getattr(torch.ops.sgl_kernel, f"gguf_{fmt}_grouped_mm")


def experts_raw(fmt, experts, n, k, seed):
    """The raw blocks of E experts, stacked as one [E * N, ..] matrix."""
    return random_raw(fmt, experts * n, k, seed=seed)


def inputs(total, k, dtype, seed, device="xpu"):
    gen = torch.Generator().manual_seed(seed)
    return (torch.randn((total, k), generator=gen) * 0.5).to(dtype).to(device)


def check_experts(actual, x, fmt, raw, rows, n):
    """Each expert's output rows against its own raw rows."""
    start = 0
    for e, count in enumerate(rows):
        if count:
            assert_matmul_close(
                actual[start : start + count].cpu(),
                x[start : start + count].cpu(),
                fmt,
                raw[e * n : (e + 1) * n],
                weight_rounded=True,
            )
        start += count


def device_rows(rows):
    return torch.tensor(rows, dtype=torch.int32, device="xpu")


# (experts, N, K, rows per expert): every launch policy of select_w4a16_policy_id
# (w4a16_launch_policy.hpp), N tails, empty experts, one- and three-block K,
# several experts, whose B surfaces are extended to whole tiles into the next
# expert's rows, and work stealing.
STEAL_ROWS = [100, 0, 257, 64, 1, 190, 300, 40]
CASES = [
    (1, 64, 512, [1]),  # m_8_n_64
    (1, 64, 512, [9]),  # m_16_n_64
    (1, 128, 768, [30]),  # m_32_n_64
    (1, 256, 512, [65]),  # m_64_n_128
    (1, 320, 512, [65]),  # m_64_n_128_skip (N tail 64)
    (1, 512, 1280, [100]),  # m_64_n_256
    (1, 2176, 1280, [65]),  # m_64_n_256_skip (N tail 128)
    (1, 1288, 1280, [65]),  # m_64_n_256_skip (N tail 8)
    (3, 96, 512, [1, 30, 5]),  # several experts, N tail 32
    (4, 64, 768, [0, 17, 0, 3]),  # empty experts
    (2, 128, 256, [40, 90]),  # one-block K
    (2, 224, 512, [70, 70]),  # m_64_n_128, B rows extended into the next expert
    (3, 320, 512, [70, 65, 80]),  # m_64_n_128_skip, several experts
    (2, 1312, 1280, [65, 65]),  # m_64_n_256_skip, several experts
    (1, 8, 512, [1]),  # narrowest N
    (2, 32, 512, [40, 40]),  # narrowest N with several experts
    # More tiles than the persistent launch has work-groups (on a 32-Xe-core GPU:
    # 256 for the M = 8 tiles, 128 for m_64_n_128, 64 for m_64_n_256), so most
    # tiles are stolen. A tile row holds 31 or 15 N tiles, not a multiple of
    # m_64_n_128's steal chunk of 4, so chunks cross tile rows and experts.
    (32, 1984, 256, [8, 0, 16, 3] * 8),  # m_8_n_64, 992 tiles
    (8, 1920, 512, STEAL_ROWS),  # m_64_n_128, 270 tiles
    (8, 1984, 512, STEAL_ROWS),  # m_64_n_128_skip, 288 tiles
    (8, 2048, 1280, STEAL_ROWS),  # m_64_n_256, 144 tiles
]


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize("experts, n, k, rows", CASES)
def test_grouped_mm_matches_reference(fmt, dtype, experts, n, k, rows):
    raw = experts_raw(fmt, experts, n, k, seed=n + k + sum(rows))
    x = inputs(sum(rows), k, dtype, seed=k)
    actual = op(fmt, "grouped_mm")(x, prepare(fmt, raw), device_rows(rows))
    assert actual.shape == (sum(rows), n) and actual.dtype == dtype
    check_experts(actual, x, fmt, raw, rows, n)


@pytest.mark.parametrize("k", [32, 64, 96, 160])
def test_q8_0_grouped_mm_short_k(k):
    """Q8_0 K below a K-quant block, down to one block."""
    raw = experts_raw("q8_0", 2, 64, k, seed=k)
    x = inputs(40, k, torch.bfloat16, seed=k)
    actual = op("q8_0", "grouped_mm")(x, prepare("q8_0", raw), device_rows([15, 25]))
    check_experts(actual, x, "q8_0", raw, [15, 25], 64)


@pytest.mark.parametrize("fmt", FORMATS)
def test_grouped_mm_clamps_rows_per_expert(fmt):
    """Counts that do not add up to total_m: the running sum is clamped to it (a
    negative count is 0), and output rows past the sum keep their contents."""
    experts, n, k, total = 3, 64, 512, 40
    raw = experts_raw(fmt, experts, n, k, seed=1)
    planes = [p.view(experts, n, -1) for p in prepare(fmt, raw).planes]
    x = inputs(total, k, torch.bfloat16, seed=1)
    for counts, effective in [
        ([10, -5, 50], [10, 0, 30]),  # past total_m: the last expert is cut
        ([10, 12, 3], [10, 12, 3]),  # short of total_m: rows 25.. untouched
    ]:
        out = torch.full((total, n), 7.0, dtype=torch.bfloat16, device="xpu")
        grouped_op(fmt)(out, x, *planes, device_rows(counts))
        check_experts(out, x, fmt, raw, effective, n)
        assert bool((out[sum(effective) :] == 7.0).all())


def near_bound_raw(fmt, n, k, seed):
    """K-quant blocks whose group scales and minimums sit at the FP16 bound of
    gguf.py (the largest d, dmin and scale codes it allows), with codes kept to
    the two that leave the weight finite in FP16, one of them scaled by 0."""
    rng = np.random.default_rng(seed)
    blocks = k // BLOCK_VALUES[fmt]
    raw = np.zeros((n, blocks, BLOCK_BYTES[fmt]), dtype=np.uint8)
    nibbles = rng.choice(np.array([0x00, 0x01, 0x10, 0x11], dtype=np.uint8), raw.shape)
    if fmt == "q6_k":
        # q = nibble + 32 (high bits 2): q - 32 is 0 or 1, times d * -128.
        raw[..., :128] = nibbles[..., :128]
        raw[..., 128:192] = 0xAA
        raw[..., 192:208] = np.int8(-128).view(np.uint8)
        d = np.float16(511.75)  # 511.75 * 128 = 65504, the largest finite FP16
        raw[..., 208:210] = np.array([d]).view(np.uint8)
    else:
        # All 6-bit scale and minimum codes 63; q = nibble (no high bits) is 0
        # or 1, so the weight is 0 * scale - min or scale - min.
        d = np.float16(1039)  # 1039 * 63 = 65457 < 65504
        raw[..., 0:4] = np.array([d, d]).view(np.uint8)
        raw[..., 4:16] = 0xFF
        start = 48 if fmt == "q5_k" else 16
        raw[..., start:] = nibbles[..., start:]
    return raw.reshape(n, -1)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("fmt", ["q4_k", "q5_k", "q6_k"])
@pytest.mark.parametrize("rows", [[5], [40, 30]])  # an M = 8 tile and larger ones
def test_grouped_mm_scales_near_fp16_bound(fmt, dtype, rows):
    """Group scales and minimums just inside the FP16 bound: the FP16 decode must
    stay finite, also for the code scaled by 0."""
    experts, n, k = len(rows), 64, 512
    raw = near_bound_raw(fmt, experts * n, k, seed=len(rows))
    # Weights up to 65504 in magnitude; small inputs keep the output in FP16.
    x = inputs(sum(rows), k, dtype, seed=2) * 2.0**-10
    actual = op(fmt, "grouped_mm")(x, prepare(fmt, raw), device_rows(rows))
    assert bool(actual.isfinite().all())
    check_experts(actual, x, fmt, raw, rows, n)


# (experts, N, K, rows at capture, rows at replay): the launch policy is chosen on
# the host from total_m, so a replay with another split of the same total keeps
# the captured policy while the kernel reads the new rows_per_expert.
GRAPH_CASES = [
    (1, 64, 512, [1], [1]),
    (3, 128, 768, [20, 20, 20], [35, 5, 20]),
    (2, 512, 1280, [100, 100], [40, 160]),
    (4, 64, 768, [5, 0, 9, 2], [0, 7, 7, 2]),
    # Stolen tiles (see CASES): a counter not reset per replay would skip them.
    (8, 1920, 512, STEAL_ROWS, STEAL_ROWS[::-1]),
]


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize("experts, n, k, rows_capture, rows_replay", GRAPH_CASES)
def test_grouped_mm_graph_replay(fmt, dtype, experts, n, k, rows_capture, rows_replay):
    """Targets: a host-device sync that breaks graph capture, a work-stealing
    counter that is not reset per replay, and a replay that does not follow the
    new input and rows_per_expert."""
    raw = experts_raw(fmt, experts, n, k, seed=n + k)
    weight = prepare(fmt, raw)
    total = sum(rows_capture)
    assert sum(rows_replay) == total
    x = torch.empty((total, k), dtype=dtype, device="xpu")
    rows = device_rows(rows_capture)
    grouped_mm = op(fmt, "grouped_mm")
    grouped_mm(x, weight, rows)  # warm up outside the capture
    torch.xpu.synchronize()

    graph = torch.xpu.XPUGraph()
    with torch.xpu.graph(graph):
        output = grouped_mm(x, weight, rows)

    for step, counts in enumerate([rows_capture, rows_replay, rows_capture]):
        x.copy_(inputs(total, k, dtype, seed=100 + step))
        rows.copy_(device_rows(counts))
        graph.replay()
        torch.xpu.synchronize()
        # Same kernel, same policy: the eager call must be bit-identical.
        eager = grouped_mm(x, weight, rows.clone())
        torch.testing.assert_close(output, eager, rtol=0, atol=0)
        check_experts(output, x, fmt, raw, counts, n)


@pytest.mark.parametrize("fmt", FORMATS)
def test_grouped_mm_without_rows(fmt):
    weight = prepare(fmt, experts_raw(fmt, 2, 64, 512, seed=0))
    x = torch.empty((0, 512), dtype=torch.bfloat16, device="xpu")
    out = op(fmt, "grouped_mm")(x, weight, device_rows([0, 0]))
    assert out.shape == (0, 64)


@pytest.mark.parametrize("fmt", FORMATS)
def test_grouped_mm_rejects_bad_input(fmt):
    experts, n, k = 2, 64, 512
    planes = [
        p.view(experts, n, -1)
        for p in prepare(fmt, experts_raw(fmt, experts, n, k, seed=0)).planes
    ]
    x = torch.zeros((4, k), dtype=torch.bfloat16, device="xpu")
    rows = device_rows([1, 3])
    out = torch.empty((4, n), dtype=torch.bfloat16, device="xpu")
    grouped_mm = grouped_op(fmt)

    def rejects(match, output, input, planes, rows):
        with pytest.raises(RuntimeError, match=match):
            grouped_mm(output, input, *planes, rows)

    rejects("multiple of", out, x[:, : k - 16].contiguous(), planes, rows)  # K
    rejects("contiguous XPU", out, x.cpu(), planes, rows)
    rejects(
        "contiguous XPU", out, torch.zeros_like(x.repeat(1, 2))[:, :k], planes, rows
    )
    for bad_n, match in ((12, "multiple of 8"), (40, "multiple of 32")):
        narrow = [
            torch.zeros((experts, bad_n) + p.shape[2:], dtype=p.dtype, device="xpu")
            for p in planes
        ]
        rejects(match, out[:, :bad_n].contiguous(), x, narrow, rows)
    rejects(
        "must be \\[E, N",
        out,
        torch.zeros((4, 256), dtype=x.dtype, device="xpu"),
        planes,
        rows,
    )
    rejects("FP16 or BF16", out, x.float(), planes, rows)
    rejects("output must be", out.half(), x, planes, rows)
    rejects("output must be", out[:, :32].contiguous(), x, planes, rows)
    rejects("rows_per_expert", out, x, planes, rows.long())
    rejects("rows_per_expert", out, x, planes, device_rows([4]))
    rejects("rows_per_expert", out, x, planes, rows.cpu())
    rejects("weights must be", out, x, [p[0] for p in planes], rows)
    rejects("must be \\[E, N", out, x, [planes[0]] + [p[:1] for p in planes[1:]], rows)
    wide = torch.zeros(
        (experts, n, 2 * planes[0].shape[2]), dtype=planes[0].dtype, device="xpu"
    )
    rejects("contiguous", out, x, [wide[..., : planes[0].shape[2]]] + planes[1:], rows)
    # Every operand moves through 2D block messages or vector loads.
    rejects("aligned", out, at_byte_offset(x, 2), planes, rows)
    rejects("aligned", at_byte_offset(out, 2), x, planes, rows)
    for i, plane in enumerate(planes):
        bad = list(planes)
        bad[i] = at_byte_offset(plane, plane.element_size())
        rejects("aligned", out, x, bad, rows)
    # A written tensor must not alias a read one.
    same = torch.zeros((4, k), dtype=torch.bfloat16, device="xpu")
    rejects("alias", same.view(-1)[: 4 * n].view(4, n), same, planes, rows)
    shared = torch.zeros(2 * n, dtype=torch.int32, device="xpu")
    rejects("alias", shared.view(torch.bfloat16).view(4, n), x, planes, shared[:2])
    buffer = torch.zeros(planes[0].numel(), dtype=planes[0].dtype, device="xpu")
    in_plane = buffer.view(torch.uint8)[: out.numel() * 2].view(torch.bfloat16)
    rejects(
        "must not alias output",
        in_plane.view(4, n),
        x,
        [buffer.view(planes[0].shape)] + planes[1:],
        rows,
    )


@pytest.mark.parametrize("fmt", FORMATS)
def test_grouped_mm_wrapper_checks_weight(fmt):
    raw = experts_raw(fmt, 2, 64, 512, seed=0)
    weight = prepare(fmt, raw)
    x = torch.zeros((4, 512), dtype=torch.bfloat16, device="xpu")
    with pytest.raises(ValueError, match="split into 3 experts"):
        op(fmt, "grouped_mm")(x, weight, device_rows([1, 1, 2]))
    split = weight._replace(
        planes=tuple(
            p.view(128, 2, -1).transpose(0, 1).contiguous() for p in weight.planes
        )
    )
    with pytest.raises(ValueError, match="split-K"):
        op(fmt, "grouped_mm")(x, split, device_rows([2, 2]))
    other = "q4_k" if fmt != "q4_k" else "q8_0"
    with pytest.raises(ValueError, match=f"expected a {other} weight"):
        op(other, "grouped_mm")(x, weight, device_rows([2, 2]))
