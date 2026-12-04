import pytest
import torch
from gguf_utils import (
    FORMATS,
    assert_matmul_close,
    op,
    prepare,
    random_raw,
    reference_weight,
)

pytestmark = [
    pytest.mark.skipif(not torch.xpu.is_available(), reason="XPU required"),
    pytest.mark.arch("xe20"),
]

# (experts, N, K, rows per expert): every launch policy of
# select_policy_id (GroupGemmGGUFXe20.cpp), N tails, empty experts, one- and
# three-block K, several experts with tile-aligned (row-extended) B surfaces.
CASES = [
    (1, 64, 512, [1]),  # m_8_n_64
    (1, 64, 512, [9]),  # m_16_n_64
    (1, 128, 768, [30]),  # m_32_n_64
    (1, 256, 512, [65]),  # m_64_n_128
    (1, 320, 512, [65]),  # m_64_n_128_skip (N tail 64)
    (1, 512, 1280, [100]),  # m_64_n_256
    (1, 2176, 1280, [65]),  # m_64_n_256_skip (N tail 128)
    (1, 1288, 1280, [65]),  # m_64_n_256_skip (N tail 8)
    (3, 72, 512, [1, 30, 5]),  # several experts, N tail 8
    (4, 64, 768, [0, 17, 0, 3]),  # empty experts
    (2, 128, 256, [40, 90]),  # one-block K
    (2, 200, 512, [70, 70]),  # m_64_n_128 with B rows extended into the next expert
    (3, 320, 512, [70, 65, 80]),  # m_64_n_128_skip, several experts
    (2, 1288, 1280, [65, 65]),  # m_64_n_256_skip, several experts
    (1, 8, 512, [1]),  # narrowest N
    (2, 24, 512, [40, 40]),  # narrow N, several experts
]


def _expert_raw(fmt, experts, n, k, seed):
    return [random_raw(fmt, n, k, seed=seed + e) for e in range(experts)]


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize("experts, n, k, rows", CASES)
def test_grouped_mm_matches_reference(fmt, dtype, experts, n, k, rows):
    raws = _expert_raw(fmt, experts, n, k, seed=n + k + sum(rows))
    planes = [torch.stack(p) for p in zip(*(prepare(fmt, raw) for raw in raws))]
    x = (
        torch.randn(
            (sum(rows), k), dtype=dtype, generator=torch.Generator().manual_seed(k)
        )
        * 0.5
    )
    rows_per_expert = torch.tensor(rows, dtype=torch.int32, device="xpu")
    actual = op(fmt, "grouped_mm")(x.to("xpu"), *planes, rows_per_expert).cpu()

    start = 0
    for rows_e, raw in zip(rows, raws):
        if rows_e:
            assert_matmul_close(
                actual[start : start + rows_e],
                x[start : start + rows_e],
                reference_weight(fmt, raw),
                weight_rounded=True,
            )
        start += rows_e


# (experts, N, K, rows at capture, rows at replay): the launch policy is chosen on the
# host from the total rows, so a replay with another split of the same total keeps the
# captured policy while the kernel reads the new rows_per_expert from the device.
GRAPH_CASES = [
    (1, 64, 512, [1], [1]),
    (3, 128, 768, [20, 20, 20], [35, 5, 20]),
    (2, 512, 1280, [100, 100], [40, 160]),
    (4, 64, 768, [5, 0, 9, 2], [0, 7, 7, 2]),
]


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize("experts, n, k, rows_capture, rows_replay", GRAPH_CASES)
def test_grouped_mm_graph_replay(fmt, dtype, experts, n, k, rows_capture, rows_replay):
    """Targets: a host-device sync or workspace allocation that breaks graph capture,
    and a replay that does not follow the new activations / rows_per_expert."""
    raws = _expert_raw(fmt, experts, n, k, seed=n + k)
    planes = [torch.stack(p) for p in zip(*(prepare(fmt, raw) for raw in raws))]
    weights = [reference_weight(fmt, raw) for raw in raws]
    total = sum(rows_capture)
    assert sum(rows_replay) == total
    x = torch.empty((total, k), dtype=dtype, device="xpu")
    rows_per_expert = torch.tensor(rows_capture, dtype=torch.int32, device="xpu")
    grouped_mm = op(fmt, "grouped_mm")
    x.normal_()
    grouped_mm(x, *planes, rows_per_expert)  # warm up outside the capture
    torch.xpu.synchronize()

    graph = torch.xpu.XPUGraph()
    with torch.xpu.graph(graph):
        output = grouped_mm(x, *planes, rows_per_expert)

    for step, rows in enumerate([rows_capture, rows_replay, rows_capture]):
        generator = torch.Generator().manual_seed(100 + step)
        x.copy_(torch.randn((total, k), dtype=dtype, generator=generator) * 0.5)
        rows_per_expert.copy_(torch.tensor(rows, dtype=torch.int32))
        graph.replay()
        torch.xpu.synchronize()
        # Same kernel, same policy: the eager call must be bit-identical.
        eager = grouped_mm(x, *planes, rows_per_expert.clone())
        torch.testing.assert_close(output.cpu(), eager.cpu(), rtol=0, atol=0)
        start = 0
        for rows_e, weight in zip(rows, weights):
            if rows_e:
                assert_matmul_close(
                    output.cpu()[start : start + rows_e],
                    x.cpu()[start : start + rows_e],
                    weight,
                    weight_rounded=True,
                )
            start += rows_e


@pytest.mark.parametrize("fmt", FORMATS)
def test_grouped_mm_without_rows(fmt):
    planes = [p.unsqueeze(0) for p in prepare(fmt, random_raw(fmt, 64, 512, seed=0))]
    x = torch.empty((0, 512), dtype=torch.bfloat16, device="xpu")
    out = op(fmt, "grouped_mm")(
        x, *planes, torch.zeros(1, dtype=torch.int32, device="xpu")
    )
    assert out.shape == (0, 64)


@pytest.mark.parametrize("k", [64, 96, 160])
def test_q8_0_grouped_mm_short_k(k):
    raw = random_raw("q8_0", 64, k, seed=k)
    planes = [p.unsqueeze(0) for p in prepare("q8_0", raw)]
    x = torch.randn(
        (40, k), dtype=torch.bfloat16, generator=torch.Generator().manual_seed(k)
    )
    actual = op("q8_0", "grouped_mm")(
        x.to("xpu"), *planes, torch.tensor([40], dtype=torch.int32, device="xpu")
    )
    assert_matmul_close(
        actual.cpu(), x, reference_weight("q8_0", raw), weight_rounded=True
    )


def test_q8_0_grouped_mm_rejects_k_32():
    planes = [
        p.unsqueeze(0) for p in prepare("q8_0", random_raw("q8_0", 64, 32, seed=0))
    ]
    x = torch.zeros((4, 32), dtype=torch.bfloat16, device="xpu")
    with pytest.raises(RuntimeError, match="at least 64"):
        op("q8_0", "grouped_mm")(
            x, *planes, torch.tensor([4], dtype=torch.int32, device="xpu")
        )


def _same_dtype_misaligned(t: torch.Tensor) -> torch.Tensor:
    flat = torch.empty(t.numel() + 1, dtype=t.dtype, device=t.device)
    view = flat[1:].view(t.shape)
    view.copy_(t)
    return view


def _misaligned(t: torch.Tensor) -> torch.Tensor:
    flat = torch.empty(
        t.numel() * t.element_size() + 1, dtype=torch.uint8, device=t.device
    )
    view = flat[1:].view(t.dtype).view(t.shape)
    view.copy_(t)
    return view


@pytest.mark.parametrize("fmt", FORMATS)
def test_grouped_mm_rejects_bad_input(fmt):
    planes = [p.unsqueeze(0) for p in prepare(fmt, random_raw(fmt, 64, 512, seed=0))]
    x = torch.zeros((4, 512), dtype=torch.bfloat16, device="xpu")
    rows = torch.tensor([4], dtype=torch.int32, device="xpu")
    grouped_mm = getattr(torch.ops.sgl_kernel, f"gguf_{fmt}_grouped_mm")
    out = torch.empty((4, 64), dtype=torch.bfloat16, device="xpu")
    with pytest.raises(RuntimeError):
        grouped_mm(out, x[:, :256], *planes, rows, 1)  # K does not match the planes
    with pytest.raises(RuntimeError):
        grouped_mm(out, x, *planes, rows.long(), 1)  # rows dtype
    with pytest.raises(RuntimeError):
        grouped_mm(out, x, *planes, rows, 2)  # expert count
    with pytest.raises(RuntimeError):
        grouped_mm(out, x.float(), *planes, rows, 1)  # activation dtype
    # Activations and output are moved with 2D block messages too.
    with pytest.raises(RuntimeError, match="aligned"):
        grouped_mm(out, _same_dtype_misaligned(x), *planes, rows, 1)
    with pytest.raises(RuntimeError, match="aligned"):
        grouped_mm(_same_dtype_misaligned(out), x, *planes, rows, 1)
    for i in range(len(planes)):
        if planes[i].element_size() != 1:
            continue  # a byte offset cannot be viewed as a wider dtype
        bad = list(planes)
        bad[i] = _misaligned(planes[i])
        with pytest.raises(RuntimeError, match="aligned"):
            grouped_mm(out, x, *bad, rows, 1)
