import itertools
import sys

import pytest
import torch
from sgl_kernel import prepare_moe_input, remap_hidden_states, scatter_tokens_to_experts


def _remap(
    hidden_states,
    topk_ids,
    rows_per_expert,
    unpermuted_row_to_permuted_row,
    remapped_hidden_states,
    local_expert_start=0,
    permuted_row_to_route=None,
    hidden_states_scales=None,
    remapped_hidden_states_scales=None,
    expert_map=None,
    expert_scale_desc=None,
    expert_plan=None,
    total_experts_num=None,
    local_experts_num=None,
):
    """remap_hidden_states with the expert counts derived from the tensors."""
    if local_experts_num is None:
        local_experts_num = rows_per_expert.numel()
    if total_experts_num is None:
        total_experts_num = (
            expert_map.numel()
            if expert_map is not None
            else local_expert_start + local_experts_num
        )
    remap_hidden_states(
        hidden_states,
        hidden_states_scales,
        remapped_hidden_states,
        remapped_hidden_states_scales,
        expert_map,
        rows_per_expert,
        unpermuted_row_to_permuted_row,
        topk_ids,
        total_experts_num,
        local_experts_num,
        expert_scale_desc,
        expert_plan,
        local_expert_start,
        permuted_row_to_route,
    )


# ---------------------------------------------------------------------------
# remap_hidden_states
# ---------------------------------------------------------------------------


def _remap_ids(num_rows, topk, experts, routing, start=0, id_dtype=torch.int32):
    """Global expert ids on the XPU. Each token gets distinct experts."""
    if routing == "concentrated":
        ids = torch.arange(topk).expand(num_rows, topk) + start
    elif routing == "all_nonlocal":
        ids = torch.arange(topk).expand(num_rows, topk) + start + experts
    else:
        ids = torch.rand(num_rows, experts).topk(topk, dim=1).indices + start
    return ids.to(device="xpu", dtype=id_dtype).contiguous()


def _run_remap(hidden, ids, experts, start=0, with_route=False):
    num_rows, topk = ids.shape
    out = torch.empty(
        num_rows * topk, hidden.shape[1], dtype=hidden.dtype, device="xpu"
    )
    counts = torch.full((experts,), -1, dtype=torch.int32, device="xpu")
    row_map = torch.full((num_rows, topk), -5, dtype=torch.int32, device="xpu")
    route = (
        torch.full((num_rows * topk,), -7, dtype=torch.int32, device="xpu")
        if with_route
        else None
    )
    _remap(hidden, ids, counts, row_map, out, start, route)
    return counts, row_map, out, route


def _check_remap(hidden, ids, experts, start, counts, row_map, out, route):
    """Row order inside an expert is unspecified above 512 routes, so check
    the contract: counts, -1 for dropped routes, a permutation that keeps each
    route inside its expert's segment, and bit-exact copied rows."""
    num_rows, topk = ids.shape
    local = ids.long() - start
    valid = ((ids >= 0) & (local >= 0) & (local < experts)).flatten()
    local = local.flatten()[valid]
    expected = torch.bincount(local, minlength=experts)
    assert torch.equal(counts.long(), expected)
    pos_all = row_map.flatten().long()
    assert bool((pos_all[~valid] == -1).all())
    pos = pos_all[valid]
    end = expected.cumsum(0)
    assert bool(((pos >= end[local] - expected[local]) & (pos < end[local])).all())
    assert torch.equal(
        torch.bincount(pos, minlength=pos.numel()),
        torch.ones(pos.numel(), dtype=torch.int64, device="xpu"),
    )
    routes = torch.arange(num_rows * topk, device="xpu")[valid]
    # Compare the raw 16-bit patterns, chunked to bound temporary memory.
    out_bits, hidden_bits = out.view(torch.int16), hidden.view(torch.int16)
    for i in range(0, pos.numel(), 1 << 15):
        assert torch.equal(
            out_bits[pos[i : i + (1 << 15)]],
            hidden_bits[routes[i : i + (1 << 15)] // topk],
        )
    if route is not None:
        assert torch.equal(route.long()[pos], routes)
        assert bool((route[pos.numel() :] == -7).all())


@pytest.mark.parametrize(
    "dtype,num_rows,hidden_dim,topk,experts,id_dtype",
    [
        (torch.bfloat16, 1, 16, 1, 32, torch.int32),
        (torch.bfloat16, 8, 4096, 8, 256, torch.int32),
        (torch.float16, 8, 4096, 8, 256, torch.int64),
        (torch.bfloat16, 8, 8192, 8, 256, torch.int64),
        (torch.float16, 64, 264, 8, 256, torch.int32),
        (torch.bfloat16, 65, 4096, 8, 256, torch.int32),
        (torch.float16, 512, 4096, 8, 256, torch.int64),
        (torch.bfloat16, 513, 4096, 8, 256, torch.int32),
        (torch.float16, 4096, 128, 8, 256, torch.int64),
        (torch.bfloat16, 32768, 128, 8, 256, torch.int32),
    ],
)
def test_remap_hidden_states(dtype, num_rows, hidden_dim, topk, experts, id_dtype):
    torch.manual_seed(7)
    hidden = torch.randn(num_rows, hidden_dim, dtype=dtype, device="xpu")
    ids = _remap_ids(num_rows, topk, experts, "random", id_dtype=id_dtype)
    counts, row_map, out, _ = _run_remap(hidden, ids, experts)
    _check_remap(hidden, ids, experts, 0, counts, row_map, out, None)


@pytest.mark.parametrize(
    "dtype,num_rows,hidden_dim,topk,routing,id_dtype",
    [
        (torch.bfloat16, 1, 16, 1, "random", torch.int32),
        (torch.float16, 32, 128, 8, "random", torch.int64),
        (torch.bfloat16, 512, 4224, 10, "random", torch.int32),
        (torch.float16, 512, 4224, 10, "random", torch.int64),
        (torch.bfloat16, 513, 4224, 10, "random", torch.int64),
        (torch.float16, 513, 4224, 10, "random", torch.int32),
        (torch.bfloat16, 1024, 4096, 8, "random", torch.int32),
        (torch.float16, 1025, 4128, 10, "random", torch.int64),
        (torch.bfloat16, 513, 4224, 10, "all_nonlocal", torch.int32),
        (torch.float16, 1025, 128, 8, "all_nonlocal", torch.int64),
        (torch.bfloat16, 1025, 4096, 1, "concentrated", torch.int64),
    ],
)
def test_remap_hidden_states_copy_edges(
    dtype, num_rows, hidden_dim, topk, routing, id_dtype
):
    torch.manual_seed(7)
    experts = 32
    hidden = torch.randn(num_rows, hidden_dim, dtype=dtype, device="xpu")
    ids = _remap_ids(num_rows, topk, experts, routing, id_dtype=id_dtype)
    counts, row_map, out, _ = _run_remap(hidden, ids, experts)
    _check_remap(hidden, ids, experts, 0, counts, row_map, out, None)


@pytest.mark.parametrize(
    "num_rows,id_dtype",
    [(1, torch.int32), (8, torch.int64), (513, torch.int32), (513, torch.int64)],
)
def test_remap_hidden_states_ignores_negative_ids(num_rows, id_dtype):
    hidden_dim, topk = 128, 2
    hidden = torch.randn(num_rows, hidden_dim, dtype=torch.bfloat16, device="xpu")
    ids = torch.full((num_rows, topk), -1, dtype=id_dtype, device="xpu")
    ids[0] = torch.tensor([0, 1], dtype=id_dtype, device="xpu")
    counts, row_map, out, _ = _run_remap(hidden, ids, 1)
    assert counts.cpu().tolist() == [1]
    assert row_map[0].cpu().tolist() == [0, -1]
    assert bool((row_map[1:] == -1).all())
    assert torch.equal(out[0], hidden[0])


@pytest.mark.parametrize(
    "dtype,num_rows,id_dtype",
    [
        (torch.bfloat16, 1, torch.int32),
        (torch.float16, 8, torch.int64),
        (torch.bfloat16, 65, torch.int64),
        (torch.float16, 513, torch.int32),
    ],
)
def test_remap_hidden_states_contiguous_expert_shard(dtype, num_rows, id_dtype):
    """Nonzero global offset, repeated routes, and ids outside the shard."""
    torch.manual_seed(31)
    start, experts, topk, hidden_dim = 129, 7, 8, 128
    hidden = torch.randn(num_rows, hidden_dim, dtype=dtype, device="xpu")
    ids = torch.randint(start - 2, start + experts + 2, (num_rows, topk))
    ids[0] = torch.tensor([-1, 0, start - 1, start, start, start + 6, start + 7, 10000])
    ids = ids.to(device="xpu", dtype=id_dtype)
    counts, row_map, out, _ = _run_remap(hidden, ids, experts, start)
    _check_remap(hidden, ids, experts, start, counts, row_map, out, None)


@pytest.mark.parametrize(
    "num_rows,id_dtype",
    [
        (1, torch.int32),
        (8, torch.int64),
        (512, torch.int32),
        (513, torch.int64),
        (4096, torch.int32),
    ],
)
def test_remap_hidden_states_permuted_row_to_route(num_rows, id_dtype):
    torch.manual_seed(11)
    start, experts = 8, 16
    hidden = torch.randn(num_rows, 128, dtype=torch.bfloat16, device="xpu")
    ids = _remap_ids(num_rows, 8, 32, "random", id_dtype=id_dtype)
    counts, row_map, out, route = _run_remap(
        hidden, ids, experts, start, with_route=True
    )
    _check_remap(hidden, ids, experts, start, counts, row_map, out, route)


@pytest.mark.parametrize(
    "dtype,num_rows,hidden_dim",
    [(torch.bfloat16, 32768, 8192), (torch.float16, 8192, 4096)],
)
def test_remap_hidden_states_overflow(dtype, num_rows, hidden_dim):
    # 262144 routes x 8192 elements reaches 2^31 elements, so the row offset
    # must be computed in 64 bits.
    torch.manual_seed(7)
    experts, topk = 128, 8
    hidden = torch.randn(num_rows, hidden_dim, dtype=dtype, device="xpu")
    ids = _remap_ids(num_rows, topk, experts, "random")
    counts, row_map, out, _ = _run_remap(hidden, ids, experts)
    _check_remap(hidden, ids, experts, 0, counts, row_map, out, None)


@pytest.mark.parametrize(
    "num_rows,topk,experts",
    [(64, 8, 256), (65, 8, 256), (1, 10, 512), (51, 10, 512), (52, 10, 512)],
)
def test_remap_hidden_states_local_count_boundary(num_rows, topk, experts):
    # The single local-count kernel handles up to 512 routes; check both sides.
    torch.manual_seed(7)
    hidden = torch.randn(num_rows, 128, dtype=torch.bfloat16, device="xpu")
    ids = _remap_ids(num_rows, topk, experts, "random")
    counts, row_map, out, _ = _run_remap(hidden, ids, experts)
    _check_remap(hidden, ids, experts, 0, counts, row_map, out, None)


def test_remap_hidden_states_empty_outputs():
    hidden = torch.empty((0, 128), dtype=torch.bfloat16, device="xpu")
    ids = torch.empty((0, 10), dtype=torch.int32, device="xpu")
    out = torch.empty((0, 128), dtype=torch.bfloat16, device="xpu")
    row_map = torch.empty((0, 10), dtype=torch.int32, device="xpu")
    counts = torch.full((512,), -1, dtype=torch.int32, device="xpu")
    _remap(hidden, ids, counts, row_map, out)
    assert bool((counts == 0).all())


@pytest.mark.parametrize(
    "dtype,num_rows,num_experts,drop_ids",
    [
        (torch.bfloat16, 8, 256, False),
        (torch.float16, 8, 256, True),
        (torch.bfloat16, 600, 64, False),
        (torch.float16, 600, 64, True),
        (torch.bfloat16, 32768, 256, False),
        (torch.float16, 32768, 256, True),
    ],
)
def test_remap_hidden_states_matches_default_path(
    dtype, num_rows, num_experts, drop_ids
):
    # start = 0 and ids in [0, E) (optionally -1) must agree with
    # prepare_moe_input + scatter_tokens_to_experts up to the order of routes
    # inside one expert.
    torch.manual_seed(5)
    top_k, hidden_dim = 8, 256
    hidden = torch.randn(num_rows, hidden_dim, dtype=dtype, device="xpu")
    ids = _remap_ids(num_rows, top_k, num_experts, "random")
    if drop_ids:
        ids[torch.rand(ids.shape, device="xpu") < 0.25] = -1
    num_routes = num_rows * top_k

    sizes1 = torch.zeros(num_experts * 3, dtype=torch.int32, device="xpu")
    sizes2 = torch.zeros(num_experts * 3, dtype=torch.int32, device="xpu")
    offsets = torch.zeros(num_experts, dtype=torch.int32, device="xpu")
    in_perm = torch.empty(num_routes, dtype=torch.int32, device="xpu")
    ref_map = torch.empty(num_routes, dtype=torch.int32, device="xpu")
    prepare_moe_input(
        ids, offsets, sizes1, sizes2, in_perm, ref_map, num_experts, hidden_dim, top_k
    )
    ref_out = torch.zeros(num_routes, hidden_dim, dtype=dtype, device="xpu")
    scatter_tokens_to_experts(hidden, ref_map, ref_out)

    counts, row_map, out, route = _run_remap(hidden, ids, num_experts, with_route=True)
    row_map = row_map.flatten()
    assert torch.equal(counts, sizes1[0::3])

    valid = ref_map >= 0
    assert torch.equal(row_map >= 0, valid)
    num_valid = int(valid.sum())
    all_routes = torch.arange(num_routes, dtype=torch.int32, device="xpu")
    ref_route = torch.empty(num_valid, dtype=torch.int32, device="xpu")
    ref_route[ref_map[valid].long()] = all_routes[valid]
    # Both maps are permutations onto the same segments but may order routes
    # of one expert differently, so compare the row multisets per segment by
    # keying each row with (segment, route).
    _check_remap(hidden, ids, num_experts, 0, counts, row_map.view_as(ids), out, route)
    segment = torch.searchsorted(
        counts.long().cumsum(0), torch.arange(num_valid, device="xpu"), right=True
    )
    key = segment * num_routes
    assert torch.equal(
        (key + route[:num_valid].long()).sort().values,
        (key + ref_route.long()).sort().values,
    )
    assert torch.equal(
        ref_out[ref_map[valid].long()].view(torch.int16),
        hidden[all_routes[valid].long() // top_k].view(torch.int16),
    )


def _valid_remap_args():
    hidden = torch.randn(2, 16, dtype=torch.bfloat16, device="xpu")
    return dict(
        hidden_states=hidden,
        topk_ids=torch.zeros(2, 2, dtype=torch.int32, device="xpu"),
        rows_per_expert=torch.zeros(4, dtype=torch.int32, device="xpu"),
        unpermuted_row_to_permuted_row=torch.zeros(
            2, 2, dtype=torch.int32, device="xpu"
        ),
        remapped_hidden_states=torch.zeros(4, 16, dtype=torch.bfloat16, device="xpu"),
        local_expert_start=0,
        permuted_row_to_route=None,
    )


def _misaligned_input():
    buf = torch.randn(2 * 16 + 1, dtype=torch.bfloat16, device="xpu")
    return buf[1:].view(2, 16)


@pytest.mark.parametrize(
    "overrides,message",
    [
        (
            {
                "hidden_states": lambda: torch.zeros(
                    2, 16, dtype=torch.int32, device="xpu"
                )
            },
            "hidden_states must be bfloat16",
        ),
        (
            {"hidden_states": lambda: torch.zeros(2, 16, dtype=torch.bfloat16)},
            "contiguous XPU",
        ),
        (
            {
                "hidden_states": lambda: torch.zeros(
                    2, 4, 4, dtype=torch.bfloat16, device="xpu"
                )
            },
            "contiguous XPU",
        ),
        (
            {
                "hidden_states": lambda: torch.zeros(
                    2, 12, dtype=torch.bfloat16, device="xpu"
                ),
                "remapped_hidden_states": lambda: torch.zeros(
                    4, 12, dtype=torch.bfloat16, device="xpu"
                ),
            },
            "divisible by ElemsPerItem",
        ),
        (
            {
                "hidden_states": lambda: torch.zeros(
                    2, 0, dtype=torch.bfloat16, device="xpu"
                )
            },
            "positive hidden_dim",
        ),
        ({"hidden_states": _misaligned_input}, "16-byte aligned"),
        ({"topk_ids": lambda: torch.zeros(2, 2, device="xpu")}, "int32 or int64"),
        (
            {"topk_ids": lambda: torch.zeros(3, 2, dtype=torch.int32, device="xpu")},
            "rows matching",
        ),
        (
            {"topk_ids": lambda: torch.zeros(2, 5, dtype=torch.int32, device="xpu")},
            "topk must be one of",
        ),
        (
            {
                "remapped_hidden_states": lambda: torch.zeros(
                    3, 16, dtype=torch.bfloat16, device="xpu"
                )
            },
            "remapped_hidden_states must be",
        ),
        (
            {
                "remapped_hidden_states": lambda: torch.zeros(
                    4, 16, dtype=torch.float16, device="xpu"
                )
            },
            "remapped_hidden_states dtype",
        ),
        (
            {
                "rows_per_expert": lambda: torch.zeros(
                    4, dtype=torch.int64, device="xpu"
                )
            },
            "rows_per_expert",
        ),
        (
            {
                "rows_per_expert": lambda: torch.zeros(
                    0, dtype=torch.int32, device="xpu"
                )
            },
            "rows_per_expert",
        ),
        (
            {
                "rows_per_expert": lambda: torch.zeros(
                    1025, dtype=torch.int32, device="xpu"
                )
            },
            "rows_per_expert",
        ),
        (
            {
                "unpermuted_row_to_permuted_row": lambda: torch.zeros(
                    3, dtype=torch.int32, device="xpu"
                )
            },
            "unpermuted_row_to_permuted_row",
        ),
        (
            {
                "unpermuted_row_to_permuted_row": lambda: torch.zeros(
                    4, dtype=torch.int64, device="xpu"
                )
            },
            "unpermuted_row_to_permuted_row",
        ),
        (
            {
                "permuted_row_to_route": lambda: torch.zeros(
                    3, dtype=torch.int32, device="xpu"
                )
            },
            "permuted_row_to_route",
        ),
        (
            {
                "permuted_row_to_route": lambda: torch.zeros(
                    4, dtype=torch.int64, device="xpu"
                )
            },
            "permuted_row_to_route",
        ),
        ({"local_expert_start": lambda: -1}, "local_expert_start"),
    ],
)
def test_remap_hidden_states_rejects_invalid_arguments(overrides, message):
    args = _valid_remap_args()
    args.update({name: make() for name, make in overrides.items()})
    with pytest.raises(RuntimeError, match=message):
        _remap(**args)


@pytest.mark.parametrize(
    "total_experts_num,local_experts_num,message",
    [
        (4, 3, "local_experts_num must equal rows_per_expert.numel"),
        (3, 4, "total_experts_num must equal expert_map.numel|cover the local shard"),
    ],
)
def test_remap_hidden_states_rejects_inconsistent_expert_counts(
    total_experts_num, local_experts_num, message
):
    args = _valid_remap_args()
    args.update(
        total_experts_num=total_experts_num, local_experts_num=local_experts_num
    )
    with pytest.raises(RuntimeError, match=message):
        _remap(**args)


def test_remap_hidden_states_total_experts_cover_all_ranks():
    # EP4 rank 3 of 256 experts: total_experts_num is the global expert count.
    torch.manual_seed(7)
    hidden = torch.randn(8, 4096, dtype=torch.bfloat16, device="xpu")
    ids = _remap_ids(8, 8, 64, "random", start=192)
    counts = torch.full((64,), -1, dtype=torch.int32, device="xpu")
    row_map = torch.full((8, 8), -5, dtype=torch.int32, device="xpu")
    out = torch.empty(64, 4096, dtype=torch.bfloat16, device="xpu")
    _remap(
        hidden,
        ids,
        counts,
        row_map,
        out,
        192,
        total_experts_num=256,
        local_experts_num=64,
    )
    _check_remap(hidden, ids, 64, 192, counts, row_map, out, None)


# ---------------------------------------------------------------------------
# remap_hidden_states: block scales, padded MN-major scales, decode plan,
# expert_map and expert-parallel shards. The row order inside an expert is
# unspecified above 512 routes, so every check goes through the emitted maps.
# ---------------------------------------------------------------------------

_E8M0 = torch.float8_e8m0fnu


def _rows_u8(t, rows):
    return t.view(torch.uint8).reshape(rows, -1)


def _remap_inputs(recipe, num_rows, hidden_dim):
    """(hidden_states, hidden_states_scales) of a recipe on the XPU; random raw bytes for the
    8- and 4-bit types so that every bit pattern is copied."""

    def raw(shape):
        return torch.randint(0, 256, shape, dtype=torch.uint8, device="xpu")

    if recipe in ("bf16", "fp16", "fp32"):
        dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
        return (
            torch.randn(num_rows, hidden_dim, dtype=dtype[recipe], device="xpu"),
            None,
        )
    if recipe == "fp8":
        return raw((num_rows, hidden_dim)).view(torch.float8_e4m3fn), None
    if recipe == "mxfp8":
        scales = raw((num_rows, hidden_dim // 16)).view(_E8M0)
        return raw((num_rows, hidden_dim)).view(torch.float8_e4m3fn), scales
    if recipe == "fp8block":
        scales = torch.randn(num_rows, hidden_dim // 128, device="xpu")
        return raw((num_rows, hidden_dim)).view(torch.float8_e4m3fn), scales
    assert recipe == "mxfp4"  # two fp4 values per byte, one scale per 16 bytes
    scales = raw((num_rows, hidden_dim // 2 // 16)).view(_E8M0)
    return raw((num_rows, hidden_dim // 2)).view(torch.float4_e2m1fn_x2), scales


def _local_expert_ids(ids, experts, start, expert_map):
    """Local expert of every route (-1 for routes that go to no local expert)."""
    g = ids.long().flatten()
    if expert_map is not None:
        in_map = (g >= 0) & (g < expert_map.numel())
        mapped = expert_map.long()[g.clamp(0, expert_map.numel() - 1)]
        return torch.where(in_map, mapped, torch.full_like(g, -1))
    local = g - start
    return torch.where((g >= 0) & (local >= 0) & (local < experts), local, -1)


def _run_remap_full(
    hidden,
    scales,
    ids,
    experts,
    start=0,
    expert_map=None,
    padded=False,
    plan=False,
    with_route=False,
):
    num_rows, topk = ids.shape
    out_shape = (num_rows * topk, *hidden.shape[1:])
    if hidden.dtype in (torch.float8_e4m3fn, torch.float4_e2m1fn_x2):
        out = torch.empty(out_shape, dtype=torch.uint8, device="xpu").view(hidden.dtype)
    else:
        out = torch.empty(out_shape, dtype=hidden.dtype, device="xpu")
    out_scales = None
    if scales is not None:
        rows = num_rows * topk + (3 * experts if padded else 0)
        out_scales = torch.empty(
            rows, scales.shape[1], dtype=scales.dtype, device="xpu"
        )
        out_scales.view(torch.uint8).fill_(0xFF)  # poison, incl. M padding
    counts = torch.full((experts,), -1, dtype=torch.int32, device="xpu")
    row_map = torch.full((num_rows, topk), -5, dtype=torch.int32, device="xpu")
    desc = (
        torch.full((2, experts + 1), -1, dtype=torch.int32, device="xpu")
        if padded
        else None
    )
    plan_out = (
        torch.full((4 * (experts + 1),), -7, dtype=torch.int32, device="xpu")
        if plan
        else None
    )
    route = (
        torch.full((num_rows * topk,), -7, dtype=torch.int32, device="xpu")
        if with_route
        else None
    )
    _remap(
        hidden,
        ids,
        counts,
        row_map,
        out,
        start,
        route,
        scales,
        out_scales,
        expert_map,
        desc,
        plan_out,
    )
    return counts, row_map, out, out_scales, desc, plan_out, route


def _check_remap_full(
    hidden, scales, ids, experts, start, expert_map, result, chunk=1 << 15
):
    counts, row_map, out, out_scales, desc, plan, route = result
    num_rows, topk = ids.shape
    local_all = _local_expert_ids(ids, experts, start, expert_map)
    valid = local_all >= 0
    local = local_all[valid]
    expected = torch.bincount(local, minlength=experts)
    assert torch.equal(counts.long(), expected)
    pos_all = row_map.flatten().long()
    assert bool((pos_all[~valid] == -1).all())
    pos = pos_all[valid]
    end = expected.cumsum(0)
    begin = end - expected
    assert bool(((pos >= begin[local]) & (pos < end[local])).all())
    assert torch.equal(
        torch.bincount(pos, minlength=pos.numel()),
        torch.ones(pos.numel(), dtype=torch.int64, device="xpu"),
    )
    routes = torch.arange(num_rows * topk, device="xpu")[valid]
    src, dst = _rows_u8(hidden, num_rows), _rows_u8(out, num_rows * topk)
    src_scales = _rows_u8(scales, num_rows) if scales is not None else None
    for i in range(0, pos.numel(), chunk):
        p, r = pos[i : i + chunk], routes[i : i + chunk] // topk
        assert torch.equal(dst[p], src[r])
        if src_scales is not None and desc is None:
            dst_scales = _rows_u8(out_scales, out_scales.shape[0])
            assert torch.equal(dst_scales[p], src_scales[r])
    if route is not None:
        assert torch.equal(route.long()[pos], routes)
        assert bool((route[pos.numel() :] == -7).all())
    if desc is None:
        return
    # Padded MN-major scales: expert e owns a [scale_k, round_up_4(count_e)]
    # block starting at row prefix(round_up_4(count)) of the scale surface, and
    # every padding byte of a block is zero.
    padded_counts = (expected + 3) & ~3
    zero = torch.zeros(1, dtype=torch.int64, device="xpu")
    row_prefix = torch.cat([zero, end])
    pad_prefix = torch.cat([zero, padded_counts.cumsum(0)])
    assert torch.equal(desc[0].long(), row_prefix)
    assert torch.equal(desc[1].long(), pad_prefix)
    scale_k = src_scales.shape[1]
    blocks = int(pad_prefix[-1]) * scale_k
    expected_scales = torch.zeros(blocks, dtype=torch.uint8, device="xpu")
    m_local = pos - begin[local]
    index = (
        pad_prefix[local][:, None] * scale_k
        + torch.arange(scale_k, device="xpu")[None] * padded_counts[local][:, None]
        + m_local[:, None]
    )
    expected_scales[index.flatten()] = src_scales[routes // topk].flatten()
    assert torch.equal(out_scales.view(torch.uint8).flatten()[:blocks], expected_scales)
    if plan is not None:
        live = torch.nonzero(expected > 0).flatten()
        assert int(plan[4 * experts]) == live.numel()
        assert int(plan[4 * experts + 1]) == 0  # the GEMM's tile counter
        ref = torch.stack(
            [live, row_prefix[live], pad_prefix[live], expected[live]], dim=1
        )
        assert torch.equal(plan[: 4 * live.numel()].long(), ref.flatten())


def _expert_map_32_to_16():
    """Random placement of 16 of 32 experts, -1 elsewhere."""
    expert_map = torch.full((32,), -1, dtype=torch.int32)
    expert_map[torch.randperm(32)[:16]] = torch.randperm(16).to(torch.int32)
    return expert_map.to("xpu")


@pytest.mark.parametrize(
    "recipe,num_rows,hidden_dim,topk,routing,id_dtype,placement",
    [
        ("bf16", 1, 16, 1, "random", torch.int32, "map"),
        ("fp16", 32, 128, 8, "random", torch.int64, "map"),
        ("fp32", 513, 4224, 10, "random", torch.int32, "map"),
        ("fp8", 513, 4224, 10, "random", torch.int64, "map"),
        ("mxfp8", 513, 4224, 10, "random", torch.int32, "map"),
        ("mxfp4", 513, 4224, 10, "random", torch.int64, "map"),
        ("fp8block", 513, 4224, 10, "random", torch.int32, "map"),
        ("mxfp8", 1025, 128, 1, "random", torch.int32, "map"),
        ("bf16", 513, 4224, 10, "all_nonlocal", torch.int32, "map"),
        ("fp16", 1025, 128, 8, "all_nonlocal", torch.int64, "map"),
        ("bf16", 1025, 4096, 8, "out_of_range", torch.int64, "map"),
        ("mxfp8", 1025, 4224, 8, "out_of_range", torch.int32, "map"),
        ("fp32", 16, 128, 4, "random", torch.int64, "shard"),
        ("mxfp8", 32, 128, 3, "random", torch.int32, "shard"),
        ("mxfp4", 32, 4224, 8, "random", torch.int64, "shard"),
        ("fp8", 512, 4224, 10, "random", torch.int32, "shard"),
        ("fp8block", 1024, 4096, 8, "random", torch.int32, "shard"),
        ("mxfp4", 1025, 4224, 10, "random", torch.int32, "shard"),
    ],
)
def test_remap_hidden_states_scales_and_expert_map(
    recipe, num_rows, hidden_dim, topk, routing, id_dtype, placement
):
    """16 local experts of 32: an arbitrary expert_map or the shard [16, 32)."""
    torch.manual_seed(7)
    hidden, scales = _remap_inputs(recipe, num_rows, hidden_dim)
    expert_map = _expert_map_32_to_16() if placement == "map" else None
    start = 0 if placement == "map" else 16
    if routing == "all_nonlocal":
        nonlocal_ids = torch.nonzero(expert_map < 0).flatten()[:topk]
        ids = nonlocal_ids.expand(num_rows, topk)
    elif routing == "out_of_range":  # negative and beyond the map
        ids = torch.randint(-2, 36, (num_rows, topk), device="xpu")
    else:
        ids = _remap_ids(num_rows, topk, 32, "random")
    ids = ids.to(id_dtype).contiguous()
    result = _run_remap_full(hidden, scales, ids, 16, start, expert_map)
    _check_remap_full(hidden, scales, ids, 16, start, expert_map, result)


@pytest.mark.parametrize(
    "recipe,num_rows,hidden_dim",
    [("mxfp8", 32768, 8192), ("fp8block", 32768, 8192), ("mxfp4", 65536, 8192)],
)
def test_remap_hidden_states_scales_overflow(recipe, num_rows, hidden_dim):
    # The copied rows reach 2^31 bytes, so row offsets must be 64-bit.
    torch.manual_seed(7)
    experts, topk = 128, 8
    hidden, scales = _remap_inputs(recipe, num_rows, hidden_dim)
    ids = _remap_ids(num_rows, topk, experts, "random")
    result = _run_remap_full(hidden, scales, ids, experts)
    _check_remap_full(hidden, scales, ids, experts, 0, None, result)


@pytest.mark.parametrize(
    "num_rows,hidden_dim,experts,topk,padded",
    [
        (1, 128, 8, 1, True),
        (1, 128, 8, 1, False),
        (32, 128, 128, 8, True),
        (32, 2048, 128, 8, False),
        (257, 2048, 8, 8, True),
        (257, 2048, 128, 1, True),
        (257, 2048, 128, 1, False),
        (1, 128, 512, 10, True),
        (51, 128, 512, 10, True),
        (52, 128, 512, 10, True),
        (257, 128, 512, 10, True),
        (513, 128, 32, 8, True),
        (513, 4224, 32, 8, True),
        (513, 4224, 32, 8, False),
    ],
)
def test_remap_hidden_states_padded_scales(num_rows, hidden_dim, experts, topk, padded):
    """MX scales emitted straight into the per-expert MN-major layout (M padded
    to 4) with its prefix descriptor, or row-major with the rows of remapped_hidden_states.
    Covers the fused kernels, the 512-route local-count boundary of top-10 and
    the split path (513 rows)."""
    torch.manual_seed(7)
    hidden = torch.randint(
        0, 256, (num_rows, hidden_dim), dtype=torch.uint8, device="xpu"
    ).view(torch.float8_e4m3fn)
    scales = torch.randint(
        100, 140, (num_rows, hidden_dim // 32), dtype=torch.uint8, device="xpu"
    ).view(_E8M0)
    ids = _remap_ids(num_rows, topk, experts, "random")
    result = _run_remap_full(hidden, scales, ids, experts, padded=padded)
    _check_remap_full(hidden, scales, ids, experts, 0, None, result)


@pytest.mark.parametrize(
    "num_rows,same_tokens,experts",
    [
        (1, False, 64),
        (4, True, 64),
        (4, False, 512),
        (20, False, 64),
        (64, False, 512),
        (600, False, 64),
        (600, False, 512),
    ],
)
def test_remap_hidden_states_expert_plan(num_rows, same_tokens, experts):
    """The GEMMs' decode plan, on every count path."""
    torch.manual_seed(7)
    topk, hidden_dim = 10, 256
    hidden = torch.randint(
        0, 256, (num_rows, hidden_dim), dtype=torch.uint8, device="xpu"
    ).view(torch.float8_e4m3fn)
    scales = torch.randint(
        100, 140, (num_rows, hidden_dim // 32), dtype=torch.uint8, device="xpu"
    ).view(_E8M0)
    ids = _remap_ids(num_rows, topk, experts, "random")
    if same_tokens:
        ids = ids[:1].expand(num_rows, topk).contiguous()
    result = _run_remap_full(hidden, scales, ids, experts, padded=True, plan=True)
    _check_remap_full(hidden, scales, ids, experts, 0, None, result)


def test_remap_hidden_states_empty_scaled_outputs():
    hidden = torch.empty((0, 128), dtype=torch.float8_e4m3fn, device="xpu")
    scales = torch.empty((0, 4), dtype=_E8M0, device="xpu")
    ids = torch.empty((0, 10), dtype=torch.int32, device="xpu")
    out = torch.empty_like(hidden)
    out_scales = torch.empty((1536, 4), dtype=_E8M0, device="xpu")
    row_map = torch.empty_like(ids)
    counts = torch.full((512,), -1, dtype=torch.int32, device="xpu")
    desc = torch.full((2, 513), -1, dtype=torch.int32, device="xpu")
    _remap(hidden, ids, counts, row_map, out, 0, None, scales, out_scales, None, desc)
    assert bool((counts == 0).all())
    assert bool((desc == 0).all())


@pytest.mark.parametrize(
    "num_rows,id_dtype",
    [(1, torch.int32), (8, torch.int64), (513, torch.int32), (513, torch.int64)],
)
def test_remap_hidden_states_expert_map_ignores_negative_ids(num_rows, id_dtype):
    hidden = torch.randn(num_rows, 128, dtype=torch.bfloat16, device="xpu")
    storage = torch.tensor([0, 0, -1], dtype=torch.int32, device="xpu")
    expert_map = storage[1:]  # offset view: expert 0 -> 0, expert 1 -> dropped
    assert expert_map.storage_offset() == 1
    ids = torch.full((num_rows, 2), -1, dtype=id_dtype, device="xpu")
    ids[0] = torch.tensor([0, 1], dtype=id_dtype, device="xpu")
    result = _run_remap_full(hidden, None, ids, 1, 0, expert_map)
    counts, row_map, out = result[:3]
    assert counts.cpu().tolist() == [1]
    assert row_map[0].cpu().tolist() == [0, -1]
    assert bool((row_map[1:] == -1).all())
    assert torch.equal(out[0], hidden[0])


@pytest.mark.parametrize(
    "num_rows,id_dtype",
    [
        (1, torch.int32),
        (8, torch.int64),
        (512, torch.int32),
        (513, torch.int64),
        (4096, torch.int32),
    ],
)
def test_remap_hidden_states_expert_map_permuted_row_to_route(num_rows, id_dtype):
    torch.manual_seed(11)
    hidden = torch.randn(num_rows, 128, dtype=torch.bfloat16, device="xpu")
    expert_map = torch.full((32,), -1, dtype=torch.int32, device="xpu")
    expert_map[8:24] = torch.arange(16, dtype=torch.int32, device="xpu")
    ids = _remap_ids(num_rows, 8, 32, "random", id_dtype=id_dtype)
    result = _run_remap_full(hidden, None, ids, 16, 0, expert_map, with_route=True)
    _check_remap_full(hidden, None, ids, 16, 0, expert_map, result)


@pytest.mark.parametrize(
    "recipe,num_rows,hidden_dim,placement,padded,id_dtype",
    [
        # Decode: 8 tokens, top-8, 256 experts sharded EP4 (64 per rank).
        ("bf16", 8, 4096, "rank0", False, torch.int32),
        ("bf16", 8, 8192, "rank3", False, torch.int64),
        ("bf16", 8, 4096, "strided", False, torch.int32),
        ("mxfp4", 8, 4096, "rank0", False, torch.int32),
        ("mxfp4", 8, 8192, "rank3", True, torch.int32),
        ("mxfp4", 8, 4096, "rank3", True, torch.int64),
        ("mxfp4", 8, 8192, "strided", True, torch.int32),
        # Prefill: 8 x 4096 tokens, top-8 (262144 routes).
        ("bf16", 32768, 4096, "rank0", False, torch.int32),
        ("bf16", 32768, 8192, "rank3", False, torch.int64),
        ("bf16", 32768, 8192, "strided", False, torch.int32),
        ("mxfp4", 32768, 4096, "rank3", False, torch.int32),
        ("mxfp4", 32768, 8192, "rank0", True, torch.int32),
        ("mxfp4", 32768, 8192, "strided", True, torch.int64),
    ],
)
def test_remap_hidden_states_expert_parallel(
    recipe, num_rows, hidden_dim, placement, padded, id_dtype
):
    """One EP4 rank of 256 global experts: the contiguous shards starting at 0
    and 192, or an arbitrary (every fourth expert) expert_map."""
    torch.manual_seed(7)
    experts, topk = 64, 8
    hidden, scales = _remap_inputs(recipe, num_rows, hidden_dim)
    start, expert_map = {"rank0": 0, "rank3": 192, "strided": 0}[placement], None
    if placement == "strided":
        expert_map = torch.full((256,), -1, dtype=torch.int32, device="xpu")
        expert_map[1::4] = torch.arange(experts, dtype=torch.int32, device="xpu")
    ids = _remap_ids(num_rows, topk, 256, "random", id_dtype=id_dtype)
    result = _run_remap_full(
        hidden,
        scales,
        ids,
        experts,
        start,
        expert_map,
        padded=padded,
        plan=padded,
        with_route=True,
    )
    _check_remap_full(hidden, scales, ids, experts, start, expert_map, result)


def _valid_remap_scale_args():
    hidden, scales = _remap_inputs("mxfp8", 2, 128)
    return dict(
        hidden_states=hidden,
        topk_ids=torch.zeros(2, 2, dtype=torch.int32, device="xpu"),
        rows_per_expert=torch.zeros(4, dtype=torch.int32, device="xpu"),
        unpermuted_row_to_permuted_row=torch.zeros(
            2, 2, dtype=torch.int32, device="xpu"
        ),
        remapped_hidden_states=torch.zeros(
            4, 128, dtype=torch.uint8, device="xpu"
        ).view(hidden.dtype),
        hidden_states_scales=scales,
        remapped_hidden_states_scales=torch.zeros(
            4, 8, dtype=torch.uint8, device="xpu"
        ).view(_E8M0),
    )


def _padded_scale_overrides():
    return {
        "expert_scale_desc": lambda: torch.zeros(2, 5, dtype=torch.int32, device="xpu"),
        "remapped_hidden_states_scales": lambda: torch.zeros(
            16, 8, dtype=torch.uint8, device="xpu"
        ).view(_E8M0),
    }


@pytest.mark.parametrize(
    "overrides,message",
    [
        (
            {
                "hidden_states": lambda: torch.zeros(
                    2, 128, dtype=torch.int32, device="xpu"
                )
            },
            "hidden_states must be",
        ),
        (
            {
                "hidden_states": lambda: torch.zeros(
                    2, 128, dtype=torch.uint8, device="xpu"
                ).view(torch.float4_e2m1fn_x2),
                "remapped_hidden_states": lambda: torch.zeros(
                    4, 128, dtype=torch.uint8, device="xpu"
                ).view(torch.float4_e2m1fn_x2),
                "hidden_states_scales": lambda: None,
                "remapped_hidden_states_scales": lambda: None,
            },
            "requires hidden_states_scales",
        ),
        (
            {
                "hidden_states": lambda: torch.zeros(
                    2, 128, dtype=torch.bfloat16, device="xpu"
                ),
                "remapped_hidden_states": lambda: torch.zeros(
                    4, 128, dtype=torch.bfloat16, device="xpu"
                ),
            },
            "take float32 hidden_states_scales",
        ),
        (
            {"hidden_states_scales": lambda: None},
            "remapped_hidden_states_scales requires hidden_states_scales",
        ),
        (
            {"remapped_hidden_states_scales": lambda: None},
            "remapped_hidden_states_scales must also be provided",
        ),
        (
            {"remapped_hidden_states_scales": lambda: torch.zeros(4, 8, device="xpu")},
            "same dtype",
        ),
        (
            {
                "hidden_states_scales": lambda: torch.zeros(2, 5, device="xpu"),
                "remapped_hidden_states_scales": lambda: torch.zeros(
                    4, 5, device="xpu"
                ),
            },
            "hidden_states_scales must be",
        ),
        (
            {
                "remapped_hidden_states_scales": lambda: torch.zeros(
                    3, 8, dtype=torch.uint8, device="xpu"
                ).view(_E8M0)
            },
            "remapped_hidden_states_scales must be",
        ),
        (
            {
                "expert_scale_desc": lambda: torch.zeros(
                    2, 4, dtype=torch.int32, device="xpu"
                )
            },
            "remapped_hidden_states_scales must be",
        ),
        (
            {
                **_padded_scale_overrides(),
                "expert_scale_desc": lambda: torch.zeros(
                    2, 4, dtype=torch.int32, device="xpu"
                ),
            },
            "expert_scale_desc must be",
        ),
        (
            {
                **_padded_scale_overrides(),
                "remapped_hidden_states_scales": lambda: torch.zeros(
                    16, 8, device="xpu"
                ),
                "hidden_states_scales": lambda: torch.zeros(2, 8, device="xpu"),
            },
            "float8_e8m0fnu",
        ),
        (
            {"expert_plan": lambda: torch.zeros(20, dtype=torch.int32, device="xpu")},
            "expert_plan needs expert_scale_desc",
        ),
        (
            {
                **_padded_scale_overrides(),
                "expert_plan": lambda: torch.zeros(19, dtype=torch.int32, device="xpu"),
            },
            "expert_plan must be",
        ),
        (
            {"expert_map": lambda: torch.zeros(4, dtype=torch.int64, device="xpu")},
            "expert_map must be",
        ),
        (
            {
                "expert_map": lambda: torch.zeros(4, dtype=torch.int32, device="xpu"),
                "local_expert_start": lambda: 1,
            },
            "cannot be combined with expert_map",
        ),
        (
            {"expert_map": lambda: torch.zeros(4, dtype=torch.int32)},
            "expert_map must be a contiguous tensor",
        ),
    ],
)
def test_remap_hidden_states_rejects_invalid_scale_arguments(overrides, message):
    args = _valid_remap_scale_args()
    args.update({name: make() for name, make in overrides.items()})
    with pytest.raises(RuntimeError, match=message):
        _remap(**args)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
