"""HiCache page_unified host<->device KV transfers.

The page byte order is shared with CUDA writers through L3, so every check is
bit-exact on uint8 views against a reference written from the layout:

    MHA page: [head_group, layer, 2, page_size, head_in_group, head_dim]   K=0, V=1
    MLA page: [layer, page_size, dim]
"""

import pytest
import torch
import utils
from sgl_kernel.kvcacheio import (
    transfer_kv_all_layer_lf_page_unified,
    transfer_kv_all_layer_mla_lf_page_unified,
    transfer_kv_per_layer_mla_page_unified_lf,
    transfer_kv_per_layer_page_unified_lf,
)

device = utils.get_device()

NUM_LAYERS = 3
DEVICE_PAGES = 8
HOST_PAGES = 6
DTYPES = [torch.bfloat16, torch.float16, torch.float8_e4m3fn]
# Index dtypes the ops accept, as in CUDA's page_unified ops.
INDEX_DTYPES = [torch.int64, torch.int32]


def _random_bytes(shape, dtype, seed):
    gen = torch.Generator().manual_seed(seed)
    raw = torch.randint(
        0,
        256,
        (*shape[:-1], shape[-1] * dtype.itemsize),
        dtype=torch.uint8,
        generator=gen,
    )
    return raw.view(dtype)


def _u8(t):
    return (
        t.contiguous().view(torch.uint8) if t.dtype != torch.uint8 else t.contiguous()
    )


def _assert_bytes_equal(actual, expected):
    a, e = _u8(actual.cpu()), _u8(expected.cpu())
    assert a.shape == e.shape
    mismatches = int((a != e).sum())
    assert mismatches == 0, f"{mismatches} bytes differ"


def _device_layers(tokens, heads, dim, dtype, seed, row_stride_mult=1):
    """Per-layer device buffers [tokens, heads, dim]; with row_stride_mult > 1 the
    rows sit that many rows apart inside a zeroed backing tensor."""
    layers, backings = [], []
    for layer in range(NUM_LAYERS):
        values = _random_bytes((tokens, heads, dim), dtype, seed * 100 + layer)
        backing = torch.zeros(
            (tokens, row_stride_mult, heads, dim * dtype.itemsize), dtype=torch.uint8
        ).to(device)
        backing[:, 0].copy_(_u8(values).to(device))
        layers.append(backing.view(dtype)[:, 0])
        backings.append(backing)
    return layers, backings


def _empty_device_layers(tokens, heads, dim, dtype, row_stride_mult=1):
    backings = [
        torch.zeros(
            (tokens, row_stride_mult, heads, dim * dtype.itemsize), dtype=torch.uint8
        ).to(device)
        for _ in range(NUM_LAYERS)
    ]
    return [b.view(dtype)[:, 0] for b in backings], backings


def _assert_gaps_untouched(backings):
    for backing in backings:
        gaps = backing[:, 1:]
        assert int(gaps.count_nonzero()) == 0, "a strided-row gap was written"


def _ptr_table(layers):
    return torch.tensor(
        [t.data_ptr() for t in layers], dtype=torch.uint64, device=device
    )


def _pinned_zeros(shape, dtype):
    return torch.zeros(shape, dtype=dtype).pin_memory()


def _mha_host_shape(heads, groups, dim, page_size, pages=HOST_PAGES):
    return (pages, groups, NUM_LAYERS, 2, page_size, heads // groups, dim)


def _ref_mha_backup(k_layers, v_layers, host, src_pages, dst_pages, page_size, groups):
    """host[dp, g, layer, c, t] = device_c[layer][sp * page_size + t, group g]."""
    host_u8 = _u8(host).view(*host.shape[:5], -1)  # [..., page_size, group_bytes]
    for sp, dp in zip(src_pages.tolist(), dst_pages.tolist()):
        for layer in range(NUM_LAYERS):
            for c, src in enumerate((k_layers, v_layers)):
                rows = _u8(src[layer].cpu())[sp * page_size : (sp + 1) * page_size]
                rows = rows.reshape(page_size, groups, -1)
                for g in range(groups):
                    host_u8[dp, g, layer, c] = rows[:, g]
    return host_u8


def _ref_mha_load_rows(host, host_tokens, layer, page_size, component):
    """Device rows [n, row_bytes] that a load of `layer` must leave."""
    host_u8 = _u8(host).view(*host.shape[:5], -1)
    pages, slots = host_tokens // page_size, host_tokens % page_size
    rows = host_u8[pages, :, layer, component, slots]  # [n, groups, group_bytes]
    return rows.reshape(rows.shape[0], -1)


def _shuffled(n, seed):
    return torch.randperm(n, generator=torch.Generator().manual_seed(seed))


def _mha_backup(
    k_layers,
    v_layers,
    host,
    src_pages,
    dst_pages,
    groups,
    page_size,
    row_stride=0,
    index_dtype=torch.int64,
    **launch,
):
    transfer_kv_all_layer_lf_page_unified(
        _ptr_table(k_layers),
        _ptr_table(v_layers),
        host,
        src_pages.to(device, index_dtype),
        dst_pages.to(device, index_dtype),
        num_layers=NUM_LAYERS,
        num_groups=groups,
        page_size=page_size,
        group_bytes=host.shape[5] * host.shape[6] * host.element_size(),
        src_row_stride=row_stride,
        **launch,
    )


def _mha_load(
    host,
    k_dst,
    v_dst,
    host_tokens,
    dev_tokens,
    layer,
    row_stride=0,
    index_dtype=torch.int64,
    **launch,
):
    transfer_kv_per_layer_page_unified_lf(
        host,
        k_dst,
        v_dst,
        host_tokens.to(device, index_dtype),
        dev_tokens.to(device, index_dtype),
        layer_id=layer,
        num_layers=NUM_LAYERS,
        num_groups=host.shape[1],
        page_size=host.shape[4],
        group_bytes=host.shape[5] * host.shape[6] * host.element_size(),
        dst_row_stride=row_stride,
        **launch,
    )


MHA_SHAPES = [(8, 1, 128), (8, 2, 128), (8, 8, 64), (4, 2, 64)]


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("page_size", [16, 64, 128])
@pytest.mark.parametrize("heads,groups,dim", MHA_SHAPES)
@pytest.mark.parametrize("index_dtype", INDEX_DTYPES)
def test_mha_write_back_byte_order(dtype, page_size, heads, groups, dim, index_dtype):
    tokens = DEVICE_PAGES * page_size
    k, _ = _device_layers(tokens, heads, dim, dtype, seed=1)
    v, _ = _device_layers(tokens, heads, dim, dtype, seed=2)
    host = _pinned_zeros(_mha_host_shape(heads, groups, dim, page_size), dtype)
    # Non-monotonic, and host ids differ from device ids.
    src_pages = torch.tensor([5, 0, 3, 7])
    dst_pages = torch.tensor([1, 4, 0, 3])

    _mha_backup(
        k, v, host, src_pages, dst_pages, groups, page_size, index_dtype=index_dtype
    )
    torch.xpu.synchronize()

    expected = _ref_mha_backup(
        k, v, _pinned_zeros(host.shape, dtype), src_pages, dst_pages, page_size, groups
    )
    _assert_bytes_equal(_u8(host).view(expected.shape), expected)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("page_size", [16, 24, 64, 128])  # 24: no shift
@pytest.mark.parametrize("heads,groups,dim", MHA_SHAPES)
@pytest.mark.parametrize("index_dtype", INDEX_DTYPES)
def test_mha_load_is_token_granular(dtype, page_size, heads, groups, dim, index_dtype):
    host = _random_bytes(
        _mha_host_shape(heads, groups, dim, page_size), dtype, 3
    ).pin_memory()
    tokens = DEVICE_PAGES * page_size
    # A partial page from each of two host pages, then scattered tokens.
    host_tokens = torch.cat(
        [
            torch.arange(2 * page_size - 5, 2 * page_size + 7),
            _shuffled(HOST_PAGES * page_size, 4)[:40],
        ]
    )
    dev_tokens = _shuffled(tokens, 5)[: host_tokens.numel()]
    layer = 1
    k_dst, _ = _empty_device_layers(tokens, heads, dim, dtype)
    v_dst, _ = _empty_device_layers(tokens, heads, dim, dtype)

    _mha_load(
        host,
        k_dst[layer],
        v_dst[layer],
        host_tokens,
        dev_tokens,
        layer,
        index_dtype=index_dtype,
    )
    torch.xpu.synchronize()

    for c, dst in enumerate((k_dst[layer], v_dst[layer])):
        got = _u8(dst.cpu()).reshape(tokens, -1)
        _assert_bytes_equal(
            got[dev_tokens], _ref_mha_load_rows(host, host_tokens, layer, page_size, c)
        )
        untouched = torch.ones(tokens, dtype=torch.bool)
        untouched[dev_tokens] = False
        assert int(got[untouched].count_nonzero()) == 0


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float8_e4m3fn])
@pytest.mark.parametrize("heads,groups,dim", [(8, 2, 128), (8, 8, 64)])
def test_mha_round_trip_is_identity(dtype, heads, groups, dim):
    page_size = 64
    tokens = DEVICE_PAGES * page_size
    k, _ = _device_layers(tokens, heads, dim, dtype, seed=6)
    v, _ = _device_layers(tokens, heads, dim, dtype, seed=7)
    host = _pinned_zeros(_mha_host_shape(heads, groups, dim, page_size), dtype)
    src_pages = torch.tensor([6, 2, 4])
    dst_pages = torch.tensor([0, 5, 2])
    _mha_backup(k, v, host, src_pages, dst_pages, groups, page_size)

    offsets = torch.arange(page_size)
    host_tokens = (dst_pages[:, None] * page_size + offsets).reshape(-1)
    src_tokens = (src_pages[:, None] * page_size + offsets).reshape(-1)
    k_dst, _ = _empty_device_layers(tokens, heads, dim, dtype)
    v_dst, _ = _empty_device_layers(tokens, heads, dim, dtype)
    for layer in range(NUM_LAYERS):
        _mha_load(host, k_dst[layer], v_dst[layer], host_tokens, src_tokens, layer)
    torch.xpu.synchronize()

    for layer in range(NUM_LAYERS):
        for src, dst in ((k, k_dst), (v, v_dst)):
            _assert_bytes_equal(
                _u8(dst[layer].cpu())[src_tokens], _u8(src[layer].cpu())[src_tokens]
            )


@pytest.mark.parametrize("row_stride_mult", [2, 3])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float8_e4m3fn])
def test_mha_strided_device_rows(row_stride_mult, dtype):
    """Unified-memory pools space device rows an envelope apart."""
    heads, groups, dim, page_size = 8, 2, 128, 16
    tokens = DEVICE_PAGES * page_size
    row_stride = row_stride_mult * heads * dim * dtype.itemsize
    k, k_back = _device_layers(tokens, heads, dim, dtype, 8, row_stride_mult)
    v, v_back = _device_layers(tokens, heads, dim, dtype, 9, row_stride_mult)
    host = _pinned_zeros(_mha_host_shape(heads, groups, dim, page_size), dtype)
    src_pages, dst_pages = torch.tensor([3, 1]), torch.tensor([4, 0])

    _mha_backup(k, v, host, src_pages, dst_pages, groups, page_size, row_stride)
    torch.xpu.synchronize()
    expected = _ref_mha_backup(
        k, v, _pinned_zeros(host.shape, dtype), src_pages, dst_pages, page_size, groups
    )
    _assert_bytes_equal(_u8(host).view(expected.shape), expected)

    host_tokens = torch.tensor([4 * page_size + 3, 1, 4 * page_size + 15, 9])
    dev_tokens = torch.tensor([100, 7, 0, 55])
    k_dst, k_dst_back = _empty_device_layers(tokens, heads, dim, dtype, row_stride_mult)
    v_dst, v_dst_back = _empty_device_layers(tokens, heads, dim, dtype, row_stride_mult)
    _mha_load(host, k_dst[2], v_dst[2], host_tokens, dev_tokens, 2, row_stride)
    torch.xpu.synchronize()
    for c, dst in enumerate((k_dst[2], v_dst[2])):
        got = _u8(dst.cpu()).reshape(tokens, -1)
        _assert_bytes_equal(
            got[dev_tokens], _ref_mha_load_rows(host, host_tokens, 2, page_size, c)
        )
    _assert_gaps_untouched(k_dst_back + v_dst_back)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("page_size", [16, 24, 64, 128])  # 24: no shift
@pytest.mark.parametrize("dim", [576, 512])
@pytest.mark.parametrize("index_dtype", INDEX_DTYPES)
def test_mla_byte_order_and_load(dtype, page_size, dim, index_dtype):
    tokens = DEVICE_PAGES * page_size
    src, _ = _device_layers(tokens, 1, dim, dtype, seed=10)
    host = _pinned_zeros((HOST_PAGES, NUM_LAYERS, page_size, dim), dtype)
    src_pages, dst_pages = torch.tensor([7, 2, 0]), torch.tensor([3, 0, 5])
    row_bytes = dim * dtype.itemsize

    transfer_kv_all_layer_mla_lf_page_unified(
        _ptr_table(src),
        host,
        src_pages.to(device, index_dtype),
        dst_pages.to(device, index_dtype),
        num_layers=NUM_LAYERS,
        page_size=page_size,
        row_bytes=row_bytes,
    )
    torch.xpu.synchronize()
    host_u8 = _u8(host)
    for sp, dp in zip(src_pages.tolist(), dst_pages.tolist()):
        for layer in range(NUM_LAYERS):
            rows = _u8(src[layer].cpu())[sp * page_size : (sp + 1) * page_size, 0]
            _assert_bytes_equal(host_u8[dp, layer], rows)
    for untouched in set(range(HOST_PAGES)) - set(dst_pages.tolist()):
        assert int(host_u8[untouched].count_nonzero()) == 0

    host_tokens = torch.tensor([3 * page_size + 1, 5 * page_size, 2, 3 * page_size])
    dev_tokens = torch.tensor([9, 0, tokens - 1, 4])
    dst, _ = _empty_device_layers(tokens, 1, dim, dtype)
    transfer_kv_per_layer_mla_page_unified_lf(
        host,
        dst[1],
        host_tokens.to(device, index_dtype),
        dev_tokens.to(device, index_dtype),
        layer_id=1,
        num_layers=NUM_LAYERS,
        page_size=page_size,
        row_bytes=row_bytes,
    )
    torch.xpu.synchronize()
    got = _u8(dst[1].cpu())[:, 0]
    expected = host_u8[host_tokens // page_size, 1, host_tokens % page_size]
    _assert_bytes_equal(got[dev_tokens], expected)
    assert int(got.count_nonzero()) == int(got[dev_tokens].count_nonzero())


@pytest.mark.parametrize(
    "heads,groups,dim,page_size,is_mla",
    [(8, 2, 128, 64, False), (8, 8, 64, 16, False), (1, 1, 576, 128, True)],
)
def test_host_geometry_matches_sglang_layout(heads, groups, dim, page_size, is_mla):
    """The host shape these ops take must be sglang's page_unified buffer shape."""
    page_unified = pytest.importorskip("sglang.srt.mem_cache.pool_host.page_unified")
    layout = page_unified.PageUnifiedLayout(
        page_size=page_size,
        layer_num=NUM_LAYERS,
        head_num=heads,
        head_group_num=groups,
        head_dim=dim,
        itemsize=torch.bfloat16.itemsize,
        is_mla=is_mla,
    )
    if is_mla:
        shape = (HOST_PAGES, NUM_LAYERS, page_size, dim)
    else:
        shape = _mha_host_shape(heads, groups, dim, page_size)
    assert layout.page_dims(HOST_PAGES) == shape
    assert layout.group_bytes == (heads // groups) * dim * torch.bfloat16.itemsize


def _valid_mha_args(**overrides):
    heads, groups, dim, page_size, dtype = 8, 2, 128, 16, torch.bfloat16
    k, _ = _empty_device_layers(DEVICE_PAGES * page_size, heads, dim, dtype)
    v, _ = _empty_device_layers(DEVICE_PAGES * page_size, heads, dim, dtype)
    args = dict(
        src_k_layers=_ptr_table(k),
        src_v_layers=_ptr_table(v),
        dst=_pinned_zeros(_mha_host_shape(heads, groups, dim, page_size), dtype),
        src_pages=torch.tensor([0], device=device),
        dst_pages=torch.tensor([1], device=device),
        num_layers=NUM_LAYERS,
        num_groups=groups,
        page_size=page_size,
        group_bytes=(heads // groups) * dim * dtype.itemsize,
    )
    args.update(overrides)
    return args


@pytest.mark.parametrize(
    "overrides,match",
    [
        (dict(group_bytes=1032), "group_bytes"),
        (dict(num_groups=4), "num_groups"),
        (dict(page_size=32), "page_size"),
        (dict(num_layers=-2), "num_layers"),
        (dict(dst=torch.zeros(4, 16).pin_memory()), "MHA page_unified host buffer"),
        (
            dict(src_pages=torch.tensor([0], dtype=torch.int16, device=device)),
            "int32 or int64",
        ),
        (
            dict(src_pages=torch.tensor([0], dtype=torch.int32, device=device)),
            "same dtype",
        ),
        (dict(src_pages=torch.tensor([0, 1], device=device)), "count mismatch"),
        (dict(dst_pages=torch.tensor([1])), "on the XPU device"),
        (
            dict(src_v_layers=torch.zeros(2, dtype=torch.uint64, device=device)),
            "num_layers entries",
        ),
        (dict(src_row_stride=8), "src_row_stride"),
        (dict(sgs_per_wg=65), "max work-group size"),
        (dict(dst=torch.zeros(_mha_host_shape(8, 2, 128, 16))), "pinned"),
        (
            dict(src_k_layers=torch.zeros(NUM_LAYERS, dtype=torch.uint64)),
            "src_k_layers must be on the XPU device",
        ),
        (
            dict(
                src_v_layers=torch.zeros(
                    2 * NUM_LAYERS, dtype=torch.uint64, device=device
                )[::2]
            ),
            "src_v_layers must be contiguous",
        ),
    ],
)
def test_rejects_bad_arguments(overrides, match):
    with pytest.raises(RuntimeError, match=match):
        transfer_kv_all_layer_lf_page_unified(**_valid_mha_args(**overrides))


def test_rejects_unaligned_group_bytes():
    # One bf16 head of dim 4 is an 8-byte group, below the 16-byte copy unit.
    host = _pinned_zeros((2, 1, NUM_LAYERS, 2, 16, 1, 4), torch.bfloat16)
    dst_k = torch.zeros(32, 1, 4, dtype=torch.bfloat16, device=device)
    dst_v = torch.zeros_like(dst_k)
    with pytest.raises(RuntimeError, match="multiple of 16"):
        transfer_kv_per_layer_page_unified_lf(
            host,
            dst_k,
            dst_v,
            torch.tensor([0], device=device),
            torch.tensor([0], device=device),
            layer_id=0,
            num_layers=NUM_LAYERS,
            num_groups=1,
            page_size=16,
            group_bytes=8,
        )


def _mla_backup(layers, host, src_pages, dst_pages, row_stride=0, **launch):
    transfer_kv_all_layer_mla_lf_page_unified(
        _ptr_table(layers),
        host,
        src_pages.to(device),
        dst_pages.to(device),
        num_layers=NUM_LAYERS,
        page_size=host.shape[2],
        row_bytes=host.shape[3] * host.element_size(),
        src_row_stride=row_stride,
        **launch,
    )


def _mla_load(host, dst, host_tokens, dev_tokens, layer, row_stride=0, **launch):
    transfer_kv_per_layer_mla_page_unified_lf(
        host,
        dst,
        host_tokens.to(device),
        dev_tokens.to(device),
        layer_id=layer,
        num_layers=NUM_LAYERS,
        page_size=host.shape[2],
        row_bytes=host.shape[3] * host.element_size(),
        dst_row_stride=row_stride,
        **launch,
    )


def _ref_mla_backup(layers, host_shape, dtype, src_pages, dst_pages):
    page_size = host_shape[2]
    host_u8 = _u8(torch.zeros(host_shape, dtype=dtype))
    for sp, dp in zip(src_pages.tolist(), dst_pages.tolist()):
        for layer in range(NUM_LAYERS):
            rows = _u8(layers[layer].cpu())[sp * page_size : (sp + 1) * page_size, 0]
            host_u8[dp, layer] = rows
    return host_u8


# The default pool (16 x 32 sub-groups) exceeds every unit count above, so each
# sub-group copies one unit. These launches make sub-groups loop over several
# units, with an uneven tail for (2, 3).
LAUNCHES = [
    pytest.param(dict(), id="default"),
    pytest.param(dict(block_quota=1, sgs_per_wg=1), id="one_sub_group"),
    pytest.param(dict(block_quota=2, sgs_per_wg=3), id="uneven_tail"),
]


@pytest.mark.parametrize("launch", LAUNCHES)
def test_mha_multi_item_per_sub_group(launch):
    heads, groups, dim, page_size, dtype = 8, 2, 128, 16, torch.bfloat16
    tokens = DEVICE_PAGES * page_size
    k, _ = _device_layers(tokens, heads, dim, dtype, seed=12)
    v, _ = _device_layers(tokens, heads, dim, dtype, seed=13)
    host = _pinned_zeros(_mha_host_shape(heads, groups, dim, page_size), dtype)
    src_pages, dst_pages = torch.tensor([6, 2, 4, 0, 7]), torch.tensor([1, 5, 2, 0, 3])

    _mha_backup(k, v, host, src_pages, dst_pages, groups, page_size, **launch)
    torch.xpu.synchronize()
    expected = _ref_mha_backup(
        k, v, _pinned_zeros(host.shape, dtype), src_pages, dst_pages, page_size, groups
    )
    _assert_bytes_equal(_u8(host).view(expected.shape), expected)

    host_tokens = _shuffled(HOST_PAGES * page_size, 14)[:70]
    dev_tokens = _shuffled(tokens, 15)[:70]
    k_dst, _ = _empty_device_layers(tokens, heads, dim, dtype)
    v_dst, _ = _empty_device_layers(tokens, heads, dim, dtype)
    _mha_load(host, k_dst[1], v_dst[1], host_tokens, dev_tokens, 1, **launch)
    torch.xpu.synchronize()
    for c, dst in enumerate((k_dst[1], v_dst[1])):
        got = _u8(dst.cpu()).reshape(tokens, -1)
        _assert_bytes_equal(
            got[dev_tokens], _ref_mha_load_rows(host, host_tokens, 1, page_size, c)
        )
        untouched = torch.ones(tokens, dtype=torch.bool)
        untouched[dev_tokens] = False
        assert int(got[untouched].count_nonzero()) == 0


# Write-back splits each (page, group, layer, component) run into
# floor(pool / runs) whole-token chunks when there are fewer runs than
# sub-groups. With one page at page_size 64: MLA has 3 runs, so a pool of 10
# gives 3 chunks of 22, 22 and 20 tokens; MHA with 1 head group has 6 runs, so a
# pool of 12 gives 2 chunks of 32. The default pool splits down to 1 token.
CHUNKED_LAUNCHES = [
    pytest.param(dict(), id="default_pool"),
    pytest.param(dict(block_quota=1, sgs_per_wg=10), id="pool_10"),
    pytest.param(dict(block_quota=1, sgs_per_wg=12), id="pool_12"),
]


@pytest.mark.parametrize("launch", CHUNKED_LAUNCHES)
@pytest.mark.parametrize("row_stride_mult", [1, 2])
@pytest.mark.parametrize("is_mla", [False, True])
def test_write_back_splits_runs_into_token_chunks(is_mla, row_stride_mult, launch):
    page_size, dtype = 64, torch.bfloat16
    heads, groups, dim = (1, 1, 576) if is_mla else (8, 1, 128)
    tokens = DEVICE_PAGES * page_size
    row_bytes = heads * dim * dtype.itemsize
    row_stride = row_stride_mult * row_bytes if row_stride_mult > 1 else 0
    src_pages, dst_pages = torch.tensor([5]), torch.tensor([2])
    k, _ = _device_layers(tokens, heads, dim, dtype, 23, row_stride_mult)
    if is_mla:
        host = _pinned_zeros((HOST_PAGES, NUM_LAYERS, page_size, dim), dtype)
        _mla_backup(k, host, src_pages, dst_pages, row_stride, **launch)
        torch.xpu.synchronize()
        expected = _ref_mla_backup(k, host.shape, dtype, src_pages, dst_pages)
        _assert_bytes_equal(_u8(host), expected)
        return
    v, _ = _device_layers(tokens, heads, dim, dtype, 24, row_stride_mult)
    host = _pinned_zeros(_mha_host_shape(heads, groups, dim, page_size), dtype)
    _mha_backup(
        k, v, host, src_pages, dst_pages, groups, page_size, row_stride, **launch
    )
    torch.xpu.synchronize()
    expected = _ref_mha_backup(
        k, v, _pinned_zeros(host.shape, dtype), src_pages, dst_pages, page_size, groups
    )
    _assert_bytes_equal(_u8(host).view(expected.shape), expected)


def _rows_8_past_16(tokens, heads, dim, dtype, seed=None):
    """Device rows `row_bytes + 8` apart, so every odd row is only 8-byte aligned:
    the kernels must fall back from 16-byte to 8-byte copies."""
    row_bytes = heads * dim * dtype.itemsize
    layers, backings = [], []
    for layer in range(NUM_LAYERS):
        backing = torch.zeros((tokens, row_bytes + 8), dtype=torch.uint8, device=device)
        if seed is not None:
            values = _random_bytes((tokens, heads, dim), dtype, seed * 100 + layer)
            backing[:, :row_bytes].copy_(_u8(values).reshape(tokens, -1).to(device))
        rows = backing[:, :row_bytes].view(dtype).unflatten(1, (heads, dim))
        layers.append(rows)
        backings.append(backing)
    return layers, backings, row_bytes + 8


@pytest.mark.parametrize("is_mla", [False, True])
def test_rows_only_8_byte_aligned(is_mla):
    page_size, dtype = 16, torch.bfloat16
    heads, groups, dim = (1, 1, 576) if is_mla else (8, 1, 128)
    tokens = DEVICE_PAGES * page_size
    src_pages, dst_pages = torch.tensor([3, 6]), torch.tensor([1, 4])
    k, _, stride = _rows_8_past_16(tokens, heads, dim, dtype, seed=25)
    host_tokens = torch.tensor([page_size + 3, 4 * page_size + 8, 1, 4 * page_size])
    dev_tokens = torch.tensor([9, 0, tokens - 1, 4])
    if is_mla:
        host = _pinned_zeros((HOST_PAGES, NUM_LAYERS, page_size, dim), dtype)
        _mla_backup(k, host, src_pages, dst_pages, stride)
        torch.xpu.synchronize()
        _assert_bytes_equal(
            _u8(host), _ref_mla_backup(k, host.shape, dtype, src_pages, dst_pages)
        )
        dst, dst_back, _ = _rows_8_past_16(tokens, heads, dim, dtype)
        _mla_load(host, dst[1], host_tokens, dev_tokens, 1, stride)
        torch.xpu.synchronize()
        got = _u8(dst[1].cpu())[:, 0]
        want = _u8(host)[host_tokens // page_size, 1, host_tokens % page_size]
        _assert_bytes_equal(got[dev_tokens], want)
    else:
        v, _, _ = _rows_8_past_16(tokens, heads, dim, dtype, seed=26)
        host = _pinned_zeros(_mha_host_shape(heads, groups, dim, page_size), dtype)
        _mha_backup(k, v, host, src_pages, dst_pages, groups, page_size, stride)
        torch.xpu.synchronize()
        expected = _ref_mha_backup(
            k,
            v,
            _pinned_zeros(host.shape, dtype),
            src_pages,
            dst_pages,
            page_size,
            groups,
        )
        _assert_bytes_equal(_u8(host).view(expected.shape), expected)
        k_dst, k_back, _ = _rows_8_past_16(tokens, heads, dim, dtype)
        v_dst, v_back, _ = _rows_8_past_16(tokens, heads, dim, dtype)
        _mha_load(host, k_dst[2], v_dst[2], host_tokens, dev_tokens, 2, stride)
        torch.xpu.synchronize()
        for c, dst in enumerate((k_dst[2], v_dst[2])):
            got = _u8(dst.cpu()).reshape(tokens, -1)
            _assert_bytes_equal(
                got[dev_tokens], _ref_mha_load_rows(host, host_tokens, 2, page_size, c)
            )
        dst_back = k_back + v_back
    for backing in dst_back:
        assert int(backing[:, -8:].count_nonzero()) == 0, "a row gap was written"


@pytest.mark.parametrize("launch", LAUNCHES)
@pytest.mark.parametrize("row_stride_mult", [1, 2, 3])
def test_mla_strided_rows_and_multi_item(row_stride_mult, launch):
    dim, page_size, dtype = 576, 16, torch.bfloat16
    tokens = DEVICE_PAGES * page_size
    row_stride = row_stride_mult * dim * dtype.itemsize if row_stride_mult > 1 else 0
    src, src_back = _device_layers(tokens, 1, dim, dtype, 16, row_stride_mult)
    host = _pinned_zeros((HOST_PAGES, NUM_LAYERS, page_size, dim), dtype)
    src_pages, dst_pages = torch.tensor([7, 2, 0, 5]), torch.tensor([3, 0, 5, 1])

    _mla_backup(src, host, src_pages, dst_pages, row_stride, **launch)
    torch.xpu.synchronize()
    expected = _ref_mla_backup(src, host.shape, dtype, src_pages, dst_pages)
    _assert_bytes_equal(_u8(host), expected)

    host_tokens = _shuffled(HOST_PAGES * page_size, 17)[:50]
    dev_tokens = _shuffled(tokens, 18)[:50]
    dst, dst_back = _empty_device_layers(tokens, 1, dim, dtype, row_stride_mult)
    _mla_load(host, dst[2], host_tokens, dev_tokens, 2, row_stride, **launch)
    torch.xpu.synchronize()
    got = _u8(dst[2].cpu())[:, 0]
    want = _u8(host)[host_tokens // page_size, 2, host_tokens % page_size]
    _assert_bytes_equal(got[dev_tokens], want)
    untouched = torch.ones(tokens, dtype=torch.bool)
    untouched[dev_tokens] = False
    assert int(got[untouched].count_nonzero()) == 0
    if row_stride_mult > 1:
        _assert_gaps_untouched(dst_back)


def test_empty_transfers_are_noops():
    heads, groups, dim, page_size, dtype = 8, 2, 128, 16, torch.bfloat16
    tokens = DEVICE_PAGES * page_size
    none = torch.empty(0, dtype=torch.int64)
    k, _ = _device_layers(tokens, heads, dim, dtype, seed=19)
    host = _random_bytes(_mha_host_shape(heads, groups, dim, page_size), dtype, 20)
    host = host.pin_memory()
    before = _u8(host).clone()
    _mha_backup(k, k, host, none, none, groups, page_size)
    k_dst, _ = _empty_device_layers(tokens, heads, dim, dtype)
    v_dst, _ = _empty_device_layers(tokens, heads, dim, dtype)
    _mha_load(host, k_dst[0], v_dst[0], none, none, 0)

    mla_src, _ = _device_layers(tokens, 1, 576, dtype, seed=21)
    mla_host = _random_bytes((HOST_PAGES, NUM_LAYERS, page_size, 576), dtype, 22)
    mla_host = mla_host.pin_memory()
    mla_before = _u8(mla_host).clone()
    _mla_backup(mla_src, mla_host, none, none)
    mla_dst, _ = _empty_device_layers(tokens, 1, 576, dtype)
    _mla_load(mla_host, mla_dst[0], none, none, 0)
    torch.xpu.synchronize()

    _assert_bytes_equal(_u8(host), before)
    _assert_bytes_equal(_u8(mla_host), mla_before)
    for t in (k_dst[0], v_dst[0], mla_dst[0]):
        assert int(_u8(t.cpu()).count_nonzero()) == 0


def _misaligned(shape, dtype):
    """An XPU tensor of `shape` whose data pointer is 4 bytes off 8-byte alignment."""
    nbytes = dtype.itemsize
    for n in shape:
        nbytes *= n
    raw = torch.zeros(nbytes + 8, dtype=torch.uint8, device=device)
    return raw[4 : 4 + nbytes].view(dtype).view(shape)


_LOAD = dict(heads=8, groups=2, dim=128, page_size=16, dtype=torch.bfloat16)
_LOAD_TOKENS = DEVICE_PAGES * _LOAD["page_size"]


def _valid_mha_load_args(**overrides):
    heads, groups, dim, page_size, dtype = _LOAD.values()
    args = dict(
        src=_pinned_zeros(_mha_host_shape(heads, groups, dim, page_size), dtype),
        dst_k=torch.zeros(_LOAD_TOKENS, heads, dim, dtype=dtype, device=device),
        dst_v=torch.zeros(_LOAD_TOKENS, heads, dim, dtype=dtype, device=device),
        src_indices=torch.tensor([0], device=device),
        dst_indices=torch.tensor([1], device=device),
        layer_id=0,
        num_layers=NUM_LAYERS,
        num_groups=groups,
        page_size=page_size,
        group_bytes=(heads // groups) * dim * dtype.itemsize,
    )
    args.update(overrides)
    return args


_H, _D, _T, _BF = _LOAD["heads"], _LOAD["dim"], _LOAD_TOKENS, torch.bfloat16


@pytest.mark.parametrize(
    "make_overrides,match",
    [
        (lambda: dict(layer_id=NUM_LAYERS), "layer_id out of range"),
        (lambda: dict(layer_id=-1), "layer_id out of range"),
        (lambda: dict(sgs_per_wg=65), "max work-group size"),
        (
            lambda: dict(
                dst_k=torch.zeros(_T, _H, _D, dtype=torch.float16, device=device),
                dst_v=torch.zeros(_T, _H, _D, dtype=torch.float16, device=device),
            ),
            "dtype must match",
        ),
        (lambda: dict(src_indices=torch.tensor([0])), "on the XPU device"),
        (
            lambda: dict(
                dst_indices=torch.tensor([1], dtype=torch.int32, device=device)
            ),
            "same dtype",
        ),
        (
            lambda: dict(
                src_indices=torch.tensor([0], dtype=torch.uint8, device=device),
                dst_indices=torch.tensor([1], dtype=torch.uint8, device=device),
            ),
            "int32 or int64",
        ),
        (
            lambda: dict(src=torch.zeros(_mha_host_shape(_H, 2, _D, 16), dtype=_BF)),
            "pinned",
        ),
        (
            lambda: dict(dst_k=torch.zeros(_T, _H, _D, dtype=_BF)),
            "dst_k must be on the XPU device",
        ),
        (
            lambda: dict(dst_k=torch.zeros(_T, 4, _D, dtype=_BF, device=device)),
            "dst_k row is",
        ),
        (
            lambda: dict(dst_v=torch.zeros(_T // 2, _H, _D, dtype=_BF, device=device)),
            "same shape",
        ),
        (lambda: dict(dst_k=_misaligned((_T, _H, _D), _BF)), "8-byte aligned"),
        (
            lambda: dict(
                dst_k=torch.zeros(_T, 2, _H, _D, dtype=_BF, device=device)[:, 0]
            ),
            "bytes apart",
        ),
        (
            lambda: dict(
                dst_k=torch.zeros(_T, _D, _H, dtype=_BF, device=device).transpose(1, 2)
            ),
            "packed",
        ),
    ],
)
def test_load_rejects_bad_arguments(make_overrides, match):
    with pytest.raises(RuntimeError, match=match):
        transfer_kv_per_layer_page_unified_lf(
            **_valid_mha_load_args(**make_overrides())
        )


def test_mla_rejects_wrong_host_rank():
    host = _pinned_zeros(_mha_host_shape(8, 2, 128, 16), torch.bfloat16)
    layers = [
        torch.zeros(_T, 1, 576, dtype=torch.bfloat16, device=device)
        for _ in range(NUM_LAYERS)
    ]
    idx = torch.tensor([0], device=device)
    common = dict(num_layers=NUM_LAYERS, page_size=16, row_bytes=576 * 2)
    with pytest.raises(RuntimeError, match="MLA page_unified host buffer must be"):
        transfer_kv_per_layer_mla_page_unified_lf(
            host, layers[0], idx, idx, layer_id=0, **common
        )
    with pytest.raises(RuntimeError, match="MLA page_unified host buffer must be"):
        transfer_kv_all_layer_mla_lf_page_unified(
            _ptr_table(layers), host, idx, idx, **common
        )


@pytest.mark.parametrize("is_mla", [False, True])
def test_geometry_derived_from_host_shape(is_mla):
    """Geometry left at -1 is read from the host shape: same bytes as explicit."""
    page_size, dtype = 16, torch.bfloat16
    heads, groups, dim = (1, 1, 576) if is_mla else (8, 2, 128)
    tokens = DEVICE_PAGES * page_size
    src_pages, dst_pages = torch.tensor([3, 0, 5]), torch.tensor([1, 4, 2])
    host_tokens, dev_tokens = (
        _shuffled(HOST_PAGES * page_size, 1)[:40],
        _shuffled(tokens, 2)[:40],
    )
    if is_mla:
        host_shape = (HOST_PAGES, NUM_LAYERS, page_size, dim)
    else:
        host_shape = _mha_host_shape(heads, groups, dim, page_size)
    k, _ = _device_layers(tokens, heads, dim, dtype, seed=3)
    v, _ = _device_layers(tokens, heads, dim, dtype, seed=4)
    hosts, loaded = [], []
    for derive in (False, True):
        host = _pinned_zeros(host_shape, dtype)
        dst_k = torch.zeros(tokens, heads, dim, dtype=dtype, device=device)
        dst_v = torch.zeros_like(dst_k)
        group_bytes = (
            host_shape[-1] * dtype.itemsize * (1 if is_mla else heads // groups)
        )
        if is_mla:
            geo = (
                {}
                if derive
                else dict(
                    num_layers=NUM_LAYERS, page_size=page_size, row_bytes=group_bytes
                )
            )
            transfer_kv_all_layer_mla_lf_page_unified(
                _ptr_table(k), host, src_pages.to(device), dst_pages.to(device), **geo
            )
            transfer_kv_per_layer_mla_page_unified_lf(
                host,
                dst_k,
                host_tokens.to(device),
                dev_tokens.to(device),
                layer_id=1,
                **geo,
            )
        else:
            geo = (
                {}
                if derive
                else dict(
                    num_layers=NUM_LAYERS,
                    num_groups=groups,
                    page_size=page_size,
                    group_bytes=group_bytes,
                )
            )
            transfer_kv_all_layer_lf_page_unified(
                _ptr_table(k),
                _ptr_table(v),
                host,
                src_pages.to(device),
                dst_pages.to(device),
                **geo,
            )
            transfer_kv_per_layer_page_unified_lf(
                host,
                dst_k,
                dst_v,
                host_tokens.to(device),
                dev_tokens.to(device),
                layer_id=1,
                **geo,
            )
        torch.xpu.synchronize()
        hosts.append(host)
        loaded.append((dst_k, dst_v))
    assert int(_u8(hosts[0]).count_nonzero()) > 0
    _assert_bytes_equal(hosts[1], hosts[0])
    _assert_bytes_equal(loaded[1][0], loaded[0][0])
    _assert_bytes_equal(loaded[1][1], loaded[0][1])


if __name__ == "__main__":
    pytest.main([__file__])
