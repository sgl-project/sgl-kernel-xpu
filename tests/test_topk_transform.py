import sys
from typing import Any, Callable, Dict, Optional, Tuple

import pytest
import torch
import torch.nn.functional as F
from sgl_kernel import (
    fast_topk_transform_fused,
    fast_topk_transform_ragged_fused,
    fast_topk_v2,
    topk_among_blocks,
    topk_transform,
    topk_transform_paged,
    topk_transform_ragged,
)


def _ref_torch_impl(
    score: torch.Tensor,
    seq_len: int,
    topk: int,
    row_starts: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    assert score.dim() == 2
    if row_starts is None:
        return torch.topk(score[:, :seq_len], topk, dim=-1, sorted=False).indices
    bs = score.shape[0]
    # Chunked vectorized gather bounds temporary int64 index memory (<256 MB).
    chunk = max(1, (32 * 1024 * 1024) // max(seq_len, 1))
    col_offsets = torch.arange(seq_len, device=score.device, dtype=torch.long)
    out = torch.empty((bs, topk), dtype=torch.long, device=score.device)
    for start in range(0, bs, chunk):
        end = min(start + chunk, bs)
        col_idx = row_starts[start:end].to(torch.long).unsqueeze(1) + col_offsets
        sliced = torch.gather(score[start:end], 1, col_idx)
        out[start:end] = torch.topk(sliced, topk, dim=-1, sorted=False).indices
    return out


def _ref_torch_transform_decode_impl(
    score: torch.Tensor,
    seq_len: int,
    src_page_table: torch.Tensor,
    topk: int,
    row_starts: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    batch_size, _ = score.shape
    assert score.shape[0] == src_page_table.shape[0]
    assert seq_len >= topk
    indices = _ref_torch_impl(score, seq_len, topk, row_starts=row_starts)
    topk_indices = torch.empty(
        (batch_size, topk), dtype=torch.int32, device=score.device
    )
    for i in range(batch_size):
        topk_indices[i] = src_page_table[i, indices[i]]
    return topk_indices


def _ref_torch_transform_ragged_impl(
    score: torch.Tensor,
    seq_len: int,
    topk_indices_offset: torch.Tensor,
    topk: int,
    row_starts: torch.Tensor,
) -> torch.Tensor:
    assert score.shape[0] == topk_indices_offset.shape[0]
    assert seq_len >= topk
    indices = _ref_torch_impl(score, seq_len, topk, row_starts=row_starts)

    mask = indices != -1
    topk_indices_offset = topk_indices_offset.unsqueeze(1)
    return torch.where(mask, indices + topk_indices_offset, indices)


def assert_equal(
    score: torch.Tensor,
    indices_ref: torch.Tensor,
    indices_our: torch.Tensor,
    bs: int,
    k: int,
    seq_len: int,
    topk_indices_offset: Optional[torch.Tensor] = None,
    row_starts: Optional[torch.Tensor] = None,
    max_permit_error: int = 0,
):
    # Fast device-side check: require exact shape match to prevent broadcasting,
    # then skip host transfers and Python set diffs for exact rows.
    assert (
        indices_our.shape == indices_ref.shape
    ), f"Shape mismatch: {indices_our.shape} vs {indices_ref.shape}"
    row_mismatch = (indices_our != indices_ref).any(dim=-1)
    if not row_mismatch.any():
        return

    mismatch_rows = (
        torch.nonzero(row_mismatch, as_tuple=False).squeeze(-1).cpu().tolist()
    )
    indices_our_cpu = indices_our[row_mismatch].cpu().tolist()
    indices_ref_cpu = indices_ref[row_mismatch].cpu().tolist()

    wrong_values = 0
    for idx_in_sub, i in enumerate(mismatch_rows):
        indices_ref_set_i = set(indices_ref_cpu[idx_in_sub])
        indices_our_set_i = set(indices_our_cpu[idx_in_sub])
        more = indices_our_set_i - indices_ref_set_i
        less = indices_ref_set_i - indices_our_set_i
        offset = topk_indices_offset[i].item() if topk_indices_offset is not None else 0
        row_start = row_starts[i].item() if row_starts is not None else 0
        if len(more) > 0 or len(less) > 0:
            more_values = sorted(
                score[i, idx - offset + row_start].item() for idx in more
            )
            less_values = sorted(
                score[i, idx - offset + row_start].item() for idx in less
            )
            if more_values != less_values:
                wrong_values += len(more)
                print(
                    f"{bs=}, {k=}, {seq_len=}, {i=}, {more=}, {less=} failed, with {more_values=}, {less_values=}"
                )
        assert wrong_values <= max_permit_error, f"{wrong_values=}, {max_permit_error=}"


def _setup_fast_topk_v2(bs: int, seq_len: int, has_row_starts: bool):
    torch.manual_seed(42)

    score = torch.randn(
        bs,
        seq_len + (2048 if has_row_starts else 0),
        dtype=torch.float32,
        device="xpu",
    )
    lengths = torch.full((bs,), seq_len, dtype=torch.int32, device="xpu")

    if has_row_starts:
        row_starts = torch.randint(0, 2048, (bs,), dtype=torch.int32, device="xpu")
    else:
        row_starts = None

    return score, lengths, row_starts


def _setup_fast_topk_transform_fused(bs: int, seq_len: int, mode: str):
    torch.manual_seed(42)

    # NOTE: for decode, cumulative seqlens_q is just 0..=bs
    # NOTE: since page table is arange, they equal topk indices
    if mode == "decode":
        step = 1
    else:
        step = 4 if bs % 4 == 0 else 1
    num_tokens = bs
    bs = bs // step

    if mode == "extend":
        row_starts = torch.randint(0, 2048, (bs,), dtype=torch.int32, device="xpu")
    else:
        row_starts = None

    score = torch.randn(
        bs,
        seq_len + (2048 if row_starts is not None else 0),
        dtype=torch.float32,
        device="xpu",
    )
    lengths = torch.full((bs,), seq_len, dtype=torch.int32, device="xpu")
    cu_seqlens_q = torch.arange(
        0, num_tokens + 1, step=step, dtype=torch.int32, device="xpu"
    )
    src_page_table = torch.arange(0, seq_len, dtype=torch.int32, device="xpu")
    src_page_table = src_page_table.unsqueeze(0).expand(bs, -1)

    return bs, score, lengths, row_starts, cu_seqlens_q, src_page_table


def _setup_fast_topk_transform_ragged(bs: int, seq_len: int, has_row_starts: bool):
    # Used in prefill only
    torch.manual_seed(42)

    # bs: # of q tokens
    score = torch.randn(
        bs,
        seq_len + (2048 if has_row_starts else 0),
        dtype=torch.float32,
        device="xpu",
    )
    # kv_len
    if has_row_starts:
        row_starts = torch.randint(0, 2048, (bs,), dtype=torch.int32, device="xpu")
    else:
        row_starts = None
    lengths = torch.full((bs,), seq_len, dtype=torch.int32, device="xpu")
    topk_indices_offset = torch.randint(0, 1024, (bs,), dtype=torch.int32, device="xpu")

    return score, lengths, row_starts, topk_indices_offset


@pytest.mark.parametrize("bs", [1, 132, 256, 4096])
@pytest.mark.parametrize("k", [2048])
@pytest.mark.parametrize("seq_len", [2048, 4096, 16384, 65536])
@pytest.mark.parametrize("has_row_starts", [True, False])
@torch.inference_mode()
def test_fast_topk_v2(bs: int, k: int, seq_len: int, has_row_starts: bool) -> None:
    score, lengths, row_starts = _setup_fast_topk_v2(bs, seq_len, has_row_starts)

    indices_ref = _ref_torch_impl(score, seq_len, k, row_starts=row_starts)
    indices_our = fast_topk_v2(score, lengths, k, row_starts=row_starts)

    # sort and compare
    indices_ref = torch.sort(indices_ref, dim=-1).values
    indices_our = torch.sort(indices_our, dim=-1).values

    # Tests can pass with max_permit_error=3, set to 5 for safety
    assert_equal(
        score,
        indices_ref,
        indices_our,
        bs,
        k,
        seq_len,
        row_starts=row_starts,
        max_permit_error=5,
    )


@torch.inference_mode()
def test_fast_topk_v2_non_default_stream() -> None:
    stream = torch.xpu.Stream()
    with torch.xpu.stream(stream):
        bs, k, seq_len = 8, 2048, 4096
        score, lengths, row_starts = _setup_fast_topk_v2(bs, seq_len, True)
        indices_ref = _ref_torch_impl(score, seq_len, k, row_starts=row_starts)
        indices_our = fast_topk_v2(score, lengths, k, row_starts=row_starts)
        indices_ref = torch.sort(indices_ref, dim=-1).values
        indices_our = torch.sort(indices_our, dim=-1).values
        assert_equal(
            score,
            indices_ref,
            indices_our,
            bs,
            k,
            seq_len,
            row_starts=row_starts,
            max_permit_error=5,
        )


@pytest.mark.parametrize("bs", [1, 4])
@pytest.mark.parametrize("seq_len", [0, 1, 511, 512, 513, 1024, 4096, 16384])
@pytest.mark.parametrize("has_row_starts", [True, False])
@torch.inference_mode()
def test_fast_topk_v2_512(bs: int, seq_len: int, has_row_starts: bool) -> None:
    score, lengths, row_starts = _setup_fast_topk_v2(bs, seq_len, has_row_starts)
    indices = fast_topk_v2(score, lengths, 512, row_starts=row_starts)

    assert indices.shape == (bs, 512)
    if seq_len <= 512:
        expected = torch.arange(512, device="xpu", dtype=torch.int32)
        expected[seq_len:] = -1
        torch.testing.assert_close(indices, expected.expand(bs, -1))
    else:
        indices_ref = _ref_torch_impl(score, seq_len, 512, row_starts=row_starts)
        assert_equal(
            score,
            indices_ref,
            indices,
            bs,
            512,
            seq_len,
            row_starts=row_starts,
            max_permit_error=5,
        )


@torch.inference_mode()
def test_fast_topk_v2_512_mixed_lengths() -> None:
    score = torch.randn(4, 2100, dtype=torch.float32, device="xpu")
    lengths = torch.tensor([0, 511, 513, 2048], dtype=torch.int32, device="xpu")
    row_starts = torch.tensor([3, 7, 1, 0], dtype=torch.int32, device="xpu")
    indices = fast_topk_v2(score, lengths, 512, row_starts=row_starts)

    for row, length in enumerate(lengths.tolist()):
        if length <= 512:
            expected = torch.arange(512, device="xpu", dtype=torch.int32)
            expected[length:] = -1
            torch.testing.assert_close(indices[row], expected)
        else:
            start = row_starts[row].item()
            reference = torch.topk(score[row, start : start + length], 512).indices
            assert set(indices[row].tolist()) == set(reference.tolist())


@pytest.mark.parametrize("k", [512, 2048])
@pytest.mark.parametrize("length", [2049, 3001, 8192, 8193, 16384, 16385])
@pytest.mark.parametrize("has_row_starts", [False, True])
@pytest.mark.parametrize(
    "distribution", ["random", "one_bin", "negative_bin", "mixed", "equal"]
)
@torch.inference_mode()
def test_fast_topk_v2_dsa_correctness(k, length, has_row_starts, distribution):
    generator = torch.Generator().manual_seed(7)
    starts = [1, 3, 5] if has_row_starts else [0, 0, 0]
    score = torch.rand(3, length + max(starts), generator=generator)
    if distribution in ("one_bin", "negative_bin", "mixed"):
        score = 1.0 + score * 0.001
        if distribution == "negative_bin":
            score = -score
        if distribution == "mixed":
            score[:, :100] = 2.0
    elif distribution == "equal":
        score.fill_(1.0)
    lengths = [length, length - 3, k - 1]
    result = fast_topk_v2(
        score.to("xpu"),
        torch.tensor(lengths, dtype=torch.int32, device="xpu"),
        k,
        row_starts=(
            torch.tensor(starts, dtype=torch.int32, device="xpu")
            if has_row_starts
            else None
        ),
    ).cpu()

    for row, (start, n) in enumerate(zip(starts, lengths)):
        selected = result[row, : min(n, k)].long()
        assert selected.unique().numel() == min(n, k)
        assert (selected >= 0).all() and (selected < n).all()
        values = score[row, start : start + n]
        torch.testing.assert_close(
            values[selected].sort().values,
            values.topk(min(n, k)).values.sort().values,
            rtol=0,
            atol=0,
        )
        if n < k:
            assert (result[row, n:] == -1).all()


@pytest.mark.parametrize("length", [3001, 8193, 16385])
@torch.inference_mode()
def test_fast_topk_v2_infinite_scores(length):
    score = torch.full((2, length), -float("inf"))
    score[0, :20] = float("inf")
    score[0, 20:100] = 1e20
    score[1, :1000] = float("inf")
    result = fast_topk_v2(
        score.to("xpu"), torch.full((2,), length, dtype=torch.int32, device="xpu"), 512
    ).cpu()
    for row in range(2):
        indices = result[row].long()
        assert indices.unique().numel() == 512
        assert (indices >= 0).all() and (indices < length).all()
        torch.testing.assert_close(
            score[row, indices].sort().values,
            score[row].topk(512).values.sort().values,
            rtol=0,
            atol=0,
        )


@pytest.mark.parametrize(
    "length", [pytest.param(513, id="short"), pytest.param(16385, id="long")]
)
@pytest.mark.parametrize("negative_nan", [False, True], ids=["positive", "negative"])
@torch.inference_mode()
def test_fast_topk_v2_nan_scores(length, negative_nan):
    score = torch.ones((1, length), dtype=torch.float32)
    nan_bits = -0x00400000 if negative_nan else 0x7FC00000
    score[0, :20] = torch.tensor([nan_bits], dtype=torch.int32).view(torch.float32)[0]
    result = fast_topk_v2(
        score.to("xpu"), torch.tensor([length], dtype=torch.int32, device="xpu"), 512
    ).cpu()

    indices = result[0].long()
    assert indices.unique().numel() == 512
    assert ((indices >= 0) & (indices < length)).all()
    selected_scores = score[0, indices]
    assert selected_scores.isnan().sum() == 20
    assert (selected_scores == 1.0).sum() == 492


@pytest.mark.parametrize(
    "batch,width",
    [pytest.param(256, 2048, id="narrow"), pytest.param(4096, 8192, id="medium")],
)
@pytest.mark.parametrize("nan_count", [20, 513], ids=["below-k", "above-k"])
@pytest.mark.parametrize("negative_nan", [False, True], ids=["positive", "negative"])
@torch.inference_mode()
def test_fast_topk_v2_prefill_nan(batch, width, nan_count, negative_nan):
    score = torch.ones((batch, width), dtype=torch.float32)
    nan_bits = -0x00400000 if negative_nan else 0x7FC00000
    score[0, :nan_count] = torch.tensor([nan_bits], dtype=torch.int32).view(
        torch.float32
    )[0]
    result = fast_topk_v2(
        score.to("xpu"),
        torch.full((batch,), width, dtype=torch.int32, device="xpu"),
        512,
    ).cpu()

    indices = result[0].long()
    assert indices.unique().numel() == 512
    assert ((indices >= 0) & (indices < width)).all()
    selected_scores = score[0, indices]
    selected_nans = min(nan_count, 512)
    assert selected_scores.isnan().sum() == selected_nans
    assert (selected_scores == 1.0).sum() == 512 - selected_nans


# Batches around each switch between the 1024-thread kernel and the many-row kernel.
@pytest.mark.parametrize("k", [512, 2048])
@pytest.mark.parametrize(
    "batch,width",
    [
        (255, 2048),
        (256, 2048),
        (257, 2048),
        (4096, 513),
        (4097, 3001),
        (2047, 4096),
        (2048, 4096),
        (2047, 6144),
        (2048, 6144),
        (2049, 6144),
        (2048, 6145),
        (4095, 6145),
        (4096, 6145),
        (4095, 8192),
        (4096, 8192),
        (4096, 10240),
        (4096, 10241),
    ],
)
@pytest.mark.parametrize("has_row_starts", [False, True])
@torch.inference_mode()
def test_fast_topk_v2_windows(k, batch, width, has_row_starts):
    generator = torch.Generator().manual_seed(29)
    starts = torch.arange(batch, dtype=torch.int32) % 8 if has_row_starts else None
    max_lengths = (
        width - starts
        if starts is not None
        else torch.full((batch,), width, dtype=torch.int32)
    )
    lengths = torch.minimum(torch.linspace(0, width, batch).int(), max_lengths)
    lengths[:4] = torch.minimum(torch.tensor([0, k - 1, k, k + 1]), max_lengths[:4])
    lengths[-4:] = max_lengths[-4:]
    score = torch.randn(batch, width, generator=generator)
    result = fast_topk_v2(
        score.to("xpu"),
        lengths.to("xpu"),
        k,
        row_starts=starts.to("xpu") if starts is not None else None,
    ).cpu()

    rows = list(range(4)) + torch.linspace(4, batch - 1, 12).long().tolist()
    for row in rows:
        n = int(lengths[row])
        start = int(starts[row]) if starts is not None else 0
        indices = result[row, : min(n, k)].long()
        assert indices.unique().numel() == min(n, k)
        assert ((indices >= 0) & (indices < n)).all()
        values = score[row, start : start + n]
        torch.testing.assert_close(
            values[indices].sort().values,
            values.topk(min(n, k)).values.sort().values,
            rtol=0,
            atol=0,
        )
        if n <= k:
            torch.testing.assert_close(result[row, :n], torch.arange(n).int())
            assert (result[row, n:] == -1).all()


# Rows whose threshold bin holds many (or all) scores, on the many-row kernel.
@pytest.mark.parametrize("k", [512, 2048])
@pytest.mark.parametrize("width", [4096, 8192])
@pytest.mark.parametrize(
    "distribution",
    [
        "candidates128",
        "candidates129",
        "candidates256",
        "candidates257",
        "one_bin",
        "negative_bin",
        "equal",
        "infinite",
        "huge",
        "tiny",
    ],
)
@torch.inference_mode()
def test_fast_topk_v2_ties(k, width, distribution):
    generator = torch.Generator().manual_seed(31)
    batch = 4096
    starts = torch.arange(batch, dtype=torch.int32) % 4
    lengths = width - starts - torch.arange(batch, dtype=torch.int32) % 8
    score = 1.0 + torch.rand(batch, width, generator=generator) * 0.001
    if distribution.startswith("candidates"):
        count = int(distribution.removeprefix("candidates"))
        score.fill_(-2.0)
        for start in range(4):
            score[start::4, start : start + k - 1] = 2.0
            score[start::4, start + k - 1 : start + k - 1 + count] = (
                1.0 + torch.arange(count) * 1e-6
            )
    elif distribution == "negative_bin":
        score.neg_()
    elif distribution == "equal":
        score.zero_()
    elif distribution == "infinite":
        score.fill_(-float("inf"))
        score[:, 4:104] = float("inf")
        score[:, 104:1004] = 1e20
    elif distribution == "huge":
        score.mul_(1e20)
    elif distribution == "tiny":
        score = (score - 1.0005) * 1e-30
    result = fast_topk_v2(
        score.to("xpu"), lengths.to("xpu"), k, row_starts=starts.to("xpu")
    ).cpu()
    for row in range(16):
        n, start = int(lengths[row]), int(starts[row])
        indices = result[row].long()
        assert indices.unique().numel() == k
        assert ((indices >= 0) & (indices < n)).all()
        values = score[row, start : start + n]
        torch.testing.assert_close(
            values[indices].sort().values,
            values.topk(k).values.sort().values,
            rtol=0,
            atol=0,
        )


@pytest.mark.parametrize("width", [4096, 4097])
@torch.inference_mode()
def test_fast_topk_v2_prefill_graph(width):
    score = torch.randn(4096, width, device="xpu")
    score[::2] = 1.0 + score[::2] * 0.0001
    lengths = torch.full((4096,), width, dtype=torch.int32, device="xpu")
    for _ in range(3):
        fast_topk_v2(score, lengths, 512)
    torch.xpu.synchronize()
    graph = torch.xpu.XPUGraph()
    with torch.xpu.graph(graph):
        output = fast_topk_v2(score, lengths, 512)
    score.neg_()
    graph.replay()
    indices = output[:4].cpu().long()
    values = score[:4].cpu()
    assert ((indices >= 0) & (indices < width)).all()
    ordered = indices.sort().values
    assert (ordered[:, 1:] > ordered[:, :-1]).all()
    torch.testing.assert_close(
        values.gather(1, indices).sort().values,
        values.topk(512).values.sort().values,
        rtol=0,
        atol=0,
    )


def test_fast_topk_v2_rejects_unsupported_k() -> None:
    score, lengths, _ = _setup_fast_topk_v2(1, 1024, False)
    with pytest.raises(RuntimeError, match="only supports topk=512 or 2048"):
        fast_topk_v2(score, lengths, 256)


@pytest.mark.parametrize("bs", [1, 132, 256, 4096])
@pytest.mark.parametrize("k", [2048])  # we only support 2048 now
@pytest.mark.parametrize("seq_len", [2048, 4096, 16384, 65536])
@pytest.mark.parametrize("mode", ["extend", "decode", "target_verify"])
@torch.inference_mode()
def test_fast_topk_transform_fused(bs: int, k: int, seq_len: int, mode: str) -> None:
    bs, score, lengths, row_starts, cu_seqlens_q, src_page_table = (
        _setup_fast_topk_transform_fused(bs, seq_len, mode)
    )

    dst_page_table_ref = _ref_torch_transform_decode_impl(
        score=score,
        seq_len=seq_len,
        src_page_table=src_page_table,
        topk=k,
        row_starts=row_starts,
    )
    dst_page_table_our = fast_topk_transform_fused(
        score=score,
        lengths=lengths,
        page_table_size_1=src_page_table,
        cu_seqlens_q=cu_seqlens_q,
        topk=k,
        row_starts=row_starts,
    )

    # sort and compare
    dst_page_table_our = torch.sort(dst_page_table_our, dim=-1).values
    dst_page_table_ref = torch.sort(dst_page_table_ref, dim=-1).values

    assert_equal(
        score,
        dst_page_table_ref,
        dst_page_table_our,
        bs,
        k,
        seq_len,
        row_starts=row_starts,
        max_permit_error=5,
    )


@pytest.mark.parametrize("bs", [1, 132, 256, 4096])
@pytest.mark.parametrize("k", [2048])  # we only support 2048 now
@pytest.mark.parametrize("seq_len", [2048, 4096, 16384, 65536])
@pytest.mark.parametrize("has_row_starts", [True, False])
@torch.inference_mode()
def test_fast_topk_transform_ragged(
    bs: int, k: int, seq_len: int, has_row_starts: bool
) -> None:
    score, lengths, row_starts, topk_indices_offset = _setup_fast_topk_transform_ragged(
        bs, seq_len, has_row_starts
    )

    dst_page_table_ref = _ref_torch_transform_ragged_impl(
        score=score,
        seq_len=seq_len,
        topk_indices_offset=topk_indices_offset,
        topk=k,
        row_starts=row_starts,
    )
    dst_page_table_our = fast_topk_transform_ragged_fused(
        score=score,
        lengths=lengths,
        topk_indices_offset=topk_indices_offset,
        topk=k,
        row_starts=row_starts,
    )

    # sort and compare
    dst_page_table_our = torch.sort(dst_page_table_our, dim=-1).values
    dst_page_table_ref = torch.sort(dst_page_table_ref, dim=-1).values

    assert_equal(
        score,
        dst_page_table_ref,
        dst_page_table_our,
        bs,
        k,
        seq_len,
        topk_indices_offset,
        row_starts=row_starts,
        max_permit_error=5,
    )


_arange_cache: Dict[str, torch.Tensor] = {}


def _topk_transform_vectorized(
    scores: torch.Tensor,
    seq_lens: torch.Tensor,
    page_tables: Optional[torch.Tensor],
    out_page_indices: torch.Tensor,
    page_size: int,
    out_raw_indices: Optional[torch.Tensor] = None,
    topk_op: Callable[..., Tuple[torch.Tensor, torch.Tensor]] = torch.topk,
    topk_op_kwargs: Optional[Dict[str, object]] = None,
    contiguous_topk_input: bool = False,
) -> None:
    TOPK = out_page_indices.shape[1]
    batch_size = scores.shape[0]
    max_seq_len = scores.shape[1]
    device = scores.device

    page_bits = (page_size - 1).bit_length() if page_size > 1 else 0
    page_mask = page_size - 1

    cache = _arange_cache
    key_seq = f"arange_{max_seq_len}_{device}"
    key_topk = f"arange_{TOPK}_{device}"
    key_bs = f"arange_{batch_size}_{device}"
    if key_seq not in cache:
        cache[key_seq] = torch.arange(max_seq_len, device=device)
    if key_topk not in cache:
        cache[key_topk] = torch.arange(TOPK, device=device, dtype=torch.int32)
    if key_bs not in cache:
        cache[key_bs] = torch.arange(batch_size, device=device)

    positions = cache[key_seq].unsqueeze(0).expand(batch_size, -1)

    if (seq_lens == max_seq_len).all():
        masked_scores = scores
    else:
        valid_mask = positions < seq_lens.unsqueeze(1)
        masked_scores = scores.clone()
        masked_scores.masked_fill_(~valid_mask, float("-inf"))

    actual_k = min(TOPK, max_seq_len)
    topk_kwargs = (
        {"dim": 1, "largest": True, "sorted": False}
        if topk_op_kwargs is None
        else topk_op_kwargs
    )
    topk_input = masked_scores.contiguous() if contiguous_topk_input else masked_scores
    _, raw_indices = topk_op(topk_input, actual_k, **topk_kwargs)
    raw_indices = raw_indices.to(torch.int32)

    if actual_k < TOPK:
        raw_indices = F.pad(raw_indices, (0, TOPK - actual_k), value=0)

    batch_indices = cache[key_bs].unsqueeze(1).expand(-1, TOPK)
    gathered_scores = scores[
        batch_indices.flatten(), raw_indices.clamp(min=0).flatten()
    ].view(batch_size, TOPK)

    valid_topk = gathered_scores != float("-inf")
    if actual_k < TOPK:
        pad_mask = cache[key_topk].unsqueeze(0) >= actual_k
        valid_topk = valid_topk & ~pad_mask

    needs_sequential = seq_lens <= TOPK
    sequential_indices = cache[key_topk].unsqueeze(0).expand(batch_size, -1)
    sequential_valid = sequential_indices < seq_lens.unsqueeze(1)

    seq_indices_or_neg1 = sequential_indices.clone()
    seq_indices_or_neg1.masked_fill_(~sequential_valid, -1)

    needs_seq_mask = needs_sequential.unsqueeze(1).expand(-1, TOPK)
    raw_indices = torch.where(needs_seq_mask, seq_indices_or_neg1, raw_indices)
    valid_topk = torch.where(needs_seq_mask, sequential_valid, valid_topk)

    if page_tables is None:
        raw_indices = raw_indices.clone()
        raw_indices.masked_fill_(~valid_topk, -1)
        out_page_indices.copy_(raw_indices)
        if out_raw_indices is not None:
            out_raw_indices.copy_(raw_indices)
        return

    page_idx = raw_indices >> page_bits
    offset_in_page = raw_indices & page_mask

    page_idx_clamped = torch.clamp(page_idx, min=0)
    physical_pages = torch.gather(page_tables, dim=1, index=page_idx_clamped.long())

    page_indices = (physical_pages << page_bits) | offset_in_page
    page_indices = page_indices.to(torch.int32)
    page_indices.masked_fill_(~valid_topk, -1)

    out_page_indices.copy_(page_indices)

    if out_raw_indices is not None:
        raw_indices = raw_indices.clone()
        raw_indices.masked_fill_(~valid_topk, -1)
        out_raw_indices.copy_(raw_indices)


def _ref_torch_topk_transform_impl(
    scores: torch.Tensor,
    seq_lens: torch.Tensor,
    page_tables: Optional[torch.Tensor],
    out_page_indices: torch.Tensor,
    page_size: int,
    out_raw_indices: Optional[torch.Tensor] = None,
) -> None:
    """Verbatim copy of sglang's vectorised PyTorch fallback."""
    _topk_transform_vectorized(
        scores,
        seq_lens,
        page_tables,
        out_page_indices,
        page_size,
        out_raw_indices,
        topk_op=torch.topk,
        topk_op_kwargs={"dim": 1, "largest": True, "sorted": False},
    )


def _setup_topk_transform(
    bs: int,
    seq_len: int,
    page_size: int,
    length_override: Optional[int] = None,
):
    torch.manual_seed(42)
    stream = torch.xpu.Stream()
    torch.xpu.set_stream(stream)

    score = torch.randn(bs, seq_len, dtype=torch.float32, device="xpu")

    length_val = seq_len if length_override is None else length_override
    lengths = torch.full((bs,), length_val, dtype=torch.int32, device="xpu")

    num_pages = (seq_len + page_size - 1) // page_size
    page_table = (
        torch.arange(0, num_pages, dtype=torch.int32, device="xpu")
        .unsqueeze(0)
        .expand(bs, -1)
        .contiguous()
    )
    return score, lengths, page_table


def _setup_topk_transform_paged(
    bs: int,
    seq_len: int,
    page_size: int,
    length_override: Optional[int] = None,
):
    torch.manual_seed(42)
    stream = torch.xpu.Stream()
    torch.xpu.set_stream(stream)

    score = torch.randn(bs, seq_len, dtype=torch.float32, device="xpu")

    length_val = seq_len if length_override is None else length_override
    lengths = torch.full((bs,), length_val, dtype=torch.int32, device="xpu")

    num_pages = (seq_len + page_size - 1) // page_size
    page_table = (
        torch.arange(0, num_pages, dtype=torch.int32, device="xpu")
        .unsqueeze(0)
        .expand(bs, -1)
        .contiguous()
    )
    return score, lengths, page_table


def _ref_topk_transform(
    score: torch.Tensor,
    lengths: torch.Tensor,
    page_table: Optional[torch.Tensor],
    page_size: int,
    topk: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    bs = score.shape[0]
    device = score.device
    out_pi = torch.full((bs, topk), -1, dtype=torch.int32, device=device)
    out_ri = torch.full((bs, topk), -1, dtype=torch.int32, device=device)
    # The upstream ref reads ``seq_lens`` as an int32 tensor sized like the
    # batch; our callers already pass such a tensor for ``lengths`` so no
    # reshape/dtype coercion is needed.
    _ref_torch_topk_transform_impl(
        score, lengths, page_table, out_pi, page_size, out_ri
    )
    return out_pi, out_ri


def _setup_topk_transform_ragged(
    bs: int,
    seq_len: int,
    has_row_starts: bool,
    length_override: Optional[int] = None,
):
    torch.manual_seed(42)
    stream = torch.xpu.Stream()
    torch.xpu.set_stream(stream)

    score = torch.randn(
        bs,
        seq_len + (2048 if has_row_starts else 0),
        dtype=torch.float32,
        device="xpu",
    )
    if has_row_starts:
        row_starts = torch.randint(0, 2048, (bs,), dtype=torch.int32, device="xpu")
    else:
        row_starts = None
    length_val = seq_len if length_override is None else length_override
    lengths = torch.full((bs,), length_val, dtype=torch.int32, device="xpu")
    out_offsets = torch.randint(0, 1024, (bs,), dtype=torch.int32, device="xpu")

    return score, lengths, row_starts, out_offsets


def _ref_topk_transform_ragged(
    score: torch.Tensor,
    lengths: torch.Tensor,
    out_offsets: torch.Tensor,
    topk: int,
    row_starts: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Per-row window top-k, ``-1`` padded, rebased by ``out_offsets``.

    Row ``i`` selects (up to) ``topk`` indices from
    ``score[i, start : start + lengths[i]]`` (``start = row_starts[i]``, 0 when
    omitted). When ``lengths[i] <= topk`` every window position is selected
    (order doesn't matter -- callers compare as sets).
    """
    bs = score.shape[0]
    device = score.device
    out = torch.full((bs, topk), -1, dtype=torch.int32, device=device)
    lengths_cpu = lengths.cpu().tolist()
    starts_cpu = row_starts.cpu().tolist() if row_starts is not None else [0] * bs
    offsets_cpu = out_offsets.cpu().tolist()
    for i in range(bs):
        length = lengths_cpu[i]
        start = starts_cpu[i]
        offset = offsets_cpu[i]
        k = min(topk, length)
        if k > 0:
            window = score[i, start : start + length]
            idx = torch.topk(window, k, dim=-1, sorted=False).indices.to(torch.int32)
            out[i, :k] = idx + offset
    return out


@pytest.mark.parametrize("bs", [1, 132, 256, 4096])
@pytest.mark.parametrize("topk", [512, 1024])
@pytest.mark.parametrize("seq_len", [4096, 16384, 65536])
@pytest.mark.parametrize("page_size", [1, 64, 256])
@pytest.mark.parametrize("with_raw", [False, True])
@torch.inference_mode()
def test_topk_transform(
    bs: int, topk: int, seq_len: int, page_size: int, with_raw: bool
) -> None:
    score, lengths, page_table = _setup_topk_transform(bs, seq_len, page_size)

    out_page = torch.full((bs, topk), -1, dtype=torch.int32, device="xpu")
    out_raw = (
        torch.full((bs, topk), -1, dtype=torch.int32, device="xpu")
        if with_raw
        else None
    )
    topk_transform(score, lengths, page_table, out_page, page_size, out_raw)

    ref_page, ref_raw = _ref_topk_transform(score, lengths, page_table, page_size, topk)

    assert_equal(
        score,
        torch.sort(ref_page, dim=-1).values,
        torch.sort(out_page, dim=-1).values,
        bs,
        topk,
        seq_len,
        max_permit_error=5,
    )

    if with_raw:
        assert_equal(
            score,
            torch.sort(ref_raw, dim=-1).values,
            torch.sort(out_raw, dim=-1).values,
            bs,
            topk,
            seq_len,
            max_permit_error=5,
        )


def _topk_among_blocks_candidates(
    scores: torch.Tensor,
    lengths: torch.Tensor,
    blocks: torch.Tensor,
    block_size: int,
) -> list:
    """Per row, the int64 positions a selection may pick: in a valid block,
    below the row length and not -inf."""
    batch_size, width = scores.shape
    lengths_cpu = lengths.cpu().tolist()
    blocks_cpu = blocks.cpu().tolist()
    candidates = []
    for row in range(batch_size):
        positions = [
            block * block_size + offset
            for block in blocks_cpu[row]
            if 0 <= block <= (width - 1) // block_size
            for offset in range(block_size)
            if block * block_size + offset < min(width, lengths_cpu[row])
        ]
        positions = torch.tensor(positions, dtype=torch.int64, device=scores.device)
        if positions.numel():
            positions = positions[scores[row, positions].float() != float("-inf")]
        candidates.append(positions)
    return candidates


def _assert_valid_topk_selection(
    actual: torch.Tensor,
    expected: torch.Tensor,
    scores: torch.Tensor,
    candidates: list,
) -> None:
    """Scores can tie at the cutoff, so compare what was selected, not which
    tied position: per row the same count of distinct candidate positions with
    the same multiset of scores as the reference; every other entry is -1."""
    for row, candidate_positions in enumerate(candidates):
        picked = actual[row].long()
        assert bool((picked >= -1).all()), picked
        picked = picked[picked >= 0]
        count = picked.numel()
        ref = expected[row][expected[row] >= 0]
        assert count == ref.numel(), (row, count, ref.numel())
        assert picked.unique().numel() == count
        assert bool(torch.isin(picked, candidate_positions).all())
        torch.testing.assert_close(
            torch.sort(scores[row, picked].float()).values,
            torch.sort(scores[row, ref].float()).values,
            rtol=0.0,
            atol=0.0,
        )


def _topk_among_blocks_reference(
    scores: torch.Tensor,
    lengths: torch.Tensor,
    blocks: torch.Tensor,
    topk: int,
    block_size: int,
) -> torch.Tensor:
    batch_size = scores.shape[0]
    result = torch.full((batch_size, topk), -1, dtype=torch.int64, device=scores.device)
    for row, candidate_positions in enumerate(
        _topk_among_blocks_candidates(scores, lengths, blocks, block_size)
    ):
        candidate_scores = scores[row, candidate_positions].float()
        selected_count = min(topk, candidate_positions.numel())
        if selected_count:
            selected = torch.topk(
                candidate_scores, selected_count, sorted=False
            ).indices
            result[row, :selected_count] = candidate_positions[selected]
    return result


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize(
    ("block_size", "block_count", "topk", "batch_size"),
    [
        (4, 3, 5, 4),
        (4, 3, 16, 4),
        (8, 32, 512, 132),
        (8, 64, 512, 132),
        (8, 128, 512, 132),
        (8, 128, 1024, 132),
    ],
)
@torch.inference_mode()
def test_topk_among_blocks(
    dtype: torch.dtype, block_size: int, block_count: int, topk: int, batch_size: int
) -> None:
    torch.manual_seed(42)
    width = 17 if block_size == 4 else block_count * block_size
    scores_storage = torch.randn(batch_size, width * 2, dtype=dtype, device="xpu")
    scores = scores_storage[:, ::2]
    if block_size == 4:
        scores[0, 13] = float("-inf")
        scores[2, :4] = float("-inf")
        lengths = torch.tensor([17, 10, 4, 0], dtype=torch.int64, device="xpu")
        blocks = torch.tensor(
            [[3, 0, 2], [1, 3, -1], [0, 2, -1], [-1, -2, 99]],
            dtype=torch.int64,
            device="xpu",
        )
    else:
        scores[::7, 0] = float("-inf")
        lengths = torch.full((batch_size,), width, dtype=torch.int64, device="xpu")
        lengths[::4] = width // 2
        lengths[3::4] = width // 4
        blocks = (
            torch.arange(block_count, dtype=torch.int64, device="xpu")
            .expand(batch_size, -1)
            .contiguous()
        )
        blocks[1::4, -1] = -1
        blocks[2::4, block_count // 2 :] = -1

    lengths = lengths.to(torch.int32).contiguous()
    blocks = blocks.to(torch.int32).contiguous()
    assert lengths.is_contiguous() and blocks.is_contiguous()

    actual = topk_among_blocks(scores, lengths, blocks, topk, block_size)
    assert actual.dtype == torch.int32
    expected = _topk_among_blocks_reference(scores, lengths, blocks, topk, block_size)
    _assert_valid_topk_selection(
        actual,
        expected,
        scores,
        _topk_among_blocks_candidates(scores, lengths, blocks, block_size),
    )

    tied_storage = torch.zeros((1, width * 2), dtype=dtype, device="xpu")
    tied_scores = tied_storage[:, ::2]
    tied_scores[0, 0] = float("nan")
    tied_lengths = torch.tensor([width], dtype=torch.int64, device="xpu")
    tied_blocks = torch.arange(block_count, dtype=torch.int64, device="xpu").unsqueeze(
        0
    )
    tied_actual = topk_among_blocks(
        tied_scores, tied_lengths, tied_blocks, topk, block_size
    )[0].long()
    tied_actual = tied_actual[tied_actual >= 0]
    expected_count = min(topk, min(width, block_count * block_size))
    assert tied_actual.numel() == expected_count
    assert tied_actual.unique().numel() == expected_count
    assert (tied_actual == 0).any()
    selected_scores = tied_scores[0, tied_actual]
    selected_nan = torch.isnan(selected_scores)
    assert selected_nan.sum().item() == 1
    assert (selected_scores[~selected_nan] == 0).all()

    if dtype == torch.float32 and block_size == 4 and topk == 5:
        with pytest.raises(
            RuntimeError, match="scores must be float32, float16, or bfloat16"
        ):
            topk_among_blocks(scores.to(torch.int32), lengths, blocks, topk, block_size)
        lengths_storage = torch.empty((batch_size, 2), dtype=torch.int32, device="xpu")
        lengths_storage[:, 0] = lengths
        with pytest.raises(RuntimeError, match="lengths must be contiguous"):
            topk_among_blocks(scores, lengths_storage[:, 0], blocks, topk, block_size)
        blocks_storage = torch.empty(
            (batch_size, block_count * 2), dtype=torch.int32, device="xpu"
        )
        blocks_storage[:, ::2] = blocks
        with pytest.raises(RuntimeError, match="blocks must be contiguous"):
            topk_among_blocks(scores, lengths, blocks_storage[:, ::2], topk, block_size)
        int_max = torch.iinfo(torch.int32).max
        with pytest.raises(RuntimeError, match="invalid topk"):
            topk_among_blocks(scores, lengths, blocks, int_max, block_size)
        with pytest.raises(RuntimeError, match="too many candidate positions"):
            topk_among_blocks(scores[:1], lengths[:1], blocks[:1, :1], 1, int_max)
        for bad in (torch.float32, torch.bool, torch.int8):
            with pytest.raises(RuntimeError, match="lengths must be int32 or int64"):
                topk_among_blocks(scores, lengths.to(bad), blocks, topk, block_size)
            with pytest.raises(RuntimeError, match="blocks must be int32 or int64"):
                topk_among_blocks(scores, lengths, blocks.to(bad), topk, block_size)
        # int64 values outside int32 must clamp, not wrap.
        wide_lengths = lengths.long()
        wide_lengths[0] = -(2**32) + 17
        wide_blocks = blocks.long()
        wide_blocks[1, 0] = 2**32 + 1
        wide_actual = topk_among_blocks(
            scores, wide_lengths, wide_blocks, topk, block_size
        ).long()
        clamped_lengths = wide_lengths.clamp(0, int_max)
        wide_expected = _topk_among_blocks_reference(
            scores, clamped_lengths, wide_blocks, topk, block_size
        )
        assert (wide_actual[0] == -1).all()
        _assert_valid_topk_selection(
            wide_actual,
            wide_expected,
            scores,
            _topk_among_blocks_candidates(
                scores, clamped_lengths, wide_blocks, block_size
            ),
        )


@pytest.mark.parametrize("use_blocks", [True, False])
@torch.inference_mode()
def test_topk_among_blocks_graph(use_blocks: bool) -> None:
    torch.manual_seed(0)
    batch_size, block_count, block_size, topk = 32, 64, 8, 128
    width = block_count * block_size
    scores = torch.randn(batch_size, width, device="xpu")
    lengths = torch.randint(0, width + 1, (batch_size,), device="xpu").to(torch.int32)
    blocks = (
        torch.randperm(block_count, device="xpu")
        .to(torch.int32)
        .expand(batch_size, -1)
        .contiguous()
    )
    blocks[1::3, block_count // 2 :] = -1
    if not use_blocks:
        blocks = torch.arange(width, dtype=torch.int32, device="xpu").expand(
            batch_size, -1
        )
        block_size = 1
    blocks_arg = blocks.contiguous() if use_blocks else None

    for _ in range(3):
        topk_among_blocks(scores, lengths, blocks_arg, topk, block_size)
    torch.xpu.synchronize()
    graph = torch.xpu.XPUGraph()
    with torch.xpu.graph(graph):
        output = topk_among_blocks(scores, lengths, blocks_arg, topk, block_size)
    scores.neg_()
    lengths.copy_(torch.randint(0, width + 1, (batch_size,), device="xpu"))
    graph.replay()

    expected = _topk_among_blocks_reference(
        scores, lengths, blocks.contiguous(), topk, block_size
    )
    _assert_valid_topk_selection(
        output,
        expected,
        scores,
        _topk_among_blocks_candidates(scores, lengths, blocks.contiguous(), block_size),
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("strided", [False, True])
@pytest.mark.parametrize(
    ("batch_size", "width", "topk"),
    [(4, 17, 5), (32, 8256, 300), (120, 8256, 2048), (16, 66048, 1000)],
)
@torch.inference_mode()
def test_topk_among_blocks_whole_rows(
    dtype: torch.dtype, strided: bool, batch_size: int, width: int, topk: int
) -> None:
    torch.manual_seed(0)
    storage = torch.randn(batch_size, width * 2, dtype=dtype, device="xpu")
    scores = storage[:, ::2] if strided else storage[:, :width]
    scores[1::3, :7] = float("-inf")
    lengths = torch.randint(0, width + 1, (batch_size,), device="xpu")
    lengths[0] = width
    lengths[-1] = min(topk, width) - 1
    lengths = lengths.to(torch.int32)
    blocks = torch.arange(width, dtype=torch.int32, device="xpu").expand(batch_size, -1)

    actual = topk_among_blocks(scores, lengths, None, topk).long()
    expected = _topk_among_blocks_reference(
        scores, lengths, blocks.contiguous(), topk, 1
    )
    # bf16 rows hold ties at the threshold: compare the picked scores, not positions.
    picked = actual >= 0
    assert torch.equal(picked.sum(1), (expected >= 0).sum(1))
    assert (actual < lengths[:, None]).all()
    for row in range(batch_size):
        assert actual[row][picked[row]].unique().numel() == picked[row].sum()

    def values(positions):
        found = scores.float().gather(1, positions.clamp_min(0))
        return found.masked_fill(positions < 0, float("inf")).sort(dim=-1).values

    torch.testing.assert_close(values(actual), values(expected), rtol=0.0, atol=0.0)


# (bs, length) rows all satisfy length <= topk for every topk in {512, 1024, 2048},
# so every row exercises the naive page-map path.
_TRIVIAL_CONFIGS = [
    (1, 1),  # single row, minimum length
    (8, 64),  # small, uniform
    (16, 256),
    (132, 511),  # just under smallest topk
]

_RAGGED_ALLOC_SEQ_LEN = 16384


def _ragged_lengths(bs: int, topk: int, max_len: int) -> torch.Tensor:
    """Sample per-row lengths spanning the naive (``length <= topk``) and radix
    (``length > topk``) paths, forcing at least one row on each side."""
    buckets = torch.tensor(
        [1, max(1, topk // 2), topk, max_len // 4, max_len // 2, max_len],
        dtype=torch.int32,
        device="xpu",
    )
    g = torch.Generator(device="cpu").manual_seed(bs * 131 + topk)
    idx = torch.randint(0, len(buckets), (bs,), generator=g).to("xpu")
    lengths = buckets[idx]
    lengths[0] = max(1, topk // 2)  # force a trivial row
    lengths[-1] = max_len  # force a radix row
    return lengths


@pytest.mark.parametrize("bs,length", _TRIVIAL_CONFIGS)
@pytest.mark.parametrize("topk", [512, 1024, 2048])
@pytest.mark.parametrize("page_size", [1, 64, 256])
@pytest.mark.parametrize("with_raw", [False, True])
@torch.inference_mode()
def test_topk_transform_length_trivial(
    bs: int, length: int, topk: int, page_size: int, with_raw: bool
) -> None:
    """All rows have ``length <= topk`` -- exercises the naive page-map path."""
    seq_len = 4096
    score, lengths, page_table = _setup_topk_transform(
        bs, seq_len, page_size, length_override=length
    )

    out_page = torch.full((bs, topk), -1, dtype=torch.int32, device="xpu")
    out_raw = (
        torch.full((bs, topk), -1, dtype=torch.int32, device="xpu")
        if with_raw
        else None
    )
    topk_transform(score, lengths, page_table, out_page, page_size, out_raw)

    ref_page, ref_raw = _ref_topk_transform(score, lengths, page_table, page_size, topk)

    assert_equal(
        score,
        torch.sort(ref_page, dim=-1).values,
        torch.sort(out_page, dim=-1).values,
        bs,
        topk,
        seq_len,
        max_permit_error=5,
    )

    if with_raw:
        assert_equal(
            score,
            torch.sort(ref_raw, dim=-1).values,
            torch.sort(out_raw, dim=-1).values,
            bs,
            topk,
            seq_len,
            max_permit_error=5,
        )


@pytest.mark.parametrize("bs", [8, 132])
@pytest.mark.parametrize("topk", [512, 1024, 2048])
@pytest.mark.parametrize("page_size", [1, 64, 256])
@pytest.mark.parametrize("with_raw", [False, True])
@torch.inference_mode()
def test_topk_transform_length_ragged(
    bs: int, topk: int, page_size: int, with_raw: bool
) -> None:
    """Ragged mix of ``length <= topk`` and ``length > topk`` rows in one launch."""
    seq_len = _RAGGED_ALLOC_SEQ_LEN
    score, _, page_table = _setup_topk_transform(bs, seq_len, page_size)
    lengths = _ragged_lengths(bs, topk, max_len=seq_len)

    out_page = torch.full((bs, topk), -1, dtype=torch.int32, device="xpu")
    out_raw = (
        torch.full((bs, topk), -1, dtype=torch.int32, device="xpu")
        if with_raw
        else None
    )
    topk_transform(score, lengths, page_table, out_page, page_size, out_raw)

    ref_page, ref_raw = _ref_topk_transform(score, lengths, page_table, page_size, topk)

    assert_equal(
        score,
        torch.sort(ref_page, dim=-1).values,
        torch.sort(out_page, dim=-1).values,
        bs,
        topk,
        seq_len,
        max_permit_error=5,
    )

    if with_raw:
        assert_equal(
            score,
            torch.sort(ref_raw, dim=-1).values,
            torch.sort(out_raw, dim=-1).values,
            bs,
            topk,
            seq_len,
            max_permit_error=5,
        )


@pytest.mark.parametrize("bs", [1, 132, 256, 4096])
@pytest.mark.parametrize("topk", [512, 1024, 2048])
@pytest.mark.parametrize("seq_len", [4096, 16384, 65536])
@pytest.mark.parametrize("page_size", [1, 64, 256])
@torch.inference_mode()
def test_topk_transform_paged(bs: int, topk: int, seq_len: int, page_size: int) -> None:
    score, lengths, page_table = _setup_topk_transform_paged(bs, seq_len, page_size)

    out_page = torch.full((bs, topk), -1, dtype=torch.int32, device="xpu")
    metadata = torch.empty((0,), dtype=torch.int32, device="cpu")
    topk_transform_paged(score, lengths, page_table, out_page, page_size, metadata)

    ref_page, ref_raw = _ref_topk_transform(score, lengths, page_table, page_size, topk)

    assert_equal(
        score,
        torch.sort(ref_page, dim=-1).values,
        torch.sort(out_page, dim=-1).values,
        bs,
        topk,
        seq_len,
        max_permit_error=5,
    )


@pytest.mark.parametrize("bs,length", _TRIVIAL_CONFIGS)
@pytest.mark.parametrize("topk", [512, 1024, 2048])
@pytest.mark.parametrize("page_size", [1, 64, 256])
@torch.inference_mode()
def test_topk_transform_paged_length_trivial(
    bs: int, length: int, topk: int, page_size: int
) -> None:
    """All rows have ``length <= topk`` -- exercises the naive page-map path."""
    seq_len = 4096
    score, lengths, page_table = _setup_topk_transform_paged(
        bs, seq_len, page_size, length_override=length
    )

    out_page = torch.full((bs, topk), -1, dtype=torch.int32, device="xpu")
    metadata = torch.empty((0,), dtype=torch.int32, device="cpu")
    topk_transform_paged(score, lengths, page_table, out_page, page_size, metadata)

    ref_page, ref_raw = _ref_topk_transform(score, lengths, page_table, page_size, topk)

    assert_equal(
        score,
        torch.sort(ref_page, dim=-1).values,
        torch.sort(out_page, dim=-1).values,
        bs,
        topk,
        seq_len,
        max_permit_error=5,
    )


@pytest.mark.parametrize("bs", [8, 132])
@pytest.mark.parametrize("topk", [512, 1024, 2048])
@pytest.mark.parametrize("page_size", [1, 64, 256])
@torch.inference_mode()
def test_topk_transform_paged_length_ragged(bs: int, topk: int, page_size: int) -> None:
    """Ragged mix of ``length <= topk`` and ``length > topk`` rows in one launch."""
    seq_len = _RAGGED_ALLOC_SEQ_LEN
    score, _, page_table = _setup_topk_transform_paged(bs, seq_len, page_size)
    lengths = _ragged_lengths(bs, topk, max_len=seq_len)

    out_page = torch.full((bs, topk), -1, dtype=torch.int32, device="xpu")
    metadata = torch.empty((0,), dtype=torch.int32, device="cpu")
    topk_transform_paged(score, lengths, page_table, out_page, page_size, metadata)

    ref_page, ref_raw = _ref_topk_transform(score, lengths, page_table, page_size, topk)

    assert_equal(
        score,
        torch.sort(ref_page, dim=-1).values,
        torch.sort(out_page, dim=-1).values,
        bs,
        topk,
        seq_len,
        max_permit_error=5,
    )


@pytest.mark.parametrize("bs", [1, 132, 256, 4096])
@pytest.mark.parametrize("topk", [512, 1024, 2048])
@pytest.mark.parametrize("seq_len", [4096, 16384, 65536])
@pytest.mark.parametrize("page_size", [1, 64, 256])
@torch.inference_mode()
def test_topk_transform_paged_page_table_none(
    bs: int, topk: int, seq_len: int, page_size: int
) -> None:
    """page_tables=None -- out_page_indices should hold raw indices directly."""
    score, lengths, _ = _setup_topk_transform_paged(bs, seq_len, page_size)

    out_page = torch.full((bs, topk), -1, dtype=torch.int32, device="xpu")
    metadata = torch.empty((0,), dtype=torch.int32, device="cpu")
    topk_transform_paged(score, lengths, None, out_page, page_size, metadata)

    ref_page, ref_raw = _ref_topk_transform(score, lengths, None, page_size, topk)

    assert_equal(
        score,
        torch.sort(ref_page, dim=-1).values,
        torch.sort(out_page, dim=-1).values,
        bs,
        topk,
        seq_len,
        max_permit_error=5,
    )


@pytest.mark.parametrize("bs", [1, 132, 256, 4096])
@pytest.mark.parametrize("topk", [512, 1024, 2048])
@pytest.mark.parametrize("seq_len", [2048, 4096, 16384, 65536])
@pytest.mark.parametrize("has_row_starts", [True, False])
@torch.inference_mode()
def test_topk_transform_ragged(
    bs: int, topk: int, seq_len: int, has_row_starts: bool
) -> None:
    score, lengths, row_starts, out_offsets = _setup_topk_transform_ragged(
        bs, seq_len, has_row_starts
    )

    out_indices = torch.full((bs, topk), -1, dtype=torch.int32, device="xpu")
    topk_transform_ragged(score, lengths, out_indices, out_offsets, row_starts)

    ref_indices = _ref_topk_transform_ragged(
        score, lengths, out_offsets, topk, row_starts=row_starts
    )

    assert_equal(
        score,
        torch.sort(ref_indices, dim=-1).values,
        torch.sort(out_indices, dim=-1).values,
        bs,
        topk,
        seq_len,
        out_offsets,
        row_starts=row_starts,
        max_permit_error=5,
    )


@pytest.mark.parametrize("bs,length", _TRIVIAL_CONFIGS)
@pytest.mark.parametrize("topk", [512, 1024, 2048])
@pytest.mark.parametrize("has_row_starts", [True, False])
@torch.inference_mode()
def test_topk_transform_ragged_length_trivial(
    bs: int, length: int, topk: int, has_row_starts: bool
) -> None:
    """All rows have ``length <= topk`` -- exercises the naive path."""
    seq_len = 4096
    score, lengths, row_starts, out_offsets = _setup_topk_transform_ragged(
        bs, seq_len, has_row_starts, length_override=length
    )

    out_indices = torch.full((bs, topk), -1, dtype=torch.int32, device="xpu")
    topk_transform_ragged(score, lengths, out_indices, out_offsets, row_starts)

    ref_indices = _ref_topk_transform_ragged(
        score, lengths, out_offsets, topk, row_starts=row_starts
    )

    assert_equal(
        score,
        torch.sort(ref_indices, dim=-1).values,
        torch.sort(out_indices, dim=-1).values,
        bs,
        topk,
        seq_len,
        out_offsets,
        row_starts=row_starts,
        max_permit_error=5,
    )


@pytest.mark.parametrize("bs", [8, 132])
@pytest.mark.parametrize("topk", [512, 1024, 2048])
@pytest.mark.parametrize("has_row_starts", [True, False])
@torch.inference_mode()
def test_topk_transform_ragged_length_ragged(
    bs: int, topk: int, has_row_starts: bool
) -> None:
    """Ragged mix of ``length <= topk`` and ``length > topk`` rows in one launch."""
    seq_len = _RAGGED_ALLOC_SEQ_LEN
    score, _, row_starts, out_offsets = _setup_topk_transform_ragged(
        bs, seq_len, has_row_starts
    )
    lengths = _ragged_lengths(bs, topk, max_len=seq_len)

    out_indices = torch.full((bs, topk), -1, dtype=torch.int32, device="xpu")
    topk_transform_ragged(score, lengths, out_indices, out_offsets, row_starts)

    ref_indices = _ref_topk_transform_ragged(
        score, lengths, out_offsets, topk, row_starts=row_starts
    )

    assert_equal(
        score,
        torch.sort(ref_indices, dim=-1).values,
        torch.sort(out_indices, dim=-1).values,
        bs,
        topk,
        seq_len,
        out_offsets,
        row_starts=row_starts,
        max_permit_error=5,
    )


def _distinct_scores(rows, width, generator):
    # Distinct values, so both selections are the same set with no tie to break.
    return torch.stack(
        [torch.randperm(width, generator=generator).float() for _ in range(rows)]
    )


@pytest.mark.parametrize(
    "rows,width", [(600, 2048), (4096, 8192), (64, 16384), (8, 32768)]
)
@pytest.mark.parametrize("ragged", [False, True])
def test_dsa_topk_transform_matches_radix(rows, width, ragged):
    """topk_transform / topk_transform_ragged, which take fast_topk's DSA kernels
    for topk 512, pick the same set as the radix kernels (topk_transform_paged)
    and the torch references, and pad short rows with -1 the same way."""
    g = torch.Generator().manual_seed(0)
    topk, page_size = 512, 64
    scores = _distinct_scores(rows, width, g).xpu()
    lengths = torch.randint(0, width + 1, (rows,), generator=g, dtype=torch.int32)
    lengths[:3] = torch.tensor([0, topk, topk + 1], dtype=torch.int32)
    lengths = lengths.xpu()

    def same_set(got, want):
        assert torch.equal(torch.sort(got, -1).values, torch.sort(want, -1).values)

    if ragged:
        out = torch.full((rows, topk), -2, dtype=torch.int32, device="xpu")
        offsets = torch.arange(rows, dtype=torch.int32, device="xpu") * 7
        topk_transform_ragged(scores, lengths, out, offsets)
        same_set(out, _ref_topk_transform_ragged(scores, lengths, offsets, topk))
        return
    pages = width // page_size
    table = torch.stack(
        [torch.randperm(4 * pages, generator=g)[:pages] for _ in range(rows)]
    ).to("xpu", torch.int32)
    out_pages = torch.full((rows, topk), -2, dtype=torch.int32, device="xpu")
    out_raw = torch.full_like(out_pages, -2)
    topk_transform(scores, lengths, table, out_pages, page_size, out_raw)
    radix_pages = torch.full_like(out_pages, -2)
    metadata = torch.empty((0,), dtype=torch.int32, device="cpu")
    topk_transform_paged(scores, lengths, table, radix_pages, page_size, metadata)
    same_set(out_pages, radix_pages)
    same_set(out_raw, _ref_topk_transform(scores, lengths, table, page_size, topk)[1])


@pytest.mark.parametrize("ragged", [False, True])
@torch.inference_mode()
def test_dsa_topk_transform_graph(ragged):
    rows, width, topk, page_size = 64, 4096, 512, 64
    g = torch.Generator().manual_seed(0)
    scores = _distinct_scores(rows, width, g).xpu()
    lengths = torch.randint(0, width + 1, (rows,), generator=g, dtype=torch.int32)
    lengths = lengths.xpu()
    pages = width // page_size
    table = torch.arange(pages, dtype=torch.int32, device="xpu").repeat(rows, 1)
    offsets = torch.arange(rows, dtype=torch.int32, device="xpu") * 7
    out = torch.empty((rows, topk), dtype=torch.int32, device="xpu")
    raw = torch.empty_like(out)

    def step(out, raw):
        if ragged:
            topk_transform_ragged(scores, lengths, out, offsets)
        else:
            topk_transform(scores, lengths, table, out, page_size, raw)

    for _ in range(3):
        step(out, raw)
    torch.xpu.synchronize()
    graph = torch.xpu.XPUGraph()
    with torch.xpu.graph(graph):
        step(out, raw)
    scores.neg_()
    lengths.copy_(torch.randint(0, width + 1, (rows,), generator=g, dtype=torch.int32))
    graph.replay()

    want = torch.empty_like(out)
    want_raw = torch.empty_like(out)
    step(want, want_raw)
    assert torch.equal(out.sort(-1).values, want.sort(-1).values)
    if not ragged:
        assert torch.equal(raw.sort(-1).values, want_raw.sort(-1).values)


@pytest.mark.parametrize("ragged", [False, True])
def test_dsa_topk_transform_unaligned_outputs(ragged):
    """Outputs not 16-byte aligned take the scalar epilogue; same results."""
    rows, width, topk, page_size = 8, 4096, 512, 64
    g = torch.Generator().manual_seed(0)
    scores = _distinct_scores(rows, width, g).xpu()
    lengths = torch.full((rows,), width, dtype=torch.int32, device="xpu")
    table = torch.arange(width // page_size, dtype=torch.int32, device="xpu")
    table = table.repeat(rows, 1)
    offsets = torch.arange(rows, dtype=torch.int32, device="xpu") * 7

    results = []
    for shift in (0, 1):
        buf = torch.full((2, rows * topk + 1), -2, dtype=torch.int32, device="xpu")
        out, raw = (b[shift : shift + rows * topk].view(rows, topk) for b in buf)
        if ragged:
            topk_transform_ragged(scores, lengths, out, offsets)
        else:
            topk_transform(scores, lengths, table, out, page_size, raw)
        results.append((out.sort(-1).values, raw.sort(-1).values))
    assert torch.equal(results[0][0], results[1][0])
    assert torch.equal(results[0][1], results[1][1])


def test_topk_transform_fast_path_rejects_bad_args():
    """The fast path keeps the native ops' argument checks."""
    rows, width, topk = 4, 2048, 512
    scores = torch.randn(rows, width, device="xpu")
    lengths = torch.full((rows,), width, dtype=torch.int32, device="xpu")
    out = torch.empty((rows, topk), dtype=torch.int32, device="xpu")
    table = torch.zeros((rows, width // 64), dtype=torch.int32, device="xpu")
    flat_table = torch.arange(32, dtype=torch.int32, device="xpu")
    with pytest.raises(RuntimeError, match="page_tables must be a 2D tensor"):
        topk_transform(scores, lengths, flat_table, out, 64)
    with pytest.raises(RuntimeError, match="page_tables"):
        topk_transform(scores, lengths, None, out, 64)
    with pytest.raises(RuntimeError, match="page_tables must have shape"):
        topk_transform(scores, lengths, table[:1], out, 64)
    with pytest.raises(RuntimeError, match="page_tables"):
        topk_transform(scores, lengths, table.long(), out, 64)
    with pytest.raises(RuntimeError, match="out_page_indices"):
        topk_transform(scores, lengths, table, out.long(), 64)
    with pytest.raises(RuntimeError, match="out_raw_indices"):
        topk_transform(scores, lengths, table, out, 64, out[:1].clone())
    with pytest.raises(RuntimeError, match="page_size must be a power of 2"):
        topk_transform(scores, lengths, table, out, 48)

    offsets = torch.zeros(rows, dtype=torch.int32, device="xpu")
    with pytest.raises(RuntimeError, match="out_offsets must have shape"):
        topk_transform_ragged(scores, lengths, out, offsets[:1])
    strided_offsets = torch.zeros(2 * rows, dtype=torch.int32, device="xpu")[::2]
    with pytest.raises(RuntimeError, match="out_offsets must be contiguous"):
        topk_transform_ragged(scores, lengths, out, strided_offsets)
    with pytest.raises(RuntimeError, match="out_indices"):
        topk_transform_ragged(scores, lengths, out.long(), offsets)
    with pytest.raises(RuntimeError, match="seq_lens must have shape"):
        topk_transform_ragged(scores, lengths[:1], out, offsets)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
