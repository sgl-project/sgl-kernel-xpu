import sys

import pytest
import torch
from sgl_kernel import zero_unrouted_moe_rows

B, H = torch.bfloat16, torch.float16


def _zero_unrouted_rows(row_map, output):
    zero_unrouted_moe_rows(row_map, output)


def _expert_parallel_row_map(tokens, ep_rank=0, topk=8, local=64, experts=256, seed=0):
    """Row map of one EP4 rank (E=256, 64 local experts): ~75% of the routes target non-local experts
    (-1). Tokens 0 and 1 have no local route, token 2 has only local routes."""
    gen = torch.Generator().manual_seed(seed)
    owner = torch.rand(tokens, experts, generator=gen).topk(topk).indices // local
    is_local = owner == ep_rank
    is_local[:2] = False
    is_local[2] = True
    row_map = torch.full((tokens * topk,), -1, dtype=torch.int32)
    count = int(is_local.sum())
    row_map[is_local.flatten()] = torch.randperm(count, generator=gen).to(torch.int32)
    return row_map


@pytest.mark.parametrize(
    "routes,hidden,dtype",
    [
        (1, 8, B),
        (7, 64, H),
        (32, 2048, torch.float32),
        (257, 4096, B),
        (257, 8, torch.float32),
        (32, 4096, H),
        (4096, 8192, B),
    ],
)
def test_zero_unrouted_rows(routes, hidden, dtype):
    torch.manual_seed(0)
    row_map = torch.randint(-1, 5, (routes,), dtype=torch.int32)
    output = torch.randn(routes, hidden).to(dtype)
    expected = output.clone()
    expected[row_map < 0] = 0
    out_xpu = output.to("xpu")
    _zero_unrouted_rows(row_map.to("xpu"), out_xpu)
    torch.xpu.synchronize()
    assert torch.equal(out_xpu.cpu(), expected)


@pytest.mark.parametrize(
    "tokens,hidden,dtype,ep_rank",
    [(8, 4096, B, 0), (8, 4096, B, 3), (4096, 4096, B, 0), (4096, 8192, H, 3)],
)
def test_zero_unrouted_rows_expert_parallel(tokens, hidden, dtype, ep_rank):
    row_map = _expert_parallel_row_map(tokens, ep_rank)
    assert 0.6 < (row_map < 0).float().mean() < 0.9
    output = torch.randn(
        row_map.numel(), hidden, generator=torch.Generator().manual_seed(2)
    ).to(dtype)
    expected = output.clone()
    expected[row_map < 0] = 0
    out_xpu = output.to("xpu")
    _zero_unrouted_rows(row_map.to("xpu"), out_xpu)
    torch.xpu.synchronize()
    assert torch.equal(out_xpu.cpu(), expected)
    assert not out_xpu[: 2 * 8].any()


def test_zero_unrouted_all_routed_or_all_unrouted():
    out = torch.randn(16, 128, device="xpu", dtype=torch.bfloat16)
    ref = out.clone()
    _zero_unrouted_rows(torch.zeros(16, dtype=torch.int32, device="xpu"), out)
    assert torch.equal(out, ref)
    _zero_unrouted_rows(torch.full((16,), -1, dtype=torch.int32, device="xpu"), out)
    assert not out.any()


def test_zero_unrouted_validation():
    out = torch.ones(4, 64, device="xpu", dtype=torch.bfloat16)
    ok = torch.zeros(4, dtype=torch.int32, device="xpu")
    with pytest.raises(RuntimeError):
        _zero_unrouted_rows(ok.to(torch.int64), out)
    with pytest.raises(RuntimeError):
        _zero_unrouted_rows(ok[:3], out)
    with pytest.raises(RuntimeError):
        _zero_unrouted_rows(ok, out[:, :32])
    with pytest.raises(RuntimeError):
        _zero_unrouted_rows(ok, torch.ones(4, 7, device="xpu", dtype=torch.bfloat16))
    shifted = torch.ones(4 * 64 + 8, device="xpu", dtype=torch.bfloat16)[1:257]
    with pytest.raises(RuntimeError, match="16-byte aligned"):
        _zero_unrouted_rows(ok, shifted.view(4, 64))


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
