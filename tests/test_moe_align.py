import itertools
import sys

import pytest
import torch
from sgl_kernel import moe_align_block_size, moe_sum


def moe_align_block_size_ref(
    topk_ids: torch.Tensor,
    num_experts: int,
    block_size: int,
    sorted_token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_pad: torch.Tensor,
) -> None:
    flat_ids = topk_ids.reshape(-1).to(torch.int64)
    counts = torch.bincount(flat_ids, minlength=num_experts)
    padded_counts = ((counts + block_size - 1) // block_size) * block_size
    cumsum = torch.zeros(num_experts + 1, dtype=torch.int64, device=topk_ids.device)
    cumsum[1:] = torch.cumsum(padded_counts, dim=0)
    total_padded = int(cumsum[-1].item())
    num_tokens_post_pad.fill_(total_padded)

    num_blocks = padded_counts // block_size
    if total_padded > 0:
        expert_ids[: total_padded // block_size] = torch.repeat_interleave(
            torch.arange(num_experts, dtype=torch.int32, device=topk_ids.device),
            num_blocks,
        )

    order = torch.argsort(flat_ids, stable=True)
    sorted_experts = flat_ids[order]
    raw_cumsum = torch.zeros(num_experts + 1, dtype=torch.int64, device=topk_ids.device)
    raw_cumsum[1:] = torch.cumsum(counts, dim=0)
    ranks = (
        torch.arange(flat_ids.numel(), device=topk_ids.device)
        - raw_cumsum[sorted_experts]
    )
    dst = cumsum[sorted_experts] + ranks
    sorted_token_ids[dst] = order.to(torch.int32)


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize(
    "block_size,num_tokens,topk,num_experts,pad_sorted_token_ids",
    list(
        itertools.product(
            [32, 64, 128, 256],  # block_size
            [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096],  # num_tokens
            [1, 2, 4, 8, 16, 32, 64],  # topk
            [16, 64, 128, 160, 256, 257, 260, 264],  #  num_experts
            [True, False],  # pad_sorted_token_ids
        )
    ),
)
def test_moe_align_block_size_compare_implementations(
    block_size, num_tokens, topk, num_experts, pad_sorted_token_ids, dtype
):

    topk_ids = (
        torch.argsort(torch.rand(num_tokens, num_experts, device="xpu"), dim=1)[
            :, :topk
        ]
        .to(dtype)
        .contiguous()
    )

    max_num_tokens_padded = topk_ids.numel() + (num_experts + 1) * (block_size - 1)

    sorted_ids_xpu = torch.empty(
        (max_num_tokens_padded,), dtype=torch.int32, device=topk_ids.device
    )
    if not pad_sorted_token_ids:
        sorted_ids_xpu.fill_(topk_ids.numel())
    max_num_m_blocks = max_num_tokens_padded // block_size
    expert_ids_xpu = torch.zeros(
        (max_num_m_blocks,), dtype=torch.int32, device=topk_ids.device
    )
    num_tokens_post_pad_xpu = torch.empty(
        (1), dtype=torch.int32, device=topk_ids.device
    )
    cumsum_buffer = torch.empty(
        num_experts + 2, dtype=torch.int32, device=topk_ids.device
    )

    sorted_ids_triton = torch.empty_like(sorted_ids_xpu)
    sorted_ids_triton.fill_(topk_ids.numel())
    expert_ids_triton = torch.zeros_like(expert_ids_xpu)
    num_tokens_post_pad_triton = torch.empty_like(num_tokens_post_pad_xpu)

    moe_align_block_size(
        topk_ids,
        num_experts + 1,
        block_size,
        sorted_ids_xpu,
        expert_ids_xpu,
        num_tokens_post_pad_xpu,
        cumsum_buffer,
        pad_sorted_token_ids,
    )

    moe_align_block_size_ref(
        topk_ids,
        num_experts + 1,
        block_size,
        sorted_ids_triton,
        expert_ids_triton,
        num_tokens_post_pad_triton,
    )

    assert torch.allclose(expert_ids_xpu, expert_ids_triton, atol=0, rtol=0), (
        f"Expert IDs mismatch for block_size={block_size}, "
        f"num_tokens={num_tokens}, topk={topk}\n"
        f"xpu expert_ids: {expert_ids_xpu}\n"
        f"Triton expert_ids: {expert_ids_triton}"
    )

    assert torch.allclose(
        num_tokens_post_pad_xpu, num_tokens_post_pad_triton, atol=0, rtol=0
    ), (
        f"Num tokens post pad mismatch for block_size={block_size}, "
        f"num_tokens={num_tokens}, topk={topk}\n"
        f"xpu num_tokens_post_pad: {num_tokens_post_pad_xpu}\n"
        f"Triton num_tokens_post_pad: {num_tokens_post_pad_triton}"
    )

    # Select an expert to check
    expert_idx = expert_ids_xpu.max().item()

    # Get the first and last block id where expert_ids_xpu == expert_idx
    matching_indices = torch.where(expert_ids_xpu == expert_idx)[0]
    block_sorted_start = matching_indices[0].item() * block_size
    block_sorted_end = min(
        (matching_indices[-1].item() + 1) * block_size, num_tokens_post_pad_xpu.item()
    )

    selected_sorted_ids_xpu = sorted_ids_xpu[
        block_sorted_start:block_sorted_end
    ].sort()[0]
    selected_sorted_ids_triton = sorted_ids_triton[
        block_sorted_start:block_sorted_end
    ].sort()[0]

    assert torch.allclose(
        selected_sorted_ids_xpu,
        selected_sorted_ids_triton,
        atol=0,
        rtol=0,
    ), (
        f"Sorted IDs mismatch for block_size={block_size}, "
        f"num_tokens={num_tokens}, topk={topk}\n"
        f"xpu sorted_ids: {selected_sorted_ids_xpu}\n"
        f"Triton sorted_ids: {selected_sorted_ids_triton}"
    )


def test_moe_align_block_size_rejects_non_contiguous():
    topk_ids = torch.argsort(torch.rand(4, 16, device="xpu"), dim=1)[:, :2]
    assert not topk_ids.is_contiguous()
    block_size = 32
    num_experts = 17
    max_num_tokens_padded = topk_ids.numel() + num_experts * (block_size - 1)
    sorted_ids = torch.empty((max_num_tokens_padded,), dtype=torch.int32, device="xpu")
    expert_ids = torch.zeros(
        (max_num_tokens_padded // block_size,), dtype=torch.int32, device="xpu"
    )
    num_tokens_post_pad = torch.empty((1,), dtype=torch.int32, device="xpu")
    cumsum_buffer = torch.empty((num_experts + 1,), dtype=torch.int32, device="xpu")
    with pytest.raises(RuntimeError, match="contiguous"):
        moe_align_block_size(
            topk_ids,
            num_experts,
            block_size,
            sorted_ids,
            expert_ids,
            num_tokens_post_pad,
            cumsum_buffer,
            True,
        )


@pytest.mark.parametrize("m", [1, 33, 64, 222])
@pytest.mark.parametrize("topk", [2, 6])
@pytest.mark.parametrize("k", [128, 511, 1024])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_moe_sum(m: int, topk: int, k: int, dtype: torch.dtype):
    input = torch.randn((m, topk, k), device="xpu", dtype=dtype)
    actual = torch.empty((m, k), device="xpu", dtype=dtype)

    expected = input.sum(dim=1)
    moe_sum(input, actual)

    torch.testing.assert_close(actual, expected, atol=2e-2, rtol=0)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
