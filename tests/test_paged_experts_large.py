"""paged_experts_gather offsets past 2**31 elements: needs 2.2 GB of pinned host memory, so it runs
in the nightlies only (tests/run_nightly_suite.py)."""

import pytest
import torch
from test_paged_experts import DEVICE, I32, _gather


def test_gather_offsets_past_2_31_elements():
    """A row of the store more than 2**31 one-byte units in: offsets are 64-bit."""
    row_bytes, num_experts = 1_000_001, 2_200
    store = torch.empty(num_experts * row_bytes, dtype=torch.uint8, pin_memory=True)
    store = store.view(num_experts, row_bytes)
    last = num_experts - 1
    assert last * row_bytes > 2**31
    pattern = torch.randint(
        0, 256, (row_bytes,), generator=torch.Generator().manual_seed(3)
    )
    store[last].copy_(pattern.to(torch.uint8))
    table = torch.zeros(2, row_bytes, dtype=torch.uint8, device=DEVICE)
    _gather(
        [store],
        [table],
        torch.tensor([last, 0], **I32),
        torch.tensor([1, 0], **I32),
        torch.tensor([1], **I32),
    )
    assert torch.equal(table[1].cpu(), store[last]) and not table[0].any()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
