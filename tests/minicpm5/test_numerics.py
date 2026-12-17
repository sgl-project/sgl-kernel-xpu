# SPDX-License-Identifier: Apache-2.0
"""CPU coverage for the MiniCPM5 BF16 comparison budgets."""

import pytest
import torch

BF16_U = 2**-8


def assert_bf16_error(actual, reference, roundings):
    # Use the path's BF16 round-to-nearest budget at both the L2 and maximum
    # reference scales. A shared reference scale accommodates cancellation.
    relative_budget = (1 + BF16_U) ** roundings - 1
    error = (actual.float() - reference).abs()
    l2_error = torch.linalg.vector_norm(error)
    l2_budget = relative_budget * torch.linalg.vector_norm(reference)
    max_error = error.amax()
    max_budget = relative_budget * reference.abs().amax()
    assert torch.isfinite(actual).all()
    assert l2_error <= l2_budget, (l2_error.item(), l2_budget.item())
    assert max_error <= max_budget, (
        "max-absolute error",
        max_error.item(),
        max_budget.item(),
    )


def test_bf16_error_rejects_single_outlier():
    reference = torch.ones(2048, dtype=torch.float32)
    actual = reference.to(torch.bfloat16)
    # A 4-RMS error at one position still fits the 24-rounding L2 budget.
    actual[0] += 4
    with pytest.raises(AssertionError, match="max-absolute error"):
        assert_bf16_error(actual, reference, roundings=24)
