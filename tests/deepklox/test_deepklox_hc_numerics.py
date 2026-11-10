"""Numerics of the deepklox HC ops (hc_silu, hc_gate_mix, hc_combine) selected
with set_deepklox_api(True), called through sgl_kernel.

test_deepklox_hc_ops.py checks the API contract; this checks the results
against torch references on an Xe3P device. The references and tolerances
follow deepklox's tests/test_hc_ple.py.
"""

import sys

import pytest
import torch
import utils
from sgl_kernel import hc_combine, hc_gate_mix, hc_silu, is_xe3_arch
from sgl_kernel.deepklox_flag import set_deepklox_api, use_deepklox_api

device = utils.get_device()

HC = 4
# The kernel fuses the injection multiply-add in fp32, so a combined value can
# round to the bf16 neighbour of the reference's separate multiply and add.
COMBINE_TOLERANCE = dict(atol=4e-3, rtol=2**-7)


def _deepklox_installed() -> bool:
    try:
        import deepklox  # noqa: F401
    except ImportError:
        return False
    return True


pytestmark = pytest.mark.skipif(
    not (torch.xpu.is_available() and is_xe3_arch() and _deepklox_installed()),
    reason="needs an Xe3P device and the deepklox package",
)


@pytest.fixture(autouse=True)
def _use_deepklox():
    orig = use_deepklox_api()
    set_deepklox_api(True)
    yield
    set_deepklox_api(orig)


# 1 and 17 tokens take the decode configuration, 64 the prefill one; 1284 (not
# a multiple of 8) and 259 with odd stream counts take the scalar tails.
SHAPES = [
    (1, 2560, HC),
    (17, 2560, HC),
    (64, 2560, HC),
    (5, 1284, HC),
    (3, 259, 3),
    (3, 259, 5),
]


def _bf16(*shape):
    return torch.randn(*shape, dtype=torch.bfloat16, device=device)


@pytest.mark.parametrize("tokens, hidden_size, hc_count", SHAPES)
def test_hc_silu(tokens, hidden_size, hc_count):
    torch.manual_seed(tokens)
    inputs = _bf16(tokens, hidden_size)

    expected = torch.nn.functional.silu(inputs.float() / hc_count).to(torch.bfloat16)
    torch.testing.assert_close(hc_silu(inputs, hc_count), expected)


@pytest.mark.parametrize("tokens, hidden_size, hc_count", SHAPES)
def test_hc_gate_mix(tokens, hidden_size, hc_count):
    torch.manual_seed(tokens)
    width = hc_count * hidden_size
    residual = _bf16(tokens, width)
    gate = _bf16(tokens, width)

    streams = (tokens, hc_count, hidden_size)
    expected = (
        torch.sigmoid(gate.float().view(streams)) * residual.float().view(streams)
    ).mean(dim=1)
    torch.testing.assert_close(
        hc_gate_mix(residual, gate, hc_count), expected.to(torch.bfloat16)
    )


@pytest.mark.parametrize("with_injection", [True, False])
@pytest.mark.parametrize("tokens, hidden_size, hc_count", SHAPES)
def test_hc_combine(tokens, hidden_size, hc_count, with_injection):
    torch.manual_seed(tokens)
    residual = _bf16(tokens, hc_count * hidden_size)
    block_output = _bf16(tokens, hidden_size)
    streams = residual.view(tokens, hc_count, hidden_size)

    if with_injection:
        injection = _bf16(tokens, hc_count)
        injection_weight = 2.0 * torch.sigmoid(injection.float() / hc_count)
        expected = (
            streams.float()
            + block_output.float().unsqueeze(1) * injection_weight.unsqueeze(-1)
        ).to(torch.bfloat16)
        actual = hc_combine(residual, block_output, injection, hc_count)
        torch.testing.assert_close(
            actual, expected.view(tokens, -1), **COMBINE_TOLERANCE
        )
    else:
        # Without an injection every stream adds the block output as is.
        expected = streams + block_output.unsqueeze(1)
        actual = hc_combine(residual, block_output, None, hc_count)
        assert torch.equal(actual, expected.view(tokens, -1))


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
