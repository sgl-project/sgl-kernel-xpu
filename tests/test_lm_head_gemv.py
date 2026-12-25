import pytest
import torch

if not (hasattr(torch, "xpu") and torch.xpu.is_available()):
    pytest.skip("XPU not available", allow_module_level=True)

from sgl_kernel import lm_head_gemv


def check(m, k, n, dtype):
    hidden = torch.randn(m, k, device="xpu", dtype=dtype)
    weight = torch.randn(n, k, device="xpu", dtype=dtype)
    out = lm_head_gemv(hidden, weight)
    # fp32 reference from the same (already rounded) inputs: the kernel
    # accumulates in fp32, so compare in fp32 rather than against a
    # reference computed in the input dtype.
    ref = hidden.float() @ weight.float().t()
    torch.testing.assert_close(out.float(), ref, rtol=2e-2, atol=2e-2)


@pytest.mark.parametrize("m", [1, 4, 8])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_lm_head_gemv_matches_matmul(m, dtype):
    check(m, 1024, 4096, dtype)


@pytest.mark.parametrize("k", [2, 3, 5, 6, 7, 258, 259, 1025, 1026, 1027])
@pytest.mark.parametrize("m", [1, 4])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_lm_head_gemv_k_tail(m, k, dtype):
    # K % 4 in {2, 3} is the adversarial case: the 4-wide main loop
    # leaves 2-3 remainder elements that a per-lane tail continuation
    # silently dropped. K % 4 in {0, 1} cases are controls.
    check(m, k, 128, dtype)


def test_lm_head_gemv_k_tail_multi_pass():
    # M > 8 exercises the multi-pass row tiling with a tail K.
    check(13, 259, 128, torch.float16)


@pytest.mark.parametrize("k", [2, 3, 7, 259, 1026, 1027])
def test_lm_head_gemv_k_tail_ones_probe(k):
    # Sharp probe: with all-ones inputs every output is exactly K, so a
    # dropped tail element shows up as K minus the dropped count.
    hidden = torch.ones(1, k, device="xpu", dtype=torch.float16)
    weight = torch.ones(64, k, device="xpu", dtype=torch.float16)
    out = lm_head_gemv(hidden, weight)
    assert torch.all(out.float() == float(k))
