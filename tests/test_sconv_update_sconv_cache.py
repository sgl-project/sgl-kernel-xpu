import pytest
import torch
from sconv_reference import rand, update_cache_ref

pytestmark = pytest.mark.skipif(
    not (hasattr(torch, "xpu") and torch.xpu.is_available()),
    reason="Inkling sconv ops are XPU-only",
)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("D", [6, 8, 16])
def test_update_sconv_cache_matches_inkling_pr_semantics(dtype, D):
    from sgl_kernel.inkling_sconv import update_sconv_cache

    torch.manual_seed(2)
    x = rand((7, D), dtype)
    cache = rand((5, 3, D), dtype, scale=0.1)
    cache_indices = torch.tensor([0, 1, -1, 3], dtype=torch.int32, device="xpu")
    has_initial_state = torch.tensor(
        [True, False, True, True], dtype=torch.bool, device="xpu"
    )
    query_start_loc = torch.tensor([0, 1, 4, 4, 7], dtype=torch.int32, device="xpu")
    expected = update_cache_ref(
        x, cache, cache_indices, has_initial_state, query_start_loc
    )

    update_sconv_cache(x, cache, cache_indices, has_initial_state, query_start_loc)
    torch.testing.assert_close(
        cache.detach().cpu(), expected, atol=0, rtol=0, check_dtype=False
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("W1", [1, 5, 7, 8])
@pytest.mark.parametrize("stride_kind", ["contiguous", "padded", "unaligned"])
def test_update_sconv_cache_runtime_w1_and_strided_rows(dtype, W1, stride_kind):
    from sgl_kernel.inkling_sconv import update_sconv_cache

    torch.manual_seed(20 + W1)
    D = 16
    if stride_kind == "contiguous":
        x = rand((10, D), dtype)
        cache = rand((5, W1, D), dtype, scale=0.1)
    elif stride_kind == "padded":
        x = rand((10, D + 4), dtype)[:, :D]
        cache = rand((5, W1, D + 4), dtype, scale=0.1)[:, :, :D]
    else:
        x = rand((10, D + 1), dtype)[:, 1 : D + 1]
        cache = rand((5, W1, D + 1), dtype, scale=0.1)[:, :, 1 : D + 1]

    cache_indices = torch.tensor([0, 1, -1, 3], dtype=torch.int32, device="xpu")
    has_initial_state = torch.tensor(
        [True, False, True, True], dtype=torch.bool, device="xpu"
    )
    query_start_loc = torch.tensor([0, 2, 5, 5, 10], dtype=torch.int32, device="xpu")
    expected = update_cache_ref(
        x, cache, cache_indices, has_initial_state, query_start_loc
    )

    update_sconv_cache(x, cache, cache_indices, has_initial_state, query_start_loc)
    torch.testing.assert_close(
        cache.detach().cpu(), expected, atol=0, rtol=0, check_dtype=False
    )


def test_update_sconv_cache_rejects_float64():
    from sgl_kernel.inkling_sconv import update_sconv_cache

    x = torch.randn((4, 8), dtype=torch.float64, device="xpu")
    cache = torch.randn((3, 3, 8), dtype=torch.float64, device="xpu")
    cache_indices = torch.tensor([0, 1], dtype=torch.int32, device="xpu")
    has_initial_state = torch.tensor([True, False], dtype=torch.bool, device="xpu")
    query_start_loc = torch.tensor([0, 2, 4], dtype=torch.int32, device="xpu")

    with pytest.raises(RuntimeError):
        update_sconv_cache(x, cache, cache_indices, has_initial_state, query_start_loc)
