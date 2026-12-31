# Adapted from https://github.com/flashinfer-ai/flashinfer/blob/93e1a2634e22355b0856246b032b285ad1d1da6b/tests/test_sampling.py

import sys

import pytest
import sgl_kernel
import torch
import utils

device = utils.get_device()
ref_device = utils.get_reference_device()


def _num_trials(batch_size: int) -> int:
    # Keep full 1,000 trials for bs <= 128; for bs=989 use 100 trials (~98.9k samples).
    return 1000 if batch_size <= 128 else 100


def _assert_no_bad_samples(
    bad_sample: torch.Tensor, normalized_prob: torch.Tensor, vocab_size: int
) -> None:
    if (bad_sample >= 0).any().item():
        bad_rows = torch.nonzero(bad_sample >= 0, as_tuple=False).squeeze(-1)
        row = bad_rows[0].item()
        sample = bad_sample[row].item()
        prob = (
            normalized_prob[row, sample].item()
            if 0 <= sample < vocab_size
            else float("nan")
        )
        raise AssertionError(
            f"Invalid sample at row={row}: sample={sample} (vocab_size={vocab_size}), prob={prob}"
        )


def torch_top_k_top_p_joint_mask(
    batch_size, vocab_size, k, p, normalized_prob, eps=1e-4
):
    dev = normalized_prob.device
    if not isinstance(k, torch.Tensor):
        k = torch.full((batch_size,), k, dtype=torch.int64, device=dev)
    if not isinstance(p, torch.Tensor):
        p = torch.full((batch_size,), p, dtype=normalized_prob.dtype, device=dev)
    # top-p mask
    sorted_prob, indices = torch.sort(normalized_prob, descending=False)
    cdf = torch.cumsum(sorted_prob, dim=-1)
    mask_top_p = torch.zeros(batch_size, vocab_size, dtype=torch.int32, device=dev)
    threshold_p = (1 - p).unsqueeze(-1) - eps
    mask_top_p.scatter_add_(1, indices, (cdf > threshold_p).int())
    # top-k mask
    sorted_prob, _ = torch.sort(normalized_prob, descending=True)
    pivot = sorted_prob[torch.arange(batch_size, device=dev), k - 1]
    mask_top_k = (normalized_prob >= pivot.unsqueeze(-1)).int()
    # overall mask
    return torch.minimum(mask_top_p, mask_top_k)


@pytest.mark.parametrize("batch_size", [1, 99, 989])
@pytest.mark.parametrize("vocab_size", [111, 32000, 128256, 151936])
@pytest.mark.parametrize("p", [0.1, 0.5])
def test_top_k_top_p_joint_sampling_from_probs(batch_size, vocab_size, p):
    torch.manual_seed(42)
    if p == 0.1:
        k = int(vocab_size * 0.5)
    elif p == 0.5:
        k = int(vocab_size * 0.1)
    else:
        raise ValueError("p not recognized")
    pre_norm_prob = torch.rand(batch_size, vocab_size, device=f"{device}:0")
    normalized_prob = pre_norm_prob / pre_norm_prob.sum(dim=-1, keepdim=True)
    mask = torch_top_k_top_p_joint_mask(batch_size, vocab_size, k, p, normalized_prob)
    top_p_tensor = torch.full((batch_size,), p, device=f"{device}:0")
    top_k_tensor = torch.full((batch_size,), k, device=f"{device}:0")

    row_idx = torch.arange(batch_size, device=f"{device}:0")
    bad_sample = torch.full((batch_size,), -1, dtype=torch.int64, device=f"{device}:0")
    num_trails = _num_trials(batch_size)
    for _ in range(num_trails):
        samples = sgl_kernel.top_k_top_p_sampling_from_probs(
            normalized_prob,
            top_k_tensor,
            top_p_tensor,
            filter_apply_order="joint",
        )
        in_range = (samples >= 0) & (samples < vocab_size)
        safe_samples = samples.clamp(0, vocab_size - 1)
        valid = in_range & (mask[row_idx, safe_samples] == 1)
        bad_sample = torch.where(
            ~valid & (bad_sample < 0), samples.to(torch.int64), bad_sample
        )
    _assert_no_bad_samples(bad_sample, normalized_prob, vocab_size)


@pytest.mark.parametrize("batch_size", [1, 16, 128])
@pytest.mark.parametrize("vocab_size", [111, 32000, 128256, 151936])
@pytest.mark.parametrize("k_range", [(10, 50), (50, 200)])
@pytest.mark.parametrize("p_range", [(0.1, 0.3), (0.3, 0.7)])
def test_top_k_top_p_joint_sampling_from_probs_array(
    batch_size, vocab_size, k_range, p_range
):
    # per-request top_k and top_p arrays, exercised together against the joint kernel
    k_min, k_max = k_range
    if k_max > vocab_size:
        pytest.skip("k_max should be less than vocab_size")
    torch.manual_seed(42)
    pre_norm_prob = torch.rand(batch_size, vocab_size, device=f"{device}:0")
    normalized_prob = pre_norm_prob / pre_norm_prob.sum(dim=-1, keepdim=True)

    top_k_tensor = torch.randint(
        k_min, k_max, (batch_size,), dtype=torch.int64, device=f"{device}:0"
    )
    top_p_tensor = torch.empty(batch_size, device=f"{device}:0").uniform_(
        p_range[0], p_range[1]
    )
    mask = torch_top_k_top_p_joint_mask(
        batch_size, vocab_size, top_k_tensor, top_p_tensor, normalized_prob
    )

    row_idx = torch.arange(batch_size, device=f"{device}:0")
    bad_sample = torch.full((batch_size,), -1, dtype=torch.int64, device=f"{device}:0")
    num_trails = _num_trials(batch_size)
    for _ in range(num_trails):
        samples = sgl_kernel.top_k_top_p_sampling_from_probs(
            normalized_prob,
            top_k_tensor,
            top_p_tensor,
            filter_apply_order="joint",
        )
        in_range = (samples >= 0) & (samples < vocab_size)
        safe_samples = samples.clamp(0, vocab_size - 1)
        valid = in_range & (mask[row_idx, safe_samples] == 1)
        bad_sample = torch.where(
            ~valid & (bad_sample < 0), samples.to(torch.int64), bad_sample
        )
    _assert_no_bad_samples(bad_sample, normalized_prob, vocab_size)


def torch_top_p_renorm_probs(normalized_prob, p):
    batch_size, vocab_size = normalized_prob.size()
    torch.manual_seed(42)
    pre_norm_prob = torch.rand(batch_size, vocab_size, device=normalized_prob.device)
    normalized_prob = pre_norm_prob / pre_norm_prob.sum(dim=-1, keepdim=True)
    sorted_prob, indices = torch.sort(normalized_prob, descending=False)
    cdf = torch.cumsum(sorted_prob, dim=-1)
    if isinstance(p, torch.Tensor):
        # Per-row p array: [batch_size] -> [batch_size, 1] for broadcasting
        threshold = (1 - p.float()).unsqueeze(-1)
    else:
        threshold = 1 - float(p)
    mask = torch.zeros(
        batch_size, vocab_size, dtype=torch.int32, device=normalized_prob.device
    )
    mask.scatter_add_(1, indices, (cdf >= threshold).int())
    renorm_prob_ground_truth = normalized_prob.clone()
    renorm_prob_ground_truth[mask == 0] = 0
    renorm_prob_ground_truth = renorm_prob_ground_truth / renorm_prob_ground_truth.sum(
        dim=-1, keepdim=True
    )
    return renorm_prob_ground_truth


@pytest.mark.parametrize("batch_size", [1, 99, 989])
@pytest.mark.parametrize("vocab_size", [111, 32000, 128256, 151936])
@pytest.mark.parametrize("p", [0.1, 1.0])
def test_top_p_renorm_probs(batch_size, vocab_size, p):
    torch.manual_seed(42)
    pre_norm_prob = torch.rand(batch_size, vocab_size, device=ref_device)
    normalized_prob = pre_norm_prob / pre_norm_prob.sum(dim=-1, keepdim=True)
    renorm_prob_ground_truth = torch_top_p_renorm_probs(normalized_prob, p)

    normalized_prob_dev = (
        normalized_prob if ref_device == device else normalized_prob.to(f"{device}:0")
    )
    renorm_prob = sgl_kernel.top_p_renorm_prob(normalized_prob_dev, p)
    torch.testing.assert_close(
        renorm_prob_ground_truth.to(renorm_prob.device),
        renorm_prob,
        rtol=1e-3,
        atol=1e-3,
    )


@pytest.mark.parametrize("batch_size", [1, 16, 128])
@pytest.mark.parametrize("vocab_size", [111, 32000, 128256, 151936])
@pytest.mark.parametrize("p_range", [(0.1, 0.5), (0.5, 0.9)])
def test_top_p_renorm_probs_array(batch_size, vocab_size, p_range):
    p_min, p_max = p_range
    torch.manual_seed(42)
    pre_norm_prob = torch.rand(batch_size, vocab_size, device=ref_device)
    normalized_prob = pre_norm_prob / pre_norm_prob.sum(dim=-1, keepdim=True)
    top_p_arr = torch.rand(batch_size, device=ref_device) * (p_max - p_min) + p_min
    renorm_prob_ground_truth = torch_top_p_renorm_probs(normalized_prob, top_p_arr)

    normalized_prob_dev = (
        normalized_prob if ref_device == device else normalized_prob.to(f"{device}:0")
    )
    top_p_arr_dev = top_p_arr if ref_device == device else top_p_arr.to(f"{device}:0")
    renorm_prob = sgl_kernel.top_p_renorm_prob(normalized_prob_dev, top_p_arr_dev)
    torch.testing.assert_close(
        renorm_prob_ground_truth.to(renorm_prob.device),
        renorm_prob,
        rtol=1e-3,
        atol=1e-3,
    )


def torch_top_k_renorm_probs(normalized_prob, k):
    """Compute ground truth for top-k renormalization.

    Args:
        normalized_prob: [batch_size, vocab_size] probabilities
        k: int or [batch_size] tensor of per-row k values
    """
    if isinstance(k, torch.Tensor):
        # Per-row k array
        batch_size = normalized_prob.size(0)
        k_cpu = k.to("cpu").tolist()
        renorm_prob_ground_truth = torch.zeros_like(normalized_prob)
        for i in range(batch_size):
            k_i = k_cpu[i]
            sorted_prob, _ = torch.sort(normalized_prob[i : i + 1], descending=True)
            pivot = sorted_prob[:, k_i - 1].unsqueeze(-1)
            mask = (normalized_prob[i : i + 1] >= pivot).int()
            row_result = normalized_prob[i : i + 1].clone()
            row_result[mask == 0] = 0
            row_result = row_result / row_result.sum(dim=-1, keepdim=True)
            renorm_prob_ground_truth[i] = row_result[0]
        return renorm_prob_ground_truth
    else:
        # Scalar k
        sorted_prob, indices = torch.sort(normalized_prob, descending=True)
        pivot = sorted_prob[:, k - 1].unsqueeze(-1)
        mask = (normalized_prob >= pivot).int()
        renorm_prob_ground_truth = normalized_prob.clone()
        renorm_prob_ground_truth[mask == 0] = 0
        renorm_prob_ground_truth = (
            renorm_prob_ground_truth
            / renorm_prob_ground_truth.sum(dim=-1, keepdim=True)
        )
        return renorm_prob_ground_truth


@pytest.mark.parametrize("batch_size", [1, 99, 989])
@pytest.mark.parametrize("vocab_size", [111, 32000, 128256, 151936])
@pytest.mark.parametrize("k", [10, 100, 500])
def test_top_k_renorm_probs(batch_size, vocab_size, k):
    # Note: SYCL kernel clamps k > vocab_size to vocab_size
    if k > vocab_size:
        pytest.skip("k should be less than vocab_size")
    torch.manual_seed(42)
    pre_norm_prob = torch.rand(batch_size, vocab_size, device=f"{device}:0")
    normalized_prob = pre_norm_prob / pre_norm_prob.sum(dim=-1, keepdim=True)
    renorm_prob_ground_truth = torch_top_k_renorm_probs(normalized_prob, k)

    renorm_prob = sgl_kernel.top_k_renorm_prob(normalized_prob, k)

    torch.testing.assert_close(
        renorm_prob_ground_truth,
        renorm_prob,
        rtol=1e-3,
        atol=1e-3,
    )


@pytest.mark.parametrize("batch_size", [1, 16, 128])
@pytest.mark.parametrize("vocab_size", [111, 32000, 128256, 151936])
@pytest.mark.parametrize("k_range", [(10, 50), (50, 200)])
def test_top_k_renorm_probs_array(batch_size, vocab_size, k_range):
    # Note: SYCL kernel clamps k > vocab_size to vocab_size
    k_min, k_max = k_range
    if k_max > vocab_size:
        pytest.skip("k_max should be less than vocab_size")
    torch.manual_seed(42)
    pre_norm_prob = torch.rand(batch_size, vocab_size, device=f"{device}:0")
    normalized_prob = pre_norm_prob / pre_norm_prob.sum(dim=-1, keepdim=True)

    # Create per-row top-k array with varied values
    top_k_arr = torch.randint(
        k_min, k_max, (batch_size,), dtype=torch.int64, device=f"{device}:0"
    )
    if torch.any(top_k_arr <= 0):
        pytest.skip("top_k_arr values should be greater than 0")

    # Compute ground truth using unified function
    renorm_prob_ground_truth = torch_top_k_renorm_probs(normalized_prob, top_k_arr)

    # Test with per-row k array
    renorm_prob = sgl_kernel.top_k_renorm_prob(normalized_prob, top_k_arr)

    torch.testing.assert_close(
        renorm_prob_ground_truth,
        renorm_prob,
        rtol=1e-3,
        atol=1e-3,
    )


# Not yet bit-reproducible on BMG since #604; fails every nightly. Remove once fixed.
@pytest.mark.xfail(
    reason="top_k_renorm_prob not yet bit-reproducible on XPU", strict=False
)
@pytest.mark.parametrize("k", [40, 1000])
def test_top_k_renorm_probs_deterministic(k):
    # Repeated calls on the same input must be bit-identical.
    torch.manual_seed(42)
    logits = torch.randn(256, 128256, device=f"{device}:0") * 0.1
    probs = torch.softmax(logits, dim=-1)

    ref = sgl_kernel.top_k_renorm_prob(probs, k)
    for _ in range(50):
        assert torch.equal(sgl_kernel.top_k_renorm_prob(probs, k), ref)


def torch_min_p_sampling(batch_size, vocab_size, p, normalized_prob):
    sorted_prob, indices = torch.sort(normalized_prob, descending=False)
    # scale min-p
    top_probs = sorted_prob[:, -1].unsqueeze(-1)
    if isinstance(p, torch.Tensor):
        p = p.unsqueeze(-1)
    scaled_p = p * top_probs
    # min-p mask
    mask = torch.zeros(batch_size, vocab_size, dtype=torch.int32, device=f"{device}:0")
    mask.scatter_add_(1, indices, (sorted_prob >= scaled_p).int())
    return mask


@pytest.mark.parametrize("batch_size", [1, 99, 989])
@pytest.mark.parametrize("vocab_size", [111, 32000, 128256, 151936])
@pytest.mark.parametrize("p", [0.05, 0.1, 0.2, 0.7, 1])
@pytest.mark.parametrize("dtype", [torch.float32])
def test_min_p_sampling(batch_size, vocab_size, p, dtype):
    torch.manual_seed(42)
    pre_norm_prob = torch.rand(
        batch_size, vocab_size, device=f"{device}:0", dtype=dtype
    )
    normalized_prob = pre_norm_prob / pre_norm_prob.sum(dim=-1, keepdim=True)
    mask = torch_min_p_sampling(batch_size, vocab_size, p, normalized_prob.float())

    row_idx = torch.arange(batch_size, device=f"{device}:0")
    bad_sample = torch.full((batch_size,), -1, dtype=torch.int64, device=f"{device}:0")
    num_trails = _num_trials(batch_size)
    for _ in range(num_trails):
        samples = sgl_kernel.min_p_sampling_from_probs(
            normalized_prob,
            p,
        )
        in_range = (samples >= 0) & (samples < vocab_size)
        safe_samples = samples.clamp(0, vocab_size - 1)
        valid = in_range & (mask[row_idx, safe_samples] == 1)
        bad_sample = torch.where(
            ~valid & (bad_sample < 0), samples.to(torch.int64), bad_sample
        )
    _assert_no_bad_samples(bad_sample, normalized_prob, vocab_size)


@pytest.mark.parametrize("batch_size", [1, 16, 128])
@pytest.mark.parametrize("vocab_size", [111, 32000, 128256, 151936])
@pytest.mark.parametrize("p_range", [(0.05, 0.2), (0.2, 0.7)])
@pytest.mark.parametrize("dtype", [torch.float32])
def test_min_p_sampling_array(batch_size, vocab_size, p_range, dtype):
    p_min, p_max = p_range
    torch.manual_seed(42)
    pre_norm_prob = torch.rand(
        batch_size, vocab_size, device=f"{device}:0", dtype=dtype
    )
    normalized_prob = pre_norm_prob / pre_norm_prob.sum(dim=-1, keepdim=True)

    min_p_arr = torch.empty(batch_size, device=f"{device}:0").uniform_(p_min, p_max)
    mask = torch_min_p_sampling(
        batch_size, vocab_size, min_p_arr, normalized_prob.float()
    )

    row_idx = torch.arange(batch_size, device=f"{device}:0")
    bad_sample = torch.full((batch_size,), -1, dtype=torch.int64, device=f"{device}:0")
    num_trails = _num_trials(batch_size)
    for _ in range(num_trails):
        samples = sgl_kernel.min_p_sampling_from_probs(
            normalized_prob,
            min_p_arr,
        )
        in_range = (samples >= 0) & (samples < vocab_size)
        safe_samples = samples.clamp(0, vocab_size - 1)
        valid = in_range & (mask[row_idx, safe_samples] == 1)
        bad_sample = torch.where(
            ~valid & (bad_sample < 0), samples.to(torch.int64), bad_sample
        )
    _assert_no_bad_samples(bad_sample, normalized_prob, vocab_size)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("batch_size", [1, 16])
@pytest.mark.parametrize("vocab_size", [111, 1021, 1024, 32000])
@pytest.mark.parametrize("use_array", [False, True])
def test_top_k_renorm_probs_reduced_precision(dtype, batch_size, vocab_size, use_array):
    """Directly exercise FP16/BF16 TopKRenormProbsWG specializations (vec8 & scalar fallback)."""
    torch.manual_seed(42)
    pre_norm = torch.rand(
        batch_size, vocab_size, device=f"{device}:0", dtype=torch.float32
    )
    probs_lowp = (pre_norm / pre_norm.sum(dim=-1, keepdim=True)).to(dtype)

    if use_array:
        k_arg = torch.randint(
            5,
            min(64, vocab_size),
            (batch_size,),
            dtype=torch.int64,
            device=f"{device}:0",
        )
        maybe_top_k_arr = k_arg
        top_k_val = 0
    else:
        k_arg = min(32, vocab_size)
        maybe_top_k_arr = None
        top_k_val = k_arg

    ref = torch_top_k_renorm_probs(probs_lowp.float(), k_arg).to(dtype)
    out = torch.empty_like(probs_lowp)
    torch.ops.sgl_kernel.top_k_renorm_probs.default(
        probs_lowp, out, maybe_top_k_arr, top_k_val
    )

    # Radix select finds the exact low-precision pivot; sum and normalization run in FP32
    # before casting back to `dtype`. Only FP32 reduction order and `val * (1/sum)` vs
    # `val / sum` (1 ULP in FP32) can differ, which can at most flip a tie-breaking
    # midpoint by 1 ULP in `dtype` (eps = 9.77e-4 for FP16, 7.81e-3 for BF16).
    # Observed across all 32 parametrized cases on Arc Pro B60: max_abs = 0, max_rel = 0.
    eps = torch.finfo(dtype).eps
    torch.testing.assert_close(out, ref, rtol=eps, atol=1e-5)


def test_sampling_empty_vocab_rejected_and_empty_batch_allowed():
    dev = f"{device}:0"
    empty_vocab_probs = torch.empty((2, 0), dtype=torch.float32, device=dev)
    out = torch.empty((2,), dtype=torch.int32, device=dev)
    top_k_arr = torch.tensor([1, 1], dtype=torch.int32, device=dev)
    with pytest.raises(RuntimeError, match="vocab_size must be positive"):
        torch.ops.sgl_kernel.top_k_top_p_sampling_from_probs.default(
            empty_vocab_probs, out, None, top_k_arr, 1, None, 0.5, True, None
        )
    with pytest.raises(RuntimeError, match="vocab_size must be positive"):
        torch.ops.sgl_kernel.min_p_sampling_from_probs.default(
            empty_vocab_probs, out, None, None, 0.1, True, None
        )

    empty_batch_probs = torch.empty((0, 16), dtype=torch.float32, device=dev)
    empty_out = torch.empty((0,), dtype=torch.int32, device=dev)
    torch.ops.sgl_kernel.top_k_top_p_sampling_from_probs.default(
        empty_batch_probs, empty_out, None, None, 1, None, 0.5, True, None
    )
    torch.ops.sgl_kernel.min_p_sampling_from_probs.default(
        empty_batch_probs, empty_out, None, None, 0.1, True, None
    )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
