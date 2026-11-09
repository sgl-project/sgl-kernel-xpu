# Adapted from https://github.com/flashinfer-ai/flashinfer/blob/93e1a2634e22355b0856246b032b285ad1d1da6b/tests/test_sampling.py

import functools
import sys

import pytest
import sgl_kernel
import torch
import utils

device = utils.get_device()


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

    num_trails = 1000
    for _ in range(num_trails):
        samples = sgl_kernel.top_k_top_p_sampling_from_probs(
            normalized_prob,
            top_k_tensor,
            top_p_tensor,
            filter_apply_order="joint",
        )
        assert torch.all(samples < vocab_size) and torch.all(samples >= 0)
        assert torch.all(mask[torch.arange(batch_size), samples] == 1), normalized_prob[
            torch.arange(batch_size), samples
        ]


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

    num_trails = 1000
    for _ in range(num_trails):
        samples = sgl_kernel.top_k_top_p_sampling_from_probs(
            normalized_prob,
            top_k_tensor,
            top_p_tensor,
            filter_apply_order="joint",
        )
        assert torch.all(samples < vocab_size) and torch.all(samples >= 0)
        assert torch.all(mask[torch.arange(batch_size), samples] == 1), normalized_prob[
            torch.arange(batch_size), samples
        ]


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
    pre_norm_prob = torch.rand(batch_size, vocab_size, device=f"cpu")
    normalized_prob = pre_norm_prob / pre_norm_prob.sum(dim=-1, keepdim=True)
    renorm_prob_ground_truth = torch_top_p_renorm_probs(normalized_prob, p)

    normalized_prob = normalized_prob.to(f"{device}:0")
    renorm_prob = sgl_kernel.top_p_renorm_prob(normalized_prob, p)
    torch.testing.assert_close(
        renorm_prob_ground_truth,
        renorm_prob.cpu(),
        rtol=1e-3,
        atol=1e-3,
    )


@pytest.mark.parametrize("batch_size", [1, 16, 128])
@pytest.mark.parametrize("vocab_size", [111, 32000, 128256, 151936])
@pytest.mark.parametrize("p_range", [(0.1, 0.5), (0.5, 0.9)])
def test_top_p_renorm_probs_array(batch_size, vocab_size, p_range):
    p_min, p_max = p_range
    torch.manual_seed(42)
    pre_norm_prob = torch.rand(batch_size, vocab_size, device=f"cpu")
    normalized_prob = pre_norm_prob / pre_norm_prob.sum(dim=-1, keepdim=True)
    top_p_arr = torch.rand(batch_size, device=f"cpu") * (p_max - p_min) + p_min
    renorm_prob_ground_truth = torch_top_p_renorm_probs(normalized_prob, top_p_arr)

    normalized_prob = normalized_prob.to(f"{device}:0")
    top_p_arr = top_p_arr.to(f"{device}:0")
    renorm_prob = sgl_kernel.top_p_renorm_prob(normalized_prob, top_p_arr)
    torch.testing.assert_close(
        renorm_prob_ground_truth,
        renorm_prob.cpu(),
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

    num_trails = 1000
    for _ in range(num_trails):
        samples = sgl_kernel.min_p_sampling_from_probs(
            normalized_prob,
            p,
        )

        assert torch.all(mask[torch.arange(batch_size), samples] == 1), samples[
            torch.nonzero(mask[torch.arange(batch_size), samples] == 0)
        ]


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

    num_trails = 1000
    for _ in range(num_trails):
        samples = sgl_kernel.min_p_sampling_from_probs(
            normalized_prob,
            min_p_arr,
        )

        assert torch.all(mask[torch.arange(batch_size), samples] == 1), samples[
            torch.nonzero(mask[torch.arange(batch_size), samples] == 0)
        ]


# ---------------------------------------------------------------------------
# Muse-Spark-Open decode sampling (intel_xpu backend, sglang srt/layers/sampler.py)
#
# Serving shape: B=8 rows of the 202048-entry FP32 vocabulary. probs come from
# softmax(20 * tanh(logits / 20) / T). top_ks are int32 with TOP_K_ALL = 1 << 30
# meaning "disabled"; top_ps/min_ps are fp32 per-row tensors. The joint sampler
# accepts a token iff fewer than k tokens, and less than p mass, are strictly
# above it, so ties at the top-k / top-p boundary are all kept. The renorm ops
# use the same cutoffs (keep x >= k-th largest; keep x >= the top-p pivot).
# References are CPU float64 on the exact FP32 probs fed to the kernel.
# ---------------------------------------------------------------------------

MUSE_BATCH, MUSE_VOCAB = 8, 202048
TOP_K_ALL = 1 << 30
MUSE_SOFTCAP = 20.0
MUSE_TEMPERATURES = [1.0, 0.7, 1.0, 1.3, 0.6, 1.0, 0.9, 1.0]
MUSE_TOP_KS = [1, 20, 1024, TOP_K_ALL]
MUSE_TOP_PS = [1e-6, 0.5, 0.95, 1.0]
MUSE_KINDS = ["normal", "peaked", "flat", "heavy_tail", "sparse"]
# FP32 sums over 202048 entries: masses within rtol * p + atol of p are
# ambiguous (relative, so p=1e-6 stays tight).
MASS_RTOL, MASS_ATOL = 1e-4, 1e-7
NO_TOP_P = 2.0  # reference-only value that disables the top-p condition


@functools.lru_cache(maxsize=None)
def muse_probs(kind, seed=0):
    # Cached: every test asserts the kernels leave their input untouched.
    gen = torch.Generator(device="cpu").manual_seed(seed)
    shape = (MUSE_BATCH, MUSE_VOCAB)
    mask = None
    if kind == "normal":
        logits = torch.randn(shape, generator=gen) * 4.0
    elif kind == "peaked":
        # One-hot-ish: one logit saturates the softcap, top prob ~0.999.
        logits = torch.randn(shape, generator=gen)
        hot = torch.randint(0, MUSE_VOCAB, (MUSE_BATCH,), generator=gen)
        logits[torch.arange(MUSE_BATCH), hot] = 60.0
    elif kind == "flat":
        # Constant logits: exact uniform probs, every token ties.
        logits = torch.zeros(shape)
    elif kind == "heavy_tail":
        # Student-t (df=2) logits.
        z = torch.randn(shape, generator=gen)
        chi = torch.randn((2,) + shape, generator=gen).square().mean(0).sqrt()
        logits = z / chi * 3.0
    elif kind == "sparse":
        # Grammar-style mask after the softcap: ~95% exact zeros.
        logits = torch.randn(shape, generator=gen) * 4.0
        mask = torch.rand(shape, generator=gen) >= 0.05
    else:
        raise ValueError(kind)
    logits = logits.to(device)
    temps = torch.tensor(MUSE_TEMPERATURES, device=device).view(-1, 1)
    capped = MUSE_SOFTCAP * torch.tanh(logits / MUSE_SOFTCAP)
    if mask is not None:
        capped = capped.masked_fill(mask.to(device), float("-inf"))
    return torch.softmax(capped / temps, dim=-1).contiguous()


def strictly_above(probs_cpu):
    """Per element: count and float64 mass of the entries strictly greater."""
    x = probs_cpu.double()
    asc, _ = torch.sort(x, dim=-1)
    n = x.shape[-1]
    suffix = torch.zeros(x.shape[0], n + 1, dtype=torch.float64)
    suffix[:, :n] = asc.flip(-1).cumsum(-1).flip(-1)
    pos = torch.stack(
        [torch.searchsorted(asc[r], x[r], right=True) for r in range(x.shape[0])]
    )
    return n - pos, suffix.gather(1, pos)


def joint_support(probs_cpu, top_ks, top_ps, exact=False):
    """(strict, loose) float64 support masks of the joint top-k/top-p filter."""
    cnt_gt, mass_gt = strictly_above(probs_cpu)
    k = torch.as_tensor(top_ks, dtype=torch.int64).view(-1, 1)
    p = torch.as_tensor(top_ps, dtype=torch.float64).view(-1, 1)
    tol = 0.0 if exact else MASS_RTOL * p + MASS_ATOL
    nonzero = probs_cpu > 0
    in_k = (cnt_gt < k) & nonzero
    strict = in_k & ((mass_gt < p - tol) | (mass_gt == 0))
    loose = in_k & (mass_gt < p + tol)
    return strict, loose


def assert_samples_in(samples, allowed, what=""):
    samples = samples.cpu().long()
    assert samples.shape == (allowed.shape[0],)
    assert int(samples.min()) >= 0 and int(samples.max()) < allowed.shape[1], samples
    ok = allowed[torch.arange(allowed.shape[0]), samples]
    assert bool(ok.all()), (
        f"{what}: rows {torch.nonzero(~ok).flatten().tolist()} "
        f"sampled {samples[~ok].tolist()} outside support"
    )


def assert_kept_set(out, strict, loose, what):
    kept = out.cpu() != 0
    missing = strict & ~kept
    extra = kept & ~loose
    assert not missing.any(), f"{what}: {int(missing.sum())} required tokens dropped"
    assert not extra.any(), f"{what}: {int(extra.sum())} tokens kept outside support"


def assert_renorm_matches(out, probs_cpu, what):
    """out must equal probs renormalized over out's own kept set (float64)."""
    out = out.cpu()
    assert out.dtype == torch.float32 and not torch.isnan(out).any(), what
    x = probs_cpu.double()
    ref = torch.where(out != 0, x, 0.0)
    ref = ref / ref.sum(-1, keepdim=True)
    torch.testing.assert_close(out.double(), ref, rtol=1e-5, atol=0, msg=what)
    sums = out.double().sum(-1)
    torch.testing.assert_close(sums, torch.ones_like(sums), rtol=0, atol=1e-5, msg=what)


def muse_params(top_ks, top_ps):
    ks = torch.tensor(top_ks, dtype=torch.int32, device=device)
    ps = torch.tensor(top_ps, dtype=torch.float32, device=device)
    return ks, ps


def min_p_allowed(probs_cpu, min_ps_cpu):
    # Same fp32 pivot as the kernel (p * row max), with a 1-ulp-ish slack.
    r = probs_cpu.float()
    pivot = min_ps_cpu.float().view(-1, 1) * r.max(-1, keepdim=True).values
    return (r >= pivot * (1 - 1e-6)) & (r > 0)


@pytest.mark.parametrize("kind", MUSE_KINDS)
@pytest.mark.parametrize("top_k", MUSE_TOP_KS)
@pytest.mark.parametrize("top_p", MUSE_TOP_PS)
def test_muse_joint_sampling_support(kind, top_k, top_p):
    probs = muse_probs(kind, seed=11)
    probs_cpu = probs.cpu()
    ks, ps = muse_params([top_k] * MUSE_BATCH, [top_p] * MUSE_BATCH)
    _, loose = joint_support(probs_cpu, ks.cpu(), ps.cpu())
    gen = torch.Generator(device=device).manual_seed(7)
    for _ in range(30):
        samples = sgl_kernel.top_k_top_p_sampling_from_probs(
            probs, ks, ps, filter_apply_order="joint", generator=gen
        )
        assert samples.dtype == torch.int32
        assert_samples_in(samples, loose, f"{kind} k={top_k} p={top_p}")
    assert torch.equal(probs.cpu(), probs_cpu), "sampler mutated its input"


@pytest.mark.parametrize("kind", ["normal", "peaked", "sparse"])
def test_muse_joint_sampling_greedy_equivalent(kind):
    # k=1 or p=1e-6 must return the argmax when the max is unique. heavy_tail is
    # excluded: its largest logits saturate the softcap and tie exactly.
    probs = muse_probs(kind, seed=12)
    probs_cpu = probs.cpu()
    top2 = torch.topk(probs_cpu, 2, dim=-1).values
    assert bool((top2[:, 0] > top2[:, 1]).all())
    ks, ps = muse_params(
        [1, TOP_K_ALL, 1, 20, 1, TOP_K_ALL, 1024, 1],
        [1.0, 1e-6, 1e-6, 1e-6, 0.95, 1e-6, 1e-6, 0.5],
    )
    for _ in range(20):
        samples = sgl_kernel.top_k_top_p_sampling_from_probs(
            probs, ks, ps, filter_apply_order="joint"
        )
        assert torch.equal(samples.cpu().long(), probs_cpu.argmax(-1))


@pytest.mark.parametrize("kind", MUSE_KINDS)
def test_muse_joint_sampling_mixed_rows(kind):
    # Mixed per-row parameters in one batch, as in a real B8 decode step.
    probs = muse_probs(kind, seed=13)
    top_ks = [1, 20, 1024, TOP_K_ALL, TOP_K_ALL, 20, 1024, TOP_K_ALL]
    top_ps = [1.0, 0.95, 0.5, 1e-6, 0.95, 1.0, 0.95, 1.0]
    ks, ps = muse_params(top_ks, top_ps)
    _, loose = joint_support(probs.cpu(), top_ks, top_ps)
    for _ in range(50):
        samples = sgl_kernel.top_k_top_p_sampling_from_probs(
            probs, ks, ps, filter_apply_order="joint"
        )
        assert_samples_in(samples, loose, kind)


def test_muse_joint_sampling_scalar_params():
    # Scalar k/p path (k must be <= vocab; TOP_K_ALL only goes via tensors).
    probs = muse_probs("normal", seed=14)
    probs_cpu = probs.cpu()
    _, loose = joint_support(probs_cpu, [1024] * MUSE_BATCH, [0.95] * MUSE_BATCH)
    for _ in range(30):
        samples = sgl_kernel.top_k_top_p_sampling_from_probs(
            probs, 1024, 0.95, filter_apply_order="joint"
        )
        assert_samples_in(samples, loose, "scalar")
    samples = sgl_kernel.top_k_top_p_sampling_from_probs(
        probs, MUSE_VOCAB, 1.0, filter_apply_order="joint"
    )
    assert_samples_in(samples, probs_cpu > 0, "k=vocab")


def dyadic_rows():
    """Rows with exact power-of-two ties at the top-k / top-p boundaries.

    Returns CPU probs [8, V] (row sums exactly 1, all other entries exact
    zeros), per-row top_ks, top_ps and the exact expected support mask.
    """
    gen = torch.Generator(device="cpu").manual_seed(21)
    two_level = [0.125] * 4 + [1 / 32] * 16
    three_level = [0.25] * 3 + [0.125] * 2
    # (values, top_k, top_p, number of leading values in the support)
    layouts = [
        # k=6 falls inside the 1/32 tie run -> all 20 kept.
        (two_level, 6, 1.0, 20),
        # k=4 ends exactly at the 1/8 run -> 4 kept.
        (two_level, 4, 1.0, 4),
        # 1/32 tokens have exactly 0.5 mass above, not < 0.5 -> excluded.
        (two_level, TOP_K_ALL, 0.5, 4),
        # p just above 0.5 admits the whole 1/32 tie run.
        (two_level, TOP_K_ALL, 0.5 + 2**-20, 20),
        # p=1e-6 keeps all three tied maxima.
        (three_level, TOP_K_ALL, 1e-6, 3),
        # 1/8 tokens have exactly 0.75 mass above -> excluded.
        (three_level, 20, 0.75, 3),
        # k=1 with a 3-way tie at the top -> all three kept.
        (three_level, 1, 1.0, 3),
        # k=5 lands on a tied pair of 1/32 -> both kept (6 tokens).
        ([0.5, 0.25, 0.125, 0.0625, 0.03125, 0.03125], 5, 0.95, 6),
    ]
    probs = torch.zeros(MUSE_BATCH, MUSE_VOCAB)
    exact = torch.zeros(MUSE_BATCH, MUSE_VOCAB, dtype=torch.bool)
    for row, (values, _, _, n_keep) in enumerate(layouts):
        cols = torch.randperm(MUSE_VOCAB, generator=gen)[: len(values)]
        probs[row, cols] = torch.tensor(values)
        exact[row, cols[:n_keep]] = True
    assert torch.equal(probs.double().sum(-1), torch.ones(MUSE_BATCH).double())
    top_ks = [layout[1] for layout in layouts]
    top_ps = [layout[2] for layout in layouts]
    return probs, top_ks, top_ps, exact


def test_muse_joint_sampling_boundary_ties():
    probs_cpu, top_ks, top_ps, exact = dyadic_rows()
    strict, loose = joint_support(probs_cpu, top_ks, top_ps, exact=True)
    assert torch.equal(strict, exact) and torch.equal(loose, exact)
    probs = probs_cpu.to(device)
    ks, ps = muse_params(top_ks, top_ps)
    seen = torch.zeros_like(exact)
    gen = torch.Generator(device=device).manual_seed(3)
    for _ in range(400):
        samples = sgl_kernel.top_k_top_p_sampling_from_probs(
            probs, ks, ps, filter_apply_order="joint", generator=gen
        )
        assert_samples_in(samples, exact, "dyadic")
        seen[torch.arange(MUSE_BATCH), samples.cpu().long()] = True
    # Every tied token at the boundary must be reachable.
    assert torch.equal(seen, exact), (exact & ~seen).sum(-1).tolist()


def test_muse_renorm_boundary_ties():
    probs_cpu, top_ks, top_ps, _ = dyadic_rows()
    probs = probs_cpu.to(device)
    ks, ps = muse_params(top_ks, top_ps)
    checks = [
        (
            "top_k",
            sgl_kernel.top_k_renorm_prob(probs, ks),
            joint_support(probs_cpu, top_ks, [NO_TOP_P] * MUSE_BATCH, exact=True),
        ),
        (
            "top_p",
            sgl_kernel.top_p_renorm_prob(probs, ps),
            joint_support(probs_cpu, [TOP_K_ALL] * MUSE_BATCH, top_ps, exact=True),
        ),
    ]
    for name, out, (strict, loose) in checks:
        assert torch.equal(strict, loose)
        assert_kept_set(out, strict, loose, name)
        ref = torch.where(strict, probs_cpu.double(), 0.0)
        ref = ref / ref.sum(-1, keepdim=True)
        torch.testing.assert_close(out.cpu().double(), ref, rtol=1e-6, atol=0, msg=name)


@pytest.mark.parametrize("kind", MUSE_KINDS)
def test_muse_top_k_renorm(kind):
    probs = muse_probs(kind, seed=31)
    probs_cpu = probs.cpu()
    top_ks = [1, 20, 1024, TOP_K_ALL, 20, 1, TOP_K_ALL, 1024]
    out = sgl_kernel.top_k_renorm_prob(
        probs, torch.tensor(top_ks, dtype=torch.int32, device=device)
    )
    strict, loose = joint_support(probs_cpu, top_ks, [NO_TOP_P] * MUSE_BATCH)
    assert torch.equal(strict, loose)
    assert_kept_set(out, strict, loose, f"top_k {kind}")
    assert_renorm_matches(out, probs_cpu, f"top_k {kind}")
    assert torch.equal(probs.cpu(), probs_cpu), "operator mutated its input"


@pytest.mark.parametrize("kind", MUSE_KINDS)
def test_muse_top_p_renorm(kind):
    probs = muse_probs(kind, seed=32)
    probs_cpu = probs.cpu()
    top_ps = [1e-6, 0.5, 0.95, 1.0, 0.95, 0.5, 1.0, 1e-6]
    out = sgl_kernel.top_p_renorm_prob(
        probs, torch.tensor(top_ps, dtype=torch.float32, device=device)
    )
    strict, loose = joint_support(probs_cpu, [TOP_K_ALL] * MUSE_BATCH, top_ps)
    for row, p in enumerate(top_ps):
        if p >= 1.0:
            # p=1.0 keeps every nonzero token regardless of FP32 rounding.
            strict[row] = loose[row] = probs_cpu[row] > 0
    assert_kept_set(out, strict, loose, f"top_p {kind}")
    assert_renorm_matches(out, probs_cpu, f"top_p {kind}")
    assert torch.equal(probs.cpu(), probs_cpu), "operator mutated its input"


@pytest.mark.parametrize("kind", MUSE_KINDS)
def test_muse_joint_sampler_matches_renorm_capture(kind):
    # sampler.py return_sampling_mask invariant: the fused joint sampler and the
    # separate renorm primitives must agree on the support.
    probs = muse_probs(kind, seed=41)
    top_ks = [1, 20, 1024, TOP_K_ALL, TOP_K_ALL, 20, 1024, TOP_K_ALL]
    top_ps = [1.0, 0.95, 0.5, 1e-6, 0.95, 1.0, 0.95, 0.5]
    ks, ps = muse_params(top_ks, top_ps)
    filtered = sgl_kernel.top_k_renorm_prob(probs, ks)
    filtered.masked_fill_(sgl_kernel.top_p_renorm_prob(probs, ps) <= 0, 0)
    # Tokens whose mass-above is within FP32 rounding of p may land on either
    # side in the two kernels (different summation order).
    strict, loose = joint_support(probs.cpu(), top_ks, top_ps)
    capture = (filtered > 0).cpu() | (loose & ~strict)
    for _ in range(50):
        samples = sgl_kernel.top_k_top_p_sampling_from_probs(
            probs, ks, ps, filter_apply_order="joint"
        )
        assert_samples_in(samples, capture, f"capture {kind}")


@pytest.mark.parametrize("kind", MUSE_KINDS)
def test_muse_min_p_after_renorm(kind):
    # sampler.py need_min_p_sampling path: top_k_renorm -> top_p_renorm -> min_p.
    # min_p=0 rows are present whenever any other row requests min-p.
    probs = muse_probs(kind, seed=51)
    ks, ps = muse_params(
        [TOP_K_ALL, 20, 1024, TOP_K_ALL, 1, TOP_K_ALL, 20, TOP_K_ALL],
        [1.0, 0.95, 1.0, 0.5, 1.0, 1e-6, 0.95, 1.0],
    )
    mps = torch.tensor([0.0, 0.05, 0.1, 0.0, 0.5, 0.0, 1.0, 0.2], device=device)
    renormed = sgl_kernel.top_p_renorm_prob(sgl_kernel.top_k_renorm_prob(probs, ks), ps)
    allowed = min_p_allowed(renormed.cpu(), mps.cpu())
    gen = torch.Generator(device=device).manual_seed(5)
    for _ in range(50):
        samples = sgl_kernel.min_p_sampling_from_probs(renormed, mps, generator=gen)
        assert_samples_in(samples, allowed, f"min_p {kind}")


def chi_square(counts, expected_probs):
    exp = expected_probs * counts.sum()
    return float(((counts - exp) ** 2 / exp).sum())


# chi2 critical value for dof <= 5 at alpha = 1e-5 is ~30.9; seeds are fixed.
CHI2_LIMIT = 31.0
FREQ_CALLS = 600


def small_support_probs():
    """Six high logits per row over a low random background."""
    gen = torch.Generator(device="cpu").manual_seed(61)
    logits = torch.randn(MUSE_BATCH, MUSE_VOCAB, generator=gen) - 6.0
    head = torch.tensor([14.0, 13.5, 13.0, 12.0, 11.0, 10.5])
    cols = torch.stack(
        [torch.randperm(MUSE_VOCAB, generator=gen)[:6] for _ in range(MUSE_BATCH)]
    )
    logits.scatter_(1, cols, head.expand(MUSE_BATCH, -1).contiguous())
    capped = MUSE_SOFTCAP * torch.tanh(logits.to(device) / MUSE_SOFTCAP)
    return torch.softmax(capped, dim=-1)


def assert_frequencies(samples, weights, allowed):
    for row in range(MUSE_BATCH):
        support = torch.nonzero(allowed[row]).flatten()
        assert 1 <= support.numel() <= 6
        expected = weights[row, support] / weights[row, support].sum()
        counts = (samples[:, row : row + 1] == support.view(1, -1)).sum(0).double()
        assert counts.sum() == samples.shape[0], f"row {row}: sample outside support"
        if support.numel() > 1:
            assert float(expected.min()) * samples.shape[0] >= 5
            stat = chi_square(counts, expected)
            assert stat < CHI2_LIMIT, (
                f"row {row}: chi2={stat:.2f} counts={counts.tolist()} "
                f"expected={(expected * samples.shape[0]).tolist()}"
            )


def test_muse_joint_sampling_frequency():
    # Sampled frequencies over a small support follow the renormalized probs.
    probs = small_support_probs()
    top_ks = [6, 4, 2, 3, 6, 5, TOP_K_ALL, 6]
    top_ps = [1.0, 1.0, 1.0, 1.0, 0.8, 0.95, 0.6, 0.5]
    ks, ps = muse_params(top_ks, top_ps)
    strict, loose = joint_support(probs.cpu(), top_ks, top_ps)
    assert torch.equal(strict, loose), "frequency rows need an unambiguous support"
    # Head masses ~ .369/.270/.185/.097/.047/.032 after the softcap.
    assert strict.sum(-1).tolist() == [6, 4, 2, 3, 3, 5, 2, 2]
    gen = torch.Generator(device=device).manual_seed(17)
    samples = torch.stack(
        [
            sgl_kernel.top_k_top_p_sampling_from_probs(
                probs, ks, ps, filter_apply_order="joint", generator=gen
            )
            for _ in range(FREQ_CALLS)
        ]
    )
    assert_frequencies(samples.cpu().long(), probs.cpu().double(), strict)


def test_muse_min_p_frequency():
    probs = small_support_probs()
    renormed = sgl_kernel.top_k_renorm_prob(
        probs, torch.full((MUSE_BATCH,), 6, dtype=torch.int32, device=device)
    )
    mps = torch.tensor([0.0, 0.1, 0.2, 0.3, 0.5, 0.05, 0.4, 0.0], device=device)
    allowed = min_p_allowed(renormed.cpu(), mps.cpu())
    gen = torch.Generator(device=device).manual_seed(19)
    samples = torch.stack(
        [
            sgl_kernel.min_p_sampling_from_probs(renormed, mps, generator=gen)
            for _ in range(FREQ_CALLS)
        ]
    )
    assert_frequencies(samples.cpu().long(), renormed.cpu().double(), allowed)


@pytest.mark.parametrize("kind", ["normal", "flat", "heavy_tail"])
def test_muse_sampling_deterministic_with_generator(kind):
    # Same generator seed -> bitwise identical sample sequences.
    probs = muse_probs(kind, seed=71)
    ks, ps = muse_params(
        [20, 1024, TOP_K_ALL, TOP_K_ALL, 20, 1024, TOP_K_ALL, 1],
        [0.95, 0.95, 1.0, 0.5, 1.0, 0.5, 0.95, 1.0],
    )
    mps = torch.tensor([0.0, 0.05, 0.1, 0.0, 0.2, 0.0, 0.05, 0.1], device=device)

    def run(seed):
        gen = torch.Generator(device=device).manual_seed(seed)
        out = []
        for _ in range(20):
            out.append(
                sgl_kernel.top_k_top_p_sampling_from_probs(
                    probs, ks, ps, filter_apply_order="joint", generator=gen
                )
            )
            out.append(sgl_kernel.min_p_sampling_from_probs(probs, mps, generator=gen))
        return torch.stack(out).cpu()

    first = run(1234)
    assert torch.equal(first, run(1234))
    if kind == "flat":
        # Uniform rows have a wide support: a different seed changes the draws.
        assert not torch.equal(first, run(4321))


# Edge cases for top_k_renorm_probs with tight tolerances and exact kept sets.
# The public wrapper upcasts to FP32, so the FP16/BF16 kernels are called
# through the raw op. The reference keeps every value >= the k-th largest
# (ties included) and divides in float64.

TOPK_RENORM_DTYPES = [torch.float32, torch.bfloat16, torch.float16]
# Per-dtype (rtol, atol): one output rounding plus FP32 summation error.
TOPK_RENORM_TOL = {
    torch.float32: (1e-5, 0.0),
    torch.bfloat16: (8e-3, 0.0),
    torch.float16: (1e-3, 2.0**-24),  # FP16 subnormal spacing
}


def _topk_renorm_raw_op(probs, top_k):
    out = torch.empty_like(probs)
    if isinstance(top_k, torch.Tensor):
        torch.ops.sgl_kernel.top_k_renorm_probs.default(probs, out, top_k, 0)
    else:
        torch.ops.sgl_kernel.top_k_renorm_probs.default(probs, out, None, top_k)
    return out


def _topk_renorm_reference(probs, top_k):
    x = probs.cpu().double()
    batch, vocab = x.shape
    ks = top_k.cpu().tolist() if isinstance(top_k, torch.Tensor) else [top_k] * batch
    out = torch.zeros_like(x)
    for row, k in enumerate(ks):
        k = min(k, vocab)
        pivot = torch.topk(x[row], k).values[-1]
        kept = torch.where(x[row] >= pivot, x[row], 0.0)
        total = kept.sum()
        if total > 0:
            out[row] = kept / total
    return out.to(probs.dtype)


def _skewed_probs(batch, vocab, dtype, seed=0):
    generator = torch.Generator(device="cpu").manual_seed(seed)
    raw = torch.exp(torch.randn(batch, vocab, generator=generator) * 3)
    return (raw / raw.sum(-1, keepdim=True)).to(dtype).to(device)


def _check_topk_renorm(probs, top_k, out=None):
    snapshot = probs.clone()
    if out is None:
        out = _topk_renorm_raw_op(probs, top_k)
    assert torch.equal(probs, snapshot), "operator mutated its input"
    expected = _topk_renorm_reference(probs, top_k)
    out = out.cpu()
    assert not torch.isnan(out).any()
    assert torch.equal(out != 0, expected != 0), "kept-token set differs"
    rtol, atol = TOPK_RENORM_TOL[probs.dtype]
    torch.testing.assert_close(out, expected, rtol=rtol, atol=atol)


@pytest.mark.parametrize("dtype", TOPK_RENORM_DTYPES)
@pytest.mark.parametrize("vocab", [1, 3, 111, 1023, 1025, 4097, 202048])
@pytest.mark.parametrize("k_case", ["one", "ten", "vocab", "over_vocab"])
def test_top_k_renorm_probs_scalar_k_shapes(dtype, vocab, k_case):
    k = dict(one=1, ten=10, vocab=vocab, over_vocab=vocab + 7)[k_case]
    _check_topk_renorm(_skewed_probs(3, vocab, dtype, seed=vocab), k)


@pytest.mark.parametrize("dtype", TOPK_RENORM_DTYPES)
def test_top_k_renorm_probs_per_row_k(dtype):
    vocab = 202048
    probs = _skewed_probs(8, vocab, dtype, seed=1)
    top_k = torch.tensor(
        [1, 2, 37, 10000, vocab - 1, vocab, vocab + 100, 50],
        dtype=torch.int64,
        device=device,
    )
    _check_topk_renorm(probs, top_k)


def test_top_k_renorm_probs_public_wrapper_fp32():
    probs = _skewed_probs(8, 202048, torch.float32, seed=2)
    _check_topk_renorm(probs, 50, out=sgl_kernel.top_k_renorm_prob(probs, 50))
    top_k = torch.tensor([1, 10, 50, 100, 500, 1000, 5000, 10000], device=device)
    _check_topk_renorm(probs, top_k, out=sgl_kernel.top_k_renorm_prob(probs, top_k))


@pytest.mark.parametrize("dtype", TOPK_RENORM_DTYPES)
def test_top_k_renorm_probs_ties_at_pivot_are_kept(dtype):
    # Constant row: every entry ties with the pivot, so all are kept.
    constant = torch.full((2, 4097), 1.0 / 4097, dtype=dtype, device=device)
    _check_topk_renorm(constant, 5)
    # Few distinct levels: the k-th value falls inside a run of ties.
    generator = torch.Generator(device="cpu").manual_seed(3)
    levels = torch.randint(1, 5, (4, 30000), generator=generator).to(dtype)
    _check_topk_renorm((levels / 30000).to(dtype).to(device), 1000)


@pytest.mark.parametrize("dtype", TOPK_RENORM_DTYPES)
def test_top_k_renorm_probs_fewer_nonzeros_than_k(dtype):
    probs = torch.zeros(2, 1025, dtype=dtype)
    probs[0, [3, 500, 1024]] = torch.tensor([0.5, 0.25, 0.125], dtype=dtype)
    probs[1, 7] = 0.75
    _check_topk_renorm(probs.to(device), 10)


@pytest.mark.parametrize("dtype", TOPK_RENORM_DTYPES)
def test_top_k_renorm_probs_all_zero_row(dtype):
    probs = _skewed_probs(3, 4097, dtype, seed=4)
    probs[1] = 0
    out = _topk_renorm_raw_op(probs, 20)
    assert torch.equal(out[1].cpu(), torch.zeros(4097, dtype=dtype))
    _check_topk_renorm(probs, 20, out=out)


@pytest.mark.parametrize("dtype", TOPK_RENORM_DTYPES)
def test_top_k_renorm_probs_rows_independent_of_batch_position(dtype):
    probs = _skewed_probs(8, 202048, dtype, seed=5)
    batched = _topk_renorm_raw_op(probs, 10000)
    for row in (0, 3, 7):
        alone = _topk_renorm_raw_op(probs[row : row + 1].contiguous(), 10000)
        assert torch.equal(batched[row], alone[0]), f"row {row} differs"


@pytest.mark.parametrize("dtype", TOPK_RENORM_DTYPES)
@pytest.mark.parametrize("vocab", [1025, 202048])
@pytest.mark.parametrize("per_row", [False, True], ids=["scalar_k", "per_row_k"])
def test_top_k_renorm_probs_bitwise_repeatability(dtype, vocab, per_row):
    probs = _skewed_probs(8, vocab, dtype, seed=6)
    top_k = (
        torch.tensor([1, 10, 50, 100, 500, 1000, vocab // 2, vocab], device=device)
        if per_row
        else min(10000, vocab // 2)
    )
    baseline = _topk_renorm_raw_op(probs, top_k)
    for call in range(20):
        result = _topk_renorm_raw_op(probs, top_k)
        assert torch.equal(result, baseline), f"call {call} differed"


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
