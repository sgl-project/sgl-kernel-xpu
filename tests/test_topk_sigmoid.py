import dataclasses
import hashlib
import itertools
import sys
from typing import Optional

import pytest
import sgl_kernel
import torch
import torch.nn.functional as F
import utils

device = utils.get_device()


def assert_equal(
    score: torch.Tensor,
    ref_indices: torch.Tensor,
    indices: torch.Tensor,
    bs: int,
    max_permit_error: int = 0,
):
    indices_ref_cpu = ref_indices.cpu().tolist()
    indices_our_cpu = indices.cpu().tolist()

    wrong_values = 0
    for token_idx in range(bs):
        indices_ref_set = set(indices_ref_cpu[token_idx])
        indices_our_set = set(indices_our_cpu[token_idx])
        more = indices_our_set - indices_ref_set
        less = indices_ref_set - indices_our_set
        if more or less:
            more_values = sorted(score[token_idx, index].item() for index in more)
            less_values = sorted(score[token_idx, index].item() for index in less)
            if more_values != less_values:
                wrong_values += len(more)
                print(
                    f"{token_idx=}, {more=}, {less=} failed, with "
                    f"{more_values=}, {less_values=}"
                )
        assert wrong_values <= max_permit_error, f"{wrong_values=}, {max_permit_error=}"


def fused_topk_sigmoid_torch_native(
    hidden_states: torch.Tensor,
    gating_output: torch.Tensor,
    topk: int,
    renormalize: bool,
    correction_bias: Optional[torch.Tensor],
    routed_scaling_factor: float = 1.0,
    num_fused_shared_experts: int = 0,
):
    assert (
        hidden_states.shape[0] == gating_output.shape[0]
    ), f"Number of tokens mismatch, {hidden_states.shape=} vs {gating_output.shape=}"
    routed_topk = topk - num_fused_shared_experts
    assert routed_topk > 0, "routed_topk must be positive"

    if correction_bias is not None:
        n_routed_experts = gating_output.shape[-1]
        scores = F.sigmoid(gating_output)
        scores_for_choice = scores.view(
            -1, n_routed_experts
        ) + correction_bias.unsqueeze(0)
        topk_ids = torch.topk(scores_for_choice, k=routed_topk, dim=-1, sorted=False)[1]
        topk_weights = scores.gather(1, topk_ids)
    else:
        topk_weights = F.sigmoid(gating_output.float())
        topk_weights, topk_ids = torch.topk(topk_weights, routed_topk, dim=-1)

    row_sum = topk_weights.sum(dim=-1, keepdim=True)

    if renormalize:
        topk_weights = topk_weights * (routed_scaling_factor / (row_sum + 1e-20))

    if num_fused_shared_experts > 0:
        shared_id = torch.full(
            (topk_ids.shape[0], 1),
            gating_output.shape[-1],
            dtype=topk_ids.dtype,
            device=topk_ids.device,
        )
        if renormalize:
            shared_weight = torch.ones(
                (topk_weights.shape[0], 1),
                dtype=topk_weights.dtype,
                device=topk_weights.device,
            )
        else:
            shared_weight = row_sum / routed_scaling_factor

        topk_ids = torch.cat([topk_ids, shared_id], dim=-1)
        topk_weights = torch.cat([topk_weights, shared_weight], dim=-1)

    return topk_weights, topk_ids


# float32 covers the fp32 gating-logits path: some models (e.g.
# Nemotron-3-Nano MoE) emit float32 router logits. Before the kernel dispatch
# was widened from AT_DISPATCH_REDUCED_FLOATING_TYPES to also cover Float, this
# call raised "not implemented for 'Float'". The kernel upcasts to float
# internally, so fp32 in must match the float reference within the same
# tolerance as the reduced-float path.
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("n_token", [1, 2, 32, 128, 4096])
@pytest.mark.parametrize("n_expert", [8, 32, 128, 256, 512])
@pytest.mark.parametrize("renormalize", [False, True])
@pytest.mark.parametrize("with_correction_bias", [False, True])
@pytest.mark.parametrize("routed_scaling_factor", [1.0, 2.5])
# n_topk is paired with num_fused_shared_experts instead of swept separately:
# routed_topk = n_topk - num_fused_shared_experts must stay > 0, so (1, 1) is
# excluded.
@pytest.mark.parametrize(
    "n_topk,num_fused_shared_experts",
    [(1, 0), (2, 0), (2, 1), (4, 0), (4, 1), (8, 0), (8, 1)],
)
def test_topk_sigmoid(
    dtype,
    n_token,
    n_topk,
    n_expert,
    renormalize,
    with_correction_bias,
    routed_scaling_factor,
    num_fused_shared_experts,
):
    torch.manual_seed(1024)

    # expand gating_output by M, otherwise bfloat16 fall into same value after truncating
    hidden_states = torch.randn(n_token, 100, device=device, dtype=dtype)
    gating_output = torch.randn(n_token, n_expert, device=device, dtype=dtype)
    correction_bias = None
    if with_correction_bias:
        correction_bias = torch.randn((n_expert), dtype=torch.float32, device=device)

    selection_scores = F.sigmoid(gating_output.float())
    if correction_bias is not None:
        selection_scores += correction_bias.unsqueeze(0)

    ref_token_weights, ref_topk_indices = fused_topk_sigmoid_torch_native(
        hidden_states.float(),
        gating_output.float(),
        n_topk,
        renormalize,
        correction_bias,
        routed_scaling_factor=routed_scaling_factor,
        num_fused_shared_experts=num_fused_shared_experts,
    )

    assert hidden_states.shape[0] == gating_output.shape[0], "Number of tokens mismatch"

    M, _ = hidden_states.shape

    topk_weights = torch.empty(
        M, n_topk, dtype=torch.float32, device=hidden_states.device
    )
    topk_indices = torch.empty(
        M, n_topk, dtype=torch.int32, device=hidden_states.device
    )

    sgl_kernel.topk_sigmoid(
        topk_weights,
        topk_indices,
        gating_output,
        renormalize,
        correction_bias,
        routed_scaling_factor,
        num_fused_shared_experts,
    )

    assert_equal(
        selection_scores,
        ref_topk_indices,
        topk_indices,
        n_token,
    )


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("n_token", [2, 32])
@pytest.mark.parametrize("n_topk", [10, 16])
@pytest.mark.parametrize("n_expert", [127, 255])
@pytest.mark.parametrize("renormalize", [False, True])
@pytest.mark.parametrize("with_correction_bias", [False, True])
@pytest.mark.parametrize("num_fused_shared_experts", [0, 1])
def test_topk_sigmoid_none_pow_2_experts(
    dtype,
    n_token,
    n_topk,
    n_expert,
    renormalize,
    with_correction_bias,
    num_fused_shared_experts,
):
    test_topk_sigmoid(
        dtype,
        n_token,
        n_topk,
        n_expert,
        renormalize,
        with_correction_bias,
        1.0,
        num_fused_shared_experts,
    )


FP32_EPS = torch.finfo(torch.float32).eps
FP32_MIN_NORMAL = torch.finfo(torch.float32).tiny
# The checkpoint router constants: multiplier 32 ** -0.5 and a 1e-15 epsilon.
SCALED = dict(router_output_multiplier=32**-0.5, division_eps=1e-15)


def make_mapping(n_expert, kind, seed=53):
    """Expert-parallel table: a reversal, or a permutation whose experts owned
    by other ranks (every third id) map to -1."""
    if kind == "reverse":
        return torch.arange(n_expert - 1, -1, -1, dtype=torch.int32, device=device)
    mapping = torch.randperm(n_expert, generator=torch.Generator().manual_seed(seed))
    mapping[mapping % 3 == 0] = -1
    return mapping.int().to(device)


def routing_options(routing, n_expert, n_token):
    if routing == "scaled":
        return sgl_kernel.MuseRoutingOptions(**SCALED)
    valid = torch.tensor([max(n_token - 3, 0)], dtype=torch.int32, device=device)
    return sgl_kernel.MuseRoutingOptions(
        **SCALED,
        local_expert_mapping=make_mapping(n_expert, "holes"),
        num_valid_tokens=valid,
    )


def run_topk_sigmoid(gating, bias, topk, scale, options):
    """Call the op into poisoned outputs, so a missing write shows up."""
    n_token = gating.shape[0]
    weights = torch.full((n_token, topk), float("nan"), device=device)
    ids = torch.full((n_token, topk), -777, dtype=torch.int32, device=device)
    sgl_kernel.topk_sigmoid(
        weights, ids, gating, True, bias, scale, 0, muse_routing=options
    )
    return weights, ids


def muse_scores(gating, bias, options):
    """fp32 sigmoid of the scaled logit, and the key (score + bias) that ranks."""
    scores = 1.0 / (
        1.0 + torch.exp(-(gating.float() * options.router_output_multiplier))
    )
    return scores, scores if bias is None else scores + bias


def muse_reference(scores, keys, topk, scale, options):
    """The routing's fp32 semantics: lowest-id ties on the key, then
    ``s * (scale / (s_0 + ... + s_{k-1} + eps))`` summed in rank order (the
    expert table and valid-token count are applied on top by the op)."""
    ids = torch.argsort(keys, dim=-1, descending=True, stable=True)[:, :topk]
    selected = scores.gather(1, ids)
    total = selected[:, :1].clone()
    for k in range(1, topk):
        total = total + selected[:, k : k + 1]
    factor = torch.full_like(total, scale) / (total + options.division_eps)
    return selected * factor, ids.int()


def check_muse(gating, bias, topk, scale, options, weight_rtol=FP32_EPS):
    """Run the overload and check it against the reference: ids equal in rank
    order except across keys tied to a few fp32 ulps (the fast path ranks with
    exp2/reciprocal), weights equal to one fp32 epsilon (4 over a row whose set
    differs, renormalized over the set the kernel chose), and the expert-parallel
    table and valid-token count applied exactly on top of the same routing."""
    n_token = gating.shape[0]
    weights, ids = run_topk_sigmoid(gating, bias, topk, scale, options)
    if options.local_expert_mapping is not None or options.num_valid_tokens is not None:
        raw = dataclasses.replace(
            options, local_expert_mapping=None, num_valid_tokens=None
        )
        raw_weights, raw_ids = run_topk_sigmoid(gating, bias, topk, scale, raw)
        valid = n_token
        if options.num_valid_tokens is not None:
            valid = min(int(options.num_valid_tokens.item()), n_token)
        want_ids, want_weights = raw_ids, raw_weights
        if options.local_expert_mapping is not None:
            want_ids = options.local_expert_mapping[raw_ids.long()]
        padded = torch.arange(n_token, device=device)[:, None] >= valid
        want_ids = want_ids.masked_fill(padded, -1)
        want_weights = want_weights.masked_fill(padded, 0.0)
        torch.testing.assert_close(ids, want_ids, rtol=0, atol=0)
        torch.testing.assert_close(
            weights, want_weights, rtol=0, atol=0, equal_nan=True
        )
        weights, ids = raw_weights, raw_ids
    if n_token == 0:
        return weights.cpu(), ids.cpu(), None
    scores, keys = muse_scores(gating, bias, options)
    ref_weights, ref_ids = muse_reference(scores, keys, topk, scale, options)
    weights, ids, ref_weights, ref_ids, scores, keys = (
        t.cpu() for t in (weights, ids, ref_weights, ref_ids, scores, keys)
    )
    assert bool(((ids >= 0) & (ids < gating.shape[1])).all()), "out-of-range id"
    sorted_ids = ids.sort(dim=-1).values
    assert bool((sorted_ids[:, 1:] != sorted_ids[:, :-1]).all()), "duplicate id"
    same = (ids == ref_ids).all(dim=-1)
    got_keys = keys.gather(1, ids.long())
    want_keys = keys.gather(1, ref_ids.long())
    gap = torch.where(got_keys == want_keys, 0.0, (got_keys - want_keys).abs())
    bad = (gap > 4 * FP32_EPS * want_keys.abs().clamp(min=1.0)).any(dim=-1)
    assert not bool(bad.any()), f"{int(bad.sum())} rows select outside fp32 ties"
    assert int((~same).sum()) <= max(2, n_token // 1000)
    torch.testing.assert_close(
        weights[same], ref_weights[same], rtol=weight_rtol, atol=0, equal_nan=True
    )
    if not bool(same.all()):
        selected = scores.gather(1, ids.long())[~same]
        want = selected * (
            scale / (selected.sum(dim=-1, keepdim=True) + options.division_eps)
        )
        torch.testing.assert_close(weights[~same], want, rtol=4 * FP32_EPS, atol=0)
    return weights, ids, keys


# Cases beyond main's grid, one tuple per case: the base op at the expert and
# token counts main's grid lacks (including row counts that leave a partial
# tile), checked on ids like main's tests.
EXTRA_SHAPE_CASES = [
    (dtype, n_token, n_topk, n_expert, True, bias, 2.5, shared)
    for n_expert, n_topk, shared in [
        (n_expert, n_topk, 0)
        for n_expert in [2, 33, 96, 255]
        for n_topk in [1, 2, 4, 8]
    ]
    + [(n_expert, n_topk, 1) for n_expert in [33, 96, 255] for n_topk in [2, 8]]
    for n_token in [7, 9, 17, 33]
    for dtype in [torch.bfloat16, torch.float32]
    for bias in [False, True]
    if n_topk - shared <= n_expert
]


@pytest.mark.parametrize(
    "dtype,n_token,n_topk,n_expert,renormalize,with_correction_bias,"
    "routed_scaling_factor,num_fused_shared_experts",
    EXTRA_SHAPE_CASES,
)
def test_topk_sigmoid_extra_shapes(
    dtype,
    n_token,
    n_topk,
    n_expert,
    renormalize,
    with_correction_bias,
    routed_scaling_factor,
    num_fused_shared_experts,
):
    test_topk_sigmoid(
        dtype,
        n_token,
        n_topk,
        n_expert,
        renormalize,
        with_correction_bias,
        routed_scaling_factor,
        num_fused_shared_experts,
    )


# MuseRoutingOptions cases, one tuple per case, inside the overload's range
# (<= 256 experts, top-k <= 8): the decode and prefill row counts (8, 32768) and
# the row counts that leave a partial tile. "scaled" is a multiplier and an
# epsilon; "ep" adds an expert-parallel table (with holes) and padded rows.
ROUTING_OPTION_CASES = [
    (routing, dtype, n_token, n_expert, n_topk, bias)
    for routing in ["scaled", "ep"]
    for n_expert in [256, 128, 96, 33, 255]
    for n_topk in [1, 4, 8]
    for n_token in [1, 7, 8, 9, 17, 31, 33, 32768]
    for dtype in [torch.float32, torch.bfloat16]
    for bias in [False, True]
    if n_topk <= n_expert and (n_token == 32768) <= (n_expert in (256, 128, 96))
] + [("scaled", torch.float16, n_token, 256, 8, True) for n_token in [8, 33]]


@pytest.mark.parametrize(
    "routing,dtype,n_token,n_expert,n_topk,with_correction_bias", ROUTING_OPTION_CASES
)
def test_topk_sigmoid_routing_options(
    routing, dtype, n_token, n_expert, n_topk, with_correction_bias
):
    """The routing options against the fp32 reference: ids in rank order up to
    fp32 ties, weights to one fp32 epsilon."""
    torch.manual_seed(1024)
    gating_output = torch.randn(n_token, n_expert, device=device, dtype=dtype)
    bias = (
        torch.randn(n_expert, dtype=torch.float32, device=device)
        if with_correction_bias
        else None
    )
    options = routing_options(routing, n_expert, n_token)
    check_muse(gating_output, bias, n_topk, 2.5, options)


# ---------------------------------------------------------------------------
# Stored digests: the base op is bit-identical to the original kernels.
#
# The subgroup-per-token rework of the default path changes only how the work
# is parallelized and loaded. The weights and ids must stay bit-for-bit what the
# row-per-thread-group kernels produced, ties and the (sigmoid + bias) - bias
# weight included. The digests below are sha256 over the outputs of those
# original kernels on this grid, produced from main's unchanged
# TopKSigMoid.cpp on CRI (the sigmoid uses the hardware `native::exp`, so
# regenerate them from main's kernel when running on another device).
# ---------------------------------------------------------------------------

DIGEST_DTYPES = {
    "bf16": torch.bfloat16,
    "fp16": torch.float16,
    "fp32": torch.float32,
}
DIGEST_EXPERTS = [
    1, 2, 3, 4, 5, 8, 16, 32, 33, 48, 64, 96, 127, 128, 200, 255, 256, 257, 300, 384, 511, 512,
]  # fmt: skip
DIGESTS = {
    "bf16-E1": "c0c8dcd8bbd0903f1985b986f7f2dd6d75e9eb07564e36d3437904bf1b37ea54",
    "bf16-E2": "0f7f3e4f23c623d5c9996bc9e7bb388a9785df56996839478fd4a800e36d86af",
    "bf16-E3": "1e74589e723d17fcd727f261e0431c9f7144ebb856651c3f42d778e66a8398ea",
    "bf16-E4": "876cffb59d2427417de1af165391b3043d4891c01604fe00aec304d3f03e4a92",
    "bf16-E5": "15d66cb7f1b72ccb1b4eb29288e9bd8bde191f66229aafcb0aae3e5ace3eb8d8",
    "bf16-E8": "dc689fe97869ab2dcf328d93c35f9fc597ab01c968bf3679ca5e2ead163d11a2",
    "bf16-E16": "81bc522c761610b053398165350218fa7cf829807c56e1bea5569a2187bcb810",
    "bf16-E32": "447fcd155e77737ff74cf92a98c5f54b9d94a172021d0832cd8a9c687781d55c",
    "bf16-E33": "18dbfb150f0875e01fe162999b8b6958e317caf1f10876fdca37b732cb42573d",
    "bf16-E48": "7816020fafff8bd1b9caef2ab5572bb0649661c6e74615b7a6f9eebafc3aff87",
    "bf16-E64": "7613955474eabc90a77b1fd1e863de47faf202354ad426a9e531622f5c1fd9c5",
    "bf16-E96": "88b95ce79ff1f918a2904153aae93eef24a9ee691703e531e9f2c77edaeb13bd",
    "bf16-E127": "7a72c0ca5ceba8d6053a9dbdef4c19ea1f91d25fe3420aa13b642cbca1a3c60f",
    "bf16-E128": "8edc6e593562a9d7c21b1a2a1abdc713ab8d76b1180ea75020ae3b2df5a4e9cd",
    "bf16-E200": "42d5dbbf79bdccbc0e30a9acd224a101bf66a75de71b207c2cce1d25c2d1ad23",
    "bf16-E255": "6f4156109b079f5e40a773628435af9ec9ea07c31f9c2b3c1bef446200495545",
    "bf16-E256": "72c8df603302780c85abe203e8f88fcc8bd36df409aaef6be09f1e61571e16de",
    "bf16-E257": "16466c3b7baebb80ef8c2a24194c2008e944384a2f11a32645dac35a9aaf2a86",
    "bf16-E300": "45624a4518572c0098439b99b2559dc77dc419127af8880ab118d77ada174bfa",
    "bf16-E384": "ba0a18a9458308d8fdf563a3ac781260a8d31635e4fb18a67e49bd52ee4d2ef5",
    "bf16-E511": "4c18cc6acd05a686d5c875af6953bd0dab328569a331670acab375836ada832f",
    "bf16-E512": "f7d4bebd4cab981037fc7b31356412478db20a26031ce517ae2730bf35412ebc",
    "fp16-E1": "a87504b729346595657a78f24e522c637de8c423df0a4ed623ca060de993df07",
    "fp16-E2": "520df76741e95e4ab2c0a0cd967bda4b0df746eb94a2da75bda96fa3a148c61d",
    "fp16-E3": "61d41dac29a605f01c45ca07af04ce669b60e48374085d37444659580e8d1176",
    "fp16-E4": "b5f276efeeea48edc2a00236f20b75edd75c5713ff0a369eade61897189afda7",
    "fp16-E5": "eb6f97d1925f01daf315237c94e41170b164b971d3457ea558fb599d3fb1d57b",
    "fp16-E8": "5a88dac51bade6ce3e1962054957d8780aa253e01544000d653a5cbed42f904a",
    "fp16-E16": "c1cdc4baa241563839a210bfca92b53514f0fd0768ae0885c0cf2d491ac62f68",
    "fp16-E32": "636c4e3e3e6002f154bed0a691223b872beea4a23b58f4e1937d27b146a8ee02",
    "fp16-E33": "b706a50d59906377aebc04fffa4561b2a94f72d3874244a5701ddc07b15c3c47",
    "fp16-E48": "3fffa2c0b25783c3a4509ee499167881bf654ad562ba4623ac969a8e1f8b5a47",
    "fp16-E64": "173e81ee20aad20b12f793840ee3e408d62a2cb8a6a0e40fef799928c0e88756",
    "fp16-E96": "2ba2a71a40030ba99ea31e8f59b042d36cf4dbaa752712260a26f50538d0c5cd",
    "fp16-E127": "23f8ad4eb66732319a0e086ef9e9620ec7411f28b11e3ffb4b1bba2235d058eb",
    "fp16-E128": "1169d43bb54c0a732c2dbb013701ccc6b015122fccc6f6e849151fece62bb604",
    "fp16-E200": "69603b86ac4e8b73e43cc1b6215692eed5311e8d2ea0f3d3be0ef9368adf99a6",
    "fp16-E255": "df35cf28e08447acca234147f03253ff045a6c14dd86b1b1c9713c6fde5579cc",
    "fp16-E256": "e02914b7141fe472e4bb9ae9b0add07a7790a58930afc7346f4dafb90653621c",
    "fp16-E257": "22d8d10594ab02daf6b45aabccb785cd0c791f82509a1d5ab32babef506f1c54",
    "fp16-E300": "f44b0aa1fd76aee298544fec5f1d861af6242fbcc451535bf076d6e1c08b671a",
    "fp16-E384": "6d28577f754d77efe45b779770caeacc9d75f9ceb28710c01ed234ebfe81a263",
    "fp16-E511": "8b9ff2415d968487ca252a78276ed71dcf0bf038f935da979346f200b69d8a16",
    "fp16-E512": "96fd2d8d7ceb72170a5368b8ae23394b8471825cedaf3146e0c1714d7ad5d582",
    "fp32-E1": "c451beddc369a65a3aaa106f66767690b7f247d943750d39ab5838d5f1a6aba3",
    "fp32-E2": "cd386e8ffc1b1f1a094291b2c0f58a2fb9e6c82f8ffbf143466e4c2f71326f2b",
    "fp32-E3": "7842aac687cc1d1bbeef9b640bc5a15697eec660b764aac81a9166a807e2d544",
    "fp32-E4": "7de5f98af90f77f3298502f99eaf8d1ed51c6e78c235a4ae7b7b671bb9b252b6",
    "fp32-E5": "bb751cc8edd44a58286733de6f6135073882d6a1a3c081bf840408963e864b93",
    "fp32-E8": "a28a19edcba836d9e1b90075aa327d67e2383a2768c54ad9cbed2425d6fafffb",
    "fp32-E16": "ba80cdf9662f8190a1e336b26c60b90e7dcefb53f07df15c286adbafdc476609",
    "fp32-E32": "23916d5056d1ff3787d73e4719ceec7046a6e8e5e38253ad67167920b4a727c5",
    "fp32-E33": "2a60a42d5cd6dc5159d96bdc5ecf7e7f45f92d23cb178a151f09d234b8cd230b",
    "fp32-E48": "a7d1d609d0e74fe6d21211615660574674fded517369c6f2d66b65dad74e021b",
    "fp32-E64": "10d28148971a16b7c1cdf181f58946029a6be9b7f78ee34fa12124309174b184",
    "fp32-E96": "abf6f9a0db11c10ec9a4f7c33797e01345818f04de4b310a871aee5148765a89",
    "fp32-E127": "45c3a59377ce7ba70ad622f2da4978d2a414ba2cf078fc03718dc9ba950e00af",
    "fp32-E128": "c0584404b0e9dc6c78042438d0ec9aa0ed165a2a0a0a60b9ab1ae378b33a1f06",
    "fp32-E200": "795668a84ad56aad27a353b2c261faa815d9724880fb5bdf6c74d88e4bbdd68f",
    "fp32-E255": "02441eca4193d5b591d4b249cd64e3cc57ca0dae63aa1dbd11be32e9576ed29f",
    "fp32-E256": "0380cf8c48f079b50240d062ea49c13cf0908416eaddbf448b83307e0aa0ca49",
    "fp32-E257": "b9d4df5cc5b10ddebc85fe1755a42649356d2b4035f7e5342dc08fcc6f6ce92d",
    "fp32-E300": "53690f4bf63e7f9335c237861cc7e9112ead6203f00ee7a5404f35238ebf79cd",
    "fp32-E384": "64e5f0a8f687bd6959dffad55f875ec48960e6504b5abc2257d599e2529be094",
    "fp32-E511": "f44a235f7b85891832bb9bdc7675c5dc712b0f907a277ed6f1c5e44c58d7d751",
    "fp32-E512": "d07b38d714148f19365c23ad32ce735a8d0aa7208bcb8ffea2cf2d69a8d72b39",
}


def topk_sigmoid_digest(dtype_name, n_expert):
    """sha256 over weights and ids for every token count, input kind (random,
    exact ties, saturated scores, infinite logits), top-k / shared-expert pair,
    renormalize flag, bias kind and routed scaling factor of the grid."""
    dtype = DIGEST_DTYPES[dtype_name]
    digest = hashlib.sha256()
    for n_token, kind in itertools.product(
        [1, 7, 33, 128, 1000], ["randn", "ties", "saturated", "extreme"]
    ):
        generator = torch.Generator().manual_seed(1000 * n_expert + n_token)
        x = torch.randn(n_token, n_expert, generator=generator)
        if kind == "ties":
            x = torch.round(x * 2) / 2
        elif kind == "saturated":
            x = x * 20
        elif kind == "extreme":
            x = x * 100
            x[::3, ::5] = float("inf")
            x[1::3, ::7] = float("-inf")
        x = x.to(dtype).to(device)
        bias_randn = torch.randn(n_expert, generator=generator)
        biases = {
            "none": None,
            "randn": bias_randn.to(device),
            "ties": (torch.round(bias_randn * 2) / 2).to(device),
        }
        for (n_topk, shared), renormalize, bias_kind, scale in itertools.product(
            [(1, 0), (2, 0), (2, 1), (4, 0), (4, 1), (8, 0), (8, 1), (10, 0), (16, 1)],
            [False, True],
            ["none", "randn", "ties"],
            [1.0, 2.5],
        ):
            if not 1 <= n_topk - shared <= n_expert:
                continue
            weights = torch.full((n_token, n_topk), -7.0, device=device)
            ids = torch.full((n_token, n_topk), -7, dtype=torch.int32, device=device)
            sgl_kernel.topk_sigmoid(
                weights, ids, x, renormalize, biases[bias_kind], scale, shared
            )
            digest.update(weights.cpu().numpy().tobytes())
            digest.update(ids.cpu().numpy().tobytes())
    return digest.hexdigest()


@pytest.mark.parametrize("dtype_name", list(DIGEST_DTYPES))
@pytest.mark.parametrize("n_expert", DIGEST_EXPERTS)
def test_topk_sigmoid_matches_stored_digests(dtype_name, n_expert):
    if device.type != "xpu":
        pytest.skip("the digests are of the SYCL kernels")
    assert (
        topk_sigmoid_digest(dtype_name, n_expert)
        == DIGESTS[f"{dtype_name}-E{n_expert}"]
    )


@pytest.mark.parametrize(
    "routing,dtype,n_expert,view",
    [
        ("default", dtype, n_expert, "bias")
        for dtype in [torch.float32, torch.bfloat16]
        for n_expert in [64, 128, 256, 512]
    ]
    + [
        ("scaled", dtype, n_expert, view)
        for dtype in [torch.float32, torch.bfloat16]
        for n_expert in [64, 128, 256]
        for view in ["bias", "logits", "both"]
    ],
)
def test_topk_sigmoid_unaligned_views(routing, dtype, n_expert, view):
    """A bias or logits view that does not sit on a lane's vector boundary
    leaves the vectorized subgroup kernel for the generic one and gives the
    same result as the aligned tensors (the base op's original kernels assume
    aligned logits, so only its bias is shifted)."""
    torch.manual_seed(5)
    n_token = 37
    logits = torch.randn(n_token, n_expert, device=device, dtype=dtype)
    bias = torch.randn(n_expert, device=device) * 0.05

    def shifted(tensor):
        flat = torch.empty(tensor.numel() + 8, dtype=tensor.dtype, device=device)
        out = flat[1 : 1 + tensor.numel()].view(tensor.shape)
        out.copy_(tensor)
        return out

    options = (
        None if routing == "default" else routing_options(routing, n_expert, n_token)
    )
    want = run_topk_sigmoid(logits, bias, 8, 2.5, options)
    got = run_topk_sigmoid(
        shifted(logits) if view != "bias" else logits,
        shifted(bias) if view != "logits" else bias,
        8,
        2.5,
        options,
    )
    assert torch.equal(got[0], want[0]) and torch.equal(got[1], want[1])


@pytest.mark.parametrize("n_expert", [48, 96, 256])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("n_token", [0, 8, 20])
@pytest.mark.parametrize("num_valid", [None, 0, 1, 5, 11, 20, 1000])
@pytest.mark.parametrize("mapping_kind", [None, "reverse", "holes"])
def test_topk_sigmoid_expert_parallel_padding(
    n_expert, dtype, n_token, num_valid, mapping_kind
):
    """Rows at or after the device-scalar valid count get id -1 and weight 0
    (a count at or past the row count pads nothing, an empty batch is a
    no-op); the expert-parallel table only changes the emitted ids."""
    torch.manual_seed(13)
    topk = 6 if n_expert == 48 else 8
    gating_output = torch.randn(n_token, n_expert, device=device, dtype=dtype)
    bias = torch.randn(n_expert, device=device) * 0.05
    options = sgl_kernel.MuseRoutingOptions(
        **SCALED,
        local_expert_mapping=(
            None if mapping_kind is None else make_mapping(n_expert, mapping_kind)
        ),
        num_valid_tokens=(
            None
            if num_valid is None
            else torch.tensor([num_valid], dtype=torch.int32, device=device)
        ),
    )
    check_muse(gating_output, bias, topk, 2.5, options)


def regime_logits(regime, n_expert, multiplier, generator):
    shape = (16, n_expert)
    noise = torch.rand(shape, generator=generator)
    signs = torch.randint(0, 2, shape, generator=generator).float() * 2 - 1
    if regime.startswith("const"):
        return torch.full(shape, float(regime[len("const") :]))
    return {
        "all_low": -1.0e4 - noise,
        "all_high": 1.0e4 + noise,
        # Below about -88.7 the fp32 exp(-x) overflows and the score is exactly
        # 0; this window is the widest one that stays subnormal.
        "subnormal": (-87.5 - noise) / multiplier,
        "wide": torch.randn(shape, generator=generator) * 300.0,
        "plus_minus_1e4": signs * 1.0e4,
        "plus_minus_88": signs * (88.0 - noise),
        "plus_minus_exp_overflow": signs * (88.73 / multiplier + noise),
        "subnormal_logit": signs * 1.0e-40 * (1.0 + noise),
        "tiny_normal_logit": signs * FP32_MIN_NORMAL * (1.0 + noise),
        "one_hot": torch.where(
            torch.arange(n_expert) == 37, torch.tensor(1.0e4), torch.tensor(-1.0e4)
        ).expand(shape),
    }[regime].contiguous()


@pytest.mark.parametrize(
    "regime",
    ["all_low", "all_high", "subnormal", "wide", "plus_minus_1e4", "plus_minus_88"]
    + ["plus_minus_exp_overflow", "subnormal_logit", "tiny_normal_logit", "one_hot"]
    + [f"const{value}" for value in [-1.0e4, -88.0, -3.0, 0.0, 1.0, 88.0, 1.0e4]],
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("n_expert", [96, 256])
@pytest.mark.parametrize("multiplier", [1.0, 32**-0.5])
@pytest.mark.parametrize("division_eps", [0.0, 1e-15])
@pytest.mark.parametrize("zero_bias", [False, True])
def test_topk_sigmoid_float_regimes(
    regime, dtype, n_expert, multiplier, division_eps, zero_bias
):
    """Scores saturating to 0 or 1, overflowing exp, subnormal scores and
    logits, constant rows and no bias. `all_low` with eps 0 divides 0 by 0, so
    the weights are NaN exactly as in the reference; with eps they are 0. With
    a zero bias, tied keys rank by lowest expert id."""
    generator = torch.Generator().manual_seed(41)
    logits = regime_logits(regime, n_expert, multiplier, generator).to(dtype)
    bias = torch.randn(n_expert, generator=generator) * 0.05
    if zero_bias:
        bias = torch.zeros(n_expert)
    options = sgl_kernel.MuseRoutingOptions(multiplier, division_eps)
    # A 1-ulp difference is a huge relative error among subnormal scores.
    weights, ids, _ = check_muse(
        logits.to(device),
        bias.to(device),
        8,
        1.0,
        options,
        weight_rtol=1e-3 if regime == "subnormal" else FP32_EPS,
    )
    if regime == "all_low" and division_eps == 0.0:
        assert bool(torch.isnan(weights).all())
    if zero_bias and regime.startswith("const"):
        assert torch.equal(ids, torch.arange(8, dtype=torch.int32).expand(16, -1))
    if zero_bias and regime == "one_hot":
        assert bool((ids[:, 0] == 37).all())


@pytest.mark.parametrize("n_expert", [96, 128, 256])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("n_token,bias_scale", [(64, 0.05), (64, 1.0), (32768, 0.05)])
@pytest.mark.parametrize("multiplier", [-(32**-0.5), 0.0, 1.0e-3, 1.0, 4.0])
@pytest.mark.parametrize(
    "routed_scaling_factor,division_eps", [(2.5, 0.0), (0.125, 1e-15), (2.5, 0.5)]
)
def test_topk_sigmoid_multiplier_scale_eps(
    n_expert,
    dtype,
    n_token,
    bias_scale,
    multiplier,
    routed_scaling_factor,
    division_eps,
):
    """A negative multiplier reverses the ranking; small and large ones push the
    scores toward 0.5 and toward saturation; zero makes every score exactly 0.5,
    so the bias alone ranks."""
    generator = torch.Generator().manual_seed(23)
    logits = torch.randn(n_token, n_expert, generator=generator).to(dtype)
    bias = torch.randn(n_expert, generator=generator) * bias_scale
    options = sgl_kernel.MuseRoutingOptions(multiplier, division_eps)
    weights, ids, _ = check_muse(
        logits.to(device), bias.to(device), 8, routed_scaling_factor, options
    )
    if multiplier == 0.0:
        torch.testing.assert_close(
            weights,
            torch.full_like(weights, 0.5 * routed_scaling_factor / (4 + division_eps)),
            rtol=1e-6,
            atol=0,
        )


@pytest.mark.parametrize("n_token", [8, 32768])
@pytest.mark.parametrize(
    "dtype,case",
    [
        (dtype, case)
        for dtype in [torch.float32, torch.bfloat16, torch.float16]
        for case in ["exact_ties", "cutoff_ulps", "random"]
    ]
    + [(torch.float32, "bf16_widened")],
)
def test_topk_sigmoid_repeatability_and_tie_breaking(n_token, dtype, case):
    """Repeat the op, including the decode and prefill row counts.

    Near-tie agreement between different implementations is not determinism.
    Repeated identical input must give bitwise-identical IDs and weights.
    Exact ties additionally obey the kernel's lowest-expert-ID contract;
    `bf16_widened` is the fp32 widening of bf16-rounded logits with no bias,
    where exactly equal keys are common."""
    generator = torch.Generator().manual_seed(617247886)
    logits_cpu = torch.zeros(8, 256, dtype=dtype)
    bias_cpu = torch.zeros(256, dtype=torch.float32)
    if case == "cutoff_ulps":
        # Sigmoid(0)==0.5 exactly. The top8 boundary has FP32-rounded ties
        # and adjacent representable keys; use stable FP32 sorting as oracle.
        bias_cpu[:16] = torch.arange(16, dtype=torch.float32) * 2**-25
    elif case == "random":
        logits_cpu = torch.randn(8, 256, generator=generator).to(dtype)
        bias_cpu = torch.randn(256, generator=generator)
    elif case == "bf16_widened":
        logits_cpu = torch.randn(8, 256, generator=generator).bfloat16().float()
    logits = logits_cpu.repeat(n_token // 8, 1).to(device)
    bias = bias_cpu.to(device)
    valid_count = n_token if n_token == 8 else n_token - 3
    valid = torch.tensor([valid_count], dtype=torch.int32, device=device)
    options = sgl_kernel.MuseRoutingOptions(32**-0.5, 1e-15, num_valid_tokens=valid)
    baseline_ids = baseline_weights = None
    repeats = 100 if n_token == 8 else 20
    for iteration in range(repeats):
        weights, ids = run_topk_sigmoid(logits, bias, 8, 1.0, options)
        torch.xpu.synchronize()
        got_ids, got_weights = ids.cpu(), weights.cpu()
        assert torch.isfinite(
            got_weights
        ).all(), f"iteration {iteration}: unwritten weights"
        assert (
            got_ids[:valid_count] >= 0
        ).all(), f"iteration {iteration}: unwritten ids"
        if baseline_ids is None:
            baseline_ids, baseline_weights = got_ids, got_weights
        else:
            torch.testing.assert_close(
                got_ids,
                baseline_ids,
                rtol=0,
                atol=0,
                msg=f"{case}, M={n_token}, dtype={dtype}, iteration={iteration}: ID drift",
            )
            torch.testing.assert_close(
                got_weights,
                baseline_weights,
                rtol=0,
                atol=0,
                msg=f"{case}, M={n_token}, dtype={dtype}, iteration={iteration}: weight drift",
            )
    if case == "bf16_widened":
        _, ids, keys = check_muse(
            logits, bias, 8, 1.0, sgl_kernel.MuseRoutingOptions(32**-0.5, 1e-15)
        )
        tied = keys.gather(1, ids.long())
        tied = tied[:, 1:] == tied[:, :-1]
        assert bool((~tied | (ids[:, 1:] > ids[:, :-1])).all()), "tie not by lowest id"
        assert int(tied.sum()) > 0, "no tied selection keys to break"
    elif case != "random":
        keys = torch.full((256,), 0.5) + bias_cpu
        expected_ids = torch.argsort(keys, descending=True, stable=True)[:8].int()
        torch.testing.assert_close(
            baseline_ids[:valid_count],
            expected_ids.expand(valid_count, -1),
            rtol=0,
            atol=0,
        )
        torch.testing.assert_close(
            baseline_weights[:valid_count],
            torch.full((valid_count, 8), 0.125),
            rtol=0,
            atol=0,
        )
    if valid_count < n_token:
        assert (baseline_ids[valid_count:] == -1).all()
        assert (baseline_weights[valid_count:] == 0).all()


def test_topk_sigmoid_rejects_bad_arguments():
    """Shape, dtype and device validation of the Muse routing runs before any launch."""
    logits = torch.randn(8, 256, device=device)
    weights = torch.empty(8, 8, device=device)
    ids = torch.empty(8, 8, dtype=torch.int32, device=device)
    bad_calls = [
        (weights, ids, torch.randn(8, 257, device=device), None),
        (weights, ids, logits.t().contiguous().t(), None),
        (weights, ids, logits, torch.randn(256, device=device).half()),
        (weights, ids, logits, torch.randn(255, device=device)),
        (
            torch.empty(8, 9, device=device),
            torch.empty(8, 9, dtype=torch.int32, device=device),
            logits,
            None,
        ),
        (weights.half(), ids, logits, None),
        (weights, ids.long(), logits, None),
        (torch.empty(8, 16, device=device)[:, ::2], ids, logits, None),
        (weights, torch.empty(8, 4, dtype=torch.int32, device=device), logits, None),
    ]
    options = sgl_kernel.MuseRoutingOptions
    for index, (w, i, g, b) in enumerate(bad_calls):
        with pytest.raises(RuntimeError):
            sgl_kernel.topk_sigmoid(w, i, g, True, b, muse_routing=options())
            pytest.fail(f"bad call {index} was accepted")
    int64_mapping = torch.arange(256, device=device)
    short_valid = torch.tensor([8, 8], dtype=torch.int32, device=device)
    for bad in (
        options(local_expert_mapping=int64_mapping),
        options(num_valid_tokens=short_valid),
    ):
        with pytest.raises(RuntimeError):
            sgl_kernel.topk_sigmoid(weights, ids, logits, True, None, muse_routing=bad)


def test_topk_sigmoid_base_op_rejects_muse_arguments():
    """The base op keeps its original schema: the Muse-only arguments are not
    part of it."""
    logits = torch.randn(8, 256, device=device)
    weights = torch.empty(8, 8, dtype=torch.float32, device=device)
    ids = torch.empty(8, 8, dtype=torch.int32, device=device)
    base = torch.ops.sgl_kernel.topk_sigmoid.default
    base(weights, ids, logits, True, None, 1.0, 0)
    with pytest.raises(RuntimeError):
        base(weights, ids, logits, True, None, 1.0, 0, 0.5)
    with pytest.raises(RuntimeError):
        base(weights, ids, logits, True, None, 1.0, 0, 1.0, 1e-20, None, None, True)


def test_topk_sigmoid_wrapper_rejects_shared_experts_with_muse_options():
    logits = torch.randn(8, 256, device=device)
    weights = torch.empty(8, 8, dtype=torch.float32, device=device)
    ids = torch.empty(8, 8, dtype=torch.int32, device=device)
    with pytest.raises(ValueError, match="shared experts"):
        sgl_kernel.topk_sigmoid(
            weights,
            ids,
            logits,
            True,
            None,
            num_fused_shared_experts=1,
            muse_routing=sgl_kernel.MuseRoutingOptions(),
        )


@pytest.mark.parametrize("n_expert,topk", [(257, 8), (256, 9)])
def test_topk_sigmoid_overload_rejects_unsupported_shapes(n_expert, topk):
    """`topk_sigmoid.muse_routing` fails loudly outside its envelope instead of
    falling back to the base kernels."""
    logits = torch.randn(8, n_expert, device=device)
    weights = torch.empty(8, topk, dtype=torch.float32, device=device)
    ids = torch.empty(8, topk, dtype=torch.int32, device=device)
    with pytest.raises(RuntimeError):
        torch.ops.sgl_kernel.topk_sigmoid.muse_routing(
            weights, ids, logits, True, None, 1.0, 1.0, 1e-20, None, None
        )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
