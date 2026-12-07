"""Decode-sized (M in {1,2,4,8,16,32,64}) device time of
``_mxfp4_w4a4_row_layout`` in isolation, before vs after wiring in
``mxfp4_moe_small_permutation_with_expert``, on GPT-OSS-20b/120b's real MoE
shapes (32 / 128 experts, topk 4).

"Before" is the general torch scatter/cumsum/argsort/searchsorted chain,
forced here via a monkeypatch of ``mxfp4_moe_small_permutation_supported``
(that chain is still what every caller falls back to above the kernel's
shape limit -- this flag is the only thing that changed). "After" is the
new default: one Triton launch via ``mxfp4_moe_small_permutation_with_expert``.

Run: python benchmark/bench_mxfp4_w4a4_row_layout_wiring.py
"""

import sgl_kernel.moe as moe_mod  # noqa: F401 -- registers torch.ops.sgl_kernel
import torch
from sgl_kernel.moe import _MXFP4_W4A4_ROW_ALIGNMENT, _mxfp4_w4a4_row_layout
from triton.testing import do_bench

GPTOSS_20B = dict(num_experts=32, topk=4, name="20b")
GPTOSS_120B = dict(num_experts=128, topk=4, name="120b")
PROFILES = [GPTOSS_20B, GPTOSS_120B]
DECODE_TOKENS = [1, 2, 4, 8, 16, 32, 64]
QUANTILES = [0.5, 0.2, 0.8]


def measure(fn):
    return do_bench(fn, quantiles=QUANTILES, warmup=25, rep=100)


def fmt(times):
    median, p20, p80 = (t * 1e3 for t in times)
    return f"{median:7.2f} us [{p20:6.2f}, {p80:6.2f}]"


def make_routing(tokens, num_experts, topk, seed):
    g = torch.Generator().manual_seed(seed)
    logits = torch.randn(tokens, num_experts, generator=g)
    return logits.topk(topk, dim=-1).indices.to(torch.int64).to("xpu")


def main():
    torch.manual_seed(0)
    print(
        f"{'shape':<6} {'M':>3} {'pairs':>5}  {'general (before)':>24}  {'small-perm (after)':>24}  speedup"
    )
    for profile in PROFILES:
        num_experts, topk = profile["num_experts"], profile["topk"]
        for tokens in DECODE_TOKENS:
            ids = make_routing(tokens, num_experts, topk, seed=tokens)

            fast = _mxfp4_w4a4_row_layout(ids, num_experts, _MXFP4_W4A4_ROW_ALIGNMENT)

            original = moe_mod.mxfp4_moe_small_permutation_supported
            moe_mod.mxfp4_moe_small_permutation_supported = lambda *a, **kw: False
            try:
                general = _mxfp4_w4a4_row_layout(
                    ids, num_experts, _MXFP4_W4A4_ROW_ALIGNMENT
                )
                general_t = measure(
                    lambda: _mxfp4_w4a4_row_layout(
                        ids, num_experts, _MXFP4_W4A4_ROW_ALIGNMENT
                    )
                )
            finally:
                moe_mod.mxfp4_moe_small_permutation_supported = original

            fast_t = measure(
                lambda: _mxfp4_w4a4_row_layout(
                    ids, num_experts, _MXFP4_W4A4_ROW_ALIGNMENT
                )
            )

            # padded_counts, perm_src, scale_map, row_expert, total_rows, expanded_to_permuted
            for a, b in zip(fast, general):
                if torch.is_tensor(a):
                    assert torch.equal(a, b)
                else:
                    assert a == b

            print(
                f"{profile['name']:<6} {tokens:>3} {tokens * topk:>5}  "
                f"{fmt(general_t):>24}  {fmt(fast_t):>24}  "
                f"{general_t[0] / fast_t[0]:.1f}x"
            )


if __name__ == "__main__":
    main()
