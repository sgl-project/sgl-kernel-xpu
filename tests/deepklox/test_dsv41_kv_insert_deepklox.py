"""Tests for ``fused_k_norm_rope_flashmla(layout="v41_new")``: RMSNorm, then
deepklox's ``fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert`` for the GPT-J
RoPE + MXFP8 quant + insert of the interleaved DeepSeek-V4.1 KV record (512 e4m3
bytes, then that token's 16 ue8m0 scales).

The dispatch tests run anywhere sgl_kernel imports (deepklox and rmsnorm are
faked). The end-to-end test needs an Xe3P XPU with deepklox (norm group) and
compares with a torch reference.
"""

import gc
import sys
import types

import pytest
import sgl_kernel.elementwise as ew
import sgl_kernel.moe as moe_mod
import torch
from sgl_kernel import fused_k_norm_rope_flashmla

RECORD = 528  # 512 e4m3 + 16 ue8m0 per token


def _torch_rmsnorm(x, w, eps):
    xf = x.float()
    return (xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps) * w.float()).to(
        x.dtype
    )


def _random_freqs(n, device="cpu", seed=0):
    g = torch.Generator(device=device).manual_seed(seed)
    angles = torch.randn(n, 32, generator=g, device=device)
    return torch.polar(torch.ones_like(angles), angles)


# ---------------------------------------------------------------------------
# Dispatch (no XPU needed)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("freqs_kind", ["complex", "real"])
def test_v41_new_delegates_to_deepklox(monkeypatch, freqs_kind):
    calls = {}

    def fake_insert(*args):
        calls["args"] = args
        return torch.empty(0)

    fake_deepklox = types.ModuleType("deepklox")
    fake_deepklox.fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert = fake_insert
    monkeypatch.setitem(sys.modules, "deepklox", fake_deepklox)
    monkeypatch.setattr(ew, "use_deepklox_api", lambda: True)
    monkeypatch.setattr(
        ew, "rmsnorm", lambda x, w, eps, out: out.copy_(_torch_rmsnorm(x, w, eps))
    )
    monkeypatch.setattr(ew, "_DEEPKLOX_COS_SIN_CACHE", {})

    n, page_size, num_pages = 5, 64, 3
    # kv as a column slice of a wider row (like qkv_a[..., q_lora_rank:]).
    kv = torch.randn(n, 640).to(torch.bfloat16)[:, 128:]
    w = torch.rand(512).to(torch.bfloat16) + 0.5
    freqs = _random_freqs(100)
    freqs_arg = (
        freqs if freqs_kind == "complex" else torch.view_as_real(freqs).flatten(-2)
    )
    pos = torch.tensor([3, 99, 0, 7, 3], dtype=torch.int32)
    locs = torch.tensor([1, -1, 70, 191, 5], dtype=torch.int32)
    cache = torch.zeros(num_pages, page_size * RECORD, dtype=torch.float8_e4m3fn)

    fused_k_norm_rope_flashmla(
        kv, w, freqs_arg, pos, locs, cache, 1e-6, page_size, layout="v41_new"
    )
    first_cos_sin = calls["args"][5]
    fused_k_norm_rope_flashmla(
        kv, w, freqs_arg, pos, locs, cache, 1e-6, page_size, layout="v41_new"
    )

    (
        q,
        kv_arg,
        cache_arg,
        slots,
        positions,
        cos_sin,
        q_pad,
        eps,
        block,
        apply_q_norm,
        kv_mxfp8,
        apply_q_rope,
        is_q_interleaved,
    ) = calls["args"]
    assert q.shape == (n, 0, 512) and q.dtype == torch.bfloat16
    assert kv_arg.is_contiguous()
    assert torch.equal(kv_arg, _torch_rmsnorm(kv, w, 1e-6))
    assert cache_arg.dtype == torch.uint8 and cache_arg.data_ptr() == cache.data_ptr()
    assert cache_arg.shape == (num_pages, page_size * RECORD)
    assert slots.dtype == torch.int64 and torch.equal(slots, locs.long())
    assert positions.dtype == torch.int64 and torch.equal(positions, pos.long())
    # The whole table, converted once: row p holds 32 cosines then 32 sines.
    assert cos_sin is first_cos_sin
    assert torch.equal(cos_sin, torch.cat([freqs.real, freqs.imag], dim=-1))
    assert (q_pad, eps, block) == (0, 1e-6, page_size)
    assert (apply_q_norm, kv_mxfp8, apply_q_rope, is_q_interleaved) == (
        False,
        True,
        False,
        False,
    )


def test_v41_new_requires_deepklox(monkeypatch):
    monkeypatch.setattr(ew, "use_deepklox_api", lambda: False)
    kv = torch.zeros(1, 512, dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="USE_DEEPKLOX"):
        fused_k_norm_rope_flashmla(
            kv,
            kv[0],
            _random_freqs(4),
            torch.zeros(1, dtype=torch.int64),
            torch.zeros(1, dtype=torch.int32),
            torch.zeros(1, 64 * RECORD, dtype=torch.uint8),
            1e-6,
            64,
            layout="v41_new",
        )


def _fake_deepklox_env(monkeypatch):
    """Fake deepklox insert + rmsnorm and an empty cos_sin cache; returns the
    list of recorded insert argument tuples."""
    calls = []

    def fake_insert(*args):
        calls.append(args)
        return torch.empty(0)

    fake_deepklox = types.ModuleType("deepklox")
    fake_deepklox.fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert = fake_insert
    monkeypatch.setitem(sys.modules, "deepklox", fake_deepklox)
    monkeypatch.setattr(ew, "use_deepklox_api", lambda: True)
    monkeypatch.setattr(
        ew, "rmsnorm", lambda x, w, eps, out: out.copy_(_torch_rmsnorm(x, w, eps))
    )
    monkeypatch.setattr(ew, "_DEEPKLOX_COS_SIN_CACHE", {})
    return calls


def _store(kv, freqs, pos, locs, page_size=64, num_pages=4):
    cache = torch.zeros(num_pages, page_size * RECORD, dtype=torch.uint8)
    w = torch.ones(512, dtype=kv.dtype)
    fused_k_norm_rope_flashmla(
        kv, w, freqs, pos, locs, cache, 1e-6, page_size, layout="v41_new"
    )


def test_v41_new_rejects_non_bf16(monkeypatch):
    calls = _fake_deepklox_env(monkeypatch)
    kv = torch.randn(2, 512, dtype=torch.float16)
    pos = torch.zeros(2, dtype=torch.int64)
    with pytest.raises(TypeError, match="bf16"):
        _store(kv, _random_freqs(4), pos, pos.int())
    assert not calls


def test_v41_new_index_lengths(monkeypatch):
    calls = _fake_deepklox_env(monkeypatch)
    n = 3
    kv = torch.randn(n, 512).to(torch.bfloat16)
    freqs = _random_freqs(16)
    # Longer (padded) positions / out_loc: only the first n rows are passed.
    pos = torch.arange(n + 2, dtype=torch.int64)
    locs = torch.arange(n + 4, dtype=torch.int32)
    _store(kv, freqs, pos, locs)
    slots, positions = calls[-1][3], calls[-1][4]
    assert torch.equal(slots, locs[:n].long())
    assert torch.equal(positions, pos[:n])
    # Shorter ones would be read out of bounds.
    with pytest.raises(AssertionError):
        _store(kv, freqs, pos[: n - 1], locs)
    with pytest.raises(AssertionError):
        _store(kv, freqs, pos, locs[: n - 1])


def test_cos_sin_cache_reuse_and_refresh(monkeypatch):
    calls = _fake_deepklox_env(monkeypatch)
    kv = torch.randn(2, 512).to(torch.bfloat16)
    pos = torch.tensor([0, 5])
    freqs = _random_freqs(8)

    def table(f):
        # A fresh view per call, as sglang's XPU wrapper passes.
        _store(kv, torch.view_as_real(f).flatten(-2), pos, pos.int())
        return calls[-1][5]

    first = table(freqs)
    assert table(freqs) is first  # converted once
    assert len(ew._DEEPKLOX_COS_SIN_CACHE) == 1

    # An in-place update of the source table refreshes the converted one.
    new = _random_freqs(8, seed=1)
    freqs.copy_(new)
    refreshed = table(freqs)
    assert refreshed is not first
    assert torch.equal(refreshed, torch.cat([new.real, new.imag], dim=-1))
    assert table(freqs) is refreshed
    assert len(ew._DEEPKLOX_COS_SIN_CACHE) == 1

    # Freeing the source drops its entry.
    del freqs
    gc.collect()
    assert not ew._DEEPKLOX_COS_SIN_CACHE


def test_cos_sin_cache_inference_tensor(monkeypatch):
    """A table created under inference_mode has no version counter; it is
    cached as immutable and still released with its source."""
    calls = _fake_deepklox_env(monkeypatch)
    kv = torch.randn(2, 512).to(torch.bfloat16)
    pos = torch.tensor([0, 5])
    with torch.inference_mode():
        freqs = _random_freqs(8)
    assert freqs.is_inference()

    for _ in range(2):
        _store(kv, torch.view_as_real(freqs).flatten(-2), pos, pos.int())
    assert calls[0][5] is calls[1][5]
    assert torch.equal(calls[0][5], torch.cat([freqs.real, freqs.imag], dim=-1))
    assert len(ew._DEEPKLOX_COS_SIN_CACHE) == 1

    del freqs
    gc.collect()
    assert not ew._DEEPKLOX_COS_SIN_CACHE


def test_cos_sin_first_use_under_capture_raises(monkeypatch):
    calls = _fake_deepklox_env(monkeypatch)
    kv = torch.randn(1, 512).to(torch.bfloat16)
    pos = torch.zeros(1, dtype=torch.int64)
    freqs = _random_freqs(4)
    monkeypatch.setattr(ew, "_stream_capturing", lambda t: True)
    with pytest.raises(RuntimeError, match="before graph capture"):
        _store(kv, freqs, pos, pos.int())
    assert not calls
    # Converted eagerly first, a captured call hits the cache.
    monkeypatch.setattr(ew, "_stream_capturing", lambda t: False)
    _store(kv, freqs, pos, pos.int())
    monkeypatch.setattr(ew, "_stream_capturing", lambda t: True)
    _store(kv, freqs, pos, pos.int())
    assert len(calls) == 2


# ---------------------------------------------------------------------------
# End to end on an Xe3P XPU with deepklox installed.
# ---------------------------------------------------------------------------


def _xe3p_with_deepklox() -> bool:
    if not torch.xpu.is_available():
        return False
    try:
        import deepklox
    except ImportError:
        return False
    return moe_mod.is_xe3_arch() and hasattr(
        deepklox, "fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert"
    )


def _reference_records(kv, w, freqs, pos, eps):
    """norm -> bf16 -> RoPE -> bf16 -> per-32 MXFP8, as [n, 528] bytes."""
    normed = _torch_rmsnorm(kv, w, eps)
    tail = torch.view_as_complex(normed[:, -64:].float().unflatten(-1, (-1, 2)))
    rotated = torch.view_as_real(tail * freqs[pos]).flatten(-2).to(kv.dtype)
    x = torch.cat([normed[:, :-64], rotated], dim=-1).float().view(-1, 16, 32)
    amax = x.abs().amax(-1, keepdim=True).clamp_min(1e-4)
    exp = torch.ceil(torch.log2(amax / 448.0))
    codes = (x / torch.exp2(exp)).clamp(-448, 448).to(torch.float8_e4m3fn)
    scales = (exp.squeeze(-1) + 127).to(torch.uint8)
    return torch.cat([codes.view(torch.uint8).view(-1, 512), scales], dim=-1)


@pytest.mark.skipif(
    not _xe3p_with_deepklox(), reason="needs an Xe3P XPU with deepklox (norm group)"
)
@pytest.mark.parametrize("strided_kv", [False, True])
@pytest.mark.parametrize("n,page_size,num_pages", [(300, 64, 6), (4097, 256, 20)])
def test_v41_new_matches_reference(monkeypatch, n, page_size, num_pages, strided_kv):
    monkeypatch.setattr(ew, "use_deepklox_api", lambda: True)
    dev = "xpu"
    g = torch.Generator(device=dev).manual_seed(n)
    freqs = _random_freqs(1024, dev, seed=1)
    pos = torch.randint(0, 1024, (n,), generator=g, device=dev)
    locs = torch.randperm(num_pages * page_size, generator=g, device=dev)[:n].to(
        torch.int32
    )
    locs[7] = -1  # skipped
    width = 640 if strided_kv else 512
    kv = (torch.randn(n, width, generator=g, device=dev) * 3).to(torch.bfloat16)
    # strided: a column slice of a wider row, like sglang's qkv_a[..., q_lora_rank:].
    kv = kv[:, width - 512 :]
    w = (torch.randn(512, generator=g, device=dev) * 0.3 + 1).to(torch.bfloat16)
    cache = torch.zeros(num_pages, page_size * RECORD, dtype=torch.uint8, device=dev)

    fused_k_norm_rope_flashmla(
        kv, w, freqs, pos, locs, cache, 1e-6, page_size, layout="v41_new"
    )

    valid = locs >= 0
    slots = locs[valid].long()
    records = cache.view(num_pages * page_size, RECORD)
    got = records[slots]
    ref = _reference_records(kv[valid], w, freqs, pos[valid], 1e-6)
    # fp32 RMSNorm summation order may move a value on a rounding boundary by
    # one code (and a block max by one scale step).
    assert (got == ref).float().mean().item() > 0.999
    # Slots without a token keep their zero bytes.
    untouched = torch.ones(num_pages * page_size, dtype=torch.bool, device=dev)
    untouched[slots] = False
    assert int(records[untouched].sum()) == 0


@pytest.mark.skipif(
    not _xe3p_with_deepklox(), reason="needs an Xe3P XPU with deepklox (norm group)"
)
def test_v41_new_cos_sin_first_use_across_streams(monkeypatch):
    """The first call converts the table on stream s1 behind queued work; an
    immediate call on s2 reuses the cached table and must see it finished."""
    monkeypatch.setattr(ew, "use_deepklox_api", lambda: True)
    monkeypatch.setattr(ew, "_DEEPKLOX_COS_SIN_CACHE", {})
    dev = "xpu"
    n, page_size, num_pages = 256, 64, 8
    g = torch.Generator(device=dev).manual_seed(0)
    freqs = _random_freqs(1 << 16, dev, seed=2)
    pos = torch.randint(0, 1 << 16, (n,), generator=g, device=dev)
    locs = torch.randperm(num_pages * page_size, generator=g, device=dev)[:n].to(
        torch.int32
    )
    kv = (torch.randn(n, 512, generator=g, device=dev) * 3).to(torch.bfloat16)
    w = (torch.randn(512, generator=g, device=dev) * 0.3 + 1).to(torch.bfloat16)
    caches = [
        torch.zeros(num_pages, page_size * RECORD, dtype=torch.uint8, device=dev)
        for _ in range(2)
    ]
    big = torch.randn(8192, 8192, device=dev, dtype=torch.bfloat16)
    torch.xpu.synchronize()

    s1, s2 = torch.xpu.Stream(), torch.xpu.Stream()
    with torch.xpu.stream(s1):
        for _ in range(8):
            big = big @ big  # keep s1 busy so the conversion lands late
        fused_k_norm_rope_flashmla(
            kv, w, freqs, pos, locs, caches[0], 1e-6, page_size, layout="v41_new"
        )
    with torch.xpu.stream(s2):
        fused_k_norm_rope_flashmla(
            kv, w, freqs, pos, locs, caches[1], 1e-6, page_size, layout="v41_new"
        )
    torch.xpu.synchronize()

    assert torch.equal(caches[0], caches[1])
    records = caches[1].view(num_pages * page_size, RECORD)[locs.long()]
    ref = _reference_records(kv, w, freqs, pos, 1e-6)
    assert (records == ref).float().mean().item() > 0.999
