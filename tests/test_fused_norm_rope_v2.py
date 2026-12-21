"""V2 fused norm+RoPE+store kernel vs inline torch references.

Covers both head-dim variants of ``compress_norm_rope_store``:
    * Indexer  (head_dim=128): RMSNorm + RoPE + 128-pt WHT + FP8/FP4 -> indexer cache.
  * FlashMLA (head_dim=512): RMSNorm + RoPE -> FlashMLA paged cache.

Like test_fp4_indexer, the test calls the public ``compress_norm_rope_store`` wrapper
once and compares the written cache against an independent inline reference. The wrapper
dispatches to the native kernel op path.

The cache is decoded back to value space (fp8 bytes * scale) before comparison rather
than compared byte-exact: the software fp8 e4m3 cast and the per-warp abs-max reduction
can land one ULP / one scale exponent off the hardware kernel at quantization
boundaries; what matters for model accuracy is that the dequantized values agree.

This also pins the _cast_to_ue8m0 ceil behaviour: a plain exponent truncation leaves
every FlashMLA nope-warp scale one exponent low, which inflates the FlashMLA value-space
error ~17x (mean abs 0.0019 -> 0.033) and trips the threshold below.
"""

from __future__ import annotations

import math
import sys

import pytest
import torch
from dsv4_common import CompressorDecodePlan, CompressorPrefillPlan
from sgl_kernel import compress_norm_rope_store, hadamard_transform
from utils import get_device

ROPE_DIM = 64
PAGE_SIZE = 64
COMPRESS_RATIO = 4
NORM_EPS = 1.0e-6

# FlashMLA slot (576 B): fp8 nope[0:448] + bf16 rope[448:576]; 7 UE8M0 scale bytes.
_MLA_NOPE_BYTES = 448
_MLA_SLOT_BYTES = 576
_MLA_SCALE_BYTES = 7
_MLA_WARPS = 7
# Indexer slot (132 B): fp8 value[0:128] + fp32 scale[128:132].
_IDX_VALUE_BYTES = 128
_IDX_SCALE_BYTES = 4

# Value-space tolerances. The reference applies the same fp8 quantization as the
# kernel, so the only residual on CUDA is the hardware-vs-software fp8 cast; on XPU
# the kernel is the torch fallback and the match is exact. The truncating ue8m0 bug
# pushes the FlashMLA mean rel error past 0.01 and trips the test.
_FP8_E4M3_MAX = 448.0
_MEAN_REL_TOL = 0.005
_MAX_ABS_TOL = 1.0


def precompute_freqs_cis(
    dim,
    seqlen,
    original_seq_len,
    base,
    factor,
    beta_fast,
    beta_slow,
) -> torch.Tensor:

    def find_correction_dim(num_rotations, dim, base, max_seq_len):
        return (
            dim
            * math.log(max_seq_len / (num_rotations * 2 * math.pi))
            / (2 * math.log(base))
        )

    def find_correction_range(low_rot, high_rot, dim, base, max_seq_len):
        low = math.floor(find_correction_dim(low_rot, dim, base, max_seq_len))
        high = math.ceil(find_correction_dim(high_rot, dim, base, max_seq_len))
        return max(low, 0), min(high, dim - 1)

    def linear_ramp_factor(min, max, dim):
        if min == max:
            max += 0.001
        linear_func = (torch.arange(dim, dtype=torch.float32) - min) / (max - min)
        ramp_func = torch.clamp(linear_func, 0, 1)
        return ramp_func

    freqs = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
    if original_seq_len > 0:
        low, high = find_correction_range(
            beta_fast, beta_slow, dim, base, original_seq_len
        )
        smooth = 1 - linear_ramp_factor(low, high, dim // 2)
        freqs = freqs / factor * (1 - smooth) + freqs * smooth

    t = torch.arange(seqlen)
    freqs = torch.outer(t, freqs)
    freqs_cis = torch.polar(torch.ones_like(freqs), freqs)
    return freqs_cis


def _flashmla_page_bytes() -> int:
    return (
        math.ceil((_MLA_SLOT_BYTES + 8) * PAGE_SIZE / _MLA_SLOT_BYTES) * _MLA_SLOT_BYTES
    )


def _page_bytes(head_dim: int) -> int:
    return 132 * PAGE_SIZE if head_dim == 128 else _flashmla_page_bytes()


def _flashmla_bf16_page_bytes() -> int:
    return 512 * 2 * PAGE_SIZE


def _run(
    head_dim: int,
    num_tokens: int,
    preshuffle_size: int = 0,
    use_bf16_store: bool = False,
    use_fp4: bool = False,
):
    """Store FP8 norm+rope output for ``num_tokens`` decode events.

    Returns ``(cache, kv, norm_weight, freqs_cis, positions)`` so the test can build
    an inline reference for the same inputs.
    """
    torch.manual_seed(num_tokens + head_dim)
    device = get_device()
    num_pages = max(1, (num_tokens + PAGE_SIZE - 1) // PAGE_SIZE)

    kv = torch.randn(num_tokens, head_dim, device=device, dtype=torch.bfloat16)
    norm_weight = torch.randn(head_dim, device=device, dtype=torch.bfloat16)
    # Decode events fire when seq_len % compress_ratio == 0, so make every token one.
    seq_lens = (
        torch.arange(1, num_tokens + 1, device=device, dtype=torch.int64)
        * COMPRESS_RATIO
    )
    req_pool_indices = torch.arange(num_tokens, device=device, dtype=torch.int64)
    plan = CompressorDecodePlan.generate_legacy(
        COMPRESS_RATIO, req_pool_indices, seq_lens
    )
    out_loc = torch.arange(num_tokens, device=device, dtype=torch.int32)
    freqs_cis = precompute_freqs_cis(
        ROPE_DIM, int(seq_lens.max().item()) + 1, 0, 10000, 1, 32, 1
    ).to(device)
    page_bytes = _page_bytes(head_dim)
    if head_dim == 128 and use_fp4:
        page_bytes = 68 * PAGE_SIZE
    if use_bf16_store:
        page_bytes = _flashmla_bf16_page_bytes()
    cache = torch.zeros(num_pages, page_bytes, device=device, dtype=torch.uint8)

    freqs_real = torch.view_as_real(freqs_cis).flatten(-2)

    compress_norm_rope_store(
        kv.clone(),
        plan[1],
        norm_weight=norm_weight,
        norm_eps=NORM_EPS,
        freq_cis=freqs_real,
        out_loc=out_loc,
        kvcache=cache,
        is_decode=plan.is_decode,
        compress_ratio=plan.compress_ratio,
        page_size=PAGE_SIZE,
        use_fp4=use_fp4,
        preshuffle_size=preshuffle_size,
        use_bf16_store=use_bf16_store,
    )
    # Decode RoPE position for token i is its seq_len minus the current compress step.
    positions = seq_lens - COMPRESS_RATIO
    return cache, kv, norm_weight, freqs_cis, positions


def _ref_norm_rope(
    kv: torch.Tensor,
    norm_weight: torch.Tensor,
    freqs_cis: torch.Tensor,
    positions: torch.Tensor,
) -> torch.Tensor:
    """Inline RMSNorm + RoPE (last ROPE_DIM dims). Returns float (N, head_dim)."""
    x = kv.float()
    rms = x.pow(2).mean(dim=-1, keepdim=True)
    x = x * torch.rsqrt(rms + NORM_EPS) * norm_weight.float()

    freqs = torch.view_as_real(freqs_cis).flatten(-2)[positions.long()]
    freq_re, freq_im = freqs[:, 0::2], freqs[:, 1::2]

    nope_dim = kv.shape[-1] - ROPE_DIM
    x_rope = x[:, nope_dim:]
    xr, xi = x_rope[:, 0::2], x_rope[:, 1::2]
    rot_re = xr * freq_re - xi * freq_im
    rot_im = xr * freq_im + xi * freq_re
    rotated = torch.stack([rot_re, rot_im], dim=-1).flatten(-2)
    return torch.cat([x[:, :nope_dim], rotated], dim=-1)


def _ue8m0_inv_scale(scale_bytes: torch.Tensor) -> torch.Tensor:
    """Decode UE8M0 exponent bytes to inv_scale = 2^(127 - e)."""
    inv_exp = (254 - scale_bytes.to(torch.int32)).clamp(min=0)
    inv = (inv_exp << 23).to(torch.int32).view(torch.float32)
    return torch.where(scale_bytes >= 254, torch.zeros_like(inv), inv)


def _ref_quant_indexer(x: torch.Tensor) -> torch.Tensor:
    """Per-tensor fp8 quant + dequant of (N, 128), matching the indexer fallback."""
    abs_max = x.abs().amax(dim=-1, keepdim=True)
    scale = abs_max.clamp(min=1e-4) / _FP8_E4M3_MAX  # fp32 scale, stored verbatim
    fp8 = (x / scale).clamp(-_FP8_E4M3_MAX, _FP8_E4M3_MAX).to(torch.float8_e4m3fn)
    return fp8.float() * scale


def _ref_quant_indexer_fp4(x: torch.Tensor) -> torch.Tensor:
    """Per-group fp4(e2m1) quant + dequant of (N, 128), matching kernel path."""
    xg = x.reshape(x.shape[0], 4, 32)
    abs_max = xg.abs().amax(dim=-1)
    scale_raw = abs_max.clamp(min=1e-4) / 6.0
    ue8 = _ceil_ue8m0(scale_raw)
    inv = _ue8m0_inv_scale(ue8).unsqueeze(-1)
    scaled = xg * inv
    ax = scaled.abs().clamp(max=6.0)

    code = torch.zeros_like(ax, dtype=torch.uint8)
    code += (ax > 0.25).to(torch.uint8)
    code += (ax > 0.75).to(torch.uint8)
    code += (ax > 1.25).to(torch.uint8)
    code += (ax > 1.75).to(torch.uint8)
    code += (ax > 2.5).to(torch.uint8)
    code += (ax > 3.5).to(torch.uint8)
    code += (ax > 5.0).to(torch.uint8)
    code = torch.where((scaled < 0) & (code != 0), code | 0x8, code)

    mag = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device=x.device)
    val = mag[(code & 0x7).to(torch.long)]
    sign = torch.where((code & 0x8) != 0, -1.0, 1.0)
    dq = val * sign
    scale = 1.0 / inv.clamp(min=1e-30)
    return (dq * scale).reshape(x.shape[0], -1)


def _ref_quant_flashmla_nope(x_nope: torch.Tensor) -> torch.Tensor:
    """Per-warp (7x64) UE8M0-scaled fp8 quant + dequant of (N, 448) nope region."""
    n = x_nope.shape[0]
    xw = x_nope.reshape(n, _MLA_WARPS, -1)
    abs_max = xw.abs().amax(dim=-1)
    scale_raw = abs_max.clamp(min=1e-4) / _FP8_E4M3_MAX
    ue8m0 = _ceil_ue8m0(scale_raw)
    inv = _ue8m0_inv_scale(ue8m0).unsqueeze(-1)
    fp8 = (
        (xw * inv).clamp(-_FP8_E4M3_MAX, _FP8_E4M3_MAX).to(torch.float8_e4m3fn).float()
    )
    scale = 1.0 / inv.clamp(min=1e-30)
    return (fp8 * scale).reshape(n, -1)


def _ceil_ue8m0(x: torch.Tensor) -> torch.Tensor:
    """Encode positive fp32 as UE8M0, ceiling the biased exponent (matches kernel)."""
    bits = x.float().clamp(min=1e-38).view(torch.int32)
    exp = (bits >> 23) & 0xFF
    mant = bits & 0x7FFFFF
    return (exp + (mant != 0).to(torch.int32)).clamp(max=0xFF).to(torch.uint8)


def _dequant_indexer(cache: torch.Tensor, num_tokens: int) -> torch.Tensor:
    """head_dim=128: dequantize fp8 value bytes with their fp32 scale -> (N, 128)."""
    vals = []
    for tok in range(num_tokens):
        page, off = tok // PAGE_SIZE, tok % PAGE_SIZE
        vbase = off * _IDX_VALUE_BYTES
        sbase = _IDX_VALUE_BYTES * PAGE_SIZE + off * _IDX_SCALE_BYTES
        fp8 = cache[page, vbase : vbase + _IDX_VALUE_BYTES].view(torch.float8_e4m3fn)
        scale = cache[page, sbase : sbase + _IDX_SCALE_BYTES].view(torch.float32)
        vals.append(fp8.float() * scale)
    return torch.stack(vals)


def _dequant_indexer_preshuffle(
    cache: torch.Tensor, num_tokens: int, preshuffle_size: int
) -> torch.Tensor:
    """head_dim=128 preshuffle layout: dequantize fp8 values with fp32 scales."""
    vals = []
    for tok in range(num_tokens):
        page, off = tok // PAGE_SIZE, tok % PAGE_SIZE
        sbase = _IDX_VALUE_BYTES * PAGE_SIZE + off * _IDX_SCALE_BYTES
        packed = torch.empty(_IDX_VALUE_BYTES, device=cache.device, dtype=torch.uint8)
        for d in range(_IDX_VALUE_BYTES):
            token_tile_id = off // preshuffle_size
            token_in_tile = off % preshuffle_size
            col_tile_id = d // preshuffle_size
            col_in_tile = d % preshuffle_size
            value_offset = (
                token_tile_id * (preshuffle_size * _IDX_VALUE_BYTES)
                + col_tile_id * (preshuffle_size * preshuffle_size)
                + token_in_tile * preshuffle_size
                + col_in_tile
            )
            packed[d] = cache[page, value_offset]
        fp8 = packed.view(torch.float8_e4m3fn)
        scale = cache[page, sbase : sbase + _IDX_SCALE_BYTES].view(torch.float32)
        vals.append(fp8.float() * scale)
    return torch.stack(vals)


def _dequant_indexer_fp4(cache: torch.Tensor, num_tokens: int) -> torch.Tensor:
    """head_dim=128 fp4 layout: decode packed e2m1 values with per-group UE8M0 scales."""
    vals = []
    mag = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device=cache.device)
    for tok in range(num_tokens):
        page, off = tok // PAGE_SIZE, tok % PAGE_SIZE
        vbase = off * 64
        sbase = 64 * PAGE_SIZE + off * 4
        packed = cache[page, vbase : vbase + 64]
        lo = packed & 0x0F
        hi = (packed >> 4) & 0x0F
        codes = torch.empty(128, dtype=torch.uint8, device=cache.device)
        codes[0::2] = lo
        codes[1::2] = hi

        scales = cache[page, sbase : sbase + 4]
        inv = _ue8m0_inv_scale(scales)
        scale = 1.0 / inv.clamp(min=1e-30)
        group_scale = scale.repeat_interleave(32)

        val = mag[(codes & 0x7).to(torch.long)]
        sign = torch.where((codes & 0x8) != 0, -1.0, 1.0)
        vals.append(val * sign * group_scale)
    return torch.stack(vals)


def _dequant_flashmla(cache: torch.Tensor, num_tokens: int):
    """head_dim=512: dequantize the fp8 nope region (7 warps x UE8M0) and read rope.

    Returns (nope_values (N, 448), rope_values (N, 64) float from stored bf16).
    """
    nope, rope = [], []
    for tok in range(num_tokens):
        page, off = tok // PAGE_SIZE, tok % PAGE_SIZE
        vbase = off * _MLA_SLOT_BYTES
        sbase = _MLA_SLOT_BYTES * PAGE_SIZE + off * 8
        fp8 = (
            cache[page, vbase : vbase + _MLA_NOPE_BYTES]
            .view(torch.float8_e4m3fn)
            .float()
        )
        inv = _ue8m0_inv_scale(cache[page, sbase : sbase + _MLA_SCALE_BYTES])
        scale = 1.0 / inv.clamp(min=1e-30)
        nope.append((fp8.view(_MLA_WARPS, -1) * scale.view(_MLA_WARPS, 1)).reshape(-1))
        rope_bytes = cache[page, vbase + _MLA_NOPE_BYTES : vbase + _MLA_SLOT_BYTES]
        rope.append(rope_bytes.view(torch.bfloat16).float())
    return torch.stack(nope), torch.stack(rope)


def _dequant_flashmla_bf16store(cache: torch.Tensor, num_tokens: int) -> torch.Tensor:
    """head_dim=512 bf16-store layout: read full bf16 vector from slot."""
    vals = []
    slot_bytes = 512 * 2
    for tok in range(num_tokens):
        page, off = tok // PAGE_SIZE, tok % PAGE_SIZE
        vbase = off * slot_bytes
        vals.append(
            cache[page, vbase : vbase + slot_bytes].view(torch.bfloat16).float()
        )
    return torch.stack(vals)


def _assert_value_close(ref: torch.Tensor, got: torch.Tensor, label: str) -> None:
    err = (ref - got).abs()
    rel = err / ref.abs().clamp(min=1e-6)
    mean_rel = rel.mean().item()
    max_abs = err.max().item()
    assert mean_rel <= _MEAN_REL_TOL and max_abs <= _MAX_ABS_TOL, (
        f"{label}: cache value mismatch vs reference "
        f"(mean_rel={mean_rel:.4g} > {_MEAN_REL_TOL} or max_abs={max_abs:.4g} > {_MAX_ABS_TOL})"
    )


@pytest.mark.parametrize("num_tokens", [1, 16, 96])
@pytest.mark.parametrize("use_fp4", [False, True])
def test_indexer_matches_ref(num_tokens: int, use_fp4: bool) -> None:
    """head_dim=128 indexer FP8/FP4: cache dequantizes to inline norm+rope+WHT reference.

    The reference applies the same per-tensor fp8 quantization, so only the
    hardware-vs-software fp8 cast remains on CUDA (exact on XPU).
    """
    cache, kv, norm_weight, freqs_cis, positions = _run(
        128, num_tokens, use_fp4=use_fp4
    )
    ref = hadamard_transform(
        _ref_norm_rope(kv, norm_weight, freqs_cis, positions), scale=128**-0.5
    )
    if use_fp4:
        ref = _ref_quant_indexer_fp4(ref)
        got = _dequant_indexer_fp4(cache, num_tokens)
        _assert_value_close(ref, got, "indexer fp4")
    else:
        ref = _ref_quant_indexer(ref)
        got = _dequant_indexer(cache, num_tokens)
        _assert_value_close(ref, got, "indexer fp8")


@pytest.mark.parametrize("num_tokens", [1, 16, 96])
def test_flashmla_fp8_matches_ref(num_tokens: int) -> None:
    """head_dim=512 FlashMLA FP8: nope values and bf16 rope match the inline reference.

    The reference applies the same per-warp UE8M0 fp8 quantization to the nope region,
    so only the hardware-vs-software fp8 cast remains on CUDA (exact on XPU). The rope
    region is bf16 with no quantization, so it must match bit-exactly.
    """
    cache, kv, norm_weight, freqs_cis, positions = _run(512, num_tokens)
    ref = _ref_norm_rope(kv, norm_weight, freqs_cis, positions)
    ref_nope = _ref_quant_flashmla_nope(ref[:, :_MLA_NOPE_BYTES])
    ref_rope = ref[:, _MLA_NOPE_BYTES:].to(torch.bfloat16).float()
    got_nope, got_rope = _dequant_flashmla(cache, num_tokens)
    torch.testing.assert_close(got_rope, ref_rope, atol=0, rtol=0)
    _assert_value_close(ref_nope, got_nope, "flashmla nope")


@pytest.mark.parametrize("num_tokens", [1, 16, 96])
def test_indexer_fp8_preshuffle_matches_ref(num_tokens: int) -> None:
    """head_dim=128 preshuffle layout dequantizes to the same value-space reference."""
    preshuffle_size = 16
    cache, kv, norm_weight, freqs_cis, positions = _run(
        128, num_tokens, preshuffle_size=preshuffle_size
    )
    ref = hadamard_transform(
        _ref_norm_rope(kv, norm_weight, freqs_cis, positions), scale=128**-0.5
    )
    ref = _ref_quant_indexer(ref)
    got = _dequant_indexer_preshuffle(cache, num_tokens, preshuffle_size)
    _assert_value_close(ref, got, "indexer preshuffle")


@pytest.mark.parametrize("num_tokens", [1, 16, 96])
def test_flashmla_bf16store_matches_ref(num_tokens: int) -> None:
    """head_dim=512 bf16-store layout writes full bf16 norm+rope vector."""
    cache, kv, norm_weight, freqs_cis, positions = _run(
        512, num_tokens, use_bf16_store=True
    )
    ref = (
        _ref_norm_rope(kv, norm_weight, freqs_cis, positions).to(torch.bfloat16).float()
    )
    got = _dequant_flashmla_bf16store(cache, num_tokens)
    torch.testing.assert_close(got, ref, atol=0, rtol=0)


@pytest.mark.parametrize("use_fp4", [False, True])
def test_indexer_unaligned_views_match_ref(use_fp4: bool) -> None:
    """Contiguous views with storage_offset=1 on input, weight, and cache must stay alignment-safe."""
    num_tokens = 16
    head_dim = 128
    torch.manual_seed(123 + int(use_fp4))
    device = get_device()
    num_pages = max(1, (num_tokens + PAGE_SIZE - 1) // PAGE_SIZE)

    kv_buf = torch.randn(num_tokens * head_dim + 1, device=device, dtype=torch.bfloat16)
    kv = kv_buf[1:].view(num_tokens, head_dim)
    w_buf = torch.randn(head_dim + 1, device=device, dtype=torch.bfloat16)
    norm_weight = w_buf[1:]

    seq_lens = (
        torch.arange(1, num_tokens + 1, device=device, dtype=torch.int64)
        * COMPRESS_RATIO
    )
    req_pool_indices = torch.arange(num_tokens, device=device, dtype=torch.int64)
    plan = CompressorDecodePlan.generate_legacy(
        COMPRESS_RATIO, req_pool_indices, seq_lens
    )
    out_loc = torch.arange(num_tokens, device=device, dtype=torch.int32)
    freqs_cis = precompute_freqs_cis(
        ROPE_DIM, int(seq_lens.max().item()) + 1, 0, 10000, 1, 32, 1
    ).to(device)
    freqs_real = torch.view_as_real(freqs_cis).flatten(-2)

    page_bytes = (68 if use_fp4 else 132) * PAGE_SIZE
    cache_buf = torch.zeros(
        num_pages * page_bytes + 1, device=device, dtype=torch.uint8
    )
    cache = cache_buf[1:].view(num_pages, page_bytes)

    compress_norm_rope_store(
        kv,
        plan[1],
        norm_weight=norm_weight,
        norm_eps=NORM_EPS,
        freq_cis=freqs_real,
        out_loc=out_loc,
        kvcache=cache,
        is_decode=True,
        compress_ratio=COMPRESS_RATIO,
        page_size=PAGE_SIZE,
        use_fp4=use_fp4,
    )

    positions = seq_lens - COMPRESS_RATIO
    ref = hadamard_transform(
        _ref_norm_rope(kv, norm_weight, freqs_cis, positions), scale=128**-0.5
    )
    if use_fp4:
        _assert_value_close(
            _ref_quant_indexer_fp4(ref),
            _dequant_indexer_fp4(cache, num_tokens),
            "indexer fp4 unaligned",
        )
    else:
        _assert_value_close(
            _ref_quant_indexer(ref),
            _dequant_indexer(cache.clone(), num_tokens),
            "indexer fp8 unaligned",
        )


def _run_prefill(
    head_dim: int,
    num_tokens: int,
    preshuffle_size: int = 0,
    use_bf16_store: bool = False,
    use_fp4: bool = False,
):
    """Store norm+rope output for ``num_tokens`` prefill compress events (is_decode=False)."""
    torch.manual_seed(1000 + num_tokens + head_dim)
    device = get_device()
    total_extend = num_tokens * COMPRESS_RATIO
    num_pages = max(1, (num_tokens + PAGE_SIZE - 1) // PAGE_SIZE)

    seq_lens = torch.tensor([total_extend], dtype=torch.int64)
    extend_lens = torch.tensor([total_extend], dtype=torch.int64)
    req_pool_indices = torch.tensor([0], device=device, dtype=torch.int64)
    plan = CompressorPrefillPlan.generate_legacy(
        COMPRESS_RATIO,
        req_pool_indices,
        seq_lens,
        extend_lens,
        total_extend,
        torch.device(device),
    )
    kv = torch.randn(
        plan.plan_c.shape[0], head_dim, device=device, dtype=torch.bfloat16
    )
    norm_weight = torch.randn(head_dim, device=device, dtype=torch.bfloat16)
    # In prefill mode, out_loc is indexed by plan.ragged_id (up to total_extend - 1).
    out_loc = (
        torch.arange(total_extend, device=device, dtype=torch.int32) // COMPRESS_RATIO
    )
    freqs_cis = precompute_freqs_cis(ROPE_DIM, total_extend + 1, 0, 10000, 1, 32, 1).to(
        device
    )
    freqs_real = torch.view_as_real(freqs_cis).flatten(-2)
    if use_fp4:
        page_bytes = 68 * PAGE_SIZE
    elif use_bf16_store:
        page_bytes = _flashmla_bf16_page_bytes()
    else:
        page_bytes = _page_bytes(head_dim)
    cache = torch.zeros(num_pages, page_bytes, device=device, dtype=torch.uint8)

    compress_norm_rope_store(
        kv,
        plan.plan_c,
        norm_weight=norm_weight,
        norm_eps=NORM_EPS,
        freq_cis=freqs_real,
        out_loc=out_loc,
        kvcache=cache,
        is_decode=False,
        compress_ratio=COMPRESS_RATIO,
        page_size=PAGE_SIZE,
        use_fp4=use_fp4,
        preshuffle_size=preshuffle_size,
        use_bf16_store=use_bf16_store,
    )
    positions = (
        torch.arange(num_tokens, device=device, dtype=torch.int64) * COMPRESS_RATIO
    )
    return cache, kv[:num_tokens], norm_weight, freqs_cis, positions


@pytest.mark.parametrize("num_tokens", [1, 16, 96])
@pytest.mark.parametrize(
    "head_dim,use_fp4,preshuffle_size,use_bf16_store",
    [
        (128, False, 0, False),
        (128, True, 0, False),
        (128, False, 16, False),
        (512, False, 0, False),
        (512, False, 0, True),
    ],
)
def test_prefill_matches_ref(
    num_tokens: int,
    head_dim: int,
    use_fp4: bool,
    preshuffle_size: int,
    use_bf16_store: bool,
) -> None:
    """Prefill path (is_decode=False) matches inline references across all store layouts."""
    cache, kv, norm_weight, freqs_cis, positions = _run_prefill(
        head_dim,
        num_tokens,
        preshuffle_size=preshuffle_size,
        use_bf16_store=use_bf16_store,
        use_fp4=use_fp4,
    )
    ref = _ref_norm_rope(kv, norm_weight, freqs_cis, positions)
    if head_dim == 128:
        ref = hadamard_transform(ref, scale=128**-0.5)
        if use_fp4:
            _assert_value_close(
                _ref_quant_indexer_fp4(ref),
                _dequant_indexer_fp4(cache, num_tokens),
                "prefill indexer fp4",
            )
        elif preshuffle_size > 0:
            _assert_value_close(
                _ref_quant_indexer(ref),
                _dequant_indexer_preshuffle(cache, num_tokens, preshuffle_size),
                "prefill indexer preshuffle",
            )
        else:
            _assert_value_close(
                _ref_quant_indexer(ref),
                _dequant_indexer(cache, num_tokens),
                "prefill indexer fp8",
            )
    elif use_bf16_store:
        torch.testing.assert_close(
            _dequant_flashmla_bf16store(cache, num_tokens),
            ref.to(torch.bfloat16).float(),
            atol=0,
            rtol=0,
        )
    else:
        got_nope, got_rope = _dequant_flashmla(cache, num_tokens)
        torch.testing.assert_close(
            got_rope,
            ref[:, _MLA_NOPE_BYTES:].to(torch.bfloat16).float(),
            atol=0,
            rtol=0,
        )
        _assert_value_close(
            _ref_quant_flashmla_nope(ref[:, :_MLA_NOPE_BYTES]),
            got_nope,
            "prefill flashmla nope",
        )


@pytest.mark.parametrize("head_dim", [128, 512])
def test_prefill_undersized_out_loc_does_not_crash(head_dim: int) -> None:
    """Device-side bounds guard skips out-of-range ragged_id rows while writing in-bounds rows."""
    torch.manual_seed(77 + head_dim)
    num_tokens = 16
    total_extend = num_tokens * COMPRESS_RATIO
    device = get_device()
    plan = CompressorPrefillPlan.generate_legacy(
        COMPRESS_RATIO,
        torch.tensor([0], device=device, dtype=torch.int64),
        torch.tensor([total_extend], dtype=torch.int64),
        torch.tensor([total_extend], dtype=torch.int64),
        total_extend,
        torch.device(device),
    )
    kv = torch.randn(
        plan.plan_c.shape[0], head_dim, device=device, dtype=torch.bfloat16
    )
    norm_weight = torch.randn(head_dim, device=device, dtype=torch.bfloat16)
    # Intentionally undersized: ragged_id reaches total_extend - 1, out_loc has only num_tokens entries.
    # Valid ragged_id < num_tokens map to slots 0..(num_tokens // COMPRESS_RATIO - 1); remaining slots stay zero.
    out_loc = (
        torch.arange(num_tokens, device=device, dtype=torch.int32) // COMPRESS_RATIO
    )
    freqs_real = torch.ones(
        total_extend + 1, ROPE_DIM, device=device, dtype=torch.float32
    )
    cache = torch.zeros(1, _page_bytes(head_dim), device=device, dtype=torch.uint8)

    compress_norm_rope_store(
        kv,
        plan.plan_c,
        norm_weight=norm_weight,
        norm_eps=NORM_EPS,
        freq_cis=freqs_real,
        out_loc=out_loc,
        kvcache=cache,
        is_decode=False,
        compress_ratio=COMPRESS_RATIO,
        page_size=PAGE_SIZE,
        use_fp4=False,
    )
    torch.xpu.synchronize()
    in_bounds_slots = num_tokens // COMPRESS_RATIO
    slot_bytes = _IDX_VALUE_BYTES if head_dim == 128 else _MLA_SLOT_BYTES
    scale_stride = _IDX_SCALE_BYTES if head_dim == 128 else 8
    scale_base = PAGE_SIZE * slot_bytes
    for s in range(in_bounds_slots):
        assert cache[0, s * slot_bytes : (s + 1) * slot_bytes].any()
        assert cache[
            0, scale_base + s * scale_stride : scale_base + (s + 1) * scale_stride
        ].any()
    for s in range(in_bounds_slots, num_tokens):
        assert not cache[0, s * slot_bytes : (s + 1) * slot_bytes].any()
        assert not cache[
            0, scale_base + s * scale_stride : scale_base + (s + 1) * scale_stride
        ].any()


def test_decode_skips_out_of_range_position() -> None:
    """In-kernel max_pos guard writes in-bounds position rows and leaves out-of-range rows untouched."""
    torch.manual_seed(99)
    num_tokens = 8
    device = get_device()
    kv = torch.randn(num_tokens, 512, device=device, dtype=torch.bfloat16)
    norm_weight = torch.randn(512, device=device, dtype=torch.bfloat16)
    # Positions are [0, 4, 8, 12, 16, 20, 24, 28]; freq_cis has only 10 rows -> slots 0, 1, 2 valid, 3..7 skipped.
    seq_lens = (
        torch.arange(1, num_tokens + 1, device=device, dtype=torch.int64)
        * COMPRESS_RATIO
    )
    plan = CompressorDecodePlan.generate_legacy(
        COMPRESS_RATIO,
        torch.arange(num_tokens, device=device, dtype=torch.int64),
        seq_lens,
    )
    out_loc = torch.arange(num_tokens, device=device, dtype=torch.int32)
    freqs_real = torch.ones(10, ROPE_DIM, device=device, dtype=torch.float32)
    cache = torch.zeros(1, _page_bytes(512), device=device, dtype=torch.uint8)

    compress_norm_rope_store(
        kv,
        plan[1],
        norm_weight=norm_weight,
        norm_eps=NORM_EPS,
        freq_cis=freqs_real,
        out_loc=out_loc,
        kvcache=cache,
        is_decode=True,
        compress_ratio=COMPRESS_RATIO,
        page_size=PAGE_SIZE,
        use_fp4=False,
    )
    torch.xpu.synchronize()
    valid_slots = 3  # positions 0, 4, 8 < 10
    scale_base = PAGE_SIZE * _MLA_SLOT_BYTES
    for s in range(valid_slots):
        assert cache[0, s * _MLA_SLOT_BYTES : (s + 1) * _MLA_SLOT_BYTES].any()
        assert cache[0, scale_base + s * 8 : scale_base + (s + 1) * 8].any()
    for s in range(valid_slots, num_tokens):
        assert not cache[0, s * _MLA_SLOT_BYTES : (s + 1) * _MLA_SLOT_BYTES].any()
        assert not cache[0, scale_base + s * 8 : scale_base + (s + 1) * 8].any()


def test_decode_rejects_undersized_out_loc() -> None:
    """Decode mode validates out_loc.size(0) >= num_tokens on host."""
    num_tokens = 8
    device = get_device()
    kv = torch.randn(num_tokens, 512, device=device, dtype=torch.bfloat16)
    norm_weight = torch.randn(512, device=device, dtype=torch.bfloat16)
    seq_lens = (
        torch.arange(1, num_tokens + 1, device=device, dtype=torch.int64)
        * COMPRESS_RATIO
    )
    plan = CompressorDecodePlan.generate_legacy(
        COMPRESS_RATIO,
        torch.arange(num_tokens, device=device, dtype=torch.int64),
        seq_lens,
    )
    out_loc = torch.arange(num_tokens - 1, device=device, dtype=torch.int32)
    freqs_real = torch.zeros(
        num_tokens * COMPRESS_RATIO + 1, ROPE_DIM, device=device, dtype=torch.float32
    )
    cache = torch.zeros(1, _page_bytes(512), device=device, dtype=torch.uint8)

    with pytest.raises(RuntimeError, match="out_loc size must be >= num_tokens"):
        compress_norm_rope_store(
            kv,
            plan[1],
            norm_weight=norm_weight,
            norm_eps=NORM_EPS,
            freq_cis=freqs_real,
            out_loc=out_loc,
            kvcache=cache,
            is_decode=True,
            compress_ratio=COMPRESS_RATIO,
            page_size=PAGE_SIZE,
            use_fp4=False,
        )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
