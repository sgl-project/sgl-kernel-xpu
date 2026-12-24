"""Tests for ``fused_store_cache_flashmla`` (DeepSeek-V4 FlashMLA paged K cache store).

The references are pure torch and mirror sglang's
``kernels/jit/csrc/deepseek_v4/store.cuh`` byte for byte:

* V4  (584 B/token): 448 e4m3 + 64 bf16 data, 7 ue8m0 scales (+1 pad byte),
  one scale per 64 values, ``scale = 2^ceil(log2(max(amax, 1e-4) / 448))``.
* V41 (528 B/token): 512 e4m3 data, 16 ue8m0 scales, one per 32 values,
  ``scale = 2^ceil(log2(max(amax / 448, 1e-4)))``
  (sglang ``torch_quant.quantize_k_cache_v41``).
"""

from __future__ import annotations

import sys

import pytest
import torch
from sgl_kernel import fused_store_cache_flashmla
from utils import get_device

DEVICE = get_device()
HEAD_DIM = 512


def _ceil_pow2(x: torch.Tensor) -> torch.Tensor:
    """2 ** ceil(log2(x)) for positive fp32 x, exact at powers of two."""
    bits = x.float().contiguous().view(torch.int32)
    exponent = ((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0).to(torch.int32)
    return (exponent << 23).view(torch.float32)


def _page_bytes(layout: str, page_size: int) -> int:
    data, scale = (576, 8) if layout == "v4" else (512, 16)
    return -(-(page_size * (data + scale)) // data) * data


def _quant_tiles(x: torch.Tensor, tile: int, floor_before_div: bool):
    """[n, d] fp32 -> (e4m3 bytes [n, d], ue8m0 bytes [n, d // tile])."""
    blocks = x.unflatten(-1, (-1, tile))
    amax = blocks.abs().amax(dim=-1)
    scale = (
        _ceil_pow2(amax.clamp_min(1e-4) / 448.0)
        if floor_before_div
        else _ceil_pow2((amax / 448.0).clamp_min(1e-4))
    )
    data = (blocks / scale.unsqueeze(-1)).to(torch.float8_e4m3fn).view(torch.uint8)
    return data.flatten(-2), scale.to(torch.float8_e8m0fnu).view(torch.uint8)


def _reference_store(
    x: torch.Tensor,
    cache: torch.Tensor,
    indices: torch.Tensor,
    page_size: int,
    layout: str,
) -> None:
    x = x.float()
    valid = indices >= 0
    x, idx = x[valid], indices[valid].long()
    page, slot = idx // page_size, idx % page_size
    if layout == "v4":
        data, scale = _quant_tiles(x[:, :448], 64, floor_before_div=True)
        rope = x[:, 448:].to(torch.bfloat16).view(torch.uint8).reshape(-1, 128)
        data = torch.cat([data, rope], dim=-1)
        data_bytes, scale_bytes = 576, 8
    else:
        data, scale = _quant_tiles(x, 32, floor_before_div=False)
        data_bytes, scale_bytes = 512, 16
    cols = torch.arange(data_bytes, device=x.device)
    cache[page.unsqueeze(1), (slot * data_bytes).unsqueeze(1) + cols] = data
    scols = torch.arange(scale.shape[1], device=x.device)
    base = page_size * data_bytes + slot * scale_bytes
    cache[page.unsqueeze(1), base.unsqueeze(1) + scols] = scale


def _make_input(num_tokens: int, dtype: torch.dtype, magnitude: str) -> torch.Tensor:
    x = torch.randn(num_tokens, HEAD_DIM, device=DEVICE, dtype=torch.float32)
    if magnitude == "wide":
        # Per-tile magnitudes spanning ~2^-20 .. 2^12, plus all-zero and tiny tiles,
        # exercise every scale exponent branch including the 1e-4 floor.
        tile_scale = torch.exp2(
            torch.randint(-20, 13, (num_tokens, 16), device=DEVICE).float()
        )
        x = (x.unflatten(-1, (16, 32)) * tile_scale.unsqueeze(-1)).flatten(-2)
        x[:, 32:64] = 0.0
        x[:, 64:96] *= 1e-30
    return x.to(dtype)


@pytest.mark.parametrize("layout", ["v4", "v41"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
# sglang's pages: 256 (SWA, ratio 1), 128 (ratio 2), 64 (C4) and 2 (C128) tokens.
@pytest.mark.parametrize("page_size", [1, 2, 64, 128, 256])
@pytest.mark.parametrize("num_tokens", [1, 7, 129, 2048])
@pytest.mark.parametrize("magnitude", ["normal", "wide"])
@pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64])
def test_store_matches_reference(
    layout, dtype, page_size, num_tokens, magnitude, index_dtype
):
    torch.manual_seed(num_tokens * 7 + page_size)
    num_pages = (num_tokens + page_size - 1) // page_size + 2
    page_bytes = _page_bytes(layout, page_size)
    x = _make_input(num_tokens, dtype, magnitude)
    indices = torch.randperm(num_pages * page_size, device=DEVICE)[:num_tokens].to(
        index_dtype
    )
    indices[4::5] = -1  # skipped slots; a single token still gets stored

    out = torch.full((num_pages, page_bytes), 0xA5, dtype=torch.uint8, device=DEVICE)
    ref = out.clone()
    fused_store_cache_flashmla(x, out, indices, page_size, layout)
    _reference_store(x, ref, indices, page_size, layout)
    torch.xpu.synchronize()

    mismatch = (out != ref).nonzero()
    assert mismatch.numel() == 0, (
        f"{mismatch.shape[0]} mismatching bytes, first at {mismatch[:5].tolist()}: "
        f"got {out[tuple(mismatch[:5].T)].tolist()} expected {ref[tuple(mismatch[:5].T)].tolist()}"
    )


def test_strided_input_and_kvlayout_enum():
    page_size, num_tokens = 64, 33
    wide = torch.randn(num_tokens, 2 * HEAD_DIM, device=DEVICE, dtype=torch.bfloat16)
    x = wide[:, HEAD_DIM:]
    indices = torch.arange(num_tokens, device=DEVICE, dtype=torch.int64)

    class _Layout:  # stands in for sglang's KVLayout str-enum
        value = "V41"

    page_bytes = _page_bytes("v41", page_size)
    out = torch.zeros((1, page_bytes), dtype=torch.uint8, device=DEVICE)
    ref = out.clone()
    fused_store_cache_flashmla(x, out, indices, page_size, _Layout())
    _reference_store(x, ref, indices, page_size, "v41")
    torch.xpu.synchronize()
    assert torch.equal(out, ref)


@pytest.mark.skipif(
    DEVICE.type != "xpu" or torch.xpu.device_count() < 2, reason="needs two XPUs"
)
def test_non_current_device():
    """Tensors on xpu:1 while xpu:0 is current: the store runs on the tensors' device."""
    page_size, num_tokens = 64, 33
    dev = torch.device("xpu", 1)
    assert torch.xpu.current_device() != 1
    x = torch.randn(num_tokens, HEAD_DIM, device=dev, dtype=torch.bfloat16)
    indices = torch.arange(num_tokens, device=dev, dtype=torch.int32)
    out = torch.zeros((1, _page_bytes("v41", page_size)), dtype=torch.uint8, device=dev)
    ref = out.clone()
    fused_store_cache_flashmla(x, out, indices, page_size, "v41")
    _reference_store(x, ref, indices, page_size, "v41")
    torch.xpu.synchronize(dev)
    assert torch.equal(out, ref)
    with pytest.raises(RuntimeError, match="same device"):
        fused_store_cache_flashmla(x, out.to("xpu:0"), indices, page_size, "v41")


@pytest.mark.parametrize("layout", ["v4", "v41"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("misalignment", ["pointer", "row_stride"])
def test_unaligned_input_rows(layout, dtype, misalignment):
    """Rows that are not 16-byte aligned take the scalar-load path."""
    page_size, num_tokens = 64, 37
    torch.manual_seed(3)
    if misalignment == "pointer":
        flat = torch.randn(num_tokens * HEAD_DIM + 1, device=DEVICE).to(dtype)
        x = flat[1:].view(num_tokens, HEAD_DIM)
    else:
        x = torch.randn(num_tokens, HEAD_DIM + 1, device=DEVICE).to(dtype)[:, :HEAD_DIM]
    assert (x.data_ptr() % 16 != 0) or (x.stride(0) * x.element_size() % 16 != 0)
    indices = torch.randperm(2 * page_size, device=DEVICE)[:num_tokens]
    out = torch.zeros(
        (2, _page_bytes(layout, page_size)), dtype=torch.uint8, device=DEVICE
    )
    ref = out.clone()
    fused_store_cache_flashmla(x, out, indices, page_size, layout)
    _reference_store(x, ref, indices, page_size, layout)
    torch.xpu.synchronize()
    assert torch.equal(out, ref)


@pytest.mark.parametrize("layout", ["v4", "v41"])
def test_indices_past_the_cache_are_skipped(layout):
    """A slot beyond the last page is a no-op, like a negative slot."""
    page_size, num_pages = 64, 2
    x = torch.randn(4, HEAD_DIM, device=DEVICE, dtype=torch.bfloat16)
    indices = torch.tensor(
        [3, num_pages * page_size, 70, 1 << 40], device=DEVICE, dtype=torch.int64
    )
    page_bytes = _page_bytes(layout, page_size)
    # Two pages followed by a guard page the kernel must not touch.
    storage = torch.full(
        (num_pages + 1, page_bytes), 0xA5, dtype=torch.uint8, device=DEVICE
    )
    out = storage[:num_pages]
    ref = storage.clone()
    fused_store_cache_flashmla(x, out, indices, page_size, layout)
    valid = indices < num_pages * page_size
    _reference_store(x[valid], ref[:num_pages], indices[valid], page_size, layout)
    torch.xpu.synchronize()
    assert torch.equal(storage, ref)


def test_empty_and_errors():
    page_size = 64
    cache = torch.zeros(
        (1, _page_bytes("v41", page_size)), dtype=torch.uint8, device=DEVICE
    )
    empty = torch.empty((0, HEAD_DIM), device=DEVICE, dtype=torch.bfloat16)
    fused_store_cache_flashmla(
        empty, cache, torch.empty(0, dtype=torch.int32, device=DEVICE), page_size, "v41"
    )
    assert int(cache.sum()) == 0

    x = torch.randn(1, HEAD_DIM, device=DEVICE, dtype=torch.bfloat16)
    idx = torch.zeros(1, dtype=torch.int32, device=DEVICE)
    with pytest.raises(RuntimeError, match="layout"):
        fused_store_cache_flashmla(x, cache, idx, page_size, "v41_fp4")
    with pytest.raises(RuntimeError, match="page stride"):
        fused_store_cache_flashmla(x, cache, idx, page_size, "v4")
    with pytest.raises(RuntimeError, match="power of 2"):
        fused_store_cache_flashmla(x, cache, idx, 48, "v41")

    # A non-contiguous view whose logical rows overlap.
    page_bytes = _page_bytes("v41", page_size)
    storage = torch.zeros(3 * page_bytes, dtype=torch.uint8, device=DEVICE)
    overlapping = storage.as_strided((2, 2 * page_bytes), (page_bytes, 1))
    with pytest.raises(RuntimeError, match="cache must be contiguous"):
        fused_store_cache_flashmla(x, overlapping, idx, page_size, "v41")
    assert int(storage.sum()) == 0


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
