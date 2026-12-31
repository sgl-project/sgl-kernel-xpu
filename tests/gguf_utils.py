"""Shared helpers for the GGUF kernel tests: random raw blocks, the gguf
package's reference dequantization, and an independent NumPy derivation of the
prepared planes (see src/sycl/kernels/gguf/gguf_formats.hpp)."""

import numpy as np
import pytest
import sgl_kernel.gguf as gguf_ops
import torch

# A missing gguf package skips the test modules that import this one.
gguf = pytest.importorskip("gguf")
GGMLQuantizationType, dequantize = gguf.GGMLQuantizationType, gguf.dequantize

FORMATS = ["q8_0", "q4_k", "q5_k", "q6_k"]
BLOCK_BYTES = {"q8_0": 34, "q4_k": 144, "q5_k": 176, "q6_k": 210}
BLOCK_VALUES = {"q8_0": 32, "q4_k": 256, "q5_k": 256, "q6_k": 256}
GGML_TYPE = {
    "q8_0": GGMLQuantizationType.Q8_0,
    "q4_k": GGMLQuantizationType.Q4_K,
    "q5_k": GGMLQuantizationType.Q5_K,
    "q6_k": GGMLQuantizationType.Q6_K,
}
# Byte offsets of the FP16 fields of a block, with their random ranges.
_FP16_FIELDS = {
    "q8_0": [(0, 0.002, 0.02)],
    "q4_k": [(0, 0.002, 0.02), (2, 0.001, 0.01)],
    "q5_k": [(0, 0.002, 0.02), (2, 0.001, 0.01)],
    "q6_k": [(208, 0.002, 0.02)],
}


def op(fmt: str, name: str):
    return getattr(gguf_ops, f"gguf_{fmt}_{name}")


def random_raw(fmt: str, n: int, k: int, seed: int) -> np.ndarray:
    """Random raw GGUF blocks [n, k / block_values * block_bytes] with sane scales."""
    rng = np.random.default_rng(seed)
    blocks = k // BLOCK_VALUES[fmt]
    raw = rng.integers(0, 256, size=(n, blocks, BLOCK_BYTES[fmt]), dtype=np.uint8)
    for offset, low, high in _FP16_FIELDS[fmt]:
        values = rng.uniform(low, high, size=(n, blocks)).astype(np.float16)
        raw[..., offset : offset + 2] = values.view(np.uint8).reshape(n, blocks, 2)
    return raw.reshape(n, -1)


def reference_weight(fmt: str, raw: np.ndarray) -> torch.Tensor:
    """The gguf package's float32 dequantization [n, k]."""
    return torch.from_numpy(dequantize(raw, GGML_TYPE[fmt]).astype(np.float32))


def reference_magnitude(fmt: str, raw: np.ndarray) -> torch.Tensor:
    """|code * scale| + |offset| per value [n, k], for the offset a K-quant
    subtracts from code * scale (the group's minimum for Q4_K/Q5_K, 32 * scale for
    Q6_K; none for Q8_0): the size of the two terms a kernel that applies the
    offset separately adds, which matter when they cancel."""
    n = raw.shape[0]
    blocks = raw.reshape(n, -1, BLOCK_BYTES[fmt])
    if fmt == "q8_0":
        offset = np.zeros((n, blocks.shape[1] * 32))
    elif fmt == "q6_k":
        d = blocks[..., 208:210].copy().view(np.float16).astype(np.float64)
        scale = blocks[..., 192:208].copy().view(np.int8) * d  # per 16 values
        offset = np.repeat(32 * scale, 16, axis=-1).reshape(n, -1)
    else:
        # GGUF's get_scale_min_k4, minimum codes only: groups 0..3 in the low 6
        # bits of header bytes 8..11, groups 4..7 split over bytes 12..15 and 8..11.
        q = blocks[..., 4:16].astype(np.int64)
        m = np.concatenate(
            (q[..., 4:8] & 63, (q[..., 8:12] >> 4) | ((q[..., 4:8] >> 6) << 4)),
            axis=-1,
        )
        dmin = blocks[..., 2:4].copy().view(np.float16).astype(np.float64)
        offset = np.repeat(dmin * m, 32, axis=-1).reshape(n, -1)
    weight = dequantize(raw, GGML_TYPE[fmt]).astype(np.float64)
    return torch.from_numpy(np.abs(weight + offset) + np.abs(offset))


def matmul_error_ratio(
    actual: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    magnitude: torch.Tensor,
    weight_rounded: bool = False,
) -> float:
    """The largest |actual - y| / bound over the elements of actual [m, n], for
    y = x [m, k] @ weight [n, k].T.

    y is computed in fp64 from the inputs the kernel sees (weight is the gguf
    package's dequantization), so the bound is the kernel's own error. A kernel that
    decodes and accumulates in fp32 and rounds once to the output dtype has

        |actual - y| <= u * |y| + 4 * 2^-24 * sqrt(k) * S,
        S = sqrt(sum_k (x[k] * magnitude[n, k])^2)

    - u * |y|: the rounding of the fp32 result to the output dtype, u = 2^-p for
      p significant bits (bf16 8, fp16 11).
    - 4 * 2^-24 * sqrt(k) * S: the fp32 roundings in the decode and the
      accumulation, each at most 2^-24 of a partial sum. They are about
      independent, so their sum grows like sqrt(k) times the size of one term;
      the factor 4 covers the few roundings per value (product, sum, the group's
      scale or minimum) and the spread of the largest of many outputs.

    magnitude (reference_magnitude) is |weight| except where the kernel adds the
    K-quant offset as a separate term: there the partial sums are as large as
    code * scale and the offset, even where the two cancel to a small weight.

    weight_rounded: the kernel decodes each weight to the output dtype before an
    exact multiply (the grouped GEMM's dpas). The decode rounds at most twice per
    value, the scale or offset and the result, each by u of a term at most
    magnitude, so a weight is off by at most 2 * u * magnitude. Summed against
    the random signs of x these errors grow like S, not k * S: the bound adds
    8 * u * S (the factor 4 as above).
    """
    u = {torch.bfloat16: 2.0**-8, torch.float16: 2.0**-11}[actual.dtype]
    x64, w64 = x.double(), weight.double()
    y = x64 @ w64.T
    s = ((x64**2) @ (magnitude.double() ** 2).T).sqrt()
    tol = u * y.abs() + 4 * 2.0**-24 * x.shape[1] ** 0.5 * s
    if weight_rounded:
        tol = tol + 8 * u * s
    err = (actual.double() - y).abs()
    # A row with all terms zero (zero scales and offsets) has S = 0 and y = 0:
    # the output must then be exactly 0.
    if bool((err[tol == 0] > 0).any()):
        return float("inf")
    return (err / tol.clamp_min(torch.finfo(torch.float64).tiny)).max().item()


def assert_matmul_close(
    actual: torch.Tensor,
    x: torch.Tensor,
    fmt: str,
    raw: np.ndarray,
    weight_rounded: bool = False,
):
    """actual [m, n] is x [m, k] times the GGUF weight of raw blocks [n, ..]."""
    ratio = matmul_error_ratio(
        actual,
        x,
        reference_weight(fmt, raw),
        reference_magnitude(fmt, raw),
        weight_rounded,
    )
    assert ratio <= 1, f"max error is {ratio:.2f}x the derived bound ({actual.dtype})"


def _pack_nibbles(codes: np.ndarray) -> np.ndarray:
    return (codes[..., 0::2] | (codes[..., 1::2] << 4)).astype(np.uint8)


def _high_words(bits: np.ndarray, width: int, dtype) -> np.ndarray:
    """[n, blocks, 256] high-bit fields -> [n, blocks, 2 (parity), 8 (group)] words
    whose field i is value 32 * group + 2 * i + parity."""
    n, blocks, _ = bits.shape
    fields = bits.reshape(n, blocks, 8, 16, 2).astype(
        np.uint64
    )  # [.., group, i, parity]
    shifts = (np.arange(16, dtype=np.uint64) * width)[None, None, None, :, None]
    words = (fields << shifts).sum(axis=3)  # [.., group, parity]
    return words.transpose(0, 1, 3, 2).astype(dtype)


def reference_planes(fmt: str, raw: np.ndarray) -> list[np.ndarray]:
    """The prepared planes of raw blocks [n, ...], derived from the GGUF block layout."""
    n = raw.shape[0]
    blocks = raw.reshape(n, -1, BLOCK_BYTES[fmt])
    if fmt == "q8_0":
        weights = blocks[..., 2:].copy().view(np.int8).reshape(n, -1)
        scales = blocks[..., :2].copy().view(np.float16).reshape(n, -1)
        return [weights, scales]
    if fmt in ("q4_k", "q5_k"):
        qs = blocks[..., 16:144] if fmt == "q4_k" else blocks[..., 48:176]
        # group g: low (g even) or high nibbles of the 32 bytes qs[g // 2]
        qs = qs.reshape(n, -1, 4, 32)
        codes = np.stack((qs & 0x0F, qs >> 4), axis=3).reshape(n, -1, 256)
        planes = [
            _pack_nibbles(codes).reshape(n, -1),
            blocks[..., :16].reshape(n, -1).copy(),
        ]
        if fmt == "q5_k":
            qh = blocks[..., 16:48]  # value 32g + i: bit g of qh[i]
            bits = (
                qh[:, :, None, :] >> np.arange(8, dtype=np.uint8)[None, None, :, None]
            ) & 1
            words = _high_words(bits.reshape(n, -1, 256), 1, np.uint16)
            planes.append(words.reshape(n, -1).view(np.uint8))
        return planes
    # q6_k: two 128-value halves; value 32j + l of a half has its low nibble in
    # ql[32 * (j & 1) + l] (shift 4 * (j >> 1)) and high bits in qh[l] (shift 2j).
    ql = blocks[..., :128].reshape(n, -1, 2, 2, 32)  # [half, j & 1, l]
    qh = blocks[..., 128:192].reshape(n, -1, 2, 32)  # [half, l]
    j = np.arange(4)
    low = (
        ql[:, :, :, j & 1, :]
        >> (4 * (j >> 1))[None, None, None, :, None].astype(np.uint8)
    ) & 0x0F
    high = (
        qh[:, :, :, None, :] >> (2 * j)[None, None, None, :, None].astype(np.uint8)
    ) & 0x03
    low = low.reshape(n, -1, 256)
    high = high.reshape(n, -1, 256)
    scales = blocks[..., 192:208].copy().view(np.int8).reshape(n, -1)
    d = blocks[..., 208:210].copy().view(np.float16).reshape(n, -1)
    words = _high_words(high, 2, np.uint32)
    return [
        _pack_nibbles(low).reshape(n, -1),
        scales,
        words.reshape(n, -1).view(np.uint8),
        d,
    ]


def prepare(fmt: str, raw: np.ndarray, device: str = "xpu") -> gguf_ops.PreparedWeight:
    return op(fmt, "prepare")(torch.from_numpy(raw).to(device))


def split_k(plane: torch.Tensor, slices: int) -> torch.Tensor:
    """[N, X] -> split-K slices [S, N, X / S]."""
    n, width = plane.shape
    return plane.view(n, slices, width // slices).transpose(0, 1).contiguous()


def at_byte_offset(plane: torch.Tensor, offset: int) -> torch.Tensor:
    """A tensor like `plane` (same values, shape, dtype) whose base address is
    `offset` bytes past a 64-byte aligned one."""
    nbytes = plane.numel() * plane.element_size()
    flat = torch.zeros(nbytes + 128, dtype=torch.uint8, device=plane.device)
    view = flat[offset : offset + nbytes].view(plane.dtype).view(plane.shape)
    view.copy_(plane)
    return view
