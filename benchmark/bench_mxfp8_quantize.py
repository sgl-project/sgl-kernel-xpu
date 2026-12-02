"""MXFP8 activation quant on XPU: SYCL v2 (sgl_per_token_group_quant_8bit) vs the Triton mxfp8_quantize."""

import torch
from sgl_kernel import sgl_per_token_group_quant_8bit
from sgl_kernel.mxfp8_act_quant import mxfp8_quantize


def sycl(x):
    fp8 = torch.finfo(torch.float8_e4m3fn)
    q = torch.empty(x.shape, dtype=torch.float8_e4m3fn, device=x.device)
    s = torch.empty(
        x.shape[0], x.shape[1] // 32, dtype=torch.float8_e8m0fnu, device=x.device
    )
    sgl_per_token_group_quant_8bit(
        input=x,
        output_q=q,
        output_s=s,
        group_size=32,
        eps=1e-10,
        fp8_min=fp8.min,
        fp8_max=fp8.max,
        scale_ue8m0=True,
        enable_v2=True,
    )
    return q, s


def t(f, n=50):
    for _ in range(5):
        f()
    torch.xpu.synchronize()
    a = torch.xpu.Event(enable_timing=True)
    b = torch.xpu.Event(enable_timing=True)
    a.record()
    for _ in range(n):
        f()
    b.record()
    torch.xpu.synchronize()
    return a.elapsed_time(b) / n * 1000


# CP4 prefill rows per card (8192) and DSpark verify rows (20 requests x 6 tokens).
for m in (8192, 2048, 120, 20):
    for k in (1280, 5120, 8192):
        x = torch.randn(m, k, device="xpu").bfloat16()
        a, b = t(lambda: sycl(x)), t(lambda: mxfp8_quantize(x))
        gbs = (m * k * 3 + m * k // 32) / (b * 1e-6) / 1e9
        print(
            f"M={m:5d} K={k:5d}: sycl {a:7.1f} us | triton {b:7.1f} us ({gbs:5.0f} GB/s) | {'triton' if b < a else 'sycl'} faster"
        )
