# Copyright 2025 SGLang Team. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================

import functools
from typing import Dict, Tuple

import torch


def get_xpu_stream() -> int:
    return torch.xpu.current_stream().sycl_queue


_cache_buf: Dict[Tuple[str, torch.device], torch.Tensor] = {}


def _get_cache_buf(name: str, bytes: int, device: torch.device) -> torch.Tensor:
    key = (name, device)
    buf = _cache_buf.get(key)
    if buf is None:
        buf = torch.empty(bytes, dtype=torch.uint8, device=device)
        _cache_buf[key] = buf
    return buf


def _to_tensor_scalar_tuple(x):
    if isinstance(x, torch.Tensor):
        return (x, 0)
    else:
        return (None, x)


def get_device_capability() -> Tuple[int, int]:
    device = torch.xpu.current_device()
    major, minor = torch.ops.sgl_kernel.query_device.default(device)
    return major, minor


@functools.lru_cache(maxsize=1)
def is_xe2_arch() -> bool:
    # Xe2(BMG-G21) has compute capability 20
    device = torch.xpu.current_device()
    major, _ = torch.ops.sgl_kernel.query_device.default(device)
    return major == 2


@functools.lru_cache(maxsize=1)
def is_xe3_arch() -> bool:
    # Xe3P(CRI) has compute capability 35
    device = torch.xpu.current_device()
    major, minor = torch.ops.sgl_kernel.query_device.default(device)
    return major == 3 and minor == 5


def ceil_div(x: int, y: int) -> int:
    return (x + y - 1) // y


def ceil_align(x: int, y: int) -> int:
    return ceil_div(x, y) * y


def quantize_per_tensor_fp8(
    tensor: torch.Tensor, fp8_dtype: torch.dtype
) -> Tuple[torch.Tensor, torch.Tensor]:
    tensor = tensor.contiguous()
    quantized = torch.empty_like(tensor, dtype=fp8_dtype)
    # Dynamic mode accumulates the absmax via atomics, so the scale must start at 0.
    dequant_scale = torch.zeros(1, dtype=torch.float32, device=tensor.device)
    torch.ops.sgl_kernel.sgl_per_tensor_quant_fp8.default(
        tensor, quantized, dequant_scale, False
    )
    return quantized, dequant_scale
