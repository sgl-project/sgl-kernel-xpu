"""Collective communication entry points for XPU.

``reduce_scatter`` goes to DeepSymm's ``push_reduce_scatter`` (copy-engine
pushes into a symmetric workspace, synchronized on the device) only after a
framework turns it on with ``set_push_reduce_scatter``; off by default, and
everything else uses PyTorch XCCL (``torch.distributed.reduce_scatter_tensor``).
oneCCL's large-message reduce-scatter waits on the host for all earlier queued
work, which drains the queue; this one does not. It needs the symmetric-memory
IPC, i.e. a container with SYS_PTRACE (``push_reduce_scatter_supported``).
With ``fp8=True`` it pushes e4m3 blocks (one fp32 scale per 128 columns of a
row) instead of bf16 / fp16, half the bytes (``sgl_kernel.fp8_reduce_scatter``);
lossy.

``deep_symm`` is imported on first use, so importing ``sgl_kernel`` never
requires it.
"""

from typing import Callable, Optional

import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup

_DEEPSYMM_DTYPES = (torch.bfloat16, torch.float16, torch.float32)


_use_rs = False
_use_rs_fp8 = False
_push_reduce_scatter: Optional[Callable[..., torch.Tensor]] = None
_CAP_SYS_PTRACE = 19


def _has_cap_sys_ptrace() -> bool:
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("CapEff:"):
                    return bool((int(line.split()[1], 16) >> _CAP_SYS_PTRACE) & 1)
    except (OSError, ValueError):
        pass
    return False


def push_reduce_scatter_supported() -> bool:
    """Whether DeepSymm's reduce-scatter can run here: ``deep_symm`` with
    ``push_reduce_scatter`` is installed and the process has CAP_SYS_PTRACE,
    which the symmetric-memory IPC (``pidfd_getfd``) needs in a container. Both
    are the same on every rank of a node, so every rank decides the same way."""
    try:
        from deep_symm.collectives import push_reduce_scatter  # noqa: F401
    except ImportError:
        return False
    return _has_cap_sys_ptrace()


def set_push_reduce_scatter(enabled: bool, fp8: Optional[bool] = None) -> None:
    """Send ``reduce_scatter`` to DeepSymm (and, with ``fp8``, push e4m3 blocks);
    off by default. Every rank of a group must make the same choice."""
    global _use_rs, _use_rs_fp8, _push_reduce_scatter
    _use_rs = enabled
    if fp8 is not None:
        _use_rs_fp8 = fp8
    _push_reduce_scatter = None


def _uses_fp8_reduce_scatter(input: torch.Tensor) -> bool:
    return (
        _use_rs_fp8
        and input.dtype in (torch.bfloat16, torch.float16)
        and input.dim() == 2
        and input.shape[1] % 128 == 0
    )


def uses_push_reduce_scatter(
    output: torch.Tensor, input: torch.Tensor, group: Optional[ProcessGroup] = None
) -> bool:
    """Whether ``reduce_scatter(output, input, group)`` runs on DeepSymm."""
    global _push_reduce_scatter
    if not _use_rs:
        return False
    world_size = dist.get_world_size(group)
    if not (
        world_size > 1
        and input.is_xpu
        and input.dtype in _DEEPSYMM_DTYPES
        and output.device == input.device
        and output.dtype == input.dtype
        and input.is_contiguous()
        and output.is_contiguous()
        and input.dim() >= 1
        and input.shape[0] % world_size == 0
        and output.shape[0] * world_size == input.shape[0]
        and output.shape[1:] == input.shape[1:]
        # Per-call host state (workspace, barrier channels) is not replayable.
        and not torch.xpu.is_current_stream_capturing()
    ):
        return False
    if _push_reduce_scatter is None:
        try:
            from deep_symm.collectives import push_reduce_scatter
        except ImportError as exc:
            raise ImportError(
                "DeepSymm reduce-scatter requires the deep_symm package "
                "with push_reduce_scatter."
            ) from exc
        _push_reduce_scatter = push_reduce_scatter
    return True


def fp8_reduce_scatter_enabled(group: Optional[ProcessGroup] = None) -> bool:
    """Whether a contiguous bf16 / fp16 ``[world * rows, H]`` (H a multiple of 128)
    reduce-scatter on ``group`` pushes e4m3 blocks; callers that write those
    blocks themselves (``fp8_push_reduce_scatter_quantized``) check this first."""
    return (
        _use_rs
        and _use_rs_fp8
        and dist.get_world_size(group) > 1
        and not torch.xpu.is_current_stream_capturing()
    )


def reduce_scatter(
    output: torch.Tensor, input: torch.Tensor, group: Optional[ProcessGroup] = None
) -> torch.Tensor:
    """Sum ``input`` across ``group`` and write this rank's block of rows (dim 0)
    into ``output``, as ``torch.distributed.reduce_scatter_tensor``."""
    if uses_push_reduce_scatter(output, input, group):
        if _uses_fp8_reduce_scatter(input):
            from sgl_kernel.fp8_reduce_scatter import fp8_push_reduce_scatter

            return fp8_push_reduce_scatter(
                input, group if group is not None else dist.group.WORLD, output
            )
        _push_reduce_scatter(input, group, output)
        return output
    dist.reduce_scatter_tensor(output, input, group=group)
    return output
