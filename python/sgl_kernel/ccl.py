"""Collective communication entry points for XPU.

Frameworks call these instead of picking a collective library themselves; this
module chooses the backend per call:

- DeepSymm (applications.ai.gpu.deepsymm): ``all_reduce`` sends large
  contiguous bf16/fp16/fp32 tensors to ``deep_symm.collectives.
  ring_all_reduce_inplace``, which picks a copy-engine push ring or a pull ring
  by payload size.
- PyTorch XCCL (``torch.distributed``): everything else.

``deep_symm`` is imported on first use, so importing ``sgl_kernel`` never
requires it.

Environment variables, read when ``sgl_kernel`` is imported:

- ``USE_DEEPSYMM``: unset uses DeepSymm when it is installed and falls back to
  XCCL with a warning otherwise; ``1``/``true`` makes a missing DeepSymm an
  error; ``0``/``false`` always uses XCCL.
- ``DEEPSYMM_ALLREDUCE_MIN_BYTES``: smallest payload, in bytes, sent to
  DeepSymm (default 16 MiB). Smaller payloads stay on XCCL.

``reduce_scatter`` goes to DeepSymm's ``push_reduce_scatter`` (copy-engine
pushes into a symmetric workspace, synchronized on the device) only after a
framework turns it on with ``set_deepsymm_reduce_scatter``; off by default.
oneCCL's large-message reduce-scatter waits on the host for all earlier queued
work, which drains the queue; this one does not. It needs the symmetric-memory
IPC, i.e. a container with SYS_PTRACE (``deepsymm_reduce_scatter_supported``).
With ``fp8=True`` it pushes e4m3 blocks (one fp32 scale per 128 columns of a
row) instead of bf16 / fp16, half the bytes (``sgl_kernel.fp8_reduce_scatter``);
lossy.
"""

import logging
import os
from typing import Callable, Optional

import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup

logger = logging.getLogger(__name__)

DEEPSYMM_ENV_VAR = "USE_DEEPSYMM"
DEEPSYMM_MIN_BYTES_ENV_VAR = "DEEPSYMM_ALLREDUCE_MIN_BYTES"
_DEFAULT_DEEPSYMM_MIN_BYTES = 16 << 20
_DEEPSYMM_DTYPES = (torch.bfloat16, torch.float16, torch.float32)


def _parse_use_deepsymm(value: str) -> Optional[bool]:
    if value == "":
        return None
    if value in ("1", "true", "True", "TRUE"):
        return True
    if value in ("0", "false", "False", "FALSE"):
        return False
    raise ValueError(f"{DEEPSYMM_ENV_VAR} must be 0/1/true/false, got {value!r}")


def _parse_min_bytes(value: str) -> int:
    if value == "":
        return _DEFAULT_DEEPSYMM_MIN_BYTES
    parsed = int(value)
    if parsed < 0:
        raise ValueError(
            f"{DEEPSYMM_MIN_BYTES_ENV_VAR} must be a non-negative integer, got {value!r}"
        )
    return parsed


# None: use DeepSymm if installed. True: require it. False: never use it.
_use_deepsymm = _parse_use_deepsymm(os.environ.get(DEEPSYMM_ENV_VAR, ""))
_deepsymm_min_bytes = _parse_min_bytes(os.environ.get(DEEPSYMM_MIN_BYTES_ENV_VAR, ""))
_deepsymm_resolved = False
_ring_all_reduce_inplace: Optional[Callable[..., torch.Tensor]] = None


def set_deepsymm(enabled: Optional[bool], min_bytes: Optional[int] = None) -> None:
    """Override ``USE_DEEPSYMM`` (and optionally the size threshold) at runtime.

    ``enabled`` takes the same meaning as the environment variable: ``None``
    uses DeepSymm when installed, ``True`` requires it, ``False`` disables it.
    Every rank of a group must make the same choice.
    """
    global _use_deepsymm, _deepsymm_min_bytes, _deepsymm_resolved
    global _ring_all_reduce_inplace
    _use_deepsymm = enabled
    if min_bytes is not None:
        if min_bytes < 0:
            raise ValueError(f"min_bytes must be non-negative, got {min_bytes}")
        _deepsymm_min_bytes = min_bytes
    _deepsymm_resolved = False
    _ring_all_reduce_inplace = None


def _resolve_deepsymm() -> Optional[Callable[..., torch.Tensor]]:
    """DeepSymm's ring all-reduce, or None when it is disabled or not installed.

    Only an ImportError falls back: it comes from the installed packages, which
    are the same on every rank, so every rank picks the same backend. Errors are
    not cached, so a required DeepSymm keeps failing instead of later calls
    quietly using XCCL.
    """
    global _deepsymm_resolved, _ring_all_reduce_inplace
    if _deepsymm_resolved:
        return _ring_all_reduce_inplace
    if _use_deepsymm is False:
        _deepsymm_resolved = True
        return None
    try:
        from deep_symm.collectives import ring_all_reduce_inplace
    except ImportError as exc:
        if _use_deepsymm:
            raise ImportError(
                f"{DEEPSYMM_ENV_VAR}=1 requires the deep_symm package "
                "(applications.ai.gpu.deepsymm) with ring_all_reduce_inplace."
            ) from exc
        if not dist.is_initialized() or dist.get_rank() == 0:
            logger.warning("DeepSymm unavailable (%s); XPU all-reduce uses XCCL", exc)
        _deepsymm_resolved = True
        return None
    _ring_all_reduce_inplace = ring_all_reduce_inplace
    _deepsymm_resolved = True
    return _ring_all_reduce_inplace


def deepsymm_available() -> bool:
    """Resolve the DeepSymm backend now instead of on the first large all-reduce.

    Returns whether DeepSymm will be used for eligible tensors. Raises
    ImportError when ``USE_DEEPSYMM=1`` and DeepSymm is not installed.
    """
    return _resolve_deepsymm() is not None


def uses_deepsymm(input: torch.Tensor, group: Optional[ProcessGroup] = None) -> bool:
    """Whether ``all_reduce(input, group)`` runs on DeepSymm."""
    if _use_deepsymm is False:
        return False
    world_size = dist.get_world_size(group)
    if not (
        world_size > 1
        and input.is_xpu
        and input.dtype in _DEEPSYMM_DTYPES
        and input.is_contiguous()
        and input.numel() * input.element_size() >= _deepsymm_min_bytes
        and input.numel() % world_size == 0
        # DeepSymm keeps per-call host state (workspace, iteration counter)
        # that a replayed graph would not update, so captures stay on XCCL.
        and not torch.xpu.is_current_stream_capturing()
    ):
        return False
    return _resolve_deepsymm() is not None


def all_reduce(
    input: torch.Tensor, group: Optional[ProcessGroup] = None
) -> torch.Tensor:
    """Sum ``input`` across ``group`` in place and return it."""
    if uses_deepsymm(input, group):
        return _ring_all_reduce_inplace(input, group=group)
    dist.all_reduce(input, group=group)
    return input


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


def deepsymm_reduce_scatter_supported() -> bool:
    """Whether DeepSymm's reduce-scatter can run here: ``deep_symm`` with
    ``push_reduce_scatter`` is installed and the process has CAP_SYS_PTRACE,
    which the symmetric-memory IPC (``pidfd_getfd``) needs in a container. Both
    are the same on every rank of a node, so every rank decides the same way."""
    try:
        from deep_symm.collectives import push_reduce_scatter  # noqa: F401
    except ImportError:
        return False
    return _has_cap_sys_ptrace()


def set_deepsymm_reduce_scatter(enabled: bool, fp8: Optional[bool] = None) -> None:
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


def uses_deepsymm_reduce_scatter(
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
                "(applications.ai.gpu.deepsymm) with push_reduce_scatter."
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
    if uses_deepsymm_reduce_scatter(output, input, group):
        if _uses_fp8_reduce_scatter(input):
            from sgl_kernel.fp8_reduce_scatter import fp8_push_reduce_scatter

            return fp8_push_reduce_scatter(
                input, group if group is not None else dist.group.WORLD, output
            )
        _push_reduce_scatter(input, group, output)
        return output
    dist.reduce_scatter_tensor(output, input, group=group)
    return output
