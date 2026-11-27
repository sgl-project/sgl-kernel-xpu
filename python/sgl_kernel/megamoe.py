"""MegaMoE decode API; the optional implementation is owned by the kernel package."""

from dataclasses import dataclass
from functools import cache
from types import ModuleType
from typing import Optional, TypedDict

import torch

from .deepklox_flag import use_deepklox_api
from .deepklox_utils import import_deepklox

_MXFP4_GROUP_SIZE = 32


def _implementation() -> Optional[ModuleType]:
    if not use_deepklox_api():
        return None
    return _native_implementation()


@cache
def _native_implementation() -> Optional[ModuleType]:
    deepklox = import_deepklox(optional=True)
    if deepklox is None:
        return None
    if not all(
        hasattr(deepklox, name)
        for name in (
            "megamoe_supported",
            "megamoe_workspace",
            "megamoe_decode",
        )
    ):
        return None
    native = getattr(deepklox, "_C", None)
    return (
        deepklox if native is not None and hasattr(native, "megamoe_decode") else None
    )


def has_megamoe() -> bool:
    """Whether the global DeepKLOX flag and installed native MegaMoE permit use."""
    return _implementation() is not None


def megamoe_supported(
    num_experts: int,
    top_k: int,
    hidden: int,
    intermediate: int,
    *,
    num_tokens: int = 1,
    router: bool = False,
    router_scoring: str = "softmax",
    shared: Optional[str] = None,
    shared_intermediate: int = 0,
    swiglu_limit: Optional[float] = None,
    quantized_x: bool = False,
    device: Optional[torch.device] = None,
) -> tuple[bool, str]:
    """Check native availability, actual device and per-rank block dimensions."""
    implementation = _implementation()
    if implementation is None:
        return False, "MegaMoE is disabled or its native implementation is unavailable"
    return implementation.megamoe_supported(
        num_experts,
        top_k,
        hidden,
        intermediate,
        num_tokens=num_tokens,
        router=router,
        router_scoring=router_scoring,
        shared=shared,
        shared_intermediate=shared_intermediate,
        swiglu_limit=swiglu_limit,
        quantized_x=quantized_x,
        device=device,
    )


def _require_implementation() -> ModuleType:
    implementation = _implementation()
    if implementation is None:
        raise RuntimeError(
            "MegaMoE requires USE_DEEPKLOX=1 and an installed native MegaMoE kernel"
        )
    return implementation


def megamoe_max_tokens() -> int:
    """Maximum MXFP4 decode batch supported by the installed implementation."""
    return _require_implementation().MEGAMOE_MAX_TOKENS


class MegaMoeWeights(TypedDict):
    w13: torch.Tensor
    w13_scale: Optional[torch.Tensor]
    w2: torch.Tensor
    w2_scale: Optional[torch.Tensor]
    shared_down: Optional[torch.Tensor]


def _prepare_scales(
    scale: Optional[torch.Tensor], weight: torch.Tensor
) -> Optional[torch.Tensor]:
    if scale is None:
        return None
    experts, n, half_k = weight.shape
    groups = half_k * 2 // _MXFP4_GROUP_SIZE
    if scale.ndim == 1:
        # A packed surface [E, K/GROUP_SIZE, round_up(N, 64)]: the kernel reads
        # its K-major [E, N, K/GROUP_SIZE] view in place; only a padded surface
        # (N not a multiple of 64) is copied.
        surface = scale.view(experts, groups, -1)
        if surface.shape[2] < n:
            raise ValueError(
                "MXFP4 scales must be packed surfaces or [E, N, K/GROUP_SIZE] grids"
            )
        if surface.shape[2] != n:
            surface = surface[:, :, :n].contiguous()
        return surface.transpose(1, 2)
    if scale.shape != (experts, n, groups):
        raise ValueError("MXFP4 scales must be packed surfaces or [E, N, K/GROUP_SIZE] grids")
    return scale.contiguous()


def prepare_megamoe_weights(
    w13: torch.Tensor,
    w13_scale: Optional[torch.Tensor],
    w2: torch.Tensor,
    w2_scale: Optional[torch.Tensor],
    *,
    shared_down: Optional[torch.Tensor] = None,
) -> MegaMoeWeights:
    """Prepare weights for MegaMoE once after loading, before graph capture.

    Routed weights use the output layout of ``prepare_moe_weights``. MXFP4
    E8M0 scales may be flat packed surfaces or logical [E, N, K/GROUP_SIZE] grids;
    BF16/FP16 routed weights have no scales. Shared-down weights may have
    any strides. Returned scale/layout copies must be refreshed on weight updates.
    """
    if shared_down is not None and not (
        shared_down.is_contiguous() or shared_down.stride() == (1, shared_down.shape[0])
    ):
        shared_down = shared_down.contiguous()
    return MegaMoeWeights(
        w13=w13,
        w13_scale=_prepare_scales(w13_scale, w13),
        w2=w2,
        w2_scale=_prepare_scales(w2_scale, w2),
        shared_down=shared_down,
    )


@dataclass
class MegaMoeWorkspace:
    act: torch.Tensor
    y: torch.Tensor
    sync: torch.Tensor


def megamoe_workspace(
    device: torch.device, hidden: int, shared_intermediate: int = 0
) -> MegaMoeWorkspace:
    """Allocate reusable scratch buffers before inference or graph capture."""
    implementation = _require_implementation()
    workspace = implementation.megamoe_workspace(device, hidden, shared_intermediate)
    return MegaMoeWorkspace(workspace.act, workspace.y, workspace.sync)


def _decode(
    x: torch.Tensor,
    w13: torch.Tensor,
    w13_scale: Optional[torch.Tensor],
    w2: torch.Tensor,
    w2_scale: Optional[torch.Tensor],
    act: torch.Tensor,
    y: torch.Tensor,
    sync: torch.Tensor,
    out: torch.Tensor,
    router_weight: Optional[torch.Tensor],
    shared_gate_up: Optional[torch.Tensor],
    shared_down: Optional[torch.Tensor],
    shared_gate: Optional[torch.Tensor],
    topk_ids: Optional[torch.Tensor],
    topk_weights: Optional[torch.Tensor],
    logits: Optional[torch.Tensor],
    routed_scaling_factor: float,
    x_scale: Optional[torch.Tensor],
    swiglu_limit: Optional[float],
    shared_gate_up_scale: Optional[torch.Tensor],
    shared_down_scale: Optional[torch.Tensor],
    router_bias: Optional[torch.Tensor] = None,
    expert_start: int = 0,
    router_x: Optional[torch.Tensor] = None,
    shared_mod: int = 0,
    shared_rem: int = 0,
    shared_expert: Optional[torch.Tensor] = None,
) -> None:
    _require_implementation().megamoe_decode(
        x,
        w13,
        w13_scale,
        w2,
        w2_scale,
        MegaMoeWorkspace(act, y, sync),
        router_weight=router_weight,
        shared_gate_up=shared_gate_up,
        shared_down=shared_down,
        shared_gate=shared_gate,
        topk_ids=topk_ids,
        topk_weights=topk_weights,
        logits=logits,
        routed_scaling_factor=routed_scaling_factor,
        out=out,
        x_scale=x_scale,
        swiglu_limit=swiglu_limit,
        shared_gate_up_scale=shared_gate_up_scale,
        shared_down_scale=shared_down_scale,
        router_bias=router_bias,
        expert_start=expert_start,
        router_x=router_x,
        shared_mod=shared_mod,
        shared_rem=shared_rem,
        shared_expert=shared_expert,
    )


# Scratch buffers and optional router logits are written by the persistent kernel.
_library = torch.library.Library("sgl_kernel", "FRAGMENT")
_schema = (
    "(Tensor x, Tensor w13, Tensor? w13_scale, Tensor w2, "
    "Tensor? w2_scale, Tensor(a!) act, Tensor(b!) y, Tensor(c!) sync, "
    "Tensor(d!) out, Tensor? router_weight, Tensor? shared_gate_up, "
    "Tensor? shared_down, Tensor? shared_gate, Tensor? topk_ids, "
    "Tensor? topk_weights, Tensor(e!)? logits, float routed_scaling_factor, "
    "Tensor? x_scale, float? swiglu_limit, Tensor? shared_gate_up_scale, "
    "Tensor? shared_down_scale, Tensor? router_bias=None, int expert_start=0, "
    "Tensor? router_x=None, int shared_mod=0, int shared_rem=0, "
    "Tensor? shared_expert=None) -> ()"
)
for _name in ("megamoe_decode", "megamoe_decode_mxfp4"):
    _library.define(_name + _schema)
    _library.impl(_name, _decode, "CompositeExplicitAutograd")


@torch.library.register_fake("sgl_kernel::megamoe_decode")
@torch.library.register_fake("sgl_kernel::megamoe_decode_mxfp4")
def _fake_decode(*args) -> None:
    return None


def megamoe_decode(
    x: torch.Tensor,
    w13: torch.Tensor,
    w13_scale: Optional[torch.Tensor],
    w2: torch.Tensor,
    w2_scale: Optional[torch.Tensor],
    workspace: MegaMoeWorkspace,
    router_weight: Optional[torch.Tensor] = None,
    shared_gate_up: Optional[torch.Tensor] = None,
    shared_down: Optional[torch.Tensor] = None,
    shared_gate: Optional[torch.Tensor] = None,
    topk_ids: Optional[torch.Tensor] = None,
    topk_weights: Optional[torch.Tensor] = None,
    logits: Optional[torch.Tensor] = None,
    routed_scaling_factor: float = 1.0,
    out: Optional[torch.Tensor] = None,
    x_scale: Optional[torch.Tensor] = None,
    swiglu_limit: Optional[float] = None,
    shared_gate_up_scale: Optional[torch.Tensor] = None,
    shared_down_scale: Optional[torch.Tensor] = None,
    router_bias: Optional[torch.Tensor] = None,
    expert_start: int = 0,
    router_x: Optional[torch.Tensor] = None,
    shared_mod: int = 0,
    shared_rem: int = 0,
    shared_expert: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Run MegaMoE decode through the registered op; invalid inputs raise.

    x is BF16 [M, H], or packed MXFP4 [M, H/2] with x_scale [M, H/GROUP_SIZE].
    Prepacked uint8 w13/w2 have shapes [E, 2I, H/2] / [E, H, I/2];
    their E8M0 scale grids are [E, 2I, H/GROUP_SIZE] / [E, H, I/GROUP_SIZE].
    Routing uses router_weight, logits, or topk_ids plus topk_weights.
    Optional shared expert gate/up and down weights are [2Is, H] / [H, Is].
    BF16/FP16 routed weights use [E, H, 2I] / [E, I, H] with scales None.
    router_bias selects sigmoid routing; router_x supplies its BF16 input
    when x is quantized. expert_start is this rank's first global expert.
    shared_expert is the packed MXFP4 shared buffer; shared_mod/shared_rem
    assign shared-expert tokens to ranks.
    Returns [M, H] in the activation dtype for BF16/FP16 routed weights,
    otherwise BF16; out, workspace and supplied logits are mutated.
    """
    if out is None:
        w16 = w13.dtype in (torch.bfloat16, torch.float16)
        out = torch.empty(
            x.shape[0],
            w2.shape[2] if w16 else w2.shape[1],
            dtype=x.dtype if w16 else torch.bfloat16,
            device=x.device,
        )
    torch.ops.sgl_kernel.megamoe_decode.default(
        x,
        w13,
        w13_scale,
        w2,
        w2_scale,
        workspace.act,
        workspace.y,
        workspace.sync,
        out,
        router_weight,
        shared_gate_up,
        shared_down,
        shared_gate,
        topk_ids,
        topk_weights,
        logits,
        routed_scaling_factor,
        x_scale,
        swiglu_limit,
        shared_gate_up_scale,
        shared_down_scale,
        router_bias,
        expert_start,
        router_x,
        shared_mod,
        shared_rem,
        shared_expert,
    )
    return out


megamoe_decode_mxfp4 = megamoe_decode
