"""Sum-reduce-scatter that pushes FP8 blocks over DeepSymm's symmetric memory.

``deep_symm.collectives.push_reduce_scatter`` pushes each peer's bf16 row block
into the peer's workspace and sums the received blocks locally. On a node whose
reduce-scatter is bound by each card's PCIe egress, the bytes are the time; this
variant halves them:

1. one launch quantizes every peer block to e4m3 with one fp32 scale per 128
   columns of a row, into a local staging buffer;
2. each block (values, then scales) is copied into the owning peer's workspace;
3. one launch adds this rank's own bf16 block and the received blocks
   (dequantized, accumulated in fp32) into the output.

Workspace layout (per rank, in bytes): ``world`` value slots of ``rows * hidden``
(slot ``s`` holds what rank ``s`` sent), then ``world`` scale slots of
``rows * hidden // 128`` fp32. Synchronization is DeepSymm's device-side
barrier, as in ``push_reduce_scatter``; nothing waits on the host.

Lossy: each partial sum is rounded to e4m3 (3 mantissa bits) before the sum.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.distributed as dist
import triton
import triton.language as tl

from .mxfp4_act_quant import _round_to_bf16

GROUP = 128
_E4M3_MAX = 448.0
_SCALE_FLOOR = 1e-12
_BLOCK_M = 8


@triton.jit
def _quant_blocks_kernel(
    x_ptr,
    q_ptr,
    s_ptr,
    num_rows,
    HIDDEN: tl.constexpr,
    BLOCK_M: tl.constexpr,
    E4M3_MAX: tl.constexpr,
    SCALE_FLOOR: tl.constexpr,
):
    """x [N, H] bf16 -> q [N, H] e4m3 and s [N, H // 128] fp32, row-major."""
    GROUPS: tl.constexpr = HIDDEN // 128
    row = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    g = tl.program_id(1)
    col = g * 128 + tl.arange(0, 128)
    ok = (row < num_rows)[:, None]
    offs = row.to(tl.int64)[:, None] * HIDDEN + col[None, :]
    v = tl.load(x_ptr + offs, mask=ok, other=0.0).to(tl.float32)
    scale = tl.maximum(tl.max(tl.abs(v), axis=1) / E4M3_MAX, SCALE_FLOOR)
    # Xe's fused conversion goes fp32 -> fp16 -> e4m3 (as mxfp8_act_quant).
    q = (v / scale[:, None]).to(tl.float16).to(tl.float8e4nv)
    tl.store(q_ptr + offs, q, mask=ok)
    tl.store(s_ptr + row.to(tl.int64) * GROUPS + g, scale, mask=row < num_rows)


@triton.jit
def _dequant_sum_kernel(
    own_ptr,
    q_ptr,
    s_ptr,
    out_ptr,
    rows,
    rank,
    add_ptr,
    WORLD: tl.constexpr,
    HIDDEN: tl.constexpr,
    BLOCK_M: tl.constexpr,
    HAS_ADD: tl.constexpr,
    IS_BF16: tl.constexpr,
):
    """out = own + sum over the other ranks s of q[s] * s[s] (per 128 columns)
    (+ add), accumulated in fp32. q [WORLD, rows, H] e4m3, s [WORLD, rows, H // 128] fp32.
    """
    GROUPS: tl.constexpr = HIDDEN // 128
    row = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    g = tl.program_id(1)
    col = g * 128 + tl.arange(0, 128)
    ok = (row < rows)[:, None]
    offs = row.to(tl.int64)[:, None] * HIDDEN + col[None, :]
    acc = tl.load(own_ptr + offs, mask=ok, other=0.0).to(tl.float32)
    for src in tl.static_range(WORLD):
        if src != rank:
            slot = tl.cast(rows, tl.int64) * src
            q = tl.load(q_ptr + slot * HIDDEN + offs, mask=ok, other=0.0)
            s = tl.load(
                s_ptr + (slot + row) * GROUPS + g,
                mask=row < rows,
                other=0.0,
            )
            acc += q.to(tl.float32) * s[:, None]
    if IS_BF16:
        acc = _round_to_bf16(acc)
    else:
        acc = acc.to(tl.float16).to(tl.float32)
    if HAS_ADD:
        # Rounded as `out = rs(x); out += add` rounds: the sum first, then the add.
        acc += tl.load(add_ptr + offs, mask=ok, other=0.0).to(tl.float32)
        if IS_BF16:
            acc = _round_to_bf16(acc)
    tl.store(out_ptr + offs, acc.to(out_ptr.dtype.element_ty), mask=ok)


def quantize_blocks(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """[N, H] bf16 / fp16 -> (e4m3 [N, H], fp32 scales [N, H // 128])."""
    if not (x.dim() == 2 and x.is_contiguous() and x.shape[1] % GROUP == 0):
        raise ValueError(
            f"expected x.dim() == 2 and x.is_contiguous() and x.shape[1] % GROUP == 0, got {x.shape}"
        )
    n, h = x.shape
    q = torch.empty((n, h), dtype=torch.float8_e4m3fn, device=x.device)
    s = torch.empty((n, h // GROUP), dtype=torch.float32, device=x.device)
    if n:
        _quant_blocks_kernel[(triton.cdiv(n, _BLOCK_M), h // GROUP)](
            x,
            q,
            s,
            n,
            HIDDEN=h,
            BLOCK_M=_BLOCK_M,
            E4M3_MAX=_E4M3_MAX,
            SCALE_FLOOR=_SCALE_FLOOR,
        )
    return q, s


def dequant_sum(
    own: torch.Tensor,
    q: torch.Tensor,
    s: torch.Tensor,
    rank: int,
    out: torch.Tensor,
    add: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """out = own + sum_{src != rank} q[src] * s[src] (fp32 accumulation) (+ add).
    own / out / add [rows, H] bf16 / fp16; q [world, rows, H] e4m3;
    s [world, rows, H // 128] fp32; all contiguous, H a multiple of 128.
    """
    world, rows, h = q.shape
    if not (
        h % GROUP == 0
        and own.shape == out.shape == (rows, h)
        and s.shape == (world, rows, h // GROUP)
    ):
        raise ValueError(
            "expected h % GROUP == 0 and own.shape == out.shape == (rows, h) and "
            f"s.shape == (world, rows, h // GROUP), got {(own.shape, q.shape, s.shape, out.shape)}"
        )
    # The kernel indexes every buffer as dense row-major.
    if not all(t.is_contiguous() for t in (own, q, s, out)):
        raise ValueError("expected own, q, s and out to be contiguous")
    if not (
        out.dtype in (torch.bfloat16, torch.float16)
        and q.dtype == torch.float8_e4m3fn
        and s.dtype == torch.float32
    ):
        raise ValueError(
            "expected bf16 / fp16 out, e4m3 q and fp32 s, "
            f"got {(out.dtype, q.dtype, s.dtype)}"
        )
    if not (add is None or (add.shape == out.shape and add.is_contiguous())):
        raise ValueError(
            "expected add is None or (add.shape == out.shape and add.is_contiguous())"
        )
    if rows:
        _dequant_sum_kernel[(triton.cdiv(rows, _BLOCK_M), h // GROUP)](
            own,
            q,
            s,
            out,
            rows,
            rank,
            out if add is None else add,
            WORLD=world,
            HIDDEN=h,
            BLOCK_M=_BLOCK_M,
            HAS_ADD=add is not None,
            IS_BF16=out.dtype == torch.bfloat16,
        )
    return out


def fp8_push_reduce_scatter(
    input: torch.Tensor,
    group: dist.ProcessGroup,
    out: torch.Tensor,
    add: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """``push_reduce_scatter`` with e4m3 blocks: ``out`` gets this rank's block of
    rows of the sum of ``input`` over ``group`` (plus ``add``). ``input``
    [world * rows, H] and ``out`` [rows, H] contiguous bf16 / fp16, H a multiple of 128.
    """
    world = dist.get_world_size(group)
    rows, h = out.shape
    if not (input.shape == (world * rows, h) and h % GROUP == 0):
        raise ValueError("expected input.shape == (world * rows, h) and h % GROUP == 0")
    q, s = quantize_blocks(input)
    rank = dist.get_rank(group)
    return fp8_push_reduce_scatter_quantized(
        q, s, input.view(world, rows, h)[rank], group, out, add=add
    )


def fp8_push_reduce_scatter_quantized(
    q: torch.Tensor,
    s: torch.Tensor,
    own: torch.Tensor,
    group: dist.ProcessGroup,
    out: torch.Tensor,
    add: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """The push and sum of ``fp8_push_reduce_scatter`` for rows already in e4m3
    blocks (e.g. written by the MoE combine): ``q`` [world * rows, H] e4m3 and
    ``s`` [world * rows, H // 128] fp32 hold every rank's block (this rank's
    block is not read); ``own`` [rows, H] is this rank's block in bf16 / fp16."""
    world = dist.get_world_size(group)
    rows, h = out.shape
    groups = h // GROUP
    # Every check precedes the first barrier: a rank raising later would leave its
    # peers waiting in the collective.
    if not (
        h % GROUP == 0
        and q.shape == (world * rows, h)
        and s.shape == (world * rows, groups)
        and own.shape == out.shape
    ):
        raise ValueError(
            "expected h % GROUP == 0, q.shape == (world * rows, h), "
            "s.shape == (world * rows, h // GROUP) and own.shape == out.shape, "
            f"got {(q.shape, s.shape, own.shape, out.shape)}"
        )
    if not all(t.is_contiguous() for t in (q, s, own, out)):
        raise ValueError("expected q, s, own and out to be contiguous")
    if not (
        out.dtype in (torch.bfloat16, torch.float16)
        and own.dtype in (torch.bfloat16, torch.float16)
        and q.dtype == torch.float8_e4m3fn
        and s.dtype == torch.float32
    ):
        raise ValueError(
            "expected bf16 / fp16 own and out, e4m3 q and fp32 s, "
            f"got {(own.dtype, out.dtype, q.dtype, s.dtype)}"
        )
    if not (add is None or (add.shape == out.shape and add.is_contiguous())):
        raise ValueError(
            "expected add is None or (add.shape == out.shape and add.is_contiguous())"
        )
    from deep_symm.async_tp import get_symm_mem_workspace

    value_bytes = world * rows * h
    ws = get_symm_mem_workspace(
        group.group_name, min_size=value_bytes + world * rows * groups * 4
    )
    rank = ws.rank
    q = q.view(world, rows, h)
    s = s.view(world, rows, groups)
    ws.barrier(channel=0)
    for step in range(1, world):
        peer = (rank + step) % world
        ws.get_buffer(
            peer, (rows, h), torch.uint8, storage_offset=rank * rows * h
        ).copy_(q[peer].view(torch.uint8))
        ws.get_buffer(
            peer,
            (rows, groups),
            torch.float32,
            storage_offset=value_bytes // 4 + rank * rows * groups,
        ).copy_(s[peer])
    ws.barrier(channel=1)
    recv_q = ws.get_buffer(rank, (world, rows, h), torch.uint8).view(
        torch.float8_e4m3fn
    )
    recv_s = ws.get_buffer(
        rank, (world, rows, groups), torch.float32, storage_offset=value_bytes // 4
    )
    dequant_sum(own, recv_q, recv_s, rank, out, add=add)
    ws.barrier(channel=0)
    return out
