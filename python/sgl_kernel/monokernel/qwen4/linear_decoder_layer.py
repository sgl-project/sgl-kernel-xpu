"""Host-side helper for the multi-row decoder_layer_linear_decode TP2 mono kernel
(2 to 8 rows per launch; the one-row kernel serves a one-row step).

One LinearDecoderLayerTP2 per decoder layer per rank (its own scratch and
mailbox: no state shared between layers). The mailbox is a region of the rank's
``ops.MailboxPool``: the two ranks' instances of the same layer are paired by the
pool, which exchanged the pool's Level Zero IPC handles once at setup (a copy-engine
memcpy is not used for the peer path: the kernel's own system-scope stores and loads
are). Both ranks must call run() for every layer, in the same order, with the same
row count (the in-kernel all-reduce pairs launches by device-side per-row-slot tag
counters; capture safe).

Dispatch guard (caller side): rows in ELIGIBLE_ROWS, decode only, both ranks
agree; every other step runs the model's own forward."""

from typing import List, Optional

import torch

from . import ops

ELIGIBLE_ROWS = range(2, 9)  # a one-row step runs the one-row kernel
WEIGHT_NAMES = [name[2:] for name in ops.LINEAR_INPUT_NAMES if name.startswith("w.")]


class LinearDecoderLayerTP2:
    def __init__(self, weights: List[torch.Tensor], device: torch.device, mailbox):
        assert len(weights) == len(WEIGHT_NAMES), (len(weights), len(WEIGHT_NAMES))
        self.weights = weights
        index = device.index if device.index is not None else torch.xpu.current_device()
        mb_own, mb_peer = mailbox
        self.max_rows = ops.linear_rows_sizes()["max_rows"]
        self.handle = int(
            torch.ops.sgl_kernel.qwen4_linear_rows_init(mb_own, mb_peer, index)
        )
        # the layer's streams, as the kernel writes them in place (the first ``rows`` rows)
        self.state = torch.zeros(
            self.max_rows, ops.STREAMS, dtype=torch.bfloat16, device=device
        )
        self.conv: Optional[torch.Tensor] = None
        self.ssm: Optional[torch.Tensor] = None

    def bind_states(self, conv: torch.Tensor, ssm: torch.Tensor) -> None:
        """The pools of the conv and ssm states (only pointers, safe during capture)."""
        self.conv, self.ssm = conv, ssm

    def run(
        self,
        weights,
        hidden,
        positions,
        residual,
        conv_state,
        ssm_state,
        state_idx,
        out=None,
    ):
        """weights: list in WEIGHT_NAMES order (the model's parameter storage as is; the
        fp8 linears may be passed as the framework's permuted [K, N] views).
        residual, conv_state, ssm_state are updated in place; returns out [R, 8192] bf16.
        """
        if out is None:
            out = torch.empty_like(hidden)
        inputs = [
            *weights,
            hidden,
            positions,
            residual,
            conv_state,
            ssm_state,
            state_idx,
        ]
        torch.ops.sgl_kernel.qwen4_linear_rows_run(inputs, out, self.handle)
        return out

    def __call__(self, hidden, positions, state_idx, out) -> None:
        self.run(
            self.weights,
            hidden,
            positions,
            self.state[: hidden.shape[0]],
            self.conv,
            self.ssm,
            state_idx,
            out,
        )

    def health(self) -> int:
        """The kernel's sticky health word (0: no bounded wait expired). Syncs the host."""
        return int(torch.ops.sgl_kernel.qwen4_linear_rows_health(self.handle))

    def link_fail_host(self, host: torch.Tensor, slot: int, deadline: float) -> None:
        """Sets the instance's wait deadline and links its fail word to ``host[slot]``
        (pinned int32, alive while the instance is): a wait that gives up also writes
        its code there."""
        torch.ops.sgl_kernel.qwen4_linear_rows_link_fail_host(
            self.handle, host, slot, deadline
        )

    def close(self) -> None:
        """Frees the instance's scratch (before the mailbox pool closes)."""
        torch.ops.sgl_kernel.qwen4_linear_rows_shutdown(self.handle)
