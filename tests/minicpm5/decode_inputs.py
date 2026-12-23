# SPDX-License-Identifier: Apache-2.0
"""Synthetic MiniCPM5 inputs shared by decode tests and benchmarks."""

import torch
from sgl_kernel import prepare_moe_weights

HIDDEN, EXPERTS, TOPK, HEAD = 2048, 160, 16, 128


class DecodeInputs:
    def __init__(
        self,
        tp,
        rank,
        dense,
        channelwise,
        verify=False,
        rows=1,
        shard_rank=None,
        *,
        seed=7,
        start=None,
        page_size=64,
    ):
        self.tp, self.dense, self.rows = tp, dense, rows
        self.dtype = torch.bfloat16
        self.device = torch.device("xpu", rank)
        torch.xpu.set_device(self.device)
        self.rng = torch.Generator(device=self.device).manual_seed(seed)
        self.hidden = self.rand((rows, HIDDEN))
        self.residual = 0.2 * self.rand((rows, HIDDEN))
        self.router = self.rand((EXPERTS, HIDDEN)) * 0.002
        self.bias = torch.linspace(-0.5, 0.5, EXPERTS, device=self.device)
        self.qheads, self.kvheads = 32 // tp, 2 // tp
        self.i = (8192 if dense else 512) // tp
        qkv = 2 * (self.qheads + self.kvheads) * HEAD
        self.channels = channelwise
        self.norm0 = 1 + 0.1 * self.rand((HIDDEN,))
        self.norm1 = 1 + 0.1 * self.rand((HIDDEN,))
        self.rng.manual_seed(171 + (rank if shard_rank is None else shard_rank))
        self.qkv = self.linear(qkv, HIDDEN)
        self.out = self.linear(HIDDEN, self.qheads * HEAD)
        self.gate_up = self.linear(2 * self.i, HIDDEN)
        self.down = self.linear(HIDDEN, self.i)
        self.weights = [self.norm0, self.norm1, *self.qkv, *self.out]
        if not dense:
            self.experts_gate_up = self.fp8((EXPERTS, 2 * self.i, HIDDEN))
            self.experts_down = self.fp8((EXPERTS, HIDDEN, self.i))
            prepare_moe_weights(self.experts_gate_up, self.experts_down)
            self.expert_scales = torch.linspace(
                0.00002, 0.00004, EXPERTS, device=self.device
            )
            self.weights += [
                self.router,
                self.bias,
                self.experts_gate_up,
                self.expert_scales,
                self.experts_down,
                self.expert_scales,
            ]
        self.weights += [*self.gate_up, *self.down]
        if start is None:
            start = 62 if verify else 66
        self.positions = torch.arange(start, start + rows, device=self.device)
        if verify:
            self.blocks = torch.tensor([[1, 2]], device=self.device, dtype=torch.int32)
            self.slots = page_size + self.positions
            pages = 3
        else:
            self.blocks = torch.arange(
                1, 1 + 2 * rows, device=self.device, dtype=torch.int32
            ).reshape(rows, 2)
            row = torch.arange(rows, device=self.device)
            self.slots = (
                self.blocks[row, self.positions // page_size].long() * page_size
                + self.positions % page_size
            )
            pages = 1 + 2 * rows
        self.lengths = (self.positions + 1).int()
        self.keys = self.rand((pages, page_size, self.kvheads, HEAD)) * 0.1
        self.values = self.rand(self.keys.shape) * 0.1
        phase = self.rand((max(128, start + rows), 64)).float() * 0.1
        self.rope = torch.cat((phase.cos(), phase.sin()), dim=-1).to(self.dtype)

    def rand(self, shape):
        return torch.randn(
            shape, device=self.device, dtype=self.dtype, generator=self.rng
        )

    def fp8(self, shape):
        codes = torch.randint(
            0, 254, shape, dtype=torch.uint8, device=self.device, generator=self.rng
        )
        # Sample all finite encodings, including signed subnormals and ±448.
        return (codes + (codes >= 127).to(torch.uint8)).view(torch.float8_e4m3fn)

    def linear(self, n, k):
        scale = torch.linspace(
            0.00002, 0.00004, n if self.channels else 1, device=self.device
        )
        return self.fp8((n, k)).t(), scale

    def step(self, workspace, table, rows=None):
        rows = self.rows if rows is None else rows
        return workspace.decode_step(
            table,
            0,
            1,
            hidden=self.hidden[:rows],
            residual=self.residual[:rows],
            positions=self.positions[:rows],
            slots=self.slots[:rows],
            blocks=self.blocks[:rows],
            lengths=self.lengths[:rows],
            rope=self.rope,
            keys=[self.keys],
            values=[self.values],
        )


def set_long_shared_history(data, start):
    data.positions += start - 62
    data.lengths = (data.positions + 1).int()
    pages = (start + data.rows + 63) // 64
    data.blocks = torch.arange(1, pages + 1, device=data.device, dtype=torch.int32)[
        None
    ]
    data.slots = data.positions + 64
    data.keys = data.rand((pages + 1, 64, data.kvheads, HEAD)) * 0.03
    data.values = data.rand(data.keys.shape) * 0.03
    phase = data.rand((start + data.rows, HEAD // 2)).float() * 0.1
    data.rope = torch.cat((phase.cos(), phase.sin()), dim=-1).to(data.dtype)
