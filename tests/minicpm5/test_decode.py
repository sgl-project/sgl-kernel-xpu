# SPDX-License-Identifier: Apache-2.0
"""Weight-free MiniCPM5 decode coverage for the Xe2 opt-in build."""

import os

import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F
from sgl_kernel import minicpm5_decode as mono
from sgl_kernel import prepare_moe_weights
from test_numerics import assert_bf16_error

pytestmark = pytest.mark.skipif(
    not torch.xpu.is_available() or not mono.is_available(),
    reason="requires an Xe2 XPU and USE_MONO_DECODE=ON",
)

HIDDEN, EXPERTS, TOPK, HEAD = 2048, 160, 16, 128
EPOCH = 16 * 16


def reduce_fp32(tensor):
    cpu = tensor.cpu()
    dist.all_reduce(cpu)
    tensor.copy_(cpu)


class Inputs:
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

    @staticmethod
    def project(x, weights):
        weight, scale = weights
        return F.linear(x, weight.t().float()) * scale

    def ref(self, key, value):
        h = self.hidden.float() + self.residual.float()
        norm = F.rms_norm(h, (HIDDEN,), self.norm0.float(), 1e-6)
        qkv = self.project(norm, self.qkv)
        qg, k, v = qkv.split(
            (2 * self.qheads * HEAD, self.kvheads * HEAD, self.kvheads * HEAD), dim=1
        )
        q, gate = qg.reshape(self.rows, self.qheads, 2 * HEAD).split(HEAD, dim=-1)
        k, v = (
            k.reshape(self.rows, self.kvheads, HEAD),
            v.reshape(self.rows, self.kvheads, HEAD),
        )
        cs, sn = self.rope[self.positions].float().unsqueeze(1).chunk(2, dim=-1)

        def rotate(x):
            a, b = x.chunk(2, dim=-1)
            return torch.cat((a * cs - b * sn, b * cs + a * sn), dim=-1)

        q, k = rotate(q), rotate(k)
        key.view(-1, self.kvheads, HEAD)[self.slots] = k
        value.view(-1, self.kvheads, HEAD)[self.slots] = v
        attn = []
        for row in range(self.rows):
            pages = self.blocks[min(row, self.blocks.size(0) - 1)].long()
            length = int(self.lengths[row])
            history_k = (
                key[pages]
                .reshape(-1, self.kvheads, HEAD)[:length]
                .repeat_interleave(16, dim=1)
            )
            history_v = (
                value[pages]
                .reshape(-1, self.kvheads, HEAD)[:length]
                .repeat_interleave(16, dim=1)
            )
            scores = torch.einsum("hd,thd->ht", q[row], history_k) * (HEAD**-0.5)
            mixed = torch.einsum("ht,thd->hd", scores.softmax(dim=-1), history_v)
            attn.append((mixed * gate[row].sigmoid()).flatten())
        o = self.project(torch.stack(attn), self.out)
        if self.tp == 2:
            o_cpu = o.cpu()
            dist.all_reduce(o_cpu)
            o = o_cpu.to(device=self.device)
        res_out = o + h
        x = F.rms_norm(res_out, (HIDDEN,), self.norm1.float(), 1e-6)
        g, u = self.project(x, self.gate_up).chunk(2, dim=-1)
        out = self.project(F.silu(g) * u, self.down)
        ids = None
        if not self.dense:
            # Both addends arrive in BF16 before the device rounds their sum.
            router_residual = (o.bfloat16().float() + h.bfloat16().float()).bfloat16()
            router_input = (
                F.rms_norm(router_residual.float(), (HIDDEN,), self.norm1.float(), 1e-6)
                .bfloat16()
                .float()
            )
            scores = F.linear(router_input, self.router.float()).sigmoid()
            ids = (scores + self.bias).topk(TOPK).indices
            picked = scores.gather(1, ids)
            picked = picked * (3.66 / picked.sum(dim=-1, keepdim=True))
            for row in range(self.rows):
                ew = (
                    self.experts_gate_up[ids[row]].float()
                    * self.expert_scales[ids[row], None, None]
                )
                dw = (
                    self.experts_down[ids[row]].float()
                    * self.expert_scales[ids[row], None, None]
                )
                g, u = torch.matmul(ew, x[row]).chunk(2, dim=-1)
                per_expert = torch.bmm(dw, (F.silu(g) * u).unsqueeze(-1))
                combined = (per_expert.squeeze(-1) * picked[row, :, None]).sum(dim=0)
                out[row] = combined + out[row]
        if self.tp == 2:
            out_cpu = out.cpu()
            dist.all_reduce(out_cpu)
            out = out_cpu.to(device=self.device)
        return out, res_out, ids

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

    def compare(self, groups=None, capture=False):
        if not mono.work_groups(self.device):
            pytest.skip("requires a supported Xe2 grid")
        if groups == 32 and mono.work_groups(self.device) < 32:
            pytest.skip("32-group path requires at least 32 Xe cores")
        table = mono.LayerTable([self.weights], [self.dense], self.tp)
        ws = mono.Workspace(
            device=self.device,
            dtype=self.dtype,
            layers=1,
            tp=self.tp,
            group=dist.group.WORLD if self.tp == 2 else None,
            groups=groups,
        )
        kres, vres = self.keys.float(), self.values.float()
        ref, rref, ids = self.ref(kres, vres)
        torch.xpu.synchronize()
        if self.tp == 2:
            dist.barrier()

        out, res = self.step(ws, table)
        torch.xpu.synchronize()
        ws.check_health()
        if capture:
            graph = torch.xpu.XPUGraph()
            with torch.xpu.graph(graph):
                out, res = self.step(ws, table)
            for _ in range(2):
                graph.replay()
            torch.xpu.synchronize()
            ws.check_health()

        # KV goes through input residual, RMSNorm, QKV, and K rotary rounding.
        # Allow two extra rounding units for cancellation in the projection.
        for actual, expected in ((self.keys, kres), (self.values, vres)):
            actual = actual.flatten(0, 1)
            expected = expected.flatten(0, 1)
            assert_bf16_error(actual[self.slots], expected[self.slots], roundings=6)
        # The residual adds attention/gate/O and up to two rounds for TP.
        assert_bf16_error(res, rref, roundings=12)
        if ids is not None:
            actual_ids = ws.scratch[7][: self.rows].sort(dim=-1).values
            torch.testing.assert_close(actual_ids, ids.sort(dim=-1).values.int())
        # FFN adds post-norm, paired gate/up rounding, SiLU, down, and
        # routed/shared aggregation. Include another unit for each SiLU input.
        assert_bf16_error(out, ref, roundings=24)
        bank = self.rows if self.tp == 2 else 0
        calls = 3 if capture else 1
        assert ws.counters[0, bank, EPOCH].item() == calls
        if self.tp == 2:
            cpu_out = out.cpu().contiguous()
            pair = [torch.empty_like(cpu_out) for _ in range(2)]
            dist.all_gather(pair, cpu_out)
            assert torch.equal(*pair)
        return out, res


@pytest.mark.parametrize("groups", [20, 32])
@pytest.mark.parametrize("rows", [1, 2, 3, 4, 5, 6, 7, 8])
def test_dense(rows, groups):
    Inputs(1, 0, dense=True, channelwise=rows != 1, rows=rows).compare(groups)


@pytest.mark.parametrize("groups", [20, 32])
@pytest.mark.parametrize("rows", [1, 2, 3, 4, 5, 6, 7, 8])
def test_moe(rows, groups):
    Inputs(1, 0, dense=False, channelwise=True, rows=rows).compare(
        groups, capture=rows == 4
    )


@pytest.mark.parametrize("groups", [20, 32])
@pytest.mark.parametrize(("rows", "seed"), [(1, 57), (4, 9), (4, 31), (4, 111), (8, 9)])
def test_moe_router_alternate_seed(groups, rows, seed):
    Inputs(1, 0, dense=False, channelwise=True, rows=rows, seed=seed).compare(groups)


@pytest.mark.parametrize("dense", [True, False])
@pytest.mark.parametrize("page_size", [64, 128])
@pytest.mark.parametrize("cross_page", [False, True], ids=["first-token", "cross-page"])
@pytest.mark.parametrize(("rows", "groups"), [(1, None), (4, 20)])
def test_decode_kv_page_boundaries(dense, page_size, cross_page, rows, groups):
    Inputs(
        1,
        0,
        dense=dense,
        channelwise=True,
        rows=rows,
        start=page_size if cross_page else 0,
        page_size=page_size,
    ).compare(groups)


def test_decode_step_layer_range():
    data = Inputs(1, 0, dense=True, channelwise=False, rows=2)
    other = Inputs(1, 0, dense=False, channelwise=True, rows=2, shard_rank=1)
    if not mono.work_groups(data.device):
        pytest.skip("requires a supported Xe2 grid")
    table = mono.LayerTable([data.weights, other.weights], [True, False], 1)

    def decode(ranges):
        ws = mono.Workspace(device=data.device, dtype=data.dtype, layers=2, tp=1)
        keys = [layer.keys.clone() for layer in (data, other)]
        values = [layer.values.clone() for layer in (data, other)]
        hidden, residual = data.hidden, data.residual
        for start, end in ranges:
            hidden, residual = ws.decode_step(
                table,
                start,
                end,
                hidden=hidden,
                residual=residual,
                positions=data.positions,
                slots=data.slots,
                blocks=data.blocks,
                lengths=data.lengths,
                rope=data.rope,
                keys=keys,
                values=values,
            )
        torch.xpu.synchronize()
        ws.check_health()
        assert ws.counters[:, 0, EPOCH].tolist() == [1, 1]
        return hidden, residual, *keys, *values

    one_call = decode([(0, 2)])
    per_layer = decode([(0, 1), (1, 2)])
    for actual, expected in zip(one_call, per_layer, strict=True):
        assert torch.equal(actual, expected)


@pytest.mark.parametrize("groups", [20, 32])
def test_verify_causal(groups):
    rows = 8
    Inputs(1, 0, dense=False, channelwise=True, rows=rows, verify=True).compare(groups)


@pytest.mark.parametrize("groups", [20, 32])
@pytest.mark.parametrize("verify", [False, True])
def test_graph_padding(groups, verify):
    rows = 8 if verify else 4
    data = Inputs(1, 0, dense=False, channelwise=True, verify=verify, rows=rows)
    if mono.work_groups(data.device) < groups:
        pytest.skip("requires the requested resident grid")
    if verify:
        set_long_shared_history(data, 32763)
    data.slots[1:] = -1
    data.positions[1:] = -1
    data.lengths[1:] = -1
    if not verify:
        data.blocks[1:] = -1
    data.hidden[1:].zero_()
    data.residual[1:].zero_()
    before = [cache.clone().flatten(0, 1) for cache in (data.keys, data.values)]
    table = mono.LayerTable([data.weights], [False], 1)
    ws = mono.Workspace(
        device=data.device, dtype=data.dtype, layers=1, tp=1, groups=groups
    )
    expected, expected_residual = data.step(ws, table)
    torch.xpu.synchronize()

    data.hidden[1:] = torch.nan
    data.residual[1:] = torch.nan
    graph = torch.xpu.XPUGraph()
    with torch.xpu.graph(graph):
        output, residual = data.step(ws, table)
    graph.replay()
    torch.xpu.synchronize()
    ws.check_health()
    assert torch.equal(output[:1], expected[:1])
    assert torch.equal(residual[:1], expected_residual[:1])
    assert torch.count_nonzero(output[1:]) == 0
    assert torch.count_nonzero(residual[1:]) == 0
    active_slot = data.slots[0].item()
    for old, cache in zip(before, (data.keys, data.values)):
        flat = cache.flatten(0, 1)
        assert torch.equal(old[:active_slot], flat[:active_slot])
        assert torch.equal(old[active_slot + 1 :], flat[active_slot + 1 :])


def check_mailbox_wrap(rank):
    data = Inputs(2, rank, dense=True, channelwise=True, rows=4)
    table = mono.LayerTable([data.weights], [True], 2)
    workspace = mono.Workspace(
        device=data.device,
        dtype=data.dtype,
        layers=1,
        tp=2,
        group=dist.group.WORLD,
    )
    # Populate tag 1 in the four-row bank. Advance the one-row bank through
    # wrap and change the wide input before reusing its mailbox.
    data.step(workspace, table)
    narrow = workspace.counters[0, 1]
    narrow[:EPOCH:16].fill_(0xFFFF * workspace.groups)
    narrow[EPOCH] = 0xFFFF
    data.step(workspace, table, rows=1)
    data.hidden[1:].mul_(0.5)
    out, residual = data.step(workspace, table)
    fresh = mono.Workspace(
        device=data.device,
        dtype=data.dtype,
        layers=1,
        tp=2,
        group=dist.group.WORLD,
    )
    ref, ref_residual = data.step(fresh, table)
    torch.xpu.synchronize()
    workspace.check_health()
    fresh.check_health()
    assert workspace.counters[0, 1, EPOCH].item() == 0x10000
    assert workspace.counters[0, 4, EPOCH].item() == 2
    assert torch.equal(out, ref)
    assert torch.equal(residual, ref_residual)


def check_fail_stop(rank):
    data = Inputs(2, rank, dense=True, channelwise=True)
    table = mono.LayerTable([data.weights], [True], 2)
    ws = mono.Workspace(
        device=data.device,
        dtype=data.dtype,
        layers=1,
        tp=2,
        group=dist.group.WORLD,
        deadline_s=0.15,
    )
    if rank == 1:
        data.positions.fill_(data.rope.size(0))
    torch.xpu.synchronize()
    old_keys, old_values = data.keys.clone(), data.values.clone()
    dist.barrier()
    data.step(ws, table)
    torch.xpu.synchronize()
    with pytest.raises(RuntimeError, match="failed a device hand-off"):
        ws.check_health()
    assert ws.counters[0, 1, EPOCH].item() == 0
    if rank == 1:
        assert torch.equal(data.keys, old_keys)
        assert torch.equal(data.values, old_values)
    dist.barrier()


def check_final_mailbox_timeout(rank):
    data = Inputs(2, rank, dense=False, channelwise=True)
    table = mono.LayerTable([data.weights], [False], 2)
    ws = mono.Workspace(
        device=data.device,
        dtype=data.dtype,
        layers=1,
        tp=2,
        group=dist.group.WORLD,
        deadline_s=0.15,
    )
    # Preseed the first epoch as if the peer sent zeros, except for one
    # final-reduction word owned by the last WG. Redirect writes to a sink
    # so a real peer write cannot fill that hole.
    ws.peer_mailbox = torch.empty_like(ws.local_mailbox)
    ws.local_mailbox[0, :HIDDEN].fill_(0x0001000000010000)
    ws.local_mailbox[0, HIDDEN - 1] = mono._MAILBOX_NEVER
    torch.xpu.synchronize()
    graph = torch.xpu.XPUGraph()
    with torch.xpu.graph(graph):
        data.step(ws, table)
    graph.replay()
    torch.xpu.synchronize()
    with pytest.raises(RuntimeError, match="failed a device hand-off"):
        ws.check_health()
    control = ws.counters[0, 1]
    assert control[EPOCH : EPOCH + 5].tolist() == [0, 1, 2, HIDDEN - 1, 1]
    expected = (1 << 8) | 0x21
    codes = [None, None]
    dist.all_gather_object(codes, int(ws.host_health[0]))
    assert codes == [expected, expected]
    old_keys, old_values = data.keys.clone(), data.values.clone()
    data.hidden.fill_(7.0)
    graph.replay()
    torch.xpu.synchronize()
    assert control[EPOCH].item() == 0
    assert int(ws.host_health[0]) == expected
    assert torch.equal(data.keys, old_keys)
    assert torch.equal(data.values, old_values)
    dist.barrier()


def check_large_bf16_projection(rank):
    data = Inputs(2, rank, dense=False, channelwise=True)
    data.hidden.fill_(1)
    data.residual.zero_()
    data.keys.zero_()
    data.values.fill_(16384)
    data.qkv[1].zero_()
    data.norm1.fill_(8192)
    data.router.zero_()
    data.expert_scales.zero_()
    # Gate is 1/2 and all but the newly written KV position hold 16384.
    # O and shared gate/up see BF16 inputs above 4679. With E4M3=448,
    # a half accumulator would overflow after eight terms at 448/256.
    data.out[0].view(torch.uint8).fill_(0x7E)
    data.out[1].fill_(2**-33)
    data.gate_up[0].view(torch.uint8).fill_(0x7E)
    data.gate_up[1].fill_(2**-23)
    data.down[0].view(torch.uint8).fill_(0x38)
    data.down[1].fill_(2**-8)
    data.compare(groups=32, capture=True)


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


@pytest.mark.parametrize("start", [32763, 32769])
def test_verify_shared_history(start):
    data = Inputs(1, 0, dense=False, channelwise=True, rows=8, verify=True)
    set_long_shared_history(data, start)
    data.compare(groups=32, capture=True)


@pytest.mark.parametrize(("groups", "verify"), [(20, False), (32, True)])
def test_wide_kv_offsets(groups, verify):
    device = torch.device("xpu", 0)
    if mono.work_groups(device) < groups:
        pytest.skip(f"{groups}-group path requires at least {groups} Xe cores")
    if torch.xpu.mem_get_info(device)[0] < 12 * 2**30:
        pytest.skip("needs two 4 GiB KV tensors and workspace headroom")

    data = Inputs(
        1, 0, dense=False, channelwise=True, rows=8 if verify else 4, verify=verify
    )
    if verify:
        set_long_shared_history(data, 32763)
    table = mono.LayerTable([data.weights], [False], 1)

    def replay():
        workspace = mono.Workspace(
            device=device, dtype=data.dtype, layers=1, tp=1, groups=groups
        )
        graph = torch.xpu.XPUGraph()
        with torch.xpu.graph(graph):
            outputs = data.step(workspace, table)
        graph.replay()
        graph.replay()
        torch.xpu.synchronize()
        workspace.check_health()
        return outputs

    compact_outputs = replay()
    compact_kv = [cache.flatten(0, 1)[data.slots] for cache in (data.keys, data.values)]
    page_stride = data.keys.stride(0)
    shift = 2**31 // page_stride + 1
    assert shift * page_stride > 2**31
    # Only the referenced pages need initializing.
    for name in ("keys", "values"):
        compact = getattr(data, name)
        shape = (shift + compact.size(0), *compact.shape[1:])
        wide = torch.empty(shape, device=device, dtype=data.dtype)
        wide[shift:].copy_(compact)
        setattr(data, name, wide)
    data.blocks += shift
    data.slots += shift * data.keys.size(1)

    for expected, actual in zip(compact_outputs, replay(), strict=True):
        assert torch.equal(expected, actual)
    for expected, cache in zip(compact_kv, (data.keys, data.values), strict=True):
        assert torch.equal(expected, cache.flatten(0, 1)[data.slots])


def check_independent_long_history(tp, rank, rows):
    data = Inputs(tp, rank, dense=False, channelwise=True, rows=rows)
    # Different causal lengths on either side of the 32K page boundary.
    data.positions = 32764 + 3 * torch.arange(rows, device=data.device)
    data.lengths = (data.positions + 1).int()
    context = 32764 + 3 * (rows - 1) + 1
    pages = (context + 63) // 64
    data.blocks = torch.arange(
        1, rows * pages + 1, device=data.device, dtype=torch.int32
    ).view(rows, pages)
    row = torch.arange(rows, device=data.device)
    data.slots = (
        data.blocks[row, data.positions // 64].long() * 64 + data.positions % 64
    )
    data.keys = data.rand((rows * pages + 1, 64, data.kvheads, HEAD)) * 0.03
    data.values = data.rand(data.keys.shape) * 0.03
    phase = data.rand((context, HEAD // 2)).float() * 0.1
    data.rope = torch.cat((phase.cos(), phase.sin()), dim=-1).to(data.dtype)
    data.compare(capture=True)


@pytest.mark.parametrize("rows", [3, 7])
def test_decode_independent_long_history(rows):
    check_independent_long_history(1, 0, rows)


@pytest.mark.parametrize(
    "dense,index",
    [(True, index) for index in (2, 4, 6, 8)]
    + [(False, index) for index in (2, 4, 8, 10, 12, 14)],
)
@pytest.mark.parametrize("encoding", [0x7F, 0xFF])
def test_layer_desc_rejects_nonfinite_fp8(dense, index, encoding):
    data = Inputs(1, 0, dense, channelwise=True)
    if not mono.work_groups(data.device):
        pytest.skip("requires a supported Xe2 grid")
    weight = data.weights[index]
    storage = weight if weight.is_contiguous() else weight.transpose(-1, -2)
    storage.view(torch.uint8).view(-1)[-65] = encoding
    with pytest.raises(RuntimeError, match="cannot bind non-finite E4M3 weights"):
        mono.LayerTable([data.weights], [dense], 1)


@pytest.mark.parametrize(
    "index,dtype,message",
    [(0, torch.float32, "invalid input norm"), (2, torch.float8_e4m3fn, "aligned FP8")],
)
def test_layer_desc_rejects_invalid_tensor(index, dtype, message):
    data = Inputs(1, 0, dense=True, channelwise=True)
    if not mono.work_groups(data.device):
        pytest.skip("requires a supported Xe2 grid")
    data.weights[index] = data.weights[index].to(dtype).contiguous()
    with pytest.raises(RuntimeError, match=message):
        mono.LayerTable([data.weights], [True], 1)


def test_layer_desc_rejects_k_contiguous_experts():
    data = Inputs(1, 0, dense=False, channelwise=True)
    if not mono.work_groups(data.device):
        pytest.skip("requires a supported Xe2 grid")
    data.weights[8] = data.experts_gate_up.contiguous()
    with pytest.raises(RuntimeError, match="expert weights in Layout-B"):
        mono.LayerTable([data.weights], [False], 1)


@pytest.mark.parametrize("rows", [0, 9])
def test_decode_step_rejects_invalid_row_count(rows):
    data = Inputs(1, 0, dense=True, channelwise=True, rows=9)
    if not mono.work_groups(data.device):
        pytest.skip("requires a supported Xe2 grid")
    table = mono.LayerTable([data.weights], [True], 1)
    workspace = mono.Workspace(device=data.device, dtype=data.dtype, layers=1, tp=1)
    with pytest.raises(RuntimeError, match="requires 1–8 rows"):
        data.step(workspace, table, rows=rows)


def test_decode_invalid_kv_length_is_sticky():
    data = Inputs(1, 0, dense=True, channelwise=False, start=0)
    if not mono.work_groups(data.device):
        pytest.skip("requires a supported Xe2 grid")
    table = mono.LayerTable([data.weights], [True], 1)
    workspace = mono.Workspace(device=data.device, dtype=data.dtype, layers=1, tp=1)
    keys, values = data.keys.clone(), data.values.clone()

    for length in (0, 1):
        data.lengths.fill_(length)
        data.step(workspace, table)
        torch.xpu.synchronize()
        with pytest.raises(
            RuntimeError, match=r"sticky=0x0000013c.*point=KV metadata/12"
        ):
            workspace.check_health()
        assert workspace.counters[0, 0, EPOCH].item() == 0
        assert torch.equal(data.keys, keys)
        assert torch.equal(data.values, values)


def test_tp2():
    if int(os.environ.get("WORLD_SIZE", "1")) != 2:
        pytest.skip(
            "run on two cards with torchrun --standalone --nproc-per-node=2 -m pytest"
        )
    rank = int(os.environ["LOCAL_RANK"])
    torch.xpu.set_device(rank)
    dist.init_process_group("gloo")
    try:
        supported = torch.tensor(
            mono.work_groups(torch.device("xpu", rank)), device="cpu"
        )
        dist.all_reduce(supported, op=dist.ReduceOp.MIN)
        max_groups = supported.item()
        if not max_groups:
            pytest.skip("requires a supported Xe2 grid on both ranks")
        for groups in (20, 32):
            if groups > max_groups:
                continue
            for rows, dense, verify in (
                (1, True, False),
                (1, False, False),
                (4, False, False),
                (8, False, True),
            ):
                Inputs(2, rank, dense, True, verify=verify, rows=rows).compare(groups)

        if max_groups == 32:
            for start in (32763, 32769):
                data = Inputs(
                    2,
                    rank,
                    dense=False,
                    channelwise=True,
                    rows=8,
                    verify=True,
                )
                set_long_shared_history(data, start)
                data.compare(32, capture=True)
            for rows in (3, 4, 6, 8):
                check_independent_long_history(2, rank, rows)

        out, residual = Inputs(2, rank, dense=False, channelwise=True, rows=4).compare(
            max_groups
        )
        swapped_out, swapped_residual = Inputs(
            2,
            rank,
            dense=False,
            channelwise=True,
            rows=4,
            shard_rank=1 - rank,
        ).compare(max_groups)
        assert torch.equal(out, swapped_out)
        assert torch.equal(residual, swapped_residual)

        check_mailbox_wrap(rank)

        check_fail_stop(rank)
        if max_groups == 32:
            check_large_bf16_projection(rank)
            check_final_mailbox_timeout(rank)
    finally:
        dist.destroy_process_group()
