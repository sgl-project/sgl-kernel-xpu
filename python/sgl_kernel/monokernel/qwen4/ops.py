"""Qwen4 MoE decode (Xe2, TP2): one resident kernel per decoder layer,
mixer, MoE with the shared expert and both TP all-reduces inside the kernel
through a push-only Level Zero IPC mailbox in the peer card's memory. The ops
are ``torch.ops.sgl_kernel.qwen4_full_*`` (the QSA full-attention layer) and
``qwen4_linear_*`` (the gated-delta linear-attention layer) for a one-row step,
and ``qwen4_full_rows_*`` and ``qwen4_linear_rows_*`` for a step of 2 to 8 rows
(the row count is a run-time value of the launch); all read the hyper-connection
streams the previous layer wrote. See src/sycl/models/qwen4/xe20 for the kernels
and their host ops.

The host-op libraries register the ops when they load, and nothing in
``common_ops`` refers to them: ``load`` loads them from the backend directory
of ``common_ops``.

Every layer is its own kernel instance: its weights, its caches, its own
scratch (the launch counter the mailbox epoch comes from, the synchronisation
counters) and its own mailbox region of the rank's pool. The full-attention
kernels' hosts keep their state in process-wide globals of the kernel's
translation unit; ``full_init`` (``full_rows_init``) makes one instance of them
per layer and returns its handle, which the launch binds. Both ranks must issue
the same sequence of launches."""

import logging
import os
import socket
import sys
import threading
import uuid
from typing import Any, List, Optional, Sequence

import torch
import torch.distributed as dist

logger = logging.getLogger(__name__)

_LIBRARIES = (
    "sgl-ops-sycl-qwen4_full_decode",
    "sgl-ops-sycl-qwen4_linear_decode",
    "sgl-ops-sycl-qwen4_full_rows",
    "sgl-ops-sycl-qwen4_linear_rows",
)
_loaded: Optional[bool] = None

# The full-attention kernel's inputs, in the kernel's order: weights are named
# as the layer's attributes ("w."), then the step's tensors ("in.", "state.",
# "cache.", "meta.").
FULL_INPUT_NAMES = [
    "w.qkv_proj.weight",
    "w.qkv_proj.weight_scale",
    "w.o_proj.weight",
    "w.o_proj.weight_scale",
    "w.attn.k_scale",
    "w.attn.v_scale",
    "w.mlp.experts.w13_weight",
    "w.mlp.experts.w2_weight",
    "w.mlp.experts.w13_weight_scale",
    "w.mlp.experts.w2_weight_scale",
    "w.mlp.gate.weight",
    "w.mlp.shared_expert.gate_up_proj.weight",
    "w.mlp.shared_expert.gate_up_proj.weight_scale",
    "w.mlp.shared_expert.down_proj.weight",
    "w.mlp.shared_expert.down_proj.weight_scale",
    "w.mlp.shared_expert_gate.weight",
    "w.q_norm.weight",
    "w.k_norm.weight",
    "w.indexer.index_qk_proj.weight",
    "w.indexer.index_qk_proj.weight_scale",
    "w.indexer.q_layernorm.weight",
    "w.indexer.k_layernorm.weight",
    "w.attn_hyper_connection.hc_norm.weight",
    "w.attn_hyper_connection.input_mix_weight_down.weight",
    "w.attn_hyper_connection.input_mix_weight_up.weight",
    "w.attn_hyper_connection.block_inject_weight.weight",
    "w.mlp_hyper_connection.hc_norm.weight",
    "w.mlp_hyper_connection.input_mix_weight_down.weight",
    "w.mlp_hyper_connection.input_mix_weight_up.weight",
    "w.mlp_hyper_connection.block_inject_weight.weight",
    "w.rotary_emb.cos_sin_cache",
    "w.rotary_emb.axis_map",
    "w.q_norm.gemma_weight",
    "w.k_norm.gemma_weight",
    "w.indexer.q_layernorm.gemma_weight",
    "w.indexer.k_layernorm.gemma_weight",
    "in.positions",
    "in.hidden_states",
    "state.residual",
    "cache.k_cache",
    "cache.v_cache",
    "cache.qsa_key_state",
    "cache.qsa_rope_position",
    "cache.qsa_compressed_k",
    "meta.attn.sequence_lengths",
    "meta.attn.token_to_batch_idx",
    "meta.attn.token_slot_table",
    "meta.attn.indexer_metadata.sequence_lengths",
    "meta.attn.indexer_metadata.token_to_batch_idx",
    "meta.attn.indexer_metadata.token_slot_table",
    "meta.attn.indexer_metadata.out_cache_loc",
    "meta.attn.indexer_metadata.req_pool_indices",
    "meta.attn.indexer_metadata.write_locs",
    "meta.attn.indexer_metadata.compress_group_positions",
    "meta.attn.indexer_metadata.compress_sequence_ids",
    "meta.attn.indexer_metadata.decode_page_table",
    "meta.attn.indexer_metadata.decode_lengths",
    "meta.attn.indexer_metadata.decode_logical_positions",
    "meta.attn.indexer_metadata.pending_ring_slots",
    "meta.attn.indexer_metadata.compress_group_ring_locs",
    "meta.attn.row_req_pool_indices",
    "meta.token_table",
    "meta.seq_lens",
    "meta.out_loc",
]
# the first input a step supplies (every one before it is a weight)
FULL_STEP_INPUT = FULL_INPUT_NAMES.index("in.positions")
FULL_CACHE_INPUT = FULL_INPUT_NAMES.index("cache.k_cache")
FULL_META_INPUT = FULL_INPUT_NAMES.index("meta.attn.sequence_lengths")
# The five fp8 projection weights the full-attention kernel reads in place as the model holds
# them (transposed views, strides [1, K], or the [N, K] storage itself); no repack
FULL_VIEW_WEIGHTS = frozenset(
    {
        "w.qkv_proj.weight",
        "w.o_proj.weight",
        "w.mlp.shared_expert.gate_up_proj.weight",
        "w.mlp.shared_expert.down_proj.weight",
        "w.indexer.index_qk_proj.weight",
    }
)

LINEAR_INPUT_NAMES = [
    "w.linear_attn.dt_bias",
    "w.linear_attn.A_log",
    "w.linear_attn.conv1d.weight",
    "w.linear_attn.in_proj_qkvz.weight",
    "w.linear_attn.in_proj_qkvz.weight_scale",
    "w.linear_attn.in_proj_ba.weight",
    "w.linear_attn.in_proj_ba.weight_scale",
    "w.linear_attn.norm.weight",
    "w.linear_attn.out_proj.weight",
    "w.linear_attn.out_proj.weight_scale",
    "w.mlp.experts.w13_weight",
    "w.mlp.experts.w2_weight",
    "w.mlp.experts.w13_weight_scale",
    "w.mlp.experts.w2_weight_scale",
    "w.mlp.gate.weight",
    "w.mlp.shared_expert.gate_up_proj.weight",
    "w.mlp.shared_expert.gate_up_proj.weight_scale",
    "w.mlp.shared_expert.down_proj.weight",
    "w.mlp.shared_expert.down_proj.weight_scale",
    "w.mlp.shared_expert_gate.weight",
    "w.attn_hyper_connection.hc_norm.weight",
    "w.attn_hyper_connection.input_mix_weight_down.weight",
    "w.attn_hyper_connection.input_mix_weight_up.weight",
    "w.attn_hyper_connection.block_inject_weight.weight",
    "w.mlp_hyper_connection.hc_norm.weight",
    "w.mlp_hyper_connection.input_mix_weight_down.weight",
    "w.mlp_hyper_connection.input_mix_weight_up.weight",
    "w.mlp_hyper_connection.block_inject_weight.weight",
    "in.hidden_states",
    "in.positions",
    "state.residual",
    "cache.conv_state",
    "cache.ssm_state",
    "meta.state_idx",
]
LINEAR_STEP_INPUT = LINEAR_INPUT_NAMES.index("in.hidden_states")
# The five fp8 projection weights the linear kernel reads in place as the model holds them
# (transposed views, strides [1, K]); no repack
LINEAR_VIEW_WEIGHTS = frozenset(
    {
        "w.linear_attn.in_proj_qkvz.weight",
        "w.linear_attn.in_proj_ba.weight",
        "w.linear_attn.out_proj.weight",
        "w.mlp.shared_expert.gate_up_proj.weight",
        "w.mlp.shared_expert.down_proj.weight",
    }
)
# the weights either kernel reads in place (the default of ``layer_weights``)
VIEW_WEIGHTS = FULL_VIEW_WEIGHTS | LINEAR_VIEW_WEIGHTS

STREAMS = 8192  # hyper-connection streams: 4 x 2048
MAILBOX_ALIGN = 256


def _native_dir() -> str:
    module = sys.modules.get("sgl_kernel.common_ops")
    if module is not None and getattr(module, "__file__", None):
        return os.path.dirname(module.__file__)
    import sgl_kernel
    from sgl_kernel import _arch

    return os.path.join(os.path.dirname(sgl_kernel.__file__), _arch.select_backend())


def load() -> bool:
    """Loads the host-op libraries once; False when this build has none
    (USE_MONO_DECODE, Xe2)."""
    global _loaded
    if _loaded is None:
        _loaded = False
        try:
            import sgl_kernel  # noqa: F401 -- registers the sgl_kernel namespace

            native = _native_dir()
            paths = [os.path.join(native, f"lib{name}.so") for name in _LIBRARIES]
            if all(os.path.exists(p) for p in paths):
                for path in paths:
                    torch.ops.load_library(path)
                _loaded = True
        except Exception:  # noqa: BLE001
            logger.exception(
                "sgl_kernel.monokernel.qwen4: loading the decode ops failed"
            )
    return _loaded


def is_available() -> bool:
    """Whether this build has the Qwen4 decode kernels (USE_MONO_DECODE, Xe2)."""
    return (
        load()
        and hasattr(torch.ops.sgl_kernel, "qwen4_full_run")
        and hasattr(torch.ops.sgl_kernel, "qwen4_full_rows_run")
    )


def is_supported(device: torch.device) -> bool:
    """Whether the kernels run on ``device``: an Xe2 (Battlemage) GPU with the 32
    Xe cores a launch keeps resident, one work-group each."""
    from sgl_kernel.utils import is_xe2_arch

    if not is_available() or device.type != "xpu" or not is_xe2_arch():
        return False
    index = device.index if device.index is not None else torch.xpu.current_device()
    props = torch.xpu.get_device_properties(index)
    cores = getattr(props, "gpu_subslice_count", None)
    if cores is None:
        cores = getattr(props, "gpu_eu_count", 0) // 8
    return cores >= 32


def full_sizes() -> dict:
    ops = torch.ops.sgl_kernel
    return dict(
        mailbox_bytes=int(ops.qwen4_full_mailbox_bytes()),
        num_inputs=int(ops.qwen4_full_num_inputs()),
    )


def linear_sizes() -> dict:
    ops = torch.ops.sgl_kernel
    return dict(
        scratch_floats=int(ops.qwen4_linear_scratch_floats()),
        mailbox_bytes=int(ops.qwen4_linear_mailbox_bytes()),
        num_inputs=int(ops.qwen4_linear_num_inputs()),
        health_word_index=int(ops.qwen4_linear_health_word_index()),
    )


def full_rows_sizes() -> dict:
    ops = torch.ops.sgl_kernel
    return dict(
        mailbox_bytes=int(ops.qwen4_full_rows_mailbox_bytes()),
        num_inputs=int(ops.qwen4_full_rows_num_inputs()),
        max_rows=int(ops.qwen4_full_rows_max_rows()),
    )


def linear_rows_sizes() -> dict:
    ops = torch.ops.sgl_kernel
    return dict(
        mailbox_bytes=int(ops.qwen4_linear_rows_mailbox_bytes()),
        num_ptrs=int(ops.qwen4_linear_rows_num_ptrs()),
        max_rows=int(ops.qwen4_linear_rows_max_rows()),
    )


def _round_up(n: int, to: int) -> int:
    return (n + to - 1) // to * to


def _serve_fd(srv, fd, n):
    for _ in range(n):
        c, _ = srv.accept()
        with c:
            socket.send_fds(c, [b"F"], [fd])


class MailboxPool:
    """The mailboxes of one rank's kernels: one zeroed IPC region of ``count``
    mailboxes of ``stride`` bytes (one for each layer's kernel instance), and the
    peer rank's region of the same size mapped through Level Zero IPC (the dma-buf
    fd travels over an abstract unix socket, SCM_RIGHTS; the names, pids and
    handles over the TP group's CPU group). Construction is collective."""

    def __init__(
        self, count: int, stride: int, rank: int, cpu_group, device: torch.device
    ):
        ops = torch.ops.sgl_kernel
        self.count = count
        self.stride = stride
        self.rank = rank
        self.index = (
            device.index if device.index is not None else torch.xpu.current_device()
        )
        total = count * stride
        self.own, own_fd, handle = ops.qwen4_full_ipc_alloc(total, self.index)
        name = "\0qwen4-%s-%d" % (uuid.uuid4().hex, rank)
        srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        srv.bind(name)
        srv.listen(2)
        records = [None, None]
        dist.all_gather_object(
            records,
            (name, os.getpid(), bytes(handle.numpy().tobytes())),
            group=cpu_group,
        )
        server = threading.Thread(target=_serve_fd, args=(srv, own_fd, 1), daemon=True)
        server.start()
        peer_name, peer_pid, peer_handle = records[1 - rank]
        client = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        client.connect(peer_name)
        _, fds, _, _ = socket.recv_fds(client, 16, 1)
        client.close()
        self._peer_fd = fds[0]
        self.peer = ops.qwen4_full_ipc_open(
            torch.frombuffer(bytearray(peer_handle), dtype=torch.uint8),
            self._peer_fd,
            peer_pid,
            self.index,
        )
        server.join()
        srv.close()
        dist.barrier(group=cpu_group)
        self._own_handle = handle

    def mailbox(self, i: int):
        """(own, peer) device addresses of mailbox ``i``."""
        if not 0 <= i < self.count:
            raise IndexError(f"mailbox {i} of {self.count}")
        return self.own + i * self.stride, self.peer + i * self.stride

    def close(self) -> None:
        ops = torch.ops.sgl_kernel
        torch.xpu.synchronize(self.index)
        ops.qwen4_full_ipc_close(self.peer)
        ops.qwen4_full_ipc_free(self.own, self._own_handle)
        os.close(self._peer_fd)


def mailbox_stride() -> int:
    """Bytes between two mailboxes of a pool (the largest of the kernels')."""
    return _round_up(
        max(
            full_sizes()["mailbox_bytes"],
            linear_sizes()["mailbox_bytes"],
            full_rows_sizes()["mailbox_bytes"],
            linear_rows_sizes()["mailbox_bytes"],
        ),
        MAILBOX_ALIGN,
    )


def _attribute(layer: torch.nn.Module, path: str) -> Any:
    obj: Any = layer
    for part in path.split("."):
        obj = getattr(obj, part)
    return obj


def layer_weight(
    layer: torch.nn.Module, name: str, device: torch.device, keep_view: bool = False
) -> torch.Tensor:
    """The tensor of a ``w.`` input: the layer's attribute, contiguous in its
    logical shape. A ``keep_view`` weight is left as the model holds it (both
    kernels read the transposed fp8 projections in place)."""
    value = _attribute(layer, name[2:])
    if not isinstance(value, torch.Tensor):  # a scalar the layer keeps as a number
        value = torch.tensor(
            1.0 if value is None else float(value), dtype=torch.float32, device=device
        )
    if value.device != device:
        raise ValueError(f"{name} is on {value.device}, not {device}")
    return value if keep_view or value.is_contiguous() else value.contiguous()


def layer_weights(
    layer: torch.nn.Module,
    names: Sequence[str],
    device: torch.device,
    keep_views: Optional[frozenset] = None,
) -> List[torch.Tensor]:
    """The ``w.`` tensors of ``names``; the projections of ``keep_views`` (default:
    ``VIEW_WEIGHTS``, every one a kernel reads in place) stay as the model holds them.
    """
    if keep_views is None:
        keep_views = VIEW_WEIGHTS
    return [
        layer_weight(layer, n, device, n in keep_views)
        for n in names
        if n.startswith("w.")
    ]


class FullLayer:
    """One QSA full-attention decoder layer's kernel instance on this rank: its
    own scratch (created here from the run-time shapes of the token-slot table and
    the compressed page table) and its own mailbox ``(own, peer)``.
    Collective: both ranks make the same instances in the same order, then
    synchronise on the TP group's CPU group before the first launch."""

    def __init__(
        self,
        weights: List[torch.Tensor],
        device: torch.device,
        rank: int,
        mailbox,
        slot_stride: int,
        page_table_width: int,
    ):
        assert len(weights) == FULL_STEP_INPUT, (len(weights), FULL_STEP_INPUT)
        self.weights = weights
        self.rank = rank
        index = device.index if device.index is not None else torch.xpu.current_device()
        mb_own, mb_peer = mailbox
        self.handle = int(
            torch.ops.sgl_kernel.qwen4_full_init(
                slot_stride, page_table_width, mb_own, mb_peer, rank, index
            )
        )
        # the layer's streams, as the kernel updates them in place
        self.state = torch.zeros(1, STREAMS, dtype=torch.bfloat16, device=device)
        self.caches: Optional[List[torch.Tensor]] = None

    def bind_caches(self, caches: List[torch.Tensor]) -> None:
        """k, v, the indexer's key state, rope positions and compressed keys
        (the pools' buffers: only pointers, safe during capture)."""
        self.caches = caches

    def __call__(self, hidden, positions, meta: List[torch.Tensor], out) -> None:
        self.state.copy_(hidden)
        inputs = [*self.weights, positions, hidden, self.state, *self.caches, *meta]
        torch.ops.sgl_kernel.qwen4_full_run(inputs, out, self.rank, self.handle)

    def status(self):
        """(launches, barrier counter, sticky fail code) of the instance's scratch;
        fail != 0: a bounded wait expired. Syncs the host."""
        return list(torch.ops.sgl_kernel.qwen4_full_read_ctrl(self.handle))

    def close(self) -> None:
        """Frees the instance's scratch (before the mailbox pool closes)."""
        torch.ops.sgl_kernel.qwen4_full_shutdown(self.handle)


class LinearLayer:
    """One gated-delta linear-attention decoder layer's kernel instance on this rank:
    its own zeroed scratch and its own mailbox ``(own, peer)``. It reads the
    streams the previous layer wrote and writes them in place into its own
    ``state`` (the kernel's state.residual) and ``out``."""

    def __init__(self, weights: List[torch.Tensor], device: torch.device, mailbox):
        assert len(weights) == LINEAR_STEP_INPUT, (len(weights), LINEAR_STEP_INPUT)
        self.weights = weights
        self.mb_own, self.mb_peer = mailbox
        self.scratch = torch.zeros(
            linear_sizes()["scratch_floats"], dtype=torch.float32, device=device
        )
        # the layer's streams, as the kernel writes them in place
        self.state = torch.zeros(1, STREAMS, dtype=torch.bfloat16, device=device)
        self.conv: Optional[torch.Tensor] = None
        self.ssm: Optional[torch.Tensor] = None

    def bind_states(self, conv: torch.Tensor, ssm: torch.Tensor) -> None:
        self.conv, self.ssm = conv, ssm

    def __call__(self, hidden, positions, state_idx, out) -> None:
        inputs = [
            *self.weights,
            hidden,
            positions,
            self.state,
            self.conv,
            self.ssm,
            state_idx,
        ]
        torch.ops.sgl_kernel.qwen4_linear_run(
            inputs, out, self.state, self.scratch, self.mb_own, self.mb_peer
        )

    def health(self) -> int:
        """The kernel's sticky health word (0: no bounded wait expired). Syncs the host."""
        word = linear_sizes()["health_word_index"]
        return int(self.scratch[word].view(torch.int32).item())

    def close(self) -> None:
        """Nothing to free: the scratch is a tensor."""


class FullRowsLayer:
    """One QSA full-attention decoder layer's multi-row kernel instance (2 to 8 rows
    per launch) on this rank: the inputs are the one-row kernel's, in the same order,
    with the cos/sin table as the fp32 production tensor; ``positions`` is the dense
    int64 ``[3, rows]`` block, the token-slot and page tables have a row per token.
    Its own scratch (sized for ``page_table_width``) and its own mailbox
    ``(own, peer)``. Collective, like ``FullLayer``."""

    def __init__(
        self,
        weights: List[torch.Tensor],
        device: torch.device,
        rank: int,
        mailbox,
        page_table_width: int,
    ):
        assert len(weights) == FULL_STEP_INPUT, (len(weights), FULL_STEP_INPUT)
        self.weights = weights
        self.rank = rank
        index = device.index if device.index is not None else torch.xpu.current_device()
        mb_own, mb_peer = mailbox
        self.max_rows = full_rows_sizes()["max_rows"]
        self.handle = int(
            torch.ops.sgl_kernel.qwen4_full_rows_init(
                page_table_width, mb_own, mb_peer, rank, index
            )
        )
        # the layer's streams, as the kernel updates them in place (the first ``rows`` rows)
        self.state = torch.zeros(
            self.max_rows, STREAMS, dtype=torch.bfloat16, device=device
        )
        self.caches: Optional[List[torch.Tensor]] = None

    def bind_caches(self, caches: List[torch.Tensor]) -> None:
        self.caches = caches

    def __call__(self, hidden, positions, meta: List[torch.Tensor], out) -> None:
        state = self.state[: hidden.shape[0]]
        state.copy_(hidden)
        inputs = [*self.weights, positions, hidden, state, *self.caches, *meta]
        torch.ops.sgl_kernel.qwen4_full_rows_run(inputs, out, self.rank, self.handle)

    def status(self):
        """(launches, barrier counter, sticky fail code) of the instance's scratch;
        fail != 0: a bounded wait expired. Syncs the host."""
        return list(torch.ops.sgl_kernel.qwen4_full_rows_read_ctrl(self.handle))

    def close(self) -> None:
        """Frees the instance's scratch (before the mailbox pool closes)."""
        torch.ops.sgl_kernel.qwen4_full_rows_shutdown(self.handle)
