"""Runtime of the Qwen4 MoE XPU monokernels: SGLang's loaded weights and pools ->
mono kernel launches. ``MonoQwen4.forward`` runs a routed decode step of 1 to 8 rows in
place of the model's forward: the embedding, the layer stack, the terminal read
of the hyper-connection streams and the model's own logits processor. Every
decoder layer, a QSA full-attention layer or a gated-delta linear-attention
layer, runs one mono kernel of its own (mixer, MoE with the shared
expert, both hyper-connection reads and writes and both TP all-reduces in the
kernel), with its own scratch and its own mailbox of the rank's pool:

- layer 0 takes the embedding widened into the streams outside the kernel (the
  model's own ``_widen_streams``);
- a PLE layer (layer 1 of the checkpoint) takes the n-gram embedding added to
  the streams before the kernel's attention read, as the model's own layer adds
  it (``_add_ple_embedding``);
- the last layer's streams go to the model's terminal read (``final_norm``).

A layer's kernel (``kernels[i]``, a ``RowDispatch``) is two kernel instances of its kind,
each with its own scratch and mailbox: a step of 1 row runs the one-row kernel, a
step of 2 to 8 rows the multi-row kernel (the row count is a run-time value of its
launch). The one-row full-attention kernel reads the layer's rotary cos/sin table in
bf16, the model's activation dtype, the multi-row one in fp32. The framework builds that
table in fp32 and replaces it with a bf16 copy at the first rotary call of its own
forward, which is after the kernels are built; the runtime asks the framework for the
bf16 table when it builds the kernels and takes it again at every step (``rope_table``);
the fp32 table is the framework's own where it keeps one, else the bf16 table widened
(``wide_rope_table``).

A step whose context is above the kernels' max context (``max_context``: the
spec's MAX_CONTEXT, lowered, never raised, by the env SGLANG_XPU_MONO_MAX_CONTEXT)
or whose rows are not in the spec's WIDTHS is not served: ``can_run_graph`` answers
False for it, the binding runs the model's own forward for it, eagerly, even where a
decode graph would have been replayed. The server's context length does not matter to
enabling the kernels."""

import logging
import os
from typing import Any, List, Optional

import torch

from ..failure import DEADLINE_ENV, FailureWatch, deadline_s
from ..peer import tp_agree
from . import ops
from .linear_decoder_layer import ELIGIBLE_ROWS, LinearDecoderLayerTP2
from .spec import MAX_CONTEXT, WIDTHS

logger = logging.getLogger(__name__)

# lowers the max context (the kernels' own is the ceiling)
MAX_CONTEXT_ENV = "SGLANG_XPU_MONO_MAX_CONTEXT"
# the most rows of a step a kernel serves (the row capacity of the slot and page tables)
MAX_ROWS = max(WIDTHS)
# the rows the multi-row kernels serve; a step of 1 row runs the one-row kernels
MULTI_ROWS = frozenset(ELIGIBLE_ROWS)
# the row stride of the token-slot tables the full-attention kernel is built for: the
# cached tokens and the one being decoded (a run-time shape of the kernel, fixed at init)
SLOT_WIDTH = MAX_CONTEXT + 1
# the kernel reads a compressed page of 16 compressed keys (a full page of 64 tokens at
# the compress ratio 4) per page-table entry
FULL_PAGE = 64
PAGE_TABLE_WIDTH = -(-SLOT_WIDTH // FULL_PAGE)
# the position of the rotary cos/sin table among the full-attention kernel's weights
ROPE_TABLE_INPUT = ops.FULL_INPUT_NAMES.index("w.rotary_emb.cos_sin_cache")


def max_context(environ: Optional[Any] = None) -> int:
    """The longest context (tokens of a request, the one being decoded included) a step
    runs the kernels at: the kernels' MAX_CONTEXT, lowered by the env
    SGLANG_XPU_MONO_MAX_CONTEXT when it is set; a value above MAX_CONTEXT does not raise it.
    """
    value = (os.environ if environ is None else environ).get(MAX_CONTEXT_ENV, "")
    if not str(value).strip():
        return MAX_CONTEXT
    try:
        lowered = int(str(value).strip())
    except ValueError:
        raise ValueError(f"{MAX_CONTEXT_ENV}={value!r} is not an integer") from None
    if lowered < 1:
        raise ValueError(f"{MAX_CONTEXT_ENV}={value!r} must be at least 1")
    return min(MAX_CONTEXT, lowered)


def _require(ok, message: str):
    """Raises (an assert would vanish under ``python -O``, leaving the outputs
    uninitialised) when a launch that the plan promised is refused."""
    if not ok:
        raise RuntimeError(message)


def _capturing() -> bool:
    """Whether SGLang is capturing a graph now (False outside SGLang)."""
    try:
        from sglang.srt.model_executor.runner_utils.capture_mode import (
            get_is_capture_mode,
        )
    except ImportError:
        return False
    return bool(get_is_capture_mode())


# Adapted from monokernel/qwen3_5/runtime.py, as is the layer/cache binding glue of
# MonoQwen4.
def _check_call(get_embedding, pp_proxy_tensors, extra: dict):
    """The model forward's other arguments: ``input_embeds`` is served, the
    rest is refused instead of ignored."""
    unsupported = [
        name
        for name, given in (
            ("get_embedding", bool(get_embedding)),
            ("pp_proxy_tensors", pp_proxy_tensors is not None),
            *((k, True) for k in extra),
        )
        if given
    ]
    _require(
        not unsupported,
        f"the monokernel forward does not serve {unsupported} (the model's own forward does)",
    )


def language_model(model: torch.nn.Module) -> torch.nn.Module:
    """The decoder stack (embed_tokens, layers, hyper_connection_mixer)."""
    return model.model


def layer_modules(model: torch.nn.Module) -> list:
    return list(language_model(model).layers)


def kernel_kinds(layers: list) -> list:
    """Per layer: 'full' (a QSA full-attention layer), 'linear' (a linear-attention
    layer) or None (the model's own layer: a layer whose output is captured)."""
    kinds = []
    for layer in layers:
        if getattr(layer, "_is_layer_to_capture", False):
            kinds.append(None)
        elif hasattr(layer, "qkv_proj") and hasattr(layer, "indexer"):
            kinds.append("full")
        elif hasattr(layer, "linear_attn"):
            kinds.append("linear")
        else:
            kinds.append(None)
    return kinds


def rope_table(layer: Any) -> torch.Tensor:
    """The layer's rotary cos/sin table as the one-row full-attention kernel reads it: bf16,
    the model's activation dtype, contiguous. The framework builds the table in fp32 and
    replaces it with a bf16 copy when its own forward first rotates a query (and with a
    longer one when a position needs more rows), so the table a layer holds when the
    kernels are built is not the one its forward reads afterwards. The conversion is the
    framework's own (``_match_cos_sin_cache_dtype`` of the layer's rotary embedding, a
    check only once the table is bf16), so the model's forward finds the same tensor.

    A rotary embedding may keep its table fp32 after that conversion (on XPU when the QSA
    indexer's fused prepare kernels read it, ``keep_cos_sin_cache_fp32``); its forward then
    reads a bf16 copy (``cos_sin_cache_as``), and so does the one-row kernel."""
    rotary = layer.rotary_emb
    match = getattr(rotary, "_match_cos_sin_cache_dtype", None)
    if match is not None:
        match(torch.empty(0, dtype=torch.bfloat16, device=rotary.cos_sin_cache.device))
    table = rotary.cos_sin_cache
    if table.dtype != torch.bfloat16:
        cast = getattr(rotary, "cos_sin_cache_as", None)
        table = cast(torch.bfloat16) if cast is not None else table.to(torch.bfloat16)
    return table if table.is_contiguous() else table.contiguous()


def wide_rope_table(layer: Any, narrow: torch.Tensor, widened: dict) -> torch.Tensor:
    """The layer's rotary cos/sin table as the multi-row full-attention kernel reads it:
    fp32. The framework's own table where the rotary embedding keeps it fp32 (no copy),
    else the bf16 ``narrow`` table widened once, kept in ``widened`` (the table of a layer
    is looked up again at every step, a graph capture must not allocate)."""
    table = layer.rotary_emb.cos_sin_cache
    if table.dtype == torch.float32 and table.is_contiguous():
        return table
    key = (narrow.data_ptr(), tuple(narrow.shape))
    held = widened.get(id(layer))
    if held is None or held[0] != key:
        held = (key, narrow.to(torch.float32))
        widened[id(layer)] = held
    return held[1]


def _first(*candidates) -> Optional[torch.Tensor]:
    """The first of the metadata fields the step has: the eager field or its
    cuda-graph twin."""
    for t in candidates:
        if t is not None and t.numel() > 0:
            return t
    return None


class RowDispatch:
    """The kernels of one decoder layer, by the rows of a step: a step of 1 row runs the
    one-row kernel (``one``), a step of 2 to 8 rows the multi-row kernel of the same
    layer kind (``many``). Called as a kernel is: the layer's streams, the positions, the
    attention metadata (full) or the state index (linear), the output buffer."""

    def __init__(self, one, many):
        self.one = one
        self.many = many

    def pick(self, rows: int):
        if rows == 1:
            return self.one
        _require(rows in MULTI_ROWS, f"no kernel for {rows} rows")
        return self.many

    def __call__(self, hidden, positions, extra, out) -> None:
        self.pick(hidden.shape[0])(hidden, positions, extra, out)

    def set_rope_tables(self, narrow: torch.Tensor, wide: torch.Tensor) -> None:
        self.one.weights[ROPE_TABLE_INPUT] = narrow
        self.many.weights[ROPE_TABLE_INPUT] = wide

    def bind_caches(self, caches: List[torch.Tensor]) -> None:
        self.one.bind_caches(caches)
        self.many.bind_caches(caches)

    def bind_states(self, conv: torch.Tensor, ssm: torch.Tensor) -> None:
        self.one.bind_states(conv, ssm)
        self.many.bind_states(conv, ssm)

    def link_fail_host(
        self, host: torch.Tensor, one_slot: int, many_slot: int, deadline: float
    ) -> None:
        self.one.link_fail_host(host, one_slot, deadline)
        self.many.link_fail_host(host, many_slot, deadline)

    def close(self) -> None:
        self.one.close()
        self.many.close()


class FailWatch(FailureWatch):
    """The fail-stop watch of the kernels' fail words: ``words`` is their pinned host
    copy, one int32 per kernel instance (0: no wait gave up, else the code of the first
    wait that did). ``slot_name(i)`` names instance i in the error."""

    def __init__(
        self, words: torch.Tensor, rank: int, deadline: float, slot_name, **kwargs
    ):
        self.slot_name = slot_name
        super().__init__(words, rank, deadline, lambda _: None, **kwargs)

    def failed(self) -> bool:
        return bool(torch.count_nonzero(self.words))

    def _describe(self) -> str:
        if self.message is None:
            codes = self.words.tolist()
            where = ", ".join(
                f"{self.slot_name(i)} (code {c})" for i, c in enumerate(codes) if c
            )
            self.message = (
                f"XPU monokernel: rank {self.rank}: a wait of a kernel gave up after "
                f"{self.deadline:g} s: {where}. The peer card stalled, or not all 32 "
                "work-groups of the kernel were resident (another workload on the card); "
                f"raise {DEADLINE_ENV} if the peer is only slow. The outputs of the failed "
                "step are not valid and the server stops."
            )
        return self.message


class MonoQwen4:
    """The built monokernels of one model on this rank (BuiltMonokernels)."""

    def __init__(self, model: torch.nn.Module, hf_config: Any, context: Any):
        from sglang.srt.runtime_context import get_parallel

        self.model = model
        self.lm = language_model(model)
        self.layers = layer_modules(model)
        self.kinds = kernel_kinds(self.layers)
        self.max_context = max_context()
        self.deadline = deadline_s(getattr(context, "deadline_s", None))
        group = get_parallel().tp_group
        self.rank = group.rank_in_group
        dev = next(model.parameters()).device
        self.device = dev
        self.mailboxes = None
        self.watch: Optional[FailWatch] = None
        self.widened_rope: dict = {}
        self.kernels: List[Any] = [None] * len(self.layers)
        ok = True
        try:
            # one mailbox per kernel instance, in one pool: the one-row kernel of layer i
            # takes mailbox i, its multi-row kernel mailbox n + i
            n = len(self.layers)
            self.mailboxes = ops.MailboxPool(
                2 * n, ops.mailbox_stride(), self.rank, group.cpu_group, dev
            )
            for i, (layer, kind) in enumerate(zip(self.layers, self.kinds)):
                if kind == "full":
                    weights = ops.layer_weights(layer, ops.FULL_INPUT_NAMES, dev)
                    # the tables the kernels read, converted here, outside any graph capture
                    narrow = rope_table(layer)
                    one = ops.FullLayer(
                        list(weights),
                        dev,
                        self.rank,
                        self.mailboxes.mailbox(i),
                        SLOT_WIDTH,
                        PAGE_TABLE_WIDTH,
                    )
                    many = ops.FullRowsLayer(
                        list(weights),
                        dev,
                        self.rank,
                        self.mailboxes.mailbox(n + i),
                        PAGE_TABLE_WIDTH,
                    )
                    self.kernels[i] = RowDispatch(one, many)
                    self.kernels[i].set_rope_tables(
                        narrow, wide_rope_table(layer, narrow, self.widened_rope)
                    )
                elif kind == "linear":
                    weights = ops.layer_weights(
                        layer, ops.LINEAR_INPUT_NAMES, dev, ops.LINEAR_VIEW_WEIGHTS
                    )
                    self.kernels[i] = RowDispatch(
                        ops.LinearLayer(list(weights), dev, self.mailboxes.mailbox(i)),
                        LinearDecoderLayerTP2(
                            list(weights), dev, self.mailboxes.mailbox(n + i)
                        ),
                    )
            # the host copy of every instance's fail word, slot = the instance's mailbox
            self.fail_host = torch.zeros(2 * n, dtype=torch.int32).pin_memory()
            for i, kernel in enumerate(self.kernels):
                if kernel is not None:
                    kernel.link_fail_host(self.fail_host, i, n + i, self.deadline)
        except Exception:
            ok = False
            logger.exception("XPU monokernel: building the layer kernels failed")
        # the agreement is also the barrier before the first launch of the kernels
        if not tp_agree(ok, group.cpu_group):
            raise RuntimeError(
                "XPU monokernel: a rank could not build the layer kernels (see its log)"
            )
        kinds = self.kinds
        self.watch = FailWatch(
            self.fail_host,
            self.rank,
            self.deadline,
            lambda s: f"layer {s % n} ({kinds[s % n]} attention, "
            f"{'one-row' if s < n else 'multi-row'} kernel)",
        )
        self.zero_i64 = torch.zeros(1, dtype=torch.int64, device=dev)
        # the rows' slot tables and compressed page tables, padded to the widths the kernel
        # was initialised for (the pools' tables are narrower or differ between a graph and
        # an eager step); only the leading columns are written, the rest stays zero
        self.slot_table = torch.zeros(
            MAX_ROWS, SLOT_WIDTH, dtype=torch.int32, device=dev
        )
        self.page_table = torch.zeros(
            MAX_ROWS, PAGE_TABLE_WIDTH, dtype=torch.int32, device=dev
        )
        self.bound: Optional[list] = (
            None  # the pools' pointers the kernels were bound for
        )
        self.active = [k is not None for k in self.kernels]
        logger.info(
            "XPU monokernel: %d layers (%d full-attention kernels, %d linear-attention kernels), "
            "%s, rows %s, max context %d (kernels' %d), wait deadline %g s",
            len(self.layers),
            self.kinds.count("full"),
            self.kinds.count("linear"),
            next(model.parameters()).dtype,
            list(WIDTHS),
            self.max_context,
            MAX_CONTEXT,
            self.deadline,
        )

    def can_run_graph(self, forward_batch: Any) -> bool:
        """Whether the kernels serve this step. False runs the model's own forward for
        the whole step, eagerly: a step that is not a decode step (a prefill or extend, a
        speculative step), whose rows are not in WIDTHS, or whose context is above
        ``max_context``. The context is read from the host copy of the sequence lengths;
        only a graph capture (not a real request) may come without it, any other step
        without it is refused."""
        if not forward_batch.forward_mode.is_decode():
            return False
        rows = int(forward_batch.batch_size)
        if rows not in WIDTHS:
            return False
        lengths = forward_batch.seq_lens_cpu
        if lengths is None:
            return _capturing()
        return int(lengths[:rows].max()) <= self.max_context

    can_run_step = can_run_graph

    def close(self) -> None:
        """Frees the kernels' state and the mailboxes (collective: the peer unmaps its view)."""
        if self.watch is not None:
            self.watch.close()
            self.watch = None
        if self.mailboxes is not None:
            for kernel in self.kernels:
                if kernel is not None:
                    kernel.close()
            self.mailboxes.close()
            self.mailboxes = None

    def _bind(self, backend: Any) -> None:
        """Binds the pools' K / V buffers, the indexer's pending state and
        compressed keys, and the linear-attention states (again if they moved:
        only pointers, no allocation, safe during capture), and hands each
        full-attention kernel the rotary table its layer holds now. A buffer the
        kernel cannot read in place leaves its layer to the model's own forward."""
        from sglang.srt.model_executor.forward_context import get_token_to_kv_pool

        pool = get_token_to_kv_pool()
        lin = getattr(backend, "linear_attn_backend", None)
        key = []
        for i, layer in enumerate(self.layers):
            kernel = self.kernels[i]
            if kernel is None:
                key.append(None)
                continue
            if self.kinds[i] == "full":
                narrow = rope_table(layer)
                kernel.set_rope_tables(
                    narrow, wide_rope_table(layer, narrow, self.widened_rope)
                )
                lid = layer.attn.layer_id
                caches = [
                    pool.get_key_buffer(lid),
                    pool.get_value_buffer(lid),
                    pool.get_qsa_key_state_buffer(lid),
                    pool.qsa_rope_position_buffer,
                    pool.get_qsa_compressed_k_buffer(lid),
                ]
            else:
                state = lin.state_layer_cache(layer.linear_attn.layer_id)
                caches = [state.conv[0], state.temporal]
            key.append(tuple(c.data_ptr() for c in caches))
            if self.bound is None or self.bound[i] != key[-1]:
                self.active[i] = all(c.is_contiguous() for c in caches)
                if not self.active[i]:
                    logger.warning(
                        "XPU monokernel: layer %d has a cache the kernel cannot read in place",
                        i,
                    )
                elif self.kinds[i] == "full":
                    kernel.bind_caches(caches)
                else:
                    kernel.bind_states(*caches)
        self.bound = key

    def _positions(
        self, positions: torch.Tensor, forward_batch: Any, rows: int
    ) -> torch.Tensor:
        """The three RoPE axes of the rows, int64 [3, rows] contiguous (a text step:
        the axes agree)."""
        if positions.ndim == 2:
            p = positions[:, :rows]
        elif getattr(forward_batch, "mrope_positions", None) is not None:
            p = forward_batch.mrope_positions[:, :rows]
        else:
            p = positions[:rows].view(1, rows).expand(3, rows)
        return p.to(torch.int64).contiguous()

    def _step_meta(
        self, full: Any, forward_batch: Any, rows: int
    ) -> Optional[List[torch.Tensor]]:
        """The attention metadata inputs of the full-attention kernel
        (FULL_INPUT_NAMES from meta.attn.sequence_lengths), or None when the step
        does not have them all (an eager step without a compression boundary):
        the full-attention layers then run the model's own forward, on every rank alike.
        """
        from sglang.srt.model_executor.forward_context import (
            get_req_to_token_pool,
            get_token_to_kv_pool,
        )

        md = full.forward_metadata
        if md is None:
            return None
        im = md.indexer_metadata
        cached = forward_batch.seq_lens_cpu
        if cached is not None and int(cached[:rows].max()) > self.max_context:
            return None
        pool = get_token_to_kv_pool()
        if pool.qsa_compressed_page_size * pool.qsa_compress_ratio != FULL_PAGE:
            return None
        write_locs = _first(im.write_locs, im.graph_write_locs)
        page_table = _first(im.decode_page_table, im.graph_compressed_page_table)
        lengths = _first(im.decode_lengths, im.graph_compressed_lengths)
        logical = _first(im.decode_logical_positions)
        ring_slots = _first(im.pending_ring_slots)
        group_locs = _first(im.compress_group_ring_locs, im.graph_ring_group_locs)
        needed = (write_locs, page_table, lengths, logical, ring_slots, group_locs)
        if (
            any(t is None or t.shape[0] < rows for t in needed)
            or md.row_req_pool_indices is None
        ):
            return None
        req_to_token = get_req_to_token_pool().req_to_token
        row_req = md.row_req_pool_indices[:rows]
        # the live requests' slots, as the graph replay of the model reads them, in the
        # table of the kernel's stride (the entries past the pool's width are never read:
        # the context is within max_context)
        width = min(req_to_token.shape[1], SLOT_WIDTH)
        self.slot_table[:rows, :width].copy_(
            req_to_token.index_select(0, row_req.long())[:, :width]
        )
        pages = min(page_table.shape[1], PAGE_TABLE_WIDTH)
        self.page_table[:rows, :pages].copy_(page_table[:rows, :pages])
        table = self.slot_table[:rows]

        def as_(t, dtype):
            return t[:rows].to(dtype).contiguous()

        out_loc = as_(forward_batch.out_cache_loc, torch.int64)
        return [
            as_(md.sequence_lengths, torch.int32),
            as_(md.token_to_batch_idx, torch.int32),
            table,
            as_(im.sequence_lengths, torch.int32),
            as_(im.token_to_batch_idx, torch.int32),
            table,
            out_loc,
            as_(row_req, torch.int64),
            as_(write_locs, torch.int32),
            self.zero_i64,  # compress_group_positions: not read by the kernel
            self.zero_i64,  # compress_sequence_ids: not read by the kernel
            self.page_table[:rows],
            as_(lengths, torch.int32),
            as_(logical, torch.int32),
            as_(ring_slots, torch.int64),
            as_(group_locs, torch.int64),
            as_(row_req, torch.int64),
            table,
            as_(forward_batch.seq_lens, torch.int64),
            out_loc,
        ]

    def _kernel_input(self, i: int, hidden, forward_batch, ple_batch):
        """The streams layer ``i``'s kernel reads, int bf16 [rows, 8192]. Layer 0 gets
        the embedding widened into the streams; a later layer the previous layer's
        output, completed. A PLE layer's n-gram embedding joins the streams here, as
        the model's own layer adds it before its attention read."""
        from sglang.srt.layers.layer_boundary.residual import batch as residual_batch

        layer = self.layers[i]
        if i == 0:
            hidden = layer._widen_streams(hidden)
        else:
            hidden = residual_batch.complete_output(hidden, forward_batch)
        if layer.ple is not None:
            layer._ple_forward_batch, layer._ple_batch = forward_batch, ple_batch
            try:
                hidden = layer._add_ple_embedding(hidden)
            finally:
                layer._ple_forward_batch = layer._ple_batch = None
        return hidden.contiguous()

    def forward(
        self,
        plan,
        input_ids,
        positions,
        forward_batch,
        input_embeds=None,
        get_embedding=False,
        pp_proxy_tensors=None,
        **kwargs,
    ):
        from sglang.srt.eplb.expert_distribution import (
            get_global_expert_distribution_recorder,
        )
        from sglang.srt.layers.aux_hidden_states import AuxHiddenStateList
        from sglang.srt.layers.layer_boundary.residual import batch as residual_batch
        from sglang.srt.layers.logits_processor import LogitsProcessorOutput
        from sglang.srt.model_executor.forward_context import get_attn_backend
        from sglang.srt.models.qwen4_exp import (
            _commit_ple_batch,
            _MixStreams,
            _prepare_ple_batch,
        )

        _check_call(get_embedding, pp_proxy_tensors, kwargs)
        rows = plan.key.rows
        _require(rows in WIDTHS, f"no kernel for {rows} rows")
        backend = get_attn_backend()
        full = getattr(backend, "full_attn_backend", backend)
        if not torch.xpu.is_current_stream_capturing():
            self.watch.check()  # a failed earlier step (eager; replayed graphs: the watch thread)
        self._bind(backend)
        meta = self._step_meta(full, forward_batch, rows)
        pos3 = self._positions(positions, forward_batch, rows)
        state_idx = None
        lm = self.lm
        layers = self.layers
        if input_embeds is None:
            hidden = lm.embed_tokens(input_ids[:rows])
        else:
            hidden = input_embeds[:rows]
        residual_batch.start(forward_batch)
        ple_batch = None
        if lm.has_ple:
            ple_batch = _prepare_ple_batch(
                input_ids=input_ids,
                forward_batch=forward_batch,
                ngram_size=lm.ple_ngram_size,
                ngram_eos_token_id=lm.ple_ngram_eos_token_id,
            )
        aux_hidden_states = AuxHiddenStateList()
        prepared_norm = None
        n = len(layers)
        for i in range(n):
            layer = layers[i]
            if i + 1 < n and layers[i + 1].ple is not None:
                layers[i + 1].ple.start_prefetch(
                    batch=ple_batch, forward_batch=forward_batch
                )
            kernel = self.kernels[i]
            if (
                kernel is not None
                and self.active[i]
                and (meta is not None or self.kinds[i] == "linear")
            ):
                streams = self._kernel_input(i, hidden, forward_batch, ple_batch)
                out = torch.empty(
                    rows, ops.STREAMS, dtype=torch.bfloat16, device=streams.device
                )
                if self.kinds[i] == "linear":
                    if state_idx is None:
                        state_idx = forward_batch_state_index(backend, rows)
                    kernel(streams, pos3, state_idx, out)
                else:
                    kernel(streams, pos3, meta, out)
                # the kernel wrote the streams: the next layer takes them written back
                residual_batch.set_written(out, forward_batch)
                hidden = out
                prepared_norm = None
                continue
            next_norm = None
            if i + 1 < n:
                if layers[i + 1].ple is None:
                    next_norm = layers[i + 1].attn_hyper_connection.hc_norm
            else:
                next_norm = lm.hyper_connection_mixer.hc_norm
            with (
                get_global_expert_distribution_recorder().with_current_layer(i),
                layer.hc_norms(prepared_norm, next_norm) as norms,
            ):
                hidden = layer(
                    positions=positions,
                    hidden_states=hidden,
                    forward_batch=forward_batch,
                    ple_batch=ple_batch,
                    captured_last_layer_outputs=(
                        aux_hidden_states
                        if getattr(layer, "_is_layer_to_capture", False)
                        else None
                    ),
                )
            prepared_norm = norms.output
        _commit_ple_batch(batch=ple_batch, forward_batch=forward_batch)
        hc_hidden = hidden
        hidden = residual_batch.final_norm(
            hidden, forward_batch, _MixStreams(lm.hyper_connection_mixer, prepared_norm)
        )
        if len(aux_hidden_states) == 0:
            output = self.model.logits_processor(
                input_ids, hidden, self.model.lm_head, forward_batch
            )
        else:
            output = self.model.logits_processor(
                input_ids, hidden, self.model.lm_head, forward_batch, aux_hidden_states
            )
        capture = forward_batch.capture_hidden_mode
        if (
            capture is not None
            and capture.need_capture()
            and isinstance(output, LogitsProcessorOutput)
        ):
            output.hidden_states = hc_hidden
        return output


def forward_batch_state_index(backend: Any, rows: int) -> torch.Tensor:
    """The linear-attention state slot of each row, int32 [rows]."""
    lmd = backend.linear_attn_backend.forward_metadata
    return lmd.mamba_cache_indices[:rows].to(torch.int32).contiguous()
