"""Checks of the rotary cos/sin table a full-attention kernel reads (``rope_table``,
``wide_rope_table``). No card is needed: the layers and their rotary embeddings are
stand-ins.

The one-row kernel reads the table as bf16, the multi-row kernel as fp32. The framework
builds it in fp32 and replaces it with a bf16 tensor at the first rotary call of the
model's forward, which comes after the kernels are built, so a table captured at build
time is not the one the model reads, and a kernel reading it would compute different
full-attention layers than the model's own forward.

* the table the runtime hands the one-row kernel is bf16, contiguous, equal to the layer's
  table cast to bf16, and the very tensor the layer's rotary embedding holds
  afterwards (the model's forward finds it already converted);
* the table the multi-row kernel reads is fp32: the rotary embedding's own where it keeps
  one (no copy), else the bf16 table widened, once for a table, not at every step;
* a table the framework replaces later (a longer one) reaches the kernels at the next step;
* every step binds the table again; a layer without the framework's conversion is cast;
* the table is one of the kernel's weights, at its place among the inputs.
"""

from types import SimpleNamespace

import pytest
import torch

try:
    import sglang.kernels.plugin_kernels.xpu.spec  # noqa: F401
    from sglang.srt.model_executor import forward_context
except ImportError:
    forward_context = None
    ops = None
    runtime = None
    _HAS_SGLANG = False
else:
    from sgl_kernel.monokernel.qwen4 import ops, runtime

    _HAS_SGLANG = True

pytestmark = pytest.mark.skipif(
    not _HAS_SGLANG,
    reason="requires sglang (sglang.kernels.plugin_kernels.xpu.spec and forward_context)",
)

ROWS = 16
HALF_DIM = 8


def _table(rows: int = ROWS) -> torch.Tensor:
    """An fp32 table whose values bf16 cannot hold exactly (a cast changes them)."""
    return torch.linspace(-1.0, 1.0, rows * HALF_DIM, dtype=torch.float32).view(
        rows, HALF_DIM
    )


class _Rotary:
    """The framework's rotary embedding as far as the table goes: an fp32 buffer that
    ``_match_cos_sin_cache_dtype`` replaces with a new tensor of the query's dtype."""

    def __init__(self):
        self.cos_sin_cache = _table()

    def _match_cos_sin_cache_dtype(self, query):
        if (
            self.cos_sin_cache.dtype != query.dtype
            or self.cos_sin_cache.device != query.device
        ):
            self.cos_sin_cache = self.cos_sin_cache.to(
                device=query.device, dtype=query.dtype
            )

    def grow(self, rows: int):
        """A position beyond the table: the framework builds a longer one (in bf16 once the
        model's forward has run)."""
        self.cos_sin_cache = _table(rows).to(torch.bfloat16)


class _KeptRotary(_Rotary):
    """A rotary embedding that keeps its table fp32 (``keep_cos_sin_cache_fp32``): its
    forward reads a bf16 copy of it."""

    def _match_cos_sin_cache_dtype(self, query):
        pass

    def cos_sin_cache_as(self, dtype):
        return self.cos_sin_cache.to(dtype)


class _PlainRotary:
    """A rotary embedding without the framework's conversion: only the buffer."""

    def __init__(self):
        self.cos_sin_cache = _table()


def _query():
    return torch.empty(0, dtype=torch.bfloat16)


def test_the_table_is_one_of_the_full_attention_kernels_weights():
    names = ops.FULL_INPUT_NAMES
    assert runtime.ROPE_TABLE_INPUT == names.index("w.rotary_emb.cos_sin_cache")
    # the kernel's weights come first among its inputs; the table is one of them
    assert names[runtime.ROPE_TABLE_INPUT].startswith("w.")


def test_the_kernels_are_built_with_and_bound_to_the_table():
    # a build and every step ask for the table of the layer as it is then
    assert "rope_table" in runtime.MonoQwen4.__init__.__code__.co_names
    assert "rope_table" in runtime.MonoQwen4._bind.__code__.co_names
    assert "wide_rope_table" in runtime.MonoQwen4.__init__.__code__.co_names
    assert "wide_rope_table" in runtime.MonoQwen4._bind.__code__.co_names


def test_the_table_is_bf16_contiguous_and_the_one_the_model_reads_afterwards():
    rotary = _Rotary()
    fp32 = rotary.cos_sin_cache
    layer = SimpleNamespace(rotary_emb=rotary)

    table = runtime.rope_table(layer)

    assert table.dtype == torch.bfloat16
    assert table.is_contiguous()
    assert torch.equal(table, fp32.to(torch.bfloat16))
    # the cast changes the values, so the fp32 table was not what the kernel would read
    assert not torch.equal(table.float(), fp32)
    # the model's own first rotary call finds the table converted: it does not replace it
    rotary._match_cos_sin_cache_dtype(_query())
    assert rotary.cos_sin_cache.data_ptr() == table.data_ptr()


def test_a_table_the_framework_replaced_is_taken_again():
    rotary = _Rotary()
    layer = SimpleNamespace(rotary_emb=rotary)
    first = runtime.rope_table(layer)

    rotary.grow(2 * ROWS)
    second = runtime.rope_table(layer)

    assert second.shape == (2 * ROWS, HALF_DIM)
    assert second.data_ptr() == rotary.cos_sin_cache.data_ptr()
    assert second.data_ptr() != first.data_ptr()
    assert torch.equal(second, _table(2 * ROWS).to(torch.bfloat16))


def test_a_layer_without_the_framework_conversion_gets_a_cast_table():
    rotary = _PlainRotary()
    layer = SimpleNamespace(rotary_emb=rotary)

    table = runtime.rope_table(layer)

    assert table.dtype == torch.bfloat16
    assert table.is_contiguous()
    assert torch.equal(table, rotary.cos_sin_cache.to(torch.bfloat16))


def test_the_wide_table_is_the_frameworks_fp32_table_where_it_keeps_one():
    rotary = _KeptRotary()
    layer = SimpleNamespace(rotary_emb=rotary)
    narrow = runtime.rope_table(layer)
    assert narrow.dtype == torch.bfloat16

    wide = runtime.wide_rope_table(layer, narrow, {})

    # no copy: the rotary embedding's own fp32 bits
    assert wide.data_ptr() == rotary.cos_sin_cache.data_ptr()
    assert torch.equal(wide, _table())


def test_the_wide_table_is_the_bf16_table_widened_once_per_table():
    rotary = _Rotary()
    layer = SimpleNamespace(rotary_emb=rotary)
    widened = {}
    narrow = runtime.rope_table(layer)

    wide = runtime.wide_rope_table(layer, narrow, widened)

    assert wide.dtype == torch.float32
    assert wide.is_contiguous()
    assert torch.equal(wide, narrow.float())
    # asked again at the next step: the same tensor, nothing allocated
    assert runtime.wide_rope_table(layer, runtime.rope_table(layer), widened) is wide
    # a table the framework replaced is widened again
    rotary.grow(2 * ROWS)
    longer = runtime.wide_rope_table(layer, runtime.rope_table(layer), widened)
    assert longer is not wide
    assert torch.equal(longer, _table(2 * ROWS).to(torch.bfloat16).float())


class _Kernel:
    """A full-attention kernel stand-in: its weights list and the caches bound to it."""

    def __init__(self):
        self.weights = [None] * len(ops.FULL_INPUT_NAMES)
        self.caches = None

    def bind_caches(self, caches):
        self.caches = list(caches)


class _Pool:
    """The token-to-KV pool as far as ``_bind`` reads it."""

    qsa_rope_position_buffer = torch.zeros(4, dtype=torch.int64)

    def get_key_buffer(self, layer_id):
        return torch.zeros(4)

    def get_value_buffer(self, layer_id):
        return torch.zeros(4)

    def get_qsa_key_state_buffer(self, layer_id):
        return torch.zeros(4)

    def get_qsa_compressed_k_buffer(self, layer_id):
        return torch.zeros(4)


def _bound_runtime(rotary):
    mono = object.__new__(runtime.MonoQwen4)
    mono.layers = [SimpleNamespace(rotary_emb=rotary, attn=SimpleNamespace(layer_id=3))]
    mono.kinds = ["full"]
    # the layer's one-row and multi-row kernels
    mono.kernels = [runtime.RowDispatch(_Kernel(), _Kernel())]
    mono.widened_rope = {}
    mono.active = [True]
    mono.bound = None
    return mono


def test_every_step_binds_the_current_table_to_the_kernels(monkeypatch):
    monkeypatch.setattr(forward_context, "get_token_to_kv_pool", lambda: _Pool())
    rotary = _Rotary()
    mono = _bound_runtime(rotary)
    kernel = mono.kernels[0]
    backend = SimpleNamespace()

    mono._bind(backend)

    bound = kernel.one.weights[runtime.ROPE_TABLE_INPUT]
    assert bound.dtype == torch.bfloat16
    assert bound.data_ptr() == rotary.cos_sin_cache.data_ptr()
    wide = kernel.many.weights[runtime.ROPE_TABLE_INPUT]
    assert wide.dtype == torch.float32
    assert torch.equal(wide, bound.float())
    assert kernel.one.caches is not None and kernel.many.caches is not None

    # the framework replaced the table between two steps
    rotary.grow(2 * ROWS)
    mono._bind(backend)

    rebound = kernel.one.weights[runtime.ROPE_TABLE_INPUT]
    assert rebound.data_ptr() == rotary.cos_sin_cache.data_ptr()
    assert torch.equal(rebound, _table(2 * ROWS).to(torch.bfloat16))
    rewide = kernel.many.weights[runtime.ROPE_TABLE_INPUT]
    assert torch.equal(rewide, rebound.float())
