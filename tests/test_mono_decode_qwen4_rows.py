"""Checks of the multi-row (2 to 8 rows) Qwen4 MoE mono decode kernels and of the plugin
entry that serves them: one entry for the model, the one-row kernels for a step of 1 row,
the multi-row kernels of each layer kind (a QSA full-attention layer, a gated-delta
linear-attention layer) for a step of 2 to 8 rows, the model's own forward for any other
step.

No card is needed for:

* the spec is read as written: ``WIDTHS`` is the literal 1..8 and the device limits serve
  it, TP2 is among the limits, the max context is the literal 131072 and the requirement
  is the QSA attention backend;
* the runtime serves a decode step of 1 to 8 rows, refuses the others (no rows, more than
  8, a prefill or any step that is not a decode step) and a step above the max context,
  which the env SGLANG_XPU_MONO_MAX_CONTEXT lowers and never raises;
* a layer's kernel (``kernels[i]``) is called with the layer's streams first and the output
  buffer last, and takes the one-row kernel for 1 row and the multi-row kernel for 2 to 8;
* the positions a step hands the kernels are the dense int64 ``[3, rows]`` block;
* every op the python side calls is registered by a host source of the build, and the
  build links the multi-row linear kernel into its host library.

On two cards (TP2, one process per card, the mailboxes through Level Zero IPC), with the
synthetic layers and steps of mono_decode_qwen4_fixtures (see test_mono_decode_qwen4.py
for the gate and its basis), for every row count 2 to 8 and both layer kinds:

* a multi-row step matches the CPU reference (every row's streams and residual, every
  cache or state row it writes, no other row changed), bitwise equal on the two ranks,
  bitwise the same when launched again, with no bounded wait expired; a full-attention
  step is also checked with the eager, compacted write plan;
* every row of a multi-row step is, within the same gate, what the one-row kernel gives
  for that row as a step of its own (its streams and the cache or state rows it writes).
"""

import ast
import re
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from test_mono_decode_qwen4 import (
    SPEC_MAX_CONTEXT,
    _row_failures,
    cache_failures,
    launch_pair,
    make_step,
    reference_step,
    requires_cards,
    requires_ops,
    stream_failures,
    written_by_slot,
)

ROOT = Path(__file__).resolve().parents[1]
QWEN4_DIR = ROOT / "python" / "sgl_kernel" / "monokernel" / "qwen4"
NATIVE_DIR = ROOT / "src" / "sycl" / "models" / "qwen4" / "xe20"
SPEC_FILE = QWEN4_DIR / "spec.py"
ROWS = tuple(range(1, 9))
MULTI_ROWS = tuple(range(2, 9))
# the kernel's pointer list is its inputs, then the output, the residual and the two states
LINEAR_OUTPUT_PTRS = 4
HOST_SOURCES = (
    "qwen4_full_decode.cpp",
    "qwen4_linear_decode.cpp",
    "qwen4_full_rows.cpp",
    "qwen4_linear_rows.cpp",
)


def _spec_literal(name):
    """The value of a module-level assignment of the spec file, read without importing it."""
    for node in ast.parse(SPEC_FILE.read_text()).body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == name for t in node.targets
        ):
            return ast.literal_eval(node.value)
    raise AssertionError(f"spec.py has no {name}")


def test_the_spec_names_the_widths_and_the_max_context_as_literals():
    assert _spec_literal("WIDTHS") == ROWS
    assert _spec_literal("MAX_CONTEXT") == SPEC_MAX_CONTEXT


def test_the_spec_serves_the_widths_on_tp2_and_the_qsa_backend():
    pytest.importorskip("sglang.kernels.plugin_kernels.xpu.spec")
    from sgl_kernel.monokernel.qwen4 import spec

    limits = spec.SPEC.devices[spec.ISA]
    assert tuple(limits.widths) == ROWS
    assert 2 in limits.tp_sizes
    assert spec.SPEC.requires.attention_backends == frozenset({"qsa"})
    assert spec.SPEC.name == "qwen4_moe_35b_a3b_fp8"


def test_the_model_architecture_is_served_by_the_spec():
    pytest.importorskip("sglang.kernels.plugin_kernels.xpu.spec")
    from sgl_kernel.monokernel import plugin

    assert (
        plugin.SPECS["Qwen4MoeForConditionalGeneration"]
        == "sgl_kernel.monokernel.qwen4.spec:SPEC"
    )


def test_the_rows_one_kernel_serves_and_the_rows_the_multi_row_kernel_serves_make_the_widths():
    pytest.importorskip("sglang.kernels.plugin_kernels.xpu.spec")
    from sgl_kernel.monokernel.qwen4 import linear_decoder_layer, runtime, spec

    assert tuple(linear_decoder_layer.ELIGIBLE_ROWS) == MULTI_ROWS
    assert runtime.MULTI_ROWS == frozenset(MULTI_ROWS)
    assert {1} | set(runtime.MULTI_ROWS) == set(spec.WIDTHS)
    assert runtime.MAX_ROWS == max(spec.WIDTHS)


@requires_ops
def test_the_runtime_rows_are_the_kernels_rows():
    pytest.importorskip("sglang.kernels.plugin_kernels.xpu.spec")
    from sgl_kernel.monokernel.qwen4 import ops, runtime

    assert (
        runtime.MAX_ROWS
        == ops.full_rows_sizes()["max_rows"]
        == ops.linear_rows_sizes()["max_rows"]
    )
    assert len(ops.FULL_INPUT_NAMES) == ops.full_rows_sizes()["num_inputs"]
    assert (
        len(ops.LINEAR_INPUT_NAMES) + LINEAR_OUTPUT_PTRS
        == ops.linear_rows_sizes()["num_ptrs"]
    )


# ---- the per-step decision -------------------------------------------------------------


def _step(*, rows, lengths=None, decode=True):
    return SimpleNamespace(
        forward_mode=SimpleNamespace(is_decode=lambda: decode),
        batch_size=rows,
        seq_lens_cpu=(
            None if lengths is None else torch.tensor(lengths, dtype=torch.int64)
        ),
    )


def _runtime_with_max(limit):
    from sgl_kernel.monokernel.qwen4 import runtime

    mono = object.__new__(runtime.MonoQwen4)  # no model: only the step decision is read
    mono.max_context = limit
    return mono


def test_a_decode_step_of_one_to_eight_rows_is_served_and_the_others_are_refused(
    monkeypatch,
):
    pytest.importorskip("sglang.kernels.plugin_kernels.xpu.spec")
    from sglang.srt.model_executor.runner_utils import capture_mode

    mono = _runtime_with_max(SPEC_MAX_CONTEXT)
    monkeypatch.setattr(capture_mode, "is_capture_mode", True)  # no host lengths
    for rows in ROWS:
        assert mono.can_run_graph(_step(rows=rows, lengths=[8] * rows)), rows
        assert mono.can_run_step(_step(rows=rows, lengths=None)), rows
    monkeypatch.setattr(capture_mode, "is_capture_mode", False)
    assert not mono.can_run_graph(_step(rows=0, lengths=[]))
    assert not mono.can_run_graph(_step(rows=9, lengths=[8] * 9))
    # a prefill or extend step, a speculative verify step: not a plain decode step
    for rows in (1, 4):
        assert not mono.can_run_graph(
            _step(rows=rows, lengths=[8] * rows, decode=False)
        )


def test_a_step_is_refused_when_any_of_its_rows_is_above_the_max_context():
    pytest.importorskip("sglang.kernels.plugin_kernels.xpu.spec")
    limit = 33280
    mono = _runtime_with_max(limit)
    assert mono.can_run_graph(_step(rows=4, lengths=[1, limit, 7, 9]))
    assert not mono.can_run_graph(_step(rows=4, lengths=[1, 7, 9, limit + 1]))
    assert not mono.can_run_graph(_step(rows=2, lengths=[limit + 1, 1]))
    # the same runtime serves the next, shorter step again
    assert mono.can_run_graph(_step(rows=2, lengths=[limit, limit]))


def test_the_env_lowers_the_runtime_max_context_and_never_raises_it():
    pytest.importorskip("sglang.kernels.plugin_kernels.xpu.spec")
    from sgl_kernel.monokernel.qwen4 import runtime

    env = runtime.MAX_CONTEXT_ENV
    assert env == "SGLANG_XPU_MONO_MAX_CONTEXT"
    assert runtime.max_context({}) == SPEC_MAX_CONTEXT
    assert runtime.max_context({env: "4096"}) == 4096
    assert runtime.max_context({env: str(4 * SPEC_MAX_CONTEXT)}) == SPEC_MAX_CONTEXT
    with pytest.raises(ValueError):
        runtime.max_context({env: "not a number"})


# ---- a layer's kernel by the rows of a step ---------------------------------------------


class _Recorder:
    def __init__(self):
        self.calls = []

    def __call__(self, hidden, positions, extra, out):
        self.calls.append((hidden, positions, extra, out))


def test_a_layers_kernel_takes_the_one_row_kernel_for_one_row_and_the_multi_row_kernel_otherwise():
    pytest.importorskip("sglang.kernels.plugin_kernels.xpu.spec")
    from sgl_kernel.monokernel.qwen4 import ops, runtime

    one, many = _Recorder(), _Recorder()
    kernel = runtime.RowDispatch(one, many)
    for rows in ROWS:
        hidden = torch.zeros(rows, ops.STREAMS)
        out = torch.empty(rows, ops.STREAMS)
        kernel(hidden, "positions", "extra", out)
        served = one if rows == 1 else many
        assert served.calls[-1][0] is hidden
        assert served.calls[-1][1:3] == ("positions", "extra")
        assert served.calls[-1][3] is out
    assert len(one.calls) == 1
    assert len(many.calls) == len(MULTI_ROWS)
    with pytest.raises(RuntimeError):
        kernel(
            torch.zeros(9, ops.STREAMS),
            "positions",
            "extra",
            torch.empty(9, ops.STREAMS),
        )
    assert len(one.calls) + len(many.calls) == len(ROWS)


def test_the_positions_of_a_step_are_the_dense_int64_block_of_its_rows():
    pytest.importorskip("sglang.kernels.plugin_kernels.xpu.spec")
    from sgl_kernel.monokernel.qwen4 import runtime

    mono = object.__new__(runtime.MonoQwen4)
    batch = SimpleNamespace(mrope_positions=None)
    for rows in ROWS:
        flat = torch.arange(100, 100 + 16, dtype=torch.int32)
        got = mono._positions(flat, batch, rows)
        assert (
            got.dtype == torch.int64 and got.is_contiguous() and got.shape == (3, rows)
        )
        assert torch.equal(
            got, flat[:rows].to(torch.int64).view(1, rows).expand(3, rows)
        )
        axes = torch.arange(3 * 16, dtype=torch.int64).view(3, 16)
        got = mono._positions(axes, batch, rows)
        assert got.is_contiguous() and torch.equal(got, axes[:, :rows])


# ---- the build ------------------------------------------------------------------------


def _called_ops():
    """The names of the decode ops the python side calls."""
    names = set()
    for path in (QWEN4_DIR / "ops.py", QWEN4_DIR / "linear_decoder_layer.py"):
        names.update(re.findall(r"\bops\.sgl_kernel\.(qwen4_\w+)", path.read_text()))
        names.update(re.findall(r"\bops\.(qwen4_\w+)", path.read_text()))
    # a docstring's ``qwen4_full_*`` names a family of ops, not one
    return {name for name in names if not name.endswith("_")}


def test_every_op_the_python_side_calls_is_registered_by_a_host_source():
    registered = set()
    for source in HOST_SOURCES:
        registered.update(
            re.findall(r'm\.def\(\s*"(qwen4_\w+)', (NATIVE_DIR / source).read_text())
        )
    called = _called_ops()
    assert {"qwen4_full_rows_run", "qwen4_linear_rows_run"} <= called
    assert called <= registered, sorted(called - registered)


def test_the_host_libraries_are_loaded_and_the_linear_kernel_is_linked_into_its_host():
    ops_source = (QWEN4_DIR / "ops.py").read_text()
    for library in ("sgl-ops-sycl-qwen4_full_rows", "sgl-ops-sycl-qwen4_linear_rows"):
        assert f'"{library}"' in ops_source
    cmake = (ROOT / "src" / "CMakeLists.txt").read_text()
    assert re.search(
        r"target_link_libraries\(sgl-ops-sycl-qwen4_linear_rows\s+PUBLIC\s+sgl-ops-sycl-qwen4_linear_rows_kernel\)",
        cmake,
    )
    # the library of the kernel behind the C API is one source of its own
    assert (NATIVE_DIR / "linear_rows" / "qwen4_linear_rows_kernel.cpp").exists()


# ---- the multi-row kernels on two cards --------------------------------------------------

# (kind, rows, seed, step options); the full-attention steps alternate rows that
# complete a compression group and rows that do not, and one step has the eager,
# compacted write plan
MULTI_ROW_CASES = {
    **{f"full_{rows}": ("full", rows, 200 + rows, {}) for rows in MULTI_ROWS},
    "full_4_compacted_writes": ("full", 4, 304, {"compact_writes": True}),
    **{f"linear_{rows}": ("linear", rows, 400 + rows, {}) for rows in MULTI_ROWS},
}
# the cases whose rows are also launched one by one on the one-row kernel
PER_ROW_CASES = [name for name, case in MULTI_ROW_CASES.items() if not case[3]]


@pytest.fixture(scope="module")
def multi_row():
    names = list(MULTI_ROW_CASES)
    steps = {
        n: make_step(*MULTI_ROW_CASES[n][:3], **MULTI_ROW_CASES[n][3]) for n in names
    }
    jobs, index, per_row = [], {}, {}
    for n in names:
        index[n] = len(jobs)
        jobs.append(
            {
                "kind": MULTI_ROW_CASES[n][0],
                "kernel": "many",
                "step": steps[n],
                "repeat": True,
            }
        )
    for n in PER_ROW_CASES:
        per_row[n] = []
        for row in range(MULTI_ROW_CASES[n][1]):
            per_row[n].append(len(jobs))
            jobs.append(
                {
                    "kind": MULTI_ROW_CASES[n][0],
                    "kernel": "one",
                    "of": index[n],
                    "row": row,
                }
            )
    results = launch_pair(jobs)
    return {
        n: {
            "step": steps[n],
            "reference": reference_step(MULTI_ROW_CASES[n][0], steps[n]),
            "ranks": tuple(r[index[n]] for r in results),
            "rows": tuple([r[j] for j in per_row.get(n, [])] for r in results),
        }
        for n in names
    }


@requires_cards
@pytest.mark.parametrize("rank", [0, 1])
@pytest.mark.parametrize("case", list(MULTI_ROW_CASES))
def test_a_multi_row_step_matches_the_reference(multi_row, case, rank):
    c = multi_row[case]
    got, want = c["ranks"][rank], c["reference"]
    before = c["step"][rank]["in.hidden_states"]
    failures = stream_failures(got["out"], want["out"], before)
    failures += [
        f"residual {f}"
        for f in stream_failures(got["state"], want["state.residual"], before)
    ]
    failures += cache_failures(got["caches"], c["step"][rank], want["caches"][rank])
    assert not failures, failures


@requires_cards
@pytest.mark.parametrize("case", list(MULTI_ROW_CASES))
def test_a_multi_row_step_is_bitwise_equal_on_the_two_ranks(multi_row, case):
    a, b = multi_row[case]["ranks"]
    assert torch.equal(a["out"], b["out"])
    assert torch.equal(a["state"], b["state"])


@requires_cards
@pytest.mark.parametrize("rank", [0, 1])
@pytest.mark.parametrize("case", list(MULTI_ROW_CASES))
def test_a_multi_row_step_repeats_and_never_times_out(multi_row, case, rank):
    r = multi_row[case]["ranks"][rank]
    assert r["repeat_identical"]
    assert r.get("fail_code", 0) == 0
    assert r.get("health", 0) == 0


@requires_cards
@pytest.mark.parametrize("rank", [0, 1])
@pytest.mark.parametrize("case", PER_ROW_CASES)
def test_every_row_of_a_multi_row_step_is_what_the_one_row_kernel_gives(
    multi_row, case, rank
):
    c = multi_row[case]
    many = c["ranks"][rank]
    step = c["step"][rank]
    failures = []
    for row, one in enumerate(c["rows"][rank]):
        assert one.get("fail_code", 0) == 0 and one.get("health", 0) == 0, row
        before = step["in.hidden_states"][row : row + 1]
        # stream_failures names the slice's only row "row 0"
        failures += [
            f.replace("row 0", f"row {row}", 1)
            for f in stream_failures(many["out"][row : row + 1], one["out"], before)
        ]
        failures += [
            "residual " + f.replace("row 0", f"row {row}", 1)
            for f in stream_failures(many["state"][row : row + 1], one["state"], before)
        ]
        # the cache or state rows this row writes, as the one-row kernel wrote them
        for name in one["caches"]:
            mine = written_by_slot(many["caches"], name)
            for slot, value in written_by_slot(one["caches"], name).items():
                failures += _row_failures(name, slot, mine[slot], value)
    assert not failures, failures
