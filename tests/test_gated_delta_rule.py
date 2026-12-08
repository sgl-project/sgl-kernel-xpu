"""Tests for ``torch.ops.sgl_kernel.gated_delta_rule``: the standalone GDN
recurrent op for plain (non-spec) prefill/decode -- the SSM-only half of
what the fused ``gdn_attention`` op does internally after conv1d.

Unlike ``gated_delta_rule_verify`` (spec-decode/verify, never mutates the
committed ``ssm_state`` pool), this op is the "commit directly" convention
used by ordinary prefill/decode: ``ssm_state`` is read from and written back
to in place at the rows named by ``cache_indices``, exactly mirroring
CUDA/Triton/NPU/CPU's plain (non-spec) GDN kernels.

The reference implementation below is the same sequential gated delta-rule
recurrence used by ``tests/test_gated_delta_rule_verify.py`` and
``tests/gdn_reference.py`` (independently re-derived, cross-checked against
both the chunked/parallel and sequential/decode SYCL kernel formulations),
generalized here to variable-per-sequence lengths via ``query_start_loc``
(matching plain prefill/decode, as opposed to verify's fixed
``num_spec_tokens``-per-request layout).
"""

import json

import pytest
import sgl_kernel  # noqa: F401  registers torch.ops.sgl_kernel.gated_delta_rule
import torch
import torch.nn.functional as F

pytestmark = pytest.mark.skipif(
    not torch.xpu.is_available()
    or not hasattr(torch.ops.sgl_kernel, "gated_delta_rule"),
    reason="Requires Intel XPU build with gated_delta_rule op",
)

NUM_K_HEADS = 16
NUM_V_HEADS = 32
HEAD_K_DIM = 128
HEAD_V_DIM = 128
L2NORM_EPS = 1e-6


def _tolerances(dtype, state_dtype, *, chunk_output=False):
    """Budget BF16/FP16 quantization of products and recurrent state separately.

    BF16 unit roundoff is 2**-8; the FP32-state path budgets about five
    roundoffs relatively and 2.5 absolutely. Quantized state needs eight
    roundoffs relatively and thirteen absolutely. FP16 retains the existing
    twenty-roundoff budget. Chunk/sequential output comparison halves atol.
    """
    if dtype == torch.float16:
        return dict(rtol=1e-2, atol=1e-2)
    if dtype == torch.bfloat16 and state_dtype == torch.float32:
        return dict(rtol=2e-2, atol=5e-3 if chunk_output else 1e-2)
    return dict(rtol=3e-2, atol=5e-2)


def _reference(
    q,
    k,
    v,
    b,
    a,
    A_log,
    dt_bias,
    ssm_state,
    query_start_loc,
    cache_indices,
    has_initial_state=None,
):
    """Sequential reference matching the kernel's per-step recurrence,
    generalized to variable-length sequences (arbitrary mix of
    prefill/decode) via ``query_start_loc``.

    Returns ``(core_attn_out, ssm_state_new)`` in local-token order (i.e.
    NOT accounting for any ``token_indx`` remap -- callers that use
    ``token_indx`` should compare against a ``token_indx``-scattered view of
    this function's output).
    """
    device = q.device
    dtype = torch.float32
    batch_size = query_start_loc.numel() - 1
    total, nk, hk = q.shape
    nv, hv = v.shape[1], v.shape[2]
    kv_ratio = nv // nk

    q32, k32, v32 = q.to(dtype), k.to(dtype), v.to(dtype)
    b32, a32 = b.to(dtype), a.to(dtype)

    q_norm = (
        q32 * torch.rsqrt(q32.pow(2).sum(-1, keepdim=True) + L2NORM_EPS) * (hk**-0.5)
    )
    k_norm = k32 * torch.rsqrt(k32.pow(2).sum(-1, keepdim=True) + L2NORM_EPS)
    q_exp = q_norm.repeat_interleave(kv_ratio, dim=1)  # [total, nv, hk]
    k_exp = k_norm.repeat_interleave(kv_ratio, dim=1)  # [total, nv, hk]

    beta = torch.sigmoid(b32)  # [total, nv]
    decay = torch.exp(
        -torch.exp(A_log.to(dtype)) * F.softplus(a32 + dt_bias.to(dtype))
    )  # [total, nv]

    core_attn_out = torch.zeros(total, nv, hv, dtype=dtype, device=device)
    ssm_state_new = ssm_state.to(dtype).clone()

    for n in range(batch_size):
        s, e = int(query_start_loc[n]), int(query_start_loc[n + 1])
        cache_idx = int(cache_indices[n])
        seeded = has_initial_state is None or bool(has_initial_state[n])
        if seeded:
            S = ssm_state_new[cache_idx].clone()  # [nv, hv, hk]
        else:
            S = torch.zeros(nv, hv, hk, dtype=dtype, device=device)
        for t in range(s, e):
            k_t, q_t, v_t = k_exp[t], q_exp[t], v32[t]
            beta_t, decay_t = beta[t], decay[t]

            readout = torch.matmul(S, k_t.unsqueeze(-1)).squeeze(-1)  # [nv, hv]
            delta = beta_t.unsqueeze(-1) * (v_t - decay_t.unsqueeze(-1) * readout)
            S = decay_t.unsqueeze(-1).unsqueeze(-1) * S + delta.unsqueeze(
                -1
            ) * k_t.unsqueeze(-2)
            core_attn_out[t] = torch.matmul(S, q_t.unsqueeze(-1)).squeeze(-1)
        ssm_state_new[cache_idx] = S

    return core_attn_out, ssm_state_new


def _make_inputs(
    seq_lens,
    dtype,
    device,
    nk=NUM_K_HEADS,
    nv=NUM_V_HEADS,
    has_initial_state=None,
):
    hk, hv = HEAD_K_DIM, HEAD_V_DIM
    batch_size = len(seq_lens)
    total = sum(seq_lens)
    cache_bs = max(64, batch_size * 2)

    g = torch.Generator(device=device).manual_seed(0)
    rnd = lambda *s: torch.randn(*s, dtype=dtype, device=device, generator=g)

    q = rnd(total, nk, hk)
    k = rnd(total, nk, hk)
    v = rnd(total, nv, hv)
    b = rnd(total, nv)
    a = rnd(total, nv)
    A_log = torch.randn(nv, dtype=torch.float32, device=device, generator=g)
    dt_bias = rnd(nv)
    ssm_state = rnd(cache_bs, nv, hv, hk)

    cpu_g = torch.Generator(device="cpu").manual_seed(0)
    cache_indices = (
        torch.randperm(cache_bs, generator=cpu_g)[:batch_size]
        .to(torch.int32)
        .to(device)
    )

    query_start_loc = torch.zeros(batch_size + 1, dtype=torch.int32, device=device)
    query_start_loc[1:] = torch.cumsum(
        torch.tensor(seq_lens, dtype=torch.int32, device=device), dim=0
    )

    has_initial_state_t = None
    if has_initial_state is not None:
        has_initial_state_t = torch.tensor(
            has_initial_state, dtype=torch.bool, device=device
        )

    core_attn_out = torch.zeros(total, nv, hv, dtype=dtype, device=device)

    return dict(
        q=q,
        k=k,
        v=v,
        b=b,
        a=a,
        A_log=A_log,
        dt_bias=dt_bias,
        ssm_state=ssm_state,
        query_start_loc=query_start_loc,
        cache_indices=cache_indices,
        has_initial_state=has_initial_state_t,
        core_attn_out=core_attn_out,
    )


def _run_op(i, token_indx=None, *, num_prefills=None, num_decodes=0, synchronize=True):
    torch.ops.sgl_kernel.gated_delta_rule(
        i["core_attn_out"],
        i["q"],
        i["k"],
        i["v"],
        i["b"],
        i["a"],
        i["A_log"],
        i["dt_bias"],
        i["ssm_state"],
        i["query_start_loc"],
        token_indx,
        i["cache_indices"],
        i["has_initial_state"],
        # Pass num_prefills matching query_start_loc so pure-prefill batches
        # with total tokens >= gdn::kChunkMinTokens dispatch to the chunk path
        # (single- or multi-sequence), while shorter batches use the sequential
        # kernel.
        i["query_start_loc"].numel() - 1 if num_prefills is None else num_prefills,
        num_decodes,
    )
    if synchronize:
        torch.xpu.synchronize()


@pytest.mark.parametrize("length", [0, 64, 1024])
@pytest.mark.parametrize("metadata", ["cache_indices", "has_initial_state"])
@pytest.mark.parametrize("caller_num_prefills", [1, 2])
def test_undersized_metadata_rejected(length, metadata, caller_num_prefills):
    inputs = _make_inputs(
        [length, length],
        torch.bfloat16,
        torch.device("xpu"),
        nk=4,
        nv=12,
        has_initial_state=[True, True],
    )
    inputs["ssm_state"] = inputs["ssm_state"].float()
    inputs[metadata] = inputs[metadata][:1]
    with pytest.raises(RuntimeError, match=metadata):
        _run_op(inputs, num_prefills=caller_num_prefills)


@pytest.mark.parametrize(
    "metadata", ["query_start_loc", "cache_indices", "has_initial_state"]
)
def test_decode_metadata_rejected(metadata):
    inputs = _make_inputs(
        [1, 1],
        torch.bfloat16,
        torch.device("xpu"),
        nk=4,
        nv=12,
        has_initial_state=[True, True],
    )
    inputs[metadata] = inputs[metadata][:-1]
    with pytest.raises(RuntimeError, match=metadata):
        _run_op(inputs, num_prefills=0, num_decodes=2)


@pytest.mark.parametrize("count", [-1, 2**31, 2**63 - 1])
@pytest.mark.parametrize("field", ["num_prefills", "num_decodes"])
def test_invalid_counts_rejected(count, field):
    inputs = _make_inputs([1], torch.bfloat16, torch.device("xpu"), nk=4, nv=12)
    with pytest.raises(RuntimeError, match="num_prefills and num_decodes"):
        _run_op(inputs, **{field: count})


@pytest.mark.parametrize("head_v_dim", [0, 6])
def test_invalid_head_v_dim_rejected(head_v_dim):
    inputs = _make_inputs([64], torch.bfloat16, torch.device("xpu"), nk=4, nv=12)
    inputs["v"] = inputs["v"][:, :, :head_v_dim].contiguous()
    inputs["core_attn_out"] = inputs["core_attn_out"][:, :, :head_v_dim].contiguous()
    inputs["ssm_state"] = inputs["ssm_state"][:, :, :head_v_dim].contiguous()
    with pytest.raises(RuntimeError, match="head_v_dim"):
        _run_op(inputs)


@pytest.mark.parametrize(
    "seq_lens", [[0, 512], [512, 0], [256, 0, 256], [0, 64], [0, 0]]
)
@pytest.mark.parametrize("seeded", [False, True, None])
def test_empty_sequence_state_matches_reference(seq_lens, seeded):
    inputs = _make_inputs(
        seq_lens,
        torch.bfloat16,
        torch.device("xpu"),
        nk=4,
        nv=12,
        has_initial_state=None if seeded is None else [seeded] * len(seq_lens),
    )
    inputs["ssm_state"] = inputs["ssm_state"].float()
    before = inputs["ssm_state"].clone()
    ref_out, ref_state = _reference(
        inputs["q"],
        inputs["k"],
        inputs["v"],
        inputs["b"],
        inputs["a"],
        inputs["A_log"],
        inputs["dt_bias"],
        before,
        inputs["query_start_loc"],
        inputs["cache_indices"],
        inputs["has_initial_state"],
    )
    _run_op(inputs)
    tolerance = _tolerances(inputs["q"].dtype, inputs["ssm_state"].dtype)
    torch.testing.assert_close(inputs["core_attn_out"].float(), ref_out, **tolerance)
    for sequence, length in enumerate(seq_lens):
        row = int(inputs["cache_indices"][sequence])
        if length == 0:
            torch.testing.assert_close(
                inputs["ssm_state"][row], ref_state[row], rtol=0, atol=0
            )
        else:
            torch.testing.assert_close(
                inputs["ssm_state"][row], ref_state[row], **tolerance
            )


@pytest.mark.parametrize("length", [64, 512, 517])
def test_graph_capture_replay(length):
    inputs = _make_inputs(
        [length],
        torch.bfloat16,
        torch.device("xpu"),
        nk=4,
        nv=12,
        has_initial_state=[False],
    )
    inputs["ssm_state"] = inputs["ssm_state"].float()
    _run_op(inputs)
    graph = torch.xpu.XPUGraph()
    with torch.xpu.graph(graph):
        _run_op(inputs, synchronize=False)
    for scale in (0.5, 1.5):
        inputs["v"].mul_(scale)
        expected = {
            key: value.clone() if isinstance(value, torch.Tensor) else value
            for key, value in inputs.items()
        }
        _run_op(expected)
        graph.replay()
        torch.xpu.synchronize()
        torch.testing.assert_close(
            inputs["core_attn_out"], expected["core_attn_out"], rtol=0, atol=0
        )
        torch.testing.assert_close(
            inputs["ssm_state"], expected["ssm_state"], rtol=0, atol=0
        )


@pytest.mark.parametrize(
    "length,seeded",
    [(2048, None), (2048, True), (2053, True), (8192, False)],
    ids=["seed-off", "seed-on", "ragged-seed-on", "long-seed-off"],
)
@pytest.mark.parametrize("strided_gates", [False, True])
def test_long_prefill_matches_sequential_without_mutating_inputs(
    length, seeded, strided_gates
):
    inputs = _make_inputs(
        [length],
        torch.bfloat16,
        torch.device("xpu"),
        nk=4,
        nv=12,
        has_initial_state=None if seeded is None else [seeded],
    )
    inputs["ssm_state"] = inputs["ssm_state"].float()
    if strided_gates:
        packed_gates = torch.cat((inputs["b"], inputs["a"]), dim=1)
        inputs["b"], inputs["a"] = packed_gates.chunk(2, dim=1)
    expected = {
        key: value.clone() if isinstance(value, torch.Tensor) else value
        for key, value in inputs.items()
    }
    original = {key: inputs[key].clone() for key in ("q", "k", "v", "a", "b")}
    identity = torch.arange(length, device="xpu", dtype=torch.int32)
    # Compare chunk path against both the sequential bf16 kernel and the
    # independent fp32 reference on output and final state.
    _run_op(expected, token_indx=identity)
    ssm_state_before = inputs["ssm_state"].clone()
    _run_op(inputs)
    torch.testing.assert_close(
        inputs["core_attn_out"],
        expected["core_attn_out"],
        **_tolerances(inputs["q"].dtype, inputs["ssm_state"].dtype, chunk_output=True),
    )
    torch.testing.assert_close(
        inputs["ssm_state"],
        expected["ssm_state"],
        **_tolerances(inputs["q"].dtype, inputs["ssm_state"].dtype),
    )
    ref_out, ref_state = _reference(
        inputs["q"],
        inputs["k"],
        inputs["v"],
        inputs["b"],
        inputs["a"],
        inputs["A_log"],
        inputs["dt_bias"],
        ssm_state_before,
        inputs["query_start_loc"],
        inputs["cache_indices"],
        has_initial_state=inputs["has_initial_state"],
    )
    torch.testing.assert_close(
        inputs["core_attn_out"].float(),
        ref_out,
        **_tolerances(inputs["q"].dtype, inputs["ssm_state"].dtype),
    )
    got_state = torch.stack(
        [inputs["ssm_state"][int(row)].float() for row in inputs["cache_indices"]]
    )
    exp_state = torch.stack([ref_state[int(row)] for row in inputs["cache_indices"]])
    torch.testing.assert_close(
        got_state,
        exp_state,
        **_tolerances(inputs["q"].dtype, inputs["ssm_state"].dtype),
    )
    for key, value in original.items():
        torch.testing.assert_close(inputs[key], value, rtol=0, atol=0)


@pytest.mark.arch("xe20")
def test_long_prefill_selects_chunk_kernel(tmp_path):
    inputs = _make_inputs([2048], torch.bfloat16, torch.device("xpu"), nk=4, nv=12)
    inputs["ssm_state"] = inputs["ssm_state"].float()
    _run_op(inputs)
    with torch.profiler.profile(
        activities=[
            torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.XPU,
        ]
    ) as profiler:
        _run_op(inputs)
    path = tmp_path / "chunk_dispatch.json"
    profiler.export_chrome_trace(str(path))
    kernels = {
        event["name"]
        for event in json.loads(path.read_text())["traceEvents"]
        if event.get("cat") == "kernel"
    }
    assert any("ChunkPackInputsKernel" in name for name in kernels), kernels
    assert any("ChunkFwdOKernel" in name for name in kernels), kernels
    assert not any("gated_delta_rule_kernel<" in name for name in kernels), kernels


@pytest.mark.arch("xe20")
@pytest.mark.parametrize(
    "length,expect_chunk",
    [(511, False), (512, True)],
    ids=["just-below-threshold", "at-threshold"],
)
def test_dispatch_boundary_selects_expected_kernel(length, expect_chunk, tmp_path):
    """Verify single-sequence dispatch switches at gdn::kChunkMinTokens (512)."""
    inputs = _make_inputs([length], torch.bfloat16, torch.device("xpu"), nk=4, nv=12)
    inputs["ssm_state"] = inputs["ssm_state"].float()
    _run_op(inputs)
    with torch.profiler.profile(
        activities=[
            torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.XPU,
        ]
    ) as profiler:
        _run_op(inputs)
    path = tmp_path / "boundary.json"
    profiler.export_chrome_trace(str(path))
    kernels = {
        event["name"]
        for event in json.loads(path.read_text())["traceEvents"]
        if event.get("cat") == "kernel"
    }
    has_chunk = any("ChunkFwdOKernel" in name for name in kernels)
    has_seq = any("gated_delta_rule_kernel<" in name for name in kernels)
    if expect_chunk:
        assert has_chunk, f"expected chunk kernel at length {length}: {kernels}"
        assert (
            not has_seq
        ), f"unexpected sequential kernel at length {length}: {kernels}"
    else:
        assert not has_chunk, f"unexpected chunk kernel at length {length}: {kernels}"
        assert has_seq, f"expected sequential kernel at length {length}: {kernels}"


@pytest.mark.arch("xe20")
@pytest.mark.parametrize(
    "seq_lens,expect_chunk",
    [
        ([256, 255], False),
        ([256, 256], True),
    ],
    ids=["multi-total-511-sequential", "multi-total-512-chunk"],
)
def test_multiseq_dispatch_boundary_selects_expected_kernel(
    seq_lens, expect_chunk, tmp_path
):
    """Verify multi-sequence dispatch switches on total tokens at gdn::kChunkMinTokens (512)."""
    inputs = _make_inputs(seq_lens, torch.bfloat16, torch.device("xpu"), nk=4, nv=12)
    inputs["ssm_state"] = inputs["ssm_state"].float()
    _run_op(inputs)
    with torch.profiler.profile(
        activities=[
            torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.XPU,
        ]
    ) as profiler:
        _run_op(inputs)
    path = tmp_path / "multiseq_boundary.json"
    profiler.export_chrome_trace(str(path))
    kernels = {
        event["name"]
        for event in json.loads(path.read_text())["traceEvents"]
        if event.get("cat") == "kernel"
    }
    has_chunk = any("ChunkFwdOKernel" in name for name in kernels)
    has_seq = any("gated_delta_rule_kernel<" in name for name in kernels)
    if expect_chunk:
        assert has_chunk, f"expected chunk kernel for {seq_lens}: {kernels}"
        assert not has_seq, f"unexpected sequential kernel for {seq_lens}: {kernels}"
    else:
        assert not has_chunk, f"unexpected chunk kernel for {seq_lens}: {kernels}"
        assert has_seq, f"expected sequential kernel for {seq_lens}: {kernels}"


@pytest.mark.parametrize(
    "dtype, state_dtype, strided_qkv, length",
    [
        (
            torch.float16,
            torch.float32,
            False,
            1024,
        ),  # fp16 activations, chunk-eligible length
        (
            torch.bfloat16,
            torch.bfloat16,
            False,
            2048,
        ),  # bf16 state (fp32 state required by the chunk path)
        (torch.bfloat16, torch.float32, True, 700),  # strided q/k/v, chunk-routed
        (torch.bfloat16, torch.float32, True, 255),  # strided q/k/v, sequential-routed
    ],
    ids=[
        "fp16_activation",
        "bf16_state",
        "strided_qkv_chunk_len",
        "strided_qkv_seq_len",
    ],
)
def test_non_selected_dispatch_stays_correct(dtype, state_dtype, strided_qkv, length):
    """Verify fallback and strided-QKV paths match the fp32 reference."""
    device = torch.device("xpu")
    i = _make_inputs([length], dtype, device, nk=4, nv=12)
    i["ssm_state"] = i["ssm_state"].to(state_dtype)
    if strided_qkv:
        # SGLang's real layout: q/k/v are head-slices of one packed projection.
        packed = torch.cat((i["q"], i["k"], i["v"]), dim=1)
        nk, nv, hk, hv = i["q"].size(1), i["v"].size(1), i["q"].size(2), i["v"].size(2)
        i["q"] = packed[:, 0:nk]
        i["k"] = packed[:, nk : 2 * nk]
        i["v"] = packed[:, 2 * nk : 2 * nk + nv]
        assert not (
            i["q"].is_contiguous() and i["k"].is_contiguous() and i["v"].is_contiguous()
        )

    ssm_state_before = i["ssm_state"].clone()
    _run_op(i)
    ref_out, ref_state = _reference(
        i["q"],
        i["k"],
        i["v"],
        i["b"],
        i["a"],
        i["A_log"],
        i["dt_bias"],
        ssm_state_before,
        i["query_start_loc"],
        i["cache_indices"],
    )
    # fp32 activations: ~bf16-equivalent precision; fp16/bf16-state: the
    # pre-existing loose pair for reduced-precision head products.
    tolerance = _tolerances(dtype, state_dtype)
    torch.testing.assert_close(i["core_attn_out"].float(), ref_out, **tolerance)
    got_state = torch.stack(
        [i["ssm_state"][int(row)].float() for row in i["cache_indices"]]
    )
    exp_state = torch.stack([ref_state[int(row)] for row in i["cache_indices"]])
    torch.testing.assert_close(got_state, exp_state, **tolerance)


def test_sequential_strided_qkv_bit_exact():
    """Strided Q/K/V views on the sequential path must match contiguous inputs bit-exactly."""
    device = torch.device("xpu")
    i = _make_inputs([255], torch.bfloat16, device, nk=4, nv=12)
    i["ssm_state"] = i["ssm_state"].float()
    packed = torch.cat((i["q"], i["k"], i["v"]), dim=1)
    nk, nv, _, _ = i["q"].size(1), i["v"].size(1), i["q"].size(2), i["v"].size(2)
    i["q"] = packed[:, 0:nk]
    i["k"] = packed[:, nk : 2 * nk]
    i["v"] = packed[:, 2 * nk : 2 * nk + nv]
    expected = {
        key: value.clone() if isinstance(value, torch.Tensor) else value
        for key, value in i.items()
    }

    _run_op(i)
    _run_op(expected)
    torch.testing.assert_close(
        i["core_attn_out"], expected["core_attn_out"], rtol=0, atol=0
    )
    torch.testing.assert_close(i["ssm_state"], expected["ssm_state"], rtol=0, atol=0)


def test_long_prefill_matches_fp32_reference(record_property):
    """Verify chunk-selected bf16 output and final state against the fp32 reference."""
    device = torch.device("xpu")
    i = _make_inputs([2048], torch.bfloat16, device, nk=4, nv=12)
    i["ssm_state"] = i["ssm_state"].float()
    ssm_state_before = i["ssm_state"].clone()
    _run_op(i)  # single long sequence -> chunk path

    ref_out, ref_state = _reference(
        i["q"],
        i["k"],
        i["v"],
        i["b"],
        i["a"],
        i["A_log"],
        i["dt_bias"],
        ssm_state_before,
        i["query_start_loc"],
        i["cache_indices"],
        has_initial_state=i["has_initial_state"],
    )
    torch.testing.assert_close(
        i["core_attn_out"].float(),
        ref_out,
        **_tolerances(i["q"].dtype, i["ssm_state"].dtype),
    )
    got_state = torch.stack(
        [i["ssm_state"][int(row)].float() for row in i["cache_indices"]]
    )
    exp_state = torch.stack([ref_state[int(row)] for row in i["cache_indices"]])
    torch.testing.assert_close(
        got_state, exp_state, **_tolerances(i["q"].dtype, i["ssm_state"].dtype)
    )
    record_property(
        "max_abs_output", (i["core_attn_out"].float() - ref_out).abs().max().item()
    )
    record_property("max_abs_state", (got_state - exp_state).abs().max().item())
    with pytest.raises(AssertionError):
        torch.testing.assert_close(
            i["core_attn_out"].float() + 0.1,
            ref_out,
            **_tolerances(i["q"].dtype, i["ssm_state"].dtype),
        )


@pytest.mark.parametrize("length", [64, 517])
def test_inner_strided_qkv_matches_contiguous(length):
    inputs = _make_inputs([length], torch.bfloat16, torch.device("xpu"), nk=4, nv=12)
    inputs["ssm_state"] = inputs["ssm_state"].float()
    for name in ("q", "k", "v"):
        value = inputs[name]
        backing = torch.empty(
            (*value.shape[:-1], value.size(-1) * 2),
            dtype=value.dtype,
            device=value.device,
        )
        inputs[name] = backing[..., ::2]
        inputs[name].copy_(value)
    expected = {
        key: value.clone() if isinstance(value, torch.Tensor) else value
        for key, value in inputs.items()
    }
    _run_op(inputs)
    _run_op(expected)
    torch.testing.assert_close(
        inputs["core_attn_out"],
        expected["core_attn_out"],
        **_tolerances(inputs["q"].dtype, inputs["ssm_state"].dtype),
    )
    torch.testing.assert_close(
        inputs["ssm_state"],
        expected["ssm_state"],
        **_tolerances(inputs["q"].dtype, inputs["ssm_state"].dtype),
    )


@pytest.mark.parametrize(
    "seq_lens",
    [[64, 447], [64, 448], [300, 300], [2048, 5]],
    ids=[
        "total-511-sequential",
        "total-512-chunk",
        "total-600-chunk",
        "total-2053-ragged-chunk",
    ],
)
def test_multiseq_long_total_stays_correct(seq_lens):
    """Verify balanced and ragged multi-sequence batches on both sides of the chunk threshold."""
    device = torch.device("xpu")
    i = _make_inputs(seq_lens, torch.bfloat16, device, nk=4, nv=12)
    i["ssm_state"] = i["ssm_state"].float()
    ssm_state_before = i["ssm_state"].clone()
    _run_op(i)
    ref_out, ref_state = _reference(
        i["q"],
        i["k"],
        i["v"],
        i["b"],
        i["a"],
        i["A_log"],
        i["dt_bias"],
        ssm_state_before,
        i["query_start_loc"],
        i["cache_indices"],
    )
    torch.testing.assert_close(
        i["core_attn_out"].float(),
        ref_out,
        **_tolerances(i["q"].dtype, i["ssm_state"].dtype),
    )
    got_state = torch.stack(
        [i["ssm_state"][int(row)].float() for row in i["cache_indices"]]
    )
    exp_state = torch.stack([ref_state[int(row)] for row in i["cache_indices"]])
    torch.testing.assert_close(
        got_state, exp_state, **_tolerances(i["q"].dtype, i["ssm_state"].dtype)
    )


@pytest.mark.parametrize(
    "seq_lens,has_initial_state",
    [
        ([300, 300], [True, False]),
        ([667, 510], [False, True]),
        ([1024, 5], [True, True]),
    ],
    ids=["seq2-unseeded", "seq1-unseeded-ragged", "extreme-ragged"],
)
def test_multiseq_chunk_seeded_state_matches_fp32_reference(
    seq_lens, has_initial_state
):
    """Verify per-sequence seeded/unseeded state handling on ragged multi-sequence chunk batches."""
    device = torch.device("xpu")
    i = _make_inputs(
        seq_lens,
        torch.bfloat16,
        device,
        nk=4,
        nv=12,
        has_initial_state=has_initial_state,
    )
    i["ssm_state"] = i["ssm_state"].float()
    ssm_state_before = i["ssm_state"].clone()
    _run_op(i)
    ref_out, ref_state = _reference(
        i["q"],
        i["k"],
        i["v"],
        i["b"],
        i["a"],
        i["A_log"],
        i["dt_bias"],
        ssm_state_before,
        i["query_start_loc"],
        i["cache_indices"],
        has_initial_state=i["has_initial_state"],
    )
    torch.testing.assert_close(
        i["core_attn_out"].float(),
        ref_out,
        **_tolerances(i["q"].dtype, i["ssm_state"].dtype),
    )
    got_state = torch.stack(
        [i["ssm_state"][int(row)].float() for row in i["cache_indices"]]
    )
    exp_state = torch.stack([ref_state[int(row)] for row in i["cache_indices"]])
    torch.testing.assert_close(
        got_state, exp_state, **_tolerances(i["q"].dtype, i["ssm_state"].dtype)
    )


@pytest.mark.parametrize(
    "seq_lens,caller_num_prefills",
    [
        ([2048, 2048], 1),  # two sequences, caller claims one (original finding)
        ([2048, 2048], 3),  # two sequences, caller claims three
    ],
    ids=["scalar_low", "scalar_high"],
)
def test_prefill_count_mismatch_is_not_corrupted(seq_lens, caller_num_prefills):
    """Mismatched num_prefills vs. query_start_loc must fall back safely without NaNs."""
    device = torch.device("xpu")
    i = _make_inputs(seq_lens, torch.bfloat16, device, nk=4, nv=12)
    i["ssm_state"] = i["ssm_state"].float()
    # token_indx=None, has_initial_state=None so the ONLY inconsistency is the
    # scalar-vs-tensor sequence count (the thing under test).
    torch.ops.sgl_kernel.gated_delta_rule(
        i["core_attn_out"],
        i["q"],
        i["k"],
        i["v"],
        i["b"],
        i["a"],
        i["A_log"],
        i["dt_bias"],
        i["ssm_state"],
        i["query_start_loc"],
        None,
        i["cache_indices"],
        None,
        caller_num_prefills,
        0,
    )
    torch.xpu.synchronize()
    assert torch.isfinite(
        i["core_attn_out"].float()
    ).all(), "mismatched num_prefills/query_start_loc produced non-finite outputs"
    assert torch.isfinite(
        i["ssm_state"].float()
    ).all(), "mismatched num_prefills/query_start_loc produced non-finite state"


@pytest.mark.parametrize("length,remap", [(37, False), (2048, True)])
def test_sequential_strided_gates_match_contiguous(length, remap):
    inputs = _make_inputs([length], torch.bfloat16, torch.device("xpu"), nk=4, nv=12)
    inputs["ssm_state"] = inputs["ssm_state"].float()
    packed_gates = torch.cat((inputs["b"], inputs["a"]), dim=1)
    inputs["b"], inputs["a"] = packed_gates.chunk(2, dim=1)
    assert not inputs["b"].is_contiguous() and not inputs["a"].is_contiguous()
    expected = {
        key: value.clone() if isinstance(value, torch.Tensor) else value
        for key, value in inputs.items()
    }
    assert expected["b"].is_contiguous() and expected["a"].is_contiguous()
    original_gates = packed_gates.clone()
    token_indx = (
        torch.arange(length, device="xpu", dtype=torch.int32) if remap else None
    )
    _run_op(expected, token_indx=token_indx)
    _run_op(inputs, token_indx=token_indx)
    torch.testing.assert_close(
        inputs["core_attn_out"], expected["core_attn_out"], rtol=0, atol=0
    )
    torch.testing.assert_close(
        inputs["ssm_state"], expected["ssm_state"], rtol=0, atol=0
    )
    torch.testing.assert_close(packed_gates, original_gates, rtol=0, atol=0)


@pytest.mark.parametrize(
    "seq_lens", [[1024], [37], [128, 256, 5], [1, 1, 1, 1], [513, 1, 200, 1]]
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_gated_delta_rule_variable_length(seq_lens, dtype):
    """Covers prefill-only, decode-only, and arbitrary mixed prefill/decode
    batches (a mix of lengths, including length-1 decode-style sequences,
    within a single call), all seeded from the committed ``ssm_state``."""
    device = torch.device("xpu")
    i = _make_inputs(seq_lens, dtype, device)
    ssm_state_before = i["ssm_state"].clone()

    _run_op(i)

    ref_out, ref_state = _reference(
        i["q"],
        i["k"],
        i["v"],
        i["b"],
        i["a"],
        i["A_log"],
        i["dt_bias"],
        ssm_state_before,
        i["query_start_loc"],
        i["cache_indices"],
    )

    tolerance = _tolerances(dtype, i["ssm_state"].dtype)
    torch.testing.assert_close(i["core_attn_out"].float(), ref_out, **tolerance)

    # ssm_state is the COMMITTED pool here (unlike gated_delta_rule_verify):
    # it must be updated in place at cache_indices rows to the new state.
    got_state = torch.stack(
        [i["ssm_state"][int(row)].float() for row in i["cache_indices"]]
    )
    exp_state = torch.stack([ref_state[int(row)] for row in i["cache_indices"]])
    torch.testing.assert_close(got_state, exp_state, **tolerance)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_gated_delta_rule_has_initial_state_false(dtype):
    """Sequences with ``has_initial_state=False`` must start from a zero
    state, ignoring whatever garbage is currently at their ``ssm_state``
    row (as opposed to seeding from it)."""
    device = torch.device("xpu")
    seq_lens = [64, 1, 33, 1]
    i = _make_inputs(
        seq_lens, dtype, device, has_initial_state=[True, False, False, True]
    )
    ssm_state_before = i["ssm_state"].clone()

    _run_op(i)

    ref_out, ref_state = _reference(
        i["q"],
        i["k"],
        i["v"],
        i["b"],
        i["a"],
        i["A_log"],
        i["dt_bias"],
        ssm_state_before,
        i["query_start_loc"],
        i["cache_indices"],
        has_initial_state=i["has_initial_state"],
    )

    tolerance = _tolerances(dtype, i["ssm_state"].dtype)
    torch.testing.assert_close(i["core_attn_out"].float(), ref_out, **tolerance)

    got_state = torch.stack(
        [i["ssm_state"][int(row)].float() for row in i["cache_indices"]]
    )
    exp_state = torch.stack([ref_state[int(row)] for row in i["cache_indices"]])
    torch.testing.assert_close(got_state, exp_state, **tolerance)


@pytest.mark.parametrize("dtype", [torch.bfloat16])
def test_gated_delta_rule_token_indx_remap(dtype):
    """``core_attn_out`` may be laid out by a global token order different
    from the local (batch-packed) order; ``token_indx`` remaps writes."""
    device = torch.device("xpu")
    seq_lens = [3, 5, 2]
    i = _make_inputs(seq_lens, dtype, device)
    total = sum(seq_lens)

    token_indx = torch.arange(total - 1, -1, -1, dtype=torch.int32, device=device)
    core_attn_out = torch.zeros_like(i["core_attn_out"])
    i["core_attn_out"] = core_attn_out
    ssm_state_before = i["ssm_state"].clone()

    _run_op(i, token_indx=token_indx)

    ref_out, _ = _reference(
        i["q"],
        i["k"],
        i["v"],
        i["b"],
        i["a"],
        i["A_log"],
        i["dt_bias"],
        ssm_state_before,
        i["query_start_loc"],
        i["cache_indices"],
    )
    tolerance = _tolerances(dtype, i["ssm_state"].dtype)
    torch.testing.assert_close(core_attn_out.float(), ref_out.flip(0), **tolerance)


@pytest.mark.parametrize("dtype", [torch.bfloat16])
def test_gated_delta_rule_decode_matches_verify(dtype):
    """Plain single-token decode (via ``gated_delta_rule``) and a
    single-step ``gated_delta_rule_verify`` call, seeded from the same
    committed state, must produce identical output and next-state -- both
    implement exactly the same one-token recurrence step, just via
    different commit conventions."""
    device = torch.device("xpu")
    batch_size = 4
    i = _make_inputs([1] * batch_size, dtype, device)
    ssm_state_before = i["ssm_state"].clone()

    _run_op(i)

    # gated_delta_rule_verify with num_spec_tokens=1: functionally the same
    # single-step recurrence, seeded from the same ssm_state rows.
    scratch_rows = max(64, batch_size * 2)
    intermediate_states_buffer = torch.zeros(
        scratch_rows,
        1,
        NUM_V_HEADS,
        HEAD_V_DIM,
        HEAD_K_DIM,
        dtype=dtype,
        device=device,
    )
    intermediate_state_indices = torch.arange(
        batch_size, dtype=torch.int32, device=device
    )
    verify_out = torch.zeros_like(i["core_attn_out"])
    torch.ops.sgl_kernel.gated_delta_rule_verify(
        verify_out,
        i["q"],
        i["k"],
        i["v"],
        i["b"],
        i["a"],
        i["A_log"],
        i["dt_bias"],
        ssm_state_before,
        i["cache_indices"],
        intermediate_states_buffer,
        intermediate_state_indices,
        1,
        None,
        None,
    )
    torch.xpu.synchronize()

    tolerance = _tolerances(dtype, i["ssm_state"].dtype)
    torch.testing.assert_close(
        i["core_attn_out"].float(), verify_out.float(), **tolerance
    )
    got_state = torch.stack(
        [i["ssm_state"][int(row)].float() for row in i["cache_indices"]]
    )
    got_snapshot = torch.stack(
        [
            intermediate_states_buffer[int(row), 0].float()
            for row in intermediate_state_indices
        ]
    )
    torch.testing.assert_close(got_state, got_snapshot, **tolerance)


@pytest.mark.parametrize("length", [200, 600], ids=["seq", "chunk"])
def test_non_contiguous_core_attn_out_rejected(length):
    """Non-contiguous core_attn_out must raise instead of corrupting adjacent memory."""
    device = torch.device("xpu")
    i = _make_inputs([length], torch.bfloat16, device, nk=4, nv=12)
    i["ssm_state"] = i["ssm_state"].float()
    backing = torch.full((length, 24, 128), 7.0, dtype=torch.bfloat16, device=device)
    i["core_attn_out"] = backing[:, :12, :]
    assert not i["core_attn_out"].is_contiguous()
    with pytest.raises(RuntimeError, match="core_attn_out must be contiguous"):
        _run_op(i)
    torch.testing.assert_close(
        backing[:, 12:, :], torch.full_like(backing[:, 12:, :], 7.0), rtol=0, atol=0
    )


@pytest.mark.parametrize("seq_lens", [[100, 100], [300, 300]], ids=["seq", "chunk"])
def test_non_bool_has_initial_state_rejected(seq_lens):
    """Non-bool has_initial_state must raise instead of being reinterpreted as bool*."""
    device = torch.device("xpu")
    i = _make_inputs(seq_lens, torch.bfloat16, device, nk=4, nv=12)
    i["ssm_state"] = i["ssm_state"].float()
    i["has_initial_state"] = torch.ones(len(seq_lens), dtype=torch.int32, device=device)
    with pytest.raises(RuntimeError, match="has_initial_state must be a 1D bool"):
        _run_op(i)


def test_sequential_non_contiguous_metadata_matches_contiguous():
    """Sliced query_start_loc / cache_indices / has_initial_state on sequential path."""
    device = torch.device("xpu")
    i = _make_inputs([100, 100], torch.bfloat16, device, nk=4, nv=12)
    i["ssm_state"] = i["ssm_state"].float()
    expected = {
        k: v.clone() if isinstance(v, torch.Tensor) else v for k, v in i.items()
    }
    qsl_pad = torch.zeros(
        i["query_start_loc"].numel() * 2, dtype=torch.int32, device=device
    )
    qsl_pad[::2] = i["query_start_loc"]
    i["query_start_loc"] = qsl_pad[::2]
    idx_pad = torch.zeros(
        i["cache_indices"].numel() * 2, dtype=torch.int32, device=device
    )
    idx_pad[::2] = i["cache_indices"]
    i["cache_indices"] = idx_pad[::2]
    init_pad = torch.zeros(4, dtype=torch.bool, device=device)
    init_pad[::2] = torch.tensor([True, False], dtype=torch.bool, device=device)
    i["has_initial_state"] = init_pad[::2]
    expected["has_initial_state"] = init_pad[::2].contiguous()
    assert not i["query_start_loc"].is_contiguous()

    _run_op(expected)
    _run_op(i)
    torch.testing.assert_close(
        i["core_attn_out"], expected["core_attn_out"], rtol=0, atol=0
    )
    torch.testing.assert_close(i["ssm_state"], expected["ssm_state"], rtol=0, atol=0)


@pytest.mark.arch("xe20")
def test_row_strided_ssm_state_uses_chunk_path(tmp_path):
    """Row-strided ssm_state (contiguous per-batch slices) should take the chunk path."""
    device = torch.device("xpu")
    i = _make_inputs([1024], torch.bfloat16, device, nk=4, nv=12)
    cache_bs = i["ssm_state"].size(0)
    pool = torch.randn(cache_bs, 2, 12, 128, 128, dtype=torch.float32, device=device)
    i["ssm_state"] = pool[:, 0]
    assert not i["ssm_state"].is_contiguous() and i["ssm_state"][0].is_contiguous()
    ssm_state_before = i["ssm_state"].clone()

    _run_op(i)
    ref_out, ref_state = _reference(
        i["q"],
        i["k"],
        i["v"],
        i["b"],
        i["a"],
        i["A_log"],
        i["dt_bias"],
        ssm_state_before,
        i["query_start_loc"],
        i["cache_indices"],
    )
    torch.testing.assert_close(
        i["core_attn_out"].float(),
        ref_out,
        **_tolerances(i["q"].dtype, i["ssm_state"].dtype),
    )
    row = int(i["cache_indices"][0])
    torch.testing.assert_close(
        i["ssm_state"][row],
        ref_state[row],
        **_tolerances(i["q"].dtype, i["ssm_state"].dtype),
    )

    with torch.profiler.profile(
        activities=[
            torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.XPU,
        ]
    ) as profiler:
        _run_op(i)
    path = tmp_path / "row_strided_state.json"
    profiler.export_chrome_trace(str(path))
    kernels = {
        event["name"]
        for event in json.loads(path.read_text())["traceEvents"]
        if event.get("cat") == "kernel"
    }
    assert any("ChunkFwdOKernel" in name for name in kernels), kernels


def test_undersized_output_and_mismatched_tokens_rejected():
    """Undersized core_attn_out or mismatched token counts must raise."""
    device = torch.device("xpu")
    i = _make_inputs([600], torch.bfloat16, device, nk=4, nv=12)
    i["ssm_state"] = i["ssm_state"].float()
    bad_out = dict(i)
    bad_out["core_attn_out"] = torch.empty(
        (512, 12, 128), dtype=torch.bfloat16, device=device
    )
    with pytest.raises(RuntimeError, match="core_attn_out must have shape"):
        _run_op(bad_out)

    bad_k = dict(i)
    bad_k["k"] = i["k"][:512]
    with pytest.raises(RuntimeError, match="matching token counts"):
        _run_op(bad_k)


@pytest.mark.parametrize("length", [64, 512], ids=["seq", "chunk-len"])
def test_mismatched_activation_dtypes_rejected(length):
    """Mismatched q/k/v/b/a vs. core_attn_out dtypes must raise instead of silently misreading."""
    device = torch.device("xpu")
    i = _make_inputs([length], torch.bfloat16, device, nk=4, nv=12)
    i["ssm_state"] = i["ssm_state"].float()
    i["b"] = i["b"].float()
    i["a"] = i["a"].float()
    with pytest.raises(RuntimeError, match="must match core_attn_out dtype"):
        _run_op(i)


def test_non_1d_metadata_rejected():
    """2D metadata tensors must be rejected instead of miscomputing batch_size."""
    device = torch.device("xpu")
    i = _make_inputs([600], torch.bfloat16, device, nk=4, nv=12)
    i["ssm_state"] = i["ssm_state"].float()

    bad_qsl = dict(i)
    bad_qsl["query_start_loc"] = i["query_start_loc"].unsqueeze(0)
    with pytest.raises(RuntimeError, match="query_start_loc must be a 1D"):
        _run_op(bad_qsl)

    bad_idx = dict(i)
    bad_idx["cache_indices"] = i["cache_indices"].unsqueeze(0)
    with pytest.raises(RuntimeError, match="cache_indices must be a 1D"):
        _run_op(bad_idx)

    bad_init = dict(i)
    bad_init["has_initial_state"] = torch.ones((1, 1), dtype=torch.bool, device=device)
    with pytest.raises(RuntimeError, match="has_initial_state must be a 1D"):
        _run_op(bad_init)

    bad_tok = torch.arange(600, dtype=torch.int32, device=device).unsqueeze(0)
    with pytest.raises(RuntimeError, match="token_indx must be a 1D"):
        _run_op(i, token_indx=bad_tok)


def test_chunk_pack_unaligned_strided_qkv():
    """Exercise ChunkPackInputsKernel<T, false> (unaligned pointer and non-multiple-of-8 strides)."""
    device = torch.device("xpu")
    length, nk, nv, hd = 517, 4, 12, 128
    i = _make_inputs([length], torch.bfloat16, device, nk=nk, nv=nv)
    i["ssm_state"] = i["ssm_state"].float()

    # Build a backing buffer with +1 element prefix (ptr % 16 == 2) and padded
    # head stride 131 (not divisible by 8) while keeping inner stride(2) == 1.
    def make_unaligned(t, heads):
        pad_hd = hd + 3  # 131, not divisible by 8
        buf = torch.randn(length * heads * pad_hd + 1, dtype=t.dtype, device=device)
        view = buf[1:].as_strided((length, heads, hd), (heads * pad_hd, pad_hd, 1))
        view.copy_(t)
        assert view.data_ptr() % 16 == 2
        assert (
            view.stride(0) % 8 != 0 and view.stride(1) % 8 != 0 and view.stride(2) == 1
        )
        return view

    i["q"] = make_unaligned(i["q"], nk)
    i["k"] = make_unaligned(i["k"], nk)
    i["v"] = make_unaligned(i["v"], nv)
    ssm_state_before = i["ssm_state"].clone()

    _run_op(i)
    ref_out, ref_state = _reference(
        i["q"],
        i["k"],
        i["v"],
        i["b"],
        i["a"],
        i["A_log"],
        i["dt_bias"],
        ssm_state_before,
        i["query_start_loc"],
        i["cache_indices"],
    )
    torch.testing.assert_close(
        i["core_attn_out"].float(),
        ref_out,
        **_tolerances(i["q"].dtype, i["ssm_state"].dtype),
    )
    row = int(i["cache_indices"][0])
    torch.testing.assert_close(
        i["ssm_state"][row],
        ref_state[row],
        **_tolerances(i["q"].dtype, i["ssm_state"].dtype),
    )
