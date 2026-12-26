import sys
from typing import (
    TYPE_CHECKING,
    Callable,
    NamedTuple,
    Optional,
    Protocol,
    TypeGuard,
    runtime_checkable,
)

import pytest
import torch
from sgl_kernel import moe_fused_gate


def assert_equal(
    score: torch.Tensor,
    indices_ref: torch.Tensor,
    indices_our: torch.Tensor,
    output_ref: torch.Tensor,
    output_our: torch.Tensor,
    bs: int,
    rtol: float = 1e-2,
    atol: float = 1e-3,
    max_permit_error: int = 0,
):
    indices_our_cpu = indices_our.cpu().tolist()
    indices_ref_cpu = indices_ref.cpu().tolist()
    output_our_cpu = output_our.cpu().tolist()
    output_ref_cpu = output_ref.cpu().tolist()

    wrong_values = 0
    for token_idx in range(bs):
        indices_ref_set = set(indices_ref_cpu[token_idx])
        indices_our_set = set(indices_our_cpu[token_idx])
        more = indices_our_set - indices_ref_set
        less = indices_ref_set - indices_our_set
        if more or less:
            more_values = sorted(score[token_idx, index].item() for index in more)
            less_values = sorted(score[token_idx, index].item() for index in less)
            if more_values != less_values:
                wrong_values += len(more)
                print(
                    f"{token_idx=}, {more=}, {less=} failed, with "
                    f"{more_values=}, {less_values=}"
                )
        assert wrong_values <= max_permit_error, f"{wrong_values=}, {max_permit_error=}"

        ref_output_by_index = dict(
            zip(indices_ref_cpu[token_idx], output_ref_cpu[token_idx])
        )
        output_by_index = dict(
            zip(indices_our_cpu[token_idx], output_our_cpu[token_idx])
        )
        for index in indices_ref_set & indices_our_set:
            expected = ref_output_by_index[index]
            actual = output_by_index[index]
            tolerance = atol + rtol * abs(expected)
            assert abs(actual - expected) <= tolerance, (
                f"Output mismatch at token {token_idx}, expert {index}: "
                f"expected {expected}, got {actual}, tolerance {tolerance}"
            )


def biased_grouped_topk_native(
    hidden_states: torch.Tensor,
    gating_output: torch.Tensor,
    correction_bias: Optional[torch.Tensor],
    topk: int,
    renormalize: bool,
    num_expert_group: Optional[int] = None,
    topk_group: Optional[int] = None,
    num_fused_shared_experts: int = 0,
    routed_scaling_factor: Optional[float] = None,
    num_token_non_padded: Optional[torch.Tensor] = None,
    apply_routed_scaling_factor_on_output: Optional[bool] = False,
    scoring_func: str = "sigmoid",
):
    assert hidden_states.shape[0] == gating_output.shape[0], "Number of tokens mismatch"

    if scoring_func == "sigmoid":
        scores = gating_output.sigmoid()
    elif scoring_func == "softmax":
        scores = torch.softmax(gating_output, dim=-1)
    else:
        raise ValueError(f"Unknown scoring_func: {scoring_func}")

    num_token = scores.shape[0]
    num_experts = scores.shape[1]
    scores_for_choice = scores.view(num_token, num_experts)
    if correction_bias is not None:
        scores_for_choice = scores_for_choice + correction_bias.unsqueeze(0)
    group_sum_count = 1 if scoring_func == "softmax" else 2
    group_scores = (
        scores_for_choice.view(
            num_token, num_expert_group, num_experts // num_expert_group
        )
        .topk(group_sum_count, dim=-1)[0]
        .sum(dim=-1)
    )  # [n, n_group]
    group_idx = torch.topk(group_scores, k=topk_group, dim=-1, sorted=False)[
        1
    ]  # [n, top_k_group]
    group_mask = torch.zeros_like(group_scores)  # [n, n_group]
    group_mask.scatter_(1, group_idx, 1)  # [n, n_group]
    score_mask = (
        group_mask.unsqueeze(-1)
        .expand(num_token, num_expert_group, num_experts // num_expert_group)
        .reshape(num_token, num_experts)
    )  # [n, e]
    tmp_scores = scores_for_choice.masked_fill(
        ~score_mask.bool(), float("-inf")
    )  # [n, e]
    routed_topk = topk - num_fused_shared_experts
    _, routed_ids = torch.topk(
        tmp_scores,
        k=routed_topk,
        dim=-1,
        sorted=False,
    )
    routed_weights = scores.gather(1, routed_ids)

    if num_fused_shared_experts > 0:
        shared_ids = (
            torch.arange(
                num_experts,
                num_experts + num_fused_shared_experts,
                dtype=routed_ids.dtype,
                device=routed_ids.device,
            )
            .unsqueeze(0)
            .expand(num_token, -1)
        )
        shared_weight = routed_weights.sum(dim=-1, keepdim=True) / routed_scaling_factor
        shared_weights = shared_weight.expand(-1, num_fused_shared_experts)
        topk_ids = torch.cat([routed_ids, shared_ids], dim=-1)
        topk_weights = torch.cat([routed_weights, shared_weights], dim=-1)
    else:
        topk_ids = routed_ids
        topk_weights = routed_weights

    if renormalize:
        topk_weights_sum = (
            topk_weights.sum(dim=-1, keepdim=True)
            if num_fused_shared_experts == 0
            else routed_weights.sum(dim=-1, keepdim=True)
        )
        topk_weights = topk_weights / topk_weights_sum
        if apply_routed_scaling_factor_on_output:
            topk_weights = topk_weights * routed_scaling_factor

    topk_weights, topk_ids = topk_weights.to(torch.float32), topk_ids.to(torch.int32)
    return topk_weights, topk_ids


def _sg32_rtol_atol(dtype):
    # MoeFusedGateSG32Kernel computes scores/biased/renorm in FP32 from the input dtype.
    return 1e-5, 1e-5


def _fallback_rtol_atol(dtype):
    # Dynamic fallback also computes scores/bias_chunk/renorm in FP32 from the input dtype.
    return 1e-5, 1e-5


@pytest.mark.parametrize(
    "seq_length",
    list(range(1, 10))
    + [16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536],
)
@pytest.mark.parametrize(
    "params",
    [
        (128, 4, 2, 4),
        (256, 8, 4, 8),  # deepseek v3
        (512, 16, 8, 16),
    ],
)
# @pytest.mark.parametrize("num_fused_shared_experts", [0, 1, 2])
@pytest.mark.parametrize("num_fused_shared_experts", [0])
@pytest.mark.parametrize("apply_routed_scaling_factor_on_output", [False, True])
@pytest.mark.parametrize("scoring_func", ["sigmoid", "softmax"])
@pytest.mark.parametrize("renormalize", [False, True])
def test_moe_fused_gate_combined(
    seq_length,
    params,
    num_fused_shared_experts,
    apply_routed_scaling_factor_on_output,
    scoring_func,
    renormalize,
):
    num_experts, num_expert_group, topk_group, topk = params
    dtype = torch.float32

    torch.manual_seed(seq_length)
    tensor = torch.rand((seq_length, num_experts), dtype=dtype, device="xpu")
    scores = tensor.clone()
    if scoring_func == "softmax":
        # grouped_topk with softmax activation does not use correction bias.
        bias = None
    else:
        bias = torch.rand(num_experts, dtype=dtype, device="xpu")
    if scoring_func == "sigmoid":
        selection_scores = tensor.sigmoid()
    else:
        selection_scores = torch.softmax(tensor, dim=-1)
    if bias is not None:
        selection_scores = selection_scores + bias.unsqueeze(0)
    topk = topk + num_fused_shared_experts
    output, indices = moe_fused_gate(
        tensor,
        bias,
        num_expert_group=num_expert_group,
        topk_group=topk_group,
        topk=topk,
        renormalize=renormalize,
        scoring_func=scoring_func,
        num_fused_shared_experts=num_fused_shared_experts,
        routed_scaling_factor=2.5,
        apply_routed_scaling_factor_on_output=apply_routed_scaling_factor_on_output,
    )

    ref_output, ref_indices = biased_grouped_topk_native(
        scores,
        scores,
        bias,
        topk=topk,
        renormalize=renormalize,
        num_expert_group=num_expert_group,
        topk_group=topk_group,
        num_fused_shared_experts=num_fused_shared_experts,
        routed_scaling_factor=2.5,
        apply_routed_scaling_factor_on_output=apply_routed_scaling_factor_on_output,
        scoring_func=scoring_func,
    )

    # When num_fused_shared_experts > 0, ignore the comparison of the last topk dimension
    if num_fused_shared_experts > 0:
        original_indices = indices.clone()
        original_ref_indices = ref_indices.clone()

        indices = indices[:, :-1]
        ref_indices = ref_indices[:, :-1]

        valid_min = num_experts
        valid_max = num_experts + num_fused_shared_experts
        shared_indices = original_indices[:, -1]
        shared_ref_indices = original_ref_indices[:, -1]
        if shared_indices is not None:
            assert torch.all(
                (shared_indices >= valid_min) & (shared_indices < valid_max)
            ), f"Shared expert indices out of range: found values outside [{valid_min}, {valid_max})"
        if shared_ref_indices is not None:
            assert torch.all(
                (shared_ref_indices >= valid_min) & (shared_ref_indices < valid_max)
            ), f"Shared expert reference indices out of range: found values outside [{valid_min}, {valid_max})"

    rtol, atol = _sg32_rtol_atol(dtype)
    assert_equal(
        selection_scores,
        ref_indices,
        indices,
        ref_output,
        output,
        seq_length,
        rtol=rtol,
        atol=atol,
    )


@pytest.mark.parametrize("seq_length", [0, 1, 17, 128])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize(
    "params",
    [
        (128, 4, 2, 4),
        (256, 8, 4, 8),
        (512, 16, 8, 16),
    ],
)
@pytest.mark.parametrize("num_fused_shared_experts", [0, 1, 2])
@pytest.mark.parametrize("apply_routed_scaling_factor_on_output", [False, True])
@pytest.mark.parametrize("scoring_func", ["sigmoid", "softmax"])
@pytest.mark.parametrize("renormalize", [False, True])
def test_moe_fused_gate_dtypes_and_shared_experts(
    seq_length,
    dtype,
    params,
    num_fused_shared_experts,
    apply_routed_scaling_factor_on_output,
    scoring_func,
    renormalize,
):
    """Cover bf16/fp16/fp32, empty batch, and fused shared experts on MoeFusedGateSG32Kernel."""
    num_experts, num_expert_group, topk_group, routed_topk = params
    torch.manual_seed(seq_length + 100)
    tensor = torch.rand((seq_length, num_experts), dtype=dtype, device="xpu")
    bias = (
        None
        if scoring_func == "softmax"
        else torch.rand(num_experts, dtype=dtype, device="xpu")
    )

    tensor_f32 = tensor.float()
    bias_f32 = bias.float() if bias is not None else None
    selection_scores = (
        tensor_f32.sigmoid()
        if scoring_func == "sigmoid"
        else torch.softmax(tensor_f32, dim=-1)
    )
    if bias_f32 is not None:
        selection_scores = selection_scores + bias_f32.unsqueeze(0)

    topk = routed_topk + num_fused_shared_experts
    output, indices = moe_fused_gate(
        tensor,
        bias,
        num_expert_group=num_expert_group,
        topk_group=topk_group,
        topk=topk,
        renormalize=renormalize,
        scoring_func=scoring_func,
        num_fused_shared_experts=num_fused_shared_experts,
        routed_scaling_factor=2.5,
        apply_routed_scaling_factor_on_output=apply_routed_scaling_factor_on_output,
    )
    ref_output, ref_indices = biased_grouped_topk_native(
        tensor_f32,
        tensor_f32,
        bias_f32,
        topk=topk,
        renormalize=renormalize,
        num_expert_group=num_expert_group,
        topk_group=topk_group,
        num_fused_shared_experts=num_fused_shared_experts,
        routed_scaling_factor=2.5,
        apply_routed_scaling_factor_on_output=apply_routed_scaling_factor_on_output,
        scoring_func=scoring_func,
    )

    rtol, atol = _sg32_rtol_atol(dtype)
    if num_fused_shared_experts > 0 and seq_length > 0:
        torch.testing.assert_close(
            indices[:, routed_topk:], ref_indices[:, routed_topk:], rtol=0, atol=0
        )
        torch.testing.assert_close(
            output[:, routed_topk:], ref_output[:, routed_topk:], rtol=rtol, atol=atol
        )
        assert_equal(
            selection_scores,
            ref_indices[:, :routed_topk],
            indices[:, :routed_topk],
            ref_output[:, :routed_topk],
            output[:, :routed_topk],
            seq_length,
            rtol=rtol,
            atol=atol,
        )
    else:
        assert_equal(
            selection_scores,
            ref_indices,
            indices,
            ref_output,
            output,
            seq_length,
            rtol=rtol,
            atol=atol,
        )


@pytest.mark.parametrize("seq_length", [1, 17])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize(
    "params,unaligned",
    [
        ((64, 4, 2, 4), False),
        ((64, 8, 4, 8), False),
        ((1024, 32, 4, 8), False),
        ((256, 8, 4, 8), True),
    ],
)
@pytest.mark.parametrize("scoring_func", ["sigmoid", "softmax"])
@pytest.mark.parametrize("renormalize", [False, True])
def test_moe_fused_gate_dynamic_fallback(
    seq_length, dtype, params, unaligned, scoring_func, renormalize
):
    """Exercise moe_fused_gate_kernel_dynamic via E != {128,256,512} and unaligned slices."""
    num_experts, num_expert_group, topk_group, topk = params
    torch.manual_seed(seq_length + 200)
    if unaligned:
        seq_length = 1
        base_x = torch.rand((1, num_experts + 1), dtype=dtype, device="xpu")
        tensor = base_x[:, 1:]
        assert tensor.data_ptr() % 16 != 0
        bias = None
        if scoring_func == "sigmoid":
            base_b = torch.rand((num_experts + 1,), dtype=dtype, device="xpu")
            bias = base_b[1:]
            assert bias.data_ptr() % 16 != 0
    else:
        tensor = torch.rand((seq_length, num_experts), dtype=dtype, device="xpu")
        bias = (
            None
            if scoring_func == "softmax"
            else torch.rand(num_experts, dtype=dtype, device="xpu")
        )

    tensor_f32 = tensor.float()
    bias_f32 = bias.float() if bias is not None else None
    selection_scores = (
        tensor_f32.sigmoid()
        if scoring_func == "sigmoid"
        else torch.softmax(tensor_f32, dim=-1)
    )
    if bias_f32 is not None:
        selection_scores = selection_scores + bias_f32.unsqueeze(0)

    output, indices = moe_fused_gate(
        tensor,
        bias,
        num_expert_group=num_expert_group,
        topk_group=topk_group,
        topk=topk,
        renormalize=renormalize,
        scoring_func=scoring_func,
        num_fused_shared_experts=0,
        routed_scaling_factor=2.5,
        apply_routed_scaling_factor_on_output=False,
    )
    ref_output, ref_indices = biased_grouped_topk_native(
        tensor_f32,
        tensor_f32,
        bias_f32,
        topk=topk,
        renormalize=renormalize,
        num_expert_group=num_expert_group,
        topk_group=topk_group,
        num_fused_shared_experts=0,
        routed_scaling_factor=2.5,
        apply_routed_scaling_factor_on_output=False,
        scoring_func=scoring_func,
    )
    rtol, atol = _fallback_rtol_atol(dtype)
    assert_equal(
        selection_scores,
        ref_indices,
        indices,
        ref_output,
        output,
        seq_length,
        rtol=rtol,
        atol=atol,
    )


def test_moe_fused_gate_rejects_invalid_inputs():
    x = torch.randn((4, 256), dtype=torch.bfloat16, device="xpu")
    bias = torch.randn((256,), dtype=torch.bfloat16, device="xpu")
    with pytest.raises(RuntimeError):
        moe_fused_gate(x, bias, num_expert_group=0, topk_group=4, topk=8)
    with pytest.raises(RuntimeError):
        moe_fused_gate(
            torch.randn((4, 64), dtype=torch.bfloat16, device="xpu"),
            None,
            num_expert_group=64,
            topk_group=4,
            topk=4,
        )
    with pytest.raises(RuntimeError):
        moe_fused_gate(
            torch.randn((4, 1024), dtype=torch.bfloat16, device="xpu"),
            None,
            num_expert_group=64,
            topk_group=4,
            topk=8,
        )
    with pytest.raises(RuntimeError):
        moe_fused_gate(x, bias, num_expert_group=7, topk_group=4, topk=8)
    with pytest.raises(RuntimeError):
        moe_fused_gate(x, bias, num_expert_group=4, topk_group=2, topk=8)
    with pytest.raises(RuntimeError):
        moe_fused_gate(x, bias, num_expert_group=8, topk_group=0, topk=8)
    with pytest.raises(RuntimeError):
        moe_fused_gate(x, bias, num_expert_group=8, topk_group=9, topk=8)
    with pytest.raises(RuntimeError):
        moe_fused_gate(
            x,
            bias,
            num_expert_group=8,
            topk_group=4,
            topk=1,
            num_fused_shared_experts=1,
        )
    with pytest.raises(RuntimeError):
        moe_fused_gate(x, bias, num_expert_group=8, topk_group=1, topk=33)
    with pytest.raises(RuntimeError):
        moe_fused_gate(
            x,
            bias,
            num_expert_group=8,
            topk_group=4,
            topk=9,
            num_fused_shared_experts=1,
            routed_scaling_factor=0.0,
        )
    with pytest.raises((RuntimeError, ValueError)):
        moe_fused_gate(
            x, bias, num_expert_group=8, topk_group=4, topk=8, scoring_func="invalid"
        )
    with pytest.raises(RuntimeError):
        torch.ops.sgl_kernel.moe_fused_gate.default(
            x, bias, 8, 4, 8, 0, 2, True, 2.5, False
        )
    with pytest.raises(RuntimeError):
        moe_fused_gate(
            torch.randn((4, 192), dtype=torch.bfloat16, device="xpu"),
            None,
            num_expert_group=8,
            topk_group=4,
            topk=8,
        )
    with pytest.raises(RuntimeError):
        moe_fused_gate(
            x,
            torch.randn((128,), dtype=torch.bfloat16, device="xpu"),
            num_expert_group=8,
            topk_group=4,
            topk=8,
        )
    with pytest.raises(RuntimeError):
        moe_fused_gate(
            x,
            torch.randn((256,), dtype=torch.float32, device="xpu"),
            num_expert_group=8,
            topk_group=4,
            topk=8,
        )
    with pytest.raises(RuntimeError):
        moe_fused_gate(
            x,
            torch.randn((256,), dtype=torch.bfloat16, device="cpu"),
            num_expert_group=8,
            topk_group=4,
            topk=8,
        )
    with pytest.raises(RuntimeError):
        moe_fused_gate(
            torch.randn((4, 256), dtype=torch.float64, device="xpu"),
            None,
            num_expert_group=8,
            topk_group=4,
            topk=8,
        )
    # computed_vpt == 1 is invalid for sigmoid top-2 group scoring
    with pytest.raises(RuntimeError):
        moe_fused_gate(
            torch.randn((4, 16), dtype=torch.bfloat16, device="xpu"),
            None,
            num_expert_group=16,
            topk_group=4,
            topk=4,
            scoring_func="sigmoid",
        )


@pytest.mark.parametrize("bias_val", [-2e38, float("-inf")])
def test_moe_fused_gate_sg32_neg_inf_no_duplicates(bias_val):
    """Regression: finite overflow or -inf bias must not re-select kept groups/experts."""
    torch.manual_seed(42)
    x = torch.randn((4, 256), dtype=torch.float32, device="xpu")
    bias = torch.full((256,), bias_val, dtype=torch.float32, device="xpu")
    topk = 40 if bias_val != float("-inf") else 8
    _, ids = moe_fused_gate(
        x,
        bias,
        num_expert_group=8,
        topk_group=4,
        topk=topk,
        scoring_func="sigmoid",
    )
    for row in range(ids.shape[0]):
        assert ids[row].unique().numel() == topk, f"duplicate experts: {ids[row]}"


@pytest.mark.parametrize(
    "params",
    [
        (256, 8, 4, 8, "sigmoid"),  # MoeFusedGateSG32Kernel
        (64, 4, 2, 4, "softmax"),  # dynamic fallback
    ],
)
def test_moe_fused_gate_xpu_graph(params):
    num_experts, num_expert_group, topk_group, topk, scoring_func = params
    torch.manual_seed(7)
    x = torch.randn((16, num_experts), dtype=torch.bfloat16, device="xpu")
    bias = (
        None
        if scoring_func == "softmax"
        else torch.randn((num_experts,), dtype=torch.bfloat16, device="xpu")
    )
    eager_w, eager_idx = moe_fused_gate(
        x, bias, num_expert_group, topk_group, topk, scoring_func=scoring_func
    )
    graph = torch.xpu.XPUGraph()
    with torch.xpu.graph(graph):
        graph_w, graph_idx = moe_fused_gate(
            x, bias, num_expert_group, topk_group, topk, scoring_func=scoring_func
        )
    graph_w.zero_()
    graph_idx.fill_(-1)
    graph.replay()
    torch.xpu.synchronize()
    assert torch.equal(graph_w, eager_w)
    assert torch.equal(graph_idx, eager_idx)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
