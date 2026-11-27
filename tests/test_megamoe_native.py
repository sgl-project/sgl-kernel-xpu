"""Native dispatcher parity and graph replay with independently computed shared output."""

import pytest
import torch
from sgl_kernel.deepklox_flag import set_deepklox_api, use_deepklox_api
from sgl_kernel.megamoe import (
    _require_implementation,
    megamoe_decode,
    megamoe_supported,
    megamoe_workspace,
    prepare_megamoe_weights,
)


@pytest.fixture(autouse=True)
def enable_deepklox_api():
    previous = use_deepklox_api()
    set_deepklox_api(True)
    yield
    set_deepklox_api(previous)


@pytest.mark.parametrize("tokens", [1, 3, 8, 9, 16])
def test_native_router_shared_and_graph(tokens):
    device = torch.device("xpu:0")
    ok, reason = megamoe_supported(
        512,
        10,
        256,
        64,
        num_tokens=tokens,
        router=True,
        shared="bf16_gated",
        shared_intermediate=32,
        device=device,
    )
    if not ok:
        pytest.skip(reason)
    torch.manual_seed(42)
    x = torch.randn(tokens, 256, device=device, dtype=torch.bfloat16) * 0.1
    w13 = torch.zeros(512, 128, 128, device=device, dtype=torch.uint8)
    w2 = torch.zeros(512, 256, 32, device=device, dtype=torch.uint8)
    s13 = torch.full((512, 128, 8), 127, device=device, dtype=torch.uint8)
    s2 = torch.full((512, 256, 2), 127, device=device, dtype=torch.uint8)
    router = torch.randn(512, 256, device=device, dtype=torch.bfloat16) * 0.01
    gate_up = torch.randn(64, 256, device=device, dtype=torch.bfloat16) * 0.1
    down = torch.randn(256, 32, device=device, dtype=torch.bfloat16) * 0.1
    gate = torch.randn(256, device=device, dtype=torch.bfloat16) * 0.01
    workspace = megamoe_workspace(device, 256, 32)
    logits = torch.empty(tokens, 512, device=device, dtype=torch.bfloat16)
    out = torch.empty_like(x)

    def run():
        return megamoe_decode(
            x,
            w13,
            s13,
            w2,
            s2,
            workspace,
            router_weight=router,
            shared_gate_up=gate_up,
            shared_down=down,
            shared_gate=gate,
            logits=logits,
            out=out,
        )

    # Zero routed weights make the independently computed shared expert the entire output.
    xf, guf, df, gf = (t.float().cpu() for t in (x, gate_up, down, gate))
    gu = (xf @ guf.T).to(torch.bfloat16)
    a, b = gu.chunk(2, dim=-1)
    reference = ((torch.nn.functional.silu(a) * b).float() @ df.T) * torch.sigmoid(
        xf @ gf
    ).unsqueeze(1)
    assert not torch.allclose(
        torch.zeros_like(reference), reference, rtol=0.02, atol=2e-5
    )
    run()
    torch.xpu.synchronize()
    torch.testing.assert_close(out.float().cpu(), reference, rtol=0.02, atol=2e-5)
    torch.testing.assert_close(
        logits.float().cpu(), xf @ router.float().cpu().T, rtol=0.02, atol=2e-4
    )
    w13.random_(0, 256)
    w2.random_(0, 256)
    baseline = (
        _require_implementation()
        .megamoe_decode(
            x,
            w13,
            s13,
            w2,
            s2,
            workspace,
            router_weight=router,
            shared_gate_up=gate_up,
            shared_down=down,
            shared_gate=gate,
            logits=logits,
        )
        .clone()
    )
    run()
    torch.xpu.synchronize()
    torch.testing.assert_close(out, baseline, rtol=0, atol=0)
    for _ in range(3):
        run()
    torch.xpu.synchronize()
    graph = torch.xpu.XPUGraph()
    with torch.xpu.graph(graph):
        run()
    for _ in range(3):
        out.fill_(float("nan"))
        graph.replay()
        torch.xpu.synchronize()
        torch.testing.assert_close(out, baseline, rtol=0, atol=0)


@pytest.mark.parametrize("tokens", [1, 8])
def test_native_packed_kmajor_scales_and_graph(tokens):
    device = torch.device("xpu:0")
    ok, reason = megamoe_supported(
        512,
        10,
        256,
        64,
        num_tokens=tokens,
        router=True,
        device=device,
    )
    if not ok:
        pytest.skip(reason)
    torch.manual_seed(42)
    x = torch.randn(tokens, 256, device=device, dtype=torch.bfloat16) * 0.1
    w13 = torch.randint(0, 256, (512, 128, 128), device=device, dtype=torch.uint8)
    w2 = torch.randint(0, 256, (512, 256, 32), device=device, dtype=torch.uint8)
    s13_row = torch.randint(125, 130, (512, 128, 8), device=device, dtype=torch.uint8)
    s2_row = torch.randint(125, 130, (512, 256, 2), device=device, dtype=torch.uint8)
    s13_packed = s13_row.transpose(1, 2).contiguous().view(-1)
    s2_packed = s2_row.transpose(1, 2).contiguous().view(-1)
    router = torch.randn(512, 256, device=device, dtype=torch.bfloat16) * 0.01

    row = prepare_megamoe_weights(w13, s13_row, w2, s2_row)
    kmajor = prepare_megamoe_weights(w13, s13_packed, w2, s2_packed)
    assert kmajor["w13_scale"].data_ptr() == s13_packed.data_ptr()
    assert kmajor["w2_scale"].data_ptr() == s2_packed.data_ptr()
    assert kmajor["w13_scale"].stride() == (128 * 8, 1, 128)
    assert kmajor["w2_scale"].stride() == (256 * 2, 1, 256)

    workspace = megamoe_workspace(device, 256)
    out_row = torch.empty_like(x)
    out_kmajor = torch.empty_like(x)

    def run(weights, out):
        return megamoe_decode(
            x,
            weights["w13"],
            weights["w13_scale"],
            weights["w2"],
            weights["w2_scale"],
            workspace,
            router_weight=router,
            out=out,
        )

    run(row, out_row)
    run(kmajor, out_kmajor)
    torch.xpu.synchronize()
    assert torch.isfinite(out_row).all()
    assert not torch.allclose(out_row, torch.zeros_like(out_row))
    torch.testing.assert_close(out_kmajor, out_row, rtol=0, atol=0)

    for _ in range(3):
        run(kmajor, out_kmajor)
    torch.xpu.synchronize()
    graph = torch.xpu.XPUGraph()
    with torch.xpu.graph(graph):
        run(kmajor, out_kmajor)
    for _ in range(3):
        out_kmajor.fill_(float("nan"))
        graph.replay()
        torch.xpu.synchronize()
        torch.testing.assert_close(out_kmajor, out_row, rtol=0, atol=0)
