"""CPU tests for availability, dispatcher registration and error propagation."""

import builtins
import sys
from types import SimpleNamespace
from unittest import mock

import pytest
import sgl_kernel.deepklox_utils as deepklox_utils
import torch
from sgl_kernel import megamoe
from sgl_kernel.deepklox_flag import set_deepklox_api, use_deepklox_api


@pytest.fixture(autouse=True)
def restore_flag():
    previous = use_deepklox_api()
    megamoe._native_implementation.cache_clear()
    set_deepklox_api(True)
    yield
    megamoe._native_implementation.cache_clear()
    set_deepklox_api(previous)


@pytest.fixture
def implementation(monkeypatch):
    module = SimpleNamespace(
        _C=SimpleNamespace(megamoe_decode=object()),
        MEGAMOE_MAX_TOKENS=16,
        megamoe_supported=mock.Mock(return_value=(True, "")),
        megamoe_workspace=mock.Mock(),
        megamoe_decode=mock.Mock(),
    )
    monkeypatch.setitem(sys.modules, "deepklox", module)
    return module


def test_disabled_does_not_import_or_call(implementation):
    set_deepklox_api(False)
    with mock.patch("builtins.__import__", side_effect=AssertionError("imported")):
        assert not megamoe.has_megamoe()
        assert not megamoe.megamoe_supported(512, 10, 256, 64)[0]
        with pytest.raises(RuntimeError, match="USE_DEEPKLOX"):
            megamoe.megamoe_workspace(torch.device("xpu"), 256)
    implementation.megamoe_decode.assert_not_called()


def test_native_availability_and_actual_dimensions(implementation):
    assert megamoe.has_megamoe()
    device = torch.device("xpu:1")
    assert megamoe.megamoe_supported(
        512,
        10,
        256,
        64,
        num_tokens=8,
        router=True,
        router_scoring="sigmoid",
        shared="bf16_gated",
        shared_intermediate=32,
        device=device,
    ) == (True, "")
    implementation.megamoe_supported.assert_called_once_with(
        512,
        10,
        256,
        64,
        num_tokens=8,
        router=True,
        router_scoring="sigmoid",
        shared="bf16_gated",
        shared_intermediate=32,
        swiglu_limit=None,
        quantized_x=False,
        device=device,
    )
    implementation.megamoe_supported.return_value = (False, "unsupported dimensions")
    assert not megamoe.megamoe_supported(512, 10, 320, 64, device=device)[0]


@pytest.mark.parametrize(
    "attribute",
    [
        "_C",
        "_C.megamoe_decode",
        "megamoe_supported",
        "megamoe_workspace",
        "megamoe_decode",
    ],
)
def test_missing_native_or_old_dependency_is_unavailable(implementation, attribute):
    owner = implementation
    if attribute.startswith("_C."):
        owner = implementation._C
        attribute = attribute.split(".")[1]
    delattr(owner, attribute)
    with mock.patch(
        "sgl_kernel.megamoe.import_deepklox", wraps=megamoe.import_deepklox
    ) as load:
        assert not megamoe.has_megamoe()
        assert not megamoe.megamoe_supported(512, 10, 256, 64)[0]
        load.assert_called_once_with(optional=True)


def test_cached_implementation_preserves_runtime_toggle(implementation):
    args = _inputs()
    with mock.patch(
        "sgl_kernel.megamoe.import_deepklox", wraps=megamoe.import_deepklox
    ) as load:
        assert megamoe.has_megamoe()
        set_deepklox_api(False)
        assert not megamoe.has_megamoe()
        with pytest.raises(RuntimeError, match="USE_DEEPKLOX"):
            megamoe.megamoe_decode(*args)
        set_deepklox_api(True)
        for _ in range(2):
            megamoe.megamoe_decode(*args)
        load.assert_called_once_with(optional=True)
    assert implementation.megamoe_decode.call_count == 2


@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("layout", ["row", "column", "strided"])
def test_prepare_scales_and_shared_layout(packed, layout):
    weight = torch.zeros(2, 64, 32, dtype=torch.uint8)
    logical = torch.arange(256).to(torch.uint8).reshape(2, 64, 2)
    scale = logical.transpose(1, 2).contiguous().view(-1) if packed else logical
    down = torch.arange(128 * 128, dtype=torch.float32).reshape(128, 128)
    if layout == "column":
        down = down.T
    elif layout == "strided":
        down = down[::2, ::2]
    expected = down.clone()

    prepared = megamoe.prepare_megamoe_weights(
        weight, scale, weight, scale, shared_down=down
    )

    assert prepared["w13"] is weight and prepared["w2"] is weight
    torch.testing.assert_close(prepared["w13_scale"], logical)
    torch.testing.assert_close(prepared["w2_scale"], logical)
    if packed:  # an unpadded surface is passed as its K-major view, no copy
        assert prepared["w13_scale"].data_ptr() == scale.data_ptr()
        assert prepared["w13_scale"].stride() == (128, 1, 64)
    torch.testing.assert_close(prepared["shared_down"], expected)
    if layout == "strided":
        assert prepared["shared_down"].is_contiguous()
    else:
        assert prepared["shared_down"] is down


def test_prepare_padded_scale_surface_and_unquantized_weights():
    weight = torch.zeros(2, 48, 32, dtype=torch.uint8)
    logical = torch.arange(192).to(torch.uint8).reshape(2, 48, 2)
    surface = torch.full((2, 2, 64), 255, dtype=torch.uint8)
    surface[:, :, :48] = logical.transpose(1, 2)
    prepared = megamoe.prepare_megamoe_weights(
        weight, surface.view(-1), weight, surface.view(-1)
    )
    torch.testing.assert_close(prepared["w13_scale"], logical)
    with pytest.raises(ValueError, match="MXFP4 scales"):
        megamoe.prepare_megamoe_weights(weight, logical[:, :1], weight, logical)
    undersized_weight = torch.zeros(2, 128, 128, dtype=torch.uint8)
    undersized_scale = torch.zeros(2 * 8 * 64, dtype=torch.uint8)
    with pytest.raises(ValueError, match="MXFP4 scales"):
        megamoe.prepare_megamoe_weights(
            undersized_weight, undersized_scale, undersized_weight, undersized_scale
        )
    unquantized = weight.to(torch.bfloat16)
    prepared = megamoe.prepare_megamoe_weights(unquantized, None, unquantized, None)
    assert prepared["w13"] is unquantized
    assert prepared["w13_scale"] is None and prepared["w2_scale"] is None


def test_support_probe_delegates_device_and_dimension_checks(implementation):
    implementation.megamoe_supported.return_value = (False, "native rejection")
    device = torch.device("cpu")
    assert megamoe.megamoe_supported(512, 10, 256, 64, device=device) == (
        False,
        "native rejection",
    )
    assert implementation.megamoe_supported.call_args.kwargs["device"] == device
    assert not megamoe.megamoe_supported(512, 10, 0, 64)[0]
    assert implementation.megamoe_supported.call_args.args == (512, 10, 0, 64)


def test_missing_optional_dependency_but_not_broken_import():
    original = builtins.__import__

    def failing_import(error):
        def import_module(name, *args, **kwargs):
            if name == "deepklox":
                raise error
            return original(name, *args, **kwargs)

        return import_module

    with mock.patch(
        "builtins.__import__",
        side_effect=failing_import(
            ModuleNotFoundError("No module named 'deepklox'", name="deepklox")
        ),
    ) as load:
        assert not megamoe.has_megamoe()
        assert not megamoe.has_megamoe()
        assert load.call_count == 1
        assert deepklox_utils.import_deepklox(optional=True) is None
        with pytest.raises(ImportError, match="implemented only by"):
            deepklox_utils.import_deepklox()
    megamoe._native_implementation.cache_clear()
    for error in (
        ModuleNotFoundError("missing dependency", name="broken_dependency"),
        ImportError("undefined symbol"),
        RuntimeError("initialization failed"),
    ):
        with mock.patch("builtins.__import__", side_effect=failing_import(error)):
            for _ in range(2):
                with pytest.raises(type(error)):
                    megamoe.has_megamoe()


def _inputs():
    x = torch.arange(8, dtype=torch.bfloat16).reshape(2, 4)
    weights = torch.zeros(1, 4, 2, dtype=torch.uint8)
    scales = torch.ones(1)
    workspace = megamoe.MegaMoeWorkspace(
        torch.empty(1), torch.zeros(1), torch.zeros(1, dtype=torch.int32)
    )
    return x, weights, scales, weights, scales, workspace


def test_registered_dispatch_outputs_and_errors(implementation):
    args = _inputs()

    def decode(x, *weights, out, workspace, **kwargs):
        out.copy_(x * 2)
        workspace.sync.add_(1)

    implementation.megamoe_decode.side_effect = (
        lambda x, w13, s13, w2, s2, workspace, **kw: decode(
            x, workspace=workspace, **kw
        )
    )
    output = megamoe.megamoe_decode(
        *args, topk_ids=torch.zeros(2, 1, dtype=torch.int32)
    )
    torch.testing.assert_close(output, args[0] * 2)
    assert args[-1].sync.item() == 1
    schema = str(torch.ops.sgl_kernel.megamoe_decode.default._schema)
    assert "Tensor(a!) act" in schema and "Tensor(d!) out" in schema
    implementation.megamoe_decode.side_effect = ValueError("invalid layout")
    with pytest.raises(ValueError, match="invalid layout"):
        megamoe.megamoe_decode_mxfp4(*args)
    set_deepklox_api(False)
    with pytest.raises(RuntimeError, match="USE_DEEPKLOX"):
        torch.ops.sgl_kernel.megamoe_decode_mxfp4.default(
            *args[:5],
            args[5].act,
            args[5].y,
            args[5].sync,
            output,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            1.0,
            None,
            None,
            None,
            None,
        )


def test_fake_dispatch_does_not_call_dependency(implementation, monkeypatch):
    from torch._subclasses.fake_tensor import FakeTensorMode

    args = _inputs()
    monkeypatch.setattr(
        megamoe,
        "_require_implementation",
        mock.Mock(side_effect=AssertionError("checked implementation")),
    )
    with FakeTensorMode() as mode:
        tensors = [mode.from_tensor(value) for value in args[:5]]
        workspace = megamoe.MegaMoeWorkspace(
            mode.from_tensor(args[5].act),
            mode.from_tensor(args[5].y),
            mode.from_tensor(args[5].sync),
        )
        output = megamoe.megamoe_decode(*tensors, workspace)
        assert output.shape == (2, 4)
    implementation.megamoe_decode.assert_not_called()


def test_new_decode_arguments_and_single_implementation_check(
    implementation, monkeypatch
):
    args = _inputs()
    require = mock.Mock(wraps=megamoe._require_implementation)
    monkeypatch.setattr(megamoe, "_require_implementation", require)
    options = dict(
        router_bias=torch.zeros(256),
        expert_start=64,
        router_x=torch.ones_like(args[0]),
        shared_mod=4,
        shared_rem=2,
        shared_expert=torch.zeros(64, dtype=torch.uint8),
        shared_gate_up_scale=torch.ones(1),
        shared_down_scale=torch.ones(1),
    )

    output = megamoe.megamoe_decode(*args, **options)

    require.assert_called_once_with()
    implementation.megamoe_decode.assert_called_once()
    forwarded = implementation.megamoe_decode.call_args.kwargs
    assert forwarded["out"] is output
    for name, value in options.items():
        if isinstance(value, torch.Tensor):
            assert forwarded[name] is value
        else:
            assert forwarded[name] == value


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_unquantized_decode_output_shape_and_dtype(implementation, dtype):
    x, _, _, _, _, workspace = _inputs()
    x = x.to(dtype)
    w13 = torch.zeros(1, 4, 6, dtype=dtype)
    w2 = torch.zeros(1, 3, 4, dtype=dtype)

    output = megamoe.megamoe_decode(x, w13, None, w2, None, workspace)

    assert output.shape == x.shape and output.dtype is dtype
    assert implementation.megamoe_decode.call_args.args[2] is None
    assert implementation.megamoe_decode.call_args.args[4] is None


def test_legacy_decode_alias_and_registered_op(implementation):
    assert megamoe.megamoe_decode_mxfp4 is megamoe.megamoe_decode
    args = _inputs()
    output = torch.empty_like(args[0])
    torch.ops.sgl_kernel.megamoe_decode_mxfp4.default(
        *args[:5],
        args[5].act,
        args[5].y,
        args[5].sync,
        output,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        1.0,
        None,
        None,
        None,
        None,
    )

    implementation.megamoe_decode.assert_called_once()
    assert implementation.megamoe_decode.call_args.kwargs["expert_start"] == 0
