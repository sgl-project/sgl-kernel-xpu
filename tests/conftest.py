import importlib.util
import os
import sys

import pytest
import torch
from _xpu import KNOWN_ARCHS, current_arch

# tests/ has no __init__.py, so pytest puts tests/ on sys.path, and there the
# tests/deepklox/ folder imports as a namespace package named `deepklox`. When
# the real deepklox is not installed, `import deepklox` then succeeds, every
# "is deepklox installed?" skip guard passes, and the tests fail with
# AttributeError. The real package is a regular one (it has an __init__.py),
# which always wins over a namespace package, so only a namespace match needs
# blocking. A None entry in sys.modules makes `import deepklox` raise
# ImportError.
_deepklox_spec = importlib.util.find_spec("deepklox")
if _deepklox_spec is not None and _deepklox_spec.origin is None:
    sys.modules["deepklox"] = None


# Arch gate (arch-aware tests). An op author declares which
# arches it supports with one marker:
#
#     @pytest.mark.arch("xe20", "xe35")     # skipped on any other device
#     def test_per_tensor_quant_fp8(...):
#         ...
#
def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "long_test: slow, large-shape tests (deselect with -m 'not long_test')",
    )
    config.addinivalue_line(
        "markers",
        "arch(*names): XPU arches this op supports (xe20, xe35). The test "
        "is skipped unless the live device is one of them. No mark = "
        "arch-agnostic (runs on any device).",
    )
    config.addinivalue_line(
        "markers",
        "debug_checks: exercises value-level input checks that exist only in "
        "RelWithDebInfo builds. Skipped unless SGL_KERNEL_DEBUG_CHECKS=1 "
        "(set it when testing such a build).",
    )


# Value-level input checks (index ranges, seg_indptr, offset tables) cost a
# device -> host sync, so kernels compile them only into RelWithDebInfo builds.
# A Release build (the default) does not validate those values; feeding it bad
# ones is undefined.
_DEBUG_CHECKS_BUILD = os.environ.get("SGL_KERNEL_DEBUG_CHECKS", "0").lower() in (
    "1",
    "on",
    "true",
    "yes",
)


def pytest_runtest_setup(item):
    if item.get_closest_marker("debug_checks") is not None and not _DEBUG_CHECKS_BUILD:
        pytest.skip(
            "needs a RelWithDebInfo build; set SGL_KERNEL_DEBUG_CHECKS=1 to run"
        )

    marker = item.get_closest_marker("arch")
    if marker is None:
        return  # arch-agnostic — runs everywhere

    supported = set(marker.args)
    unknown = supported - KNOWN_ARCHS
    if unknown:
        raise pytest.UsageError(
            f"{item.nodeid}: unknown arch(s) {sorted(unknown)} in "
            f"@pytest.mark.arch; valid tags are {sorted(KNOWN_ARCHS)}."
        )

    running = current_arch()
    if running not in supported:
        pytest.skip(f"op supports {sorted(supported)}; running device is {running}")


# Disable tensor content sampling in reprs. pytest's saferepr calls
# `torch/_tensor_str.py:get_summarized_data` when formatting a failed assertion,
# which reads the tensor's data — for an XPU tensor whose backing buffer has
# been left in a bad state by a kernel failure, that read SIGSEGVs the process
# and hides the real assertion. threshold=0 makes torch print the tensor's
# metadata only, keeping the traceback intact.
torch.set_printoptions(threshold=0)


# This fixture ensures the torch defaults don't get left in modified states between
# tests (e.g., when a test fails before restoring the original value), which
# can cause subsequent tests to fail.
@pytest.fixture(autouse=True)
def reset_torch_defaults():
    orig_default_device = torch.get_default_device()
    orig_default_dtype = torch.get_default_dtype()
    yield
    torch.set_default_dtype(orig_default_dtype)
    torch.set_default_device(orig_default_device)


# This fixture ensures XPU memory is released after every test, even when the
# test raises an exception before its own torch.xpu.empty_cache() call.
# Without this, an OOM in one test leaves the cache full and causes all
# subsequent tests to fail with UR_RESULT_ERROR_OUT_OF_RESOURCES.
@pytest.fixture(autouse=True)
def clear_xpu_cache():
    if torch.xpu.is_available():
        torch.xpu.synchronize()
        torch.xpu.empty_cache()
    yield
    if torch.xpu.is_available():
        torch.xpu.synchronize()
        torch.xpu.empty_cache()
