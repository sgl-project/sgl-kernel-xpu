import os

import pytest
import torch
from _xpu import KNOWN_ARCHS, current_arch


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


_XPU_CACHE_FLUSH_RATIO = float(
    os.environ.get("SGL_KERNEL_XPU_CACHE_FLUSH_RATIO", "0.5")
)
_XPU_FLUSH_THRESHOLD = (
    int(torch.xpu.get_device_properties(0).total_memory * _XPU_CACHE_FLUSH_RATIO)
    if torch.xpu.is_available()
    else 0
)


@pytest.hookimpl(tryfirst=True, hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    rep = outcome.get_result()
    # Flush immediately on any setup/call/teardown failure so an OOM cannot
    # cascade into UR_RESULT_ERROR_OUT_OF_RESOURCES for subsequent tests.
    if rep.failed and torch.xpu.is_available():
        try:
            torch.xpu.synchronize()
            torch.xpu.empty_cache()
        except Exception as e:
            rep.sections.append(("xpu-flush", f"cache flush failed: {e}"))


# Synchronize after each test so async kernel faults are attributed to the
# failing test rather than the next one, while only calling empty_cache() when
# reserved memory crosses the high-water mark (failure flushes are handled in
# pytest_runtest_makereport across setup, call, and teardown phases).
@pytest.fixture(autouse=True)
def clear_xpu_cache():
    yield
    if torch.xpu.is_available():
        torch.xpu.synchronize()
        if torch.xpu.memory_reserved() >= _XPU_FLUSH_THRESHOLD:
            torch.xpu.empty_cache()


@pytest.fixture(scope="module", autouse=True)
def clear_xpu_cache_module():
    yield
    if torch.xpu.is_available():
        torch.xpu.synchronize()
        torch.xpu.empty_cache()
