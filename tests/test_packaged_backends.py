"""Regression test for an empty-per-architecture-backend packaging bug.

A released wheel can ship ``sgl_kernel/_xe35/`` (or ``_xe20/``) containing
nothing but the stub ``__init__.py`` that every wheel includes for every
known architecture (see ``build_fat_wheel.py``), with zero compiled kernels
inside it. On a machine whose device probes as that architecture, this makes
``import sgl_kernel`` non-functional for every process on that machine --
not a subtle behavioral regression, a hard failure before any model loads.

This test does **not** require any XPU hardware and does not care which
architecture, if any, the live device probes as: it inspects whatever
backend directories are actually present in the *installed* package and
asserts each one that exists is non-empty and independently importable. That
way it runs -- and is meaningful -- on any CI runner, including ones with no
Intel GPU at all, by checking whichever backend(s) happen to be in the wheel
under test (an ``_xe20``-only wheel on a CPU-only runner still exercises
``_xe20``; it just skips ``_xe35``, and vice versa). A release built for both
architectures should be exercised on a runner that lets both directories be
present (e.g. after merging with ``build_fat_wheel.py``) so both get checked
by the same CI run.

Deliberately avoids ``import sgl_kernel``: that import itself runs
``_arch.py``'s architecture probe and backend dispatch as a side effect
(see ``sgl_kernel/__init__.py``), which is exactly the code path this test
needs to be independent of, so that an empty backend is reported as "this
backend is empty" rather than being masked by, or confused with, a probe
failure.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

ARCH_DIRS = ("_xe20", "_xe35")


def _sgl_kernel_pkg_dir() -> Path:
    spec = importlib.util.find_spec("sgl_kernel")
    assert spec is not None, "sgl_kernel is not installed"
    assert spec.submodule_search_locations, "sgl_kernel has no package directory"
    return Path(spec.submodule_search_locations[0])


def _arch_dirs_present() -> list[str]:
    pkg_dir = _sgl_kernel_pkg_dir()
    return [arch for arch in ARCH_DIRS if (pkg_dir / arch).is_dir()]


@pytest.mark.parametrize("arch", ARCH_DIRS)
def test_backend_subpackage_is_not_empty_if_present(arch: str) -> None:
    pkg_dir = _sgl_kernel_pkg_dir()
    arch_dir = pkg_dir / arch
    if not arch_dir.is_dir():
        pytest.skip(f"{arch} is not shipped in this install")

    so_files = sorted(p.name for p in arch_dir.glob("*.so"))
    assert so_files, (
        f"{arch_dir} exists but contains no compiled .so files (only "
        f"{sorted(p.name for p in arch_dir.iterdir())}). A backend "
        f"directory with no kernels in it is unusable: it should either "
        f"ship real kernels or not be present in the wheel at all."
    )

    common_ops = [name for name in so_files if name.startswith("common_ops")]
    assert common_ops, (
        f"{arch_dir} has {len(so_files)} .so file(s) but none named "
        f"common_ops*; the extension that registers sgl_kernel's torch "
        f"operators for this backend is missing."
    )


@pytest.mark.parametrize("arch", ARCH_DIRS)
def test_backend_common_ops_loads_independently(arch: str) -> None:
    """Load each present backend's common_ops directly from its file path.

    Uses ``spec_from_file_location`` rather than
    ``importlib.import_module("sgl_kernel.<arch>.common_ops")`` on purpose:
    the latter would first import ``sgl_kernel`` itself, running the
    architecture probe and backend dispatch this test is meant to be
    independent of. Loading the extension module directly also means this
    test exercises every present backend's binary on whatever machine it
    runs on, not just the one the probe would select.
    """
    pkg_dir = _sgl_kernel_pkg_dir()
    arch_dir = pkg_dir / arch
    if not arch_dir.is_dir():
        pytest.skip(f"{arch} is not shipped in this install")

    common_ops_files = list(arch_dir.glob("common_ops*.so"))
    if not common_ops_files:
        pytest.fail(
            f"{arch_dir} is present but has no common_ops extension to load "
            f"(see test_backend_subpackage_is_not_empty_if_present)"
        )

    # Extension modules built with single-phase init (the common case for a
    # torch C++ extension) export a PyInit_<module_name> symbol baked in at
    # compile time; the name passed here must match it exactly, so this has
    # to be the real "common_ops", not a synthetic per-test name. Guard
    # sys.modules around it so re-running this test for both arches in one
    # process can't see a stale entry from the other.
    module_name = "common_ops"
    spec = importlib.util.spec_from_file_location(module_name, common_ops_files[0])
    assert (
        spec is not None and spec.loader is not None
    ), f"could not build an import spec for {common_ops_files[0]}"
    module = importlib.util.module_from_spec(spec)
    sys.modules.pop(module_name, None)
    try:
        spec.loader.exec_module(module)  # must not raise (e.g. undefined symbol)
    finally:
        sys.modules.pop(module_name, None)


def test_at_least_one_backend_is_present() -> None:
    """Catch the degenerate case of a wheel with neither backend populated."""
    present = _arch_dirs_present()
    assert present, (
        f"sgl_kernel at {_sgl_kernel_pkg_dir()} has none of {ARCH_DIRS} "
        f"populated; this install cannot select any backend on any device."
    )
