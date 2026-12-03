#!/usr/bin/env python3
"""Fail if a built sgl-kernel-xpu wheel ships an empty per-architecture backend.

``sgl_kernel`` ships one compiled backend per Intel GPU architecture under
``sgl_kernel/_xe20/`` (Xe2/BMG) and ``sgl_kernel/_xe35/`` (Xe3P/CRI), selected
at import time by ``python/sgl_kernel/_arch.py`` via ``libsgl_arch_probe.so``.
Every wheel ships the stub ``__init__.py`` for every known backend regardless
of which one it actually built (see ``build_fat_wheel.py``'s
``_arch_dirs_in()``), so a backend directory existing in the wheel's file
list does not mean it is usable -- only a non-empty one, with a real
``common_ops`` extension, is.

A release pipeline that produces (or fetches, then republishes) a wheel whose
``_xe35/`` is nothing but that stub ``__init__.py`` ships a package that is
100% non-functional on that architecture: ``_arch.py``'s ``load_backend()``
either fails the architecture probe outright (if the probe binary was also
built without support for that device) or raises "the selected sgl_kernel
backend '_xe35' is not installed" the moment any code imports ``sgl_kernel``
-- before any model loads, on every single process that tries to use it.

Run this against any already-built wheel file, independent of whether it was
produced by ``build_fat_wheel.py``/``build_multiarch_wheel.py`` in this repo
or fetched from elsewhere (e.g. an internal build pipeline), as the last gate
before a wheel is published.

Usage:
    check_wheel_arches.py WHEEL [--require xe20,xe35]
"""

from __future__ import annotations

import argparse
import sys
import zipfile
from pathlib import Path

ARCH_DIRS = ("_xe20", "_xe35")

_PROBE_PATH = "sgl_kernel/libsgl_arch_probe.so"


def check_wheel(wheel: Path, required: set[str]) -> list[str]:
    """Return a list of human-readable problems found in ``wheel`` (empty if ok)."""
    with zipfile.ZipFile(wheel) as zf:
        names = zf.namelist()

    problems = []

    if not any(n == _PROBE_PATH for n in names):
        problems.append(
            f"{_PROBE_PATH} is missing; backend selection would fail at import "
            "time for every architecture, not just the ones below."
        )

    for arch in sorted(required):
        prefix = f"sgl_kernel/{arch}/"
        present = any(n.startswith(prefix) for n in names)
        if not present:
            # This arch isn't shipped in this wheel at all (e.g. a
            # single-arch build). That is a different, intentional case --
            # not the "stub shipped, nothing compiled" bug this script
            # exists to catch.
            continue
        has_common_ops = any(
            n.startswith(prefix) and n.split("/")[-1].startswith("common_ops")
            for n in names
        )
        if not has_common_ops:
            so_count = sum(
                1 for n in names if n.startswith(prefix) and n.endswith(".so")
            )
            problems.append(
                f"sgl_kernel/{arch}/ is present but has no common_ops extension "
                f"module ({so_count} other .so file(s) found). This is a "
                f"stub-only backend: `import sgl_kernel` will fail (or silently "
                f"never select this architecture) on any machine that probes "
                f"as {arch}."
            )

    return problems


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("wheel", type=Path)
    ap.add_argument(
        "--require",
        default=",".join(ARCH_DIRS),
        help=(
            "comma-separated arch dirs that must be non-empty if present in "
            "the wheel at all (default: %(default)s)"
        ),
    )
    args = ap.parse_args()

    if not args.wheel.is_file():
        sys.exit(f"error: {args.wheel}: not found")

    required = {a.strip() for a in args.require.split(",") if a.strip()}
    problems = check_wheel(args.wheel, required)

    if problems:
        print(f"error: {args.wheel} failed the per-architecture backend check:")
        for problem in problems:
            print(f"  - {problem}")
        sys.exit(1)

    print(f"ok: {args.wheel} — all present per-architecture backends are non-empty")


if __name__ == "__main__":
    main()
