#!/usr/bin/env python3
"""Smart PR rebuild driver for pr-test-xpu.yml.

Compares the nightly Docker image's baked commit (`--old-head`) against the
checked-out PR merge commit (`--new-head`) and picks the minimal sound action:

- CLEAN_BUILD:       `rm -rf build` + `uv pip install` when build system,
                     CMake/flags, packaging, or compiler launcher changed (or
                     `build/` cache is missing / `SGL_FORCE_CLEAN_BUILD=1`).
- INCREMENTAL_BUILD: keep the image's `build/` tree and let Ninja recompile
                     only changed `src/` / `include/` translation units.
- SYNC_PYTHON:       skip C++ compilation completely and sync `python/sgl_kernel`
                     into site-packages while preserving precompiled `.so` files
                     and CMake-installed `include/` headers.
- NO_OP:             no C++, build, or Python package files changed; reuse the
                     image's installed `sgl_kernel` as-is.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Iterable, Sequence

CLEAN_BUILD = "CLEAN_BUILD"
INCREMENTAL_BUILD = "INCREMENTAL_BUILD"
SYNC_PYTHON = "SYNC_PYTHON"
NO_OP = "NO_OP"


def _norm(path: str) -> str:
    p = path.replace("\\", "/")
    while p.startswith("./"):
        p = p[2:]
    return p


def is_clean_build_path(path: str) -> bool:
    p = _norm(path)
    return (
        p == "CMakeLists.txt"
        or p.endswith("/CMakeLists.txt")
        or p == "pyproject.toml"
        or p.startswith("cmake/")
        or p.startswith("tools/memory/")
        or (p.startswith("src/") and p.endswith(".cmake"))
    )


def is_cpp_source_path(path: str) -> bool:
    p = _norm(path)
    return (
        p.startswith("src/") or p.startswith("include/")
    ) and not is_clean_build_path(p)


def is_python_pkg_path(path: str) -> bool:
    return _norm(path).startswith("python/sgl_kernel/")


def parse_git_diff_name_status_z(raw: bytes) -> list[str]:
    """Parse `git diff --name-status -z` output into a flat list of changed paths."""
    if not raw:
        return []
    tokens = [
        t.decode("utf-8", errors="surrogateescape") for t in raw.split(b"\0") if t
    ]
    paths: list[str] = []
    i = 0
    while i < len(tokens):
        status = tokens[i]
        i += 1
        if status.startswith(("R", "C")):
            if i + 1 < len(tokens):
                paths.append(_norm(tokens[i]))
                paths.append(_norm(tokens[i + 1]))
            i += 2
        else:
            if i < len(tokens):
                paths.append(_norm(tokens[i]))
            i += 1
    return paths


def get_changed_paths(repo_dir: Path, old_head: str, new_head: str) -> list[str] | None:
    """Return changed file paths between old_head and new_head, or None on git error."""
    if not old_head or not new_head:
        return None
    if old_head == new_head:
        return []
    proc = subprocess.run(
        ["git", "diff", "--name-status", "-z", old_head, new_head],
        cwd=repo_dir,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="replace").strip()
        print(
            f"[ci_rebuild] git diff failed ({proc.returncode}): {err}", file=sys.stderr
        )
        return None
    return parse_git_diff_name_status_z(proc.stdout)


def classify_build_action(
    changed_paths: Sequence[str] | None,
    build_dir: Path,
    force_clean: bool = False,
) -> tuple[str, str]:
    """Decide build action and human-readable reason."""
    if force_clean:
        return CLEAN_BUILD, "SGL_FORCE_CLEAN_BUILD is enabled"
    if changed_paths is None:
        return CLEAN_BUILD, "unable to compute git diff against image commit"

    clean_hits = [p for p in changed_paths if is_clean_build_path(p)]
    if clean_hits:
        return CLEAN_BUILD, f"build/CMake files changed ({', '.join(clean_hits[:5])})"

    cpp_hits = [p for p in changed_paths if is_cpp_source_path(p)]
    if cpp_hits:
        has_ninja = (build_dir / "build.ninja").is_file()
        has_cache = (build_dir / "CMakeCache.txt").is_file()
        if has_ninja and has_cache:
            return (
                INCREMENTAL_BUILD,
                f"C++/SYCL files changed ({len(cpp_hits)} paths); reusing build/ for Ninja incremental rebuild",
            )
        return CLEAN_BUILD, "C++/SYCL files changed and build/ cache is missing"

    py_hits = [p for p in changed_paths if is_python_pkg_path(p)]
    if py_hits:
        return (
            SYNC_PYTHON,
            f"only Python package files changed ({len(py_hits)} paths); syncing python/sgl_kernel",
        )

    return NO_OP, "no C++/build/python package changes; reusing image wheel"


def is_compiled_binary(path: Path) -> bool:
    return ".so" in path.suffixes


def _is_in_preserved_dir(path: Path, dst_pkg_dir: Path) -> bool:
    rel_parts = path.relative_to(dst_pkg_dir).parts
    return bool(rel_parts) and rel_parts[0] == "include"


def sync_python_package(src_pkg_dir: Path, dst_pkg_dir: Path) -> None:
    """Sync python/sgl_kernel into site-packages/sgl_kernel while keeping *.so and include/."""
    if not src_pkg_dir.is_dir():
        raise FileNotFoundError(f"Source package dir not found: {src_pkg_dir}")
    if not dst_pkg_dir.is_dir():
        raise FileNotFoundError(f"Installed package dir not found: {dst_pkg_dir}")

    # 1. Remove stale Python files and __pycache__, preserving CMake-installed
    #    compiled .so binaries and the installed include/ header tree.
    for root, dirs, files in os.walk(dst_pkg_dir, topdown=False):
        root_path = Path(root)
        if _is_in_preserved_dir(root_path, dst_pkg_dir):
            continue
        for d in dirs:
            d_path = root_path / d
            if _is_in_preserved_dir(d_path, dst_pkg_dir):
                continue
            if d == "__pycache__":
                shutil.rmtree(d_path)
            elif d_path.is_dir() and not any(d_path.iterdir()):
                d_path.rmdir()
        for f in files:
            f_path = root_path / f
            if not is_compiled_binary(f_path):
                f_path.unlink()

    # 2. Copy fresh Python files from checkout.
    for root, dirs, files in os.walk(src_pkg_dir):
        dirs[:] = [d for d in dirs if d != "__pycache__"]
        rel_root = Path(root).relative_to(src_pkg_dir)
        dst_root = dst_pkg_dir / rel_root
        dst_root.mkdir(parents=True, exist_ok=True)
        for f in files:
            if f.endswith((".pyc", ".pyo")):
                continue
            shutil.copy2(Path(root) / f, dst_root / f)

    # 3. Sanity check: compiled shared libraries must still be present.
    if not any(is_compiled_binary(p) for p in dst_pkg_dir.rglob("*") if p.is_file()):
        raise RuntimeError(
            f"No compiled .so files found in {dst_pkg_dir} after Python sync"
        )


def touch_existing_paths(repo_dir: Path, paths: Iterable[str]) -> None:
    """Ensure changed C++/SYCL files have fresh mtimes for Ninja."""
    for rel in paths:
        if is_cpp_source_path(rel):
            p = repo_dir / rel
            if p.is_file():
                os.utime(p, None)


def find_installed_pkg_dir() -> Path:
    proc = subprocess.run(
        [sys.executable, "-c", "import sgl_kernel; print(sgl_kernel.__file__)"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=True,
    )
    return Path(proc.stdout.strip()).resolve().parent


def run_uv_install(repo_dir: Path) -> None:
    subprocess.run(
        [
            "uv",
            "pip",
            "install",
            "-v",
            "--no-build-isolation",
            "--reinstall-package",
            "sglang-kernel-xpu",
            ".",
        ],
        cwd=repo_dir,
        check=True,
    )


def verify_import() -> None:
    subprocess.run(
        [sys.executable, "-c", "import sgl_kernel; print(sgl_kernel.__file__)"],
        check=True,
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Smart PR rebuild for sgl-kernel-xpu")
    parser.add_argument("--repo-dir", type=Path, default=Path.cwd())
    parser.add_argument("--old-head", required=True)
    parser.add_argument("--new-head", default="HEAD")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    repo_dir = args.repo_dir.resolve()
    build_dir = repo_dir / "build"
    force_clean = os.environ.get("SGL_FORCE_CLEAN_BUILD", "").lower() in (
        "1",
        "true",
        "yes",
    )

    changed_paths = get_changed_paths(repo_dir, args.old_head, args.new_head)
    action, reason = classify_build_action(changed_paths, build_dir, force_clean)

    print(f"[ci_rebuild] old_head={args.old_head} new_head={args.new_head}")
    if changed_paths is not None:
        preview = ", ".join(changed_paths[:10])
        suffix = (
            f" ... (+{len(changed_paths) - 10} more)" if len(changed_paths) > 10 else ""
        )
        print(f"[ci_rebuild] changed files ({len(changed_paths)}): {preview}{suffix}")
    print(f"[ci_rebuild] action={action} ({reason})")

    if args.dry_run:
        return 0

    if action == CLEAN_BUILD:
        if build_dir.exists():
            print(f"[ci_rebuild] removing {build_dir}")
            shutil.rmtree(build_dir)
        run_uv_install(repo_dir)
    elif action == INCREMENTAL_BUILD:
        assert changed_paths is not None
        touch_existing_paths(repo_dir, changed_paths)
        run_uv_install(repo_dir)
    elif action == SYNC_PYTHON:
        dst_pkg_dir = find_installed_pkg_dir()
        src_pkg_dir = repo_dir / "python" / "sgl_kernel"
        print(f"[ci_rebuild] syncing {src_pkg_dir} -> {dst_pkg_dir}")
        sync_python_package(src_pkg_dir, dst_pkg_dir)
    elif action == NO_OP:
        pass
    else:
        raise ValueError(f"Unknown build action: {action}")

    verify_import()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
