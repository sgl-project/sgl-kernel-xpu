"""Unit tests for .github/scripts/ci_rebuild.py."""

from __future__ import annotations

import importlib.util
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

SCRIPT_PATH = (
    Path(__file__).resolve().parents[2] / ".github" / "scripts" / "ci_rebuild.py"
)
_SPEC = importlib.util.spec_from_file_location("ci_rebuild", SCRIPT_PATH)
assert _SPEC is not None and _SPEC.loader is not None
ci_rebuild = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(ci_rebuild)


class TestCiRebuild(unittest.TestCase):
    def _make_build_dir(self, root: Path, complete: bool = True) -> Path:
        b = root / "build"
        b.mkdir()
        if complete:
            (b / "build.ninja").write_text("# ninja\n", encoding="utf-8")
            (b / "CMakeCache.txt").write_text("# cache\n", encoding="utf-8")
        return b

    def test_parse_git_diff_name_status_z(self) -> None:
        raw = (
            b"M\0src/sycl/MoETopKGate.cpp\0"
            b"R100\0python/sgl_kernel/old.py\0python/sgl_kernel/new.py\0"
            b"D\0tests/test_old.py\0"
        )
        self.assertEqual(
            ci_rebuild.parse_git_diff_name_status_z(raw),
            [
                "src/sycl/MoETopKGate.cpp",
                "python/sgl_kernel/old.py",
                "python/sgl_kernel/new.py",
                "tests/test_old.py",
            ],
        )

    def test_noop_for_tests_docs_ci_only(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            build_dir = self._make_build_dir(Path(tmp))
            action, _ = ci_rebuild.classify_build_action(
                [
                    "tests/test_flash_attention.py",
                    "benchmark/bench_flash_attn.py",
                    "README.md",
                    ".github/workflows/pr-test-xpu.yml",
                ],
                build_dir,
            )
            self.assertEqual(action, ci_rebuild.NO_OP)

    def test_sync_python_for_python_pkg_changes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            build_dir = self._make_build_dir(Path(tmp))
            action, _ = ci_rebuild.classify_build_action(
                ["python/sgl_kernel/attention.py", "tests/test_flash_attention.py"],
                build_dir,
            )
            self.assertEqual(action, ci_rebuild.SYNC_PYTHON)

    def test_incremental_build_for_cpp_and_headers(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            build_dir = self._make_build_dir(Path(tmp), complete=True)
            action, _ = ci_rebuild.classify_build_action(
                [
                    "src/sycl/MoETopKGate.cpp",
                    "include/sgl_kernel_ops.h",
                    "python/sgl_kernel/moe.py",
                ],
                build_dir,
            )
            self.assertEqual(action, ci_rebuild.INCREMENTAL_BUILD)

    def test_clean_build_when_build_cache_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            build_dir = self._make_build_dir(Path(tmp), complete=False)
            action, _ = ci_rebuild.classify_build_action(
                ["src/sycl/MoETopKGate.cpp"], build_dir
            )
            self.assertEqual(action, ci_rebuild.CLEAN_BUILD)

    def test_clean_build_for_cmake_pyproject_and_launcher(self) -> None:
        clean_cases = [
            ["CMakeLists.txt"],
            ["src/BuildOnLinux.cmake"],
            ["cmake/BuildFlags.cmake"],
            ["pyproject.toml"],
            ["tools/memory/compiler_launcher.py"],
        ]
        with tempfile.TemporaryDirectory() as tmp:
            build_dir = self._make_build_dir(Path(tmp), complete=True)
            for paths in clean_cases:
                with self.subTest(paths=paths):
                    action, _ = ci_rebuild.classify_build_action(paths, build_dir)
                    self.assertEqual(action, ci_rebuild.CLEAN_BUILD)

    def test_clean_build_when_forced_or_diff_failed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            build_dir = self._make_build_dir(Path(tmp), complete=True)
            action, _ = ci_rebuild.classify_build_action(
                ["tests/test_a.py"], build_dir, force_clean=True
            )
            self.assertEqual(action, ci_rebuild.CLEAN_BUILD)

            action, _ = ci_rebuild.classify_build_action(None, build_dir)
            self.assertEqual(action, ci_rebuild.CLEAN_BUILD)

    def test_sync_python_package_preserves_so_headers_and_removes_stale_py(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "src_pkg"
            dst = root / "dst_pkg"

            # Source checkout: new.py, updated __init__.py, jit/op.py
            (src / "jit").mkdir(parents=True)
            (src / "__init__.py").write_text("v = 2\n", encoding="utf-8")
            (src / "new_mod.py").write_text("x = 1\n", encoding="utf-8")
            (src / "jit" / "op.py").write_text("y = 2\n", encoding="utf-8")
            (src / "__pycache__").mkdir()
            (src / "__pycache__" / "junk.pyc").write_bytes(b"pyc")

            # Installed destination: precompiled .so files + CMake-installed
            # include/ headers + stale .py + __pycache__
            (dst / "_xe20").mkdir(parents=True)
            (dst / "include" / "sgl_kernel" / "jit_kernel").mkdir(parents=True)
            (dst / "include" / "sgl_kernel" / "stage").mkdir(parents=True)
            (dst / "stale_dir").mkdir(parents=True)
            (dst / "__pycache__").mkdir(parents=True)
            (dst / "libsgl_arch_probe.so").write_bytes(b"ELF_PROBE")
            (dst / "_xe20" / "common_ops.abi3.so").write_bytes(b"ELF_COMMON")
            (dst / "include" / "sgl_kernel" / "jit_kernel" / "utils.hpp").write_text(
                "// jit header\n", encoding="utf-8"
            )
            (dst / "include" / "sgl_kernel" / "stage" / "decode.hpp").write_text(
                "// stage header\n", encoding="utf-8"
            )
            (dst / "include" / "sgl_kernel" / "aligned_vec.h").write_text(
                "// aligned vec\n", encoding="utf-8"
            )
            (dst / "__init__.py").write_text("v = 1\n", encoding="utf-8")
            (dst / "removed_mod.py").write_text("old\n", encoding="utf-8")
            (dst / "stale_dir" / "gone.py").write_text("gone\n", encoding="utf-8")
            (dst / "__pycache__" / "old.pyc").write_bytes(b"oldpyc")

            ci_rebuild.sync_python_package(src, dst)

            # Precompiled .so preserved byte-for-byte
            self.assertEqual((dst / "libsgl_arch_probe.so").read_bytes(), b"ELF_PROBE")
            self.assertEqual(
                (dst / "_xe20" / "common_ops.abi3.so").read_bytes(), b"ELF_COMMON"
            )
            # CMake-installed headers preserved
            self.assertEqual(
                (dst / "include" / "sgl_kernel" / "jit_kernel" / "utils.hpp").read_text(
                    encoding="utf-8"
                ),
                "// jit header\n",
            )
            self.assertEqual(
                (dst / "include" / "sgl_kernel" / "stage" / "decode.hpp").read_text(
                    encoding="utf-8"
                ),
                "// stage header\n",
            )
            self.assertEqual(
                (dst / "include" / "sgl_kernel" / "aligned_vec.h").read_text(
                    encoding="utf-8"
                ),
                "// aligned vec\n",
            )
            # Updated/new Python files copied
            self.assertEqual(
                (dst / "__init__.py").read_text(encoding="utf-8"), "v = 2\n"
            )
            self.assertEqual(
                (dst / "new_mod.py").read_text(encoding="utf-8"), "x = 1\n"
            )
            self.assertEqual(
                (dst / "jit" / "op.py").read_text(encoding="utf-8"), "y = 2\n"
            )
            # Stale files, stale dirs, and __pycache__ removed
            self.assertFalse((dst / "removed_mod.py").exists())
            self.assertFalse((dst / "stale_dir").exists())
            self.assertFalse((dst / "__pycache__").exists())

    def test_incremental_build_touches_changed_inputs_before_install_and_keeps_build(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            build_dir = self._make_build_dir(repo, complete=True)
            (repo / "src" / "sycl").mkdir(parents=True)
            (repo / "include").mkdir(parents=True)

            changed_cpp = repo / "src" / "sycl" / "op.cpp"
            changed_hdr = repo / "include" / "op.h"
            unchanged_cpp = repo / "src" / "sycl" / "other.cpp"
            cached_obj = build_dir / "op.o"

            changed_cpp.write_text("// cpp\n", encoding="utf-8")
            changed_hdr.write_text("// hdr\n", encoding="utf-8")
            unchanged_cpp.write_text("// other\n", encoding="utf-8")
            cached_obj.write_bytes(b"ELF")

            # Simulate image-baked build/ where prebuilt objects are newer than
            # checked-out sources before timestamp invalidation.
            old_src_ts = 1_700_000_000
            obj_ts = 1_700_000_100
            os.utime(changed_cpp, (old_src_ts, old_src_ts))
            os.utime(changed_hdr, (old_src_ts, old_src_ts))
            os.utime(unchanged_cpp, (old_src_ts, old_src_ts))
            os.utime(cached_obj, (obj_ts, obj_ts))

            observed: dict[str, object] = {}

            def fake_install(repo_dir: Path) -> None:
                observed["repo_dir"] = repo_dir
                observed["build_preserved"] = (
                    (build_dir / "build.ninja").is_file()
                    and (build_dir / "CMakeCache.txt").is_file()
                    and cached_obj.is_file()
                )
                observed["cpp_mtime"] = changed_cpp.stat().st_mtime
                observed["hdr_mtime"] = changed_hdr.stat().st_mtime
                observed["unchanged_mtime"] = unchanged_cpp.stat().st_mtime
                observed["obj_mtime"] = cached_obj.stat().st_mtime

            changed_paths = [
                "src/sycl/op.cpp",
                "include/op.h",
                "src/sycl/deleted.cpp",
                "python/sgl_kernel/op.py",
            ]
            with (
                mock.patch.object(
                    ci_rebuild, "get_changed_paths", return_value=changed_paths
                ),
                mock.patch.object(
                    ci_rebuild, "run_uv_install", side_effect=fake_install
                ) as mock_install,
                mock.patch.object(ci_rebuild, "verify_import") as mock_verify,
            ):
                rc = ci_rebuild.main(
                    ["--repo-dir", str(repo), "--old-head", "aaa", "--new-head", "bbb"]
                )

            self.assertEqual(rc, 0)
            mock_install.assert_called_once_with(repo.resolve())
            mock_verify.assert_called_once_with()
            self.assertTrue(observed["build_preserved"])
            self.assertGreater(observed["cpp_mtime"], observed["obj_mtime"])
            self.assertGreater(observed["hdr_mtime"], observed["obj_mtime"])
            self.assertEqual(observed["unchanged_mtime"], old_src_ts)


if __name__ == "__main__":
    unittest.main()
