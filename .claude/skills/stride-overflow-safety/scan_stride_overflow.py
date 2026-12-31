#!/usr/bin/env python3
"""Heuristic scanner for int32 stride / offset overflow in src/, include/ and
python/sgl_kernel/jit/ (see SKILL.md).

Checks (C/C++ only):
  SO-1 error  tensor stride stored in / cast to a 32-bit integer
  SO-1 warn   numel() in a 32-bit integer; 32-bit variable / field /
              parameter whose name says stride
  SO-2 warn   outer index (block/page/slot/batch/token/seq) * stride with no
              64-bit cast on the line; confirm one operand is int64

Hits are candidates: confirm each one in context (a narrow inner stride with
a documented and guarded bound is fine, SO-4). The rules apply to new and
changed code: use --diff as the PR check.

Python wrappers (ctypes arg lists): SO-1 warn on `ctypes.c_int32` whose
comment names a stride-like quantity; use c_int64 unless bounded.

Usage (from anywhere in the repo):
  scan_stride_overflow.py --diff [BASE]   lines added since merge-base with
                                          BASE (default origin/main),
                                          including uncommitted and untracked
  scan_stride_overflow.py --all           every C/C++ file under src/, include/
  scan_stride_overflow.py FILE...         whole files

Exit status is 1 if any error-level hit is found.
"""

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _scan_common import ROOT, diff_lines, report_and_exit, whole_file  # noqa: E402

SCOPE = ("src", "include", "python")
CPP = {".cpp", ".hpp", ".h", ".cc", ".cxx", ".inl"}
PY = {".py"}

NARROW = r"(?:int|int32_t|uint32_t|unsigned(?:\s+int)?|short|int16_t|uint16_t)"
WIDE_CAST = re.compile(
    r"\b(?:int64_t|uint64_t|size_t|ptrdiff_t|long\s+long|index_t)\b|\bint64\b"
)

RULES = [
    (
        "SO-1",
        "error",
        re.compile(
            r"^\s*(?:const\s+)?" + NARROW + r"\s+\w+\s*=\s*[^;]*\.strides?\s*\("
        ),
        "tensor stride stored in a 32-bit integer; use int64_t",
    ),
    (
        "SO-1",
        "error",
        re.compile(r"static_cast<\s*" + NARROW + r"\s*>\s*\([^;,]*\.stride\s*\("),
        "tensor stride narrowed to 32 bits; keep int64_t or guard the bound",
    ),
    (
        "SO-1",
        "warn",
        re.compile(
            r"^\s*(?:const\s+)?"
            + NARROW
            + r"\s+\w+\s*=\s*[^;]*\.numel\s*\(|static_cast<\s*"
            + NARROW
            + r"\s*>\s*\([^;,]*\.numel\s*\("
        ),
        "numel() in a 32-bit integer; int64_t unless the tensor size is bounded",
    ),
    (
        "SO-1",
        "warn",
        re.compile(r"^\s*(?:const\s+)?" + NARROW + r"\s+\w*stride\w*\s*(?:[;,)=]|\[)"),
        "32-bit stride variable/field/parameter; int64_t unless bounded and "
        "guarded (SO-4)",
    ),
    (
        "SO-2",
        "warn",
        re.compile(
            r"\b\w*(?:block|page|slot|batch|bid|token|tok|seq)\w*\s*\*\s*"
            r"[\w.>-]*stride\w*",
            re.I,
        ),
        "outer index * stride; confirm one operand is int64 before the multiply",
    ),
]
SKIP = re.compile(r"\bconstexpr\b|\bstatic_assert\b")


def strip_comment(line: str) -> str:
    s = line.strip()
    if s.startswith(("//", "/*", "*")):
        return ""
    line = re.sub(r"/\*.*?\*/", "", line)
    return line.split("//", 1)[0]


def scan_lines(path: Path, lines, hits: list) -> None:
    is_py = path.suffix in PY
    if not is_py and path.suffix not in CPP:
        return
    rel = path.relative_to(ROOT) if path.is_absolute() else path
    for lineno, raw in lines:
        if is_py:
            if re.search(r"\bctypes\.c_int32\b", raw) and re.search(
                r"#.*(?:stride|block|page|batch|bid|token|slot|seq)",
                raw,
                re.I,
            ):
                hits.append(
                    (
                        rel,
                        lineno,
                        "SO-1",
                        "warn",
                        "ctypes.c_int32 for a stride-like arg; use c_int64 "
                        "unless bounded (SO-4)",
                        raw,
                    )
                )
        else:
            code = strip_comment(raw)
            if not code.strip() or SKIP.search(code):
                continue
            seen = set()
            for rule, sev, pat, msg in RULES:
                if rule in seen or not pat.search(code):
                    continue
                if rule == "SO-2" and WIDE_CAST.search(code):
                    continue
                seen.add(rule)
                hits.append((rel, lineno, rule, sev, msg, raw))


def main():
    import argparse

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--diff", nargs="?", const="origin/main", metavar="BASE")
    g.add_argument("--all", action="store_true")
    ap.add_argument("files", nargs="*", type=Path)
    args = ap.parse_args()

    hits = []
    if args.files:
        for f in args.files:
            p = f.resolve()
            scan_lines(p, whole_file(p), hits)
    elif args.all:
        for d in SCOPE:
            for p in sorted((ROOT / d).rglob("*")):
                if p.is_file():
                    scan_lines(p, whole_file(p), hits)
    else:
        for rel, lines in diff_lines(args.diff or "origin/main", SCOPE):
            scan_lines(ROOT / rel, lines, hits)

    return report_and_exit(hits)


if __name__ == "__main__":
    sys.exit(main())
