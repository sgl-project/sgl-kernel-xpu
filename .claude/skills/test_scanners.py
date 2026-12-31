#!/usr/bin/env python3
"""Tests for the sgl-kernel-xpu rule scanners (scan_op_rules.py, scan_stride_overflow.py)."""

import sys
from pathlib import Path

_here = Path(__file__).resolve().parent
sys.path.insert(0, str(_here / "op-coding-rules"))
sys.path.insert(0, str(_here / "stride-overflow-safety"))

import scan_op_rules as op_rules  # noqa: E402
import scan_stride_overflow as stride_rules  # noqa: E402


class OpRulesScanner:
    strip_comment = staticmethod(op_rules.strip_comment)
    scan_lines = staticmethod(op_rules.scan_lines)


class StrideScanner:
    strip_comment = staticmethod(stride_rules.strip_comment)
    scan_lines = staticmethod(stride_rules.scan_lines)


def test_strip_comment_inline_block():
    """Inline /* ... */ in C/C++ is stripped before rule matching."""
    line = "auto x = foo(); /* .cpu() comment */"
    assert ".cpu" not in OpRulesScanner.strip_comment(line, False)
    assert ".cpu" not in StrideScanner.strip_comment(line)


def test_strip_comment_leaves_code():
    """Code before the comment is preserved."""
    line = "auto x = foo(); /* .cpu() */"
    assert "foo" in OpRulesScanner.strip_comment(line, False)


def test_op_rules_hits_and_clean():
    """Known OP-1 violations are caught; clean lines are not."""
    hits = []
    p = Path("test.cpp")
    lines = [
        (1, "auto v = tensor.item<int>();"),
        (2, "auto h = tensor.cpu();"),
        (3, "queue.wait();"),
        (4, "auto x = at::empty({1}, opts);"),
        (5, "auto q = at::xpu::getCurrentXPUStream().queue();"),
        (6, "// .cpu() in a comment is not a hit"),
    ]
    OpRulesScanner.scan_lines(p, lines, hits)
    rules = [h[2] for h in hits]
    assert "OP-1" in rules
    assert len([h for h in hits if h[2] == "OP-1"]) == 3, f"expected 3 OP-1 hits, got {len([h for h in hits if h[2] == 'OP-1'])}"


def test_op_rules_inline_block_comment_no_false_positive():
    """A .cpu() inside an inline block comment does not trigger OP-1."""
    hits = []
    p = Path("test.cpp")
    lines = [(1, "auto x = foo(); /* .cpu() would be bad */")]
    OpRulesScanner.scan_lines(p, lines, hits)
    assert not any(h[2] == "OP-1" for h in hits), f"unexpected OP-1 hits: {hits}"


def test_stride_hits_and_clean():
    """Known SO-1 violations are caught; clean lines are not."""
    hits = []
    p = Path("test.cpp")
    lines = [
        (1, "const int32_t kv_stride0 = kv.stride(0);"),
        (2, "static_cast<int32_t>(kv.stride(0));"),
        (3, "const int64_t kv_stride0 = kv.stride(0);"),
        (4, "auto offset = static_cast<int64_t>(block_id) * kv_stride0;"),
        (5, "// int32_t stride in a comment"),
    ]
    StrideScanner.scan_lines(p, lines, hits)
    rules = [h[2] for h in hits]
    assert "SO-1" in rules
    assert len([h for h in hits if h[2] == "SO-1"]) == 2, f"expected 2 SO-1 hits, got {len([h for h in hits if h[2] == 'SO-1'])}"


def test_stride_inline_block_comment_no_false_positive():
    """A stride inside an inline block comment does not trigger SO-1."""
    hits = []
    p = Path("test.cpp")
    lines = [(1, "auto x = foo(); /* int32_t stride would be bad */")]
    StrideScanner.scan_lines(p, lines, hits)
    assert not any(h[2] == "SO-1" for h in hits), f"unexpected SO-1 hits: {hits}"


def test_stride_python_ctypes_int32_stride():
    """ctypes.c_int32 with a stride-like comment is a warning; without one is not."""
    p = Path("test.py")
    lines = [
        (1, "            ctypes.c_int32,  # kv_stride0"),
        (2, "            ctypes.c_int32,  # is_column_major"),
        (3, "            ctypes.c_int64,  # scale_stride"),
    ]
    hits = []
    StrideScanner.scan_lines(p, lines, hits)
    assert len(hits) == 1, f"expected 1 hit, got {len(hits)}"
    assert hits[0][2] == "SO-1" and hits[0][3] == "warn"
    assert hits[0][1] == 1


def test_stride_python_no_c_cpp_rules():
    """Python lines do not trigger C/C++ SO-1 patterns."""
    p = Path("test.py")
    lines = [(1, "kv_stride0 = kv.stride(0)")]
    hits = []
    StrideScanner.scan_lines(p, lines, hits)
    assert not hits, f"unexpected hits: {hits}"


def main():
    tests = [
        test_strip_comment_inline_block,
        test_strip_comment_leaves_code,
        test_op_rules_hits_and_clean,
        test_op_rules_inline_block_comment_no_false_positive,
        test_stride_hits_and_clean,
        test_stride_inline_block_comment_no_false_positive,
        test_stride_python_ctypes_int32_stride,
        test_stride_python_no_c_cpp_rules,
    ]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"PASS {t.__name__}")
        except AssertionError as e:
            print(f"FAIL {t.__name__}: {e}")
            failed += 1
    print(f"{len(tests) - failed}/{len(tests)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
