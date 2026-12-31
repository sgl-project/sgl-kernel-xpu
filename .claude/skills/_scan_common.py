"""Shared diff/file scanning utilities for the sgl-kernel-xpu rule scanners."""

import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def whole_file(path: Path):
    text = path.read_text(errors="replace").splitlines()
    return list(enumerate(text, 1))


def git(*args) -> str:
    return subprocess.run(
        ["git", "-C", str(ROOT), *args], check=True, capture_output=True, text=True
    ).stdout


def diff_lines(base: str, scope):
    """Yield (path, [(lineno, text)]) for lines added since merge-base."""
    mb = git("merge-base", base, "HEAD").strip()
    out = git("diff", "-U0", "--no-color", "--diff-filter=AMR", mb, "--", *scope)
    files, cur, lineno = {}, None, 0
    for line in out.splitlines():
        if line.startswith("+++ "):
            cur = None if line.endswith("/dev/null") else Path(line[6:])
            if cur is not None:
                files.setdefault(cur, [])
        elif line.startswith("@@") and cur is not None:
            lineno = int(re.search(r"\+(\d+)", line).group(1))
        elif line.startswith("+") and cur is not None:
            files[cur].append((lineno, line[1:]))
            lineno += 1
    for f in git("ls-files", "--others", "--exclude-standard", "--", *scope).split():
        files[Path(f)] = whole_file(ROOT / f)
    return files.items()


def report_and_exit(hits):
    """Print hits and return the process exit code (1 on any error hit)."""
    for rel, lineno, rule, sev, msg, raw in hits:
        print(f"{rel}:{lineno}: [{rule}] {sev}: {msg}\n    {raw.strip()}")
    n_err = sum(1 for h in hits if h[3] == "error")
    print(f"{len(hits)} hit(s), {n_err} error(s), {len(hits) - n_err} warning(s)")
    return 1 if n_err else 0
