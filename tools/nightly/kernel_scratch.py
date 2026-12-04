#!/usr/bin/env python3
"""Compare the kernel scratch of the staging bundle with main's, for the nightly.

Usage: kernel_scratch.py [--bundler PATH] [--upstream OLD NEW] BINARY BASE_BINARY

Lists every kernel that is worse in BINARY than in BASE_BINARY, as
tools/ci/check-kernel-resources.py --compare does, and exits with status 1 if
the scratch of a kernel increased.

On the night after a rebase, main and staging sit on different Gufo commits,
and Gufo's own changes between them can add scratch to Gufo's kernels. With
--upstream OLD NEW (main's and staging's Gufo base), a kernel whose scratch
increased is attributed to Gufo, and does not fail the check, when both hold:
  - a file that Gufo changed between OLD and NEW names the kernel, and
  - no file that Strycast changes on top of NEW names it.
Kernels are matched by their unqualified function name, as a whole word. A
kernel that Strycast's files name still fails, even if Gufo changed it too.
"""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]


def load_checker():
    path = ROOT / "tools/ci/check-kernel-resources.py"
    spec = importlib.util.spec_from_file_location("check_kernel_resources", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def function_name(demangled: str) -> str | None:
    """Return the unqualified name of a demangled kernel, without template arguments."""
    s = demangled.replace("(anonymous namespace)", "")
    m = re.match(r"(?:void\s+)?([\w:~]+?)\s*[<(]", s)
    name = (m.group(1) if m else s).split("::")[-1]
    return name if re.fullmatch(r"[A-Za-z_]\w{3,}", name) else None


def git(*args: str) -> str:
    return subprocess.run(["git", "-C", str(ROOT), *args], check=True,
                          capture_output=True, text=True).stdout


def files_naming(name: str, rev: str, files: list[str]) -> list[str]:
    if not files:
        return []
    out = subprocess.run(["git", "-C", str(ROOT), "grep", "-l", "-w", "-F", name, rev, "--", *files],
                         capture_output=True, text=True)
    if out.returncode not in (0, 1):
        raise RuntimeError(out.stderr.strip())
    return [line.split(":", 1)[1] for line in out.stdout.splitlines()]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("binary")
    ap.add_argument("base_binary")
    ap.add_argument("--bundler", default=None)
    ap.add_argument("--upstream", nargs=2, metavar=("OLD", "NEW"),
                    help="main's and staging's Gufo base commits")
    args = ap.parse_args()

    ck = load_checker()
    bundler = ck.find_bundler(args.bundler)
    base = ck.binary_kernels(args.base_binary, bundler)
    head = ck.binary_kernels(args.binary, bundler)
    ck.compare(base, head)  # prints the listing and its summary line

    grew = [n for n in head if n in base and head[n]["scratch"] > base[n]["scratch"]]
    if not grew:
        return 0
    gufo = []
    if args.upstream:
        old, new = args.upstream
        upstream_files = git("diff", "--name-only", old, new).split()
        strycast_files = git("diff", "--name-only", new, "HEAD").split()
        dm = ck.demangle(grew)
        for n in grew:
            name = function_name(dm[n])
            if not name:
                continue
            ours = files_naming(name, "HEAD", strycast_files)
            theirs = files_naming(name, new, upstream_files)
            if theirs and not ours:
                gufo.append(n)
                print(f"Gufo's change: {name}, changed upstream in {', '.join(theirs[:3])}"
                      f" ({old[:8]}..{new[:8]}); no Strycast file names it")
    left = len(grew) - len(gufo)
    note = f", {len(gufo)} of them by Gufo between main's base and this one" if gufo else ""
    kernels = "kernel" if len(grew) == 1 else "kernels"
    print(f"scratch increased in {len(grew)} {kernels} against main{note}; {left} left")
    return 1 if left else 0


if __name__ == "__main__":
    sys.exit(main())
