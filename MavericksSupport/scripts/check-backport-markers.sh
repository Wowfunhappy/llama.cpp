#!/bin/bash
set -eu
cd "$(dirname "$0")/../.."
export LC_ALL=C
exec "${PYTHON3:-python3}" - "$@" <<'PY'
"""Audit the working tree, including untracked files, against the upstream base."""
import os
from pathlib import Path
import re
import subprocess
import sys


def git(*args):
    return subprocess.check_output(["git", *args])


def paths(*args):
    return {os.fsdecode(p) for p in git(*args).split(b"\0") if p and not p.startswith(b"MavericksSupport/")}


marker = re.compile(rb"(?://|/\*|\*|#|<!--|--|;)\s*MAVERICKS\b")
hunk = re.compile(rb"^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@")
base = sys.argv[1] if len(sys.argv) == 2 else git("merge-base", "HEAD", "upstream/master").strip().decode()
base = git("rev-parse", "--verify", base + "^{commit}").strip().decode()
print("Checking Mavericks changes against", base)
changed = paths("diff", "--no-renames", "--name-only", "-z", base, "--")
added = paths("diff", "--no-renames", "--diff-filter=A", "--name-only", "-z", base, "--")
added |= paths("ls-files", "--others", "--exclude-standard", "-z")
violations = []


def report(reason, line=1):
    violations.append(f"{name}:{line} {reason}")


for name in sorted(changed | added):
    path = Path(name)
    if not path.is_file() or path.is_symlink():
        report("deleted file or unsupported file type")
        continue
    lines = path.read_bytes().splitlines()
    if name in added:
        if not any(marker.search(s) for s in lines):
            report("new file without marker")
        continue
    diff = git("diff", "--no-ext-diff", "--no-color", "--no-renames", "-U0", base, "--", name)
    chunks = re.split(rb"(?m)(?=^@@ -)", diff)[1:]
    if not chunks:
        report("binary or mode change")
    for chunk in chunks:
        m = hunk.match(chunk)
        start, count = int(m[1]), int(m[2] or 1)
        if not count:
            report("deleted upstream lines", start)
            continue
        body = chunk.splitlines()[1:]
        def content(sign):
            return b"".join(b"".join(s[1:].split()) for s in body if s.startswith(sign))
        if content(b"+") == content(b"-"):
            report("whitespace-only change", start)
        if not any(marker.search(s) for s in lines[max(0,start-4):start-1+count]):
            report("missing MAVERICKS comment", start)

for failure in violations:
    print(failure)
print(f"{len(changed | added)} divergent files outside MavericksSupport, {len(violations)} violations")
sys.exit(bool(violations))
PY
