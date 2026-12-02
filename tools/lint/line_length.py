#!/usr/bin/env python3
# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""THE PYTHON LINE-LENGTH CHECK (docs/rules/style/python.md): ruff's E501 at the `line-length` of `pyproject.toml`, as a
ratchet.

    python3 tools/lint/line_length.py                 # the findings, `path:line: message`, for the ratchet
    python3 tools/lint/line_length.py --test-fixtures

`//:ruff` runs the selected rules with E501 ignored (the tree carries lines past the length, so ruff itself would fail on
them), and this check runs E501 alone: a line past the length that a change ADDS is refused by `//:ratchet_line_length`,
and the lines the tree carried are its baseline (`tools/lint/baselines/line_length.json`), which only shrinks.
Docs: docs/guides/tools/lint.md#line-length.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FIXDIR = ROOT / "tools" / "lint" / "fixtures"


def long_lines(args: list[str], cwd: Path = ROOT) -> list[tuple[str, int, str]]:
    """`(path, line, message)` for each line E501 refuses under `args`, as ruff reports them (JSON)."""
    run = subprocess.run(["ruff", "check", "--no-cache", "--select", "E501", "--output-format", "json", *args], cwd=cwd,
                         capture_output=True, text=True)
    if run.returncode not in (0, 1):
        raise SystemExit(f"line_length: ruff did not run (exit {run.returncode}):\n{(run.stdout + run.stderr)[-1500:]}")
    return [(os.path.relpath(f["filename"], cwd), f["location"]["row"], f["message"]) for f in json.loads(run.stdout or "[]")]


def self_test() -> int:
    """The planted file's one long line is found, at its line, and its short lines are not."""
    planted = FIXDIR / "line_length_bad.py"
    found = long_lines(["--isolated", "--line-length", "100", str(planted)])
    if [line for _, line, _ in found] != [3]:
        print(f"SELF-TEST FAILED: expected the planted line 3 of {planted.name}, got {found}", file=sys.stderr)
        return 1
    print("line_length.py --test-fixtures: PASS")
    return 0


def main() -> int:
    if "--test-fixtures" in sys.argv:
        return self_test()
    found = long_lines(["--force-exclude", "."])
    limit = re.search(r"^line-length\s*=\s*(\d+)", (ROOT / "pyproject.toml").read_text(), re.M)[1]
    for path, line, _ in found:
        print(f"  {path}:{line}: a Python line is longer than {limit} columns (docs/rules/style/python.md)")
    print(f"line_length: {len(found)} finding(s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
