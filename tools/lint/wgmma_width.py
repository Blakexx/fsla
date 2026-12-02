#!/usr/bin/env python3
"""THE TENSOR STEP'S WIDTH LINT (gating, docs/specs/kernels/carry-execution-tile.md): no library kernel issues a
`wgmma.mma_async` step wider than 64 columns. A GROUP is a layout and its steps are shaped to it, narrow up to 64 columns and
never wider: a layout wider than a step is several 64-column steps (warpline's H100 card: a 64-column step already runs the
tensor pipe at its rate, `tensor` m64n64k16 bf16.f32 at four warp instructions in 32 cycles and the `wgmma.step` cost 32 cycles
alone, so past 64 a wider step buys no tensor time; the card states no wider step's cost). Hopper's form: a step of another
instruction family is not read (docs/specs/kernels/carry-execution-tile.md).

Reads every device and host source of `csrc/fsla` (the library's own; `csrc/third_party` is vendored) and fails on a
`wgmma.mma_async` mnemonic of shape `m<M>n<N>k<K>` with N over 64. Comments are text and pass. The mnemonic is read as written
in the source: a shape spelled by a template argument or built from string pieces is not seen (the rule
`docs/rules/kernels/mma.md` is reviewed for it).

`--test-fixtures` (the graph's `//tools/lint:wgmma_width_fixtures`): the wide fixture must fire on each of its wide steps and
the narrow fixture on none.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CSRC = ROOT / "csrc" / "fsla"
FIXDIR = ROOT / "tools" / "lint" / "fixtures"
SUFFIXES = (".cu", ".cuh", ".cpp", ".h", ".hpp")

#: the widest step a library kernel issues, in columns
MAX_COLUMNS = 64

STEP = re.compile(r"wgmma\.mma_async[\w.]*?\.m(\d+)n(\d+)k(\d+)")
COMMENT = re.compile(r"/\*.*?\*/|//[^\n]*", re.S)


def blank_comments(text: str) -> str:
    """The source with each comment's characters replaced by spaces (newlines kept), so a finding's line is the source's."""
    return COMMENT.sub(lambda m: re.sub(r"[^\n]", " ", m.group(0)), text)


def findings(path: Path, text: str) -> list[str]:
    """Each `wgmma.mma_async` step of `text` wider than `MAX_COLUMNS`, as `path:line: ...`."""
    code = blank_comments(text)
    out = []
    for m in STEP.finditer(code):
        columns = int(m.group(2))
        if columns > MAX_COLUMNS:
            line = code.count("\n", 0, m.start()) + 1
            out.append(
                f"{path}:{line}: `{m.group(0)}` is a step of {columns} columns; a library kernel's step is at most "
                f"{MAX_COLUMNS} (docs/specs/kernels/carry-execution-tile.md): lay the group out as {columns // MAX_COLUMNS} "
                f"steps of {MAX_COLUMNS} columns "
                "on one A operand"
            )
    return out


def sources() -> list[Path]:
    return sorted(p for suffix in SUFFIXES for p in CSRC.rglob(f"*{suffix}"))


def self_test() -> int:
    wide = FIXDIR / "wgmma_width_wide.txt"
    narrow = FIXDIR / "wgmma_width_narrow.txt"
    got = findings(wide, wide.read_text())
    ok = True
    if [f.split(":")[1] for f in got] != ["4", "7", "10"]:
        print(f"SELF-TEST FAILED: the wide fixture must fire at lines 4, 7 and 10, got {got}", file=sys.stderr)
        ok = False
    stray = findings(narrow, narrow.read_text())
    if stray:
        print(f"SELF-TEST FAILED: the narrow fixture fired: {stray}", file=sys.stderr)
        ok = False
    if not ok:
        return 1
    print("wgmma_width.py --test-fixtures: PASS")
    return 0


def main() -> int:
    if "--test-fixtures" in sys.argv:
        return self_test()
    files = sources()
    found = [f.replace(str(p), str(p.relative_to(ROOT))) for p in files for f in findings(p, p.read_text())]
    print(f"wgmma_width: {len(files)} source(s) of csrc/fsla read, {len(found)} step(s) wider than {MAX_COLUMNS} columns")
    for f in found:
        print(f"  {f}")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
