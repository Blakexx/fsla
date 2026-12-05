#!/usr/bin/env python3
# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""A KERNEL'S FLOOR GATE ON ITS STORED TIME (bazel/floor.bzl's `kernel_time_floor`,
docs/guides/floors.md#a-kernels-measurements): the kernel's work function priced by warpline's floor on its cell at the
clock its stored `:time` ran at, and that time judged against it (`warpline floor --time`): within the project's factor of
the floor and not under it.

    time_floor.py --time TIME.json --work MODULE:FUNCTION --rates CARD.json --cell CELL.json --factor F [--owed WHY]

AN OWED GATE (`--owed`): the kernel is known to be over its bound and the gate records it, so the test passes while the
verdict is over and FAILS once the time is within it -- the kernel has arrived and the gate is flipped to a plain one.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--time", required=True, type=Path, help="the stored time (`stored_time.py`'s JSON: ns, clock_ghz)")
    ap.add_argument("--work", required=True, help="the kernel's work function, `module:function`")
    ap.add_argument("--rates", required=True, help="the card's facts and rates")
    ap.add_argument("--cell", required=True, help="the cell's facts, JSON: the work function's argument")
    ap.add_argument("--factor", required=True, help="the project's factor over the floor")
    ap.add_argument("--owed", help="why the kernel is known to be over its bound: the gate passes while it is, fails once not")
    a = ap.parse_args()
    from warpline import command

    stored = json.loads(a.time.read_text())
    print(f"the stored time: {stored['member']}, run {stored['run']}")
    code = command.main(["floor", a.work, "--rates", a.rates, "--clock", f"{stored['clock_ghz']:.6f}", "--parameters", a.cell,
                         "--time", f"{stored['ns']:.3f}", "--factor", a.factor], [])
    if not a.owed:
        return code
    if code == 0:
        print(f"OWED GATE MET: the stored time is within the bound, so the gate is owed no longer ({a.owed}): flip it")
        return 1
    print(f"owed: over the bound, as recorded ({a.owed})")
    return 0 if code == 1 else code


if __name__ == "__main__":
    sys.exit(main())
