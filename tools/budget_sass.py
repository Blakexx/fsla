#!/usr/bin/env python3
# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""THE CARRY'S BUDGET FROM ITS SASS: `tools/budgets/carry.json`'s components and arms, read from a built library's carry units
(docs/specs/kernels/carry.md#budget, docs/guides/budgets.md).

    bazel build //:library
    bazel run //tools:budget_sass -- --so <the library's _C.abi3.so> --out tools/budgets/carry.json

Each instruction of an arm's kernel (the sm_90a cubin of the library's `carry_arm_<i>` units) is booked by the region ledger's
attribution (`region_ledger.component_of`): to the innermost frame of its inline chain in the carry's sources whose function is
a component (`COMPONENTS`), a helper inlined into a component its own; the rest of the kernel's body -- `carry_cta`, the kernel
and the entry's `who_of` -- the glue; its class is warpline's (`model.instruction_class`). A line is the component's text
once as compiled (a loop's body once, both arms of a branch, an unrolled position each): its size and its classes; what
executes is its trips of it. The file's prose (`about`, `unit`, `trips`) is the file's own and kept. The budget is stale
when a carry change lands without this run: `tests/unit/test_budget_sass.py` holds the components to the sources' functions.
"""
from __future__ import annotations

import argparse
import collections
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import checked  # noqa: E402
import region_ledger as rl  # noqa: E402

CARRY_SOURCES = ROOT / "csrc" / "fsla" / "src" / "carry"
#: the components: a device function with one job, the budget's line name -> its function
COMPONENTS = {
    "zero_values": "zero_values", "prologue": "prologue", "roles": "roles", "place": "place_of",
    "fold_role": "fold_role", "fold_facts": "fold_facts", "fold_slot": "fold_slot", "expand": "expand", "publish": "publish",
    "state_load": "load_from", "state_store": "store_from",
    "read_role": "read_role", "read_facts": "read_facts", "read_slot": "read_slot", "read_expand": "read_expand",
    "read_issue": "read_issue", "read_adds": "read_adds",
    "supply_role": "supply_role", "supply_ring": "supply_ring", "listing": "listing_of", "lay": "lay",
    "level_copies": "level_copies", "scale_copies": "scale_copies", "copy_staged": "copy_staged", "close_slot": "close_slot",
    "hand_over": "hand_over", "level_tile": "level_tile", "issue_words": "issue_words",
}
GLUE = "carry_cta"
#: the kernel's own body: a frame in these ends an instruction's walk outward
BODY = {GLUE, "carry_cta_kernel", "who_of"}
KERNEL_NAMES = (
    re.compile(r"carry_cta_kernel<.*?, (\d+), (\d+), (\d+), (\d+)>"),
    re.compile(r"carry_cta_kernel<.*?, \(int\)(\d+), \(int\)(\d+), \(int\)(\d+), \(int\)(\d+)>"),
)


def owner(chain: list[tuple[str, int]], fmaps: dict, functions: set[str]) -> str:
    """The component booked an instruction of inline chain `chain` (innermost first): the first frame whose function is a
    component, else the first function below the kernel's body (named `~function`: a helper no component owns), else the
    glue."""
    first = None
    for f, line in chain:
        if f not in fmaps:
            continue
        fn = rl.fn_of(fmaps[f], line)
        if fn in BODY:
            return first or "glue"
        c = rl.component_of(fn, functions)
        if c is not None:
            return c
        first = first or "~" + fn
    return first or "glue"


def arms_of(so: Path) -> dict[str, dict[str, dict[str, int]]]:
    """`levels/share/window/state` -> component -> class -> instructions, over the carry units of the library `so`."""
    ck = checked.checker()
    dc = checked._dev_config()
    fmaps = {p.name: rl.function_map(p.read_text().splitlines()) for p in sorted(CARRY_SOURCES.glob("*.cuh"))}
    functions = set(COMPONENTS.values())
    arms: dict = {}
    cubins = ck.runner.cubins(so, dc.scratch("cubins"), dc.cuda_home())
    for cubin in (c for c in cubins if "sm_90a" in c.name and c.name.startswith("carry_arm")):
        inline = ck.readers.inline_frames(checked.inline_listing(cubin))
        for kernel in ck.runner.kernels_of(str(cubin), toolkit=dc.cuda_home()).values():
            match = next((m for m in (r.search(kernel.demangled) for r in KERNEL_NAMES) if m), None)
            if match is None:
                continue
            chains = inline[kernel.name]
            by: dict = collections.defaultdict(collections.Counter)
            for ins in kernel.instructions:
                if ins.dead or ins.base == "NOP":
                    continue
                chain = [(f.rsplit("/", 1)[-1], line) for f, line in chains.get(ins.address, [])]
                cls = ck.model.instruction_class(ins.opcode).replace("/", "_").replace(" ", "_")
                by[owner(chain, fmaps, functions)][cls] += 1
            arms["/".join(match.groups())] = {c: dict(v) for c, v in by.items()}
    return arms


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--so", type=Path, required=True, help="the built extension (`_C.abi3.so`) of `//:library`")
    ap.add_argument("--out", type=Path, required=True, help="the budget file to write")
    a = ap.parse_args()
    #: the file's prose (`about`, `trips`) is written by hand, kept as it is; the components and the arms are the run's
    prose = json.loads(a.out.read_text()) if a.out.exists() else {}
    arms = arms_of(a.so)
    if not arms:
        raise SystemExit(f"{a.so}: no carry arm's sm_90a kernel found")
    doc = {
        "about": prose["about"],
        "unit": prose["unit"],
        "components": dict(sorted(COMPONENTS.items())) | {"glue": GLUE},
        "trips": prose["trips"],
        "arms": {key: {c: arms[key][c] for c in sorted(arms[key])} for key in sorted(arms)},
    }
    a.out.write_text(json.dumps(doc, indent=1) + "\n")
    unowned = sorted({c for by in arms.values() for c in by if c.startswith("~")})
    print(f"{a.out}: {len(arms)} arms" + (f"; helpers no component owns: {unowned}" if unowned else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
