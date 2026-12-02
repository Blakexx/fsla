# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""The planning launch's work function (`carry_plan_kernel`, csrc/fsla/src/carry_plan/; docs/specs/kernels/planning-launch.md,
work-function.md): a carry cell's facts to the launch's bytes, computed by the same C++ the launch runs: the carve's search on
the cell (`plan_tool --carry-carve`, measure/floors/carry_work.py's call) for the plan's tiles and its lattice, and the
workspace's layout (`plan_tool --carry-plan`, csrc/fsla/src/common/plan/carry_plan.h) for the writers' items.

- `search/phase.search`, CTA 0: the density's rows read and the record written; its table in shared memory, an entry a priced
  item of either side (`kCarryEntry` doubles: the five streams, the share, the binomial), written once.
- `writers/phase.write`, the other CTAs, one item a trip (a masked level-side's batch-head over 32 token words): the item's
  mask rows read from HBM and staged in shared memory (stored and read back), and each range word of the plan's tile on the
  level written.

THE SEARCH'S AND THE WRITERS' INSTRUCTIONS ARE NOT DECLARED: no budget line prices a unit of the search (a table entry, a
key's chunk, a box's grow, a lattice node) or a writer's item (docs/rules/kernels/instruction-budget.md), so the issue
stream, the search's binding one, is owed to the planning launch's budget, and a profiled run's issue band refuses this
work until it is declared. The phases run in sequence: a writer waits on CTA 0's flag for the plan's tiles, which its range
words are ORed at."""
from __future__ import annotations

import json
import subprocess

from carry_work import TOOL, call_of, carve

#: FIXED by the planning launch's layout (carry_plan.h): the read side is side 0, the write side 1
SIDES = ("read", "write")
#: a mask's and a range's word, bytes
WORD = 4
#: a table entry's doubles (`kCarryEntry`: the five streams, the share, the binomial) and a double's bytes
ENTRY = 7
DOUBLE = 8
#: the record's line (`kPlanRecordBytes`)
RECORD = 128


def layout(call: dict, window: int) -> dict:
    """`plan_tool --carry-plan` on the call: each masked level-side's region, the token words a range, the writers' items."""
    masked = [sum(1 << level for level, p in enumerate(call[side]) if p < 256) for side in SIDES]
    heads = [call["write_heads"] * call["heads"], call["write_heads"]]
    j = lambda v: ",".join(map(str, v))  # noqa: E731
    spec = f"{j(call['widths'])}/{j(masked)}/{j(heads)}/{call['tokens']}/{window}"
    run = subprocess.run([str(TOOL), "--carry-plan", spec], capture_output=True, text=True, timeout=60, check=False)
    if run.returncode != 0:
        raise ValueError(f"carry_plan_work: plan_tool refused the workspace {spec}: {run.stderr.strip()}")
    return json.loads(run.stdout) | {"masked": masked, "heads": heads}


def work(cell: dict) -> dict:
    """The planning launch's work on `cell` (a central cell's facts): `warpline-work/1`, its bytes a phase."""
    call = call_of(cell)
    found = carve(call)
    plan = layout(call, found["call"]["window"])
    tiles = {"read": found["read_tile"], "write": found["fold_tile"]}
    staged = written = 0
    for s, side in enumerate(SIDES):
        for level, width in enumerate(call["widths"]):
            if not plan["masked"][s] >> level & 1:
                continue
            heads = plan["heads"][s]
            staged += heads * plan["words"] * width * WORD
            written += heads * (width // tiles[side][level]) * plan["words"] * WORD
    levels = len(call["widths"])
    search = found["search"]
    return {"format": "warpline-work/1", "kernel": r"carry_plan_kernel<",
            "about": f"the planning launch on {call['widths']}, {call['tokens']} tokens: {search['boxes']} boxes of "
                     f"{search['codes']} codes, {search['entries']} entries, {search['chunks']} chunks, {search['grows']} grows; "
                     f"{plan['items']} writer items (measure/floors/carry_plan_work.py); its instructions are not declared",
            "phases": [
                {"role": "search", "phase": "phase.search",
                 "work": {"hbm": {"read": (call["heads"] + 1) * levels, "write": RECORD},
                          "shared": {"write": search["entries"] * ENTRY * DOUBLE}}},
                {"role": "writers", "phase": "phase.write",
                 "work": {"hbm": {"read": staged, "write": written},
                          "shared": {"write": staged, "read": staged}}}],
            "overlap": [],
            "serial": {"search/phase.search": "the writers' range words are ORed at the tiles the search decides",
                       "writers/phase.write": "a writer waits on the search's flag for the plan's tiles"}}
