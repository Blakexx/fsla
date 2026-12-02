# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""The planning launch's work function (`carry_plan_kernel`, csrc/fsla/src/carry_plan/; docs/specs/kernels/planning-launch.md,
work-function.md): a carry cell's facts to the launch's bytes, computed by the same C++ the launch runs: the carve's search on
the cell (`plan_tool --carry-carve`, measure/floors/carry_work.py's call) for the plan's tiles and its lattice, and the
workspace's layout (`plan_tool --carry-plan`, csrc/fsla/src/common/plan/carry_plan.h) for the writers' items.

THE PHASES are the stamped ones (carry_plan_stamps.cuh's sites, each CTA's role its record's):
- `search/phase.cell` .. `phase.least`, CTA 0: the cell (the density's rows read), the keys, the chunks and their joins, the
  entries (its table in shared memory, an entry a priced item of either side: `kCarryEntry` doubles, the six streams, the
  share, the binomial, written once), the boxes' solves, the least and the record written;
- `writers/phase.stage`, the other CTAs while the search runs: a writer's start and its first item's mask rows read from HBM
  and staged in shared memory; `phase.wait` its spin on the search's flag (no work); `phase.write`, one item a trip (a masked
  level-side's batch-head over 32 token words): the next item's rows staged, the item's rows read back, and each range word of
  the plan's tile on the level written.
The writers' staging runs beside the search (on other SMs), the writing after the flag: the classes' own SMs state both.

THE INSTRUCTIONS are the budget's (tools/budgets/carry_plan.json): a component's warp instructions a trip of one warp by class,
read from the arm's SASS, times its trips on the cell -- the search's from its counts (`plan_tool --carry-carve`'s `search`:
the codes, the keys with a sum, the chunks, the boxes, the grows and their lattices' nodes), the writers' from the workspace's
items and the plan's tiles (a level's share of digits a warp, its range's extent: the ORs' runs). The spin on the search's
flag and a walk's crossing of a batch-head are not counted (a few hundred instructions a call).

THE LAUNCH'S CTAS ARE TWO CLASSES, one CTA an SM (docs/specs/kernels/work-function.md, warpline's CTA classes): the
SEARCHER, CTA 0, one CTA
whose phases the search runs in sequence on its own SM, and the WRITERS, every other CTA, each its share of the writers'
bytes and
instructions; warpline's list scheduler places them on the card's SMs and prices the busiest SM, so the search's time on one
SM is
the floor's and not a share of the launch's SMs. The counters hold the launch's totals (each class's work times its count). The
writers' phases run in sequence: a writer waits on CTA 0's flag for the plan's tiles, which its range words are ORed at."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

from carry_work import TOOL, call_of, carve

#: FIXED by the planning launch's layout (carry_plan.h): the read side is side 0, the write side 1
SIDES = ("read", "write")
#: a mask's and a range's word, bytes
WORD = 4
#: a table entry's doubles (`kCarryEntry`: the six streams, the share, the binomial) and a double's bytes
ENTRY = 8
DOUBLE = 8
#: the record's line (`kPlanRecordBytes`)
RECORD = 128
#: FIXED by the launch's CTA (`kWarps`): 16 warps of 32 lanes; a writer's item is 32 token words of a batch-head
WARPS = 16
LANES = 32
#: FIXED by the writers' split (`kWarpBits`): an item's digits a share a warp, 16 warps
WARP_BITS = 4
#: the budget's lines (docs/guides/budgets.md)
BUDGET = Path(__file__).resolve().parents[2] / "tools" / "budgets" / "carry_plan.json"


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


def _ceil(n: float, d: int) -> int:
    return -(-int(n) // d)


def search_trips(search: dict) -> dict:
    """The search's trips a component on a call (the budget's `trips`), from the carve's counts: one batch of keys at a central
    cell, and every grow's lattice at the most nodes a lattice holds (an upper bound)."""
    codes, sums, chunks, boxes = search["codes"], search["sums"], search["chunks"], search["boxes"]
    steps = max(sums, 1).bit_length()
    return {"search_head": WARPS, "densities": 1, "between": WARPS, "tail": 1,
            "keys": _ceil(2 * codes, LANES), "batch": WARPS, "batch_step": WARPS * steps,
            "chunks": _ceil(chunks, LANES), "chunk_step": _ceil(chunks, LANES) * steps,
            "joins": _ceil(sums, LANES), "join_trip": _ceil(sums, LANES) * _ceil(search["most_chunks"], 4),
            "entries_fold": _ceil(codes, LANES), "entries_read": _ceil(codes, LANES),
            "box": boxes, "grow": search["grows"], "grow_slot": search["grows"] * _ceil(search["most_nodes"], LANES),
            "least": _ceil(boxes, LANES)}


def or_trips(width: int, extent: int) -> dict:
    """An item's OR trips of all its warps on a level of `width` digits at a range of `extent` (or_item, or_run, or_narrow,
    combine_item): a warp a share of `2^share` digits, a range within a share stored by its warp, a wider one's partials
    combined."""
    bits, ebits = width.bit_length() - 1, extent.bit_length() - 1
    share = max(bits - WARP_BITS, 0)
    direct = ebits <= share
    if direct and ebits < 2 and share >= 2:
        return {"or_narrow": WARPS * (1 << share) // 4}
    busy = min(WARPS, width >> share)
    run = 1 << (ebits if direct else share)
    runs = busy * ((1 << share) // run if direct else 1)
    out = {"or_item": runs, "or_run": runs * _ceil(run, 4)}
    if not direct:
        out["combine"] = min(WARPS, width >> ebits) * _ceil(1 << (ebits - share), 4)
    return out


def issue(lines: dict, trips: dict) -> dict:
    """Warp instructions by class: each line's classes times its trips."""
    out: dict = {}
    for name, n in trips.items():
        for kind, count in lines[name].items():
            out[kind] = out.get(kind, 0) + count * n
    return {k: v for k, v in sorted(out.items()) if v}


def work(descriptor: dict, cell: dict) -> dict:
    """The planning launch's work on `cell` (a central cell's facts): `warpline-work/1`, its CTAs' classes: the searcher
    (CTA 0: one CTA, the search's
    phases in sequence) and the writers (every other CTA, each its share of the writers' bytes and instructions), one CTA an
    SM. The descriptor
    (the kernel's, `{}` where none is given) names nothing the cell does not: the launch's arms are the cell's levels."""
    del descriptor
    call = call_of(cell)
    found = carve(call)
    plan = layout(call, found["call"]["window"])
    tiles = {"read": found["read_tile"], "write": found["fold_tile"]}
    levels = len(call["widths"])
    lines = json.loads(BUDGET.read_text())["arms"][str(levels)]
    writers, items = plan["writers"], plan["items"]
    staged = written = 0
    ors: dict = {}
    for s, side in enumerate(SIDES):
        for level, width in enumerate(call["widths"]):
            if not plan["masked"][s] >> level & 1:
                continue
            heads = plan["heads"][s]
            staged += heads * plan["words"] * width * WORD
            written += heads * (width // tiles[side][level]) * plan["words"] * WORD
            n = heads * (plan["words"] // LANES)
            for name, trips in or_trips(width, tiles[side][level]).items():
                ors[name] = ors.get(name, 0) + trips * n
    search = found["search"]
    trips = search_trips(search)
    first = staged * writers // items if items else 0

    def lines_of(*names: str) -> dict:
        return issue(lines, {n: trips[n] for n in names})

    def each(work: dict) -> dict:
        """One writer's share of a launch-wide phase's work: its bytes and its instructions over the writers."""
        return {kind: ({k: v / writers for k, v in amounts.items()} if isinstance(amounts, dict) else amounts)
                for kind, amounts in work.items()}

    write_trips = {"item": WARPS * items, "next_item": WARPS * (items - writers)} | ors
    searcher = [
        ("cell", {"hbm": {"read": (call["heads"] + 1) * levels}, "issue": lines_of("search_head", "densities")}),
        ("keys", {"issue": lines_of("keys")}),
        ("chunks",
         {"issue": lines_of("between", "batch", "batch_step", "chunks", "chunk_step", "joins", "join_trip")}),
        ("entries", {"shared": {"write": search["entries"] * ENTRY * DOUBLE},
                     "issue": lines_of("entries_fold", "entries_read")}),
        ("boxes", {"issue": lines_of("box", "grow", "grow_slot")}),
        ("least", {"hbm": {"write": RECORD}, "issue": lines_of("least", "tail")})]
    writer = [
        ("stage", {"hbm": {"read": first}, "shared": {"write": first},
                   "issue": issue(lines, {"writer_head": WARPS * writers, "prefetch": items})}),
        ("write", {"hbm": {"read": staged - first, "write": written},
                   "shared": {"write": staged - first, "read": staged},
                   "issue": issue(lines, write_trips)}),
        ("wait", {})]
    return {"format": "warpline-work/1", "kernel": r"carry_plan_kernel<",
            "about": f"the planning launch on {call['widths']}, {call['tokens']} tokens: {search['boxes']} boxes of "
                     f"{search['codes']} codes, {search['entries']} entries, {search['chunks']} chunks, "
                     f"{search['grows']} grows; {items} writer items on {writers} writers "
                     "(measure/floors/carry_plan_work.py, tools/budgets/carry_plan.json)",
            "ctas_per_sm": 1,
            "classes": [
                {"name": "searcher", "count": 1,
                 "phases": [{"role": "search", "phase": f"phase.{name}", "work": w} for name, w in searcher]},
                {"name": "writer", "count": writers,
                 "phases": [{"role": "writers", "phase": f"phase.{name}", "work": each(w)} for name, w in writer],
                 "serial": {"writers/phase.write": "a writer's range words are ORed at the tiles the search decides",
                            "writers/phase.wait": "a writer waits on the search's flag for the plan's tiles"}}]}
