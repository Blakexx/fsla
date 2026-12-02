# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""The carry's work function (`carry_cta_kernel`, csrc/fsla/src/carry/; docs/specs/kernels/carry.md, carry-carve.md,
work-function.md): a carry cell's facts to the launch's work, computed by the same C++ the planning launch's search prices
the carve with (csrc/fsla/src/common/plan/carry_work.h, run on the host by `plan_tool --carry-carve`): the carve's box and
each side's execution tile on the cell, each part's quantities a (CTA, window) (`CarryCounts`) times the call's CTAs and
windows, and the call's HBM bytes. The carve counts those quantities as usage of the card's resources and warpline's pricing
primitive prices them (`carry_priced`, `include/warpline/pricing.hpp`); the floor prices the same usage through the same
primitive
(`warpline/pricing.py`), so a measured miss corrects the carve and the floor together.

THE ROLES run at once (one overlap set), as the carve's binding sums every part a stream:
- `fold/phase.fold`, the two fold warpgroups: their steps (`m64n<share>k16`, four warp instructions a step), their B and the
  staged rows' reads (a wavefront 128 bytes), the image's stores, and their instructions (the expansion, the den, the
  staged loads, a slot's wait and release, the image's packs); and A CALL'S STATE where its cell binds one (`fresh` or
  `carried`; a `none` cell's stateless form moves none): the box's pages read at entry and written at exit, the 32-byte
  sectors its leaves' reads and stores cover by the page's one accessor (state_page.cuh `Geometry`, `carry_state_bytes`),
  every page of every write head once each way -- a fresh state's zero pages move as a carried one's -- and the stores'
  sectors past them, the L2's own bytes (`state_work`);
- `readout/phase.read`, the readout warpgroup: its steps over the image, its B and staged reads, its instructions, and the
  output's fp32 reductions, the card's `global.reduce` cost by the instruction that issues them (`red.global.add.v2.f32`: a
  reader's channels, `red.global.add.f32`: its den, 4 bytes a reader) into lines of the
  CTA's own (`own`: a call of one box) or lines every CTA shares (`spread`: a call of more boxes, which reduce into the same
  readers' lines);
- `supply/phase.supply`, the four supply warps: the copies' landed bytes at the shared port (the card's `shared.port` cost by
  the copy: `cp.async.cg`, `cp.async.ca`) and a reader's stored index, their instructions, the L2 bytes a head's CTAs share
  (the value lines, the routing sectors, the range words) less the HBM bytes the call reads once, which are its HBM reads.

The instructions are counted by the work function as one total a part, not by class: they are declared as `other`. THE STEPS
are declared in the situation the carve prices them in, one warpgroup's dependent chain (`warpgroups` 1, `chain` true): the
card's rows at N 8, 16 and 32 hold that point alone, and the carve's tile rule sums every step of the CTA at the chain's cost.
THE OPEN GAPS a profiled run reads (docs/guides/floors.md#the-counters): warpline's counters do not hold a Hopper warpgroup
MMA's B reads from shared memory; the range words' loads are plain loads priced in the L2's bytes (the card's `ld.global.cg`
port cost is no load the carry issues); the reduce drain's bytes are counted with the `l2` counter's, a copy's landing at the
port counts nothing of its own; the output's lines are not declared as HBM writes (the carve declares none); a call of fewer
CTAs than the card's SMs spreads its work over every SM, the only count the card's rows are measured on (a lower floor); a
state's sector its exit's stores leave partly unwritten (a tail's pad bytes) may be read back from HBM to merge at its
eviction, which is not declared."""
from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

#: the planner's host tool (`//csrc/fsla:plan_tool`, in this package's `works` data): the work function's C++ on the host
TOOL = Path(__file__).resolve().parents[2] / "csrc" / "fsla" / "plan_tool"
#: FIXED by the state's page and the arms: a head's channels padded to the 32-channel group, matched 1:1 by a compiled
#: share up to the widest (`prefill_channel_share`), a wider head in slices of it
CHANNEL_GROUP, WIDEST_SHARE = 32, 64
#: FIXED by the fold's accumulators: two fold warpgroups' 128 threads' 128 registers hold the box's leaves at a channel share
ACCUMULATORS = 2 * 128 * 128
#: the density's unit: a level-side's live share in 256ths (`carry_density`)
DENSITY_UNIT = 256
#: a shared wavefront's bytes (`kCarryLine`)
WAVEFRONT = 128
#: a warpgroup's warps, each issuing a step
WARPGROUP_WARPS = 4
#: a carry cell's states: none bound (the stateless form), an empty one or a drawn one (the stateful form)
STATES = ("none", "fresh", "carried")
#: the roles' phases, run at once
FOLD, READ, SUPPLY = "fold/phase.fold", "readout/phase.read", "supply/phase.supply"


def _live(kind: str, width: int, what: str) -> int:
    """A level-side's live digits a token: `dense` its width, `k<n>` n of them; another kind is refused."""
    if kind == "dense":
        return width
    m = re.fullmatch(r"k(\d+)", kind)
    if m is None or not 0 < int(m.group(1)) <= width:
        raise ValueError(f"carry_work: {what} is {kind!r}: the carry's cells route `dense` or `k<n>` live digits of {width}")
    return int(m.group(1))


def _256ths(live: list[int], widths: list[int], heads: int, what: str) -> list[int]:
    """A side's density a level in 256ths, its heads' mean (`carry_plan_cell`): refused where it is no whole 256th."""
    out = []
    for level, (n, w) in enumerate(zip(live, widths)):
        if (n * DENSITY_UNIT) % (w * heads):
            raise ValueError(f"carry_work: {what}'s density on level {level} ({n} / {w * heads}) is no whole 256th")
        out.append(n * DENSITY_UNIT // (w * heads))
    return out


def call_of(cell: dict) -> dict:
    """The carve's call on a carry cell: its widths, each side's density a level, its read heads a write head, its tokens, the
    channel share (the head padded to its 32-channel group, 32 or 64, a wider head in slices of 64:
    `prefill_channel_share`) and its leaf budget, the write heads, the state's storage-innermost level (its level order's
    last: the level the most parties read dense, the later on a tie) and whether the call carries a state (the cell binds
    one, `fresh` or `carried`: the stateful form; `none`: the stateless)."""
    if cell.get("kind") != "carry":
        raise ValueError(f"carry_work: a carry cell's work, not a {cell.get('kind')!r} cell's")
    routing = cell["routing"]
    widths = [int(w) for w in routing["topology"]]
    group = int(cell["group"])
    reads = [list(head) for head in routing["read"]]
    reads = reads * group if len(reads) == 1 else reads
    if len(reads) != group or any(len(head) != len(widths) for head in [routing["write"], *reads]):
        raise ValueError(f"carry_work: a cell's write side and each of its {group} read heads route every level")
    write = [_live(k, w, "the write side") for k, w in zip(routing["write"], widths)]
    read = [sum(_live(head[l], w, "a read head") for head in reads) for l, w in enumerate(widths)]
    dense = [int(routing["write"][l] == "dense") + sum(head[l] == "dense" for head in reads) for l in range(len(widths))]
    if cell.get("state", "fresh") not in STATES:
        raise ValueError(f"carry_work: a carry cell's state is one of {STATES}, not {cell.get('state')!r}")
    dv = int(cell["dv"])
    if dv <= 0 or dv % 8:
        raise ValueError(f"carry_work: d_v {dv} has no channel share (a positive multiple of 8, a value line's "
                         "16-byte pieces)")
    share = min(-(-dv // CHANNEL_GROUP) * CHANNEL_GROUP, WIDEST_SHARE)
    return {"widths": widths, "write": _256ths(write, widths, 1, "the write side"),
            "read": _256ths(read, widths, group, "the read heads"), "heads": group, "tokens": int(cell["tokens"]),
            "share": share, "budget": ACCUMULATORS // share, "head_dv": dv, "write_heads": int(cell["B"]) * int(cell["H"]),
            "inner": max(range(len(widths)), key=lambda level: (dense[level], level)),
            "state": int(cell.get("state", "fresh") != "none")}


def carve(call: dict) -> dict:
    """`plan_tool --carry-carve` on the call at the built form (the square mapping, a fold tile within half the budget): the
    search's box and tiles, each part's work a (CTA, window), the call's CTAs, windows and HBM bytes (the operands' read, the
    state's each way), the card's SMs."""
    j = lambda v: ",".join(map(str, v))  # noqa: E731
    numbers = [call["heads"], call["tokens"], call["share"], call["budget"], call["head_dv"], call["write_heads"],
               call["inner"], call["state"]]
    spec = "/".join([j(call["widths"]), j(call["write"]), j(call["read"]), j(numbers), j([0, call["budget"] // 2])])
    run = subprocess.run([str(TOOL), "--carry-carve", spec], capture_output=True, text=True, timeout=600, check=False)
    if run.returncode != 0:
        raise ValueError(f"carry_work: plan_tool refused the call {spec}: {run.stderr.strip()}")
    return json.loads(run.stdout)


def state_work(launch: dict) -> dict:
    """A stateful call's state: its pages' sectors read from HBM at entry and written at exit, and the sectors its stores hand
    the L2 beyond them (a store a row's 16 hi bytes, 8 lo bytes, an exponent, a mass: each its own sector) as the SMs' own L2
    bytes; the entry's loads are L1-cached, so the L2 serves them the pages' sectors once."""
    extra = launch["state_store_bytes"] - launch["state_bytes"]
    if extra < 0:
        raise ValueError(f"carry_work: the state's stores hand the L2 {launch['state_store_bytes']} bytes, fewer than its "
                         f"pages' {launch['state_bytes']}")
    return {"hbm": {"read": launch["state_bytes"], "write": launch["state_bytes"]},
            "l2": [{"pattern": "own", "bytes": extra}]}


def work(descriptor: dict, cell: dict) -> dict:
    """The carry's work on `cell` (a central cell's facts): `warpline-work/1`, its three roles at once, the launch's
    amounts. The
    descriptor (the kernel's, `{}` where none is given) names nothing the cell does not: the cell's widths, routing and
    share."""
    del descriptor
    call = call_of(cell)
    found = carve(call)
    launch = found["call"]
    units = launch["ctas"] * launch["windows"]
    fold, read, image = (found[part]["counts"] for part in ("fold", "read", "publish"))
    mma = f"m64n{call['share']}k16"

    def steps(part: dict) -> list[dict]:
        return [{"shape": mma, "dtype": "bf16.f32", "count": WARPGROUP_WARPS * part["steps"] * units, "warpgroups": 1,
                 "chain": True}]

    def reads(part: dict) -> float:
        return (part["b_bytes"] + part["staged_reads"] * WAVEFRONT) * units

    shared_l2 = (fold["l2_bytes"] + read["l2_bytes"]) * units - launch["hbm_read_bytes"]
    if shared_l2 < 0:
        raise ValueError(f"carry_work: the call reads {launch['hbm_read_bytes']} bytes from HBM, more than its CTAs read "
                         "from the L2")
    return {"format": "warpline-work/1", "kernel": r"carry_cta_kernel<",
            "about": f"the carry on {call['widths']}, {call['tokens']} tokens, {call['write_heads']} write head(s) of "
                     f"{call['heads']} read head(s), d_v {call['head_dv']} at a share of {call['share']}: box {found['box']}, "
                     f"fold tile {found['fold_tile']}, read tile {found['read_tile']}, {launch['ctas']} CTAs x "
                     f"{launch['windows']} windows, {'a state' if call['state'] else 'no state'} "
                     "(measure/floors/carry_work.py, csrc/fsla/src/common/plan/carry_work.h)",
            "phases": [
                {"role": "fold", "phase": "phase.fold",
                 "work": {**(state_work(launch) if launch["state_bytes"] else {}),
                          "tensor": steps(fold),
                          "shared": {"read": reads(fold), "write": image["image_bytes"] * units},
                          "issue": {"other": (fold["issue"] + image["issue"]) * units}}},
                {"role": "readout", "phase": "phase.read",
                 "work": {"tensor": steps(read),
                          "shared": {"read": reads(read)},
                          "reduce": [{"op": "red.global.add.v2.f32", "rows": launch["reduce_rows"],
                                      "bytes": read["add_v2_bytes"] * units},
                                     {"op": "red.global.add.f32", "rows": launch["reduce_rows"],
                                      "bytes": read["add_f32_bytes"] * units}],
                          "issue": {"other": read["issue"] * units}}},
                {"role": "supply", "phase": "phase.supply",
                 "work": {"hbm": {"read": launch["hbm_read_bytes"]},
                          "l2": [{"pattern": "shared", "footprint": launch["l2_footprint"], "bytes": shared_l2}],
                          "shared": {"write": read["slot_bytes"] * units},
                          "shared_port": [{"op": "cp.async.cg", "bytes": (fold["cg_bytes"] + read["cg_bytes"]) * units},
                                          {"op": "cp.async.ca", "bytes": (fold["ca_bytes"] + read["ca_bytes"]) * units}],
                          "issue": {"other": (fold["supply_issue"] + read["supply_issue"]) * units}}}],
            "overlap": [[FOLD, READ, SUPPLY]], "serial": {}}
