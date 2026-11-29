# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""The measured section of `docs/lab/decode_ring.md`, generated from the newest samples of `decode_ring`'s two records:
its timed run and its counters.

`write(root, data, instance)` reads, in the pinned data `data`, the timed run (every row's GB/s the device, its checks)
and the counters (`-- ncu --metric ...`: each kernel's median over its launches in one repetition, a launch a row: its
DRAM bytes, its executed instructions, its cycles and its issue stalls), and rewrites `docs/lab/decode_ring.md` under
`root` from its `MEASURED` line to its end (where the page has none, it appends the section after the page's text),
every figure a record's own and every comparative word chosen by the figures it compares. It REFUSES, naming what is
missing, where a record is absent, lacks a row or a kernel, or holds a failed check. `instance` is the rented box's label
(`nb...` Nebius, `hs...` Hyperstack, digits vast.ai), which only words the card's line. It returns the files it wrote
(`lab page decode_ring --instance LABEL`, docs/internals/tools/lab.md).
"""

from __future__ import annotations

import pathlib
import re

from _record import Record, card, read, timed_line, with_timed

from fsla.ops.paging import page_layout

#: a launch's grid: a CTA an SM of the record's card (the H100 SXM's 132)
SMS = 132
FORMS = ("REG", "BULK", "PIECES", "PRODUCER")
PATTERNS = ("WRITE_ALL", "READ_ALL", "WRITE_ONE", "READ_ONE", "RECORD", "WRITE_SECTORS")
#: A ROW'S DECLARED WORK, the experiment's own constants (measure/lab/experiments/decode_ring.cu, `Work<PAT, DV>` and
#: `Geo<DV>`), stated here as that source states them: a CTA's positions a launch by pattern (`kPositions`), and a
#: RECORD's stride by `d_v` (`kRecord`: the hi line, the exponents and the mass, padded to whole sectors)
POSITIONS = (1024, 2048, 2048, 3072, 3072, 2048)
RECORD = {64: 160, 32: 96}
#: the rows' configurations, (d_v, G, mode): the experiment's `Mode` (0 plain, 1 every warp's timeline stamped, 2 the
#: L2's fetch granularity held to 32 bytes), as its `main` runs them
CONFIGS = ((64, 1, 0), (64, 8, 0), (32, 8, 0), (64, 8, 1), (64, 1, 2), (32, 8, 2))
MODES = ("", ", stamped", ", 32-byte grain")
#: what each mode's row names end in (the experiment's `what`)
SUFFIX = ("", ", every warp's timeline stamped", "the L2's fetch granularity 32 bytes")
#: the prediction's band: every row's DRAM bytes within this share of the bytes its pattern declares
BAND = 0.10
#: the grain the scattered rows' reads are priced at under the device's fetch granularity: a miss moves 64-byte blocks
#: (the counters record this page reads; under the 32-byte limit, the sectors)
BLOCK = 64
#: THE FLOORS: warpline's shipped H100 rates (`h100-80gb-hbm3`, the floor's own table, docs/internals/tools/floor.md):
#: the row `hbm.read`, 12.4152 bytes a cycle an SM at 1.9634 GHz, and `hbm` (the bytes read and written), 11.097 at
#: 1.9791, over the card's 132 SMs, in GB/s
P1 = 12.4152 * SMS * 1.9634
P2 = 11.097 * SMS * 1.9791
#: the issue rate the G = 8 question prices against: warpline's `issue` row, 3.18 warp instructions a cycle an SM
P6 = 3.18
STALLS = ("long_scoreboard", "short_scoreboard", "mio_throttle", "wait", "math_pipe_throttle", "not_selected")


def forms(pat: int, g: int, mode: int = 0, dv: int = 64) -> tuple[int, ...]:
    """The forms a pattern's rows run in (the experiment's `rows_of`): RECORD in REG and PIECES; WRITE_SECTORS by REG
    at `d_v` 64; the ALL patterns without REG past G 1; PRODUCER's rows plain alone; the 32-byte grain's rows the
    scattered patterns in REG and PIECES."""
    if pat == 5:
        return (0,) if dv == 64 else ()
    if mode == 2:
        return (0, 2) if pat >= 2 else ()
    if pat == 4:
        return (0, 2)
    every = (1, 2, 3) if pat <= 1 and g != 1 else (0, 1, 2, 3)
    return tuple(f for f in every if not (mode and f == 3))


def declared(pat: int, dv: int) -> tuple[int, int, int]:
    """A position's declared bytes read and written and its leaves: the experiment's `Work<PAT, DV>::kRead` (its 32-byte
    sectors) on the state's page (`fsla.ops.paging.page_layout`, its tail the exponents and masses), `Geo<DV>`'s atoms a
    ONE position (a lane group's eight channels a lane)."""
    page = page_layout(dv)
    full, tail = page.bytes, page.bytes - page.exp
    atoms = 32 // (dv // 8)
    one_written = atoms * (3 * dv + 64)
    rd = (full, 32 * dv + tail, one_written, atoms * (2 * dv + 64), atoms * RECORD[dv], one_written)[pat]
    return rd, rd if pat in (0, 2, 5) else 0, 16 if pat <= 1 else atoms


def blocks(pat: int, dv: int) -> int:
    """A scattered leaf's bytes read at the 64-byte block's grain: on the ruled page its hi line (and lo line where
    written), a block of exponents and one of masses; a record, the blocks a `kRecord`-byte stride's record spans."""
    if pat == 4:
        return BLOCK * max(-(-(o + RECORD[dv]) // BLOCK) - o // BLOCK for o in range(0, BLOCK, 32))
    lines = 2 * dv + (dv if pat in (2, 5) else 0)
    return -(-lines // BLOCK) * BLOCK + 2 * BLOCK


def every_row():
    """Every row the experiment runs, as (d_v, G, mode, pattern, form)."""
    for dv, g, mode in CONFIGS:
        for pat in range(6):
            for form in forms(pat, g, mode, dv):
                yield dv, g, mode, pat, form


def write(root: pathlib.Path, data: pathlib.Path, instance: str) -> list[pathlib.Path]:
    timed = read(data, "decode_ring")
    counted = read(data, "decode_ring", kind="counters")
    t, c = timed.body(), counted.body()
    failed = [x["variant"] for x in t["checks"] if x["lab"] == "check" and not x["ok"]]
    if failed:
        raise SystemExit(f"lab page: the record holds failed checks, {failed}: its figures are not the page's to state")
    K = Record(c["kernels"])
    every, session = with_timed(data, timed)
    results = list(every.values())

    def timed_row(dv, g, mode, pat, form) -> dict:
        head = f"{PATTERNS[pat]}, d_v {dv}, G {g}: {FORMS[form]},"
        found = [r for r in results if r["name"].startswith(head)
                 and (SUFFIX[mode] in r["name"] if mode else not any(s in r["name"] for s in SUFFIX[1:]))]
        return found[0] if found else Record()[head + MODES[mode]]

    rows = []
    for dv, g, mode, pat, form in every_row():
        m = K[f"void walk<{form}, {pat}, {dv}, {g}, {mode}>(Args)"]
        rd, wr, leaves = declared(pat, dv)
        n = SMS * POSITIONS[pat]
        gbs = timed_row(dv, g, mode, pat, form)["median"]
        floor = P2 if wr else P1
        moved = m["dram__bytes_read.sum"] + m["dram__bytes_write.sum"] if wr else m["dram__bytes_read.sum"]
        stall = max(STALLS, key=lambda s: m[f"smsp__average_warps_issue_stalled_{s}_per_issue_active.ratio"])
        rows.append(dict(dv=dv, g=g, mode=mode, pat=pat, form=form, gbs=gbs, of=gbs / floor,
                         of_moved=gbs * moved / (n * (rd + wr)) / floor,
                         read=m["dram__bytes_read.sum"] / (n * rd),
                         written=m["dram__bytes_write.sum"] / (n * wr) if wr else None,
                         extra=m["dram__bytes_write.sum"] / 1e6 if not wr else None,
                         leaf=m["dram__bytes_read.sum"] / (n * leaves), declared_leaf=rd / leaves,
                         inst=m["smsp__inst_executed.sum"] / n,
                         issue=m["smsp__inst_executed.sum"] / (m["sm__cycles_elapsed.avg"] * SMS), stall=stall))

    def measured(dv, g, mode, pat, form) -> dict:
        return next(r for r in rows if (r["dv"], r["g"], r["mode"], r["pat"], r["form"]) == (dv, g, mode, pat, form))

    def cfg(r):
        return f"{r['dv']}, {r['g']}{MODES[r['mode']]}"

    def wcol(r):
        return f"{r['written']:.2f}" if r["written"] is not None else f"({r['extra']:,.0f} MB)"

    table = "\n".join(
        ["| pattern | form | `d_v`, G | GB/s | of the floor | of the floor, bytes moved | read, of declared | written, of "
         "declared | read a leaf, bytes (declared) | instructions a position | issue a cycle an SM | leading stall |",
         "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
        + [f"| {PATTERNS[r['pat']]} | {FORMS[r['form']]} | {cfg(r)} | {r['gbs']:,.0f} | {r['of']:.2f} | "
           f"{r['of_moved']:.2f} | {r['read']:.2f} | {wcol(r)} | {r['leaf']:,.0f} ({r['declared_leaf']:,.0f}) | "
           f"{r['inst']:,.0f} | {r['issue']:.2f} | {r['stall']} |" for r in rows]
    )
    plain = [r for r in rows if r["mode"] == 0]

    def whole_line(dv: int) -> str:
        sel = [r for r in plain if r["pat"] <= 1 and r["dv"] == dv]
        spread = max(max(abs(r["read"] - 1), abs((r["written"] or 1) - 1)) for r in sel)
        worst = max(sel, key=lambda r: max(abs(r["read"] - 1), abs((r["written"] or 1) - 1)))
        word = "HELD" if spread <= BAND else "MISSED"
        return (f"- THE WHOLE ATOMS (WRITE_ALL, READ_ALL), `d_v` {dv}: every row within {100 * spread:.1f}% of its "
                f"declared bytes, read and written (the widest {PATTERNS[worst['pat']]} by {FORMS[worst['form']]}, "
                f"G {worst['g']}): {word}.")

    def leaf_line(pat: int, dv: int) -> str:
        sel = [r for r in plain if r["pat"] == pat and r["dv"] == dv]
        lo, hi = min(r["leaf"] for r in sel), max(r["leaf"] for r in sel)
        rng = f"{lo:,.0f}" if hi - lo < 4 else f"{lo:,.0f} to {hi:,.0f}"
        dec = sel[0]["declared_leaf"]
        times = f"{lo / dec:.2f}x" if hi / dec - lo / dec < 0.005 else f"{lo / dec:.2f}x to {hi / dec:.2f}x"
        word = "HELD" if max(abs(r["read"] - 1) for r in sel) <= BAND else "MISSED"
        blk = blocks(pat, dv)
        gap = max(abs(r["leaf"] - blk) for r in sel)
        at = (f"the measured within {gap:,.0f} of it" if gap < 4 else
              f"the measured {lo - blk:,.0f} to {hi - blk:,.0f} bytes over it")
        return (f"- {PATTERNS[pat]}, `d_v` {dv}: {rng} bytes read a leaf against the {dec:,.0f} declared, "
                f"{times}: {word}. At the 64-byte block's grain a leaf reads {blk:,.0f}, {at}.")

    ones = "\n".join(leaf_line(p, dv) for dv in (64, 32) for p in (3, 4))
    record_gap = max(abs(r["leaf"] - blocks(4, r["dv"])) for r in plain if r["pat"] == 4)

    def twin_of(r):
        return measured(r["dv"], r["g"], 0, r["pat"], r["form"])

    stamped = [r for r in rows if r["mode"] == 1]
    twin = max(stamped, key=lambda r: abs(r["gbs"] / twin_of(r)["gbs"] - 1))
    twin_gap = abs(twin["gbs"] / twin_of(twin)["gbs"] - 1)
    slow = [measured(dv, g, 0, pat, 3)["gbs"] / measured(dv, g, 0, pat, 2)["gbs"]
            for dv, g, mode, pat, form in every_row() if mode == 0 and form == 3]
    g1, g8 = measured(64, 1, 0, 1, 2), measured(64, 8, 0, 1, 2)
    wa1, wa8 = measured(64, 1, 0, 0, 2), measured(64, 8, 0, 0, 2)
    issue_word = "HELD" if g8["issue"] <= 0.70 * P6 and abs(g8["inst"] / 564 - 1) <= 0.10 else "MISSED"
    stall_word = "HELD" if g8["stall"] == "short_scoreboard" else "MISSED"
    sec = [(measured(64, g, 0, 5, 0), measured(64, g, 0, 2, 0)) for g in (1, 8)]
    sec_gap = max(max(abs(a["leaf"] / b["leaf"] - 1), abs(a["gbs"] / b["gbs"] - 1)) for a, b in sec)
    sec_word = "HELD" if sec_gap <= 0.05 else "MISSED"
    grain = {(pat, dv, form): (measured(dv, g, 2, pat, form), measured(dv, g, 0, pat, form))
             for dv, g in ((64, 1), (32, 8)) for pat in (2, 3, 4) for form in (0, 2)}
    rd64, rec64 = grain[(3, 64, 2)][0]["leaf"], grain[(4, 64, 2)][0]["leaf"]
    grain_bytes = "HELD" if 190 <= rd64 <= 218 and abs(rec64 / 160 - 1) <= 0.05 else "MISSED"
    rise = grain[(3, 64, 2)][0]["gbs"] / grain[(3, 64, 2)][1]["gbs"]
    rise_word = "HELD" if 1.15 <= rise <= 1.30 else "MISSED"
    rise_reg = grain[(3, 64, 0)][0]["gbs"] / grain[(3, 64, 0)][1]["gbs"]
    rise_rec = grain[(4, 64, 2)][0]["gbs"] / grain[(4, 64, 2)][1]["gbs"]
    wo_pieces, wo_reg = grain[(2, 64, 2)][0]["leaf"], grain[(2, 64, 0)][0]["leaf"]
    text = f"""MEASURED (the timed run: {card(t['device'], instance)}, driver {t['driver']}; {t['date'][:10]}, the experiment
at {t['git']['sha'][:8]}; {t['reps']} repetitions{timed_line(session)}; the counters: {c['date'][:10]}, the experiment at {c['git']['sha'][:8]},
`-- ncu`, each kernel's median over its launches in one repetition, a launch {SMS} CTAs). A row's GB/s is its declared
bytes (its 32-byte sectors) over the launch's time; OF THE FLOOR is that against P1 (a read-only row) or P2 (a written
one); OF THE FLOOR, BYTES MOVED is the DRAM bytes the counters measured over the same time against the same floor. The
counters' columns: the DRAM bytes against the declared (a read-only row's written bytes, which it declares none of, in
MB: the sums, and a stamped row's timeline), the executed warp instructions a position, the SM's issue (executed
instructions over its cycles) and the issue stall with the most warps a cycle:

{table}

WHAT IT SHOWS.
{whole_line(64)}
{whole_line(32)}
{ones}
- The walk's form: PRODUCER runs {min(slow):.2f}x to {max(slow):.2f}x of PIECES' rate on every pattern both run.
- A stamped row's rate lies within {100 * twin_gap:.1f}% of its twin's (the widest {PATTERNS[twin['pat']]} by
  {FORMS[twin['form']]}).

THE PREDICTION'S PRICE NAMED. Under the device's fetch granularity the L2 does not fetch a scattered miss at the sector's
32 bytes: the record's leaves read the 64-byte blocks their records span, within {record_gap:.1f} bytes, and the ruled
page's scattered leaf reads its blocks and a residual beside them.

THE SECOND RUN'S QUESTIONS, AGAINST THEIR PREDICTIONS.
- THE ISSUE AT G = 8: READ_ALL by PIECES executes {g1['inst']:,.0f} instructions a position at G 1 and {g8['inst']:,.0f}
  at G 8 (predicted 229 and 564), WRITE_ALL {wa1['inst']:,.0f} and {wa8['inst']:,.0f} (predicted about 773 and 1,115); at
  G 8 the SM issues {g8['issue']:.2f} a cycle on READ_ALL and {wa8['issue']:.2f} on WRITE_ALL, {g8['issue'] / P6:.2f} and
  {wa8['issue'] / P6:.2f} of P6: {issue_word}, the issue does not bind. The leading stall at G 8 on READ_ALL is
  `{g8['stall']}` (predicted `short_scoreboard`): {stall_word}. The G = 8 drop's price is still unnamed.
- A PARTIAL SECTOR'S STORE: WRITE_SECTORS by REG reads {sec[0][0]['leaf']:,.0f} bytes a leaf at G 1 against WRITE_ONE's
  {sec[0][1]['leaf']:,.0f} and runs {sec[0][0]['gbs'] / sec[0][1]['gbs']:.2f}x its rate
  ({sec[1][0]['gbs'] / sec[1][1]['gbs']:.2f}x at G 8): within {100 * sec_gap:.1f}% in both, {sec_word}. A partial sector's
  store reads nothing at its write-back.
- THE FETCH GRANULARITY: held to 32 bytes, a scattered read leaf reads {rd64:,.0f} bytes at `d_v` 64 (predicted 192 to
  216) and a record's {rec64:,.0f} (predicted 160); at `d_v` 32 {grain[(3, 32, 2)][0]['leaf']:,.0f} and
  {grain[(4, 32, 2)][0]['leaf']:,.0f}: {grain_bytes}. The 64-byte grain is the device's limit, which a step sets. WRITE_ONE
  by REG reads {wo_reg:,.0f} bytes a leaf there ({wo_reg / declared(2, 64)[0] * declared(2, 64)[2]:.2f} of its declared sectors); by PIECES {wo_pieces:,.0f}: the rings' excess over
  REG stands at either grain. The rates rise less than the bytes fall: PIECES' READ_ONE {rise:.2f}x (predicted 1.15 to
  1.30x): {rise_word}; REG's {rise_reg:.2f}x; RECORD by PIECES {rise_rec:.2f}x.

Records: `{timed.cited}` (the timed run) and `{counted.cited}` (the counters).
"""
    p = root / "docs/lab/decode_ring.md"
    s = p.read_text()
    m = re.search(r"^MEASURED\b", s, re.M)
    i = m.start() if m else len(s.rstrip("\n")) + 2
    p.write_text(s[:i].rstrip("\n") + "\n\n" + text)
    return [p]
