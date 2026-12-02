# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""Decode's step's work function (`decode_step_kernel`, csrc/fsla/src/decode/; docs/specs/kernels/decode.md): a cell's
facts to the step's work by phase -- its HBM bytes from the state page's geometry (csrc/fsla/src/common/state_page.cuh,
the mirrored record) and the L2 fetch grain, its L2 bytes past them, its shared bytes and copies, its instructions by class
from its budget (tools/budgets/decode.json) -- at every value width and depth, in expectation over the cell's draw of the
token's routing.

THE CELL is a central decode cell (fsla-devtools' `decode.json`, docs/specs/kernels/decode.md#its-cells), or any central
cell whose routing states each level-side's live digits as a count (`dense` or `k<N>`): ``B`` sequences, ``H`` write heads
of ``G`` read heads each (``group``, 1, 2, 4 or 8), ``dv`` channels, an `iid` draw (each party its own
digits) or a `cohort` draw (a level's read heads share one digit set), at full support. A STREAM is one write head of one
sequence. The state a step steps from moves no byte: a fresh state's pages are read and written as a carried one's.

THE TOUCHED SET is what the step's terms walk (decode_kernel.cuh `kind_of`): the write side's leaves and every leaf a read
head reads that the write side does not. A leaf's PAGE is its atom of 16 leaves along the state's innermost level
(fsla._state.level_order: the level the fewest parties read dense outermost, ties in the declared order), so a page is
an outer tuple's run of 16 inner digits, and the parties live on all of a tuple's outer digits are the ones whose inner
digits it touches (the write side's, or the read heads `resolve` keeps). A page moves to and from HBM once a step: its
bytes READ are the L2 fetch grains (``l2_fetch_grain``: 32, 64 or 128 bytes; the device's 64 where the cell states none)
its touched leaves' copies cover -- a leaf's read window (its record, 16-byte aligned: its hi line and its pair's two
tails), and a written leaf's lo line too -- and its bytes WRITTEN the 32-byte sectors a written leaf's stores cover. A
whole atom's copy covers what its leaves' copies cover: a written atom's when all sixteen are live, which is when the step
takes it, and a read atom's chunks are copied only where a record they touch is live, which are its live leaves' windows,
so every page is priced by its leaves.

A DIGIT IS LIVE where its u8 row stores it nonzero (fsla.routing.quant: the row over its largest, rounded to 255 steps):
a drawn digit that is not its row's largest is stored zero with probability `DROP`, each on its own. THE EXPECTATION is
exact in the draw (a k-subset's digits by the hypergeometric law, the largest of a party's digits never dropped) but for
one simplification: pages are taken spread evenly over the alignments of their base against the grain.

The prologue reads every level-side's rows (a 16-byte line of a 1,024-byte block a block of 16 digits: a grain each),
the scales and the values; the finish writes the outputs. The queue's words and the heads' sums stay in L2.

THE GRID is `decode_grid`'s (decode_launch.h) on the card the planner is compiled for (`plan_tool --card`): each write head
visited by the wave's CTAs beyond one a head, so a visit's prologue (the stage, the lists, the terms) and its finish run once a
visit, the operands' sectors read from the L2 every visit and from HBM once. THE INSTRUCTIONS are the budget's: a line a
component's SASS a warp's trip by class (a path-split component's mode a line), times its trips on the cell (`trips`); THE
SHARED BYTES the lines' wavefronts (a warp's every lane, conflict-free) times their trips, a wavefront 128 bytes; THE COPIES
the bytes the walk's `cp.async.cg` land (`landed`: a written whole atom's page, a read whole atom's chunks real where a leaf
they touch is live, a scattered leaf's window and, written, its lo line); THE L2 BYTES past the HBM bytes the SMs' own: the
copies' and the stores' sectors (a store a lane group's line a field) past the pages' grains, the operands' sectors every visit
past their one HBM read, a take's word a block, and a head of more visits' sums read and zeroed at its join; THE SUMS the
CTA's `G (d_v + 1)` fp32 reductions a visit into lines its head's visits share. A scattered position's items are counted as its
units' mean live leaves (a lower bound on their most); the walk's drain (`issue_none`, `K - 1` slots a warp) and the head's
queue words are not counted."""
from __future__ import annotations

import json
import math
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

#: an atom: the page's 16 leaves along the innermost level; a 32-channel group a leaf's exponent
ATOM_LEAVES = 16
CHANNEL_GROUP = 32
#: a record's tail bytes, and where its mass and its exponents sit in it (state_page.cuh)
TAIL = 8
MASS_AT = 0
EXP_AT = 4
#: a write's sector
SECTOR = 32
#: the L2 fetch grains (fsla.l2_grain.GRAINS) and the device's own; the widest is the alignment a page's base is taken over
GRAINS = (32, 64, 128)
DEVICE_GRAIN = 64
#: a drawn digit stored zero by the u8 rows: under half of one of 255 steps of its row's largest
DROP = 1 / (2 * 255)
#: a level's digits a block of the tile-major rows (docs/specs/interface/bundle.md)
BLOCK_DIGITS = 16
#: an fp32 scale's bytes and a bf16 value's or output's
SCALE = 4
BF16 = 2
#: the read heads a write head the step's arms are built at (decode_launch.h `kDecodeGroups`, the carry's set)
GROUPS = (1, 2, 4, 8)
_ENTRY = re.compile(r"^(dense|k([1-9][0-9]*))$")
#: FIXED by the step's launch shape (docs/specs/kernels/decode.md#launch-shape, decode_launch.h `decode_threads` at the card's
#: 65,536 registers a multiprocessor): 16 warps at G 1 to 4, 8 at G 8
WARPS = {1: 16, 2: 16, 4: 16, 8: 8}
LANES = 32
#: a shared wavefront's bytes
WAVEFRONT = 128
#: the budget's lines (docs/guides/budgets.md): a component's SASS a warp's trip by class and its shared wavefronts, each arm's
BUDGET = Path(__file__).resolve().parents[2] / "tools" / "budgets" / "decode.json"
#: the planner's host tool (`//csrc/fsla:plan_tool`, in this package's `works` data): the card its grid is on
TOOL = Path(__file__).resolve().parents[2] / "csrc" / "fsla" / "plan_tool"
#: the budget's lines a phase's: the prologue's (with a CTA's glue and geometry), the walk's, the finish's
PROLOGUE = ("glue", "geometry", "visits", "visits.queued", "stage", "lists", "list", "terms")
WALK = ("take", "open", "resolve", "walk", "consume", "issue.whole", "issue.whole_written", "issue.whole_read",
        "issue.scattered", "consume.whole_written", "consume.whole_read", "consume.scattered", "consume.scattered_written",
        "consume.scattered_read", "leaf_at.whole_written", "leaf_at.whole_read", "leaf_at.scattered_written",
        "leaf_at.scattered_read", "write_leaf.whole", "write_leaf.scattered", "read_leaf.whole", "read_leaf.scattered")
FINISH = ("finish", "finish.lone", "finish.joined", "finish.outputs")


@dataclass(frozen=True)
class Page:
    """The state page at the stored width ``dv`` (state_page.cuh `Geometry`, the one accessor;
    tests/unit/test_state_page_layout.py holds this mirror to it): THE MIRRORED RECORD, a leaf's hi line (``2 dv`` bytes)
    and an 8-byte tail (its mass, then its exponents), an even leaf ``[hi][tail]`` and an odd one ``[tail][hi]``, 16
    records, then the lo plane (``dv`` a leaf)."""

    dv: int

    @property
    def record(self) -> int:
        return 2 * self.dv + TAIL

    @property
    def lo(self) -> int:
        return ATOM_LEAVES * self.record

    @property
    def bytes(self) -> int:
        return self.lo + ATOM_LEAVES * self.dv

    def hi(self, row: int) -> int:
        return row * self.record + 8 * (row & 1)

    def tail(self, row: int) -> int:
        return row * self.record + (0 if row & 1 else 2 * self.dv)

    def window(self, row: int) -> int:
        return row * self.record - 8 * (row & 1)

    def copied(self, row: int) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
        """A leaf's copies (decode_kernel.cuh `issue`) as ``(written only, every form)`` byte ranges: its lo line; its read
        window."""
        window = self.window(row)
        return ([(self.lo + self.dv * row, self.lo + self.dv * (row + 1))], [(window, window + 2 * self.dv + 2 * TAIL)])

    def stored(self, row: int) -> list[tuple[int, int]]:
        """A written leaf's stores (`write_leaf`): its hi line, its lo line, its exponents, its mass."""
        hi, lo, tail = self.hi(row), self.lo + self.dv * row, self.tail(row)
        exp = tail + EXP_AT
        return [(hi, hi + 2 * self.dv), (lo, lo + self.dv), (exp, exp + self.dv // CHANNEL_GROUP),
                (tail + MASS_AT, tail + MASS_AT + SCALE)]

    def chunk_leaves(self, chunk: int) -> set[int]:
        """The leaves whose records chunk ``chunk`` of the records touches (`chunk_leaves`): a whole read atom's copy of it is
        real where one of them is live."""
        lo, hi = 16 * chunk, 16 * (chunk + 1)
        return {r for r in range(ATOM_LEAVES) if r * self.record < hi and lo < (r + 1) * self.record}

    def bases(self) -> list[int]:
        """The page's base against the widest grain, over a period of consecutive pages: each alignment once."""
        widest = max(GRAINS)
        return [(i * self.bytes) % widest for i in range(widest // math.gcd(self.bytes, widest))]


def blocks(ranges_by_row: dict[int, list[tuple[int, int]]], base: int, size: int) -> dict[int, set[int]]:
    """Each ``size``-byte block of the address space a page at ``base`` covers: the rows whose ranges touch it."""
    out: dict[int, set[int]] = {}
    for row, ranges in ranges_by_row.items():
        for lo, hi in ranges:
            for block in range((base + lo) // size, (base + hi - 1) // size + 1):
                out.setdefault(block, set()).add(row)
    return out


@dataclass(frozen=True)
class Party:
    """A party's live digits on one level of ``n``: every digit (``k`` None) or a ``k``-subset, each digit but the party's
    largest dropped with probability `DROP`."""

    n: int
    k: int | None

    @property
    def drawn(self) -> int:
        return self.n if self.k is None else self.k

    def live(self) -> float:
        """The probability one given digit is live."""
        return self.drawn / self.n * (1 + (self.drawn - 1) * (1 - DROP)) / self.drawn

    def held(self, j: int) -> float:
        """The probability ``j`` given drawn digits are all dropped: the largest is none of them, and each drops."""
        return 1.0 if j == 0 else (1 - j / self.drawn) * DROP ** j

    def dead(self, s: int, heads: int = 1, shared: bool = False) -> float:
        """The probability none of ``s`` given digits is live for any of ``heads`` parties of this law, each its own draw
        or, ``shared``, one subset with their own drops."""
        if heads == 0 or s == 0:
            return 1.0
        if self.k is None:
            return self.held(s) ** heads
        total = math.comb(self.n, self.k)
        law = [math.comb(s, j) * math.comb(self.n - s, self.k - j) / total for j in range(min(s, self.k) + 1)]
        if shared:
            return sum(p * self.held(j) ** heads for j, p in enumerate(law))
        return sum(p * self.held(j) for j, p in enumerate(law)) ** heads

    def all_of(self, m: int, shared: bool) -> float:
        """The probability one given digit is live for each of ``m`` read heads of this law."""
        if m == 0:
            return 1.0
        if shared and self.k is not None:
            return self.k / self.n * ((1 + (self.k - 1) * (1 - DROP)) / self.k) ** m
        return self.live() ** m


def _entry(word: str, n: int, where: str) -> Party:
    found = _ENTRY.match(word)
    if not found:
        raise ValueError(f"decode_step: the {where} entry is {word!r}: the step's bytes are priced at a routing of fixed live "
                         "digits a level-side (`dense`, `k<N>`); an activation's live digits are its data's, not the cell's")
    k = None if found.group(2) is None else int(found.group(2))
    if k is not None and k > n:
        raise ValueError(f"decode_step: the {where} entry {word!r} draws more digits than its level's {n}")
    return Party(n, None if k == n else k)


def _check(cell: dict) -> tuple[int, tuple[int, ...], list[Party], list[Party]]:
    """The cell's grain, widths and write and read parties a level, refused in words where the step is not priced."""
    if cell["group"] not in GROUPS:
        raise ValueError(f"decode_step: G = {cell['group']}: the step's arms are built at G {GROUPS}")
    if cell.get("draw", "iid") not in ("iid", "cohort") or cell.get("support", 1.0) != 1.0:
        raise ValueError(f"decode_step: a {cell.get('draw')} draw at support {cell.get('support')}: the step is priced at an "
                         "iid or cohort draw at full support")
    grain = cell.get("l2_fetch_grain", DEVICE_GRAIN)
    if grain not in GRAINS:
        raise ValueError(f"decode_step: the L2 fetch grain {grain} bytes is none of {GRAINS}")
    routing = cell["routing"]
    widths = tuple(routing["topology"])
    reads = {tuple(r) for r in routing["read"]}
    if len(routing["write"]) != len(widths) or len(reads) != 1 or len(next(iter(reads))) != len(widths):
        raise ValueError(f"decode_step: {routing}: the step is priced at one write entry a level and one read tuple every "
                         "head reads by")
    (read,) = reads
    write = [_entry(w, n, f"write level-{level}") for level, (w, n) in enumerate(zip(routing["write"], widths))]
    heads = [_entry(r, n, f"read level-{level}") for level, (r, n) in enumerate(zip(read, widths))]
    return grain, widths, write, heads


def order(write: list[Party], read: list[Party], group: int) -> list[int]:
    """The state's level order, outermost first (fsla._state.level_order): by the parties reading a level dense, the
    fewest outermost, ties in the declared order."""
    counts = [(w.k is None) + group * (r.k is None) for w, r in zip(write, read)]
    return sorted(range(len(write)), key=lambda level: (counts[level], level))


def tuples(outer: list[int], write: list[Party], read: list[Party], group: int,
           shared: bool) -> dict[tuple[bool, int], float]:
    """The expected OUTER TUPLES by ``(written, a)``: whether the write side is live on every outer digit, and how many read
    heads are, by inclusion and exclusion over the heads (a level's digits each its parties' marginals, the levels apart)."""

    def covering(written: bool, m: int) -> float:
        out = 1.0
        for level in outer:
            out *= read[level].n * read[level].all_of(m, shared) * (write[level].live() if written else 1.0)
        return out

    found = {}
    for a in range(group + 1):
        for written in (True, False):
            exact = 0.0
            for j in range(group - a + 1):
                m = a + j
                covered = covering(True, m) if written else covering(False, m) - covering(True, m)
                exact += (-1) ** j * math.comb(group - a, j) * covered
            found[(written, a)] = math.comb(group, a) * exact
    return found


def page_bytes(page: Page, inner_write: Party, inner_read: Party, written: bool, a: int, shared: bool,
               grain: int) -> tuple[float, float]:
    """A page's expected HBM bytes ``(read, written)`` given its tuple: the grains a touched leaf's copies cover and the
    sectors a written leaf's stores cover, each block untouched where none of its rows is live for a party that touches
    it, over the page's alignments."""
    rows = range(ATOM_LEAVES)
    only = {row: page.copied(row)[0] for row in rows}
    every = {row: page.copied(row)[1] for row in rows}
    stores = {row: page.stored(row) for row in rows}
    read = wrote = 0.0
    bases = page.bases()
    for base in bases:
        by_only, by_every = blocks(only, base, grain), blocks(every, base, grain)
        for block in set(by_only) | set(by_every):
            any_form = by_every.get(block, set())
            idle = inner_read.dead(len(any_form), a, shared)
            if written:
                idle *= inner_write.dead(len(by_only.get(block, set()) | any_form))
            read += grain * (1 - idle)
        if written:
            for touched in blocks(stores, base, SECTOR).values():
                wrote += SECTOR * (1 - inner_write.dead(len(touched)))
    return read / len(bases), wrote / len(bases)


def walk(cell: dict) -> tuple[float, float]:
    """The walk's expected HBM bytes a stream, ``(read, written)``."""
    grain, widths, write, read = _check(cell)
    group, shared = cell["group"], cell.get("draw", "iid") == "cohort"
    levels = order(write, read, group)
    inner, outer = levels[-1], levels[:-1]
    if widths[inner] % ATOM_LEAVES:
        raise ValueError(f"decode_step: the innermost level is {widths[inner]} wide: its pages are whole runs of "
                         f"{ATOM_LEAVES} digits")
    page = Page(-(-cell["dv"] // CHANNEL_GROUP) * CHANNEL_GROUP)
    runs = widths[inner] // ATOM_LEAVES
    total_read = total_written = 0.0
    for (written, a), count in tuples(outer, write, read, group, shared).items():
        if count and (written or a):
            r, w = page_bytes(page, write[inner], read[inner], written, a, shared, grain)
            total_read += count * runs * r
            total_written += count * runs * w
    return total_read, total_written


def _sectors(at: int, size: int) -> int:
    """The 32-byte sectors the bytes ``[at, at + size)`` span."""
    return (at + size - 1) // SECTOR - at // SECTOR + 1


@dataclass(frozen=True)
class Walk:
    """A stream's walk in expectation, its units by mode (decode_kernel.cuh `open`, `issue`, `consume`): a WHOLE atom is one
    position and one item, its leaves a lane group's a trip (`16 / groups` trips); a SCATTERED unit is a lane group's of a
    position's `groups`, an item each lane group's next live leaf, so a position's items are its units' most (counted as their
    mean, a lower bound). ``written``/``read`` the written atoms' and the read-only units' counts, ``*_leaves`` their live
    leaves, ``*_whole`` the probability the term walks its atoms whole (its innermost list's every run full),
    ``read_on_written`` a written page's read-only leaves' units and leaves (the last read term, always scattered)."""

    written: float
    written_leaves: float
    written_whole: float
    read: float
    read_leaves: float
    read_whole: float
    read_on_written: float
    read_on_written_leaves: float


def walk_units(cell: dict) -> Walk:
    """A stream's walk's units and live leaves by mode, in expectation over the cell's draw (the page categories of `walk`)."""
    _grain, widths, write, read = _check(cell)
    group, shared = cell["group"], cell.get("draw", "iid") == "cohort"
    levels = order(write, read, group)
    inner, outer = levels[-1], levels[:-1]
    runs = widths[inner] // ATOM_LEAVES
    w, r = write[inner], read[inner]
    out = dict.fromkeys(Walk.__dataclass_fields__, 0.0)
    for (written, a), count in tuples(outer, write, read, group, shared).items():
        pages = count * runs
        if not pages:
            continue
        seen = 1 - r.dead(1, a, shared) if a else 0.0
        if written:
            out["written"] += pages * (1 - w.dead(ATOM_LEAVES))
            out["written_leaves"] += pages * ATOM_LEAVES * w.live()
            q, at = seen * (1 - w.live()), "read_on_written"
        else:
            q, at = seen, "read"
        if q:
            out[at] += pages * (1 - (1 - q) ** ATOM_LEAVES)
            out[f"{at}_leaves"] += pages * ATOM_LEAVES * q
    #: the write term walks whole where its innermost row's every digit is live (the largest never dropped); a read term where
    #: every innermost digit is live for one of the G heads
    out["written_whole"] = (1 - DROP) ** (w.n - 1) if w.k is None else 0.0
    out["read_whole"] = (1 - r.dead(1, group, shared)) ** r.n if r.k is None else 0.0
    return Walk(**out)


def trips(cell: dict, units: Walk, visits: int, ctas: int) -> dict[str, float]:
    """Each budget line's warp trips on the call (tools/budgets/decode.json's `trips`): a visit's prologue and finish every
    warp once, `terms` warp 0 once, a CTA's glue every warp once, the next ticket's where the grid is queued (fewer CTAs than
    visits), and the walk's lines by its positions, items and leaf trips over every
    stream (`walk_units`), the take a block of positions (`make_terms`' block) and each warp's first; a head of one visit's
    outputs from its fold rows, a head of more's sums and join every visit and its outputs once."""
    G, dv = cell["group"], _stored(cell["dv"])
    warps, groups = WARPS[G], LANES // (dv // 8)
    streams = cell["B"] * cell["H"]
    every = visits * streams
    per_trip = ATOM_LEAVES / groups
    u = units
    ww = u.written * u.written_whole
    ws_units, ws_leaves = (1 - u.written_whole) * u.written, (1 - u.written_whole) * u.written_leaves
    rw = u.read * u.read_whole
    rs_units = (1 - u.read_whole) * u.read + u.read_on_written
    rs_leaves = (1 - u.read_whole) * u.read_leaves + u.read_on_written_leaves
    ws = max(ws_units / groups, ws_leaves / groups)
    rs = max(rs_units / groups, rs_leaves / groups)
    #: a read whole atom's trips at G 1 every one; past G 1 a trip of no live leaf is skipped
    live = u.read_leaves / (ATOM_LEAVES * u.read) if u.read else 0.0
    rw_trips = rw * per_trip * (1.0 if G == 1 else 1 - (1 - live) ** groups)
    positions = (ww + ws_units / groups + rw + rs_units / groups) * streams
    items = (ww + ws + rw + rs) * streams
    head = positions / streams

    block = 4 if head >= 32 * warps * visits else 2 if head >= 16 * warps * visits else 1

    return {k: v for k, v in {
        "glue": warps * ctas, "geometry": warps * ctas,
        "visits": warps * every, "visits.queued": warps * every if ctas < every else 0,
        "stage": warps * every, "lists": warps * every, "list": warps * every, "terms": every,
        "take": positions / block + warps * every, "open": positions, "resolve": positions,
        "walk": items, "consume": items,
        "issue.whole": (ww + rw) * streams, "issue.whole_written": ww * streams, "issue.whole_read": rw * streams,
        "issue.scattered": (ws + rs) * streams,
        "consume.whole_written": ww * streams, "consume.whole_read": rw * streams,
        "consume.scattered": (ws + rs) * streams, "consume.scattered_written": ws * streams,
        "consume.scattered_read": rs * streams,
        "leaf_at.whole_written": ww * per_trip * streams, "write_leaf.whole": ww * per_trip * streams,
        "leaf_at.whole_read": rw_trips * streams, "read_leaf.whole": rw_trips * streams,
        "leaf_at.scattered_written": ws * streams, "write_leaf.scattered": ws * streams,
        "leaf_at.scattered_read": rs * streams, "read_leaf.scattered": rs * streams,
        "finish": warps * every, "finish.lone": warps * every if visits == 1 else 0,
        "finish.joined": warps * every if visits > 1 else 0,
        "finish.outputs": warps * streams if visits > 1 else 0}.items() if v}


def landed(cell: dict, units: Walk) -> tuple[float, float, float]:
    """A stream's walk's copies and stores by the page's geometry (`Page`, the accessor's mirror): the bytes its copies land in
    shared memory (a written whole atom's page, a read whole atom's chunks real where a leaf they touch is live -- every
    record's at G 1 --, a scattered leaf's window and, written, its lo line), the L2 sectors the copies read (each copy's
    16-byte chunks'
    sectors) and the sectors its stores hand the L2 (a written leaf's lane group's hi line, lo line, exponents and mass, each a
    store's), all in bytes."""
    G, dv = cell["group"], _stored(cell["dv"])
    page = Page(dv)
    u = units
    rows = range(ATOM_LEAVES)
    window = 2 * dv + 2 * TAIL
    #: a row's scattered copies' sectors (its window; its lo line) and its stores' sectors, the rows' mean
    reads = sum(_sectors(page.window(r), window) for r in rows) * SECTOR / ATOM_LEAVES
    lo = sum(_sectors(page.lo + dv * r, dv) for r in rows) * SECTOR / ATOM_LEAVES
    stores = sum(sum(_sectors(a, b - a) for a, b in page.stored(r)) for r in rows) * SECTOR / ATOM_LEAVES
    ww = u.written * u.written_whole
    ws = (1 - u.written_whole) * u.written_leaves
    rw = u.read * u.read_whole
    rs = (1 - u.read_whole) * u.read_leaves + u.read_on_written_leaves
    live = u.read_leaves / (ATOM_LEAVES * u.read) if u.read else 0.0
    chunks = page.lo // 16
    real = chunks if G == 1 else sum(1 - (1 - live) ** len(page.chunk_leaves(c)) for c in range(chunks))
    port = ww * page.bytes + rw * 16 * real + ws * (window + dv) + rs * window
    l2_read = ww * page.bytes + rw * 16 * real + ws * (reads + lo) + rs * reads
    l2_write = (ww * ATOM_LEAVES + ws) * stores
    return port, l2_read, l2_write


def _stored(dv: int) -> int:
    return -(-dv // CHANNEL_GROUP) * CHANNEL_GROUP


def _grains(size: int, grain: int) -> int:
    return -(-size // grain) * grain


def card() -> dict:
    """The card the planner is compiled for (`plan_tool --card`): its SMs, the wave a step's grid fills."""
    run = subprocess.run([str(TOOL), "--card"], capture_output=True, text=True, timeout=60, check=False)
    if run.returncode != 0:
        raise ValueError(f"decode_step: plan_tool refused --card: {run.stderr.strip()}")
    return json.loads(run.stdout)


def grid(cell: dict, sms: int) -> tuple[int, int]:
    """``(ctas, visits)``: the step's grid on ``sms`` SMs (decode_launch.h `decode_grid`): each write head visited by the
    wave's CTAs beyond one a head, at most a visit for every position's atoms a visit's warps hold at once."""
    G, dv = cell["group"], _stored(cell["dv"])
    streams = cell["B"] * cell["H"]
    atoms = math.prod(cell["routing"]["topology"]) // ATOM_LEAVES
    held = WARPS[G] * (LANES // (dv // 8))
    visits = min(max(sms // streams, 1), max(atoms // held, 1))
    return max(min(sms, streams * visits), 1), visits


def issue(lines: dict, trips: dict, names) -> dict:
    """Warp instructions by class: each line's classes times its trips."""
    out: dict = {}
    for name in names:
        for kind, count in lines.get(name, {}).items():
            out[kind] = out.get(kind, 0) + count * trips.get(name, 0)
    return {k: v for k, v in sorted(out.items()) if v}


def shared(waves: dict, trips: dict, names) -> dict:
    """A phase's shared bytes: each line's wavefronts (its loads', its stores') times its trips, a wavefront 128 bytes."""
    out = {"read": 0.0, "write": 0.0}
    for name in names:
        for way, key in (("read", "ld"), ("write", "st")):
            out[way] += waves.get(name, {}).get(key, 0) * trips.get(name, 0) * WAVEFRONT
    return {k: v for k, v in out.items() if v}


def work(descriptor: dict, cell: dict) -> dict:
    """The step's work on `cell` (a central cell's facts): `warpline-work/1`, a visit's prologue (the operands), walk (the
    state's pages) and finish (the outputs): their HBM bytes, their L2 bytes past them, their shared bytes and copies, their
    instructions by class and the finish's sums, in expectation over the cell's draw. The descriptor (the kernel's, `{}` where
    none is given) names nothing the cell does not."""
    del descriptor
    grain, widths, _write, _read = _check(cell)
    B, H_w, G, dv = cell["B"], cell["H"], cell["group"], cell["dv"]
    stored = _stored(dv)
    budget = json.loads(BUDGET.read_text())
    key = f"{stored}/{len(widths)}/{G}"
    if key not in budget["arms"]:
        raise ValueError(f"decode_step: d_v {dv} at {len(widths)} levels and G {G}: no arm `{key}` (`d_v/levels/group`) of "
                         f"the step's budget, {sorted(budget['arms'])}")
    streams, queries = B * H_w, B * H_w * G
    rows = sum((streams + queries) * -(-w // BLOCK_DIGITS) * grain for w in widths)
    scales = sum(_grains(streams * SCALE, grain) + _grains(queries * SCALE, grain) for _ in widths)
    values = _grains(streams * dv * BF16, grain)
    read, written = walk(cell)
    ctas, visits = grid(cell, card()["sms"])
    units = walk_units(cell)
    n = trips(cell, units, visits, ctas)
    lines, waves = budget["arms"][key], budget["wavefronts"][key]
    port, l2_read, l2_write = landed(cell, units)

    every = streams * visits
    #: a visit's operands' sectors: a party's 16-digit line a block a level, its scale a level, the stream's values
    staged = SECTOR * ((1 + G) * sum(-(-w // BLOCK_DIGITS) + 1 for w in widths) + _sectors(0, dv * BF16))
    prologue_hbm = rows + scales + values
    sums = G * (stored + 1) * SCALE
    joined = visits > 1
    finish = {"hbm": {"write": _grains(queries * dv * BF16, SECTOR)},
              "shared": shared(waves, n, FINISH), "issue": issue(lines, n, FINISH)}
    if joined:
        finish["reduce"] = [{"op": "red.global.add.f32", "rows": "spread", "bytes": every * sums}]
        finish["l2"] = [{"pattern": "own", "bytes": 2 * streams * sums}]

    walk_l2 = max(0.0, streams * l2_read - streams * read) + max(0.0, streams * l2_write - streams * written)
    return {"format": "warpline-work/1", "kernel": "decode_step_kernel<",
            "about": f"decode's step at d_v {dv}, G {G}, levels {list(widths)}: {ctas} CTAs, {visits} visit(s) a head; "
                     "its HBM bytes "
                     f"at the L2 fetch grain {grain}, its L2, shared and instructions (measure/floors/decode_step_work.py, "
                     "tools/budgets/decode.json)",
            "phases": [{"role": "visit", "phase": "phase.prologue",
                        "work": {"hbm": {"read": prologue_hbm},
                                 "l2": [{"pattern": "own", "bytes": max(0.0, every * staged - prologue_hbm)}],
                                 "shared": shared(waves, n, PROLOGUE), "issue": issue(lines, n, PROLOGUE)}},
                       {"role": "visit", "phase": "phase.walk",
                        "work": {"hbm": {"read": streams * read, "write": streams * written},
                                 "l2": [{"pattern": "own", "bytes": walk_l2 + SECTOR * n.get("take", 0)}],
                                 "shared": shared(waves, n, WALK),
                                 "shared_port": [{"op": "cp.async.cg", "bytes": streams * port}],
                                 "issue": issue(lines, n, WALK)}},
                       {"role": "visit", "phase": "phase.finish", "work": finish}],
            "overlap": [], "serial": {}}
