# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""Decode's step's work function (`decode_step_kernel`, csrc/fsla/src/decode/; docs/specs/kernels/decode.md): a cell's
facts to the step's HBM bytes, from the state page's geometry (csrc/fsla/src/common/state_page.cuh, the mirrored record) and
the L2 fetch grain, at every value width and depth, in expectation over the cell's draw of the token's routing.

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

OWED, so a gate on this work refuses the counters it does not declare: the step's L2 sectors, shared-memory wavefronts
and instructions by class (read from its SASS with its budget, tools/budgets/decode.json), and the per-visit share of
the prologue and the sums, whose visits are the grid's (`plan::decode_grid`: a function of the card's SMs, which a work
function is not handed)."""
from __future__ import annotations

import math
import re
from dataclasses import dataclass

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


def _grains(size: int, grain: int) -> int:
    return -(-size // grain) * grain


def work(descriptor: dict, cell: dict) -> dict:
    """The step's work on `cell` (a central cell's facts): `warpline-work/1`, a visit's prologue (the operands), walk (the
    state's pages) and finish (the outputs), their HBM bytes in expectation over the cell's draw. The descriptor (the kernel's,
    `{}` where none is given) names nothing the cell does not."""
    del descriptor
    grain, widths, _write, _read = _check(cell)
    B, H_w, G, dv = cell["B"], cell["H"], cell["group"], cell["dv"]
    streams, queries = B * H_w, B * H_w * G
    rows = sum((streams + queries) * -(-w // BLOCK_DIGITS) * grain for w in widths)
    scales = sum(_grains(streams * SCALE, grain) + _grains(queries * SCALE, grain) for _ in widths)
    read, written = walk(cell)
    return {"format": "warpline-work/1", "kernel": "decode_step_kernel<",
            "about": f"decode's step at d_v {dv}, G {G}, levels {list(widths)}, its HBM bytes at the L2 fetch grain {grain} "
                     "(measure/floors/decode_step_work.py)",
            "phases": [{"role": "visit", "phase": "phase.prologue",
                        "work": {"hbm": {"read": rows + scales + _grains(streams * dv * BF16, grain)}}},
                       {"role": "visit", "phase": "phase.walk",
                        "work": {"hbm": {"read": streams * read, "write": streams * written}}},
                       {"role": "visit", "phase": "phase.finish",
                        "work": {"hbm": {"write": _grains(queries * dv * BF16, SECTOR)}}}],
            "overlap": [], "serial": {}}
