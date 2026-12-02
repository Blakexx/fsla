# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""THE DECODE STEP'S WORK FUNCTION AGAINST ITS DRAWS (measure/floors/decode_step_work.py, docs/specs/kernels/decode.md): the
function's HBM bytes are an expectation over the cell's draw; here the same touched pages are enumerated draw by draw -- each
party's live digits drawn as the cell draws them and the u8 rows drop them, every outer tuple's run of 16 inner digits a
page at its own base -- and their mean is held to the function's. The drop is raised so the dropped digits' terms are
exercised. No device.

Symbols: ``G`` read heads a write head; a party is the write side or one read head; a level's digits ``n``, ``k`` drawn.
"""
from __future__ import annotations

import itertools
import random
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "measure" / "floors"))

import decode_step_work as work  # noqa: E402

#: the drop the comparison runs at, and its draws
DROP = 0.2
DRAWS = 3000


def _live(party: work.Party, rng: random.Random, digits: list[int] | None = None) -> set[int]:
    """One draw of a party's live digits: its drawn digits (``digits``, a cohort's shared subset), its largest kept and
    each other dropped with probability `DROP`."""
    drawn = (
        digits if digits is not None else (list(range(party.n)) if party.k is None else rng.sample(range(party.n), party.k))
    )
    largest = rng.choice(drawn)
    return {d for d in drawn if d == largest or rng.random() >= DROP}


def _pages(cell: dict, rng: random.Random) -> tuple[int, int]:
    """One draw's HBM bytes (read, written) of one stream's walk: every page's grains and sectors, enumerated."""
    grain, widths, write, read = work._check(cell)
    group, shared = cell["group"], cell["draw"] == "cohort"
    levels = work.order(write, read, group)
    page = work.Page(cell["dv"])
    w_live = [_live(write[level], rng) for level in range(len(widths))]
    r_live = []
    for level in range(len(widths)):
        subset = (None if read[level].k is None or not shared else rng.sample(range(widths[level]), read[level].k))
        r_live.append([_live(read[level], rng, subset) for _ in range(group)])
    inner, outer = levels[-1], levels[:-1]
    runs = widths[inner] // work.ATOM_LEAVES
    total_read = total_written = 0
    for number, (tuple_, run) in enumerate(itertools.product(itertools.product(*(range(widths[o]) for o in outer)),
                                                             range(runs))):
        written = all(d in w_live[o] for o, d in zip(outer, tuple_))
        heads = [g for g in range(group) if all(d in r_live[o][g] for o, d in zip(outer, tuple_))]
        digits = range(run * work.ATOM_LEAVES, (run + 1) * work.ATOM_LEAVES)
        wrote = {d - digits[0] for d in digits if written and d in w_live[inner]}
        reads = {d - digits[0] for d in digits if any(d in r_live[inner][g] for g in heads)} - wrote
        ranges = {row: sum(page.copied(row), []) for row in wrote}
        ranges.update({row: page.copied(row)[1] for row in reads})
        base = number * page.bytes
        total_read += grain * len(work.blocks(ranges, base, grain))
        total_written += work.SECTOR * len(work.blocks({row: page.stored(row) for row in wrote}, base, work.SECTOR))
    return total_read, total_written


ALTERNATING = {"topology": [16, 16], "write": ["k4", "dense"], "read": [["dense", "k4"]]}
DEEP = {"topology": [16, 16, 16], "write": ["k4", "dense", "k4"], "read": [["dense", "k4", "dense"]]}


@pytest.mark.parametrize("routing, group, dv, draw, grain", [
    (ALTERNATING, 1, 64, "iid", 64), (ALTERNATING, 2, 32, "iid", 32), (ALTERNATING, 4, 64, "iid", 128),
    (ALTERNATING, 4, 64, "cohort", 64), (DEEP, 2, 64, "iid", 64)])
def test_the_walks_bytes_are_the_mean_of_its_draws_pages(monkeypatch, routing, group, dv, draw, grain):
    monkeypatch.setattr(work, "DROP", DROP)
    cell = {"routing": routing, "group": group, "dv": dv, "draw": draw, "support": 1.0, "l2_fetch_grain": grain,
            "B": 1, "H": 1}
    rng = random.Random(7)
    sums = [0, 0]
    for _ in range(DRAWS):
        for i, value in enumerate(_pages(cell, rng)):
            sums[i] += value
    expected = work.walk(cell)
    for i, side in enumerate(("read", "written")):
        assert sums[i] / DRAWS == pytest.approx(expected[i], rel=0.03), f"the walk's bytes {side}"
