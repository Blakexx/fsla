# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""The predictions and the measured section of `docs/lab/write_pattern.md`: `RUNS` states each run's bands once
(`_banded.py`'s form), the newest sample read against its own run's (`lab page write_pattern --instance LABEL`,
docs/internals/tools/lab.md)."""

from __future__ import annotations

import pathlib

from _banded import Claim, write_banded

CELL = "the producer's 323.0 MB at the cell, three CTAs an SM"
SLICE = CELL + ": a share's bytes one contiguous run"
WHOLE = CELL + ": its regions, every sector whole"
OWN = CELL + ": its regions as the producer lays them out"
SERIAL = OWN + ", with the growth and the tickets in the library's form"
SPREAD = OWN + ", with the growth and the tickets spread"

#: each run's predictions, in the order they ran
RUNS = (
    (
        "20261128T141016Z-962820-c55fb716",
        "2026-11-28",
        "the floor prices the producer's 323.0 MB at HBM's write rate as `data:records/fsla/measure/lab/stream_rate.run/20261129T185712Z-984056-f4230be8/output.json` measured it, each CTA one "
        "contiguous slice: 3,170 GB/s, 101.9 us; the library's stores alone at the cell (produce_skeleton, run "
        "20261128T130545Z-524606-99b4f497) took 161.4 us, ~2.0 TB/s, at the same grid and occupancy as these rows, and "
        "ncu on its traced twin read DRAM at 58% of its peak whether one CTA an SM or two (warps active 11% and 22%), "
        "16.2 MB READ back during a launch that reads nothing, and L2 write sectors 1.68x DRAM's bytes. THE HYPOTHESIS, "
        "NOT A FINDING until these rows name the price: the scales' 4-byte words, token-major over the four heads, "
        "leave every 32-byte sector of the 4.2 MB of scales written in four pieces by four CTAs at different times, so "
        "the L2 fetches each partial sector from DRAM to merge it (131K sectors x 4 pieces x 32 bytes = 16.8 MB, the "
        "reads seen) and HBM turns its bus between those scattered reads and the write stream. So THE SLICE, the same "
        "bytes one run a share, writes at the floor's rate (102-115 us: 101.9 and the launch's last partial wave of "
        "the 5.2 at 396 CTAs); WHOLE SECTORS, every run 256 bytes or more and sector-whole, writes near it (104-122 us); "
        "THE PRODUCER'S OWN reproduces the stores alone (152-170 us). The rival: the ~8 regions a CTA writes cost HBM's "
        "page locality, which would leave WHOLE SECTORS with THE PRODUCER'S OWN (above 145 us) and the slice alone at "
        "the floor; a slice above 125 us would say the form itself (256 threads, 8 in flight, three CTAs an SM) does "
        "not reach HBM's write rate and name the store form",
        (
            Claim(SLICE, lambda R: R[SLICE], 102.0, 115.0, "us"),
            Claim(WHOLE, lambda R: R[WHOLE], 104.0, 122.0, "us"),
            Claim(OWN, lambda R: R[OWN], 152.0, 170.0, "us"),
            Claim(OWN + ": over the slice", lambda R: R[OWN] / R[SLICE], 1.35, 1.65, "times"),
        ),
    ),
    (
        "20261128T220523Z-920449-1961a050",
        "2026-11-28",
        "the first run held three bands (the slice 104.6 us, 97% of HBM's write rate; whole sectors 106.9; the "
        "producer's own 1.38x the slice) and MISSED the producer's own below its band (144.0 against 152-170): the "
        "scales' partial sectors price ~37 us (the hypothesis held; the regions a CTA ~2 us, the rival refuted), but the "
        "library's stores alone (161.4 us, produce_skeleton) take 17.4 us more than their own address pattern. THE "
        "HYPOTHESIS, NOT A FINDING until these rows name the price: that CTA's side work, and of it the tickets' serial "
        "tail -- its write head's last CTA copies the d_v = 64 growth sums by thread 0 alone, each atomic exchange's "
        "result stored before the next is issued, ~64 L2 round trips of ~450-650 cycles (~0.25-0.35 us each, ~16-22 us), "
        "and the last write head's copy runs after every other CTA's stores, so the launch's end waits on it. So the "
        "first three rows repeat (102-108, 104-110, 140-148 us); THE LIBRARY'S FORM lands with the library's stores "
        "alone (155-166 us); SPREAD, the copy a thread a channel (one round trip), stays within ~6 us of the producer's "
        "own (143-150 us). The rivals: the growth's contended adds (each write head's 64 sums take 1,024 adds each) or "
        "the per-CTA barrier and tickets would leave SPREAD with the library's form (above 155 us); the library's form "
        "near the producer's own (below 150 us) would say the side work is not the 17 us and name the library's store "
        "code (its runtime-shaped runs, the plan's fields read from the grid constant)",
        (
            Claim(SLICE, lambda R: R[SLICE], 102.0, 108.0, "us"),
            Claim(WHOLE, lambda R: R[WHOLE], 104.0, 110.0, "us"),
            Claim(OWN, lambda R: R[OWN], 140.0, 148.0, "us"),
            Claim(SERIAL, lambda R: R[SERIAL], 155.0, 166.0, "us"),
            Claim(SPREAD, lambda R: R[SPREAD], 143.0, 150.0, "us"),
            Claim(SERIAL + ": over spread", lambda R: R[SERIAL] - R[SPREAD], 8.0, 22.0, "us"),
        ),
    ),
)


def write(root: pathlib.Path, data: pathlib.Path, instance: str) -> list[pathlib.Path]:
    return write_banded(root, data, instance, "write_pattern", RUNS)
