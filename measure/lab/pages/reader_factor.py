# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""The predictions and the measured section of `docs/lab/reader_factor.md`: `RUNS` states each run's bands once
(`_banded.py`'s form), the newest sample read against its own run's (`lab page reader_factor --instance LABEL`,
docs/internals/tools/lab.md)."""

from __future__ import annotations

import pathlib

from _banded import Claim, write_banded

CELL = "the reader factor at the cell"
TOKEN = CELL + ", the scales token-major"
HEAD = CELL + ", the scales head-major"

#: each run's predictions, in the order they ran
RUNS = (
    (
        "20261129T004351Z-596153-b7183e5d",
        "2026-11-28",
        "the factor reads two levels' 1 MB of scales and writes 1 MB, ~3 MB at HBM's ~3 TB/s, ~1 us, so a launch is "
        "its fixed cost (~2-3 us of launch and drain) plus that. TOKEN-MAJOR, a warp's 32 tokens of one head are 16 "
        "bytes apart, 4 useful bytes a 16 (the other heads' warps read the same sectors from L2); HEAD-MAJOR, a warp "
        "reads 128 contiguous bytes. So head-major is no slower: token-major 2.5-8 us, head-major 2-6 us, head-major "
        "over token-major 0.6-1.05. A ratio above 1.05 would say a consumer of the head-major form is slower and stop "
        "the form",
        (
            Claim(TOKEN, lambda R: R[TOKEN], 2.5, 8.0, "us"),
            Claim(HEAD, lambda R: R[HEAD], 2.0, 6.0, "us"),
            Claim(HEAD + ": over token-major", lambda R: R[HEAD] / R[TOKEN], 0.6, 1.05, "times"),
        ),
    ),
)


def write(root: pathlib.Path, data: pathlib.Path, instance: str) -> list[pathlib.Path]:
    return write_banded(root, data, instance, "reader_factor", RUNS)
