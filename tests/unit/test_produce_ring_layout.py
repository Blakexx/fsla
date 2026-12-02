# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""THE PRODUCER'S RING ROUND-TRIPS ITS SWIZZLE (docs/rules/kernels/memory-layout.md): a stage's tenants are written by the
copies through the tensor maps' 128-byte swizzle (csrc/fsla/src/produce/produce.cu, `CU_TENSOR_MAP_SWIZZLE_128B`) and read
by the steps' 128-byte-swizzle descriptors and the gain's chunk reads (produce/produce.cuh's `ring_chunk`). The probe
(tests/BUILD.bazel `produce_ring_probe`, host code, no device) prints the stage and every row's chunks as the reader takes
them; the writer is the swizzle's definition: a 128-byte line's 16-byte chunk `c` at chunk `c ^ (r & 7)` of its line, `r`
the line's index in its 1,024-byte atom, so a tenant starts on an atom's boundary."""

from __future__ import annotations

import json
import pathlib
import subprocess

import pytest
import torch

REPO = pathlib.Path(__file__).resolve().parents[2]
PROBE = REPO / "tests" / "produce_ring_probe"


@pytest.fixture(scope="module")
def ring() -> dict:
    site = pathlib.Path(torch.__file__).parent.parent
    env = {"LD_LIBRARY_PATH": f"{site / 'torch' / 'lib'}:{site / 'nvidia' / 'cu13' / 'lib'}"}
    run = subprocess.run([str(PROBE)], capture_output=True, text=True, timeout=60, env=env)
    assert run.returncode == 0, run.stdout + run.stderr
    return json.loads(run.stdout)


def swizzled(offset: int, line: int, atom: int) -> int:
    """Where the 128-byte swizzle puts byte `offset` of a tenant whose first byte is on an atom's boundary."""
    row = (offset % atom) // line
    return offset ^ ((row & 7) << 4)


def test_the_producers_ring_round_trips_its_swizzle(ring):
    line, atom, chunks = ring["line"], ring["atom"], ring["chunks"]
    tenants = [(ring["x"], ring["x_rows"]), (ring["weights"], ring["weight_rows"]), (ring["gain"], ring["gain_rows"])]
    #: every tenant, and every box a job's weights land in, starts on an atom's boundary, so the copies' swizzle is the
    #: readers'; the stage is whole atoms, so the ring's next stage is too
    assert ring["stage"] % atom == 0
    for first, _rows in tenants:
        assert first % atom == 0
    for box in ring["boxes"]:
        assert (box * line) % atom == 0
    #: the tenants tile the stage's rows in order, none overlapping
    assert ring["x"] + ring["x_rows"] * line == ring["weights"]
    assert ring["weights"] + ring["weight_rows"] * line == ring["gain"]
    assert ring["gain"] + ring["gain_rows"] * line == ring["stage"]
    #: every row's chunk is read where the copy wrote it, and a row's chunks are a permutation of its line
    for r, row in enumerate(chunks):
        for c, at in enumerate(row):
            assert at == swizzled(r * line + 16 * c, line, atom), (r, c, at)
        assert sorted(row) == [r * line + 16 * c for c in range(line // 16)]
