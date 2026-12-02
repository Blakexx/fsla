# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""THE PRODUCER'S WORK FUNCTION (measure/floors/produce_work.py) on its perf cell by hand, its geometry held to the kernel's
headers (csrc/fsla/src/produce/), the jobs and planes of a tied and a grouped routing, its refusals by name, and its floor
through warpline's on the H100's card. No GPU: nothing is built."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
from fsla_devtools.cells import facts

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "measure" / "floors"))

import dev_config  # noqa: E402
import perf_run  # noqa: E402
import produce_work  # noqa: E402

sys.path.insert(0, str(ROOT))

from tests.unit.test_produce_plan_facts import _constant  # noqa: E402

PERF_CELL = "layer-alt-entmax1.5-256x256-T65536-h4"


def _cell(name: str, **changed) -> dict:
    """A central cell's facts as the bound action hands them to a work function (its JSON), with fields changed."""
    return {**json.loads(json.dumps(facts()[name])), **changed}


def test_the_geometry_is_the_kernels():
    for name, value in (("kTileTokens", produce_work.TILE_TOKENS), ("kGroupTokens", produce_work.GROUP_TOKENS),
                        ("kKStep", produce_work.K_STEP), ("kLine", produce_work.LINE), ("kWideBox", produce_work.WIDE_BOX),
                        ("kNarrowBox", produce_work.NARROW_BOX), ("kMostColumns", produce_work.MOST_COLUMNS),
                        ("kWidestStep", produce_work.WIDEST_STEP), ("kWordTokens", produce_work.WORD_TOKENS)):
        assert _constant("produce/produce.cuh", name) == value, name
    assert _constant("produce/produce.cuh", "kGroupThreads") == 32 * produce_work.GROUP_WARPS
    assert _constant("produce/solve.cuh", "kNarrowest") == produce_work.NARROWEST
    assert _constant("common/plan/levels.h", "kRowBlockDigits") == produce_work.BLOCK_DIGITS


#: THE PERF CELL BY HAND: B 1, T 65,536, H_w 4, hidden 256 (4 stages a job), widths (256, 256), d_v 64, G 1 untied: 5 jobs
#: (2 write, 2 read, the values), 512 tiles x 4 heads = 2,048 CTAs; a write head's table 1,024 routing columns, the gain's and
#: 64 value rows of 512 bytes
CTAS, JOBS, STAGES, X = 2048, 5, 4, 65536 * 256 * 2
TABLE = (1024 + 1 + 64) * 512


def test_the_perf_cells_work_by_hand():
    work = produce_work.work({}, _cell(PERF_CELL))
    phases = {f"{p['role']}/{p['phase']}": p["work"] for p in work["phases"]}
    load = phases["loader/phase.load"]
    assert load["hbm"] == {"read": X + 4 * TABLE}
    #: every job's x tile from L2 but the first read; each job's rows a stage (write level 0's with the gain's row)
    assert load["l2"] == [{"pattern": "own", "bytes": 4 * JOBS * X - X},
                          {"pattern": "shared", "footprint": TABLE, "bytes": CTAS * (257 + 3 * 256 + 64) * 512 - 4 * TABLE}]
    #: a warpgroup a stage: 4 k16 slices of 4 64-column steps a level job, 4 of one the value job; 4 warps an instruction
    window = phases["math 0/phase.window"]
    assert window["tensor"] == [{"shape": "m64n64k16", "dtype": "bf16.f32", "count": CTAS * STAGES * (4 * 16 + 4) * 4}]
    assert window["shared"] == {"read": CTAS * 4 * JOBS * STAGES * 8 * 512}
    assert phases["math 1/phase.window"] == window
    #: rows 4 level-sides x 256 bytes, scales 4 x 4, two masked rows' words 2 x 256 / 8, the values 4 x 64 x 2, a token
    assert phases["math 0/phase.epilogue"]["hbm"]["write"] * 2 == 65536 * (4 * (4 * 256 + 4 * 4 + 2 * 256 // 8) + 4 * 64 * 2)
    #: the solve's issue from the stated pass count: the cap (16), held to solve.cuh; each level job's price at the 256-wide class a
    #: warp (entmax 1.5: 575 + 384 fixed and 792 a pass, softmax 531), 2 entmax and 2 softmax jobs, 4 warps a warpgroup, every CTA
    assert _constant("produce/solve.cuh", "kCap") == produce_work.SOLVE_PASSES
    entmax, softmax = 575 + 384 + 16 * 792, 531
    assert phases["math 0/phase.solve"] == {"issue": {"other": CTAS * 4 * (2 * entmax + 2 * softmax)}}
    assert phases["math 1/phase.solve"] == phases["math 0/phase.solve"]
    assert set(work["serial"]) == {"math 0/phase.solve", "math 1/phase.solve", "math 0/phase.epilogue", "math 1/phase.epilogue"}


def test_a_tied_and_a_grouped_routing_take_their_jobs_and_planes():
    tied = _cell(PERF_CELL, routing={"topology": [256, 256], "write": ["entmax1.5", "softmax"], "read": [["tied", "entmax1.5"]]})
    plan = produce_work.layout(tied)
    assert [job[0] for job in plan["jobs"]] == ["write", "write", "read", "value"]
    phases = {f"{p['role']}/{p['phase']}": p["work"] for p in produce_work.work({}, tied)["phases"]}
    #: the tied head's copy reads back write level 0's rows; its mask is the write side's, not written twice
    assert phases["math 0/phase.epilogue"]["l2"] == [{"pattern": "own", "bytes": 4 * 1024 * 16 * 64 * 16 / 2}]
    grouped = _cell(PERF_CELL, group=2, routing={"topology": [16, 64], "write": ["entmax2", "softmax"],
                                                  "read": [["softmax", "tied"], ["entmax1.5", "entmax2"]]})
    plan = produce_work.layout(grouped)
    assert [(kind, level, column, klass) for kind, level, column, klass in plan["jobs"]] == [
        ("write", 0, 0, 16), ("write", 1, 16, 64), ("read", 0, 80, 16), ("read", 0, 96, 16), ("read", 1, 112, 64),
        ("value", 0, 0, 64)]
    window = {f"{p['role']}/{p['phase']}": p["work"] for p in produce_work.work({}, grouped)["phases"]}["math 0/phase.window"]
    assert {t["shape"] for t in window["tensor"]} == {"m64n16k16", "m64n64k16"}


def test_the_solves_issue_follows_the_stated_passes_and_each_jobs_class():
    """A job's price scales by its class over the 256-wide one, a softmax job has no passes, a tied read entry no job."""
    grouped = _cell(PERF_CELL, group=2, routing={"topology": [16, 64], "write": ["entmax2", "softmax"],
                                                  "read": [["softmax", "tied"], ["entmax1.5", "entmax2"]]})
    plan = produce_work.layout(grouped)
    #: jobs: write entmax at class 16, write softmax at 64, read softmax at 16, read entmax at 16, read entmax at 64
    entmax = produce_work.ENTMAX_FIXED + produce_work.SOLVE_PASSES * produce_work.ENTMAX_PASS
    scaled = (entmax * 16 + produce_work.SOFTMAX_FIXED * 64 + produce_work.SOFTMAX_FIXED * 16 + entmax * 16 + entmax * 64) / 256
    assert produce_work.solve_issue(plan) == round(scaled * 4 * plan["B"] * -(-plan["tokens"] // 128) * plan["H_w"])


def test_a_cell_the_kernel_does_not_produce_is_refused_by_name():
    with pytest.raises(ValueError, match="bf16 layer cell"):
        produce_work.work({}, _cell("carry-alt-k4-256x256-T65536"))
    with pytest.raises(ValueError, match="entmax 3.0"):
        produce_work.work({}, _cell(PERF_CELL, routing={"topology": [256], "write": ["entmax3"], "read": [["softmax"]]}))
    with pytest.raises(ValueError, match="outside the producer's"):
        produce_work.work({}, _cell(PERF_CELL, routing={"topology": [512], "write": ["softmax"], "read": [["softmax"]]}))
    with pytest.raises(ValueError, match="ties a write level"):
        produce_work.work({}, _cell(PERF_CELL, routing={"topology": [256], "write": ["tied"], "read": [["softmax"]]}))


def test_its_floor_is_warplines_on_the_h100():
    root = dev_config.warpline_python()
    if root is None:
        pytest.fail("warpline is handed in by the graph (bazel test //tests:cpu)")
    if root not in sys.path:
        sys.path.insert(0, root)
    from warpline import facts as hardware
    from warpline import floor

    cell = _cell(PERF_CELL)
    result = floor.floor(floor.load_work(produce_work.work({}, cell)), hardware.rates_of("h100-80gb-hbm3"), cell,
                         perf_run.FLOOR_CLOCK_GHZ)
    assert result.ns > 0
    assert floor.metrics(result)
