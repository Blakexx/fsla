# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""THE PRODUCER'S PHASE STAMPS (csrc/fsla/src/produce/produce.cu, produce_stamps.cuh; docs/specs/measurement/stamps.md): its
stamped variant stamps each phase's begin by warpline's cursor, its declared row holds them, and a record names its warps and
phases as the work function (measure/floors/produce_work.py) does. No GPU: the source is read."""
from __future__ import annotations

import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "measure" / "floors"))

import dev_config  # noqa: E402
import produce_work  # noqa: E402

sys.path.insert(0, str(ROOT))

from tests.unit.test_produce_plan_facts import _constant  # noqa: E402
from tests.unit.test_produce_work import stated  # noqa: E402

SRC = ROOT / "csrc" / "fsla" / "src" / "produce"


def test_the_stamped_kernel_stamps_each_phase_behind_the_switch():
    unit = (SRC / "produce_arm.cuh").read_text()
    stamped = unit[unit.index("#if FSLA_STAMPED"):]
    #: a stamp at each phase's begin, the loader's and a math warpgroup's three, through the cursor the launch's edges use
    for site, phase in (
        ("kSiteLoad", "kLoad"),
        ("kSiteWindow", "kWindow"),
        ("kSiteSolve", "kSolve"),
        ("kSiteEpilogue", "kEpilogue"),
    ):
        assert f"site == {site}" in stamped and f"sites::{phase}" in stamped, site
    assert "cursor.stamp(warpline::id(warpline::kPhaseBegin, named))" in stamped
    assert "StampTrace<decltype(stamps)> tr{stamps, " in stamped and "NoTrace tr;" in stamped
    #: the shipped build keeps the library's tracer: the stamp tracer and the cursor are under the switch alone
    assert unit.index("struct StampTrace") > unit.index("#if FSLA_STAMPED") and unit.index("struct StampTrace") < unit.index(
        "#endif"
    )
    assert unit.index("#else\n  NoTrace tr;") > unit.index("StampTrace<decltype(stamps)>")


def test_the_declared_row_holds_the_launch_edges_and_a_warps_stamps():
    unit = (SRC / "produce_arm.cuh").read_text()
    assert "kStampCap = 4 + 3 * kMaxJobs" in unit
    #: a math warp stamps window, solve and epilogue a job (a value job two): at most 3 a job, `kMaxJobs` jobs, beside the
    #: edges' 4
    cap = 4 + 3 * _constant("produce/produce.cuh", "kMaxJobs")
    assert cap >= 4 + 3 * 5


def test_a_record_names_its_warps_and_phases_as_the_work_function_does():
    stamps = (SRC / "produce_stamps.cuh").read_text()
    for name in ("load", "window", "solve", "epilogue"):
        assert f'rec.name(k{name.capitalize()}, "{name}")' in stamps
    root = dev_config.warpline_python()
    if root is None:
        pytest.fail("warpline is handed in by the graph (bazel test //tests:cpu)")
    if root not in sys.path:
        sys.path.insert(0, root)
    cell = json_cell()
    #: the phases are the passes' whatever they are: every warp's at one
    work = produce_work.composition(cell, stated(cell, 1))
    roles = {p["role"] for p in work["phases"]}
    assert roles == {"loader", "math 0", "math 1"}
    assert {p["phase"] for p in work["phases"]} == {"phase.load", "phase.window", "phase.solve", "phase.epilogue"}
    #: the roles of a CTA's 12 warps: two math warpgroups of 4, then the loader's
    assert _constant("produce/produce.cuh", "kGroupThreads") // 32 == int(re.search(r"kGroupWarps = (\d+)", stamps).group(1))
    assert "return \"math \" + std::to_string(warp / kGroupWarps)" in stamps and 'return "loader"' in stamps


def json_cell() -> dict:
    import json

    from fsla_devtools.cells import facts

    return json.loads(json.dumps(facts()["layer-alt-entmax1.5-256x256-T65536-h4"]))
