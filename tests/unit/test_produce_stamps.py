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
    assert "at(warpline::kPhaseBegin, named);" in stamped and "cursor.stamp(warpline::id(kind, site));" in stamped
    assert "StampTrace<decltype(stamps)> tr{stamps, " in stamped and "NoTrace tr;" in stamped
    #: the shipped build keeps the library's tracer: the stamp tracer and the cursor are under the switch alone
    assert unit.index("struct StampTrace") > unit.index("#if FSLA_STAMPED") and unit.index("struct StampTrace") < unit.index(
        "#endif"
    )
    assert unit.index("#else\n  NoTrace tr;") > unit.index("StampTrace<decltype(stamps)>")


def test_the_declared_row_holds_the_launch_edges_and_a_warps_stamps():
    unit = (SRC / "produce_arm.cuh").read_text()
    stamps = (SRC / "produce_stamps.cuh").read_text()
    assert "kStampCap = 8 + 8 * sites::kRowStages" in unit
    #: the edges' 4 and the two rendezvous' waits' 4, then a stage's 8 at most: a job's phases (window, solve, epilogue) and
    #: its bias row's wait (5) with its stages' wait and release each (3), a job at least one stage
    stages = int(re.search(r"kRowStages = (\d+)[,;]", stamps).group(1))
    cell = json_cell()
    jobs = len(produce_work.layout(cell)["jobs"])
    steps = -(-produce_work.layout(cell)["hidden"] // produce_work.K_STEP)
    #: the perf cell's math warp, with room
    assert 8 + 5 * jobs + 3 * jobs * steps <= 8 + 8 * stages and jobs * steps <= stages
    #: a launch's rows fit the scratch rows a stamped task binds before it knows its launches (tools/perf_run.py's `ROWS`)
    plan = produce_work.layout(cell)
    ctas = plan["B"] * -(-plan["tokens"] // produce_work.TILE_TOKENS) * plan["H_w"]
    warps = _constant("produce/produce.cuh", "kThreads") // 32
    assert ctas * warps * (16 + 8 + 8 * stages) <= 1 << 24


def test_the_stamped_kernel_stamps_its_waits_and_arrivals():
    """Every wait a warp makes (a stage's FULL and EMPTY, the CTA's two rendezvous, a bias row's) is bracketed by the tracer,
    each arrival (a math warp's release, the loader's copies) stamped; the shipped tracer's hooks are empty."""
    kernel = (SRC / "produce.cuh").read_text()
    waits = ("ops::mbar_wait(empty + 8 * slot", "ops::mbar_wait(full + 8 * slot",
             "ops::rendezvous_group(1 + group, kGroupThreads);")
    for wait in waits:
        at = kernel.index(wait)
        before, after = kernel[:at].rsplit("\n", 2)[-2], kernel[at:].split("\n", 2)[1]
        assert "tr.wait_begin(" in before and "tr.wait_end(" in after, wait
    for rendezvous in ("kStartId", "kExitId"):
        assert f"tr.wait_begin({rendezvous});\n  __syncthreads();\n  tr.wait_end({rendezvous});" in kernel
    assert "tr.arrive(slot);\n      ops::mbar_expect_bytes" in kernel
    assert "tr.arrive(static_cast<int>(kEmptyId + i % STAGES));\n  ops::mbar_arrive(empty" in kernel
    #: the window holds the cursor in registers, the solve and the epilogue park it
    end = kernel.index("if (s.none) return;\n    if (job.kind == kValueJob)")
    window = kernel[kernel.index("tr.phase(kSiteWindow);") - 20:end]
    order = [window.index(x) for x in ("tr.resume();", "tr.phase(kSiteWindow);", "project<", "tr.park();")]
    assert order == sorted(order)
    unit = (SRC / "produce_arm.cuh").read_text()
    stamped = unit[unit.index("#if FSLA_STAMPED"):unit.index("#endif")]
    for kind in ("kWaitBegin", "kWaitEnd", "kIssue", "kArrive"):
        assert f"warpline::{kind}" in stamped, kind
    assert "if (bar >= kStartId) warpline::after_wait();" in stamped
    #: the record's barriers: a stage's EMPTY released by the math warps, its FULL by its copies, a rendezvous by its waiters
    stamps = (SRC / "produce_stamps.cuh").read_text()
    assert "rec.barrier(empty, kGroupWarps * kMathGroups);" in stamps
    assert 'rec.operation("copy" + std::to_string(s), kCopies + s, full);' in stamps
    for name in ("start", "exit"):
        assert f'rec.rendezvous("{name}", kWarps, kSkew);' in stamps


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
