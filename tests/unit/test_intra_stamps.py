# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""THE INTRA'S STAMPS (csrc/fsla/src/intra/intra_arm.cuh, intra_stamps.cuh; docs/specs/measurement/stamps.md): its warps
stamp each phase's begin, each region inside it (a trip, a consumer's level and value steps, the producer's writer
factors), each wait (the readers', a slot's full and empty barriers, a consumer's turn, its steps), each arrival and each
copy issued, by warpline's cursor in the stamped variant alone; its declared row holds a trip's stamps at the most levels and
chunks for every trip of the window beside the launch's edges, and a record names its warps' roles and phases as the work
function (measure/floors/intra_work.py) does, and its waits as barriers. No GPU: the source is read."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "measure" / "floors"))

import intra_work  # noqa: E402

SRC = ROOT / "csrc" / "fsla" / "src" / "intra"
PHASES = ("load", "trips", "adds")


def test_the_stamped_variant_alone_stamps_and_its_row_holds_the_edges_and_a_warps_phases():
    arm = (SRC / "intra_arm.cuh").read_text()
    kernel = (SRC / "intra_kernel.cuh").read_text()
    assert "inline constexpr std::uint32_t kStampCap = 4 + 2 + 2 + 1 + WINDOW / kTripTokens * kTripStamps;" in arm
    assert "cursor.stamp(warpline::id(warpline::kPhaseBegin, named));" in arm
    for kind in ("sites::kRegionBegin", "sites::kRegionEnd", "warpline::kWaitBegin", "warpline::kWaitEnd", "warpline::kArrive",
                 "warpline::kIssue"):
        assert f"cursor.stamp(warpline::id({kind}, " in arm, kind
    #: a named barrier's wait end is held behind the barrier, a clock read being unordered with it
    assert "warpline::after_wait();\n    wait_end(wait);" in arm
    switch = arm[arm.index("#if FSLA_STAMPED\n  auto stamps"):]
    assert switch.index("StampTrace<decltype(stamps)> tr{stamps};") < switch.index("#else") < switch.index("NoTrace tr;")
    tracer = kernel[kernel.index("struct NoTrace {"):kernel.index("};", kernel.index("struct NoTrace {"))]
    for hook in ("phase", "begin", "end", "wait_begin", "wait_end", "named_end", "arrive", "issue"):
        assert f"__device__ __forceinline__ void {hook}(int) {{}}" in tracer, hook
    for site in ("kSiteLoad", "kSiteTrips", "kSiteAdds"):
        assert f"tr.phase({site});" in kernel, site
    for region in ("kRegionTrip", "kRegionLevel", "kRegionValue", "kRegionFactors"):
        assert f"tr.begin({region});" in kernel and f"tr.end({region});" in kernel, region
    for wait in ("kWaitReaders", "kWaitFull", "kWaitEmpty", "kWaitSteps"):
        assert f"tr.wait_begin({wait});" in kernel and f"tr.wait_end({wait});" in kernel, wait
    assert "tr.wait_begin(my_turn);" in kernel and "tr.named_end(my_turn);" in kernel and "tr.arrive(other_turn);" in kernel
    assert "tr.arrive(kWaitEmpty);" in kernel
    assert "tr.issue(kCopyReaders);" in kernel and "tr.issue(kCopyPiece);" in kernel


def test_a_record_names_its_roles_and_phases():
    stamps = (SRC / "intra_stamps.cuh").read_text()
    for name in PHASES:
        assert f'rec.name(k{name.capitalize()}, "{name}");' in stamps, name
    sites = re.search(r"enum Site : std::uint32_t \{(.*?)\};", stamps, re.S).group(1)
    assert [s.split("=")[0].strip() for s in sites.split(",") if s.strip()] == [f"k{n.capitalize()}" for n in PHASES]
    assert '"consumer " + std::to_string(warp / kGroupWarps)' in stamps and 'return "producer";' in stamps
    for name in ("readers", "full", "empty", "turn0", "turn1", "steps", "trip", "level", "value", "factors"):
        assert f'"{name}"' in stamps, name
    assert 'rec.operation("readers_copy", kReadersCopy, "readers");' in stamps
    assert 'rec.operation("piece_copy", kPieceCopy, "full");' in stamps
    warps = "kConsumerWarps"
    for barrier, count in (("empty", warps), ("turn0", warps), ("turn1", warps), ("steps", "0")):
        assert f'rec.barrier("{barrier}", {count});' in stamps, barrier
    from fsla_devtools.cells import facts

    work = intra_work.work({}, json.loads(json.dumps(facts()["carry-alt-k4-256x256-T65536"])))
    assert [(p["role"], p["phase"]) for p in work["phases"]] == [("producer", "phase.load")] + [
        (f"consumer {c}", "phase.trips") for c in (0, 1)] + [(f"consumer {c}", "phase.adds") for c in (0, 1)]
