# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""THE INTRA'S PHASE STAMPS (csrc/fsla/src/intra/intra_arm.cuh, intra_stamps.cuh; docs/specs/measurement/stamps.md): its
warps stamp each phase's begin by warpline's cursor in the stamped variant alone, its declared row holds them beside the
launch's edges, and a record names its warps' roles and phases as the work function (measure/floors/intra_work.py) does.
No GPU: the source is read."""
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
    assert "kStampCap = 4 + 2;" in arm
    assert "cursor.stamp(warpline::id(warpline::kPhaseBegin, named));" in arm
    switch = arm[arm.index("#if FSLA_STAMPED\n  auto stamps"):]
    assert switch.index("StampTrace<decltype(stamps)> tr{stamps};") < switch.index("#else") < switch.index("NoTrace tr;")
    assert "struct NoTrace {\n  __device__ __forceinline__ void phase(int) {}\n};" in kernel
    for site in ("kSiteLoad", "kSiteTrips", "kSiteAdds"):
        assert f"tr.phase({site});" in kernel, site


def test_a_record_names_its_roles_and_phases():
    stamps = (SRC / "intra_stamps.cuh").read_text()
    for name in PHASES:
        assert f'rec.name(k{name.capitalize()}, "{name}");' in stamps, name
    sites = re.search(r"enum Site : std::uint32_t \{(.*?)\};", stamps, re.S).group(1)
    assert [s.split("=")[0].strip() for s in sites.split(",") if s.strip()] == [f"k{n.capitalize()}" for n in PHASES]
    assert '"consumer " + std::to_string(warp / kGroupWarps)' in stamps and 'return "producer";' in stamps
    from fsla_devtools.cells import facts

    work = intra_work.work({}, json.loads(json.dumps(facts()["carry-alt-k4-256x256-T65536"])))
    assert [(p["role"], p["phase"]) for p in work["phases"]] == [("producer", "phase.load")] + [
        (f"consumer {c}", "phase.trips") for c in (0, 1)] + [(f"consumer {c}", "phase.adds") for c in (0, 1)]
