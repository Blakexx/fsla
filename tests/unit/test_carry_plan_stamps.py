# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""THE PLANNING LAUNCH'S PHASE STAMPS (csrc/fsla/src/carry_plan/carry_plan_kernel.cuh, carry_plan_stamps.cuh;
docs/specs/measurement/stamps.md): the coarse set alone -- every warp marks each phase's start once by warpline's cursor (the
shipped build's cursor stamps nothing), no stamp inside a loop --, its declared row holds the search's six marks beside the
launch's edges, and a record names its CTAs' roles and phases as the work function (measure/floors/carry_plan_work.py)
does. No GPU: the source is read."""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "measure" / "floors"))

import carry_plan_work  # noqa: E402

SRC = ROOT / "csrc" / "fsla" / "src" / "carry_plan"
SEARCH = ("cell", "keys", "chunks", "entries", "boxes", "least")
WRITERS = ("stage", "wait", "write")


def test_every_phase_is_marked_once_through_the_one_cursor_and_the_shipped_cursor_stamps_nothing():
    kernel = (SRC / "carry_plan_kernel.cuh").read_text()
    for name in SEARCH + WRITERS:
        assert kernel.count(f"phase(stamps, sites::k{name.capitalize()});") == 1, name
    assert "stamps.mark(warpline::id(warpline::kPhaseBegin, site));" in kernel
    assert "stamps.stamp(" not in kernel, "the coarse set is marks: a phase's start and the launch's edges"
    switch = kernel[kernel.index("#if FSLA_STAMPED\nusing Stamps"):]
    assert switch.index("using Stamps = warpline::Cursor<kStampCap>;") < switch.index("#else") < switch.index(
        "using Stamps = Unstamped;") < switch.index("#endif")
    assert "struct Unstamped {\n  __device__ void mark(std::uint32_t) const {}\n};" in kernel


def test_the_declared_row_holds_the_launch_edges_and_the_searchs_phase_marks():
    kernel = (SRC / "carry_plan_kernel.cuh").read_text()
    stamps = (SRC / "carry_plan_stamps.cuh").read_text()
    assert "kStampCap = 4 + 2 * sites::kSearchPhases;" in kernel
    assert "kSearchPhases = kLeast - kCell + 1;" in stamps and len(SEARCH) > len(WRITERS)


def test_a_record_names_its_roles_and_phases_as_the_work_function_does():
    stamps = (SRC / "carry_plan_stamps.cuh").read_text()
    for name in SEARCH + WRITERS:
        assert f'rec.name(k{name.capitalize()}, "{name}");' in stamps, name
    sites = re.search(r"enum Site : std::uint32_t \{(.*?)\};", stamps, re.S).group(1)
    assert [s.split("=")[0].strip() for s in sites.split(",") if s.strip()] == [f"k{n.capitalize()}" for n in SEARCH + WRITERS]
    assert 'return cta == 0 ? "search" : "writers";' in stamps
    work = carry_plan_work.work({}, _cell())
    assert [(p["role"], p["phase"]) for c in work["classes"] for p in c["phases"]] == [
        ("search", f"phase.{n}") for n in SEARCH] + [("writers", f"phase.{n}") for n in ("stage", "write", "wait")]


def _cell() -> dict:
    import json

    from fsla_devtools.cells import facts

    return json.loads(json.dumps(facts()["carry-alt-k4-256x256-T65536"]))
