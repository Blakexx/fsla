# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""THE DECODE STEP'S VISIT STAMPS (csrc/fsla/src/decode/decode.cu's `VisitStamps`, decode_stamps.cuh;
docs/specs/measurement/stamps.md): every warp stamps where a visit's prologue, walk and finish begin, at the sites the step's
tracer marks, and a record names its warps' role and those phases as the work function (measure/floors/decode_step_work.py)
does. No GPU: the source is read."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "measure" / "floors"))

import decode_step_work  # noqa: E402

SRC = ROOT / "csrc" / "fsla" / "src" / "decode"
PHASES = (("prologue", "kPrologue", "kPhaseStage"), ("walk", "kWalk", "kPhaseWalk"), ("finish", "kFinish", "kPhaseFold"))


def test_a_record_names_its_roles_and_phases_as_the_work_function_does():
    stamps = (SRC / "decode_stamps.cuh").read_text()
    for name, site, _phase in PHASES:
        assert f'rec.name({site}, "{name}");' in stamps, name
    assert 'inline std::string role_of(std::int64_t /*warp*/) { return "visit"; }' in stamps
    sites = dict(re.findall(r"(k\w+) = (\d+)", re.search(r"enum Site : std::uint32_t \{(.*?)\};", stamps, re.S).group(1)))
    kernel = (SRC / "decode_kernel.cuh").read_text()
    phases = dict(re.findall(r"(kPhase\w+) = (\d+)", re.search(r"enum Phase \{(.*?)\};", kernel, re.S).group(1)))
    for _name, site, phase in PHASES:
        assert sites[site] == phases[phase], site
    step = (SRC / "decode.cu").read_text()
    #: the tracer stamps exactly these sites, held to the names by a static_assert
    assert "if (part == kPhaseStage || part == kPhaseWalk || part == kPhaseFold)" in step
    assert "static_assert(static_cast<int>(decode::sites::kPrologue) == kPhaseStage" in step
    api = (ROOT / "csrc" / "fsla" / "fsla_api.cpp").read_text()
    assert 'if (kernel == "decode_step_kernel") fsla::decode::sites::declare(rec);' in api
    assert 'if (kernel == "decode_step_kernel") return fsla::decode::sites::role_of(warp);' in api
    from fsla_devtools.cells import facts

    cell = json.loads(json.dumps(facts()["decode-alt-k4-256x256-carried-h4"]))
    work = decode_step_work.work({}, cell)
    assert [(p["role"], p["phase"]) for p in work["phases"]] == [("visit", f"phase.{name}") for name, _s, _p in PHASES]
