# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""THE DECODE STEP'S VISIT STAMPS (csrc/fsla/src/decode/decode.cu's `VisitStamps`, decode_stamps.cuh;
docs/specs/measurement/stamps.md): every warp stamps where a visit's prologue, walk and finish begin, at the sites the step's
tracer marks, and a record names its warps' role and those phases as the work function (measure/floors/decode_step_work.py)
does; inside them its CTA barriers' waits, the walk's copies and ring wait, its take reads and items, and two spans, each site
the kernel's and the record's alike. No GPU: the source is read."""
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
    assert 'if (kernel == "decode_step_kernel") fsla::decode::sites::declare(rec, warps);' in api
    assert 'if (kernel == "decode_step_kernel") return fsla::decode::sites::role_of(warp);' in api
    from fsla_devtools.cells import facts

    cell = json.loads(json.dumps(facts()["decode-alt-k4-256x256-carried-h4"]))
    work = decode_step_work.work({}, cell)
    assert [(p["role"], p["phase"]) for p in work["phases"]] == [("visit", f"phase.{name}") for name, _s, _p in PHASES]


#: the sites inside a visit's parts: the kernel's `Site` name, the record's, and what the record makes of it
INSIDE = (("Staged", "staged", "rendezvous"), ("Listed", "listed", "rendezvous"), ("Termed", "termed", "rendezvous"),
          ("Walked", "walked", "rendezvous"), ("Folded", "folded", "rendezvous"), ("Joined", "joined", "rendezvous"),
          ("Counted", "counted", "rendezvous"), ("Written", "written", "rendezvous"), ("Ticket", "ticket", "rendezvous"),
          ("Exit", "exit", "rendezvous"), ("Copy", "copy", "issue"), ("Ring", "ring", "wait"), ("Take", "take", "mark"),
          ("Taken", "taken", "mark"), ("Consumed", "consumed", "mark"), ("Geometry", "geometry", "span"),
          ("Fence", "fence", "span"))


def test_every_site_inside_a_visit_is_the_kernels_and_the_records():
    stamps = (SRC / "decode_stamps.cuh").read_text()
    sites = dict(re.findall(r"(k\w+) = (\d+)", re.search(r"enum Site : std::uint32_t \{(.*?)\};", stamps, re.S).group(1)))
    kernel = (SRC / "decode_kernel.cuh").read_text()
    own = dict(re.findall(r"(kSite\w+) = (\d+)", re.search(r"enum Site \{(.*?)\};", kernel, re.S).group(1)))
    step = (SRC / "decode.cu").read_text()
    assert len(own) == len(INSIDE) and len(sites) == len(INSIDE) + len(PHASES)
    for name, record, how in INSIDE:
        assert sites[f"k{name}"] == own[f"kSite{name}"], name
        assert f"static_cast<int>(decode::sites::k{name}) == kSite{name}" in step, name
        if how in ("rendezvous", "issue", "wait"):
            assert f'{{k{name}, "{record}"}}' in stamps or f'rec.name(k{name}, "{record}");' in stamps, name
        elif how == "mark":
            assert f'rec.name(warpline::id(kMark, k{name}), "{record}");' in stamps, name
        else:
            for edge, kind in (("begin", "kOpen"), ("end", "kClose")):
                assert f'rec.name(warpline::id({kind}, k{name}), "{record}.{edge}");' in stamps, name
    #: every CTA barrier is a rendezvous of the launch's warps, and the ring's wait learns the copies done
    assert "rec.rendezvous(name, static_cast<std::uint32_t>(warps));" in stamps
    assert 'rec.operation("copy", "ring");' in stamps
    #: a CTA barrier's wait ends after warpline's `after_wait` (a clock read after `bar.sync` does not wait for it)
    assert "warpline::after_wait();\n    at(warpline::kWaitEnd, site);" in step
    for name, _record, how in INSIDE:
        if how == "rendezvous":
            assert f"tracer.wait(kSite{name});" in kernel and f"tracer.met(kSite{name});" in kernel, name
