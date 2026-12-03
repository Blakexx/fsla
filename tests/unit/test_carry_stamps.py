# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""THE CARRY'S STAMPS (csrc/fsla/src/carry/carry_kernel.cuh, carry_arm.cuh, carry_stamps.cuh and the roles' headers;
docs/specs/measurement/stamps.md, docs/specs/kernels/carry.md#the-stamps): every warp stamps its role's phase by warpline's
cursor after the plan is read, parks the cursor in the tables' slack across its role's body (the shipped build's cursor
stamps and parks nothing) and stamps its regions and waits inside it through its probe, each group the cursor taken back
and parked again; its declared row holds them; a record names its warps' roles and phases as the work function
(measure/floors/carry_work.py) does, and its regions and barriers by the sites. No GPU: the source is read."""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "measure" / "floors"))

import carry_work  # noqa: E402

SRC = ROOT / "csrc" / "fsla" / "src" / "carry"
ROLES = (("fold", "kFold"), ("read", "kRead"), ("supply", "kSupply"))


def test_every_role_stamps_its_phase_then_parks_the_cursor_across_its_body_and_resumes_it():
    kernel = (SRC / "carry_kernel.cuh").read_text()
    body = kernel[kernel.index("auto body = [&]"):kernel.index("ce::roles<Split>(a, who, body);")]
    assert "phase(stamps, role < kFolds ? sites::kFold : role == kReadRole ? sites::kRead : sites::kSupply);" in body
    order = [body.index(x) for x in ("phase(stamps", "stamps.park(slot)", "fold_role<", "stamps.resume(slot)")]
    assert order == sorted(order)
    assert "stamps.stamp(warpline::id(warpline::kPhaseBegin, site));" in kernel


def test_the_shipped_cursor_stamps_and_parks_nothing_and_the_slots_are_the_stamped_tables_alone():
    arm = (SRC / "carry_arm.cuh").read_text()
    switch = arm[arm.index("#if FSLA_STAMPED\nusing Stamps"):]
    order = [switch.index(x) for x in ("using Stamps = warpline::Cursor<kStampCap>;", "#else", "using Stamps = Unstamped;")]
    assert order == sorted(order)
    kernel = (SRC / "carry_kernel.cuh").read_text()
    unstamped = kernel[kernel.index("struct Unstamped"):kernel.index("//: A PHASE'S BEGINNING")]
    for member in ("void stamp(std::uint32_t) const {}", "void park(Parked*) const {}", "void resume(const Parked*) const {}"):
        assert member in unstamped, member
    #: the shipped build compiles no probe call: a call that does nothing still moves ptxas's allocation
    stamps = (SRC / "carry_stamps.cuh").read_text()
    gate = stamps[stamps.index("#if FSLA_STAMPED\n#define FSLA_CARRY_STAMP"):]
    assert gate.index("#define FSLA_CARRY_STAMP(...) __VA_ARGS__") < gate.index("#else") < gate.index(
        "#define FSLA_CARRY_STAMP(...) static_cast<void>(0)")
    form = (SRC / "carry_form.cuh").read_text()
    tables = form[form.index("struct Tables"):form.index("struct Ring;")]
    assert tables.index("#if FSLA_STAMPED") < tables.index("StampSlot stamp_slots[kCtaWarps];") < tables.index("#endif")
    #: the slots sit in the tile's slack: the stamped tables are the shipped tables' size, so the rings are as deep
    assert "sizeof(Tables<F>) == (offsetof(Tables<F>, stamp_slots) + kAlign - 1) / kAlign * kAlign" in form
    assert "static_assert(kStampSlotsFit<F>" in kernel
    #: warpline's parked cursor is the slot's 16 bytes at a 16-byte boundary (held where the slot is cast)
    assert "sizeof(typename S::Parked) == sizeof(StampSlot)" in kernel


def test_the_launch_edges_are_the_kernels_and_its_row_holds_them_and_the_phase_stamp():
    arm = (SRC / "carry_arm.cuh").read_text()
    cursor = "Stamps stamps = stamp_rows::warp_cursor<kStampCap>(blockIdx, gridDim, blockDim, threadIdx);"
    assert cursor in arm and "stamps.close();" in arm
    assert "kStampCap = sites::kStampCap;" in arm and "kStampCap = 1024;" in (SRC / "carry_stamps.cuh").read_text()
    assert 'if (!stamp_rows::bind(stream, "carry_cta_kernel", grid, entry::kThreads, detail::kStampCap))' in arm


def test_a_record_names_its_roles_and_phases_as_the_work_function_does():
    stamps = (SRC / "carry_stamps.cuh").read_text()
    for name, site in ROLES:
        assert f'rec.name({site}, "{name}");' in stamps, name
    assert _sites(stamps)[:3] == [site for _, site in ROLES]
    for role in ("fold", "readout", "supply"):
        assert f'"{role}"' in stamps, role
    work = carry_work.work({}, _cell())
    phases = [(p["role"], p["phase"]) for p in work["phases"]]
    assert phases == [("fold", "phase.fold"), ("readout", "phase.read"), ("supply", "phase.supply")]
    #: the roles of a CTA's 16 warps: two fold warpgroups of 4, the readout's, the supply's
    entry = (SRC / "carry_entry.cuh").read_text()
    assert int(re.search(r"kGroup = (\d+);", entry).group(1)) // 32 == int(re.search(r"kGroupWarps = (\d+)", stamps).group(1))
    groups = int(re.search(r"kThreads = (\d) \* kGroup;", entry).group(1))
    assert groups == int(re.search(r"kFoldGroups = (\d+)", stamps).group(1)) + 2


def _sites(stamps: str) -> list[str]:
    """The sites of carry_stamps.cuh's `Site`, in order."""
    body = re.search(r"enum Site : std::uint32_t \{(.*?)\};", stamps, re.S).group(1)
    body = "\n".join(line.split("//")[0] for line in body.splitlines())
    return [s.split("=")[0].strip() for s in body.split(",") if s.strip()]


def test_inside_its_phase_each_role_stamps_its_waits_and_regions_through_its_probe():
    """Every wait a role's body stamps has its end, a named barrier's after the fence that orders the clock read with it;
    every region it begins it ends; each site is named in the record, a ring's barriers a ring each; a group of stamps
    resumes the cursor, stamps where the row holds a group and the launch's end, and parks it."""
    stamps = (SRC / "carry_stamps.cuh").read_text()
    roles = {name: (SRC / f"carry_{name}.cuh").read_text() for name in ("fold", "read", "supply")}
    for name, text in roles.items():
        assert text.count("probe.at(") == len(re.findall(r"FSLA_CARRY_STAMP\(\s*probe\.at\(", text)) > 0, name
        assert text.count("sites::wait_begin(") == text.count("sites::wait_end(") > 0, name
        assert text.count("ops::mbar_wait(") <= text.count("sites::wait_begin(") * 2, name
        for site in re.findall(r"sites::begin\(sites::(k\w+)\)", text):
            assert f"sites::end(sites::{site})" in text, (name, site)
    for name in ("fold", "read"):
        named = roles[name].count("ops::rendezvous_group(kImage")
        assert named == len(re.findall(r"FSLA_CARRY_STAMP\(\s*probe\.after_barrier\(\)\);", roles[name])) == 1, name
    probe = stamps[stamps.index("struct Probe {"):stamps.index("#define FSLA_CARRY_STAMP")]
    steps = ("cursor.resume(parked);", "if (on && cursor.n + kRoom <= kStampCap)", "cursor.park(parked);")
    order = [probe.index(x) for x in steps]
    assert order == sorted(order)
    #: the detail of the call's middle windows alone, each role's window switched at its head
    assert "inline constexpr int kDetailWindows = 8;" in stamps
    for name, text in roles.items():
        assert "FSLA_CARRY_STAMP(probe.window(w, a.windows));" in text, name
    names = re.findall(r'\{(k\w+), "(\w+)"\}', stamps)
    regions = {site for site, _ in names}
    assert regions == {"kPrologue", "kSetup", "kEntry", "kExit", "kPublish", "kSlot", "kAdds", "kClose"}
    barriers = {"kImageReady", "kImageRead", "kFull", "kEmpty", "kCopies"}
    assert set(_sites(stamps)) == {site for _, site in ROLES} | regions | barriers
    for barrier in ("image_ready", "image_read"):
        assert f'rec.barrier("{barrier}", kImageWarps);' in stamps, barrier
    for ring in ("full", "empty", "copies"):
        assert f'rec.name(k{ring.capitalize()} + r, "{ring}." + ring);' in stamps, ring


def _cell() -> dict:
    import json

    from fsla_devtools.cells import facts

    return json.loads(json.dumps(facts()["carry-alt-k4-256x256-T65536"]))
