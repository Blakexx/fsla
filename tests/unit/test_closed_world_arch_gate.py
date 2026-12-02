# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""THE CLOSED-WORLD RUNTIME ARCH REFUSAL, checked where it can be checked.

The closed-world rule R4 forbids *a launch on a device whose arch was never measured*.
Unlike the build-time rules it cannot be enforced at build time, because the device is
not present then; it is enforced in C++ by a pair of clauses, and this file gates that
the pair is intact.

**THE PAIR.** The compile-time half is ``csrc/fsla/src/common/arch_caps.cuh``'s
``static_assert(tabulated(kArch))``, which fixes the capability row every plan's sizes are
DERIVED from (its shared memory, its registers). The runtime half is
``check_arch_table()``, which refuses -- on the first launch, per device -- an
architecture the table has no row for, or a row the driver disagrees with. Neither half
can substitute for the other: a derivation is only as good as the facts it was closed
over, and only a fact read off the DEVICE can establish that this is the device they
were read for.

**THE RUNTIME HALF HAS NO DEFINITION ON THIS LINE, AND THIS FILE IS RED FOR THAT ONE
REASON.** Its single definition lived in the stats pass's dispatch translation unit,
which the clean slate cleared (card ``development/queue/C_CLEAN_SLATE.md``); the
surviving families -- the liveness pass, decode, intra, entmax -- kept their entries and
lost the clause. The gate is stated here over EVERY declared entry surface rather than
over one family's, because the property is per entry and the next entry added must
inherit it. Making it green is a csrc change to the surviving families, and the day it
passes is the day the refusal is back.

**WHY THIS SHAPE OF TEST.** The refusal's subject is an architecture this machine is
not, so the refusal itself cannot be provoked on real hardware: an untabulated device is
exactly the thing that is unavailable. What CAN be checked is the plumbing -- that the
clause exists, that no entry which launches can be reached without it, and that on the
device that IS here the check passes and a launch follows.
"""
from __future__ import annotations

import pathlib
import re

import pytest
import torch

from hardware import registry

REPO = pathlib.Path(__file__).resolve().parents[2]
SRC = REPO / "csrc" / "fsla" / "src"
ARCH_CAPS = SRC / "common" / "arch_caps.cuh"

#: THE ENTRY LIST IS THE REGISTRATION TRANSLATION UNIT'S OWN. Every operator the extension
#: offers is an ``m.impl`` here and nowhere else, so a family cannot join the library
#: without appearing in this scan -- which a per-header glob could not promise, since a
#: family may declare its entries in its kernel header rather than in an ``*_api.cuh``.
REGISTRATION_TU = REPO / "csrc" / "fsla" / "fsla_api.cpp"

#: The device translation units an entry's definition may live in.
DEVICE_TUS = tuple(sorted(SRC.glob("*/*.cu")))

#: THE ENTRIES THAT ISSUE NO LAUNCH OF THEIR OWN, each with the reason it issues none.
#: Named rather than pattern-matched: "it looked like a query" is how an entry that
#: does launch acquires an exemption.
_LAUNCHLESS = {
    "intra_footprint": "a host derivation over the widths; no device work",
    "fsla_carry_arms": "reads the built arm set out of compile-time constants",
    "fsla_decode_arms": "reads the built arm set out of compile-time constants",
    "fsla_carry_plan_arms": "reads the built arm set out of compile-time constants",
    "fsla_produce_arms": "reads the built arm set out of compile-time constants",
    "fsla_intra_arms": "reads the built arm set out of compile-time constants",
    "fsla_readout_arms": "reads the built arm set out of compile-time constants",
    "carry_plan_bytes": "a host derivation over the call's shape and the device's card (the planning launch's workspace "
    "layout); it launches nothing",
    "fsla_decode_launch": "a host derivation over a descriptor, which was made against the contract (the device's read); no "
    "device work",
    "fsla_descriptor": "reads the device's facts once and checks them against a kernel's contract "
    "(common/plan/environment.cu); no device work",
    "fsla_owed_kernels": "reads the device's facts once and names the kernels an owed call waits on "
    "(common/plan/environment.cu); no device work",
    "fsla_call_facts": "names a kernel's call facts; no device work",
    "fsla_segment_plan": "a host derivation over a call's length, batch and write heads, a policy's maxima and the device's "
    "window (common/plan/segments.h); no device work",
    "fsla_step_bytes": "a host derivation over a step's shape and the device's window (common/plan/segments.h); "
    "no device work",
    "fsla_step_policy": "a host derivation over a step's shape, a byte limit and the device's window "
    "(common/plan/segments.h); no device work",
    "carry_build_stamp": "returns a compiled-in stamp",
    "intra_build_stamp": "returns a compiled-in stamp",
    "fsla_decode_build_stamp": "returns a compiled-in stamp",
    "csrc_build_stamp": "returns a compiled-in stamp",
    "fsla_trace_bind": "binds the stamped variant's rows to the trace (common/stamp_rows.cuh); the stamped variant's, no "
    "kernel is launched",
    "fsla_trace_launches": "lists the launches the stamped variant recorded (common/stamp_rows.cuh); no device work",
    "fsla_trace_write": "writes a launch's rows, held on the host, into the run's record (common/stamp_rows.cuh); no device "
    "work",
    "fsla_trace_hold": "a held call's first pass: rows bound, none launched (common/stamp_rows.cuh); no device work",
    "fsla_trace_play": "a held call's second pass: each launch on its rows (common/stamp_rows.cuh); no device work",
    "fsla_trace_done": "checks a held call's second pass made every launch (common/stamp_rows.cuh); no device work",
    "l2_fetch_grain": "reads a device's L2 fetch grain, a driver limit (common/l2_grain.cu); no device work",
    "set_l2_fetch_grain": "sets a device's L2 fetch grain, a driver limit (common/l2_grain.cu); no device work",
    "device_card": "admits the device's card (the closed-world checks, common/select.cu) and reads it; no device work",
}


def _registered_entries() -> list[tuple[str, str]]:
    """``(operator name, C++ function)`` for every ``m.impl``, in registration order. An operator's implementation is
    always a named function (``TORCH_BOX(&fn)``), in a device translation unit or in this one."""
    text = REGISTRATION_TU.read_text()
    return [(m.group(1), m.group(2)) for m in re.finditer(r'm\.impl\(\s*"(\w+)"\s*,\s*TORCH_BOX\(&([\w:]+)\)\)', text)]


ENTRIES = [(name, fn.rsplit("::", 1)[-1]) for name, fn in _registered_entries() if name not in _LAUNCHLESS]


def test_the_entry_surfaces_are_declared_where_this_gate_looks():
    """The scan has something to scan: an entry list that came back empty would
    otherwise make this whole file vacuously green."""
    assert _registered_entries(), f"no m.impl entries found in {REGISTRATION_TU}"
    assert ENTRIES, "every declared entry is exempt; the gate would be vacuous"


def test_the_compile_time_half_is_a_table_and_a_static_assert():
    """``tabulated()`` gates the compiling target, and nothing softens it."""
    text = ARCH_CAPS.read_text()
    assert "constexpr bool tabulated(int cc)" in registry.arch_header(registry.architectures())
    assert '#include "common/hardware.cuh"' in text
    assert re.search(r"static_assert\(\s*tabulated\(kArch\)", text), (
        "arch_caps.cuh no longer fails the BUILD on an untabulated compile target; "
        "that is half of the closed-world arch rule and it is not optional")


def _check_arch_table_definitions() -> list[pathlib.Path]:
    return [tu for tu in DEVICE_TUS if "void check_arch_table() {" in tu.read_text()]


def test_the_runtime_half_refuses_a_device_the_contract_does_not_hold():
    """``check_arch_table()`` admits the device's card, and the admission (``common/select.cu``'s ``admit``) takes the
    planner's read of the device (``common/plan/environment.cu``: the driver's own numbers, checked against the contract) and
    the builds the binary carries."""
    defs = _check_arch_table_definitions()
    assert len(defs) == 1, (
        f"check_arch_table has {len(defs)} definitions "
        f"({[str(p.relative_to(REPO)) for p in defs]}); it needs exactly one -- a second "
        f"copy is a second thing that can drift from the capability table it checks, and "
        f"none at all is the runtime half of the closed-world arch rule missing")
    assert "void check_arch_table() { (void)current_card(); }" in defs[0].read_text(), (
        "the runtime half is the card's admission, one definition of it")
    text = (REPO / "csrc" / "fsla" / "src" / "common" / "select.cu").read_text()
    body = text[text.index("Card admit(int device) {"):]
    body = body[:body.index("\n}\n") + 3]
    assert "carried(build)" in body, "the admission refuses a device whose build the binary does not carry"
    assert "plan::device_facts(device)" in body, (
        "the admission takes the planner's read of the device, the one place a hardware fact is asked for"
    )
    environment = (SRC / "common" / "plan" / "environment.cu").read_text()
    read = environment[environment.index("DeviceFacts read_device(int device) {"):]
    read = read[:read.index("\n}\n") + 3]
    assert "cudaGetDeviceProperties" in read and "cudaDeviceGetAttribute" in read, (
        "the check must read the DEVICE; a path or a hash cannot establish which "
        "device a compiled derivation was derived for")
    settle = environment[environment.index("typename K::Descriptor settle_device(const DeviceFacts& facts) {"):]
    settle = settle[:settle.index("\n}\n") + 3]
    assert "device_descriptor<K>(" in settle and "STD_TORCH_CHECK(planned.ok()" in settle, (
        "the read is checked against a kernel's contract and a device outside it is refused, by name")
    assert "settle_device<decode::Kernel>(facts)" in read and "settle_device<prefill::Kernel>(facts)" in read, (
        "the one read of a device is refused unless every kernel's contract holds it")


@pytest.mark.parametrize(("name", "entry"), ENTRIES, ids=[n for n, _ in ENTRIES])
def test_every_launching_entry_passes_the_gate_first(name: str, entry: str):
    """No entry that reaches a kernel can be called without the refusal running.

    There is no single launcher to hang the check on -- the families' entries are
    independent -- so the property is per entry, and this is what keeps the next one
    from being added without it.
    """
    match = None
    for path in (*DEVICE_TUS, REGISTRATION_TU):
        #: a definition at namespace scope: its line starts at the margin, so an indented call of the same name is no match
        match = re.search(rf"^[\w:<>,&*][\w:<>,\s&*]*?\b{entry}\(.*?\)\s*\{{\n(.*?)\n^\}}",
                          path.read_text(), re.M | re.S)
        if match:
            break
    assert match, (
        f"cannot find the definition of {entry}; it is registered as an operator, so it is "
        f"a named function in a device translation unit or in {REGISTRATION_TU.name}")
    first = next(line.strip() for line in match.group(1).splitlines() if line.strip())
    assert first == "check_arch_table();", (
        f"{name} launches, so the closed-world arch refusal must be its "
        f"FIRST statement; found {first!r}")


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="the live half needs the device")
def test_this_device_is_tabulated_and_the_gate_admits_it():
    """The positive direction: the check ran, said yes, and a launch followed.

    A gate that only ever refuses is indistinguishable from a gate that is never
    reached, so the admitted case is asserted too -- and asserted through a real entry,
    because the entry is where the call site is. The producer's one launch is that entry.
    """
    from fsla import Routing
    from fsla.ops.produce import ProducerWeights, produce_prefill
    from fsla.routing.types import softmax
    #: refuses by name where no device part of the registry states this device's architecture: the part is then the one to add
    registry.device_arch(*torch.cuda.get_device_capability())
    L, width = 32, 16
    routing = Routing(topology=(width,), write=(softmax(),), read=((softmax(),),), gain=False)
    #: `route_W`'s columns a write head are the routing's own (every level's write and read slots, then the gain's)
    weights = ProducerWeights(
        route_W=torch.randn(1, routing.columns(), 16, device="cuda", dtype=torch.bfloat16),
        route_bias=None,
        gain_bias=torch.zeros(1, 0, device="cuda"), v_W=torch.zeros(64, 16, device="cuda", dtype=torch.bfloat16))
    routes, _values, _masks, _density = produce_prefill(
        torch.randn(1, L, 16, device="cuda", dtype=torch.bfloat16), routing, weights
    )
    torch.cuda.synchronize()
    read_levels, _write_levels = routes.dequantized()
    #: the stored rows are quantized to unit-max bytes: a softmax row's sum is one within the format's own error
    assert torch.allclose(read_levels[0].float().sum(-1), torch.ones(1, L, 1, device="cuda"), rtol=5e-2)
