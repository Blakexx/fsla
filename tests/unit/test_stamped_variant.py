# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""THE STAMPED VARIANT (docs/specs/measurement/stamps.md): the library kernels' launch edges compiled in by
`--//:stamped` alone, the clock gate that holds the shipped build to no clock read but the clock instrument's and the
stamped variant to both clocks in each stamped kernel (`bazel/clock_gate.py`), and the perf-cell run's stamped half
(`tools/perf_run.py`): a stamped launch placed at the profiled launch of its function and ordinal, its twin the two
binaries' medians. No device: the gate reads listings written here, and perf_run's pure parts are called on names and
spans."""
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "bazel"))
import clock_gate  # noqa: E402
import kernels  # noqa: E402
import perf_run  # noqa: E402

DECODE = ("void fsla::decode::detail::decode_step_kernel<fsla::arch::BuildTag<fsla::arch::Build{(int)900}>, "
          "(int)32, (int)1, (bool)0, (int)1>(fsla::decode::DecodeParams)")
CLOCK = "fsla::clockdet::sm_clock_kernel(long long, unsigned long long *)"
OTHER = "void fsla::unstamped::detail::other_kernel<(int)4>(fsla::unstamped::Params)"


def listing(functions: dict[str, list[str]]) -> list[str]:
    """A `cuobjdump -sass` listing of one architecture: each function's header (a stand-in mangled name, `_Z<i>`), then its
    instruction lines."""
    out = ["\tarch = sm_90a"]
    for i, body in enumerate(functions.values()):
        out.append(f"\t\tFunction : _Z{i}")
        out += [f"        /*{16 * j:04x}*/                   {line} ;" for j, line in enumerate(body)]
    return out


def judged(functions: dict[str, list[str]], stamped: bool) -> list[str]:
    """The gate's refusals on `functions` (demangled name: instruction lines), each named by its demangled name."""
    found = clock_gate.reads(listing(functions))
    return clock_gate.verdict(found, {f"_Z{i}": name for i, name in enumerate(functions)}, stamped)


STAMPED_EDGES = ["CS2R R2, SR_CLOCKLO", "S2UR UR4, SR_GLOBALTIMERLO", "@P0 STG.E.64 desc[UR6][R4.64], R2"]


def test_the_shipped_build_reads_no_clock_but_the_clock_instruments():
    assert (
        judged({DECODE: ["IADD3 R1, R1, 0x1, RZ"], CLOCK: ["CS2R R2, SR_CLOCKLO", "S2R R4, SR_GLOBALTIMERLO"]}, stamped=False)
        == []
    )
    refused = judged({DECODE: STAMPED_EDGES, CLOCK: ["CS2R R2, SR_CLOCKLO"]}, stamped=False)
    assert len(refused) == 1 and "decode_step_kernel" in refused[0] and "the shipped build" in refused[0]
    assert "SR_CLOCKLO" in refused[0] and "SR_GLOBALTIMERLO" in refused[0]


def test_the_stamped_variant_reads_both_clocks_in_each_stamped_kernel_and_none_elsewhere(monkeypatch):
    #: the gate's verdict on two stamped kernels of its own: the library's list names none while no library kernel is built
    monkeypatch.setattr(clock_gate, "STAMPED_KERNELS", ("first_kernel", "last_kernel"))
    every = {f"void fsla::x::{k}<(int)1>(P)": STAMPED_EDGES for k in clock_gate.STAMPED_KERNELS}
    assert judged({**every, CLOCK: ["CS2R R2, SR_CLOCKLO"], OTHER: ["NOP"]}, stamped=True) == []
    #: a stamped kernel the switch did not reach: its edges are not compiled in
    half = dict(every, **{f"void fsla::x::{clock_gate.STAMPED_KERNELS[0]}<(int)1>(P)": ["CS2R R2, SR_CLOCKLO"]})
    refused = judged(half, stamped=True)
    assert len(refused) == 1 and "SR_GLOBALTIMERLO" in refused[0] and "not compiled in" in refused[0]
    #: a clock read outside the stamped kernels, and a stamped kernel the binary lacks
    refused = judged({**every, OTHER: ["CS2R R2, SR_CLOCKLO"]}, stamped=True)
    assert any("other_kernel" in r and "outside its stamped kernels" in r for r in refused)
    del every[f"void fsla::x::{clock_gate.STAMPED_KERNELS[-1]}<(int)1>(P)"]
    assert any(f"carries no {clock_gate.STAMPED_KERNELS[-1]}" in r for r in judged(every, stamped=True))


def test_each_stamped_kernel_is_a_kernel_of_the_source_that_stamps_its_edges():
    """The gate's list is the source's: each name is a kernel `tools/kernels.py` finds, defined in a unit that stamps
    its launch's edges with warpline's cursor (`mark` of `kLaunchBegin` and `kLaunchEnd`, behind `FSLA_STAMPED`),
    declares its row's capacity (`kStampCap`) and binds its rows before its launch (`stamp_rows::bind`)."""
    source = {k.name: k for k in kernels.kernels()}
    for name in clock_gate.STAMPED_KERNELS + clock_gate.CLOCK_KERNELS:
        assert name in source, name
    for name in clock_gate.STAMPED_KERNELS:
        text = (ROOT / source[name].path).read_text()
        assert "warpline::id(warpline::kLaunchBegin, 0)" in text and "warpline::id(warpline::kLaunchEnd, 0)" in text, name
        #: a capacity a template of the arm (the intra's, its window's trips) is bound as `kStampCap<...>`
        assert "stamp_rows::warp_cursor<kStampCap" in text and "constexpr std::uint32_t kStampCap" in text, name
    units = "".join(p.read_text() for p in kernels.units())
    bound = set(re.findall(r'stamp_rows::bind\(stream, "(\w+)"', units))
    assert bound == set(clock_gate.STAMPED_KERNELS)


def source_path(name: str) -> str:
    return {k.name: k for k in kernels.kernels()}[name].path


def test_a_stamped_launch_sizes_its_rows_from_its_kernels_declared_capacity():
    """A warp's row is warpline's head and the entries its kernel declares: the recorded call binds exactly its
    launches' rows, the head the one `common/stamp_rows.cuh` takes (`warpline::kHead`, 16 entries), and each launch line
    carries the cap its kernel declared."""
    assert perf_run.ROW_HEAD == 16
    #: `kernel first blocks warps cap`: 132 CTAs of 8 warps at cap 4, then one CTA of 4 warps at cap 36 (a kernel with regions)
    listed = [["carry_cta_kernel", "0", "132", "8", "4"], ["decode_step_kernel", str(132 * 8 * 20), "1", "4", "36"]]
    assert perf_run.entries_for(listed) == 132 * 8 * 20 + 4 * 52
    assert perf_run.entries_for([]) == 0
    header = (ROOT / "csrc" / "fsla" / "src" / "common" / "stamp_rows.cuh").read_text()
    assert "warpline::kHead + cap" in header and "blocks * warps * stride(cap)" in header


def _row(cap: int, marks: list[tuple[int, int]]) -> list[list[int]]:
    """One closed warp row as `stamp_rows` binds it: warpline's head (its first entry the count issued and the
    capacity), then each mark's two entries -- its stamp (`kind << 16`, a cycle word) and the timer's reading (`kTime`,
    the nanosecond low word) -- as int32 words, the rest zeroed."""
    entries = []
    for kind, ns in marks:
        entries += [[123, kind << 16], [ns - (1 << 32) if ns >= 1 << 31 else ns, perf_run.KIND_TIME << 16]]
    head = [[len(entries), cap]] + [[0, 0]] * (perf_run.ROW_HEAD - 1)
    return head + entries + [[0, 0]] * (cap - len(entries))


def test_a_calls_launches_fall_on_the_devices_one_timer():
    """STAMPS ACROSS LAUNCHES: a recorded call's launches placed on the device's nanosecond timer from their warps'
    launch edges -- a launch from its earliest begin to its latest end, the call from its first launch's begin -- across
    the timer's 32-bit wrap; a dependent launch's time under the one before it is its overlap (the intra on the SMs the
    carry leaves), and a launch with no edge is refused."""
    begin, end = perf_run.KIND_LAUNCH_BEGIN, perf_run.KIND_LAUNCH_END
    base = (1 << 32) - 1000  #: the timer's low word wraps during the call
    carry = [_row(4, [(begin, base + 10), (end, base + 5000)]), _row(4, [(begin, base), (end, base + 6000)])]
    intra = [_row(6, [(begin, (base + 4000) % (1 << 32)), (end, (base + 9000) % (1 << 32))])]
    rows = [entry for row in carry + intra for entry in row]
    launches = [["carry_cta_kernel", "0", "2", "1", "4"], ["intra_kernel", str(2 * (perf_run.ROW_HEAD + 4)), "1", "1", "6"]]
    assert perf_run.entries_for(launches) == len(rows)
    spans = perf_run.call_spans(rows, launches)
    assert spans["launches"] == [{"kernel": "carry_cta_kernel", "begin_ns": 0, "end_ns": 6000},
                                 {"kernel": "intra_kernel", "begin_ns": 4000, "end_ns": 9000}]
    assert spans["span_ns"] == 9000 and spans["overlap_ns"] == [2000]
    with pytest.raises(SystemExit, match="no launch edge"):
        perf_run.call_spans([[0, 0]] * len(rows), launches)


def test_the_switch_is_the_builds_flag_and_every_unit_compiles_with_it():
    build = (ROOT / "csrc" / "fsla" / "BUILD.bazel").read_text()
    assert '"//:stamped_build": ["FSLA_STAMPED=1"]' in build and '"//conditions:default": ["FSLA_STAMPED=0"]' in build
    header = (ROOT / "csrc" / "fsla" / "src" / "common" / "stamp_rows.cuh").read_text()
    #: the device half compiles to nothing in the shipped build: the row base and its binding sit under the build's
    #: define, and each kernel's stamps under its own, no run-time branch
    assert header.count("#if FSLA_STAMPED") == 2
    for name in clock_gate.STAMPED_KERNELS:
        assert "#if FSLA_STAMPED" in (ROOT / source_path(name)).read_text(), name


def test_a_stamped_launch_is_placed_at_the_profiled_launch_of_its_function_and_ordinal():
    profiled = [f"void fsla::carry::detail::carry_cta_kernel<(int){w}>(P)" for w in (16, 32)] + [OTHER, DECODE]
    stamped = perf_run.by_function(["carry_cta_kernel", "carry_cta_kernel", "decode_step_kernel"])
    assert stamped == [("carry_cta_kernel", 0), ("carry_cta_kernel", 1), ("decode_step_kernel", 0)]
    assert perf_run.placed(stamped, profiled) == [profiled[0], profiled[1], DECODE]
    with pytest.raises(SystemExit, match="not the profiled run's"):
        perf_run.placed([("carry_plan_kernel", 0)], profiled)


def test_a_twin_is_the_two_binaries_medians_of_one_launch():
    spans = [(DECODE, 10.0), (OTHER, 1.0), (DECODE, 30.0), (OTHER, 2.0), (DECODE, 20.0), (OTHER, 3.0)]
    assert perf_run.medians(spans, reps=3) == {"decode_step_kernel#0": 20.0, "other_kernel#0": 2.0}
    #: two launches of one function a call: each ordinal its own median
    assert perf_run.medians([(DECODE, 1.0), (DECODE, 5.0), (DECODE, 3.0), (DECODE, 7.0)], reps=2) == {
        "decode_step_kernel#0": 2.0, "decode_step_kernel#1": 6.0}
    with pytest.raises(SystemExit, match="not the same launches each call"):
        perf_run.medians([(DECODE, 1.0), (DECODE, 2.0), (DECODE, 3.0)], reps=2)
    plain, stamped = {"decode_step_kernel#0": 20.0}, {"decode_step_kernel#0": 21.0}
    assert perf_run.twins(plain, stamped, [("decode_step_kernel", 0)]) == [(20.0, 21.0)]
    with pytest.raises(SystemExit, match="not timed by the shipped build"):
        perf_run.twins({}, stamped, [("decode_step_kernel", 0)])


def test_the_resets_copies_and_fills_are_not_timed_launches():
    assert perf_run.is_kernel(DECODE) and not perf_run.is_kernel("Memcpy DtoD (Device -> Device)")
    assert not perf_run.is_kernel("Memset (Device)")
