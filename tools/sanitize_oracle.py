#!/usr/bin/env python3
# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""The compute-sanitizer NAMED gate on one oracle cell a family (the carry's whole call, the planning launch, the decode step,
the producer's launch).

`docs/guides/testing.md`'s "sanitizer lane" section records the shape (a SCHEDULED lane
over a named subset, never a PR gate -- the tools cost one to two orders of
magnitude -- `--error-exitcode=1`, a committed skip-list whose entries carry a
reason) and its one measurement so far: memcheck/initcheck/synccheck/racecheck all
clean on the TILED consumer's two registered probes. It also states the gap this
script closes: "no such measurement exists for the chunk arm yet."

This is that measurement, promoted from an ad-hoc invocation (recorded once, by
hand, in FINDINGS `## PROBE-K35` under "memcheck on paging") to a script anyone
can run and CI can schedule: `racecheck`/`synccheck`/`initcheck` (memcheck already
ran, ad hoc, on paging -- K39 card) against ONE named oracle cell per family
(the carry's whole call, the planning launch, the decode step, the producer's launch), each run as its own
`compute-sanitizer`-wrapped pytest process so a hang or an error in one tool
cannot block another, its worker holding the card's GPU lock (shared).

Usage -- the lane is the build graph's, which passes `--sanitizer`, the toolkit's own compute-sanitizer by its path:
    bazel test //tests:sanitizer [--test_arg=--tool --test_arg=TOOL ...] [--test_arg=--family --test_arg=FAMILY ...]
        [--test_arg=--timeout --test_arg=SECONDS]

It takes no lock: the lane is a test action, and its worker holds the card's
GPU lock (shared: correctness work) and the machine's quiet lock for it
(fsla-devtools' README.md#the-one-worker).

Exit code is 0 iff every (family, tool) pair is CLEAN or DECLARED. DECLARED is
the one adjudicated exception, not a skip: the pair still runs and its whole
report is still read, and it passes only if EVERY record in it is the one
declared idiom (see `ASSERTED`). A per-pair timeout (default
600s) turns a hang into a NAMED failure rather than a stuck lane holding the GPU
lock forever ("a hang here blocks the whole lock queue for
every other agent").
"""
from __future__ import annotations

import argparse
import os
import re
import signal
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import toolchains

ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Family:
    """One family's sanitizer row: the cell, the kernel it launches, and whether that
    kernel is built on this line at all."""

    test: str
    kernel: str
    present: bool


#: one cell per family, chosen for being ALREADY a named, gated test -- this script
#: adds no new cell, it reruns an existing one under the sanitizer. `-k` narrows to
#: exactly one parametrization so each (family, tool) pair is one launch, not a
#: whole file's worth serialized under the heaviest instrumentation this repo has.
#:
#: THE FAMILIES, RE-KEYED TO WHAT THIS LINE CARRIES. Each row names one already-gated
#: cell -- this script adds no cell of its own, it reruns an existing one under the
#: sanitizer -- and states whether the family's kernel EXISTS.
#:
#: AN ABSENT FAMILY IS REPORTED, NEVER RUN AND NEVER CLEAN. A family with no body on this line: a
#: sanitizer pair over a cell that refuses at the extension boundary launches nothing,
#: and a tool that reports no hazards over no launch is the vacuous pass this script
#: exists to refuse (its own rule, learned when a CLEAN came back from a binary that
#: did not carry the cell's arm). The declaration is checked in BOTH directions: an
#: absent family whose cell starts passing fails the run, because the kernel it names
#: has arrived and the row owes a flip.
#:
#: `-k`-free ids: each row names ONE parametrization so a pair is one launch, not a
#: whole file serialized under the heaviest instrumentation this repo has.
_FAMILIES = {
    #: THE CARRY OVER A WHOLE CALL: its op's planning launch and the carry dependent on it, from a zero state, on the
    #: oracle's whole-call cell.
    "carry_call": Family(
        test="tests/oracle/test_carry_vs_oracle.py::"
        "test_the_inter_numerator_is_the_fp64_reference[carry-cohort-k4-c64-256x256-T1024]",
        kernel="fsla::carry::detail::carry_cta_kernel",
        present=True,
    ),
    #: THE DECODE STEP: one launch over four write heads' alternating (64, 64) routing, the walk's pieces and whole atoms.
    "decode": Family(
        test="tests/oracle/test_decode_vs_oracle.py::test_a_step_is_the_oracles_step[64-alternating at (64, 64)]",
        kernel="fsla::decode::detail::decode_step_kernel",
        present=True,
    ),
    #: THE DECODE STEP AT G = 8, its eight warps of 255 registers (docs/specs/kernels/decode.md#the-launch): one
    #: launch over four write heads whose eight read heads disagree at (64, 64), the walk's pieces and whole atoms.
    "decode_g8": Family(
        test="tests/oracle/test_decode_vs_oracle.py::"
        "test_a_grouped_step_is_the_oracles_step[64-8-heads disagreeing at (64, 64)]",
        kernel="fsla::decode::detail::decode_step_kernel",
        present=True,
    ),
    #: THE PLANNING LAUNCH: the design cell's search and one writer, which spins on the search's flag (the release and the
    #: acquire synccheck and memcheck read), its record and every range word compared to the host's.
    "carry_plan": Family(
        test="tests/unit/test_carry_plan.py::test_the_record_is_the_host_search_and_the_range_words_the_masks_ors[1-design]",
        kernel="fsla::carry_plan::detail::carry_plan_kernel",
        present=True,
    ),
    #: the planning launch's timing entry in the replay form, as its `:time` session calls it
    "carry_plan_timed": Family(
        test="tests/unit/test_bench_provider.py::test_the_planning_launchs_replay_entry_times_its_launch_call_after_call",
        kernel="fsla::carry_plan::detail::carry_plan_kernel",
        present=True,
    ),
    #: the planning launch captured into a CUDA graph and replayed (a kernel's `:time`, devtools' `graph_replay` stopwatch)
    "carry_plan_replay": Family(
        test="tests/unit/test_carry_plan.py::test_the_launch_captured_into_a_cuda_graph_replays_the_eager_launchs_workspace[design]",
        kernel="fsla::carry_plan::detail::carry_plan_kernel",
        present=True,
    ),
    #: THE INTRA: its one launch over the smallest oracle cell, a partial row tile (one pair runs, every other leaves at its
    #: entry), its numerator compared to the fp64 within-window term.
    "intra": Family(
        test="tests/oracle/test_intra_vs_oracle.py::test_the_intra_numerator_is_the_fp64_reference[carry-dense-16x16-T32]",
        kernel="fsla::intra::detail::intra_kernel",
        present=True,
    ),
    #: THE PREFILL'S READOUT: its one launch over the smallest oracle cell's planes, compared to its host model bit for bit.
    "readout": Family(
        test="tests/oracle/test_readout_vs_model.py::test_the_readout_is_its_host_model_bit_for_bit[carry-dense-16x16-T32]",
        kernel="fsla::readout::detail::readout_kernel",
        present=True,
    ),
    #: THE FUSED PRODUCER: its one launch over a two-level sparse routing's short call, every plane compared to the
    #: composition's.
    "produce": Family(
        test="tests/oracle/test_produce_vs_composition.py::test_every_plane_of_the_launch_is_the_compositions[both_sparse-1.5-T40]",
        kernel="fsla::produce::detail::produce_kernel",
        present=True,
    ),
}

_FAMILY_TESTS = {name: row.test for name, row in _FAMILIES.items()}

#: THE TOOLS (docs/rules/testing/sanitizer.md): memcheck, synccheck and initcheck by default.
_TOOLS = ("memcheck", "racecheck", "synccheck", "initcheck")
#: RACECHECK IS DEFERRED (Blake, 2026-10-01): out of the default run for every kernel, runnable only by an explicit
#: `--tool racecheck`, until it is taken up again (docs/guides/testing.md#the-sanitizer-lane).
_DEFAULT_TOOLS = ("memcheck", "synccheck", "initcheck")

#: entries here are (family, tool) pairs with a recorded reason, mirroring
#: `docs/guides/testing.md`'s "committed suppressions file, and an explicit skip-list
#: whose entries carry their reason" -- empty by design (docs/guides/testing.md: "An
#: empty skip-list is the standard the successor lane inherits").
SKIP: dict[tuple[str, str], str] = {}


@dataclass(frozen=True)
class AssertedRaces:
    """ONE IDIOM'S REPORTS, DECLARED AND PINNED TO THE CODE THAT PRODUCES THEM.

    This is NOT a skip and NOT a suppression: the tool still runs, its whole report
    is still read, and the pair still FAILS on anything the declaration does not
    name. What the declaration buys is the ability to say "these exact reports, from
    these exact expressions, in this exact kernel, are the tool modelling less than
    the program does" -- with the proof of that claim attached and re-checkable.
    docs/rules/implementation/one-form.md: a declared exception carrying its exit condition, never
    a blanket skip.

    The declaration LOCATES ITSELF IN THE SOURCE rather than pinning line numbers:
    `writes` and `reads` are the expressions whose lines racecheck may name, found in
    `source` at gate time. An unrelated edit above the combine shifts the lines and
    changes nothing; an edit TO THE COMBINE moves the expressions and re-opens the
    proof, which is the property that matters.
    """

    kernel: str
    source: str
    writes: tuple[str, ...]
    reads: tuple[str, ...]
    hazard_types: frozenset[str]
    proof: str
    exit_condition: str

    def lines(self, exprs: tuple[str, ...]) -> set[int]:
        text = (ROOT / self.source).read_text().splitlines()
        found: set[int] = set()
        for expr in exprs:
            hits = [i + 1 for i, line in enumerate(text) if expr in line]
            if len(hits) != 1:
                raise LookupError(
                    f"{self.source}: the declared expression {expr!r} was found "
                    f"{len(hits)} times, expected exactly 1 -- the combine moved, so "
                    f"the K47 proof no longer describes this code. Re-derive it "
                    f"(FINDINGS ## K47) before re-declaring the exception.")
            found.add(hits[0])
        return found


#: THE DECLARED EXCEPTIONS, empty. The one it held -- the decode step's warp arrival count,
#: a fence and an atomic in place of a barrier, which racecheck does not model -- died with
#: the arrival count: the decode visit folds its warps behind a barrier.
ASSERTED: dict[tuple[str, str], AssertedRaces] = {}

#: THE REPORT, READ WHOLE. compute-sanitizer prints one RECORD a finding -- a header line after `========= `, then its indented
#: detail and host backtrace -- and ends `ERROR SUMMARY: N errors`. A record is one of two CLASSES, never merged:
#:   - an API-CALL error: the program (torch's startup probes, a runtime's feature queries, an entry-point lookup) hit an
#:     error return from a CUDA runtime or driver call, named by its error and its call: `Program hit cudaErrorX (error N) due
#:     to "..." on CUDA API call to cudaFoo.` (or `CUDA Driver API call`), or a `CUDA API Error:` diagnostic that rides
#:     with one. It touches no memory a kernel reads or writes.
#:   - everything else: a KERNEL error (an invalid or misaligned access, a barrier misuse, an uninitialized read, a race): the
#:     lane's finding, REFUSED whatever else the report holds.
_API_ERROR = re.compile(r'^Program hit (\S+) \(error (\d+)\) due to "(.*)" on CUDA (?:Driver )?API call to (\w+)\.?$')
_API_DIAGNOSTIC = re.compile(r"^CUDA API Error: (.*)$")
_RECORD_HEAD = re.compile(r"^=========\s(\S.*)$")
#: the report's own framing lines, never findings
_FRAMING = re.compile(
    r"^(COMPUTE-SANITIZER|ERROR SUMMARY|RACECHECK SUMMARY|LEAK SUMMARY|Target application returned an error)")
_ERROR_SUMMARY = re.compile(r"ERROR SUMMARY: (\d+) errors?")


@dataclass(frozen=True)
class Record:
    """One finding of the report: its header line, its class (`api` or `kernel`), and an API error's error name and call."""

    header: str
    kind: str
    error: str = ""
    call: str = ""


#: THE ALLOWED API-CALL ERRORS: (error name, call) -> the reason it is not a finding
#: (docs/guides/testing.md#the-sanitizer-lane).
#: An API error is DECIDED BY THIS RULE, never silently: one named here passes and is printed with its reason; one not named
#: FAILS the pair, printed by name, until a reason is written here. Empty until a measured run names the probes: the lane's
#: first GPU run lists them (the producer's and the decode step's memcheck report three each), and each is admitted by an entry
#: whose reason says which probe returns it and why its result is handled (a feature query that falls back), or is fixed.
ALLOWED_API_ERRORS: dict[tuple[str, str], str] = {}


def parse_report(out: str) -> list[Record]:
    """The report's records, in order: a header line (`========= <text>`, the text not indented), the framing apart."""
    records = []
    for line in out.splitlines():
        m = _RECORD_HEAD.match(line)
        if not m or _FRAMING.match(m.group(1)):
            continue
        text = m.group(1).rstrip()
        api = _API_ERROR.match(text)
        if api:
            records.append(Record(text, "api", error=api.group(1), call=api.group(4)))
        elif _API_DIAGNOSTIC.match(text):
            records.append(Record(text, "api", error="CUDA API Error", call=_API_DIAGNOSTIC.match(text).group(1)))
        else:
            records.append(Record(text, "kernel"))
    return records


def judge(out: str) -> tuple[bool, str]:
    """Pass or fail a wrapped run's report, and say why in the lane's output: the whole report on a failure.

    Refuses a kernel error; names each API-call error and decides it by `ALLOWED_API_ERRORS`; refuses a report whose
    `ERROR SUMMARY` counts findings this parse did not read (a format it does not know is never a pass)."""
    records = parse_report(out)
    counted = _ERROR_SUMMARY.search(out)
    kernel = [r for r in records if r.kind == "kernel"]
    api = [r for r in records if r.kind == "api"]
    refused = [r for r in api if (r.error, r.call) not in ALLOWED_API_ERRORS]
    lines = []
    if counted and int(counted.group(1)) != len(records):
        lines.append(f"UNPARSED: ERROR SUMMARY counts {counted.group(1)} errors, {len(records)} records read -- the "
                     "report has a form this lane does not know")
    if kernel:
        lines.append(f"{len(kernel)} KERNEL error(s), refused:")
        lines += [f"  kernel: {r.header}" for r in kernel]
    if refused:
        lines.append(f"{len(refused)} API-call error(s) not in ALLOWED_API_ERRORS (tools/sanitize_oracle.py), refused:")
        lines += [f"  api: {r.error} on {r.call}: {r.header}" for r in refused]
    if lines:
        return False, "\n".join(lines) + "\n--- the whole report ---\n" + out
    if api:
        return True, "\n".join(f"  api allowed: {r.error} on {r.call} -- {ALLOWED_API_ERRORS[(r.error, r.call)]}" for r in api)
    return True, ""


#: the kernel's demangled name contains spaces, so the name group is GREEDY and the
#: file:line is anchored on the LAST " in <path>:<line>" of the record line.
_RACE_WRITE = re.compile(r"Race reported between (\w+) access at (.+) in (\S+):(\d+)")
_RACE_OTHER = re.compile(r"and (\w+) access at (.+) in (\S+):(\d+)")
_HAZARD = re.compile(r"Potential (\w+) hazard")
_SUMMARY = re.compile(r"RACECHECK SUMMARY: (\d+) hazards displayed \((\d+) errors, (\d+) warnings\)")


def _conforms(m: re.Match, kind: str, want: set[int], decl: AssertedRaces) -> bool:
    """One access line IS the declared idiom -- direction, kernel, file and line.

    The DIRECTION is declared too: the proof covers a deposit READ BY the last
    arriver, so a WAW or WAR record on the very same two lines is not it.
    """
    return (m.group(1) == kind
            and decl.kernel in m.group(2)
            and Path(m.group(3)).name == Path(decl.source).name
            and int(m.group(4)) in want)


def adjudicate(decl: AssertedRaces, out: str) -> tuple[bool, str]:
    """Read the WHOLE report and pass only if every record is the declared idiom."""
    m = _SUMMARY.search(out)
    if m and m.group(1) == "0":
        return True, ("DECLARED EXCEPTION IS NOW DEAD -- racecheck reported no hazards. "
                      f"Remove its ASSERTED entry. {decl.exit_condition}")
    want_w, want_r = decl.lines(decl.writes), decl.lines(decl.reads)
    types = set(_HAZARD.findall(out))
    if types - decl.hazard_types:
        return (
            False,
            f"hazard types {sorted(types - decl.hazard_types)} are not declared (declared: {sorted(decl.hazard_types)})",
        )

    records, offenders = 0, []
    pending = False
    for line in out.splitlines():
        mw = _RACE_WRITE.search(line)
        if mw:
            pending = True
            if not _conforms(mw, "Write", want_w, decl):
                offenders.append(line.strip())
            continue
        mo = _RACE_OTHER.search(line)
        if mo and pending:
            records += 1
            if not _conforms(mo, "Read", want_r, decl):
                offenders.append(line.strip())
    if offenders:
        head = "\n".join(f"    {o}" for o in offenders[:10])
        return False, (f"{len(offenders)} racecheck record(s) fall OUTSIDE the declared "
                       f"idiom -- these are NOT covered by any proof:\n{head}")
    if records == 0:
        return False, "racecheck failed but produced no parsable race records -- read the raw output"
    return True, (f"{records} race record(s), every one the DECLARED idiom "
                  f"(writes at {sorted(want_w)} -> reads at {sorted(want_r)} in "
                  f"{decl.source}, {sorted(decl.hazard_types)} only).")


def run_one(sanitizer: str, python: str, family: str, tool: str, timeout: int) -> tuple[bool, str]:
    row = _FAMILIES[family]
    cmd = [sanitizer, f"--tool={tool}", "--error-exitcode=1", python, "-m", "pytest", row.test, "-x", "-q"]
    #: ITS OWN SESSION, killed whole on a timeout: compute-sanitizer runs the target under a subreaper, so killing the
    #: direct child left the target running on the GPU under the next pair's lock.
    proc = subprocess.Popen(cmd, cwd=str(ROOT), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                            start_new_session=True)
    try:
        stdout, stderr = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.communicate()
        return False, f"TIMEOUT after {timeout}s -- a hang under {tool}, not a correctness verdict"
    out = stdout + stderr
    ok = proc.returncode == 0
    #: A SKIPPED CELL EXITS ZERO AND READS AS CLEAN (the carved family once reported
    #: CLEAN on a binary that did not carry its TEST arm, so the kernel never ran).
    #: The tool refuses the vacuous pass rather than reporting coverage it does not have.
    if ok and not re.search(r"\b[1-9]\d* passed", out):
        return False, ("VACUOUS: the wrapped pytest exited 0 without passing a test (a skip "
                       "or an empty selection). The kernel never ran, so this pair measures "
                       "nothing -- build the cell's arm (`bazel run //:library`, every arm) and re-run.\n"
                       + "\n".join(out.splitlines()[-20:]))
    #: THE DECLARED EXCEPTION IS ADJUDICATED, NOT ASSUMED. The tool ran, the whole
    #: report is read, and a pair with a declaration passes ONLY if every record in it
    #: is the declared idiom -- so a real new hazard in the same kernel still fails.
    decl = ASSERTED.get((family, tool))
    if decl is not None:
        passed, note = adjudicate(decl, out)
        return passed, ("DECLARED EXCEPTION -- " + note + "\n  proof: " + decl.proof
                        + "\n  exit:  " + decl.exit_condition) if passed else (
                        "DECLARED EXCEPTION DOES NOT COVER THIS RUN -- " + note)
    #: THE WHOLE REPORT, read and classified (`judge`), never its tail: a failing wrapped test fails the pair first
    if re.search(r"\b[1-9]\d* (failed|error)", out) or not ok and not _ERROR_SUMMARY.search(out):
        #: the tool's first report (its kernel, access and address) beside the test's tail: a fault the test then trips on is
        #: named by the report, not by the test's traceback
        first = [line for line in out.splitlines() if line.startswith("========= ") and "ERROR SUMMARY" not in line][:30]
        return False, ("the wrapped test did not pass:\n" + "\n".join(out.splitlines()[-40:])
                       + ("\nthe tool's first report:\n" + "\n".join(first) if first else ""))
    return judge(out)


def run_absent(python: str, family: str, tool: str, timeout: int) -> tuple[bool, str]:
    """An absent family's cell must still FAIL -- otherwise the kernel has arrived.

    The pair is not run under the sanitizer (there is nothing to instrument); what runs
    is the cell itself, and the declaration holds only while it is red. A pass here is a
    failure of THIS script: the row says `present=False` and the tree disagrees.
    """
    row = _FAMILIES[family]
    proc = subprocess.run([python, "-m", "pytest", row.test, "-x", "-q"],
                          cwd=str(ROOT), capture_output=True, text=True, timeout=timeout)
    out = proc.stdout + proc.stderr
    if re.search(r"\b[1-9]\d* passed", out):
        return False, (f"{row.kernel} is declared ABSENT but {row.test} PASSES -- the "
                       f"kernel is built, so this row owes `present=True` and the pair "
                       f"owes a real sanitizer run.\n" + "\n".join(out.splitlines()[-20:]))
    return True, out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tool", action="append", choices=_TOOLS, default=None)
    ap.add_argument("--family", action="append", choices=tuple(_FAMILY_TESTS), default=None)
    ap.add_argument("--timeout", type=int, default=600)
    ap.add_argument("--python", default=sys.executable)
    #: the toolkit's own, never whichever is first on PATH: the lane reads the library with the release that built it
    ap.add_argument("--sanitizer", required=True,
                    help="the compute-sanitizer binary; `bazel test //tests:sanitizer` passes the toolkit's own")
    ap.add_argument("--pin", type=Path, required=True,
                    help="fsla-devtools' CUDA toolkit pin, whose version text the sanitizer must be; the lane passes it")
    ap.add_argument("--extension", type=Path, required=True,
                    help="the built library's extension (`fsla_<toolchain>/_C.*so`), an input: the lane passes "
                         "//:library's own, never the checkout's build")
    args = ap.parse_args()
    sanitizer = Path(args.sanitizer)
    if not (sanitizer.is_absolute() and sanitizer.is_file() and os.access(sanitizer, os.X_OK)):
        ap.error(f"--sanitizer {args.sanitizer}: an absolute path to an executable, never a name PATH resolves -- the "
                 "lane passes the toolkit's own: bazel test //tests:sanitizer")
    #: the release the toolkit pin names, byte for byte (normalized), as rule 1 pins the assembler and the readers; the
    #: library read is the pin's toolchain's build
    toolchain = toolchains.load(args.pin)
    built = args.extension.parent.name
    if built != f"fsla_{toolchain.name}":
        ap.error(f"the built library is {built}, not toolchain {toolchain.name}'s (fsla_{toolchain.name})")
    here = toolchains.normalize(toolchains.version_text(str(sanitizer)))
    if here != toolchain.sanitizer:
        ap.error(f"--sanitizer {sanitizer} is not toolchain {toolchain.name}'s compute-sanitizer:\n  pin : "
                 f"{toolchain.sanitizer}\n  here: {here}")

    tools = args.tool or list(_DEFAULT_TOOLS)
    families = args.family or list(_FAMILY_TESTS)

    failures: list = []
    absent: list = []
    for family in families:
        for tool in tools:
            reason = SKIP.get((family, tool))
            if reason is not None:
                print(f"SKIP {family}/{tool}: {reason}")
                continue
            row = _FAMILIES[family]
            if not row.present:
                ok, tail = run_absent(args.python, family, tool, args.timeout)
                print(f"{'ABSENT' if ok else 'FAIL'} {family}/{tool}: "
                      f"{row.kernel} has no implementation on this line -- coverage "
                      f"owed by the stage that builds it")
                if not ok:
                    print(tail)
                    failures.append((family, tool))
                else:
                    absent.append((family, tool))
                continue
            print(f"RUN  {family}/{tool} ({row.test}) ...", flush=True)
            ok, tail = run_one(args.sanitizer, args.python, family, tool, args.timeout)
            declared = (family, tool) in ASSERTED
            status = ("DECLARED" if declared else "CLEAN") if ok else "FAIL"
            print(f"{status} {family}/{tool}")
            if tail:
                print(tail)
            if not ok:
                failures.append((family, tool))

    if absent:
        print(f"\n{len(absent)} pair(s) ABSENT (the kernel is not built on this line, "
              f"so the coverage is owed, not held): {absent}")
    if failures:
        print(f"\n{len(failures)} sanitizer failure(s): {failures}")
        return 1
    live = len(tools) * len([f for f in families if _FAMILIES[f].present]) - len(failures)
    print(f"\n{live} LIVE (family, tool) pair(s) CLEAN")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
