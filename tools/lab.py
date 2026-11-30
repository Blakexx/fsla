# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""THE LAB: small CUDA experiments whose measurements become kernel rules (docs/internals/tools/lab.md).

An experiment is one `measure/lab/experiments/<name>.cu` built on `measure/lab/lab.cuh`, and one target of the graph
(`//measure/lab:<name>`, bazel/lab.bzl): the graph's CUDA rule compiles it for sm_90a and its disassemblers read its code;
this driver runs no compiler, no disassembler and no build. A LAB ROW IS A BUILD (docs/internals/tools/lab.md#rows): its
device actions, routed by their needs to a platform that serves them (`timed` on sm_90a with the device to itself, `counted`
and `counters` with its counters too), each take the GPU and write their measurement as an action output; `sample` reads
the SASS again and refuses unless every expectation the experiment declares holds (an instruction the experiment means to
time is really there -- ptxas deletes work whose result is dead) and every notice the toolkit printed is allowed by the
ledger, and writes the record as a SAMPLE DIRECTORY (fsla-devtools' `store_step`) at the run target's label: a sample of the
record its question keys (`measure/data.py`'s `lab_semantics`), its traced rows and profiled launches the sample's parts,
which the store step stores.

    bazel build //measure/lab:smem_rates.store [--//measure/lab:reps=7] [--//measure/lab:blocks=N] [--//measure/lab:force]
    bazel build //measure/lab:smem_rates.counters.store --//measure/lab:metrics=lts__t_sectors_srcunit_tex_op_read.sum
    bazel run //measure/lab:smem_rates.lab -- sass [KERNEL_REGEX] [--full]
    bazel run //tools:lab -- list
    bazel run //tools:lab -- trace carry_plan [--blocks N] [--row REGEX] [--sample DIR]
    bazel run //tools:lab -- trace entmax_solve.perf_run [--row REGEX] [--sample DIR | --data DIR]   # a library kernel's
    bazel run //tools:lab -- page carry_plan --instance LABEL

A record is stored in the store's checkout (the dev config's `store.root`, the store step's results mount), cited once a
pushed commit of it is the pin; `bazel build //measure/lab:<name>.run` alone keeps the sample directory a build output,
which `trace` and `path` read with `--sample`. The commands that read the experiment's build run from its run target
(`//measure/lab:<name>.lab`); the build's validation is its checks (a refusal fails the build), and `sample` and `counters`
check again what they read. `counters` reads hardware counters per kernel (the median over its launches, and every
launch's own) where a question is about traffic rather than time. An experiment that reads data (a cell's routing, say)
has a `<name>.inputs.py` beside it whose `write(directory)` writes the files; the device action runs it first, passes
`--inputs <directory>`, and records each file's digest.
"""
from __future__ import annotations

import argparse
import ctypes
import datetime
import functools
import hashlib
import importlib.util
import json
import os
import re
import shutil
import signal
import statistics
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import checked
import lab_verified
import perf_run
import pipe_counters
import region_ledger

#: the checkout (or, in a graph action, the sandbox: a link is not followed, so what the action reads is what it declared)
ROOT = Path(__file__).absolute().parents[1]
LAB = ROOT / "measure" / "lab"
EXPERIMENTS = LAB / "experiments"

#: a result whose largest sample exceeds its smallest by more than this is flagged unstable
SPREAD = 1.05
#: GPU utilization above this percent before a run means another consumer shares the card
QUIET_PERCENT = 5


def _dev_config():
    """The dev config, loaded where a command needs the machine's settings (the profiler, the scratch space, bazel): the graph's actions
    run the lab's checks with no dev config (the environment's interpreter holds no devtools there), and read none."""
    import dev_config

    return dev_config


def _pinned():
    """The pinned data and the lab's records (measure/data.py: the data repository at the commit MODULE.bazel pins, which
    the lab's run targets hand it), imported where a command reads or stores a record: the graph's actions do neither."""
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from measure import data

    return data


#: WHAT AN EXPERIMENT'S TARGETS HAND THE DRIVER (`--built`, `--stamp`, `--label`: bazel/defs.bzl's `lab_run`, and a lab
#: row's actions, bazel/lab.bzl): the directory its build lies in, the workspace's stamp and the label its records are
#: stored at; in a row's action also `scratch` (the action's own temporary directory) and `ncu` (the graph's profiler,
#: `@nsight_compute`); empty where the driver runs from `//tools:lab`, which hands no build
HANDED: dict[str, object] = {}


def scratch(name: str) -> Path:
    """A scratch directory `name`: the row's action's own (`HANDED["scratch"]`), else the dev config's."""
    if "scratch" in HANDED:
        path = HANDED["scratch"] / name
        path.mkdir(parents=True, exist_ok=True)
        return path
    return _dev_config().scratch(name)


def ncu() -> str:
    """The Nsight Compute CLI a profiled run takes: the graph's (`@nsight_compute`), which a row's action hands in (`--ncu`)."""
    if "ncu" not in HANDED:
        raise SystemExit("lab: a profiled run takes the graph's Nsight Compute, which a row's action and the run target hand it "
                         "(`bazel build //measure/lab:<name>.run`, `bazel run //measure/lab:<name>.lab -- ledger`)")
    return str(HANDED["ncu"])


def workspace_stamp() -> dict:
    """The workspace's stamp the run target hands (`workspace_stamp`): the commit, branch, checkout and the digest of
    its uncommitted diff, which a record names."""
    return json.loads(HANDED["stamp"].read_text())


def stamped_git() -> dict:
    """The stamp as a record's body states its commit: the sha and whether the tree held uncommitted changes."""
    found = workspace_stamp()
    return {"sha": found["git_sha"], "dirty": found["diff_sha256"] is not None}


def experiments() -> dict[str, Path]:
    return {p.stem: p for p in sorted(EXPERIMENTS.glob("*.cu"))}


def question(path: Path) -> str:
    """The experiment's QUESTION, from its header comment."""
    text = " ".join(line.lstrip("/ ").strip() for line in path.read_text().splitlines()[:6])
    found = re.search(r"QUESTION:\s*(.*?)\s*METHOD:", text)
    return found.group(1) if found else "(no QUESTION in the header)"


@functools.cache
def _nvml() -> ctypes.CDLL:
    """THE DRIVER'S MANAGEMENT LIBRARY (`libnvidia-ml`), initialized: what `nvidia-smi` reads, loaded from the driver's
    libraries a device action's platform hands it (the sandbox mounts them, `LD_LIBRARY_PATH`; no `nvidia-smi` is there)."""
    try:
        lib = ctypes.CDLL("libnvidia-ml.so.1")
    except OSError as e:
        raise SystemExit(f"lab: the driver's libnvidia-ml.so.1 is not loadable here ({e}): a row runs where its platform "
                         "hands it the driver") from None
    if lib.nvmlInit_v2():
        raise SystemExit("lab: the driver's management library did not initialize (nvmlInit_v2)")
    return lib


class _Utilization(ctypes.Structure):
    _fields_ = [("gpu", ctypes.c_uint), ("memory", ctypes.c_uint)]


def driver_version() -> str:
    """The driver's version (`nvidia-smi --query-gpu=driver_version`'s)."""
    buf = ctypes.create_string_buffer(80)
    if _nvml().nvmlSystemGetDriverVersion(buf, len(buf)):
        raise SystemExit("lab: the driver's management library names no driver version")
    return buf.value.decode()


def utilization() -> int:
    """The first device's GPU utilization now, percent (`nvidia-smi --query-gpu=utilization.gpu`'s)."""
    handle, found = ctypes.c_void_p(), _Utilization()
    if _nvml().nvmlDeviceGetHandleByIndex_v2(0, ctypes.byref(handle)) or \
            _nvml().nvmlDeviceGetUtilizationRates(handle, ctypes.byref(found)):
        raise SystemExit("lab: the driver's management library reads no utilization of device 0")
    return int(found.gpu)


#: THE LAB'S ARCHITECTURE: the graph's targets are built for it alone (bazel/lab.bzl; Hopper is the one architecture of this tree)
ARCH = "sm_90a"
#: what a built experiment holds beside its binary `<name>.<arch>`, each `<binary>.<part>` for its host unit and `<binary>.unit<k>.<part>` for
#: its kernel unit k (`units`, bazel/lab.bzl's `kernel_units`): the cubin, `cuobjdump`'s listing (`sass`) and resource report (`usage`),
#: `nvdisasm`'s block graph (`graph`) and listing with the frame chain (`lines`), the functions' demangled names (`names`), the compile's
#: diagnostics, ptxas's report among them (`ptxas`), and the toolkit's version (`toolkit`)
PARTS = ("cubin", "sass", "usage", "graph", "lines", "names", "ptxas", "toolkit")
#: the parts the whole experiment reads across its units, one after another: a unit's texts are of its own image's functions alone
JOINED = ("sass", "usage", "graph", "lines", "names", "ptxas")


class Built:
    """AN EXPERIMENT BUILT BY THE GRAPH (`//measure/lab:<name>`): its binary `<directory>/<name>.<arch>` and the
    files beside it (`PARTS`), which every reader of the experiment's code reads -- no tool runs here. An experiment is
    compiled as units (`<binary>.units`, their count: its host unit and a unit a kernel bazel/lab.bzl's `kernel_units`
    parts out), linked into the one binary; `unit` reads one unit's files (0 the host's, k the kernel unit k), none the
    whole experiment's, its `JOINED` texts every unit's in order."""

    def __init__(self, directory: Path, name: str, arch: str, unit: int | None = None):
        self.name, self.arch, self.unit = name, arch, unit
        self.binary = Path(directory) / f"{name}.{arch}"

    def part(self, suffix: str) -> Path:
        """This unit's file `suffix` (the whole experiment's: its host's)."""
        return self._file(suffix, self.unit)

    def _file(self, suffix: str, unit: int | None) -> Path:
        return self.binary.with_name(f"{self.binary.name}.{suffix}" if not unit else f"{self.binary.name}.unit{unit}.{suffix}")

    def _read(self, found: Path) -> str:
        if not found.exists():
            raise SystemExit(f"lab: {found} does not exist: a built experiment carries {', '.join(PARTS)} beside its binary")
        return found.read_text()

    @functools.cached_property
    def units(self) -> int:
        """How many units the experiment is compiled as (its host unit and its kernel units), as the graph wrote it."""
        return int(self._read(self.binary.with_name(f"{self.binary.name}.units")))

    def text(self, suffix: str) -> str:
        if self.unit is None and suffix in JOINED:
            return "".join(self._read(self._file(suffix, unit)) for unit in range(self.units))
        return self._read(self.part(suffix))

    @functools.cached_property
    def names(self) -> dict[str, str]:
        """Each function the build names (mangled) with its demangled name, as the toolkit's `cu++filt` wrote them in the graph."""
        return dict(line.split("\t", 1) for line in self.text("names").splitlines())

    def demangle(self, mangled: list[str]) -> dict[str, str]:
        """Each of `mangled` with its demangled name; a name the build did not write is refused."""
        lacking = [m for m in mangled if m not in self.names]
        if lacking:
            raise SystemExit(f"lab: {self.part('names')} names no {lacking[0]}: the build did not mention it")
        return {m: self.names[m] for m in mangled}

    def functions(self) -> list[str]:
        """The binary's functions by their mangled names, as the listing spells them."""
        return [m.group(1) for line in self.text("sass").splitlines() if (m := checked.checker().readers.FUNCTION.match(line))]

    def toolkit(self) -> str:
        """The toolkit's version line (`nvcc --version`'s last)."""
        return self.text("toolkit").strip().splitlines()[-1]


def build(name: str, arch: str, command: str) -> Built:
    """THE EXPERIMENT'S BUILD, as its targets hand it (`//measure/lab:<name>.lab` and a row's actions: the graph's CUDA
    rule, its disassemblers, its checks as the build's validation), cached and shared as any target is; `command` is
    refused where the driver was handed no build (`//tools:lab`), and a device of another architecture by name."""
    if "built" not in HANDED:
        raise SystemExit(f"lab: `{command}` reads the experiment's build: `bazel run //measure/lab:{name}.lab -- {command} ...`")
    if arch != ARCH:
        raise SystemExit(f"lab: the graph builds the lab's experiments for {ARCH} alone, not {arch}")
    exp = Built(HANDED["built"], name, arch)
    if not exp.binary.exists():
        raise SystemExit(f"lab: its target handed no {exp.binary.name} in {HANDED['built']}")
    return exp


def notices(binary: Built) -> Path:
    return binary.part("ptxas")


#: THE CHECKER, warpline's (`warpline.checker`, docs/internals/tools/lab.md#hazards): it computes every hazard below from the code the
#: toolkit made -- the lab computes none of them. `bazel run //tools:lab` hands in the module's directory with the stamp's headers
#: (`dev_config.warpline_python()`; the pin is `MODULE.bazel`'s). A hazard is the name an experiment declares a count of
#: (`Bench::expect(kernel, NAME, "<=", n)`); `HAZARD_RULES` says which rule computes it. What stays here is the project's own: which
#: experiments are held to which hazard (the `_PRE_*` debts), the refusals' texts and the declarations' translation.
HAZARD_RULES = {
    "LOOP_CONVERGENCE": "loop_convergence", "LOAD_IN_TRIP": "load_in_trip", "STORE_RELOAD": "store_reload",
    "STORE_UNFENCED": "store_unfenced", "CLOCK_UNIFORM": "clock_uniform", "WAIT_AFTER_ISSUE": "wait_after_issue",
    "STEP_ROLLED": "step_rolled", "STEP_PORT": "step_port", "STEP_WORK": "step_work",
    "STEP_SERIALIZED": "step_serialized", "ACCUMULATOR_MOVED": "accumulator_moved", "WAIT_ALL_WITH_WORK": "wait_all_with_work",
    "STEPS_SERIALIZED": "mma_serialized", "WAIT_INJECTED": "wait_injected",
    "REGISTER_SPILL": "register_spill", "LOCAL_MEMORY_USED": "local_memory_used",
    "BANK_CONFLICT": "shared_wavefronts_excess",
}
#: the hazards an experiment may declare a count of, beside its opcodes
HAZARDS = tuple(HAZARD_RULES)
#: the two hazards the notice ledger's rows count a kernel's notices under (`mma_serialized`, `wait_injected`), and what each says of a kernel past its count
HAZARD_STATES = {
    "STEPS_SERIALIZED": "the toolkit serialized its asynchronous MMAs, each step waiting out the one before",
    "WAIT_INJECTED": "the toolkit injected a wait (`wgmma.wait_group`) into the step stream, to let code read registers a tensor step defines",
}
#: the hazards that are counts of the toolkit's notices which the refusal prints in the notice's own words (the function, the bytes)
NOTICE_HAZARDS = ("REGISTER_SPILL", "LOCAL_MEMORY_USED")
#: an expectation that is a permit, no count: the opcode an experiment means to keep (`BSSY`, `CALL...`) or the form it means
#: (`STEP_XU`, `STEP_GLOBAL`) allows the rule it names any number of findings in the kernels it matches
PRESENCE_RULES = {"STEP_XU": "step_conversion", "STEP_GLOBAL": "step_global", "BSSY": "step_branches"}
#: the hazards that bound a figure, declared `<=`
BOUND_HAZARDS = ("STEP_PORT", "STEP_WORK")
#: the reason of a declaration whose experiment states none in a `//:` comment above it
UNSTATED = "stated in the experiment's source, where it declares the count"
_DECLARED = re.compile(r'"([A-Z][A-Z_]*)"\s*,\s*"(?:<=|>=|==)"')
#: the notice rules whose notices the report leaves out: the toolkit's build summaries and its unused-variable warnings are accepted by default
#: and say nothing a reader needs; every other notice a row accepts by default (an injected arrive, an unreachable loop) is reported with its count
SILENT_RULES = ("build_info", "unused_variable")


def load_declarations(expected: list[dict], reasons: dict[str, str]) -> list:
    """The experiment's expectations as the checker's loaded declarations (`checked.declarations`: the model rules', the notice ledger's and the
    profile rules')."""
    return checked.declarations(declaration_entries(expected, reasons))


#: WHAT AN EXPERIMENT'S BINARY STATES (`--expect`, which runs nothing: its expectations, budgets, exemptions and units), read once a
#: binary; the graph's checks read the lines the graph wrote off it (`<binary>.expect`, `lab_check.py --expect`), so a unit's check
#: keys on what the binary states and not on the binary
STATED: dict[Path, list[dict]] = {}


def stated(binary: Path) -> list[dict]:
    """Every line the experiment's binary states (`--expect`), as the graph wrote them beside it (`<binary>.expect`,
    bazel/lab.bzl's `LabExpect`)."""
    if binary not in STATED:
        graph = binary.with_name(f"{binary.name}.expect")
        if not graph.is_file():
            raise SystemExit(f"lab: {graph} does not exist: an experiment's target writes what its binary states beside it")
        lines = graph.read_text()
        STATED[binary] = [json.loads(line) for line in lines.splitlines()]
    return STATED[binary]


def expectations(binary: Path) -> list[dict]:
    """The expectations the experiment declares (`Bench::expect`), as its binary states them."""
    return [e for e in stated(binary) if e["lab"] == "expect"]


def profile_failures(csv_path: Path, kernel: str, declarations: list, lines_at: dict[int, int], source: list[str], div: float, unit: str) -> list[str]:
    """The checker's profile rules on a kernel's SourceCounters dump (`ledger`), under the experiment's declarations (a count of a
    CTA-window of the profiled launch, zero where none names the kernel; where the `unit` is no CTA-window none can be read): a
    refusal names the kernel, then each source line that issues the excess with its wavefronts a `unit` (`div` the launch's units),
    the checker's fix and fsla's note. `lines_at` maps an instruction's
    offset from the kernel's first to its line in the experiment's source."""
    lines = csv_path.read_text().splitlines()
    start = next((i for i, line in enumerate(lines) if line.startswith('"Kernel Name"')), None)
    if start is None:
        return [f"{kernel}: {csv_path.name} is no SourceCounters dump: no `Kernel Name` line"]
    text = "\n".join(line for i, line in enumerate(lines[start:]) if i < 2 or line.startswith('"0x'))
    windows = div if unit == "CTA-window" else None
    refusal = checked.profile_refusal(text, kernel, declarations, guidance(), windows)
    if refusal is None:
        return []
    by_line: dict[int, int] = {}
    for f in refusal.findings:
        line = lines_at.get(int(f.where, 16), 0)
        by_line[line] = by_line.get(line, 0) + f.count
    shown = {"per": f"{refusal.count / div:,.1f}", "declared_per": f"{refusal.allowed / div:,.1f}"} if windows else \
        {"per": "(CTA-windows not stated: `--per`)", "declared_per": "none readable"}
    out = [f"{kernel}: " + REFUSAL_TEXT[refusal.rule].format(n=refusal.count, declared=refusal.allowed, **shown)
           + f" [checker rule {refusal.rule}; {csv_path.name}]"]
    for line, n in sorted(by_line.items(), key=lambda x: -x[1]):
        text = source[line - 1].strip()[:90] if 0 < line <= len(source) else "(outside the source)"
        out.append(f"    {n / div:,.1f} a {unit} ({n:,} in the launch): line {line}: {text}")
    out.append(f"    fix: {refusal.fix}")
    if refusal.note:
        out.append(f"    note: {refusal.note}")
    return out


def declared_reasons(source: str) -> dict[str, str]:
    """Per hazard an experiment's source declares: the `//:` comment block directly above its `b.expect(..., "NAME", ...)` calls, where
    exactly one distinct block stands above them (the declaration's reason); a name with none, or with two, has none."""
    lines = source.splitlines()
    found: dict[str, set[str]] = {}
    for i, line in enumerate(lines):
        if "expect(" not in line or not (m := _DECLARED.search(line)):
            continue
        block, j = [], i - 1
        while j >= 0 and lines[j].lstrip().startswith("//:"):
            block.insert(0, lines[j].lstrip()[3:].strip())
            j -= 1
        found.setdefault(m.group(1), set()).add(" ".join(block))
    return {name: next(iter(blocks)) for name, blocks in found.items() if len(blocks) == 1 and "" not in blocks}


def declaration_entries(expected: list[dict], reasons: dict[str, str]) -> list[dict]:
    """The experiment's expectations as the checker's declarations (kernel regex, rule, allowed count, reason): a hazard's count, a bound
    for `STEP_PORT` and `STEP_WORK` (declared `<=`, refused otherwise: `bound_failures`), a permit for `STEP_XU`, `STEP_GLOBAL`, `BSSY`
    and a `CALL` opcode. The declarations of a rule are ordered by their allowance, largest first: the checker takes the first
    that names a kernel, which is the largest of the declarations that do."""
    entries = []
    for e in expected:
        op = e["op"]
        if op in HAZARD_RULES:
            if op in BOUND_HAZARDS and e["cmp"] != "<=":
                continue
            rule, allow = HAZARD_RULES[op], e["count"]
        elif op in PRESENCE_RULES or "CALL" in op:
            rule, allow = PRESENCE_RULES.get(op, "convergence_call"), checked.PERMIT
        else:
            continue
        entries.append({"kernel": e["kernel"], "rule": rule, "allow": allow, "reason": reasons.get(op, UNSTATED)})
    return sorted(entries, key=lambda d: -d["allow"])


#: AN EXPECTATION'S COMPARISON AS THE CHECKER'S (`Bench::expect`'s `cmp`)
_COMPARISONS = {">=": "at_least", "<=": "at_most", "==": "exactly"}


def sum_entries(expected: list[dict], reasons: dict[str, str]) -> list[dict]:
    """THE EXPERIMENT'S OPCODE COUNTS AS THE CHECKER'S SUMS (warpline's `sum` over a kernel's `kernel/forms/<FORM>` figures): an
    expectation of an opcode -- every `Bench::expect` whose NAME is no hazard: a prefix of the opcode's form, or `|`-separated
    alternatives, `IADD3|IMAD.IADD` -- is the sum of the instructions of every form that starts with one of them, held at
    least, at most or exactly to its count (none held is a sum of 0)."""
    return [{"kernel": e["kernel"], "check": "sum", _COMPARISONS[e["cmp"]]: e["count"],
             "figure": "kernel/forms/(" + "|".join(re.escape(p) for p in e["op"].split("|")) + ").*",
             "reason": reasons.get(e["op"], UNSTATED)}
            for e in expected if e["op"] not in HAZARDS]


def bound_failures(expected: list[dict], stepped: list[str]) -> list[str]:
    """A declared `STEP_PORT` or `STEP_WORK` that is no `<=` bound, or that bounds none of `stepped`, the experiment's kernels with
    tensor steps (demangled)."""
    failures = []
    for e in (e for e in expected if e["op"] in BOUND_HAZARDS):
        if e["cmp"] != "<=":
            failures.append(f"{e['kernel']!r}: {e['op']} is a bound, declared \"<=\" (not {e['cmp']!r})")
        elif not any(re.search(e["kernel"], k) for k in stepped):
            failures.append(f"no kernel with tensor steps matches {e['kernel']!r} ({e['op']} declared)")
    return failures


#: what a refusal of each rule counts, with the hazard's name the experiment declares (`{n}` the findings counted, `{declared}` the count
#: declared, `{where}` the addresses of the first findings). The advice and its citations are the `checker` section of
#: `docs/rules.json`'s `guidance`, which a refusal prints as its note: one form, not repeated here.
REFUSAL_TEXT = {
    "loop_convergence": "{n} convergence instructions inside its loops, {declared} declared (LOOP_CONVERGENCE)",
    "load_in_trip": "{n} global loads read in the trip that issued them, {declared} declared (LOAD_IN_TRIP)",
    "store_reload": "{n} shared loads of an address the same trip stored to, {declared} declared (STORE_RELOAD)",
    "store_unfenced": "{n} barrier arrivals after a shared store with no fence between, in a kernel whose steps read shared "
                      "memory, {declared} declared (STORE_UNFENCED)",
    "clock_uniform": "{n} sums of a cycle-counter reading in uniform registers, {declared} declared (CLOCK_UNIFORM)",
    "wait_after_issue": "{n} tensor waits directly after their group's steps, {declared} declared (WAIT_AFTER_ISSUE)",
    "step_rolled": "{n} tensor steps in loops that hold no wait on them (loops at {where}), {declared} declared (STEP_ROLLED)",
    "step_serialized": "{n} runs of four tensor steps or more each waited out before the next (waits at {where}), {declared} declared (STEP_SERIALIZED)",
    "accumulator_moved": "{n} instructions that copy or update a step's accumulator registers between two steps or a step and its wait (at {where}), {declared} declared (ACCUMULATOR_MOVED)",
    "wait_all_with_work": "{n} tensor waits for every group in flight that leave work of substance waiting behind them (at {where}), {declared} declared (WAIT_ALL_WITH_WORK)",
    "step_port": "{n:,} bytes a step through the shared-memory port, over the {declared:,} declared (STEP_PORT)",
    "step_work": "{n:,} instructions a step, over the {declared:,} declared (STEP_WORK)",
    "step_branches": "{n} branches inside an MMA step nobody declared (BSSY)",
    "step_conversion": "{n} conversion-unit instructions inside an MMA step nobody declared (STEP_XU)",
    "step_global": "{n} global accesses inside an MMA step nobody declared (STEP_GLOBAL)",
    "shared_wavefronts_excess": "{per} shared-memory wavefronts in excess of the conflict-free count a CTA-window ({n:,} in the "
                                "launch), {declared_per} declared a CTA-window ({declared:,} in the launch) (BANK_CONFLICT)",
    "convergence_call": "{n} convergence calls nobody declared",
}
_RULE_HAZARDS = {rule: hazard for hazard, rule in HAZARD_RULES.items()}


@functools.cache
def guidance() -> dict[str, str]:
    """FSLA'S GUIDANCE, a line a rule of the checker (Blake, 2026-11-20): each entry of the `checker` section of `docs/rules.json`,
    keyed by the checker rule's name, carries `guidance`, the atom or practice, the standards anchor and the lab page with the
    evidence; a refusal prints it after the checker's own fix (`note`). The checker refuses a note for a name that is no rule of its pin."""
    entries = json.loads((ROOT / "docs" / "rules.json").read_text())["checker"]
    notes = {rule: entry["guidance"] for rule, entry in entries.items()}
    checked.checker().declare.load_notes(json.dumps({"notes": notes}), checked.checker().manifest.rule_names(checked.notice_ledger()))
    return notes


def is_notice_rule(rule: str) -> bool:
    """A rule the notice ledger counts notices under and the lab renders as the notice's own words: not a hazard an experiment declares a
    count of (`HAZARD_STATES`; the `NOTICE_HAZARDS` are counts and are rendered so)."""
    return rule in checked.checker().ledgers.row_rules(checked.notice_ledger()) and (
        rule not in _RULE_HAZARDS or _RULE_HAZARDS[rule] in NOTICE_HAZARDS)


def render_refusal(r, experiment: str = "the build") -> list[str]:
    """A checker refusal as the lab's failure lines: the hazard's name the experiment declares, the kernel (the experiment's name for a
    notice that names none), the count found and declared, and the lab's own words for it, then the checker's fix and fsla's note."""
    if not hasattr(r, "count"):
        #: a checker of the manifest's figures (an opcode count's `sum`): its own lines, the kernel and the sum's fields
        return ["\n    ".join(r.lines())]
    place = experiment if r.kernel == "the build" else r.kernel
    note = getattr(r, "note", None)
    tail = f"\n    note: {note}" if note else ""
    ledger_rule = r.rule in _RULE_HAZARDS and _RULE_HAZARDS[r.rule] in HAZARD_STATES
    if r.rule == "notice_without_row":
        return [f"{place}: {r.count} x {r.message}:\n      {r.findings[0].what}\n    add a row to warpline's base ledger (`warpline/checker/base_ledger.py`) with "
                "a rule, the notice's default allowance (`allow`: 0 when absent, null for a notice accepted by default) and the reason for it "
                "(docs/internals/tools/lab.md#ledger)" + tail]
    if is_notice_rule(r.rule):
        return [f"{place}: {text} ({f.count} x, {label}): {r.message}" + (f" {r.fix}" if r.fix else "")
                + (f" [{r.allowed} declared: {r.reason}]" if r.reason else "") + tail
                for f in r.findings for label, _, text in [f.what.partition(": ")]]
    if ledger_rule:
        hazard = _RULE_HAZARDS[r.rule]
        what = "; ".join(f"{f.count} x {f.what}" for f in sorted(r.findings, key=lambda f: f.what))
        return [f"{place}: {HAZARD_STATES[hazard]}: {what}; {r.allowed} declared ({hazard}). "
                f"{r.fix} (docs/internals/LEARNINGS.md)" + tail]
    where = ", ".join(f.where for f in r.findings[:4]) + (", ..." if len(r.findings) > 4 else "")
    text = REFUSAL_TEXT[r.rule].format(n=r.count, declared=r.allowed, where=where)
    fix = f"\n    fix: {r.fix}" if r.fix else ""
    return [f"{place}: {text} [checker rule {r.rule}: at {where}]{fix}{tail}"]


def read_notices(built: Built) -> list:
    """EVERY notice of the experiment's build, in order (the checker's reader of the lines nvcc printed beside it); none where the build
    left no notices."""
    return checked.checker().ledgers.read_notices(built.text("ptxas")) if notices(built).exists() else []


def notice_report(built: Built) -> list[str]:
    """THE REPORT: the notices a row accepts by default (`SILENT_RULES` apart), one line a row with its count, printed with the run and blocking
    nothing."""
    ledgers = checked.checker().ledgers
    ledger = checked.notice_ledger()
    found: dict[int, tuple] = {}
    for n in read_notices(built):
        row = ledgers.row_of(ledger, n)
        if row is not None and row.allow is None and row.rule not in SILENT_RULES:
            found.setdefault(id(row), (row, []))[1].append(n)
    unplaced = " in function '{}'"
    return [f"  {row.tool} {row.code or ''}: {len(ns)} x in {len({n.function or n.where or 'the build' for n in ns})} place(s): "
            f"{row.text.replace(unplaced, '')} -- {row.reason}" for row, ns in found.values()]


def held_rules(experiment: str) -> set[str]:
    """The checker's rules an experiment is held to: the steps' and the calls' in every experiment, `loop_convergence` too (in the
    budgeted kernels only, for an experiment in `_PRE_TIMELINE`), and past `_PRE_TIMELINE` the rest -- `wait_after_issue` past `_PRE_WAIT`."""
    names = {"step_port", "step_work", "step_branches", "step_conversion", "step_global", "convergence_call", "loop_convergence"}
    if experiment not in _PRE_TIMELINE:
        names |= {"load_in_trip", "store_reload", "store_unfenced", "clock_uniform", "step_rolled",
                  "step_serialized", "accumulator_moved", "wait_all_with_work"}
        if experiment not in _PRE_WAIT:
            names.add("wait_after_issue")
    return names


def model_of(built: Built) -> list:
    """The checker's model of every kernel of the experiment (named by the toolkit's demangled names, the form the lab's patterns are
    of), read off the texts the graph's disassemblers wrote."""
    return checked.kernels_in(built.text("sass"), built.text("usage"), built.text("graph"), built.names)


def checker_verdict(built: Built, expected: list[dict], budgeted: set[str]) -> tuple[list[str], list[str], str]:
    """What the checker refuses of the build (of its unit, where `built` is one): the rules the experiment is held to (`held_rules`)
    over every kernel and every notice of the build against the ledger -- under the declarations its expectations translate to; the
    kernels with tensor steps (demangled), which a bound declares of (`bound_failures`); and THE STATIC MANIFEST the judgment read
    (warpline's `warpline-manifest/1`, its file's text: `checked.manifest`), which the unit's check writes."""
    experiment = built.name
    names = held_rules(experiment)
    held = experiment not in _PRE_TIMELINE
    kernels = model_of(built)
    path = experiments().get(experiment)
    reasons = declared_reasons(path.read_text()) if path else {}
    declarations = load_declarations(expected, reasons)
    found = checked.manifest(kernels, names, notices=read_notices(built))
    refusals = checked.judge(found, declarations, guidance(), checked.checks(sum_entries(expected, reasons)))
    refusals = [r for r in refusals if held or r.rule != "loop_convergence" or r.kernel in budgeted]
    return ([line for r in refusals for line in render_refusal(r, experiment)], [k.demangled for k in kernels if k.regions],
            checked.manifest_text(found))


def kernels(built: Built) -> dict[str, dict]:
    """Per kernel (demangled): its opcode counts, registers and local bytes."""
    ops: dict[str, Counter] = {}
    current = None
    readers = checked.checker().readers
    for line in built.text("sass").splitlines():
        if m := readers.FUNCTION.match(line):
            current = m.group(1)
            ops[current] = Counter()
        elif current and (m := readers.INSTRUCTION.match(line)):
            ops[current][m.group(3)] += 1
    regs: dict[str, dict] = {}
    name = None
    for line in built.text("usage").splitlines():
        if m := re.search(r"Function (\S+):", line):
            name = m.group(1)
        elif name and (m := re.search(r"REG:(\d+).*LOCAL:(\d+)", line)):
            regs[name] = {"regs": int(m.group(1)), "local": int(m.group(2))}
    names = built.demangle(list(ops))
    return {names[k]: {"ops": dict(v), **regs.get(k, {})} for k, v in ops.items()}


def count(ops: dict[str, int], prefixes: str) -> int:
    """The instructions whose opcode starts with one of `prefixes` (`|`-separated alternatives: ptxas may spell one
    operation two ways, an integer add as `IADD3` or as `IMAD.IADD` on the FMA pipe)."""
    return sum(n for op, n in ops.items() if any(op.startswith(p) for p in prefixes.split("|")))


#: KERNEL_STANDARDS section 29's debts (`lab_verified.py`, the one statement the timing session's entry holds too)
_PRE_29 = lab_verified.PRE_29


#: THE LEARNINGS' DEBTS (docs/internals/LEARNINGS.md): the experiments written before an experiment's header had to
#: state its TIMELINE and every kernel's loops were held to the checker's hazards (`HAZARD_RULES`); each is held to them when it is next
#: changed, and the list only shrinks
_PRE_TIMELINE = {"byte_expand", "cluster_sum", "collective_branch",
                 "reg_trade", "state_move", "wgmma_rate"}
#: KERNEL_STANDARDS 29.16's DEBTS: the experiments, past the learnings' debts, whose kernels wait on a commit group
#: straight after its steps; each is held to `WAIT_AFTER_ISSUE` when it is next changed, and the list only shrinks
_PRE_WAIT = {"clock_time", "pool_fill", "readout_role", "stamp_cost",
             "state_image", "wgmma_width"}
#: a warp collective after the `?` of a statement's conditional: only the lanes the condition takes reach it
_SELECTED = re.compile(r"\?[^;{}]*\b__(?:shfl\w*|reduce_\w+|ballot|any|all)_sync\s*\(")


def collective_selected(path: Path) -> list[int]:
    """The lines of an experiment's source where a warp collective is an operand of a conditional: a full-mask
    collective that only some lanes reach hangs its warp (docs/internals/LEARNINGS.md, shuffle-under-lane)."""
    text = re.sub(r"//[^\n]*", "", path.read_text())
    return [text.count("\n", 0, m.start()) + 1 for m in _SELECTED.finditer(text)]


#: A HOST STOPWATCH in an experiment's source: a launch's time is the timing session's alone (`Bench::timed`,
#: docs/internals/tools/lab.md#timed), never an event pair or a host clock the experiment reads itself
_STOPWATCH = re.compile(r"\bcudaEventElapsedTime\s*\(|\bstd::chrono::\w*clock::now\s*\(|\b(?:clock_gettime|gettimeofday)\s*\(")


def host_stopwatch(path: Path) -> list[int]:
    """The lines of an experiment's source that read a host stopwatch: a launch timed by the experiment itself, the bare
    clock the timing session replaces (docs/internals/tools/lab.md#timed)."""
    text = re.sub(r"//[^\n]*", "", path.read_text())
    return [text.count("\n", 0, m.start()) + 1 for m in _STOPWATCH.finditer(text)]


def timeline(path: Path) -> bool:
    """Whether the experiment's header comment states its TIMELINE: each phase's stream, and which load is a stage
    ahead of which use (KERNEL_STANDARDS section 32, written before the kernel)."""
    head = []
    for line in path.read_text().splitlines():
        if not line.startswith("//"):
            break
        head.append(line)
    return any("TIMELINE:" in line for line in head)


def disassembled(built: Built) -> dict[str, list[tuple[int, str, str]]]:
    """Per kernel (mangled): its instructions as (address, opcode, line)."""
    code: dict[str, list[tuple[int, str, str]]] = {}
    current = None
    readers = checked.checker().readers
    for line in built.text("sass").splitlines():
        if m := readers.FUNCTION.match(line):
            current = m.group(1)
            code[current] = []
        elif current and (m := readers.INSTRUCTION.match(line)):
            code[current].append((int(m.group(1), 16), m.group(3), line))
    return code


#: THE OPCODE TABLE, warpline's one (`warpline.checker.model.INSTRUCTION_CLASSES`): class -> opcode prefixes
TABLE = checked.checker().model.INSTRUCTION_CLASSES
#: the warpgroup steps among the table's tensor steps: the asynchronous ones
WGMMA = tuple(op for op in TABLE["tensor"] if op.endswith("GMMA"))

#: an instruction's operands
OPERANDS = re.compile(r"^\s*/\*[0-9a-f]+\*/\s+(?:@!?U?P\w+\s+)?[A-Z0-9_.$]+\s+(.*?)\s*;")
#: the opcodes whose first operand is read, not written
READS_FIRST = ("ST", "BRA", "RED", "ATOM", "BSSY", "BSYNC", *WGMMA, "ISETP", "FSETP", "CALL", "EXIT", "NOP", "BAR")


#: WORK OF SUBSTANCE (WAIT_AFTER_ISSUE, KERNEL_STANDARDS 29.16): what a warp can usefully do while its tensor steps
#: run -- memory loads and stores (generic, global, shared, local; the matrix forms; atomics and reductions), other
#: asynchronous issues (`LDGSTS`, the bulk copies `UBLKCP`/`UBLKRED`, the tensor-memory-access `UTMA*`) and barrier
#: arrivals (`SYNCS.ARRIVE`, `BAR.ARV`). NOT work: the commit (it is no instruction -- the `gsb0` flag on a group's
#: last `HGMMA`), `WARPGROUP.ARRIVE`, `LDC`, register moves, address and predicate arithmetic, or the wait's setup.
SUBSTANCE = re.compile(r"^(?:LDG(?!DEPBAR)|LDS|LDL|LD\b|STG|STS|STL|ST\b|ATOM|RED|UBLK|UTMA|SYNCS\.ARRIVE|BAR\.ARV)")
#: the loads and the stores among them, for the report's classes (the rest are asynchronous issues and arrivals)
LOADS = re.compile(r"^(?:LDG(?!DEPBAR|STS)|LDS|LDL|LD\b)")
STORES = re.compile(r"^(?:STG|STS|STL|ST\b|ATOM|RED)")
#: where a straight-line scan stops: a branch, a call or exit, a barrier, a tensor issue or another wait
STOPS = ("BRA", "BSYNC", "BREAK", "JMP", "EXIT", "RET", "CALL", "BAR", "SYNCS", "WARPGROUP", "HGMMA", "IGMMA")
#: a tensor wait, and the count of groups it leaves in flight (`wgmma.wait_group N`)
TENSOR_WAIT = re.compile(r"^WARPGROUP\.DEPBAR\.LE\b.*?,\s*(0x[0-9a-f]+)")


def _operands(line: str) -> str:
    return m.group(1) if (m := OPERANDS.match(line)) else ""


def tensor_waits(body: list[tuple[int, str, str]]) -> list[tuple[int, int]]:
    """A kernel's tensor waits as (index in `body`, groups left in flight)."""
    return [(i, int(m.group(1), 16)) for i, (_, op, line) in enumerate(body)
            if op.startswith("WARPGROUP.DEPBAR") and (m := TENSOR_WAIT.match(f"{op} {_operands(line)}"))]


#: a step's shape, accumulator type and first register (`HGMMA.64x16x16.F32.BF16 R24, ...`: the opcode's `x`s are
#: past the opcode warpline's `readers.INSTRUCTION` groups, so the step's operands are read from its line here)
STEP_SHAPE = re.compile(r"\b[HI]GMMA\.64x(\d+)x\d+\.(F16|F32|S32)\S*\s+R(\d+)")


def accumulators(line: str) -> set[int]:
    """The registers a step writes: its first operand and the run its shape fills (m64 nN: N/2 words a thread, N/4
    for a half-precision accumulator); none for a step whose line this does not read (`wait_candidates` then
    reports no candidates)."""
    m = STEP_SHAPE.search(line)
    if not m:
        return set()
    first = int(m.group(3))
    return set(range(first, first + int(m.group(1)) // (4 if m.group(2) == "F16" else 2)))


def touched(op: str, operands: str) -> set[int]:
    """The registers an instruction names, each widened to the run its operand width reaches (`.64`, `.WIDE`: two;
    `.128`: four) -- more than it touches, never less, so a candidate is never one that touches an accumulator."""
    width = 4 if ".128" in op else 2 if (".64" in op or "WIDE" in op) else 1
    return {int(r) + j for r, pair in re.findall(r"\bR(\d+)(\.64)?", operands) for j in range(max(width, 2 if pair else 1))}


def wait_candidates(body: list[tuple[int, str, str]], i: int) -> tuple[Counter, str]:
    """The instructions after the tensor wait at `body[i]`, in straight-line code up to the next stop (`STOPS`), that
    touch none of the registers the waited steps write -- nor read one a toucher wrote -- counted by class (`loads`,
    `stores`, `async` issues, `other` arithmetic); and what ended the scan. The steps are the `HGMMA`s since the
    previous wait in address order. Loads after a toucher's store are not counted: memory is not traced."""
    start = max((j for j in range(i) if body[j][1].startswith("WARPGROUP.DEPBAR")), default=-1)
    tainted: set[int] = set()
    for _, op, line in body[start + 1:i]:
        if op.startswith(WGMMA):
            if not (found := accumulators(line)):
                return Counter(), "an unread step"
            tainted |= found
    classes, stored = Counter(), False
    for _, op, line in body[i + 1:]:
        if op.startswith(STOPS):
            return classes, op.split(".")[0]
        operands = _operands(line)
        regs = touched(op, operands)
        written = set() if op.startswith(READS_FIRST) else touched(op, operands.split(",")[0])
        if regs & tainted:
            tainted |= written
            stored |= bool(STORES.match(op))
            continue
        if LOADS.match(op) and stored:
            continue
        classes["loads" if LOADS.match(op) else "stores" if STORES.match(op) else
                "async" if SUBSTANCE.match(op) else "other"] += 1
    return classes, "end"


#: the wait report's caps: the lines a kernel's distinct waits take, and the groups of kernels with the same lines
REPORT_LINES, REPORT_GROUPS = 6, 16


def waits_report(built: Built) -> list[str]:
    """THE ADVISORY: per kernel (grouped by identical lines, a count each; at most `REPORT_LINES` lines a kernel and `REPORT_GROUPS` groups of kernels), each tensor
    wait's candidates to precede it -- what follows the wait in straight-line code, reads none of the registers the
    waited steps write, and could be issued before the wait (`wait_candidates`). Never a refusal."""
    code = disassembled(built)
    names = built.demangle(list(code))
    groups: dict[tuple, list[str]] = {}
    for mangled, body in code.items():
        rows = Counter()
        for i, left in tensor_waits(body):
            classes, stop = wait_candidates(body, i)
            what = ", ".join(f"{n} {c}" for c, n in classes.items()) or "none"
            rows[f"wait({left}): {sum(classes.values())} candidates ({what}) before {stop}"] += 1
        if rows:
            groups.setdefault(tuple(sorted(rows.items())), []).append(names[mangled])
    out = []
    for rows, kernels_ in list(groups.items())[:REPORT_GROUPS]:
        out.append(f"  {kernels_[0]}" + (f"  (and {len(kernels_) - 1} kernels with the same lines)" if kernels_[1:] else ""))
        shown = sorted(rows, key=lambda r: -r[1])
        out += [f"    {line}" + (f"  x{n}" if n > 1 else "") for line, n in shown[:REPORT_LINES]]
        if len(shown) > REPORT_LINES:
            out.append(f"    ... {len(shown) - REPORT_LINES} more distinct waits")
    if len(groups) > REPORT_GROUPS:
        out.append(f"  ... {len(groups) - REPORT_GROUPS} more groups of kernels")
    return out


def steps_report(built: Built) -> list[str]:
    """THE ADVISORY: per kernel with tensor steps (kernels with the same lines grouped, a count each; at most
    `REPORT_GROUPS` groups), two lines: the bytes a step puts through the shared-memory port (its own operands and the
    shared loads and stores of its region; wavefronts are those bytes / 128, rounded up) and the instructions a thread
    executes a step, by class -- the figures of the checker's `step_port` and `step_work` rules, read over each of the
    kernel's regions (a kernel with several prints their range and the figures of the region with the most). Bounded by
    `STEP_PORT` and `STEP_WORK` where declared; never a refusal where not."""
    steps = checked.checker().steps
    groups: dict[tuple, list[str]] = {}
    for kernel in model_of(built):
        rows = [steps.figures(r) for r in kernel.regions]
        if not rows:
            continue
        many = f" over {len(rows)} regions; the most is" if len(rows) > 1 else ""
        if any(f.unread for f in rows):
            port = "port: a step this does not read"
        else:
            lo, hi = min(f.port for f in rows), max(f.port for f in rows)
            top = max(rows, key=lambda f: f.port)
            span = f"{lo:,}-{hi:,}" if lo != hi else f"{hi:,}"
            waves = f"{-(-lo // steps.WAVEFRONT)}-{-(-hi // steps.WAVEFRONT)}" if lo != hi else f"{-(-hi // steps.WAVEFRONT)}"
            port = (f"port: {span} B a step ({waves} wavefronts){many} operands {top.operands:,} + shared {top.shared:,}"
                    f"{f' (x {steps.WARPS} warps)' if top.shared else ''}")
        lo, hi = min(f.instructions for f in rows), max(f.instructions for f in rows)
        top = max(rows, key=lambda f: f.instructions)
        by = ", ".join(f"{c} {n}" for c, n in sorted(top.work.items(), key=lambda cn: -cn[1]))
        work = f"work: {f'{lo}-{hi}' if lo != hi else hi} instructions a step{many} {by}"
        groups.setdefault((port, work), []).append(kernel.demangled)
    out = []
    for lines, kernels_ in list(groups.items())[:REPORT_GROUPS]:
        out.append(f"  {kernels_[0]}" + (f"  (and {len(kernels_) - 1} kernels with the same lines)" if kernels_[1:] else ""))
        out += [f"    {line}" for line in lines]
    if len(groups) > REPORT_GROUPS:
        out.append(f"  ... {len(groups) - REPORT_GROUPS} more groups of kernels")
    return out


def unit_check(built: Built, table: dict[str, dict], expected: list[dict]) -> tuple[list[str], list[str], str]:
    """THE CHECKS OF ONE UNIT'S KERNELS (`built` a unit, or the whole experiment): each count the experiment expects of a kernel here,
    every hazard the checker's rules find in these kernels past what it declares, every notice of the unit's build allowed by the
    ledger (local memory is the toolkit's own warning there), and the budgets of its MMA kernels -- the failures, the kernels with
    tensor steps and the unit's static manifest (`checker_verdict`). What is of the experiment whole, a declaration that matches none
    of its kernels and its source's own checks, is `experiment_check`'s."""
    failures = []
    experiment = built.name
    budgeted = {k for b in budgets(built.binary) for k in table if re.search(b["kernel"], k)}
    refused, stepped, found = checker_verdict(built, expected, budgeted)
    failures += refused
    if experiment not in _PRE_29:
        stated = budgets(built.binary) + budgets(built.binary, "exempt")
        for k, info in table.items():
            if count(info["ops"], "|".join(WGMMA)) and any(re.search(b["kernel"], k) for b in budgets(built.binary)):
                failures.append(f"{k}: a budgeted wgmma kernel -- its per-MMA divisor is read from counters the "
                                "hopper model does not name yet (owed with that model): state `Bench::exempt`")
            if count(info["ops"], "|".join(TABLE["tensor"])) and not any(re.search(b["kernel"], k) for b in stated):
                failures.append(f"{k}: an MMA kernel with no instruction budget (KERNEL_STANDARDS 29: `Bench::budget` "
                                "-- `HMMA` and `IMMA` kernels -- or `Bench::exempt` with its reason)")
    return failures, stepped, found


def experiment_check(built: Built, expected: list[dict], kernels: list[str], stepped: list[str]) -> list[str]:
    """THE CHECKS OF THE EXPERIMENT WHOLE, over every unit's `kernels` and `stepped` ones (demangled): each count it expects names a
    kernel, each bound one with tensor steps (`bound_failures`), its source reads no host stopwatch (`host_stopwatch`), states its
    TIMELINE and takes no collective as an operand of a conditional."""
    failures = [f"no kernel matches {e['kernel']!r}" for e in expected
                if e["op"] not in HAZARDS and not any(re.search(e["kernel"], k) for k in kernels)]
    failures += bound_failures(expected, stepped)
    experiment = built.name
    for at in host_stopwatch(experiments()[experiment]):
        failures.append(f"{experiment}: line {at}: a host stopwatch -- a launch's time is a timed row, `Bench::timed`, which the "
                        "timing session calls interleaved on its one stopwatch (docs/internals/tools/lab.md#timed)")
    if experiment not in _PRE_TIMELINE:
        if not timeline(experiments()[experiment]):
            failures.append(f"{experiment}: its header states no TIMELINE -- each phase's stream and which load is a "
                            "stage ahead of which use, written before the kernel (docs/internals/LEARNINGS.md)")
        for at in collective_selected(experiments()[experiment]):
            failures.append(f"{experiment}: line {at}: a warp collective is an operand of a conditional -- every "
                            "lane takes it, and the select follows (docs/internals/LEARNINGS.md)")
    return failures


def check(built: Built, table: dict[str, dict]) -> list[str]:
    """Every expectation the experiment declares, every hazard the checker's rules find in its kernels past what it declares, every
    notice of its build allowed by the ledger, and the project's own checks of its source (`unit_check` over the whole experiment, then
    `experiment_check`): the failures, empty when it may run."""
    expected = expectations(built.binary)
    failures, stepped, _ = unit_check(built, table, expected)
    return failures + experiment_check(built, expected, list(table), stepped)


def budgets(binary: Path, kind: str = "budget") -> list[dict]:
    """The instruction budgets the experiment states (`Bench::budget`: kernel regex, opcode class, max per MMA), or
    with `kind="units"` each kernel's units (`Bench::units`)."""
    return [e for e in stated(binary) if e["lab"] == kind]


def _plain(name: str) -> str:
    """A kernel's name as both demanglers can agree on it: no return type, namespaces, casts or parameters."""
    name = re.sub(r"^void\s+", "", name)
    name = name[:name.index(">(") + 1] if ">(" in name else name.split("(")[0]
    return re.sub(r"\s+", "", re.sub(r"\((int|bool|unsigned int|long)\)", "", re.sub(r"\b\w+::", "", name)))


#: the instanced metric the instruction budget reads: executed instructions by opcode (the run manifest's
#: `instances/sass__inst_executed_per_opcode/<OPCODE>`)
PER_OPCODE = "sass__inst_executed_per_opcode"


def launches_of(launches: list[tuple[str, int, str]]) -> list[dict]:
    """EVERY LAUNCH'S COUNTERS, in the order the launches ran: `profiled`'s launches, each its kernel (ncu's name), its
    ordinal among that kernel's launches and the counters its run manifest holds. A record keeps them beside its
    per-kernel summary, so the rows that launch one kernel (one instantiation over several cells, grids or variants:
    decode's alternating and dense rows) stay apart in it, each launch read by its place in the run (`Bench` runs each
    variant's warm-up and repetitions in turn)."""
    return [{"kernel": kernel, "launch": launch,
             "counters": {m: float(v) for m, v in json.loads(text)["places"][0]["figures"].get("counters", {}).items()}}
            for kernel, launch, text in launches]


def counters_of(binary: Path, extra: list[str]) -> tuple[dict[str, dict], list[tuple[str, int, str]]]:
    """Per kernel (`_plain` name), its first launch's standard counters (docs/internals/tools/pipe_counters.md):
    `pipe_counters.short`'s names and `opcodes` (executed instructions by opcode), read from its run manifest
    (`profiled`); and `profiled`'s launches (each its kernel, its ordinal and its run manifest as warpline wrote it), whose
    counters the record keeps launch by launch (`launches_of`). The first launch is the budget's (`over_budget`): an instantiation's executed instructions a unit are
    its code's, and a row whose launches of one kernel differ is read from `launches`. A metric this card or this profiler
    does not collect is absent from the manifest: `pipe_counters.short` holds it 0, and the launch's `uncollected` names
    it, so a record and a report tell that zero from a measured one."""
    metrics = [PER_OPCODE, *pipe_counters.metric_names()]
    launches = profiled(binary, metrics, ["--reps", "1", *extra])
    found = {}
    for kernel, launch, text in launches:
        if launch or _plain(kernel) in found:
            continue
        figures = json.loads(text)["places"][0]["figures"]
        values = figures.get("counters", {})
        c = pipe_counters.short(values)
        c["uncollected"] = sorted(m for m in metrics if m not in values)
        c["opcodes"] = {op: float(n) for op, n in figures.get("instances", {}).get(PER_OPCODE, {}).items()}
        found[_plain(kernel)] = c
    return found, launches


def executed_classes(raw: dict[str, dict], units: dict[str, float] | None = None) -> dict[str, dict[str, float]]:
    """Per kernel, each opcode class's executed instructions per tensor-pipe instruction, and its shared-memory
    wavefronts and bank conflicts per tensor-pipe instruction (`_wavefronts`, `_conflicts`); a kernel with no MMAs that
    declares its units (`Bench::units`, by `_plain` name in `units`), per unit."""
    found = {}
    for k, c in raw.items():
        n = per_unit(c, k, units)
        per: dict[str, float] = {}
        for op, v in c["opcodes"].items():
            kind = checked.checker().model.instruction_class(op)
            per[kind] = per.get(kind, 0.0) + v / n
        per["_wavefronts"] = c["wavefronts"] / n
        per["_conflicts"] = c["conflicts"] / n
        found[k] = per
    return found


def per_unit(c: dict, kernel: str, units: dict[str, float] | None) -> float:
    """What a kernel's counts (summed over its SMs) are divided by: its tensor-pipe instructions, else its declared
    units, else its SMs (a launch an SM)."""
    return c["hmma"] + c["imma"] or (units or {}).get(kernel, 0.0) or pipe_counters.sms(c)


def _num(v: float) -> str:
    return f"{v:,.0f}" if abs(v) >= 1000 else f"{v:.2f}"


def counters_report(raw: dict[str, dict], units: dict[str, float]) -> None:
    """Every kernel's standard counters, printed (KERNEL_STANDARDS §29.14): the profiler's own busy share of each pipe
    over the elapsed cycles, L2 sectors a unit and the three largest stall reasons."""
    for k, c in raw.items():
        n = per_unit(c, k, units)
        unit = "MMA" if c["hmma"] + c["imma"] else "unit" if k in units else "launch"
        print(f"  counters, a {unit} an SM: {k[:110]}")
        if c.get("uncollected"):
            print(f"    NOT COLLECTED on this card, read as 0 below: {', '.join(c['uncollected'])}")
        stalls = sorted(c["stalls"].items(), key=lambda kv: -kv[1])[:3]
        print(f"    busy, % of elapsed: issue {c['busy_issue']:.0f}  alu {c['busy_alu']:.0f}  fma {c['busy_fma']:.0f} "
              f"(heavy {c['busy_fmaheavy']:.0f})"
              f"  | L2 sectors read {_num(c['l2_read'] / n)} write {_num(c['l2_write'] / n)}"
              f"  | stalled: " + ", ".join(f"{r} {v:.0f}%" for r, v in stalls))


def over_budget(binary: Path, table: dict[str, dict], raw: dict[str, dict], units: dict[str, float]) -> list[str]:
    """KERNEL_STANDARDS sections 29-30: each budgeted kernel's executed instructions per MMA by class, and its
    shared-memory wavefronts per MMA (the class `wavefronts`), against its stated budget, printed; those over it."""
    stated = budgets(binary)
    if not stated:
        return []
    measured = executed_classes(raw, units)
    over = []
    for k in table:
        mine = [b for b in stated if re.search(b["kernel"], k)]
        if not mine:
            continue
        per = measured.get(_plain(k), {})
        unit = "unit" if _plain(k) in units else "MMA"
        print(f"  budget, instructions a {unit}: {k[:110]}")
        for b in mine:
            got = per.get("_wavefronts" if b["class"] == "wavefronts" else b["class"], 0.0)
            #: a slack for once-a-kernel setup and rounding: 3% and 0.02 an MMA
            flag = "OVER" if got > b["max"] * 1.03 + 0.02 else "ok"
            print(f"    {b['class']:<16} {got:6.2f}  budget {b['max']:6.2f}  {flag}")
            if flag == "OVER":
                over.append(f"{k[:80]}: {b['class']} {got:.2f} > {b['max']:.2f}")
        print(f"    {'total':<16} {sum(v for c, v in per.items() if not c.startswith('_')):6.2f}"
              f"   shared-memory wavefronts {per.get('_wavefronts', 0.0):.2f}"
              f" ({per.get('_conflicts', 0.0):.2f} of them bank conflicts)")
    return over


def declared(binary: Path, table: dict[str, dict]) -> dict[str, float]:
    """Each kernel's units (`Bench::units`) by `_plain` kernel name."""
    return {_plain(k): float(u["n"]) for k in table for u in budgets(binary, "units") if re.search(u["kernel"], k)}


def quiet() -> int:
    """The lowest GPU utilization over three looks: another consumer time-slices every kernel and inflates cycles."""
    looks = []
    for _ in range(3):
        looks.append(utilization())
        time.sleep(0.2)
    return min(looks)


def summarize(samples: list[float]) -> dict:
    lo, hi = min(samples), max(samples)
    return {"median": statistics.median(samples), "min": lo, "max": hi,
            "unstable": len(samples) > 1 and lo > 0 and hi / lo > SPREAD}


def inputs(name: str) -> tuple[list[str], dict[str, str]]:
    """The experiment's inputs: `<name>.inputs.py`, if it has one, writes them into the scratch space; the binary's
    extra arguments and each file's digest."""
    script = EXPERIMENTS / f"{name}.inputs.py"
    if not script.exists():
        return [], {}
    directory = scratch("lab") / "inputs" / name
    directory.mkdir(parents=True, exist_ok=True)
    spec = importlib.util.spec_from_file_location(f"{name}_inputs", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    files = module.write(directory)
    digests = {f: hashlib.sha256((directory / f).read_bytes()).hexdigest()[:16] for f in files}
    return ["--inputs", str(directory)], digests


def page(name: str, instance: str) -> int:
    """Regenerate an experiment's page's measured section from its record: `measure/lab/pages/<name>.py`'s `write`."""
    script = LAB / "pages" / f"{name}.py"
    if not script.exists():
        print(f"lab: no page generator for {name!r}: `measure/lab/pages/{name}.py` does not exist")
        return 1
    sys.path.insert(0, str(script.parent))  #: the generators' one lookup, `_record.py`, is beside them
    spec = importlib.util.spec_from_file_location(f"{name}_page", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for written in module.write(ROOT, _pinned().root(), instance):
        print(f"wrote {written.relative_to(ROOT)}")
    return 0


def _task(command: list[str], timeout: int | None, what: str, env: dict | None = None) -> str:
    """A device run's command, its stdout returned; killed at `timeout` seconds with every process it started (its own
    session: under `warpline run` the experiment is the runner's child). A run that fails or is killed is refused after its
    own words (`said`)."""
    proc = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env,
                            start_new_session=True)
    try:
        out, err = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        out, err = proc.communicate()
        said(out, err)
        raise SystemExit(f"lab: {what} was killed at {timeout} s") from None
    if proc.returncode:
        said(out, err)
        raise SystemExit(f"lab: {what} exited {proc.returncode}")
    return out


def warpline_run(instruments: list[str], binary: Path, args: list[str], timeout: int | None) -> tuple[Path, str]:
    """THE RUN, warpline's (`warpline run`, docs/internals/tools/lab.md#warpline-run): the experiment's binary run once under
    the instruments (`--stamps`, `--profile SPEC`), into a run directory of its own under the scratch space; the directory
    (its records, the profiler's pages) and the experiment's stdout. warpline is the pinned module's package, which the run
    target hands in (`FSLA_WARPLINE_PYTHON`); the profiler is the pinned Nsight Compute, which warpline finds by `CUDA_HOME`."""
    package = _dev_config().warpline_python()
    if package is None:
        raise SystemExit("lab: a device run is `warpline run`'s, and warpline's package is not here: build the experiment's row "
                         "(`bazel build //measure/lab:<name>.run`)")
    #: a directory of this run's own, which the runner makes (it refuses one that holds anything)
    out = scratch("lab") / "runs" / f"{binary.name}.{os.getpid()}.{time.time_ns()}"
    env = {**os.environ, "PYTHONPATH": package}
    if "--profile" in instruments:
        env["CUDA_HOME"] = str(Path(ncu()).parent)
    stdout = _task([sys.executable, "-m", "warpline", "run", *instruments, "-o", str(out), "--", str(binary), *args],
                   timeout, f"{binary.name} under `warpline run`", env)
    return out, stdout


#: THE PROFILED RUN'S CLOCK: the profiler leaves the clocks as they are (warpline's `clock-control=none`): the row's
#: action needs `gpu_clock_lock`, so its worker holds the card's clock for it, and the profiler's own lock is refused
#: where the host lets no process set the clocks
PROFILE_CLOCK = "clock-control=none"


def profiled(binary: Path, metrics: list[str], args: list[str]) -> list[tuple[str, int, str]]:
    """THE PROFILED RUN: the experiment under `warpline run --profile <metrics>` (every launch after its set-up is in its
    region, `lab.cuh`'s `Bench`), and every launch's run manifest: `(kernel name, its ordinal among the kernel's launches,
    the manifest's text)` in the order the launches ran (`perf_run.write_manifests`). An experiment that states `traces`
    (`Bench::traces`) runs under `--stamps` too, the records its traced rows write unread here. The run's directory is
    removed once they are read."""
    traces = any(e["lab"] == "traces" for e in stated(binary))
    out, _ = warpline_run(["--profile", ",".join([*metrics, PROFILE_CLOCK]), *(["--stamps"] if traces else [])], binary,
                          args, None)
    env = {**os.environ, "PYTHONPATH": _dev_config().warpline_python()}
    found = [(kernel, launch, path.read_text())
             for kernel, launch, path in perf_run.write_manifests(out, out / "manifests", env)]
    shutil.rmtree(out)
    return found


def execute(binary: Path, reps: int, extra: list[str], timeout: int, traces: bool = False) -> tuple[dict, list[dict]]:
    """The experiment's device line and its results, each with its samples summarized; killed at `timeout` seconds
    (KERNEL_STANDARDS: device code runs under a kill timeout). An experiment that states `traces` (`Bench::traces`) runs
    under `warpline run --stamps` (`warpline_run`), and its traced rows are the records it wrote into the run, in the
    order of their names (`row000`, `row001`, ...: the order they ran); any other runs as itself (a run that writes no
    record is refused by the runner). A run that fails or is killed is refused after its own words."""
    args = ["--reps", str(reps), *extra]
    if traces:
        out, stdout = warpline_run(["--stamps"], binary, args, timeout)
    else:
        out, stdout = None, _task([str(binary), *args], timeout, binary.name)
    device, results = {}, []
    for line in stdout.splitlines():
        if not line.startswith('{"lab"'):
            continue
        item = json.loads(line)
        if item["lab"] == "device":
            device = item
        elif item["lab"] == "result":
            results.append({**item, **summarize(item["samples"])})
        elif item["lab"] in ("check", "unchecked"):
            device.setdefault("_checks", []).append(item)
        elif item["lab"] == "timed":
            device.setdefault("_timed", []).append({k: v for k, v in item.items() if k != "lab"})
    if out is not None:
        for path in sorted((out / "records").glob("*.record.json")):
            record = json.loads(path.read_text())
            device.setdefault("_traces", []).append({"variant": record.get("variant"), "record": record})
        shutil.rmtree(out)
    return device, results


def said(stdout: str | bytes | None, stderr: str | bytes | None) -> None:
    """A failed run's own words, printed: its stdout and its stderr whole. A killed run's output is bytes, whatever the run
    asked for."""
    for text in (stdout, stderr):
        text = text.decode(errors="replace") if isinstance(text, bytes) else text or ""
        for line in text.splitlines():
            print(line)


def unverified(name: str, device: dict, results: list[dict]) -> list[str]:
    """KERNEL_STANDARDS section 29 over the run's results and its timed rows (`lab_verified.unverified`, the rule the timing
    session's entry holds a timed row to)."""
    rows = [*results, *device.get("_timed", [])]
    return lab_verified.unverified(name, device.get("_checks", []), [r["name"] for r in rows])


#: the library's sources, the lab's own headers (`measure/lab/*.cuh`, which an experiment includes and which include the library's)
#: and the kernels' budget files (KERNEL_STANDARDS #stepped)
LIBRARY = ROOT / "csrc" / "fsla" / "src"
LAB_HEADERS = ROOT / "measure" / "lab"
BUDGETS = ROOT / "tools" / "budgets"
#: the library's shared primitives (KERNEL_STANDARDS section 32.6, `common/atoms/*.cuh` and `common/*.cuh`): a header under it is no
#: kernel's component
COMMON = "common/"
_INCLUDE = re.compile(r'^\s*#include\s+"([^"]+\.cuh)"', re.M)
_ROLE = re.compile(r"\b\w+_role\s*\(")


def library_headers(source: str) -> list[str]:
    """The library headers an experiment's `source` compiles, in the order first included: its own includes of the library and
    those of the lab's headers it includes, followed (`carry_harness.cuh` includes the carry's CTA)."""
    out: list[str] = []
    seen: set[str] = set()

    def walk(text: str) -> None:
        for inc in _INCLUDE.findall(text):
            if inc in seen:
                continue
            seen.add(inc)
            if (LIBRARY / inc).is_file():
                out.append(inc)
            elif (LAB_HEADERS / inc).is_file():
                walk((LAB_HEADERS / inc).read_text())

    walk(source)
    return out


def composed(source: str) -> list[str]:
    """KERNEL_STANDARDS #stepped: the library headers an experiment's source compiles that make its kernel COMPOSED -- a
    header whose kernel has a budget file (`tools/budgets/<stem>.json`) or that defines more than one role (`<name>_role(`
    functions), with why."""
    out = []
    for inc in library_headers(source):
        header = LIBRARY / inc
        stem = header.stem
        if (BUDGETS / f"{stem}.json").is_file():
            out.append(f"{inc} (its budget tools/budgets/{stem}.json)")
        elif len(set(_ROLE.findall(header.read_text()))) > 1:
            out.append(f"{inc} (its roles)")
    return out


def components(source: str) -> list[str]:
    """KERNEL_STANDARDS section 19 and #stepped-component: the library headers of a kernel's own (outside `common/`, the shared
    primitives) an experiment's source compiles, which make it a component's PART HARNESS."""
    return [inc for inc in library_headers(source) if not inc.startswith(COMMON)]


def unmanifested(name: str, source: str, manifests: list[str]) -> list[str]:
    """KERNEL_STANDARDS #stepped-component: a component's part harness records nothing without its build's STATIC MANIFEST --
    warpline's `warpline-manifest/1`, which its unit's check wrote of the kernels it judged (`checker_verdict`) -- holding a kernel:
    the reasons it is refused (the kernel headers that make it a part harness, and what its manifests lack), or none."""
    headers = components(source)
    if not headers:
        return []
    formats = checked.checker().formats
    kernels, lacks = 0, []
    for text in manifests:
        try:
            kernels += sum(p.kernel for p in formats.loads(text).places)
        except formats.ManifestError as e:
            lacks.append(f"a static manifest warpline does not read: {e}")
    if not manifests:
        lacks.append("no static manifest of its build handed in")
    elif not kernels and not lacks:
        lacks.append("its static manifests hold none of its kernels")
    if not lacks:
        return []
    return [f"{inc} (a kernel's own header: {name} is its component's part harness)" for inc in headers] + lacks


def untraced(name: str, source: str, device: dict) -> list[str]:
    """KERNEL_STANDARDS #stepped: a composed kernel's rows are read by its timeline, so an experiment of one records
    nothing unless it holds traced rows (`Bench::trace`) -- the reasons it is composed where it holds none."""
    if device.get("_traces"):
        return []
    return composed(source)


def declared_timed(device: dict) -> list[dict]:
    """THE TIMED ROWS the run reached (`Bench::timed`, docs/internals/tools/lab.md#timed): each a row's name, unit, the
    figure's divisor, scale and bytes, and whether it resets, in the order reached (a row's ordinal its entry's `row`).
    Their times are the timing session's (`<name>.session`), never this run's."""
    return device.get("_timed", [])


def report(name: str, arch: str, device: dict, results: list[dict], reps: int) -> None:
    if not results:
        print(f"{name} on {device.get('name')} ({arch}): no row read by the kernel's own clocks")
        return
    width = max(len(r["name"]) for r in results)
    print(f"{name} on {device.get('name')} ({arch}), {reps} repetitions -- median [min, max]")
    for r in results:
        flag = "  UNSTABLE" if r["unstable"] else ""
        print(f"  {r['name']:<{width}}  {r['median']:10.3f} [{r['min']:.3f}, {r['max']:.3f}] {r['unit']}{flag}")


def body_of(name: str, arch: str, device: dict, results: list[dict], table: dict, reps: int, utilization: int,
            digests: dict[str, str], counters: dict[str, dict], refused: dict | None, built: dict, blocks: int, *,
            driver: str, date: str) -> dict:
    """THE RUN'S RECORD BODY: what ran (the experiment, its question, the device, driver, toolkit and commit -- `built`, the
    graph's toolkit and the stamp), when (`date`, the timed action's), how (repetitions, the utilization before, the
    inputs' digests, the grid held to `blocks`), the results with their samples and checks, each kernel's registers and
    leading opcodes, and the counters -- or `refused`, the written exception of a host that grants none, in their place."""
    body = {"experiment": name, "question": question(experiments()[name]), "arch": arch, "device": device.get("name"),
            "checks": device.get("_checks", []), "timed": declared_timed(device),
            "driver": driver, "toolkit": built["toolkit"], "git": built["git"], "reps": reps, "date": date,
            "utilization_before": utilization, "inputs": digests, "results": results,
            "kernels": {k: {"regs": v.get("regs"), "ops": dict(Counter(v["ops"]).most_common(12))}
                        for k, v in table.items()},
            "counters": {k: {m: v for m, v in c.items() if m != "opcodes"} for k, c in counters.items()}}
    if refused:
        body["counters_exception"] = refused
    if blocks:
        body["blocks"] = blocks
    return body


def traces_of(device: dict) -> list[str]:
    """THE TRACES (a traced row's timelines, `lab trace`): a warpline record a traced row, in the order the rows ran (the
    record's `variant` its name), each as its file holds it."""
    return [json.dumps(item["record"], separators=(",", ":")) + "\n" for item in device.get("_traces", [])]


#: A ROW'S DEVICE ACTIONS' OUTPUTS (docs/internals/tools/lab.md#rows), each a directory: the timed action's measurement
#: (`TIMED`, its traced rows `trace/row<i>.json` beside it) and the counted action's (`COUNTED`, its profiled launches'
#: run manifests `profile/launch<i>.run.manifest.json`), which `sample` reads
TIMED = "timed.json"
COUNTED = "counted.json"
#: the record's directory of the build's static manifests (`write_row`'s `manifests`), as a perf-cell row's (`tools/perf_run.py`'s)
STATIC = "static"


def _written(directory: Path, prefix: str, texts: list[str], suffix: str) -> list[str]:
    """`texts` written into `directory` as `<prefix><i><suffix>`, in order: their names."""
    names = []
    for i, text in enumerate(texts):
        names.append(f"{prefix}{i}{suffix}")
        (directory / names[-1]).parent.mkdir(parents=True, exist_ok=True)
        (directory / names[-1]).write_text(text)
    return names


def _read_all(directory: Path, prefix: str, suffix: str) -> list[str]:
    """The texts `_written` wrote, in their order."""
    found, i = [], 0
    while (directory / f"{prefix}{i}{suffix}").is_file():
        found.append((directory / f"{prefix}{i}{suffix}").read_text())
        i += 1
    return found


def write_row(out: Path, name: str, arch: str, body: dict, *, kind: str, run: str, provenance: dict, blocks: int = 0,
              traces: list[str] = (), profiles: list[str] = (), manifests: dict[str, str] | None = None,
              variant: str | None = None) -> str:
    """THE RECORD AS A SAMPLE DIRECTORY (fsla-devtools' `store_step`, which stores it): `out`, at the label its targets
    hand (`@fsla//measure/lab:<name>.run`), its semantics `lab_semantics`, its body the output (`<arch>.json`), each
    traced row a part (`trace/row<i>.json`), each profiled launch's run manifest a part
    (`profile/launch<i>.run.manifest.json`, warpline's, in the order the launches ran) and each of the build's static
    manifests a part (`static/<its file's name>`, warpline's, a unit's each), its run the measuring action's.
    Returns the sample's output as a doc cites it once the store holds it and a pushed commit pins it."""
    from fsla_devtools.results import label_path
    from fsla_devtools.results.store_step import write_sample

    out.mkdir(parents=True, exist_ok=True)
    (out / f"{arch}.json").write_text(json.dumps(body, indent=1) + "\n")
    parts = _written(out, "trace/row", list(traces), ".json") + \
        _written(out, "profile/launch", list(profiles), ".run.manifest.json")
    for file, text in sorted((manifests or {}).items()):
        (out / STATIC / file).parent.mkdir(parents=True, exist_ok=True)
        (out / STATIC / file).write_text(text)
        parts.append(f"{STATIC}/{file}")
    semantics = _pinned().lab_semantics(name, arch, kind=kind, blocks=blocks, variant=variant)
    write_sample(out, label=HANDED["label"], semantics=semantics, provenance={"run": run, **provenance}, run=run,
                 output=f"{arch}.json", parts=parts)
    cited = f"{_pinned().PREFIX}records/{label_path(HANDED['label']).as_posix()}/{run}/output.json"
    print(f"lab: {HANDED['label']} sample {run}, once stored: {cited}")
    return cited


def _device_of(name: str, command: str) -> tuple[str, Built]:
    """The device's architecture and the experiment's build for it: a device of another architecture is refused by
    name (`build`), so a row the router placed on a card it was not built for says so."""
    arch = checked.device_arch()
    return arch, build(name, arch, command)


def _grid(extra: list[str], blocks: int) -> list[str]:
    """`--blocks N`: the experiment's grid held to N CTAs (a lighter load on the card), its record its own."""
    return [*extra, "--blocks", str(blocks)] if blocks else extra


def timed(name: str, opts) -> int:
    """A ROW'S PLAIN RUN (`<name>.timed`, sm_90a with the device to itself): the inputs, a quiet GPU, the repetitions read
    by the kernel's own clocks under the kill timeout, the outputs' checks, the traced rows' soundness and the TIMED ROWS
    the run reaches (`Bench::timed`: declared, each run twice untimed, their count the BUILD's `--timed-rows`; their times
    are the timing session's, `<name>.session`, never this run's), written into `opts.out` (`TIMED`,
    `trace/row<i>.json`), its worker holding the card exclusive (its needs: fsla-devtools' README.md#the-one-worker; the
    row takes no lock). A refusal writes nothing and fails the action."""
    from fsla_devtools.results import run_id

    arch, exp = _device_of(name, "timed")
    extra, digests = inputs(name)
    extra = _grid(extra, opts.blocks)
    level = quiet()
    if level > QUIET_PERCENT and not opts.force:
        print(f"lab: the GPU is {level}% busy before the run; another consumer would inflate every cycle "
              "(--//measure/lab:force to measure anyway)")
        return 1
    run, date = run_id(), datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds")
    device, results = execute(exp.binary, opts.reps, extra, opts.timeout,
                              traces=any(e["lab"] == "traces" for e in stated(exp.binary)))
    driver = driver_version()
    report(name, arch, device, results, opts.reps)
    for c in device.get("_checks", []):
        print(f"  {'checked' if c['lab'] == 'check' else 'unchecked'} {c['variant']}: "
              f"{'ok' if c.get('ok') else 'FAILED' if c['lab'] == 'check' else c['reason']}"
              + (f" ({c['detail']})" if c["lab"] == "check" else ""))
    wrong = unverified(name, device, results)
    if wrong:
        print(f"lab: {name}'s outputs are not verified, not recorded:", *wrong, sep="\n  ")
        return 1
    reached = declared_timed(device)
    for row in reached:
        print(f"  timed row {row['row']}: {row['name']} ({row['unit']}): the timing session's, `{name}.session`")
    if len(reached) != opts.timed_rows:
        print(f"lab: {name} reaches {len(reached)} timed rows (`Bench::timed`) and its BUILD declares {opts.timed_rows} "
              f"(measure/lab/BUILD.bazel's TIMED_ROWS): its timing session's entries are one a row, so the two agree, "
              "not recorded")
        return 1
    #: warpline's `check` on each traced row's record (a device run is `warpline run`'s, so warpline's package is here): a
    #: record with findings is not recorded
    if device.get("_traces"):
        import lab_trace

        unsound = lab_trace.unsound(device["_traces"])
        if unsound:
            print(f"lab: {name}'s traced rows are not sound records, not recorded:", *unsound, sep="\n  ")
            return 1
    opts.out.mkdir(parents=True, exist_ok=True)
    _written(opts.out, "trace/row", traces_of(device), ".json")
    kept = {k: v for k, v in device.items() if k != "_traces"}
    (opts.out / TIMED).write_text(json.dumps({"run": run, "date": date, "arch": arch, "device": kept, "results": results,
                                              "utilization": level, "driver": driver, "inputs": digests,
                                              "reps": opts.reps, "blocks": opts.blocks}, indent=1) + "\n")
    return 0


def counted(name: str, opts) -> int:
    """A ROW'S COUNTED ACTION (`<name>.counted`, sm_90a with the device and its counters): the standard counters' profiled
    run (`counters_of`) under the device, written into `opts.out` (`COUNTED`, `profile/launch<i>.run.manifest.json`)."""

    arch, exp = _device_of(name, "counted")
    extra, digests = inputs(name)
    raw, launches = counters_of(exp.binary, _grid(extra, opts.blocks))
    opts.out.mkdir(parents=True, exist_ok=True)
    _written(opts.out, "profile/launch", [text for _, _, text in launches], ".run.manifest.json")
    (opts.out / COUNTED).write_text(json.dumps({"arch": arch, "counters": raw, "launches": launches_of(launches),
                                                "inputs": digests}, indent=1) + "\n")
    return 0


def sample(name: str, opts) -> int:
    """A ROW'S RECORD (`<name>.run`, no device): the experiment's SASS checked again, the timed action's measurement and
    the counted action's counters -- gated against the budgets -- or, where the row DECLARES a host that grants none
    (`--//measure/lab:no_counters=HOST`, KERNEL_STANDARDS section 16 addendum 4), the written exception naming that host;
    written as the sample directory `opts.out` (`write_row`), its provenance the stamp, the binary's digest and the
    machine's facts as the timed action read them, and the build's STATIC MANIFESTS (`--manifest`, a unit's each, the lab's checks':
    the parts `static/<file>`). A COMPOSED kernel's row with no traced row is refused here (`untraced`, KERNEL_STANDARDS #stepped),
    and a component's PART HARNESS whose manifests hold none of its kernels (`unmanifested`, #stepped-component): the action is
    handed the library's sources, the lab's headers and the budgets they read."""
    measured = json.loads((opts.timed / TIMED).read_text())
    arch = measured["arch"]
    exp = build(name, arch, "sample")
    table = kernels(exp)
    failures = check(exp, table)
    if failures:
        print(f"lab: {name} REFUSED -- its SASS is not what it measures:", *failures, sep="\n  ")
        return 1
    noticed = notice_report(exp)
    if noticed:
        print("lab: toolkit notices the ledger reports (not blocking):", *noticed, sep="\n")
    traces = _read_all(opts.timed, "trace/row", ".json")
    source = (EXPERIMENTS / f"{name}.cu").read_text()
    why = untraced(name, source, {"_traces": traces})
    if why:
        print(f"lab: {name} measures a COMPOSED kernel with no traced row, not recorded (KERNEL_STANDARDS #stepped):",
              *why, sep="\n  ")
        print("  fix: stamp the kernel's phases through its tracer (warpline's stamps, `lab::Trace`) and record a traced "
              "twin of its rows with `Bench::trace` (docs/internals/tools/lab.md#trace); the timeline names where its time goes")
        return 1
    manifests = {path.name: path.read_text() for path in opts.manifest}
    why = unmanifested(name, source, list(manifests.values()))
    if why:
        print(f"lab: {name} is a component's PART HARNESS with no static manifest of its kernels, not recorded "
              "(KERNEL_STANDARDS #stepped-component):", *why, sep="\n  ")
        print("  fix: the row's record takes its experiment's static manifests, the output group `manifest` its units' checks "
              "write (bazel/lab.bzl's `_lab_sample`; docs/internals/tools/building_with_warpline.md)")
        return 1

    raw, refused, profiles, launches = {}, None, [], []
    if opts.no_counters:
        if budgets(exp.binary):
            print(f"lab: {name} has budgeted kernels, whose gate reads executed counts: not recorded on a host "
                  "that grants no counters (KERNEL_STANDARDS section 16 addendum 4)")
            return 1
        refused = {"host": opts.no_counters, "instead": "the kernels' own clocks and the SASS's static counts"}
        print(f"lab: no counters on {opts.no_counters}: recorded with the exception, no counters report")
    else:
        counted_out = json.loads((opts.counted / COUNTED).read_text())
        raw, launches = counted_out["counters"], counted_out["launches"]
        profiles = _read_all(opts.counted, "profile/launch", ".run.manifest.json")
        units = declared(exp.binary, table)
        counters_report(raw, units)
        over = over_budget(exp.binary, table, raw, units)
        if over and not opts.force:
            print(f"lab: {name} OVER ITS INSTRUCTION BUDGET, not recorded (--//measure/lab:force to record anyway):", *over,
                  sep="\n  ")
            return 1

    body = body_of(name, arch, measured["device"], measured["results"], table, measured["reps"], measured["utilization"],
                   measured["inputs"], raw, refused, {"toolkit": exp.toolkit(), "git": stamped_git()},
                   measured["blocks"], driver=measured["driver"], date=measured["date"])
    if launches:
        body["launches"] = launches
    write_row(opts.out, name, arch, body, kind="run", run=measured["run"], blocks=measured["blocks"],
              traces=traces, profiles=profiles, manifests=manifests, variant=opts.variant,
              provenance={"checkouts": {"fsla": workspace_stamp()}, "device": body["device"], "driver": body["driver"],
                          "toolkit": body["toolkit"], "binary": hashlib.sha256(exp.binary.read_bytes()).hexdigest(),
                          "inputs": measured["inputs"]})
    return 0


def ncu_counters(binary: Path, metrics: list[str], extra: list[str]) -> tuple[dict[str, dict[str, float]],
                                                                             list[tuple[str, int, str]]]:
    """Per kernel (ncu's name), each metric's median over the kernel's launches in one repetition of the experiment, read
    from each launch's run manifest (`profiled`; a metric this card or this ncu does not collect is absent, so its absence
    shows); and `profiled`'s launches (each its kernel, its ordinal and its manifest as warpline wrote it), whose counters
    the record keeps launch by launch (`launches_of`):
    the median is the kernel's summary, and the rows that share a kernel are told apart by their launches."""
    launches = profiled(binary, metrics, ["--reps", "1", *extra])
    seen: dict[str, dict[str, list[float]]] = {}
    for kernel, _, text in launches:
        for metric, value in json.loads(text)["places"][0]["figures"].get("counters", {}).items():
            seen.setdefault(kernel, {}).setdefault(metric, []).append(float(value))
    return {k: {m: statistics.median(v) for m, v in ms.items()} for k, ms in seen.items()}, launches


def counters(name: str, opts) -> int:
    """A COUNTERS ROW (`<name>.counters`, sm_90a with the device and its counters): the profiler's counters per kernel
    (`ncu_counters`) of the metrics the row names (`--//measure/lab:metrics`), under the device, written as a sample
    directory of a record of their own (kind `counters`)."""
    from fsla_devtools.results import run_id

    if not opts.metric:
        print(f"lab: {name}'s counters row names no metric: --//measure/lab:metrics=M[,M...]")
        return 1
    arch, exp = _device_of(name, "counters")
    failures = check(exp, kernels(exp))
    if failures:
        print(f"lab: {name} REFUSED -- its SASS is not what it measures:", *failures, sep="\n  ")
        return 1
    extra, digests = inputs(name)
    run, date = run_id(), datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds")
    found, launches = ncu_counters(exp.binary, opts.metric, extra)
    width = max(len(k) for k in found)
    for k, ms in found.items():
        print(f"  {k:<{width}}  " + "  ".join(f"{m} {v:,.0f}" for m, v in ms.items()))
    body = {"experiment": name, "question": question(experiments()[name]), "arch": arch, "git": stamped_git(),
            "date": date, "metrics": opts.metric, "inputs": digests, "kernels": found, "launches": launches_of(launches)}
    write_row(opts.out, name, arch, body, kind="counters", run=run, profiles=[text for _, _, text in launches],
              provenance={"checkouts": {"fsla": workspace_stamp()},
                          "binary": hashlib.sha256(exp.binary.read_bytes()).hexdigest(), "inputs": digests})
    return 0


#: a phase heading: a `//:` comment that opens a declaration block (KERNEL_STANDARDS section 29.13)
PHASE = re.compile(r"^\s*//:\s*(.*)$")


def phases(source: Path) -> list[tuple[int, str]]:
    """(first line, name) of each phase of `source`: a `//:` block opens one, named by its first words."""
    out = []
    lines = source.read_text().splitlines()
    for i, line in enumerate(lines, 1):
        if (m := PHASE.match(line)) and not PHASE.match(lines[i - 2] if i > 1 else ""):
            out.append((i, " ".join(m.group(1).split()[:6])))
    return out


def ledger(name: str, pattern: str | None, arch: str | None = None, per: float | None = None, top: int = 16) -> int:
    """KERNEL_STANDARDS section 29.13: each kernel's executed instructions by phase (its source's `//:` headings), per
    declared unit or per launch -- ncu's SourceCounters of the kernel's first launch, each SASS offset mapped to its
    innermost line in the experiment's source (the lab builds carry `-lineinfo`) -- with each phase's shared-memory
    wavefronts, those over the conflict-free count (bank conflicts) and its stall samples. `per` divides every count (a
    launch's CTA-windows)."""
    arch = arch or checked.device_arch()
    path = experiments()[name]
    exp = build(name, arch, "ledger")
    binary = exp.binary
    table = kernels(exp)
    extra, _ = inputs(name)
    units = {k: (float(u["n"]), u["unit"]) for k in table for u in budgets(binary, "units")
             if re.search(u["kernel"], k)}
    heads = phases(path)
    declarations = load_declarations(expectations(binary), declared_reasons(path.read_text()))
    refused: list[str] = []
    mangled = {pretty: m for m, pretty in exp.demangle(exp.functions()).items()}
    disassembly = exp.text("lines")
    for k in table:
        if pattern and not re.search(pattern, k):
            continue
        core = k.split("(")[0].split("::")[-1] if "<" not in k else k[:k.index(">") + 1].split("::")[-1]
        out = subprocess.run([ncu(), "--kernel-name-base", "demangled", "--kernel-name",
                              f"regex:{re.escape(core)}", "--launch-count", "1", "--section", "SourceCounters",
                              "--page", "source", "--print-source", "sass", "--csv", str(binary), "--reps", "1",
                              *extra], capture_output=True, text=True, check=True).stdout
        csv_path = _dev_config().scratch("lab") / f"{name}.ledger.csv"
        csv_path.write_text(out)
        rows = region_ledger.counted(csv_path)
        detail = region_ledger.detailed(csv_path)

        if not rows:
            print(f"  {k}: no launch profiled")
            continue
        base = min(at for at, *_ in rows)
        frames = checked.frames(disassembly, f"^{re.escape(mangled[k])}$", name)
        div, unit = (per, "CTA-window") if per else units.get(k, (1.0, "launch"))
        #: a phase's executed instructions, shared wavefronts, those a conflict-free access would not take, samples
        by: dict[str, list[float]] = {}
        #: and each source line's shared wavefronts by the kind of instruction that issued them
        sites: dict[tuple[int, str], float] = {}
        reasons: dict[str, dict[str, int]] = {}
        for at, executed, samples, why in rows:
            lines = [ln for f, ln in frames.get(at - base, []) if f == path.name]
            head = next((h for first, h in reversed(heads) if lines and first <= lines[0]), "(outside the source)")
            op, waves, ideal = detail.get(at, ("?", 0, 0))
            acc = by.setdefault(head, [0.0, 0.0, 0.0, 0.0])
            acc[0] += executed / div
            acc[1] += waves / div
            acc[2] += max(waves - ideal, 0) / div
            acc[3] += samples
            for reason, n in why.items():
                reasons.setdefault(head, {})[reason] = reasons.setdefault(head, {}).get(reason, 0) + n
            if waves:
                kind = ("wgmma operands" if op.startswith("HGMMA") else "stores" if op.startswith(("STS", "ATOMS", "REDS"))
                        else "loads" if op.startswith(("LDS", "LDSM")) else op)
                key = (lines[0] if lines else 0, kind)
                sites[key] = sites.get(key, 0.0) + waves / div
        refused += profile_failures(csv_path, k, declarations,
                                    {at - base: next((ln for f, ln in frames.get(at - base, []) if f == path.name), 0)
                                     for at, *_ in rows}, path.read_text().splitlines(), div, unit)
        total = sum(v[0] for v in by.values())
        waves_all = sum(v[1] for v in by.values())
        samples_all = max(sum(v[3] for v in by.values()), 1.0)
        print(f"  {k[:110]}: {total:,.0f} instructions and {waves_all:,.0f} shared wavefronts a {unit}")
        print(f"    {'instructions':>12}  {'wavefronts':>10}  {'conflicts':>9}  {'samples %':>9}  phase")
        for head, (n, w, c, smp) in sorted(by.items(), key=lambda x: -x[1][1]):
            print(f"    {n:12,.1f}  {w:10,.1f}  {c:9,.1f}  {100 * smp / samples_all:8.1f}%  {head}")
        print("    the phases holding the most stall samples, each with its three largest reasons:")
        for head, (_, _, _, smp) in sorted(by.items(), key=lambda x: -x[1][3])[:8]:
            top3 = sorted(reasons.get(head, {}).items(), key=lambda x: -x[1])[:3]
            print(f"    {100 * smp / samples_all:5.1f}%  {head[:60]:60}  "
                  + ", ".join(f"{r} {100 * n / max(smp, 1):.0f}%" for r, n in top3))
        source = path.read_text().splitlines()
        print(f"    the source lines that issue its shared wavefronts, a {unit}:")
        for (line, kind), w in sorted(sites.items(), key=lambda x: -x[1])[:top]:
            text = source[line - 1].strip()[:80] if 0 < line <= len(source) else "(outside the source)"
            print(f"    {w:10,.1f}  {kind:15}  line {line:5}  {text}")
    if refused:
        print("lab: REFUSED, the profile holds bank conflicts nobody declared (docs/internals/tools/lab.md#profile-checked):", *refused, sep="\n  ")
        return 1
    return 0


#: the share of the window by which the least-waiting role must wait less than the next for the row to name a path
PATH_MARGIN = 0.05


def is_wait(site: str) -> bool:
    return " waits on " in site or "rendezvous" in site or "fence" in site


class Unstored:
    """AN UNSTORED SAMPLE, a row's sample directory (`bazel build //measure/lab:<name>.run`'s output), read as a stored
    one is: its body and its parts."""

    def __init__(self, directory: Path):
        from fsla_devtools.results.store_step import read

        self.directory, self.sample = directory, read(directory)
        self.cited = str(directory / self.sample["output"])

    def body(self) -> dict:
        return json.loads((self.directory / self.sample["output"]).read_text())

    def part(self, name: str) -> Path:
        return self.directory / name


def record_of(name: str, selected: dict):
    """The record `selected` names: an unstored sample directory (`--sample`), else the newest stored sample of the
    record (`lab_record`, the grid and the variant `selected` names, in the pinned data or `--data`'s)."""
    if selected.get("sample"):
        return Unstored(selected["sample"])
    return _pinned().lab_record(name, ARCH, blocks=selected["blocks"], variant=selected["variant"], data=selected["data"])


def timelines(name: str, pattern: str | None, selected: dict, skip: int, out: Path | None) -> int:
    """A RECORD'S TRACED ROWS read by `lab_trace`: the newest sample's (`lab_record`, the record `selected` names), its
    traces its parts, its windows' cycles from its body."""
    sample = record_of(name, selected)
    traces = sample.part("trace")
    if not traces.is_dir():
        print(f"lab: {sample.cited} holds no traced rows (a run's traced rows are its sample's parts, `trace/row<i>.json`)")
        return 1
    windows = {r["name"]: r["median"] for r in sample.body()["results"] if r.get("unit") == "cycles a window a CTA"}
    import lab_trace

    return lab_trace.report(lab_trace.load(traces), pattern, skip, windows, out)


#: A LIBRARY KERNEL'S TRACE: a perf-cell row of the floor gates' package (bazel/perf_run.bzl's `perf_run`, named `<row>.perf_run`),
#: whose stamped run's records are its sample's parts `stamped/records/launch<i>.record.json`, a stamped launch each
PERF_ROW = re.compile(r"^([\w-]+)\.perf_run$")
PERF_RECORDS = "stamped/records"


def perf_row_sample(row: str, selected: dict):
    """A perf-cell row's sample: an unstored one by its directory (`--sample`, `bazel build //measure/floors:<row>.perf_run`'s
    output), else the newest stored sample at the row's label in the pinned data or `--data`'s, refused by name where none is."""
    if selected.get("sample"):
        return Unstored(selected["sample"])
    from fsla_devtools.results import Store

    data = _pinned()
    store = Store(f"@fsla//measure/floors:{row}.perf_run", (selected["data"] or data.root()) / "records")
    ok = [s for s in store.samples() if s["ok"]]
    if not ok:
        print(f"lab: no stored sample of {store.label} -- the row has not been run and stored "
              f"(`bazel build //measure/floors:{row}.perf_run.store`)")
        return None
    return data.LabSample(store, ok[0])


def perf_timelines(row: str, pattern: str | None, selected: dict, skip: int, out: Path | None) -> int:
    """A PERF-CELL ROW'S STAMPED LAUNCHES read by `lab_trace`: each launch's record (`launch<i>`, its kernel's name), its CTAs'
    launch edges -- the first warp's entry to the last's exit -- and, where a kernel stamps more than its edges, its windows."""
    sample = perf_row_sample(row, selected)
    if sample is None:
        return 1
    folder = sample.part(PERF_RECORDS)
    files = sorted(folder.glob("launch*.record.json"), key=lambda p: int(p.name.removeprefix("launch").split(".")[0])) \
        if folder.is_dir() else []
    if not files:
        print(f"lab: {sample.cited} holds no stamped records (a perf-cell row's are its sample's parts, `{PERF_RECORDS}/`)")
        return 1
    import lab_trace

    rows = []
    for f in files:
        rec = lab_trace.wl_record.load(f)
        rows.append((f"{f.name.split('.')[0]}: {(rec.source or {}).get('kernel', '?')}", rec))
    return lab_trace.report(rows, pattern, skip, {}, out)


def critical_path(name: str, pattern: str | None, selected: dict) -> int:
    """THE WINDOW'S PATH (KERNEL_STANDARDS 22): for each clocked row of a record -- a row in cycles a window a CTA whose
    sites, `<row>: a <role> warp ...` in cycles a window a warp, its roles' warps clocked -- each role's waits (its
    sites that `wait on` something, and its rendezvous and fences; a warpgroup's first warp's left out), its busy
    cycles (the window less those waits) and its phases -- a phase that holds a wait marked so; the role whose waits
    are least is the window's path, and only its phases can shorten the window. A row whose two least-waiting roles
    are within `PATH_MARGIN` of the window of each other names no path."""
    sample = record_of(name, selected)
    rows = {r["name"]: r for r in sample.body()["results"]}
    windows = {n for n, r in rows.items() if r.get("unit") == "cycles a window a CTA"}
    sites: dict[str, list[tuple[str, str, float]]] = {}
    for n, r in rows.items():
        if r.get("unit") != "cycles a window a warp" or ", its warpgroup's first warp" in n:
            continue
        parent = max((w for w in windows if n.startswith(w + ": ")), key=len, default=None)
        site = n[len(parent) + 2:] if parent else ""
        m = re.match(r"an? (\w+) warp", site)
        if parent and m:
            sites.setdefault(parent, []).append((m.group(1), site, r["median"]))

    shown = 0
    for row, found in sites.items():
        if pattern and not re.search(pattern, row):
            continue
        window = rows[row]["median"]
        roles: dict[str, list[float]] = {}
        for role, site, v in found:
            acc = roles.setdefault(role, [0.0, 0.0])
            acc[0 if is_wait(site) else 1] += v
        if len(roles) < 2:
            continue
        shown += 1
        ranked = sorted(roles.items(), key=lambda kv: kv[1][0])
        least = ranked[0] if ranked[1][1][0] - ranked[0][1][0] > PATH_MARGIN * window else None

        print(f"{row[:150]}: {window:,.0f} cycles a window")
        for role, (waits, phases) in sorted(roles.items(), key=lambda kv: kv[1][0]):
            mark = "  <- THE PATH" if least and role == least[0] else ""
            print(f"    a {role} warp: waits {waits:7,.0f}, busy {window - waits:7,.0f} ({100 * (window - waits) / window:3.0f}%), "
                  f"its clocked phases {phases:7,.0f}{mark}")
        if least is None:
            print(f"    no path: its two least-waiting roles wait within {PATH_MARGIN:.0%} of the window of each other")
            continue
        print(f"    the path's phases (a {least[0]} warp; '(a wait in it)' marks a phase that holds one):")
        for role, site, v in sorted((x for x in found if x[0] == least[0] and not is_wait(x[1])), key=lambda x: -x[2]):
            print(f"      {v:7,.0f}  {site[:100]}{'  (a wait in it)' if ' wait on ' in site else ''}")
    if not shown:
        print(f"lab: no clocked row of {sample.cited} matches {pattern!r}")
        return 1
    return 0


def static_kind(opcode: str) -> str:
    """An opcode's budget class (warpline's `model.instruction_class`), a global access by what it does: the accesses that hold
    the warp that issues them are told apart."""
    kind = checked.checker().model.instruction_class(opcode)
    if kind != "global":
        return kind
    return ("global copy" if opcode.startswith(("LDGSTS", "UBLK")) else "global load" if opcode.startswith("LDG")
            else "global store" if opcode.startswith("STG") else "global add")


def static_ledger(name: str, pattern: str | None, arch: str | None) -> int:
    """A kernel's instructions AS COMPILED, with no device: each innermost natural loop's body (the checker's model of the kernel) by the role that holds it (the
    call in the kernel's body the instruction was inlined from), its phases (the source's `//:` headings) and its
    kinds. A loop's cost a unit is this count times its trips, which the source states; a card that grants no
    profiler counters has no executed ledger, and this one stands in its place."""
    arch = arch or ARCH
    path = experiments()[name]
    exp = build(name, arch, "ledger")
    heads = phases(path)
    source = path.read_text().splitlines()
    mangled = {pretty: m for m, pretty in exp.demangle(exp.functions()).items()}
    disassembly = exp.text("lines")
    model = {k.name: k for k in model_of(exp)}
    #: a kernel the lab would refuse is counted all the same, its refusals stated first
    for failure in check(exp, kernels(exp)):
        print(f"  REFUSED AS IT STANDS: {failure}")

    for k, symbol in mangled.items():
        if pattern and not re.search(pattern, k):
            continue
        text = own_section(disassembly, symbol)
        frames = checked.frames(disassembly, f"^{re.escape(symbol)}$", name)
        kernel = model[symbol]
        at_address = {i.address: i for i in kernel.instructions}
        by: dict[tuple, Counter] = {}
        for line in text.splitlines():
            if not (m := checked.checker().readers.INSTRUCTION.match(line)):
                continue
            at = int(m.group(1), 16)
            #: an instruction inside the model's span that the model lacks is two disassemblies that disagree, never
            #: "outside every loop"; an instruction past the model's last address (the listing's trailing padding: a
            #: self-branch, NOPs) is counted, in no loop, so under "outside every loop"
            if at not in at_address and at < max(at_address):
                print(f"lab: {k[:110]}: the instruction at {at:#06x} is in the listing and not in the checker's model of the kernel")
                return 1
            #: the innermost natural loop around the instruction, as its header's address and its last tail's
            around = kernel.loop_of(at_address[at]) if at in at_address else None
            loop = (around.address, max(kernel.block(t).end for t in around.tails)) if around else None
            own = [ln for f, ln in frames.get(at, []) if f == path.name]
            #: the role: the outermost frame that calls one (`NAME_role`) names it
            called = next((c for ln in reversed(own) if (c := re.search(r"\b(\w+_role)\b", source[ln - 1]))), None)
            role = called.group(1) if called else "(the kernel's body)"
            head = next((h for first, h in reversed(heads) if own and first <= own[0]), "(outside the source)")
            by.setdefault((role, loop), Counter())[(head, static_kind(m.group(3)))] += 1

        print(f"  {k[:110]}")
        for (role, loop), counts in sorted(by.items(), key=lambda item: (item[0][0], item[0][1] or (-1, -1))):
            where = f"loop {loop[0]:#06x}-{loop[1]:#06x}" if loop else "outside every loop"
            kinds = Counter()
            for (_, kind), n in counts.items():
                kinds[kind] += n
            print(f"    {role}, {where}: {sum(counts.values())} instructions -- "
                  + ", ".join(f"{n} {kind}" for kind, n in kinds.most_common()))
            phase = Counter()
            for (head, _), n in counts.items():
                phase[head] += n
            for head, n in phase.most_common():
                print(f"      {n:6d}  {head}")
    return 0


def own_section(disassembly: str, mangled: str) -> str:
    """A kernel's own code section of an `nvdisasm` listing: offsets restart in every function, so a count over the whole listing
    would merge them."""
    lines = disassembly.splitlines()
    start = next(i for i, line in enumerate(lines) if f".section\t.text.{mangled}," in line)
    end = next((i for i in range(start + 1, len(lines)) if "\t.section\t" in lines[i]), len(lines))
    return "\n".join(lines[start:end])


def show_sass(name: str, pattern: str | None, full: bool, arch: str | None) -> int:
    exp = build(name, arch or ARCH, "sass")
    table = kernels(exp)
    #: a loop of steps' longest run without one: the checker's `step_gap` rule
    step_gap = checked.checker().rules.registry()["step_gap"]
    gaps = {k.demangled: step_gap.check(k) for k in model_of(exp)}
    for k, info in table.items():
        if pattern and not re.search(pattern, k):
            continue
        top = ", ".join(f"{op} {n}" for op, n in Counter(info["ops"]).most_common(10))
        gap = "".join(f", {f.what}" for f in gaps.get(k, []))
        print(f"{k}\n  {info.get('regs')} registers{gap}; {top}")
    if full:
        print(exp.text("sass"))
    return 0


#: the commands an experiment's run target runs (`//measure/lab:<name>.lab -- <command>`), which read its build; the others
#: read records, from `//tools:lab`
BUILT_COMMANDS = ("sass", "ledger", "waits", "steps")
#: A LAB ROW'S ACTIONS' COMMANDS (bazel/lab.bzl's rows), each handed the build, the stamp and the label as a run target's,
#: and `--out`, the action's output directory
ROW_COMMANDS = ("timed", "counted", "sample", "counters")
#: the measurements a person may ask a run target for by name, and the row's build that takes each
ROWS = {"run": "{name}.store", "ncu": "{name}.counters.store --//measure/lab:metrics=M[,M...]"}


def handed(argv: list[str]) -> list[str]:
    """An experiment's target's command line (`--built DIR --stamp FILE --label LABEL [--ncu CLI] NAME COMMAND ARGS...`,
    bazel/defs.bzl's `lab_run`, which hands the graph's Nsight Compute, and bazel/lab.bzl's row actions) as the driver's own
    (`COMMAND NAME ARGS...`), its build, stamp, label and profiler kept in `HANDED`. A measurement is a row's build: `run`
    and `ncu` are refused naming it."""
    if argv[:1] != ["--built"]:
        if argv[:1] and argv[0] in ROWS:
            raise SystemExit(row_refusal(argv[0], argv[1] if len(argv) > 1 else "<name>"))
        return argv
    _, built, _, stamped, _, label, *rest = argv
    if rest[:1] == ["--ncu"]:
        HANDED["ncu"] = Path(rest[1])
        rest = rest[2:]
    name, *rest = rest
    HANDED.update(built=Path(built), stamp=Path(stamped), label=label)
    command, *rest = rest or [""]
    if command in ROWS:
        raise SystemExit(row_refusal(command, name))
    if command not in BUILT_COMMANDS + ROW_COMMANDS:
        raise SystemExit(f"lab: an experiment's run target runs {', '.join(BUILT_COMMANDS)}; "
                         f"`bazel run //tools:lab -- {command} {name} ...` runs `{command}`")
    return [command, name, *rest]


def row_refusal(command: str, name: str) -> str:
    """`command`'s refusal: a lab row is a build of its device actions, routed by their needs (docs/internals/tools/lab.md#rows)."""
    return (f"lab: `{command}` is a lab row, a build of its device actions routed by their needs: "
            f"`bazel build //measure/lab:{ROWS[command].format(name=name)}` measures and stores it "
            f"(`//measure/lab:{name}.{'run' if command == 'run' else 'counters'}` alone measures, its sample directory a build output)")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list")
    s = sub.add_parser("sass")
    s.add_argument("experiment")
    s.add_argument("kernel", nargs="?")
    s.add_argument("--full", action="store_true")
    s.add_argument("--arch", help="the build's architecture (the graph builds the lab's for sm_90a alone)")
    w = sub.add_parser("waits", help="each tensor wait's candidates to precede it (KERNEL_STANDARDS 29.16), advisory")
    w.add_argument("experiment")
    w.add_argument("--arch", required=True)
    ts = sub.add_parser("steps", help="each tensor step's shared-memory port bytes and instructions, advisory beside "
                                      "the STEP_PORT and STEP_WORK bounds")
    ts.add_argument("experiment")
    ts.add_argument("--arch", required=True)
    #: A ROW'S ACTIONS (bazel/lab.bzl): each writes into `--out`, the action's output directory, and its settings are the
    #: row's build flags (`//measure/lab:reps`, `blocks`, `force`, `variant`, `no_counters`, `metrics`)
    tm = sub.add_parser("timed", help="a row's timed action: the timed repetitions and traced rows, on the device")
    cd = sub.add_parser("counted", help="a row's counted action: the standard counters' profiled run, on the device")
    sm = sub.add_parser("sample", help="a row's record: the checks again, the budgets, the sample directory")
    cn = sub.add_parser("counters", help="a counters row: the named metrics per kernel, on the device, a sample directory")
    for row in (tm, cd, sm, cn):
        row.add_argument("experiment")
        row.add_argument("--out", type=Path, required=True, help="the action's output directory")
        row.add_argument("--ncu", type=Path, help="the graph's Nsight Compute CLI (`@nsight_compute//:ncu`)")
    for row in (tm, cd, cn):
        row.add_argument("--take", help="the row's take (`//measure/lab:take`): it keys the action, nothing reads it")
    for row in (tm, cd, sm):
        row.add_argument("--blocks", type=int, default=0, help="the grid held to N CTAs, a lighter load: a record of its own")
    tm.add_argument("--reps", type=int, default=7)
    tm.add_argument("--timed-rows", type=int, default=0,
                    help="the timed rows the experiment declares (measure/lab/BUILD.bazel's `TIMED_ROWS`): its timing "
                         "session's entries, one a row, which the run must reach")
    tm.add_argument("--timeout", type=int, default=900, help="seconds before the experiment is killed")
    for row in (tm, sm):
        row.add_argument("--force", action="store_true", help="measure on a busy GPU; record past the budget")
    sm.add_argument("--timed", type=Path, required=True, help="the timed action's directory")
    sm.add_argument("--manifest", type=Path, action="append", default=[],
                    help="a static manifest of the experiment's build (a unit's, its check's), kept as a part; repeat for each")
    sm.add_argument("--counted", type=Path, help="the counted action's directory")
    sm.add_argument("--no-counters", metavar="HOST",
                    help="this host grants no profiler counters: name it, and the record carries the exception in their "
                         "place")
    sm.add_argument("--variant", help="a named condition the run is held to (`unlocked`: the clock not locked), a record "
                                      "of its own; the lab does not read the condition, the person running it names it")
    cn.add_argument("--metric", action="append", default=[], help="an ncu metric; repeat for several")
    g = sub.add_parser("ledger", help="a kernel's executed instructions by phase (KERNEL_STANDARDS 29.13)")
    g.add_argument("experiment")
    g.add_argument("--kernel", help="a regex over the demangled kernel names")
    g.add_argument("--static", action="store_true",
                   help="the instructions as compiled, by role, loop and phase: no counters, and with --arch no device")
    g.add_argument("--arch", help="compile (--static) for this architecture in place of the device's")
    g.add_argument("--per", type=float, help="divide every count by this: the profiled launch's CTA-windows")
    g.add_argument("--top", type=int, default=16, help="the source lines shown, by their shared wavefronts")
    c2 = sub.add_parser("path", help="each clocked row's roles' waits and busy cycles: the role the window waits on")
    c2.add_argument("experiment")
    c2.add_argument("--row", help="a regex over the rows' names")
    t = sub.add_parser("trace", help="a traced row's timelines: each role's time by state, who released its waits, "
                                     "and the window's path walked back through those releases")
    t.add_argument("experiment", help="an experiment, or a perf-cell row of a library kernel (`<row>.perf_run`)")
    t.add_argument("--row", help="a regex over the traced rows' names (a perf-cell row's: `launch<i>: <kernel>`)")
    for read in (c2, t):
        read.add_argument("--blocks", type=int, default=0, help="the record of the grid held to N CTAs")
        read.add_argument("--variant", help="the record of a named condition (`unlocked`)")
        read.add_argument("--data", type=Path, help="a data repository's root to read in place of the pinned data (the "
                                                    "store's checkout)")
        read.add_argument("--sample", type=Path, help="an unstored sample directory to read in place of a stored record "
                                                      "(`bazel build //measure/lab:<name>.run`'s output)")
    t.add_argument("--skip", type=int, default=3, help="the first windows left out of the steady span")
    t.add_argument("--html", type=Path, help="write three windows of each row's first CTA here, a lane a warp")
    pg = sub.add_parser("page", help="regenerate an experiment's page's measured section from its record")
    pg.add_argument("experiment")
    pg.add_argument("--instance", required=True, help="the rented box's label, which words the page's card line")
    args = ap.parse_args(handed(sys.argv[1:]))

    if args.cmd == "list":
        for name, path in experiments().items():
            print(f"{name}: {question(path)}")
        return 0
    if args.cmd == "trace" and (row := PERF_ROW.match(args.experiment)):
        selected = {"data": args.data, "sample": args.sample}
        return perf_timelines(row.group(1), args.row, selected, args.skip, args.html)
    if args.experiment not in experiments():
        print(f"lab: no experiment {args.experiment!r}; `list` names them (a perf-cell row's trace: `trace <row>.perf_run`)")
        return 1
    if args.cmd == "waits":
        print(*waits_report(build(args.experiment, args.arch, "waits")), sep="\n")
        return 0
    if args.cmd == "steps":
        print(*steps_report(build(args.experiment, args.arch, "steps")), sep="\n")
        return 0
    if args.cmd == "sass":
        return show_sass(args.experiment, args.kernel, args.full, args.arch)
    if args.cmd in ROW_COMMANDS:
        import tempfile

        if args.ncu:
            HANDED["ncu"] = args.ncu.absolute()
        with tempfile.TemporaryDirectory(prefix=f"lab-{args.cmd}-") as own:
            HANDED["scratch"] = Path(own)
            return {"timed": timed, "counted": counted, "sample": sample, "counters": counters}[args.cmd](
                args.experiment, args)
    if args.cmd in ("path", "trace"):
        selected = {"blocks": args.blocks, "variant": args.variant, "data": args.data, "sample": args.sample}
        if args.cmd == "path":
            return critical_path(args.experiment, args.row, selected)
        return timelines(args.experiment, args.row, selected, args.skip, args.html)
    if args.cmd == "page":
        return page(args.experiment, args.instance)
    if args.cmd == "ledger":
        if args.static:
            return static_ledger(args.experiment, args.kernel, args.arch)
        return ledger(args.experiment, args.kernel, args.arch, args.per, args.top)
    raise SystemExit(f"lab: no command {args.cmd}")


if __name__ == "__main__":
    sys.exit(main())
