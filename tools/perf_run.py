# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""A LIBRARY KERNEL'S PERF-CELL RUNS THROUGH WARPLINE (docs/guides/floors.md#the-runs): one arm's launch on a central
cell, run by `warpline run` profiled (the shipped build) and stamped (its stamped variant, timed beside the shipped build in
the same session), each written as warpline's run manifests, a launch each -- what the kernel's floor gate (`kernel_floor`'s
`runs`) judges.

    bazel build //measure/floors:<name>.perf_run.store                      # the row: its pieces, assembled, the sample stored
    tools/perf_run.py launch decode_step <cell>                       # the profiled task python
    tools/perf_run.py time decode_step <cell> --reps N --out FILE     # the plain twin's times python
    tools/perf_run.py stamped decode_step <cell> --plain FILE --reps N --launches FILE   # the stamped task

A ROW IS PIECES (bazel/perf_run.bzl's `perf_run`, docs/guides/floors.md#the-runs): `piece`, a device action routed by its needs
(sm_90a with the device and its counters), lays out the files it was handed as a tree (fsla-devtools' `instrument.lay_out`: the
library, its stamped variant, the tree's Python) and starts `run-piece` there under the device; a piece is lost to a preempted
box alone, never the row. `assemble`, a CPU action, writes the pieces as a SAMPLE DIRECTORY (fsla-devtools'
`store_step`), which
the store step stores: its parts the pieces' files and THE STATIC MANIFESTS of both builds (`--static VARIANT=FILE`,
the shipped
build's and the stamped variant's, each its SASS gate's: `static/<variant>/<file>`), so a stored record holds the
kernel's static
manifest beside its run manifests, and its `runs.json` names each piece's box. A ROW MAY NAME BUILD VARIANTS (`perf_run`'s
`variants`; `--variant NAME=PLAIN_DIR,STAMPED_DIR`): a measurement-only switch's build (`decode_eight_warps`:
`--//:decode_eight_warps`), its plain and stamped libraries, run beside the shipped build -- a profiled piece a build,
and in the
ONE timed piece the twins' times interleaved in `ROUNDS` rounds (`_timed`: each round every build times its share of `--reps`
calls, a build's time the median of its rounds' medians) before the stamped runs; every task of a variant passes the
provider its
name (`params[<variant>]`), which refuses any other binary. `assemble` then writes a directory of samples: `shipped/`
at the row's
label and `<variant>/` at `<label>.<variant>`, the variant named in its semantics and its `runs.json`, each with the static
manifests of its own builds.

THE PIECES, each into its own directory with `piece.json` (the box: host, devices, SM clock, date):
1. THE PROFILED PIECE of a build (`piece --kind profiled --build NAME`), `DIR/profiled`: `warpline run --profile <metrics> -o
   DIR/profiled -- <this file> launch ARM CELL` on the build, the metrics those the kernel's floor on the cell expects
   (`warpline.floor.metrics` of its work function, `measure/floors/<stem>_work.py`'s `work`, the stem the arm's own or
   `--work`'s,
   a kernel of an arm that launches several, on the cell's facts at the card's rates; a cell the work function does not
   price is
   refused in its words, and `--standard` takes warpline's standard counters instead, `warpline.floor.metrics()`, for a
   kernel no
   work function prices on its cell), and a STALL CENSUS row's profiler sections beside them (`--section`: `SourceCounters`,
   whose source page a launch, `profiled/source.<i>.csv`, holds each SASS line's stall samples by reason, and
   `WarpStateStats`);
   then each launch the region captured is written as its run manifest, `DIR/profiled/launch<i>.run.manifest.json`
   (`write_manifests`, one process: each launch's rows of the details page read by warpline's run-manifest code as its kernel's
   only launch, named by the kernel as the profiler printed it and its ordinal among that kernel's launches), and the launches
   in the order they ran are `DIR/profiled.launches.json`.
2. THE TIMED PIECE (`piece --kind timed --found NAME=PROFILED_PIECE`), every build in one session on one box, the twin's times
   and the stamped run being one box's pair: THE PLAIN TWIN'S TIMES, `plain.times.json`: `time` on the shipped build;
   THE STAMPED
   RUN, `stamped/`: `warpline run --stamps -o stamped -- <this file> stamped ARM CELL ...` on the stamped variant
   (`//:library_stamped`, handed in as `FSLA_STAMPED_LIBRARY`): each stamped launch's record,
   `stamped/records/launch<i>.record.json`
   (`fsla_trace_write`: the launch's warps' edges, its `twin` the plain and the stamped kernel's times), and its run manifest,
   `stamped/launch<i>.run.manifest.json` (`warpline run-manifest --record R --place K`), placed at the profiled launch
   of the same
   function and ordinal (`profiled.launches.json` of the build's profiled piece), so the floor gate judges the two as
   one kernel.
   warpline judges the twin; this file compares nothing.

`launch`, THE PROFILED TASK: the arm built on the cell as a timing entry builds it (`measure.provider.timed`), reset, launched
once outside the region (its first launch: the extension's load, the allocator's first blocks), reset, and launched once inside
it -- `cudaProfilerStart` and `cudaProfilerStop` through torch, the device synchronized at both ends: warpline's region, whose
launches a profiled run captures and no other (docs/run-layer.md of the pinned warpline).

`time`, THE TWIN'S TIMES (`times`): the arm on the cell, launched once, then `--reps` times under torch's profiler, reset
before each (the reset's copies and fills are not kernels, not timed: `is_kernel`); each kernel's device time by its
function's name and its ordinal among that function's launches in a call (`tools/kernels.py`'s `function_name`), the
median over the calls, in nanoseconds.

`stamped`, THE STAMPED TASK: the stamped variant's own times (its rows bound before each call), then one call with its rows
zeroed and bound, each stamped launch's record written into the run with its twin: the plain kernel's median (`--plain`) and
the stamped kernel's, one unit, measured in this session; the launches it recorded are written to `--launches`, and the call's
launches on the device's one timer beside them (`call_spans`, `stamped.call.json`: a call of several launches, how each fell
against the others)."""
from __future__ import annotations

import argparse
import datetime
import json
import os
import statistics
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).absolute().parents[1]
#: the work functions, each kernel's module by its stem (`<arm>_work`), as the floor gate imports them (measure/floors)
WORKS = ROOT / "measure" / "floors"
#: the card the floor's metrics are read at by default: the descriptor warpline ships for the perf cells' card
RATES = "h100-80gb-hbm3"
#: the calls the twin's times are the median of, in each binary
REPS = 20
#: the rounds a variant row's twin times alternate its builds in (`_timed`): each build's calls in `ROUNDS` runs, the builds in
#: turn
ROUNDS = 4
#: the entries a stamped call binds before it knows its launches (a warp a row of warpline's head and its kernel's declared
#: `kStampCap`, `common/stamp_rows.cuh`): its own launches then size the entries its recorded call binds. The prefill's call on
#: its perf cell takes about 18M (the carry's rows about 12.7M, the intra's 5.3M), so 2^25 (256 MB)
ROWS = 1 << 25
#: warpline's row head, in entries (`warpline/entry.hpp`'s `kHead`)
ROW_HEAD = 16
#: warpline's entry kinds a call's span reads (`warpline/entry.hpp`'s `Kind`): the timer's reading of the entry before it,
#: and the launch's two edges
KIND_TIME, KIND_LAUNCH_BEGIN, KIND_LAUNCH_END = 6, 7, 8
#: the stamped run's file of the call's launches on the device's one timer (`call_spans`)
CALL_SPANS = "stamped.call.json"


def entries_for(launches: list[list[str]]) -> int:
    """THE ENTRIES a recorded call's launches need, from `fsla_trace_launches`'s `kernel first blocks warps cap` lines: each
    warp's row is warpline's head and the `cap` entries its kernel declares, as `common/stamp_rows.cuh`'s `entries_for`."""
    return sum(int(blocks) * int(warps) * (ROW_HEAD + int(cap)) for _, _, blocks, warps, cap in launches)


def call_spans(rows: list[list[int]], launches: list[list[str]]) -> dict:
    """THE CALL'S LAUNCHES ON ONE CLOCK, from a recorded call's rows (``[word, event]`` an entry, the bound buffer's
    host copy) and its launches (`fsla_trace_launches`'s ``kernel first blocks warps cap`` lines): each launch's span on
    the device's nanosecond timer, from the earliest timer reading of a warp's launch-begin mark to the latest of a
    launch-end mark (a mark's second entry, ``kTime``, follows its stamp), every reading a signed 32-bit offset from the
    call's first (the timer's low word wraps in 4.3 s, a call is far shorter), shifted so the call starts at 0. A
    record's own nanosecond axis starts at its earliest tie, so its launches' records cannot say how the call's launches
    fell against each other; this does: ``{"launches": [{"kernel", "begin_ns", "end_ns"}], "span_ns", "overlap_ns"}``,
    ``overlap_ns`` each launch's time under the one before it (the intra's under the carry's, a dependent launch's): a stamped
    call binds every launch's rows before its first launch (docs/specs/measurement/stamps.md#bound-before-the-first-launch), so
    nothing sits between its launches."""
    mask, origin, found = 0xFFFFFFFF, None, []
    for kernel, first, blocks, warps, cap in launches:
        first, rows_of, cap = int(first), int(blocks) * int(warps), int(cap)
        edges: dict[int, list[int]] = {KIND_LAUNCH_BEGIN: [], KIND_LAUNCH_END: []}
        for w in range(rows_of):
            at = first + w * (ROW_HEAD + cap)
            issued = rows[at][0] & mask
            before = None
            for word, event in rows[at + ROW_HEAD: at + ROW_HEAD + min(issued, cap)]:
                kind = (event & mask) >> 16
                if kind == KIND_TIME and before in edges:
                    origin = word & mask if origin is None else origin
                    edges[before].append((((word & mask) - origin + (1 << 31)) & mask) - (1 << 31))
                before = kind
        if not edges[KIND_LAUNCH_BEGIN] or not edges[KIND_LAUNCH_END]:
            raise SystemExit(f"perf_run: {kernel}'s rows hold no launch edge: the rows are not this call's")
        found.append({"kernel": kernel, "begin_ns": min(edges[KIND_LAUNCH_BEGIN]), "end_ns": max(edges[KIND_LAUNCH_END])})
    start = min(f["begin_ns"] for f in found)
    for f in found:
        f["begin_ns"] -= start
        f["end_ns"] -= start
    overlap = [max(0, min(a["end_ns"], b["end_ns"]) - b["begin_ns"]) for a, b in zip(found, found[1:])]
    return {"launches": found, "span_ns": max(f["end_ns"] for f in found), "overlap_ns": overlap}


def _dev_config():
    """The dev config, loaded where a command needs the machine's settings (warpline's package, the profiler): a graph
    action that imports this module (`write_manifests`) reads none."""
    sys.path.insert(0, str(ROOT / "tools"))
    import dev_config

    return dev_config


#: the Nsight Compute CLI `run` is handed (`--ncu`): the graph's `@nsight_compute`, which a perf-cell row's action hands in
NCU: list[str] = []


def _ncu() -> str:
    if not NCU:
        raise SystemExit("perf_run: a profiled run takes the graph's Nsight Compute (`--ncu`), which its row hands it: "
                         "`bazel build //measure/floors:<name>.perf_run`")
    return NCU[0]


def _warpline() -> str:
    """The directory that holds warpline's package: the pinned module's, which a perf-cell row's action hands in
    (`dev_config.warpline_python`)."""
    found = _dev_config().warpline_python()
    if not found:
        raise SystemExit(
            "perf_run: warpline's package is not here: build its row, `bazel build //measure/floors:<name>.perf_run`"
        )
    return found


def _stamped_library() -> str:
    """The directory that holds the stamped variant as the plugin's package, which a perf-cell row's action hands in."""
    found = _dev_config().stamped_library()
    if not found:
        raise SystemExit(
            "perf_run: the stamped variant is not here: build its row, `bazel build //measure/floors:<name>.perf_run`"
        )
    return found


#: THE SM CLOCK THE FLOOR IS ASKED AT, GHz: `bazel/floor.bzl`'s `CLOCK_GHZ` (a test holds the two equal); the counters' bands
#: are priced at it
FLOOR_CLOCK_GHZ = 1.98


def metrics(work: str, cell: str, rates: str) -> list[str]:
    """The metrics a profiled run on `cell` collects: those the floor of the work function `<work>_work:work` expects
    (`warpline.floor.metrics`), called with the cell's facts (`fsla_devtools.cells.facts`, the object `kernel_floor` hands
    it)."""
    sys.path[:0] = [_warpline(), str(WORKS)]
    from fsla_devtools.cells import facts
    from warpline import facts as hardware
    from warpline import floor

    found = facts()
    if cell not in found:
        raise SystemExit(f"perf_run: no central cell {cell!r}")
    try:
        return floor.metrics(
            floor.floor(
                floor.work_of(f"{work}_work:work", found[cell]), hardware.rates_of(rates), found[cell], FLOOR_CLOCK_GHZ
            )
        )
    except (ValueError, floor.FloorError) as e:
        raise SystemExit(
            f"perf_run: {work}'s floor does not price {cell}: {e} (`--standard` takes warpline's standard counters)"
        ) from None


def standard_metrics() -> list[str]:
    """WARPLINE'S STANDARD COUNTERS (`warpline.floor.metrics()` with no floor: every stream's counter a profiled run carries
    everywhere), the metrics of a kernel's run on a cell no work function prices."""
    sys.path[:0] = [_warpline()]
    from warpline import floor

    return floor.metrics()


def _env(profiled: bool, stamped: bool, library: str | None = None) -> dict:
    """A task's environment: warpline's package and this tree, and the stamped variant first where the task is stamped (its
    plugin package precedes the shipped build's, and the task's provider refuses a binary whose record says otherwise);
    `library`, a build variant's (`--variant`) plain or stamped build, in its place where the task is of a variant."""
    path = ([library or _stamped_library()] if stamped or library else []) + [_warpline(), str(ROOT)]
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(path)}
    if profiled:
        #: the pinned Nsight Compute, which warpline's runner finds by `CUDA_HOME` (`ncu` at its root)
        env["CUDA_HOME"] = str(Path(_ncu()).parent)
    return env


#: EVERY LAUNCH'S RUN MANIFEST in one process: the details page split by launch (its `ID`) in one pass, each launch's rows
#: read by warpline's own `run-manifest` code as its kernel's only launch (its kernel's place, without another kernel's)
_MANIFESTS = r"""
import csv, io, json, sys, tempfile
from pathlib import Path
from warpline import cli, command, manifest
details, out = Path(sys.argv[1]), Path(sys.argv[2])
#: the kernel's regions file and the library's line listing (`--regions`, `--lines`), or "-": a launch of the library's own
#: kernels whose source page the profile holds (`source.<i>.csv` beside the details) gets its samples grouped into them
regions, lines = (None if a == "-" else Path(a) for a in sys.argv[3:5])
modules = command.available()
with details.open(newline="") as page:
    rows = list(csv.reader(page))
head = rows[0]
at, kernel_at = head.index("ID"), head.index("Kernel Name")
launches = {}
for row in rows[1:]:
    launches.setdefault(row[at], []).append(row)
split = Path(tempfile.mkdtemp())
done = []
for i, mine in enumerate(launches.values()):
    text = io.StringIO()
    csv.writer(text, quoting=csv.QUOTE_ALL, lineterminator="\n").writerows([head, *mine])
    one = split / f"launch{i}.csv"
    one.write_text(text.getvalue())
    source = details.parent / f"source.{i}.csv"
    grouped = regions is not None and source.exists() and "fsla::" in mine[0][kernel_at]
    made = cli.made_run_manifest(modules, {"--record": [], "--profile": [str(one), *([str(source)] if grouped else [])]},
                                 mine[0][kernel_at], launch=0,
                                 regions=(str(regions), str(lines)) if grouped else (None, None))
    (out / f"launch{i}.run.manifest.json").write_text(manifest.dumps(made))
    done.append(mine[0][kernel_at])
    one.unlink()
split.rmdir()
print(json.dumps(done))
"""


def write_manifests(profiled: Path, out: Path, env: dict, regions: Path | None = None,
                    lines: Path | None = None) -> list[tuple[str, int, Path]]:
    """Each launch a profiled run's details page (`profiled/details.csv`) holds written as its run manifest,
    `out/launch<i>.run.manifest.json`, in the order the launches ran (`_MANIFESTS`, under `env`, which names warpline):
    `(kernel name, its ordinal among the kernel's launches in the order they ran, the file)`. With the kernel's `regions` and
    the library's line listing `lines`, a library launch's manifest carries its samples grouped into the regions (warpline's
    `regions` part, from the launch's source page)."""
    out.mkdir(parents=True, exist_ok=True)
    if (regions is None) != (lines is None):
        raise SystemExit("perf_run: --regions and --lines are given together")
    done = subprocess.run([sys.executable, "-c", _MANIFESTS, str(profiled / "details.csv"), str(out),
                           str(regions or "-"), str(lines or "-")], env=env, capture_output=True, text=True, check=True)
    seen: Counter = Counter()
    written = []
    for i, kernel in enumerate(json.loads(done.stdout.strip().splitlines()[-1])):
        written.append((kernel, seen[kernel], out / f"launch{i}.run.manifest.json"))
        seen[kernel] += 1
    return written


def by_function(names: list[str]) -> list[tuple[str, int]]:
    """Each launch's function (`tools/kernels.py`'s `function_name` of its name) and its ordinal among that function's
    launches, in order: how a profiled launch, a timed one and a stamped one of one call are told to be the same launch."""
    sys.path.insert(0, str(ROOT / "tools"))
    import kernels

    seen: Counter = Counter()
    out = []
    for name in names:
        function = kernels.function_name(name)
        out.append((function, seen[function]))
        seen[function] += 1
    return out


def placed(stamped: list[tuple[str, int]], profiled: list[str]) -> list[str]:
    """The profiled launch's kernel name each stamped launch is placed at: the one of the same function and ordinal. A stamped
    launch the profiled run has no such launch of is refused: the two runs are not one call's."""
    at = dict(zip(by_function(profiled), profiled))
    missing = [key for key in stamped if key not in at]
    if missing:
        raise SystemExit(
            f"perf_run: the stamped run's launches {missing} are not the profiled run's ({sorted(at)}): not one call's"
        )
    return [at[key] for key in stamped]


def twins(plain: dict, stamped: dict, launched: list[tuple[str, int]]) -> list[tuple[float, float]]:
    """Each stamped launch's twin, `(plain, recorded)` nanoseconds: the medians the two binaries' times gave the launch's
    function and ordinal. A launch either binary did not time is refused."""
    out = []
    for function, ordinal in launched:
        name = f"{function}#{ordinal}"
        if name not in plain or name not in stamped:
            raise SystemExit(
                f"perf_run: {name} is not timed by {'the shipped build' if name not in plain else 'the stamped variant'}"
            )
        out.append((plain[name], stamped[name]))
    return out


def is_kernel(name: str) -> bool:
    """Whether a device event is a KERNEL launch, as a profiled run captures it. The profiler also lists the copies and fills
    the subject's reset makes before each timed call (`Memcpy DtoD ...`, `Memset ...`: the decode step's `plane.copy_(entry)`
    restoring the 52 MB plane, ~35 us): they are harness, not the arm's launches, and the stamped and profiled runs never see
    them, so the twin's times leave them out."""
    return not name.startswith(("Memcpy", "Memset"))


def medians(spans: list[tuple[str, float]], reps: int) -> dict[str, float]:
    """`{<function>#<ordinal>: median ns}` over `reps` calls' kernels in the order they ran (`(name, ns)`): a function that did
    not run the same number of times in each call is refused."""
    found: dict[str, list[float]] = defaultdict(list)
    for (function, _), (_, ns) in zip(by_function([name for name, _ in spans]), spans):
        found[function].append(ns)
    out = {}
    for function, each in found.items():
        if len(each) % reps:
            raise SystemExit(f"perf_run: {function} ran {len(each)} times in {reps} calls: not the same launches each call")
        per_call = len(each) // reps
        for j in range(per_call):
            out[f"{function}#{j}"] = statistics.median(each[j::per_call])
    return out


def _profiled(me: str, arm: str, cell: str, out: Path, chosen: list[str], variant: str | None,
              library: str | None, regions: Path | None = None,
              lines: Path | None = None) -> list[tuple[str, int]] | int:
    """THE PROFILED RUN into `out/profiled`, a run manifest a launch: `[(kernel, ordinal)]` in the order they ran, or the
    failing status; with `regions` and `lines`, each library launch's samples grouped into the kernel's regions."""
    env = _env(profiled=True, stamped=False, library=library)
    profiled = out / "profiled"
    #: the row's action needs `gpu_clock_lock`: its worker holds the clock, and the profiler leaves it as it is
    command = [sys.executable, "-m", "warpline", "run", "--profile", ",".join([*chosen, "clock-control=none"]),
               "-o", str(profiled), "--", sys.executable, me, "launch", arm, cell,
               *(["--variant", variant] if variant else [])]
    if subprocess.run(command, env=env).returncode:
        return 1
    try:
        written = write_manifests(profiled, profiled, env, regions, lines)
    except subprocess.CalledProcessError as e:
        return e.returncode
    for kernel, launch, path in written:
        print(json.dumps({"manifest": str(path), "kernel": kernel, "launch": launch}))
    return [(kernel, launch) for kernel, launch, _ in written]


def combined(rounds: list[dict[str, float]]) -> dict[str, float]:
    """THE TIMES OF A BUILD'S ROUNDS as one: each kernel's median over the rounds' medians (one round is its own). A kernel a
    round did not time is refused: the rounds are not one call's."""
    if any(set(r) != set(rounds[0]) for r in rounds):
        raise SystemExit(f"perf_run: the rounds time different launches ({[sorted(r) for r in rounds]})")
    return {name: statistics.median(r[name] for r in rounds) for name in rounds[0]}


def _timed(me: str, arm: str, cell: str, outs: dict, reps: int, rounds: int, libraries: dict) -> int:
    """THE PLAIN TWINS' TIMES of every build, `out/plain.times.json` each, INTERLEAVED where there are several: in each of
    `rounds` rounds every build in turn times `reps // rounds` calls (the last round the remainder), so a clock or
    thermal drift of the session falls on all of them alike; each build's times are the median of its rounds' medians
    (`combined`; one round, one build: `reps` calls)."""
    if rounds < 1 or rounds > reps:
        raise SystemExit(f"perf_run: {rounds} rounds of {reps} calls: a round times at least one call")
    each = [reps // rounds + (1 if r < reps % rounds else 0) for r in range(rounds)]
    for r, n in enumerate(each):
        for name, out in outs.items():
            part = out / (f"plain.times.round{r}.json" if rounds > 1 else "plain.times.json")
            named = ["--variant", name] if name else []
            if subprocess.run([sys.executable, me, "time", arm, cell, "--reps", str(n), "--out", str(part), *named],
                              env=_env(profiled=False, stamped=False, library=libraries.get(name, (None,
                              None))[0])).returncode:
                return 1
    if rounds > 1:
        for out in outs.values():
            got = [json.loads((out / f"plain.times.round{r}.json").read_text()) for r in range(rounds)]
            (out / "plain.times.json").write_text(json.dumps(combined(got), indent=1, sort_keys=True) + "\n")
    return 0


def _stamped(me: str, arm: str, cell: str, out: Path, reps: int, found: list[tuple[str, int]], variant: str | None,
             library: str | None) -> int:
    """THE STAMPED RUN into `out/stamped`: each stamped launch's record and its run manifest, placed at the profiled launch of
    its function."""
    plain, stamped, recorded = out / "plain.times.json", out / "stamped", out / "stamped.launches.json"
    env = _env(profiled=False, stamped=True, library=library)

    if subprocess.run(
        [
            sys.executable,
            "-m",
            "warpline",
            "run",
            "--stamps",
            "-o",
            str(stamped),
            "--",
            sys.executable,
            me,
            "stamped",
            arm,
            cell,
            "--plain",
            str(plain),
            "--reps",
            str(reps),
            "--launches",
            str(recorded),
            *(["--variant", variant] if variant else []),
        ],
        env=env,
    ).returncode:
        return 1

    launched = [(function, ordinal) for function, ordinal in json.loads(recorded.read_text())]
    for i, kernel in enumerate(placed(launched, [k for k, _ in found])):
        path = stamped / f"launch{i}.run.manifest.json"
        done = subprocess.run(
            [
                sys.executable,
                "-m",
                "warpline",
                "run-manifest",
                "--record",
                str(stamped / "records" / f"launch{i}.record.json"),
                "--place",
                kernel,
                "-o",
                str(path),
            ],
            env=env,
        )
        if done.returncode:
            return done.returncode
        print(json.dumps({"manifest": str(path), "kernel": kernel, "stamped": True}))
    return 0


def chosen_metrics(arm: str, cell: str, rates: str, work: str | None) -> list[str]:
    """THE PROFILED RUN'S METRICS, the first step of a row's `run` (before any device work): the floor's of the work function
    (`work` or the arm's) on `cell`, or warpline's standard counters (`STANDARD`)."""
    return standard_metrics() if work == STANDARD else metrics(work or arm, cell, rates)


def _libraries(variants: dict) -> dict:
    """Each build's libraries, the shipped build's (`None`) none of its own."""
    return {None: (None, None), **(variants or {})}


def _where(out: Path, name: str | None, variants: dict) -> Path:
    """A build's directory in a piece: the piece's own where the row names no variant, else `shipped/` or `<variant>/`."""
    return out if not variants else out / (name or "shipped")


def profiled_piece(arm: str, cell: str, out: Path, rates: str, work: str | None, build: str | None, variants: dict,
                   sections: list[str], regions: Path | None = None, lines: Path | None = None) -> int:
    """THE PROFILED PIECE of one build (`build`: None for the shipped build, else a variant's name) into `out`: its
    `profiled/` run, a run manifest a launch, and `profiled.launches.json`, the launches in the order they ran (`[kernel,
    ordinal]` each), which the timed piece places the stamped launches by. The metrics are the floor's of the work function
    (`chosen_metrics`), and `sections` a stall census row's, beside them. The shipped build's profile is grouped into the
    kernel's `regions` by the library's line listing `lines` (the listing is the shipped library's: a variant's is not)."""
    out.mkdir(parents=True, exist_ok=True)
    me = str(Path(__file__).absolute())
    chosen = [*chosen_metrics(arm, cell, rates, work), *sections]
    shipped = build is None
    got = _profiled(me, arm, cell, out, chosen, build, _libraries(variants)[build][0],
                    regions if shipped else None, lines if shipped else None)
    if isinstance(got, int):
        return got
    (out / LAUNCHES).write_text(json.dumps(got) + "\n")
    return 0


def timed_piece(arm: str, cell: str, out: Path, reps: int, variants: dict, rounds: int,
                found: dict[str | None, Path]) -> int:
    """THE TIMED PIECE of every build in one session on one box, into `out` (a directory a build with variants, else the
    one build's files): the twins' times INTERLEAVED in `rounds` rounds (`_timed`), then each build's stamped run. The twin
    compares a build's plain median and its stamped median, so the two are always one box's. `found` is each build's
    profiled piece (`profiled.launches.json`), the launches its stamped launches are placed at."""
    me = str(Path(__file__).absolute())
    libraries = _libraries(variants)
    outs = {name: _where(out, name, variants) for name in libraries}
    for where in outs.values():
        where.mkdir(parents=True, exist_ok=True)
    if _timed(me, arm, cell, outs, reps, rounds, libraries):
        return 1
    for name, where in outs.items():
        launches = [(kernel, ordinal) for kernel, ordinal in json.loads((found[name] / LAUNCHES).read_text())]
        if _stamped(me, arm, cell, where, reps, launches, name, libraries[name][1]):
            return 1
    return 0


def _built(arm: str, cell: str, stamped: bool, variant: str | None = None):
    """The arm on the cell as the provider builds it (`measure.provider.timed`); `variant` names the build variant the binary
    must be
    (its switch's `params` key, true), which the provider refuses any other binary for. The tree goes after the import path the
    task was given: it holds the shipped build, which a stamped or variant task's binary placed first stays ahead of."""
    if str(ROOT) not in sys.path:
        sys.path.append(str(ROOT))
    from fsla_devtools.cells import build, central

    from measure.provider import timed

    if stamped:
        #: a subject's build calls its launch once (the first call raises a refusing clause; it warms the op), and the stamped
        #: variant refuses any launch with no rows bound: scratch rows are bound for the build, each timed call binds its own
        _BUILD_ROWS[:] = [_rows(ROWS)]
        _bind(_BUILD_ROWS[0])
    return timed(build(central().cell(cell)), {"arm": arm, "stamped": stamped, **({variant: True} if variant else {})})


def launch(arm: str, cell: str, variant: str | None = None) -> int:
    """THE PROFILED TASK: the arm on the cell, its first launch outside the region and one launch inside it."""
    import torch

    built = _built(arm, cell, stamped=False, variant=variant)
    for inside in (False, True):
        if built.reset is not None:
            built.reset()
        torch.cuda.synchronize()
        if inside:
            torch.cuda.profiler.start()
        built.call()
        torch.cuda.synchronize()
        if inside:
            torch.cuda.profiler.stop()
    return 0


def _rows(n: int):
    """The stamped variant's entries, zeroed: `n` of them, two int32 words each."""
    import torch

    return torch.zeros((n, 2), dtype=torch.int32, device="cuda")


#: the scratch rows a stamped task's build is bound to, held so the device buffer outlives the binding (`_built`)
_BUILD_ROWS: list = []


def _bind(rows) -> None:
    """Bind the stamped variant's rows: every launch since takes its warps' rows from them (`fsla_trace_bind`)."""
    import torch

    from fsla.ops._ext import extension

    extension()  # loading the extension registers `torch.ops.fsla`: a task's build binds before it builds
    torch.ops.fsla.fsla_trace_bind(rows)


def _call(built, rows=None) -> None:
    """One call of the arm, reset first; the stamped variant's rows bound before it, where given."""
    import torch

    if built.reset is not None:
        built.reset()
    if rows is not None:
        _bind(rows)
    built.call()
    torch.cuda.synchronize()


def times(built, reps: int, rows=None) -> dict[str, float]:
    """THE TWIN'S TIMES: each kernel's median device time over `reps` calls, in nanoseconds, by `<function>#<ordinal>`."""
    from torch.autograd import DeviceType
    from torch.profiler import ProfilerActivity, profile

    _call(built, rows)
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(reps):
            _call(built, rows)
    ran = sorted((e for e in prof.events() if e.device_type == DeviceType.CUDA and is_kernel(e.name)),
                 key=lambda e: e.time_range.start)
    return medians([(e.name, 1000.0 * (e.time_range.end - e.time_range.start)) for e in ran], reps)


def time_task(arm: str, cell: str, reps: int, out: Path, variant: str | None = None) -> int:
    """THE PLAIN TWIN'S TIMES, of the shipped build (the build variant's, where one is named), into `out`."""
    out.write_text(json.dumps(times(_built(arm, cell, stamped=False, variant=variant), reps), indent=1, sort_keys=True) + "\n")
    return 0


def stamped_task(arm: str, cell: str, plain: Path, reps: int, recorded: Path, variant: str | None = None) -> int:
    """THE STAMPED TASK: the stamped variant's times (the build variant's stamped build, where one is named), then one call
    recorded,
    a record a stamped launch with its twin."""
    import torch

    built = _built(arm, cell, stamped=True, variant=variant)
    mine = times(built, reps, _rows(ROWS))
    listed = [line.split() for line in torch.ops.fsla.fsla_trace_launches().splitlines()]
    rows = _rows(entries_for(listed))
    _call(built, rows)
    called = [line.split() for line in torch.ops.fsla.fsla_trace_launches().splitlines()]
    launched = by_function([line[0] for line in called])
    host = rows.cpu()
    (recorded.parent / CALL_SPANS).write_text(json.dumps(call_spans(host.tolist(), called), indent=1) + "\n")
    for i, (twin_plain, twin_stamped) in enumerate(twins(json.loads(plain.read_text()), mine, launched)):
        if not torch.ops.fsla.fsla_trace_write(host, i, f"launch{i}", twin_plain, twin_stamped):
            raise SystemExit("perf_run: the stamped task wrote no record: run it under `warpline run --stamps`")
    recorded.write_text(json.dumps(launched) + "\n")
    return 0


#: a perf-cell run's sample directory's output: what ran and the runs' files, by their names among the sample's parts
RUNS = "runs.json"
#: a piece's launches in the order they ran (`profiled_piece`) and the box it ran on (`piece`): files no sample keeps
LAUNCHES = "profiled.launches.json"
PIECE = "piece.json"
#: the work a run names where it takes warpline's standard counters (`--standard`): no work function prices its cell
STANDARD = "standard"
#: the sample's directory of the static manifests, a build each (`--static NAME=FILE`)
STATIC = "static"
#: the builds a row stores the static manifests of: the shipped build and the stamped variant, and each build variant
#: (`--variant`)
#: as its own name and its stamped build as `stamped_<name>`
VARIANTS = ("shipped", "stamped")
#: the part of a variant's name its stamped build's static manifests are stored under
STAMPED_PREFIX = "stamped_"


def builds(variants: list[str]) -> list[str]:
    """The builds a sample's static manifests come from: the shipped build and the stamped variant, then each named build
    variant and
    its stamped build."""
    return [*VARIANTS, *(name for v in variants for name in (v, STAMPED_PREFIX + v))]


def static_parts(given: list[str], wanted: tuple[str, ...] = VARIANTS) -> list[tuple[str, Path]]:
    """`[(part name, file)]` of the handed static manifests (`NAME=FILE` each, a built architecture a file), refused where a
    name is not
    one of `wanted` or a build's manifests are missing: a sample holds the manifests of every build it names or none is
    written."""
    out = []
    for item in given:
        variant, _, path = item.partition("=")
        if variant not in wanted or not path:
            raise SystemExit(f"perf_run: a static manifest is VARIANT=FILE (a build's name), VARIANT one of {wanted}; "
                             f"got {item!r}")
        out.append((f"{STATIC}/{variant}/{Path(path).name}", Path(path)))
    missing = [v for v in wanted if not any(name.startswith(f"{STATIC}/{v}/") for name, _ in out)]
    if missing:
        raise SystemExit(f"perf_run: no static manifest of the {', '.join(missing)} build handed in: "
                         "a sample keeps every build's")
    return out


def variant_builds(given: list[str]) -> dict[str, tuple[str, str]]:
    """`{variant: (its plain library's directory, its stamped library's)}` of the handed `--variant NAME=PLAIN,STAMPED`,
    refused where
    one is malformed or named twice."""
    out: dict[str, tuple[str, str]] = {}
    for item in given:
        name, _, dirs = item.partition("=")
        plain, _, stamped = dirs.partition(",")
        if not (name and plain and stamped) or name in VARIANTS or name in out:
            raise SystemExit(f"perf_run: a build variant is NAME=PLAIN_DIR,STAMPED_DIR, named once and not {VARIANTS}; "
                             f"got {item!r}")
        out[name] = (plain, stamped)
    return out


def labelled(label: str, variant: str | None) -> str:
    """The label a build's sample is stored at: the row's own for the shipped build, `<label>.<variant>` for a build variant (a
    record
    of the shipped build is never a variant's, so the floor gate's newest sample at the row's label stays the shipped
    build's)."""
    return label if variant is None else f"{label}.{variant}"


def stage(a, tree: Path) -> dict:
    """THE ROW'S TREE laid out at `tree` (`a.files`, fsla-devtools' `instrument` list) and the environment its runs start in:
    the stamped variant, warpline's package, and the pricing primitive's library at its path in the tree (`a.pricing`;
    warpline's import finds it by `WARPLINE_PRICING_LIB`, a built file never being beside the package's sources).
    Paths the action hands in are relative to its working directory, so they are made absolute: the runs start in the
    tree."""
    from fsla_devtools.instrument import lay_out, read_files

    lay_out(read_files(a.files), tree)
    return {**os.environ, "FSLA_STAMPED_LIBRARY": str(tree / a.stamped),
            "FSLA_WARPLINE_PYTHON": str(Path(os.environ.get("FSLA_WARPLINE_PYTHON", "")).absolute()),
            "WARPLINE_PRICING_LIB": str(tree / a.pricing)}


#: WHAT A TASK'S BINARY SAYS IT IS: its build record's fields the provider's check reads (`measure/provider.py`)
RECORD_FIELDS = ("stamped", "decode_eight_warps", "iteration")


def task_records(variants: dict, tree: Path) -> list[dict]:
    """THE BUILD RECORD EACH TASK OF A ROW IMPORTS, in the tree as `stage` laid it out: for the shipped build and each variant
    (`run`'s order), its plain tasks (profiled, twin's times) and its stamped task, each started in the environment `run`
    gives it (`_env`, the library it names) and asked which `fsla_cu13._build_config` it loads -- `[{"build", "task",
    "record"}]`. A task whose binary is not the one its name asks for is refused by the provider on the card; this
    is the same question on a CPU (`tests/unit/test_perf_run_tree.py`). The question is asked by a script outside the tree,
    so that the tree's own `fsla_cu13` is found as a task finds it, by `PYTHONPATH`'s order and the package's `__path__`."""
    import tempfile

    libraries: dict = {None: (None, None)}
    for name, (plain, stamped) in variants.items():
        libraries[name] = (str(tree / plain), str(tree / stamped))
    asker = ("import json, sys\nfrom fsla_cu13._build_config import BUILD_CONFIG as b\n"
             "print(json.dumps({k: b.get(k) for k in sys.argv[1:]}))\n")
    found = []
    with tempfile.TemporaryDirectory(prefix="perf-run-ask-") as ask:
        script = Path(ask) / "ask.py"
        script.write_text(asker)
        for name, pair in libraries.items():
            for stamped in (False, True):
                env = _env(profiled=False, stamped=stamped, library=pair[int(stamped)])
                done = subprocess.run([sys.executable, str(script), *RECORD_FIELDS], env=env, cwd=tree,
                                      capture_output=True, text=True)
                if done.returncode:
                    raise SystemExit(f"perf_run: the {name or 'shipped'} build's {'stamped' if stamped else 'plain'} task "
                                     f"loads no build record:\n{done.stderr}")
                task = "stamped" if stamped else "plain"
                found.append({"build": name or "shipped", "task": task, "record": json.loads(done.stdout)})
    return found


def print_records(given: list[str]) -> int:
    """`task_records` of this tree (`ROOT`) in this process's environment, printed as one JSON line."""
    print(json.dumps(task_records(variant_builds(given), ROOT)))
    return 0


def check(arm: str, cell: str, a) -> int:
    """THE CPU CHECKS OF A ROW'S TREE (`sample --floor-only`, `--records-only`): the handed files laid out as the tree the
    pieces run in (`a.files`, fsla-devtools' `instrument` list), and either the floor step's metrics computed in it (no
    device) or the build record each task would import printed (`task_records`)."""
    import tempfile

    if not (a.floor_only or a.records_only):
        raise SystemExit("perf_run: a row's sample is assembled from its pieces (`piece`, `assemble`); `sample` is the "
                         "tree's CPU check, `--floor-only` or `--records-only`")
    with tempfile.TemporaryDirectory(prefix="perf-run-") as scratch:
        tree = Path(scratch) / "tree"
        base = stage(a, tree)
        if a.floor_only:
            #: the floor step alone, the first of the profiled piece, in the tree as the device action lays it out
            floor = [sys.executable, str(tree / "tools" / "perf_run.py"), "floor", arm, cell, "--rates", a.rates]
            floor += (["--work", a.work] if a.work else []) + (["--standard"] if a.standard else [])
            return subprocess.run(floor, env=base, cwd=tree).returncode
        #: in the tree, as the floor step is: its `ROOT` is the tree, as every task's is
        asking = [sys.executable, str(tree / "tools" / "perf_run.py"), "records", *(f"--variant={v}" for v in a.variant)]
        return subprocess.run(asking, env=base, cwd=tree).returncode


def _box() -> dict:
    """WHAT A PIECE RAN ON: the box (`platform.node()`), its devices as `nvidia-smi` names them (model, driver, the SM
    clock it read as the piece ended) and when; no device where the tool is absent."""
    import platform
    import shutil

    smi, devices = shutil.which("nvidia-smi"), []
    if smi:
        done = subprocess.run([smi, "--query-gpu=name,driver_version,clocks.sm", "--format=csv,noheader,nounits"],
                              capture_output=True, text=True, timeout=120)
        for line in done.stdout.splitlines() if not done.returncode else []:
            name, driver, mhz = (f.strip() for f in line.split(","))
            devices.append({"name": name, "driver": driver, "sm_clock_mhz": int(mhz) if mhz.isdigit() else None})
    return {"host": platform.node(), "devices": devices,
            "date": datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds")}


def piece(kind: str, arm: str, cell: str, out: Path, a) -> int:
    """A PERF-CELL ROW'S PIECE, one device action (`bazel/perf_run.bzl`): the handed files laid out as a tree (`a.files`,
    fsla-devtools' `instrument` list) and `run_piece` started there under the device, its worker holding the card exclusive
    (the needs of the row; the piece takes no lock) -- into `out`, with `piece.json` beside it naming the box it ran on. A
    preemption reruns the piece in flight and no other. The pieces are `profiled` (one build's profiled run, `--build`:
    `shipped` or a variant's name) and `timed` (every build's twin times and stamped runs in one session: a twin pairs a
    plain and a stamped time, so both are one box's; `--found NAME=DIR` each build's profiled piece)."""
    import tempfile

    variants = variant_builds(a.variant)
    with tempfile.TemporaryDirectory(prefix="perf-run-") as scratch:
        tree = Path(scratch) / "tree"
        base = stage(a, tree)
        command = [sys.executable, str(tree / "tools" / "perf_run.py"), "run-piece", kind, arm, cell, "-o",
                   str(out.absolute()), "--rates", a.rates, "--reps", str(a.reps)]
        command += (["--work", a.work] if a.work else []) + (["--standard"] if a.standard else [])
        command += [x for name, (plain, stamped) in variants.items()
                    for x in ("--variant", f"{name}={tree / plain},{tree / stamped}")]
        command += [x for s in a.section for x in ("--section", s)]
        if kind == "profiled":
            command += ["--build", a.build, "--ncu", str(Path(a.ncu).absolute())]
            if a.regions:
                command += ["--regions", str(tree / a.regions), "--lines", str(tree / a.lines)]
        else:
            for f in a.found:
                name, _, path = f.partition("=")
                command += ["--found", f"{name}={Path(path).absolute()}"]
        return subprocess.run(command, env=base, cwd=tree).returncode


def run_piece(kind: str, arm: str, cell: str, out: Path, a) -> int:
    """The piece itself, in the tree (`piece`): `profiled_piece` or `timed_piece`, then `piece.json`."""
    variants = variant_builds(a.variant)
    work = STANDARD if a.standard else a.work
    if kind == "profiled":
        NCU.append(a.ncu)
        build = None if a.build == "shipped" else a.build
        if build is not None and build not in variants:
            raise SystemExit(f"perf_run: no build variant {a.build!r} named (`--variant`)")
        status = profiled_piece(arm, cell, out, a.rates, work, build, variants, a.section,
                                Path(a.regions) if a.regions else None, Path(a.lines) if a.lines else None)
    else:
        found = {}
        for item in a.found:
            name, _, path = item.partition("=")
            found[None if name == "shipped" else name] = Path(path)
        if set(found) != {None, *variants}:
            raise SystemExit(f"perf_run: the timed piece takes each build's profiled piece ({['shipped', *variants]}), "
                             f"got {sorted(str(n) for n in found)}")
        status = timed_piece(arm, cell, out, a.reps, variants, ROUNDS if variants else 1, found)
    if not status:
        name = "timed" if kind == "timed" else f"profiled:{a.build}"
        (out / PIECE).write_text(json.dumps({"piece": name, **_box()}, indent=1) + "\n")
    return status


def assemble(arm: str, cell: str, out: Path, a) -> int:
    """A PERF-CELL ROW'S SAMPLE, assembled from its pieces (`--piece`: each a `profiled:NAME=DIR` of a build's profiled
    piece and the `timed=DIR` one, every build) with the static manifests of every build (`--static`), written into `out`
    as a sample directory at `a.label` -- the files the one session wrote before, at the same names (`profiled/`,
    `plain.times.json`, `stamped/`, `static/<build>/`), so the floor gate reads it as it did -- and `runs.json` naming the
    pieces (`pieces`: each its name, box, devices and date). No device. A row that names build variants (`--variant`) is a
    directory of samples: `shipped/` at `a.label`, and `<variant>/` at `<label>.<variant>`, each its own runs and the static
    manifests of its own builds, its semantics naming the variant. The pieces must be one card model's; the profiled run's
    counters and the timed run's twins need not be one box's."""
    import shutil

    from fsla_devtools.results import run_id
    from fsla_devtools.results.store_step import write_sample

    variants = variant_builds(a.variant)
    given: dict[str, Path] = {}
    for item in a.piece:
        name, _, path = item.partition("=")
        if name in given or not path:
            raise SystemExit(f"perf_run: a piece is NAME=DIR (`profiled:BUILD` or `timed`), named once; got {item!r}")
        given[name] = Path(path)
    wanted = ["timed", *(f"profiled:{b}" for b in ("shipped", *variants))]
    if sorted(given) != sorted(wanted):
        raise SystemExit(f"perf_run: the row's pieces are {sorted(wanted)}, got {sorted(given)}")
    boxes = {name: json.loads((path / PIECE).read_text()) for name, path in given.items()}
    cards = {tuple(d["name"] for d in box["devices"]) for box in boxes.values()}
    if len(cards) > 1:
        raise SystemExit(f"perf_run: the pieces ran on different cards ({sorted(cards)}): not one row's")
    every = static_parts(a.static, tuple(builds(list(variants))))
    run, date = run_id(), min(box["date"] for box in boxes.values())
    work = STANDARD if a.standard else a.work or arm
    pieces = [{"piece": name, **{k: boxes[name][k] for k in ("host", "devices", "date")}} for name in wanted]
    for name in [None, *variants]:
        where = out if not variants else out / (name or "shipped")
        mine = {None: VARIANTS, **{v: (v, STAMPED_PREFIX + v) for v in variants}}[name]
        where.mkdir(parents=True, exist_ok=True)
        parts = []
        timed = given["timed"] / (name or "shipped") if variants else given["timed"]
        for made in (given[f"profiled:{name or 'shipped'}"], timed):
            for f in sorted(p for p in made.rglob("*") if p.is_file() and p.name not in (PIECE, LAUNCHES)):
                part = f.relative_to(made).as_posix()
                (where / part).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(f, where / part)
                parts.append(part)
        for part, f in every:
            if part.split("/")[1] in mine:
                (where / part).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(f, where / part)
                parts.append(part)
        (where / RUNS).write_text(json.dumps({"arm": arm, "cell": cell, "work": work, "rates": a.rates, "reps": a.reps,
                                              "date": date, "variant": name or "shipped", "pieces": pieces,
                                              "files": parts}, indent=1) + "\n")
        #: a record of the shipped build names no variant (its key is what it was before variants), a variant's names its own
        semantics = {"kind": "perf_run", "arm": arm, "cell": cell, "work": work, "rates": a.rates, "reps": a.reps,
                     **({"variant": name} if name else {})}
        write_sample(where, label=labelled(a.label, name), run=run, output=RUNS, parts=parts, semantics=semantics,
                     provenance={"run": run, "checkouts": {"fsla": json.loads(Path(a.stamp).read_text())},
                                 "hosts": {p["piece"]: p["host"] for p in pieces}})
        print(f"perf_run: {labelled(a.label, name)} sample {run}: {len(parts)} files from {len(pieces)} pieces")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    #: a row's arguments (`perf_run.bzl`'s tree rule writes them), which its pieces, their assembly and the CPU check take
    row = argparse.ArgumentParser(add_help=False)
    row.add_argument("arm")
    row.add_argument("cell")
    row.add_argument("--files", required=True, type=Path,
                     help="the files to lay out as the tree (fsla-devtools' instrument list)")
    row.add_argument("--pricing", required=True, help="the pricing primitive's library, at its path in the tree")
    row.add_argument("--stamped", required=True, help="the stamped variant's directory in the tree (`//:library_stamped`)")
    row.add_argument("--label", required=True, help="the label the sample is stored at")
    row.add_argument("--stamp", required=True, type=Path, help="the workspace's stamp, the commit the sample names")
    row.add_argument("--ncu", help="the graph's Nsight Compute CLI (the profiled piece's)")
    row.add_argument("--work", help="the work function's stem whose floor names the metrics (default: the arm)")
    row.add_argument("--rates", default=RATES, help=f"the card's rates the floor's metrics are read at (default {RATES})")
    row.add_argument("--standard", action="store_true",
                     help="warpline's standard counters in place of the floor's (a kernel no work function prices)")
    row.add_argument("--static", action="append", default=[], help="NAME=FILE: a build's static manifest, stored as a part")
    row.add_argument("--variant", action="append", default=[],
                     help="NAME=PLAIN_DIR,STAMPED_DIR: a build variant (a measurement-only switch's name: "
                          "`decode_eight_warps`) run beside the shipped build, its libraries' directories in the tree")
    row.add_argument("--reps", type=int, default=REPS, help=f"the calls each twin's time is the median of (default {REPS})")
    row.add_argument("--section", action="append", default=[],
                     help="a profiler section the profiled piece collects beside the floor's metrics (a stall census: "
                          "`SourceCounters`, `WarpStateStats`)")
    row.add_argument("--regions", help="the kernel's regions file (`warpline-regions/1`) at its path in the tree: the shipped "
                                       "build's profile grouped into them (needs `--section SourceCounters` and `--lines`)")
    row.add_argument("--lines", help="the shipped library's line listing (`nvdisasm -g -c`) at its path in the tree")
    w = sub.add_parser("sample", parents=[row], help="the tree's CPU check, `--floor-only` or `--records-only`")
    w.add_argument("--out", type=Path, help="unused: the check writes nothing")
    w.add_argument("--floor-only", action="store_true",
                   help="lay the tree out and compute the floor's metrics in it, no more (the CPU test)")
    w.add_argument("--records-only", action="store_true",
                   help="lay the tree out and print the build record each task would import (`task_records`), no more")
    pc = sub.add_parser("piece", parents=[row], help="a perf-cell row's piece, a device action (`run-piece` in the tree)")
    pc.add_argument("--kind", required=True, choices=("profiled", "timed"), help="the piece")
    pc.add_argument("--out", required=True, type=Path, help="the action's output directory, the piece")
    pc.add_argument("--build", default="shipped", help="the profiled piece's build: `shipped`, or a variant's name")
    pc.add_argument("--found", action="append", default=[],
                    help="NAME=DIR: a build's profiled piece (`shipped`, each variant), which the timed piece takes")
    ra = sub.add_parser("run-piece", help="the piece itself, started by `piece` in its tree")
    ra.add_argument("kind", choices=("profiled", "timed"))
    ra.add_argument("arm")
    ra.add_argument("cell")
    ra.add_argument("-o", "--out", required=True, type=Path)
    ra.add_argument("--work")
    ra.add_argument("--rates", default=RATES)
    ra.add_argument("--standard", action="store_true")
    ra.add_argument("--reps", type=int, default=REPS)
    ra.add_argument("--ncu")
    ra.add_argument("--variant", action="append", default=[])
    ra.add_argument("--section", action="append", default=[])
    ra.add_argument("--regions")
    ra.add_argument("--lines")
    ra.add_argument("--build", default="shipped")
    ra.add_argument("--found", action="append", default=[])
    asm = sub.add_parser("assemble", parents=[row], help="a perf-cell row's sample, assembled from its pieces (no device)")
    asm.add_argument("--out", required=True, type=Path, help="the action's output directory, the sample")
    asm.add_argument("--piece", action="append", default=[],
                     help="NAME=DIR: `profiled:BUILD` (each build) and `timed`, the row's pieces")

    k = sub.add_parser("records", help="the build record each task of a row imports, in this tree (`sample --records-only`)")
    k.add_argument("--variant", action="append", default=[], help="NAME=PLAIN_DIR,STAMPED_DIR, as `sample`'s")

    f = sub.add_parser("floor", help="the profiled run's metrics (the floor of the row's work function on its cell), printed")
    f.add_argument("arm")
    f.add_argument("cell")
    f.add_argument("--work")
    f.add_argument("--rates", default=RATES)
    f.add_argument("--standard", action="store_true")
    t = sub.add_parser("launch", help="the profiled task the runner starts")
    t.add_argument("arm")
    t.add_argument("cell")
    t.add_argument("--variant")
    m = sub.add_parser("time", help="the plain twin's times, of the shipped build")
    m.add_argument("arm")
    m.add_argument("cell")
    m.add_argument("--reps", type=int, default=REPS)
    m.add_argument("--out", required=True, type=Path)
    m.add_argument("--variant")
    s = sub.add_parser("stamped", help="the stamped task the runner starts")
    s.add_argument("arm")
    s.add_argument("cell")
    s.add_argument("--plain", required=True, type=Path, help="the shipped build's times (`time`)")
    s.add_argument("--reps", type=int, default=REPS)
    s.add_argument("--launches", required=True, type=Path, help="where the launches it recorded are written")
    s.add_argument("--variant")
    a = parser.parse_args()
    if a.cmd == "sample":
        return check(a.arm, a.cell, a)
    if a.cmd == "piece":
        return piece(a.kind, a.arm, a.cell, a.out, a)
    if a.cmd == "run-piece":
        return run_piece(a.kind, a.arm, a.cell, a.out, a)
    if a.cmd == "assemble":
        return assemble(a.arm, a.cell, a.out, a)
    if a.cmd == "records":
        return print_records(a.variant)
    if a.cmd == "floor":
        print(json.dumps(chosen_metrics(a.arm, a.cell, a.rates, STANDARD if a.standard else a.work)))
        return 0
    if a.cmd == "launch":
        return launch(a.arm, a.cell, a.variant)
    if a.cmd == "time":
        return time_task(a.arm, a.cell, a.reps, a.out, a.variant)
    return stamped_task(a.arm, a.cell, a.plain, a.reps, a.launches, a.variant)


if __name__ == "__main__":
    sys.exit(main())
