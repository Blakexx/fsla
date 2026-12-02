# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""A LIBRARY KERNEL'S PERF-CELL RUNS THROUGH WARPLINE (docs/guides/floors.md#the-runs): one arm's launch on a central
cell, run by `warpline run` profiled (the shipped build) and stamped (its stamped variant, timed beside the shipped build in the
same session), each written as warpline's run manifests, a launch each -- what the kernel's floor gate (`kernel_floor`'s `runs`)
judges.

    bazel build //measure/floors:<name>.perf_run.store                      # the row: a device action, its sample stored
    python tools/perf_run.py run decode_step <cell> -o DIR --ncu CLI [--work STEM] [--rates h100-80gb-hbm3 | --standard] [--reps N]
    python tools/perf_run.py launch decode_step <cell>                       # the profiled task
    python tools/perf_run.py time decode_step <cell> --reps N --out FILE     # the plain twin's times
    python tools/perf_run.py stamped decode_step <cell> --plain FILE --reps N --launches FILE   # the stamped task

A PERF-CELL RUN IS A ROW (bazel/perf_run.bzl's `perf_run`, docs/guides/floors.md#the-runs): `sample`, the device action routed by
its needs (sm_90a with the device and its counters), lays out the files it was handed as a tree (fsla-devtools' `instrument.lay_out`:
the library, its stamped variant, the tree's Python), runs `run` there under the device, and writes the runs as a SAMPLE DIRECTORY
(fsla-devtools' `store_step`), which the store step stores: its parts the runs' files and THE STATIC MANIFESTS of both builds
(`--static VARIANT=FILE`, the shipped build's and the stamped variant's, each its SASS gate's: `static/<variant>/<file>`), so a stored
record holds the kernel's static manifest beside its run manifests.

`run`, in one session on the machine's device, in this order:
1. THE PROFILED RUN, `DIR/profiled`: `warpline run --profile <metrics> -o DIR/profiled -- <this file> launch ARM CELL` on the shipped
   build, the metrics those the kernel's floor on the cell expects (`warpline.floor.metrics` of its work function,
   `measure/floors/<stem>_work.py`'s `work`, the stem the arm's own or `--work`'s, a kernel of an arm that launches several,
   on the cell's facts at the card's rates; a cell the work function does not price is refused in
   its words, and `--standard` takes warpline's standard counters instead, `warpline.floor.metrics()`, for a kernel no work function
   prices on its cell); then each launch the region captured is written as its run manifest,
   `DIR/profiled/launch<i>.run.manifest.json` (`write_manifests`, one process: each launch's rows of the details page read by
   warpline's run-manifest code as its kernel's only launch, named by the kernel as the profiler printed it and its ordinal
   among that kernel's launches).
2. THE PLAIN TWIN'S TIMES, `DIR/plain.times.json`: `time` on the shipped build.
3. THE STAMPED RUN, `DIR/stamped`: `warpline run --stamps -o DIR/stamped -- <this file> stamped ARM CELL ...` on the stamped variant
   (`//:library_stamped`, handed in as `FSLA_STAMPED_LIBRARY`): each stamped launch's record, `DIR/stamped/records/launch<i>.record.json`
   (`fsla_trace_write`: the launch's warps' edges, its `twin` the plain and the stamped kernel's times), and its run manifest,
   `DIR/stamped/launch<i>.run.manifest.json` (`warpline run-manifest --record R --place K`), placed at the profiled launch of the same
   function and ordinal, so the floor gate judges the two as one kernel. warpline judges the twin; this file compares nothing.

`launch`, THE PROFILED TASK: the arm built on the cell as a timing entry builds it (`measure.provider.timed`), reset, launched once
outside the region (its first launch: the extension's load, the allocator's first blocks), reset, and launched once inside it --
`cudaProfilerStart` and `cudaProfilerStop` through torch, the device synchronized at both ends: warpline's region, whose launches a
profiled run captures and no other (docs/run-layer.md of the pinned warpline).

`time`, THE TWIN'S TIMES (`times`): the arm on the cell, launched once, then `--reps` times under torch's profiler, reset before each;
each kernel's device time by its function's name and its ordinal among that function's launches in a call (`tools/kernels.py`'s
`function_name`), the median over the calls, in nanoseconds.

`stamped`, THE STAMPED TASK: the stamped variant's own times (its rows bound before each call), then one call with its rows zeroed and
bound, each stamped launch's record written into the run with its twin: the plain kernel's median (`--plain`) and the stamped
kernel's, one unit, measured in this session; the launches it recorded are written to `--launches`."""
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
#: the entries a stamped call binds before it knows its launches (a warp a row of warpline's head and its kernel's declared
#: `kStampCap`, `common/stamp_rows.cuh`): its own launches then size the entries its recorded call binds
ROWS = 1 << 24
#: warpline's row head, in entries (`warpline/entry.hpp`'s `kHead`)
ROW_HEAD = 16


def entries_for(launches: list[list[str]]) -> int:
    """THE ENTRIES a recorded call's launches need, from `fsla_trace_launches`'s `kernel first blocks warps cap` lines: each warp's row
    is warpline's head and the `cap` entries its kernel declares, as `common/stamp_rows.cuh`'s `entries_for`."""
    return sum(int(blocks) * int(warps) * (ROW_HEAD + int(cap)) for _, _, blocks, warps, cap in launches)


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
    """The directory that holds warpline's package: the pinned module's, which a perf-cell row's action hands in (`dev_config.warpline_python`)."""
    found = _dev_config().warpline_python()
    if not found:
        raise SystemExit("perf_run: warpline's package is not here: build its row, `bazel build //measure/floors:<name>.perf_run`")
    return found


def _stamped_library() -> str:
    """The directory that holds the stamped variant as the plugin's package, which a perf-cell row's action hands in."""
    found = _dev_config().stamped_library()
    if not found:
        raise SystemExit("perf_run: the stamped variant is not here: build its row, `bazel build //measure/floors:<name>.perf_run`")
    return found


#: THE SM CLOCK THE FLOOR IS ASKED AT, GHz: `bazel/floor.bzl`'s `CLOCK_GHZ` (a test holds the two equal); the counters' bands are priced at it
FLOOR_CLOCK_GHZ = 1.98


def metrics(work: str, cell: str, rates: str) -> list[str]:
    """The metrics a profiled run on `cell` collects: those the floor of the work function `<work>_work:work` expects
    (`warpline.floor.metrics`), called with the cell's facts (`fsla_devtools.cells.facts`, the object `kernel_floor` hands it)."""
    sys.path[:0] = [_warpline(), str(WORKS)]
    from fsla_devtools.cells import facts
    from warpline import facts as hardware
    from warpline import floor

    found = facts()
    if cell not in found:
        raise SystemExit(f"perf_run: no central cell {cell!r}")
    try:
        return floor.metrics(floor.floor(floor.work_of(f"{work}_work:work", found[cell]), hardware.rates_of(rates), found[cell], FLOOR_CLOCK_GHZ))
    except (ValueError, floor.FloorError) as e:
        raise SystemExit(f"perf_run: {work}'s floor does not price {cell}: {e} (`--standard` takes warpline's standard counters)") from None


def standard_metrics() -> list[str]:
    """WARPLINE'S STANDARD COUNTERS (`warpline.floor.metrics()` with no floor: every stream's counter a profiled run carries
    everywhere), the metrics of a kernel's run on a cell no work function prices."""
    sys.path[:0] = [_warpline()]
    from warpline import floor

    return floor.metrics()


def _env(profiled: bool, stamped: bool) -> dict:
    """A task's environment: warpline's package and this tree, and the stamped variant first where the task is stamped (its plugin
    package precedes the shipped build's, and the task's provider refuses a binary whose record says otherwise)."""
    path = ([_stamped_library()] if stamped else []) + [_warpline(), str(ROOT)]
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
    made = cli.made_run_manifest(modules, {"--record": [], "--profile": [str(one)]}, mine[0][kernel_at], launch=0)
    (out / f"launch{i}.run.manifest.json").write_text(manifest.dumps(made))
    done.append(mine[0][kernel_at])
    one.unlink()
split.rmdir()
print(json.dumps(done))
"""


def write_manifests(profiled: Path, out: Path, env: dict) -> list[tuple[str, int, Path]]:
    """Each launch a profiled run's details page (`profiled/details.csv`) holds written as its run manifest,
    `out/launch<i>.run.manifest.json`, in the order the launches ran (`_MANIFESTS`, under `env`, which names warpline):
    `(kernel name, its ordinal among the kernel's launches in the order they ran, the file)`."""
    out.mkdir(parents=True, exist_ok=True)
    done = subprocess.run([sys.executable, "-c", _MANIFESTS, str(profiled / "details.csv"), str(out)], env=env,
                          capture_output=True, text=True, check=True)
    seen: Counter = Counter()
    written = []
    for i, kernel in enumerate(json.loads(done.stdout.strip().splitlines()[-1])):
        written.append((kernel, seen[kernel], out / f"launch{i}.run.manifest.json"))
        seen[kernel] += 1
    return written


def by_function(names: list[str]) -> list[tuple[str, int]]:
    """Each launch's function (`tools/kernels.py`'s `function_name` of its name) and its ordinal among that function's launches, in
    order: how a profiled launch, a timed one and a stamped one of one call are told to be the same launch."""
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
    """The profiled launch's kernel name each stamped launch is placed at: the one of the same function and ordinal. A stamped launch
    the profiled run has no such launch of is refused: the two runs are not one call's."""
    at = dict(zip(by_function(profiled), profiled))
    missing = [key for key in stamped if key not in at]
    if missing:
        raise SystemExit(f"perf_run: the stamped run's launches {missing} are not the profiled run's ({sorted(at)}): not one call's")
    return [at[key] for key in stamped]


def twins(plain: dict, stamped: dict, launched: list[tuple[str, int]]) -> list[tuple[float, float]]:
    """Each stamped launch's twin, `(plain, recorded)` nanoseconds: the medians the two binaries' times gave the launch's function and
    ordinal. A launch either binary did not time is refused."""
    out = []
    for function, ordinal in launched:
        name = f"{function}#{ordinal}"
        if name not in plain or name not in stamped:
            raise SystemExit(f"perf_run: {name} is not timed by {'the shipped build' if name not in plain else 'the stamped variant'}")
        out.append((plain[name], stamped[name]))
    return out


def medians(spans: list[tuple[str, float]], reps: int) -> dict[str, float]:
    """`{<function>#<ordinal>: median ns}` over `reps` calls' kernels in the order they ran (`(name, ns)`): a function that did not
    run the same number of times in each call is refused."""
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


def run(arm: str, cell: str, out: Path, rates: str, work: str | None, reps: int) -> int:
    """THE PROFILED RUN, THE TWIN'S TIMES AND THE STAMPED RUN of `arm` on `cell` into `out`, and a run manifest a launch of each run."""
    out.mkdir(parents=True, exist_ok=False)
    me = str(Path(__file__).absolute())
    env = _env(profiled=True, stamped=False)
    profiled = out / "profiled"
    chosen = standard_metrics() if work == STANDARD else metrics(work or arm, cell, rates)
    #: the row's action needs `gpu_clock_lock`: its worker holds the clock, and the profiler leaves it as it is
    command = [sys.executable, "-m", "warpline", "run", "--profile", ",".join([*chosen, "clock-control=none"]),
               "-o", str(profiled), "--", sys.executable, me, "launch", arm, cell]
    if subprocess.run(command, env=env).returncode:
        return 1
    try:
        written = write_manifests(profiled, profiled, env)
    except subprocess.CalledProcessError as e:
        return e.returncode
    found = [(kernel, launch) for kernel, launch, _ in written]
    for kernel, launch, path in written:
        print(json.dumps({"manifest": str(path), "kernel": kernel, "launch": launch}))

    plain = out / "plain.times.json"
    if subprocess.run([sys.executable, me, "time", arm, cell, "--reps", str(reps), "--out", str(plain)],
                      env=_env(profiled=False, stamped=False)).returncode:
        return 1

    stamped, recorded = out / "stamped", out / "stamped.launches.json"
    env = _env(profiled=False, stamped=True)
    if subprocess.run([sys.executable, "-m", "warpline", "run", "--stamps", "-o", str(stamped), "--", sys.executable, me, "stamped",
                       arm, cell, "--plain", str(plain), "--reps", str(reps), "--launches", str(recorded)], env=env).returncode:
        return 1
    launched = [(function, ordinal) for function, ordinal in json.loads(recorded.read_text())]
    for i, kernel in enumerate(placed(launched, [k for k, _ in found])):
        path = stamped / f"launch{i}.run.manifest.json"
        done = subprocess.run([sys.executable, "-m", "warpline", "run-manifest", "--record",
                               str(stamped / "records" / f"launch{i}.record.json"), "--place", kernel, "-o", str(path)], env=env)
        if done.returncode:
            return done.returncode
        print(json.dumps({"manifest": str(path), "kernel": kernel, "stamped": True}))
    return 0


def _built(arm: str, cell: str, stamped: bool):
    sys.path.insert(0, str(ROOT))
    from fsla_devtools.cells import build, central

    from measure.provider import timed

    return timed(build(central().cell(cell)), {"arm": arm, "stamped": stamped})


def launch(arm: str, cell: str) -> int:
    """THE PROFILED TASK: the arm on the cell, its first launch outside the region and one launch inside it."""
    import torch

    built = _built(arm, cell, stamped=False)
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


def _call(built, rows=None) -> None:
    """One call of the arm, reset first; the stamped variant's rows bound before it, where given."""
    import torch

    if built.reset is not None:
        built.reset()
    if rows is not None:
        torch.ops.fsla.fsla_trace_bind(rows)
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
    ran = sorted((e for e in prof.events() if e.device_type == DeviceType.CUDA), key=lambda e: e.time_range.start)
    return medians([(e.name, 1000.0 * (e.time_range.end - e.time_range.start)) for e in ran], reps)


def time_task(arm: str, cell: str, reps: int, out: Path) -> int:
    """THE PLAIN TWIN'S TIMES, of the shipped build, into `out`."""
    out.write_text(json.dumps(times(_built(arm, cell, stamped=False), reps), indent=1, sort_keys=True) + "\n")
    return 0


def stamped_task(arm: str, cell: str, plain: Path, reps: int, recorded: Path) -> int:
    """THE STAMPED TASK: the stamped variant's times, then one call recorded, a record a stamped launch with its twin."""
    import torch

    built = _built(arm, cell, stamped=True)
    mine = times(built, reps, _rows(ROWS))
    listed = [line.split() for line in torch.ops.fsla.fsla_trace_launches().splitlines()]
    rows = _rows(entries_for(listed))
    _call(built, rows)
    launched = by_function([line.split()[0] for line in torch.ops.fsla.fsla_trace_launches().splitlines()])
    host = rows.cpu()
    for i, (twin_plain, twin_stamped) in enumerate(twins(json.loads(plain.read_text()), mine, launched)):
        if not torch.ops.fsla.fsla_trace_write(host, i, f"launch{i}", twin_plain, twin_stamped):
            raise SystemExit("perf_run: the stamped task wrote no record: run it under `warpline run --stamps`")
    recorded.write_text(json.dumps(launched) + "\n")
    return 0


#: a perf-cell run's sample directory's output: what ran and the runs' files, by their names among the sample's parts
RUNS = "runs.json"
#: the work a run names where it takes warpline's standard counters (`--standard`): no work function prices its cell
STANDARD = "standard"
#: the sample's directory of the static manifests, a variant each (`--static VARIANT=FILE`)
STATIC = "static"
#: the variants a row stores the static manifests of
VARIANTS = ("shipped", "stamped")


def static_parts(given: list[str]) -> list[tuple[str, Path]]:
    """`[(part name, file)]` of the handed static manifests (`VARIANT=FILE` each, a built architecture a file), refused where a
    variant is not one of `VARIANTS` or a build's manifests are missing: a sample holds both builds' or none is written."""
    out = []
    for item in given:
        variant, _, path = item.partition("=")
        if variant not in VARIANTS or not path:
            raise SystemExit(f"perf_run: a static manifest is VARIANT=FILE, VARIANT one of {VARIANTS}; got {item!r}")
        out.append((f"{STATIC}/{variant}/{Path(path).name}", Path(path)))
    missing = [v for v in VARIANTS if not any(name.startswith(f"{STATIC}/{v}/") for name, _ in out)]
    if missing:
        raise SystemExit(f"perf_run: no static manifest of the {', '.join(missing)} build handed in: a sample keeps both builds'")
    return out


def sample(arm: str, cell: str, out: Path, a) -> int:
    """A PERF-CELL ROW'S ACTION: the handed files laid out as a tree (`a.files`, fsla-devtools' `instrument` list), `run` there under
    the device, its worker holding the card exclusive (its needs: fsla-devtools' README.md#the-one-worker; the row takes no
    lock) -- and the runs written into `out` as a sample directory at `a.label`: its output `RUNS`, its parts the runs' files."""
    import shutil
    import tempfile

    from fsla_devtools.instrument import lay_out, read_files
    from fsla_devtools.results import run_id
    from fsla_devtools.results.store_step import write_sample

    with tempfile.TemporaryDirectory(prefix="perf-run-") as scratch:
        tree, runs = Path(scratch) / "tree", Path(scratch) / "runs"
        lay_out(read_files(a.files), tree)
        #: the runs start in the tree, so every path handed in by the action (relative to its working directory) is made absolute
        env = {**os.environ, "FSLA_STAMPED_LIBRARY": str(tree / a.stamped),
               "FSLA_WARPLINE_PYTHON": str(Path(os.environ.get("FSLA_WARPLINE_PYTHON", "")).absolute())}
        static = static_parts(a.static)
        command = [sys.executable, str(tree / "tools" / "perf_run.py"), "run", arm, cell, "-o", str(runs), "--rates", a.rates,
                   "--reps", str(a.reps), "--ncu", str(Path(a.ncu).absolute())] + (["--work", a.work] if a.work else []) + \
                  (["--standard"] if a.standard else [])
        run, date = run_id(), datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds")
        done = subprocess.run(command, env=env, cwd=tree)
        if done.returncode:
            return done.returncode
        out.mkdir(parents=True, exist_ok=True)
        parts = []
        for f in sorted(p for p in runs.rglob("*") if p.is_file()):
            name = f.relative_to(runs).as_posix()
            (out / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(f, out / name)
            parts.append(name)
    for name, f in static:
        (out / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(f, out / name)
        parts.append(name)
    work = STANDARD if a.standard else a.work or arm
    (out / RUNS).write_text(json.dumps({"arm": arm, "cell": cell, "work": work, "rates": a.rates, "reps": a.reps, "date": date,
                                        "files": parts}, indent=1) + "\n")
    write_sample(out, label=a.label, run=run, output=RUNS, parts=parts,
                 semantics={"kind": "perf_run", "arm": arm, "cell": cell, "work": work, "rates": a.rates, "reps": a.reps},
                 provenance={"run": run, "checkouts": {"fsla": json.loads(Path(a.stamp).read_text())}})
    print(f"perf_run: {a.label} sample {run}: {len(parts)} files")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="the profiled run, the twin's times and the stamped run, and a run manifest a launch")
    r.add_argument("arm")
    r.add_argument("cell")
    r.add_argument("-o", "--out", required=True, type=Path, help="the runs' directory (made, refused when it exists)")
    r.add_argument("--work", help="the work function's stem whose floor names the metrics (default: the arm)")
    r.add_argument("--rates", default=RATES, help=f"the card's rates the floor's metrics are read at (default {RATES})")
    r.add_argument("--standard", action="store_true",
                   help="warpline's standard counters in place of the floor's (a kernel no work function prices on its cell)")
    r.add_argument("--reps", type=int, default=REPS, help=f"the calls each twin's time is the median of (default {REPS})")
    r.add_argument("--ncu", required=True, help="the graph's Nsight Compute CLI (`@nsight_compute//:ncu`)")

    w = sub.add_parser("sample", help="a perf-cell row's device action: `run` in the handed tree, its runs a sample directory")
    w.add_argument("arm")
    w.add_argument("cell")
    w.add_argument("--out", required=True, type=Path, help="the action's output directory, the sample")
    w.add_argument("--files", required=True, type=Path, help="the files to lay out as the tree (fsla-devtools' instrument list)")
    w.add_argument("--stamped", required=True, help="the stamped variant's directory in the tree (`//:library_stamped`)")
    w.add_argument("--label", required=True, help="the label the sample is stored at")
    w.add_argument("--stamp", required=True, type=Path, help="the workspace's stamp, the commit the sample names")
    w.add_argument("--ncu", required=True, help="the graph's Nsight Compute CLI")
    w.add_argument("--work")
    w.add_argument("--rates", default=RATES)
    w.add_argument("--standard", action="store_true")
    w.add_argument("--static", action="append", default=[], help="VARIANT=FILE: a build's static manifest, stored as a part")
    w.add_argument("--reps", type=int, default=REPS)

    t = sub.add_parser("launch", help="the profiled task the runner starts")
    t.add_argument("arm")
    t.add_argument("cell")
    m = sub.add_parser("time", help="the plain twin's times, of the shipped build")
    m.add_argument("arm")
    m.add_argument("cell")
    m.add_argument("--reps", type=int, default=REPS)
    m.add_argument("--out", required=True, type=Path)
    s = sub.add_parser("stamped", help="the stamped task the runner starts")
    s.add_argument("arm")
    s.add_argument("cell")
    s.add_argument("--plain", required=True, type=Path, help="the shipped build's times (`time`)")
    s.add_argument("--reps", type=int, default=REPS)
    s.add_argument("--launches", required=True, type=Path, help="where the launches it recorded are written")
    a = parser.parse_args()
    if a.cmd == "sample":
        return sample(a.arm, a.cell, a.out, a)
    if a.cmd == "run":
        NCU.append(a.ncu)
        return run(a.arm, a.cell, a.out, a.rates, STANDARD if a.standard else a.work, a.reps)
    if a.cmd == "launch":
        return launch(a.arm, a.cell)
    if a.cmd == "time":
        return time_task(a.arm, a.cell, a.reps, a.out)
    return stamped_task(a.arm, a.cell, a.plain, a.reps, a.launches)


if __name__ == "__main__":
    sys.exit(main())
