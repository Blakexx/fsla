# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""A LIBRARY KERNEL'S PERF-CELL RUN THROUGH WARPLINE (docs/internals/tools/floor.md#the-runs): one arm's launch on a central
cell, run by `warpline run` and written as warpline's run manifests, a launch each -- what the kernel's floor gate
(`kernel_floor`'s `runs`) judges.

    bazel run //tools:perf_run -- run decode_step <cell> -o DIR [--work STEM] [--rates h100-80gb-hbm3 | --metrics M,...]
    python tools/perf_run.py launch decode_step <cell>         # the task `run` starts under the runner

`run`, THE PROFILED RUN: `warpline run --profile <metrics> -o DIR -- <this file> launch ARM CELL`, the metrics those the
kernel's floor on the cell expects (`warpline.floor.metrics` of its work function, `measure/floors/<stem>_work.py`'s `work`,
the stem the arm's own or `--work`'s, a kernel of an arm that launches several: `entmax_solve`'s `factor_forward`,
on the cell's facts at the card's rates: every everywhere stream's and those its work declares; a cell the work function
does not price is refused in its words, and `--metrics` names the metrics instead); then each launch the
region captured is written as its run manifest, `DIR/launch<i>.run.manifest.json` (`warpline run-manifest --place K
--launch I`: the kernel's name as the profiler printed it and its ordinal among that kernel's launches), and printed.

`launch`, THE TASK: the arm built on the cell as a timing entry builds it (`measure.provider.timed`), reset, launched once
outside the region (its first launch: the extension's load, the allocator's first blocks), reset, and launched once inside
it -- `cudaProfilerStart` and `cudaProfilerStop` through torch, the device synchronized at both ends: warpline's region,
whose launches a profiled run captures and no other (docs/run-layer.md of the pinned warpline).

A STAMPED RUN of a library kernel is not made here: no kernel of the library carries warpline's stamps, so the floor's time
figure (`launch/grid_ns`, bazel/floor.bzl's `FIGURE`) has no run that writes it until one does."""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).absolute().parents[1]
#: the work functions, each kernel's module by its stem (`<arm>_work`), as the floor gate imports them (measure/floors)
WORKS = ROOT / "measure" / "floors"
#: the card the floor's metrics are read at by default: the descriptor warpline ships for the perf cells' card
RATES = "h100-80gb-hbm3"


def _dev_config():
    """The dev config, loaded where a command needs the machine's settings (warpline's package, the profiler): the lab's
    graph actions import this module (`launches`) and read none."""
    sys.path.insert(0, str(ROOT / "tools"))
    import dev_config

    return dev_config


def _warpline() -> str:
    """The directory that holds warpline's package: the pinned module's, which the run target hands in (`dev_config.warpline_python`)."""
    found = _dev_config().warpline_python()
    if not found:
        raise SystemExit("perf_run: warpline's package is not here: run it as `bazel run //tools:perf_run`")
    return found


def metrics(work: str, cell: str, rates: str) -> list[str]:
    """The metrics a profiled run on `cell` collects: those the floor of the work function `<work>_work:work` expects
    (`warpline.floor.metrics`), called with the cell's facts (`fsla_devtools.cells.facts`, the object `kernel_floor` hands it)."""
    sys.path[:0] = [_warpline(), str(WORKS)]
    from fsla_devtools.cells import facts
    from warpline import floor

    found = facts()
    if cell not in found:
        raise SystemExit(f"perf_run: no central cell {cell!r}")
    try:
        return floor.metrics(floor.floor(floor.work_of(f"{work}_work:work", found[cell]), floor.rates_of(rates), found[cell]))
    except (ValueError, floor.FloorError) as e:
        raise SystemExit(f"perf_run: {work}'s floor does not price {cell}: {e} (`--metrics` names a run's metrics)") from None


def _warpline_env(profiled: bool) -> dict:
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([_warpline(), str(ROOT)])}
    if profiled:
        #: the pinned Nsight Compute, which warpline's runner finds by `CUDA_HOME` (`ncu` at its root)
        env["CUDA_HOME"] = str(Path(_dev_config().ncu()).parent)
    return env


def launches(details: Path) -> list[tuple[str, int]]:
    """The launches a profiled run's details page holds, in the order they ran: `(kernel name, its ordinal among the
    kernel's launches)`, as `run-manifest --launch` counts them."""
    with details.open() as page:
        results = list(dict.fromkeys((row["ID"], row["Kernel Name"]) for row in csv.DictReader(page)))
    seen: Counter = Counter()
    out = []
    for _, kernel in results:
        out.append((kernel, seen[kernel]))
        seen[kernel] += 1
    return out


def run(arm: str, cell: str, out: Path, rates: str, given: list[str] | None, work: str | None) -> int:
    """THE PROFILED RUN of `arm` on `cell` into `out` (the metrics of `work`'s floor, the arm's own by default, or `given`),
    and a run manifest a launch it captured."""
    env = _warpline_env(profiled=True)
    command = [sys.executable, "-m", "warpline", "run", "--profile", ",".join(given or metrics(work or arm, cell, rates)), "-o", str(out),
               "--", sys.executable, str(Path(__file__).absolute()), "launch", arm, cell]
    done = subprocess.run(command, env=env)
    if done.returncode:
        return done.returncode
    for i, (kernel, launch) in enumerate(launches(out / "details.csv")):
        path = out / f"launch{i}.run.manifest.json"
        done = subprocess.run([sys.executable, "-m", "warpline", "run-manifest", "--profile", str(out / "details.csv"),
                               "--place", kernel, "--launch", str(launch), "-o", str(path)], env=env)
        if done.returncode:
            return done.returncode
        print(json.dumps({"manifest": str(path), "kernel": kernel, "launch": launch}))
    return 0


def launch(arm: str, cell: str) -> int:
    """THE TASK: the arm on the cell, its first launch outside the region and one launch inside it."""
    sys.path.insert(0, str(ROOT))
    import torch
    from fsla_devtools.cells import build, central

    from measure.provider import timed

    built = timed(build(central().cell(cell)), {"arm": arm})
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


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="the profiled run, and a run manifest a launch")
    r.add_argument("arm")
    r.add_argument("cell")
    r.add_argument("-o", "--out", required=True, type=Path, help="the run's directory (warpline's: made, refused when not empty)")
    r.add_argument("--work", help="the work function's stem whose floor names the metrics (default: the arm)")
    r.add_argument("--rates", default=RATES, help=f"the card's rates the floor's metrics are read at (default {RATES})")
    r.add_argument("--metrics", type=lambda text: text.split(","),
                   help="the metrics to collect, a comma list, in place of the floor's (a cell its work function does not price)")
    t = sub.add_parser("launch", help="the task the runner starts")
    t.add_argument("arm")
    t.add_argument("cell")
    a = parser.parse_args()
    return run(a.arm, a.cell, a.out, a.rates, a.metrics, a.work) if a.cmd == "run" else launch(a.arm, a.cell)


if __name__ == "__main__":
    sys.exit(main())
