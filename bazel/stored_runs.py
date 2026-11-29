#!/usr/bin/env python3
# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""A KERNEL'S STORED RUNS (bazel/floor.bzl's `stored_runs`, docs/internals/tools/floor.md#the-stored-record): the newest sample of a
perf-cell row's record in the pinned data (fsla-results at MODULE.bazel's `environment.data`, the files of the record's label
handed in), and in it the kernel's launch of the stamped run and of the profiled run, each written where the floor gate names
them. No device: the gate reads the record the store holds and never reruns the GPU.

A sample is the store's (`fsla_devtools.results`): its index `<label path>/<run>.json` (`ok`, `label`, `run`) beside its directory
`<label path>/<run>/`, whose parts are the row's runs (tools/perf_run.py's `sample`): `profiled/launch<i>.run.manifest.json` and
`stamped/launch<i>.run.manifest.json`, a launch each, in the order the launches ran. A launch is the kernel's where its manifest's
kernel place (`places[...]`, `"kernel": true`) is the kernel's function (`tools/kernels.py`'s `function_name`); the gate's is its
`--ordinal`th among them. The NEWEST sample is the greatest run id (the store's ids begin with their UTC time) whose index says `ok`.

    stored_runs.py --record @fsla//measure/floors:<row>.perf_run --kernel <name> [--ordinal N] --files F --stamped OUT --profiled OUT

A record with no sample, a sample with no such launch in either run, or a launch the two runs do not both hold is refused by name.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).absolute().parents[1] / "tools"))
import kernels  # noqa: E402 -- path insert must precede this import

#: the two runs of a sample, by the directory each is a part under (tools/perf_run.py's `run`)
RUNS = ("stamped", "profiled")
_LAUNCH = re.compile(r"^launch(\d+)\.run\.manifest\.json$")


def label_path(label: str) -> str:
    """`@ws//pkg:name` -> `ws/pkg/name`: where the store keeps a label's samples (`fsla_devtools.results.label_path`)."""
    found = re.fullmatch(r"@([\w.-]+)//([\w./-]*):([\w.+-]+)", label)
    if not found:
        raise SystemExit(f"stored runs: {label!r} is not a label `@<workspace>//<package>:<name>`")
    return "/".join(p for p in found.groups() if p)


def samples(files: list[Path], label: str) -> dict[str, dict]:
    """`{run id: index}` of every sample of `label` among `files` (its index files, `<label path>/<run>.json`)."""
    tail = "/" + label_path(label) + "/"
    out = {}
    for f in files:
        at = f.as_posix().rfind(tail)
        if at < 0 or "/" in f.as_posix()[at + len(tail):] or f.suffix != ".json":
            continue
        index = json.loads(f.read_text())
        if index.get("label") == label:
            out[index["run"]] = {**index, "_dir": f.parent / index["run"]}
    return out


def kernel_of(manifest: Path) -> str:
    """The kernel's function a run manifest is of: its kernel place's (`places[...]`, `"kernel": true`)."""
    places = [p["place"] for p in json.loads(manifest.read_text())["places"] if p.get("kernel")]
    if len(places) != 1:
        raise SystemExit(f"stored runs: {manifest} holds {len(places)} kernel places, not one: it is no launch's manifest")
    return kernels.function_name(places[0])


def launch_of(run: Path, kernel: str, ordinal: int) -> Path:
    """The `ordinal`th launch of `kernel`'s function among a run's launch manifests, in the order they ran."""
    found = sorted((int(m.group(1)), p) for p in (run.iterdir() if run.is_dir() else []) if (m := _LAUNCH.match(p.name)))
    mine = [p for _, p in found if kernel_of(p) == kernel]
    if len(mine) <= ordinal:
        raise SystemExit(f"stored runs: {run} holds {len(mine)} launch(es) of {kernel}, not a launch {ordinal}: the row's arm does "
                         "not launch the kernel (its `perf_run` names another arm), or the run stopped short")
    return mine[ordinal]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--record", required=True, help="the record's label: the perf-cell row's own, `@fsla//measure/floors:<row>.perf_run`")
    ap.add_argument("--kernel", required=True, help="the kernel's function (`tools/kernels.py`'s name)")
    ap.add_argument("--ordinal", type=int, default=0, help="the kernel's launch among its launches in a call (default the first)")
    ap.add_argument("--files", required=True, type=Path, help="a file listing the record's files in the pinned data, one a line")
    for run in RUNS:
        ap.add_argument(f"--{run}", required=True, type=Path, help=f"where the {run} run's manifest of the launch is written")
    a = ap.parse_args()
    files = [Path(line) for line in a.files.read_text().splitlines() if line]
    held = {run: index for run, index in samples(files, a.record).items() if index.get("ok")}
    if not held:
        raise SystemExit(f"stored runs: the pinned data holds no sample of {a.record} -- its row has not run and been stored "
                         f"(`bazel build {a.record.removeprefix('@fsla')}.store` on a card, then the data pin moves to the commit "
                         "that holds it)")
    newest = held[max(held)]
    for run in RUNS:
        shutil.copyfile(launch_of(newest["_dir"] / run, a.kernel, a.ordinal), getattr(a, run))
    print(f"stored runs: {a.record} sample {newest['run']}: {a.kernel} launch {a.ordinal}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
