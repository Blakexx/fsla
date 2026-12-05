# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""A KERNEL'S `:inspect` (docs/guides/floors.md#a-kernels-measurements): one warpline session over the kernel's launch on its
cell (`warpline session`, warpline's docs/guides/run-layer.md#a-session), run as an instrument on a card (`instrument(...,
keep_dir = True)`): two variants of one call, each `measure/inspect_task.py`'s --

- `plain`, the shipped library: profiled, its source page's samples grouped into the kernel's regions (`--regions`, the
  library's line listing `--lines`) and its time-sampled series (`PmSampling`);
- `coarse`, the stamped library: its coarse stamps' record, and its own time-sampled series, through which the plain
  variant's samples are laid under its phases.

The session's directory is kept (`--dir`): each variant's run and run manifest, the variant set and what the recorder merged
(`merged.record.json`, `perfetto.json`, `set.txt`). The JSON is its summary: the set's report and the plain run's regions.

    kernel_inspect.py ARM CELL --kernel NAME --regions FILE --lines LISTING --dir DIR --json OUT
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

#: the stamped library's directory in the tree (`//:library_stamped`'s layout)
STAMPED = "library_stamped"
#: what the plain variant's profile collects: the source page the regions group, and the time-sampled series
PLAIN_PROFILE = "SourceCounters,WarpStateStats,PmSampling"
#: what the stamped variant's profile collects: its own time-sampled series, which place the plain one's under its stamps
STAMPED_PROFILE = "PmSampling"


def spec(arm: str, cell: str, kernel: str, regions: str, lines: str) -> dict:
    """The session's spec (`warpline-session/1`): the plain and the coarse-stamped variant of one call."""
    task = [sys.executable, "measure/inspect_task.py", arm, cell]
    return {"format": "warpline-session/1", "kernel": kernel, "variants": [
        {"name": "plain", "plain": True, "command": task, "profile": [PLAIN_PROFILE], "regions": regions, "lines": lines},
        {"name": "coarse", "command": [*task, "--library", STAMPED, "--stamped"], "stamps": True,
         "profile": [STAMPED_PROFILE]},
    ]}


def warpline_path() -> str:
    """The directory that holds warpline's package in the tree (its modules' files, `external/warpline`)."""
    found = Path("external/warpline")
    if not (found / "warpline" / "__init__.py").is_file():
        raise SystemExit("inspect: warpline's package is not in the tree (its modules, `@warpline//:shared`, `:checker`, "
                         "`:recorder`, `:facts`, among the instrument's data)")
    return str(found.absolute())


def profiler_home() -> str:
    """The directory of the pinned Nsight Compute's `ncu` in the tree (`@nsight_compute//:ncu`, under its `target/<host>/`
    beside its files): the `CUDA_HOME` warpline's runner finds the profiler in."""
    found = sorted(p.parent for p in Path("external").glob("*/target/*/ncu") if p.is_file())
    if len(found) != 1:
        raise SystemExit(f"inspect: the tree holds {len(found)} pinned profilers (`@nsight_compute//:ncu` among the "
                         "instrument's data), not one")
    return str(found[0].absolute())


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("arm")
    ap.add_argument("cell")
    ap.add_argument("--kernel", required=True, help="the kernel's name, as the profiler and `warpline run --place` name it")
    ap.add_argument("--regions", required=True, help="the kernel's regions file (`warpline-regions/1`)")
    ap.add_argument("--lines", required=True, help="the shipped library's line listing")
    ap.add_argument("--dir", required=True, type=Path, help="the session's directory, kept")
    ap.add_argument("--json", required=True, type=Path, help="the summary")
    a = ap.parse_args()
    #: the arm tables where the provider reads a tree's (`build/generated/`), as a timing bundle lays them out
    generated = Path("build/generated")
    generated.mkdir(parents=True, exist_ok=True)
    for table in Path("csrc/fsla/generated").glob("*_arms.py"):
        (generated / table.name).write_text(table.read_text())
    session = Path("inspect.session.json")
    session.write_text(json.dumps(spec(a.arm, a.cell, a.kernel, a.regions, a.lines), indent=1))
    #: warpline's package on the path, and named where the hardware registry reads its facts (`FSLA_WARPLINE_PYTHON`)
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([warpline_path(), str(Path.cwd())]),
               FSLA_WARPLINE_PYTHON=warpline_path(), CUDA_HOME=profiler_home())
    out = a.dir / "session"
    done = subprocess.run([sys.executable, "-m", "warpline", "session", str(session), "-o", str(out)], env=env,
                          stderr=subprocess.PIPE, text=True)
    sys.stderr.write(done.stderr)
    plain = out / "plain" / "run.manifest.json"
    if not plain.is_file():
        return done.returncode or 1
    #: AN INSPECTION KEEPS WHAT IT GOT: the variants' runs and manifests are kept, and a merge that failed is named in the
    #: summary
    summary = {"set": json.loads((out / "set.json").read_text()) if (out / "set.json").is_file() else None,
               "regions": json.loads(plain.read_text()).get("regions"),
               "merge_error": done.stderr.strip().splitlines()[-1] if done.returncode and done.stderr.strip() else None}
    a.json.write_text(json.dumps(summary, indent=1) + "\n")
    print((out / "set.txt").read_text() if (out / "set.txt").is_file() else "inspect: no set report")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
