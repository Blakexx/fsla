# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""EVERY PERF-CELL ROW'S TREE, AS THE DEVICE ACTION LAYS IT OUT (bazel/perf_run.bzl's `_perf_run_tree`,
tools/perf_run.py's `stage`): the row's action takes the files its tree is made of as inputs, in a directory of their
own -- sources at their paths, built files under `bazel-out/` -- and `sample` lays them out and prices the row's floor
(the work function through warpline's pricing library) before any device work. This test makes that directory from
each row's manifest of inputs (the build's own, one per row), and runs `sample` in it with the row's own arguments and
`--floor-only`: the same staging code, the same arguments, no GPU. A row whose floor cannot be priced in its tree
fails here, not on the card (T293: the library was an input but not at the path warpline's import looks for).

EVERY TASK OF A ROW RUNS ITS OWN LIBRARY (T343): the shipped build's plain tasks, its stamped task, and each build variant's
plain and stamped tasks start in the environment `run` gives them and import `fsla_cu13`; the build record they load is the
one the provider checks (`measure/provider.py`'s `_refuse_an_iteration_binary`), read here from the built records on a CPU.
In session 8 every stamped and variant task loaded the shipped record: the tree's `fsla_cu13/__init__.py` (a regular package
that extends its `__path__`) and the shipped `_C.abi3.so` beside it outrank a variant directory that is only a namespace
portion, whatever the `PYTHONPATH` order."""

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import dev_config  # noqa: E402
import perf_run  # noqa: E402

#: the test's runfiles: the directory that holds the `warpline+` repository (`dev_config.warpline_python`) in a tier
_WARPLINE = dev_config.warpline_python()
RUNFILES = str(Path(_WARPLINE).parent) if _WARPLINE and (Path(_WARPLINE) / "warpline").is_dir() else None
pytestmark = pytest.mark.skipif(not RUNFILES, reason="the rows' trees are the build's: run under bazel test")


def manifests() -> dict[str, dict]:
    found = {}
    for f in sorted((Path(RUNFILES) / "_main" / "measure" / "floors").glob("*.perf_run_tree.json")):
        found[f.name.removesuffix(".perf_run_tree.json")] = json.loads(f.read_text())
    return found


def rows() -> set[str]:
    text = (ROOT / "measure" / "floors" / "BUILD.bazel").read_text()
    return set(re.findall(r'perf_run\(\n    name = "(\w+)"', text)) | set(re.findall(r'\("(decode_step_\w+)", "', text))


def execroot(tmp: Path, blob: dict) -> Path:
    """The action's directory: each input at its exec path (`File.path`), linked to where the test's runfiles hold it."""
    root = tmp / "execroot"
    for path, runfile in blob["inputs"]:
        src = Path(RUNFILES) / runfile
        assert src.exists(), f"{runfile} is not in the test's runfiles"
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        (root / path).symlink_to(src)
    return root


def start(root: Path, blob: dict, out: Path, pricing: str | None = None) -> subprocess.CompletedProcess:
    argv = list(blob["argv"])
    if pricing:
        argv[argv.index("--pricing") + 1] = pricing
    #: the action's environment holds no runfiles; warpline is where its package is in the directory (`FSLA_WARPLINE_PYTHON`)
    held = ("TEST_", "RUNFILES", "WARPLINE_", "FSLA_WARPLINE", "FSLA_STAMPED")
    env = {k: v for k, v in os.environ.items() if not k.startswith(held)}
    env["FSLA_WARPLINE_PYTHON"] = blob["warpline_python"]
    return subprocess.run([sys.executable, "tools/perf_run.py", "sample", *argv, "--out", str(out), "--floor-only"],
                          cwd=root, env=env, capture_output=True, text=True)


def test_every_row_has_its_tree():
    assert set(manifests()) == rows() and len(rows()) == 13


@pytest.mark.parametrize("row", sorted(rows()))
def test_each_rows_floor_is_priced_in_its_tree_as_the_device_action_lays_it_out(row, tmp_path):
    blob = manifests()[row]
    root = execroot(tmp_path, blob)
    #: the directory is the action's, not the runfiles': the pricing library is a built file, never beside the sources
    assert not (root / blob["warpline_python"] / "warpline" / "_pricing.so").exists()
    done = start(root, blob, tmp_path / "out")
    assert done.returncode == 0, done.stdout + done.stderr
    got = json.loads(done.stdout.strip().splitlines()[-1])
    assert got and all(isinstance(m, str) for m in got)
    if not blob["standard"]:
        #: the metrics its work function's floor expects (`warpline.floor.metrics`), priced here through the same library
        assert got == perf_run.metrics(blob["work"] or blob["arm"], blob["cell"], perf_run.RATES)
    else:
        assert got == perf_run.standard_metrics()


def test_a_tree_without_the_pricing_library_at_the_named_path_is_refused_in_its_words(tmp_path):
    blob = manifests()["decode_step"]
    done = start(execroot(tmp_path, blob), blob, tmp_path / "out", pricing="warpline_lib/absent.so")
    assert done.returncode != 0
    assert "pricing primitive's library" in done.stdout + done.stderr and "is not built" in done.stdout + done.stderr


def records(blob: dict, tmp: Path) -> list[dict]:
    """Each task's build record in the row's tree (`sample --records-only`: the tree laid out, each task's environment)."""
    root = execroot(tmp, blob)
    held = ("TEST_", "RUNFILES", "WARPLINE_", "FSLA_WARPLINE", "FSLA_STAMPED")
    env = {k: v for k, v in os.environ.items() if not k.startswith(held)}
    env["FSLA_WARPLINE_PYTHON"] = blob["warpline_python"]
    argv = [sys.executable, "tools/perf_run.py", "sample", *blob["argv"], "--out", str(tmp / "out"), "--records-only"]
    done = subprocess.run(argv, cwd=root, env=env, capture_output=True, text=True)
    assert done.returncode == 0, done.stdout + done.stderr
    return json.loads(done.stdout.strip().splitlines()[-1])


@pytest.mark.parametrize("row", sorted(rows()))
def test_each_task_of_a_row_runs_the_library_its_task_needs(row, tmp_path):
    blob = manifests()[row]
    variants = [a.partition("=")[0] for flag, a in zip(blob["argv"], blob["argv"][1:]) if flag == "--variant"]
    got = records(blob, tmp_path)
    builds = ["shipped", *variants]
    assert [(r["build"], r["task"]) for r in got] == [(b, t) for b in builds for t in ("plain", "stamped")]
    for r in got:
        #: the record's `stamped` is the task's (a stamped run times the stamped variant, a plain task the shipped build), its
        #: `decode_eight_warps` the row's variant's (the eight-warps build in its tasks only), and no task an iteration build
        eight = r["build"] == "decode_eight_warps"
        want = {"stamped": r["task"] == "stamped", "decode_eight_warps": eight, "iteration": False}
        task = f"{row}'s {r['build']} {r['task']} task"
        assert r["record"] == want, f"{task} loads a binary whose build record says {r['record']}, not {want}"


def test_the_stall_census_rows_hand_their_sections_to_the_run_and_only_they_do():
    """THE STALL CENSUS (decode's step at G 1 and G 4, the producer, the carry, the intra): its rows' argv names the profiler
    sections (`--section`) the profiled run collects beside the floor's metrics; a row with REGIONS
    (docs/guides/floors.md#regions) names the source page they group, `SourceCounters`; every other row's names none, so its
    stored sample's profiled run is the floor's counters alone."""
    for row, blob in manifests().items():
        sections = [a for flag, a in zip(blob["argv"], blob["argv"][1:]) if flag == "--section"]
        grouped = "--regions" in blob["argv"]
        want = ["SourceCounters", "WarpStateStats"] if row.endswith("_stalls") else ["SourceCounters"] if grouped else []
        assert sections == want, f"{row} names the sections {sections}, not {want}"


def test_the_decode_variant_rows_name_their_variant():
    for row in ("decode_step_g1", "decode_step_g4"):
        argv = manifests()[row]["argv"]
        assert [a.partition("=")[0] for flag, a in zip(argv, argv[1:]) if flag == "--variant"] == ["decode_eight_warps"]
