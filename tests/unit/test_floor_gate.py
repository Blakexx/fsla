# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""THE FLOOR GATE (`bazel/floor.bzl`, docs/internals/tools/floor.md): `kernel_floor`'s arguments to warpline's bound action and test,
evaluated here as Bazel evaluates them (the macro file is Starlark that reads as Python once its `load` lines are dropped), over the
central cells' facts; the work functions (`measure/floors/<name>_work.py`) on their cells; and the gate's verdicts on its own test's
kernel, through warpline's floor and checkers with the floors' coverage (`measure/floors/coverage.json`): a stamped and a profiled
run inside the line pass, and a run over it, a run under the floor, a run that dropped stamps and a run that counts work the function
does not declare are refused. No GPU: nothing is built."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
from fsla_devtools.cells import facts

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))

import dev_config  # noqa: E402

sys.path.insert(0, str(ROOT / "measure" / "floors"))

import decode_step_work  # noqa: E402
import wiring_work  # noqa: E402

MACROS = ROOT / "bazel" / "floor.bzl"
WIRING = ROOT / "measure" / "floors"


class Failed(Exception):
    """Starlark's `fail`."""


def evaluate() -> tuple[dict, list[dict], list[dict], list[dict]]:
    """The macro file's namespace and what `kernel_floor` declares of the test's kernel (`measure/floors/BUILD.bazel`): each call
    of warpline's bound and test, and of the cell's facts file, with its arguments."""
    bounds, tests, cells = [], [], []

    def fail(message):
        raise Failed(message)

    #: Starlark's `type` names a value's type as a string
    namespace = {"CELLS": facts(), "fail": fail, "json": type("json", (), {"encode": staticmethod(json.dumps)}),
                 "write_file": lambda **kw: cells.append(kw),
                 "warpline_floor_bound": lambda **kw: bounds.append(kw), "warpline_compare_test": lambda **kw: tests.append(kw)}
    source = "\n".join(line for line in MACROS.read_text().splitlines() if not line.startswith("load("))
    exec(compile(source, str(MACROS), "exec"), namespace)  # noqa: S102 -- the tree's own macro file
    build = "\n".join(line for line in (WIRING / "BUILD.bazel").read_text().splitlines() if not line.startswith("load("))
    exec(compile(build, str(WIRING / "BUILD.bazel"), "exec"),  # noqa: S102 -- the tree's own BUILD file
         {"kernel_floor": namespace["kernel_floor"], "test_suite": lambda **_: None, "tree_part": lambda **_: None,
          "py_library": lambda **_: None, "glob": lambda _: []})
    return namespace, bounds, tests, cells


@pytest.fixture(scope="module")
def warpline():
    root = dev_config.warpline_python()
    if root is None:
        pytest.fail("warpline is handed in by the graph (bazel test //tests:cpu)")
    if root not in sys.path:
        sys.path.insert(0, root)
    from warpline import checkers, declare, floor, manifest
    return checkers, declare, floor, manifest


def test_the_gate_is_the_cell_the_bound_and_the_test_of_one_kernel_on_one_cell():
    namespace, (bound,), (test,), (cell,) = evaluate()
    facts_of = facts()["carry-alt-k4-16x16-T64"]
    assert cell["out"] == "wiring.cell.json" and json.loads(cell["content"][0]) == json.loads(json.dumps(facts_of))
    assert bound["name"] == "wiring_bound" and bound["factor"] == "1.15" and bound["figure"] == "launch/grid_ns"
    assert (bound["work_function"], bound["deps"], bound["parameters"]) == ("wiring_work:work", ["//measure/floors:works"],
                                                                            ":wiring_cell")
    assert (test["name"], test["declare"]) == ("wiring_floor", [":wiring_bound", "//measure/floors:coverage.json"])
    assert test["manifests"] == ["wiring.run.manifest.json", "wiring.profiled.run.manifest.json"]
    with pytest.raises(Failed, match="no central cell"):
        namespace["cell_facts"]("no-such-cell")


def _cell(name: str, **changed) -> dict:
    """A central cell's facts as the bound action hands them to a work function (its JSON), with fields changed."""
    return {**json.loads(json.dumps(facts()[name])), **changed}


def test_the_decode_steps_work_is_its_routings_sides_by_grain(warpline):
    _checkers, _declare, floor, _manifest = warpline
    #: docs/internals/decode/decode_floor.md's table at k_w = k_r = 16 on (256, 256)
    assert decode_step_work.counts(_cell("carry-alt-k16-256x256-T1024")) == {
        "atoms_written": 256, "leaves_written": 0, "atoms_read": 0, "leaves_read": 3840}
    g8 = _cell("carry-alt-k16-256x256-T1024", group=8)
    assert decode_step_work.counts(g8) == {"atoms_written": 0, "leaves_written": 4096, "atoms_read": 256, "leaves_read": 0}
    work = floor.load_work(decode_step_work.work(g8))
    assert [p.key for p in work.phases] == ["walker/phase.write_leaves", "walker/phase.read_atoms"]
    with pytest.raises(ValueError, match="entmax routing"):
        decode_step_work.counts(_cell("layer-alt-entmax1.5-256x256-T65536-h4"))
    with pytest.raises(ValueError, match="d_v 128"):
        decode_step_work.counts(_cell("carry-alt-k4-256x256-T1024-dv128"))


def test_a_run_over_the_line_under_the_floor_or_over_its_counters_is_refused(warpline):
    checkers, declare, floor, manifest = warpline
    _namespace, (bound,), _tests, _cells = evaluate()
    cell = _cell("carry-alt-k4-16x16-T64")
    work = floor.work_of(bound["work_function"], cell)
    assert work.kernel == wiring_work.work(cell)["kernel"]
    result = floor.floor(work, floor.load_rates((WIRING / "wiring.rates.json").read_text()), cell)
    assert result.ns == pytest.approx(64 * 1048576 / 10)
    text = declare.joined([json.dumps(floor.declarations(result, work.kernel, float(bound["factor"]), bound["figure"])),
                           (WIRING / "coverage.json").read_text()])

    def refusals(*runs: dict) -> list[str]:
        ms = [manifest.loads(json.dumps(run)) for run in runs]
        out = declare.compare(ms, declare.load_declarations(text, []), None, checkers.load(text))
        return [line for r in out.refusals for line in r.lines()]

    inside = json.loads((WIRING / "wiring.run.manifest.json").read_text())
    profiled = json.loads((WIRING / "wiring.profiled.run.manifest.json").read_text())
    assert refusals(inside, profiled) == []                              # every field held by the bound or covered
    dropped = json.loads(json.dumps(inside))
    dropped["places"][0]["figures"]["health"]["dropped"] = 3
    assert any("health/dropped is 3" in line for line in refusals(dropped, profiled))
    over = json.loads((WIRING / "wiring.over.run.manifest.json").read_text())
    assert any("launch/grid_ns is 8000000, at most" in line for line in refusals(over, profiled))
    counted = json.loads(json.dumps(profiled))
    counted["places"][0]["figures"]["counters"]["dram__bytes_read.sum"] *= 2
    assert any("UNDER-DECLARED" in line for line in refusals(inside, counted))
    inside["places"][0]["figures"]["launch"]["grid_ns"] = 6000000
    assert any("at least" in line for line in refusals(inside, profiled))
