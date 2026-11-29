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
import entmax_plan  # noqa: E402
import factor_backward_work  # noqa: E402
import factor_forward_work  # noqa: E402
import mask_prepare_work  # noqa: E402
import softmax_backward_work  # noqa: E402
import softmax_forward_work  # noqa: E402
import wiring_work  # noqa: E402

sys.path.insert(0, str(ROOT))

from tests.oracle import mask_prepare_reference  # noqa: E402

MACROS = ROOT / "bazel" / "floor.bzl"
WIRING = ROOT / "measure" / "floors"


class Failed(Exception):
    """Starlark's `fail`."""


def evaluate() -> tuple[dict, list[dict], list[dict], list[dict]]:
    """The macro file's namespace and what every `kernel_floor` of `measure/floors/BUILD.bazel` declares: each call of
    warpline's bound and test, and of the cell's facts file, with its arguments, in the file's order."""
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
          "py_library": lambda **_: None, "pytest_tier": lambda **_: None, "perf_run": lambda **_: None,
          "glob": lambda _, **__: []})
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


@pytest.fixture(scope="module")
def hardware(warpline):
    """warpline's hardware facts (`warpline.facts`), the module the floor prices over."""
    from warpline import facts as hardware
    return hardware


def named(calls: list[dict], name: str) -> dict:
    """The one call of `calls` named `name`."""
    (call,) = [c for c in calls if c["name"] == name]
    return call


#: THE LIBRARY'S KERNELS' GATES (measure/floors/BUILD.bazel): each kernel's perf cell; their runs are owed, so each is manual
GATES = {"factor_forward": "layer-alt-entmax1.5-64x64-T2048", "factor_backward": "layer-alt-entmax1.5-64x64-T2048",
         "softmax_forward": "layer-alt-entmax1.5-64x64-T2048", "softmax_backward": "layer-alt-entmax1.5-64x64-T2048",
         "mask_prepare": "carry-alt-k4-256x256-T65536"}


def test_the_gate_is_the_cell_the_bound_and_the_test_of_one_kernel_on_one_cell():
    namespace, bounds, tests, cells = evaluate()
    bound, test, cell = named(bounds, "wiring_bound"), named(tests, "wiring_floor"), named(cells, "wiring_cell")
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


def test_the_decode_steps_work_is_priced_at_the_cells_l2_fetch_grain():
    """A cell that states no grain runs at the device's 64 bytes; at the caller's 32 a scattered leaf moves its sectors
    alone and a whole atom what it moved; a grain no record measured is refused."""
    def hbm(cell):
        return {p["phase"]: p["work"]["hbm"] for p in decode_step_work.work(cell)["phases"]}

    g1 = _cell("carry-alt-k16-256x256-T1024")
    streams = g1["B"] * g1["H"]
    assert hbm(g1) == hbm({**g1, "l2_fetch_grain": 64})
    at32 = hbm({**g1, "l2_fetch_grain": 32})
    assert at32["phase.write_atoms"] == hbm(g1)["phase.write_atoms"]
    assert at32["phase.read_leaves"] == {"read": streams * 3840 * 192}
    g8 = _cell("carry-alt-k16-256x256-T1024", group=8, l2_fetch_grain=32)
    assert hbm(g8)["phase.write_leaves"] == {"read": streams * 4096 * 316, "write": streams * 4096 * 249}
    with pytest.raises(ValueError, match="grain 128"):
        decode_step_work.work({**g1, "l2_fetch_grain": 128})


def test_a_run_over_the_line_under_the_floor_or_over_its_counters_is_refused(warpline, hardware):
    checkers, declare, floor, manifest = warpline
    _namespace, bounds, _tests, _cells = evaluate()
    bound = named(bounds, "wiring_bound")
    cell = _cell("carry-alt-k4-16x16-T64")
    work = floor.work_of(bound["work_function"], cell)
    assert work.kernel == wiring_work.work(cell)["kernel"]
    result = floor.floor(work, hardware.load_rates((WIRING / "wiring.rates.json").read_text()), cell)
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


def test_each_library_kernels_gate_is_its_work_function_on_its_perf_cell_its_runs_owed_and_manual():
    _namespace, bounds, tests, cells = evaluate()
    for name, cell in GATES.items():
        bound, test = named(bounds, name + "_bound"), named(tests, name + "_floor")
        assert bound["work_function"] == f"{name}_work:work" and bound["rates"] == "@warpline//:warpline/facts/cards/h100-80gb-hbm3.json"
        assert json.loads(named(cells, name + "_cell")["content"][0]) == json.loads(json.dumps(facts()[cell]))
        assert test["manifests"] == [f"{name}.stamped.run.manifest.json", f"{name}.profiled.run.manifest.json"]
        assert test["tags"] == ["manual"]
        assert not (WIRING / test["manifests"][0]).exists()


#: THE PERF CELL BY HAND (layer-alt-entmax1.5-64x64-T2048): B 2, H 8 -> 16 streams; T 2048 -> 64 support words; one level of
#: width 64 a launch (class 64: lw 32, ipt 2, 8 trips a warp); 64 x 16 = 1,024 CTAs of 4 warps
STREAMS, TOKENS, WIDTH, WORDS, CTAS = 16, 2048, 64, 64, 1024
PLANE = STREAMS * TOKENS * WIDTH * 2


def test_the_perf_cells_plan_is_two_like_launches_of_each_kernel():
    cell = _cell("layer-alt-entmax1.5-64x64-T2048")
    forward = entmax_plan.forward_launches(cell)
    assert [(l.kind, l.side, l.widths, l.columns, l.second) for l in forward] == [
        ("entmax", "write", (64,), (0,), False), ("softmax", 0, (64,), (128,), False),
        ("softmax", "write", (64,), (64,), False), ("entmax", 0, (64,), (192,), False)]
    assert len(entmax_plan.backward_launches(cell)) == 4
    assert entmax_plan.arm_of(64) == (32, 2) and entmax_plan.trips(32) == 8 and entmax_plan.arm_of(3) == (4, 1)
    tied = _cell("layer-alt-entmax1.5-64x64-T2048", routing={"topology": [64, 64], "write": ["entmax1.5", "softmax"],
                                                             "read": [["tied", "entmax1.5"]]})
    with pytest.raises(ValueError, match="launches differ"):
        factor_forward_work.work(tied)
    with pytest.raises(ValueError, match="no activation"):
        factor_forward_work.work(_cell("carry-alt-k4-256x256-T65536"))
    with pytest.raises(ValueError, match="no counted path"):
        factor_forward_work.work(_cell("layer-alt-entmax1.5-256x256-T65536-h4"))


def _issue(work: dict) -> int:
    return sum(work["phases"][0]["work"]["issue"].values())


def test_the_entmax_familys_work_on_the_perf_cell_by_hand(warpline, hardware):
    _checkers, _declare, floor, _manifest = warpline
    cell = _cell("layer-alt-entmax1.5-64x64-T2048")
    forward = factor_forward_work.work(cell)
    #: a warp: 95 + 8 trips of 644; warp 0 also 29 and two support columns of 15
    assert _issue(forward) == CTAS * (4 * (95 + 8 * 644) + 29 + 2 * 15) == 21_552_128
    assert forward["phases"][0]["work"]["hbm"] == {"read": PLANE, "write": PLANE + STREAMS * WORDS * WIDTH * 4}
    assert forward["phases"][0]["work"]["shared"] == {"read": CTAS * 2 * 4 * 128, "write": CTAS * 4 * 2 * 128}
    softmax = softmax_forward_work.work(cell)
    assert _issue(softmax) == CTAS * 4 * (76 + 8 * 210) and softmax["phases"][0]["work"]["hbm"] == {"read": PLANE, "write": PLANE}
    backward = factor_backward_work.work(cell)
    assert _issue(backward) == CTAS * 4 * (288 + 8 * 128 + 7 * 49)
    assert backward["phases"][0]["work"]["hbm"] == {"read": 2 * PLANE + STREAMS * WORDS * WIDTH * 4, "write": PLANE}
    softmax_back = softmax_backward_work.work(cell)
    assert _issue(softmax_back) == CTAS * 4 * (255 + 8 * 54 + 7 * 49)
    assert softmax_back["phases"][0]["work"]["hbm"] == {"read": 2 * PLANE, "write": PLANE}
    rates = hardware.rates_of("h100-80gb-hbm3")
    for module in (factor_forward_work, softmax_forward_work, factor_backward_work, softmax_backward_work):
        result = floor.floor(floor.load_work(module.work(cell)), rates, cell)
        assert result.ns == pytest.approx(_issue(module.work(cell)) / (3.18056 * 132 * 2.04), rel=1e-4)   # issue binds each


def test_mask_prepares_carve_is_the_references():
    for widths in ([8, 8], [8, 4], [4, 4, 4], [6, 2, 5, 3]):
        for read in ([256] * len(widths), [5] + [256] * (len(widths) - 1), [1, 64, 200, 17][:len(widths)]):
            for write in ([256] * len(widths), [256] * (len(widths) - 1) + [5], [33, 2, 256, 9][:len(widths)]):
                reference = mask_prepare_reference.carve_groups(widths, read, write)
                groups = mask_prepare_work.carve(widths, read, write)
                assert groups[:2] == (reference.read_groups, reference.write_groups), (widths, read, write)


def test_mask_prepares_work_on_its_perf_cell_by_hand(warpline, hardware):
    _checkers, _declare, floor, _manifest = warpline
    cell = _cell("carry-alt-k4-256x256-T65536")
    #: each side lists one level of 256 digits, k4: byte (2 * 255 * 4 + 256) // 512 = 4, 5 256ths, a group of 4 digits,
    #: 64 leaf groups; 2,048 words in 64 windows, a CTA a window a side
    assert [(s["listed"], s["group_bits"], s["bits"]) for s in mask_prepare_work.sides(cell)] == [([1], [8, 2], 6), ([0], [2, 8], 6)]
    work = mask_prepare_work.work(cell)["phases"][0]["work"]
    ctas, line = 2 * 64, 64 * 32 * 4
    assert work["hbm"] == {"read": 2 * 2048 * 256 * 4, "write": ctas * (64 * 2 + line)}
    assert work["l2"] == [{"pattern": "own", "bytes": ctas * (line + 4 * 32)}]
    assert work["shared"] == {"write": ctas * (2 * 32 + 6) * 128, "read": ctas * (32 * 2 + 2 * 37) * 128}
    assert sum(work["issue"].values()) == ctas * (32 * 78 + 8 * 21 + 2 * 660 + 2 * 503 + 1877) == 878_976
    result = floor.floor(floor.load_work(mask_prepare_work.work(cell)), hardware.rates_of("h100-80gb-hbm3"), cell)
    assert result.binding.family == "hbm"                                       # the masks' and the blocks' bytes bind
    with pytest.raises(ValueError, match="no counted path"):
        mask_prepare_work.work(_cell("carry-alt-k16-256x256-T1024"))
    with pytest.raises(ValueError, match="neither"):
        mask_prepare_work.work(_cell("layer-alt-entmax1.5-64x64-T2048"))
