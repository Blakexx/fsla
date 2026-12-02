# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""THE FLOOR GATE (`bazel/floor.bzl`, docs/guides/floors.md): `kernel_floor`'s arguments to warpline's bound action and test,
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
import perf_run  # noqa: E402

sys.path.insert(0, str(ROOT / "measure" / "floors"))

import carry_plan_work  # noqa: E402
import carry_work  # noqa: E402
import decode_step_work  # noqa: E402
import entmax_plan  # noqa: E402
import factor_backward_work  # noqa: E402
import factor_forward_work  # noqa: E402
import softmax_backward_work  # noqa: E402
import softmax_forward_work  # noqa: E402
import wiring_work  # noqa: E402

sys.path.insert(0, str(ROOT))


MACROS = ROOT / "bazel" / "floor.bzl"
#: the SM clock the floors are asked at (tools/perf_run.py's), the one bazel/floor.bzl's `CLOCK_GHZ` names
CLOCK_GHZ = perf_run.FLOOR_CLOCK_GHZ
WIRING = ROOT / "measure" / "floors"


class Failed(Exception):
    """Starlark's `fail`."""


class _Attr:
    """Starlark's `attr` module as the macro file's rule declarations call it: each attribute a record of its arguments."""

    def __getattr__(self, kind):
        return lambda **kw: {"attr": kind, **kw}


def evaluate() -> tuple[dict, list[dict], list[dict], list[dict]]:
    """The macro file's namespace and what every `kernel_floor` of `measure/floors/BUILD.bazel` declares: each call of
    warpline's bound and test, of the cell's facts file and of `stored_runs` (in the namespace's `RUNS`), with its arguments,
    in the file's order; and the package's perf-cell rows (its `ROWS`)."""
    bounds, tests, cells, runs, rows = [], [], [], [], []

    def fail(message):
        raise Failed(message)

    #: Starlark's `type` names a value's type as a string; a rule, called, declares a target (here: records its arguments)
    native = type("native", (), {"module_name": staticmethod(lambda: "fsla"),
                                 "package_name": staticmethod(lambda: "measure/floors")})
    namespace = {"CELLS": facts(), "fail": fail, "json": type("json", (), {"encode": staticmethod(json.dumps)}),
                 "write_file": lambda **kw: cells.append(kw), "attr": _Attr(), "native": native,
                 "rule": lambda **kw: (lambda **call: runs.append(call)), "VENV": "@fsla_env//:venv",
                 "warpline_floor_bound": lambda **kw: bounds.append(kw), "warpline_compare_test": lambda **kw: tests.append(kw)}
    source = "\n".join(line for line in MACROS.read_text().splitlines() if not line.startswith("load("))
    exec(compile(source, str(MACROS), "exec"), namespace)  # noqa: S102 -- the tree's own macro file
    build = "\n".join(line for line in (WIRING / "BUILD.bazel").read_text().splitlines() if not line.startswith("load("))
    exec(compile(build, str(WIRING / "BUILD.bazel"), "exec"),  # noqa: S102 -- the tree's own BUILD file
         {"kernel_floor": namespace["kernel_floor"], "CARD": namespace["CARD"], "test_suite": lambda **_: None,
          "tree_part": lambda **_: None,
          "py_library": lambda **_: None, "pytest_tier": lambda **_: None, "workspace_stamp": lambda **_: None,
          "perf_run": lambda **kw: rows.append(kw),
          "glob": lambda _, **__: []})
    namespace["RUNS"], namespace["ROWS"] = runs, rows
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


#: THE LIBRARY'S KERNELS' GATES (measure/floors/BUILD.bazel): each kernel's perf cell, the perf-cell row its runs are stored by and
#: the kernel its launches are read of; their runs are owed, so each is manual
GATES = {"factor_forward": ("layer-alt-entmax1.5-64x64-T2048", "entmax_solve", "factor_forward_kernel"),
         "factor_backward": ("layer-alt-entmax1.5-64x64-T2048", "entmax_backward", "factor_backward_kernel"),
         "softmax_forward": ("layer-alt-entmax1.5-64x64-T2048", "entmax_solve", "softmax_forward_kernel"),
         "softmax_backward": ("layer-alt-entmax1.5-64x64-T2048", "entmax_backward", "softmax_backward_kernel"),
         "carry": ("carry-alt-k4-256x256-T65536", "carry", "carry_cta_kernel"),
         "carry_plan": ("carry-alt-k4-256x256-T65536", "carry_plan", "carry_plan_kernel")}
#: THE PERF-CELL ROWS: each row's arm and cell, and the work function whose floor names its metrics (`standard`: warpline's
#: standard counters, a kernel no work function prices yet)
ROWS = {"entmax_solve": ("entmax_solve", "layer-alt-entmax1.5-64x64-T2048", "factor_forward"),
        "entmax_backward": ("entmax_backward", "layer-alt-entmax1.5-64x64-T2048", "factor_backward"),
        "decode_step": ("decode_step", "layer-alt-entmax1.5-256x256-T65536-h4-dec1", "standard"),
        "carry": ("carry", "carry-alt-k4-256x256-T65536", "carry"),
        "carry_plan": ("carry_plan", "carry-alt-k4-256x256-T65536", "carry_plan"),
        "produce": ("produce", "layer-alt-entmax1.5-256x256-T65536-h4", "standard")}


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
    #: docs/specs/kernels/decode.md's table at k_w = k_r = 16 on (256, 256)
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
    result = floor.floor(work, hardware.load_rates((WIRING / "wiring.rates.json").read_text()), cell, 1.0)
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
    assert any("launch/grid_ns is 8e+06, at most 1.15 x the floor" in line for line in refusals(over, profiled))
    counted = json.loads(json.dumps(profiled))
    counted["places"][0]["figures"]["counters"]["dram__bytes_read.sum"] *= 2
    assert any("UNDER-DECLARED" in line for line in refusals(inside, counted))
    inside["places"][0]["figures"]["launch"]["grid_ns"] = 6000000
    assert any("at least" in line for line in refusals(inside, profiled))


def test_each_library_kernels_gate_is_its_work_function_on_its_perf_cell_its_runs_owed_and_manual():
    namespace, bounds, tests, cells = evaluate()
    for name, (cell, row, kernel) in GATES.items():
        bound, test = named(bounds, name + "_bound"), named(tests, name + "_floor")
        assert bound["work_function"] == f"{name}_work:work" and bound["rates"] == "@warpline//:warpline/facts/cards/h100-80gb-hbm3.json"
        assert json.loads(named(cells, name + "_cell")["content"][0]) == json.loads(json.dumps(facts()[cell]))
        assert test["manifests"] == [f"{name}.stamped.run.manifest.json", f"{name}.profiled.run.manifest.json"]
        assert test["tags"] == ["manual"]
        assert not (WIRING / test["manifests"][0]).exists()
        #: a row's gate reads its kernel's launch of the row's newest stored sample, on the row's own cell
        runs = named(namespace["RUNS"], name + "_runs")
        assert (runs["record"], runs["kernel"], runs["ordinal"]) == (f"@fsla//measure/floors:{row}.perf_run", kernel, 0)
        assert (runs["stamped"], runs["profiled"]) == tuple(test["manifests"]) and runs["tags"] == ["manual"]
        assert named(namespace["ROWS"], row)["cell"] == cell


def test_each_perf_cell_row_is_its_arm_on_its_cell_at_its_metrics():
    namespace, *_ = evaluate()
    found = {r["name"]: (r["arm"], r["cell"], "standard" if r.get("standard") else r.get("work")) for r in namespace["ROWS"]}
    assert found == ROWS
    assert all(cell in facts() for _arm, cell, _work in ROWS.values())


def test_a_gate_takes_a_tests_files_or_a_rows_record_and_a_row_names_its_kernel():
    namespace, *_ = evaluate()
    with pytest.raises(Failed, match="exactly one of runs"):
        namespace["kernel_floor"](name="k", cell="carry-alt-k4-16x16-T64", rates="r")
    with pytest.raises(Failed, match="exactly one of runs"):
        namespace["kernel_floor"](name="k", cell="carry-alt-k4-16x16-T64", rates="r", runs=["a"], row="x")
    with pytest.raises(Failed, match="`kernel` names the one judged"):
        namespace["kernel_floor"](name="k", cell="carry-alt-k4-16x16-T64", rates="r", row="x")
    assert namespace["_label_path"]("@fsla//measure/floors:x.perf_run") == "fsla/measure/floors/x.perf_run"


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
        result = floor.floor(floor.load_work(module.work(cell)), rates, cell, CLOCK_GHZ)
        #: issue binds each: its warp instructions over the card's issue row, every SM, at the card's clock
        assert result.ns == pytest.approx(_issue(module.work(cell)) / (rates.row("issue").rate * rates.sms * CLOCK_GHZ),
                                          rel=1e-4)


#: THE CARRY'S PERF CELL (carry-alt-k4-256x256-T65536): (256, 256), the write side 4 live digits of level 0, the read head 4 of level
#: 1, one write head of one read head, d_v 64, 64K tokens -- 64 windows of 1,024
CARRY_CELL, CARRY_WINDOWS = "carry-alt-k4-256x256-T65536", 64


def test_the_carrys_call_is_its_cells_shape_at_the_built_share_and_the_state_order():
    call = carry_work.call_of(_cell(CARRY_CELL))
    assert call == {"widths": [256, 256], "write": [4, 256], "read": [256, 4], "heads": 1, "tokens": 65536, "share": 64,
                    "budget": 512, "head_dv": 64, "write_heads": 1, "inner": 1}
    assert carry_work.call_of(_cell("carry-alt-k4-256x256-T1024-dv32"))["budget"] == 1024
    with pytest.raises(ValueError, match="no whole 256th"):
        carry_work.call_of(_cell(CARRY_CELL, group=2, routing={"topology": [256, 256], "write": ["k4", "dense"],
                                                               "read": [["dense", "k3"], ["dense", "k4"]]}))
    with pytest.raises(ValueError, match="a carry cell's work"):
        carry_work.call_of(_cell("layer-alt-entmax1.5-64x64-T2048"))


def test_the_carrys_work_is_the_carves_quantities_over_its_ctas_and_windows(warpline, hardware):
    """The work declares the carve's own quantities (plan_tool's, carry_work.h's `CarryCounts`) a (CTA, window) times the call's
    CTAs and windows: the 128 boxes of 512 leaves of the (256, 256) state, 64 windows each; the three roles run at once."""
    _checkers, _declare, floor, _manifest = warpline
    cell = _cell(CARRY_CELL)
    found = carry_work.carve(carry_work.call_of(cell))
    assert (found["call"]["ctas"], found["call"]["windows"]) == (256 * 256 // 512, CARRY_WINDOWS)
    work = carry_work.work(cell)
    units = found["call"]["ctas"] * found["call"]["windows"]
    fold, read = (found[part]["counts"] for part in ("fold", "read"))
    phases = {f"{p['role']}/{p['phase']}": p["work"] for p in work["phases"]}
    assert list(phases) == [carry_work.FOLD, carry_work.READ, carry_work.SUPPLY] and work["overlap"] == [list(phases)]
    assert phases[carry_work.FOLD]["tensor"] == [{"shape": "m64n64k16", "dtype": "bf16.f32", "count": 4 * fold["steps"] * units}]
    assert phases[carry_work.READ]["l2"] == [{"pattern": "own", "bytes": read["add_bytes"] * units}]
    supply = phases[carry_work.SUPPLY]
    assert supply["hbm"]["read"] + supply["l2"][0]["bytes"] == pytest.approx((fold["l2_bytes"] + read["l2_bytes"]) * units)
    assert floor.floor(floor.load_work(work), hardware.rates_of("h100-80gb-hbm3"), cell, CLOCK_GHZ).ns > 0


def test_a_carry_share_warpline_has_no_step_row_for_is_refused_by_the_floor(warpline, hardware):
    """A channel share under 64 is a step warpline's card has no `tensor` row for: the floor refuses it by name (a probe row
    owed), never prices it at zero."""
    _checkers, _declare, floor, _manifest = warpline
    cell = _cell("carry-alt-k4-256x256-T1024-dv32")
    with pytest.raises(floor.FloorError, match="m64n32k16"):
        floor.floor(floor.load_work(carry_work.work(cell)), hardware.rates_of("h100-80gb-hbm3"), cell, CLOCK_GHZ)


def test_the_planning_launchs_work_is_its_writers_items_after_the_search(warpline, hardware):
    """The writers read each masked level-side's mask rows (the read side's level 1, the write side's level 0: 2,048 token
    words of 256 digits), stage them, and write a range word a range of the plan's tile and a token word; the search runs
    first."""
    _checkers, _declare, floor, _manifest = warpline
    cell = _cell(CARRY_CELL)
    found = carry_work.carve(carry_work.call_of(cell))
    work = carry_plan_work.work(cell)
    search, writers = (p["work"] for p in work["phases"])
    rows = 2 * 2048 * 256 * 4
    ranges = 256 // found["read_tile"][1] + 256 // found["fold_tile"][0]
    assert writers["hbm"] == {"read": rows, "write": ranges * 2048 * 4}
    assert writers["shared"] == {"write": rows, "read": rows}
    assert search["shared"]["write"] == found["search"]["entries"] * 7 * 8
    assert work["overlap"] == [] and set(work["serial"]) == {"search/phase.search", "writers/phase.write"}
    assert floor.floor(floor.load_work(work), hardware.rates_of("h100-80gb-hbm3"), cell, CLOCK_GHZ).ns > 0


def _manifest(kernel: str) -> dict:
    """A run manifest of one launch of `kernel` (warpline's form, its kernel place alone)."""
    return {"format": "warpline-run-manifest/1", "said": [],
            "places": [{"place": f"void fsla::detail::{kernel}<(int)32>(Args)", "kernel": True, "figures": {}}]}


def _store(root: Path, label: str, run: str, launches: list[str], ok: bool = True) -> list[Path]:
    """A sample of a perf-cell row's record as the store keeps it: its index and both runs' launch manifests, in order."""
    from fsla_devtools.results import label_path

    at = root / "records" / label_path(label)
    for run_dir in ("stamped", "profiled"):
        (at / run / run_dir).mkdir(parents=True, exist_ok=True)
        for i, kernel in enumerate(launches):
            (at / run / run_dir / f"launch{i}.run.manifest.json").write_text(json.dumps(_manifest(kernel)))
    (at / f"{run}.json").write_text(json.dumps({"label": label, "run": run, "ok": ok, "output": f"{run}/runs.json"}))
    return sorted(p for p in at.rglob("*") if p.is_file())


def _stored_runs(tmp_path, files, *extra):
    import subprocess

    listed = tmp_path / "files"
    listed.write_text("\n".join(str(f) for f in files) + "\n")
    out = [tmp_path / "s.json", tmp_path / "p.json"]
    done = subprocess.run([sys.executable, str(ROOT / "bazel" / "stored_runs.py"), "--record", LABEL, "--files", str(listed),
                           "--stamped", str(out[0]), "--profiled", str(out[1]), *extra], capture_output=True, text=True)
    return done, out


LABEL = "@fsla//measure/floors:entmax_backward.perf_run"


def test_a_gate_reads_its_kernels_launch_of_the_newest_ok_sample(tmp_path):
    files = _store(tmp_path, LABEL, "20261201T000000Z-1-aa", ["factor_forward_kernel", "factor_backward_kernel"])
    files += _store(tmp_path, LABEL, "20261202T000000Z-2-bb", ["factor_forward_kernel", "softmax_backward_kernel",
                                                              "factor_backward_kernel", "factor_backward_kernel"])
    files += _store(tmp_path, LABEL, "20261203T000000Z-3-cc", ["factor_backward_kernel"], ok=False)
    done, (stamped, profiled) = _stored_runs(tmp_path, files, "--kernel", "factor_backward_kernel", "--ordinal", "1")
    assert done.returncode == 0, done.stderr
    assert "20261202T000000Z-2-bb" in done.stdout
    newest = tmp_path / "records" / "fsla/measure/floors/entmax_backward.perf_run" / "20261202T000000Z-2-bb"
    assert stamped.read_text() == (newest / "stamped" / "launch3.run.manifest.json").read_text()
    assert profiled.read_text() == (newest / "profiled" / "launch3.run.manifest.json").read_text()


def test_a_record_the_data_does_not_hold_or_a_kernel_its_arm_does_not_launch_is_refused(tmp_path):
    done, _ = _stored_runs(tmp_path, [], "--kernel", "factor_backward_kernel")
    assert done.returncode and "holds no sample of " + LABEL in done.stderr
    files = _store(tmp_path, LABEL, "20261201T000000Z-1-aa", ["factor_forward_kernel"])
    done, _ = _stored_runs(tmp_path, files, "--kernel", "factor_backward_kernel")
    assert done.returncode and "0 launch(es) of factor_backward_kernel" in done.stderr


def test_a_perf_rows_sample_keeps_both_builds_static_manifests():
    sys.path.insert(0, str(ROOT / "tools"))
    import perf_run

    parts = perf_run.static_parts(["shipped=/x/fsla_cu13/sass_gate.sm_90a.manifest.json",
                                   "stamped=/y/fsla_cu13/sass_gate.sm_90a.manifest.json"])
    assert [name for name, _ in parts] == ["static/shipped/sass_gate.sm_90a.manifest.json",
                                           "static/stamped/sass_gate.sm_90a.manifest.json"]
    with pytest.raises(SystemExit, match="no static manifest of the stamped build"):
        perf_run.static_parts(["shipped=/x/a.json"])
    with pytest.raises(SystemExit, match="VARIANT=FILE"):
        perf_run.static_parts(["profiled=/x/a.json"])


def test_the_macros_clock_is_the_perf_runs_clock():
    """The bound's counters are priced at `floor.bzl`'s `CLOCK_GHZ`, the run's collected metrics at `perf_run.FLOOR_CLOCK_GHZ`: one clock."""
    assert f'CLOCK_GHZ = "{CLOCK_GHZ}"' in MACROS.read_text()
