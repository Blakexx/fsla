# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""THE FLOOR GATE (`bazel/floor.bzl`, docs/guides/floors.md): `kernel_floor`'s arguments to warpline's bound action and
test, evaluated here as Bazel evaluates them (the macro file is Starlark that reads as Python once its `load` lines are
dropped), over the central cells' facts; the work functions (`measure/floors/<name>_work.py`) on their cells; and the
gate's verdicts on its own test's kernel, through warpline's floor and checkers with the floors' coverage
(`measure/floors/coverage.json`): a stamped and a profiled run inside the line pass, and a run over it, a run under the
floor, a run that dropped stamps and a run that counts work the function does not declare are refused. No GPU: nothing
is built."""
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
import intra_work  # noqa: E402
import prefill_work  # noqa: E402
import readout_work  # noqa: E402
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
    namespace = {
        "CELLS": facts(),
        "fail": fail,
        "json": type("json", (), {"encode": staticmethod(json.dumps)}),
        "write_file": lambda **kw: cells.append(kw),
        "attr": _Attr(),
        "native": native,
        "rule": lambda **kw: (lambda **call: runs.append(call)),
        "VENV": "@fsla_env//:venv",
        "warpline_floor_bound": lambda **kw: bounds.append(kw),
        "warpline_compare_test": lambda **kw: tests.append(kw),
    }
    source = "\n".join(line for line in MACROS.read_text().splitlines() if not line.startswith("load("))
    exec(compile(source, str(MACROS), "exec"), namespace)  # noqa: S102 -- the tree's own macro file
    build = "\n".join(line for line in (WIRING / "BUILD.bazel").read_text().splitlines() if not line.startswith("load("))
    exec(compile(build, str(WIRING / "BUILD.bazel"), "exec"),  # noqa: S102 -- the tree's own BUILD file
         {"kernel_floor": namespace["kernel_floor"], "CARD": namespace["CARD"], "test_suite": lambda **_: None,
          "tree_part": lambda **_: None, "exports_files": lambda *_, **__: None,
          "py_library": lambda **_: None, "pytest_tier": lambda **_: None, "workspace_stamp": lambda **_: None,
          "genrule": lambda **_: None, "VENV": "@fsla_env//:venv",
          "perf_run": lambda **kw: rows.append(kw), "perf_run_inputs_test": lambda **_: None,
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


#: THE LIBRARY'S KERNELS' GATES (measure/floors/BUILD.bazel): each kernel's perf cell, the perf-cell row its runs are
#: stored by and the kernel its launches are read of; their runs are owed, so each is manual
GATES = {"decode_step": ("decode-alt-k4-256x256-carried-h4", "decode_step", "decode_step_kernel"),
         "produce": ("layer-alt-entmax1.5-256x256-T65536-h4", "produce", "produce_kernel"),
         "carry": ("carry-alt-k4-256x256-T65536", "carry", "carry_cta_kernel"),
         "carry_plan": ("carry-alt-k4-256x256-T65536", "carry_plan", "carry_plan_kernel")}
#: THE PERF-CELL ROWS: each row's arm and cell, and the work function whose floor names its metrics (None: the arm's own;
#: `standard`: warpline's standard counters, a kernel no work function prices yet)
ROWS = {"decode_step": ("decode_step", "decode-alt-k4-256x256-carried-h4", None),
        "carry": ("carry", "carry-alt-k4-256x256-T65536", "carry"),
        "carry_plan": ("carry_plan", "carry-alt-k4-256x256-T65536", "carry_plan"),
        "produce": ("produce", "layer-alt-entmax1.5-256x256-T65536-h4", None),
        #: the producer's ring cells: hidden 256 and 128, flat and sharp routing
        "produce_g16": ("produce", "layer-alt-entmax1.5-256x256-T65536-h4-g16", "standard"),
        "produce_dv32": ("produce", "layer-alt-entmax1.5-256x256-T65536-dv32-h4", "standard"),
        "produce_dv32_g16": ("produce", "layer-alt-entmax1.5-256x256-T65536-dv32-h4-g16", "standard"),
        "intra": ("intra", "carry-alt-k4-256x256-T65536", "standard"),
        "prefill": ("prefill", "carry-alt-k4-256x256-T65536", "standard"),
        #: the 8-against-16-warps comparison's rows (each also names `variants`: tests/unit/test_perf_run_variants.py)
        "decode_step_g1": ("decode_step", "decode-alt-k4-256x256-carried-h4", None),
        "decode_step_g4": ("decode_step", "decode-alt-k4-256x256-q4-carried-h4", None),
        #: the stall census's rows, decode's, the producer's and the carry's (each also names its profiler `sections`:
        #: tests/unit/test_perf_run_tree.py)
        "decode_step_stalls": ("decode_step", "decode-alt-k4-256x256-carried-h4", None),
        "decode_step_g4_stalls": ("decode_step", "decode-alt-k4-256x256-q4-carried-h4", None),
        "produce_stalls": ("produce", "layer-alt-entmax1.5-256x256-T65536-h4", None),
        "carry_stalls": ("carry", "carry-alt-k4-256x256-T65536", "carry"),
        #: the intra's stall census row, on warpline's standard counters as the intra's row
        "intra_stalls": ("intra", "carry-alt-k4-256x256-T65536", "standard")}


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


def test_the_decode_steps_work_is_its_visits_phases_at_the_cells_grain(warpline):
    """The step's work loads as warpline's (a visit's prologue, walk and finish); its walk reads more at a coarser grain
    and writes the same sectors at every grain; a cell that states no grain runs at the device's 64 bytes; G 8 is priced; a
    routing of no fixed live digits, a group no arm is built at and a grain the device does not fetch at are refused."""
    _checkers, _declare, floor, _manifest = warpline
    g4 = _cell("decode-alt-k4-256x256-q4-carried-h4")
    work = floor.load_work(decode_step_work.work({}, g4))
    assert [p.key for p in work.phases] == ["visit/phase.prologue", "visit/phase.walk", "visit/phase.finish"]
    walks = {grain: decode_step_work.walk({**g4, "l2_fetch_grain": grain}) for grain in decode_step_work.GRAINS}
    assert walks[32][0] < walks[64][0] < walks[128][0]
    assert walks[32][1] == walks[64][1] == walks[128][1]
    assert decode_step_work.walk(g4) == walks[64]
    with pytest.raises(ValueError, match="fixed live digits"):
        decode_step_work.work({}, _cell("layer-alt-entmax1.5-256x256-T65536-h4"))
    assert floor.load_work(decode_step_work.work({}, {**g4, "group": 8})).phases
    with pytest.raises(ValueError, match="G = 3"):
        decode_step_work.work({}, {**g4, "group": 3})
    with pytest.raises(ValueError, match="grain 256"):
        decode_step_work.work({}, {**g4, "l2_fetch_grain": 256})


def test_every_decode_cell_is_priced_and_the_state_it_steps_from_moves_no_byte(warpline):
    """The work function prices every decode cell of the registry; a carried state's step moves the bytes a fresh one's
    does."""
    _checkers, _declare, floor, _manifest = warpline
    decodes = [name for name, cell in facts().items() if cell["kind"] == "decode"]
    assert decodes
    for name in decodes:
        floor.load_work(decode_step_work.work({}, _cell(name)))
    carried = _cell("decode-alt-k4-256x256-carried-h4")
    assert decode_step_work.work({}, carried) == decode_step_work.work({}, {**carried, "state": "fresh"})


def test_the_decode_steps_instructions_and_shared_bytes_are_its_budgets_lines_times_their_trips():
    """Each phase's instructions are its budget's lines' classes (tools/budgets/decode.json, the arm's SASS) times their trips,
    its shared bytes the lines' wavefronts times their trips; the grid is `decode_grid`'s on the planner's card (the wave's
    CTAs over the write heads); the walk's trips are its positions, items and leaf trips by mode; the budget holds every arm
    the family builds and every line the work reads."""
    cell = _cell("decode-alt-k4-256x256-carried-h4")
    budget = json.loads(decode_step_work.BUDGET.read_text())
    arms = [f"{dv}/{levels}/{g}" for dv in (32, 64) for levels in range(1, 5) for g in (1, 2, 4, 8)]
    assert sorted(budget["arms"]) == sorted(arms)
    assert set(budget["arms"]) == set(budget["wavefronts"])
    used = set(decode_step_work.PROLOGUE + decode_step_work.WALK + decode_step_work.FINISH)
    assert used <= set(budget["trips"]) and set(budget["trips"]) - used == {"issue", "issue_none"}
    sms = decode_step_work.card()["sms"]
    ctas, visits = decode_step_work.grid(cell, sms)
    assert (ctas, visits) == (sms, sms // 4)
    units = decode_step_work.walk_units(cell)
    #: (256, 256) at the write side's k4 outer, dense inner: 4 x 16 written atoms, whole where its 256 inner digits stay live
    assert units.written == pytest.approx(64, rel=0.01) and units.written_leaves == pytest.approx(1024, rel=0.01)
    assert units.written_whole == pytest.approx((1 - decode_step_work.DROP) ** 255)
    n = decode_step_work.trips(cell, units, visits, ctas)

    assert n["stage"] == n["finish"] == 16 * 4 * visits and n["terms"] == 4 * visits and n["glue"] == 16 * ctas
    assert n["write_leaf.whole"] == pytest.approx(4 * n["consume.whole_written"])
    assert n["walk"] == pytest.approx(sum(n.get(f"consume.{m}", 0) for m in ("whole_written", "whole_read", "scattered")))
    lines, waves = budget["arms"]["64/2/1"], budget["wavefronts"]["64/2/1"]
    work = decode_step_work.work({}, cell)
    phases = {p["phase"]: p["work"] for p in work["phases"]}
    for phase, names in (("phase.prologue", decode_step_work.PROLOGUE), ("phase.walk", decode_step_work.WALK),
                         ("phase.finish", decode_step_work.FINISH)):
        want: dict = {}
        for name in names:
            for kind, count in lines.get(name, {}).items():
                want[kind] = want.get(kind, 0) + count * n.get(name, 0)
        assert phases[phase]["issue"] == pytest.approx({k: v for k, v in want.items() if v})
        loads = sum(waves.get(name, {}).get("ld", 0) * n.get(name, 0) for name in names)
        assert phases[phase]["shared"].get("read", 0) == pytest.approx(128 * loads)
    #: the copies land a written whole atom's page, a scattered leaf's window (and lo line, written): 3,200, 144 and 208 bytes
    port, _l2_read, _l2_write = decode_step_work.landed(cell, units)
    ww, ws = units.written * units.written_whole, (1 - units.written_whole) * units.written_leaves
    assert port == pytest.approx(ww * 3200 + ws * 208 + (units.read_leaves + units.read_on_written_leaves) * 144)
    assert phases["phase.walk"]["shared_port"] == [{"op": "cp.async.cg", "bytes": pytest.approx(4 * port)}]
    assert phases["phase.finish"]["reduce"] == [{"op": "red.global.add.f32", "rows": "spread", "bytes": 4 * visits * 65 * 4}]


def test_a_dense_level_moves_its_whole_pages_once(monkeypatch):
    """With no digit dropped, one dense level read and written by every party touches every page whole: at the 32-byte
    grain it reads and writes the sectors its pages cover, at either value width."""
    monkeypatch.setattr(decode_step_work, "DROP", 0.0)
    for dv in (32, 64):
        cell = _cell("decode-dense-16x16", dv=dv, l2_fetch_grain=32,
                     routing={"topology": [256], "write": ["dense"], "read": [["dense"]]})
        page = decode_step_work.Page(dv)
        covered = sum(len(decode_step_work.blocks({0: [(0, page.bytes)]}, base, 32)) for base in page.bases())
        sectors = 16 * 32 * covered / len(page.bases())
        assert decode_step_work.walk(cell) == pytest.approx((sectors, sectors))
        assert sectors >= 16 * page.bytes


def test_independent_read_heads_read_more_pages_than_a_cohorts():
    """Four read heads drawing their digits on their own read the union of four supports; a cohort's share one."""
    g4 = _cell("decode-alt-k4-256x256-q4-carried-h4")
    assert decode_step_work.walk(g4)[0] > 1.5 * decode_step_work.walk({**g4, "draw": "cohort"})[0]


def test_a_run_over_the_line_under_the_floor_or_over_its_counters_is_refused(warpline, hardware):
    checkers, declare, floor, manifest = warpline
    _namespace, bounds, _tests, _cells = evaluate()
    bound = named(bounds, "wiring_bound")
    cell = _cell("carry-alt-k4-16x16-T64")
    work = floor.work_of(bound["work_function"], cell)
    assert work.kernel == wiring_work.work({}, cell)["kernel"]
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
        assert (
            bound["work_function"] == f"{name}_work:work"
            and bound["rates"] == "@warpline//:warpline/facts/cards/h100-80gb-hbm3.json"
        )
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


#: THE CARRY'S PERF CELL (carry-alt-k4-256x256-T65536): (256, 256), the write side 4 live digits of level 0, the read
#: head 4 of level 1, one write head of one read head, d_v 64, 64K tokens -- 64 windows of 1,024
CARRY_CELL, CARRY_WINDOWS = "carry-alt-k4-256x256-T65536", 64


def test_the_carrys_call_is_its_cells_shape_at_the_built_share_and_the_state_order():
    call = carry_work.call_of(_cell(CARRY_CELL))
    assert call == {"widths": [256, 256], "write": [4, 256], "read": [256, 4], "heads": 1, "tokens": 65536, "share": 64,
                    "budget": 512, "head_dv": 64, "write_heads": 1, "inner": 1, "state": 1}
    assert carry_work.call_of(_cell(CARRY_CELL, state="none"))["state"] == 0
    with pytest.raises(ValueError, match="state is one of"):
        carry_work.call_of(_cell(CARRY_CELL, state="drawn"))
    assert carry_work.call_of(_cell("carry-alt-k4-256x256-T1024-dv32"))["budget"] == 1024
    #: the matcher's share (ruled 2026-12-02): the head padded to its 32-channel group matched 1:1 up to 64, a wider head
    #: in slices of 64
    for dv, share in ((8, 32), (32, 32), (40, 64), (64, 64), (96, 64), (128, 64)):
        call = carry_work.call_of(_cell(CARRY_CELL, dv=dv))
        assert (call["share"], call["budget"], call["head_dv"]) == (share, 2 * 128 * 128 // share, dv)
    with pytest.raises(ValueError, match="no channel share"):
        carry_work.call_of(_cell(CARRY_CELL, dv=12))
    with pytest.raises(ValueError, match="no whole 256th"):
        carry_work.call_of(_cell(CARRY_CELL, group=2, routing={"topology": [256, 256], "write": ["k4", "dense"],
                                                               "read": [["dense", "k3"], ["dense", "k4"]]}))
    with pytest.raises(ValueError, match="a carry cell's work"):
        carry_work.call_of(_cell("layer-alt-entmax1.5-64x64-T2048"))


def test_the_carrys_work_is_the_carves_quantities_over_its_ctas_and_windows(warpline, hardware):
    """The work declares the carve's own quantities (plan_tool's, carry_work.h's `CarryCounts`) a (CTA, window) times
    the call's CTAs and windows: the 128 boxes of 512 leaves of the (256, 256) state, 64 windows each; the three roles
    run at once."""
    _checkers, _declare, floor, _manifest = warpline
    cell = _cell(CARRY_CELL)
    found = carry_work.carve(carry_work.call_of(cell))
    assert (found["call"]["ctas"], found["call"]["windows"]) == (256 * 256 // 512, CARRY_WINDOWS)
    work = carry_work.work({}, cell)
    units = found["call"]["ctas"] * found["call"]["windows"]
    fold, read = (found[part]["counts"] for part in ("fold", "read"))
    phases = {f"{p['role']}/{p['phase']}": p["work"] for p in work["phases"]}
    assert list(phases) == [carry_work.FOLD, carry_work.READ, carry_work.SUPPLY] and work["overlap"] == [list(phases)]
    assert phases[carry_work.FOLD]["tensor"] == [
        {"shape": "m64n64k16", "dtype": "bf16.f32", "count": 4 * fold["steps"] * units, "warpgroups": 1, "chain": True}]
    assert phases[carry_work.READ]["reduce"] == [
        {"op": "red.global.add.v2.f32", "rows": "spread", "bytes": read["add_v2_bytes"] * units},
        {"op": "red.global.add.f32", "rows": "spread", "bytes": read["add_f32_bytes"] * units}]
    supply = phases[carry_work.SUPPLY]
    assert supply["shared_port"] == [
        {"op": "cp.async.cg", "bytes": (fold["cg_bytes"] + read["cg_bytes"]) * units},
        {"op": "cp.async.ca", "bytes": (fold["ca_bytes"] + read["ca_bytes"]) * units}]
    assert supply["hbm"]["read"] + supply["l2"][0]["bytes"] == pytest.approx((fold["l2_bytes"] + read["l2_bytes"]) * units)
    assert floor.floor(floor.load_work(work), hardware.rates_of("h100-80gb-hbm3"), cell, CLOCK_GHZ).ns > 0


def test_a_stateful_carrys_state_moves_its_pages_once_each_way_by_the_page_accessor():
    """A cell that binds a state (`fresh` or `carried`) runs the stateful form: every page of every write head read at entry
    and written at exit, the 32-byte sectors the sixteen leaves' reads and stores cover (state_page.cuh's `Geometry`, held here
    through its mirror `decode_step_work.Page`: a leaf's hi line, lo line, exponents and mass cover every sector of the page),
    declared in the fold's phase with the stores' sectors past the pages as the SMs' own L2 bytes; a `none` cell's stateless
    form moves none, and the operands' bytes are the same either way."""
    cell = _cell(CARRY_CELL)
    page = decode_step_work.Page(64)
    sectors = {s for r in range(16) for lo, hi in page.stored(r) for s in range(lo // 32, (hi - 1) // 32 + 1)}
    assert len(sectors) * 32 == page.bytes == 3200
    calls = {state: carry_work.carve(carry_work.call_of({**cell, "state": state}))["call"] for state in carry_work.STATES}
    leaves = 256 * 256
    assert calls["none"]["state_bytes"] == calls["none"]["state_store_bytes"] == 0
    for state in ("fresh", "carried"):
        assert calls[state]["state_bytes"] == leaves // 16 * page.bytes
        #: a store a row's 16 hi bytes and 8 lo bytes an 8-channel column, an exponent a 32-channel group, the mass
        assert calls[state]["state_store_bytes"] == leaves * (8 + 8 + 2 + 1) * 32
        assert calls[state]["hbm_read_bytes"] == calls["none"]["hbm_read_bytes"]
        assert calls[state]["rows"]["hbm"] > calls["none"]["rows"]["hbm"]
    fold = {f"{p['role']}/{p['phase']}": p["work"] for p in carry_work.work({}, cell)["phases"]}[carry_work.FOLD]
    assert fold["hbm"] == {"read": leaves // 16 * page.bytes, "write": leaves // 16 * page.bytes}
    assert fold["l2"] == [{"pattern": "own", "bytes": leaves * 19 * 32 - leaves // 16 * page.bytes}]
    stateless = {f"{p['role']}/{p['phase']}": p["work"] for p in carry_work.work({}, {**cell, "state": "none"})["phases"]}
    assert "hbm" not in stateless[carry_work.FOLD] and "l2" not in stateless[carry_work.FOLD]
    with pytest.raises(ValueError, match="stored width is at most 128"):
        carry_work.carve({**carry_work.call_of(cell), "head_dv": 256})


def test_the_carves_costs_are_warplines_price_of_its_usage(warpline, hardware):
    """The carve counts usage and warpline prices it: a part's stream costs (`plan_tool`'s, in cycles an SM) are the cycles of
    warpline's `price` (the one primitive the floor binds, `warpline/pricing.py`) of the part's counts, each row folded onto
    the
    carve's stream of its warpline stream, at the floors' clock, a CTA's work alone on an SM; the device's search over its
    table
    prices the same as the host's."""
    _checkers, _declare, _floor, _manifest = warpline
    from warpline import pricing
    rates = hardware.rates_of("h100-80gb-hbm3")
    names = {"tensor": "tensor", "shared.read": "shared_read", "shared.write": "shared_write", "issue": "issue",
             "l2.shared": "l2_shared", "global.reduce": "reduce", "shared.port": "port"}
    for name in (CARRY_CELL, "carry-alt-k4-256x256-T1024-dv32"):
        cell = _cell(name)
        share = carry_work.call_of(cell)["share"]
        found = carry_work.carve(carry_work.call_of(cell))
        assert found["search"]["tables_agree"]
        for part in ("fold", "read", "publish"):
            n = found[part]["counts"]
            use = [pricing.Usage("tensor", 4 * n["steps"], (f"m64n{share}k16", "bf16.f32"),
                                 (("chain", True), ("warpgroups", 1))),
                   pricing.Usage("shared.read", n["b_bytes"] + n["staged_reads"] * 128),
                   pricing.Usage("shared.write", n["slot_bytes"] + n["image_bytes"]),
                   pricing.Usage("issue", n["issue"] + n["supply_issue"]),
                   pricing.Usage("global.reduce", n["add_v2_bytes"], ("red.global.add.v2.f32", found["call"]["reduce_rows"])),
                   pricing.Usage("global.reduce", n["add_f32_bytes"], ("red.global.add.f32", found["call"]["reduce_rows"])),
                   pricing.Usage("shared.port", n["cg_bytes"], ("cp.async.cg",)),
                   pricing.Usage("shared.port", n["ca_bytes"], ("cp.async.ca",)),
                   pricing.Usage("l2.shared", n["l2_bytes"], (found["call"]["l2_footprint"],))]
            cycles = dict.fromkeys(names.values(), 0.0)
            for row, c, _ns in pricing.price(rates, [u for u in use if u.amount > 0], rates.sms, 1.0, CLOCK_GHZ).rows:
                if row.stream in names:
                    cycles[names[row.stream]] += c
            for stream, want in cycles.items():
                assert found[part][stream] == pytest.approx(want, rel=1e-9, abs=1e-9), (name, part, stream)


def test_a_carry_share_under_64_is_priced_at_its_steps_chain_point(warpline, hardware):
    """A channel share under 64 is a step warpline's card holds as one point, one warpgroup's dependent chain: the work
    declares its
    steps in that situation, and the floor prices them there (a situation no point holds would be refused, never priced at
    another's)."""
    _checkers, _declare, floor, _manifest = warpline
    for name, share in (("carry-alt-k4-256x256-T1024-dv32", 32), ("carry-alt-k4-256x256-T1024", 64)):
        cell = _cell(name)
        work = carry_work.work({}, cell)
        step = work["phases"][0]["work"]["tensor"][0]
        assert (step["shape"], step["warpgroups"], step["chain"]) == (f"m64n{share}k16", 1, True)
        assert floor.floor(floor.load_work(work), hardware.rates_of("h100-80gb-hbm3"), cell, CLOCK_GHZ).ns > 0


def test_the_planning_launchs_work_is_a_searcher_and_its_writers_each_their_share(warpline, hardware):
    """The launch is two CTA classes, one CTA an SM: the searcher (CTA 0, one CTA, the stamped search phases in sequence)
    and the
    writers (the other CTAs, each a share of the launch's bytes): the writers read each masked level-side's mask rows (the read
    side's level 1, the write side's level 0: 2,048 token words of 256 digits), stage them, and write a range word a range
    of the
    plan's tile and a token word; their writing waits on the search's flag."""
    _checkers, _declare, floor, _manifest = warpline
    cell = _cell(CARRY_CELL)
    found = carry_work.carve(carry_work.call_of(cell))
    work = carry_plan_work.work({}, cell)
    searcher, writer = work["classes"]
    assert (searcher["name"], searcher["count"], writer["name"]) == ("searcher", 1, "writer") and work["ctas_per_sm"] == 1
    assert writer["count"] == 128 and "phases" not in work and "overlap" not in work
    assert [p["phase"] for p in searcher["phases"]] == [
        f"phase.{n}" for n in ("cell", "keys", "chunks", "entries", "boxes", "least")]
    assert {p["role"] for p in searcher["phases"]} == {"search"} and {p["role"] for p in writer["phases"]} == {"writers"}
    count = writer["count"]
    phases = {p["phase"]: p["work"] for p in writer["phases"]}
    assert list(phases) == ["phase.stage", "phase.write", "phase.wait"]
    stage, write = phases["phase.stage"], phases["phase.write"]
    rows = 2 * 2048 * 256 * 4
    ranges = 256 // found["read_tile"][1] + 256 // found["fold_tile"][0]
    assert count * (stage["hbm"]["read"] + write["hbm"]["read"]) == pytest.approx(rows)
    assert count * write["hbm"]["write"] == pytest.approx(ranges * 2048 * 4)
    assert count * (stage["shared"]["write"] + write["shared"]["write"]) == pytest.approx(rows)
    assert count * write["shared"]["read"] == pytest.approx(rows)
    entries = next(p["work"] for p in searcher["phases"] if p["phase"] == "phase.entries")
    assert entries["shared"]["write"] == found["search"]["entries"] * carry_plan_work.ENTRY * 8
    assert set(writer["serial"]) == {"writers/phase.write", "writers/phase.wait"}
    result = floor.floor(floor.load_work(work), hardware.rates_of("h100-80gb-hbm3"), cell, CLOCK_GHZ)
    assert result.ns > 0 and result.schedule.ctas == 1 + count


def test_the_prefills_work_is_the_carry_then_the_intra_as_two_classes_of_their_own_launches_work(warpline):
    """The composed call's two launches that run together are one launch of two CTA classes in launch order, one CTA an
    SM: the carry's 128 boxes, then the intra's pairs (a window's 16 row tiles two a CTA, over the call's 64 windows);
    each class's CTA a share of its own work function's launch, so every amount over a class's CTAs is that launch's
    total, and the classes keep each launch's phases, overlap sets and serial reasons. It loads as warpline's; its floor
    is owed with the intra's (the card holds no row of its integer step)."""
    _checkers, _declare, floor, _manifest = warpline
    cell = _cell(CARRY_CELL)
    work = prefill_work.work({}, cell)
    carry, intra = work["classes"]
    assert (carry["name"], intra["name"], work["ctas_per_sm"]) == ("carry", "intra", 1) and "kernel" not in work
    assert carry["count"] == 256 * 256 // 512 and intra["count"] == 1024 // 64 // 2 * CARRY_WINDOWS
    assert prefill_work.ctas(cell) == (carry["count"], intra["count"])
    #: the call is stateless (`fsla.prefill` as the op runs it): its carry is the stateless form's
    for klass, launch in ((carry, carry_work.work({}, {**cell, "state": "none"})), (intra, intra_work.work({}, cell))):
        assert [(p["role"], p["phase"]) for p in klass["phases"]] == [(p["role"], p["phase"]) for p in launch["phases"]]
        assert klass.get("overlap") == launch["overlap"] and klass.get("serial", {}) == launch["serial"]
        for mine, theirs in zip(klass["phases"], launch["phases"]):
            for kind, value in theirs["work"].items():
                if isinstance(value, dict):
                    assert {k: v * klass["count"] for k, v in mine["work"][kind].items()} == pytest.approx(value)
                else:
                    assert [it.get("bytes", it.get("count")) * klass["count"] for it in mine["work"][kind]] == pytest.approx(
                        [it.get("bytes", it.get("count")) for it in value])
    floor.load_work(work)


def test_the_prefills_readout_is_its_launch_after_the_classed_one_and_its_floor_is_hbms(warpline, hardware):
    """The call's launches after its planning launch are the carry and the intra's classed launch, then the readout's own:
    every read head's token streams `num` at the stored width, `den` and a read scale a level in and `y` in bf16 out, once
    from HBM, so its floor is HBM's."""
    _checkers, _declare, floor, _manifest = warpline
    cell = _cell(CARRY_CELL)
    composed, readout = prefill_work.launches({}, cell)
    assert composed == prefill_work.work({}, cell) and readout == readout_work.work({}, cell)
    heads = cell["B"] * cell["tokens"] * cell["H"] * cell["group"]
    stored = -(-cell["dv"] // 32) * 32
    (phase,) = readout["phases"]
    levels = len(cell["routing"]["topology"])
    assert phase["work"] == {"hbm": {"read": heads * (stored + 1 + levels) * 4, "write": heads * stored * 2}}
    result = floor.floor(floor.load_work(readout), hardware.rates_of("h100-80gb-hbm3"), cell, CLOCK_GHZ)
    assert result.ns > 0


def test_the_planning_launchs_issue_is_its_budgets_lines_times_their_trips():
    """Each phase's instructions are its components' budget lines (tools/budgets/carry_plan.json, the arm of the cell's levels)
    times their trips: a writer's item 16 warps, its runs of four digits where a range is four digits of a 16-digit share."""
    cell = _cell(CARRY_CELL)
    found = carry_work.carve(carry_work.call_of(cell))
    lines = json.loads(carry_plan_work.BUDGET.read_text())["arms"]["2"]
    trips = carry_plan_work.search_trips(found["search"])
    assert trips["keys"] == -(-2 * found["search"]["codes"] // 32) and trips["grow"] == found["search"]["grows"]
    assert carry_plan_work.or_trips(256, 4) == {"or_item": 16 * 4, "or_run": 16 * 4}
    assert carry_plan_work.or_trips(256, 2) == {"or_narrow": 16 * 4}
    assert carry_plan_work.or_trips(256, 64) == {"or_item": 16, "or_run": 16 * 4, "combine": 4}
    work = carry_plan_work.work({}, cell)
    boxes = next(p["work"]["issue"] for p in work["classes"][0]["phases"] if p["phase"] == "phase.boxes")
    assert trips["grow_slot"] == trips["grow"] * -(-found["search"]["most_nodes"] // 32)
    assert sum(boxes.values()) == sum(sum(lines[n].values()) * trips[n] for n in ("box", "grow", "grow_slot"))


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


LABEL = "@fsla//measure/floors:decode_step.perf_run"


def test_a_gate_reads_its_kernels_launch_of_the_newest_ok_sample(tmp_path):
    files = _store(tmp_path, LABEL, "20261201T000000Z-1-aa", ["carry_cta_kernel", "carry_plan_kernel"])
    files += _store(tmp_path, LABEL, "20261202T000000Z-2-bb", ["carry_cta_kernel", "carry_kernel",
                                                              "carry_plan_kernel", "carry_plan_kernel"])
    files += _store(tmp_path, LABEL, "20261203T000000Z-3-cc", ["carry_plan_kernel"], ok=False)
    done, (stamped, profiled) = _stored_runs(tmp_path, files, "--kernel", "carry_plan_kernel", "--ordinal", "1")
    assert done.returncode == 0, done.stderr
    assert "20261202T000000Z-2-bb" in done.stdout
    newest = tmp_path / "records" / "fsla/measure/floors/decode_step.perf_run" / "20261202T000000Z-2-bb"
    assert stamped.read_text() == (newest / "stamped" / "launch3.run.manifest.json").read_text()
    assert profiled.read_text() == (newest / "profiled" / "launch3.run.manifest.json").read_text()


def test_a_record_the_data_does_not_hold_or_a_kernel_its_arm_does_not_launch_is_refused(tmp_path):
    done, _ = _stored_runs(tmp_path, [], "--kernel", "carry_plan_kernel")
    assert done.returncode and "holds no sample of " + LABEL in done.stderr
    files = _store(tmp_path, LABEL, "20261201T000000Z-1-aa", ["carry_cta_kernel"])
    done, _ = _stored_runs(tmp_path, files, "--kernel", "carry_plan_kernel")
    assert done.returncode and "0 launch(es) of carry_plan_kernel" in done.stderr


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
    """The bound's counters are priced at `floor.bzl`'s `CLOCK_GHZ`, the run's collected metrics at
    `perf_run.FLOOR_CLOCK_GHZ`: one clock."""
    assert f'CLOCK_GHZ = "{CLOCK_GHZ}"' in MACROS.read_text()
