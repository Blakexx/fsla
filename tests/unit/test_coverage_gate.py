"""The coverage gate (`tools/lint/coverage.py`): a kernel no declaration names, and a pointer to nothing, are findings.

See docs/internals/tools/coverage.md.
"""
from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "tools" / "lint"))

import coverage  # noqa: E402
import kernels  # noqa: E402


def test_an_undeclared_kernel_is_a_finding(monkeypatch):
    real = kernels.kernels()
    ghost = replace(real[0], name="ghost_kernel")
    monkeypatch.setattr(kernels, "kernels", lambda src=kernels.SRC: [*real, ghost])
    assert any("`ghost_kernel`" in f and "is not declared" in f for f in coverage.findings())


def test_a_test_node_that_is_gone_does_not_resolve():
    here = "tests/unit/test_coverage_gate.py"
    assert coverage.test_node_exists(f"{here}::test_a_test_node_that_is_gone_does_not_resolve[param]")
    assert not coverage.test_node_exists(f"{here}::test_that_was_renamed")
    assert not coverage.test_node_exists("tests/unit/no_such_file.py")


def test_a_floor_pointer_is_a_kernel_floor_test():
    assert coverage.floor_test_exists("//measure/floors:wiring_floor")          # the gate's own test (measure/floors/BUILD.bazel)
    assert not coverage.floor_test_exists("//measure/floors:renamed_floor")
    assert not coverage.floor_test_exists("//measure/floors:wiring_bound")
    assert not coverage.floor_test_exists("//tests:wiring_floor")            # a floor gate outside the gates' package
    assert coverage._check("k", "floor", "//measure/floors:renamed_floor", "at", {}) != []
    assert coverage._check("k", "floor", "//measure/floors:wiring_floor", "at", {}) == []


def test_every_sanitizer_row_the_declaration_names_launches_a_real_test():
    rows = coverage.sanitizer_rows()
    assert "decode" not in rows, "the decode step's row returns with a test that launches its kernel"
    assert rows["entmax"][1] and coverage.test_node_exists(rows["entmax"][0])


def test_an_owed_obligation_is_backlog_and_not_a_finding():
    assert not any("owes" in f for f in coverage.findings())
    assert any("budget" in line for line in coverage.owed())


def test_the_static_manifest_and_the_stamps_are_never_owed():
    """A kernel lands with its static manifest and its stamps: an `owed` entry of either is a finding, an exemption is not."""
    for obligation in coverage.NEVER_OWED:
        assert coverage._check("k", obligation, {"owed": "later"}, "at", {}) != []
        assert coverage._check("k", obligation, {"exempt": "a stamp kernel"}, "at", {}) == []
    assert coverage._check("k", "runs", {"owed": "one H100 hold"}, "at", {}) == []
    assert coverage._check("k", "manifest", "//:static_manifest", "at", {}) == []
    assert coverage._check("k", "manifest", "//:library", "at", {}) != []


def test_a_kernels_stamps_are_its_edges_its_bind_and_its_place_in_the_clock_gate(monkeypatch):
    source = {k.name: k for k in kernels.kernels()}
    rows = {"source": source}
    assert coverage._check("decode_step_kernel", "stamps", "//:library_stamped", "at", rows) == []
    #: the clock instrument stamps nothing: no edge, no bind, no place in the gate's list
    found = coverage.stamps_found(source["sm_clock_kernel"])
    assert len(found) == 4 and any("STAMPED_KERNELS" in f for f in found)
    #: a stamped kernel the clock gate does not list is refused, so is a listed kernel the declaration does not point at
    monkeypatch.setattr(coverage, "stamped_kernels", lambda path=coverage.CLOCK_GATE: ("decode_step_kernel",))
    assert any("STAMPED_KERNELS" in f for f in coverage.stamps_found(source["carry_plan_kernel"]))
    assert any("`carry_plan_kernel`'s stamps are not whole" in f for f in coverage.findings())
    monkeypatch.setattr(coverage, "stamped_kernels", lambda path=coverage.CLOCK_GATE: ("decode_step_kernel", "sm_clock_kernel"))
    assert any("`sm_clock_kernel` is a stamped kernel of the clock gate" in f for f in coverage.findings())


def test_the_clock_gates_stamped_kernels_are_the_declarations_stamped_kernels():
    import json

    declared = json.loads(coverage.DECLARATION.read_text())["kernels"]
    pointed = {name for name, entry in declared.items() if entry["stamps"] == coverage.STAMPED_VARIANT}
    assert pointed == set(coverage.stamped_kernels())


def test_a_runs_pointer_is_a_perf_cell_row_and_a_stored_pointer_its_records_label():
    assert coverage.perf_row_exists("entmax_solve") and not coverage.perf_row_exists("renamed")
    assert coverage._check("k", "runs", "//measure/floors:entmax_solve.perf_run", "at", {}) == []
    assert coverage._check("k", "runs", "//measure/floors:renamed.perf_run", "at", {}) != []
    assert coverage._check("k", "runs", "//measure/floors:entmax_solve", "at", {}) != []
    assert coverage._check("k", "stored", "@fsla//measure/floors:entmax_solve.perf_run", "at", {}) == []
    assert coverage._check("k", "stored", "//measure/floors:entmax_solve.perf_run", "at", {}) != []
