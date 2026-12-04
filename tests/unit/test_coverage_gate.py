"""The coverage gate (`tools/lint/coverage.py`): a kernel no declaration names, and a pointer to nothing, are findings.

See docs/guides/tools/coverage.md.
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
    assert coverage.floor_test_exists("//measure/floors:wiring_floor")  # the gate's own test (measure/floors/BUILD.bazel)
    assert not coverage.floor_test_exists("//measure/floors:renamed_floor")
    assert not coverage.floor_test_exists("//measure/floors:wiring_bound")
    assert not coverage.floor_test_exists("//tests:wiring_floor")            # a floor gate outside the gates' package
    assert coverage._check("k", "floor", "//measure/floors:renamed_floor", "at", {}) != []
    assert coverage._check("k", "floor", "//measure/floors:wiring_floor", "at", {}) == []


def test_every_sanitizer_row_the_declaration_names_launches_a_real_test():
    rows = coverage.sanitizer_rows()
    for family in ("carry_call", "decode"):
        assert rows[family][1] and coverage.test_node_exists(rows[family][0]), family


def _declared(tmp_path, monkeypatch, kernel: str, **entries) -> None:
    """The tree's declaration with `kernel`'s entries changed, read from a copy in place of the tree's."""
    import json

    blob = json.loads(coverage.DECLARATION.read_text())
    blob["kernels"][kernel] |= entries
    copy = tmp_path / "coverage.json"
    copy.write_text(json.dumps(blob))
    monkeypatch.setattr(coverage, "DECLARATION", copy)


def test_an_owed_obligation_is_backlog_and_not_a_finding(tmp_path, monkeypatch):
    assert not any("owes" in f for f in coverage.findings())
    _declared(tmp_path, monkeypatch, "sm_clock_kernel", budget={"owed": "a budget not yet read"})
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


def test_a_kernels_stamps_are_its_place_in_the_stamped_variants_clock_gate(tmp_path, monkeypatch):
    monkeypatch.setattr(coverage, "stamped_kernels", lambda path=coverage.CLOCK_GATE: ("decode_step_kernel",))
    assert coverage._check("decode_step_kernel", "stamps", "//:library_stamped", "at", {}) == []
    assert coverage._check("sm_clock_kernel", "stamps", "//:library_stamped", "at", {}) != []
    #: a listed kernel the declaration does not point at is refused, so is a stamped kernel the clock gate does not list
    monkeypatch.setattr(coverage, "stamped_kernels", lambda path=coverage.CLOCK_GATE: ("sm_clock_kernel",))
    assert any("`sm_clock_kernel` is a stamped kernel of the clock gate" in f for f in coverage.findings())
    monkeypatch.setattr(coverage, "stamped_kernels", lambda path=coverage.CLOCK_GATE: ())
    _declared(tmp_path, monkeypatch, "sm_clock_kernel", stamps="//:library_stamped")
    assert any("`sm_clock_kernel`'s stamps point at the stamped variant" in f for f in coverage.findings())


def test_the_clock_gates_stamped_kernels_are_the_declarations_stamped_kernels():
    import json

    declared = json.loads(coverage.DECLARATION.read_text())["kernels"]
    pointed = {name for name, entry in declared.items() if entry["stamps"] == coverage.STAMPED_VARIANT}
    assert pointed == set(coverage.stamped_kernels())


def test_a_runs_pointer_is_a_perf_cell_row_and_a_stored_pointer_its_records_label():
    assert coverage.perf_row_exists("decode_step") and not coverage.perf_row_exists("renamed")
    assert coverage._check("k", "runs", "//measure/floors:decode_step.perf_run", "at", {}) == []
    assert coverage._check("k", "runs", "//measure/floors:renamed.perf_run", "at", {}) != []
    assert coverage._check("k", "runs", "//measure/floors:decode_step", "at", {}) != []
    assert coverage._check("k", "stored", "@fsla//measure/floors:decode_step.perf_run", "at", {}) == []
    assert coverage._check("k", "stored", "//measure/floors:decode_step.perf_run", "at", {}) != []


def test_an_owed_obligation_whose_artifact_exists_is_stale_and_a_finding():
    """The producer's sanitizer row exists and launches a test: `owed` is refused; a family with no such row may owe it."""
    rows = {"sanitizer": coverage.sanitizer_rows()}
    stale = coverage._check("produce_kernel", "sanitizer", {"owed": "later"}, "at", rows, "produce")
    assert stale != [] and "the sanitizer row `produce` exists" in stale[0]
    #: tools/budgets/produce.json exists
    assert coverage._check("produce_kernel", "budget", {"owed": "later"}, "at", {}, "produce") != []
    assert coverage._check("intra_kernel", "budget", {"owed": "later"}, "at", {}, "intra") == []
    #: test_carry_plan.py exists
    assert coverage._check("carry_plan_kernel", "unit", {"owed": "later"}, "at", {}, "carry_plan") != []
    assert coverage._check("sm_clock_kernel", "unit", {"owed": "later"}, "at", {}, "common") == []


def test_the_unit_integration_layout_and_first_run_pointers_are_of_their_kind():
    here = "tests/unit/test_coverage_gate.py"
    assert coverage._check("k", "unit", here, "at", {}) == []
    assert coverage._check("k", "unit", "tests/oracle/test_masks.py", "at", {}) != []          # an oracle test is no unit test
    assert coverage._check("k", "integration", here, "at", {}) != []  # a unit test is no integration test
    assert coverage._check("k", "integration", "tests/integration/test_layer.py", "at", {}) == []
    assert coverage._check("k", "integration", "tests/integration/test_gone.py", "at", {}) != []
    round_trip = ("tests/unit/test_state_page_layout.py::"
                  "test_the_codec_places_each_field_where_the_accessor_says_and_round_trips")
    assert coverage._check("k", "layout", round_trip, "at", {}) == []
    assert coverage._check("k", "layout", here, "at", {}) != []                               # a file, not a round-trip test
    assert coverage._check("k", "first_run", "//tests:oracle", "at", {}) == []
    assert coverage._check("k", "first_run", "//tests:no_such_tier", "at", {}) != []
    assert coverage._check("k", "first_run", "tests/oracle", "at", {}) != []
    assert coverage._check("k", "layout", {"owed": "no test"}, "at", {}) == []
