# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""KERNEL_STANDARDS #stepped's mechanism (tools/lab.py's `untraced`): an experiment of a COMPOSED kernel -- one that
compiles a library header whose kernel has a budget file, or that defines more than one role -- records nothing without a
traced row; a traced one records, and a kernel of one role and no budget is not held to it. And #stepped-component's
(`unmanifested`): an experiment that compiles a kernel's own header (outside `common/`) is that component's PART HARNESS,
which records nothing without its build's static manifest holding a kernel; an experiment of `common/` primitives alone is
no part harness. Both read the library through the lab's own headers too. A FIXTURE: a synthetic library, lab header and
budget tree, no device."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import dev_config  # noqa: E402
import lab  # noqa: E402

needs_checker = pytest.mark.skipif(dev_config.warpline_python() is None,
                                   reason="warpline's checker is handed in by the graph (bazel test //tests:lab)")


@pytest.fixture
def tree(tmp_path, monkeypatch):
    library, budgets, headers = tmp_path / "src", tmp_path / "budgets", tmp_path / "lab"
    (library / "k").mkdir(parents=True)
    (library / "common" / "atoms").mkdir(parents=True)
    budgets.mkdir()
    headers.mkdir()
    (library / "k" / "budgeted.cuh").write_text("__device__ void body() {}\n")
    (budgets / "budgeted.json").write_text("{}\n")
    (library / "k" / "roles.cuh").write_text("__device__ void load_role() {}\n__device__ void math_role() {}\n")
    (library / "k" / "plain.cuh").write_text("__device__ void load_role() {}\n")
    (library / "common" / "atoms" / "warp.cuh").write_text("__device__ void shuffle() {}\n")
    (headers / "lab.cuh").write_text('#include "common/atoms/warp.cuh"\n')
    (headers / "k_stamps.cuh").write_text('#include "lab.cuh"\n#include "k/roles.cuh"\n')
    monkeypatch.setattr(lab, "LIBRARY", library)
    monkeypatch.setattr(lab, "BUDGETS", budgets)
    monkeypatch.setattr(lab, "LAB_HEADERS", headers)
    return tmp_path


TRACED = {"_traces": [{"lab": "trace", "variant": "a row, every warp's phases stamped", "record": {}}]}


@pytest.mark.parametrize("header", ["k/budgeted.cuh", "k/roles.cuh"])
def test_an_untraced_composed_row_is_refused(tree, header):
    why = lab.untraced("x", f'#include "lab.cuh"\n#include "{header}"\n', {})
    assert why and header in why[0]


@pytest.mark.parametrize("header", ["k/budgeted.cuh", "k/roles.cuh"])
def test_a_traced_composed_row_records(tree, header):
    assert lab.untraced("x", f'#include "{header}"\n', TRACED) == []


def test_a_kernel_of_one_role_and_no_budget_is_not_composed(tree):
    assert lab.untraced("x", '#include "k/plain.cuh"\n#include "lab.cuh"\n', {}) == []


def test_a_composed_kernel_compiled_through_a_lab_header_is_held_too(tree):
    """`carry_fold` compiles the carry's CTA through `carry_harness.cuh`: the lab's header is followed into the library's."""
    why = lab.untraced("x", '#include "k_stamps.cuh"\n', {})
    assert why == ["k/roles.cuh (its roles)"]
    assert lab.untraced("x", '#include "k_stamps.cuh"\n', TRACED) == []


#: a static manifest of one kernel, in warpline's `warpline-manifest/1` (the form `checked.manifest_text` writes)
KERNEL_PLACE = {"place": "k()", "kernel": True, "name": "_Z1kv", "rules": {},
                "figures": {"kernel": {"instructions": 4, "registers": 12}, "loops_keyed_by": "nesting path", "loops": {}}}


def manifest(*places) -> str:
    return json.dumps({"format": "warpline-manifest/1", "notices": 0, "said": [], "places": list(places)}) + "\n"


@needs_checker
@pytest.mark.parametrize("source", ['#include "k/plain.cuh"\n', '#include "k_stamps.cuh"\n'])
def test_a_part_harness_with_no_static_manifest_is_refused(tree, source):
    why = lab.unmanifested("x", source, [])
    assert why[-1] == "no static manifest of its build handed in"
    assert any("is its component's part harness" in w for w in why[:-1])


@needs_checker
def test_a_part_harness_whose_manifests_hold_no_kernel_or_are_not_warplines_is_refused(tree):
    source = '#include "k/plain.cuh"\n'
    assert lab.unmanifested("x", source, [manifest()])[-1] == "its static manifests hold none of its kernels"
    assert lab.unmanifested("x", source, ['{"format": "something else"}'])[-1].startswith(
        "a static manifest warpline does not read")


@needs_checker
def test_a_part_harness_whose_manifest_holds_its_kernel_records(tree):
    assert lab.unmanifested("x", '#include "k/plain.cuh"\n', [manifest(KERNEL_PLACE)]) == []
    assert lab.unmanifested("x", '#include "k_stamps.cuh"\n', [manifest(), manifest(KERNEL_PLACE)]) == []


def test_an_experiment_of_common_primitives_alone_is_no_part_harness(tree):
    assert lab.components('#include "lab.cuh"\n#include "common/atoms/warp.cuh"\n') == []
    assert lab.unmanifested("x", '#include "lab.cuh"\n', []) == []
    assert lab.components('#include "k_stamps.cuh"\n') == ["k/roles.cuh"]


@needs_checker
def test_the_static_manifest_a_units_check_writes_is_warplines(tmp_path, monkeypatch):
    """`checker_verdict` returns the manifest it judged as its file's text, which `unmanifested` reads: a build of no kernel holds
    none, so a part harness of it is refused."""
    built = lab.Built(tmp_path, "x", "sm_90a")
    built.binary.write_text("")
    lab.notices(built).write_text("\n")
    built.part("units").write_text("1\n")
    monkeypatch.setattr(lab, "model_of", lambda b: [])
    monkeypatch.setattr(lab, "experiments", lambda: {})
    failures, stepped, found = lab.checker_verdict(built, [], set())
    assert failures == [] and stepped == []
    assert json.loads(found)["format"] == "warpline-manifest/1"
    (tmp_path / "src" / "k").mkdir(parents=True)
    (tmp_path / "src" / "k" / "plain.cuh").write_text("\n")
    monkeypatch.setattr(lab, "LIBRARY", tmp_path / "src")
    assert lab.unmanifested("x", '#include "k/plain.cuh"\n', [found])[-1] == "its static manifests hold none of its kernels"
