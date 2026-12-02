# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""THE CARRY'S BUDGET FROM ITS SASS (tools/budget_sass.py, tools/budgets/carry.json, docs/guides/budgets.md): every component
the tool books to is a function the carry's sources define, and the budget file names the tool's components and books each
arm's instructions to them alone (a helper no component owns, `~name`, is a function to name a component or inline). No GPU:
the sources and the file are read; the file's numbers are the tool's run on a built library."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))

import budget_sass  # noqa: E402
import region_ledger  # noqa: E402

BUDGET = json.loads((ROOT / "tools" / "budgets" / "carry.json").read_text())


def test_each_component_is_a_function_the_carry_sources_define():
    defined = set()
    for source in sorted(budget_sass.CARRY_SOURCES.glob("*.cuh")):
        defined |= {name.split("::")[-1] for _, name in region_ledger.function_map(source.read_text().splitlines())}
    assert {fn for fn in budget_sass.COMPONENTS.values() if fn not in defined} == set()
    assert budget_sass.GLUE in defined


def test_the_budget_names_the_tools_components_and_books_every_arm_to_them_alone():
    assert BUDGET["components"] == dict(sorted(budget_sass.COMPONENTS.items())) | {"glue": budget_sass.GLUE}
    assert set(BUDGET["trips"]) == set(budget_sass.COMPONENTS) | {"glue"}
    lines = set(budget_sass.COMPONENTS.values()) | {"glue"}
    for arm, by in BUDGET["arms"].items():
        assert re.fullmatch(r"[1-4]/\d+/\d+/[01]", arm), arm
        assert set(by) <= lines, (arm, sorted(set(by) - lines))
