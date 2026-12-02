"""The runtime units listed in `csrc/fsla/units.bzl` are the ones `tools/kernels.py` derives from the source: the hand
units under `src/common/` that define no kernel. A unit that gains a kernel, or a new runtime unit, is a list to
change, and this test is what says so."""
from __future__ import annotations

import ast
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))

import kernels  # noqa: E402


def _listed(name: str = "RUNTIME_UNITS") -> list[str]:
    for node in ast.parse((ROOT / "csrc" / "fsla" / "units.bzl").read_text()).body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", "") == name for t in node.targets):
            return ast.literal_eval(node.value)
    raise AssertionError(f"units.bzl lists no {name}")


def test_the_listed_runtime_units_are_the_derived_ones():
    derived = [p.relative_to(kernels.SRC.parent).as_posix() for p in kernels.runtime_units()]
    assert sorted(_listed()) == derived


def test_the_listed_hand_units_are_every_cu_of_the_source():
    """Each unit's SASS target (`//csrc/fsla:<unit>_sass`) is made from `HAND_UNITS`: a glob stops at a package."""
    on_disk = sorted(p.relative_to(kernels.SRC.parent).as_posix() for p in kernels.SRC.rglob("*.cu"))
    assert sorted(_listed("HAND_UNITS")) == on_disk
