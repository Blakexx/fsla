# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""THE PRODUCER'S MATCHER OVER ITS TWO PROFILES (`csrc/fsla/src/common/plan/produce_arms.h`, `arms_gen.cpp --family produce`,
docs/specs/interface/descriptors.md): its arms are what the matcher reaches over its forward profile's descriptors
(`hardware/kernels/produce`, `lo` 0) and its backward profile's (`hardware/kernels/produce_backward`, `lo` 1, the training
forward that writes the lo plane), one family over two registries, and its `arms.bzl` commits exactly those rows."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from hardware import registry  # noqa: E402

TOOL = ROOT / "csrc" / "fsla" / "arms_gen"


def _run(tmp_path: Path, *kernels: str):
    args = []
    for kernel in kernels:
        path = tmp_path / f"{kernel}.txt"
        path.write_text(registry.contexts_text(kernel, registry.contexts(kernel)))
        args += ["--contexts", str(path)]
    out = tmp_path / "out"
    out.mkdir(exist_ok=True)
    return subprocess.run([str(TOOL), "--family", "produce", *args, "--out-dir", str(out)], capture_output=True, text=True,
                          timeout=120), out


def test_the_two_profiles_reach_the_producers_two_arms_and_the_graph_holds_them(tmp_path):
    run, out = _run(tmp_path, "produce", "produce_backward")
    assert run.returncode == 0, run.stderr
    assert json.loads((out / "produce_arm_rows.json").read_text())["arms"] == [[0], [1]]
    record = (out / "produce_selection_record.txt").read_text().splitlines()[1:]
    assert all(line.endswith("-> 0(lo=0)") for line in record if line.startswith("hopper_produce_d"))
    assert all(line.endswith("-> 1(lo=1)") for line in record if line.startswith("hopper_produce_backward_d"))
    graph = json.loads((ROOT / "csrc" / "fsla" / "produce_plan" / "produce_arm_rows.json").read_text())
    assert graph == {"family": "produce", "key": ["lo"], "arms": [[0], [1]]}
    text = (ROOT / "csrc" / "fsla" / "src" / "produce" / "arms.bzl").read_text()
    assert "    [0],  # lo=0" in text and "    [1],  # lo=1" in text


def test_the_family_reads_each_of_its_profiles_once_and_no_other_kernels(tmp_path):
    run, _ = _run(tmp_path, "produce")
    assert run.returncode == 1 and "reads 2 kernels' contexts, a file each; 1 given" in run.stderr
    run, _ = _run(tmp_path, "produce", "decode")
    assert run.returncode == 1 and "the family produce reads no decode contract" in run.stderr
