# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""THE PREFILL FAMILIES' MATCHERS OVER THE CONTRACT (`csrc/fsla/src/common/plan/prefill_arms.h`, `arms_gen.cpp --family`,
docs/specs/interface/descriptors.md): the planning launch's, the carry's, the intra's and the readout's arms are what
their matchers reach over the prefill's descriptors, and each family's `arms.bzl` commits exactly those rows
(`bazel/arm_rows.py`, held by `//csrc/fsla:<family>_arms`): a descriptor no arm covers fails the generator, and an arm
added or missing in the committed rows fails the check naming it."""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "bazel"))
sys.path.insert(0, str(ROOT / "tools"))

import arm_rows  # noqa: E402
import committed_file  # noqa: E402

from hardware import registry  # noqa: E402

TOOL = ROOT / "csrc" / "fsla" / "arms_gen"

#: every arm the prefill's descriptors reach, a family each, in canonical order
REACHED = {
    "carry_plan": [[levels] for levels in (1, 2, 3, 4)],
    "carry": [[levels, share, 1024, state] for levels in (1, 2, 3, 4) for share in (32, 64) for state in (0, 1)],
    "intra": [[channels, 1024] for channels in (32, 64, 96, 128)],
    "readout": [[levels] for levels in (1, 2, 3, 4)],
}


def _run(contexts: str, tmp_path: Path, *args: str):
    path = tmp_path / "contexts.txt"
    path.write_text(contexts)
    out = tmp_path / "out"
    out.mkdir(exist_ok=True)
    return subprocess.run([str(TOOL), *args, "--contexts", str(path), "--out-dir", str(out)], capture_output=True,
                          text=True, timeout=120), out


def _contract_with(tmp_path: Path, part: str, **facts) -> str:
    """The prefill contract's text with the facts of its part `part` (`call_wide`) replaced."""
    root = tmp_path / "registry"
    shutil.copytree(registry.ROOT, root, ignore=shutil.ignore_patterns("__pycache__", "*.py", "BUILD.bazel"))
    (root / "parts" / "device" / "hopper_sm90a.json").write_text(json.dumps(registry.part("device/hopper_sm90a")))
    file = root / "kernels" / "prefill" / "parts" / f"{part}.json"
    data = json.loads(file.read_text())
    for fact, value in facts.items():
        data["facts"][fact]["value"] = value
    file.write_text(json.dumps(data))
    return registry.contexts_text("prefill", registry.contexts("prefill", root))


@pytest.mark.parametrize("family", sorted(REACHED))
def test_each_familys_matcher_over_the_prefill_contract_reaches_its_arms_and_the_graph_holds_them(family, tmp_path):
    run, out = _run(registry.contexts_text("prefill", registry.contexts("prefill")), tmp_path, "--family", family,
                    "--sample", "64", "--seed", "7")
    assert run.returncode == 0, run.stderr
    assert json.loads((out / f"{family}_arm_rows.json").read_text())["arms"] == REACHED[family]
    graph = json.loads((ROOT / "csrc" / "fsla" / f"{family}_plan" / f"{family}_arm_rows.json").read_text())
    assert graph["family"] == family and graph["arms"] == REACHED[family]


def test_the_carry_reaches_the_share_of_32_only_from_a_value_width_up_to_32():
    record = (ROOT / "csrc" / "fsla" / "carry_plan" / "carry_selection_record.txt").read_text().splitlines()[1:]
    shares = {}  # (descriptor, d_v) -> the shares its context reaches: one context a listed width
    for line in record:
        context = line.split("\t")[0]
        descriptor, _, d_v = context.partition(" d_v=")  # the one width of the base part (64) is no alternative
        d_v = d_v or "64"
        shares[(descriptor, int(d_v))] = {int(share) for share in re.findall(r"share=(\d+)", line)}
    assert len(shares) == 64
    for (descriptor, d_v), reached in shares.items():
        assert reached == ({32} if d_v <= 32 else {64}), (descriptor, d_v, reached)
        side = "narrow_" if d_v < 64 else "" if d_v == 64 else "wide_"
        assert descriptor.startswith(f"hopper_prefill_{side}d")


def test_a_descriptor_past_the_widest_stored_width_fails_the_carrys_generator_naming_a_point(tmp_path):
    run, out = _run(_contract_with(tmp_path, "call_wide", d_v={"lo": 65, "hi": 200}), tmp_path, "--family", "carry")
    assert run.returncode == 1
    assert "context 'hopper_prefill_wide_d" in run.stderr and "the point" in run.stderr and "d_v=129" in run.stderr
    assert "prefill_arms.h" in run.stderr and "to NONE" in run.stderr
    assert not list(out.iterdir()), "a refused contract writes no arm list"


def test_a_family_reads_its_own_kernels_contexts_and_the_prefill_names_no_family_of_its_own(tmp_path):
    prefill = registry.contexts_text("prefill", registry.contexts("prefill"))
    run, _ = _run(registry.contexts_text("decode", registry.contexts("decode")), tmp_path, "--family", "carry")
    assert run.returncode == 1 and "the family carry reads no decode contract" in run.stderr
    run, _ = _run(prefill, tmp_path)
    assert run.returncode == 1 and "no family 'prefill'" in run.stderr


def test_the_committed_rows_are_the_generators_and_an_arm_missing_or_added_is_named(tmp_path):
    key, arms = ["levels", "share", "window", "state"], REACHED["carry"]
    text = f"HEAD = 1\n{arm_rows.BEGIN}\nstale\n{arm_rows.END}\nTAIL = 2\n"
    written = arm_rows.render(text, "carry", key, arms, "//csrc/fsla:carry_arms_update")
    assert written.startswith("HEAD = 1\n") and written.endswith("\nTAIL = 2\n") and "stale" not in written
    assert "    [2, 32, 1024, 1],  # levels=2, share=32, window=1024, state=1" in written
    assert 'CARRY_DOMAINS = {"levels": [1, 2, 3, 4], "share": [32, 64], "window": [1024], "state": [0, 1]}' in written
    graph, committed = tmp_path / "graph.bzl", tmp_path / "arms.bzl"
    graph.write_text(written)
    committed.write_text(arm_rows.render(text, "carry", key, arms[:-1] + [[5, 64, 1024, 1]], "//csrc/fsla:carry_arms_update"))
    lines = committed_file.verdict(committed, graph, "//csrc/fsla:carry_arms_update")
    assert any(line.startswith("-") and "levels=5, share=64" in line for line in lines)
    assert any(line.startswith("+") and "levels=4, share=64, window=1024, state=1" in line for line in lines)
    with pytest.raises(SystemExit, match="no one generated block"):
        arm_rows.render("CARRY_ARMS = []\n", "carry", key, arms, "//csrc/fsla:carry_arms_update")


@pytest.mark.parametrize("family", sorted(REACHED))
def test_each_familys_arms_bzl_commits_the_rows_its_matcher_reaches(family):
    text = (ROOT / "csrc" / "fsla" / "src" / family / "arms.bzl").read_text()
    up = family.upper()
    for row in REACHED[family]:
        assert f"    [{', '.join(str(v) for v in row)}]," in text
    assert text.count(f"{up}_ARMS = [") == 1 and text.count("],  # ") == len(REACHED[family])
