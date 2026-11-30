# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""The lab's row writes what it measured as a SAMPLE DIRECTORY (docs/internals/tools/lab.md#rows), which fsla-devtools' store
step stores: a sample of the record its question keys (measure/data.py's `lab_semantics`) at the run target's label, its
body the output and its traced rows and profiled launches the sample's parts, its provenance the stamp the targets hand, its
run the measuring action's; and the one reader (`lab_record`) returns the newest stored sample, `--sample` an unstored one.
A target's command line becomes the driver's, a command that reads a build is refused where none was handed, and a
measurement typed as a command is refused naming its row. A FIXTURE: a synthetic body and stamp, no device -- what a card's
run proves is the measurement."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT))
import lab  # noqa: E402
from fsla_devtools.results import (  # noqa: E402
    Store,
    key,
    store_step,  # noqa: E402
)

from measure.data import lab_record, lab_semantics  # noqa: E402

STAMP = {"checkout": "fsla", "branch": "master", "git_sha": "a" * 40, "diff_sha256": None}


class Config:
    """The dev config's scratch space, under the test's directory."""

    def __init__(self, root: Path):
        self.root = root

    def scratch(self, name: str) -> Path:
        return self.root / "scratch" / name


@pytest.fixture
def handed(tmp_path, monkeypatch):
    (tmp_path / "stamp.json").write_text(json.dumps(STAMP))
    monkeypatch.setattr(lab, "_dev_config", lambda: Config(tmp_path))
    monkeypatch.setattr(lab, "HANDED", {"built": tmp_path / "built", "stamp": tmp_path / "stamp.json",
                                        "label": "@fsla//measure/lab:device_probe.run"})
    return tmp_path


def body(median: float) -> dict:
    return {"experiment": "device_probe", "arch": "sm_90a", "device": "NVIDIA H100 80GB HBM3", "git": lab.stamped_git(),
            "results": [{"name": "an add", "unit": "cycles", "median": median}], "checks": []}


def stored(handed: Path, name: str, run: str, body_: dict, **kw) -> str:
    """The row's sample directory written (`write_row`) and stored by the store step into the test's data; its citation."""
    out = handed / "samples" / run
    cited = lab.write_row(out, "device_probe", "sm_90a", body_, run=run, **kw)
    assert store_step.store(out, handed / "data" / "records", run)["stored"]
    return cited


def test_a_run_is_stored_as_a_sample_and_read_back_as_the_newest(handed):
    data = handed / "data"
    provenance = {"checkouts": {"fsla": lab.workspace_stamp()}, "binary": "b" * 64}
    traces = ['{"format":"warpline/0"}\n', '{"format":"warpline/0","row":1}\n']
    cited = stored(handed, "device_probe", "20261129T000000Z-a", body(4.0), kind="run", provenance=provenance, traces=traces)
    first = lab_record("device_probe", "sm_90a", data=data)
    assert cited == first.cited and cited.startswith("data:records/fsla/measure/lab/device_probe.run/")
    assert cited.endswith(f"{first.sample['run']}/output.json") and first.sample["run"] == "20261129T000000Z-a"
    assert first.body()["results"][0]["median"] == 4.0 and first.body()["git"] == {"sha": "a" * 40, "dirty": False}
    assert (first.part("trace") / "row1.json").read_text() == traces[1]
    assert first.sample["provenance"]["checkouts"]["fsla"] == STAMP and first.sample["provenance"]["run"]
    stored(handed, "device_probe", "20261129T000001Z-b", body(5.0), kind="run", provenance=provenance)
    newest = lab_record("device_probe", "sm_90a", data=data)
    assert newest.sample["run"] > first.sample["run"] and newest.body()["results"][0]["median"] == 5.0


def test_a_grid_a_variant_and_a_kind_are_records_of_their_own(handed):
    data = handed / "data"
    for i, (kind, blocks) in enumerate((("run", 1), ("counters", 0))):
        stored(handed, "device_probe", f"20261129T00000{i}Z-a", body(float(blocks)), kind=kind, blocks=blocks, provenance={})
    assert lab_record("device_probe", "sm_90a", blocks=1, data=data).body()["results"][0]["median"] == 1.0
    counters = Store("@fsla//measure/lab:device_probe.run", data / "records").samples(
        key(lab_semantics("device_probe", "sm_90a", kind="counters")))
    assert len(counters) == 1
    with pytest.raises(SystemExit, match="no lab record"):
        lab_record("device_probe", "sm_90a", data=data)
    with pytest.raises(SystemExit, match="no lab record"):
        lab_record("device_probe", "sm_90a", variant="unlocked", data=data)
    assert lab_semantics("device_probe", "sm_90a", blocks=1, variant="unlocked") == {
        "experiment": "device_probe", "arch": "sm_90a", "kind": "run", "blocks": 1, "variant": "unlocked"}
    with pytest.raises(ValueError, match="a lab record is of"):
        lab_semantics("device_probe", "sm_90a", kind="trace")


def test_an_unstored_sample_is_read_by_its_directory(handed):
    out = handed / "unstored"
    lab.write_row(out, "device_probe", "sm_90a", body(4.0), kind="run", run="20261129T000000Z-r1", provenance={}, traces=['{"t":0}\n'])
    found = lab.record_of("device_probe", {"sample": out})
    assert found.body()["results"][0]["median"] == 4.0 and (found.part("trace") / "row0.json").read_text() == '{"t":0}\n'


def test_the_run_targets_command_line_is_the_drivers(monkeypatch):
    monkeypatch.setattr(lab, "HANDED", {})
    handed = ["--built", "/b", "--stamp", "/s.json", "--label", "@fsla//measure/lab:device_probe.run", "device_probe"]
    assert lab.handed([*handed, "sass", "k", "--full"]) == ["sass", "device_probe", "k", "--full"]
    assert {"built": Path("/b"), "stamp": Path("/s.json"), "label": "@fsla//measure/lab:device_probe.run"} == lab.HANDED
    assert lab.handed([*handed, "timed", "--out", "o"]) == ["timed", "device_probe", "--out", "o"]
    assert lab.handed(["trace", "device_probe"]) == ["trace", "device_probe"]
    with pytest.raises(SystemExit, match="runs `trace`"):
        lab.handed([*handed, "trace"])


def test_a_measurement_typed_as_a_command_is_refused_naming_its_row(monkeypatch):
    monkeypatch.setattr(lab, "HANDED", {})
    handed = ["--built", "/b", "--stamp", "/s.json", "--label", "@fsla//measure/lab:device_probe.run", "device_probe"]
    with pytest.raises(SystemExit, match=r"bazel build //measure/lab:device_probe.store"):
        lab.handed([*handed, "run"])
    with pytest.raises(SystemExit, match=r"bazel build //measure/lab:device_probe.counters.store"):
        lab.handed(["ncu", "device_probe", "--metric", "m"])


def test_a_command_that_reads_a_build_is_refused_without_one(monkeypatch):
    monkeypatch.setattr(lab, "HANDED", {})
    with pytest.raises(SystemExit, match=r"bazel run //measure/lab:device_probe.lab -- sass"):
        lab.build("device_probe", "sm_90a", "sass")
