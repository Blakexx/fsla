# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""The lab's device runs are warpline's (`warpline run`, docs/internals/tools/lab.md#warpline-run): an experiment that states
`traces` runs under `warpline run --stamps` and its traced rows are the records it wrote into the run, in the order of their
names; the profiled run's counters are read from each launch's run manifest (`perf_run.write_manifests`), a kernel's
first launch the standard counters and its executed opcodes the manifest's instances. A FIXTURE: a shell script stands in for
the experiment and a details page for the profiler's export -- no device, no profiler; the real runner and reader are the
pinned warpline's."""
import json
import os
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT))
import dev_config  # noqa: E402

if dev_config.warpline_python() is None:
    pytest.skip("warpline's library is handed in by the graph (bazel test //tests:lab)", allow_module_level=True)
import lab  # noqa: E402
import perf_run  # noqa: E402

KERNEL = "void lab_probe::tile<(int)2>(Params)"
OTHER = "void lab_probe::edge(Params)"
#: a metric of the standard set the details page reads `n/a`: one this card does not collect
UNCOLLECTED = lab.pipe_counters.metric_names()[0]


class Config:
    """The dev config's scratch space, under the test's directory, and the warpline the graph hands in."""

    def __init__(self, root: Path):
        self.root = root

    def scratch(self, name: str) -> Path:
        return self.root / "scratch" / name

    def warpline_python(self):
        return dev_config.warpline_python()


@pytest.fixture
def config(tmp_path, monkeypatch):
    monkeypatch.setattr(lab, "_dev_config", lambda: Config(tmp_path))
    return tmp_path


def record(variant: str) -> dict:
    """A native record of one warp's launch, its variant named."""
    return {"format": "warpline/0", "clock": {"unit": "cycles", "hz": None, "time_unit": "ns", "time_origin": "the test's"},
            "names": {"0": "launch.begin", "1": "launch.end"}, "lanes": [{"id": "cta0/warp0", "role": "fold", "group": "fold"}],
            "stamps": [["cta0/warp0", 0, 0], ["cta0/warp0", 1, 1000]], "dropped": {}, "facts": {"barriers": {}, "operations": {}},
            "ties": [["cta0/warp0", 0, 0], ["cta0/warp0", 1000, 600]], "variant": variant}


def experiment(path: Path, body: str) -> Path:
    path.write_text("#!/bin/sh\n" + body)
    path.chmod(0o755)
    return path


def test_a_traced_experiment_runs_under_the_runner_and_its_rows_are_the_records_it_wrote(config, tmp_path):
    rows = {name: tmp_path / f"{name}.json" for name in ("row000", "row001")}
    for name, path in rows.items():
        path.write_text(json.dumps(record(f"the carry, {name}")))
    binary = experiment(tmp_path / "x.sm_90a", "".join(f'cp {p} "$WARPLINE_RECORD_DIR/{n}.record.json"\n' for n, p in rows.items())
                        + "echo '{\"lab\": \"device\", \"name\": \"H100\", \"cc\": 90, \"sms\": 132}'\n"
                        + "echo '{\"lab\": \"result\", \"name\": \"the carry\", \"unit\": \"cycles\", \"samples\": [4, 5, 6]}'\n")
    device, results = lab.execute(binary, 3, [], 60, traces=True)
    assert [t["variant"] for t in device["_traces"]] == ["the carry, row000", "the carry, row001"]
    assert device["_traces"][1]["record"]["stamps"][1][2] == 1000
    assert results[0]["median"] == 5 and device["name"] == "H100"
    assert list((config / "scratch" / "lab" / "runs").iterdir()) == []            # the run's directory, read and removed


def test_a_traced_experiment_that_writes_no_record_is_refused(config, tmp_path, capsys):
    binary = experiment(tmp_path / "x.sm_90a", "echo 'launched'\n")
    with pytest.raises(SystemExit, match="x.sm_90a under `warpline run` exited 2"):
        lab.execute(binary, 1, [], 60, traces=True)
    assert "wrote no record" in capsys.readouterr().out


def test_a_killed_run_under_the_runner_is_killed_whole(config, tmp_path, capsys):
    marker = tmp_path / "survived"
    binary = experiment(tmp_path / "x.sm_90a", f"echo 'launched' >&2\nsleep 3\ntouch {marker}\n")
    with pytest.raises(SystemExit, match="x.sm_90a under `warpline run` was killed at 1 s"):
        lab.execute(binary, 1, [], 1, traces=True)
    time.sleep(3)
    assert not marker.exists()                                                   # the experiment died with the runner
    assert "launched" in capsys.readouterr().out


def details(path: Path) -> Path:
    """A profiled run's details page as the pinned warpline exports it for a counted row: three launches -- the kernel twice
    (two variants), another kernel once -- each with a count and the executed instructions by opcode; one metric this card
    does not collect. Metrics alone, no section: Nsight Compute prints no rule column (warpline's fixture
    `tests/checker/fixtures/exports/metrics_only/`, a 2026.4 export)."""
    head = '"ID","Kernel Name","Section Name","Metric Name","Metric Unit","Metric Value"'
    rows = []
    for rid, kernel, cycles, imad in (("0", KERNEL, 1000, 64), ("1", OTHER, 400, 8), ("2", KERNEL, 3000, 192)):
        rows += [f'"{rid}","{kernel}","Command line profiler metrics","sm__cycles_elapsed.max","cycle","{cycles}"',
                 f'"{rid}","{kernel}","Command line profiler metrics","{lab.PER_OPCODE}","","{imad + 1} (IMAD: {imad}; EXIT: 1)"',
                 f'"{rid}","{kernel}","Command line profiler metrics","{UNCOLLECTED}","inst","n/a"']
    path.write_text("\n".join([head, *rows]) + "\n")
    return path


@pytest.fixture
def profiled_run(config, tmp_path, monkeypatch):
    """`warpline_run` standing in for the profiled run: its directory holds the details page alone."""
    out = tmp_path / "run"
    out.mkdir()
    details(out / "details.csv")
    calls = []

    def run(instruments, binary, args, timeout):
        calls.append((instruments, args))
        return out, ""

    monkeypatch.setattr(lab, "warpline_run", run)
    monkeypatch.setattr(lab, "stated", lambda binary: [{"lab": "traces"}] if "traced" in binary.name else [])
    return calls


def test_a_traced_experiments_profiled_run_has_the_stamps_its_traced_rows_write(profiled_run, tmp_path):
    #: a traced row run outside `--stamps` writes nothing and stops the run (exit 4)
    lab.counters_of(Path("traced.sm_90a"), [])
    (tmp_path / "run").mkdir()
    details(tmp_path / "run" / "details.csv")
    lab.counters_of(Path("x.sm_90a"), [])
    (traced, _), (plain, _) = profiled_run
    assert traced[0] == "--profile" and traced[2:] == ["--stamps"]
    assert plain[0] == "--profile" and len(plain) == 2


def test_each_launch_is_written_as_its_run_manifest_a_kernel_counted_in_the_order_they_ran(config, tmp_path):
    written = perf_run.write_manifests(details(tmp_path / "details.csv").parent, tmp_path / "out",
                                       {**os.environ, "PYTHONPATH": dev_config.warpline_python()})
    assert [(k, n) for k, n, _ in written] == [(KERNEL, 0), (OTHER, 0), (KERNEL, 1)]
    assert all(path.is_file() for _, _, path in written)


def test_the_counters_are_each_kernels_first_launch_from_its_run_manifest(profiled_run):
    found, launches = lab.counters_of(Path("x.sm_90a"), ["--blocks", "1"])
    (instruments, args), = profiled_run
    assert instruments[0] == "--profile" and lab.PER_OPCODE in instruments[1] and args == ["--reps", "1", "--blocks", "1"]
    #: the worker holds the card's clock (the row needs `gpu_clock_lock`): the profiler leaves it as it is
    assert instruments[1].split(",")[-1] == lab.PROFILE_CLOCK == "clock-control=none"
    mine = found[lab._plain(KERNEL)]
    assert mine["opcodes"] == {"IMAD": 64.0, "EXIT": 1.0}                      # the first launch's, not the second's
    assert UNCOLLECTED in mine["uncollected"] and lab.PER_OPCODE not in mine["uncollected"]
    assert found[lab._plain(OTHER)]["opcodes"]["IMAD"] == 8.0
    #: every launch, its kernel, its ordinal and its manifest as warpline wrote it, the second launch of the kernel its own
    assert [(k, n) for k, n, _ in launches] == [(KERNEL, 0), (OTHER, 0), (KERNEL, 1)]
    second = json.loads(launches[2][2])["places"][0]
    assert second["figures"]["instances"][lab.PER_OPCODE]["IMAD"] == 192
    assert second["figures"]["counters"]["sm__cycles_elapsed.max"] == 3000


def test_the_profilers_counters_are_each_kernels_median_over_its_launches(profiled_run):
    found, launches = lab.ncu_counters(Path("x.sm_90a"), ["sm__cycles_elapsed.max"], [])
    assert found[KERNEL]["sm__cycles_elapsed.max"] == 2000.0 and found[OTHER]["sm__cycles_elapsed.max"] == 400.0
    assert len(launches) == 3


def test_every_launchs_counters_are_kept_in_the_order_they_ran_beside_the_kernels_summary(profiled_run):
    """Two launches of one kernel (two rows sharing it) stay apart: each its own counters and its ordinal among the
    kernel's launches, where the summary holds the kernel's median (a counters row) or its first launch (the counted)."""
    _, launches = lab.ncu_counters(Path("x.sm_90a"), ["sm__cycles_elapsed.max"], [])
    assert [(x["kernel"], x["launch"], x["counters"]["sm__cycles_elapsed.max"]) for x in lab.launches_of(launches)] == [
        (KERNEL, 0, 1000.0), (OTHER, 0, 400.0), (KERNEL, 1, 3000.0)]


def test_the_profiled_launches_are_the_samples_parts(config, monkeypatch):
    from fsla_devtools.results import store_step

    from measure.data import lab_record

    (config / "stamp.json").write_text(json.dumps({"checkout": "fsla", "branch": "master", "git_sha": "a" * 40,
                                                   "diff_sha256": None}))
    monkeypatch.setattr(lab, "HANDED", {"built": config / "built", "stamp": config / "stamp.json",
                                        "label": "@fsla//measure/lab:device_probe.run"})
    body = {"experiment": "device_probe", "arch": "sm_90a", "git": lab.stamped_git(), "results": [], "checks": []}
    lab.write_row(config / "sample", "device_probe", "sm_90a", body, kind="run", run="20261129T000000Z-r1", provenance={},
                  profiles=['{"a": 1}\n', '{"b": 2}\n'])
    store_step.store(config / "sample", config / "data" / "records", "20261129T000000Z-r1")
    stored = lab_record("device_probe", "sm_90a", data=config / "data")
    assert (stored.part("profile") / "launch1.run.manifest.json").read_text() == '{"b": 2}\n'


def test_a_perf_cells_run_collects_the_metrics_its_floor_expects():
    found = perf_run.metrics("decode_step", "carry-alt-k16-256x256-T1024", perf_run.RATES)
    assert "dram__bytes_read.sum" in found and found == sorted(found)
    #: a kernel of an arm that launches several, by its work function's stem: the entmax solve's forward factor
    assert "sm__inst_executed.sum" in perf_run.metrics("factor_forward", "layer-alt-entmax1.5-64x64-T2048", perf_run.RATES)
    #: a cell the work function does not price (an entmax routing's live digits are its data's): refused in its words
    with pytest.raises(SystemExit, match="does not price layer-alt-entmax1.5-16x16-T128-h2-dec8-fp32: .*entmax.*--standard"):
        perf_run.metrics("decode_step", "layer-alt-entmax1.5-16x16-T128-h2-dec8-fp32", perf_run.RATES)
