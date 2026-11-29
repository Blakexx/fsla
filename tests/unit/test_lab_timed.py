# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""The lab's TIMED ROWS as timing entries (docs/internals/tools/lab.md#timed): the entry executor (`measure/lab/entry.py`)
serves a row from its experiment's server and refuses a binary whose timed rows are not its BUILD's count, or a row the plain
run would refuse (a failed check of the experiment, a row no check covers); the lab's check refuses a host stopwatch in an experiment's source (`tools/lab.py`'s `host_stopwatch`); a record's timed rows are
read from the session of its commit (`measure/data.py`'s `timed_rows`). A FIXTURE: a stand-in server -- a script that speaks
`Bench::serve`'s protocol -- and synthetic records stored as the lab and the session program store them; no device."""
import json
import sys
from pathlib import Path

import pytest
from fsla_devtools.results import Store

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import lab  # noqa: E402

from measure.data import lab_record, lab_semantics, timed_rows  # noqa: E402
from measure.lab import entry  # noqa: E402

#: a stand-in for an experiment's binary under `--serve`: its device, its checks, its timed rows, then the requests
SERVER = """\
import json, sys
out = lambda **item: print(json.dumps({"lab": item.pop("kind"), **item}), flush=True)
out(kind="device", name="NVIDIA H100 80GB HBM3", cc=90, sms=132)
out(kind="check", variant="a row", ok=True, detail="exact")
out(kind="check", variant="a broken row", ok=BROKEN_OK, detail="3 of 4 differ")
for k, (name, reset) in enumerate([("a row: its launch", True), ("a row: another", False), ("an unchecked row", False)]):
    out(kind="timed", row=k, name=name, unit="microseconds a launch", per=1, scale=1000, bytes=0, reset=reset)
print("a line of the experiment's own, not the protocol's", flush=True)
out(kind="serving", rows=3)
calls = 0
for line in sys.stdin:
    op, k = line.split()
    if op == "call":
        calls += 1
        out(kind="ms", ms=0.25 * (int(k) + 1) + 0.001 * calls)
    else:
        out(kind="reset")
"""


def serving(tmp_path, monkeypatch, broken_ok=True):
    binary = tmp_path / f"exp.{entry.ARCH}"
    binary.write_text(f"#!{sys.executable}\nBROKEN_OK = {broken_ok}\n" + SERVER)
    binary.chmod(0o755)
    monkeypatch.setattr(entry, "_SERVERS", {"exp": entry.Server("exp", binary)})
    return entry._SERVERS["exp"]


@pytest.fixture
def served(tmp_path, monkeypatch):
    server = serving(tmp_path, monkeypatch)
    yield server
    server.proc.stdin.close()
    server.proc.wait()


ROW = {"experiment": "exp", "rows": 3}


def test_a_timed_row_is_one_call_of_its_launch_on_the_servers_stopwatch(served):
    timed = entry.timed(entry.fixture("lab-fixture"), ROW | {"row": 0})
    assert timed.instrument == "cuda_events"
    assert timed.built["name"] == "a row: its launch" and timed.built["sms"] == 132
    timed.reset()
    assert timed.call() == pytest.approx(0.251)
    assert timed.call() == pytest.approx(0.252)
    other = entry.timed(entry.fixture("lab-fixture"), ROW | {"row": 1})
    assert other.reset is None and other.call() == pytest.approx(0.503)


def test_an_unchecked_row_and_a_count_the_build_does_not_declare_are_refused(served):
    with pytest.raises(entry.Refused, match="no output check"):
        entry.timed(entry.fixture("lab-fixture"), ROW | {"row": 2})
    with pytest.raises(entry.Refused, match="its BUILD declares 4"):
        entry.timed(entry.fixture("lab-fixture"), ROW | {"row": 0, "rows": 4})


def test_a_failed_check_refuses_every_row_as_the_plain_run_does(tmp_path, monkeypatch):
    server = serving(tmp_path, monkeypatch, broken_ok=False)
    with pytest.raises(entry.Refused, match="3 of 4 differ"):
        entry.timed(entry.fixture("lab-fixture"), ROW | {"row": 0})
    server.proc.stdin.close()
    server.proc.wait()


def test_a_server_that_ends_before_serving_is_refused(tmp_path):
    binary = tmp_path / f"gone.{entry.ARCH}"
    binary.write_text(f"#!{sys.executable}\nimport sys\nsys.exit(3)\n")
    binary.chmod(0o755)
    with pytest.raises(entry.Refused, match="exit 3"):
        entry.Server("gone", binary)


def test_a_host_stopwatch_in_a_source_is_found(tmp_path):
    source = tmp_path / "x.cu"
    source.write_text("// cudaEventElapsedTime in a comment is no read\nint main() {\n"
                      "  LAB_CHECK(cudaEventElapsedTime(&ms, e0, e1));\n"
                      "  const auto t0 = std::chrono::steady_clock::now();\n  return b.serve();\n}\n")
    assert lab.host_stopwatch(source) == [3, 4]
    clean = tmp_path / "y.cu"
    clean.write_text("int main() {\n  b.timed(name, \"us\", go);\n  return b.serve();\n}\n")
    assert lab.host_stopwatch(clean) == []


def test_every_experiment_reads_no_host_stopwatch():
    assert {name: lines for name, path in lab.experiments().items() if (lines := lab.host_stopwatch(path))} == {}


def record(root, timed, blocks=0, sha="0123456789abcdef"):
    body = {"experiment": "exp", "git": {"sha": sha}, "results": [{"name": "a row: its cycles", "unit": "cycles",
                                                                    "median": 10.0, "min": 9.0, "max": 11.0}],
            "timed": timed, "checks": [], **({"blocks": blocks} if blocks else {})}
    out = root / f"body.{blocks}.json"
    out.write_text(json.dumps(body))
    Store("@fsla//measure/lab:exp.run", root / "records").put(lab_semantics("exp", "sm_90a", blocks=blocks), output_file=out)
    return lab_record("exp", "sm_90a", blocks=blocks, data=root)


def session(root, sha="0123456789abcdef", sms=132):
    members = [{"id": "m0", "owner": "//measure/lab:exp.row0", "status": "ok",
                "built": {"name": "a row: its launch", "unit": "microseconds a launch", "per": 2, "scale": 1000, "bytes": 0,
                          "sms": sms}},
               {"id": "m1", "owner": "//measure/lab:exp.row1", "status": "ok",
                "built": {"name": "a row: the device", "unit": "GB/s", "per": 1, "scale": 1000, "bytes": 3e9, "sms": sms}}]
    samples = [{"member": m, "round": r, "rep": 0, "position": 0, "ms": ms}
               for r, (a, b) in enumerate([(0.010, 1.0), (0.012, 1.5), (0.011, 2.0)]) for m, ms in (("m0", a), ("m1", b))]
    out = root / "session.json"
    out.write_text(json.dumps({"members": members, "samples": samples, "rounds": 3, "reps": 1, "warmup": 10,
                               "instrument": "cuda_events"}))
    Store("@fsla//measure/lab:exp.session", root / "records").put(
        {"session": "//measure/lab:exp.session"}, output_file=out, timing=True,
        provenance={"checkouts": {"//measure/lab:exp.bundle": {"git_sha": sha, "diff_sha256": None}}})


TIMED = [{"row": 0, "name": "a row: its launch"}, {"row": 1, "name": "a row: the device"}]


def test_a_records_timed_rows_are_its_commits_sessions(tmp_path):
    rec = record(tmp_path, TIMED)
    session(tmp_path)
    rows, found = timed_rows(rec, tmp_path)
    assert found is not None
    assert rows["a row: its cycles"]["median"] == 10.0
    assert rows["a row: its launch"]["median"] == pytest.approx(5.5)
    assert rows["a row: the device"]["median"] == pytest.approx(2000.0)
    assert rows["a row: its launch"]["ms"] == pytest.approx(0.011)


def test_a_record_with_no_session_of_its_commit_is_refused(tmp_path):
    rec = record(tmp_path, TIMED)
    session(tmp_path, sha="fedcba9876543210")
    with pytest.raises(SystemExit, match="exp.session.store"):
        timed_rows(rec, tmp_path)


def test_a_record_held_to_another_grid_has_no_timed_rows(tmp_path):
    rec = record(tmp_path, TIMED, blocks=1)
    session(tmp_path)
    rows, found = timed_rows(rec, tmp_path)
    assert found is None and list(rows) == ["a row: its cycles"]


def test_a_record_before_its_timed_rows_reads_its_results_alone(tmp_path):
    rows, found = timed_rows(record(tmp_path, []), tmp_path)
    assert found is None and list(rows) == ["a row: its cycles"]
