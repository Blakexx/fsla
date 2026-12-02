# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""A PERF-CELL ROW'S BUILD VARIANTS (bazel/perf_run.bzl's `variants`, tools/perf_run.py's `--variant`): a row names a
measurement-only
build variant (`decode_eight_warps`), and its timed and stamped tasks run that build beside the shipped one in one session --
the
twins' times interleaved in rounds -- its records stored as their own samples beside the shipped ones, the variant named in
the record.
No device: the pieces are called on fixtures, and `run`/`sample` on a stand-in for the subprocesses they start."""

import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT))
import perf_run  # noqa: E402

LABEL = "@fsla//measure/floors:decode_step_g1.perf_run"


def test_a_variant_is_named_with_its_two_libraries_once():
    got = perf_run.variant_builds(["decode_eight_warps=/a/library_x,/b/library_stamped_x"])
    assert got == {"decode_eight_warps": ("/a/library_x", "/b/library_stamped_x")}
    assert perf_run.variant_builds([]) == {}
    for bad in ["decode_eight_warps", "decode_eight_warps=/a", "=/a,/b", "shipped=/a,/b", "stamped=/a,/b"]:
        with pytest.raises(SystemExit, match="NAME=PLAIN_DIR,STAMPED_DIR"):
            perf_run.variant_builds([bad])
    with pytest.raises(SystemExit, match="named once"):
        perf_run.variant_builds(["v=/a,/b", "v=/c,/d"])


def test_a_variants_sample_keeps_the_static_manifests_of_its_own_builds():
    assert perf_run.builds([]) == ["shipped", "stamped"]
    assert perf_run.builds(["v"]) == ["shipped", "stamped", "v", "stamped_v"]
    given = [f"{b}=/x/{b}/fsla_cu13/sass_gate.sm_90a.manifest.json" for b in perf_run.builds(["v"])]
    parts = perf_run.static_parts(given, tuple(perf_run.builds(["v"])))
    assert [name for name, _ in parts] == [f"static/{b}/sass_gate.sm_90a.manifest.json" for b in perf_run.builds(["v"])]
    with pytest.raises(SystemExit, match="no static manifest of the stamped_v build"):
        perf_run.static_parts(given[:3], tuple(perf_run.builds(["v"])))
    with pytest.raises(SystemExit, match="VARIANT=FILE"):
        perf_run.static_parts(given, perf_run.VARIANTS)


def test_a_variants_label_is_its_own_and_the_shipped_label_is_the_rows():
    assert perf_run.labelled(LABEL, None) == LABEL
    assert perf_run.labelled(LABEL, "decode_eight_warps") == LABEL + ".decode_eight_warps"


def test_twin_times_alternate_the_builds_in_rounds_and_combine_by_the_median_of_rounds(tmp_path, monkeypatch):
    calls = []

    def fake(command, env=None, **_):
        calls.append(
            (
                command[command.index("--variant") + 1] if "--variant" in command else None,
                int(command[command.index("--reps") + 1]),
                env["PYTHONPATH"].split(":")[0],
            )
        )
        out = Path(command[command.index("--out") + 1])
        round_ = len(calls) // 2
        out.write_text(json.dumps({"k#0": 100.0 * round_ + (0 if "--variant" not in command else 1)}))
        return type("P", (), {"returncode": 0})()

    monkeypatch.setattr(perf_run.subprocess, "run", fake)
    monkeypatch.setattr(perf_run, "_warpline", lambda: "/w")
    outs = {None: tmp_path / "shipped", "v": tmp_path / "v"}
    for o in outs.values():
        o.mkdir()
    assert perf_run._timed("me", "decode_step", "cell", outs, 10, 4, {None: (None, None), "v": ("/lib", "/slib")}) == 0
    #: four rounds of 3, 3, 2, 2 calls, the shipped build then the variant in each: interleaved, never one build's calls then
    #: the other's
    assert [(c[0], c[1]) for c in calls] == [
        (None, 3),
        ("v", 3),
        (None, 3),
        ("v", 3),
        (None, 2),
        ("v", 2),
        (None, 2),
        ("v", 2),
    ]
    assert all(c[2] == "/lib" for c in calls if c[0] == "v") and all(c[2] != "/lib" for c in calls if c[0] is None)
    for name, out in outs.items():
        assert (out / "plain.times.json").is_file() and len(list(out.glob("plain.times.round*.json"))) == 4
    assert (
        json.loads((outs["v"] / "plain.times.json").read_text())["k#0"]
        != json.loads((outs[None] / "plain.times.json").read_text())["k#0"]
    )


def test_one_build_one_round_is_the_plain_runs_times(tmp_path, monkeypatch):
    seen = []

    def fake(command, env=None, **_):
        seen.append(command)
        Path(command[command.index("--out") + 1]).write_text("{}")
        return type("P", (), {"returncode": 0})()

    monkeypatch.setattr(perf_run.subprocess, "run", fake)
    monkeypatch.setattr(perf_run, "_warpline", lambda: "/w")
    monkeypatch.setattr(perf_run, "_stamped_library", lambda: "/s")
    tmp_path.joinpath("o").mkdir()
    assert perf_run._timed("me", "a", "c", {None: tmp_path / "o"}, 20, 1, {None: (None, None)}) == 0
    assert len(seen) == 1 and "--variant" not in seen[0] and seen[0][seen[0].index("--reps") + 1] == "20"
    assert (tmp_path / "o" / "plain.times.json").is_file()
    with pytest.raises(SystemExit, match="at least one call"):
        perf_run._timed("me", "a", "c", {None: tmp_path / "o"}, 3, 4, {None: (None, None)})


def test_combined_rounds_are_the_median_of_their_medians_and_refuse_different_launches():
    assert perf_run.combined([{"k#0": 3.0}, {"k#0": 1.0}, {"k#0": 2.0}]) == {"k#0": 2.0}
    assert perf_run.combined([{"k#0": 5.0}]) == {"k#0": 5.0}
    with pytest.raises(SystemExit, match="different launches"):
        perf_run.combined([{"k#0": 1.0}, {"k#1": 1.0}])


def test_a_variants_tasks_ask_the_provider_for_the_variants_binary(monkeypatch):
    import fsla_devtools.cells as cells

    import measure.provider as provider

    asked = []
    monkeypatch.setattr(provider, "timed", lambda cell, params: asked.append(params) or "built")
    monkeypatch.setattr(cells, "build", lambda c: c)
    monkeypatch.setattr(cells, "central", lambda: type("C", (), {"cell": staticmethod(lambda n: n)})())
    monkeypatch.setattr(perf_run, "_rows", lambda n: n)
    monkeypatch.setattr(perf_run, "_bind", lambda rows: None)
    assert perf_run._built("decode_step", "c", stamped=False) == "built"
    assert perf_run._built("decode_step", "c", stamped=True, variant="decode_eight_warps") == "built"
    assert asked == [
        {"arm": "decode_step", "stamped": False},
        {"arm": "decode_step", "stamped": True, "decode_eight_warps": True},
    ]


def fake_run(tmp_path, monkeypatch, with_variant: bool):
    """`sample` on a stand-in for the `run` it starts: that writes each build's run (`shipped/` and `<variant>/`, or one) as
    files."""
    files = tmp_path / "files"
    stamp = tmp_path / "stamp.json"
    stamp.write_text(json.dumps({"commit": "abc"}))
    sources = []
    for name in [
        "tools/perf_run.py",
        "warpline_lib/_pricing.so",
        "library_stamped/fsla_cu13/_C.abi3.so",
        "library_v/fsla_cu13/_C.abi3.so",
        "library_stamped_v/fsla_cu13/_C.abi3.so",
    ]:
        src = tmp_path / "src" / name
        src.parent.mkdir(parents=True, exist_ok=True)
        src.write_text("x")
        sources += [name, str(src)]
    files.write_text("\n".join(sources) + "\n")
    statics = {}
    for b in perf_run.builds(["v"] if with_variant else []):
        f = tmp_path / "static" / b / "sass_gate.sm_90a.manifest.json"
        f.parent.mkdir(parents=True)
        f.write_text("{}")
        statics[b] = f
    started = []

    def fake(command, env=None, cwd=None, **_):
        started.append(command)
        out = Path(command[command.index("-o") + 1])
        for name in ["shipped", "v"] if "--variant" in command else [None]:
            for part in ("profiled/launch0.run.manifest.json", "stamped/launch0.run.manifest.json", "plain.times.json"):
                f = (out / name if name else out) / part
                f.parent.mkdir(parents=True, exist_ok=True)
                f.write_text("{}")
        return type("P", (), {"returncode": 0})()

    monkeypatch.setattr(perf_run.subprocess, "run", fake)
    args = type(
        "A",
        (),
        {
            "files": files,
            "stamped": "library_stamped",
            "pricing": "warpline_lib/_pricing.so",
            "floor_only": False,
            "records_only": False,
            "label": LABEL,
            "stamp": stamp,
            "ncu": "ncu",
            "work": None,
            "rates": perf_run.RATES,
            "standard": False,
            "reps": 20,
            "variant": ["v=library_v,library_stamped_v"] if with_variant else [],
            "static": [f"{b}={f}" for b, f in statics.items()],
            "section": [],
        },
    )()
    return args, started


def test_a_row_without_variants_is_one_sample_as_before(tmp_path, monkeypatch):
    args, started = fake_run(tmp_path, monkeypatch, with_variant=False)
    out = tmp_path / "out"
    assert perf_run.sample("decode_step", "cell", out, args) == 0
    blob = json.loads((out / "sample.json").read_text())
    assert blob["label"] == LABEL and "variant" not in blob["semantics"]
    assert "--variant" not in started[0] and "--rounds" not in started[0]
    assert sorted(p for p in blob["parts"] if p.startswith("static/")) == [
        "static/shipped/sass_gate.sm_90a.manifest.json",
        "static/stamped/sass_gate.sm_90a.manifest.json",
    ]


def test_a_row_with_a_variant_is_a_directory_of_samples_one_run_one_session(tmp_path, monkeypatch):
    args, started = fake_run(tmp_path, monkeypatch, with_variant=True)
    out = tmp_path / "out"
    assert perf_run.sample("decode_step", "cell", out, args) == 0
    #: one `run` starts both builds: one session
    assert len(started) == 1 and started[0][started[0].index("--rounds") + 1] == str(perf_run.ROUNDS)
    assert any(x.startswith("v=") and x.endswith("/library_stamped_v") for x in started[0])
    shipped, variant = (json.loads((out / d / "sample.json").read_text()) for d in ("shipped", "v"))
    assert shipped["label"] == LABEL and "variant" not in shipped["semantics"]
    assert variant["label"] == LABEL + ".v" and variant["semantics"]["variant"] == "v"
    assert shipped["run"] == variant["run"]
    assert {k: v for k, v in variant["semantics"].items() if k != "variant"} == shipped["semantics"]
    assert sorted(p for p in shipped["parts"] if p.startswith("static/")) == [
        "static/shipped/sass_gate.sm_90a.manifest.json",
        "static/stamped/sass_gate.sm_90a.manifest.json",
    ]
    assert sorted(p for p in variant["parts"] if p.startswith("static/")) == [
        "static/stamped_v/sass_gate.sm_90a.manifest.json",
        "static/v/sass_gate.sm_90a.manifest.json",
    ]
    for blob in (shipped, variant):
        assert "profiled/launch0.run.manifest.json" in blob["parts"] and "stamped/launch0.run.manifest.json" in blob["parts"]
    #: the store step takes the directory as the set of its two samples
    from fsla_devtools.results import store_step

    assert [p.name for p in store_step.samples([out])] == ["shipped", "v"]
    record = json.loads((out / "v" / perf_run.RUNS).read_text())
    assert record["variant"] == "v" and json.loads((out / "shipped" / perf_run.RUNS).read_text())["variant"] == "shipped"


def test_the_decode_comparison_rows_name_the_eight_warps_variant_on_g1_and_g4_cells():
    text = (ROOT / "measure" / "floors" / "BUILD.bazel").read_text()
    block = text[text.index("THE 8-AGAINST-16-WARPS COMPARISON") :]
    rows = re.findall(r'\("(decode_step_g\d)", "([^"]+)"\)', block)
    assert rows == [
        ("decode_step_g1", "decode-alt-k4-256x256-carried-h4"),
        ("decode_step_g4", "decode-alt-k4-256x256-q4-carried-h4"),
    ]
    assert 'variants = ["decode_eight_warps"]' in block


def test_the_inputs_test_names_every_data_file_a_work_function_reads_and_every_row():
    """THE CLASS (T293): a file a work function reads is staged in every perf_run tree. `works`' data is what the tree takes
    (bazel/perf_run.bzl's `_works_data`), and the row inputs' test (`perf_run_inputs_test`) names the files the work functions
    read at a path of their own (`with_name(...)`, `tools/budgets/...json`) for each of the four rows' arms."""
    floors = ROOT / "measure" / "floors"
    read = set()
    for work in floors.glob("*_work.py"):
        text = work.read_text()
        read |= set(re.findall(r'with_name\("([^"]+\.json)"\)', text))
        read |= set(re.findall(r'"budgets" / "([^"]+\.json)"', text))
    assert read == {"produce.passes.json", "carry_plan.json", "decode.json"}, read
    build = (floors / "BUILD.bazel").read_text()
    block = build[build.index("perf_run_inputs_test("):]
    assert all(name in block for name in read | {"_pricing.so"})
    assert 'for row in ["decode_step", "produce", "carry", "carry_plan", "decode_step_g4"]' in block
    assert "default_runfiles.files" in (ROOT / "bazel" / "perf_run.bzl").read_text()


def test_a_stamped_tasks_build_runs_its_launches_with_rows_bound(monkeypatch):
    """THE STAMPED TASK'S BUILD (T351): a subject's build calls its launch once (the planning launch's, the carry's, the
    prefill's), and the stamped variant refuses a launch with no rows bound: the build is reached with scratch rows bound (the
    shipped build's task binds none, shown first: the probe starts unbound).
    The library's own host half (`tests/stamp_passes_probe`) answers each site."""
    import subprocess
    import types

    probe = subprocess.Popen(
        [str(ROOT / "tests" / "stamp_passes_probe")], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1
    )

    def ask(line):
        probe.stdin.write(line + "\n")
        reply = probe.stdout.readline().strip()
        if reply.startswith("refused "):
            raise RuntimeError(reply.removeprefix("refused "))
        return reply

    def timed(_build, params):
        #: the subject's build: its warm-up launch (`measure/subjects.py`'s `carry_plan`, `carry`: `run()` before it returns)
        ask("site carry_plan_kernel 9 4 8 0")
        return params

    monkeypatch.setattr(perf_run, "_rows", lambda n: n)
    monkeypatch.setattr(perf_run, "_bind", lambda rows: ask(f"bind {rows}"), raising=False)
    monkeypatch.setitem(sys.modules, "fsla_devtools.cells", types.SimpleNamespace(
        build=lambda cell: cell, central=lambda: types.SimpleNamespace(cell=lambda name: name)))
    monkeypatch.setitem(sys.modules, "measure.provider", types.SimpleNamespace(timed=timed))
    try:
        with pytest.raises(RuntimeError, match="with no stamp rows bound"):
            perf_run._built("carry_plan", "cell", stamped=False)
        assert perf_run._built("carry_plan", "cell", stamped=True)["stamped"] is True
    finally:
        probe.stdin.close()
        probe.wait(timeout=60)
