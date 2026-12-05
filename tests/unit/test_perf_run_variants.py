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


def make_pieces(tmp_path, variants: list[str], host: str = "box-a", marker: str = "1", card: str = "NVIDIA H100 80GB HBM3"):
    """The pieces of a row as their device actions write them: each build's profiled piece (`profiled/` and `piece.json`), and
    the timed piece (`plain.times.json`, `stamped/`, a directory a build with variants), and the static manifests."""
    pieces = {}
    devices = [{"name": card, "driver": "580", "sm_clock_mhz": 1980}]
    box = {"host": host, "devices": devices, "date": "2026-12-02T10:00:00+00:00"}
    for build in ["shipped", *variants]:
        d = tmp_path / f"profiled_{build}_{host}_{marker}"
        (d / "profiled").mkdir(parents=True)
        (d / "profiled" / "launch0.run.manifest.json").write_text(json.dumps({"build": build, "marker": marker}))
        (d / perf_run.LAUNCHES).write_text('[["k", 0]]\n')
        (d / perf_run.PIECE).write_text(json.dumps({"piece": f"profiled:{build}", **box}))
        pieces[f"profiled:{build}"] = d
    timed = tmp_path / f"timed_{host}_{marker}"
    for build in ["shipped", *variants]:
        where = timed / build if variants else timed
        (where / "stamped").mkdir(parents=True)
        (where / "stamped" / "launch0.run.manifest.json").write_text(json.dumps({"build": build, "marker": marker}))
        (where / "plain.times.json").write_text(json.dumps({"k#0": 100.0}))
    (timed / perf_run.PIECE).write_text(json.dumps({"piece": "timed", **box}))
    pieces["timed"] = timed
    return pieces


def assemble_args(tmp_path, pieces: dict, variants: list[str]):
    stamp = tmp_path / "stamp.json"
    stamp.write_text(json.dumps({"commit": "abc"}))
    statics = {}
    for b in perf_run.builds(variants):
        f = tmp_path / "static" / b / "sass_gate.sm_90a.manifest.json"
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text("{}")
        statics[b] = f
    return type(
        "A",
        (),
        {
            "label": LABEL,
            "stamp": stamp,
            "work": None,
            "rates": perf_run.RATES,
            "standard": False,
            "reps": 20,
            "variant": [f"{v}=library_{v},library_stamped_{v}" for v in variants],
            "static": [f"{b}={f}" for b, f in statics.items()],
            "piece": [f"{name}={path}" for name, path in pieces.items()],
        },
    )()


def test_a_row_without_variants_is_one_sample_assembled_from_its_pieces(tmp_path):
    args = assemble_args(tmp_path, make_pieces(tmp_path, []), [])
    out = tmp_path / "out"
    assert perf_run.assemble("decode_step", "cell", out, args) == 0
    blob = json.loads((out / "sample.json").read_text())
    assert blob["label"] == LABEL and "variant" not in blob["semantics"]
    #: the files the one session wrote, at its names: the profiled run, the twins' times, the stamped run, the static manifests
    assert sorted(blob["parts"]) == [
        "plain.times.json",
        "profiled/launch0.run.manifest.json",
        "stamped/launch0.run.manifest.json",
        "static/shipped/sass_gate.sm_90a.manifest.json",
        "static/stamped/sass_gate.sm_90a.manifest.json",
    ]
    record = json.loads((out / perf_run.RUNS).read_text())
    assert [p["piece"] for p in record["pieces"]] == ["timed", "profiled:shipped"]
    assert all(p["host"] == "box-a" and p["devices"][0]["name"].endswith("HBM3") for p in record["pieces"])
    assert blob["provenance"]["hosts"] == {"timed": "box-a", "profiled:shipped": "box-a"}


def test_a_row_with_a_variant_is_a_directory_of_samples_from_the_same_pieces(tmp_path):
    args = assemble_args(tmp_path, make_pieces(tmp_path, ["v"]), ["v"])
    out = tmp_path / "out"
    assert perf_run.assemble("decode_step", "cell", out, args) == 0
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
    for build, blob in (("shipped", shipped), ("v", variant)):
        assert "profiled/launch0.run.manifest.json" in blob["parts"] and "stamped/launch0.run.manifest.json" in blob["parts"]
        #: each build's own files: the profiled piece of the build and its directory of the timed piece
        made = out / build
        assert json.loads((made / "profiled" / "launch0.run.manifest.json").read_text())["build"] == build
        assert json.loads((made / "stamped" / "launch0.run.manifest.json").read_text())["build"] == build
    #: the store step takes the directory as the set of its two samples
    from fsla_devtools.results import store_step

    assert [p.name for p in store_step.samples([out])] == ["shipped", "v"]
    record = json.loads((out / "v" / perf_run.RUNS).read_text())
    assert record["variant"] == "v" and json.loads((out / "shipped" / perf_run.RUNS).read_text())["variant"] == "shipped"
    assert [p["piece"] for p in record["pieces"]] == ["timed", "profiled:shipped", "profiled:v"]


def tree_files(root: Path) -> dict:
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()}


def test_a_rerun_of_one_piece_assembles_the_same_record_but_for_the_pieces_box(tmp_path):
    """A PREEMPTION RERUNS ONE PIECE: the profiled piece run again on another box gives the same files, and the assembled
    sample differs from the first in the run, the box of that piece and nothing else."""
    first = make_pieces(tmp_path, [], host="box-a")
    rerun = make_pieces(tmp_path, [], host="box-b")
    again = {**first, "profiled:shipped": rerun["profiled:shipped"]}
    one, two = tmp_path / "one", tmp_path / "two"
    assert perf_run.assemble("decode_step", "cell", one, assemble_args(tmp_path, first, [])) == 0
    assert perf_run.assemble("decode_step", "cell", two, assemble_args(tmp_path, again, [])) == 0
    a, b = tree_files(one), tree_files(two)
    assert a.keys() == b.keys()
    different = sorted(name for name in a if a[name] != b[name])
    assert different == ["runs.json", "sample.json"]
    ra, rb = (json.loads((d / perf_run.RUNS).read_text()) for d in (one, two))
    assert [p["host"] for p in ra["pieces"]] == ["box-a", "box-a"] and [p["host"] for p in rb["pieces"]] == ["box-a", "box-b"]
    assert {k: v for k, v in ra.items() if k != "pieces"} == {k: v for k, v in rb.items() if k != "pieces"}
    sa, sb = (json.loads((d / "sample.json").read_text()) for d in (one, two))
    assert sa["semantics"] == sb["semantics"] and sa["parts"] == sb["parts"]
    assert sa["run"] != sb["run"] and sb["provenance"]["hosts"]["profiled:shipped"] == "box-b"


def test_pieces_of_different_cards_or_a_missing_piece_are_refused(tmp_path):
    pieces = make_pieces(tmp_path, [])
    other = make_pieces(tmp_path, [], host="box-c", card="NVIDIA H200")
    with pytest.raises(SystemExit, match="different cards"):
        perf_run.assemble("decode_step", "cell", tmp_path / "o1",
                          assemble_args(tmp_path, {**pieces, "timed": other["timed"]}, []))
    with pytest.raises(SystemExit, match="the row's pieces are"):
        perf_run.assemble("decode_step", "cell", tmp_path / "o2",
                          assemble_args(tmp_path, {"timed": pieces["timed"]}, []))
    with pytest.raises(SystemExit, match="named once"):
        args = assemble_args(tmp_path, pieces, [])
        args.piece.append(f"timed={pieces['timed']}")
        perf_run.assemble("decode_step", "cell", tmp_path / "o3", args)


def test_the_profiled_piece_writes_its_launches_and_the_timed_piece_places_the_stamped_launches_by_them(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(perf_run, "chosen_metrics", lambda arm, cell, rates, work: ["m"])
    monkeypatch.setattr(perf_run, "_profiled",
                        lambda me, arm, cell, out, chosen, build, lib, regions=None, lines=None: profiled(build, lib, chosen))

    def profiled(build, lib, chosen):
        seen.append(("p", build, lib, chosen))
        return [("kern", 0), ("kern", 1)]

    variants = {"v": ("/lib", "/slib")}
    shipped, built = tmp_path / "ps", tmp_path / "pv"
    assert perf_run.profiled_piece("a", "c", shipped, perf_run.RATES, None, None, variants, ["Sec"]) == 0
    assert perf_run.profiled_piece("a", "c", built, perf_run.RATES, None, "v", variants, []) == 0
    assert seen == [("p", None, None, ["m", "Sec"]), ("p", "v", "/lib", ["m"])]
    assert json.loads((shipped / perf_run.LAUNCHES).read_text()) == [["kern", 0], ["kern", 1]]
    timed = []
    monkeypatch.setattr(perf_run, "_timed", lambda me, arm, cell, outs, reps, rounds, libraries: ran_timed(outs, reps, rounds))
    monkeypatch.setattr(
        perf_run,
        "_stamped",
        lambda me, arm, cell, out, reps, found, build, lib: ran_stamped(out, found, build, lib),
    )

    def ran_timed(outs, reps, rounds):
        timed.append((sorted(map(str, outs)), reps, rounds))
        return 0

    def ran_stamped(out, found, build, lib):
        timed.append((out.name, found, build, lib))
        return 0

    assert perf_run.timed_piece("a", "c", tmp_path / "t", 20, variants, 4, {None: shipped, "v": built}) == 0
    assert timed == [
        (["None", "v"], 20, 4),
        ("shipped", [("kern", 0), ("kern", 1)], None, None),
        ("v", [("kern", 0), ("kern", 1)], "v", "/slib"),
    ]
    with pytest.raises(SystemExit, match="takes each build's profiled piece"):
        given = {"variant": ["v=/l,/s"], "standard": False, "work": None, "found": [f"shipped={shipped}"], "reps": 20}
        perf_run.run_piece("timed", "a", "c", tmp_path / "t2", type("A", (), given)())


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
