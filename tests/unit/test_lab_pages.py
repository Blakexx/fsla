# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""The lab's page generators for `gather_rate`, `gather_group`, `step_rolled` and `decode_ring` (measure/lab/pages/): each rewrites its page's
measured section from a record of the experiment's rows, and refuses, by name, an absent record, a row the record
lacks and a failed check. The records here are SYNTHETIC -- the shape the lab writes, stored as the lab stores them
(`fsla_devtools.results` at the run target's label, keyed by measure/data.py's `lab_semantics`), figures chosen only to be
distinct -- so what is tested is the generator, never a measurement."""
import importlib.util
import json
import shutil
import sys
from pathlib import Path

import pytest
from fsla_devtools.results import Store

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "measure/lab/pages"))
sys.path.insert(0, str(ROOT))
from measure.data import lab_semantics  # noqa: E402


def generator(name):
    spec = importlib.util.spec_from_file_location(f"{name}_page", ROOT / "measure/lab/pages" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def result(name, median):
    return {"name": name, "unit": "u", "median": median, "min": median * 0.99, "max": median * 1.01}


def stored(root, name, body, blocks=0):
    """A record body stored as the lab stores a run: a sample of its record in the data's `records/`."""
    body_file = root / f"{name}.{blocks}.json"
    body_file.write_text(json.dumps(body))
    Store(f"@fsla//measure/lab:{name}.run", root / "records").put(lab_semantics(name, "sm_90a", blocks=blocks), output_file=body_file)


def record(root, name, results, checked):
    stored(root, name, {
        "device": "NVIDIA H100 80GB HBM3", "driver": "580.0", "date": "2026-01-01T00:00:00", "reps": 7,
        "git": {"sha": "0123456789abcdef"},
        "results": results,
        "checks": [{"lab": "check", "variant": v, "ok": ok} for v, ok in checked],
    })


def page(root, name):
    shutil.copy(ROOT / "docs/lab" / f"{name}.md", root / "docs/lab" / f"{name}.md")
    return root / "docs/lab" / f"{name}.md"


def tree(tmp_path, name):
    (tmp_path / "docs/lab").mkdir(parents=True)
    return page(tmp_path, name)


def rate_results(gen):
    return [
        result(gen.row_name(t, what, rows), 1.0 + 0.37 * k)
        for k, (t, (what, rows, _)) in enumerate((t, f) for t, _ in gen.TABLES for f in gen.FORMS)
    ]


def group_results(gen):
    names = [name for name, _ in gen.FORMS]
    out = [result(n, 3000.0 + 100 * i) for i, n in enumerate(names)]
    out += [result(n + ": a token a side", 50.0 + i) for i, n in enumerate(names)]
    out += [result(n + ": an entry", 10.0 + i) for i, n in enumerate(names)]
    out += [result(f"{gen.CELL}, loads and stores, 8 lanes a row, PROBE {p}", 2000.0 + 50 * i) for i, (p, _) in enumerate(gen.PROBES)]
    out += [result(f"{gen.PHASED}: thread 0, {p}", 500.0 + 10 * i) for i, p in enumerate(gen.PHASES)]
    return out


CASES = {"gather_rate": rate_results, "gather_group": group_results}


@pytest.mark.parametrize("name", CASES)
def test_the_measured_section_is_written_from_a_record_and_rewritten_alike(tmp_path, name):
    gen = generator(name)
    p = tree(tmp_path, name)
    before = p.read_text()
    results = CASES[name](gen)
    record(tmp_path, name, results, [(r["name"], True) for r in results[:3]])
    assert gen.write(tmp_path, tmp_path, "nbabc") == [p]
    once = p.read_text()
    assert once.startswith(before[: before.index("MEASURED")])
    assert "MEASURED (NVIDIA H100 80GB HBM3, Nebius preemptible VM abc, driver 580.0; 2026-01-01" in once
    assert "the experiment at\n01234567" in once
    gen.write(tmp_path, tmp_path, "nbabc")
    assert p.read_text() == once


@pytest.mark.parametrize("name", CASES)
def test_an_absent_record_is_refused(tmp_path, name):
    tree(tmp_path, name)
    with pytest.raises(SystemExit, match="no lab record"):
        generator(name).write(tmp_path, tmp_path, "nbabc")


@pytest.mark.parametrize("name", CASES)
def test_a_row_the_record_lacks_is_refused_by_name(tmp_path, name):
    gen = generator(name)
    tree(tmp_path, name)
    results = CASES[name](gen)
    lost = results.pop(0)["name"]
    record(tmp_path, name, results, [])
    with pytest.raises(SystemExit, match="holds no row"):
        gen.write(tmp_path, tmp_path, "nbabc")
    assert lost


@pytest.mark.parametrize("name", CASES)
def test_a_failed_check_is_refused(tmp_path, name):
    gen = generator(name)
    tree(tmp_path, name)
    results = CASES[name](gen)
    record(tmp_path, name, results, [(results[0]["name"], False)])
    with pytest.raises(SystemExit, match="failed checks"):
        gen.write(tmp_path, tmp_path, "nbabc")


def rolled_record(root, results, checked):
    """`step_rolled`'s page reads two records, one CTA and the full grid, as the lab stores them: a new sample of each
    is the newest, which the page reads."""
    for blocks in (1, 132):
        stored(root, "step_rolled", {
            "device": "NVIDIA H100 80GB HBM3", "driver": "580.0", "date": "2026-01-01T00:00:00", "reps": 7,
            "git": {"sha": "0123456789abcdef"}, "results": results, "blocks": blocks,
            "checks": [{"lab": "check", "variant": v, "ok": ok} for v, ok in checked],
        }, blocks)


def rolled_results(gen):
    return [result(name, median) for (name, _), median in zip(gen.FORMS, (20.0, 20.0, 30.0))]


def test_step_rolled_page_is_written_from_its_two_records_and_rewritten_alike(tmp_path):
    gen = generator("step_rolled")
    p = tree(tmp_path, "step_rolled")
    before = p.read_text()
    results = rolled_results(gen)
    rolled_record(tmp_path, results, [(r["name"], True) for r in results])
    assert gen.write(tmp_path, tmp_path, "nbabc") == [p]
    once = p.read_text()
    assert once.startswith(before[: before.index("MEASURED")].rstrip("\n"))
    assert "MEASURED (NVIDIA H100 80GB HBM3, Nebius preemptible VM abc, driver 580.0; 2026-01-01" in once
    assert "1.50 times the 20.00 of STRAIGHT" in once and "a fence a step is free" in once
    gen.write(tmp_path, tmp_path, "nbabc")
    assert p.read_text() == once


def test_step_rolled_refuses_an_absent_record_a_missing_row_and_a_failed_check(tmp_path):
    gen = generator("step_rolled")
    tree(tmp_path, "step_rolled")
    with pytest.raises(SystemExit, match="no lab record"):
        gen.write(tmp_path, tmp_path, "nbabc")
    results = rolled_results(gen)
    lost = results.pop(0)
    rolled_record(tmp_path, results, [])
    with pytest.raises(SystemExit, match="holds no row"):
        gen.write(tmp_path, tmp_path, "nbabc")
    rolled_record(tmp_path, results + [lost], [(lost["name"], False)])
    with pytest.raises(SystemExit, match="failed checks"):
        gen.write(tmp_path, tmp_path, "nbabc")


def ring_kernels(gen, scale=1.0):
    """`decode_ring`'s counters, a kernel a row: each row's DRAM bytes its declared ones times `scale`, a scattered
    leaf's at the 64-byte block's grain, its instructions and cycles and its stalls distinct."""
    out = {}
    for dv, g, mode, pat, form in gen.every_row():
        rd, wr, leaves = gen.declared(pat, dv)
        n = gen.SMS * gen.POSITIONS[pat]
        read = n * leaves * gen.blocks(pat, dv) if pat in (3, 4) else n * rd * scale
        k = {"dram__bytes_read.sum": read, "dram__bytes_write.sum": n * wr * scale if wr else 1e6,
             "smsp__inst_executed.sum": n * 500.0, "smsp__issue_active.sum": n * 500.0, "sm__cycles_elapsed.avg": 1e6}
        k |= {f"smsp__average_warps_issue_stalled_{s}_per_issue_active.ratio": float(i) for i, s in enumerate(gen.STALLS)}
        out[f"void walk<{form}, {pat}, {dv}, {g}, {mode}>(Args)"] = k
    return out


def ring_results(gen):
    """`decode_ring`'s timed rows, named as the experiment names them."""
    what = ("", ", every warp's timeline stamped", ", the L2's fetch granularity 32 bytes (the device's 64)")
    return [result(f"{gen.PATTERNS[pat]}, d_v {dv}, G {g}: {gen.FORMS[form]}, a form{what[mode]}", 1000.0 + 10 * i)
            for i, (dv, g, mode, pat, form) in enumerate(gen.every_row())]


def ring_record(root, kernels, results):
    body_file = root / "decode_ring.counters.json"
    body_file.write_text(json.dumps({"experiment": "decode_ring", "arch": "sm_90a", "date": "2026-01-01T00:00:00",
                                     "git": {"sha": "0123456789abcdef"}, "kernels": kernels}))
    Store("@fsla//measure/lab:decode_ring.run", root / "records").put(
        lab_semantics("decode_ring", "sm_90a", kind="counters"), output_file=body_file)
    record(root, "decode_ring", results, [(r["name"], True) for r in results[:3]])


def test_decode_ring_page_is_written_from_its_two_records_and_rewritten_alike(tmp_path):
    gen = generator("decode_ring")
    p = tree(tmp_path, "decode_ring")
    ring_record(tmp_path, ring_kernels(gen), ring_results(gen))
    assert gen.write(tmp_path, tmp_path, "nbabc") == [p]
    once = p.read_text()
    assert "MEASURED (the timed run: NVIDIA H100 80GB HBM3, Nebius preemptible VM abc, driver 580.0; 2026-01-01" in once
    assert "`d_v` 64: every row within 0.0% of its declared bytes" in once and ": HELD." in once
    assert "RECORD, `d_v` 64: 192 bytes read a leaf against the 160 declared, 1.20x: MISSED" in once
    gen.write(tmp_path, tmp_path, "nbabc")
    assert p.read_text() == once


def test_decode_ring_refuses_an_absent_record_a_kernel_or_row_it_lacks(tmp_path):
    gen = generator("decode_ring")
    tree(tmp_path, "decode_ring")
    with pytest.raises(SystemExit, match="no lab record"):
        gen.write(tmp_path, tmp_path, "nbabc")
    kernels, results = ring_kernels(gen), ring_results(gen)
    kernels.pop(next(iter(kernels)))
    ring_record(tmp_path, kernels, results)
    with pytest.raises(SystemExit, match="holds no row"):
        gen.write(tmp_path, tmp_path, "nbabc")
    ring_record(tmp_path, ring_kernels(gen), results[1:])
    with pytest.raises(SystemExit, match="holds no row"):
        gen.write(tmp_path, tmp_path, "nbabc")
