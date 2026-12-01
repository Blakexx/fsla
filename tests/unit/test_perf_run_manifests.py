# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""A perf-cell row's profiled run is read from each launch's run manifest (`perf_run.write_manifests`, warpline's reader of the
profiler's export), and the counters it collects are the ones its kernel's floor expects (`perf_run.metrics`). A FIXTURE: a details
page stands in for the profiler's export -- no device, no profiler; the reader is the pinned warpline's."""
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT))
import dev_config  # noqa: E402

if dev_config.warpline_python() is None:
    pytest.skip("warpline's library is handed in by the graph (bazel test //tests:cpu)", allow_module_level=True)
import perf_run  # noqa: E402

KERNEL = "void probe::tile<(int)2>(Params)"
OTHER = "void probe::edge(Params)"
#: the profiler's executed instructions by opcode
PER_OPCODE = "sass__inst_executed_per_opcode"


def details(path: Path) -> Path:
    """A profiled run's details page as the pinned warpline exports it: three launches -- the kernel twice, another kernel once --
    each with a count and the executed instructions by opcode. Metrics alone, no section: Nsight Compute prints no rule column
    (warpline's fixture `tests/checker/fixtures/exports/metrics_only/`, a 2026.4 export)."""
    head = '"ID","Kernel Name","Section Name","Metric Name","Metric Unit","Metric Value"'
    rows = []
    for rid, kernel, cycles, imad in (("0", KERNEL, 1000, 64), ("1", OTHER, 400, 8), ("2", KERNEL, 3000, 192)):
        rows += [f'"{rid}","{kernel}","Command line profiler metrics","sm__cycles_elapsed.max","cycle","{cycles}"',
                 f'"{rid}","{kernel}","Command line profiler metrics","{PER_OPCODE}","","{imad + 1} (IMAD: {imad}; EXIT: 1)"']
    path.write_text("\n".join([head, *rows]) + "\n")
    return path


def test_each_launch_is_written_as_its_run_manifest_a_kernel_counted_in_the_order_they_ran(tmp_path):
    written = perf_run.write_manifests(details(tmp_path / "details.csv").parent, tmp_path / "out",
                                       {**os.environ, "PYTHONPATH": dev_config.warpline_python()})
    assert [(k, n) for k, n, _ in written] == [(KERNEL, 0), (OTHER, 0), (KERNEL, 1)]
    assert all(path.is_file() for _, _, path in written)


def test_a_perf_cells_run_collects_the_metrics_its_floor_expects():
    found = perf_run.metrics("decode_step", "carry-alt-k16-256x256-T1024", perf_run.RATES)
    assert "dram__bytes_read.sum" in found and found == sorted(found)
    #: a kernel of an arm that launches several, by its work function's stem: the entmax solve's forward factor
    assert "sm__inst_executed.sum" in perf_run.metrics("factor_forward", "layer-alt-entmax1.5-64x64-T2048", perf_run.RATES)
    #: a cell the work function does not price (an entmax routing's live digits are its data's): refused in its words
    with pytest.raises(SystemExit, match="does not price layer-alt-entmax1.5-16x16-T128-h2-dec8-fp32: .*entmax.*--standard"):
        perf_run.metrics("decode_step", "layer-alt-entmax1.5-16x16-T128-h2-dec8-fp32", perf_run.RATES)
