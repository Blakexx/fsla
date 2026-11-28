# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""The lab reads the graph's built experiments (bazel/lab.bzl, docs/internals/tools/lab.md#graph): the texts its disassemblers wrote, never a
tool of its own. A built experiment's kernels are read off those texts."""
import sys
from pathlib import Path

import pytest

TOOLS = Path(__file__).resolve().parents[2] / "tools"
sys.path.insert(0, str(TOOLS))
import lab  # noqa: E402

SASS = """\
\t\tFunction : _Z1kv
\t.headerflags\t@"EF_CUDA_SM90"
        /*0000*/                   MOV R1, c[0x0][0x28] ;
        /*0010*/                   IADD3 R2, R2, 0x1, RZ ;
        /*0020*/                   IADD3 R3, R3, 0x1, RZ ;
        /*0030*/                   EXIT ;
"""
USAGE = "Resource usage:\n Function _Z1kv:\n\tREG:12 STACK:0 SHARED:0 LOCAL:8 CONSTANT[0]:896\n"


def built(tmp_path) -> "lab.Built":
    exp = lab.Built(tmp_path, "x", "sm_90a")
    exp.part("sass").write_text(SASS)
    exp.part("usage").write_text(USAGE)
    exp.part("names").write_text("_Z1kv\tk()\n")
    exp.part("toolkit").write_text("Cuda compilation tools, release 13.5, V13.5.37\nBuild cuda_13.5.r13.5/compiler.0\n")
    exp.part("units").write_text("1\n")
    return exp


def test_a_built_experiments_kernels_are_read_off_its_texts(tmp_path):
    table = lab.kernels(built(tmp_path))
    assert table == {"k()": {"ops": {"MOV": 1, "IADD3": 2, "EXIT": 1}, "regs": 12, "local": 8}}


def test_an_experiment_of_units_is_read_across_them_and_a_unit_alone(tmp_path):
    """bazel/lab.bzl's `kernel_units`: the host unit's texts are `<binary>.<part>`, kernel unit k's `<binary>.unit<k>.<part>`; the
    experiment reads them all in order, a unit (a check's action) its own."""
    exp = built(tmp_path)
    exp.part("units").write_text("2\n")
    unit = lab.Built(tmp_path, "x", "sm_90a", unit=1)
    unit.part("sass").write_text(SASS.replace("_Z1kv", "_Z1jv"))
    unit.part("usage").write_text(USAGE.replace("_Z1kv", "_Z1jv"))
    unit.part("names").write_text("_Z1jv\tj()\n")
    assert unit.part("sass").name == "x.sm_90a.unit1.sass"
    assert list(lab.kernels(exp)) == ["k()", "j()"]
    assert list(lab.kernels(unit)) == ["j()"]
    assert list(lab.kernels(lab.Built(tmp_path, "x", "sm_90a", unit=0))) == ["k()"]
    assert exp.toolkit().startswith("Build cuda_13.5")


def test_a_name_the_build_did_not_write_is_refused(tmp_path):
    with pytest.raises(SystemExit, match="names no _Z2kv"):
        built(tmp_path).demangle(["_Z2kv"])


def test_a_missing_part_is_named(tmp_path):
    with pytest.raises(SystemExit, match="x.sm_90a.lines does not exist"):
        built(tmp_path).text("lines")


def test_the_lab_runs_no_compiler_and_no_disassembler():
    """The experiments are the graph's targets: no lab command runs nvcc, cuobjdump, nvdisasm or cu++filt itself (the graph's actions do)."""
    text = (TOOLS / "lab.py").read_text()
    for call in ("cuda_bin(", "checked.cubin(", "checked.kernel_of(", "checked.inline_listing(", "runner.", "checked.demangle(",
                 "build_flags", '"nvcc"', '"cuobjdump"', '"nvdisasm"'):
        assert call not in text, call


def test_the_graphs_lab_architecture_is_the_labs_and_the_built_one():
    """`bazel/lab.bzl` hand-writes the lab's architecture and its compute capability: they are `lab.ARCH`, `hardware.registry`'s
    built architecture and its `cc_of`, one fact in three places."""
    import re

    sys.path.insert(0, str(TOOLS.parent))
    from hardware import registry

    rule = (TOOLS.parent / "bazel" / "lab.bzl").read_text()
    arch = re.search(r'^_ARCH = "(\w+)"$', rule, re.M).group(1)
    cc = re.search(r'^_CC = "(\d+)"$', rule, re.M).group(1)
    assert arch == lab.ARCH and registry.built() == [arch] and int(cc) == registry.cc_of(arch)


def test_a_failed_run_prints_its_own_words_before_it_is_refused(tmp_path, capsys):
    """`execute`: a run that exits non-zero is refused after what it said -- its stderr, and its stdout but the traced rows -- where
    the error was held on the exception and printed nowhere."""
    binary = tmp_path / "x.sm_90a"
    binary.write_text("#!/bin/sh\necho '{\"lab\": \"trace\", \"record\": {}}'\necho 'the cell, arm 1'\n"
                      "echo 'lab: cudaDeviceSynchronize() failed: an illegal instruction was encountered' >&2\nexit 3\n")
    binary.chmod(0o755)
    with pytest.raises(SystemExit, match="x.sm_90a exited 3"):
        lab.execute(binary, 1, [], 60)
    said = capsys.readouterr().out
    assert "an illegal instruction was encountered" in said and "the cell, arm 1" in said and '"trace"' not in said


def test_a_killed_run_prints_its_own_words_before_it_is_refused(tmp_path, capsys):
    binary = tmp_path / "x.sm_90a"
    binary.write_text("#!/bin/sh\necho 'launched' >&2\nexec sleep 9\n")
    binary.chmod(0o755)
    with pytest.raises(SystemExit, match="x.sm_90a was killed at 1 s"):
        lab.execute(binary, 1, [], 1)
    assert "launched" in capsys.readouterr().out
