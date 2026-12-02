"""The toolchain (tools/toolchains.py), fsla-devtools' CUDA toolkit pin: rule 1 holds the assembler and the
disassemblers to the pin's version texts byte for byte (whitespace-normalized) and refuses another, and a torch of
another CUDA major is refused naming the pin's index. No CUDA, no GPU."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))

import toolchains  # noqa: E402

A = "ptxas: NVIDIA (R) Ptx optimizing assembler Cuda compilation tools, release 13.5, V13.5.37 Build x_0"
B = "ptxas: NVIDIA (R) Ptx optimizing assembler Cuda compilation tools, release 12.4, V12.4.99 Build y_0"


def _pin(ptxas=A, major=13):
    return {"cuda_major": major, "torch_index": f"https://download.pytorch.org/whl/cu{major}0",
            "version_texts": {"ptxas": ptxas, "cuobjdump": f"cuobjdump {major}", "nvdisasm": f"nvdisasm\n{major}",
                              "compute-sanitizer": f"compute-sanitizer {major}"}}


def test_the_pin_is_the_toolchain_named_by_its_cuda_major_and_rule_one_passes_its_own_tools():
    toolchain = toolchains.of_pin(_pin())
    assert toolchain.name == "cu13"
    assert dict(toolchain.readers) == {"cuobjdump": "cuobjdump 13", "nvdisasm": "nvdisasm 13"}
    assert toolchains.rule1(toolchain, A.replace(" ", "\n  "), "13.0",
                            {"cuobjdump": "cuobjdump 13", "nvdisasm": "nvdisasm  13\n"}) == A


def test_rule_one_refuses_another_assembler_naming_the_pin():
    toolchain = toolchains.of_pin(_pin())
    with pytest.raises(toolchains.ToolchainError, match="not toolchain cu13's"):
        toolchains.rule1(toolchain, B, "13.0", dict(toolchain.readers))


def test_rule_one_refuses_another_disassembler_and_a_missing_one():
    toolchain = toolchains.of_pin(_pin())
    with pytest.raises(toolchains.ToolchainError, match="nvdisasm is not"):
        toolchains.check_readers(toolchain, {"cuobjdump": "cuobjdump 13", "nvdisasm": "nvdisasm 12"})
    with pytest.raises(toolchains.ToolchainError, match="the readers checked"):
        toolchains.check_readers(toolchain, {"cuobjdump": "cuobjdump 13"})


def test_torch_of_another_cuda_major_is_refused_naming_the_index():
    toolchain = toolchains.of_pin(_pin())
    toolchains.torch_pairing(toolchain, "13.2")
    for torch_cuda in ("12.4", None):
        with pytest.raises(toolchains.ToolchainError, match="whl/cu130"):
            toolchains.torch_pairing(toolchain, torch_cuda)


def test_a_pin_is_read_from_its_file(tmp_path):
    (tmp_path / "cuda_toolkit_pin.json").write_text(json.dumps(_pin(B, 12)))
    assert toolchains.load(tmp_path / "cuda_toolkit_pin.json") == toolchains.of_pin(_pin(B, 12))


def test_the_sass_helper_runs_cuobjdump_with_the_given_nvdisasm_first_on_its_path(tmp_path):
    """The listing is read with the disassembler handed in: a stand-in cuobjdump prints the `nvdisasm` the search path
    finds."""
    graph = tmp_path / "graph"
    graph.mkdir()
    (graph / "nvdisasm").write_text("#!/bin/sh\n")
    (graph / "nvdisasm").chmod(0o755)
    cuobjdump = tmp_path / "cuobjdump"
    cuobjdump.write_text("#!/bin/sh\necho \"$1 $2 $(command -v nvdisasm)\"\n")
    cuobjdump.chmod(0o755)
    assert toolchains.sass(cuobjdump, graph / "nvdisasm", "obj.o") == f"-sass obj.o {graph}/nvdisasm\n"
    streamed = toolchains.sass(cuobjdump, graph / "nvdisasm", "obj.o", stream=True)
    assert streamed.stdout.read() == f"-sass obj.o {graph}/nvdisasm\n" and streamed.wait() == 0
