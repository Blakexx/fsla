"""THE TOOLCHAIN: the exact assembler, disassemblers and sanitizer a fatbin is built and read under -- fsla-devtools'
CUDA toolkit pin (`pins/cuda_toolkit_pin.json`, `@fsla_devtools//pins:cuda_toolkit_pin.json`), whose `version_texts`
are each tool's whole `--version` output, `cuda_major` the CUDA release torch must be built for and `torch_index` the
index that serves it. The build takes no toolchain parameter: rule 1 holds the graph's tools to the pin byte for byte
(whitespace-normalized), and the toolchain's name (`cu<major>`, the binary plugin's `fsla_<name>`) is the pin's.
Docs: docs/guides/tools/toolchains.md.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

#: where the graph leaves a checkout's built library (`--symlink_prefix=.bazel/`): a build output, never written into the tree
BUILT = Path(".bazel/bin")
#: the disassemblers the binary gates read with, each pinned by its whole `--version` text as the assembler is
READERS = ("cuobjdump", "nvdisasm")


class ToolchainError(RuntimeError):
    """A tool that is not the pin's, or a torch built for another CUDA major."""


@dataclass(frozen=True)
class Toolchain:
    name: str
    ptxas: str
    readers: tuple[tuple[str, str], ...]
    #: compute-sanitizer's whole `--version` text: the sanitizer lane reads a binary with the toolkit that built it
    sanitizer: str
    cuda_major: int
    torch_index: str


def normalize(version: str) -> str:
    return " ".join(version.split())


def of_pin(pin: dict) -> Toolchain:
    """The toolchain the toolkit pin names (its parsed JSON)."""
    texts = pin["version_texts"]
    return Toolchain(name=f"cu{pin['cuda_major']}", ptxas=normalize(texts["ptxas"]),
                     readers=tuple(sorted((tool, normalize(texts[tool])) for tool in READERS)),
                     sanitizer=normalize(texts["compute-sanitizer"]), cuda_major=pin["cuda_major"],
                     torch_index=pin["torch_index"])


def load(pin: Path) -> Toolchain:
    """The toolchain of the toolkit pin at `pin` (an action's declared input)."""
    return of_pin(json.loads(pin.read_text()))


def pinned() -> Toolchain:
    """The toolchain of the machine's fsla-devtools checkout's pin (`fsla_devtools.pinned`), for a tool run in the
    checkout: the checkout the front door hands the graph as `@fsla_devtools`, so it is the graph's pin."""
    from fsla_devtools.pinned import read_pin

    return of_pin(read_pin("cuda_toolkit"))


def version_text(binary: str) -> str:
    """A toolkit binary's whole `--version` output, the text the pin holds (normalize it to compare)."""
    import subprocess

    return subprocess.run([binary, "--version"], capture_output=True, text=True, check=True).stdout


def sass(cuobjdump: str | Path, nvdisasm: str | Path, obj: str | Path, *, stream: bool = False):
    """`cuobjdump -sass obj` with the graph's `nvdisasm` first on the search path: cuobjdump runs the disassembler it finds
    there, so the listing is the pinned toolkit's, never the machine's. The listing's text; with `stream`, the running
    `Popen` (its `stdout` a text pipe the caller reads and waits on)."""
    import os
    import subprocess

    env = {**os.environ, "PATH": f"{Path(nvdisasm).absolute().parent}{os.pathsep}{os.environ.get('PATH', '')}"}
    argv = [str(cuobjdump), "-sass", str(obj)]
    if stream:
        return subprocess.Popen(argv, stdout=subprocess.PIPE, text=True, env=env)
    return subprocess.run(argv, capture_output=True, text=True, check=True, env=env).stdout


#: THE ARCHITECTURE a line listing is of: the floor rows' (the library's one timed architecture)
LINES_ARCH = "sm_90a"


def lines(cuobjdump: str | Path, nvdisasm: str | Path, obj: str | Path, work: str | Path) -> str:
    """THE LINE LISTING warpline groups a profile's samples by (`warpline regions --lines`): every `LINES_ARCH` cubin the
    object embeds, extracted by `cuobjdump -xelf` into the action's own directory `work` (made here, removed after) and listed
    by `nvdisasm -g -c` (each instruction under its `//## File` source line), concatenated in the cubins' name order. The
    object is built with `-lineinfo` (bazel/flags.bzl's `NVCC_FLAGS`)."""
    import shutil
    import subprocess

    work = Path(work).absolute()
    work.mkdir(parents=True)
    try:
        subprocess.run([str(Path(cuobjdump).absolute()), "-xelf", "all", str(Path(obj).absolute())], cwd=work, check=True,
                       capture_output=True, text=True)
        cubins = sorted(p for p in work.glob("*.cubin") if f".{LINES_ARCH}." in p.name)
        if not cubins:
            raise ToolchainError(f"{obj} embeds no {LINES_ARCH} cubin to list")
        return "".join(subprocess.run([str(Path(nvdisasm).absolute()), "-g", "-c", str(c)], capture_output=True, text=True,
                                      check=True).stdout for c in cubins)
    finally:
        shutil.rmtree(work, ignore_errors=True)


def check_readers(toolchain: Toolchain, readers: dict[str, str]) -> None:
    """Each disassembler a gate reads with (name -> its `--version` text) is the pin's byte for byte, every one the
    pin names: a binary is read with the toolkit that built it."""
    pinned = dict(toolchain.readers)
    if set(readers) != set(pinned):
        raise ToolchainError(f"CLOSED-WORLD RULE 1: the readers checked are {sorted(readers)}, the pin names "
                             f"{sorted(pinned)}")
    for name, text in readers.items():
        if normalize(text) != pinned[name]:
            raise ToolchainError(f"CLOSED-WORLD RULE 1: {name} is not toolchain {toolchain.name}'s.\n  pin : "
                                 f"{pinned[name]}\n  here: {normalize(text)}")


def rule1(toolchain: Toolchain, ptxas: str, torch_cuda: str | None, readers: dict[str, str]) -> str:
    """CLOSED-WORLD RULE 1: `ptxas` (a `--version` text) is the toolkit pin's byte for byte; the torch the extension
    builds against is the toolchain's CUDA major; and each of `readers` (the disassemblers the binary gates read with:
    name -> `--version` text) is the pin's byte for byte, so the gates read a binary with the toolkit that built it.
    The normalized assembler string, on success."""
    here = normalize(ptxas)
    if here != toolchain.ptxas:
        raise ToolchainError(f"CLOSED-WORLD RULE 1: this assembler is not toolchain {toolchain.name}'s.\n  pin : "
                             f"{toolchain.ptxas}\n  here: {here}\n"
                             "The graph's toolkit is fsla-devtools' pin (@cuda_tools); bring up a toolchain by moving "
                             "the pin (docs/guides/bringup.md).")
    check_readers(toolchain, readers)
    torch_pairing(toolchain, torch_cuda)
    return here


def torch_pairing(toolchain: Toolchain, torch_cuda: str | None) -> None:
    if torch_cuda is None or int(torch_cuda.split(".", 1)[0]) != toolchain.cuda_major:
        raise ToolchainError(
            f"toolchain {toolchain.name} is CUDA {toolchain.cuda_major}, but torch was built for CUDA {torch_cuda}; "
            f"install torch from {toolchain.torch_index}")


if __name__ == "__main__":
    #: `toolchains.py sass CUOBJDUMP NVDISASM OBJECT OUT`: the graph's SASS-text action (bazel/cuda.bzl's `CudaSass`);
    #: `toolchains.py lines CUOBJDUMP NVDISASM OBJECT OUT`: its line listing (`lines`, a floor row's regions)
    import sys

    if len(sys.argv) != 6 or sys.argv[1] not in ("sass", "lines"):
        raise SystemExit("usage: toolchains.py sass|lines CUOBJDUMP NVDISASM OBJECT OUT")
    out = Path(sys.argv[5])
    out.write_text(sass(*sys.argv[2:5]) if sys.argv[1] == "sass" else lines(*sys.argv[2:5], out.with_name(out.name + ".x")))
