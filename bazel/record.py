#!/usr/bin/env python3
# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""THE GRAPH LIBRARY'S BUILD GATES AND RECORD: rule 1 (`tools/toolchains.py`'s `rule1`: the graph's ptxas, cuobjdump and
nvdisasm are fsla-devtools' toolkit pin's version texts byte for byte -- the tie between the tools `@cuda_tools` unpacked
and the pin that names them -- and the environment's torch is the toolchain's CUDA major), rule 3 (every architecture is a
built one) and rule 5 (the vendored tree is its pin's), then `fsla_cu13/_build_config.py` for one build's parameters
(`tools/build_record.py`'s writer). Run by `bazel/defs.bzl`'s `fsla_extension`.
Docs: docs/guides/build-graph.md#gates.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

#: unresolved: in the sandbox the script is a link, and its siblings are the action's declared inputs beside it
ROOT = Path(__file__).absolute().parents[1]
sys.path[:0] = [str(ROOT / "bazel"), str(ROOT / "tools"), str(ROOT)]
import arms  # noqa: E402
import build_record  # noqa: E402
import toolchains  # noqa: E402

from hardware import registry  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--pin", type=Path, required=True, help="fsla-devtools' CUDA toolkit pin (pins/cuda_toolkit_pin.json)")
    ap.add_argument("--ptxas", required=True, help="the graph's ptxas")
    ap.add_argument("--cuobjdump", required=True, help="the graph's cuobjdump")
    ap.add_argument("--nvdisasm", required=True, help="the graph's nvdisasm")
    ap.add_argument("--archs", required=True)
    ap.add_argument("--table", action="append", default=[], metavar="FAMILY=PATH", help="a family's generated table")
    ap.add_argument("--contract", default="full", help="the build's contract: `full`, or the narrowed contract it names")
    ap.add_argument(
        "--stamped",
        required=True,
        choices=("True", "False"),
        help="the stamped variant (`--//:stamped`): the library kernels' launch edges compiled in, for measurement alone",
    )
    ap.add_argument("--decode-eight-warps", required=True, choices=("True", "False"),
                    help="decode's measurement-only switch (`--//:decode_eight_warps`): every decode arm at eight warps")
    ap.add_argument("--torch", required=True, help="the environment's torch version")
    ap.add_argument("--torch-cuda", required=True, help="the CUDA release the environment's torch was built for")
    ap.add_argument("--cxx11-abi", required=True, choices=("True", "False"))
    a = ap.parse_args()

    toolchain = toolchains.load(a.pin)
    archs = [x for x in a.archs.split(",") if x]
    built = registry.built()
    build_record.rule3(archs, built)

    #: the binary gates' disassemblers are the pin's too
    ptxas = toolchains.rule1(toolchain, toolchains.version_text(a.ptxas), a.torch_cuda,
                             {"cuobjdump": toolchains.version_text(a.cuobjdump),
                              "nvdisasm": toolchains.version_text(a.nvdisasm)})
    print(f"rule 1 OK  toolchain {toolchain.name}, torch CUDA {a.torch_cuda}, ptxas: {ptxas}")
    cutlass = build_record.vendored_pin(ROOT / "csrc" / "third_party" / "cutlass")
    a.out.write_text(build_record.render(build_record.config(
        version=build_record.version(ROOT / "fsla" / "__init__.py"), archs=archs,
        iteration=arms.is_iteration(a.contract, archs, built),
        stamped=a.stamped == "True",
        decode_eight_warps=a.decode_eight_warps == "True",
        toolchain=toolchain.name,
        ptxas=ptxas, torch=a.torch, cxx11_abi=a.cxx11_abi == "True",
        cutlass_pin=cutlass)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
