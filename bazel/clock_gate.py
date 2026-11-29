#!/usr/bin/env python3
# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""THE CLOCK GATE on a linked library (bazel/private/extension.bzl's `_clock_gate`): which of its functions read the SM's clock or
the global timer, by architecture, from the graph's disassembly (`cuobjdump -sass`; a read is an instruction that names
`SR_CLOCKLO`, `SR_CLOCKHI`, `SR_GLOBALTIMERLO` or `SR_GLOBALTIMERHI`).

- THE SHIPPED BUILD reads no clock but the clock instrument's (`CLOCK_KERNELS`: the SM clock's measurement, an op the library
  serves): a library kernel's warpline stamps are compiled in by `--//:stamped` alone (docs/internals/common/trace.md#switch), so a clock
  read anywhere else is a stamp that leaked into the production build, or an instrument nobody declared.
- THE STAMPED VARIANT (`--stamped True`) carries each stamped kernel's launch edges (`STAMPED_KERNELS`, csrc/fsla/src/common/trace.cuh):
  every function of each such kernel reads both clocks (a mark is the cycle counter and the timer), and every kernel the binary
  has is one, or the switch did not reach it.

    clock_gate.py --cuobjdump C --nvdisasm N --cuxxfilt F --so LIB --stamped True|False --out VERDICT

Docs: docs/internals/common/trace.md#the-clock-gate.
"""
from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).absolute().parents[1] / "tools"))
import kernels  # noqa: E402 -- path insert must precede this import

#: the functions of the shipped build that read a clock, by their demangled names' kernel: the SM clock's measurement
#: (csrc/fsla/src/common/sm_clock.cu), which `sm_clock_ghz` serves
CLOCK_KERNELS = ("sm_clock_kernel",)

#: THE STAMPED KERNELS, each stamping its launch's edges (`trace::edge`) in the stamped variant: decode's step, the producer's
#: four solves and the mask-preparation pass
STAMPED_KERNELS = (
    "decode_step_kernel",
    "factor_forward_kernel",
    "factor_backward_kernel",
    "softmax_forward_kernel",
    "softmax_backward_kernel",
    "mask_prepare_kernel",
)

_ARCH = re.compile(r"^\s*arch\s*=\s*(sm_\w+)")
_FUNCTION = re.compile(r"^\s*Function\s*:\s*(\S+)")
_READ = re.compile(r"\bSR_(CLOCKLO|CLOCKHI|GLOBALTIMERLO|GLOBALTIMERHI)\b")


def reads(lines) -> dict[tuple[str, str], set[str]]:
    """`{(arch, mangled name): {register, ...}}`: every function of the listing, and the clock registers it reads (empty for one
    that reads none)."""
    out: dict[tuple[str, str], set[str]] = {}
    arch = key = None
    for line in lines:
        if m := _ARCH.match(line):
            arch = m.group(1)
        elif m := _FUNCTION.match(line):
            key = (arch, m.group(1))
            out.setdefault(key, set())
        elif key is not None:
            out[key].update(m.group(1) for m in _READ.finditer(line))
    return out


def verdict(found: dict[tuple[str, str], set[str]], names: dict[str, str], stamped: bool) -> list[str]:
    """The refusals, none when the gate passes: `found` the functions' clock reads, `names` each mangled name demangled."""
    refusals = []
    seen = set()
    for (arch, mangled), regs in sorted(found.items()):
        kernel = kernels.function_name(names[mangled])
        if stamped and kernel in STAMPED_KERNELS:
            seen.add(kernel)
            missing = {"CLOCKLO", "GLOBALTIMERLO"} - regs
            if missing:
                refusals.append(f"{arch} {names[mangled]}: a stamped kernel of the stamped variant that does not read "
                                f"{', '.join('SR_' + r for r in sorted(missing))}: its launch edges are not compiled in")
        elif regs and kernel not in CLOCK_KERNELS:
            refusals.append(f"{arch} {names[mangled]}: reads {', '.join('SR_' + r for r in sorted(regs))} in "
                            f"{'the stamped variant, outside its stamped kernels' if stamped else 'the shipped build'}: "
                            "a stamp is compiled in by --//:stamped alone, and the clock instrument is "
                            f"{', '.join(CLOCK_KERNELS)}")
    if stamped:
        refusals += [f"the stamped variant carries no {k}: the gate cannot see its stamps" for k in STAMPED_KERNELS
                     if k not in seen]
    return refusals


def _demangle(cuxxfilt: str, mangled: list[str]) -> dict[str, str]:
    done = subprocess.run([cuxxfilt], input="\n".join(mangled) + "\n", capture_output=True, text=True, check=True)
    out = done.stdout.splitlines()
    if len(out) != len(mangled):
        raise SystemExit(f"clock gate: cu++filt returned {len(out)} names for {len(mangled)}")
    return dict(zip(mangled, out))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cuobjdump", required=True)
    ap.add_argument("--nvdisasm", required=True, help="the disassembler cuobjdump runs, put first on its search path")
    ap.add_argument("--cuxxfilt", required=True)
    ap.add_argument("--so", required=True, type=Path)
    ap.add_argument("--stamped", required=True, choices=("True", "False"))
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    env = {**os.environ, "PATH": f"{Path(a.nvdisasm).absolute().parent}{os.pathsep}{os.environ.get('PATH', '')}"}
    proc = subprocess.Popen([a.cuobjdump, "-sass", str(a.so)], stdout=subprocess.PIPE, text=True, env=env)
    found = reads(proc.stdout)
    if proc.wait() != 0 or not found:
        raise SystemExit(f"clock gate: cuobjdump -sass read no function of {a.so}")
    names = _demangle(a.cuxxfilt, sorted({m for _, m in found}))
    refusals = verdict(found, names, a.stamped == "True")
    if refusals:
        print("RED  the clock gate (docs/internals/common/trace.md#the-clock-gate):", *refusals, sep="\n  ", file=sys.stderr)
        return 1
    readers = sorted({names[m] for (_, m), regs in found.items() if regs})
    a.out.write_text(f"OK  the clock gate, {'the stamped variant' if a.stamped == 'True' else 'the shipped build'}: "
                     f"{len(found)} functions, {len(readers)} read a clock\n" + "".join(f"  {n}\n" for n in readers))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
