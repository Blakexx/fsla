#!/usr/bin/env python3
# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""THE CLOCK GATE on a linked library (bazel/private/extension.bzl's `_clock_gate`): which of its functions read the SM's clock
or the global timer, by architecture, from the graph's disassembly (`cuobjdump -sass`; a read is an instruction that names
`SR_CLOCKLO`, `SR_CLOCKHI`, `SR_GLOBALTIMERLO` or `SR_GLOBALTIMERHI`).

- THE SHIPPED BUILD reads no clock but the clock instrument's (`CLOCK_KERNELS`: the SM clock's measurement, an op the library
  serves): a library kernel's warpline stamps are compiled in by `--//:stamped` alone (docs/specs/measurement/stamps.md), so a
  clock read anywhere else is a stamp that leaked into the production build, or an instrument nobody declared.
- THE STAMPED VARIANT (`--stamped True`) carries each stamped kernel's launch edges (`STAMPED_KERNELS`,
csrc/fsla/src/common/stamp_rows.cuh):
  every function of each such kernel reads both clocks (a mark is the cycle counter and the timer), and every kernel the binary
  has is one, or the switch did not reach it.

    clock_gate.py --cuobjdump C --nvdisasm N --cuxxfilt F --unit OBJECT --out READS   # one unit's reads, its own action
    clock_gate.py --merge READS... --stamped True|False --out VERDICT       # the verdict over every unit's: the cheap merge
    clock_gate.py --cuobjdump C --nvdisasm N --cuxxfilt F --so LIB --stamped True|False --out VERDICT   # a library, whole

Docs: docs/specs/measurement/stamps.md.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).absolute().parents[1] / "tools"))
import kernels  # noqa: E402 -- path insert must precede this import
import toolchains  # noqa: E402

#: the functions of the shipped build that read a clock, by their demangled names' kernel: the SM clock's measurement
#: (csrc/fsla/src/common/sm_clock.cu), which `sm_clock_ghz` serves
CLOCK_KERNELS = ("sm_clock_kernel",)

#: THE STAMPED KERNELS, each stamping its launch's edges (warpline's `mark` on a `Cursor`, behind `FSLA_STAMPED`) in the
#: stamped variant: decode's step, the carry's planning launch and the carry
STAMPED_KERNELS = (
    "decode_step_kernel",
    "carry_plan_kernel",
    "carry_cta_kernel",
    "produce_kernel",
    "intra_kernel",
    "readout_kernel",
)

_ARCH = re.compile(r"^\s*arch\s*=\s*(sm_\w+)")
_FUNCTION = re.compile(r"^\s*Function\s*:\s*(\S+)")
_READ = re.compile(r"\bSR_(CLOCKLO|CLOCKHI|GLOBALTIMERLO|GLOBALTIMERHI)\b")


def reads(lines) -> dict[tuple[str, str], set[str]]:
    """`{(arch, mangled name): {register, ...}}`: every function of the listing, and the clock registers it reads (empty for
    one that reads none)."""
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


def unit_reads(a) -> int:
    """`--unit`: one object's functions and the clock registers each reads, as JSON for the merge."""
    proc = toolchains.sass(a.cuobjdump, a.nvdisasm, a.unit, stream=True)
    found = reads(proc.stdout)
    if proc.wait() != 0:
        raise SystemExit(f"clock gate: cuobjdump -sass failed on {a.unit}")
    names = _demangle(a.cuxxfilt, sorted({m for _, m in found})) if found else {}
    rows = [[arch, mangled, names[mangled], sorted(regs)] for (arch, mangled), regs in sorted(found.items())]
    a.out.write_text(json.dumps(rows) + "\n")
    return 0


def merged_verdict(a) -> int:
    """`--merge`: the gate's verdict over every unit's reads (a function of the library is in one unit)."""
    found: dict[tuple[str, str], set[str]] = {}
    names: dict[str, str] = {}
    for path in a.merge:
        for arch, mangled, demangled, regs in json.loads(path.read_text()):
            found.setdefault((arch, mangled), set()).update(regs)
            names[mangled] = demangled
    if not found:
        raise SystemExit("clock gate: no unit carries a function")
    return finish(found, names, a)


def finish(found, names, a) -> int:
    refusals = verdict(found, names, a.stamped == "True")
    if refusals:
        print("RED  the clock gate (docs/specs/measurement/stamps.md):", *refusals, sep="\n  ", file=sys.stderr)
        return 1
    readers = sorted({names[m] for (_, m), regs in found.items() if regs})
    a.out.write_text(f"OK  the clock gate, {'the stamped variant' if a.stamped == 'True' else 'the shipped build'}: "
                     f"{len(found)} functions, {len(readers)} read a clock\n" + "".join(f"  {n}\n" for n in readers))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cuobjdump")
    ap.add_argument("--nvdisasm", help="the disassembler cuobjdump runs, put first on its search path")
    ap.add_argument("--cuxxfilt")
    ap.add_argument("--so", type=Path)
    ap.add_argument("--unit", type=Path, help="one unit's object: write its reads (JSON) to --out")
    ap.add_argument("--merge", nargs="+", type=Path, help="the units' reads: write the verdict to --out")
    ap.add_argument("--stamped", choices=("True", "False"))
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    if a.unit:
        return unit_reads(a)
    if a.merge:
        return merged_verdict(a)
    proc = toolchains.sass(a.cuobjdump, a.nvdisasm, a.so, stream=True)
    found = reads(proc.stdout)
    if proc.wait() != 0 or not found:
        raise SystemExit(f"clock gate: cuobjdump -sass read no function of {a.so}")
    return finish(found, _demangle(a.cuxxfilt, sorted({m for _, m in found})), a)


if __name__ == "__main__":
    raise SystemExit(main())
