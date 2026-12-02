#!/usr/bin/env python3
# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""THE DEVICE-CODE DISCIPLINE LINTS (docs/rules/style/cuda.md, docs/rules/kernels/memory-layout.md,
docs/rules/kernels/facts-in-template.md): source lints over `csrc/fsla`. `inline_ptx` and `launch_bounds` are hard (zero
findings, no baseline, a finding exits 1); the rest are ratchets (`tools/lint/ratchet.py`, docs/rules/linting/ratchets.md)
with their own baselines of today's findings, which only shrink.

    python3 tools/lint/device_discipline.py LINT       # LINT's findings, `path:line: message`, for the ratchet
    python3 tools/lint/device_discipline.py --test-fixtures

The lints, and the form each refuses:

- `inline_ptx`: an `asm` statement anywhere but `csrc/fsla/src/common/atoms/`. PTX is written once, as an atom, and a call
  site uses the atom (docs/rules/kernels/atoms.md).
- `index_at_entry`: a read of `threadIdx`, `blockIdx`, `blockDim` or `gridDim` outside the body of a `__global__` function
  (and outside the atoms; a launch configuration's own `config.gridDim = ...` is a host write to a member, not a read of the
  builtin). A component takes the thread, warp and CTA indices as arguments; only the kernel's entry
  reads them.
- `launch_bounds`: a `__global__` function with a body and no `__launch_bounds__`; and, in a kernel's directory that
  raises or lowers a warpgroup's registers (`registers_up`, `registers_down`: `setmaxnreg`, which the compiler honours
  only with a register count at entry), a `__global__` whose `__launch_bounds__` states no min-blocks argument.
- `strong_types`: a unit-bearing integer at an interface (the atoms, `*_api.cuh`, `common/plan/*.h`) that is a bare
  integer: an alias `using SmemAddr = uint32_t` (an alias is not a distinct type, so swapped arguments compile), and a
  parameter named for an address, a byte count or a descriptor stride (`bytes`, `*_bytes`, `*_addr`, `lbo`, `sbo`) of a
  bare integer type.
- `named_tiles`: shared memory is the layout's named tiles (`common/smem_layout.cuh`), each tile one element type for
  one role. Refused: a tile's pointer reinterpreted where it is taken (`reinterpret_cast<..>(..get<Tag>())`), a pointer
  to a byte tile (`char`, `unsigned char`, `uint8_t`) that is later reinterpreted as another type (a byte tile reinterpreted
  per role), and a byte offset constant `k<Name>At` declared in a kernel's directory (a tile carved at hand offsets).

- `warp_primitives`: a raw warp intrinsic (`__shfl*_sync`, `__ballot_sync`, `__any_sync`, `__all_sync`, `__uni_sync`,
  `__match_*_sync`, `__reduce_*_sync`, `__activemask`) or a CUB warp primitive (`cub::Warp*`) anywhere but
  `csrc/fsla/src/common/atoms/` (the 2026-12-02 ruling, docs/rules/kernels/atoms.md#warp-primitives). `__syncwarp` is a
  barrier, not an exchange, and is not counted.

Comments and string literals are text and pass. A finding is a place the rule refuses; the baseline holds the ones the
tree carried when the lint began gating, and a kernel's conversion to the rule removes its entries in the same commit
(`bazel run //tools/lint:ratchet -- <lint> --shrink`). Docs: docs/guides/tools/lint.md#device-discipline.
"""
from __future__ import annotations

import re
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FIXDIR = ROOT / "tools" / "lint" / "fixtures" / "device_discipline"
SOURCES = ROOT / "csrc" / "fsla"
SUFFIXES = (".cu", ".cuh", ".cpp", ".h", ".hpp")
ATOMS = "csrc/fsla/src/common/atoms/"
LAYOUT = "csrc/fsla/src/common/smem_layout.cuh"

#: comments, string literals and character literals: blanked to spaces (newlines kept), so a finding's line is the source's
_TEXT = re.compile(r"/\*.*?\*/|//[^\n]*|\"(?:\\.|[^\"\\\n])*\"|'(?:\\.|[^'\\\n])*'", re.S)


def code_of(text: str) -> str:
    return _TEXT.sub(lambda m: re.sub(r"[^\n]", " ", m.group(0)), text)


def line_of(code: str, at: int) -> int:
    return code.count("\n", 0, at) + 1


def matching(code: str, open_at: int, pair: str = "{}") -> int:
    """The index of the bracket closing the one at `open_at`, or the end of the text."""
    depth = 0
    for i in range(open_at, len(code)):
        if code[i] == pair[0]:
            depth += 1
        elif code[i] == pair[1]:
            depth -= 1
            if depth == 0:
                return i
    return len(code)


class Kernel:
    """A `__global__` function: where its declarator starts and its body spans (None for a declaration alone)."""

    def __init__(self, code: str, at: int):
        self.at = at
        boundary = max(code.rfind(";", 0, at), code.rfind("}", 0, at), code.rfind("{", 0, at))
        self.start = boundary + 1
        depth, i = 0, at
        while i < len(code):
            c = code[i]
            depth += c == "("
            depth -= c == ")"
            if depth == 0 and c in "{;":
                break
            i += 1
        self.declarator = code[self.start:i]
        self.body = (i, matching(code, i)) if i < len(code) and code[i] == "{" else None


def kernels(code: str) -> list[Kernel]:
    return [Kernel(code, m.start()) for m in re.finditer(r"\b__global__\b", code)]


def inline_ptx(rel: str, code: str) -> list[tuple[int, str]]:
    if rel.startswith(ATOMS):
        return []
    return [(line_of(code, m.start()),
             "inline PTX outside common/atoms: write it once as an atom and call the atom (docs/rules/style/cuda.md)")
            for m in re.finditer(r"\b(?:asm|__asm__|__asm)\b(?=\s*(?:volatile|__volatile__)?\s*\()", code)]


def index_at_entry(rel: str, code: str) -> list[tuple[int, str]]:
    if rel.startswith(ATOMS):
        return []
    bodies = [k.body for k in kernels(code) if k.body]
    out = []
    #: a MEMBER of that name (`config.gridDim = grid`, a host launch configuration's own field) is not the builtin
    for m in re.finditer(r"(?<![\w.>])(threadIdx|blockIdx|blockDim|gridDim)\b", code):
        if code[:m.start()].rstrip().endswith((".", "->")):
            continue
        if not any(a <= m.start() <= b for a, b in bodies):
            out.append((line_of(code, m.start()), f"`{m.group(1)}` is read below a kernel's entry: pass the index "
                                                  "as an argument (docs/rules/style/cuda.md)"))
    return out


def _arguments(text: str) -> list[str]:
    """`text`'s top-level comma-separated arguments (parentheses and angle brackets nested)."""
    out, depth, angle, cur = [], 0, 0, ""
    for c in text:
        depth += c == "("
        depth -= c == ")"
        angle += c == "<"
        angle -= c == ">" and angle > 0
        if c == "," and depth == 0 and angle == 0:
            out.append(cur)
            cur = ""
        else:
            cur += c
    return [*out, cur] if cur.strip() else out


def launch_bounds(rel: str, code: str, needs_count: bool = False) -> list[tuple[int, str]]:
    out = []
    for k in kernels(code):
        if k.body is None:
            continue
        line = line_of(code, k.at)
        bounds = re.search(r"__launch_bounds__\s*\(", k.declarator)
        if not bounds:
            out.append((line, "a `__global__` function states no `__launch_bounds__`: give it its thread count "
                              "(docs/rules/style/cuda.md)"))
        elif needs_count:
            open_at = bounds.end() - 1
            args = _arguments(k.declarator[open_at + 1:matching(k.declarator, open_at, "()")])
            if len(args) < 2:
                out.append((line, "a `__global__` function whose kernel raises or lowers registers states no min-blocks "
                                  "argument in `__launch_bounds__`: `setmaxnreg` is ignored without a register count at "
                                  "entry"))
    return out


_INTEGERS = (r"(?:std::)?(?:u?int(?:8|16|32|64)_t|size_t|ptrdiff_t|intptr_t|uintptr_t)|unsigned(?: (?:int|long long|long))?"
             r"|int|long(?: long)?|short")
_UNIT_NAME = r"(?:bytes|addr|address|lbo|sbo|\w+_bytes|\w+_addr|\w+_address|bytes_\w+)"


def strong_types(rel: str, code: str) -> list[tuple[int, str]]:
    interface = (rel.startswith(ATOMS) or rel.endswith("_api.cuh") or
                 (rel.startswith("csrc/fsla/src/common/plan/") and rel.endswith(".h")))
    out = []
    for m in re.finditer(rf"\busing\s+(\w*(?:Addr|Address|Bytes|Lines?|Offset))\s*=\s*(?:const\s+)?({_INTEGERS})\s*;", code):
        out.append((line_of(code, m.start()), f"`{m.group(1)}` is an alias of {m.group(2)}, not a distinct type: a swapped "
                                              "argument compiles (docs/rules/style/cuda.md)"))
    if not interface:
        return out
    for m in re.finditer(rf"(?<![\w:])(?:const\s+)?({_INTEGERS})\s+({_UNIT_NAME})\s*(?=[,)=])", code):
        before = code[:m.start()]
        if before.count("(") - before.count(")") > 0:
            out.append((line_of(code, m.start()), f"the parameter `{m.group(2)}` is a bare {m.group(1)}: an address, a "
                                                  "byte count or a stride at an interface is a strong type "
                                                  "(docs/rules/style/cuda.md)"))
    return out


def warp_primitives(rel: str, code: str) -> list[tuple[int, str]]:
    if rel.startswith(ATOMS):
        return []
    pattern = (r"\b(__shfl(?:_up|_down|_xor)?_sync|__ballot_sync|__any_sync|__all_sync|__uni_sync|__match_(?:any|all)_sync"
               r"|__reduce_(?:add|min|max|and|or|xor)_sync|__activemask|cub\s*::\s*Warp\w+)\b")
    return [(line_of(code, m.start()), f"`{m.group(1)}` is a warp primitive outside common/atoms: reach it through an atom "
                                       "(docs/rules/kernels/atoms.md#warp-primitives)")
            for m in re.finditer(pattern, code)]


_BYTE = r"(?:(?:std::)?u?int8_t|(?:unsigned |signed )?char|(?:std::)?byte)"


def named_tiles(rel: str, code: str) -> list[tuple[int, str]]:
    if rel == LAYOUT:
        return []
    out = []
    #: a tile's pointer reinterpreted where it is taken
    for m in re.finditer(r"reinterpret_cast\s*<[^>]*>\s*\(\s*[\w:<>\s]*?get\s*<\s*(\w+)\s*>\s*\(\)", code):
        out.append((line_of(code, m.start()), f"the tile `{m.group(1)}` is reinterpreted where it is taken: a tile has "
                                              "one element type for one role (docs/rules/kernels/facts-in-template.md)"))
    #: a byte tile bound to a pointer that is reinterpreted per role
    for m in re.finditer(rf"\b{_BYTE}\s*\*\s*(?:const\s+)?(\w+)\s*=\s*[\w:<>,\s]*?get\s*<\s*(\w+)\s*>\s*\(\)", code):
        name = m.group(1)
        if re.search(rf"reinterpret_cast\s*<[^>]*>\s*\(\s*{name}\b", code):
            out.append((line_of(code, m.start()), f"the byte tile `{m.group(2)}` is reinterpreted per role through "
                                                  f"`{name}`: name a tile for each role "
                                                  "(docs/rules/kernels/facts-in-template.md)"))
    #: a tile carved at hand offsets, in a kernel's directory
    if re.match(r"csrc/fsla/src/(?!common/)[^/]+/", rel):
        for m in re.finditer(r"\b(k[A-Z]\w*At)\s*=(?!=)", code):
            out.append((line_of(code, m.start()), f"`{m.group(1)}` is a byte offset into shared memory: name a tile for "
                                                  "each tenant (docs/rules/kernels/facts-in-template.md)"))
    return sorted(out)


#: the lints at zero on the tree that gate outright, with no baseline: a finding exits 1
HARD = {"inline_ptx", "launch_bounds"}

LINTS: dict[str, Callable[[str, str], list[tuple[int, str]]]] = {
    "inline_ptx": inline_ptx,
    "index_at_entry": index_at_entry,
    "launch_bounds": launch_bounds,
    "strong_types": strong_types,
    "named_tiles": named_tiles,
    "warp_primitives": warp_primitives,
}


#: a host/device qualifier, the spelling a function both compilations read carries
_QUALIFIER = re.compile(r"\b__(?:host|device|global)__\b")
#: a macro that spells the qualifier (`#define FSLA_CARRY_FN __host__ __device__`), by name
_QUALIFIER_MACRO = re.compile(r"^[ \t]*#[ \t]*define[ \t]+(\w+)\b[^\n]*\b__(?:host|device)__", re.M)


def device_files(src: Path = SOURCES) -> list[Path]:
    """THE FILE SET OF EVERY DEVICE LINT (docs/rules/structure/layout.md#shared-headers): each `.cu` and
    `.cuh` under `src`, and each `.h`, `.hpp` or `.cpp` that uses a host/device qualifier, directly or through a macro
    some file defines as one (`FSLA_CARRY_FN`).
    A header the host and the device both compile stays a `.h` and marks its functions with the macro, so the lints
    read it; a file with no such mark is host text and no device lint reads it."""
    every = sorted(p for s in SUFFIXES for p in src.rglob(f"*{s}") if "third_party" not in p.parts)
    texts = {p: code_of(p.read_text()) for p in every}
    macros = {m.group(1) for code in texts.values() for m in _QUALIFIER_MACRO.finditer(code)}
    marker = re.compile(r"\b__(?:host|device|global)__\b" + "".join(rf"|\b{re.escape(m)}\b" for m in sorted(macros)))
    return [p for p in every if p.suffix in (".cu", ".cuh") or marker.search(texts[p])]


def sources() -> list[Path]:
    return device_files()


def scan(lint: str, src: Path = SOURCES, base: Path = ROOT) -> list[str]:
    files = device_files(src)
    texts = {p.relative_to(base).as_posix(): code_of(p.read_text()) for p in files}
    #: a kernel's directory whose code raises or lowers registers: its kernels state a min-blocks argument
    counting = {rel.rsplit("/", 1)[0] for rel, code in texts.items()
                if re.search(r"\bregisters_(?:up|down)\s*<", code) and not rel.startswith(ATOMS)}
    found = []
    for rel, code in texts.items():
        if lint == "launch_bounds":
            hits = launch_bounds(rel, code, rel.rsplit("/", 1)[0] in counting)
        else:
            hits = LINTS[lint](rel, code)
        found += [f"{rel}:{line}: {message}" for line, message in hits]
    return found


def _shared_header_test() -> bool:
    """A `.h` that marks its functions with the host/device macro is read by every lint, one planted in a tree beside a
    host-only `.h` carrying the same violations, which none reads (the 2026-12-02 ruling)."""
    ok = True
    shared = (FIXDIR / "shared_header.h").read_text()
    host = (FIXDIR / "host_only_header.h").read_text()
    with tempfile.TemporaryDirectory(prefix="device_files_") as tmp:
        base = Path(tmp)
        src = base / "csrc" / "fsla" / "src" / "carry"
        src.mkdir(parents=True)
        (src / "macro.h").write_text("#define FSLA_PLANTED_FN __host__ __device__\n")
        (src / "shared.h").write_text(shared)
        (src / "host_only.h").write_text(host)
        names = {p.name for p in device_files(base / "csrc" / "fsla")}
        if names != {"macro.h", "shared.h"}:
            print(f"SELF-TEST FAILED: device_files read {sorted(names)}, expected macro.h and shared.h", file=sys.stderr)
            ok = False
        for lint in LINTS:
            got = scan(lint, base / "csrc" / "fsla", base)
            files = {g.split(":")[0].rsplit("/", 1)[1] for g in got}
            if files != {"shared.h"}:
                print(f"SELF-TEST FAILED: {lint} on a shared and a host-only header: files {sorted(files)}, expected "
                      "shared.h alone", file=sys.stderr)
                ok = False
    return ok


def self_test() -> int:
    """Each lint fires on each planted line of its fixture and on no other line, and its clean fixture is silent."""
    ok = True
    for lint, fixtures in {
        "inline_ptx": [("csrc/fsla/src/carry/planted.cuh", "inline_ptx.cuh", [6, 9]),
                       (ATOMS + "planted.cuh", "inline_ptx.cuh", [])],
        "index_at_entry": [("csrc/fsla/src/carry/planted.cuh", "index_at_entry.cuh", [6, 12]),
                           (ATOMS + "planted.cuh", "index_at_entry.cuh", [])],
        "launch_bounds": [("csrc/fsla/src/carry/planted.cu", "launch_bounds.cu", [9])],
        "strong_types": [("csrc/fsla/src/common/atoms/planted.cuh", "strong_types.cuh", [4, 7, 9]),
                         ("csrc/fsla/src/carry/planted.cuh", "strong_types.cuh", [4])],
        "warp_primitives": [("csrc/fsla/src/carry/planted.cuh", "warp_primitives.cuh", [6, 7, 9, 10]),
                            (ATOMS + "planted.cuh", "warp_primitives.cuh", [])],
        "named_tiles": [("csrc/fsla/src/carry/planted.cuh", "named_tiles.cuh", [6, 7, 10, 14]),
                        ("csrc/fsla/src/common/plan/planted.h", "named_tiles.cuh", [10, 14])],
    }.items():
        for rel, name, expected in fixtures:
            got = [line for line, _ in LINTS[lint](rel, code_of((FIXDIR / name).read_text()))]
            if got != expected:
                print(f"SELF-TEST FAILED: {lint} on {name} as {rel}: lines {got}, expected {expected}", file=sys.stderr)
                ok = False
        clean = FIXDIR / f"{lint}_ok.cuh"
        stray = LINTS[lint]("csrc/fsla/src/carry/planted.cuh", code_of(clean.read_text()))
        if stray:
            print(f"SELF-TEST FAILED: {lint} fired on its clean fixture {clean.name}: {stray}", file=sys.stderr)
            ok = False
    ok &= _shared_header_test()
    counted = launch_bounds("csrc/fsla/src/carry/planted.cu", code_of((FIXDIR / "launch_bounds_count.cu").read_text()), True)
    if [line for line, _ in counted] != [7]:
        print(f"SELF-TEST FAILED: launch_bounds min-blocks case: {counted}", file=sys.stderr)
        ok = False
    if not ok:
        return 1
    print("device_discipline.py --test-fixtures: PASS")
    return 0


def main() -> int:
    if "--test-fixtures" in sys.argv:
        return self_test()
    if len(sys.argv) != 2 or sys.argv[1] not in LINTS:
        print(f"usage: device_discipline.py {{{'|'.join(LINTS)}}} | --test-fixtures", file=sys.stderr)
        return 2
    found = scan(sys.argv[1])
    for line in found:
        print(f"  {line}")
    print(f"{sys.argv[1]}: {len(found)} finding(s)")
    return 1 if found and sys.argv[1] in HARD else 0


if __name__ == "__main__":
    sys.exit(main())
