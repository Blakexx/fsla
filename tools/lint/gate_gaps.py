#!/usr/bin/env python3
# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""THE RULES' GAPS CLOSED, gated by `tools/lint/ratchet.py gate_gaps`: checks of the parts of a rule that its first check did
not
see (the conformance audit's "rules whose enforced-by checks only part"), each with the failing case it must catch.

    python3 tools/lint/gate_gaps.py                     # the inventory, `path:line: message`
    python3 tools/lint/gate_gaps.py --rule <name>       # one rule
    python3 tools/lint/gate_gaps.py --test-fixtures     # each rule fires on its bad case and stays quiet on its good one

The rules (each a heuristic over text that says so in its own docstring: a finding is a question for a reviewer):

- `host_dispatch_is_arm_switch` (docs/rules/kernels/uniform-switch.md): a host branch on the arm key outside `arm_switch`, in
  every file.
- `tile_carved_at_run_time` (docs/rules/kernels/memory-layout.md): a byte tile handed to a helper or offset by arithmetic.
- `literal_in_comparison` (docs/rules/kernels/facts-in-template.md): a design number inline in a comparison or a
  `static_assert`.
- `table_by_card` (docs/rules/kernels/facts-in-template.md): a fact chosen by comparing the card's compute capability to a
  constant.
- `shipped_arm_keeps_local_memory` (docs/rules/kernels/linting.md, registers.md): a shipped arm's declaration of a stack frame
  or a spill.
- `applies_to_reaches` (the rules' and specs' `applies-to`): each kernel's seam, its spec, its stamps and its window parameter
  are reached.

This file prints an INVENTORY and exits 0; the ratchet is the gate: a commit may not add a finding, and the findings the tree
carries
are its baseline (docs/rules/linting/ratchets.md). Docs: docs/guides/tools/lint.md#gate-gaps.
"""
from __future__ import annotations

import argparse
import re
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import drift_guards as dg  # noqa: E402
import facts_in_template as fit  # noqa: E402
import stray_files  # noqa: E402
from device_discipline import Kernel, code_of, device_files  # noqa: E402

ROOT = dg.ROOT
SMEM_LAYOUT = "common/smem_layout.cuh"


def _rel(path: Path, root: Path = ROOT) -> str:
    try:
        return str(path.relative_to(root))
    except ValueError:
        return str(path)


def device_scope(src: Path | None = None) -> list[Path]:
    """The files of the rules that read device code: `device_discipline.device_files` (each `.cu`/`.cuh`, and each `.h` that
    uses a host/device macro, docs/rules/structure/layout.md#shared-headers) and the planner's headers
    (`facts_in_template.facts_files`), which the carve's host-only half sits in. `src` (the self-test's planted tree) reads
    the device files of that tree alone."""
    if src is not None:
        return device_files(src)
    return sorted({*device_files(), *fit.facts_files()})


def _blank_device_bodies(code: str) -> str:
    """`code` with each `__device__`/`__global__` function's body blanked (newlines kept): what is left is host text, and
    a function both sides compile (`FSLA_CARRY_FN`, a plain `constexpr` helper) stays in it."""
    chars = list(code)
    for m in re.finditer(r"\b__(?:device|global)__\b", code):
        if code[code.rfind("\n", 0, m.start()) + 1:m.start()].lstrip().startswith("#"):
            continue  #: a macro that spells the qualifier (`#define FSLA_CARRY_FN __host__ __device__`) bodies nothing
        body = Kernel(code, m.start()).body
        if body:
            for i in range(body[0], min(body[1] + 1, len(chars))):
                chars[i] = chars[i] if chars[i] == "\n" else " "
    return "".join(chars)


def rule_host_dispatch_is_arm_switch(files=None) -> list[str]:  #: reserved: the self-test passes its own files
    """Every host dispatch on the arm key goes through `arm_switch<ArmSet>`, in EVERY file
    (docs/rules/kernels/uniform-switch.md).

    A host branch on a key field selects a body from a set it enumerates by hand, so it can name an arm the binary does
    not carry and miss one it does. Heuristic, over the text with comments, strings and device function bodies blanked
    (`_blank_device_bodies`): a key field (or `dv`/`d_v`), bare or as a member (`a.levels`), that is compared with `==` or `!=`
    to an integer literal on either side, switched on (`switch (field)`), or tested by a ternary (`field ? x : y`); and a
    ternary choosing between two instantiations of one function that differ in a literal template argument
    (`launch<B, true>(p) : launch<B, false>(p)`, the host's twin of a two-armed structure branch). No file is skipped
    for mentioning `arm_switch`: the dispatch a file has is the dispatch it is read for. A range test (`levels >= 1`) is an
    admission check, not a dispatch, and passes. It sees a field by name, so a branch on a copy with another name is missed.
    """
    key = {field for declared in dg.arm_keys().values() for field in declared} | {"dv", "d_v"}
    names = "|".join(re.escape(k) for k in sorted(key))
    #: a field after `%` is a divisibility test (`read.size() % levels == 0`), a check of the call and no dispatch
    field = rf"(?<!%)(?<!% )(?:\w+(?:\.|->))?\b(?:{names})\b"
    number = r"[-+]?\d+[uUlL]*"
    compare = re.compile(rf"{field}\s*[=!]=\s*{number}\b|\b{number}\s*[=!]=\s*{field}")
    switched = re.compile(rf"\bswitch\s*\(\s*{field}\s*\)")
    #: the field alone is the condition (`levels ? x : y`), not the right side of a comparison (`l < levels ? x : y`)
    ternary = re.compile(rf"(?:^|[(,=;{{]|&&|\|\||\breturn\b)\s*{field}\s*\?")
    instance = re.compile(
        r"\?\s*[\w:]+<[^;:?]*\b(?:true|false|\d+)\s*>\s*\([^;]*?:"
        r"\s*[\w:]+<[^;?]*\b(?:true|false|\d+)\s*>\s*\("
    )
    findings = []
    for path in (dg.cuda_files() if files is None else files):
        host = _blank_device_bodies(code_of(path.read_text()))
        lines = host.splitlines()
        for i, line in enumerate(lines):
            if compare.search(line) or switched.search(line) or ternary.search(line):
                findings.append(f"{_rel(path)}:{i + 1}: a host dispatch on the arm key outside arm_switch<ArmSet>: "
                                f"{line.strip()[:80]}")
        for m in instance.finditer(host):
            at = host.count("\n", 0, m.start()) + 1
            findings.append(f"{_rel(path)}:{at}: a host ternary between two instantiations of one launch outside "
                            f"arm_switch<ArmSet>: {lines[at - 1].strip()[:80]}")
    return findings


_BYTE = r"(?:(?:std::)?u?int8_t|(?:unsigned |signed )?char|(?:std::)?byte)"
_TILE_DECL = re.compile(rf"\b(?:Fixed|Share|One|Rest|Aligned)\s*<\s*(\w+)\s*,\s*{_BYTE}\s*[,>]")


def rule_tile_carved_at_run_time(files=None) -> list[str]:  #: reserved: the self-test passes its own files
    """A byte tile is not carved at run time (docs/rules/kernels/memory-layout.md, "Allocation not use"): every tile is a named
    allocation of one element type, known at compile time, and no tenant takes another tile's address bare.

    Heuristic: a tile the file declares with a byte element type (`Rest<Ring, uint8_t>`, `Fixed<Lists, uint8_t, N>`), whose
    `get<Tag>()` is (a) an argument of a helper that is not an address or a cast (`layout_of(get<Table>(), z)`: the helper
    carves sub-tiles at run-time sizes), or (b) offset by arithmetic (`smem_addr(get<Ring>()) + n`, `get<Ring>() + n`: the
    tenants' offsets by hand). A cast where the tile is taken is `named_tiles`' (device_discipline.py). It sees a tile by
    the tag the same file declares, so a byte tile declared in one header and carved in another is missed.
    """
    findings = []
    for path in (device_scope() if files is None else files):
        rel = _rel(path)
        if rel.endswith(SMEM_LAYOUT):
            continue
        code = code_of(path.read_text())
        for tag in sorted({m.group(1) for m in _TILE_DECL.finditer(code)}):
            for m in re.finditer(rf"\bget\s*<\s*{tag}\s*>\s*\(\s*\)", code):
                line = code.count("\n", 0, m.start()) + 1
                before, after = code[:m.start()], code[m.end():]
                call = re.search(r"(\w+)\s*\(\s*(?:[\w:]*::)?(?:template\s+)?(?:\w+::)*(?:template\s+)?$", before)
                #: a member initialiser (`lists(Smem::get<Lists>())`) hands the tile to a member, which is no helper
                own = re.search(r"(?:^|\n)[ \t]*[,:]?[ \t]*$", before[:call.start()]) if call else None
                if call and not own and call.group(1) not in (
                    "smem_addr", "reinterpret_cast", "static_cast", "sizeof", "decltype"
                ):
                    findings.append(f"{rel}:{line}: the byte tile `{tag}` is handed to `{call.group(1)}`, which "
                            f"carves it at run "
                                    f"time: name a tile for each tenant (docs/rules/kernels/memory-layout.md)")
                    continue
                if re.match(r"\s*\)?\s*[+\-](?![+\->=])", after):
                    findings.append(f"{rel}:{line}: the byte tile `{tag}`'s address is offset by arithmetic: name a tile for "
                                    f"each tenant (docs/rules/kernels/memory-layout.md)")
    return findings


_INTEGER = re.compile(r"(?<![\w.'])(0[xX][0-9a-fA-F']+|\d[\d']*)[uUlL]*(?![\w.'])")
_EQUALITY = re.compile(
    r"(?:[=!<>]=)\s*(?:0[xX][0-9a-fA-F']+|\d[\d']*)[uUlL]*\b|"
    r"\b(?:0[xX][0-9a-fA-F']+|\d[\d']*)[uUlL]*\s*[=!<>]="
)
_FIXED_BECAUSE = re.compile(r"\bFIXED\s+\S")
#: what makes a `static_assert` a statement about the build's facts: a size, or a named constant compared (`kChannels == 64`,
#: `Design::kBoxLeaves == 512`)
_NAMES_A_FACT = re.compile(r"\bsizeof\b|\b(?:\w+::)*k[A-Z]\w*\s*[=!<>]=")
#: below this, a literal is an index, a count of lanes or a bit, and is no design fact
LITERAL_FLOOR = 64


def _value(text: str) -> int | None:
    digits = text.replace("'", "").rstrip("uUlL")
    try:
        return int(digits, 16) if digits.lower().startswith("0x") else int(digits)
    except ValueError:
        return None


def rule_literal_in_comparison(files=None) -> list[str]:  #: reserved: the self-test passes its own files
    """A design number is a named constant, never a literal inline (docs/rules/kernels/facts-in-template.md): the rule's Bad
    names `constexpr int kSmemBytes = 227 * 1024`, and `facts_in_template` sees the named declaration alone.

    Heuristic, over `facts_in_template.facts_files()` with comments and strings blanked: an integer literal of at least
    `LITERAL_FLOOR` in a comparison with `==`, `!=`, `<=` or `>=` (either side), or anywhere in the arguments of a
    `static_assert` that names a size or a `k...` constant (a proof of a function on literal inputs
    names no fact), unless
    the comment lines directly above the statement say `FIXED <reason>` (the named-constant rule's own exemption). A bare `<`
    or `>`
    is not read (a template bracket), so `x < 4096` passes. A literal beside the hardware fact it states is exactly what the
    exemption's reason is for.
    """
    findings = []
    for path in (device_scope() if files is None else files):
        rel = _rel(path)
        if rel.endswith(SMEM_LAYOUT):
            continue
        raw = path.read_text().split("\n")
        code = code_of(path.read_text())
        lines = code.split("\n")
        spans = []
        for m in re.finditer(r"\bstatic_assert\s*\(", code):
            end = _close(code, m.end() - 1)
            spans.append((code.count("\n", 0, m.start()), code.count("\n", 0, end)))

        def exempt(line: int) -> bool:
            first = next((a for a, b in spans if a <= line <= b), line)
            block, j = [], first - 1
            while j >= 0 and raw[j].lstrip().startswith("//"):
                block.append(raw[j])
                j -= 1
            return bool(_FIXED_BECAUSE.search(" ".join(block)))

        hit: set[tuple[int, str]] = set()
        for i, text in enumerate(lines):
            if text.lstrip().startswith("#"):
                continue
            for m in _EQUALITY.finditer(text):
                for n in _INTEGER.finditer(m.group(0)):
                    hit.add((i, n.group(0)))
        for a, b in spans:
            #: a proof of a function on literal inputs (`static_assert(carry_plan_ranges(256, 4) == 64)`) names no fact of the
            #: build
            if not _NAMES_A_FACT.search("\n".join(lines[a:b + 1])):
                continue
            for i in range(a, b + 1):
                for n in _INTEGER.finditer(lines[i]):
                    hit.add((i, n.group(0)))
        for i, number in sorted(hit):
            value = _value(number)
            if value is not None and value >= LITERAL_FLOOR and not exempt(i):
                findings.append(f"{rel}:{i + 1}: the number {number.strip()} stands inline in a comparison or a "
                        f"static_assert: "
                                f"name it where the card or the layout decides it, or state `FIXED <why>` above "
                                f"(docs/rules/kernels/facts-in-template.md)")
    return findings


def _close(code: str, open_at: int) -> int:
    depth = 0
    for i in range(open_at, len(code)):
        depth += code[i] == "("
        depth -= code[i] == ")"
        if depth == 0:
            return i
    return len(code) - 1


_CARD_COMPARE = re.compile(r"(?:\bcc\b|\.cc\b|\bcc\s*\([^)]*\))[^;{}]*?[=!]=\s*(?:\d{2,4}|k\w*Cc)\b|\b[=!]=\s*k\w*Cc\b|"
                           r"\bswitch\s*\(\s*[\w.]*\bcc\b\s*\)|\beq\s*\([^;]*?\bcc\b[^;]*?,\s*(?:\d{2,4}|k\w*Cc)\s*\)")
_CARD_FUNCTION = re.compile(r"\b\w+_of_cc\s*\([^)]*\)\s*\{")


def rule_table_by_card(files=None) -> list[str]:  #: reserved: the self-test passes its own files
    """A card's fact is decided where the card's facts live, never by a table keyed on its compute capability
    (docs/rules/kernels/facts-in-template.md, "Where a decision lives").

    Heuristic: a comparison of a `cc` to a number or a `k...Cc` constant, a `switch (cc)`, or a function named `<fact>_of_cc`
    with a
    body, in the kernels' sources and the planner's headers. A card-keyed table is how the window and the decode arms' Hopper
    fork were written; each is a finding until the card's generated facts carry it. It sees a compute capability by the name
    `cc`.
    """
    findings = []
    for path in (device_scope() if files is None else files):
        code = code_of(path.read_text())
        for i, line in enumerate(code.split("\n")):
            if _CARD_COMPARE.search(line) or _CARD_FUNCTION.search(line):
                findings.append(f"{_rel(path)}:{i + 1}: a fact chosen by the card's compute capability, a table by card: "
                                f"{line.strip()[:80]}")
    return findings


#: THE SASS GATE'S RULES that name a stack frame or a spill: a shipped arm keeps none (docs/rules/kernels/linting.md,
#: registers.md)
LOCAL_MEMORY_RULES = ("stack_memory", "register_spill", "local_memory_used")


def rule_shipped_arm_keeps_local_memory(files=None) -> list[str]:  #: reserved: the self-test passes its own files
    """A shipped arm's declaration may not allow a stack frame or a spill (docs/rules/kernels/linting.md, "Bad: a stack frame
    in a
    shipped function"; docs/rules/kernels/registers.md): the SASS gate refuses an undeclared finding, so a declaration is the
    only way one ships, and it is the place to refuse it.

    Heuristic: in each family's `arms.bzl`, a call naming `stack_memory`, `register_spill` or `local_memory_used`
    (`arm_declaration(...)`, `_by_depth(...)`, `_by_arm(...)` with its counts a literal dict) in a declaration list that is
    not a measurement-only variant's (a name holding `STAMPED` or `EIGHT_WARPS`),
    unless every count it states is 0 (a tightening). It reads the rule's name in the call, so a rule named through a variable
    is missed.
    """
    findings = []
    for path in (sorted((dg.CSRC / "src").glob("*/arms.bzl")) if files is None else files):
        owner = ""
        for i, line in enumerate(path.read_text().splitlines()):
            top = re.match(r"^(\w+)\s*=", line)
            if top:
                owner = top.group(1)
            if any(v in owner for v in ("STAMPED", "EIGHT_WARPS")):
                continue
            for rule in LOCAL_MEMORY_RULES:
                #: the counts: a tuple, a literal dict (its first line), or a number
                counts = r"(\([^)]*\)|\{[^}]*\}?|\d+)"
                for m in re.finditer(rf"\(\s*[\"']{rule}[\"']\s*,\s*" + counts, line):
                    if all(int(c) == 0 for c in re.findall(r"\d+", m.group(1))):
                        continue
                    findings.append(f"{_rel(path)}:{i + 1}: a shipped arm declares `{rule}`: a stack frame or a "
                            f"spill in a shipped "
                                    f"function is refused, not declared (docs/rules/kernels/linting.md)")
    return findings


def _front(path: Path) -> tuple[str, list[str]]:
    """A rule's or spec's `id` and `applies-to` globs, from its front matter."""
    head = re.match(r"---\n(.*?)\n---", path.read_text(), re.S)
    ident, globs, inside = "", [], False
    for line in (head.group(1).splitlines() if head else []):
        if line.startswith("id:"):
            ident = line[3:].strip()
        inside = line.startswith("applies-to") or (inside and line.startswith(" "))
        if inside and line.strip().startswith("- "):
            globs.append(line.strip()[2:].strip().strip("\"'"))
    return ident, globs


def rule_applies_to_reaches(root: Path | None = None) -> list[str]:
    """A rule or a spec reaches the code it governs (the `applies-to` of docs/rules and docs/specs): for each kernel directory
    `csrc/fsla/src/<kernel>/` (one with a `<kernel>.cu` seam), the seam is in the `applies-to` of `interface/seam-refuses`, the
    seam
    and its kernel file are in some `kernels/*` spec's, each `*_stamps.cuh` in `measurement/stamps`'s, and, where the family's
    key
    carries `window`, its `arms.bzl` in `kernels/window`'s.

    A rule whose paths miss a kernel lists nothing for it, so a change to the kernel is reviewed without the rule. Read from
    the
    front matter by the same globs the rules tool reads (`*` within a directory, `**` across them).
    """
    root = ROOT if root is None else root

    def table(root_dir: Path) -> dict:
        return {i: [stray_files.pattern(g) for g in gl] for i, gl in (_front(p) for p in sorted(root_dir.rglob("*.md")))}

    rules, specs = table(root / "docs/rules"), table(root / "docs/specs")

    def reached(table: dict, ids: list[str], rel: str) -> bool:
        return any(rx.fullmatch(rel) for i in ids for rx in table.get(i, []))

    kernel_specs = [i for i in specs if i.startswith("kernels/")]
    findings = []
    src = root / "csrc/fsla/src"
    for seam in sorted(src.glob("*/*.cu")):
        family = seam.parent.name
        if seam.name != f"{family}.cu":
            continue
        rel = _rel(seam, root)
        if not reached(rules, ["interface/seam-refuses"], rel):
            findings.append(f"{rel}:1: the seam is outside the `applies-to` of the rule interface/seam-refuses: "
                    f"the rules tool lists "
                            f"it for no change to this seam")
        for target in (seam, *sorted(seam.parent.glob(f"{family}_kernel.cuh"))):
            if not reached(specs, kernel_specs, _rel(target, root)):
                findings.append(f"{_rel(target, root)}:1: no `kernels/*` spec's `applies-to` reaches this file: a "
                        f"change to the kernel is "
                                f"reviewed without its spec")
        for stamps in sorted(seam.parent.glob("*_stamps.cuh")):
            if not reached(specs, ["measurement/stamps"], _rel(stamps, root)):
                findings.append(f"{_rel(stamps, root)}:1: the spec measurement/stamps' `applies-to` does not reach "
                        f"this stamp file")
        arms = seam.parent / "arms.bzl"
        if arms.is_file() and re.search(r"_KEY\s*=\s*\([^)]*\"window\"", arms.read_text()):
            if not reached(specs, ["kernels/window"], _rel(arms, root)):
                findings.append(f"{_rel(arms, root)}:1: the spec kernels/window's `applies-to` does not reach this "
                        f"family's window "
                                f"form parameter")
    return findings


RULES = {
    "host_dispatch_is_arm_switch": rule_host_dispatch_is_arm_switch,
    "tile_carved_at_run_time": rule_tile_carved_at_run_time,
    "literal_in_comparison": rule_literal_in_comparison,
    "table_by_card": rule_table_by_card,
    "shipped_arm_keeps_local_memory": rule_shipped_arm_keeps_local_memory,
}
TREE_RULES = {"applies_to_reaches": rule_applies_to_reaches}

#: the failing case of each text rule and the good case beside it: `{rule: (file name, bad text, findings expected, good
#: text)}`
CASES = {
    "tile_carved_at_run_time": (
        "carve.cuh",
        """using Smem = SmemLayout<Bt, 1, Rest<Table, unsigned char>, Fixed<Ring, uint8_t, 64>>;
void f() {
  const Layout s = layout_of(Smem::template get<Table>(), z);
  auto base = ops::smem_addr(Smem::template get<Ring>()) + 16;
}
""", 2, """using Smem = SmemLayout<Bt, 1, Rest<Table, unsigned char>, Fixed<Ring, uint8_t, 64>, Fixed<Sums, float, 8>>;
void f() {
  auto where = ops::smem_addr(Smem::template get<Ring>());
  float* sums = Smem::template get<Sums>() + 4;
  const Layout s = layout_of(Smem::template get<Sums>(), z);
}
"""),
    "literal_in_comparison": (
        "literal.cuh",
        """static_assert(2 * kGroup * kFoldRegisters
                  <= 65536, "the file");
constexpr int kOwn = 1;
void f(int n) { if (n == 4096) return; }
""", 2, """//: FIXED by the hardware: the register file
static_assert(kThreads <= 65536, "the file");
void f(int n) { if (n == 4) return; if (n < 4096) return; log("4096 == n"); }
"""),
    "table_by_card": (
        "card.h",
        """constexpr int window_of_cc(long cc) { return cc == kHopperCc ? 1024 : 0; }
inline bool exact(const D& d) { return d.cc.lo == 900; }
""", 2, """constexpr int window_of(const Card& card) { return card.window; }
inline bool wide(const Card& card) { return card.cc >= 90; }
"""),
    "shipped_arm_keeps_local_memory": (
        "arms.bzl",
        """CARRY_DECLARATIONS = [
    arm_declaration("register_spill", 1, _SPILL, arch = "sm_90a"),
] + _by_depth("stack_memory", (8, 8, 16, 104), _SPILL, 0) + _by_arm("stack_memory", {(3, 64, 1): 24,
    (4, 64, 1): 32}, _SPILL)
""", 3, """CARRY_DECLARATIONS = [
    arm_declaration("loop_convergence", 188, _LOOPS, arch = "sm_90a"),
    arm_declaration("stack_memory", 0, "tightened", arch = "sm_90a"),
]
CARRY_STAMPED_DECLARATIONS = _by_depth("stack_memory", (224, 240, 240, 256), _STATE, 1)
"""),
}

#: the planted tree of `applies_to_reaches`: a kernel `k` whose seam, spec, stamps and window parameter the rules miss, and its
#: reached twin `j`
_TREE_BAD = {
    "docs/rules/interface/seam-refuses.md": (
        '---\nid: interface/seam-refuses\napplies-to:\n  - "csrc/fsla/src/**/*_api.cuh"\n---\n'
    ),
    "docs/specs/kernels/j.md": '---\nid: kernels/j\napplies-to:\n  - "csrc/fsla/src/j/**"\n---\n',
    "docs/specs/measurement/stamps.md": (
        '---\nid: measurement/stamps\napplies-to:\n  - "csrc/fsla/src/common/stamp_rows.cuh"\n---\n'
    ),
    "docs/specs/kernels/window.md": '---\nid: kernels/window\napplies-to:\n  - "fsla/ops/window.py"\n---\n',
    "csrc/fsla/src/k/k.cu": "", "csrc/fsla/src/k/k_kernel.cuh": "", "csrc/fsla/src/k/k_stamps.cuh": "",
    "csrc/fsla/src/k/arms.bzl": 'K_KEY = ("levels", "window")\n',
}
_TREE_GOOD = {
    **_TREE_BAD,
    "docs/rules/interface/seam-refuses.md": '---\nid: interface/seam-refuses\napplies-to:\n  - "csrc/fsla/src/*/*.cu"\n---\n',
    "docs/specs/kernels/j.md": '---\nid: kernels/j\napplies-to:\n  - "csrc/fsla/src/j/**"\n  - "csrc/fsla/src/k/**"\n---\n',
    "docs/specs/measurement/stamps.md": '---\nid: measurement/stamps\napplies-to:\n  - "csrc/fsla/src/*/*_stamps.cuh"\n---\n',
    "docs/specs/kernels/window.md": '---\nid: kernels/window\napplies-to:\n  - "csrc/fsla/src/k/arms.bzl"\n---\n',
}


def _plant(root: Path, files: dict[str, str]) -> Path:
    for name, text in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text)
    return root


#: the rules that read device code, by their `CASES` (the arm-switch rule reads every file,
#: the declarations' rule reads `arms.bzl`)
_DEVICE_RULES = ("tile_carved_at_run_time", "literal_in_comparison", "table_by_card")


def _shared_header_test() -> list[str]:
    """Each rule's bad case planted as a `.h` marked with the host/device macro (`shared.h`) is found, and planted as
    a `.h` with no mark (`host_only.h`) is not (the 2026-12-02 ruling, docs/rules/structure/layout.md#shared-headers)."""
    bad = []
    for rule in _DEVICE_RULES:
        _, bad_text, want, _ = CASES[rule]
        with tempfile.TemporaryDirectory(prefix="gate_gaps_") as tmp:
            src = Path(tmp) / "carry"
            _plant(src, {"macro.h": "#define FSLA_PLANTED_FN __host__ __device__\n",
                         "shared.h": "FSLA_PLANTED_FN int marked();\n" + bad_text, "host_only.h": bad_text})
            found = RULES[rule](device_scope(Path(tmp)))
            hits = [f for f in found if "/shared.h:" in f]
            if len(hits) != want or len(found) != want:
                bad.append(f"    {rule}: {len(hits)} findings in a shared .h and {len(found)} in all, expected {want} in "
                           f"shared.h alone (host_only.h is host text): {found}")
    return bad


def self_test() -> int:
    bad = []
    real, dg.ARM_DECLARATIONS = dg.ARM_DECLARATIONS, [dg.FIXTURES / "drift_arms.bzl"]
    try:
        hot = RULES["host_dispatch_is_arm_switch"]([dg.FIXTURES / "drift_host_bad.cpp"])
        cold = RULES["host_dispatch_is_arm_switch"]([dg.FIXTURES / "drift_host_ok.cpp"])
    finally:
        dg.ARM_DECLARATIONS = real
    if len(hot) != 7:
        bad.append(f"    host_dispatch_is_arm_switch: {len(hot)} findings on drift_host_bad.cpp, expected 7 (a "
                f"file that mentions arm_switch "
                   f"is read too): {hot}")
    if cold:
        bad.append(f"    host_dispatch_is_arm_switch: fired on drift_host_ok.cpp: {cold}")
    bad += _shared_header_test()
    with tempfile.TemporaryDirectory(prefix="gate_gaps_") as tmp:
        for rule, (name, bad_text, want, good_text) in CASES.items():
            (Path(tmp) / "bad").mkdir(exist_ok=True)
            (Path(tmp) / "good").mkdir(exist_ok=True)
            (Path(tmp) / "bad" / name).write_text(bad_text)
            (Path(tmp) / "good" / name).write_text(good_text)
            hot, cold = RULES[rule]([Path(tmp) / "bad" / name]), RULES[rule]([Path(tmp) / "good" / name])
            if len(hot) != want:
                bad.append(f"    {rule}: {len(hot)} findings on its bad case, expected {want}: {hot}")
            if cold:
                bad.append(f"    {rule}: fired on its good case: {cold}")

    with tempfile.TemporaryDirectory(prefix="gate_gaps_") as tmp:
        hot = rule_applies_to_reaches(_plant(Path(tmp) / "bad", _TREE_BAD))
        cold = rule_applies_to_reaches(_plant(Path(tmp) / "good", _TREE_GOOD))
    if len(hot) != 5:
        bad.append(
            f"    applies_to_reaches: {len(hot)} findings on its bad tree, expected 5 "
            f"(seam; spec of the seam and of the kernel file; stamps; window): {hot}"
        )
    if cold:
        bad.append(f"    applies_to_reaches: fired on its good tree: {cold}")
    if bad:
        print("SELF-TEST FAILED:")
        print("\n".join(bad))
        return 1
    print(
        f"gate_gaps.py --test-fixtures: PASS ({len(RULES) + len(TREE_RULES)} rules fire on their bad case "
        "and stay quiet on their good one)"
    )
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rule", action="append", choices=sorted({**RULES, **TREE_RULES}), help="run only this rule, repeatable")
    ap.add_argument(
        "--test-fixtures", action="store_true", help="prove each rule fires on its bad case and stays quiet on its good one"
    )
    a = ap.parse_args()
    if a.test_fixtures:
        return self_test()
    total = 0
    for name, rule in sorted({**RULES, **TREE_RULES}.items()):
        if a.rule and name not in a.rule:
            continue
        found = rule()
        total += len(found)
        print(f"gate_gaps[{name}]: {len(found)} finding(s)")
        for f in found:
            print(f"  {f}")
    print(f"gate_gaps: {total} finding(s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
