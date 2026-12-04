#!/usr/bin/env python3
"""THE DRIFT GUARDS, gated by `tools/lint/ratchet.py drift_guards`.

Each law below was ratified with a stage that removed a mechanism, and each one is a
law precisely because the removed mechanism is CHEAP TO REINTRODUCE: a template axis
that "just needs one more parameter", a second kernel body for the case that does not
fit, a `float*` view of a page, an `if` on the depth in a host entry. A law that only
lives in a document is re-broken by the next person who has not read it, so each has a
mechanical check here, run on every commit and printed.

This file prints an INVENTORY and exits 0; the ratchet is the gate. A commit may not add a finding, and the findings
the tree carries are its baseline. A rule that fires on the shipped tree is not thereby wrong; it is the work.

EVERY RULE IS A HEURISTIC OVER TEXT, and says so in its own docstring: a finding is a
question for a reviewer, not a proof. What makes the set worth running is that all of
them are cheap and none of them can be satisfied by a comment.

Usage:

    bazel run //tools/lint:drift_guards                     # the inventory
    bazel run //tools/lint:drift_guards -- --rule <name>    # one rule
    bazel test //tools/lint:drift_guards_fixtures           # each rule fires and stays quiet
"""
from __future__ import annotations

import argparse
import ast
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CSRC = ROOT / "csrc" / "fsla"
PYPKG = ROOT / "fsla"
TESTS = ROOT / "tests"
FIXTURES = Path(__file__).resolve().parent / "fixtures"

#: THE DECLARED ARM KEYS, read from the declarations rather than restated: one `arms.bzl` beside each family's kernel
#: (`csrc/fsla/src/<family>/arms.bzl`, the family `bazel/arms.bzl`'s `arm_family` instantiates). A lint that
#: hard-codes the key it enforces is a second declaration of it.
ARM_DECLARATIONS = sorted((CSRC / "src").glob("*/arms.bzl"))


def arm_keys() -> dict[str, tuple[str, ...]]:
    """Every family's declared key, by family: `<FAMILY>_KEY` in its Starlark declaration, a literal read by AST (a lint
    imports nothing to learn a fact about the repo's files)."""
    keys = {}
    for path in ARM_DECLARATIONS:
        for node in ast.parse(path.read_text()).body:
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    name = getattr(target, "id", "")
                    if name.endswith("_KEY"):
                        keys[name.removesuffix("_KEY").lower()] = tuple(ast.literal_eval(node.value))
    if not keys:
        raise SystemExit("drift_guards: no `arms.bzl` declares a `<FAMILY>_KEY`")
    return keys


def _walk(root: Path, suffixes: tuple[str, ...]) -> list[Path]:
    """Every source under `root`, WITH THE FIXTURES EXCLUDED.

    A lint that walks a tree containing its own fixtures reports its own deliberate
    violations as real ones -- checked by running each rule in normal mode and
    grepping its output for `fixtures/`.
    """
    if not root.exists():
        return []
    return sorted(p for p in root.rglob("*")
                  if p.is_file() and p.suffix in suffixes
                  and FIXTURES not in p.parents
                  and "third_party" not in p.parts
                  and "__pycache__" not in p.parts)


def cuda_files() -> list[Path]:
    return _walk(CSRC, (".cu", ".cuh", ".cpp", ".h"))


def python_files(roots=(PYPKG, TESTS)) -> list[Path]:
    out: list[Path] = []
    for r in roots:
        out += _walk(r, (".py",))
    return out


def _rel(p: Path) -> str:
    try:
        return str(p.relative_to(ROOT))
    except ValueError:
        return str(p)


# ---------------------------------------------------------------------------
# the rules

def rule_arm_axes(files=None) -> list[str]:
    """A kernel template's parameter list carries the declared key and nothing else.

    Heuristic: a `template <...>` immediately above a `__global__` declaration, whose
    integer parameters are read as axes. A parameter named outside the declared key is
    a compile-time axis the declaration does not admit -- which is how a three-field
    key becomes a thirteen-field one, one "it only needs one more" at a time.
    Non-integer parameters (types) and parameters spelled as file constants (a leading
    `k`) are not axes and are not reported.

    THE KEY GOVERNS THE FAMILY THAT DECLARES IT: each family's kernels (`<family>*_kernel`) are read against that
    family's `<FAMILY>_KEY`, in every family an `arms.bzl` declares. The producer's solves key on their own axes,
    and whether those fold into a family's key is not a finding here.
    """
    findings = []
    for family, declared in arm_keys().items():
        findings += _arm_axes_of(family, declared, files)
    return findings


def _arm_axes_of(family: str, declared: tuple[str, ...], files) -> list[str]:
    """One family's kernels against its declared key (`rule_arm_axes`)."""
    key = {k.lower() for k in declared}
    family = re.compile(rf"\b{re.escape(family)}\w*_kernel\b")
    findings = []
    for path in (cuda_files() if files is None else files):
        lines = path.read_text().splitlines()
        for i, line in enumerate(lines):
            m = re.match(r"^\s*template\s*<(.+)>\s*$", line)
            if not m:
                continue
            nxt = lines[i + 1] if i + 1 < len(lines) else ""
            if "__global__" not in nxt or not family.search(nxt):
                continue
            for param in m.group(1).split(","):
                pm = re.match(r"\s*(?:int|bool|unsigned)\s+(\w+)\s*$", param)
                if pm is None:
                    continue
                name = pm.group(1)
                if name.startswith("k") or name.lower().rstrip("_") in key:
                    continue
                findings.append(
                    f"{_rel(path)}:{i + 1}: kernel template axis '{name}' is not one "
                    f"of the declared arm key {list(declared)}")
    return findings


def rule_state_float_view(files=None) -> list[str]:
    """State storage is never reached through a `float*`.

    A page is split bf16 planes, so a `float` view of one reinterprets two rows as one
    number and reads plausible garbage. Heuristic: a `float*` cast or declaration on a
    line naming a page, a plane or the state.
    """
    subject = r"(?:state|page|plane|pages|planes|backing|arena)\w*"
    #: THE POINTER ITSELF must be the storage: a `float*` DECLARED as a page, or a
    #: cast of a page expression. A line that merely mentions a page while taking a
    #: `float*` register scratch is not a view of it, and reporting it would train a
    #: reader to skim this rule's findings.
    named = re.compile(rf"\bfloat\s*\*\s*{subject}\b", re.IGNORECASE)
    cast = re.compile(rf"reinterpret_cast\s*<\s*(?:const\s+)?float\s*\*\s*>\s*"
                      rf"\(\s*{subject}", re.IGNORECASE)
    findings = []
    for path in (cuda_files() if files is None else files):
        for i, line in enumerate(path.read_text().splitlines()):
            if line.lstrip().startswith("//"):
                continue
            if named.search(line) or cast.search(line):
                findings.append(f"{_rel(path)}:{i + 1}: a float* view of state "
                                f"storage: {line.strip()[:90]}")
    return findings


def rule_bytes_equal(files=None) -> list[str]:
    """A STORAGE IDENTITY claim compares BYTES.

    `torch.equal` compares values after the dtype's own equality, so it calls two
    different bit patterns equal (a signed zero, a NaN payload, a plane that was
    rewritten with the same value by a different path). A claim about STORAGE -- that
    a page, a plane or the state is unchanged -- is a claim about bytes and is made
    with a byte comparison.
    """
    #: THE ARGUMENTS, not the line: a message that happens to say "backing" does not
    #: make an output comparison a storage claim.
    call = re.compile(r"torch\.equal\(([^)]*)\)")
    subject = re.compile(r"\b\w*(state|plane|storage|backing|arena)\w*\b", re.IGNORECASE)
    #: AN INTEGER IS ALREADY ITS OWN BYTES. `torch.equal` is exact on an integer dtype --
    #: there is no signed zero and no NaN payload for it to call equal -- so a page table,
    #: a bitmap, a word array or an id list compared with it IS a byte comparison. The rule
    #: is about a FLOAT view of storage, which is the one place the two differ.
    integral = re.compile(r"\b\w*(bits|table|mask|words|rows|ids|count|index|slots|atoms)\w*\b",
                          re.IGNORECASE)
    findings = []
    for path in (python_files() if files is None else files):
        for i, line in enumerate(path.read_text().splitlines()):
            if line.lstrip().startswith("#"):
                continue
            for args in call.findall(line):
                if subject.search(args) and not integral.search(args):
                    findings.append(f"{_rel(path)}:{i + 1}: a storage identity claim "
                                    f"made with torch.equal: {line.strip()[:90]}")
                    break
    return findings


def rule_one_admission_law(files=None) -> list[str]:
    """One admission law, not one per call path.

    Prefill and decode admit a descriptor by the same check; a branch that asks WHICH
    CALLER is asking is a second law wearing the first one's name. Heuristic: a
    condition testing a decode/prefill flag inside a function whose name mentions
    admission, a descriptor or a check.
    """
    scope = re.compile(r"\b\w*(admit|admission|descriptor|check_shape|validate)\w*\s*\(",
                       re.IGNORECASE)
    branch = re.compile(r"\bif\s*\(.*\b(is_decode|decode_only|for_decode|is_prefill|"
                        r"prefill_only|kDecode|kPrefill)\b")
    findings = []
    for path in (cuda_files() if files is None else files):
        lines = path.read_text().splitlines()
        in_scope, brace = False, 0
        for i, line in enumerate(lines):
            if not in_scope and scope.search(line):
                in_scope, brace = True, line.count("{") - line.count("}")
                continue
            if in_scope:
                brace += line.count("{") - line.count("}")
                if branch.search(line):
                    findings.append(f"{_rel(path)}:{i + 1}: an admission branch on the "
                                    f"CALLER: {line.strip()[:90]}")
                if brace <= 0:
                    in_scope = False
    return findings


def rule_single_value_axis(files=None) -> list[str]:
    """A one-member enumeration is a constant, not a parameter.

    An axis with one legal value costs a field in every signature, a branch in every
    reader and a column in every table, and buys nothing until a second value exists.
    Heuristic: a module-level tuple/list/frozenset named `*_KINDS`, `*_MODES`,
    `*_STRATEGIES` or `*_FLAGS` with exactly one member.
    """
    decl = re.compile(r"^([A-Z_]*(?:KINDS|MODES|STRATEGIES|FLAGS))\s*"
                      r"(?::[^=]+)?=\s*[\(\[\{]([^)\]\}]*)[\)\]\}]")
    findings = []
    for path in (python_files((PYPKG,)) if files is None else files):
        for i, line in enumerate(path.read_text().splitlines()):
            m = decl.match(line)
            if m is None:
                continue
            members = [x for x in m.group(2).split(",") if x.strip()]
            if len(members) == 1:
                findings.append(f"{_rel(path)}:{i + 1}: {m.group(1)} has one member "
                                f"({members[0].strip()}); a one-value axis is a "
                                f"constant")
    return findings


def rule_second_arm_table(files=None) -> list[str]:
    """One enumeration of the arm set: the declaration.

    Heuristic: a module-level name matching `*_ARMS`/`ARM_*` bound to a literal
    container. The arm list is declared once, in Starlark beside its kernel (`arms.bzl`), and the graph generates
    every table a Python reader sees. Two lists of one set is the drift shape this repository has already shipped once.
    """
    decl = re.compile(r"^(\w*ARMS?\w*)\s*(?::[^=]+)?=\s*[\(\[\{]")
    findings = []
    files = python_files((PYPKG, TESTS, ROOT / "tools", ROOT / "measure")) \
        if files is None else files
    for path in files:
        rel = _rel(path)
        for i, line in enumerate(path.read_text().splitlines()):
            m = decl.match(line)
            if m and not line.rstrip().endswith(("()", "[]", "{}")):
                #: the first sentence is the ratchet's key for the baseline's entries: a change to it is a re-key
                #: (docs/guides/tools/lint.md#ratchets), never an edit of the baseline's entries
                findings.append(f"{rel}:{i + 1}: '{m.group(1)}' is a literal arm table outside an `arms.bzl`. "
                                f"The arm list is declared once, in an `arms.bzl`, and the graph generates every "
                                f"table a Python reader sees")
    return findings


def rule_one_body_per_family(files=None) -> list[str]:
    """One body per op family.

    A second body for the case the first does not fit is two kernels to keep correct,
    two to measure and two to ratify, and the case it was written for is a point of
    the one body's own parameter space. Heuristic: two `__global__` kernels whose
    names differ only by an infix (`x_kernel` beside `x_<something>_kernel`).
    """
    #: A REVERSE PASS IS ITS OWN OP, not a second body of the forward's: it computes
    #: different quantities from different inputs and is measured on its own.
    reverse = re.compile(r"_(backward|reverse|bwd)_")
    names: dict[str, tuple[str, int]] = {}
    for path in (cuda_files() if files is None else files):
        for i, line in enumerate(path.read_text().splitlines()):
            m = re.search(r"__global__[^;{]*?\b(\w+_kernel)\s*\(", line)
            if m:
                names[m.group(1)] = (_rel(path), i + 1)
    findings = []
    for name, (path, line) in sorted(names.items()):
        head = name[:-len("_kernel")]
        for other in names:
            if other == name:
                continue
            base = other[:-len("_kernel")]
            if head.startswith(base + "_") and base and not reverse.search(name + "_"):
                findings.append(f"{path}:{line}: '{name}' is a second body beside "
                                f"'{other}' in the same family")
    return findings


def rule_device_switch_is_uniform(files=None) -> list[str]:
    """Every device branch on a geometry field is a `uniform_switch`.

    The four layers R9 asks of a structure branch -- a generated set with a count
    assert, a compile-time exhaustiveness assert, the seam's refusal reading the same
    set, a trapping default with a coverage sweep -- are the primitive's contract and
    are not re-implemented per site. Heuristic: a `switch` on a non-constant inside a
    `__device__`/`__global__` function.
    """
    findings = []
    for path in (cuda_files() if files is None else files):
        lines = path.read_text().splitlines()
        device = False
        for i, line in enumerate(lines):
            if "__device__" in line or "__global__" in line:
                device = True
            m = re.match(r"^\s*switch\s*\(\s*(\w+)\s*\)", line)
            if m and device:
                findings.append(f"{_rel(path)}:{i + 1}: a device switch on "
                                f"'{m.group(1)}' that is not a uniform_switch<Set>")
    return findings


#: THE SWITCH PRIMITIVES' LAYERS (docs/rules/kernels/uniform-switch.md): the tokens each primitive's header must state --
#: the count assert, the exhaustiveness (a member-count assert on the host, the recursion's end on the device), the
#: refusal or the trapping default. A primitive that loses a layer is the switch the rule's four layers are not
SWITCH_LAYERS = {
    "arm_switch": ("static_assert(ArmSet::count", "static_assert(ArmSet::count <= ArmSet::declared",
                   "STD_TORCH_CHECK(hits == 1", "STD_TORCH_CHECK(hits <= 1", "offending_field"),
    "structure_switch": ("static_assert(NA >= 1", "__trap()", "if constexpr (A < NA)"),
}


def rule_switch_keeps_its_layers(files=None) -> list[str]:  #: reserved: the self-test passes its own files
    """Each switch primitive states its layers (docs/rules/kernels/uniform-switch.md): a generated set with a count assert,
    exhaustiveness, a refusal naming what misses (host) or a trapping default (device).

    Heuristic: a header whose name holds `arm_switch` or `structure_switch` contains every token of `SWITCH_LAYERS`. It reads
    tokens, not behaviour: the primitives' own unit tests (tests/unit/test_arm_switch.py, test_structure_switch.py) run
    the refusal and the trap; the seam reading the same set is `rule_every_family_dispatches_through_its_set`.
    """
    findings = []
    for path in (sorted((CSRC / "src" / "common").glob("*_switch.cuh")) if files is None else files):
        for kind, tokens in SWITCH_LAYERS.items():
            if kind in path.name:
                text = path.read_text()
                findings += [f"{_rel(path)}:1: the {kind} primitive no longer states `{t}`: a layer of the switch is gone"
                             for t in tokens if t not in text]
    return findings


def rule_every_family_dispatches_through_its_set(files=None) -> list[str]:  #: reserved: the self-test passes its own files
    """The seam reads the same set as the kernel (docs/rules/kernels/uniform-switch.md): each family an `arms.bzl` declares
    whose kernel the build ships (`bazel/arms.bzl`'s `ARM_FAMILIES`) has a host entry calling `arm_switch<<Family>ArmSet>`
    (`carry_plan` as `CarryPlanArmSet`); a family whose kernel is not built has no host entry.

    Heuristic: the text `arm_switch<CamelFamilyArmSet>` in some file of the scope. A family dispatched by another form is a
    finding.
    """
    texts = [p.read_text() for p in (cuda_files() if files is None else files)]
    families = list(arm_keys())
    if files is None:
        if str(ROOT) not in sys.path:
            sys.path.insert(0, str(ROOT))
        from tools.arm_families import arm_families

        families = [family for family in families if family in arm_families(ROOT)]
    findings = []
    for family in families:
        camel = "".join(part.capitalize() for part in family.split("_"))
        if not any(f"arm_switch<{camel}ArmSet>" in t for t in texts):
            findings.append(f"csrc/fsla/src/{family}/arms.bzl:1: the family "
                            f"'{family}' has no host entry calling arm_switch<{camel}ArmSet>")
    return findings


#: THE WORDS A COMMENT USES WHEN IT IS DESCRIBING A PAST STATE rather than the code.
_HISTORY_WORDS = re.compile(
    r"\b(used to|previously|no longer|formerly|superseded|replaced by|the old |"
    r"old form|it was |we used|deprecated|legacy|now gone|"
    r"had been|instead of the)\b", re.IGNORECASE)

#: A CAMPAIGN OR STAGE IDENTIFIER: ONE DEFINITION, the standards lint's, imported rather
#: than restated. Two regexes for one law is the drift this file exists to catch, one
#: level up: the rule that refuses work codes tree-wide and the rule that refuses them in
#: a comment are the same rule read at two grains, and they cannot be allowed to disagree
#: about what a work code is.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from lint_standards import _NOT_A_WORK_CODE as _NOT_WORK_CODES  # noqa: E402
from lint_standards import _WORK_CODE_RE as _WORK_CODE  # noqa: E402


def rule_comments_describe_the_present(files=None) -> list[str]:
    """A comment in `csrc/` or `fsla/` describes the code AS IT IS.

    A comment about what the code used to be, what it replaced, or which stage changed
    it, is background: it ages into a false statement the moment the next change lands
    (a mirror page outliving its mechanism is the same failure one level up), and a
    reader cannot tell a stale narration from a current one. Background belongs in
    `docs/`; the journal keeps the history.

    Two heuristics, reported separately in the message: a HISTORY PHRASE, and a work
    code (a campaign or stage identifier) standing alone in a comment.
    """
    findings = []
    files = (cuda_files() + python_files((PYPKG,))) if files is None else files
    for path in files:
        for i, line in enumerate(path.read_text().splitlines()):
            stripped = line.strip()
            comment = ""
            if stripped.startswith(("//", "#")):
                comment = stripped
            elif "//" in line and not stripped.startswith("#include"):
                comment = line.split("//", 1)[1]
            elif '"""' in line or "'''" in line:
                comment = line
            if not comment:
                continue
            m = _HISTORY_WORDS.search(comment)
            if m:
                findings.append(f"{_rel(path)}:{i + 1}: a comment describing a past "
                                f"state ({m.group(1).strip()!r}): {stripped[:80]}")
                continue
            for code in (m.group(1) for m in _WORK_CODE.finditer(comment)):
                if _NOT_WORK_CODES.match(code):
                    continue
                findings.append(f"{_rel(path)}:{i + 1}: a comment naming the work code "
                                f"{code!r}: {stripped[:80]}")
                break
    return findings


RULES = {
    "arm_axes": rule_arm_axes,
    "state_float_view": rule_state_float_view,
    "bytes_equal": rule_bytes_equal,
    "one_admission_law": rule_one_admission_law,
    "single_value_axis": rule_single_value_axis,
    "second_arm_table": rule_second_arm_table,
    "one_body_per_family": rule_one_body_per_family,
    "device_switch_is_uniform": rule_device_switch_is_uniform,
    "switch_keeps_its_layers": rule_switch_keeps_its_layers,
    "every_family_dispatches_through_its_set": rule_every_family_dispatches_through_its_set,
    "comments_describe_the_present": rule_comments_describe_the_present,
}

#: `{rule -> (the fixture that MUST fire, the fixture that must NOT)}`. Every rule
#: owns a pair: a rule that has never been shown to fire is a rule nobody knows is
#: connected, and one that has never been shown to stay quiet is a rule nobody can
#: afford to make gating.
FIXTURE_PAIRS = {
    "arm_axes": ("drift_bad.cuh", "drift_ok.cuh"),
    "state_float_view": ("drift_bad.cuh", "drift_ok.cuh"),
    "one_admission_law": ("drift_bad.cuh", "drift_ok.cuh"),
    "one_body_per_family": ("drift_bad.cuh", "drift_ok.cuh"),
    "device_switch_is_uniform": ("drift_bad.cuh", "drift_ok.cuh"),
    "switch_keeps_its_layers": ("drift_arm_switch_bad.cuh", "drift_arm_switch_ok.cuh"),
    "every_family_dispatches_through_its_set": ("drift_host_bad.cpp", "drift_host_ok.cpp"),
    "bytes_equal": ("drift_bad.py", "drift_ok.py"),
    "single_value_axis": ("drift_bad.py", "drift_ok.py"),
    "second_arm_table": ("drift_bad.py", "drift_ok.py"),
    "comments_describe_the_present": ("drift_bad.py", "drift_ok.py"),
}


def self_test() -> int:
    global ARM_DECLARATIONS
    bad = []
    #: the fixtures are written against a key of their own (`fixtures/drift_arms.bzl`), not a family's
    real_declarations, ARM_DECLARATIONS = ARM_DECLARATIONS, [FIXTURES / "drift_arms.bzl"]
    for name, (fires, quiet) in sorted(FIXTURE_PAIRS.items()):
        rule = RULES[name]
        hot = rule([FIXTURES / fires])
        cold = rule([FIXTURES / quiet])
        if not hot:
            bad.append(f"    {name}: did not fire on {fires}")
        if cold:
            bad.append(f"    {name}: fired on {quiet}: {cold}")
    ARM_DECLARATIONS = real_declarations
    #: AND THE FIXTURES MUST NOT REACH THE REAL SCAN. A lint that walks a tree holding
    #: its own deliberate violations reports them as findings; this has happened to
    #: two lints in this directory already, so it is checked rather than remembered.
    for name, rule in sorted(RULES.items()):
        leaked = [f for f in rule() if "lint/fixtures/" in f]
        if leaked:
            bad.append(f"    {name}: its own fixtures leaked into the real scan: "
                       f"{leaked[:2]}")
    if bad:
        print("SELF-TEST FAILED:")
        print("\n".join(bad))
        return 1
    print(f"drift_guards.py --test-fixtures: PASS ({len(FIXTURE_PAIRS)} rules fire on "
          f"their positive fixture and stay quiet on their negative; no rule leaks a "
          f"fixture into the real scan)")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rule", action="append", choices=sorted(RULES),
                    help="run only this rule, repeatable")
    ap.add_argument("--test-fixtures", action="store_true",
                    help="prove each rule fires on its positive fixture and stays "
                         "quiet on its negative")
    a = ap.parse_args()
    if a.test_fixtures:
        return self_test()

    total = 0
    for name in (a.rule or sorted(RULES)):
        findings = RULES[name]()
        total += len(findings)
        print(f"drift_guards[{name}]: {len(findings)} finding(s)")
        for f in findings:
            print(f"  {f}")
    print(f"drift_guards: {total} finding(s) over "
          f"{len(a.rule or RULES)} rule(s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
