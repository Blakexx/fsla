#!/usr/bin/env python3
# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""THE LAB KEEPS NO EXPERIMENT THAT NOTHING CONSUMES (KERNEL_STANDARDS section 26 item 2; Blake, 2026-11-30, "evidence, not code"; gating).

An experiment of `measure/lab/experiments/` measures ONE thing and implements no kernel component (Blake, 2026-11-30): it
compiles no header of a kernel's own, outside `common/` (`tools/lab_headers.py`: the includes are followed through the lab's
headers), and the kernels report their own figures. The experiments that still do are PART_HARNESSES, a debt that only
shrinks: each goes when its figures are in its kernel, and an entry that is no longer a part harness is a finding.

An experiment stays while the build, a tool, a test or a data file names it: a rate a tool or a floor reads, a fixture a test
runs. An experiment only the docs cite is evidence, and evidence is its stored record in the data repository, which stays:
the experiment, its page and its build target go, and each citation points at the record. An experiment is CONSUMED when its
name, as a whole word, stands in a tracked file outside `docs/`, other than its own source and pages, the experiments'
directory (an experiment names another in its comments) and the lab package's build file (its settings rows name every
experiment they set). The lint reads the checkout's files; an experiment that is neither consumed nor a part harness of the
debt is a finding.

    bazel test //:lab_consumed
"""
from __future__ import annotations

import re
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))

import lab_headers  # noqa: E402 -- the path insert above must precede it

EXPERIMENTS = "measure/lab/experiments/"
PAGES = "measure/lab/pages/"
#: the library's headers and the lab's own, which an experiment includes
LIBRARY = "csrc/fsla/src"
LAB_HEADERS = "measure/lab"
#: the paths whose mention of an experiment is not a consumer's
NOT_CONSUMERS = ("docs/", EXPERIMENTS, "measure/lab/BUILD.bazel", "tools/lint/lab_consumed.py", "tools/lint/fixtures/")
SKIPPED_DIRS = {".git", "node_modules", "__pycache__"}
#: the experiments that still compile a kernel's own header: each leaves with its figures' move into its kernel, and the list only shrinks
PART_HARNESSES = frozenset({
    "carry_carve", "carry_fetch", "carry_fold", "carry_list", "carry_plan", "carry_read", "carry_skeleton", "carry_supply",
    "decode_step", "entmax_solve", "produce_skeleton",
})


def experiments(files: dict[str, str]) -> list[str]:
    """The experiments of the tree: the stems of the sources under the experiments' directory."""
    return sorted(Path(path).stem for path in files if path.startswith(EXPERIMENTS) and path.endswith(".cu"))


def part_harness(source: str, root: Path) -> bool:
    """Whether `source` compiles a header of a kernel's own: a library header outside `common/`, among its includes and those of the
    lab's headers it includes (`tools/lab_headers.py`, which `tools/lab.py` reads too), over the tree at `root`."""
    return bool(lab_headers.components(source, root / LIBRARY, root / LAB_HEADERS))


def findings(files: dict[str, str], root: Path, debt: frozenset[str] = PART_HARNESSES) -> list[str]:
    """Each experiment that compiles a kernel's own header outside `debt`, each of `debt` that does not, and each that nothing
    consumes, one line each; `files` maps a tracked path of the tree at `root` to its text."""
    consumers = {path: text for path, text in files.items() if not path.startswith(NOT_CONSUMERS)}
    found = []
    for name in experiments(files):
        word = re.compile(rf"(?<![A-Za-z0-9_]){re.escape(name)}(?![A-Za-z0-9_])")
        own = (f"{PAGES}{name}.py", f"{PAGES}{name}_")
        harness = part_harness(files[f"{EXPERIMENTS}{name}.cu"], root)
        if harness != (name in debt):
            found.append(f"{EXPERIMENTS}{name}.cu: " + ("compiles a kernel's own header, and an experiment measures one thing and implements no component: "
                         "the kernel reports its own figures" if harness else "is no part harness: drop it from PART_HARNESSES"))
        if harness:
            continue
        if not any(word.search(text) for path, text in consumers.items() if not path.startswith(own)):
            found.append(f"{EXPERIMENTS}{name}.cu: no build file, tool, test or data file names `{name}` and it compiles no kernel's own header; "
                         f"docs alone cite it, so it is evidence: delete it, its page and its target, and point each citation at its stored record")
    return found


def tree_files(root: Path) -> dict[str, str]:
    """Every text file under `root` that is not in a skipped directory or a Bazel output."""
    files = {}
    for path in sorted(root.rglob("*")):
        parts = path.relative_to(root).parts
        if not path.is_file() or path.is_symlink() or SKIPPED_DIRS & set(parts) or parts[0].startswith("bazel-"):
            continue
        try:
            files["/".join(parts)] = path.read_text()
        except UnicodeDecodeError:
            continue
    return files


def self_test() -> int:
    """A named experiment and a part harness pass; one only the docs, its page, another experiment and the lab's build file name is
    refused, and so is one that compiles the shared primitives alone."""
    tree = {
        f"{EXPERIMENTS}used.cu": "// used", f"{EXPERIMENTS}lone.cu": "// lone", f"{EXPERIMENTS}prefix.cu": "// prefix",
        f"{EXPERIMENTS}harness.cu": '#include "lab_kit.cuh"', f"{EXPERIMENTS}atoms.cu": '#include "common/ops.cuh"',
        "measure/lab/lab_kit.cuh": '#include "carry/body.cuh"', "csrc/fsla/src/carry/body.cuh": "", "csrc/fsla/src/common/ops.cuh": "",
        "docs/lab/lone.md": "lone", f"{PAGES}lone.py": "lone", "measure/lab/BUILD.bazel": '"lone": 4, "prefix": 1',
        f"{EXPERIMENTS}used.cu.copy": "lone", "tools/rate.py": "READS = 'used'", "tools/other.py": "prefix_rows = 1",
    }
    failures = []
    with tempfile.TemporaryDirectory() as scratch:
        for path, text in tree.items():
            (Path(scratch) / path).parent.mkdir(parents=True, exist_ok=True)
            (Path(scratch) / path).write_text(text)
        debt = frozenset({"harness"})
        refused = findings(tree, Path(scratch), debt)
        again = findings({**tree, "tests/unit/test_lone.py": "lab = 'lone'"}, Path(scratch), debt)
        undebted = findings(tree, Path(scratch), frozenset({"harness", "atoms"}))
        unlisted = findings(tree, Path(scratch), frozenset())
    if [line.split(":")[0] for line in refused] != [f"{EXPERIMENTS}atoms.cu", f"{EXPERIMENTS}lone.cu", f"{EXPERIMENTS}prefix.cu"]:
        failures.append(f"the fixture tree's refusals are {refused}")
    if len(undebted) != len(refused) + 1 or "is no part harness" not in undebted[0]:
        failures.append(f"a debt entry that is no part harness is not refused: {undebted}")
    if not any("harness.cu: compiles a kernel's own header" in line for line in unlisted):
        failures.append(f"a part harness outside the debt is not refused: {unlisted}")
    if again != [refused[0], refused[2]]:
        failures.append("a test that names the experiment does not consume it")
    for failure in failures:
        print(f"SELF-TEST FAILED: {failure}", file=sys.stderr)
    if not failures:
        print("lab_consumed.py --test-fixtures: PASS")
    return 1 if failures else 0


def main() -> int:
    if "--test-fixtures" in sys.argv:
        return self_test()
    found = findings(tree_files(ROOT), ROOT)
    for line in found:
        print(f"  {line}")
    print(f"lab_consumed: {len(found)} finding(s)")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
