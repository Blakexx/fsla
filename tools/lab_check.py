# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""THE LAB'S CHECKS AS GRAPH ACTIONS (bazel/lab.bzl's `lab_experiment`, docs/internals/tools/lab.md#graph): the SASS checker, the
toolkit notices' ledger and the experiment's declarations, over the files the experiment's target built -- what a lab row holds an
experiment to before it measures (every row action takes the verdict as an input). A unit's check (`--unit K`) reads that unit's files alone, so each kernel an experiment parts out
(`kernel_units`) is checked by an action of its own, and writes the unit's kernels; the experiment's check reads those and checks what
is of the experiment whole (`lab.experiment_check`). A refusal fails the build, in the lab's own words; a pass writes the verdict.

    lab_check.py --built DIR --experiment NAME --arch sm_90a --expect FILE --unit K --verdict OUT
    lab_check.py --built DIR --experiment NAME --arch sm_90a --expect FILE --checked UNIT_VERDICT... --verdict OUT
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).absolute().parent))
import lab  # noqa: E402 -- path insert must precede this import


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--built", type=Path, required=True, help="the directory of the target's outputs")
    ap.add_argument("--experiment", required=True)
    ap.add_argument("--arch", required=True)
    ap.add_argument("--expect", type=Path, required=True, help="what the binary states (`<binary> --expect`), as the graph read it")
    ap.add_argument("--verdict", type=Path, required=True)
    which = ap.add_mutually_exclusive_group(required=True)
    which.add_argument("--unit", type=int, help="the unit whose kernels are checked: 0 the host's, k the kernel unit k")
    which.add_argument("--checked", type=Path, nargs="+", help="every unit's verdict: the experiment whole is checked")
    a = ap.parse_args()
    built = lab.Built(a.built, a.experiment, a.arch, unit=a.unit)
    lab.STATED[built.binary] = [json.loads(line) for line in a.expect.read_text().splitlines()]
    expected = lab.expectations(built.binary)
    if a.unit is not None:
        table = lab.kernels(built)
        failures, stepped = lab.unit_check(built, table, expected)
        verdict = json.dumps({"kernels": list(table), "stepped": stepped}, indent=1) + "\n"
    else:
        units = [json.loads(path.read_text()) for path in a.checked]
        failures = lab.experiment_check(built, expected, [k for u in units for k in u["kernels"]],
                                        [k for u in units for k in u["stepped"]])
        verdict = f"{a.experiment} {a.arch}: the SASS is what it measures; no notice the ledger refuses\n"
    if failures:
        print(f"lab: {a.experiment} REFUSED -- its SASS is not what it measures:", *failures, sep="\n  ")
        return 1
    a.verdict.write_text(verdict)
    return 0


if __name__ == "__main__":
    sys.exit(main())
