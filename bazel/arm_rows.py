#!/usr/bin/env python3
# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""A FAMILY'S ARMS AS ITS `arms.bzl` COMMITS THEM (docs/guides/build-graph.md#arms): the family's `arms.bzl` with its generated
block -- `<FAMILY>_ARMS`, one row a line in canonical order, each named by its key, and `<FAMILY>_DOMAINS`, each field's values
over them -- written from the rows file `arms_gen` evaluated the family's matcher into over its kernel's descriptors. A family
with per-arm units needs its rows at load time, so they are committed and held to this output (`committed_file`). The standard
library only.

    arm_rows.py --rows <family>_arm_rows.json --bzl csrc/fsla/src/<family>/arms.bzl \
        --update //csrc/fsla:<family>_arms_update --out <file>
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

#: the generated block's delimiters, each a line of its own
BEGIN, END = "# BEGIN GENERATED: bazel/arm_rows.py", "# END GENERATED: bazel/arm_rows.py"


def block(family: str, key: list[str], arms: list[list[int]], update: str) -> str:
    """The generated block of `family`'s rows (`key`'s fields, `arms` in canonical order)."""
    up = family.upper()
    lines = [
        BEGIN,
        f"#: THE ARMS, GENERATED: what `arms_gen` evaluates the {family} matcher into over its kernel's descriptors "
        "(hardware/kernels/),",
        "#: a row a line in canonical order, its index the row's. Never edited by hand: "
        f"`{update.removesuffix('_update')}` fails when they differ,",
        f"#: `bazel run {update}` writes them",
        f"{up}_ARMS = [",
    ]
    for row in arms:
        named = ", ".join(f"{field}={value}" for field, value in zip(key, row))
        lines.append(f"    [{', '.join(str(v) for v in row)}],  # {named}")
    lines.append("]")
    lines.append("")
    lines.append("#: each field's values over the arms")
    domains = ", ".join(f'"{field}": {sorted({row[i] for row in arms})}' for i, field in enumerate(key))
    lines.append(f"{up}_DOMAINS = {{{domains}}}")
    lines.append(END)
    return "\n".join(lines)


def render(text: str, family: str, key: list[str], arms: list[list[int]], update: str) -> str:
    """`text` (the family's `arms.bzl`) with its generated block replaced; a file with no block, or two, is refused."""
    if text.count(BEGIN) != 1 or text.count(END) != 1 or text.index(BEGIN) > text.index(END):
        raise SystemExit(f"arm_rows: the {family} arms.bzl holds no one generated block ({BEGIN} ... {END})")
    head, rest = text.split(BEGIN, 1)
    _, tail = rest.split(END, 1)
    return head + block(family, key, arms, update) + tail


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rows", type=Path, required=True, help="the rows file arms_gen wrote ({family, key, arms})")
    ap.add_argument("--bzl", type=Path, required=True, help="the family's committed arms.bzl")
    ap.add_argument("--update", required=True, help="the run target that writes the committed file")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    rows = json.loads(a.rows.read_text())
    a.out.write_text(render(a.bzl.read_text(), rows["family"], rows["key"], rows["arms"], a.update))
    return 0


if __name__ == "__main__":
    sys.exit(main())
