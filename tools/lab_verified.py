# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""KERNEL_STANDARDS SECTION 29'S OUTPUT-CHECK RULE FOR A LAB ROW, the one statement both readers of an experiment's checks hold
it to: the plain run (`tools/lab.py`'s `unverified`, over its results and its timed rows) and the timing session's entry
executor (`measure/lab/entry.py`, over the one timed row it sets up). Standard library only: the entry's bundle carries
this file and nothing else of the tools."""
from __future__ import annotations


def unverified(checks: list[dict], names: list[str]) -> list[str]:
    """The variants whose outputs failed their check (`Bench::check`), and each of `names` (a result, a
    timed row) with neither a check nor a stated reason for none (`Bench::unchecked`): a row belongs to the variant whose
    label it starts with."""
    bad = [f"{c['variant']}: {c['detail']}" for c in checks if c["lab"] == "check" and not c["ok"]]
    covered = [c["variant"] for c in checks]
    return bad + [f"{name}: no output check" for name in names if not any(name.startswith(v) for v in covered)]


__all__ = ["unverified"]
