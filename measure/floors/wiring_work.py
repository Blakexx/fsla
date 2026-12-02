# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""The floor gate's own test kernel's work function (bazel/floor.bzl's `kernel_floor`, docs/guides/floors.md):
a kernel of one role that reads 1 MiB from HBM a token of its cell, no kernel of the tree's."""
from __future__ import annotations

#: the bytes the test kernel reads a token
TOKEN_BYTES = 1 << 20


def work(descriptor: dict, cell: dict) -> dict:
    """The test kernel's work on `cell` (a central cell's facts): `warpline-work/1`, its amounts computed. The descriptor (the
    kernel's, `{}` where none is given) is none the test kernel has."""
    del descriptor
    return {"format": "warpline-work/1", "kernel": r"^fsla::floor_wiring\(",
            "about": "the floor gate's own test: 1 MiB from HBM a token of its cell",
            "phases": [{"role": "reader", "phase": "phase.read", "work": {"hbm": {"read": cell["tokens"] * TOKEN_BYTES}}}]}
