# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""THE PINNED DATA: the data repository (fsla-results) at the ONE commit this tree pins (MODULE.bazel's `environment.data`, the
repository `@fsla_data`), where every record a doc cites (`data:records/...`) and a tool reads lives. The graph hands its root
to what reads it as `FSLA_DATA`: the run targets of the tools that read compiled code (bazel/defs.bzl's `checker_run`), and the
checks and tiers that read a record (`repos`). docs/guides/measurement.md#the-data.
"""
from __future__ import annotations

import os
from pathlib import Path

#: the handoff that names the pinned data's root (tools/dev_config.py's HANDOFFS)
VARIABLE = "FSLA_DATA"
#: how a doc names a file of the pinned data: `data:records/<label path>/<run>/output.json`
PREFIX = "data:"


def root() -> Path:
    """The pinned data's root, as the graph handed it."""
    value = os.environ.get(VARIABLE)
    if not value:
        raise SystemExit(f"{VARIABLE} is unset: run this through its Bazel target, which hands it the pinned data "
                         "(@fsla_data, MODULE.bazel's `environment.data`)")
    return Path(value)
