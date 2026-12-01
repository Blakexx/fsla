# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""THE L2 FETCH GRAIN, the caller's opt-in (docs/specs/interface/l2-fetch-grain.md, docs/specs/interface/l2-fetch-grain.md).

The device's L2 fetches from memory in blocks of ``cudaLimitMaxL2FetchGranularity`` bytes, 64 by default. A scattered
read of a few bytes moves the whole block, so a decode step's scattered leaves move fewer bytes at a 32-byte grain
(docs/internals/decode/decode_floor.md). The limit is PROCESS-WIDE -- every kernel the process launches on the device
fetches at it, fsla's and every other library's -- so no op ever sets it: a caller opts in once with
:func:`set_l2_fetch_grain`, and decode's step reads the grain in force (:func:`l2_fetch_grain`) into its descriptor,
where its floor and prediction price the step's bytes at that grain (Blake, 2026-11-29).
"""
from __future__ import annotations

import torch

from fsla.ops._ext import device_index, extension

__all__ = ["GRAINS", "l2_fetch_grain", "set_l2_fetch_grain"]

#: the grains the limit takes, in bytes
GRAINS = (32, 64, 128)


def l2_fetch_grain(device: int | torch.device | None = None) -> int:
    """The L2 fetch grain in force on ``device`` (the current CUDA device when ``None``), in bytes."""
    return int(extension().l2_fetch_grain(device_index(device)))


def set_l2_fetch_grain(bytes: int) -> None:  # noqa: A002 -- the ruled spelling, fsla.set_l2_fetch_grain(bytes)
    """SET THE PROCESS-WIDE L2 FETCH GRAIN to ``bytes`` (32, 64 or 128) on every visible device, once, before the
    calls it is meant for: every kernel the process launches after it fetches at that grain, not fsla's alone."""
    if type(bytes) is not int or bytes not in GRAINS:
        raise ValueError(f"the L2 fetch grain is one of {GRAINS} bytes, got {bytes!r}")
    ext = extension()
    for index in range(torch.cuda.device_count()):
        ext.set_l2_fetch_grain(bytes, index)
