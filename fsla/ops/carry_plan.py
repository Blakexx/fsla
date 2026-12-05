# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""THE CARRY'S PLANNING LAUNCH, its Python face (csrc/fsla/src/carry_plan/carry_plan.cu,
docs/specs/kernels/planning-launch.md).

:func:`plan_carry` runs the planning launch over a call -- one grid: its first CTA builds the call's cell from the density and
runs the carve's search (the work function's, ``csrc/fsla/src/common/plan/carry_work.h``), writing the PLAN'S RECORD (the box,
the folds' half, each side's execution tile, the binding stream); its other CTAs, the writers, OR each read head's and the
write side's mask words into the RANGE WORDS of its side's batch-heads (a read head's are its query heads', head-major: no OR
across heads) at the record's tile on that level -- into one uint8 workspace at the layout of
``csrc/fsla/src/common/plan/carry_plan.h`` (docs/specs/kernels/planning-launch.md). The carry launches dependent on it
(programmatic dependent launch) and reads both (:func:`fsla.ops.carry.carry`). :func:`read_plan` is the record as the host
reads it back, for tests and tools: the host never reads it on a call's path.

:func:`plan_workspace` is the planner's host-only size (``carry_plan_bytes``, ``csrc/fsla/src/common/plan/environment.cu``)
and needs no kernel.
"""
from __future__ import annotations

import struct

import torch

from fsla.ops._ext import device_index, extension
from fsla.routing.masks import PREFILL, Masks

__all__ = ["plan_carry", "plan_workspace", "present_masks", "read_plan"]

#: a density's levels at most (`plan::kCarryMaxLevels`): a (row, level)'s slot is `row * LEVELS + level`, read head `g`'s row
#: `g`, the write side's `G`
LEVELS = 4
#: THE RECORD'S FORM (`plan::CarryPlan`): four int32 a level for the box, the folds' half, the fold's tile and the readout's;
#: the binding cycles (float64); the binding stream, the levels and the read heads (int32)
_RECORD = struct.Struct("<16id3i")
_STREAMS = ("tensor", "shared_read", "shared_write", "issue", "l2_shared", "reduce", "port")


def plan_carry(masks: Masks, density: torch.Tensor, widths, heads, tokens: int, inner: int, dv: int,
               descriptor) -> torch.Tensor:
    """The workspace the planning launch wrote for ``masks``: uint8 on the density's device, ``carry_plan_bytes`` long, zeroed
    when made (the record's flag words must be zero before a call, and every call leaves them so). ``widths`` are the digits of
    each of the call's levels; ``heads`` is ``(read batch-heads, write batch-heads)``, 1 to 8 read heads a write head;
    ``tokens`` the call's tokens a head; ``inner`` the state's storage-innermost level (0-based); ``dv`` the arm's channel
    share (the host's, `prefill_channel_share`: 32 or 64; the search prices 8 to 64). The writers are the launch's default (the
    fewest items a writer the card allows beside the search, at the fewest writers that hold them; the op's ``writers``
    argument, -1 here). A present mask is int32 ``[B, H_w, ceil(tokens / 32), width]``, one a (head, level); ``density`` is
    ``[1 + G, D]``; the op checks them against all of these. The window is the card's, which the op derives from the density's
    device. ``descriptor`` is the call's (:class:`fsla.ops.descriptor.Descriptor`, the prefill's), whose arm the planning
    launch's matcher picks: its depth must be the density's."""
    if masks.consumer != PREFILL:
        raise ValueError(f"the planning launch is the prefill's: the masks are {masks.consumer!r}-layout, not {PREFILL!r}")
    if not density.is_cuda:
        raise ValueError("the planning launch runs on a card: the density is on the host")
    if len(heads) != 2:
        raise ValueError(f"heads is (read batch-heads, write batch-heads), got {tuple(heads)}")
    tensors, slots, masked = present_masks(masks)
    widths = [int(w) for w in widths]
    heads = [int(h) for h in heads]
    workspace = plan_workspace(widths, masked, heads, tokens, density.device)
    extension().carry_plan(tensors, slots, widths, heads, int(tokens), int(inner), int(dv), -1, density, workspace,
                           list(descriptor.words))
    return workspace


def present_masks(masks: Masks) -> tuple[list[torch.Tensor], list[int], list[int]]:
    """``(tensors, slots, masked)``: the present (head, level) masks, each one's slot (``row * LEVELS + level``, read head
    ``g``'s row ``g``, the write side's ``G``) and each side's masked levels as bits (the read side's the OR of its heads'), as
    the planning launch takes them."""
    present = [(row * LEVELS + level, masks.entry(row, level))
               for row in range(masks.G + 1) for level in range(len(masks.write)) if masks.entry(row, level) is not None]
    rows = [
        sum(1 << level for level in range(len(masks.write)) if masks.entry(row, level) is not None)
        for row in range(masks.G + 1)
    ]
    read = 0
    for bits in rows[:-1]:
        read |= bits
    return [mask for _, mask in present], [slot for slot, _ in present], [read, rows[-1]]


def plan_workspace(widths, masked, heads, tokens: int, device) -> torch.Tensor:
    """The planning launch's workspace for a call's shape: uint8, ``carry_plan_bytes`` long on ``device``, zeroed (the record's
    flag words are zero before a call, and every call leaves them so)."""
    device = torch.device(device)
    size = int(
        extension().carry_plan_bytes(
            [int(w) for w in widths], [int(m) for m in masked], [int(h) for h in heads], int(tokens), device_index(device)
        )
    )
    return torch.zeros(size, dtype=torch.uint8, device=device)


def read_plan(workspace: torch.Tensor) -> dict:
    """The plan's record from a workspace, as a dict: ``box``, ``fold_box``, ``fold_tile`` and ``read_tile`` (a level's extent
    in digits each, the call's levels), ``cycles``, ``stream`` (its name), ``levels``, ``read_heads``."""
    raw = bytes(workspace[:_RECORD.size].cpu().tolist())
    v = _RECORD.unpack(raw)
    levels = v[18]
    return {
        "box": list(v[0:levels]),
        "fold_box": list(v[4 : 4 + levels]),
        "fold_tile": list(v[8 : 8 + levels]),
        "read_tile": list(v[12 : 12 + levels]),
        "cycles": v[16],
        "stream": _STREAMS[v[17]],
        "levels": levels,
        "read_heads": v[19],
    }
