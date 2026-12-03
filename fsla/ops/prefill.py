# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""THE PREFILL COMPOSITION: one segment's kernels over the bundle and the readout that joins them.

THE KERNELS ARE ONE OPERATOR on one window grid: the carry computes every pair whose write fell in a strictly earlier
window than its read, the intra every pair inside one window. Together they are the whole recurrence, no pair counted
twice and none dropped (`tests/oracle/test_carry_vs_oracle.py`'s decomposition test states it in fp64).

THE CALL'S LAUNCHES, in order on the caller's stream, nothing between them (:func:`prefill`):

1. THE PLANNING LAUNCH (:mod:`fsla.ops.carry_plan`): the plan's record and the range words into the call's workspace; 2.
THE CARRY (:func:`fsla.ops.carry.carry`), dependent on it (programmatic dependent launch,
docs/specs/kernels/planning-launch.md): from the state the call enters with, its sums reduced into the planes and its
state stored at exit; 3. THE INTRA (:func:`fsla.ops.intra.intra`), dependent on the carry, stream-style
(docs/specs/kernels/intra.md#own-kernel): every carry CTA lets it launch at its entry, so it starts once the carry's
CTAs have, on the SMs the carry leaves, and its sums are reduced into the same fp32 planes (the same format,
docs/specs/kernels/intra.md#same-plane). It reads nothing the carry writes; 4. THE READOUT
(:func:`fsla.ops.readout.readout`, docs/specs/kernels/intra.md#readout), after both in the stream's order: ``y`` in bf16
from the planes.

The planes and the workspace are zeroed and ``y`` made before the first launch. The stamped variant runs the launches'
host halves twice (:func:`fsla.ops._ext.call_passes`): every launch's stamp rows are bound before the first launch, so
nothing sits between them there either.

THE UNITS. Every kernel leaves each token's READER FACTOR ``r`` (its read levels' scales,
:func:`fsla.ops.readout.reader_factor`) out of its sums, and the readout applies it once: ``y = num / (den + eps / r)``
is the defined readout exactly.

Symbols, each at first use: ``B`` batch, ``T`` tokens, ``H`` query heads, ``H_w`` write heads, ``d_v`` value channels.
"""
from __future__ import annotations

import torch

from fsla.ops._ext import call_passes
from fsla.ops.carry import carry
from fsla.ops.carry_plan import plan_workspace, present_masks
from fsla.ops.intra import intra
from fsla.ops.readout import reader_factor, readout

__all__ = ["MAX_VALUE_WIDTH", "VALUE_PIECE", "op_value_width", "prefill", "reader_factor"]

#: THE OP'S VALUE-WIDTH LAW (docs/specs/interface/two-contracts.md#unaligned-edge): ``d_v`` a whole number of its kernels'
#: 8-channel pieces (a value line's 16 bytes at stride ``d_v``), up to 128; any other is refused by name
VALUE_PIECE = 8
MAX_VALUE_WIDTH = 128


def op_value_width(d_v: int) -> int:
    """The width a caller that pads hands the op for its ``d_v``: ``d_v`` rounded up to the op's 8-channel piece."""
    return -(-int(d_v) // VALUE_PIECE) * VALUE_PIECE


def prefill(launch) -> torch.Tensor:
    """``launch`` is the :class:`fsla.engine.plan.PrefillLaunch`. ``y``: bf16 ``[B, T, H, d_v]`` at the values'
    width, the readout of the carry's and the intra's sums reduced into the same planes: the planning launch and the
    carry dependent on it (from ``state_in``, stored into ``state_out``), the intra dependent on the carry, then the
    readout."""
    ops = launch.operands
    routes = ops.routes
    y = torch.empty((routes.batch, routes.tokens, routes.heads, ops.values.shape[-1]), dtype=torch.bfloat16,
                    device=ops.values.device)
    for _ in call_passes():
        num, den = carry(routes, ops.values, ops.masks, ops.density, launch.descriptor, state_in=ops.state_in,
                         state_out=ops.state_out, workspace=launch.workspace.buffer)
        intra(routes, ops.values, num, den, launch.descriptor, dependent=True)
        readout(num, den, routes, y, launch.descriptor)
    return y


def _build_workspace(descriptor, routes, masks) -> torch.Tensor:
    """THE WORKSPACE of a prefill call, laid out by the prefill launch function (``common/plan/carry_plan.h``): one CUDA
    uint8 buffer, zeroed, of the size the layout states for the call's levels, its masked level-sides, its batch-heads
    and its tokens -- the planning launch's record and range words, which the carry reads. It is the op's own and
    internal to the call; the intra needs none. ``descriptor`` is the call's; the buffer is on the rows' device."""
    del descriptor
    _tensors, _slots, masked = present_masks(masks)
    widths = [int(w) for w in routes.aligned_topology.widths]  # the data format the kernel reads
    heads = (routes.batch * routes.heads, routes.batch * routes.write_heads)
    return plan_workspace(widths, masked, heads, routes.tokens, routes.device)
