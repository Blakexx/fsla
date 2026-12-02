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
docs/specs/kernels/intra.md#same-plane). It reads nothing the carry writes.

The planes and the workspace are zeroed before the first launch; the readout (:func:`readout`) runs after them in the stream's
order. The stamped variant runs the launches' host halves twice (:func:`fsla.ops._ext.call_passes`): every launch's stamp
rows are bound before the first launch, so nothing sits between them there either.

THE UNITS. Every kernel leaves each token's READER FACTOR ``r`` (its read levels' scales) out of its sums, and the
readout divides by it (:func:`readout`): ``y = num / (den + eps / r)`` is the defined readout exactly.

Symbols, each at first use: ``B`` batch, ``T`` tokens, ``H`` query heads, ``H_w`` write heads, ``d_v`` value channels.
"""
from __future__ import annotations

import torch

from fsla.ops._ext import call_passes
from fsla.ops.carry import carry
from fsla.ops.carry_plan import plan_workspace, present_masks
from fsla.ops.intra import intra

__all__ = ["prefill", "reader_factor", "readout"]


def prefill(launch) -> tuple[torch.Tensor, torch.Tensor]:
    """``launch`` is the :class:`fsla.engine.plan.PrefillLaunch`. ``(num, den)``: fp32 ``[B, T, H, d_v]`` and ``[B, T,
    H]`` over ``r`` (:func:`readout` divides by it), the carry's and the intra's reduced into the same planes: the
    planning launch and the carry dependent on it (from ``state_in``, stored into ``state_out``), then the intra
    dependent on the carry."""
    ops = launch.operands
    for _ in call_passes():
        num, den = carry(ops.routes, ops.values, ops.masks, ops.density, state_in=ops.state_in, state_out=ops.state_out,
                         workspace=launch.workspace.buffer)
        intra(ops.routes, ops.values, num, den, dependent=True)
    return num, den


def _build_workspace(descriptor, routes, masks) -> torch.Tensor:
    """THE WORKSPACE of a prefill call, laid out by the prefill launch function (``common/plan/carry_plan.h``): one CUDA
    uint8 buffer, zeroed, of the size the layout states for the call's levels, its masked level-sides, its batch-heads
    and its tokens -- the planning launch's record and range words, which the carry reads. It is the op's own and
    internal to the call; the intra needs none. ``descriptor`` is the call's; the buffer is on the rows' device."""
    del descriptor
    _tensors, _slots, masked = present_masks(masks)
    widths = [int(w) for w in routes.topology.widths]
    heads = (routes.batch * routes.heads, routes.batch * routes.write_heads)
    return plan_workspace(widths, masked, heads, routes.tokens, routes.device)


def reader_factor(routes) -> torch.Tensor:
    """``[BH, L]``: each token's read scales multiplied -- the per-token factor the kernels leave out of ``num`` and
    ``den``; the scales head-major ``[B, H, T]``, so a view of the product
    (data:records/fsla/measure/lab/reader_factor.run/20261129T184906Z-509867-9e22fe6d/output.json)."""
    scales = routes.scales("read")
    r = scales[0]
    for scale in scales[1:]:
        r = r * scale
    return r.reshape(routes.batch * routes.heads, routes.tokens)


def readout(num: torch.Tensor, den: torch.Tensor, routes) -> torch.Tensor:
    """THE READOUT, ``y = num / (den + eps)`` of the full sums, ``[B, T, H, d_v]`` fp32, from the kernels' planes
    ``num`` ``[B, T, H, d_v]`` and ``den`` ``[B, T, H]``. The kernels' sums leave out each token's reader factor ``r``
    (it cancels in the ratio), so the floor divides by it: ``num' / (den' + eps / r)`` is the defined readout exactly,
    and a token that reads nothing (``r = 0``) reads zero."""
    from fsla.ops.constants import READOUT_EPS

    r = reader_factor(routes).reshape(routes.batch, routes.heads, routes.tokens).transpose(1, 2)
    return num / (den + READOUT_EPS / r).unsqueeze(-1)
