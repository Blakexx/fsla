# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""THE CARRY, as a caller reaches it (csrc/fsla/src/carry/carry.cu, docs/specs/kernels/carry.md): every pair whose write
fell in a strictly earlier window than its read, from the state the call enters with -- the inter term of the prefill's
composition (:mod:`fsla.ops.prefill`).

:func:`carry` makes its outputs and the planning launch's workspace, zeroed, before any launch, so nothing sits between
the planning launch and the carry that launches dependent on it (in the stamped variant, the two launches' stamp rows
bound before the first: :func:`fsla.ops._ext.call_passes`); then one extension call checks every operand, refuses
by name each form the kernel does not build (a value width other than 64, rows past 32 bits), runs the planning launch
(:mod:`fsla.ops.carry_plan`) and launches the call's arm (its depth, 1 to 4, its channel share and the card's window).
The output line is fp32 (ruled 2026-11-30). A state handed in (``state_in``) is the box each CTA loads at entry, one
handed out (``state_out``, the same plane for an update in place) the box each stores at exit: planes of the dense
state's page format in its leaf order (:mod:`fsla._state`); a call with neither runs from a zero state and stores none.

Symbols, each at first use: ``B`` batch, ``T`` tokens, ``H`` query heads, ``H_w`` write heads, ``d_v`` value channels.
"""
from __future__ import annotations

import torch

from fsla.ops._ext import call_passes, extension
from fsla.ops.carry_plan import plan_workspace, present_masks

__all__ = ["carry", "sm_clock_ghz"]


def carry(routes, values, masks, density, state_in=None, state_out=None, workspace=None) -> tuple[torch.Tensor, torch.Tensor]:
    """``(num, den)``: fp32 ``[B, T, H, d_v]`` and ``[B, T, H]``, the inter term's sums over each token's reader factor
    ``r`` (:func:`fsla.ops.prefill.readout` divides by it), from ``state_in`` or a zero state. ``routes`` is the
    bundle's :class:`~fsla.routing.factors.RouteFactors` (a level's rows tile-major, its scales head-major), ``values``
    v_proj's raw bf16 ``[B, T, H_w, d_v]``, ``masks`` and ``density`` the prefill's (``fsla.masks_and_density``: a mask
    a (head, level), the density ``[1 + G, D]``); ``state_in`` and ``state_out`` the state's planes ``[B H_w, N / 16,
    page bytes]`` uint8 or None: the stateful prefill's plane (`fsla.engine.prefill_call`), or the oracle's carried
    cells'. ``workspace`` is the planning launch's, zeroed (:func:`fsla.ops.carry_plan.plan_workspace`, the prefill's
    call builds it); None makes one."""
    from fsla._state import level_order

    B, T, H, H_w = routes.batch, routes.tokens, routes.heads, routes.write_heads
    widths = [int(w) for w in routes.topology.widths]
    num = torch.zeros((B, T, H, values.shape[-1]), dtype=torch.float32, device=values.device)
    den = torch.zeros((B, T, H), dtype=torch.float32, device=values.device)
    tensors, slots, masked = present_masks(masks)
    if workspace is None:
        workspace = plan_workspace(widths, masked, (B * H, B * H_w), T, values.device)
    for _ in call_passes():
        extension().carry(tensors, slots, [block.data for block in routes.read], [block.scale for block in routes.read],
                          [block.data for block in routes.write], [block.scale for block in routes.write], widths,
                          values, density, level_order(routes.topology)[-1], list(level_order(routes.topology)),
                          state_in, state_out, workspace, num, den)
    return num, den


def sm_clock_ghz() -> float | None:
    """The SM's effective clock under load, read off the device beside a measurement; None from a binary without the
    probe."""
    fn = getattr(extension(), "sm_clock_ghz", None)
    return None if fn is None else float(fn())
