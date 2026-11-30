# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""THE CARRY, as a caller reaches it (csrc/fsla/src/carry/carry.cu, docs/internals/carry/carry.md): every pair whose write fell in a strictly
earlier window than its read, from a zero state -- the inter term of the prefill's composition (:mod:`fsla.ops.prefill`).

:func:`carry` makes its outputs and the planning launch's workspace, zeroed, before any launch, so nothing sits between the planning launch and
the carry that launches dependent on it; then one extension call checks every operand, refuses by name each form the kernel does not build (a
depth other than 2, a value width other than 64, rows past 32 bits), runs the planning launch (:mod:`fsla.ops.carry_plan`) and launches the carry.
A plan that chooses the f16 output line is refused on the device (the line is not built). A state handed in or out is not built: the op takes none.

Symbols, each at first use: ``B`` batch, ``T`` tokens, ``H`` query heads, ``H_w`` write heads, ``d_v`` value channels.
"""
from __future__ import annotations

import torch

from fsla.ops._ext import extension
from fsla.ops.carry_plan import plan_workspace, present_masks

__all__ = ["carry", "sm_clock_ghz"]


def carry(routes, values, masks, density) -> tuple[torch.Tensor, torch.Tensor]:
    """``(num, den)``: fp32 ``[B, T, H, d_v]`` and ``[B, T, H]``, the inter term's sums over each token's reader factor ``r``
    (:func:`fsla.ops.prefill.readout` divides by it), from a zero state. ``routes`` is the bundle's
    :class:`~fsla.routing.factors.RouteFactors` (a level's rows tile-major, its scales head-major), ``values`` v_proj's raw bf16
    ``[B, T, H_w, d_v]``, ``masks`` and ``density`` the prefill's (``fsla.masks_and_density``: a mask a (head, level), the density
    ``[1 + G, D]``)."""
    from fsla._state import level_order

    B, T, H, H_w = routes.batch, routes.tokens, routes.heads, routes.write_heads
    widths = [int(w) for w in routes.topology.widths]
    num = torch.zeros((B, T, H, values.shape[-1]), dtype=torch.float32, device=values.device)
    den = torch.zeros((B, T, H), dtype=torch.float32, device=values.device)
    tensors, slots, masked = present_masks(masks)
    workspace = plan_workspace(widths, masked, (B * H, B * H_w), T, values.device)
    extension().carry(tensors, slots, [block.data for block in routes.read], [block.scale for block in routes.read],
                      [block.data for block in routes.write], [block.scale for block in routes.write], widths, values,
                      density, level_order(routes.topology)[-1], workspace, num, den)
    return num, den


def sm_clock_ghz() -> float | None:
    """The SM's effective clock under load, read off the device beside a measurement; None from a binary without the
    probe."""
    fn = getattr(extension(), "sm_clock_ghz", None)
    return None if fn is None else float(fn())
