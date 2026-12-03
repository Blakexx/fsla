# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""THE CARRY, as a caller reaches it (csrc/fsla/src/carry/carry.cu, docs/specs/kernels/carry.md): every pair whose write
fell in a strictly earlier window than its read, from the state the call enters with -- the inter term of the prefill's
composition (:mod:`fsla.ops.prefill`).

:func:`carry` is the kernel's seam (docs/specs/interface/two-contracts.md): it pads the values with zero channels to the
stored width ``DV`` (``d_v`` to its 32-channel group, the state's, :func:`fsla._state.stored_width`) and hands back
``num``'s first ``d_v`` channels, so the kernel sees only its exact shape. It makes its outputs and the planning launch's
workspace, zeroed, before any launch, so nothing sits between the planning launch and the carry that launches dependent
on it (in the stamped variant, the two launches' stamp rows bound before the first: :func:`fsla.ops._ext.call_passes`);
then one extension call checks every operand, refuses by name each form the kernel does not build (a value width off the
32-channel group, rows past 32 bits), runs the planning launch (:mod:`fsla.ops.carry_plan`) and launches the arm the
carry's matcher picks from the call's descriptor (its depth, 1 to 4, its channel share -- ``DV`` matched 1:1 up to 64, a
wider head in slices of 64 --, the card's window and its state's form), refusing operands of another form. The output
line is fp32 (ruled 2026-11-30). A state handed in (``state_in``) is the box each CTA loads at entry, one handed out
(``state_out``, the same plane for an update in place) the box each stores at exit: planes of the dense state's page
format in its leaf order (:mod:`fsla._state`); a call with neither runs from a zero state and stores none.

Symbols, each at first use: ``B`` batch, ``T`` tokens, ``H`` query heads, ``H_w`` write heads, ``d_v`` value channels,
``DV`` the stored width.
"""
from __future__ import annotations

import torch

from fsla.ops._ext import call_passes, extension
from fsla.ops.carry_plan import plan_workspace, present_masks
from fsla.ops.padding import pad_v, slice_y

__all__ = ["carry", "sm_clock_ghz"]


def carry(routes, values, masks, density, descriptor, state_in=None, state_out=None,
          workspace=None) -> tuple[torch.Tensor, torch.Tensor]:
    """``(num, den)``: fp32 ``[B, T, H, d_v]`` and ``[B, T, H]``, the inter term's sums over each token's reader factor
    ``r`` (:func:`fsla.ops.readout.readout` applies it), from ``state_in`` or a zero state. ``routes`` is the
    bundle's :class:`~fsla.routing.factors.RouteFactors` (a level's rows tile-major, its scales head-major), ``values``
    v_proj's raw bf16 ``[B, T, H_w, d_v]``, ``masks`` and ``density`` the prefill's (``fsla.masks_and_density``: a mask
    a (head, level), the density ``[1 + G, D]``); ``state_in`` and ``state_out`` the state's planes ``[B H_w, N / 16,
    page bytes]`` uint8 or None: the stateful prefill's plane (`fsla.engine.prefill_call`), or the oracle's carried
    cells'. ``workspace`` is the planning launch's, zeroed (:func:`fsla.ops.carry_plan.plan_workspace`, the prefill's
    call builds it); None makes one. ``descriptor`` is the call's (:class:`fsla.ops.descriptor.Descriptor`, the prefill's:
    `fsla.engine.prefill_call.descriptor_of`), whose arm the planning launch's and the carry's matchers pick. ``num`` is a
    view of the first ``d_v`` channels of the ``DV``-wide sums."""
    from fsla._state import level_order, stored_width

    B, T, H, H_w = routes.batch, routes.tokens, routes.heads, routes.write_heads
    widths = [int(w) for w in routes.aligned_topology.widths]  # the data format the kernel reads
    d_v = int(values.shape[-1])
    values = pad_v(values, stored_width(d_v)).contiguous()
    num = torch.zeros((B, T, H, values.shape[-1]), dtype=torch.float32, device=values.device)
    den = torch.zeros((B, T, H), dtype=torch.float32, device=values.device)
    tensors, slots, masked = present_masks(masks)
    if workspace is None:
        workspace = plan_workspace(widths, masked, (B * H, B * H_w), T, values.device)
    for _ in call_passes():
        extension().carry(tensors, slots, [block.data for block in routes.read], [block.data for block in routes.write],
                          [block.scale for block in routes.write], widths, values, density,
                          level_order(routes.topology)[-1], list(level_order(routes.topology)), state_in, state_out,
                          workspace, num, den, list(descriptor.words))
    #: a padded head's view only: no stream operation follows the launch where the head is its stored width (the prefill's next
    #: launch is the intra's, dependent on it)
    return (num if d_v == num.shape[-1] else slice_y(num, d_v)), den


def sm_clock_ghz() -> float | None:
    """The SM's effective clock under load, read off the device beside a measurement; None from a binary without the
    probe."""
    fn = getattr(extension(), "sm_clock_ghz", None)
    return None if fn is None else float(fn())
