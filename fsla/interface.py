# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""The public op.

    prefill(routes, values, masks, density, *, state=None, decay=None) -> (y, state)

That is the whole functional surface. It is linear attention's contract with the feature map named: ``routes`` is the
``(q, k)`` pair AFTER the map -- a :class:`~fsla.routing.factors.RouteFactors` bundle -- ``values`` is the value stream
RAW, ``v_proj``'s bf16 ``[B, T, H_w, d_v]`` output as it is -- ``masks`` is the DATA beside the rows, like attention's
mask (:class:`~fsla.routing.masks.Masks`: a bit a (head, level), digit and token; a bit of 0 is the caller's guarantee
that the row is zero; a (head, level)'s mask may be ABSENT, ``None``, and ABSENT MEANS DENSE: every digit of every token
live), ``density`` is how full each level is for each head (a uint8 ``[1 + G, D]``, a byte ``b`` the share ``(b + 1) /
256``, 255 for every aligned digit live), the ``state`` is its own argument, in and out, and ``decay`` is the recurrence dial:
the data changes the mathematics. The call carries only its inputs: it builds its own validated descriptor from the
bundles, the dial, the state and the operands' device, and the workspace it passes around inside
(docs/specs/interface/op.md).

ONE SEGMENT a call: the op runs the prefill call (:mod:`fsla.engine.prefill_call`)
over the segment it is handed and continues the state it is handed. Splitting a long
sequence into segments is the LAYER's (:class:`fsla.FSLA`), because only the layer can
bound the projections as well as the op. The op is forward-only until the native
backward is rebuilt, and refuses a gradient by name; the fp64 oracle
(:mod:`fsla.ops.naive`) remains the executable spec.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from fsla._state import FSLAState
from fsla.engine.facts.operands import operands_of, requires_backward
from fsla.engine.types import BackwardNotImplemented

if TYPE_CHECKING:
    from fsla.routing.factors import RouteFactors
    from fsla.routing.masks import Masks
    from fsla.routing.types import DecayConfig

__all__ = [
    "BackwardNotImplemented",
    "operands_of",
    "prefill",
    "requires_backward",
]


def prefill(
    routes: RouteFactors,
    values: torch.Tensor,
    masks: Masks,
    density: torch.Tensor,
    *,
    state: FSLAState | None = None,
    decay: DecayConfig = None,
) -> tuple[torch.Tensor, FSLAState | None]:
    """Run FSLA over one segment: ``(y, state)``.

    ``routes``: a :class:`~fsla.routing.factors.RouteFactors`; ``values``: the raw bf16 ``[B, T, H_w, d_v]`` values with
    the write side's ``[B, T, H_w]``; ``masks``: the PREFILL-layout :class:`~fsla.routing.masks.Masks` the producer
    emitted beside them (validated for shape and dtype, never values; a bit of 0 is YOUR GUARANTEE that the entry's row
    is zero, a bit of 1 guarantees nothing). A (head, level)'s entry is its mask tensor or ABSENT (``None``), and ABSENT
    MEANS DENSE: every digit of every token is live there. A (head, level) whose activation cannot make exact zeros
    (softmax today) gets NO mask from the library's producer and helpers and the density byte of its logical over its aligned width; one that can make
    zeros (entmax, an opaque level) always gets its mask, however dense its data turns out; an absent entry's density
    byte is its logical over its aligned width (its supplier's duty, unchecked: the dense flag is the byte), and the call reads nothing back to the
    host; ``density``: a ``torch.uint8`` tensor ``[1 + G, D]`` on the rows' device, rows ``0 .. G - 1`` the read heads
    and row ``G`` the write side, an entry a level -- a byte ``b`` for the share ``(b + 1) / 256`` of the level's digits
    a token is live on, over the aligned width, 255 every digit and 0 one in 256 (:func:`fsla.masks_and_density` and
    :func:`fsla.density_of_masks` build it). The call checks its type, shape, dtype and device and NOTHING about its
    values (every byte is a valid density); it is carried with the call's other inputs to where the prefill's kernels
    read it, to choose how the work is laid out. The planning launch reads it to lay the carry's work out and the
    reference path does not use it: as a fact of the contract, the density changes no defined result. ``state``:
    ``None`` for a stateless call, or a :class:`~fsla.FSLAState` constructed for this call's routing and shape
    (:func:`fsla.dense_state`), which the call continues in place; ``decay``: the recurrence dial, or ``None``. Returns
    ``y: [B, T, H, d_v]`` bf16 and the SAME state object, mutated in place (``None`` when the call was stateless).

    ``d_v`` is the caller's and never padded: the kernels read ``values`` and write ``y`` at stride ``d_v``, any tile
    padding inside their CTAs (docs/specs/interface/two-contracts.md). A call outside the built envelope -- a CPU operand,
    decay, a topology or a value width no built arm carries (``d_v`` off the kernels' 8-channel piece among them) --
    RAISES, naming the clause. A gradient
    raises too, until the native backward is rebuilt.
    """
    from fsla.engine.prefill_call import PrefillContext, descriptor_of, validate_context

    ctx = PrefillContext(routes=routes, values=values, masks=masks, density=density, decay=decay, state=state)
    #: in the CALLER's grad mode: inside the node's forward autograd has turned it off, and the gradient
    #: clause would never speak.
    validate_context(ctx)
    descriptor = descriptor_of(ctx)
    y, _plane = _PrefillNode.run(ctx, descriptor)
    return y, state


class _PrefillNode(torch.autograd.Function):
    """The prefill as an autograd node whose backward refuses, loudly.

    The envelope refuses a gradient before any launch; this node is what makes it LOUD if that refusal is ever
    bypassed -- a first line and a last line. ``forward`` takes every tensor the operation consumes
    POSITIONALLY, because autograd inspects the flat argument list and an operand inside the context would be
    invisible to it.
    """

    @staticmethod
    def run(ctx, descriptor):
        box = {}
        y = _PrefillNode.apply(ctx, descriptor, box, *operands_of(ctx.routes, ctx.values, ctx.decay), ctx.density)
        return y, box.get("state_out")

    @staticmethod
    def forward(_node, ctx, descriptor, box, *_operands):  # type: ignore[override]
        from fsla.engine.prefill_call import run_prefill

        y, box["state_out"] = run_prefill(ctx, descriptor)
        return y

    @staticmethod
    def backward(_node, *_grads):  # type: ignore[override]
        raise BackwardNotImplemented(
            "the FSLA prefill has no reverse pass until the native backward is rebuilt; the envelope should have "
            "refused this call before it launched.")
