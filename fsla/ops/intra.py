# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""THE INTRA, as a caller reaches it (csrc/fsla/src/intra/intra.cu, docs/specs/kernels/intra.md): every pair of a window
whose writer is not after its reader, over the bundle, its sums added into the carry's fp32 output planes -- the intra
term of the prefill's composition (:mod:`fsla.ops.prefill`).

:func:`intra` adds into planes the caller holds (the carry's, or zeroed ones): one extension call checks every operand,
refuses by name each form the kernel does not build (:func:`reads` states the law: one to four levels, each a power of
two from 16 to 256 digits, a value width ``d_v`` a multiple of 8 up to 128 -- read and added at stride ``d_v``, its tile
the stored width (``d_v`` to its 32-channel group) inside the CTA, a ``d_v`` off 8 not built,
docs/specs/interface/two-contracts.md) and launches the arm the intra's matcher picks from the call's descriptor. It reads
no mask, no density and no state. Its sums leave each reader's factor ``r`` out, as the carry's do
(:func:`fsla.ops.readout.readout` applies it).

Symbols, each at first use: ``B`` batch, ``T`` tokens, ``H`` query heads, ``H_w`` write heads, ``d_v`` value channels.
"""
from __future__ import annotations

import torch

from fsla.ops._ext import extension

#: THE KERNEL'S SHAPE LAW (docs/specs/kernels/intra.md#contract): the levels, a level's widths, the value width's granule
#: (its edges' 8-channel piece; its tile the stored width, the state's 32-channel group) and its most.
MAX_LEVELS = 4
MIN_LEVEL_WIDTH = 16
MAX_LEVEL_WIDTH = 256
VALUE_GRANULE = 8
MAX_VALUE_WIDTH = 128

__all__ = ["MAX_LEVELS", "MAX_LEVEL_WIDTH", "MAX_VALUE_WIDTH", "MIN_LEVEL_WIDTH", "VALUE_GRANULE", "arms", "intra", "reads"]


def intra(routes, values: torch.Tensor, num: torch.Tensor, den: torch.Tensor, descriptor, *,
          dependent: bool = False) -> None:
    """ADD the within-window pairs into ``num`` fp32 ``[B, T, H, d_v]`` and ``den`` fp32 ``[B, T, H]``, over each
    token's reader factor. ``routes`` is the bundle's :class:`~fsla.routing.factors.RouteFactors` (a level's rows
    tile-major, its scales head-major), ``values`` v_proj's raw bf16 ``[B, T, H_w, d_v]``, ``descriptor``
    the call's (:class:`fsla.ops.descriptor.Descriptor`, the prefill's), whose arm the intra's matcher picks. ``dependent``
    launches it dependent on the stream's last launch, the prefill's carry (:func:`fsla.ops.prefill.prefill`): it starts
    once every
    carry CTA has, on the SMs the carry leaves (docs/specs/kernels/intra.md#own-kernel); else after it."""
    widths = [int(w) for w in routes.aligned_topology.widths]  # the data format the kernel reads
    extension().intra([block.data for block in routes.read], [block.data for block in routes.write],
                      [block.scale for block in routes.write], widths, values, num, den, bool(dependent),
                      list(descriptor.words))


def reads(widths, d_v: int) -> bool:
    """Whether the kernel builds a call of levels of these widths at ``d_v`` value channels (no device asked)."""
    widths = tuple(int(width) for width in widths)
    return (1 <= len(widths) <= MAX_LEVELS
            and all(MIN_LEVEL_WIDTH <= w <= MAX_LEVEL_WIDTH and w & (w - 1) == 0 for w in widths)
            and d_v % VALUE_GRANULE == 0 and VALUE_GRANULE <= d_v <= MAX_VALUE_WIDTH)


def arms() -> list[list[int]]:
    """The arms this binary carries, the family's rows ``(channels, window)``."""
    return [list(row) for row in extension().fsla_intra_arms()]
