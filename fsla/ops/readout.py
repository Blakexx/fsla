# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""THE PREFILL'S READOUT, as a caller reaches it (csrc/fsla/src/readout/readout.cu, docs/specs/kernels/intra.md#readout): the
call's last launch, after the intra on the same stream, from the planes the carry and the intra reduced into to the op's
``y``.

The kernels' sums leave each token's READER FACTOR ``r`` (its read levels' scales multiplied) out of ``num`` and ``den``,
and the readout applies it once: ``y = num / (den + eps / r)``, computed as ``num * w`` with the token's weight
``w = r / (den r + eps)``, each operation in fp32 rounded once, ``y`` written bf16 (docs/specs/interface/op.md#bf16-output).
A token that reads nothing (``r = 0``) reads zero. :func:`model` is the kernel's arithmetic on the host, operation for
operation, so the kernel equals it bit for bit (`tests/oracle/test_readout_vs_model.py`).

Symbols, each at first use: ``B`` batch, ``T`` tokens, ``H`` query heads, ``DV`` the stored value width.
"""
from __future__ import annotations

import torch

from fsla.ops._ext import extension
from fsla.ops.constants import READOUT_EPS

__all__ = ["arms", "model", "reader_factor", "readout"]


def readout(num: torch.Tensor, den: torch.Tensor, routes, y: torch.Tensor, descriptor) -> None:
    """WRITE ``y`` bf16 ``[B, T, H, DV]`` from ``num`` fp32 ``[B, T, H, DV]`` and ``den`` fp32 ``[B, T, H]``, each over the
    reader factor, and ``routes``' read scales (fp32 ``[B, H, T]`` a level), after the stream's last launch, the arm the
    readout's matcher picks from ``descriptor`` (the call's, :class:`fsla.ops.descriptor.Descriptor`). It makes no tensor:
    the prefill's passes hold no operation between their launches (docs/specs/measurement/stamps.md)."""
    extension().readout(num, den, list(routes.scales("read")), READOUT_EPS, y, list(descriptor.words))


def model(num: torch.Tensor, den: torch.Tensor, routes) -> torch.Tensor:
    """THE KERNEL'S ARITHMETIC ON THE HOST, bf16 ``[B, T, H, DV]``: the reader factor ``r`` the read scales multiplied in
    level order, the weight ``w = r * (1 / (den * r + eps))`` and ``y = num * w`` rounded to bf16, every operation fp32
    and rounded once, as the kernel's are."""
    r = reader_factor(routes).reshape(routes.batch, routes.heads, routes.tokens).transpose(1, 2)
    w = r * (den * r + READOUT_EPS).reciprocal()
    return (num * w.unsqueeze(-1)).to(torch.bfloat16)


def reader_factor(routes) -> torch.Tensor:
    """``[BH, L]``: each token's read scales multiplied -- the per-token factor the kernels leave out of ``num`` and
    ``den``; the scales head-major ``[B, H, T]``, so a view of the product."""
    scales = routes.scales("read")
    r = scales[0]
    for scale in scales[1:]:
        r = r * scale
    return r.reshape(routes.batch * routes.heads, routes.tokens)


def arms() -> list[list[int]]:
    """The arms this binary carries, the family's rows ``(levels)``."""
    return [list(row) for row in extension().fsla_readout_arms()]
