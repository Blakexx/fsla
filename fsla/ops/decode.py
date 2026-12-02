# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0

"""The T=1 decode family's BODIES: the arms, the scratch, the launch.

The decode step (:mod:`fsla.engine.decode_step`) calls these in order; the function lives there. What is here is one
function per thing that is done.

THE STEP IS ONE LAUNCH. Every per-token operand is folded inside the step kernel from the producer's own views, its
digits balloted into the step's own masks (the step takes none), so there is no operand plane between them
(docs/specs/kernels/decode.md).

FORWARD ONLY. The decode kernels have no backward; the guard below is defence in depth behind the layer's own envelope
check (docs/specs/kernels/decode.md).

THE STATE IS THE DENSE PLANE: every atom of the leaf space is a page of it, in the state's own level order, addressed
by its atom index (docs/specs/state/format.md).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from fsla.engine.plan import DecodeLaunch
from fsla.ops._ext import extension
from fsla.ops.constants import READOUT_EPS

__all__ = ["DecodeScratch", "arms", "fold_levels", "guard_no_grad", "step"]


def arms() -> tuple[tuple[int, int, int], ...]:
    """The decode arms THIS BINARY carries, as ``(d_v, D, group)`` rows: the whole declared matrix (``2 x 4 x 4`` = 32
    rows) for a full build, the arms a narrowed contract reaches for an iteration build (``docs/guides/building.md#narrowed``)."""
    return tuple((int(dv), int(d), int(g)) for dv, d, g in extension().fsla_decode_arms())


@dataclass(slots=True)
class DecodeScratch:
    """Per-sequence scratch, allocated once and reused across steps.

    ``yacc`` and ``queue`` are set exactly once here: each is reset by the kernel that last reads it (a head's finisher,
    the last CTA out), so no ``memset`` launch ever stands between two decode steps and the whole step stays capturable
    in a CUDA graph (docs/specs/kernels/decode.md).
    """

    #: `[B H, DV + 1]` fp32, a query head's readout sums, added into once by every CTA visit that walks its write head
    #: when the head has several visits (a head of one writes its outputs from its CTA's own sums).
    yacc: torch.Tensor
    #: `[3 B H_w + 2]` int32, THE WORK QUEUE: per write head the takes of its positions, the visits done and the last
    #: step's position count (-1 before the first step), then the visits' cursor and the exit count (a grid under its
    #: visits' only).
    queue: torch.Tensor

    @staticmethod
    def build(batch: int, heads: int, write_heads: int, cols: int, device) -> DecodeScratch:
        bh_w = batch * write_heads
        queue = torch.zeros(3 * bh_w + 2, dtype=torch.int32, device=device)
        queue[2 * bh_w:3 * bh_w] = -1
        return DecodeScratch(yacc=torch.zeros(batch * heads, cols, dtype=torch.float32, device=device), queue=queue)


def _fold(t: torch.Tensor) -> torch.Tensor:
    """``[B, 1, H, W] -> [B*H, W]`` with ``bh = b * H + h``: the consumer's own order (``h = bh % H`` in the kernel)."""
    B, T, H, W = t.shape
    if T != 1:
        raise ValueError(f"the decode op consumes exactly one token, got T={T}")
    return t.permute(0, 2, 1, 3).reshape(B * H, W).contiguous()


def fold_levels(levels) -> list[torch.Tensor]:
    """The per-level RAW coefficient values, in torch: ``[BH, width_l]`` fp32, each stored u8 digit as its integer, the
    values the step kernel's fold sums and scales. AN ENUMERATED REFERENCE -- ITS ONLY CALLERS ARE GATES: the shipped path
    folds inside the step kernel (docs/specs/kernels/decode.md)."""
    return [_fold(rows).float() for rows in levels]


def guard_no_grad(operands) -> None:
    if not torch.is_grad_enabled():
        return
    if any(t is not None and torch.is_tensor(t) and t.requires_grad for t in operands):
        from fsla.interface import BackwardNotImplemented

        raise BackwardNotImplemented(
            "fsla decode is forward-only: the single-token arm has no reverse pass. Reaching it from a grad-requiring "
            "context would return a tensor with no grad_fn and silently sever the graph (the x.grad-is-None failure "
            "class). Use eval mode / torch.no_grad.")


def step(launch: DecodeLaunch, *, ctas: int | None = None, eps: float = READOUT_EPS) -> torch.Tensor:  #: reserved: ``ctas`` is a gate's forced CTA count (None is the launch function's own grid), ``eps`` the readout's constant
    """THE STEP, in ONE launch, in place on ``launch.operands.state_plane``: ``y`` bf16 ``[B, 1, H, d_v]`` over the query
    heads (docs/specs/kernels/decode.md)."""
    op = launch.operands
    scratch = launch.workspace.scratch
    #: the read side's rows are tile-major ``[B, H, 1, ceil(width / 16), 64, 16]``: its sequences and query heads lead
    B, H = op.read[0].shape[:2]
    d_v = op.v.shape[-1]
    y = extension().fsla_decode_forward(
        read=list(op.read), write=list(op.write), read_scale=list(op.read_scale), write_scale=list(op.write_scale),
        v=op.v, state=op.state_plane, yacc=scratch.yacc, queue=scratch.queue,
        ctas=-1 if ctas is None else ctas, eps=eps, descriptor=list(launch.descriptor.words))
    return y.view(B, H, 1, d_v).permute(0, 2, 1, 3)
