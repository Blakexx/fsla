# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""THE DECODE STEP'S ROW ADDRESS ON THE HOST (csrc/fsla/src/decode/decode.cu's `rows_of`, decode_kernel.cuh's `row_at`,
docs/internals/decode/decode.md#decodeparams): a level's digit ``d`` of ``(b, h)`` at ``b sb + h sh + (d >> 4) kRowBlock + (d & 15)``
of the tile-major rows, ``sb`` and ``sh`` the view's strides -- read here exactly as the kernel reads it, from the producer's own
bundle, against the bundle's stored digits. No device: it is the layout a kernel and its lab must address, checked where a wrong
address would show before a card runs.

Symbols: ``B`` sequences, ``H_w`` write heads, ``G`` read heads a write head, ``H = H_w G`` query heads, ``d_v`` channels.
"""
from __future__ import annotations

import pytest
import torch
from conftest import reference_produce

import fsla
from fsla.routing.quant import BLOCK_DIGITS, TILE_TOKENS

#: the step's block stride: a tile's 64 lines of 16 bytes (common/plan/levels.h's `kRowBlockBytes`, decode.cuh's `kRowBlock`)
ROW_BLOCK = TILE_TOKENS * BLOCK_DIGITS


def _row_at(flat: list[int], data: torch.Tensor, b: int, h: int, d: int) -> int:
    """The kernel's read of a digit: the flat tile-major storage at the step's own address."""
    return flat[b * data.stride(0) + h * data.stride(1) + (d >> 4) * ROW_BLOCK + (d & 15)]


def _step_digits(block) -> torch.Tensor:
    """A level-side's digits as the step reads them, ``[B, 1, heads, width]``: every one by ``_row_at``."""
    B, heads = block.data.shape[:2]
    flat = block.data.reshape(-1).tolist()
    return torch.tensor([[[_row_at(flat, block.data, b, h, d) for d in range(block.width)] for h in range(heads)]
                         for b in range(B)], dtype=torch.uint8).unsqueeze(1)


@pytest.mark.parametrize("widths, G", [((16, 32), 1), ((64, 256), 2), ((256, 256), 4)])
def test_the_steps_row_address_reads_the_bundles_stored_digits(widths, G):
    routing = fsla.Routing(topology=widths, write=(fsla.entmax(1.5), fsla.softmax()),
                           read=((fsla.softmax(), fsla.entmax(1.5)),) * G)
    torch.manual_seed(3)
    layer = fsla.FSLA(routing, hidden_size=32, num_heads=2, d_v=16).double()
    x = torch.randn(3, 1, 32, dtype=torch.float64)
    with torch.no_grad():
        routes, _v, _masks = reference_produce(layer, x)
    for side in ("read", "write"):
        for level, block in enumerate(routes.side(side)):
            digits = _step_digits(block)
            assert torch.equal(digits, block.rows()), f"{side} level {level}: the step's address reads another digit"
            assert int((digits != 0).sum()) > 0, f"{side} level {level}: the check reads a nonzero digit"
