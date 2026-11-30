# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""THE DECODE STEP'S ROW ADDRESS ON THE HOST (csrc/fsla/src/decode/decode.cu's `rows_of`, decode_kernel.cuh's `row_at`,
docs/internals/decode/decode.md#decodeparams): a level's digit ``d`` of ``(b, h)`` at ``b sb + h sh + (d >> 4) kRowBlock + (d & 15)``
of the tile-major rows, ``sb`` and ``sh`` the view's strides -- read here exactly as the kernel reads it, from the producer's own
bundle, and a one-token step computed on those digits against the fp64 oracle. No device: it is the layout a kernel and its lab
must address, checked where a wrong address would show before a card runs.

Symbols: ``B`` sequences, ``H_w`` write heads, ``G`` read heads a write head, ``H = H_w G`` query heads, ``d_v`` channels.
"""
from __future__ import annotations

import pytest
import torch
from conftest import reference_produce

import fsla
from fsla.ops.naive import naive_fsla
from fsla.routing.quant import AMP_LEVELS, BLOCK_DIGITS, TILE_TOKENS

#: the step's block stride: a tile's 64 lines of 16 bytes (plan::kRowBlockBytes)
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


def _levels(digits: torch.Tensor, block) -> torch.Tensor:
    """fp64 levels of ``[B, 1, heads, width]`` digits: each over 255 times its row's scale."""
    return digits.double() / AMP_LEVELS * block.scale.double().transpose(1, 2).unsqueeze(-1)


@pytest.mark.parametrize("widths, G", [((16, 32), 1), ((64, 256), 2), ((256, 256), 4)])
def test_the_steps_row_address_reads_the_bundles_digits_and_its_step_is_the_oracles(widths, G):
    routing = fsla.Routing(topology=widths, write=(fsla.entmax(1.5), fsla.softmax()),
                           read=((fsla.softmax(), fsla.entmax(1.5)),) * G)
    torch.manual_seed(3)
    layer = fsla.FSLA(routing, hidden_size=32, num_heads=2, d_v=16).double()
    x = torch.randn(3, 1, 32, dtype=torch.float64)
    with torch.no_grad():
        routes, v, _masks = reference_produce(layer, x)
    read, write = [], []
    for side, out in (("read", read), ("write", write)):
        for block in routes.side(side):
            digits = _step_digits(block)
            #: the address reads the stored digits exactly
            assert torch.equal(digits, block.rows()), f"{side}: the step's address reads another digit"
            out.append(_levels(digits, block))
    #: and the one-token step on them is the oracle's on the bundle's token-major rows
    y, _ = naive_fsla(v, tuple(read), tuple(write), routes.topology, None)
    rows = [tuple(_levels(b.rows(), b) for b in routes.side(side)) for side in ("read", "write")]
    ref, _ = naive_fsla(v, *rows, routes.topology, None)
    torch.testing.assert_close(y, ref, rtol=0, atol=0)
    assert int((y != 0).sum()) > 0
