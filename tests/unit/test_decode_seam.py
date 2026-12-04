# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""THE DECODE OP'S SEAM, WITHOUT A DEVICE (fsla/ops/decode.py's ``step``, the extension's decode entry,
docs/specs/kernels/decode.md): the step hands the extension the bundle's own tile-major rows and head-major scales, in
the shape the entry's ``rows_of`` and ``scale_of`` admit, and reads the entry's ``[B H, d_v]`` output as
``[B, 1, H, d_v]``, query head ``h`` of sequence ``b`` from the entry's row ``b H + h``. The extension is a recorder
here, so a shape the op misreads fails on the host, before a card runs. Owed while the decode kernel is not built: the step
refuses by name before it reaches the entry.

Symbols: ``B`` sequences, ``H_w`` write heads, ``G`` read heads a write head, ``H = H_w G`` query heads, ``d_v`` channels.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from conftest import reference_produce

import fsla
from fsla.engine import decode_step
from fsla.ops import decode as bodies
from fsla.routing.quant import tile_shape


class _Entry:
    """The extension's decode entry as a recorder: its arguments kept, its output row ``i`` holding ``i d_v + c``."""

    def __init__(self, rows: int, d_v: int):
        self.rows, self.d_v, self.calls = rows, d_v, []

    def fsla_decode_forward(self, **kwargs):
        self.calls.append(kwargs)
        return torch.arange(self.rows * self.d_v, dtype=torch.float32).view(self.rows, self.d_v)


@pytest.mark.requires_kernel("decode")
@pytest.mark.parametrize("widths, G", [((16, 32), 1), ((64, 256), 2), ((256, 256), 4)])
def test_the_step_hands_the_entry_the_tile_major_rows_and_reads_its_output_by_query_head(monkeypatch, widths, G):
    routing = fsla.Routing(topology=widths, write=(fsla.entmax(1.5), fsla.softmax()),
                           read=((fsla.softmax(), fsla.entmax(1.5)),) * G)
    torch.manual_seed(5)
    d_v = 16
    layer = fsla.FSLA(routing, hidden_size=32, num_heads=2, d_v=d_v).double()
    x = torch.randn(3, 1, 32, dtype=torch.float64)
    with torch.no_grad():
        routes, values, _masks = reference_produce(layer, x)
    B, H, H_w = routes.batch, routes.heads, routes.write_heads
    assert G * H_w == H and H != 1, "the case tells the query heads from the write heads"

    entry = _Entry(B * H, d_v)
    monkeypatch.setattr(bodies, "extension", lambda: entry, raising=False)
    held = bodies.DecodeScratch.build(B, H, H_w, d_v + 1, "cpu")
    launch = decode_step.build_launch(SimpleNamespace(words=(1, 2, 3)), routes, values, torch.empty(0), held)
    y = bodies.step(launch)

    (call,) = entry.calls
    for side, heads in (("read", H), ("write", H_w)):
        handed = call[side]
        assert len(handed) == len(widths)
        for level, (rows, block) in enumerate(zip(handed, routes.side(side))):
            assert rows is block.data, f"{side} level {level}: the step handed a copy, not the bundle's own rows"
            assert tuple(rows.shape) == tile_shape(B, heads, 1, widths[level]), (
                f"{side} level {level}: rows {tuple(rows.shape)} are not the entry's tile-major law")
        for level, scale in enumerate(call[f"{side}_scale"]):
            assert tuple(scale.shape) == (B, heads, 1), f"{side} level {level}: a scale is not head-major [B, heads, 1]"
    assert call["v"] is values and call["descriptor"] == [1, 2, 3]

    assert tuple(y.shape) == (B, 1, H, d_v)
    expected = torch.arange(B * H * d_v, dtype=torch.float32).view(B, H, d_v)
    assert torch.equal(y[:, 0], expected), "query head h of sequence b is not the entry's row b H + h"
