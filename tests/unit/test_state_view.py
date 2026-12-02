# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""A STATE'S VIEW OVER A RANGE OF BATCH-HEADS, on the host (docs/specs/interface/segments.md).

The layer runs a call's head blocks on views of the caller's state (docs/specs/interface/segments.md): a block is whole
sequences or a range of one sequence's write heads, so its rows of the batch-major plane are one contiguous run, and a view
shares them. Pinned here with no kernel: the constructed shape and its zeroed plane, a view's rows, shape and format, that it
shares the plane, and its refusals.
"""
from __future__ import annotations

import pytest
import torch

import fsla
from fsla._state import format_of
from fsla.ops.state_format import encode_pages
from fsla.routing.types import Topology, entmax, softmax

WIDTHS, DV, B, H = (16, 32), 64, 3, 4
N = WIDTHS[0] * WIDTHS[1]


TOPOLOGY = Topology(widths=WIDTHS, write=(entmax(1.5), softmax()), read=((softmax(), entmax(1.5)),))


def _constructed() -> fsla.FSLAState:
    return fsla.dense_state(TOPOLOGY, batch=B, write_heads=H, d_v=DV, device="cpu")


def _carrying() -> fsla.FSLAState:
    """A state whose plane holds a random logical state."""
    state = _constructed()
    torch.manual_seed(0)
    logical = torch.randn(B * H, N // 16, 16, DV + 1)
    state._plane.copy_(encode_pages(logical))
    return state


def test_construction_holds_a_zeroed_plane_of_the_whole_call():
    state = _constructed()
    assert state.shape == (B, H, N, DV + 1)
    assert state.format == format_of(TOPOLOGY, batch_heads=B * H, d_v=DV)
    assert int(state._plane.count_nonzero()) == 0 and tuple(state._plane.shape)[0] == B * H


@pytest.mark.parametrize("batch,heads", [((0, B), (0, H)), ((1, 3), (0, H)), ((2, 3), (0, H)), ((1, 2), (1, 3)),
                                         ((0, 1), (3, 4))])
def test_a_view_is_its_rows_of_the_plane_with_its_shape_and_format_restated(batch, heads):
    state = _carrying()
    view = state._view(batch, heads)
    (b0, b1), (h0, h1) = batch, heads
    rows = (b1 - b0) * (h1 - h0)
    assert view.shape == (b1 - b0, h1 - h0, N, DV + 1) and view.device == state.device
    assert view.format == format_of(TOPOLOGY, batch_heads=rows, d_v=DV)
    torch.testing.assert_close(view.materialize(), state.materialize()[b0:b1, h0:h1], rtol=0, atol=0)
    first = b0 * H + h0
    assert view._plane.data_ptr() == state._plane[first].data_ptr() and view._plane.shape[0] == rows


def test_a_write_through_a_view_lands_in_the_states_plane_in_place():
    state = _carrying()
    before = state._plane.clone()
    view = state._view((1, 2), (1, 3))
    view._plane.fill_(7)
    changed = (state._plane != before).flatten(1).any(1).nonzero().flatten().tolist()
    assert changed == [1 * H + 1, 1 * H + 2] and bool((state._plane[1 * H + 1:1 * H + 3] == 7).all())


@pytest.mark.parametrize("batch,heads", [((0, 2), (0, 2)), ((0, B + 1), (0, H)), ((1, 1), (0, H)), ((0, 1), (2, H + 1))])
def test_a_view_whose_rows_are_not_one_run_of_the_plane_is_refused(batch, heads):
    with pytest.raises(ValueError, match="one contiguous run"):
        _carrying()._view(batch, heads)
