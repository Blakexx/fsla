# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""PAD (K50 "PADDING AT THE PRODUCER" / "d_v PADDING IS ALSO HOST-SIDE"): a model with
any level width and any value width is served by host-side padding, with no oracle
arithmetic change.

**PREFILL:** `naive_fsla` is dimension-generic (it derives `N`/strides from whatever
`Topology` it is handed and consumes whatever per-level tensors it is given), so the
proof is a pure fp64 equivalence: the SAME learned routing, padded with
`fsla.ops.padding.pad_routes` to the next power of two >= 16 per level, produces the
identical `y` a model built directly at that padded width (with the extra digits simply
never drawn on) would. Decode's half is graded with the walk, whose oracle gates
`tools/coverage.json` owes (`decode_step_kernel`).
"""

from __future__ import annotations

import pytest
import torch

from fsla.ops.naive import naive_fsla
from fsla.ops.padding import pad_routes, pad_v
from tests.oracle.fixtures import with_gain
from tests.oracle.oracle_fixtures import _simplex
from tests.oracle.oracle_fixtures import _topology as _dense_topology


def _padded_case(widths, d_v, *, B=2, T=5, H=2, seed=0):
    """`(y_logical, y_padded)`: the same learned routes, run at `widths`/`d_v` and
    again after `pad_routes`/`pad_v` widen them to the padded shape -- fp64 throughout,
    CPU, no extension involved. `naive_fsla` never sees the padding decision; it just
    consumes whichever tensors and `Topology` it is handed (K50: "no oracle arithmetic
    change")."""
    generator = torch.Generator().manual_seed(seed)
    topology = _dense_topology(widths)
    read_levels = tuple(_simplex((B, T, H, w), 1.0, generator, "cpu") for w in widths)
    write_levels = tuple(_simplex((B, T, H, w), 1.0, generator, "cpu") for w in widths)
    g_write = torch.rand(B, T, H, dtype=torch.float64, generator=generator) + 0.5
    v = torch.randn(B, T, H, d_v, dtype=torch.float64, generator=generator)

    y_logical, _ = naive_fsla(v, read_levels, with_gain(write_levels, g_write), topology, decay=None)

    padded_topology = topology.padded()
    padded_read = pad_routes(read_levels, padded_topology.widths)
    padded_write = pad_routes(write_levels, padded_topology.widths)
    y_padded, _ = naive_fsla(pad_v(v, d_v), padded_read, with_gain(padded_write, g_write), padded_topology, decay=None)
    return y_logical, y_padded


@pytest.mark.parametrize("widths", [(31, 45), (17, 16, 33)],
                        ids=["depth2-nonpow2", "depth3-nonpow2"])
def test_prefill_padded_widths_are_bit_identical_to_the_unpadded_model(widths):
    """Item 5(a): widths (31, 45) at D=2 and (17, 16, 33) at D=3 -- ``y`` bit for bit
    against the same model run at the unpadded, logical widths (the extra padded
    states unreachable: no digit ever draws mass there, so a zero-padded input can
    never make one live)."""
    y_logical, y_padded = _padded_case(widths, d_v=8)
    assert torch.equal(y_logical, y_padded), (
        "a zero-column pad on the routing levels must not move a single value: "
        "softmax over b real + (B-b) dead columns IS the b-way softmax")


def test_prefill_padded_d_v_is_bit_identical_with_a_zero_tail():
    """Item 5(b): d_v = 48 vs d_v = 64 with a zero tail -- y[.., :48] bit for bit."""
    y_logical, y_padded = _padded_case((32, 64), d_v=48)
    assert y_padded.shape[-1] == 48, "pad_v pads v, not the readout width itself here"
    assert torch.equal(y_logical, y_padded)


def test_prefill_padding_is_the_ruled_mechanism_not_an_approximation_of_it():
    """The `-inf`-logit-then-softmax mechanism K50 states, and the zero-pad-the-solved-
    level mechanism this seam actually runs, are the SAME tensor: prove it directly on
    one level rather than only end to end."""
    generator = torch.Generator().manual_seed(1)
    logits = torch.randn(3, 31, dtype=torch.float64, generator=generator)
    padded_logits = torch.cat([logits, torch.full((3, 1), float("-inf"), dtype=torch.float64)], dim=-1)
    solved_then_padded = pad_routes((torch.softmax(logits, dim=-1),), (32,))[0]
    padded_then_solved = torch.softmax(padded_logits, dim=-1)
    assert torch.equal(solved_then_padded, padded_then_solved)
