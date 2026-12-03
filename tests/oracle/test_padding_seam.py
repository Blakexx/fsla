# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""PAD (the producer pads the level widths; the value width is never padded between ops): a model with any level width is
served by the producer's padding, and any value width by the kernels' own tiles, padded inside the CTA, with no oracle
arithmetic change.

**PREFILL:** `naive_fsla` is dimension-generic (it derives `N`/strides from whatever `Topology` it is handed and consumes
whatever per-level tensors it is given), so the proof is a pure fp64 equivalence: the SAME learned routing, padded with
`fsla.ops.padding.pad_routes` to the next power of two >= 16 per level, produces the identical `y` a model built directly
at that padded width (with the extra digits simply never drawn on) would. THE VALUE WIDTH: a kernel computes its tile --
the carry's share and slices, `d_v` to its 32-channel group, up to 64 a share -- whole on chip, the channels past `d_v`
zeros, and reads and writes HBM at `d_v` (docs/specs/interface/two-contracts.md#true-d-v); the fp64 oracle and the
kernels' inter/intra decomposition at the caller's `d_v` are that tile's first `d_v` channels exactly, at widths on and
off every group, all on the CPU. Decode's half is graded with the walk, whose oracle gates `tools/coverage.json` owes
(`decode_step_kernel`).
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


#: value widths on and off the 8-channel piece and the 32-channel group, one channel to the widest
VALUE_WIDTHS = (1, 8, 40, 63, 65, 100, 127, 128)


def _tile(d_v: int) -> int:
    """The carry's tile of a ``d_v``-channel head, inside the CTA: the share, ``d_v`` to its 32-channel group, up to 64,
    a wider head in slices of 64 (docs/specs/kernels/carry-carve.md#channel-share)."""
    group = -(-d_v // 32) * 32
    return group if group <= 64 else -(-group // 64) * 64


def _value_case(d_v, *, B=1, T=40, H=2, seed=0):
    """``(read, write, v, topology)`` in fp64 on the CPU: random routes at widths (16, 16), ``v`` ``d_v`` wide."""
    generator = torch.Generator().manual_seed(seed)
    topology = _dense_topology((16, 16))
    read = tuple(_simplex((B, T, H, 16), 1.0, generator, "cpu") for _ in range(2))
    write = tuple(_simplex((B, T, H, 16), 1.0, generator, "cpu") for _ in range(2))
    gain = torch.rand(B, T, H, dtype=torch.float64, generator=generator) + 0.5
    v = torch.randn(B, T, H, d_v, dtype=torch.float64, generator=generator)
    return read, with_gain(write, gain), v, topology


def _same_bytes(a, b) -> bool:
    """Bit for bit: the two tensors' bytes (a signed zero or a NaN payload counts)."""
    return a.shape == b.shape and a.contiguous().view(torch.uint8).equal(b.contiguous().view(torch.uint8))


@pytest.mark.parametrize("d_v", VALUE_WIDTHS)
def test_a_tile_padded_inside_the_cta_is_the_callers_d_v_exactly(d_v):
    """THE TILE: the oracle run on the carry's tile -- the caller's ``d_v`` channels and zeros to the share's width --
    is the oracle at the caller's ``d_v`` bit for bit on its first ``d_v`` channels, ``y`` and the state (each leaf's
    channels and mass), and exactly zero past them: an edge that stores only the ``d_v`` channels loses nothing."""
    read, write, v, topology = _value_case(d_v)
    y, state = naive_fsla(v, read, write, topology, decay=None, output_final_state=True)
    tile = _tile(d_v)
    y_tile, state_tile = naive_fsla(pad_v(v, tile), read, write, topology, decay=None, output_final_state=True)
    assert y.shape[-1] == d_v and y_tile.shape[-1] == tile
    assert _same_bytes(y_tile[..., :d_v], y) and not y_tile[..., d_v:].any()
    assert _same_bytes(state_tile[..., :d_v], state[..., :d_v]) and not state_tile[..., d_v:tile].any()
    assert _same_bytes(state_tile[..., tile], state[..., d_v])


@pytest.mark.parametrize("d_v", VALUE_WIDTHS)
def test_the_kernels_decomposition_at_the_callers_d_v_is_the_oracle(d_v):
    """THE KERNELS' TERMS AT THE CALLER'S ``d_v``: the carry's inter term and the intra's within-window term
    (`tests/oracle/reference.py`), each ``d_v`` wide, sum to the fp64 oracle's ``num`` and ``den`` -- its readout
    ``num / (den + eps)`` is ``y`` -- at a window of 16 over 40 tokens (three windows, the last ragged)."""
    from fsla.ops.constants import READOUT_EPS
    from tests.oracle import reference

    read, write, v, topology = _value_case(d_v)
    y, _ = naive_fsla(v, read, write, topology, decay=None, output_final_state=False)
    widths = tuple(int(w) for w in topology.widths)
    ni, di, _ = reference.inter_reference(read, write, v, widths, 16)
    na, da = reference.intra_reference(read, write, v, widths, 16)
    num, den = ni + na, di + da
    assert num.shape[-1] == d_v
    got = num / (den[..., None] + READOUT_EPS)
    assert float((got - y).abs().max()) <= 1e-12 * max(1.0, float(y.abs().max()))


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
