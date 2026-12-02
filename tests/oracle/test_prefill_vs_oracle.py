# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""THE OP AGAINST THE fp64 ORACLE: `fsla.prefill`'s output and its handed-back state, per slot.

THE REFERENCE IS `fsla.ops.naive.naive_fsla` DIRECTLY, on the bundle's own dequantized levels and values -- the op gate
compares on the same quantized inputs the kernels read (ruling 2026-09-26). The planning launch, the carry dependent on it
and the intra dependent on the carry run as one call (`fsla.ops.prefill`) and the whole answer is compared against the
recurrence itself, so a window-grid disagreement, a double-counted diagonal, a dropped tile pair or an intra that raced the
readout has nowhere to hide.

THE RULES are the composed prefill's derived classes, ruled (`tests/oracle/tolerances.py`: PREFILL_READOUT,
PREFILL_STATE), each slot's allowance a share of its operand magnitude (`tests.oracle.fixtures.prefill_readout_cell`,
`prefill_state_cell`).

THE PREFILL IS BUILT at the carry's one share, a stored width of 64 value channels: the call pads a value width to its
stored width (`d_v` rounded up to 32 channels, docs/specs/interface/two-contracts.md), so a cell of 33 to 64 channels runs
at 64 and is sliced back. A cell of another stored width is OWED to the carry (its other shares and slices,
`hardware/kernels/prefill/descriptors/owed`), a strict xfail on that refusal (`requires_kernel("carry")`,
`tests/conftest.py`). The rule's own teeth and the decomposition's non-vacuity run no kernel.

Symbols: ``W`` the window, ``L`` tokens, ``y`` the op's output ``[B, T, H, d_v]``.
"""
from __future__ import annotations

import pytest
import torch

import fsla
from fsla._state import stored_width
from fsla.ops.naive import naive_fsla
from fsla.ops.window import window_of
from measure.cells import by_name, carry_cells, realize
from measure.subjects import bundle_of
from tests.oracle import reference
from tests.oracle.fixtures import (
    allowances,
    assert_planted_errors_fail,
    assert_slots_close,
    entry_rounding,
    prefill_readout_cell,
    prefill_state_cell,
)
from tests.oracle.tolerances import PREFILL_READOUT, PREFILL_STATE

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="cuda required")

#: THE STORED VALUE WIDTH THE COMPOSITION BUILDS (hardware/kernels/prefill/parts/call.json): the carry's one share
BUILT_DV = 64
#: every oracle cell a fresh call can run (a carried cell's entry state reaches the op through a chained call), a cell
#: of another stored width owed to the carry
CELLS = tuple(pytest.param(c, id=c.name,
                           marks=() if stored_width(c.dv) == BUILT_DV else pytest.mark.requires_kernel("carry"))
              for c in carry_cells(tier="oracle") if c.state == "fresh")


def operands(spec, tokens: slice = slice(None)):
    """``(routes, values, masks, density)``: the cell's draw over ``tokens`` in the format the kernels read."""
    return bundle_of(spec, realize(spec), tokens)


def call(operands_, state=None):
    """The op over one call's operands (``routes, values, masks, density``)."""
    routes, values, masks, density = operands_
    return fsla.prefill(routes, values, masks, density, state=state)


def state_of(routes, values):
    """A zeroed state the bundle's shape: its sequences, write heads and value width, on its device."""
    return fsla.dense_state(routes.topology, batch=routes.batch, write_heads=routes.write_heads, d_v=values.shape[-1],
                            device=routes.device)


def oracle(routes, values, entry=None):
    """`fsla.ops.naive.naive_fsla` on the bundle's own operands, chained from ``entry``: ``(y, state)``."""
    read, write = routes.dequantized()
    return naive_fsla(values.double(), tuple(x.double() for x in read), tuple(x.double() for x in write), routes.topology,
                      None, initial_state=entry, output_final_state=True)


@pytest.mark.parametrize("spec", CELLS)
def test_the_op_matches_the_fp64_oracle(spec):
    """``y`` of a stateless call, every token and channel, against the recurrence's readout and its envelope."""
    routes, values, _masks, _density = operands_ = operands(spec)
    y, state = call(operands_)
    assert state is None
    want_y, _ = oracle(routes, values)
    assert_slots_close(y, want_y, rule=PREFILL_READOUT, what=f"{spec.name} y",
                       cell=prefill_readout_cell(routes, values, want_y))


@pytest.mark.parametrize("spec", CELLS)
def test_the_op_hands_back_the_fp64_state(spec):
    """A stateful call binds the state and hands back the recurrence's final state, leaf by leaf in canonical order
    (`FSLAState.materialize`), against the oracle's."""
    routes, values, _masks, _density = operands_ = operands(spec)
    state = state_of(routes, values)
    call(operands_, state=state)
    _, want_state = oracle(routes, values)
    assert_slots_close(state.materialize(), want_state, rule=PREFILL_STATE, what=f"{spec.name} state",
                       cell=prefill_state_cell(routes, values, want_state))


def test_a_chained_call_equals_one_long_call():
    """THE STATE IS THE WHOLE CONTRACT of a chunked prefill: two calls over the halves, one state between them, give
    the long call's readout and final state, each against the oracle's one long run; the second half's readout also
    carries the store's rounding of the state it enters with (`fixtures.entry_rounding`)."""
    spec = by_name("carry-alt-k4-256x256-T4096")
    half = spec.tokens // 2
    routes, values, _masks, _density = operands(spec)
    state = state_of(routes, values)
    ys = [call(operands(spec, part), state=state)[0] for part in (slice(0, half), slice(half, spec.tokens))]
    want_y, want_state = oracle(routes, values)
    first, first_values, _m, _d = operands(spec, slice(0, half))
    second, _v, _m, _d = operands(spec, slice(half, spec.tokens))
    _, mid = oracle(first, first_values)
    upstream = torch.cat([torch.zeros_like(want_y[:, :half], dtype=torch.float64), entry_rounding(second, mid)], dim=1)
    assert_slots_close(torch.cat(ys, dim=1), want_y, rule=PREFILL_READOUT, what="chained y",
                       cell=prefill_readout_cell(routes, values, want_y, upstream=upstream))
    assert_slots_close(state.materialize(), want_state, rule=PREFILL_STATE, what="chained state",
                       cell=prefill_state_cell(routes, values, want_state))


def test_the_rule_fails_planted_errors_on_the_ops_own_output():
    """THE RULE HAS TEETH on the op's readout: on a real cell over two windows the op's output passes, and a wiped
    median slot and the smallest slots moved past their allowance fail."""
    routes, values, _masks, _density = operands_ = operands(by_name("carry-alt-k4-256x256-T4096"))
    y, _ = call(operands_)
    want_y, _ = oracle(routes, values)
    assert_planted_errors_fail(y, want_y, rule=PREFILL_READOUT, what="prefill y",
                               cell=prefill_readout_cell(routes, values, want_y))


def test_the_per_slot_rule_fails_what_a_global_max_passes():
    """The rule the cells are graded in can fail (docs/guides/testing.md): the slot held tightest moved by a hundredth
    of the readout's largest magnitude passes a global max-relative test at 2% and fails per slot."""
    routes, values, _masks, _density = operands(by_name("carry-alt-k4-256x256-T1024"))
    want_y, _ = oracle(routes, values)
    cell = prefill_readout_cell(routes, values, want_y)
    allowance, _ = allowances(want_y, PREFILL_READOUT, cell)
    i = int(torch.argmin(allowance.flatten()))
    moved = 0.01 * float(want_y.abs().max())
    assert float(allowance.flatten()[i]) < moved, "the tightest slot's allowance is under a hundredth of the readout's largest"
    planted = want_y.clone()
    planted.view(-1)[i] += moved
    assert float((planted - want_y).abs().max()) <= 0.02 * float(want_y.abs().max())
    with pytest.raises(AssertionError, match="off the oracle"):
        assert_slots_close(planted, want_y, rule=PREFILL_READOUT, what="planted", cell=cell)


def test_the_intra_term_is_actually_present():
    """NON-VACUITY: the inter term alone fails the op's gate on a multi-window cell, so a call that dropped the intra
    (or the carry) could not pass. Runs no kernel."""
    routes, values, _masks, _density = operands(by_name("carry-alt-k4-256x256-T1024"))
    read, write = routes.dequantized()
    num, den, _ = reference.inter_reference(
        tuple(x.double() for x in read), tuple(x.double() for x in write), values.double(), routes.topology.widths, window_of()
    )
    want_y, _ = oracle(routes, values)
    with pytest.raises(AssertionError, match="off the oracle"):
        assert_slots_close(num / (den[..., None] + 1e-5), want_y, rule=PREFILL_READOUT, what="inter alone",
                           cell=prefill_readout_cell(routes, values, want_y))


def test_a_prefill_with_a_decay_is_outside_the_contract():
    """A DECAY IS DECODE'S: no descriptor, guaranteed or owed, holds a prefill that decays, so its call is refused when
    its descriptor is made -- as a call outside the contract, before any kernel could run."""
    from tests.descriptors import prefill_descriptor

    routes, values, _masks, _density = operands(by_name("carry-alt-k4-256x256-T1024"))
    with pytest.raises(RuntimeError, match="outside FSLA's prefill contract"):
        prefill_descriptor(
            routes.topology,
            d_v=values.shape[-1],
            decay=True,
            tokens=routes.tokens,
            batch_heads=routes.batch * routes.heads,
            stateful=False,
            device=routes.device,
        )
