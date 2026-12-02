# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""THE CARRY AGAINST THE fp64 RECURRENCE: the inter term of a whole call, per slot, on every central oracle cell.

THE GATE IS THE TRUTH, NOT A DECLARED ARITHMETIC: this file holds the kernel to `tests/oracle/reference.py`'s inter
term on the bundle's own dequantized operands, so a shared misreading of the math by a kernel and a fidelity reference
has nowhere to hide. ``num`` and ``den`` are compared in the recurrence's units -- the kernel's fp32 sums leave each
token's reader factor ``r`` out (`fsla.ops.prefill`), so each is multiplied by it (:func:`in_truth`) -- against the
reference's slot under the carry's rule (`tests/oracle/tolerances.py`: CARRY_NUM, CARRY_DEN, CARRY_STATE), a share of
the slot's operand magnitude (`tests.oracle.fixtures.carry_rule_cells`).

THE CARRY IS BUILT at depth 1 to 4 and a value width of 64 (`fsla.ops.carry`): the oracle's cells of that form run against the
reference here, the device tier (written, run in a GPU session); a cell of another value width asserts the op's refusal by name
(its channel shares are not built). A cell with an entry state hands the kernel its drawn entry as the dense state's
planes (the
page format, the state's leaf order): the reference starts from what the planes hold (their `materialize()`), and the state the
kernel stores at exit is held to the reference's. The decomposition test runs no kernel.

Symbols: ``W`` the window (`fsla.ops.window.window_of`, the device's), ``L`` tokens, ``C`` value channels.
"""
from __future__ import annotations

import dataclasses

import pytest
import torch

import fsla
from fsla.ops import carry as carry_ops
from fsla.ops.prefill import reader_factor
from fsla.ops.state_format import encode_pages
from fsla.ops.window import window_of
from measure.cells import carry_cells, realize
from measure.subjects import bundle_of
from tests.oracle import reference
from tests.oracle.fixtures import assert_planted_errors_fail, assert_slots_close, carry_rule_cells, relative, with_gain
from tests.oracle.tolerances import CARRY_DEN, CARRY_NUM, CARRY_STATE

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="cuda required")

ORACLE_CELLS = carry_cells(tier="oracle")
#: the cells the carry builds: every depth, 64 value channels, fresh or entering with a drawn state
BUILT = [c for c in ORACLE_CELLS if c.dv == 64]
#: the cells of a form the op refuses by name: another value width
REFUSED = [c for c in ORACLE_CELLS if c not in BUILT]
IDS = [cell.name for cell in BUILT]
#: the cells entering with a drawn state, whose exit state is held to the reference's
CARRIED = [c for c in BUILT if c.state == "carried"]


def _state(spec, routes, values):
    """The cell's drawn entry (``[B H_w, N, DV + 1]`` fp32, the declared leaf order) as a dense state: its pages
    encoded in the state's leaf
    order, or ``None`` for a fresh cell."""
    entry = realize(spec).entry
    if entry is None:
        return None
    entry = entry.to(values.device)
    state = fsla.dense_state(routes.topology, batch=routes.batch, write_heads=routes.write_heads, d_v=values.shape[-1],
                             device=values.device)
    fmt, widths = state.format, tuple(routes.topology.widths)
    D, cols = len(widths), entry.shape[-1]
    stored = entry.float().reshape(-1, *widths, cols).permute(0, *(1 + level for level in fmt.order), D + 1)
    state._plane.copy_(encode_pages(stored.reshape(entry.shape[0], -1, 16, cols)))
    return state


def run(spec):
    """``(routes, values, num, den, entry, exit)``: one carry launch over the cell, from its bundle; a carried cell's
    state handed in, and the
    state it stores at exit (a copy of the entry's planes the kernel stores into), else ``None`` for both."""
    routes, values, masks, density = bundle_of(spec, realize(spec))
    entry = _state(spec, routes, values)
    exit_ = None if entry is None else entry.clone()
    num, den = carry_ops.carry(routes, values, masks, density, state_in=None if entry is None else entry._plane,
                               state_out=None if exit_ is None else exit_._plane)
    torch.cuda.synchronize()
    return routes, values, num, den, entry, exit_


def in_truth(x: torch.Tensor, routes) -> torch.Tensor:
    """The carry's ``num`` ``[B, T, H, C]`` or ``den`` ``[B, T, H]`` in the recurrence's units, fp64: times each token's reader
    factor, which the kernels leave out of both sums."""
    B, T, H = routes.batch, routes.tokens, routes.heads
    r = reader_factor(routes).double().reshape(B, H, T).transpose(1, 2)
    return x.double() * (r if x.dim() == 3 else r.unsqueeze(-1))


def ref(routes, values, entry):
    """The inter term's ``(num, den, state at exit)`` in fp64 from the bundle's own operands and the state the call
    enters with (what its planes hold), a zero state where it has none, and each one's cell under the carry's rule
    (`carry_rule_cells`): ``((num, den, state), (num cell, den cell, state cell))``."""
    read, write = routes.dequantized()
    v = values.double()
    state = None if entry is None else entry.materialize().double()
    out = reference.inter_reference(tuple(x.double() for x in read), tuple(x.double() for x in write), v,
                                    routes.topology.widths, window_of(), state_in=state)
    return out, carry_rule_cells(routes, values, out[2], state)


def check(spec, routes, values, num, _den, entry, _exit):
    """``num`` in the recurrence's units, per slot against the inter term's numerator."""
    (want, _, _), (cell, _, _) = ref(routes, values, entry)
    assert_slots_close(in_truth(num, routes), want, rule=CARRY_NUM, what=f"{spec.name} num", cell=cell)


@pytest.mark.parametrize("spec", BUILT, ids=IDS)
def test_the_inter_numerator_is_the_fp64_reference(spec):
    """Every token and channel of ``num`` over the whole call, in the recurrence's units, against the inter term's
    numerator: the state before each window read by the window's tokens, nothing within the window."""
    check(spec, *run(spec))


@pytest.mark.parametrize("spec", BUILT, ids=IDS)
def test_the_inter_denominator_is_the_fp64_reference(spec):
    """Every token's ``den`` over the whole call, in the recurrence's units, against the inter term's denominator."""
    routes, values, _num, den, entry, _exit = run(spec)
    (_, want, _), (_, cell, _) = ref(routes, values, entry)
    assert_slots_close(in_truth(den, routes), want, rule=CARRY_DEN, what=f"{spec.name} den", cell=cell)


def test_the_rule_fails_planted_errors_on_the_kernels_own_output():
    """THE RULE HAS TEETH on the carry's numerator: on a real cell the kernel's output passes, and a wiped median slot
    and the smallest slots moved past their allowance fail."""
    #: two windows at least, at the card's W: a one-window call's inter term is identically zero, nothing to plant
    base = next(c for c in BUILT if c.name == "carry-alt-k4-256x256-T1024")
    spec = dataclasses.replace(base, tokens=max(base.tokens, 2 * window_of()))
    routes, values, num, _den, entry, _exit = run(spec)
    (want, _, _), (cell, _, _) = ref(routes, values, entry)
    assert_planted_errors_fail(in_truth(num, routes), want, rule=CARRY_NUM, what=f"{spec.name} num", cell=cell)


@pytest.mark.parametrize("spec", CARRIED, ids=[c.name for c in CARRIED])
def test_the_exit_state_is_the_fp64_reference(spec):
    """A carried cell's state at exit, every leaf's channels and mass as its planes hold them, against the recurrence's
    state after the call's
    last window: the entry loaded, every window's writes folded, stored once at the page format's rounding."""
    routes, values, _num, _den, entry, exit_ = run(spec)
    (_, _, want), (_, _, cell) = ref(routes, values, entry)
    assert_slots_close(exit_.materialize().double(), want, rule=CARRY_STATE, what=f"{spec.name} state", cell=cell)


@pytest.mark.parametrize("spec", REFUSED, ids=[c.name for c in REFUSED])
def test_a_form_the_carry_does_not_build_is_refused_by_name(spec):
    """A value width other than 64 is refused by the op's entry, before any launch, naming the form: a slice of a wider head
    is not built, and the arm switch refuses a share the build carries no arm of."""
    routes, values, masks, density = bundle_of(spec, realize(spec))
    with pytest.raises(RuntimeError, match="not built|carries no"):
        carry_ops.carry(routes, values, masks, density)


def test_the_decomposition_is_exact():
    """``inter(W) + intra(W)`` is the SAME full recurrence for every ``W``, and equals the canonical fp64 oracle: the
    no-double-count claim, and the reason an inter-only kernel can be gated at all. It runs no kernel."""
    from fsla.ops.constants import READOUT_EPS
    from fsla.ops.naive import naive_fsla
    from tests.oracle.oracle_fixtures import _topology

    spec = next(c for c in ORACLE_CELLS if c.name == "carry-dense-16x16-T1024")
    read, write, gain, v = realize(spec).doubles()
    tot = None
    for W in (1, 8, 64):
        ni, di, _ = reference.inter_reference(read, with_gain(write, gain), v, spec.routing.topology, W)
        na, da = reference.intra_reference(read, with_gain(write, gain), v, spec.routing.topology, W)
        cur = (ni + na, di + da)
        if tot is None:
            tot = cur
        else:
            assert relative(cur[0], tot[0]) < 1e-12
            assert relative(cur[1], tot[1]) < 1e-12
    topology = _topology(spec.routing.topology)
    y, _ = naive_fsla(v, read, with_gain(write, gain), topology, None, output_final_state=False)
    assert relative(tot[0] / (tot[1][..., None] + READOUT_EPS), y) < 1e-10
