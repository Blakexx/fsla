# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""THE INTRA AGAINST THE fp64 RECURRENCE: the within-window term of a whole call, per slot, on every central oracle cell
it builds.

THE GATE IS THE TRUTH, NOT A DECLARED ARITHMETIC: this file holds the kernel to `tests/oracle/reference.py`'s
within-window term on the bundle's own dequantized operands. ``num`` and ``den`` are compared in the recurrence's units
-- the kernel's fp32 sums leave each token's reader factor ``r`` out (`fsla.ops.prefill`), so each is multiplied by it
(:func:`in_truth`) -- under the intra's rule (`tests/oracle/tolerances.py`: INTRA_NUM, INTRA_DEN), whose magnitudes are
the same term on the values' magnitudes.

THE INTRA IS BUILT at depth 1 to 4, every level a power of two from 16 to 256 digits and the stored value width, a
multiple of 32 up to 128 (`fsla.ops.intra.reads`), which its arms are; a cell's values are padded to their stored width,
as the call pads them, and its first ``d_v`` channels compared. The oracle's cells of that form run here (the device
tier, written, run in a GPU session); a cell of another form asserts its refusal by name. The intra reads no state, so a
cell's entry state changes nothing it computes.

Symbols: ``W`` the window (`fsla.ops.window.window_of`, the device's), ``L`` tokens, ``C`` value channels.
"""
from __future__ import annotations

import dataclasses

import pytest
import torch

from fsla._state import stored_width
from fsla.ops import intra as intra_ops
from fsla.ops.padding import pad_v
from fsla.ops.prefill import reader_factor
from fsla.ops.window import window_of
from measure.cells import carry_cells, realize
from measure.subjects import bundle_of
from tests.descriptors import call_descriptor
from tests.oracle import reference
from tests.oracle.fixtures import assert_planted_errors_fail, assert_slots_close
from tests.oracle.tolerances import INTRA_DEN, INTRA_NUM, Cell

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="cuda required")

ORACLE_CELLS = carry_cells(tier="oracle")
#: the cells the intra builds: their depth, level widths and the stored width their values are padded to in its law
BUILT = [c for c in ORACLE_CELLS if intra_ops.reads(c.routing.topology, stored_width(c.dv))]
#: the cells of a form the op refuses by name
REFUSED = [c for c in ORACLE_CELLS if c not in BUILT]
IDS = [cell.name for cell in BUILT]


def planes(routes, values, fill: float = 0.0):
    """``(num, den)``: fp32 planes of the call's shape at the values' width, every slot ``fill``."""
    B, T, H = routes.batch, routes.tokens, routes.heads
    num = torch.full((B, T, H, values.shape[-1]), fill, dtype=torch.float32, device=values.device)
    den = torch.full((B, T, H), fill, dtype=torch.float32, device=values.device)
    return num, den


def run(spec, fill: float = 0.0):
    """``(routes, values, num, den)``: one intra launch over the cell, from its bundle, its values padded to their stored
    width as the call pads them, into planes of ``fill`` at that width; ``num`` the first ``d_v`` channels."""
    routes, values, _masks, _density = bundle_of(spec, realize(spec))
    d_v = int(values.shape[-1])
    stored = pad_v(values, stored_width(d_v)).contiguous()
    num, den = planes(routes, stored, fill)
    intra_ops.intra(routes, stored, num, den, call_descriptor(routes, values))
    torch.cuda.synchronize()
    return routes, values, num[..., :d_v], den


def in_truth(x: torch.Tensor, routes) -> torch.Tensor:
    """The intra's ``num`` ``[B, T, H, C]`` or ``den`` ``[B, T, H]`` in the recurrence's units, fp64: times each token's
    reader factor, which the kernels leave out of both sums."""
    B, T, H = routes.batch, routes.tokens, routes.heads
    r = reader_factor(routes).double().reshape(B, H, T).transpose(1, 2)
    return x.double() * (r if x.dim() == 3 else r.unsqueeze(-1))


def ref(routes, values):
    """The within-window term's ``(num, den)`` in fp64 from the bundle's own operands, and their operand magnitudes: the
    same term on the values' magnitudes (the den's are its own)."""
    read, write = routes.dequantized()
    read, write = tuple(x.double() for x in read), tuple(x.double() for x in write)
    widths = routes.topology.widths
    num, den = reference.intra_reference(read, write, values.double(), widths, window_of())
    magnitude, _ = reference.intra_reference(read, write, values.double().abs(), widths, window_of())
    return num, den, magnitude


@pytest.mark.parametrize("spec", BUILT, ids=IDS)
def test_the_intra_numerator_is_the_fp64_reference(spec):
    """Every token and channel of ``num`` over the whole call, in the recurrence's units, against the within-window
    term's numerator: every pair of a window whose writer is not after its reader, nothing across windows."""
    routes, values, num, _den = run(spec)
    num_ref, _den_ref, magnitude = ref(routes, values)
    assert_slots_close(in_truth(num, routes), num_ref, rule=INTRA_NUM, what=f"{spec.name} num",
                       cell=Cell(magnitudes=magnitude))


@pytest.mark.parametrize("spec", BUILT, ids=IDS)
def test_the_intra_denominator_is_the_fp64_reference(spec):
    """Every token's ``den`` over the whole call, in the recurrence's units, against the within-window term's denominator: the
    weights' own sums, the ones column beside the values."""
    routes, values, _num, den = run(spec)
    _num_ref, den_ref, _magnitude = ref(routes, values)
    assert_slots_close(in_truth(den, routes), den_ref, rule=INTRA_DEN, what=f"{spec.name} den", cell=Cell(magnitudes=den_ref))


def test_the_intra_adds_into_the_planes_it_is_given():
    """THE SAME PLANE AS THE CARRY: the intra adds into what the planes hold, never overwrites it -- a slot is one
    item's, added once, so a launch into planes of ones is bit for bit a launch into zeros plus one (the same fp32 add
    of the same sum)."""
    spec = next(c for c in BUILT if c.name == "carry-alt-k4-16x16-T64")
    _routes, _values, num0, den0 = run(spec)
    _routes, _values, num1, den1 = run(spec, fill=1.0)
    assert torch.equal(num1, num0 + 1.0)
    assert torch.equal(den1, den0 + 1.0)


def test_the_rule_fails_planted_errors_on_the_kernels_own_output():
    """THE RULE HAS TEETH on the intra's numerator: on a real cell over two windows the kernel's output passes, and a
    wiped median slot and the smallest slots moved past their allowance fail."""
    base = next(c for c in BUILT if c.name == "carry-alt-k4-256x256-T1024")
    spec = dataclasses.replace(base, tokens=max(base.tokens, 2 * window_of()))
    routes, values, num, _den = run(spec)
    num_ref, _den_ref, magnitude = ref(routes, values)
    assert_planted_errors_fail(in_truth(num, routes), num_ref, rule=INTRA_NUM, what=f"{spec.name} num",
                               cell=Cell(magnitudes=magnitude))


@pytest.mark.parametrize("spec", REFUSED, ids=[c.name for c in REFUSED])
def test_a_form_the_intra_does_not_build_is_refused_by_name(spec):
    """A form outside the kernel's law is refused by the op's entry, before any launch, naming the form."""
    routes, values, _masks, _density = bundle_of(spec, realize(spec))
    num, den = planes(routes, values)
    with pytest.raises(RuntimeError, match="is not built|outside FSLA's prefill contract"):
        intra_ops.intra(routes, values, num, den, call_descriptor(routes, values))
