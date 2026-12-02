"""THE NUMERIC BAND, stated ONCE for every tier that grades against the oracle.

The comparison basis is fixed by the arms, not by a file: the fp64 oracle
(`fsla.ops.naive.naive_fsla`) is the reference, the kernel arm stores bf16, and
the derived budget is therefore the **bf16 family bound**

    BF16_RTOL = 1e-2      (u_bf16 = 2^-8 = 3.9e-3 per requantization)

Every suite that compares a kernel launch to the oracle imports this number.
That is the point of the module: a tolerance restated per file is a tolerance
that can be widened in one file by somebody who did not have to say so in a
diff a reviewer of the numeric contract would read.

THE COMPARISON IS THE ORACLE'S OUTPUT AGAINST THE KERNEL'S, SLOT BY SLOT, and nothing else
(`tests.oracle.fixtures.assert_slots_close`; Blake, 2026-12-02). What a slot may be off by is
each kernel's RULE (`Rule` below), a function of the oracle's output and the cell that returns,
for every slot, a tuple of CLAUSES. A clause is an ``(atol, rtol)`` pair, either optional, and
a slot PASSES it when its absolute error is at most ``atol`` OR its relative error (to the
oracle's value) is at most ``rtol``: it may be off by ``max(rtol * |oracle|, atol)``, and a
clause with one bound set is just that bound. A slot must pass EVERY clause, so its allowance
is the smallest clause's; a slot whose allowance is zero must be exact, and a slot that is not
finite on either side fails. The test consumes the clauses blindly: no envelope, no second
oracle run, no derived term beside the rule. What a kernel's arithmetic or its upstream seam
declares reaches the rule through the CELL (`Cell`), which the rule reads.

Never a global max: the readout is a ratio whose denominator is accumulated write mass,
so the cold start's `|y|` exceeds the rest of the sequence by orders of magnitude.

MEASURED 2026-09-14 (`pytest --oracle-margins=<file>` records every comparison, the clause
each slot was bound by and the frontier the clauses are read off): one decode step's `y`
reads a random-signed entry state over up to 65536 leaves, so its terms cancel to about a
fortieth of their sizes, which is why its clauses are absolute caps and not relative ones.
The decode state is graded through the declared store (`fixtures.stored_step`), its clauses
measured under it on an H100, 2026-11-29 (see `DECODE_STATE`): worst 0.436 of its allowance.
The TEETH are planted on the kernels' own outputs (`fixtures.assert_planted_errors_fail`).
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import NamedTuple

import torch

#: The derived bf16 family budget. See the module docstring for the derivation.
BF16_RTOL = 1e-2

#: One bf16 rounding's largest relative error: a round to nearest moves an 8-significant-bit value by at most 2^-8
#: of itself, and keeping a float's HIGH HALF (a truncation) by at most two of them.
U_BF16 = 2.0 ** -8

#: THE PRODUCTION ENTMAX SOLVE'S RATIFIED TOLERANCES against the fp64 reference solve (values and their gradients),
#: and the stored bf16 levels' (`tests/integration/test_production_levels.py` states their derivation beside the seam).
#: Never loosened.
ENTMAX_RTOL, ENTMAX_ATOL = 2e-5, 2e-6
ENTMAX_GRAD_RTOL, ENTMAX_GRAD_ATOL = 5e-5, 5e-6
STORED_ROUTE_RTOL, STORED_ROUTE_ATOL = 4e-3, 2e-3


class Clause(NamedTuple):
    """ONE CLAUSE of a slot's rule: the slot passes it when its absolute error is at most ``atol`` OR its relative error
    is at most ``rtol`` (so it may be off by ``max(rtol * |oracle|, atol)``); a bound left None is not set, and a clause
    with one bound is just that bound. ``atol`` is a number or a tensor of the oracle's shape (a per-slot bound)."""

    atol: float | torch.Tensor | None = None
    rtol: float | None = None


@dataclass(frozen=True)
class Cell:
    """THE FACTS OF THE CELL a rule reads, that the oracle's output does not carry: ``upstream_atol``, an absolute error
    the cell's own upstream declares and derives (a seam's declared error, the decode store's derived step allowance), a
    float or a tensor of the oracle's shape, added to every clause's atol (a clause with only an rtol gains an atol
    of it); and ``magnitudes``, the operand-side sizes a rule that derives its own clause from them reads."""

    upstream_atol: float | torch.Tensor = 0.0
    magnitudes: torch.Tensor | None = None


@dataclass(frozen=True)
class Rule:
    """ONE KERNEL'S TOLERANCE RULE (or that of anything else compared to an oracle): called with the oracle's output and
    the cell it returns the tuple of `Clause` every slot of the output must pass. ``clauses`` are its measured or derived
    clauses, the same for every slot; ``derive``, where the rule reads the output or the cell for a clause, returns more
    (``derive(reference, cell)``). The cell's ``upstream_atol`` is added to every clause's atol. No gate states its own
    numbers: every one names a rule here."""

    name: str
    clauses: tuple[Clause, ...]
    derive: Callable[[torch.Tensor, Cell], tuple[Clause, ...]] | None = None

    def __call__(self, reference: torch.Tensor, cell: Cell | None = None) -> tuple[Clause, ...]:
        cell = cell if cell is not None else Cell()
        clauses = self.clauses + (self.derive(reference, cell) if self.derive is not None else ())
        up = cell.upstream_atol
        if not isinstance(up, torch.Tensor) and up == 0.0:
            return clauses
        return tuple(Clause(atol=(0.0 if c.atol is None else c.atol) + up, rtol=c.rtol) for c in clauses)


def _derive_projection(reference, cell):
    """The projection's declared class: a bf16-operand, fp32-accumulate, bf16-out GEMM is off by at most
    ``2^-8 (2 sum_k |x_k| |W_k| + |z|)`` a logit (the operand sum before cancellation, the output): the cell's
    ``magnitudes`` are the operand sum, the same projection run in fp64 on the parameters' magnitudes."""
    assert cell.magnitudes is not None, "the projection's rule reads the operand magnitudes from its cell"
    return (Clause(atol=U_BF16 * (2.0 * cell.magnitudes.double() + reference.double().abs())),)


#: THE CLAUSES ARE MEASURED, and these are the measurements (`pytest --oracle-margins=FILE`, read with
#: `fixtures.frontier_rtols`): for each relative error, the largest ABSOLUTE error any slot past it took on the whole
#: battery, from the comparisons that passed. A clause declares that relative error with twice that absolute error, so
#: no measured slot is inside a clause it fails; a re-measurement is read the same way. A rule's numbers are re-measured
#: when the cells or the hardware change, and tightening is always the safe direction. MEASURED 2026-09-15 on RTX 3080 Ti
#: (sm_86), the oracle, integration and entmax tiers: 2,700 comparisons, with the envelope of multilinear outputs held
#: beside the clauses; the envelope is gone (2026-12-02), so a slot it alone bound is held by the clauses alone until
#: a device run re-reads the frontier.
DECODE_Y = Rule("decode y", clauses=(Clause(atol=3.52e-3), Clause(atol=1.25e-3, rtol=1.0), Clause(atol=3.35e-4, rtol=1e2)))
#: The gates grade the state against the mirrored store (`fixtures.stored_step`), whose derived allowance the cell
#: carries (``upstream_atol``) and charges the int8 store's rounding, and these clauses are measured under it (Blake,
#: 2026-11-29): the oracle tier on an H100 (sm_90a), `//measure:store_oracle_tier` sample
#: 20261129T183121Z-846385-d33fb2b3 at 42bd040e
#: (data:records/fsla/measure/store_oracle_tier/20261129T183121Z-846385-d33fb2b3/output.json), 38 passing comparisons
#: over 129,049,600 slots (the planted ones excluded, every planted slot failed): the frontier 1.431e-6 past rel 0,
#: 2.384e-7 past 1e-2, 0 past 1e-1, so twice each; worst 0.436 of the allowance.
DECODE_STATE = Rule("decode state", clauses=(Clause(atol=2.862e-6), Clause(atol=4.768e-7, rtol=1e-2), Clause(rtol=1e-1)))
#: The logits' measured clauses (2026-09-14: worst 0.42 of the allowance) and the projection class's own per-slot clause.
PROJECTION_LOGITS = Rule("projection logits", clauses=(Clause(atol=1.32e-1), Clause(atol=6.42e-2, rtol=1.0), Clause(rtol=1e1)),
                         derive=_derive_projection)
ENTMAX_VALUES = Rule("entmax values", clauses=(Clause(atol=8.34e-2), Clause(atol=ENTMAX_ATOL, rtol=ENTMAX_RTOL)))
ENTMAX_GRADIENTS = Rule(
    "entmax gradients", clauses=(Clause(atol=5.96e-5), Clause(atol=ENTMAX_GRAD_ATOL, rtol=ENTMAX_GRAD_RTOL))
)
STORED_LEVELS = Rule("stored bf16 levels", clauses=(Clause(atol=1.52e-1), Clause(atol=BF16_RTOL, rtol=BF16_RTOL)))
#: THE SOLVE'S OWN bf16 STORED FORM against the reference's value rounded to bf16 (the CUDA solve writes bf16 and
#: nothing else): one bf16 unit in the last place, `2^-7` of the value (a round to nearest moves a value by at most
#: `2^-8` of itself, and the reference's own rounding may land on the neighbouring side of the cut), over the absolute
#: floor the fp32 form was held to (`ENTMAX_ATOL`). Derived, not measured.
ENTMAX_STORED_VALUES = Rule("entmax stored values", clauses=(Clause(atol=ENTMAX_ATOL, rtol=2.0 ** -7),))
#: THE ENTMAX AND SOFTMAX BACKWARDS' GRADIENTS INTO THE LOGITS, against the reference's gradient evaluated in fp64 at
#: the SAME stored bf16 values the backward reads (`tests/oracle/stored_vjp.py`), so both sides evaluate one nonlinear
#: function at one point. What is left is the kernel's fp32 arithmetic and the rounding of its bf16 result (`U_BF16` of
#: the slot): the family budget `BF16_RTOL` on the result over the absolute floor this rule already carries
#: (`ENTMAX_GRAD_ATOL`, the fp32 form's). Derived, not measured; the device run's margins (`--oracle-margins`) are to be
#: recorded. The error against the oracle's gradient at the unrounded values is reported.
ENTMAX_GRADIENTS_FROM_STORED = Rule(
    "entmax gradients from stored values", clauses=(Clause(atol=ENTMAX_GRAD_ATOL, rtol=BF16_RTOL),)
)
STORED_ROUTE = Rule(
    "stored route", clauses=(Clause(atol=2 * STORED_ROUTE_ATOL), Clause(atol=STORED_ROUTE_ATOL, rtol=STORED_ROUTE_RTOL))
)

#: THE FUSED PRODUCER'S PLANES (tests/oracle/test_produce_vs_composition.py), each against the fp64 composition on the
#: launch's own bf16 inputs, SEEDED from the clauses that test held before it graded per slot (2026-12-02): STATED, not
#: yet measured; the device run's margins (`--oracle-margins`, read with `fixtures.frontier_rtols`) are owed and tighten
#: them. A stored fp32 scale within 1e-3 of the exact solve's row max (relative to the slot; the 1e-30 floor is the
#: assert's own).
PRODUCE_SCALE = Rule("produce scale", clauses=(Clause(atol=1e-30, rtol=1e-3),))
#: A u8 digit within one of ``rint(255 level / max)`` (a digit is an integer, so one digit is an absolute clause).
PRODUCE_DIGIT = Rule("produce digit", clauses=(Clause(atol=1.0),))
#: The value plane within a bf16 step of the composition's: ``2^-7`` of the slot, over the plane's own ``2^-7`` of its largest.
PRODUCE_VALUES = Rule("produce values", clauses=(),
                      derive=lambda reference, cell: (Clause(atol=2.0 ** -7 * float(reference.abs().max()), rtol=2.0 ** -7),))
#: With the lo plane, each level rebuilt from its hi digit and lo byte within 1e-3 of ITS ROW's largest (the reference's
#: last axis), an exact zero rebuilt to exactly zero (a slot whose level is zero has no allowance).
PRODUCE_LO_LEVELS = Rule(
    "produce lo-plane levels",
    clauses=(),
    derive=lambda reference, cell: (
        Clause(atol=torch.where(reference == 0, 0.0, 1e-3 * reference.abs().amax(-1, keepdim=True))),
    ),
)
#: The gain plane, the exact softplus of the gain's logit, within 1e-3 over a 1e-6 floor.
PRODUCE_GAIN = Rule("produce gain", clauses=(Clause(atol=1e-6, rtol=1e-3),))

#: THE INTRA'S PLANES (tests/oracle/test_intra_vs_oracle.py), each against the fp64 within-window term on the bundle's
#: own dequantized operands, DERIVED, not measured: a pair's weight is its levels' exact integer products multiplied in
#: fp32 with the writer's factor (at most seven fp32 roundings at four levels, under 2^-21 of it), rounded once to bf16
#: (`U_BF16` of it), times a raw bf16 value exactly, summed in fp32 over at most a window's 1,024 writers (under 2^-14
#: of the sum of the terms' sizes); every term is a nonnegative weight times a value, so a slot is off by at most `(2^-8
#: + 2^-14 + 2^-21)` of its operand magnitude `sum_s P(t, s) |v(s)|` (the cell's ``magnitudes``, the same term on the
#: values' magnitudes; the den's are its own sums), held at `2^-7` of it. The device run's margins (`--oracle-margins`,
#: read with `fixtures.frontier_rtols`) are owed and tighten it.
INTRA_MAGNITUDE = 2.0 ** -7


def _derive_intra(reference, cell):
    """The intra's derived class: `INTRA_MAGNITUDE` of each slot's operand magnitude, the cell's ``magnitudes``."""
    assert cell.magnitudes is not None, "the intra's rule reads the operand magnitudes from its cell"
    return (Clause(atol=INTRA_MAGNITUDE * cell.magnitudes.double()),)


INTRA_NUM = Rule("intra num", clauses=(), derive=_derive_intra)
INTRA_DEN = Rule("intra den", clauses=(), derive=_derive_intra)

#: THE COMPOSED PREFILL'S READOUT AND STATE (tests/oracle/test_prefill_vs_oracle.py), each against the fp64 recurrence
#: on the bundle's own dequantized operands, DERIVED, not measured, and RULED (Blake, 2026-12-02: these values). Every
#: pair's weight is a nonnegative product of its levels, so each sum is off by at most a share of its OPERAND MAGNITUDE,
#: the same sum on the values' magnitudes. The carry's path rounds three times to bf16 (the write coefficient's
#: expansion, the published image of the state, the read coefficient's expansion: `U_BF16` of a term or of a leaf's
#: `|S|`, which is at most its terms' magnitude) and sums in fp32 (the fold over the windows, the readout over a box,
#: the CTAs' reductions: under 2^-12 of the magnitude at 64K tokens); the intra's is under `INTRA_MAGNITUDE`. So `num`
#: and `den` are each off by at most `PREFILL_MAGNITUDE` (`3 * 2^-8 + 2^-12 < 2^-6`) of their magnitudes, and the
#: readout `y = num / (den + eps)` by at most `PREFILL_MAGNITUDE / (1 - PREFILL_MAGNITUDE)` of `(M + |y| den) / (den +
#: eps)`, `M` the numerator's magnitude (the cell's ``magnitudes``, the test's `readout_magnitude`). The state the call
#: hands back is the fold's sums alone, one bf16 rounding (the expansion) and fp32 sums: `PREFILL_STATE_MAGNITUDE`
#: (`2^-8 + 2^-12 < 2^-7`) of its magnitude, the cell's ``upstream_atol`` charging the store's rounding (twice the s24
#: quantum, `fixtures.state_quantum`, as the decode state's); the chained call's readout adds the entry state's store
#: rounding read through each reader's leaf weights (`fixtures.entry_rounding`). The device run's margins
#: (`--oracle-margins`, read with `fixtures.frontier_rtols`) record the worst error a rule allows; they are owed.
PREFILL_MAGNITUDE = 2.0 ** -6
PREFILL_STATE_MAGNITUDE = 2.0 ** -7


def _derive_prefill_readout(reference, cell):
    """The readout's derived class: `PREFILL_MAGNITUDE / (1 - PREFILL_MAGNITUDE)` of each slot's `(M + |y| den) / (den +
    eps)`, the cell's ``magnitudes``."""
    assert cell.magnitudes is not None, "the prefill readout's rule reads the readout's magnitudes from its cell"
    return (Clause(atol=PREFILL_MAGNITUDE / (1.0 - PREFILL_MAGNITUDE) * cell.magnitudes.double()),)


def _derive_prefill_state(reference, cell):
    """The handed-back state's derived class: `PREFILL_STATE_MAGNITUDE` of each slot's magnitude, the cell's ``magnitudes``."""
    assert cell.magnitudes is not None, "the prefill state's rule reads the state's magnitudes from its cell"
    return (Clause(atol=PREFILL_STATE_MAGNITUDE * cell.magnitudes.double()),)


PREFILL_READOUT = Rule("prefill readout", clauses=(), derive=_derive_prefill_readout)
PREFILL_STATE = Rule("prefill state", clauses=(), derive=_derive_prefill_state)

#: THE CARRY'S OWN OUTPUTS (tests/oracle/test_carry_vs_oracle.py), DERIVED from its arithmetic and ruled (Blake, 2026-12-02;
#: docs/specs/kernels/carry.md#oracle-rule): `num` and `den` within `CARRY_MAGNITUDE`, the exit state within
#: `CARRY_STATE_MAGNITUDE` and the store's rounding, of their operand magnitudes (`fixtures.carry_rule_cells`).
CARRY_MAGNITUDE = 2.0 ** -6
CARRY_STATE_MAGNITUDE = 2.0 ** -7


def _derive_carry(reference, cell):
    """The carry's ``num`` and ``den`` class: `CARRY_MAGNITUDE` of each slot's operand magnitude, the cell's ``magnitudes``."""
    assert cell.magnitudes is not None, "the carry's rule reads the operand magnitudes from its cell"
    return (Clause(atol=CARRY_MAGNITUDE * cell.magnitudes.double()),)


def _derive_carry_state(reference, cell):
    """The carry's exit state class: `CARRY_STATE_MAGNITUDE` of each slot's magnitude, the cell's ``magnitudes``."""
    assert cell.magnitudes is not None, "the carry state's rule reads the state's magnitudes from its cell"
    return (Clause(atol=CARRY_STATE_MAGNITUDE * cell.magnitudes.double()),)


CARRY_NUM = Rule("carry num", clauses=(), derive=_derive_carry)
CARRY_DEN = Rule("carry den", clauses=(), derive=_derive_carry)
CARRY_STATE = Rule("carry state", clauses=(), derive=_derive_carry_state)

#: EVERY RULE, for the test that holds each to declaring its clauses and their measurement.
RULES = (
    DECODE_Y,
    DECODE_STATE,
    PROJECTION_LOGITS,
    ENTMAX_VALUES,
    ENTMAX_GRADIENTS,
    ENTMAX_STORED_VALUES,
    ENTMAX_GRADIENTS_FROM_STORED,
    STORED_LEVELS,
    STORED_ROUTE,
    PRODUCE_SCALE,
    PRODUCE_DIGIT,
    PRODUCE_VALUES,
    PRODUCE_LO_LEVELS,
    PRODUCE_GAIN,
    INTRA_NUM,
    INTRA_DEN,
    PREFILL_READOUT,
    PREFILL_STATE,
    CARRY_NUM,
    CARRY_DEN,
    CARRY_STATE,
)

#: Where the per-slot check records its margins: `--oracle-margins`, set by `tests/conftest.py`; None records nothing.
MARGINS_FILE = None
