# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""K31 the cells: the routing draws, the plane crossings, and the build stamp gate.

``k_tok`` (a token's nonzero digits per level, the routing sparsity) is a property
of the DRAW here and of nothing in the kernel -- which is the design's whole claim,
so the fixtures state it explicitly and the kernel is never told.
"""
from __future__ import annotations

import json
import math

import torch

from fsla.ops import carry as carry_ops
from fsla.ops.state_format import _EXP_MIN, _MANTISSA_MAX
from tests.oracle import reference, tolerances


def simplex(shape, k_tok, gen, device, live=None):
    """A row-normalized draw with exactly ``k_tok`` nonzeros per row, or dense.

    ``live`` truncates the row to its FIRST ``live`` digits -- STRUCTURED support, as
    against ``k_tok``'s unstructured one. The two are different questions: unstructured
    sparsity at long ``T`` still reaches every atom, so only a truncation can produce an
    atom the routing never touches (the idle-resident cell). It is applied after both
    draws so a cell's RNG stream does not depend on it.
    """
    x = torch.rand(shape, device=device, dtype=torch.float64, generator=gen)
    if k_tok is not None and k_tok < shape[-1]:
        keep = torch.zeros(shape, device=device, dtype=torch.float64)
        idx = torch.argsort(torch.rand(shape, device=device, generator=gen), dim=-1)[..., :k_tok]
        keep.scatter_(-1, idx, 1.0)
        x = x * keep
    if live is not None and live < shape[-1]:
        x[..., live:] = 0.0
    return x / x.sum(-1, keepdim=True)


def with_gain(write, g_write):
    """A fixture's write levels with its drawn gain folded into level 0, as a producer folds its own
    (docs/specs/interface/operands.md): ``W = g prod_l k_l`` either way, and each level's share is unchanged."""
    write = tuple(write)
    return (write[0] * g_write[..., None].to(write[0].dtype), *write[1:])


def assert_fresh_binary():
    """DEVICE-SIDE, because a path or hash check cannot catch an extension trap: the carry family's build stamp is
    a fact only a built kernel produces (`fsla.ops.carry.build_stamp`)."""
    return carry_ops.build_stamp()


def clause_allowances(reference, clauses):
    """Each clause's allowance per slot, stacked: a slot may be off by ``max(rtol * |oracle|, atol)`` under a clause, a
    bound left unset not counting (`tolerances.Clause`). Every derived term is moved to the reference's device and fp64 here:
    a rule's clause or cell may be built on the host while the oracle's output is on a card."""
    s = reference.double().abs()
    zero = torch.zeros_like(s)
    rows = []
    for clause in clauses:
        assert clause.atol is not None or clause.rtol is not None, "a clause sets at least one bound"
        atol = zero if clause.atol is None else torch.as_tensor(clause.atol, dtype=torch.float64, device=s.device).expand_as(s)
        rtol = zero if clause.rtol is None else clause.rtol * s
        rows.append(torch.maximum(atol, rtol))
    return torch.stack(rows)


def allowances(reference, rule, cell=None):
    """Each slot's allowed error under ``rule`` (`tolerances.Rule`, read at the oracle's output and the cell), and which
    clause sets it: a slot must pass EVERY clause, so its allowance is the smallest clause's. Returns ``(allowance,
    binding)``, ``binding`` the index of the tightest clause per slot."""
    clauses = rule(reference, cell)
    if not clauses:
        return torch.full_like(reference.double(), math.inf), torch.zeros_like(reference, dtype=torch.long)
    allowance, binding = clause_allowances(reference, clauses).min(dim=0)
    return allowance, binding


def assert_slots_close(actual, reference, *, rule, what, cell=None):
    """THE ORACLE RULE, PER SLOT: the kernel and the oracle produce the same shape, and each slot's error is inside the
    allowance its kernel's ``rule`` (`tolerances.py`) returns for it (`allowances`): the slot passes a clause when its
    absolute error is within the clause's ``atol`` OR its relative error within its ``rtol``, and must pass every clause.
    The test reads nothing else: what the cell declares (an upstream seam's error) is in the ``cell`` the rule reads.
    A slot whose allowance is zero must be exactly zero; a slot that is not finite on either side fails. The failure
    names how many slots failed and the worst one: its error over its allowance, and the clause that set it.
    """
    a, r = actual.double(), reference.double()
    assert a.shape == r.shape, f"{what}: the kernel's shape {tuple(a.shape)} is not the oracle's {tuple(r.shape)}"
    clauses = rule(r, cell)
    allowance, binding = allowances(r, rule, cell)
    err = (a - r).abs()
    bad = ~(err <= allowance)
    ratio = torch.where(err == 0, 0.0, err / allowance).nan_to_num(nan=math.inf)
    _record_margins(rule, len(clauses), what, err, r, ratio, bad, binding)
    if bool(bad.any()):
        i = int(torch.argmax(ratio.flatten()))
        where = tuple(int(x) for x in torch.unravel_index(torch.tensor(i), a.shape))
        term = clauses[int(binding.flatten()[i])]
        named = f"clause (atol {term.atol if not isinstance(term.atol, torch.Tensor) else 'per slot'}, rtol {term.rtol})"
        raise AssertionError(
            f"{what}: {int(bad.sum())} of {err.numel()} slots are off the oracle ({rule.name}); the worst, at {where}, "
            f"is off by {float(err.flatten()[i]):.4g} against an allowance of {float(allowance.flatten()[i]):.4g} set by "
            f"{named} (kernel {float(a.flatten()[i]):.6g}, oracle {float(r.flatten()[i]):.6g})")


#: One fp32 rounding's largest relative error, the unit the deposit's ``w v`` is charged in (`deposit_rounding`).
U_FP32 = 2.0 ** -24


def deposit_rounding(levels):
    """The fp32 deposit's ``w v`` against the oracle's, relative to ``|w v|``: a level's amplitude is two products on
    the device and one on the host (3 units a level), ``w`` is ``D - 1`` products and ``w v`` one: ``4 D`` units."""
    return 4 * levels * U_FP32


def state_quantum(state):
    """Each slot's storage quantum in the int8 state format, ``2^e`` with ``e = max(k - 23, -126)`` from its (leaf,
    32-channel group)'s largest magnitude ``f * 2^k``, the channels past ``d_v`` zero; zero on the mass column and on an
    all-zero group (`fsla.ops.state_format.encode_pages`)."""
    d_v = state.shape[-1] - 1
    DV = -(-d_v // 32) * 32
    values = torch.nn.functional.pad(state[..., :d_v].double(), (0, DV - d_v))
    groups = values.reshape(*state.shape[:-1], DV // 32, 32)
    amax = groups.abs().amax(-1, keepdim=True)
    _, k = torch.frexp(amax)
    quantum = torch.ldexp(torch.ones_like(groups), (k - 23).clamp_min(_EXP_MIN).expand_as(groups))
    quantum = torch.where(amax == 0, torch.zeros_like(quantum), quantum).reshape(*state.shape[:-1], DV)[..., :d_v]
    return torch.cat([quantum, torch.zeros_like(state[..., d_v:]).double()], -1)


def state_rounded(state):
    """THE DECLARED STORE in fp64 (docs/guides/testing.md#tolerance-discipline, rule 3): every leaf-channel rounded once to its
    group's s24 quantum (`state_quantum`) and held inside the mantissa's bound, the mass untouched. It is the identity
    on a stored state, so it rounds exactly the leaves a step wrote."""
    quantum = state_quantum(state)
    d_v = state.shape[-1] - 1
    out = state.double().clone()
    q = quantum[..., :d_v]
    m = torch.round(out[..., :d_v] / q.clamp_min(2.0 ** -149)).clamp(-_MANTISSA_MAX, _MANTISSA_MAX)
    out[..., :d_v] = torch.where(q == 0, out[..., :d_v], m * q)
    return out


def stored_step(state, before, levels, allowance=None):
    """One decode step's oracle ``state`` (the fp64 recurrence's, from ``before``) through the declared store
    (`state_rounded`), and each slot's DERIVED allowance, carried along a chain; the allowance is the cell's
    ``upstream_atol`` (`tolerances.Cell`). A step that writes a leaf moves the kernel's stored value from the mirror's by at
    most ``2 q + deposit_rounding(D) |w v|``: the kernel rounds its fp32 deposit (one `fmaf`, within ``q / 4`` at the top
    of its group) at its own group's exponent (``q / 2``, and a quantum at most ``2 q`` where the fp32 group maximum
    crosses a power of two), the mirror rounds the fp64 deposit (``q / 2``), and ``w v`` is fp32. ``q`` is the mirror's
    quantum (`state_quantum`) and ``|w v|`` the step's deposit, which is ``|state - before|``: one product, no
    cancellation to charge. A leaf the step did not write (its mass unchanged) adds nothing, so the clauses alone hold
    it, and the mass (``m + w`` in fp32) likewise. ``before`` is the step's entry state; ``levels`` the routing's ``D``.
    Returns ``(rounded state, allowance)``."""
    prior = before.double()
    rounded = state_rounded(state)
    written = (state[..., -1] != prior[..., -1]).unsqueeze(-1)
    deposit = (state.double() - prior).abs()
    step = 2.0 * state_quantum(rounded) + deposit_rounding(levels) * deposit
    step = torch.where(written, step, torch.zeros_like(step))
    step[..., -1] = 0.0
    return rounded, step if allowance is None else allowance + step


def prefill_magnitudes(routes, values, entry=None):
    """``(M, den)`` in fp64 on the bundle's own dequantized operands (`tests/oracle/reference.py`): the prefill's
    numerator on the values' magnitudes ``[B, T, H, d_v]`` -- its OPERAND MAGNITUDE, every pair's nonnegative weight
    times ``|v|``, the inter term's from ``|entry|`` where a state enters -- and its denominator ``[B, T, H]``, the
    inter and the intra terms summed."""
    from fsla.ops.window import window_of

    read, write = routes.dequantized()
    read, write = tuple(x.double() for x in read), tuple(x.double() for x in write)
    widths, window, v = routes.topology.widths, window_of(), values.double().abs()
    state_in = None if entry is None else entry.double().abs()
    inter_num, inter_den, _ = reference.inter_reference(read, write, v, widths, window, state_in=state_in)
    intra_num, intra_den = reference.intra_reference(read, write, v, widths, window)
    return inter_num + intra_num, inter_den + intra_den


def prefill_readout_cell(routes, values, y_ref, entry=None, upstream=0.0):
    """THE READOUT'S CELL (`tolerances.PREFILL_READOUT`): its ``magnitudes`` ``(M + |y| den) / (den + eps)`` per slot,
    from :func:`prefill_magnitudes` and the oracle's readout ``y_ref``; ``upstream`` a numerator error the call's entry
    declares (the stored state's rounding read back), carried over the same denominator as its ``upstream_atol``."""
    from fsla.ops.constants import READOUT_EPS

    M, den = prefill_magnitudes(routes, values, entry)
    den = den.unsqueeze(-1)
    over = den + READOUT_EPS
    return tolerances.Cell(magnitudes=(M + y_ref.double().abs() * den) / over, upstream_atol=upstream / over)


def carry_rule_cells(routes, values, state_ref, entry=None):
    """THE CARRY'S CELLS ``(num, den, state)`` (`tolerances.CARRY_NUM`, `CARRY_DEN`, `CARRY_STATE`): each one's
    ``magnitudes`` the inter term on the values' magnitudes ``|v|`` and ``|entry|`` -- every weight is nonnegative, so
    this is each output's OPERAND MAGNITUDE -- and the state's ``upstream_atol`` the store's rounding, twice the s24
    quantum of the oracle's state ``state_ref`` (:func:`state_quantum`)."""
    from fsla.ops.window import window_of

    read, write = routes.dequantized()
    read, write = tuple(x.double() for x in read), tuple(x.double() for x in write)
    state_in = None if entry is None else entry.double().abs()
    num, den, state = reference.inter_reference(read, write, values.double().abs(), routes.topology.widths, window_of(),
                                                state_in=state_in)
    return (tolerances.Cell(magnitudes=num), tolerances.Cell(magnitudes=den),
            tolerances.Cell(magnitudes=state, upstream_atol=2.0 * state_quantum(state_rounded(state_ref))))


def prefill_state_cell(routes, values, state_ref, entry=None):
    """THE HANDED-BACK STATE'S CELL (`tolerances.PREFILL_STATE`): the carry's exit state's (:func:`carry_rule_cells`),
    the state the call hands back."""
    return carry_rule_cells(routes, values, state_ref, entry)[2]


def entry_rounding(routes, state_ref):
    """The numerator error ``[B, T, H, d_v]`` a call reads from its entry state's store: each leaf-channel off the
    oracle's by at most twice its s24 quantum (:func:`state_quantum`), read through every reader's leaf weights (the
    inter term on a state of those quanta, no deposit)."""
    from fsla.ops.window import window_of

    read, write = routes.dequantized()
    read, write = tuple(x.double() for x in read), tuple(x.double() for x in write)
    quanta = 2.0 * state_quantum(state_rounded(state_ref))
    B, T, H_w = routes.batch, routes.tokens, routes.write_heads
    zero = torch.zeros(B, T, H_w, quanta.shape[-1] - 1, dtype=torch.float64, device=quanta.device)
    num, _den, _ = reference.inter_reference(read, write, zero, routes.topology.widths, window_of(), state_in=quanta)
    return num


def assert_planted_errors_fail(actual, reference, *, rule, what, cell=None):
    """THE RULE HAS TEETH ON THIS OUTPUT. The kernel's own output passes, and mutants of it fail: the slot of median
    size wiped to zero (a dropped contribution the allowance must not swallow), the sixteen smallest allowances exceeded
    by half (the smallest slots are held, not waved through), and for each clause of the rule, the slot of median
    size among those that clause holds tightest moved half past that clause's own allowance, so a clause another one
    out-binds nowhere is still shown to hold what it declares."""
    assert_slots_close(actual, reference, rule=rule, what=what, cell=cell)
    a, r = actual.double().contiguous(), reference.double().contiguous()
    allowance, binding = allowances(r, rule, cell)
    per_clause = clause_allowances(r, rule(r, cell))
    nonzero = (r != 0).flatten().nonzero().squeeze(1)
    median = nonzero[torch.argsort(r.abs().flatten()[nonzero])[nonzero.numel() // 2]]
    wiped = a.clone()
    wiped.view(-1)[median] = 0.0
    small = a.clone()
    smallest = torch.topk(allowance.flatten(), min(16, allowance.numel()), largest=False).indices
    small.view(-1)[smallest] = r.view(-1)[smallest] + 1.5 * allowance.view(-1)[smallest] + 1e-300
    mutants = [(wiped, "the median slot wiped"), (small, "the smallest allowances exceeded by half")]
    for i, clause in enumerate(rule(r, cell)):
        held = (binding.flatten() == i).nonzero().squeeze(1)
        if held.numel() == 0:
            continue
        slot = held[torch.argsort(r.abs().flatten()[held])[held.numel() // 2]]
        moved = a.clone()
        moved.view(-1)[slot] = r.view(-1)[slot] + 1.5 * per_clause[i].flatten()[slot] + 1e-300
        mutants.append((moved, f"clause {i} exceeded by half where it binds"))
    for mutant, name in mutants:
        try:
            assert_slots_close(mutant, r, rule=rule, what=f"{what}, {name}", cell=cell)
        except AssertionError:
            continue
        raise AssertionError(f"{what}: {name} passes the rule, which therefore cannot see it")


#: THE RELATIVE ERRORS A MARGINS LINE READS ITS FRONTIER AT: a decade grid, and the rule's own declared rtols, because no
#: clause of it may be tighter than the precision contract it states. At each, the largest absolute error among the slots
#: whose relative error exceeds it: the smallest atol a clause at that rtol could declare and still pass the comparison.
FRONTIER_DECADES = tuple(10.0 ** k for k in range(-8, 3))


def frontier_rtols(rule):
    return tuple(sorted({*FRONTIER_DECADES, *(c.rtol for c in rule.clauses if c.rtol)}))


def _record_margins(rule, clauses, what, err, reference, ratio, bad, binding):
    """``pytest --oracle-margins=<file>`` appends one JSON line per comparison: the rule, the worst passing error
    over its allowance (``worst``), how many slots each clause bound (``binding``), and the FRONTIER --
    for each relative error in `frontier_rtols`, the largest absolute error among the slots past it. `tolerances.py`'s
    clauses are read off these lines."""
    out = tolerances.MARGINS_FILE
    if not out:
        return
    rel = torch.where(err == 0, 0.0, err / reference.abs()).nan_to_num(nan=math.inf, posinf=math.inf)
    passing = ratio[~bad]
    counts = torch.bincount(binding.flatten(), minlength=clauses).tolist()
    frontier = {f"{r:g}": float(err[rel > r].max()) if bool((rel > r).any()) else 0.0 for r in frontier_rtols(rule)}
    row = {"output": rule.name, "what": what, "slots": reference.numel(), "failed": int(bad.sum()),
           "worst": float(passing.max()) if passing.numel() else None, "binding": counts, "frontier": frontier}
    with open(out, "a") as f:
        f.write(json.dumps(row) + "\n")


def relative(actual, reference):
    scale = max(1e-30, float(reference.abs().max()))
    return float((actual.double() - reference.double()).abs().max()) / scale
