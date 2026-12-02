# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""THE ORACLE RULE ITSELF, on planted numbers rather than a kernel: a slot passes a clause when its absolute error is
within the clause's atol OR its relative error within its rtol, and must pass every clause; the failure names the clause
that bound; the cell's upstream atol moves every clause's atol; a rule may derive a clause from its cell; and every declared
rule carries clauses with a measurement behind them; and the decode state's declared store, mirrored
(`fixtures.state_rounded`, the codec in fp64) with its derived allowance (`fixtures.stored_step`) holding a host model
of the kernel's fp32 deposit, one step and a chain. No CUDA: nothing here launches anything.
"""
from __future__ import annotations

import pytest
import torch

from fsla.ops.state_format import bytes_equal, decode_pages, encode_pages
from tests.oracle.fixtures import (
    allowances,
    assert_planted_errors_fail,
    assert_slots_close,
    state_rounded,
    stored_step,
)
from tests.oracle.tolerances import (
    CARRY_NUM,
    CARRY_STATE,
    DECODE_STATE,
    DECODE_Y,
    PRODUCE_DIGIT,
    PRODUCE_LO_LEVELS,
    PRODUCE_SCALE,
    PRODUCE_VALUES,
    PROJECTION_LOGITS,
    RULES,
    Cell,
    Clause,
    Rule,
)

ONE_CLAUSE = Rule("one clause", clauses=(Clause(atol=1e-3, rtol=1e-2),))
TWO_CLAUSES = Rule("two clauses", clauses=(Clause(atol=1e-1), Clause(atol=1e-3, rtol=1.0)))


def test_a_clause_is_a_hinge_in_the_allowance_and_the_smallest_clause_binds():
    reference = torch.tensor([0.0, 1e-3, 1.0, 100.0], dtype=torch.float64)
    allowance, binding = allowances(reference, ONE_CLAUSE)
    #: max(rtol * |oracle|, atol): the atol below s = 0.1, the rtol above it
    assert allowance.tolist() == pytest.approx([1e-3, 1e-3, 1e-2, 1.0])
    assert binding.tolist() == [0, 0, 0, 0]
    allowance, binding = allowances(reference, TWO_CLAUSES)
    #: the absolute cap (clause 0) binds on the big slots, the relative clause on the small ones
    assert allowance.tolist() == pytest.approx([1e-3, 1e-3, 1e-1, 1e-1])
    assert binding.tolist() == [1, 1, 0, 0]


def test_a_clause_with_one_bound_is_just_that_bound():
    reference = torch.tensor([0.0, 2.0], dtype=torch.float64)
    assert allowances(reference, Rule("atol only", clauses=(Clause(atol=0.5),)))[0].tolist() == [0.5, 0.5]
    assert allowances(reference, Rule("rtol only", clauses=(Clause(rtol=0.5),)))[0].tolist() == [0.0, 1.0]


def test_the_cells_upstream_atol_moves_every_clause_and_a_rule_can_derive_a_clause_from_its_cell():
    reference = torch.tensor([1.0], dtype=torch.float64)
    allowance, _ = allowances(reference, ONE_CLAUSE, Cell(upstream_atol=0.25))
    assert float(allowance) == pytest.approx(0.25 + 1e-3)
    #: a clause that sets only an rtol gains the atol too: a declared upstream error is owed under every clause
    allowance, _ = allowances(100 * reference, Rule("rtol", clauses=(Clause(rtol=1e-2),)), Cell(upstream_atol=0.25))
    assert float(allowance) == pytest.approx(1.0)
    allowance, _ = allowances(0.5 * reference, Rule("rtol", clauses=(Clause(rtol=1e-2),)),
                              Cell(upstream_atol=torch.tensor([0.25], dtype=torch.float64)))
    assert float(allowance) == pytest.approx(0.25)
    magnitudes = torch.tensor([0.5], dtype=torch.float64)
    allowance, _ = allowances(reference, PROJECTION_LOGITS, Cell(magnitudes=magnitudes))
    assert float(allowance) == pytest.approx(2.0 ** -8 * (2 * 0.5 + 1.0))
    #: the carry's classes: a share of the cell's operand magnitude, the exit state's with the store's rounding beside it
    assert float(allowances(reference, CARRY_NUM, Cell(magnitudes=magnitudes))[0]) == pytest.approx(2.0 ** -6 * 0.5)
    allowance, _ = allowances(reference, CARRY_STATE, Cell(magnitudes=magnitudes, upstream_atol=0.25))
    assert float(allowance) == pytest.approx(2.0 ** -7 * 0.5 + 0.25)


def test_a_slot_outside_its_allowance_fails_and_the_message_names_what_bound_it():
    reference = torch.tensor([1.0, 1.0])
    assert_slots_close(reference + torch.tensor([0.0, 9e-3]), reference, rule=ONE_CLAUSE, what="inside")
    with pytest.raises(AssertionError, match=r"clause \(atol 0.001, rtol 0.01\)"):
        assert_slots_close(reference + torch.tensor([0.0, 2e-2]), reference, rule=ONE_CLAUSE, what="past its clause")


def test_a_slot_must_pass_every_clause():
    reference = torch.tensor([1.0])
    assert_slots_close(reference + 0.05, reference, rule=TWO_CLAUSES, what="inside both")
    with pytest.raises(AssertionError):
        assert_slots_close(reference + 0.0105, reference, rule=Rule("two", clauses=(Clause(atol=1.0), Clause(rtol=1e-2))),
                           what="past the second")


def test_a_slot_whose_allowance_is_zero_must_be_exact_and_a_non_finite_slot_fails():
    zero = Rule("exact above a tenth", clauses=(Clause(rtol=1e-1),))
    reference = torch.tensor([1.0, 0.0])
    assert_slots_close(reference * 1.05, reference, rule=zero, what="inside the tenth")
    with pytest.raises(AssertionError):
        assert_slots_close(reference * 1.5, reference, rule=zero, what="past the tenth")
    with pytest.raises(AssertionError):
        assert_slots_close(reference + torch.tensor([0.0, 1e-9]), reference, rule=zero, what="a zero slot is exact")
    for bad in (float("nan"), float("inf")):
        with pytest.raises(AssertionError):
            assert_slots_close(torch.tensor([bad]), torch.tensor([1.0]), rule=DECODE_Y, what="not finite")


def test_every_rule_declares_its_clauses():
    assert len({rule.name for rule in RULES}) == len(RULES)
    for rule in RULES:
        assert rule.clauses or rule.derive, f"{rule.name} declares no clause"
        for clause in rule.clauses:
            assert clause.atol is not None or clause.rtol is not None
            assert (clause.rtol or 0.0) >= 0.0 and not isinstance(clause.atol, torch.Tensor), f"{rule.name}: a number"
            assert clause.atol is None or clause.atol >= 0.0


def _stored(logical):
    """A logical ``[pages * 16, d_v + 1]`` fp32 state through the codec, the channels past ``d_v`` padded to the group."""
    d_v = logical.shape[-1] - 1
    DV = -(-d_v // 32) * 32
    padded = torch.cat([logical[:, :d_v], torch.zeros(logical.shape[0], DV - d_v), logical[:, d_v:]], -1)
    out = decode_pages(encode_pages(padded.reshape(-1, 16, DV + 1)), DV).reshape(-1, DV + 1)
    return torch.cat([out[:, :d_v], out[:, DV:]], -1)


def _deposit(stored, w, v):
    """THE KERNEL'S WRITE, modelled on the host: ``S + w v`` in fp32 (`w v` an fp32 product, the sum rounded once)
    through the codec, its group's exponent from the fp32 maximum; the mass ``m + w``."""
    wv = (w[:, None] * v[None, :]).float()
    out = stored.clone()
    out[:, :-1] = (stored[:, :-1].double() + wv.double()).float()
    out[:, -1] = stored[:, -1] + w
    return _stored(out)


def _entry(gen, leaves, d_v):
    logical = torch.randn(leaves, d_v + 1, generator=gen) * 0.5
    logical[:, d_v] = 0.25 + torch.rand(leaves, generator=gen)
    return _stored(logical)


@pytest.mark.parametrize("d_v", [64, 48])
def test_the_declared_store_is_the_codec_in_fp64_and_the_identity_on_a_stored_state(d_v):
    gen = torch.Generator().manual_seed(0)
    logical = torch.randn(64, d_v + 1, generator=gen) * torch.logspace(-9, 1, 64)[:, None]
    logical[::7, :5] = 0.0
    logical[3, :] = 0.0
    #: values, not bytes: a channel the mirror rounds to zero from below is -0 there and +0 out of the codec
    mirrored, codec = state_rounded(logical).float(), _stored(logical)
    assert torch.equal(mirrored, codec)
    assert bytes_equal(state_rounded(codec), codec.double())


def _gate(gen, steps, leaves=256, d_v=64):
    """``steps`` writes, each of about a quarter of the leaves, the model and the fp64 oracle from one entry; the last
    step's entry planted with slots about ``-w v`` of their write, so they land near zero by cancellation. Returns the
    model's state, the mirrored oracle's state and allowance (`stored_step`), and the oracle unrounded."""
    kernel = _entry(gen, leaves, d_v)
    state, raw, allowance = kernel.double(), kernel.double(), None
    for t in range(steps):
        w = (torch.rand(leaves, generator=gen) < 0.25).float() * torch.rand(leaves, generator=gen) * 0.3
        v = torch.randn(d_v, generator=gen).to(torch.bfloat16).float()
        if t == steps - 1:
            near = (w > 0).nonzero().flatten()[:16]
            noise = 1e-7 * torch.randn(near.numel(), generator=gen, dtype=torch.float64)
            kernel[near, 0] = (-(w[near] * v[0]).double() + noise).float()
            kernel = state_rounded(kernel).float()
            state[near, 0] = raw[near, 0] = kernel[near, 0].double()
        wv = w.double()[:, None] * v.double()[None, :]
        add = torch.cat([wv, w.double()[:, None]], -1)
        state, allowance = stored_step(state + add, state, 1, allowance)
        raw = raw + add
        kernel = _deposit(kernel, w, v)
    return kernel, state, allowance, raw


@pytest.mark.parametrize("steps", [1, 64])
def test_a_written_leaf_is_inside_the_derived_allowance_and_an_unwritten_one_exact(steps):
    """The model of the kernel's fp32 deposit lands within its derived allowance of the mirrored oracle on every slot,
    over one step and a chain, while against the UNROUNDED oracle the store's half quantum alone outgrows the clauses'
    own allowance on a near-zero slot."""
    gen = torch.Generator().manual_seed(steps)
    kernel, state, allowance, raw = _gate(gen, steps)
    err = (kernel.double() - state).abs()[:, :-1]
    held = allowance[:, :-1]
    assert bool((err <= held).all()), float((err - held).max())
    assert bool((err[held == 0] == 0).all()), "a leaf no step wrote keeps its stored value exactly"
    assert_planted_errors_fail(kernel, state, rule=DECODE_STATE, cell=Cell(upstream_atol=allowance),
                               what="the deposit model, mirrored")
    #: graded against the unrounded oracle by the clauses alone, the store's rounding fails a near-zero slot
    clauses, _ = allowances(raw, DECODE_STATE)
    tiny = raw.abs() < 1e-6
    assert bool(((kernel.double() - raw).abs() > clauses)[tiny].any()), "the draw reaches the near-zero class"


def test_every_derived_term_is_moved_to_the_references_device():
    """A rule's clause or a cell's upstream atol built on the host grades an oracle output on another device (a card's):
    `clause_allowances` moves each to the reference's device and fp64. The meta device stands in for the card: a term left
    on the host would fail the same device check the card's run failed."""
    reference = torch.zeros(2, 3, dtype=torch.float32, device="meta")
    host_term = torch.full((2, 3), 1e-3, dtype=torch.float32)
    rule = Rule("host terms", clauses=(Clause(atol=1e-3, rtol=1e-2), Clause(atol=host_term)))
    allowance, binding = allowances(reference, rule, Cell(upstream_atol=host_term))
    assert allowance.device.type == "meta" and allowance.dtype is torch.float64
    assert binding.device.type == "meta"


def test_the_producers_rules_grade_each_plane_by_its_own_slot():
    """The producer's plane rules on planted numbers: a scale 0.1% off passes and 1% off fails; a digit one off passes and two
    off fails; a value inside a bf16 step passes and 5% off fails; a lo-plane level inside 1e-3 of its row's largest passes,
    past it fails, and an exact zero must rebuild to exactly zero."""
    scale = torch.tensor([2.0, 1e-3], dtype=torch.float64)
    assert_slots_close(scale * 1.0005, scale, rule=PRODUCE_SCALE, what="a scale inside")
    with pytest.raises(AssertionError):
        assert_slots_close(scale * 1.01, scale, rule=PRODUCE_SCALE, what="a scale past")
    digits = torch.tensor([0.0, 7.0, 255.0], dtype=torch.float64)
    assert_slots_close(digits + 1, digits, rule=PRODUCE_DIGIT, what="a digit one off")
    with pytest.raises(AssertionError):
        assert_slots_close(digits + 2, digits, rule=PRODUCE_DIGIT, what="a digit two off")
    values = torch.tensor([1.0, -0.5, 0.25], dtype=torch.float64)
    assert_slots_close(values * (1 + 2.0 ** -8), values, rule=PRODUCE_VALUES, what="a value inside a bf16 step")
    with pytest.raises(AssertionError):
        assert_slots_close(values * 1.05, values, rule=PRODUCE_VALUES, what="a value past")
    levels = torch.tensor([[0.0, 0.5, 0.25]], dtype=torch.float64)
    assert_slots_close(
        levels + torch.tensor([[0.0, 4e-4, -4e-4]]), levels, rule=PRODUCE_LO_LEVELS, what="inside the row's 1e-3"
    )
    for wrong in (torch.tensor([[0.0, 2e-3, 0.0]]), torch.tensor([[1e-9, 0.0, 0.0]])):
        with pytest.raises(AssertionError):
            assert_slots_close(levels + wrong, levels, rule=PRODUCE_LO_LEVELS, what="past it, or a zero not exact")
