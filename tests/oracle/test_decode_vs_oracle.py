# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""THE DECODE STEP AGAINST THE ORACLE, at G = 1, 2 and 4 (docs/internals/decode/decode_kernel.md#walk): one `fsla.decode_step` on a seeded
state -- its y and its advanced state -- against `naive_fsla` from the same entry, over sparse, dense, mixed and
empty supports, one to four levels, both stored widths and a padded `d_v`, the state's level order the declared one and
a permuted one; grouped steps whose read heads agree and disagree; the state byte-for-byte the same under every forced
CTA count; the head's published positions the touched set's, as the host enumerates it over the read union; and 64
chained steps against one oracle run; a step at G = 8 refused by name. The read-only leaves
are read from the hi plane and the written ones from the stored value, which the declared bands hold
(`tests/oracle/tolerances.py`: DECODE_Y, DECODE_STATE). The state is graded against the oracle's through the declared
store, each leaf a step writes allowed the store's derived rounding and an unwritten one the clauses alone
(`fixtures.stored_step`, docs/testing.md#tolerance-discipline); an unwritten leaf's bytes are held exact by
`test_a_leaf_not_written_keeps_its_bytes`; the rule's teeth are planted on the kernel's own y and state
(`test_the_rule_fails_planted_errors_on_the_kernels_own_output`)."""
from __future__ import annotations

import pytest
import torch

import fsla
from fsla.engine import decode_step as engine
from fsla.ops import decode as bodies
from fsla.ops.paging import bytes_equal, decode_pages, encode_pages
from fsla.routing.factors import RouteFactors
from fsla.routing.types import Topology, entmax, softmax
from tests.oracle.fixtures import (
    assert_planted_errors_fail,
    assert_slots_close,
    oracle_run,
    simplex,
    stored_step,
)
from tests.oracle.tolerances import DECODE_STATE, DECODE_Y

pytestmark = [
    pytest.mark.cuda,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="the decode step is a CUDA kernel"),
]

DEVICE = "cuda"


def _topology(widths, order_flipped=False, group=1):
    """A routing of `widths` whose level order is the declared one, or (two levels) the reverse: the level the most
    parties read dense goes innermost (docs/internals/state.md#level-order); `group` read heads a write head."""
    D = len(widths)
    if order_flipped:
        assert D == 2
        return Topology(widths=widths, write=(softmax(), entmax(1.5)), read=((softmax(), softmax()),) * group)
    return Topology(widths=widths, write=tuple(entmax(1.5) if level == 0 else softmax() for level in range(D)),
                    read=(tuple(softmax() if level == 0 else entmax(1.5) for level in range(D)),) * group)


def _levels(shape_prefix, widths, live, gen):
    """One side's levels: each level's `live[l]` digits (None: every digit) of a row-normalized draw; 0 is a dead row."""
    out = []
    for w, k in zip(widths, live, strict=True):
        if k == 0:
            out.append(torch.zeros((*shape_prefix, w), dtype=torch.float64, device=DEVICE))
        else:
            out.append(simplex((*shape_prefix, w), k, gen, DEVICE))
    return tuple(level.float() for level in out)


def _seed(state, routes, d_v, gen):
    """The state's plane filled with a random entry (a positive mass a leaf), encoded in the page format, in the
    state's storage order: the entry the oracle starts from is `materialize()` of it."""
    fmt = state.format
    plane = state._entry(routes, d_v=d_v)
    bh, atoms, _ = plane.shape
    logical = torch.zeros((bh, atoms, 16, fmt.DV + 1), dtype=torch.float32, device=DEVICE)
    logical[..., :d_v] = torch.randn((bh, atoms, 16, d_v), generator=gen, device=DEVICE) * 0.5
    logical[..., fmt.DV] = 0.25 + torch.rand((bh, atoms, 16), generator=gen, device=DEVICE)
    plane.copy_(encode_pages(logical))
    return plane


def _cell(widths, write_live, read_live, *, d_v=64, B=2, H_w=2, flipped=False, seed=0, group=1, odd_live=None):
    """A seeded cell; `group` read heads a write head, each its own draw of `read_live`, the odd ones of `odd_live`
    where it is given (heads sparse on different levels)."""
    gen = torch.Generator(device=DEVICE).manual_seed(seed)
    topology = _topology(widths, flipped, group)
    read = _levels((B, 1, H_w * group), widths, read_live, gen)
    if odd_live is not None:
        odd = _levels((B, 1, H_w * group), widths, odd_live, gen)
        read = tuple(torch.where((torch.arange(H_w * group, device=DEVICE) % 2 == 1)[:, None], o, r)
                     for r, o in zip(read, odd, strict=True))
    write = _levels((B, 1, H_w), widths, write_live, gen)
    routes = RouteFactors.from_levels(topology, read, write)
    values = torch.randn((B, 1, H_w, d_v), generator=gen, device=DEVICE).to(torch.bfloat16)
    state = fsla.dense_state(topology, batch=B, write_heads=H_w, d_v=d_v, device=DEVICE)
    _seed(state, routes, d_v, gen)
    return topology, routes, values, state


def _oracle(topology, routes, values, entry, allowance=None):
    """One step's oracle from `entry` (a state's materialized plane, or the previous step's run) through the declared
    store, and each slot's derived allowance (`fixtures.stored_step`)."""
    read, write = routes.dequantized()
    run = oracle_run(values.double(), tuple(r.double() for r in read), tuple(w.double() for w in write), topology,
                     None, entry)
    return stored_step(run, entry, len(topology.widths), allowance)


def _launch(routes, values, state):
    descriptor = engine.descriptor_of(routes, values, state)
    held = engine.scratch(state, descriptor, routes.batch, routes.heads, routes.write_heads,
                          fsla._state.stored_width(values.shape[-1]) + 1, routes.device)
    plane = engine.backing(state, routes, values)
    return engine.build_launch(descriptor, routes, values, plane, held), held


#: (widths, write side's live digits a level, read side's): None is every digit, 0 a dead row
CELLS = {
    "alternating 1/16 at (256, 256)": ((256, 256), (16, None), (None, 16)),
    "alternating at (64, 64)": ((64, 64), (4, None), (None, 4)),
    "dense at (16, 16)": ((16, 16), (None, None), (None, None)),
    "sparse both sides at (64, 64)": ((64, 64), (3, 5), (7, 2)),
    "inner write sparse at (16, 64)": ((16, 64), (None, 3), (None, None)),
    "one level of 256": ((256,), (5,), (40,)),
    "three levels": ((16, 32, 16), (2, None, 4), (None, 3, None)),
    "four levels": ((16, 16, 16, 16), (2, None, 3, None), (None, 2, None, 5)),
    "nothing read": ((64, 64), (4, None), (0, 0)),
    "nothing written": ((64, 64), (0, 0), (None, 4)),
    "empty support": ((16, 16), (0, 0), (0, 0)),
}


@pytest.mark.parametrize("name", sorted(CELLS))
@pytest.mark.parametrize("d_v", [64, 32, 48])
def test_a_step_is_the_oracles_step(name, d_v):
    widths, write_live, read_live = CELLS[name]
    topology, routes, values, state = _cell(widths, write_live, read_live, d_v=d_v)
    run, allowance = _oracle(topology, routes, values, state.materialize().double())
    y, out = fsla.decode_step(routes, values, state)
    assert out is state
    assert_slots_close(y.float(), run.y.float(), output=DECODE_Y, what=f"decode y, {name}, d_v {d_v}",
                       envelope=run.y_envelope)
    assert_slots_close(state.materialize(), run.state, output=DECODE_STATE, what=f"decode state, {name}, d_v {d_v}",
                       envelope=run.state_envelope, derived_atol=allowance)


def test_a_step_reads_the_states_permuted_level_order():
    topology, routes, values, state = _cell((16, 64), (3, None), (None, 5), flipped=True)
    assert state.format.order == (1, 0)
    run, allowance = _oracle(topology, routes, values, state.materialize().double())
    y, _ = fsla.decode_step(routes, values, state)
    assert_slots_close(y.float(), run.y.float(), output=DECODE_Y, what="decode y, permuted order", envelope=run.y_envelope)
    assert_slots_close(state.materialize(), run.state, output=DECODE_STATE, what="decode state, permuted order",
                       envelope=run.state_envelope, derived_atol=allowance)


def test_a_leaf_not_written_keeps_its_bytes():
    """The step stores only the leaves the write side touches: every other leaf's bytes are the entry's, exactly."""
    _topology_, routes, values, state = _cell((64, 64), (4, None), (None, 4))
    before = state._entry(routes, d_v=64).clone()
    fsla.decode_step(routes, values, state)
    after = decode_pages(state._entry(routes, d_v=64), 64)
    entry = decode_pages(before, 64)
    write = routes.dequantized()[1]
    live = [(w.reshape(-1, w.shape[-1]) != 0) for w in write]
    written = (live[0][:, :, None] & live[1][:, None, :]).reshape(live[0].shape[0], -1, 16)
    assert torch.equal(after[~written], entry[~written])


@pytest.mark.parametrize("name", ["alternating 1/16 at (256, 256)", "sparse both sides at (64, 64)", "four levels"])
def test_the_state_is_the_same_bytes_under_every_cta_count(name):
    """A leaf has one depositing lane group whatever CTAs visit its head, so the plane is byte-identical."""
    widths, write_live, read_live = CELLS[name]
    planes = []
    for ctas in (None, 1, 3, 7, 200):
        _t, routes, values, state = _cell(widths, write_live, read_live, B=3, H_w=2, seed=5)
        launch, _ = _launch(routes, values, state)
        bodies.step(launch, ctas=ctas)
        planes.append(state._entry(routes, d_v=64).clone())
    for plane in planes[1:]:
        assert bytes_equal(plane, planes[0])


def _positions(routes, state, d_v):
    """The host's count of the head's positions: the terms over the storage levels (decode_kernel.md#terms), a whole term's
    atoms one a position, a pieces term's `32 / (DV / 8)` atoms a position."""
    fmt = state.format
    groups = 32 // (fmt.DV // 8)
    order = fmt.order
    D = len(order)
    read, write = routes.read_rows, routes.write_rows
    G = routes.heads // routes.write_heads
    out = []
    for bh in range(routes.batch * routes.write_heads):
        b, hw = divmod(bh, routes.write_heads)
        w = [set(torch.nonzero(write[l][b, 0, hw]).flatten().tolist()) for l in order]
        #: the read union over the write head's G query heads (the ruled first form)
        u = [set(torch.nonzero(read[l][b, 0, hw * G:(hw + 1) * G].amax(0)).flatten().tolist()) for l in order]
        total = 0
        for t in range(D + 1):
            units, whole = 1, True
            for k in range(D):
                kind = "W" if t == 0 else "UW" if k < t - 1 else "UnW" if k == t - 1 else "U"
                keep = {"W": w[k], "UW": u[k] & w[k], "UnW": u[k] - w[k], "U": u[k]}[kind]
                if k < D - 1:
                    units *= len(keep)
                else:
                    runs = {d // 16 for d in keep}
                    units *= len(runs)
                    whole = all(all(16 * r + x in keep for x in range(16)) for r in runs)
            total += units if whole else -(-units // groups)
        out.append(total)
    return out


@pytest.mark.parametrize("name", sorted(CELLS))
def test_the_heads_positions_are_the_touched_sets(name):
    widths, write_live, read_live = CELLS[name]
    _t, routes, values, state = _cell(widths, write_live, read_live)
    launch, held = _launch(routes, values, state)
    bodies.step(launch)
    bh_w = routes.batch * routes.write_heads
    assert held.queue[2 * bh_w:3 * bh_w].tolist() == _positions(routes, state, 64)
    assert held.queue[:2 * bh_w].tolist() == [0] * (2 * bh_w), "the head's claims and visits are reset"
    assert held.queue[3 * bh_w:].tolist() == [0, 0], "the cursor and the exit count are reset"


def test_sixty_four_chained_steps_are_the_oracles_chain():
    """The state carried through 64 steps, each its own token, against one oracle chain through the declared store, the
    derived allowance summed over each leaf's writes."""
    widths = (64, 64)
    topology, routes, values, state = _cell(widths, (4, None), (None, 4), seed=9)
    run, allowance = state.materialize().double(), None
    gen = torch.Generator(device=DEVICE).manual_seed(11)
    for t in range(64):
        if t:
            routes = RouteFactors.from_levels(topology, _levels((2, 1, 2), widths, (None, 4), gen),
                                              _levels((2, 1, 2), widths, (4, None), gen))
            values = torch.randn((2, 1, 2, 64), generator=gen, device=DEVICE).to(torch.bfloat16)
        run, allowance = _oracle(topology, routes, values, run, allowance)
        y, _ = fsla.decode_step(routes, values, state)
        assert_slots_close(y.float(), run.y.float(), output=DECODE_Y, what=f"decode y, step {t}", envelope=run.y_envelope)
    assert_slots_close(state.materialize(), run.state, output=DECODE_STATE, what="decode state after 64 steps",
                       envelope=run.state_envelope, derived_atol=allowance)


@pytest.mark.parametrize("name", ["alternating 1/16 at (256, 256)", "sparse both sides at (64, 64)", "four levels"])
def test_the_rule_fails_planted_errors_on_the_kernels_own_output(name):
    """THE RULE HAS TEETH on the decode step (docs/testing.md#tolerance-discipline rule 2): the kernel's own y and stored
    state pass, and the median slot wiped, the smallest allowances and each clause exceeded by half fail, the state's
    through the same derived allowance the step's gate holds it to."""
    widths, write_live, read_live = CELLS[name]
    topology, routes, values, state = _cell(widths, write_live, read_live)
    run, allowance = _oracle(topology, routes, values, state.materialize().double())
    y, _ = fsla.decode_step(routes, values, state)
    assert_planted_errors_fail(y.float(), run.y.float(), output=DECODE_Y, what=f"decode y, {name}",
                               envelope=run.y_envelope)
    assert_planted_errors_fail(state.materialize(), run.state, output=DECODE_STATE, what=f"decode state, {name}",
                               envelope=run.state_envelope, derived_atol=allowance)


#: GROUPED CELLS (decode_kernel.md#resolve): (widths, write live, read live, the odd read heads' live or None)
GROUPED = {
    "alternating 1/16 at (256, 256), heads alike": ((256, 256), (16, None), (None, 16), None),
    "sparse both sides at (64, 64), each head its draw": ((64, 64), (3, 5), (7, 2), None),
    "heads disagreeing at (64, 64)": ((64, 64), (4, None), (None, 4), (4, None)),
    "four levels, heads disagreeing": ((16, 16, 16, 16), (2, None, 3, None), (None, 2, None, 5), (3, None, 2, None)),
    "nothing read": ((64, 64), (4, None), (0, 0), None),
}


@pytest.mark.parametrize("name", sorted(GROUPED))
@pytest.mark.parametrize("group", [2, 4])
@pytest.mark.parametrize("d_v", [64, 32])
def test_a_grouped_step_is_the_oracles_step(name, group, d_v):
    widths, write_live, read_live, odd_live = GROUPED[name]
    topology, routes, values, state = _cell(widths, write_live, read_live, d_v=d_v, group=group, odd_live=odd_live)
    run, allowance = _oracle(topology, routes, values, state.materialize().double())
    y, _ = fsla.decode_step(routes, values, state)
    what = f"{name}, G {group}, d_v {d_v}"
    assert_slots_close(y.float(), run.y.float(), output=DECODE_Y, what=f"decode y, {what}", envelope=run.y_envelope)
    assert_slots_close(state.materialize(), run.state, output=DECODE_STATE, what=f"decode state, {what}",
                       envelope=run.state_envelope, derived_atol=allowance)


@pytest.mark.parametrize("name", sorted(GROUPED))
def test_a_grouped_heads_positions_are_the_unions_touched_set(name):
    widths, write_live, read_live, odd_live = GROUPED[name]
    _t, routes, values, state = _cell(widths, write_live, read_live, group=4, odd_live=odd_live)
    launch, held = _launch(routes, values, state)
    bodies.step(launch)
    bh_w = routes.batch * routes.write_heads
    assert held.queue[2 * bh_w:3 * bh_w].tolist() == _positions(routes, state, 64)


def test_a_grouped_state_is_the_same_bytes_under_every_cta_count():
    widths, write_live, read_live, odd_live = GROUPED["heads disagreeing at (64, 64)"]
    planes = []
    for ctas in (None, 1, 3, 7, 200):
        _t, routes, values, state = _cell(widths, write_live, read_live, B=3, H_w=2, seed=5, group=4,
                                          odd_live=odd_live)
        launch, _ = _launch(routes, values, state)
        bodies.step(launch, ctas=ctas)
        planes.append(state._entry(routes, d_v=64).clone())
    for plane in planes[1:]:
        assert bytes_equal(plane, planes[0])


def test_a_step_at_g_8_is_refused_by_name_until_its_walk_lands():
    _t, routes, values, state = _cell((16, 16), (3, None), (None, 3), B=1, H_w=1, group=8)
    with pytest.raises(RuntimeError, match="G = 8"):
        fsla.decode_step(routes, values, state)
