# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""A hypothesis-drawn cell space over the carry oracle's REGISTRY.

A SUPPLEMENT to `test_carry_vs_oracle.py`'s fixed named cells (the fixed cells stay the default battery), not a
replacement: an oracle red yields a minimal failing (widths, k_tok, seed, cohort, d_v) by shrinking, rather than only at
whichever fixed point someone named. Opt-in (the `hypothesis_cells` marker, deselected by default beside `bench`:
`pyproject.toml`'s `addopts`), so its search runs on request, never inside the default battery's budget.

The strategy draws only over shapes the registry declares (widths, tokens and value width together) and over
properties of the DRAW the kernel is never told (``k_tok``, ``seed``, ``cohort``), over the form the carry builds (depth 1
to 4, every value width the registry declares, a fresh state: `test_carry_vs_oracle.py`'s `BUILT`).
"""
from __future__ import annotations

import pytest
import torch
from fsla_devtools.cells.carry import declared_sparsity
from fsla_devtools.cells.form import Cell, Routing
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from measure.cells import carry_cells as registry_cells
from tests.oracle.test_carry_vs_oracle import check, run

pytestmark = [
    pytest.mark.skipif(not torch.cuda.is_available(), reason="cuda required"),
    pytest.mark.hypothesis_cells,
]

#: THE SHAPES THE REGISTRY DECLARES, read off it: a topology or a value width added there is picked up here
_SHAPES = sorted({(cell.routing.topology, cell.tokens, cell.dv) for cell in registry_cells(tier="oracle")})
#: the shapes a sparse declaration is drawn on: those where one of the registry's cells declares a sparse side
_SPARSE_SHAPES = sorted({(cell.routing.topology, cell.tokens, cell.dv) for cell in registry_cells(tier="oracle")
                         if (cell.routing.topology, cell.tokens, cell.dv) in _SHAPES
                         and any(read or write for read, write in declared_sparsity(cell))})


@st.composite
def drawn_cells(draw) -> Cell:
    """One drawn carry cell in the central registry's own form (`fsla_devtools.cells.form.Cell`): the alternation at
    the drawn k_tok, so a shrunk failure is reportable by its computed name and can be pasted into fsla-devtools'
    `carry.json` as a fixed cell."""
    widths, tokens, dv = draw(st.sampled_from(_SHAPES))
    k_tok = draw(st.sampled_from([2, 4, 8, 16, None]) if (widths, tokens, dv) in _SPARSE_SHAPES else st.none())
    seed = draw(st.integers(min_value=0, max_value=2 ** 16))
    #: a cohort divides the length exactly and means something only once k_tok narrows the support
    cohort = draw(st.none() if k_tok is None else st.sampled_from([None, 32, 64]))
    sparse = "dense" if k_tok is None else f"k{k_tok}"
    routing = Routing(topology=widths, write=tuple("dense" if level % 2 else sparse for level in range(len(widths))),
                      read=(tuple(sparse if level % 2 else "dense" for level in range(len(widths))),))
    return Cell(kind="carry", seed=seed, tokens=tokens, routing=routing, dv=dv, draw="cohort" if cohort else "iid",
                cohort=cohort, tier="oracle")


#: its hang guard: 10x 25 drawn cells at the fixed cells' slowest, 1.3 s on the H100 (2026-12-02), about 330 s;
#: unmeasured itself
@pytest.mark.requires_kernel("carry_plan", "carry")
@pytest.mark.timeout(330)
@settings(deadline=None, max_examples=25, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(spec=drawn_cells())
def test_the_inter_numerator_is_the_fp64_reference_on_a_drawn_cell(spec):
    """The tier's own comparison over a drawn cell: the same `run` and `check`, per slot against the same rule --
    only the cell is drawn, never the assertion."""
    check(spec, *run(spec))
