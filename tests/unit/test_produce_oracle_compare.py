# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""THE PRODUCER'S ORACLE COMPARISON ON THE HOST (tests/oracle/test_produce_vs_composition.py): its plane comparison runs to
the end on planes in the launch's storage dtypes -- u8 rows, fp32 scales, bf16 values, the masks and the density, here the
host composition's on the same bf16 inputs -- against the fp64 composition, so every comparison's operands agree in dtype
without a card; and a planted error in a scale, a digit or a value fails it. No CUDA: nothing here launches anything."""
from __future__ import annotations

import dataclasses

import pytest
import torch

from fsla.ops.produce import Produced, _masks, produce_prefill
from fsla.routing.masks import density_of_masks
from fsla.routing.quant import ScaledBlock
from tests.oracle.test_produce_vs_composition import SHAPES, _layer, _reference, _routings, assert_planes_are_the_compositions


def _host_made(layer, x) -> Produced:
    """The planes the launch writes, in its storage dtypes: the host composition's on the launch's own bf16 inputs, its
    masks a bit where a stored digit is nonzero (the launch's law; the host's own masks take the floating level's)."""
    routes, values, _masks_of_levels, _density = produce_prefill(x, layer.routing, layer._weights(x))
    masks = _masks(layer.routing.layout(), tuple(b.rows() for b in routes.read), tuple(b.rows() for b in routes.write),
                   None, B=x.shape[0], H_w=routes.write_heads)
    return Produced(routes=routes, values=values, masks=masks, density=density_of_masks(routes, masks), lo=None, gain=None)


@pytest.mark.parametrize("name", ("tied", "both_sparse", "grouped"))
def test_the_oracle_comparison_runs_to_the_end_on_the_launchs_dtypes(name):
    layer, x = _layer(_routings(1.5)[name], SHAPES[0], device="cpu")
    with torch.no_grad():
        _weights, ref, v_ref, _wide, _levels = _reference(layer, x)
        made, again = _host_made(layer, x), _host_made(layer, x)
    assert made.routes.write[0].scale.dtype is torch.float32 and made.values.dtype is torch.bfloat16
    assert_planes_are_the_compositions(made, again, ref, v_ref)


def _with_block(made: Produced, level: int, **fields) -> Produced:
    """``made`` with write level ``level``'s block's fields replaced."""
    write = list(made.routes.write)
    write[level] = dataclasses.replace(write[level], **fields)
    return dataclasses.replace(made, routes=dataclasses.replace(made.routes, write=tuple(write)))


def test_a_planted_error_fails_the_comparison():
    layer, x = _layer(_routings(1.5)["both_sparse"], SHAPES[0], device="cpu")
    with torch.no_grad():
        _weights, ref, v_ref, _wide, _levels = _reference(layer, x)
        made = _host_made(layer, x)
    block: ScaledBlock = made.routes.write[0]
    digits = block.data.clone()
    digits[digits == 0] = 2
    planted = {
        "a scale": _with_block(made, 0, scale=block.scale * 1.01),
        "a digit": _with_block(made, 0, data=digits),
        "a value": dataclasses.replace(made, values=(made.values.float() * 1.05).bfloat16()),
    }
    for what, wrong in planted.items():
        try:
            assert_planes_are_the_compositions(wrong, wrong, ref, v_ref)
        except AssertionError:
            continue
        pytest.fail(f"{what} off by a planted error passes the comparison")
