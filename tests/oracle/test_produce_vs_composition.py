# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""THE FUSED PRODUCER'S DEVICE ORACLE TIER (csrc/fsla/src/produce/produce.cu, docs/specs/kernels/producer.md): the one
launch's every plane against the composition in fp64 on the same bf16 inputs, each graded per slot by its rule
(`tests/oracle/tolerances.py`: PRODUCE_SCALE, PRODUCE_DIGIT, PRODUCE_VALUES, PRODUCE_LO_LEVELS, PRODUCE_GAIN) -- each scale
within 1e-3 of the exact solve's row max (write level 0's carrying the gain, a tied read head's copy not), each digit within
one of ``rint(255 level / max)``, a mask bit set exactly where its stored digit is nonzero, the density the masks' own, the
values within a bf16 step, and with the lo plane each rebuilt level within 1e-3 of the row's max, an exact zero rebuilt to
exactly zero, the gain within 1e-3; a second launch writes the same. On a card.

Symbols: ``B`` sequences, ``T`` tokens, ``H_w`` write heads, ``G`` read heads a write head, ``d_v`` value channels.
"""
from __future__ import annotations

import dataclasses

import pytest
import torch

import fsla
from fsla.ops.produce import _composition, launch
from fsla.routing.masks import density_of_masks, head_rows
from fsla.routing.side_gain import WRITE_GAIN, softplus_side_gain
from fsla.routing.types import entmax, softmax, tied
from tests.oracle.fixtures import assert_slots_close
from tests.oracle.tolerances import PRODUCE_DIGIT, PRODUCE_GAIN, PRODUCE_LO_LEVELS, PRODUCE_SCALE, PRODUCE_VALUES

pytestmark = [pytest.mark.cuda,
              pytest.mark.skipif(not torch.cuda.is_available(), reason="the producer's launch is on a card")]


def _routings(alpha: float) -> dict[str, fsla.Routing]:
    """`tests/integration/test_production_levels.py`'s five routings, with a projection bias."""
    e = entmax(alpha)
    return {
        "tied": fsla.Routing(topology=(4, 5), write=(e, softmax()), read=((tied(), softmax()),), bias=True),
        "mixed_per_level": fsla.Routing(topology=(3, 5), write=(softmax(), e), read=((e, softmax()),), bias=True),
        "dense_only": fsla.Routing(topology=(4,), write=(softmax(),), read=((softmax(),),), bias=True),
        "both_sparse": fsla.Routing(topology=(4, 5), write=(e, softmax()), read=((e, softmax()),), bias=True),
        "grouped": fsla.Routing(topology=(4, 5), write=(e, softmax()),
                                read=((tied(), e), (softmax(), softmax()), (e, tied())), bias=True),
    }


#: (B, T, H_w, hidden, d_v): a short call, and one of several 128-token tiles with a partial last one
SHAPES = [(3, 40, 2, 96, 32), (2, 300, 3, 64, 64)]
CASES = [(name, alpha, shape) for alpha in (1.5, 2.0) for name in _routings(alpha) for shape in SHAPES]


def _layer(routing: fsla.Routing, shape, device: str = "cuda") -> tuple[fsla.FSLA, torch.Tensor]:
    B, T, H_w, hidden, d_v = shape
    torch.manual_seed(7)
    layer = fsla.FSLA(routing, hidden_size=hidden, num_heads=H_w, d_v=d_v).to(device).eval()
    with torch.no_grad():
        layer.route_bias.normal_(std=0.5)
        layer.gain_bias.normal_(std=0.5)
    return layer, torch.randn(B, T, hidden, device=device).bfloat16()


def _reference(layer, x):
    """The composition in fp64 on the launch's own bf16 inputs: the weights the launch reads, the bundle, the values, the
    weights widened, and the exact levels ``(read, write)`` (write level 0 gained)."""
    weights = layer._weights(x)
    wide = type(weights)(route_W=weights.route_W.double(),
                         route_bias=None if weights.route_bias is None else weights.route_bias.double(),
                         gain_bias=weights.gain_bias.double(), v_W=weights.v_W.double())
    routes, v, read, write, _support = _composition(x.double(), layer.routing, layer.routing.layout(), wide)
    return weights, routes, v, wide, (read, write)


@pytest.mark.requires_kernel("produce")
@pytest.mark.parametrize("name, alpha, shape", CASES, ids=[f"{c[0]}-{c[1]}-T{c[2][1]}" for c in CASES])
def test_every_plane_of_the_launch_is_the_compositions(name, alpha, shape):
    layer, x = _layer(_routings(alpha)[name], shape)
    with torch.no_grad():
        weights, ref, v_ref, _wide, _levels = _reference(layer, x)
        made = launch(x, layer.routing, weights)
        again = launch(x, layer.routing, weights)
    assert_planes_are_the_compositions(made, again, ref, v_ref)


def assert_planes_are_the_compositions(made, again, ref, v_ref) -> None:
    """Every plane of ``made`` against the composition's ``ref`` and ``v_ref``, each side widened to fp64 (a stored scale
    is fp32 on both), and ``again`` the same bytes; tests/unit/test_produce_oracle_compare.py runs it on the host."""
    routes = made.routes
    for side in ("read", "write"):
        for level in range(routes.topology.D):
            got, want = routes.side(side)[level], ref.side(side)[level]
            assert_slots_close(got.scale, want.scale, rule=PRODUCE_SCALE, what=f"{side} level {level}: the scale")
            assert_slots_close(got.rows(), want.rows(), rule=PRODUCE_DIGIT, what=f"{side} level {level}: the digits")
            assert int((got.data != 0).sum()) == int((got.rows() != 0).sum()), \
                f"{side} level {level}: a padded token or digit is not zero"
    for row in range(made.masks.G + 1):
        for level in range(routes.topology.D):
            live = made.masks.live(routes, row, level)
            if made.masks.entry(row, level) is not None:
                assert torch.equal(live, head_rows(routes, row, level) != 0), f"row {row} level {level}: a bit is its digit's"
    assert torch.equal(made.density, density_of_masks(routes, made.masks))
    assert_slots_close(made.values, v_ref, rule=PRODUCE_VALUES, what="the values")
    for first, second in zip(_planes(made), _planes(again), strict=True):
        assert torch.equal(first, second), "a second launch writes the same"


def _planes(made):
    return [*(b.data for b in made.routes.read + made.routes.write), *(b.scale for b in made.routes.read + made.routes.write),
            *made.masks.tensors(), made.values, made.density]


@pytest.mark.requires_kernel("produce")
@pytest.mark.parametrize("name, alpha, shape", CASES, ids=[f"{c[0]}-{c[1]}-T{c[2][1]}" for c in CASES])
def test_the_lo_plane_rebuilds_each_level_and_an_exact_zero_to_zero(name, alpha, shape):
    """With a gradient on the forward writes the lo byte, the signed residual at 254 (docs/specs/precision/formats.md): ``(hi +
    lo / 254) max / 255`` is the exact level within 1e-3 of the row's max, an exact zero (an entmax digit off its support)
    rebuilds to exactly zero, and the gain plane is the exact softplus of the gain's logit."""
    layer, x = _layer(_routings(alpha)[name], shape)
    with torch.no_grad():
        weights, _ref, _v, wide, levels = _reference(layer, x)
        made = launch(x, layer.routing, weights, lo=True)
    read_lo, write_lo = made.lo
    for side, lo_planes, exacts in (("read", read_lo, levels[0]), ("write", write_lo, levels[1])):
        for level, lo in enumerate(lo_planes):
            got, exact = made.routes.side(side)[level], exacts[level].double()
            hi = got.rows().double()
            bytes_ = type(got)(data=lo, scale=got.scale, form=got.form, width=got.width).rows().contiguous()
            residual = bytes_.view(torch.int8).double()
            rebuilt = (hi + residual / 254) / 255 * got.scale.double().transpose(1, 2).unsqueeze(-1)
            logical = exact.shape[-1]
            assert bool((rebuilt[..., logical:] == 0).all()), f"{side} level {level}: the aligned pad is not zero"
            assert_slots_close(rebuilt[..., :logical].contiguous(), exact, rule=PRODUCE_LO_LEVELS,
                               what=f"{side} level {level}: the rebuilt level")
    logits = torch.einsum("bth,wh->bwt", x.double(), wide.route_W[:, -1].double()) + wide.gain_bias[:, WRITE_GAIN, None]
    assert_slots_close(made.gain, softplus_side_gain(logits), rule=PRODUCE_GAIN, what="the gain plane")


@pytest.mark.parametrize("hidden, v_rows, words", [(60, 64, "a multiple of 8"), (64, 62, "even and at most 256")])
def test_the_producer_refuses_a_shape_outside_its_descriptors_by_name(hidden, v_rows, words):
    """The producer's call facts refuse (a ValueError, before the launch) a context no descriptor allows, naming the bound: a
    hidden width that is not a 16-byte row stride, an odd value width. The layer rounds its own ``d_v`` up to 8 (``FSLA``'s
    producer writes ``v`` at that width), so an odd ``d_v`` is stated by the weights: ``v_W`` holds ``H_w * d_v`` rows, 62
    of two heads is a ``d_v`` of 31."""
    routing = _routings(1.5)["both_sparse"]
    layer = fsla.FSLA(routing, hidden_size=hidden, num_heads=2, d_v=32).cuda().eval()
    x = torch.randn(1, 8, hidden, device="cuda").bfloat16()
    weights = layer._weights(x)
    weights = dataclasses.replace(weights, v_W=weights.v_W[:v_rows])
    with torch.no_grad(), pytest.raises(ValueError, match=words):
        launch(x, routing, weights)
