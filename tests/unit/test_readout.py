# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""THE PREFILL'S READOUT ON THE HOST (fsla/ops/readout.py; docs/specs/kernels/intra.md#readout): the host model, the kernel's
arithmetic operation for operation, is the readout's definition ``y = num / (den + eps / r)`` within its one bf16 rounding,
and a token that reads nothing reads zero; the arms are the levels, and the work function (measure/floors/readout_work.py)
prices every token's planes and scales. The kernel against the model on the device is
`tests/oracle/test_readout_vs_model.py`, owed while the readout's kernel is not built. No GPU.

Symbols: ``B`` batch, ``T`` tokens, ``H`` query heads, ``DV`` the stored value width, ``r`` a token's reader factor.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import torch

import fsla
from fsla.ops.constants import READOUT_EPS
from fsla.ops.readout import model

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "measure" / "floors"))

import readout_work  # noqa: E402

SRC = ROOT / "csrc" / "fsla" / "src" / "readout"
B, T, H, DV = 2, 96, 2, 64
#: one bf16 rounding of the result (half its unit in the last place, 2^-8 of it), over the fp32 operations' few ulps
OUTPUT_ROUNDING = 2.0 ** -8 + 2.0 ** -20


def _routes(depth: int):
    """A layer's producer's bundle over random tokens on the CPU, ``depth`` levels of 16 digits."""
    torch.manual_seed(depth)
    routing = fsla.Routing(topology=(16,) * depth, write=(fsla.softmax(),) * depth, read=((fsla.softmax(),) * depth,))
    layer = fsla.FSLA(routing, hidden_size=32, num_heads=H, d_v=DV)
    routes, _values, _masks, _density = layer._produce(torch.randn(B, T, 32))
    return routes


def _planes(seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """``(num, den)``: fp32 planes over the reader factor, the den nonnegative and some of it zero (a cold read)."""
    generator = torch.Generator().manual_seed(seed)
    num = torch.randn(B, T, H, DV, generator=generator)
    den = torch.rand(B, T, H, generator=generator) * 4.0
    den[:, :8] = 0.0
    return num, den


def _definition(num: torch.Tensor, den: torch.Tensor, routes) -> torch.Tensor:
    """``y = num / (den + eps / r)`` in fp64, ``r`` the read scales' product."""
    r = torch.ones(B, H, T, dtype=torch.float64)
    for scale in routes.scales("read"):
        r = r * scale.double()
    r = r.transpose(1, 2)
    return num.double() / (den.double() + READOUT_EPS / r).unsqueeze(-1)


@pytest.mark.parametrize("depth", [1, 2, 3, 4])
def test_the_host_model_is_the_readouts_definition_within_its_bf16_rounding(depth):
    routes = _routes(depth)
    num, den = _planes(depth)
    y = model(num, den, routes)
    want = _definition(num, den, routes)
    assert y.dtype is torch.bfloat16 and tuple(y.shape) == (B, T, H, DV)
    err = (y.double() - want).abs()
    assert bool((err <= OUTPUT_ROUNDING * want.abs()).all()), float((err / want.abs().clamp_min(1e-30)).max())


def test_a_token_that_reads_nothing_reads_zero():
    """A reader factor of zero (a level's read scale zero) reads exactly zero, whatever its planes hold."""
    routes = _routes(2)
    num, den = _planes()
    routes.scales("read")[1][:, :, 5] = 0.0
    y = model(num, den, routes)
    assert bool((y[:, 5] == 0).all()) and bool((y[:, 6] != 0).any())


def test_the_arms_are_the_levels():
    arms = (SRC / "arms.bzl").read_text()
    assert 'READOUT_KEY = ("levels",)' in arms and 'READOUT_DOMAINS = {"levels": [1, 2, 3, 4]}' in arms


def _cell(name: str = "carry-alt-k4-256x256-T65536") -> dict:
    from fsla_devtools.cells import facts

    return json.loads(json.dumps(facts()[name]))


def test_the_work_is_every_token_heads_planes_and_scales_in_and_its_bf16_readout_out():
    """Every read head's token reads `num` at the stored width, `den` and a read scale a level, and writes `y` in bf16,
    each byte once from HBM; a CTA is a read head's 64 tokens."""
    cell = _cell()
    call = readout_work.call_of(cell)
    heads = cell["B"] * cell["tokens"] * cell["H"] * cell["group"]
    stored = -(-cell["dv"] // 32) * 32
    levels = len(cell["routing"]["topology"])
    (phase,) = readout_work.work({}, cell)["phases"]
    assert phase["work"]["hbm"] == {"read": heads * (stored + 1 + levels) * 4, "write": heads * stored * 2}
    assert readout_work.ctas(call) == cell["B"] * cell["H"] * cell["group"] * -(-cell["tokens"] // 64)
    with pytest.raises(ValueError, match="carry cell"):
        readout_work.call_of({**cell, "kind": "layer"})
