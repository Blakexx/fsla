# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""THE PREFILL'S READOUT AGAINST ITS HOST MODEL, BIT FOR BIT: the kernel (`fsla.ops.readout.readout`) on every central
oracle cell's bundle, over planes of the call's shape, against `fsla.ops.readout.model` -- the kernel's arithmetic
operation for operation, each fp32 operation rounded once, ``y`` rounded once to bf16 -- so every slot is equal
(`torch.equal`). The planes hold cold reads (a zero ``den``) and tokens that read nothing (a zero reader factor), which
read zero. The host model against the readout's definition is `tests/unit/test_readout.py`; the composed prefill against
the fp64 recurrence is `tests/oracle/test_prefill_vs_oracle.py`. A form the kernel does not build is refused by name.

Symbols: ``B`` batch, ``T`` tokens, ``H`` query heads, ``DV`` the stored value width.
"""
from __future__ import annotations

import types

import pytest
import torch

from fsla._state import stored_width
from fsla.ops import readout as readout_ops
from measure.cells import carry_cells, realize
from measure.subjects import bundle_of
from tests.descriptors import call_descriptor

pytestmark = [
    pytest.mark.skipif(not torch.cuda.is_available(), reason="cuda required"),
    pytest.mark.requires_kernel("readout"),
]

CELLS = carry_cells(tier="oracle")
IDS = [cell.name for cell in CELLS]


def planes(routes, DV: int, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """``(num, den)``: fp32 planes of the call's shape on its device, the den nonnegative, its first tokens cold (zero)."""
    generator = torch.Generator(device=routes.device).manual_seed(seed)
    B, T, H = routes.batch, routes.tokens, routes.heads
    num = torch.randn(B, T, H, DV, generator=generator, device=routes.device)
    den = torch.rand(B, T, H, generator=generator, device=routes.device) * 8.0
    den[:, : min(T, 3)] = 0.0
    return num, den


@pytest.mark.parametrize("spec", CELLS, ids=IDS)
def test_the_readout_is_its_host_model_bit_for_bit(spec):
    routes, values, _masks, _density = bundle_of(spec, realize(spec))
    DV = stored_width(int(values.shape[-1]))
    num, den = planes(routes, DV)
    #: a token that reads nothing: one level's read scale zero
    routes.scales("read")[-1][:, :, -1] = 0.0
    y = torch.full((routes.batch, routes.tokens, routes.heads, DV), float("nan"), dtype=torch.bfloat16, device=routes.device)
    readout_ops.readout(num, den, routes, y, call_descriptor(routes, values))
    torch.cuda.synchronize()
    want = readout_ops.model(num.cpu(), den.cpu(), _on_cpu(routes))
    assert torch.equal(y.cpu(), want), f"{int((y.cpu() != want).sum())} slots off the host model"
    assert bool((y[:, -1] == 0).all())


def _on_cpu(routes):
    """What the model reads of the bundle, on the host: its extents and its read scales."""
    scales = tuple(scale.cpu() for scale in routes.scales("read"))
    return types.SimpleNamespace(batch=routes.batch, heads=routes.heads, tokens=routes.tokens,
                                 scales=lambda side: scales)


def test_a_value_width_off_the_step_is_refused_by_name():
    """The kernel takes the stored width, a multiple of 8 channels: another is refused at the seam, before any launch."""
    spec = CELLS[0]
    routes, values, _masks, _density = bundle_of(spec, realize(spec))
    num, den = planes(routes, 12)
    y = torch.empty(num.shape, dtype=torch.bfloat16, device=routes.device)
    with pytest.raises(RuntimeError, match="value channels is not built: it takes a multiple of 8"):
        readout_ops.readout(num, den, routes, y, call_descriptor(routes, values))
