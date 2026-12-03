# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""THE PREFILL'S VALUE WIDTH (docs/specs/interface/two-contracts.md#true-d-v; `fsla.engine.prefill_call`): `fsla.prefill`
takes any `d_v` and never pads it -- the descriptor, the values the kernels read and the readout they write are all the
caller's `d_v`; a kernel's tile is padded inside its CTA, and the state's stored width `DV` (`d_v` rounded up to the
format's 32-channel group, `fsla._state.stored_width`) is its storage alone.

No device: the call runs on CPU operands up to its launch, whose stand-in records what the kernels are handed and hands
back planes of its own, and the descriptor is recorded where it is made. What the kernels compute at the caller's width is
the oracle's (`tests/oracle/test_prefill_vs_oracle.py`); a `d_v` off the kernels' 8-channel piece is refused by the
kernels' entries, on the device.

Symbols: ``B`` batch, ``T`` tokens, ``H_w`` write heads, ``H`` query heads, ``d_v`` the caller's value channels, ``DV`` the
state's stored width.
"""
from __future__ import annotations

import pytest
import torch

import fsla
from fsla._state import stored_width

B, T, H = 1, 64, 2
#: value widths on and off the 32-channel group and the 8-channel piece, from one channel to the widest
WIDTHS = (1, 8, 40, 63, 64, 65, 96, 100, 127, 128)


def _bundle(d_v: int):
    """``(routes, values, masks, density)`` on the CPU: a layer's producer over random tokens, the values ``d_v`` wide."""
    torch.manual_seed(d_v)
    routing = fsla.Routing(topology=(16, 16), write=(fsla.softmax(),) * 2, read=((fsla.softmax(),) * 2,))
    layer = fsla.FSLA(routing, hidden_size=32, num_heads=H, d_v=d_v)
    routes, _values, masks, density = layer._produce(torch.randn(B, T, 32))
    values = torch.randn(B, T, routes.write_heads, d_v).bfloat16()
    return routes, values, masks, density


class _Kernels:
    """The launch's stand-in: records the bundle each call hands its kernels and the descriptor's value width, and hands
    back the readout (`fsla.ops.readout.model`) of planes ``num`` ``[B, T, H, d_v]`` and ``den`` ``[B, T, H]`` at the width
    the kernels were handed."""

    def __init__(self, monkeypatch, d_v: int):
        self.d_v, self.handed, self.widths = d_v, [], []
        monkeypatch.setattr("fsla.ops.prefill.prefill", self.launch)
        monkeypatch.setattr("fsla.ops.prefill._build_workspace", lambda descriptor, routes, masks: None)
        monkeypatch.setattr("fsla.ops.produce._prefill_descriptor", self.descriptor)
        monkeypatch.setattr("fsla.ops._ext.device_index", lambda device: 0)

    def descriptor(self, topology, d_v, *_facts):
        self.widths.append(d_v)
        return ("descriptor", d_v)

    def launch(self, bundle):
        from fsla.ops.readout import model

        self.handed.append(bundle)
        return model(*self.planes(bundle), bundle.operands.routes)

    def planes(self, bundle):
        heads, width = bundle.operands.routes.heads, bundle.operands.values.shape[-1]
        num = torch.arange(B * T * heads * width, dtype=torch.float32).reshape(B, T, heads, width) + 1.0
        return num, torch.ones(B, T, heads)


@pytest.mark.parametrize("d_v", WIDTHS)
def test_the_descriptor_is_made_at_the_callers_width(d_v, monkeypatch):
    """THE SHAPE LAW: the call's descriptor states the caller's `d_v`, never a padded width."""
    from fsla.engine.prefill_call import PrefillContext, descriptor_of

    kernels = _Kernels(monkeypatch, d_v)
    routes, values, masks, density = _bundle(d_v)
    descriptor_of(PrefillContext(routes=routes, values=values, masks=masks, density=density))
    assert kernels.widths == [d_v]


@pytest.mark.parametrize("d_v", WIDTHS)
@pytest.mark.parametrize("stateful", [False, True])
def test_the_kernels_are_handed_the_callers_values_and_write_the_callers_readout(d_v, stateful, monkeypatch):
    """NO PADDING BETWEEN OPS: the kernels are handed the caller's own values tensor (no copy), `d_v` wide, and the state's
    plane at its own stored width where a state rides the call; the caller gets `[B, T, H, d_v]`, the readout of the
    planes as the kernels wrote them, no slice."""
    from fsla.ops.readout import model

    kernels = _Kernels(monkeypatch, d_v)
    routes, values, masks, density = _bundle(d_v)
    state = (fsla.dense_state(routes.topology, batch=B, write_heads=routes.write_heads, d_v=d_v, device="cpu")
             if stateful else None)
    with torch.no_grad():
        y, back = fsla.prefill(routes, values, masks, density, state=state)
    assert back is state and kernels.widths == [d_v]
    (bundle,) = kernels.handed
    assert bundle.operands.values is values
    if stateful:
        assert stored_width(d_v) == state.format.DV
        assert bundle.operands.state_in is bundle.operands.state_out is state._entry(routes, d_v=d_v)
    num, den = kernels.planes(bundle)
    assert tuple(y.shape) == (B, T, routes.heads, d_v) and y.is_contiguous()
    assert torch.equal(y, model(num, den, routes))
