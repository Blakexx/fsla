# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""THE PREFILL'S VALUE-WIDTH SEAM (docs/specs/interface/two-contracts.md; `fsla.engine.prefill_call`): `fsla.prefill` takes
any `d_v` and its kernels see only the stored width `DV`, `d_v` rounded up to the state format's 32-channel group
(`fsla._state.stored_width`): the call's descriptor is made at `DV`, its values are padded with zero channels to `DV` on
the way in and its readout is sliced to `d_v` on the way out, so a width the carry builds only padded is served, never
refused.

No device: the call runs on CPU operands up to its launch, whose stand-in records what the kernels are handed and hands
back planes of its own, and the descriptor is recorded where it is made. What the kernels compute at the padded width is
the oracle's (`tests/oracle/test_prefill_vs_oracle.py`, its cells at `d_v` 40 and 96: 40 runs at the built `DV` 64, 96 at a
`DV` the carry's shares owe).

Symbols: ``B`` batch, ``T`` tokens, ``H_w`` write heads, ``H`` query heads, ``d_v`` the caller's value channels, ``DV`` the
stored width.
"""
from __future__ import annotations

import pytest
import torch

import fsla
from fsla._state import stored_width

B, T, H = 1, 64, 2
#: a width the carry builds only padded (to 64), one its shares owe (96 is stored at 96), and the built one
WIDTHS = (40, 96, 64)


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
    back the readout (`fsla.ops.readout.model`) of planes ``num`` ``[B, T, H, DV]`` and ``den`` ``[B, T, H]``, every padded
    channel of ``num`` a value no readout of the caller's channels may show."""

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
        heads, DV = bundle.operands.routes.heads, bundle.operands.values.shape[-1]
        num = torch.arange(B * T * heads * DV, dtype=torch.float32).reshape(B, T, heads, DV) + 1.0
        num[..., self.d_v:] = 1e30
        return num, torch.ones(B, T, heads)


@pytest.mark.parametrize("d_v", WIDTHS)
def test_the_descriptor_is_made_at_the_stored_width(d_v, monkeypatch):
    """THE SHAPE LAW: the call's descriptor is the stored width's, `d_v` rounded up to 32 channels: 40 is the built 64's
    (`hardware/kernels/prefill/parts/call.json`), 96 its own (owed to the carry's shares)."""
    from fsla.engine.prefill_call import PrefillContext, descriptor_of

    kernels = _Kernels(monkeypatch, d_v)
    routes, values, masks, density = _bundle(d_v)
    descriptor_of(PrefillContext(routes=routes, values=values, masks=masks, density=density))
    assert kernels.widths == [stored_width(d_v)] == [{40: 64, 96: 96, 64: 64}[d_v]]


@pytest.mark.parametrize("d_v", WIDTHS)
@pytest.mark.parametrize("stateful", [False, True])
def test_the_values_are_padded_on_the_way_in_and_the_readout_sliced_on_the_way_out(d_v, stateful, monkeypatch):
    """THE PADDING: the kernels are handed the caller's values and `DV - d_v` zero channels after them, contiguous, at the
    state's own stored width where a state rides the call; the caller gets `[B, T, H, d_v]`, the readout of the planes'
    first `d_v` channels, none of the padded channels' sums."""
    from fsla.ops.readout import model

    kernels = _Kernels(monkeypatch, d_v)
    routes, values, masks, density = _bundle(d_v)
    state = (fsla.dense_state(routes.topology, batch=B, write_heads=routes.write_heads, d_v=d_v, device="cpu")
             if stateful else None)
    with torch.no_grad():
        y, back = fsla.prefill(routes, values, masks, density, state=state)
    assert back is state and kernels.widths == [stored_width(d_v)]
    (bundle,) = kernels.handed
    handed = bundle.operands.values
    DV = stored_width(d_v)
    assert tuple(handed.shape) == (B, T, routes.write_heads, DV) and handed.dtype == values.dtype and handed.is_contiguous()
    assert torch.equal(handed[..., :d_v], values) and not handed[..., d_v:].any()
    if stateful:
        assert state.format.DV == DV and bundle.operands.state_in is bundle.operands.state_out is state._entry(routes, d_v=d_v)
    num, den = kernels.planes(bundle)
    assert tuple(y.shape) == (B, T, routes.heads, d_v)
    assert torch.equal(y, model(num, den, routes)[..., :d_v]) and float(y.abs().max()) < 1e30
