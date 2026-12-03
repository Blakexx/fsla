# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""THE PREFILL'S VALUE WIDTH (docs/specs/interface/two-contracts.md#true-d-v, #unaligned-edge; `fsla.engine.prefill_call`,
`fsla.layer`): `fsla.prefill` takes a `d_v` of whole 8-channel pieces up to 128 and never pads it -- the descriptor, the
values the kernels read and the readout they write are all the caller's `d_v` -- and refuses any other `d_v` by name. The
layer takes any `d_v`: its producer writes the values at `d_v` rounded up to 8 (zero channels from zero rows of the value
projection, the same GEMM), and it reads the op's `y` back as a view of its first `d_v` channels.

No device: the call runs on CPU operands up to its launch, whose stand-in records what the kernels are handed and hands
back the readout of planes of its own (or the fp64 oracle's readout of the handed operands), and the descriptor is
recorded where it is made. What the kernels compute is the oracle tier's (`tests/oracle/test_prefill_vs_oracle.py`).

Symbols: ``B`` batch, ``T`` tokens, ``H_w`` write heads, ``H`` query heads, ``d_v`` the caller's value channels, ``DV`` the
state's stored width.
"""
from __future__ import annotations

import pytest
import torch

import fsla
from fsla._state import stored_width

B, T, H = 1, 64, 2
#: the op's value widths: 8-channel pieces on and off the 32-channel group, from one piece to the widest
WIDTHS = (8, 40, 64, 96, 128)
#: value widths off the 8-channel piece, or past the widest: the op refuses them
OFF_PIECE = (1, 63, 65, 100, 127, 136)
#: a layer's value widths off the piece (beside one on it): the producer writes them at the next 8
LAYER_WIDTHS = (63, 100, 64)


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


@pytest.mark.parametrize("d_v", OFF_PIECE)
def test_a_value_width_off_the_piece_is_refused_by_name(d_v, monkeypatch):
    """THE OP'S LAW: a ``d_v`` off the 8-channel piece (or past 128) is refused before anything is made, naming the law and
    what a caller does instead; the op pads nothing."""
    kernels = _Kernels(monkeypatch, d_v)
    routes, values, masks, density = _bundle(d_v)
    with torch.no_grad(), pytest.raises(ValueError, match=rf"multiple of 8 up to 128.*got d_v={d_v}"):
        fsla.prefill(routes, values, masks, density)
    assert kernels.widths == [] and kernels.handed == []


def _layer(d_v: int):
    torch.manual_seed(d_v)
    routing = fsla.Routing(topology=(16, 16), write=(fsla.softmax(),) * 2, read=((fsla.softmax(),) * 2,))
    return fsla.FSLA(routing, hidden_size=32, num_heads=H, d_v=d_v).eval()


@pytest.mark.parametrize("d_v", LAYER_WIDTHS)
def test_the_layers_producer_writes_the_values_at_the_next_piece_with_zero_channels(d_v):
    """THE LAYER'S PRODUCER: the values come out ``op_d_v`` wide (``d_v`` rounded up to 8) from the one projection, each
    head's first ``d_v`` channels the value projection's own and the rest exact zeros."""
    from fsla.ops.prefill import op_value_width

    layer = _layer(d_v)
    x = torch.randn(B, T, 32)
    with torch.no_grad():
        _routes, values, _masks, _density = layer._produce(x)
        plain = torch.nn.functional.linear(x.bfloat16(), layer.v_proj.weight.bfloat16()).reshape(B, T, H, d_v)
    assert layer.op_d_v == op_value_width(d_v) == -(-d_v // 8) * 8
    assert tuple(values.shape) == (B, T, H, layer.op_d_v)
    assert torch.equal(values[..., :d_v], plain) and not values[..., d_v:].any()
    assert layer.new_state(B, "cpu").shape[-1] == layer.op_d_v + 1


@pytest.mark.parametrize("d_v", LAYER_WIDTHS)
def test_the_layer_feeds_the_padded_y_to_o_proj_with_no_copy_and_equals_the_oracle(d_v, monkeypatch):
    """THE LAYER AT ANY ``d_v``: the kernels are handed the values at ``op_d_v``; the stand-in's readout is the fp64
    oracle's over what they were handed. The layer's ``y`` is the op's output itself (``op_d_v`` a head, zero channels past
    ``d_v``), ``o_proj`` reads it through its weight padded per head with zero columns -- no copy of ``y`` (the GEMM's
    operand shares ``y``'s storage) -- and the projected output equals the unpadded projection of ``y[..., :d_v]``
    exactly (the extra terms are exact zeros added in the same fp32 accumulation; the operand's reduction order is the
    GEMM's, so the CPU reference is compared at bit equality and a device GEMM's order is the oracle tier's)."""
    from fsla.ops.naive import naive_fsla

    def oracle(routes, values):
        read, write = routes.dequantized()
        y, _ = naive_fsla(values.double(), tuple(r.double() for r in read), tuple(w.double() for w in write),
                          routes.topology, None)
        return y.to(torch.bfloat16)

    handed, projected, outputs = [], [], []

    def launch(bundle):
        handed.append(bundle)
        outputs.append(oracle(bundle.operands.routes, bundle.operands.values))
        return outputs[-1]

    kernels = _Kernels(monkeypatch, d_v)
    monkeypatch.setattr("fsla.ops.prefill.prefill", launch)
    layer = _layer(d_v)
    real = torch.nn.functional.linear
    monkeypatch.setattr(torch.nn.functional, "linear",
                        lambda operand, W, *a: (projected.append(operand), real(operand, W, *a))[1])
    x = torch.randn(B, T, 32)
    with torch.no_grad():
        y, _state = layer._prefill(x, None, None)
        projected.clear()
        out, _continuation = layer(x)
    (bundle, _again) = handed
    padded = bundle.operands.values
    assert kernels.widths == [layer.op_d_v, layer.op_d_v] and padded.shape[-1] == layer.op_d_v
    assert tuple(y.shape) == (B, T, layer.query_heads, layer.op_d_v) and y.is_contiguous()
    assert not y[..., d_v:].any()
    want = oracle(bundle.operands.routes, padded)
    assert y.view(torch.int16).equal(want.view(torch.int16))
    (operand,) = [o for o in projected if o.shape[-1] == layer.query_heads * layer.op_d_v]
    assert operand.untyped_storage().data_ptr() == outputs[-1].untyped_storage().data_ptr()
    with torch.no_grad():
        plain = real(y[..., :d_v].reshape(B, T, layer.query_heads * d_v), layer.o_proj.weight.bfloat16()).to(x.dtype)
    assert torch.equal(out, plain)


@pytest.mark.parametrize("d_v", LAYER_WIDTHS)
def test_o_proj_gradients_reach_only_the_real_columns_and_equal_the_unpadded_projections(d_v):
    """THE WEIGHT'S GRAD: the padded weight is built in the graph, so ``o_proj.weight.grad`` has the weight's own shape
    (the pad columns take no parameter) and equals the grad of the unpadded projection of ``y[..., :d_v]``."""
    layer = _layer(d_v)
    heads, width = layer.query_heads, layer.op_d_v
    y = torch.randn(B, T, heads, width).bfloat16()
    y[..., d_v:] = 0
    out = layer._project(y.reshape(B, T, heads * width), torch.float32)
    out.sum().backward()
    got = layer.o_proj.weight.grad.clone()
    layer.o_proj.weight.grad = None
    plain = torch.nn.functional.linear(y[..., :d_v].reshape(B, T, heads * d_v), layer.o_proj.weight.bfloat16())
    plain.float().sum().backward()
    assert got.shape == layer.o_proj.weight.shape and torch.equal(got, layer.o_proj.weight.grad)
