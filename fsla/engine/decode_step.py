# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""The decode step's one plain function and its fast-fail.

:func:`decode_step` runs the steps below in order: :func:`validate_context`, :func:`prepare` (:func:`descriptor_of`,
:func:`scratch`, :func:`backing`), :func:`build_launch`, :func:`step`. It has no host participation after a sequence's first step, which is
what makes it capturable in a CUDA graph (docs/internals/engine/decode_step.md).
"""
from __future__ import annotations

from weakref import WeakKeyDictionary

import torch

from fsla._state import stored_width
from fsla.engine.plan import DecodeLaunch, DecodeOperands, DecodeWorkspace
from fsla.engine.trace import span
from fsla.l2_grain import l2_fetch_grain
from fsla.ops import decode as bodies
from fsla.ops._ext import device_index
from fsla.ops.produce import _decode_descriptor

#: ONE scratch per sequence: state -> {descriptor: DecodeScratch}, weak on the state so a dropped sequence drops its
#: buffers and two live sequences never share one (the owner, 2026-11-27: the scratch is decode's implementation, which
#: the caller does not own, so the state's interface holds none of it).
_SCRATCH: WeakKeyDictionary = WeakKeyDictionary()


def descriptor_of(routes, values, state):
    """THE STEP'S DESCRIPTOR, from what the step is handed: the declaration, the value width, the group, the state's level
    order, ``B H_w``, the L2 fetch grain in force on the device (:func:`fsla.l2_fetch_grain`, a driver query of a limit
    made every step, which reads no device memory) and the device. Memoized by the call
    (:func:`fsla.ops.produce._decode_descriptor`): after a call's first, that query and a host dictionary lookup, no
    device memory read and no allocation, which keeps the step capturable."""
    device = device_index(routes.device)
    return _decode_descriptor(routes.topology, values.shape[-1], routes.group, state.format.order,
                              routes.batch * routes.write_heads, l2_fetch_grain(device), device)


def scratch(state, descriptor, batch: int, heads: int, write_heads: int, cols: int, device):
    """The per-sequence buffers, held WEAKLY against the state that owns them: being held is what hoists the allocation and
    the one-time zeroing of the queue above any captured region (docs/internals/decode/decode.md#capture). The state is
    the table's KEY and never an input: what is held is a function of the call alone."""
    held = _SCRATCH.setdefault(state, {})
    if descriptor not in held:
        with span("scratch"):
            held[descriptor] = bodies.DecodeScratch.build(batch, heads, write_heads, cols, device)
    return held[descriptor]


def backing(state, routes, values):
    """The state's own plane, which the kernel updates in place, after the state checks the step against its format."""
    with span("backing"):
        return state._entry(routes, d_v=values.shape[-1])


def prepare(routes, values, state):
    """WHAT A STEP IS HANDED BESIDE ITS OPERANDS: its descriptor, the sequence's scratch (made on its first step and held
    against the state) and the state's plane it updates in place -- ``(descriptor, held, plane)``, the one form of it, which
    a caller that holds a sequence ready before its first step (a timing entry) calls as the step does."""
    descriptor = descriptor_of(routes, values, state)
    held = scratch(state, descriptor, routes.batch, routes.heads, routes.write_heads, stored_width(values.shape[-1]) + 1,
                   routes.device)
    return descriptor, held, backing(state, routes, values)


def build_launch(descriptor, routes, values, plane, held):
    """The launch's three named parts over the bundle's OWN tile-major rows and scales and the raw values: the descriptor, the
    operands and the workspace (:class:`fsla.engine.plan.DecodeLaunch`)."""
    with span("build_launch"):
        return DecodeLaunch(
            descriptor=descriptor,
            operands=DecodeOperands(
                read=tuple(block.data for block in routes.read), write=tuple(block.data for block in routes.write),
                read_scale=routes.scales("read"),
                write_scale=routes.scales("write"), v=values, state_plane=plane),
            workspace=DecodeWorkspace(scratch=held))


def step(launch):
    """THE STEP: fold, lists, walk and readout, in one launch."""
    with span("step"):
        return bodies.step(launch)


def validate_context(routes, values, state, decay) -> None:
    """THE FAST-FAIL, in ONE call: everything a decode step can be refused for before its descriptor is made -- a decay,
    one token, the values' form and extent, the state's type, no gradient. The state's own checks against the call are
    :func:`backing`'s, the contract's the descriptor's."""
    from fsla._state import FSLAState

    #: THE DECAY IS REFUSED BY NAME: it stays in the interface and no v1 call runs it (docs/specs/interface/decay.md)
    if decay is not None:
        raise NotImplementedError(
            f"decode_step refuses a decay (got {type(decay).__name__}): no FSLA v1 call runs a decaying recurrence -- "
            "decay is in the interface and outside the first paper's scope (docs/specs/interface/decay.md). Pass decay=None.")
    if routes.tokens != 1:
        raise ValueError(f"the decode step consumes exactly one token, got T={routes.tokens}")
    if not isinstance(values, torch.Tensor) or values.dtype != torch.bfloat16:
        raise TypeError("the decode step's values are v_proj's output RAW: a bf16 torch.Tensor [B, 1, H_w, d_v] "
                        f"(docs/specs/precision/formats.md), got {getattr(values, 'dtype', type(values).__name__)}")
    expected = (routes.batch, 1, routes.write_heads)
    if values.dim() != 4 or tuple(values.shape[:3]) != expected:
        raise ValueError(f"the decode step's values are [B, 1, H_w, d_v] with [B, 1, H_w]={expected} (a write head's) to "
                         f"match the routing bundle, got {tuple(values.shape)}")
    if values.device != routes.device:
        raise ValueError(f"the values are on {values.device} but the routing bundle is on {routes.device}")
    if not isinstance(state, FSLAState):
        raise TypeError(f"the decode step's state is a fsla.FSLAState (fsla.dense_state(...), or a layer's new_state), got "
                        f"{type(state).__name__}")
    bodies.guard_no_grad((values, *routes.tensors()))


def decode_step(routes, values, state, *, decay=None):
    """ONE DECODE STEP: ``(y, state)``, ``y`` the token's bf16 ``[B, 1, H, d_v]`` over the ``H`` query heads, ``state``
    advanced IN PLACE and returned.

    ``routes`` is the one-token bundle (:class:`~fsla.routing.factors.RouteFactors`: the read side over ``H`` query
    heads, the write side over ``H_w`` write heads, ``G = H / H_w``), ``values`` the raw bf16 ``[B, 1, H_w, d_v]``,
    ``state`` a :class:`~fsla.FSLAState` over the write heads, ``decay`` the recurrence dial, which v1 refuses unless it is
    ``None`` (:func:`validate_context`). The step takes no
    masks: it reads every digit it loads (docs/specs/interface/op.md). It builds its own descriptor and scratch; after a
    sequence's first step nothing here reads device memory or allocates (the L2 fetch grain is a driver query), so a step
    is capturable in a CUDA graph.
    """
    validate_context(routes, values, state, decay)
    descriptor, held, plane = prepare(routes, values, state)
    return step(build_launch(descriptor, routes, values, plane, held)), state
