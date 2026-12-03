# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""The descriptor of a call, made the way the call makes it, for a test that states it by hand.

A call builds its own descriptor through the library's cached builders (`fsla.ops.produce`); this is the tests' handle on the
prefill's, with the device defaulted to the current one. A width or an extent outside the contract is refused when the
descriptor is made, naming the fact; a call the contract owes (`descriptors/owed`, a kernel not built yet) is refused as
`KernelNotBuilt` naming the kernels it waits on.
"""
from __future__ import annotations

from fsla._state import level_order
from fsla.ops._ext import device_index
from fsla.ops.descriptor import Descriptor
from fsla.ops.produce import _prefill_descriptor


def prefill_descriptor(topology, *, d_v: int, decay: bool, tokens: int, batch_heads: int, stateful: bool,
                       device=None) -> Descriptor:
    """The prefill's validated descriptor on ``device`` (the current device for ``None``): the padded widths are the
    declaration's and the state's level order the one a state over the topology is constructed with
    (`fsla._state.level_order`); ``tokens`` is the call's length, ``batch_heads`` B times H, ``stateful`` whether a state is
    handed in or out."""
    return _prefill_descriptor(topology, int(d_v), bool(decay), int(tokens), int(batch_heads), bool(stateful),
                               level_order(topology), device_index(device))


def call_descriptor(routes, values, state=None) -> Descriptor:
    """The prefill's descriptor of a call over ``routes`` and ``values`` (``state`` the :class:`~fsla.FSLAState` it hands in
    and out, or None), made as the call makes it (`fsla.engine.prefill_call.descriptor_of`): what a test hands a prefill
    kernel's op, whose matcher picks its arm from it."""
    from fsla.engine.prefill_call import PrefillContext, descriptor_of

    return descriptor_of(PrefillContext(routes=routes, values=values, masks=None, density=None, state=state))
