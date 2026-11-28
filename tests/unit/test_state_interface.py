# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""THE STATE IS AN INTERFACE WITH ONE IMPLEMENTATION, the dense state, pinned without a kernel or a device.

`fsla.FSLAState` is the interface a caller and the ops hold; `fsla.dense_state(routing, batch=, write_heads=, d_v=,
device=, group=)` constructs the one implementation, `fsla._state.DenseState`, its format fixed and its plane zeroed there
(docs/internals/state.md#interface).
"""
from __future__ import annotations

import inspect

import pytest
import torch

import fsla
from fsla._state import DenseState, FSLAState
from fsla.routing.types import Topology, entmax, softmax

#: what a caller may ask of a state, and the seam the ops take the plane in through.
_ASKED = ("format", "shape", "device", "materialize", "clone")
_SEAM = ("_entry", "_view")

TOPOLOGY = Topology(widths=(16, 16), write=(entmax(1.5), softmax()), read=((softmax(), entmax(1.5)),))


def _state() -> DenseState:
    return fsla.dense_state(TOPOLOGY, batch=1, write_heads=1, d_v=64, device="cpu")


def test_the_interface_declares_what_a_caller_asks_and_the_seam_the_ops_use():
    assert FSLAState.__abstractmethods__ == frozenset(_ASKED + _SEAM)


def test_the_interface_is_not_constructible():
    with pytest.raises(TypeError, match="abstract"):
        FSLAState()  # type: ignore[abstract]


def test_the_dense_state_satisfies_the_interface():
    state = _state()
    assert type(state) is DenseState and isinstance(state, FSLAState)
    assert not getattr(DenseState, "__abstractmethods__", frozenset())


def test_the_public_constructor_takes_the_routing_and_the_calls_shape():
    assert list(inspect.signature(fsla.dense_state).parameters) == ["routing", "batch", "write_heads", "d_v", "device",
                                                                    "group"]
    assert "dense_state" in fsla.__all__ and "FSLAState" in fsla.__all__


@pytest.mark.parametrize("name,value", [("batch", 0), ("write_heads", -1), ("group", 1.0)])
def test_a_shape_that_is_no_positive_int_is_refused(name, value):
    args = dict(batch=1, write_heads=1, d_v=64, device="cpu", group=1)
    args[name] = value
    with pytest.raises(ValueError, match=name):
        fsla.dense_state(TOPOLOGY, **args)


def test_a_fresh_state_is_the_zero_state_and_materializes_to_zero():
    state = _state()
    assert state.shape == (1, 1, 256, 65) and state.device == torch.device("cpu")
    assert not bool(state.materialize().any())


def test_a_clone_owns_its_own_plane():
    state = _state()
    copy = state.clone()
    assert copy is not state and copy.format == state.format and copy.shape == state.shape
    copy._plane.fill_(1)
    assert int(state._plane.sum()) == 0, "a clone aliased the original's plane"


def test_a_state_is_weak_referenceable_because_the_decode_scratch_is_keyed_on_it():
    import weakref

    state = _state()
    assert weakref.ref(state)() is state
