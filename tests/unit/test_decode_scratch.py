# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""The decode step's per-sequence scratch, WITHOUT a device.

The scratch is held one per sequence, weak on the state, keyed by the step's descriptor, and sized by the call alone
(docs/specs/interface/engine.md). Host-only properties, held that way: no CUDA, no extension.
"""
from __future__ import annotations

import gc
from dataclasses import dataclass

import pytest
import torch

from fsla.engine import decode_step
from fsla.ops import decode as bodies


class _Sequence:
    """A weak-referenceable stand-in for the state object a sequence is keyed by."""


class _Poison:
    """A sequence whose every attribute read is a failure."""

    def __getattr__(self, item):
        raise AssertionError(f"the scratch read the sequence: state.{item}")


@pytest.fixture
def builds(monkeypatch):
    """`DecodeScratch.build` replaced by a recorder of its arguments, so a held scratch and a rebuilt one are told apart."""
    calls: list[tuple] = []

    def build(*args):
        calls.append(args)
        return object()

    monkeypatch.setattr(bodies.DecodeScratch, "build", staticmethod(build))
    return calls


def _held(sequence, key):
    return decode_step.scratch(sequence, key, 2, 8, 2, 65, "cpu")


def test_a_scratch_is_built_once_per_key(builds):
    sequence = _Sequence()
    first, again, other = _held(sequence, "d64"), _held(sequence, "d64"), _held(sequence, "d32")
    assert first is again, "an identical key rebuilt the scratch"
    assert other is not first, "a different key returned the held scratch"
    assert len(builds) == 2


def test_two_live_sequences_never_share_a_scratch(builds):
    one, two = _Sequence(), _Sequence()
    assert _held(one, "d64") is _held(one, "d64") and _held(two, "d64") is not _held(one, "d64")
    assert len(builds) == 2


def test_a_dropped_sequence_drops_its_scratch(builds):
    """The weakness is required: a table keyed on dead sequences leaks the device allocations a server must free."""
    sequence = _Sequence()
    _held(sequence, "d64")
    before = len(decode_step._SCRATCH)
    del sequence
    gc.collect()
    assert len(decode_step._SCRATCH) == before - 1, "the scratch outlived the sequence that owned it"


def test_the_scratch_reads_the_state_as_a_key_and_never_as_an_input():
    """The held scratch is rebuildable transients and nothing else: built against a state that raises on any read."""
    held = decode_step.scratch(_Poison(), "d64", 2, 8, 2, 65, "cpu")
    assert tuple(held.yacc.shape) == (16, 65) and held.yacc.dtype == torch.float32
    assert tuple(held.queue.shape) == (3 * 4 + 2,) and held.queue.tolist() == [0] * 8 + [-1] * 4 + [0, 0]


@dataclass(frozen=True)
class _Words:
    """A hashable stand-in for a descriptor: its words and its device."""

    words: tuple
    device: int


def test_the_launch_query_reads_the_planners_entry_into_named_facts(monkeypatch):
    """`decode_launch` is a host-only query (no kernel): the entry's list is the arm's d_v, levels and group, the padding, then
    `kDecodeMaxLevels` widths and as many stored levels (0 beyond the call's levels)."""
    from types import SimpleNamespace

    asked = []

    def entry(words, device):
        asked.append((words, device))
        return [64, 2, 4, 2, 256, 128, 0, 0, 1, 0, 0, 0]

    monkeypatch.setattr(bodies, "extension", lambda: SimpleNamespace(fsla_decode_launch=entry))
    bodies.decode_launch.cache_clear()
    descriptor = _Words(words=(7, 8, 9), device=1)
    facts = bodies.decode_launch(descriptor)
    assert asked == [([7, 8, 9], 1)]
    assert (facts.d_v, facts.levels, facts.group, facts.pad) == (64, 2, 4, 2)
    assert facts.widths == (256, 128, 0, 0) and facts.stored == (1, 0, 0, 0)
    assert bodies.decode_launch(descriptor) is facts
    bodies.decode_launch.cache_clear()
