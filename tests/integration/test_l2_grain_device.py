# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""THE L2 FETCH GRAIN on a device (docs/specs/interface/l2-fetch-grain.md): what `fsla.set_l2_fetch_grain` sets is the grain in
force, on every visible device, and decode's step reads it into its descriptor (the `l2_fetch_grain` fact)."""
from __future__ import annotations

from contextlib import contextmanager

import pytest
import torch

import fsla
from fsla.ops._ext import extension
from fsla.ops.produce import _decode_descriptor
from fsla.routing.types import Topology, entmax, softmax

pytestmark = [
    pytest.mark.cuda,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="the grain is a device's limit"),
]


TOPOLOGY = Topology(widths=(16, 16), write=(entmax(1.5), softmax()), read=((softmax(), entmax(1.5)),))


@contextmanager
def _restored():
    """The process's grain as the test found it, set back after it."""
    was = [fsla.l2_fetch_grain(d) for d in range(torch.cuda.device_count())]
    try:
        yield
    finally:
        for d, grain in enumerate(was):
            extension().set_l2_fetch_grain(grain, d)


def test_the_grain_set_is_the_grain_in_force_on_every_device():
    with _restored():
        for grain in (32, 128, 64):
            fsla.set_l2_fetch_grain(grain)
            assert [fsla.l2_fetch_grain(d) for d in range(torch.cuda.device_count())] == [grain] * torch.cuda.device_count()


def test_decodes_descriptor_states_the_grain_in_force():
    with _restored():
        fsla.set_l2_fetch_grain(32)
        device = torch.cuda.current_device()
        descriptor = _decode_descriptor(TOPOLOGY, 64, 1, (0, 1), 1, fsla.l2_fetch_grain(device), device)
        assert descriptor["l2_fetch_grain"] == 32
