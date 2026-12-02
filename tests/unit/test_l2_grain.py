# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""THE L2 FETCH GRAIN's surface (docs/specs/interface/l2-fetch-grain.md): the caller's opt-in, refused before it reaches a
device unless it is 32, 64 or 128 bytes; and the grain is a fact of decode's contract, one context, which no arm reads. No
GPU."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

import fsla
from fsla import l2_grain

ROOT = Path(__file__).resolve().parents[2]


def test_the_grain_is_on_the_public_surface():
    assert {"set_l2_fetch_grain", "l2_fetch_grain"} <= set(fsla.__all__)
    assert fsla.set_l2_fetch_grain is l2_grain.set_l2_fetch_grain
    assert l2_grain.GRAINS == (32, 64, 128)


@pytest.mark.parametrize("grain", [16, 48, 256, 0, -32, 32.0, "32", True, None])
def test_a_grain_the_limit_does_not_take_is_refused_before_any_device(grain, monkeypatch):
    monkeypatch.setattr(l2_grain, "extension", lambda: pytest.fail("a refused grain reached the extension"))
    with pytest.raises(ValueError, match=r"one of \(32, 64, 128\) bytes"):
        fsla.set_l2_fetch_grain(grain)


def test_a_grain_is_set_on_every_visible_device(monkeypatch):
    calls = []

    class Ext:
        def set_l2_fetch_grain(self, grain, device):
            calls.append((grain, device))

    monkeypatch.setattr(l2_grain, "extension", Ext)
    monkeypatch.setattr(l2_grain.torch.cuda, "device_count", lambda: 3)
    fsla.set_l2_fetch_grain(32)
    assert calls == [(32, 0), (32, 1), (32, 2)]


def test_the_grain_is_one_context_of_decodes_contract():
    """A range, not alternatives: no arm reads the grain, so it multiplies no context."""
    schema = json.loads((ROOT / "hardware/kernels/decode/schema.json").read_text())
    assert "l2_fetch_grain" in [f["name"] for f in schema["facts"]]
    for part in ("call", "call_narrow_d32"):
        facts = json.loads((ROOT / f"hardware/kernels/decode/parts/{part}.json").read_text())["facts"]
        assert facts["l2_fetch_grain"]["value"] == {"lo": 32, "hi": 128}
