"""The decode subjects' set-up (measure/subjects.py's `decode_step` and `layer_decode`, the timing entries fsla-bench's
decode sessions time) calls the library's decode path as the library defines it: they prepare a sequence by the step's
own `prepare` (`fsla.engine.decode_step`), whose calls into `descriptor_of` and `scratch` are bound here against the real
functions' signatures, as are their calls into `fsla.decode_step` and into the layer (`new_state`, `_decode`), on the CPU, so a set-up that would fail on the card the moment a session
sets it up fails here first. Their reset zeroes the plane the step updates in place, and nothing else."""
from __future__ import annotations

import inspect
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
for path in (ROOT, ROOT / "measure"):
    sys.path.insert(0, str(path))

import fsla  # noqa: E402
import fsla.engine.decode_step as engine  # noqa: E402
import fsla.ops.produce as produce  # noqa: E402
from fsla.layer import FSLA  # noqa: E402
from measure import subjects  # noqa: E402

B, TOKENS, HEADS, WRITE_HEADS, D_V = 1, 4, 2, 1, 16


def bound(real, answer):
    """A stand-in for `real` that binds its call against `real`'s own signature, then answers `answer(*args)`."""
    signature = inspect.signature(real)

    def call(*args, **kwargs):
        signature.bind(*args, **kwargs)
        return answer(*args, **kwargs)

    return call


class Plane:
    def __init__(self) -> None:
        self.zeroed = 0

    def zero_(self):
        self.zeroed += 1
        return self


class State:
    """A decode state as the subjects use one: the plane its `_entry` hands the step."""

    def __init__(self) -> None:
        self.plane, self.entries = Plane(), []

    def _entry(self, routes, *, d_v: int):
        self.entries.append(d_v)
        return self.plane


@pytest.fixture
def fixture(monkeypatch):
    routes = SimpleNamespace(batch=B, heads=HEADS, write_heads=WRITE_HEADS, device=torch.device("cpu"))
    values = torch.zeros(B, 1, WRITE_HEADS, D_V, dtype=torch.bfloat16)
    calls: dict[str, list] = {"scratch": [], "step": [], "layer": []}
    monkeypatch.setattr(produce, "produce_decode", bound(produce.produce_decode, lambda *a, **k: (routes, values)))
    monkeypatch.setattr(engine, "descriptor_of", bound(engine.descriptor_of, lambda *a: "descriptor"))
    monkeypatch.setattr(engine, "scratch", bound(engine.scratch, lambda *a: calls["scratch"].append(a)))
    monkeypatch.setattr(fsla, "decode_step", bound(engine.decode_step, lambda *a, **k: (calls["step"].append(a) or "y", a[2])))
    states: list[State] = []

    def new_state(batch, device):
        states.append(State())
        return states[-1]

    layer = SimpleNamespace(routing="routing", _weights=bound(FSLA._weights, lambda *a: "weights").__get__(object()),
                            new_state=bound(FSLA.new_state.__get__(object()), new_state),
                            _decode=bound(FSLA._decode.__get__(object()), lambda x, state: calls["layer"].append(state) or "y"))
    fx = {"cell": SimpleNamespace(B=B, tokens=TOKENS), "layer": layer,
          "x": torch.zeros(B, TOKENS + 1, 8), "v": torch.zeros(B, TOKENS + 1, WRITE_HEADS, D_V)}
    return fx, calls, states


@pytest.mark.parametrize("subject", ["decode_step", "layer_decode"])
def test_the_set_up_calls_the_decode_path_as_the_library_defines_it_and_the_reset_zeroes_only_the_plane(fixture, subject):
    fx, calls, states = fixture
    launch = getattr(subjects, subject)(fx)
    (state,) = states
    #: the scratch is made once, by the step's own preparation, and held for every call
    (made,) = calls["scratch"]
    assert made[0] is state and made[1] == "descriptor"
    assert state.entries == [D_V]
    for _ in range(3):
        launch.call()
        launch.reset()
    assert state.plane.zeroed == 3
    assert len(calls["scratch"]) == 1 and len(states) == 1
    assert len(calls["step" if subject == "decode_step" else "layer"]) == 3
