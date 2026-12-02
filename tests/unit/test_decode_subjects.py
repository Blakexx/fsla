"""The decode subjects' set-up (measure/subjects.py's `decode_step` on a decode cell and `layer_decode` on a layer cell, the
timing entries fsla-bench's decode sessions time) calls the library's decode path as the library defines it: they prepare a
sequence by the step's own `prepare` (`fsla.engine.decode_step`), whose calls into `descriptor_of` and `scratch` are bound
here against the real functions' signatures, as are their calls into `fsla.decode_step` and into the layer (`new_state`,
`_decode`), on the CPU, so a set-up that would fail on the card the moment a session sets it up fails here first. Their
reset restores the plane the step updates in place to what the cell's state put there, and nothing else; a carried
decode cell's state is its drawn entry."""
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
from fsla.ops.state_format import bytes_equal  # noqa: E402
from measure import subjects  # noqa: E402
from measure.cells import by_name  # noqa: E402
from measure.cells import decode as decode_cells  # noqa: E402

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


def test_the_layers_set_up_calls_the_decode_path_as_the_library_defines_it_and_the_reset_zeroes_only_the_plane(fixture):
    fx, calls, states = fixture
    launch = subjects.layer_decode(fx)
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
    assert len(calls["layer"]) == 3


@pytest.mark.parametrize("state", ["fresh", "carried"])
def test_the_steps_set_up_on_a_decode_cell_and_its_reset_restores_the_plane_the_cell_states(monkeypatch, state):
    """The decode step's entry on a decode cell: the cell's draw as the step's bundle and a dense state over its routing,
    prepared by the step's own `prepare`; each reset puts back the bytes the cell's state put in the plane."""
    import dataclasses

    cell = dataclasses.replace(by_name("decode-alt-k4-64x64-q2-dv32"), state=state)
    calls: dict[str, list] = {"scratch": [], "step": []}
    monkeypatch.setattr(engine, "descriptor_of", bound(engine.descriptor_of, lambda *a: "descriptor"))
    monkeypatch.setattr(engine, "scratch", bound(engine.scratch, lambda *a: calls["scratch"].append(a)))

    def step(routes, values, state, *rest, **kwargs):
        calls["step"].append(routes)
        state._plane.add_(1)
        return "y", state

    monkeypatch.setattr(fsla, "decode_step", bound(engine.decode_step, step))
    launch = subjects.decode_step({"cell": cell, "device": "cpu"})
    (made,) = calls["scratch"]
    held = made[0]
    seeded = held._plane.clone()
    assert bool((seeded != 0).any()) == (state == "carried")
    for _ in range(3):
        launch.call()
        assert not bytes_equal(held._plane, seeded)
        launch.reset()
        assert bytes_equal(held._plane, seeded)
    (routes, *_) = calls["step"]
    assert (routes.batch, routes.heads, routes.write_heads) == (1, 2, 1)


def test_a_carried_decode_cells_state_is_its_entry():
    """`seed` is `materialize`'s inverse: the carried cell's entry, canonical leaf order, comes back from the plane within
    the store's quantum (an s24 mantissa of each 32-channel group's largest: under ``2^-22`` of the entry's largest)."""
    import dataclasses

    from fsla_devtools.cells.decode import realize

    cell = dataclasses.replace(by_name("decode-alt-k4-64x64-q2-dv32"), state="carried")
    _routes, _values, state = decode_cells.step(cell, device="cpu")
    entry = realize(cell, device="cpu").entry.reshape(state.shape)
    torch.testing.assert_close(state.materialize(), entry, rtol=0.0, atol=float(entry.abs().max()) * 2.0 ** -22)
    #: the level order the cell's density gives: level 1, read dense by the write side alone, is outermost
    assert state.format.order == (1, 0)
