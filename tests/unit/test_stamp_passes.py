# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""A STAMPED CALL'S ROWS BOUND BEFORE ITS FIRST LAUNCH (docs/specs/measurement/stamps.md#bound-before-the-first-launch): the
stamped variant binds a launch's rows with a copy on its stream (`common/stamp_rows.cuh`), so a call of several launches runs
its host halves twice (`fsla.ops._ext.call_passes`): the first pass binds every launch's rows and launches none, the second
launches each on the rows the first bound. No stream operation of the call sits between two of its launches, and its dependent
launches overlap as the shipped build's do.

No device: the composed prefill (`fsla.ops.prefill.prefill`) runs on CPU operands over a stand-in extension whose launch sites
ask the library's own host half (`stamp_rows::reach`, `hold`, `play`, `done`, compiled into `tests/stamp_passes_probe`) what
each issues on its stream, and every torch operation the call dispatches is recorded beside them.

Symbols: ``B`` batch, ``T`` tokens, ``H`` query heads.
"""
from __future__ import annotations

import pathlib
import subprocess

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

import fsla
from fsla.engine.plan import PrefillLaunch, PrefillOperands, PrefillWorkspace
from fsla.ops.descriptor import Descriptor

PROBE = pathlib.Path(__file__).resolve().parents[2] / "tests" / "stamp_passes_probe"
#: the composed call's launch sites, each `(kernel, CTAs, unit)`: the planning launch's and the carry's in the carry's one
#: extension call, the intra's and the readout's each in its own
CARRY = (("carry_plan_kernel", 9, 0), ("carry_cta_kernel", 128, 1))
INTRA = (("intra_kernel", 64, 2),)
READOUT = (("readout_kernel", 4, 3),)


class Probe:
    """The library's host half of the binding, a line a question (`tests/unit/fixtures/stamp_passes_probe.cpp`)."""

    def __init__(self):
        self.run = subprocess.Popen([str(PROBE)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)

    def ask(self, line: str) -> str:
        self.run.stdin.write(line + "\n")
        reply = self.run.stdout.readline().strip()
        if reply.startswith("refused "):
            raise RuntimeError(reply.removeprefix("refused "))
        return reply

    def close(self):
        self.run.stdin.close()
        self.run.wait(timeout=60)


class Stamped:
    """The stamped variant's extension as the call reaches it: its trace ops the probe's, and each launch site's answer what it
    puts on the call's stream -- a copy of its rows' base (`copy`) and its launch (`launch`) -- in `stream`."""

    def __init__(self, probe: Probe, stream: list):
        self.probe, self.stream = probe, stream

    def fsla_trace_hold(self) -> bool:
        return self.probe.ask("hold") == "hold 1"

    def fsla_trace_play(self) -> None:
        self.probe.ask("play")

    def fsla_trace_done(self) -> None:
        self.probe.ask("done")

    def sites(self, sites) -> None:
        for kernel, blocks, unit in sites:
            _site, copy, launch, first = self.probe.ask(f"site {kernel} {blocks} 4 8 {unit}").split()
            self.stream += [("copy", kernel, int(first))] * int(copy) + [("launch", kernel, int(first))] * int(launch)

    def carry(self, *_operands) -> None:
        self.sites(CARRY)

    def intra(self, *_operands) -> None:
        self.sites(INTRA)

    def readout(self, *_operands) -> None:
        self.sites(READOUT)


class Operations(TorchDispatchMode):
    """Every torch operation the call dispatches, in `stream` beside the launch sites' answers."""

    def __init__(self, stream: list):
        super().__init__()
        self.stream = stream

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.stream.append(("op", str(func), None))
        return func(*args, **(kwargs or {}))


@pytest.fixture
def probe():
    probe = Probe()
    probe.ask("bind 1000000")
    yield probe
    probe.close()


def _launch() -> PrefillLaunch:
    """A prefill launch's operands on the CPU: a layer's producer over random tokens, 64 value channels."""
    torch.manual_seed(0)
    routing = fsla.Routing(topology=(16, 16), write=(fsla.softmax(),) * 2, read=((fsla.softmax(),) * 2,))
    layer = fsla.FSLA(routing, hidden_size=32, num_heads=2, d_v=64)
    routes, values, masks, density = layer._produce(torch.randn(1, 64, 32))
    operands = PrefillOperands(routes=routes, values=values, masks=masks, density=density, decay=None, state_in=None,
                               state_out=None)
    workspace = PrefillWorkspace(buffer=torch.zeros(1, dtype=torch.uint8))
    #: the stamped extension stands in for the ops, so the call's descriptor is only carried to them: its words are none
    descriptor = Descriptor(kernel="prefill", device=-1, call=(), words=())
    return PrefillLaunch(descriptor=descriptor, operands=operands, workspace=workspace)


def _stamped(monkeypatch, probe) -> list:
    """The call's stream, empty, and the stamped extension reached by the call's ops."""
    stream: list = []
    ext = Stamped(probe, stream)
    for where in ("fsla.ops._ext", "fsla.ops.carry", "fsla.ops.intra", "fsla.ops.readout"):
        monkeypatch.setattr(f"{where}.extension", lambda: ext, raising=False)
    return stream


def between_launches(stream: list) -> list:
    """The stream's entries after the call's first launch and before its last that are not launches."""
    at = [i for i, entry in enumerate(stream) if entry[0] == "launch"]
    return [entry for entry in stream[at[0]:at[-1]] if entry[0] != "launch"]


@pytest.mark.requires_kernel("carry_plan", "carry", "intra", "readout")
def test_the_composed_call_binds_every_launchs_rows_before_its_first_launch(monkeypatch, probe):
    """THE STAMPED PREFILL: the planning launch's, the carry's, the intra's and the readout's rows copied first, then the four
    launches in order with no stream operation -- no copy and no torch operation -- between them, each on the rows its copy
    bound."""
    from fsla.ops.prefill import prefill

    launch = _launch()
    stream = _stamped(monkeypatch, probe)
    with Operations(stream):
        prefill(launch)
    launches = [entry for entry in stream if entry[0] == "launch"]
    copies = [entry for entry in stream if entry[0] == "copy"]
    assert [kernel for _, kernel, _ in launches] == ["carry_plan_kernel", "carry_cta_kernel", "intra_kernel", "readout_kernel"]
    assert [(kernel, first) for _, kernel, first in copies] == [(kernel, first) for _, kernel, first in launches]
    assert stream.index(copies[-1]) < stream.index(launches[0])
    assert between_launches(stream) == []
    assert any(entry[0] == "op" for entry in stream), "the recorder sees the call's torch operations"


@pytest.mark.requires_kernel("carry_plan", "carry", "intra", "readout")
def test_a_launch_bound_outside_its_calls_passes_puts_a_copy_between_two_launches(monkeypatch, probe):
    """THE CHECK HAS TEETH: the carry's op and the intra's made one after the other, not in the composed call's passes, are two
    calls: the carry's two launches bound before its first, the intra bound just before it, so its copy sits between the
    carry's launch and its own -- the stamped call that serialized its dependent launches."""
    from fsla.ops.carry import carry
    from fsla.ops.intra import intra

    launch = _launch()
    ops = launch.operands
    stream = _stamped(monkeypatch, probe)
    num, den = carry(ops.routes, ops.values, ops.masks, ops.density, launch.descriptor,
                     workspace=torch.zeros(1, dtype=torch.uint8))
    intra(ops.routes, ops.values, num, den, launch.descriptor, dependent=True)
    assert [entry[0] for entry in stream if entry[0] != "op"] == ["copy", "copy", "launch", "launch", "copy", "launch"]
    assert [entry[1] for entry in between_launches(stream) if entry[0] == "copy"] == ["intra_kernel"]


def test_the_shipped_build_runs_a_call_once(monkeypatch):
    """The shipped build has no trace ops: a call's passes are one."""
    from fsla.ops import _ext

    monkeypatch.setattr("fsla.ops._ext.extension", lambda: object())
    assert len(list(_ext.call_passes())) == 1


def test_a_held_call_refuses_what_would_move_or_drop_its_rows(probe):
    """A unit launched twice in one held call (its row base is one constant: its second copy would move the first launch's
    rows), a second pass that is not the first's call, and a call done before its second pass launched all are refused by
    name; a call inside a held call's passes runs in them."""
    assert probe.ask("hold") == "hold 1"
    assert probe.ask("hold") == "hold 0"
    probe.ask("site carry_cta_kernel 128 4 8 1")
    with pytest.raises(RuntimeError, match="unit twice"):
        probe.ask("site carry_cta_kernel 128 4 8 1")
    probe.ask("site intra_kernel 64 4 8 2")
    probe.ask("play")
    with pytest.raises(RuntimeError, match="not one call's"):
        probe.ask("site intra_kernel 64 4 8 2")
    probe.ask("bind 1000000")
    probe.ask("hold")
    probe.ask("site carry_cta_kernel 128 4 8 1")
    probe.ask("site intra_kernel 64 4 8 2")
    probe.ask("play")
    assert probe.ask("site carry_cta_kernel 128 4 8 1") == "site 0 1 0"
    with pytest.raises(RuntimeError, match="1 launched"):
        probe.ask("done")
    probe.ask("site intra_kernel 64 4 8 2")
    with pytest.raises(RuntimeError, match="past the 2 launches"):
        probe.ask("site intra_kernel 64 4 8 2")
    probe.ask("done")
