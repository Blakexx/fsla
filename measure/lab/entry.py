# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""THE LAB'S ENTRY EXECUTOR: a lab experiment's TIMED ROWS as fsla-devtools' timing entries (docs/internals/tools/lab.md#timed),
so a launch's time is read by the timing session alone -- interleaved, behind its barrier, past its warm-up floor, on its one
stopwatch -- and never by the lab's own loop.

`timed(cell, params)` is an entry's executor (`bazel/lab.bzl`'s `lab_session`: one entry a timed row, `params` the experiment
and the row's ordinal). It starts the experiment's binary, which its bundle carries beside this file, as a SERVER
(`<name>.sm_90a --serve`, `lab.cuh`'s `Bench::serve`) -- one a worker, shared by every row of the experiment the worker sets up,
so the experiment's buffers are held once -- and reads what it says as it runs its rows once (`--reps 1`): each row's checks
and each timed row's declaration, then `serving`. A row is refused, a member's failure, where the binary reaches no row of
that ordinal, where a check of the row failed, or where no check (nor a stated reason for none) covers it (KERNEL_STANDARDS
section 29). Its `call()` asks the server for one call of the row's launch and returns the milliseconds its events read (the
stopwatch `cuda_events`, taken inside the server, so the pipe is never in a sample); its `reset()`, where the row states one,
asks for the row's reset, untimed. The server ends when its stdin does: when the worker exits.

`fixture(name, **params)` is the lab's CELL (`//measure/lab:fixture`): an experiment draws its own inputs in its binary, so the
cell is the record that says so, its name the one every lab entry's member carries.
"""
from __future__ import annotations

import json
import subprocess
import threading
from dataclasses import dataclass
from pathlib import Path

#: the lab's architecture: an experiment's binary is `<name>.<ARCH>` beside this file (`bazel/lab.bzl`)
ARCH = "sm_90a"
#: the stopwatch every timed row is read by (docs/measurement.md#the-stopwatch)
INSTRUMENT = "cuda_events"
#: the experiments whose rows predate KERNEL_STANDARDS section 29's output checks (`tools/lab.py`'s `_PRE_29`)
PRE_29 = frozenset({"collective_branch", "mma_k8"})


@dataclass(frozen=True)
class Fixture:
    """The lab's cell: no tensors -- the experiment's binary draws its own inputs."""

    name: str
    params: dict


def fixture(name: str, **params) -> Fixture:
    """THE LAB'S CELL'S DATA (its description's `data`): the experiment's own inputs, drawn by its binary."""
    return Fixture(name, params)


class Refused(RuntimeError):
    """A timed row that cannot be an entry: its server stopped, it reaches no such row, or the row's outputs are not checked."""


class Server:
    """One experiment's binary under `--serve`: its declarations read up to `serving`, then one request at a time."""

    def __init__(self, experiment: str, binary: Path):
        self.experiment = experiment
        self.proc = subprocess.Popen([str(binary), "--serve", "--reps", "1"], stdin=subprocess.PIPE,
                                     stdout=subprocess.PIPE, text=True, bufsize=1)
        self.lock = threading.Lock()
        self.device: dict = {}
        self.checks: list[dict] = []
        self.rows: list[dict] = []
        while True:
            item = self._line("set up")
            if item["lab"] == "serving":
                break
            if item["lab"] == "device":
                self.device = item
            elif item["lab"] in ("check", "unchecked"):
                self.checks.append(item)
            elif item["lab"] == "timed":
                self.rows.append(item)
        if item["rows"] != len(self.rows):
            raise Refused(f"{experiment}: its server keeps {item['rows']} timed rows and declared {len(self.rows)}")

    def _line(self, what: str) -> dict:
        """The server's next line of its own (`{"lab": ...}`); a server that ends first is the row's refusal."""
        while True:
            line = self.proc.stdout.readline()
            if not line:
                code = self.proc.wait()
                raise Refused(f"{self.experiment}: its server ended (exit {code}) during {what}: its stderr is the "
                              "worker's")
            if line.startswith('{"lab"'):
                return json.loads(line)

    def ask(self, request: str, expect: str) -> dict:
        with self.lock:
            self.proc.stdin.write(request + "\n")
            self.proc.stdin.flush()
            item = self._line(request)
        if item["lab"] != expect:
            raise Refused(f"{self.experiment}: its server answered {request!r} with {item}")
        return item

    def unverified(self, name: str) -> list[str]:
        """KERNEL_STANDARDS section 29, of one row (`tools/lab.py`'s `unverified`): a covering check that failed, or (past the
        debts) no check nor stated reason covering it -- a row belongs to the variant its name starts with."""
        covering = [c for c in self.checks if name.startswith(c["variant"])]
        bad = [f"{c['variant']}: {c['detail']}" for c in covering if c["lab"] == "check" and not c["ok"]]
        if not covering and self.experiment not in PRE_29:
            bad.append(f"{name}: no output check")
        return bad


#: this worker's servers, an experiment each: every row of one experiment a worker sets up is served by one binary; and
#: the refusal of a server that did not set up, every later row of its experiment's own (its binary is not run again)
_SERVERS: dict[str, Server] = {}
_REFUSED: dict[str, Refused] = {}


def server(experiment: str) -> Server:
    if experiment in _REFUSED:
        raise _REFUSED[experiment]
    if experiment not in _SERVERS:
        try:
            _SERVERS[experiment] = Server(experiment, Path(__file__).with_name(f"{experiment}.{ARCH}"))
        except Refused as why:
            _REFUSED[experiment] = why
            raise
    return _SERVERS[experiment]


def timed(cell, params):
    """A TIMED ROW AS A TIMING ENTRY: row `params["row"]` (its ordinal, the order `Bench::timed` reached it) of
    `params["experiment"]`, served by the experiment's binary; refused where the binary reaches no such row or the row's
    outputs are not verified."""
    from fsla_devtools.timing import Timed

    experiment, k = params["experiment"], int(params["row"])
    s = server(experiment)
    if not 0 <= k < len(s.rows):
        raise Refused(f"{experiment}: its binary reaches {len(s.rows)} timed rows, no row {k}: the BUILD's TIMED_ROWS "
                      "count is not the experiment's")
    row = s.rows[k]
    wrong = s.unverified(row["name"])
    if wrong:
        raise Refused(f"{experiment}: timed row {k}, {row['name']!r}: its outputs are not verified, not timed: "
                      + "; ".join(wrong))

    def call() -> float:
        return float(s.ask(f"call {k}", "ms")["ms"])

    def reset() -> None:
        s.ask(f"reset {k}", "reset")

    built = {"experiment": experiment, "row": k, "name": row["name"], "unit": row["unit"], "per": row["per"],
             "scale": row["scale"], "bytes": row["bytes"], "device": s.device.get("name"), "sms": s.device.get("sms"),
             "cell": getattr(cell, "name", None)}
    return Timed(call=call, built=built, instrument=INSTRUMENT, reset=reset if row["reset"] else None)
