# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""THE PINNED DATA AND THE LAB'S RECORDS: the data repository (fsla-results) at the ONE commit this tree pins
(MODULE.bazel's `environment.data`, the repository `@fsla_data`), where every record a doc cites (`data:records/...`)
and a tool reads lives. The graph hands its root to what reads it as `FSLA_DATA`: the lab's run targets (bazel/defs.bzl's
`lab_run`), and the checks and tiers that read a record (`repos`). A lab record is read through ONE function,
`lab_record`: the newest sample of its question (`lab_semantics`) that the experiment's run target wrote through the
results store (`fsla_devtools.results`) at its own label, `@fsla//measure/lab:<experiment>.run` (the row's record, a device
action's sample directory the store step stores: docs/internals/tools/lab.md#rows).
A lab experiment's TIMED ROWS (a launch's time, `Bench::timed`) are not in its record: they are members of its timing
session, stored at the session's own label, `@fsla//measure/lab:<experiment>.session` (docs/internals/tools/lab.md#timed), and
read through `lab_session`, the session of the record's own commit; `timed_rows` is a record's rows with them.
docs/measurement.md#the-data.
"""
from __future__ import annotations

import json
import os
import statistics
from dataclasses import dataclass
from pathlib import Path

from fsla_devtools.results import Store, key, label_path

#: the handoff that names the pinned data's root (tools/dev_config.py's HANDOFFS)
VARIABLE = "FSLA_DATA"
#: how a doc names a file of the pinned data: `data:records/<label path>/<run>/output.json`
PREFIX = "data:"
#: what a lab record is of: a timed run (a row's `<name>.run`) and the profiler's counters (a row's `<name>.counters`)
KINDS = ("run", "counters")


def root() -> Path:
    """The pinned data's root, as the graph handed it."""
    value = os.environ.get(VARIABLE)
    if not value:
        raise SystemExit(f"{VARIABLE} is unset: run this through its Bazel target, which hands it the pinned data "
                         "(@fsla_data, MODULE.bazel's `environment.data`)")
    return Path(value)


def lab_semantics(experiment: str, arch: str, *, kind: str = "run", blocks: int = 0, variant: str | None = None) -> dict:
    """WHAT A LAB RECORD IS OF, its key: the experiment, the architecture, the kind, the grid it was held to (`--blocks`)
    and a named condition (`variant`); the code it ran is each sample's provenance, so a new run is a new sample of the
    same record."""
    if kind not in KINDS:
        raise ValueError(f"a lab record is of {KINDS}, not {kind!r}")
    return {"experiment": experiment, "arch": arch, "kind": kind, **({"blocks": blocks} if blocks else {}),
            **({"variant": variant} if variant else {})}


@dataclass(frozen=True)
class LabSample:
    """One sample of a lab record: its output (the record body the lab wrote) and its parts (a traced row)."""

    store: Store
    sample: dict

    @property
    def output(self) -> Path:
        return self.store.output(self.sample)

    def body(self) -> dict:
        return json.loads(self.output.read_text())

    def part(self, name: str) -> Path:
        """A part of the sample by its name (`trace/row0.json`), or the directory of several (`trace`)."""
        return self.store.parts(self.sample) / name

    @property
    def cited(self) -> str:
        """The output as a doc cites it: `data:records/<label path>/<run>/output.json`."""
        return f"{PREFIX}records/{label_path(self.store.label).as_posix()}/{self.sample['output']}"


def lab_record(experiment: str, arch: str, *, kind: str = "run", blocks: int = 0, variant: str | None = None,
               data: Path | None = None) -> LabSample:
    """THE NEWEST SAMPLE of `experiment`'s record of `kind` on `arch` (`lab_semantics`: a timed run, or the profiler's
    counters) at its run target's label, in the pinned data or in `data` (a data repository's root: a store's checkout);
    refused by name where none is stored. An unstored sample is a row's build output, read by its directory (`lab --sample`)."""
    semantics = lab_semantics(experiment, arch, kind=kind, blocks=blocks, variant=variant)
    store = Store(f"@fsla//measure/lab:{experiment}.run", (data or root()) / "records")
    ok = [s for s in store.samples(key(semantics)) if s["ok"]]
    if not ok:
        raise SystemExit(f"no lab record of {json.dumps(semantics, sort_keys=True)} at {store.label} -- the "
                         f"experiment has not been run and stored (`bazel build //measure/lab:{experiment}.store`)")
    return LabSample(store, ok[0])


def cited_record(citation: str) -> dict:
    """The body of the sample a doc cites, `data:records/<label path>/<run>/output.json`, in the pinned data; refused by name where
    the data holds none."""
    path = root() / "records" / citation.removeprefix(PREFIX).removeprefix("records/")
    if not path.is_file():
        raise SystemExit(f"the pinned data holds no record {citation}")
    return json.loads(path.read_text())


def _commits(sample: dict) -> set[str]:
    """The commits a stored timing ran: every bundle's stamp in its provenance."""
    return {stamp.get("git_sha") for stamp in sample.get("provenance", {}).get("checkouts", {}).values()}


def _figure(built: dict, ms: float) -> float:
    """A timed row's figure from a call's milliseconds (`lab.cuh`'s `Timing`): its bytes over the time in GB/s where it moves
    bytes, else the time times its scale over its divisor."""
    if built["bytes"]:
        return built["bytes"] / (ms * 1e6)
    return ms * built["scale"] / built["per"]


@dataclass(frozen=True)
class LabSession:
    """One stored sample of a lab experiment's timing session: its output (`session.json`, fsla-devtools' session program's)."""

    store: Store
    sample: dict

    def body(self) -> dict:
        return json.loads(self.store.output(self.sample).read_text())

    @property
    def run(self) -> str:
        return self.sample["run"]

    @property
    def cited(self) -> str:
        return f"{PREFIX}records/{label_path(self.store.label).as_posix()}/{self.sample['output']}"

    def rows(self) -> dict[str, dict]:
        """Each timed row its members timed, by name: its unit; the median, least, most and quartiles of its figure over the
        session's samples (every round's every rep); the median milliseconds of a call; and the samples' count. A member that
        did not set up or failed a call is no row."""
        body = self.body()
        out = {}
        for member in body["members"]:
            if member.get("status") != "ok":
                continue
            built = member["built"]
            ms = [x["ms"] for x in body["samples"] if x["member"] == member["id"]]
            if not ms:
                continue
            figures = sorted(_figure(built, m) for m in ms)
            n = len(figures)
            out[built["name"]] = {"name": built["name"], "unit": built["unit"], "median": statistics.median(figures),
                                  "min": figures[0], "max": figures[-1], "q1": figures[int(0.25 * n)],
                                  "q3": figures[int(0.75 * n)], "ms": statistics.median(ms), "samples": n,
                                  "sms": built.get("sms")}
        return out


def lab_session(experiment: str, *, commit: str | None = None, data: Path | None = None) -> LabSession:
    """THE NEWEST STORED SESSION of `experiment`'s timed rows at its label (`@fsla//measure/lab:<experiment>.session`), of the
    commit `commit` where given (a record's own: its timed rows ran by the same code), in the pinned data or in `data`;
    refused by name where none is stored."""
    store = Store(f"@fsla//measure/lab:{experiment}.session", (data or root()) / "records")
    ok = [s for s in store.samples() if s["ok"] and (commit is None or commit in _commits(s))]
    if not ok:
        raise SystemExit(f"no timing session of {experiment}'s timed rows" + (f" at commit {commit[:12]}" if commit else "")
                         + f" at {store.label} -- its timed rows have not been timed and stored (`bazel build "
                         f"//measure/lab:{experiment}.session`)")
    return LabSession(store, ok[0])


def timed_rows(record: LabSample, data: Path | None = None) -> tuple[dict[str, dict], LabSession | None]:
    """A RECORD'S ROWS WITH ITS TIMED ROWS: its results by name, and -- where the record declares timed rows (its `timed`) --
    each timed row's figure from the session of the record's own commit (`lab_session`), and that session. A record the lab
    wrote before its timed rows were the session's holds every row in its results, and no session; so does one held to a grid
    (`blocks`) other than the session's, which times the experiment's own."""
    body = record.body()
    rows = {r["name"]: r for r in body["results"]}
    if not body.get("timed"):
        return rows, None
    session = lab_session(body["experiment"], commit=body["git"]["sha"], data=data)
    timed = session.rows()
    #: a session times the experiment's own grid: a record held to another (`blocks`) has no timed rows of its grid
    if body.get("blocks") and any(r["sms"] != body["blocks"] for r in timed.values()):
        return rows, None
    missing = [t["name"] for t in body["timed"] if t["name"] not in timed]
    if missing:
        raise SystemExit(f"the timing session {session.cited} timed no row {missing[0]!r} of {record.cited}: a member that did not "
                         "set up is that row's refusal, in the session's members")
    return rows | {t["name"]: timed[t["name"]] for t in body["timed"]}, session
