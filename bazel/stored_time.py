#!/usr/bin/env python3
# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""A KERNEL'S STORED TIME (bazel/floor.bzl's `stored_time`, docs/guides/floors.md#a-kernels-measurements): the newest sample of
a kernel's `:time` record in the pinned data (fsla-results at MODULE.bazel's `environment.data`, the files of the record's
label handed in), and in it the time of the member the kernel's session timed and the clock it ran at, written as JSON for
the floor gate. No device: the gate reads what the store holds and never reruns the GPU.

    stored_time.py --record @fsla//csrc/fsla/src/<kernel>:time --files F --out OUT

The sample's output is the session's record (`fsla_devtools.timing.session`'s `session.json`): its one member's median over
every timed call, in nanoseconds, and its clock, the mean of its reader's readings before and after, in GHz. A record with
no sample, a session of other than one member, a failed member or a clock the session did not read is refused by name.
"""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path


def records_root(files: list[Path]) -> Path | None:
    """The pinned data's records directory the handed files lie under (`.../records/<label path>/...`), None for no file."""
    for f in files:
        if "records" in f.parts:
            return Path(*f.parts[:f.parts.index("records") + 1])
    return None


def time_of(session: dict, record: str) -> dict:
    """`{"ns", "clock_ghz", "run", "member"}` of a stored session: its one member's median GPU time (the stopwatch's device
    time of its kernels) and the clock it ran at."""
    members = session.get("members", [])
    if len(members) != 1:
        raise SystemExit(f"stored time: {record}'s session timed {len(members)} members; a kernel's :time times one")
    member = members[0]
    if member.get("status") != "ok":
        raise SystemExit(f"stored time: {record}'s member {member.get('owner')} failed: {member.get('error')}")
    #: a session from before the one stopwatch holds one time a call, its replayed launch's: the device's own, its GPU time;
    #: a session that traced nothing (`trace = []`) has none, and is no kernel's :time
    mine = [s for s in session.get("samples", []) if s["member"] == member["id"]]
    if any("gpu_ms" in s and s["gpu_ms"] is None for s in mine):
        raise SystemExit(f"stored time: {record}'s session traced nothing (`trace = []`): it holds no GPU time for a floor")
    ms = [s.get("gpu_ms", s["ms"]) for s in mine]
    clock = session.get("clock") or {}
    if not ms or not clock.get("before") or not clock.get("after"):
        raise SystemExit(f"stored time: {record}'s session holds no samples or read no clock")
    return {"ns": statistics.median(ms) * 1e6, "clock_ghz": (clock["before"] + clock["after"]) / 2,
            "run": session.get("run"), "member": member.get("owner")}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--record", required=True, help="the record's label: the kernel's `:time`, `@fsla//<package>:time`")
    ap.add_argument("--files", required=True, type=Path,
                    help="a file listing the record's files in the pinned data, one a line")
    ap.add_argument("--out", required=True, type=Path, help="where the time is written, JSON")
    a = ap.parse_args()
    from fsla_devtools.results import Store

    root = records_root([Path(line) for line in a.files.read_text().splitlines() if line])
    store = Store(a.record, root) if root is not None else None
    held = [s for s in store.samples() if s["ok"]] if store is not None else []
    if not held:
        raise SystemExit(f"stored time: the pinned data holds no sample of {a.record} -- `bazel build "
                         f"{a.record.removeprefix('@fsla')}.store` on a card, then the data pin moves to the commit "
                         "that holds it")
    newest = held[0]
    got = time_of(json.loads(store.output(newest).read_text()), a.record)
    a.out.write_text(json.dumps(got, indent=1) + "\n")
    print(f"stored time: {a.record} sample {newest['run']}: {got['ns']:.1f} ns at {got['clock_ghz']:.3f} GHz")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
