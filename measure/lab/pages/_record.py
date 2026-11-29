# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""The page generators' one lookup: a record's newest sample in the pinned data (measure/data.py's `lab_record`, on the lab's
architecture), and its rows by name -- its timed rows the timing session's of the record's own commit (`timed_rows`) -- a row a
page names and the record lacks is refused by name."""

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from measure.data import LabSample, LabSession, lab_record, timed_rows  # noqa: E402 -- the path insert above must precede it

#: the architecture every page's records are of
ARCH = "sm_90a"


def read(data: pathlib.Path, experiment: str, blocks: int = 0, variant: str | None = None, kind: str = "run") -> LabSample:
    """The newest sample of `experiment`'s record of `kind` (a timed run, or the profiler's counters) in the pinned data
    `data` (the grid `blocks`, the condition `variant`), refused by name where none is stored."""
    return lab_record(experiment, ARCH, kind=kind, blocks=blocks, variant=variant, data=data)


def with_timed(data: pathlib.Path, sample: LabSample) -> tuple[dict[str, dict], LabSession | None]:
    """A record's rows by name, its timed rows the session's of its commit (measure/data.py's `timed_rows`), and that session."""
    return timed_rows(sample, data)


def timed_line(session: LabSession | None) -> str:
    """How a page words where its timed rows were timed: the session's run and shape, or nothing for a record that holds them."""
    if session is None:
        return ""
    s = session.body()
    return (f"; its timed rows the timing session's, run {session.run}: {s['rounds']} rounds of {s['reps']} reps interleaved, "
            f"past {s['warmup']} warm-up calls, by `{s['instrument']}` (`{session.cited}`)")


#: A LONG CALL'S two rows (`carry_window`'s and `carry_token`'s): its span in SM cycles (the kernel's own clocks) and its time, a timed row (the timing session's)
SPAN = ": the long call's span"
LONG = ": the long call, launch to finish, scaled to 65,536 tokens"
#: the card's clock as the page reads it of a long call: its span's cycles over its call's time
CLOCK = ": the card's clock, the long call's span over its time"


def long_call_clocks(every: dict[str, dict]) -> dict[str, float]:
    """THE CARD'S CLOCK of each long call, GHz: its span's median cycles over its timed row's median milliseconds."""
    return {name[: -len(LONG)] + CLOCK: every[name[: -len(LONG)] + SPAN]["median"] / (r["ms"] * 1e6)
            for name, r in every.items() if name.endswith(LONG) and "ms" in r}


class Record(dict):
    def __missing__(self, name):
        raise SystemExit(
            f"lab page: the record holds no row {name!r} -- the page names a row of the experiment that has not been "
            "run and recorded"
        )


#: two rows within this share of each other (of the lesser) are said to be the same
SAME = 0.02


def against(a: float, b: float) -> str:
    """How `a` stands to `b`: `the same as` within `SAME` of the lesser, else `below` or `above`."""
    if abs(a - b) <= SAME * min(a, b):
        return "the same as"
    return "below" if a < b else "above"


def card(device: str, instance: str) -> str:
    """A record's card line: its device and the rented box's label (`nb...` Nebius, `hs...` Hyperstack, digits vast.ai)."""
    if instance.startswith("hs"):
        return f"{device}, Hyperstack spot VM {instance[2:]}"
    if instance.startswith("nb"):
        return f"{device}, Nebius preemptible VM {instance[2:]}"
    return f"{device}, vast.ai instance {instance}"
