# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""Decode's step's work function (fsla.decode_step; docs/internals/decode/decode_floor.md): a cell's facts to the step's
bytes by side, as decode_ring's counters measured each unit's (data:records/fsla/measure/lab/decode_ring.run/20261128T101237Z-308146-858cf01b/output.json, its measured section) by the
PIECES ring at d_v 64 on the split page (3,168 bytes), at the L2 FETCH GRAIN the cell states (`l2_fetch_grain`, the
fact decode's descriptor reads from the grain in force, fsla.l2_fetch_grain; the device's own 64 bytes where the cell
states none): the device's 64-byte grain, or 32 bytes, the caller's opt-in (fsla.set_l2_fetch_grain). A STREAM is one
write head of one sequence (`B x H`).

The side a leaf falls on follows the state's level order (docs/internals/state.md#level-order) at the alternating routing:
the write side sparse on level A with `k_w` live digits, every read head sparse on level B with `k_r`, each dense on the
other level. A is dense for the `G` read heads and B for the write side alone, the fewest outermost and a tie kept in the
declared order: B is innermost at G = 1 (the written leaves fill whole atoms, the read-only leaves are scattered) and A
past it (the written leaves are scattered, the read leaves fill whole atoms). The read heads are taken to agree (the read
union `k_r` digits; where they disagree it grows to at most `G k_r`, which this function does not price)."""
from __future__ import annotations

import re

#: an atom: the page's 16 leaves along the innermost level
ATOM_LEAVES = 16
#: the device's own L2 fetch grain, in bytes: a cell that states no grain runs at it
DEVICE_GRAIN = 64
#: the measured bytes a unit at each grain, by side (data:records/fsla/measure/lab/decode_ring.run/20261128T101237Z-308146-858cf01b/output.json): a whole atom written (read, written), a
#: scattered leaf written (read, written), a whole atom read, a scattered leaf read; a whole atom's sectors are whole
#: at either grain
PRICES = {64: {"atom_written": (3168, 3168), "leaf_written": (427, 249), "atom_read": 2208, "leaf_read": 272},
          32: {"atom_written": (3168, 3168), "leaf_written": (316, 249), "atom_read": 2208, "leaf_read": 192}}
#: the d_v those bytes are measured at (the split page)
MEASURED_DV = 64

_DIGITS = re.compile(r"^k(\d+)$")


def _digits(level: str, what: str) -> int:
    found = _DIGITS.match(level)
    if not found:
        raise ValueError(f"decode_step: the {what} level is {level!r}: the step's bytes are priced at a routing of fixed live "
                         "digits (`k<N>`); an entmax routing's live digits are its data's, not the cell's")
    return int(found.group(1))


def counts(cell: dict) -> dict[str, int]:
    """The step's units a stream on `cell`: whole atoms and scattered leaves, written and read only."""
    routing = cell["routing"]
    if cell["dv"] != MEASURED_DV:
        raise ValueError(f"decode_step: d_v {cell['dv']}: the units' bytes are measured at d_v {MEASURED_DV} alone")
    topology = tuple(routing["topology"])
    write = tuple(routing["write"])
    reads = [tuple(r) for r in routing["read"]]
    k_w = _digits(write[0], "write side's sparse")
    if len(topology) != 2 or write[1] != "dense" or len(set(reads)) != 1 or reads[0][0] != "dense":
        raise ValueError(f"decode_step: {routing}: the step is priced at the alternating routing on two levels (the write "
                         "side sparse on A, every read head alike, sparse on B)")
    n_a, n_b = topology
    if n_a % ATOM_LEAVES or n_b % ATOM_LEAVES:
        raise ValueError(f"decode_step: the topology {topology}: a level of whole atoms is a multiple of {ATOM_LEAVES}")
    k_r = _digits(reads[0][1], "read heads' sparse")
    if cell["group"] == 1:
        return {"atoms_written": k_w * n_b // ATOM_LEAVES, "leaves_written": 0,
                "atoms_read": 0, "leaves_read": (n_a - k_w) * k_r}
    return {"atoms_written": 0, "leaves_written": k_w * n_b, "atoms_read": k_r * n_a // ATOM_LEAVES, "leaves_read": 0}


def prices(cell: dict) -> dict:
    """The units' measured bytes at the cell's L2 fetch grain; a grain no record measured is refused."""
    grain = cell.get("l2_fetch_grain", DEVICE_GRAIN)
    if grain not in PRICES:
        raise ValueError(f"decode_step: the L2 fetch grain {grain} bytes: the units' bytes are measured at {sorted(PRICES)} "
                         "bytes alone (data:records/fsla/measure/lab/decode_ring.run/20261128T101237Z-308146-858cf01b/output.json)")
    return PRICES[grain]


def work(cell: dict) -> dict:
    """The step's work on `cell` (a central cell's facts): `warpline-work/1`, a phase a side and grain the cell's routing
    touches (a grain it touches none of is no phase of the step on that cell), its amounts computed at the cell's L2
    fetch grain."""
    streams = cell["B"] * cell["H"]
    n = counts(cell)
    price = prices(cell)
    phases = [("phase.write_atoms", n["atoms_written"], dict(zip(("read", "write"), price["atom_written"]))),
              ("phase.write_leaves", n["leaves_written"], dict(zip(("read", "write"), price["leaf_written"]))),
              ("phase.read_atoms", n["atoms_read"], {"read": price["atom_read"]}),
              ("phase.read_leaves", n["leaves_read"], {"read": price["leaf_read"]})]
    return {"format": "warpline-work/1", "kernel": "decode_step_kernel<",
            "about": "decode's step at d_v 64 on the split page, by side, at the cell's L2 fetch grain "
                     "(measure/floors/decode_step_work.py)",
            "phases": [{"role": "walker", "phase": phase, "work": {"hbm": {side: streams * units * b for side, b in unit.items()}}}
                       for phase, units, unit in phases if units],
            "overlap": [], "serial": {}}
