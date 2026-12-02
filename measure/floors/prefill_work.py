# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""The composed prefill's work function (fsla/ops/prefill.py; docs/specs/kernels/intra.md#own-kernel, work-function.md):
a carry cell's facts to the work of the call's launches: THE CARRY AND THE INTRA, which run together, composed with
warpline's composers (`warpline.compose`) as one launch of two CTA CLASSES in their launch order, each class's work one
CTA's (:func:`work`); then THE READOUT, its own launch after both (:func:`launches`).

THE CALL'S LAUNCHES are the planning launch, the carry dependent on it, the intra dependent on the carry, every carry
CTA letting the intra launch at its entry, and the readout after both: the intra's CTAs start once the carry's have, on
the SMs the carry leaves. warpline's list scheduler places a classed launch's CTAs in their classes' order, each on the
slot that frees first, one CTA an SM for both (`ctas_per_sm` 1: each takes the SM's shared memory): the carry's CTAs
first, then the intra's on the SMs the carry leaves and on each SM a carry CTA frees -- the dependent launch's own order.
The planning launch runs before both (the carry waits on its grid) and the readout after both (it reads their planes
whole): each floor is its own (carry_plan_work.py, readout_work.py), and the call's is the three summed.

A CLASS'S WORK is its launch's work function's (carry_work.py, intra_work.py; the carry's stateless form, the call being
stateless), each amount over the class's CTAs: the
busiest SM's streams are each class's CTA's at its placement, and HBM and the L2 stay launch-wide (each class's times
its count, the launch's totals). A class's CTAs are its kernel's CTAs on the average: the carry's are even (every box
runs every window), the intra's pairs run their windows' diagonals (the longest first), so its class prices the mean
pair, a lower floor than its longest pairs'.

The work names no kernel: no one launch's run manifest is its measure, the call's span over its launches is (its gate
owed)."""
from __future__ import annotations

import carry_work
import intra_work
import readout_work

#: FIXED by the kernels' launch bounds (`__launch_bounds__(..., 1)`, each CTA the SM's shared memory): one CTA an SM of either
CTAS_PER_SM = 1
#: the classes, in launch order
CARRY, INTRA = "carry", "intra"


def _share(work: dict, n: int) -> dict:
    """A launch's phase `work` (`warpline-work/1`'s) over `n` CTAs: each amount (a direction's bytes, an issue class's
    instructions, an L2 pattern's, a cost's bytes, a step's count) divided, what names a quantity (a footprint, a
    pattern, an op, a shape, a situation) kept."""
    out: dict = {}
    for kind, value in work.items():
        if isinstance(value, dict):
            out[kind] = {k: v / n for k, v in value.items()}
        else:
            out[kind] = [{k: (v / n if k in ("bytes", "count") else v) for k, v in item.items()} for item in value]
    return out


def _class(name: str, launch: dict, count: int):
    """The class `name` of `count` CTAs from a launch's `warpline-work/1` work: its phases one CTA's share, in their
    order, with the launch's overlap sets and its serial phases' reasons."""
    from warpline.compose import Composition, klass, piece

    pieces = tuple(piece(p["role"], p["phase"], _share(p["work"], count)) for p in launch["phases"])
    parts = Composition(pieces, tuple(tuple(o) for o in launch.get("overlap", [])), dict(launch.get("serial", {})))
    return klass(name, count, parts, about=launch.get("about"))


def ctas(cell: dict) -> tuple[int, int]:
    """`(carry, intra)`: each launch's CTAs on `cell` -- the carve's boxes over the call's heads (carry_work.py's
    `carve`), and the intra's pairs of every window over its streams (intra_work.py's `pairs`)."""
    carried = carry_work.carve(carry_work.call_of(cell))["call"]["ctas"]
    call = intra_work.call_of(cell)
    return int(carried), call["B"] * call["H_w"] * len(intra_work.pairs(call))


def work(descriptor: dict, cell: dict) -> dict:
    """The carry and the intra on `cell` (a central cell's facts) as one classed launch, `warpline-work/1`: the carry's
    CTAs, then the intra's, one CTA an SM. The descriptor (the call's, `{}` where none is given) names nothing the cell
    does not."""
    from warpline.compose import work as composed

    carried, intra = ctas(cell)
    #: the prefill as the op runs it, stateless (measure/subjects.py's `prefill_op`): its carry the stateless form
    carry_launch = carry_work.work(descriptor, {**cell, "state": "none"})
    intra_launch = intra_work.work(descriptor, cell)
    return composed(_class(CARRY, carry_launch, carried), _class(INTRA, intra_launch, intra), ctas_per_sm=CTAS_PER_SM,
                    about=f"the prefill's carry ({carried} CTAs) and its intra ({intra} CTAs) dependent on it, one CTA an SM "
                          "(measure/floors/prefill_work.py)")


def launches(descriptor: dict, cell: dict) -> tuple[dict, dict]:
    """THE CALL'S LAUNCHES AFTER ITS PLANNING LAUNCH, in their order, each a `warpline-work/1`: the carry and the intra as
    one classed launch (:func:`work`), then the readout (readout_work.py), which starts once both are done -- their floors
    summed with the planning launch's are the call's."""
    return work(descriptor, cell), readout_work.work(descriptor, cell)
