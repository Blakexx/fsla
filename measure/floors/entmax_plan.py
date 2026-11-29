# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""THE ENTMAX FAMILY'S LAUNCHES ON A CELL, the four solve kernels' work functions' common part (csrc/fsla/src/entmax/factor.cu;
docs/internals/entmax/factor.md): a layer cell's routing to the launches the production solve issues
(fsla/routing/entmax/production.py), the arm each takes (common/plan/entmax_launch.h), its grid, and the bytes a launch moves.

THE FORWARD'S PLAN is `_ProductionLevelsFn.forward`'s: for each level in order, the write side's solve (its second output the
first tied read head's rows) and each untied read head's, grouped into launches by `_Plan.add`'s key `(kind, alpha,
_width_class(width), heads, *(id(t) for t in operands))` -- the write side's operands are one set and each read head's another
-- in first-appearance order, at most `MAX_LEVELS` levels a launch. THE BACKWARD is one launch a level-side
(`_launch_factor_backward_into_logits`, `_one(width)`): the write side's (its second cotangent the tied head's) and each untied
read head's. A launch's grid is `((T + 31) / 32, B * H, levels)` CTAs of `BLOCK_THREADS` (`launch_factor_forward_at`), a CTA the
32 tokens of one support word (`WORD_TOKENS`).

THE BYTES are each plane's elements at its dtype (bf16 logits, route values and cotangents; int32 support words), priced at
whole 32-byte sectors: a cell whose level spans or plane rows are not whole sectors is refused, not priced at a guess. A
launch's planes are read and written once each, so its bytes are HBM's -- with the L2-RESIDENCY RISK each work function's doc
states: a launch's planes may fit the card's 50 MB L2, so a run's outputs may stay in L2 past the launch (the profiled
`dram__bytes_write.sum` under the declared) and a timed loop may find its inputs there (the grid's span under the floor). The
profiled and stamped runs owed say which; a cell whose planes exceed the L2 has no such risk."""
from __future__ import annotations

import re
from dataclasses import dataclass

#: FROZEN by the support word (entmax.cuh `WORD_TOKENS`): a CTA's tokens
WORD_TOKENS = 32
#: a CTA's warps and a warp's lanes (entmax.cuh `BLOCK_WARPS`, `WARP_SIZE`)
BLOCK_WARPS = 4
WARP = 32
#: the levels one launch's table holds (common/plan/entmax_launch.h `kEntmaxMaxLevels`)
MAX_LEVELS = 16
#: the widest width class (`kEntmaxMaxWidth`) and a logical warp's lanes at most (`kEntmaxWarpLanes`)
MAX_WIDTH = 256
WARP_LANES = 32
#: the bytes of a bf16 element and of a support word, and of a sector
BF16 = 2
SUPPORT_WORD = 4
SECTOR = 32
#: a shared-memory wavefront, the bytes warpline's counter prices an instruction at
WAVEFRONT = 128

_ENTMAX = re.compile(r"^entmax(\d+(?:\.\d+)?)$")


def activation(name: str) -> tuple[str, float]:
    """A layer cell's routing entry as `(kind, alpha)`: `("softmax", 0)`, `("entmax", alpha)` or `("tied", 0)`."""
    if name in ("softmax", "tied"):
        return name, 0.0
    found = _ENTMAX.match(name)
    if not found:
        raise ValueError(f"entmax: the routing entry {name!r} is no activation of the production solve (softmax, entmax<alpha>, "
                         "tied): the solve's launches are a layer cell's")
    return "entmax", float(found.group(1))


def width_class(width: int) -> int:
    """The padded width a level's arm is chosen by (`entmax_padded_width`): the next power of two from 2."""
    if not 2 <= width <= MAX_WIDTH:
        raise ValueError(f"entmax: a level of width {width} is outside the solve's 2 to {MAX_WIDTH}")
    klass = 2
    while klass < width:
        klass <<= 1
    return klass


def arm_of(width: int) -> tuple[int, int]:
    """`(lw, ipt)`, the lane width and the items a thread of a width's class (`entmax_reach`: `min(class, 32)`, `class / lane`)."""
    klass = width_class(width)
    lane = min(klass, WARP_LANES)
    return lane, klass // lane


def trips(lw: int) -> int:
    """A logical warp's trips over its CTA's tokens (`ITERS`): the word's tokens over the CTA's logical warps."""
    per_block = BLOCK_WARPS * WARP // lw
    return -(-WORD_TOKENS // per_block)


@dataclass(frozen=True)
class Launch:
    """One launch: its kernel's kind (`entmax`, `softmax`), alpha, its levels' widths and logit columns, whether it writes (or,
    in the backward, reads) a second plane, its side (`write`, or a read head's index) and its streams."""
    kind: str
    alpha: float
    widths: tuple[int, ...]
    columns: tuple[int, ...]
    second: bool
    side: object
    streams: int


def _layout(cell: dict) -> tuple[list[int], list, list[list], list[int], list[int], int]:
    """The cell's widths, write activations, read heads' entries (a read tuple a head of the group), the side's level offsets,
    each untied read entry's logit column (`RouterLayout._read_starts`, None where tied) and the logits' row width."""
    routing = cell["routing"]
    widths = [int(w) for w in routing["topology"]]
    write = [activation(a) for a in routing["write"]]
    declared = [[activation(a) for a in head] for head in routing["read"]]
    group = int(cell["group"])
    if len(declared) == group:
        heads = declared
    elif len(declared) == 1:
        heads = declared * group
    else:
        raise ValueError(f"entmax: {len(declared)} read tuples at a group of {group}: one a read head, or one for every head")
    if any(kind == "tied" for kind, _ in write) or any(len(head) != len(widths) for head in heads):
        raise ValueError(f"entmax: the routing {routing} is not a layer's (a write activation a level, a read entry a level a head)")
    offsets = [0]
    for w in widths:
        offsets.append(offsets[-1] + w)
    column, starts = offsets[-1], []
    for head in heads:
        row = []
        for level, (kind, _) in enumerate(head):
            row.append(None if kind == "tied" else column)
            column += 0 if kind == "tied" else widths[level]
        starts.append(row)
    return widths, write, heads, offsets, starts, column


def _whole_sectors(cell: dict) -> None:
    """Refuse a cell whose logit, value or support spans are not whole sectors (every span's start and length, and every
    plane's row)."""
    widths, write, heads, offsets, starts, packed = _layout(cell)
    spans = [(o * BF16, w * BF16) for o, w in zip(offsets, widths)] + [(packed * BF16, 0), (offsets[-1] * BF16, 0)]
    spans += [(s * BF16, widths[level] * BF16) for row in starts for level, s in enumerate(row) if s is not None]
    #: each side's support plane: the levels whose write activation (or some untied read entry) makes exact zeros
    for zeros in ([kind == "entmax" for kind, _ in write],
                  [any(head[level][0] == "entmax" for head in heads) for level in range(len(widths))]):
        support = [w for w, z in zip(widths, zeros) if z]
        spans += [(sum(support[:i]) * SUPPORT_WORD, w * SUPPORT_WORD) for i, w in enumerate(support)]
    bad = [span for span in spans if span[0] % SECTOR or span[1] % SECTOR]
    if bad:
        raise ValueError(f"entmax: the cell's planes hold spans that are not whole {SECTOR}-byte sectors (byte offset, length) "
                         f"{bad[:3]}: its bytes are priced at whole sectors alone")


def streams_of(cell: dict) -> int:
    """A launch's streams: the batch times the write heads (`launch_factor_forward_at`'s `n_streams`, the logits' streams)."""
    return int(cell["B"]) * int(cell["H"])


def forward_launches(cell: dict) -> list[Launch]:
    """The forward's launches on `cell`, in issue order (`_Plan.issue`)."""
    _whole_sectors(cell)
    widths, write, heads, offsets, starts, _ = _layout(cell)
    streams = streams_of(cell)
    issued, open_ = [], {}

    def solve(act, side, second, width, column):
        kind, alpha = act
        key = (kind, alpha, width_class(width), side, second)
        launch = open_.get(key)
        if launch is None or len(launch["widths"]) == MAX_LEVELS:
            launch = {"kind": kind, "alpha": alpha, "widths": [], "columns": [], "second": second, "side": side}
            open_[key] = launch
            issued.append(launch)
        launch["widths"].append(width)
        launch["columns"].append(column)

    for level, width in enumerate(widths):
        tied = [g for g, head in enumerate(heads) if head[level][0] == "tied"]
        solve(write[level], "write", bool(tied), width, offsets[level])
        for g, head in enumerate(heads):
            if head[level][0] != "tied":
                solve(head[level], g, False, width, starts[g][level])
    return [Launch(l["kind"], l["alpha"], tuple(l["widths"]), tuple(l["columns"]), l["second"], l["side"], streams) for l in issued]


def backward_launches(cell: dict) -> list[Launch]:
    """The backward's launches on `cell`: one a level-side, the write side's first at each level."""
    _whole_sectors(cell)
    widths, write, heads, offsets, starts, _ = _layout(cell)
    streams = streams_of(cell)
    out = []
    for level, width in enumerate(widths):
        tied = [g for g, head in enumerate(heads) if head[level][0] == "tied"]
        if len(tied) > 1:
            raise ValueError(f"entmax: level {level} is tied by {len(tied)} read heads, whose gradient is not built (production.py)")
        out.append(Launch(write[level][0], write[level][1], (width,), (offsets[level],), bool(tied), "write", streams))
        for g, head in enumerate(heads):
            if head[level][0] != "tied":
                out.append(Launch(head[level][0], head[level][1], (width,), (starts[g][level],), False, g, streams))
    return out


def the_launch(launches: list[Launch], kind: str, name: str) -> Launch:
    """THE launch a kernel's work is: the cell's launches of `kind`, which must agree in every priced fact (alpha, widths,
    second plane), so that any one of them is the run's; refused where the cell issues none or two that differ."""
    mine = [l for l in launches if l.kind == kind]
    if not mine:
        raise ValueError(f"{name}: the cell's plan issues no {kind} launch")
    shapes = {(l.alpha, l.widths, l.second) for l in mine}
    if len(shapes) > 1:
        raise ValueError(f"{name}: the cell's {kind} launches differ ({sorted(shapes)}): the work is one launch's, so a cell "
                         "whose launches of the kernel differ is not priced")
    return mine[0]


def ctas(launch: Launch, tokens: int) -> int:
    """A launch's CTAs: a support word a stream a level."""
    return -(-tokens // WORD_TOKENS) * launch.streams * len(launch.widths)


def whole_words(tokens: int, name: str) -> int:
    """The call's support words, refused where the last is partial: the counted paths are those of a CTA whose every trip holds
    a token."""
    if tokens % WORD_TOKENS:
        raise ValueError(f"{name}: {tokens} tokens end inside a support word: the issue counts are a whole word's trips")
    return tokens // WORD_TOKENS


def scaled(counts: dict[str, int], times: int) -> dict[str, int]:
    """Warp instructions by class, `times` over."""
    return {k: v * times for k, v in counts.items()}


def summed(*parts: dict[str, int]) -> dict[str, int]:
    """Warp instructions by class, summed."""
    out: dict[str, int] = {}
    for part in parts:
        for k, v in part.items():
            out[k] = out.get(k, 0) + v
    return {k: v for k, v in sorted(out.items()) if v}
