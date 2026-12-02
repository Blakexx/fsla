# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""THE CARRY CTA'S SLOT AND BARRIER PROTOCOL, stepped on the CPU (csrc/fsla/src/carry/, docs/specs/kernels/carry.md): every
wait of every role completes and every barrier is balanced at exit, on every plan the carve can hand the CTA.

THE MODEL is the kernel's control flow transcribed, a role a generator: the two fold warpgroups (`fold_blocks`), the readout
warpgroup (`read_windows`) and the supply's four warps (`supply_role`, `supply_ring`), each yielding the one thing that can
block or hand over -- an mbarrier's wait or arrival, a named barrier's sync or arrival. A scheduler steps whichever role can
move, in a seeded random order, until every role returns (the CTA exits) or none can move (the CTA HANGS: the model names each
role's stuck wait). Beside the waits it checks what a hang hides or follows from:

* a slot's word is the one its consumer expects: the supply tags each slot with its (tile, window), and a consumer reading
  another window's slot, a tile out of its ring's order, or a tile with no live token (one is never visited:
  docs/specs/kernels/carry-execution-tile.md) is a desynchronized ring, reported as one; a window's slots end in the one
  its word ends;
* a parity wait completes on the phase it means: an mbarrier's wait on parity `p` passes on any odd number of phases past it,
so a
  wait that passes with the barrier two phases ahead is an alias, reported as one;
* at exit every mbarrier is between phases and every named barrier has no arrivals left over (an arrival no sync meets);
* the fold warpgroups' blocks cover the box, every leaf held by one block of one fold (the image the readout reads is the
box's, each row
  written once).

THE PLANS are every plan the carve can return for a depth-2 call at a 64-channel share: the box the call's leaves up to the
leaf budget (512, `carry_box_leaves`), its storage-innermost level at least 16 digits or whole; the folds' half
(`carry_fold_box`); a fold tile within it of at least 64 leaves or the whole half (`kCarryFoldFreeBits`) and at most the fold
cap; a read tile within the box of at least 16 leaves (`kCarryReadFreeBits`) -- every shape, a superset of the search's picks
-- and the listing's counts a (tile, window, head): every tile empty, every tile full, a slot's edges (63, 64, 65, 128) and
seeded draws.

The constants the protocol stands on (the arrivals a full barrier counts, a warpgroup's threads, the named barriers'
ids) are read from
the kernel's headers, so a change there is a change here. The rings' depth is what the card's budget leaves
(`Layout::kSlots`, two at the
design on Hopper): the protocol is stepped at two and at three.

Symbols: ``fill`` a ring's count of slots filled, ``W`` windows, ``G`` read heads a write head, ``box`` a CTA's leaves as log2
a level.
"""
from __future__ import annotations

import itertools
import random
import re
from dataclasses import dataclass, field
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
CARRY = ROOT / "csrc" / "fsla" / "src" / "carry"


def _constant(header: str, name: str) -> int:
    """`name`'s value in `header` (`constexpr int ... name = <int>`)."""
    text = (CARRY / header).read_text()
    found = re.search(rf"\b{name}\s*=\s*(\d+)", text)
    assert found, f"{name} in {header}"
    return int(found.group(1))


#: the kernel's protocol constants
#: the rings' depths the protocol is stepped at: the design's on Hopper, and one deeper
DEPTHS = (2, 3)
GROUP = _constant("carry_entry.cuh", "kGroup")
FULL_ARRIVALS = 2 * 32
assert re.search(r"kFullArrivals\s*=\s*2\s*\*\s*32", (CARRY / "carry_entry.cuh").read_text()), (
    "a full barrier counts its warp's lanes twice"
)
SLOT_TOKENS = _constant("carry_form.cuh", "kSlotTokens")
FOLDS = _constant("carry_form.cuh", "kFolds")
READ_ROLE = _constant("carry_form.cuh", "kReadRole")
IMAGE_READY = _constant("carry_form.cuh", "kImageReadyId")
IMAGE_READ = _constant("carry_form.cuh", "kImageReadId")
FOLD_PLACES = _constant("carry_form.cuh", "kFoldPlacesId")
IMAGE_THREADS = (FOLDS + 1) * GROUP
#: a fold warpgroup's blocks of the box (its accumulators), a block a step's 64 rows
STEP_M = 64
FOLD_BLOCKS = 128 // (STEP_M * 64 // GROUP)
LEAF_BUDGET = 2 * 128 * 128 // 64
#: the fold tile's cap: the fold's compiled forms' largest (`plan::kCarryFoldTileMost`), within the box
_WORK = (ROOT / "csrc/fsla/src/common/plan/carry_work.h").read_text()
FOLD_CAP = min(LEAF_BUDGET, int(re.search(r"kCarryFoldTileMost\s*=\s*(\d+)", _WORK).group(1)))
WARP = 32


# ------------------------------------------------------------------------------------------------ the plan as the CTA reads it
@dataclass(frozen=True)
class Tiling:
    """`carry_form.cuh`'s `Tiling`: a tile's extent a level and the box's tiles along it, as log2."""

    bits: tuple[int, ...]
    grid: tuple[int, ...]

    @property
    def leaf_bits(self) -> int:
        return sum(self.bits)

    @property
    def tiles(self) -> int:
        return 1 << sum(self.grid)

    def origin(self, tile: int, level: int) -> int:
        below = sum(self.grid[level + 1:])
        return ((tile >> below) & ((1 << self.grid[level]) - 1)) << self.bits[level]

    def digit(self, m: int, level: int) -> int:
        below = sum(self.bits[level + 1:])
        return (m >> below) & ((1 << self.bits[level]) - 1)


def tiling_of(box: tuple[int, ...], tile: tuple[int, ...]) -> Tiling:
    bits = tuple(t.bit_length() - 1 for t in tile)
    return Tiling(bits, tuple(b - t for b, t in zip(box, bits)))


@dataclass(frozen=True)
class FoldShare:
    """`carry_form.cuh`'s `fold_share`: a fold's ring, its tiles (the first, the step, how many) and its blocks a tile."""

    ring: int
    first_tile: int
    tile_step: int
    tiles: int
    first_block: int
    blocks: int
    shared: bool


def fold_share(t: Tiling, fold: int) -> FoldShare:
    tile_blocks = 1 << (t.leaf_bits - 6) if t.leaf_bits > 6 else 1
    shared = tile_blocks >= 2
    first, step = (0, 1) if shared else (fold, FOLDS)
    blocks = tile_blocks // 2 if shared else 1
    return FoldShare(
        0 if shared else fold, first, step, len(range(first, t.tiles, step)), fold * blocks if shared else 0, blocks, shared
    )


@dataclass(frozen=True)
class Plan:
    """A CTA's place at depth 2: its box (log2 a level) and both sides' tilings."""

    box: tuple[int, ...]
    fold: Tiling
    read: Tiling

    @property
    def name(self) -> str:
        ext = lambda bits: "x".join(str(1 << b) for b in bits)  # noqa: E731
        return f"box{ext(self.box)}-fold{ext(self.fold.bits)}-read{ext(self.read.bits)}"


def _shapes(leaves_bits: int, limits: tuple[int, ...]):
    """Every split of `leaves_bits` over the levels, a level within its limit (log2)."""
    for split in itertools.product(*(range(m + 1) for m in limits)):
        if sum(split) == leaves_bits:
            yield split


def plans_of(widths: tuple[int, ...], inner: int = 1) -> list[Plan]:
    """Every plan the carve can return for a depth-2 call of `widths` (see the module's docstring), both halvings of the
    box."""
    wbits = tuple(w.bit_length() - 1 for w in widths)
    box_bits = min(sum(wbits), LEAF_BUDGET.bit_length() - 1)
    out = []
    for box in _shapes(box_bits, wbits):
        if box[inner] < min(wbits[inner], 4):
            continue
        for at in {l for l, b in enumerate(box) if b >= 1}:
            half = tuple(b - (l == at) for l, b in enumerate(box))
            fold_least = min(sum(half), 6)
            for ft in itertools.chain.from_iterable(
                _shapes(n, half) for n in range(fold_least, min(sum(half), FOLD_CAP.bit_length() - 1) + 1)
            ):
                for rt in itertools.chain.from_iterable(_shapes(n, box) for n in range(min(4, box_bits), box_bits + 1)):
                    out.append(Plan(box, tiling_of(box, tuple(1 << b for b in ft)), tiling_of(box, tuple(1 << b for b in rt))))
    return out


# ------------------------------------------------------------------------------------------------ the barriers
class Hang(AssertionError):
    """The CTA can't move: every live role waits on something no role will do."""


class Broken(AssertionError):
    """A protocol fault that is not (yet) a hang: a desynchronized ring, an aliased parity, a barrier left unbalanced."""


@dataclass
class Mbar:
    """An mbarrier: its count, the arrivals its current phase still waits for, the phases completed."""

    count: int
    pending: int = 0
    phases: int = 0

    def __post_init__(self):
        self.pending = self.count

    def arrive(self, n: int, who: str):
        if n > self.pending:
            raise Broken(f"{who}: {n} arrivals on a phase that awaits {self.pending} (a phase overrun)")
        self.pending -= n
        if self.pending == 0:
            self.phases += 1
            self.pending = self.count

    def passes(self, parity: int) -> bool:
        """`mbarrier.test_wait.parity`: the phase of parity `parity` has completed (the current phase's parity is the
        other)."""
        return self.phases % 2 != parity


@dataclass
class Named:
    """A named barrier (`bar.sync` / `bar.arrive`): its thread count this generation, the threads arrived, the generations
    completed."""

    expect: int = 0
    arrived: int = 0
    generation: int = 0

    def arrive(self, threads: int, expect: int, who: str) -> int:
        if self.arrived and expect != self.expect:
            raise Broken(f"{who}: a named barrier counted at {expect} threads while its generation counts {self.expect}")
        self.expect = expect
        self.arrived += threads
        mine = self.generation
        if self.arrived > expect:
            raise Broken(f"{who}: {self.arrived} threads on a named barrier of {expect}")
        if self.arrived == expect:
            self.generation += 1
            self.arrived = 0
        return mine


# ------------------------------------------------------------------------------------------------ the CTA
@dataclass
class Cta:
    """A carry CTA's shared state: the slot barriers (`entry::barrier_at`: a full one a ring and slot, an empty one a consumer
    and slot), the named barriers and the slots' words."""

    plan: Plan
    windows: int
    group: int
    counts: object
    slots: int = 2
    full: dict = field(default_factory=dict)
    empty: dict = field(default_factory=dict)
    named: dict = field(default_factory=dict)
    words: dict = field(default_factory=dict)
    fills: dict = field(default_factory=dict)
    tiles: dict = field(default_factory=dict)

    def listed(self, side: str, tile: int, window: int) -> int:
        """A (tile, window)'s live tokens over its heads (the readout's G, the fold's one)."""
        return sum(self.counts(side, tile, window, g) for g in range(self.group if side == "read" else 1))

    def __post_init__(self):
        self.tiles = {"fold": self.plan.fold.tiles, "read": self.plan.read.tiles}
        for c in range(FOLDS + 1):
            for s in range(self.slots):
                self.full[c, s] = Mbar(FULL_ARRIVALS)
                self.empty[c, s] = Mbar(GROUP)


def slot_of(fill: int, slots: int) -> int:
    return fill % slots


def parity_of(fill: int, slots: int) -> int:
    return (fill // slots) & 1


# the ops a role yields: ("wait", mbar, parity, phases it means), ("arrive", mbar, n), ("sync" | "barrive", id, threads,
# expect)
def fold_role(cta: Cta, fold: int):
    """`fold_blocks`: a window at a time, the image published behind the readout's read of the window before, then the
    window's slots as the
    supply closes them, until the one its word ends."""
    p = cta.plan
    share = fold_share(p.fold, fold)
    yield ("sync", FOLD_PLACES + fold, GROUP, GROUP)
    for w in range(cta.windows):
        if w > 0:
            yield ("sync", IMAGE_READ, GROUP, IMAGE_THREADS)
        yield ("barrive", IMAGE_READY, GROUP, IMAGE_THREADS)
        yield from consume(cta, f"fold {fold}", "fold", share.ring, fold, w, share.first_tile, share.tile_step)


def consume(cta: Cta, who: str, side: str, ring: int, consumer: int, w: int, first_tile: int, tile_step: int):
    """A consumer's window: its ring's slots until the window's end, each tile's slots its live ones in order, a tile
    visited only where it has
    a live token."""
    fill = cta.fills.setdefault(who, 0)
    seen, fresh, tile = [], True, None
    while True:
        slot = slot_of(fill, cta.slots)
        yield ("wait", cta.full[ring, slot], parity_of(fill, cta.slots), fill // cta.slots + 1)
        word = cta.words[(side, ring, slot)]
        if word["window"] != w:
            raise Broken(f"{who}: window {w} read the slot of window {word['window']}")
        if word["tile"] is not None:
            place = word["tile"]
            if fresh:
                tile = first_tile + place * tile_step
                if seen and place <= seen[-1]:
                    raise Broken(f"{who}: window {w} tile {tile} came after tile place {seen[-1]}")
                if cta.listed(side, tile, w) == 0:
                    raise Broken(f"{who}: window {w} visited tile {tile}, which has no live token")
                seen.append(place)
            elif first_tile + place * tile_step != tile:
                raise Broken(f"{who}: window {w} tile {tile}'s slots ran into tile {first_tile + place * tile_step}'s")
            fresh = word["last"]
        yield ("arrive", cta.empty[consumer, slot], GROUP)
        fill += 1
        cta.fills[who] = fill
        if word["end"]:
            break
    live = [t for t in range(first_tile, cta.tiles[side], tile_step) if cta.listed(side, t, w) > 0]
    if [first_tile + q * tile_step for q in seen] != live:
        raise Broken(f"{who}: window {w} visited tiles {[first_tile + q * tile_step for q in seen]}, its live ones are {live}")


def fold_tiles(share: FoldShare) -> int:
    """THE FOLD'S TILES A WINDOW as `fold_blocks` loops them."""
    return share.tiles


def held_leaves(p: Plan, fold: int) -> list[tuple[int, ...]]:
    """The leaves a fold's published blocks hold (`fold_facts`' places: block `b` is tile `first + (b / blocks) step`'s share
    block)."""
    share = fold_share(p.fold, fold)
    out = []
    for b in range(fold_tiles(share) * share.blocks):
        tile = share.first_tile + (b // share.blocks) * share.tile_step
        first = (share.first_block + b % share.blocks) * STEP_M
        for m in range(first, first + STEP_M):
            out.append(tuple(p.fold.origin(tile, l) + p.fold.digit(m, l) for l in range(len(p.box))))
    return out


def read_role(cta: Cta):
    """`read_role`: a window at a time behind the folds' image, its slots until the window's end, the image released
    after the last but the
    call's last."""
    for w in range(cta.windows):
        yield ("sync", IMAGE_READY, GROUP, IMAGE_THREADS)
        yield from consume(cta, "readout", "read", READ_ROLE, READ_ROLE, w, 0, 1)
        if w + 1 < cta.windows:
            yield ("barrive", IMAGE_READ, GROUP, IMAGE_THREADS)


#: the supply's form: a tile with no live token closes no slot (the kernel's); False is the form before it, which
#: closed one for every tile
SKIP_EMPTY = True


def supply_ring(cta: Cta, side: str, tiles: int, first_tile: int, tile_step: int, consumer: int, shared: bool, group: int):
    """`supply_ring`: a ring's tiles a window, a slot at a time once its consumers released it; a (tile, window)'s list each
    head's live tokens in turn, 64 a slot, closed full or at the last head's end -- none where the tile listed nothing; a
    tile's last slot held until the ring's next closes or the window ends, so its word can end the window; a window with no
    live tile ends in a lone empty slot."""
    fill = 0
    other = 1 if shared else consumer
    held = None

    def released():
        slot = slot_of(fill, cta.slots)
        yield ("wait", cta.empty[consumer, slot], parity_of(fill, cta.slots) ^ 1, fill // cta.slots)
        yield ("wait", cta.empty[other, slot], parity_of(fill, cta.slots) ^ 1, fill // cta.slots)

    def hand_over(slot, word):
        cta.words[(side, consumer, slot)] = word
        yield ("arrive", cta.full[consumer, slot], WARP)

    for w in range(cta.windows):
        listed = False
        for tile in range(first_tile, tiles, tile_step):
            place = (tile - first_tile) // tile_step
            g, filled, done, closed = 0, 0, 0, False
            total = cta.counts(side, tile, w, g)
            yield from released()
            while True:
                take = min(SLOT_TOKENS - filled, total - done)
                done += take
                filled += take
                head_end = done == total
                last = head_end and g + 1 == group
                if filled == SLOT_TOKENS or (last and (filled or closed or not SKIP_EMPTY)):
                    slot = slot_of(fill, cta.slots)
                    #: every lane's arrival as its copies land (`.noinc`); the word and the arrival behind its stores
                    #: are its hand-over
                    yield ("arrive", cta.full[consumer, slot], WARP)
                    if held is not None:
                        yield from hand_over(*held)
                        held = None
                    word = {"count": filled, "last": last, "end": False, "tile": place, "window": w}
                    if last:
                        held = (slot, word)
                    else:
                        yield from hand_over(slot, word)
                    closed = listed = True
                    fill += 1
                    if last:
                        break
                    filled = 0
                    yield from released()
                elif last:
                    break
                if head_end:
                    g += 1
                    total = cta.counts(side, tile, w, g)
                    done = 0
        if listed:
            slot, word = held
            yield from hand_over(slot, dict(word, end=True))
            held = None
        else:
            yield from released()
            slot = slot_of(fill, cta.slots)
            yield ("arrive", cta.full[consumer, slot], WARP)
            yield from hand_over(slot, {"count": 0, "last": False, "end": True, "tile": None, "window": w})
            fill += 1


def supply_role(cta: Cta, warp: int):
    """`supply_role`: warp 0 fold ring 0 (both folds' where they share the tiles), warp 1 fold ring 1, warp 2 the readout's
    ring, warp 3 none."""
    p = cta.plan
    if warp < FOLDS:
        share = fold_share(p.fold, warp)
        if share.ring != warp:
            return
        yield from supply_ring(cta, "fold", p.fold.tiles, share.first_tile, share.tile_step, warp, share.shared, 1)
    elif warp == READ_ROLE:
        yield from supply_ring(cta, "read", p.read.tiles, 0, 1, READ_ROLE, False, cta.group)


def run(plan: Plan, windows: int, group: int, counts, seed: int = 0, slots: int = 2) -> Cta:
    """The CTA stepped to its exit at rings `slots` deep; raises `Hang` naming every stuck role, or `Broken`."""
    cta = Cta(plan, windows, group, counts, slots)
    roles = {f"fold {f}": fold_role(cta, f) for f in range(FOLDS)}
    roles["readout"] = read_role(cta)
    roles.update({f"supply warp {w}": supply_role(cta, w) for w in range(4)})
    pending: dict[str, tuple | None] = {}
    syncing: dict[str, tuple[int, int]] = {}

    def advance(name):
        try:
            pending[name] = next(roles[name])
        except StopIteration:
            pending[name] = None

    for name in roles:
        advance(name)
    rng = random.Random(seed)
    while True:
        live = [n for n, op in pending.items() if op is not None]
        if not live:
            break
        movable = []
        for name in live:
            op = pending[name]
            if op[0] == "wait":
                if op[1].passes(op[2]):
                    movable.append(name)
            elif op[0] == "sync" and name in syncing:
                bar_id, mine = syncing[name]
                if cta.named[bar_id].generation > mine:
                    movable.append(name)
            else:
                movable.append(name)
        if not movable:
            raise Hang("the CTA hangs: " + "; ".join(f"{n} at {_describe(cta, pending[n])}" for n in live))
        name = rng.choice(movable)
        op = pending[name]
        kind = op[0]
        if kind == "wait":
            _, bar, _parity, means = op
            if bar.phases != means:
                raise Broken(f"{name}: a parity wait passed {bar.phases} phases in, meaning {means}")
            advance(name)
        elif kind == "arrive":
            op[1].arrive(op[2], name)
            advance(name)
        elif kind == "barrive":
            cta.named.setdefault(op[1], Named()).arrive(op[2], op[3], name)
            advance(name)
        elif name in syncing:
            del syncing[name]
            advance(name)
        else:
            syncing[name] = (op[1], cta.named.setdefault(op[1], Named()).arrive(op[2], op[3], name))
    for kind, table in (("full", cta.full), ("empty", cta.empty)):
        for key, bar in table.items():
            if bar.pending != bar.count:
                raise Broken(f"the {kind} barrier {key} exits mid-phase, {bar.count - bar.pending} of {bar.count} arrived")
    for bar_id, bar in cta.named.items():
        if bar.arrived:
            raise Broken(
                f"named barrier {bar_id} exits with {bar.arrived} of {bar.expect} threads arrived, no sync meets them"
            )
    return cta


def _describe(cta: Cta, op: tuple) -> str:
    if op[0] == "wait":
        where = next(
            f"{kind}{key}"
            for kind, table in (("full", cta.full), ("empty", cta.empty))
            for key, b in table.items()
            if b is op[1]
        )
        return f"mbar_wait({where}, parity {op[2]}) with {op[1].phases} phases done"
    return f"bar.sync({op[1]}, {op[3]})"


# ------------------------------------------------------------------------------------------------ the listing's counts
def constant(n: int):
    return lambda side, tile, window, head: n


def drawn(seed: int, most: int):
    def counts(side, tile, window, head):
        return random.Random(f"{seed}/{side}/{tile}/{window}/{head}").choice((0, 0, 1, 31, 63, 64, 65, 127, 128, 129, most))

    return counts


COUNTS = {
    "empty": constant(0),
    "one": constant(1),
    "slot": constant(SLOT_TOKENS),
    "slot+1": constant(SLOT_TOKENS + 1),
    "two-slots": constant(128),
}

#: depth-2 calls: every width pair the oracle's built cells take, and the narrow and uneven ones the carve reaches
WIDTHS = [(16, 16), (64, 64), (256, 256), (2, 256), (256, 2), (4, 16), (8, 8), (16, 64), (32, 16)]


PLANS = [(widths, plan) for widths in WIDTHS for plan in plans_of(widths)]


def _protocol(plan: Plan) -> tuple:
    """What the protocol reads of a plan: both folds' shares, the read tiles (a plan's other facts place rows, never a
    wait)."""
    return (*(fold_share(plan.fold, f) for f in range(FOLDS)), plan.read.tiles)


#: a plan of each protocol the carve's plans make
CASES = [
    pytest.param(plan, id=f"{'x'.join(map(str, widths))}-{plan.name}")
    for widths, plan in {_protocol(p): (w, p) for w, p in PLANS}.values()
]


# ------------------------------------------------------------------------------------------------ the tests
@pytest.mark.parametrize("plan", CASES)
def test_every_wait_completes_and_every_barrier_is_balanced(plan):
    """Every plan of the carve, the listing's edge counts and seeded draws, one to three windows, one and four read heads: the
    CTA exits, each consumer reads its own (tile, window)'s slots, each parity wait passes on the phase it means, no barrier is
    left mid-phase."""
    for windows, group in ((1, 1), (2, 1), (3, 4)):
        for name, counts in [*COUNTS.items(), *((f"drawn{s}", drawn(s, 200)) for s in range(3))]:
            for seed, slots in itertools.product(range(2), DEPTHS):
                try:
                    run(plan, windows, group, counts, seed, slots)
                except AssertionError as e:
                    raise AssertionError(f"W={windows} G={group} counts={name} seed={seed} slots={slots}: {e}") from e


def test_the_folds_blocks_cover_the_box_once():
    """On every plan of the carve, the two folds' published blocks hold every leaf of the box, each in one block of one fold,
    within the fold's accumulators: the image the readout reads is the box's state, no block written over another's rows."""
    for widths, plan in PLANS:
        box = set(itertools.product(*(range(1 << b) for b in plan.box)))
        owner: dict[tuple[int, ...], tuple[int, int]] = {}
        for fold in range(FOLDS):
            share = fold_share(plan.fold, fold)
            assert fold_tiles(share) * share.blocks <= FOLD_BLOCKS, (
                f"{widths} {plan.name}: fold {fold} holds {fold_tiles(share) * share.blocks} blocks"
            )
            for i, leaf in enumerate(held_leaves(plan, fold)):
                block = (fold, i // STEP_M)
                assert owner.setdefault(leaf, block) == block, (
                    f"{widths} {plan.name}: leaf {leaf} in {owner[leaf]} and {block}"
                )
        assert set(owner) == box, f"{widths} {plan.name}"


def test_the_model_catches_a_supply_that_visits_an_empty_tile():
    """THE MODEL HAS TEETH on the skip: a supply that closes a slot for every tile, live or not (the form before the
    skip), hands its
    consumers a tile with no live token, which the model refuses; the kernel's form runs the same call."""
    global SKIP_EMPTY
    plan = next(p for p in plans_of((16, 16)) if p.read.tiles > 1)
    sparse = lambda side, tile, window, head: 16 if tile == 0 else 0  # noqa: E731
    SKIP_EMPTY = False
    try:
        with pytest.raises(Broken, match="no live token"):
            run(plan, 2, 1, sparse)
    finally:
        SKIP_EMPTY = True
    run(plan, 2, 1, sparse)


def test_the_model_catches_a_trailing_image_arrival():
    """THE MODEL HAS TEETH on the named barriers: a readout that releases the image after the call's last window too leaves an
    arrival no fold's sync meets."""
    global read_role
    kept = read_role

    def arriving(cta):
        yield from kept(cta)
        yield ("barrive", IMAGE_READ, GROUP, IMAGE_THREADS)

    read_role = arriving
    try:
        with pytest.raises(Broken, match=f"named barrier {IMAGE_READ} exits"):
            run(next(iter(plans_of((16, 16)))), 2, 1, constant(16))
    finally:
        read_role = kept


def test_the_plans_reach_the_oracles_boxes():
    """The plans hold the boxes the oracle's built cells run: a 16 x 16 call's whole 256 leaves, a 64 x 64 and a 256 x 256
    call's 512."""
    assert {sum(p.box) for p in plans_of((16, 16))} == {8}
    assert {sum(p.box) for p in plans_of((64, 64))} == {9}
    assert {sum(p.box) for p in plans_of((256, 256))} == {9}
