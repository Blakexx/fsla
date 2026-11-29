# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""The mask-preparation pass's work function (`mask_prepare_kernel`, csrc/fsla/src/mask_prepare/mask_prepare_kernel.cuh;
docs/internals/mask_prepare/mask_prepare.md): a carry cell's facts to the pass's one launch over both sides of its call.

THE CALL a carry cell makes: a level-side routed `k<N>` holds a mask (int32 `[B, H, ceil(T / 32), width]`) and the density
byte `(2 * 255 * N + width) // (2 * width)` (fsla/routing/masks.py `masks_and_density`: every token live on N digits), a
`dense` one none and is taken whole (byte 255); the read side's heads are `B * H * G`, the write side's `B * H`. THE CARVE
(`carve`, below) is the rule's (docs/internals/common/plan/prefill_launch.md), ported from the host reference
`tests/oracle/mask_prepare_reference.py`'s `carve_groups`, which a test holds it to: each side's group a level, so its
leaf groups `G = 2 ** bits`, `bits` the sum over levels of `width_bits - group_bits`.

THE GRID is a CTA a (side, batch-head, window), 1,024 threads, a window the card's 32 mask words (1,024 tokens, the H100's
`window_of_cc`). A CTA's warp 0 derives the carve (`hand_leaf_groups`) and hands it in shared words; each LISTED level (its
group smaller than the level) is formed in shared memory by its quarter of the CTA's warps (`form<GB, WORDS>`, a thread a
unit of the level's digits, loads held 8 words ahead); then the leaf groups' lines and counts are laid (`lay_lines`, a
thread a leaf group, a 16-byte store a 4 words).

- HBM: each listed level's mask read once (a window's words a CTA; a word past the mask re-reads the thread's first, an L1
  hit, priced at nothing); each CTA's block written, its counts (2 bytes a leaf group) and its lines (4 bytes a word a leaf
  group).
- L2: a line's 16-byte store by 32 lanes into 32 different lines writes half of each sector it touches, so the lines cross
  L2 at twice their bytes (the second half declared `own`); warp 0's density bytes, a sector a byte a CTA (`own`: no shared
  row prices a footprint under the probes' 128 KiB, and a smaller one reads no slower).
- SHARED (a wavefront an instruction, docs/internals/mask_prepare/mask_prepare.md#smem): the walk's word-major stores and the
  handed words' stores; every warp's loads of the handed group and count, the lay's loads of the handed fields and of one
  formed word a level a mask word.
- ISSUE: the path from the kernel's SASS (`bazel build //csrc/fsla:mask_prepare_sass` at a54b10a6, sm_90a), block by block on
  the path the counted case takes: two levels of 256 digits, each side listing one level at a group of 4 digits (`form<2, 32>`,
  the body at 0x39a0 with `LDG.E.128`; the lay's one-level body at 0x6d00, reached by `BRX`), the 32-bit division of the CTA's
  index (the 64-bit `CALL.REL.NOINC 0xc890` not taken), and warp 0's carve (`CALL.REL.NOINC 0x8770`: nine doublings at two
  levels, each side's raise one pass). Another case is refused.

THE SMs: the grid is 128 CTAs at the perf cell, one an SM (`__launch_bounds__(kThreads, 1)`), and the floor spreads the work
over the rates' 132 (a row prices a launch on the SMs it was measured on): the SMs' own streams are priced 3% low, a looser
lower bound, and HBM binds.

THE L2-RESIDENCY RISK: at the perf cell (carry-alt-k4-256x256-T65536) the launch reads 4 MiB of masks and writes 1 MiB of
workspace, inside the H100's 50 MB L2; the owed runs' counters and `at_least` will say whether the bytes crossed HBM within it."""
from __future__ import annotations

import re

#: the card's window in mask words (plan::window_of_cc(90) / 32) and a CTA's warps (`kThreads` / 32)
WINDOW_WORDS = 32
WARPS = 32
#: a level's warps (`kLevelThreads` / 32) and a warp's lanes
LEVEL_WARPS = 8
LANES = 32
#: a set's least leaves and the doublings a CTA's carve shares among the levels, as log2 (the reference's)
LEAST_SET_BITS = 4
CTA_LEAF_BITS = 9
#: bytes: a mask word, a count, a sector, a shared wavefront
WORD = 4
COUNT = 2
SECTOR = 32
WAVEFRONT = 128

#: THE COUNTED PATH (sm_90a, a54b10a6), warp instructions by class: `every`, each of the CTA's warps (the CTA's index, the
#: barriers, the listed level's test, the handed count's test); `level`, each warp of a listed level (the group's switch, the
#: units' test); `walk`, each walking warp at a group of 4 digits (its held loads and four trips of eight words); `lay`, each
#: laying warp at one listed level (the handed fields, eight trips of four words, the counts); `carve`, warp 0's carve at two
#: levels
PATH = {
    "every": {"control": 8, "conversion_unit": 3, "integer_address": 48, "other": 6, "select_compare": 10, "shared_load": 2,
              "shuffle": 1},
    "level": {"control": 4, "integer_address": 12, "other": 1, "select_compare": 4},
    "walk": {"control": 5, "global": 40, "integer_address": 404, "other": 65, "select_compare": 114, "shared_store": 32},
    "lay": {"control": 10, "global": 9, "integer_address": 183, "other": 50, "select_compare": 214, "shared_load": 37},
    "carve": {"control": 54, "global": 8, "integer_address": 720, "other": 122, "select_compare": 967, "shared_store": 6},
}
#: the counted path's shapes: the levels' width bits, a listed level's group bits, the handed words' shared stores
COUNTED_WIDTH_BITS = (8, 8)
COUNTED_GROUP_BITS = 2
HANDED_STORES = 6

_SPARSE = re.compile(r"^k(\d+)$")


def _size(density: int, bits: int) -> int:
    """A level-side's size in bits from its density in 256ths: the allowed size nearest `density * width / 256`, a tie down."""
    return min(range(bits + 1), key=lambda b: (abs((256 << b) - (density << bits)), b))


def carve(width_bits: list[int], read: list[int], write: list[int]) -> tuple[list[int], list[int], list[int]]:
    """`(read group bits, write group bits, raise passes)`: the carve of the levels' width bits and each side's densities in
    256ths, the reference's `carve_groups` (tests/oracle/mask_prepare_reference.py) less its loop orders; `raise passes` the
    raise loop's trips each side (read, write), a trip the check that ends it."""
    levels = len(width_bits)
    sizes_r = [_size(read[l], width_bits[l]) for l in range(levels)]
    sizes_w = [_size(write[l], width_bits[l]) for l in range(levels)]
    box = [0] * levels
    for _ in range(CTA_LEAF_BITS):
        write_short = sum(max(0, sizes_w[l] - box[l]) for l in range(levels))
        read_short = sum(max(0, sizes_r[l] - box[l]) for l in range(levels))

        def key(l: int) -> tuple[int, int, int, int, int]:
            writes, reads = int(sizes_w[l] > box[l]), int(sizes_r[l] > box[l])
            if write_short > read_short:
                first, second = writes, reads
            elif read_short > write_short:
                first, second = reads, writes
            else:
                first, second = writes + reads, 0
            return (first, second, -box[l], reads, -l)

        open_levels = [l for l in range(levels) if box[l] + 1 <= width_bits[l]]
        if open_levels:
            box[max(open_levels, key=key)] += 1
    held = [l for l in range(levels) if box[l] >= 1]
    split = next((l for l in held if sizes_w[l] < width_bits[l]), held[0] if held else -1)
    fold = [box[l] - (1 if l == split else 0) for l in range(levels)]

    def raised(sizes: list[int], density: list[int], limit: list[int]) -> tuple[list[int], int]:
        order = sorted(range(levels), key=lambda l: (density[l], l))
        groups, passes = list(sizes), 0
        for _ in range(LEAST_SET_BITS):
            passes += 1
            room = [l for l in order if groups[l] < limit[l]]
            if sum(min(groups[l], limit[l]) for l in range(levels)) >= LEAST_SET_BITS or not room:
                break
            groups[room[-1]] += 1
        return groups, passes

    (read_groups, read_passes), (write_groups, write_passes) = raised(sizes_r, read, box), raised(sizes_w, write, fold)
    return read_groups, write_groups, [read_passes, write_passes]


def density_byte(entry: str, width: int) -> int | None:
    """A level-side's density byte from its routing entry (`k<N>`: N live digits a token), None where it holds no mask (`dense`)."""
    if entry == "dense":
        return None
    found = _SPARSE.match(entry)
    if not found:
        raise ValueError(f"mask_prepare: the routing entry {entry!r} is neither `k<N>` nor `dense`: the pass's call is a carry cell's")
    live = int(found.group(1))
    return (2 * 255 * live + width) // (2 * width)


def sides(cell: dict) -> list[dict]:
    """Each side of the call, the read side first: its masked levels, its heads, its group bits and leaf-group bits."""
    routing = cell["routing"]
    widths = [int(w) for w in routing["topology"]]
    bits = [w.bit_length() - 1 for w in widths]
    if any(1 << b != w or not 2 <= w <= 256 for b, w in zip(bits, widths)):
        raise ValueError(f"mask_prepare: the widths {widths} are not powers of two from 2 to 256")
    reads = {tuple(head) for head in routing["read"]}
    if len(reads) != 1:
        raise ValueError(f"mask_prepare: the read heads differ ({sorted(reads)}): the call hands one read head's densities")
    read_entries, write_entries = list(next(iter(reads))), list(routing["write"])
    densities = []
    for entries in (read_entries, write_entries):
        bytes_ = [density_byte(e, w) for e, w in zip(entries, widths)]
        densities.append([256 if b is None else b + 1 for b in bytes_])
    read_groups, write_groups, passes = carve(bits, densities[0], densities[1])
    heads = [int(cell["B"]) * int(cell["H"]) * int(cell["group"]), int(cell["B"]) * int(cell["H"])]
    out = []
    for side, (entries, groups) in enumerate(((read_entries, read_groups), (write_entries, write_groups))):
        listed = [l for l in range(len(widths)) if groups[l] < bits[l]]
        out.append({"heads": heads[side], "listed": listed, "group_bits": groups, "width_bits": bits, "widths": widths,
                    "bits": sum(bits[l] - groups[l] for l in range(len(widths))), "passes": passes[side],
                    "masked": [e != "dense" for e in entries]})
    return out


def work(cell: dict) -> dict:
    """The pass's work on `cell` (a carry cell's facts): `warpline-work/1`, one phase, its amounts computed."""
    tokens = int(cell["tokens"])
    words = -(-tokens // 32)
    windows = -(-words // WINDOW_WORDS)
    read = write = l2 = shared_read = shared_write = 0
    issue: dict[str, int] = {}
    for side in sides(cell):
        listed, group_bits = side["listed"], side["group_bits"]
        leaves = 1 << side["bits"]
        counted = (tuple(side["width_bits"]) == COUNTED_WIDTH_BITS and len(listed) == 1 and side["passes"] == 1
                   and group_bits[listed[0]] == COUNTED_GROUP_BITS and leaves % LANES == 0 and leaves <= WARPS * LANES)
        if not counted:
            raise ValueError(f"mask_prepare: a side of group bits {group_bits} at width bits {side['width_bits']} ({leaves} leaf "
                             f"groups, raise passes {side['passes']}) has no counted path (counted: width bits "
                             f"{COUNTED_WIDTH_BITS}, one listed level at group bits {COUNTED_GROUP_BITS}, one raise pass)")
        level = listed[0]
        if not side["masked"][level]:
            raise ValueError(f"mask_prepare: level {level} is listed and holds no mask")
        ctas = side["heads"] * windows
        units = side["widths"][level] >> min(COUNTED_GROUP_BITS, 4)
        walking, laying = -(-units // LANES), leaves // LANES
        line = leaves * WINDOW_WORDS * WORD
        read += side["heads"] * words * side["widths"][level] * WORD
        write += ctas * (leaves * COUNT + line)
        l2 += ctas * (line + 2 * len(side["widths"]) * SECTOR)
        shared_write += ctas * (walking * WINDOW_WORDS + HANDED_STORES) * WAVEFRONT
        shared_read += ctas * (WARPS * PATH["every"]["shared_load"] + laying * PATH["lay"]["shared_load"]) * WAVEFRONT
        for piece, times in (("every", WARPS), ("level", LEVEL_WARPS), ("walk", walking), ("lay", laying), ("carve", 1)):
            for k, v in PATH[piece].items():
                issue[k] = issue.get(k, 0) + v * times * ctas
    return {"format": "warpline-work/1", "kernel": re.escape("fsla::mask_prepare::detail::mask_prepare_kernel<"),
            "about": f"the mask-preparation pass over both sides of a call of {tokens} tokens (measure/floors/mask_prepare_work.py)",
            "phases": [{"role": "pass", "phase": "phase.prepare",
                        "work": {"hbm": {"read": read, "write": write}, "l2": [{"pattern": "own", "bytes": l2}],
                                 "shared": {"read": shared_read, "write": shared_write},
                                 "issue": dict(sorted(issue.items()))}}],
            "overlap": [], "serial": {}}
