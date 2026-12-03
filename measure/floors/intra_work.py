# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""The intra's work function (`intra_kernel`, csrc/fsla/src/intra/intra_kernel.cuh; docs/specs/kernels/intra.md): a
carry cell's facts to the one launch's work, every amount computed from the cell and the kernel's own geometry.

A CTA is a PAIR of a window's ITEMS (an item a read head's 64-token row tile, the window's items reader tile outer, read
head inner) of one write head; it runs the writer TRIPS (128 writers each) up to its later item's diagonal. The PRODUCER
copies each item's readers once (every level's row tile, a bulk copy each) and each trip's pieces into the ring: a
level's chunks (four blocks of both row tiles, a bulk copy a tile) and the value chunks (a slice's 64 channels over a
half's 64 writers, tensor-copy bricks of 8 channels), and forms the trip's writer factors from the write scales. Each
CONSUMER warpgroup steps every trip: a level's integer steps (`m64n64k32` u8 into s32, two halves a step, a chunk's
blocks in twos), then the value steps (`m64nNk16` bf16 into fp32 with A from registers, N a slice's channels, eight k16
steps a trip) and the den's (`m64n8k16`, eight a trip), then adds its item's sums into the planes.

- HBM: every operand read once -- each side's rows, the write scales, the values -- and the planes' lines written back once.
- L2: every other read of a writer piece (each pair of a window reads its trips' pieces: shared, a (sequence, write
  head)'s window its footprint).
- TENSOR: the warp-level MMA instructions (a warpgroup's step is four warps' instructions).

warpline's H100 card holds no row of the integer step (`m64n64k32`, `s32.u8`) nor of the value step at N 24, 40, 48 or
56: the floor of a cell that declares one is owed to warpline's probe (docs/specs/kernels/intra.md). A cell outside the
kernel's law is refused."""
from __future__ import annotations

import re

#: a bf16's, an fp32's bytes
BF16 = 2
FP32 = 4
#: FIXED by the arms (csrc/fsla/src/intra/arms.bzl): the window the kernel is compiled at
WINDOW = 1024
#: FIXED by intra_kernel.cuh's roles and the format: an item's readers (a row tile), a trip's writers, a block's digits
#: and bytes, a chunk's blocks, a slice's channels, a warpgroup's warps, the consumers a CTA
ITEM_TOKENS = 64
TRIP_TOKENS = 128
BLOCK_DIGITS = 16
BLOCK_BYTES = 64 * BLOCK_DIGITS
CHUNK_BLOCKS = 4
SLICE_CHANNELS = 64
GROUP_WARPS = 4
CONSUMERS = 2
#: FIXED by the steps: an integer step's blocks (K 32), the value steps a trip (K 16 over 128 writers)
STEP_BLOCKS = 2
VALUE_STEPS = TRIP_TOKENS // 16
#: the kernel's law (fsla/ops/intra.py): the value width the stored width, the cell's padded to its 32-channel group
MAX_LEVELS, MIN_WIDTH, MAX_WIDTH, GRANULE, MAX_DV = 4, 16, 256, 32, 128

_U8 = "s32.u8"
_BF16 = "bf16.f32"


def call_of(cell: dict) -> dict:
    """The launch's call on `cell` (intra.cu's `intra`): its shape at the stored width the call pads its values to, refused
    where the kernel's law refuses it."""
    if cell["kind"] != "carry" or cell["dtype"] != "bf16":
        raise ValueError(f"intra: a {cell['kind']} cell in {cell['dtype']}: the intra's work is a bf16 carry cell's")
    widths = [int(w) for w in cell["routing"]["topology"]]
    d_v = -(-int(cell["dv"]) // GRANULE) * GRANULE
    if not (1 <= len(widths) <= MAX_LEVELS and all(MIN_WIDTH <= w <= MAX_WIDTH and w & (w - 1) == 0 for w in widths)
            and d_v % GRANULE == 0 and GRANULE <= d_v <= MAX_DV):
        raise ValueError(f"intra: levels {widths} at d_v {d_v} are outside the kernel's law (fsla/ops/intra.py's `reads`)")
    return {"B": int(cell["B"]), "tokens": int(cell["tokens"]), "H_w": int(cell["H"]), "G": int(cell["group"]),
            "d_v": d_v, "blocks": [w // BLOCK_DIGITS for w in widths]}


def pairs(call: dict) -> list[int]:
    """Each CTA's trips over one (sequence, write head), window by window (intra_kernel.cuh's `pair_of`, `trips_of`): a
    pair's later present item's reader tile over two, plus one; a pair past a partial window's last item runs none and
    is not listed."""
    T, G = call["tokens"], call["G"]
    trips = []
    for start in range(0, T, WINDOW):
        tiles = -(-min(WINDOW, T - start) // ITEM_TOKENS)
        items = tiles * G
        for p in range(-(-items // CONSUMERS)):
            last = min(CONSUMERS * p + 1, items - 1)
            trips.append((last // G) * ITEM_TOKENS // TRIP_TOKENS + 1)
    return trips


def _chunks(blocks: int) -> list[int]:
    """A level's chunks' blocks: fours, the last the rest."""
    return [min(CHUNK_BLOCKS, blocks - q) for q in range(0, blocks, CHUNK_BLOCKS)]


def level_steps(call: dict) -> int:
    """A consumer's integer steps a trip: each level's chunks, a step each two blocks (a lone block one), both halves."""
    return sum(2 * -(-nb // STEP_BLOCKS) for blocks in call["blocks"] for nb in _chunks(blocks))


def value_shapes(call: dict) -> dict[str, int]:
    """A consumer's value and den steps a trip, by shape: eight k16 steps a slice at its channels, and eight of the
    den's n8."""
    d_v, shapes = call["d_v"], {}
    for s in range(-(-d_v // SLICE_CHANNELS)):
        n = min(SLICE_CHANNELS, d_v - s * SLICE_CHANNELS)
        shapes[f"m64n{n}k16"] = shapes.get(f"m64n{n}k16", 0) + VALUE_STEPS
    shapes["m64n8k16"] = shapes.get("m64n8k16", 0) + VALUE_STEPS
    return shapes


def kernel_pattern() -> str:
    """The kernel's demangled name, every arm, as a run manifest's kernel pattern."""
    return re.escape("fsla::intra::detail::intra_kernel<")


def work(descriptor: dict, cell: dict) -> dict:
    """The intra's work on `cell` (a central cell's facts): `warpline-work/1`, the producer's copies beside the consumers'
    trips, then the consumers' adds, every amount computed. The descriptor (the kernel's, `{}` where none is given) names
    nothing the cell does not."""
    del descriptor

    call = call_of(cell)
    B, T, H_w, G, d_v = call["B"], call["tokens"], call["H_w"], call["G"], call["d_v"]
    streams = B * H_w
    trips = pairs(call)
    ctas, total_trips = streams * len(trips), streams * sum(trips)
    tiles = -(-T // ITEM_TOKENS)
    level_tile = sum(call["blocks"]) * BLOCK_BYTES
    rows_once = streams * tiles * level_tile * (1 + G)
    scales_once = streams * T * FP32 * len(call["blocks"])
    values_once = streams * T * d_v * BF16
    #: a trip's writer pieces: both row tiles of every level and the values over its 128 writers (a trip past the call
    #: reads its pad)
    trip_bytes = 2 * level_tile + TRIP_TOKENS * d_v * BF16
    footprint = WINDOW // ITEM_TOKENS * level_tile + WINDOW * d_v * BF16
    load = {"hbm": {"read": rows_once + scales_once + values_once},
            "l2": [{"pattern": "shared", "footprint": footprint,
                    "bytes": max(0, total_trips * trip_bytes - streams * (tiles * level_tile + T * d_v * BF16))}]}
    tensor = [{"shape": "m64n64k32", "dtype": _U8, "count": total_trips * level_steps(call) * GROUP_WARPS}]
    tensor += [{"shape": shape, "dtype": _BF16, "count": total_trips * count * GROUP_WARPS}
               for shape, count in sorted(value_shapes(call).items())]
    #: each consumer steps every trip of its CTA
    trips_work = {"tensor": tensor}
    adds = {"hbm": {"write": B * T * H_w * G * (d_v + 1) * FP32 / CONSUMERS}}
    consumers = ("consumer 0", "consumer 1")
    adds_serial = ("an item's adds follow its last trip with the tensor pipe idle on its warpgroup "
                   "(docs/specs/kernels/intra.md#trip); a CTA's adds under the next pair's trips is the climb's lever")
    return {"format": "warpline-work/1", "kernel": kernel_pattern(),
            "about": f"the intra's one launch: {ctas} CTAs, {total_trips} trips (B {B}, T {T}, H_w {H_w}, G {G}, d_v {d_v}, "
                     f"blocks {call['blocks']}; measure/floors/intra_work.py)",
            "phases": [{"role": "producer", "phase": "phase.load", "work": load},
                       *({"role": role, "phase": "phase.trips", "work": trips_work} for role in consumers),
                       *({"role": role, "phase": "phase.adds", "work": adds} for role in consumers)],
            "overlap": [["producer/phase.load", "consumer 0/phase.trips", "consumer 1/phase.trips"],
                        ["consumer 0/phase.adds", "consumer 1/phase.adds"]],
            "serial": {f"{role}/phase.adds": adds_serial for role in consumers}}
