# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""THE INTRA'S GEOMETRY AND WORK, on the host (csrc/fsla/src/intra/intra_kernel.cuh, measure/floors/intra_work.py;
docs/specs/kernels/intra.md): the CTAs' pairs of items and their trips cover every pair of a window whose writer is not
after its reader exactly once, over every read head, a partial window and a partial row tile; the work function prices
the kernel's own steps and bytes; the op's law is the kernel's. No GPU."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "measure" / "floors"))

import intra_work  # noqa: E402

KERNEL = (ROOT / "csrc" / "fsla" / "src" / "intra" / "intra_kernel.cuh").read_text()


def _constant(name: str) -> int:
    return int(re.search(rf"constexpr int {name} = (\d+);", KERNEL).group(1))


def test_the_work_functions_geometry_is_the_kernels():
    assert _constant("kTripTokens") == intra_work.TRIP_TOKENS and _constant("kChunkBlocks") == intra_work.CHUNK_BLOCKS
    assert _constant("kSliceChannels") == intra_work.SLICE_CHANNELS and _constant("kConsumers") == intra_work.CONSUMERS
    arms = (ROOT / "csrc" / "fsla" / "src" / "intra" / "arms.bzl").read_text()
    assert f'"window": [{intra_work.WINDOW}]' in arms


def _covered(T: int, G: int) -> dict:
    """Each (head, reader, writer) a CTA's consumer computes with a nonzero weight, counted: the kernel's pairs (a
    window's items reader tile outer, read head inner, two a CTA), each item's readers over every trip up to the pair's
    later present item's diagonal, a writer kept where it is in the call and not after the reader."""
    W, I, N = intra_work.WINDOW, intra_work.ITEM_TOKENS, intra_work.TRIP_TOKENS
    seen: dict = {}
    trips_of = []
    for start in range(0, T, W):
        tiles = -(-min(W, T - start) // I)
        pairs = -(-(W // I * G) // 2)
        for p in range(pairs):
            items = [(k // G, k % G, k // G < tiles) for k in (2 * p, 2 * p + 1)]
            if not items[0][2]:
                continue
            last = items[1][0] if items[1][2] else items[0][0]
            trips = last * I // N + 1
            trips_of.append(trips)
            for tile, head, present in items:
                if not present:
                    continue
                for t in range(tile * I, min(tile * I + I, T - start)):
                    for n in range(trips):
                        for s in range(n * N, n * N + N):
                            if s <= t and start + s < T:
                                key = (head, start + t, start + s)
                                seen[key] = seen.get(key, 0) + 1
    return seen, trips_of


@pytest.mark.parametrize("T, G", [(1, 1), (32, 1), (1024, 1), (1088, 1), (2048, 2), (1792, 3), (300, 4), (1024, 8)])
def test_every_causal_pair_of_a_window_is_one_cta_consumers_once(T, G):
    seen, trips = _covered(T, G)
    W = intra_work.WINDOW
    want = {(h, t, s) for h in range(G) for t in range(T) for s in range(t // W * W, t + 1)}
    assert set(seen) == want and set(seen.values()) == {1}
    assert trips == intra_work.pairs({"tokens": T, "G": G})


def _cell(name: str, **over) -> dict:
    from fsla_devtools.cells import facts

    return {**json.loads(json.dumps(facts()[name])), **over}


def test_the_work_is_the_kernels_steps_and_bytes_on_the_perf_cell():
    cell = _cell("carry-alt-k4-256x256-T65536")
    call = intra_work.call_of(cell)
    #: two levels of 256: four chunks a level, two integer steps a chunk, two halves a step
    assert intra_work.level_steps(call) == 2 * 4 * 2 * 2
    assert intra_work.value_shapes(call) == {"m64n64k16": 8, "m64n8k16": 8}
    work = intra_work.work({}, cell)
    #: one stream, 64 windows of 8 pairs: pair p runs p + 1 trips
    trips = 64 * sum(range(1, 9))
    tensor = {(t["shape"], t["dtype"]): t["count"] for t in work["phases"][1]["work"]["tensor"]}
    assert tensor == {("m64n64k32", "s32.u8"): trips * 32 * 4, ("m64n64k16", "bf16.f32"): trips * 8 * 4,
                      ("m64n8k16", "bf16.f32"): trips * 8 * 4}
    assert work["phases"][0]["work"]["hbm"]["read"] == 65536 // 64 * 2 * 16 * 1024 * 2 + 65536 * 4 * 2 + 65536 * 64 * 2


def test_two_slices_and_a_lone_block_level():
    call = intra_work.call_of(_cell("carry-alt-k4-256x256-T1024-dv128"))
    assert intra_work.value_shapes(call) == {"m64n64k16": 16, "m64n8k16": 8}
    call = intra_work.call_of(_cell("carry-dense-16x16x16x16-T256"))
    assert intra_work.level_steps(call) == 4 * 1 * 2


def test_a_cell_outside_the_law_is_refused_and_the_law_is_the_ops():
    from fsla.ops import intra

    with pytest.raises(ValueError, match="outside the kernel's law"):
        intra_work.call_of(_cell("carry-alt-k4-256x256-T1024", dv=36))
    assert intra.reads((256, 256), 64) and intra.reads((16, 16, 16, 16), 8) and intra.reads((64,), 128)
    assert not intra.reads((256, 256), 36) and not intra.reads((24, 256), 64) and not intra.reads((16,) * 5, 64)
    assert not intra.reads((512,), 64) and not intra.reads((256,), 136)
