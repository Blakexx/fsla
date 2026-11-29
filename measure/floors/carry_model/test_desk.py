"""The desk model's checks: the binomial against a direct sum and a simulation, the union growth, the tile rule's
free phase, exact counts at the dense cell, and the stream sums against hand counts.
Run: python3 -m pytest -q test_desk.py"""
from __future__ import annotations

import math
import random

import desk


def test_e_ceil_matches_a_simulation():
    rng = random.Random(1)
    for n, p, k in ((1024, 0.0615, 16), (8192, 0.0078, 64), (1024, 0.5, 16)):
        sim = sum(math.ceil(sum(rng.random() < p for _ in range(n)) / k) for _ in range(400)) / 400
        assert abs(desk.e_ceil(n, p, k) - sim) / sim < 0.03


def test_union_growth_is_one_plus_the_miss():
    p = [4 / 256, 1.0]
    for t in (1, 2, 8, 32):
        g = desk.p_tile(p, [2 * t, 4]) / desk.p_tile(p, [t, 4])
        assert abs(g - (1 + (1 - p[0]) ** t)) < 1e-12
    assert desk.p_tile(p, [3, 7]) == desk.p_tile(p, [3, 1])  # a dense level grows the list by nothing


def test_the_dense_cell_counts_exactly():
    cell = desk.Cell("d", (256, 256), [1, 1], [1, 1], 1, 65536)
    f = desk.fold_tile_cost(cell, [1, 256])
    # 2 tiles of 256 leaves, every token listed: 64 k-steps of 16 tokens x 4 m64 blocks a tile
    assert f["steps"] == 2 * 4 * 64 and f["list_tokens"] == 2 * 1024
    r = desk.read_tile_cost(cell, [2, 256])
    # one tile of 512 leaves, 1,024 readers: 16 blocks of 64 x 32 k-steps of 16 leaves; one line a reader
    assert r["steps"] == 16 * 32 and r["adds_lines"] == 1024
    # the useful MACs equal the steps' (no padding where everything is live): 2 sides x T x N x 64
    assert (f["steps"] + r["steps"]) * 64 * 64 * 16 == 2 * 1024 * 512 * 64


def test_the_fold_tile_grows_free_to_64_leaves_densest_first():
    cell = desk.Cell("a", (256, 256), [4 / 256, 1], [1, 4 / 256], 1, 65536)
    t = desk.grow(cell, [16, 16], "fold", desk.zero(), "high", 2)
    assert math.prod(t) >= 64 and t[1] == 16  # the write-dense level 1 first, to its box


def test_the_readout_tile_stops_its_free_phase_at_64_readers():
    cell = desk.Cell("a", (256, 256), [4 / 256, 1], [1, 4 / 256], 1, 65536)
    r = [32, 4]
    assert cell.G * desk.W * desk.p_tile(cell.rp, r) <= 64 < cell.G * desk.W * desk.p_tile(cell.rp, [32, 8])


def test_mask_form_two_is_additive_form_one_multiplicative():
    cell = desk.Cell("s", (16, 16, 16, 16), [0.25] * 4, [0.25] * 4, 1, 65536)
    s = {"fold_tile": [1, 1, 4, 16], "read_tile": [1, 1, 16, 16]}
    m = desk.mask_forms(cell, s)
    assert m["form1"]["bytes_a_token_write"] == 65536 / 64 / 8
    assert m["form2"]["bytes_a_token_write"] == (16 + 16 + 4 + 1) / 8
