"""The port's proofs: cta_carve.h's static_asserts, test_prefill_carve.py's hand-worked CASES, test_cta_carve.py's
cases and least-fetch property.
Run: python3 -m pytest -q test_carve.py"""
from __future__ import annotations

import itertools

import pytest
from carve import prefill_carve

S, W = 1, 256


def one(widths, write, read):
    out = prefill_carve(widths, write, [read])
    for k in ("read_group_bits", "read_size_bits", "read_set_leaves", "read_sets", "read_density"):
        out[k] = out[k][0]
    return out


def test_the_headers_proof_cell():
    c = one([8, 8], [4, 256], [256, 4])
    assert c["carve_bits"] == [5, 4] and c["write_order"][0] == 0 and c["read_order"][0] == 1 and c["unit_ctas"] == 16


def _case(widths, write, read, carve, wg, rg, split, fold, fs, rs, counts):
    return widths, write, read, (carve, wg, rg, split, fold, fs, rs, counts)


CASES = [
    _case([8, 8], [5, 256], [256, 1], [32, 16], [4, 256], [256, 1], 0, [16, 16], (64, 4), (32, 16), (128, 16, 8)),
    _case([8, 8], [1, 256], [256, 1], [32, 16], [1, 256], [256, 1], 0, [16, 16], (16, 16), (32, 16), (128, 16, 8)),
    _case([8, 8], [5, 256], [256, 5], [32, 16], [4, 256], [256, 4], 0, [16, 16], (64, 4), (128, 4), (128, 16, 8)),
    _case([8, 8], [256, 1], [1, 256], [16, 32], [256, 1], [1, 256], 1, [16, 16], (16, 16), (32, 16), (128, 16, 8)),
    _case([8, 8], [256, 256], [256, 256], [32, 16], [256, 256], [256, 256], 0, [16, 16], (256, 1), (512, 1), (128, 128, 1)),
    _case([8, 8, 8], [5, 256, 256], [256, 1, 256], [4, 1, 128], [4, 256, 256], [256, 1, 256], 0, [2, 1, 128], (256, 1), (512, 1), (32768, 512, 64)),
    _case([8, 8, 8, 8], [5, 256, 5, 256], [256, 1, 256, 1], [8, 4, 4, 4], [4, 256, 4, 256], [256, 1, 256, 1], 0, [4, 4, 4, 4], (256, 1), (32, 16),
          (8388608, 4096, 2048)),
    _case([8, 8], [128, 256], [256, 1], [128, 4], [128, 256], [256, 1], 0, [64, 4], (256, 1), (128, 4), (128, 64, 2)),
    _case([8], [5], [256], [256], [16], [256], 0, [128], (16, 8), (256, 1), (1, 1, 1)),
    _case([4, 4], [64, 256], [256, 16], [16, 16], [4, 16], [16, 1], 0, [8, 16], (64, 2), (16, 16), (1, 1, 1)),
    _case([4], [64], [256], [16], [8], [16], 0, [8], (8, 1), (16, 1), (1, 1, 1)),
]


@pytest.mark.parametrize("widths, write, read, want", CASES)
def test_the_owners_cases(widths, write, read, want):
    o = one(widths, write, read)
    got = ([1 << b for b in o["carve_bits"]], [1 << b for b in o["write_group_bits"]], [1 << b for b in o["read_group_bits"]],
           o["split_level"], [1 << b for b in o["fold_bits"]], (o["fold_set_leaves"], o["fold_sets"]),
           (o["read_set_leaves"], o["read_sets"]), (o["ctas_per_head"], o["unit_ctas"], o["units_per_head"]))
    assert got == want


A, B, C = ([8], [S], [W]), ([8], [W], [S]), ([8], [W], [W])


def _join(*lv):
    return [sum((x[i] for x in lv), []) for i in range(3)]


@pytest.mark.parametrize("groups, sizes", [(_join(A, B), [32, 16]), (_join(B, A), [16, 32]), (_join(C, C), [32, 16]),
                                           (_join(A, B, C), [2, 1, 256]), (_join(A, B, A, B), [8, 4, 4, 4]),
                                           (_join(([8], [5], [W]), B), [32, 16]), (_join(([8], [S], [S]), C), [2, 256])])
def test_the_hand_cases(groups, sizes):
    assert [1 << b for b in one(*groups)["carve_bits"]] == sizes


def test_read_heads_alike_pull_the_carve():
    calls = [([8, 8], [1, 256], [[32, 1]] * h) for h in (1, 2, 4, 8)] + [([8, 8], [4, 256], [[256, 4]] * h) for h in (1, 4)]
    assert [prefill_carve(*c)["carve_bits"] for c in calls] == [[3, 6], [4, 5], [4, 5], [5, 4], [5, 4], [5, 4]]


def test_a_heads_set_is_raised_along_its_own_densest_level():
    o = prefill_carve([8, 8], [1, 1], [[1, 4], [32, 1]])
    assert (o["carve_bits"], o["read_order"], o["read_group_bits"], o["read_set_leaves"]) == ([5, 4], [1, 0], [[0, 4], [5, 0]], [16, 32])


def _left(sizes, carve):
    return 2 ** sum(max(0, s - c) for s, c in zip(sizes, carve))


@pytest.mark.parametrize("depth", [2, 3])
def test_least_fetches_over_sizes_1_4_32_256(depth):
    sizes = (0, 2, 5, 8)
    carves = [c for c in itertools.product(range(9), repeat=depth) if sum(c) == 9]
    for w in itertools.product(sizes, repeat=depth):
        for r in itertools.product(sizes, repeat=depth):
            o = one([8] * depth, [1 << b for b in w], [1 << b for b in r])
            got = _left(w, o["carve_bits"]) + _left(r, o["carve_bits"])
            assert got == min(_left(w, c) + _left(r, c) for c in carves)
