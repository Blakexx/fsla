# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""DECODE'S TOUCHED SET AS THE STEP ENUMERATES IT (docs/internals/decode/decode_kernel.md#terms, #exact), mirrored on the host: the
D + 1 terms over the storage levels -- the write term `prod W` and read term `t`'s `prod_{k < t-1} (U & W) x (U & ~W)_{t-1} x
prod_{k > t-1} U` -- cover the union of the write side's and the read heads' leaf supports EXACTLY ONCE, at the atom grain
(an inner level's 16-digit runs) with each atom's live leaves; and a unit's split by `ceil(2^32 / n)` is exact over the
whole contract, and a ticket split by the host's divisor is exact below 2^31. No GPU."""
from __future__ import annotations

import itertools
import random

import pytest


def _kind(t: int, k: int) -> str:
    """`Step::kind_of`: a term's list kind on storage level `k`."""
    return "W" if t == 0 else "UW" if k < t - 1 else "UnW" if k == t - 1 else "U"


def _masks(kind: str, w: set[int], u: set[int], width: int) -> list[int]:
    keep = {"W": w, "UW": u & w, "UnW": u - w, "U": u}[kind]
    return [d for d in range(width) if d in keep]


def _split(q: int, n: int) -> tuple[int, int]:
    """`Step::resolve`'s split: the quotient as the high word of `q x ceil(2^32 / n)` (a low word and a high bit), the
    remainder by a multiply-subtract, all in 32 bits."""
    mlo = (0xFFFFFFFF // n + 1) & 0xFFFFFFFF if n >= 2 else 0
    mhi = 1 if n == 1 else 0
    quo = ((q * mlo) >> 32) + q * mhi
    return quo, q - quo * n


def _touched(widths, w_sides, r_sides):
    """Every (atom, leaf) the terms enumerate, with the term each came from. `widths`, `w_sides[k]` and `r_sides[g][k]`
    are by storage level (outermost first); a unit is an outer digit tuple and an inner run, the inner list a word a run
    (its number above its 16-bit kind mask, `Step::make_lists`), the unit's live leaves that mask. A unit is split
    innermost first, `D - 1` splits: the outermost level's digit is the quotient left."""
    D = len(widths)
    u_sides = [set().union(*(r[k] for r in r_sides)) for k in range(D)]
    out = []
    for t in range(D + 1):
        outer = [_masks(_kind(t, k), w_sides[k], u_sides[k], widths[k]) for k in range(D - 1)]
        inner = _masks(_kind(t, D - 1), w_sides[D - 1], u_sides[D - 1], widths[D - 1])
        runs = sorted({d // 16 for d in inner})
        words = [r << 16 | sum(1 << (d % 16) for d in inner if d // 16 == r) for r in runs]
        lists = [*outer, words]
        units = 1
        for lst in lists:
            units *= len(lst)
        for u in range(units):
            q, idx = u, [0] * D
            for k in range(D - 1, 0, -1):
                q, idx[k] = _split(q, len(lists[k]))
            assert q < len(lists[0]), "a unit under its term's units leaves its outermost digit as the quotient"
            idx[0] = q
            digits = [lists[k][idx[k]] for k in range(D - 1)]
            word = lists[D - 1][idx[D - 1]]
            run, live = word >> 16, word & 0xFFFF
            for leaf in range(16):
                if live >> leaf & 1:
                    out.append((t, (*digits, run * 16 + leaf)))
    return out


@pytest.mark.parametrize("seed", range(24))
def test_the_terms_cover_the_union_of_supports_exactly_once(seed):
    rng = random.Random(seed)
    D = rng.randint(1, 4)
    #: the leaf space at most 2^16 leaves, so the host enumerates it whole
    widths = [1 << rng.choice((4, 5, 6) if D <= 2 else (4, 5) if D == 3 else (4,)) for _ in range(D)]
    G = rng.choice((1, 2, 4))

    def side():
        densities = [rng.choice((0.0, 0.1, 0.5, 1.0)) for _ in widths]
        return [{d for d in range(b) if rng.random() < p} for b, p in zip(widths, densities, strict=True)]

    w_sides, r_sides = side(), [side() for _ in range(G)]
    got = _touched(widths, w_sides, r_sides)
    leaves = [leaf for _, leaf in got]
    assert len(leaves) == len(set(leaves)), "a leaf is enumerated once"
    written = {leaf for leaf in itertools.product(*w_sides)}
    read = set().union(*(set(itertools.product(*r)) for r in r_sides))
    union = {leaf for leaf in itertools.product(*(set(range(b)) for b in widths))
             if all(leaf[k] in (w_sides[k] | set().union(*(r[k] for r in r_sides))) for k in range(D))}
    assert written | read <= set(leaves) <= union
    assert {leaf for t, leaf in got if t == 0} == written, "the write term is the written leaves, and only it writes"


def test_a_unit_split_by_its_inverse_is_exact_over_the_contract():
    """`q (n - 1) < 2^32` holds at every split the step makes: the innermost's `q` under 2^28 with n <= 16 runs, an outer
    split's under the product of the levels outside it with n <= 256 (docs/internals/decode/decode_kernel.md#exact)."""
    for n in [1, 2, 3, 5, 7, 15, 16, 17, 100, 255, 256]:
        bound = (1 << 28) if n <= 16 else (1 << 24)
        for q in [0, 1, n - 1, n, n + 1, bound - 1, bound - 2, bound // 2 + 1, *random.Random(n).sample(range(bound), 200)]:
            assert _split(q, n) == divmod(q, n), (q, n)


def test_the_bound_holds_at_the_widest_contract():
    """At D = 4 and every level 256 wide, each split's largest `q` times `n - 1` stays under 2^32 (the outermost level
    takes no split: its digit is the quotient left)."""
    widths = [256] * 4
    runs = widths[-1] // 16
    lengths = [*widths[:-1], runs]
    q_max = 1
    for n in lengths:
        q_max *= n
    for k in range(3, 0, -1):
        n = lengths[k]
        assert (q_max - 1) * (n - 1) < 1 << 32, k
        q_max //= n


def _divisor(d: int) -> tuple[int, int, int]:
    """`decode::divisor_of`: Granlund and Montgomery's round-up multiplier for a 31-bit numerator, `(m, s, one)`."""
    if d <= 1:
        return 0, 0, 1
    ell = (d - 1).bit_length()
    return ((1 << (31 + ell)) + d - 1) // d, ell - 1, 0


def _divide(n: int, div: tuple[int, int, int]) -> int:
    """`decode::detail::divide`: `(umulhi(n, m) >> s) + n x one`, in 32 bits."""
    m, s, one = div
    assert m < 1 << 32
    return (((n * m) >> 32) >> s) + n * one


def test_a_ticket_split_by_the_hosts_divisor_is_exact_below_2_31():
    """The visit's write head, sequence and head are split from its ticket by the host's divisors
    (docs/internals/decode/decode.md#decodeparams): exact for every numerator under 2^31, every divisor the queue allows."""
    rng = random.Random(7)
    top = (1 << 31) - 1
    for d in [1, 2, 3, 5, 7, 16, 63, 64, 65, 255, 1000, 4095, 65537, (1 << 29) - 1, *rng.sample(range(2, 1 << 29), 40)]:
        div = _divisor(d)
        for n in [0, 1, d - 1, d, d + 1, top, top - 1, top - d, *rng.sample(range(top), 60)]:
            assert _divide(n, div) == n // d, (n, d)

