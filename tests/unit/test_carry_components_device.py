# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""THE CARRY'S COMPONENTS ON A DEVICE, each at its real signature and alone (docs/specs/kernels/carry.md, carry-supply.md,
carry-readout.md): the supply's listing against a host model of the window's tokens, the fold's expansion against the
fp64 product of its levels in their operands' units (a byte over 255 times its scale), and the image's place round-trip
over a box's leaves. The probe (`tests/unit/fixtures/carry_components_probe.cu`) launches the carry's own header
functions on a case a mode reads from stdin; the host models are here. Compiled by the graph (`tests/BUILD.bazel`'s
`carry_components_probe`), run on the device the build names; no GPU is needed to collect."""
from __future__ import annotations

import pathlib
import random
import struct
import subprocess

import pytest
import torch

from fsla.routing.quant import AMP_LEVELS

pytestmark = pytest.mark.cuda

REPO = pathlib.Path(__file__).resolve().parents[2]
PROBE = REPO / "tests" / "carry_components_probe"

#: FIXED by the carry (csrc/fsla/src/carry/carry_form.cuh): the levels a call carries at most, a fold step's tokens, a
#: slot's tokens, a window's mask words, the bit of a read slot's place the read head sits above (a window of 1,024 tokens)
LEVELS, STEP, SLOT, WORDS, HEAD_SHIFT = 4, 16, 64, 32, 10
SCALES_AT = 272
#: a row's top digit, the format's (`fsla.routing.quant.AMP_LEVELS`, levels.h's `kRowTop`): a byte's value is it over this
TOP = AMP_LEVELS


@pytest.fixture(scope="module")
def probe():
    if not torch.cuda.is_available():
        pytest.skip("the carry's components are launched on a device")
    from hardware import registry

    arch = registry.device_arch(*torch.cuda.get_device_capability())
    built = sorted(registry.built())
    if arch not in built:
        pytest.skip(f"the probe is built for {built}, the build's architectures; this device is {arch}")
    return PROBE


def _run(probe, mode: str, text: str) -> list[str]:
    done = subprocess.run([str(probe), mode], input=text, capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stdout + done.stderr
    assert "LAUNCH_ERROR" not in done.stdout, done.stdout
    return done.stdout.splitlines()


# ---- the supply's listing ----


def _windows() -> list[tuple[list[int], int]]:
    """A window's 32 mask words (a lane a word) and its write head: empty, full, one token, one lane, a lane's word whole,
    every density, the window's edge tokens, and tails more than a slot's 64 (so a head's listing spans several slots)."""
    rng = random.Random(20261202)
    out = [
        ([0] * WORDS, 0),
        ([0xFFFFFFFF] * WORDS, 3),
        ([1] + [0] * 31, 1),
        ([0] * 31 + [0x80000000], 7),
        ([0xFFFFFFFF] + [0] * 31, 2),
        ([0] * 5 + [0xFFFFFFFF] + [0] * 26, 4),
        ([0x80000001] * WORDS, 5),
        ([0xAAAAAAAA] * WORDS, 6),
    ]
    for density in (1, 2, 4, 8, 16, 24, 31):
        for _ in range(3):
            words = [sum(1 << b for b in range(32) if rng.random() * 32 < density) for _ in range(WORDS)]
            out.append((words, rng.randrange(8)))
    return out


def _tokens(words: list[int], head: int) -> list[int]:
    """The window's tokens in rank order (a lane's word's bits in order, the lanes in order): a token `32 lane + bit`, the
    head above bit 10."""
    return [(head << HEAD_SHIFT) | (32 * lane + bit) for lane, w in enumerate(words) for bit in range(32) if w >> bit & 1]


def test_the_supplys_listing_is_the_windows_tokens_in_rank_order(probe):
    cases = _windows()
    text = f"{len(cases)}\n" + "\n".join(" ".join(f"{w:x}" for w in words) + f" {head}" for words, head in cases) + "\n"
    lines = _run(probe, "listing", text)
    assert len(lines) == len(cases)
    for (words, head), line in zip(cases, lines):
        got = [int(x) for x in line.split()]
        want = _tokens(words, head)
        assert got[0] == len(want) == sum(w.bit_count() for w in words)
        assert got[1:] == want, (head, [hex(w) for w in words])


# ---- the fold's expansion ----

#: tile shapes `(bits a level)`, each level of the call's depth (a tile of 6 bits is one block, 7 two shared between the
#: folds, 8 four): every staged width in a row of 272 bytes before the scales (the planner's own bound)
SHAPES = {
    1: [(6,), (7,), (8,)],
    2: [(3, 3), (4, 3), (5, 2), (4, 4), (1, 6), (6, 1)],
    3: [(2, 2, 2), (3, 2, 2), (4, 2, 2), (1, 3, 3), (3, 3, 2)],
    4: [(2, 2, 1, 1), (2, 2, 2, 2), (1, 1, 2, 2), (3, 1, 1, 1), (2, 2, 2, 0 + 1), (1, 2, 1, 3)],
}


def _staged_bytes(bits: int) -> int:
    return 4 if bits < 2 else 1 << bits


def _f32(rng: random.Random) -> float:
    """A positive scale a few orders either side of one, exactly an fp32."""
    return struct.unpack("<f", struct.pack("<f", 2.0 ** rng.uniform(-12, 4) * rng.uniform(1.0, 2.0)))[0]


def _expand_cases() -> list[dict]:
    rng = random.Random(20261203)
    cases = []
    for depth, shapes in SHAPES.items():
        for shape in shapes:
            bits = list(shape) + [0] * (LEVELS - depth)
            assert sum(_staged_bytes(b) for b in shape) <= SCALES_AT, shape
            leaf = sum(bits)
            assert 6 <= leaf <= 8, shape
            for fold in ((0, 1) if leaf >= 7 else (0,)):
                tokens = []
                for _ in range(SLOT):
                    data = [[rng.randrange(256) if rng.random() < 0.9 else 0 for _ in range(1 << b)] for b in bits[:depth]]
                    tokens.append((data, [_f32(rng) for _ in range(depth)]))
                cases.append({"depth": depth, "fold": fold, "bits": bits, "tokens": tokens})
    return cases


def _bf16(word: int) -> tuple[float, float]:
    """A packed bf16x2 word's two values, low then high."""
    return tuple(struct.unpack("<f", struct.pack("<I", (word >> s & 0xFFFF) << 16))[0] for s in (0, 16))


def _digit(bits: list[int], m: int, level: int) -> int:
    """Row `m` of a tile, its digit on `level`: the levels' bits laid most significant first."""
    below = sum(bits[level + 1:])
    return m >> below & ((1 << bits[level]) - 1)


def _expected(case: dict, thread: int, step: int, j: int) -> list[float]:
    """A fold thread's A fragment at (step, share block j): its rows `g` and `g + 8` of the tile, its tokens `2 t`, `2 t +
    1`, `2 t + 8`, `2 t + 9`, each the product of its levels in fp64: its bytes at the row's digits over 255 times its
    scales."""
    bits, depth = case["bits"], case["depth"]
    w, lane = thread // 32, thread % 32
    g, t = lane // 4, lane % 4
    leaf = sum(bits)
    blocks = 1 << max(leaf - 6, 0)
    per_fold = blocks // 2 if blocks >= 2 else 1
    first_block = case["fold"] * per_fold if blocks >= 2 else 0
    out = []
    for reg in range(4):
        row_r, half = reg % 2, reg // 2
        m = (first_block + j) * 64 + 16 * w + g + 8 * row_r
        for lo in range(2):
            token = 16 * step + 2 * t + lo + 8 * half
            data, scales = case["tokens"][token]
            v = 1.0
            for l in range(depth):
                v *= data[l][_digit(bits, m, l)] / TOP * scales[l]
            out.append(v)
    return out


def test_the_expansion_is_the_fp64_product_of_the_staged_levels(probe):
    cases = _expand_cases()
    parts = [str(len(cases))]
    for c in cases:
        #: the digits' unit as the host forms it (`csrc/fsla/src/carry/carry.cu`): `255^-depth`, rounded to fp32 once
        unit = struct.unpack("<I", struct.pack("<f", TOP ** -c["depth"]))[0]
        parts.append(f"{c['depth']} {c['fold']} " + " ".join(map(str, c["bits"])) + f" {unit:x}")
        for data, scales in c["tokens"]:
            parts.append(" ".join(str(b) for level in data for b in level))
            parts.append(" ".join(f"{struct.unpack('<I', struct.pack('<f', s))[0]:x}" for s in scales))
    lines = _run(probe, "expand", "\n".join(parts) + "\n")
    seen = 0
    for line in lines:
        i, thread, s, *words = line.split()
        c = cases[int(i)]
        leaf = sum(c["bits"])
        mb = 2 if leaf >= 8 else 1
        step, j = divmod(int(s), mb)
        got = [x for word in words for x in _bf16(int(word, 16))]
        want = _expected(c, int(thread), step, j)
        for k, (g, e) in enumerate(zip(got, want)):
            #: the product in fp32 (a few roundings), then bf16's: a relative 2^-8 of the exact one
            at = (c["depth"], c["bits"], c["fold"], thread, step, j, k, g, e)
            assert abs(g - e) <= abs(e) * (2.0**-8 + 2.0**-20), at
        seen += 1
    assert seen == sum(128 * 4 * (2 if sum(c["bits"]) >= 8 else 1) for c in cases)


# ---- the image's place ----

#: `(depth, box bits, fold tile bits, read tile bits)` a level: tiles of both sides of different shapes over the one box
PLACES = [
    (1, (8,), (6,), (4,)),
    (1, (7,), (7,), (3,)),
    (2, (5, 5), (3, 3), (2, 4)),
    (2, (4, 5), (4, 2), (1, 5)),
    (3, (3, 3, 4), (2, 2, 2), (1, 3, 2)),
    (3, (4, 3, 3), (2, 2, 3), (4, 0, 3)),
    (4, (3, 3, 2, 2), (2, 2, 1, 1), (1, 2, 2, 0)),
    (4, (2, 3, 3, 2), (2, 2, 2, 0), (2, 3, 1, 2)),
]


def _pad(bits: tuple[int, ...]) -> list[int]:
    return list(bits) + [0] * (LEVELS - len(bits))


def _digits(index: int, widths: list[int]) -> list[int]:
    """`index` cut into digits of `widths` bits, the first level the most significant."""
    out = []
    for w in reversed(widths):
        out.append(index & ((1 << w) - 1))
        index >>= w
    return out[::-1]


def _join(digits: list[int], widths: list[int]) -> int:
    out = 0
    for d, w in zip(digits, widths):
        out = out << w | d
    return out


def test_the_images_place_is_a_bijection_on_the_boxs_leaves_and_round_trips_both_tilings(probe):
    cases = [(d, _pad(box), _pad(fold), _pad(read)) for d, box, fold, read in PLACES]
    rows = [f"{d} " + " ".join(map(str, [*box, *fold, *read])) for d, box, fold, read in cases]
    text = f"{len(cases)}\n" + "\n".join(rows) + "\n"
    lines = _run(probe, "place", text)
    assert len(lines) == len(cases)
    for (depth, box, fold, read), line in zip(cases, lines):
        rows = [int(x) for x in line.split()]
        leaves = 1 << sum(box)
        assert len(rows) == leaves
        assert sorted(rows) == list(range(leaves)), "every leaf of the box has its own row of the image"
        fgrid = [b - f for b, f in zip(box, fold)]
        rgrid = [b - r for b, r in zip(box, read)]
        fleaf, rleaf = sum(fold), sum(read)
        for index, row in enumerate(rows):
            tile, m = divmod(index, 1 << fleaf)
            #: the leaf's digit a level in the box, from the fold's tile (its grid digits) and row (its tile's digits),
            #: then to the read's order
            x = [(a << f) | d for a, f, d in zip(_digits(tile, fgrid), fold, _digits(m, fold))]
            read_tile = _join([v >> r for v, r in zip(x, read)], rgrid)
            inner = _join([v & ((1 << r) - 1) for v, r in zip(x, read)], read)
            assert row == read_tile << rleaf | inner, (depth, box, fold, read, tile, m)
