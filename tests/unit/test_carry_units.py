# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""THE CARRY'S UNITS, on the host (csrc/fsla/src/carry/: carry.cu, carry_fold.cuh, carry_read.cuh;
docs/specs/kernels/carry.md#expansion-form): a coefficient as the kernel forms it -- its bytes' integer pairs, the token's
factor (its scales' product times the digits' unit the host forms), one fused multiply-add, the second pair multiplied in,
narrowed to bf16 -- is the oracle's product of dequantized levels (`tests/oracle/reference.py`'s leaf product) within a
coefficient's share of the carry's rule, a reader's over its reader factor ``r`` (its scales left out of the sums,
docs/specs/kernels/carry-readout.md#scales); and the state after one deposit, from a fresh state or from an entry in the
operands' units, is the fp64 recurrence's in its channels and its mass. Without the unit a coefficient is ``255^D`` times
the oracle's and a carried state mixes the entry's units with the deposits': both fail here. No GPU.

THE MODEL is the kernel's arithmetic transcribed (`coefficient_of`, `scales_product`, the host's unit), bound to the
kernel's text by the lines it transcribes, so a change there is a change here."""
from __future__ import annotations

import re
from pathlib import Path

import torch

from fsla.routing import quant
from tests.oracle import reference
from tests.oracle.tolerances import CARRY_STATE_MAGNITUDE

ROOT = Path(__file__).resolve().parents[2]
CARRY = ROOT / "csrc" / "fsla" / "src" / "carry"

#: one fp32 rounding, and a coefficient's share of the carry's rule (docs/specs/kernels/carry.md#oracle-rule): one bf16
#: round to nearest and twenty fp32 roundings
U = 2.0**-24
COEFFICIENT = 2.0**-8 + 20 * U
#: widths a depth, each level a power of two (the carry's levels)
WIDTHS = ((16,), (16, 8), (4, 8, 16), (8, 4, 4, 2))


def _top() -> int:
    levels_h = (ROOT / "csrc" / "fsla" / "src" / "common" / "plan" / "levels.h").read_text()
    return int(re.search(r"\bkRowTop = (\d+);", levels_h).group(1))


def _f32(x: torch.Tensor) -> torch.Tensor:
    """fp64 to fp32 by one round to nearest: an fp32 product of two fp32 values, formed exactly in fp64 first."""
    return x.double().float()


def unit_of(depth: int) -> float:
    """The digits' unit as the host forms it (carry.cu): ``kRowTop^-1`` a level in fp64, rounded to fp32 once."""
    unit = 1.0
    for _ in range(depth):
        unit /= _top()
    return float(torch.tensor(unit, dtype=torch.float64).float())


def factor_of(scales: list[torch.Tensor], unit: float) -> torch.Tensor:
    """A token's factor as `scales_product` forms it in fp32: its scales multiplied in the kernel's order, the unit last."""
    s = [x.float() for x in scales]
    if len(s) == 1:
        p = s[0]
    elif len(s) == 2:
        p = _f32(s[0].double() * s[1].double())
    else:
        hi = _f32(s[2].double() * s[3].double()) if len(s) == 4 else s[2]
        p = _f32(_f32(s[0].double() * s[1].double()).double() * hi.double())
    return _f32(p.double() * unit)


def coefficient_of(digits: list[torch.Tensor], factor: torch.Tensor) -> torch.Tensor:
    """A coefficient as `coefficient_of` forms it: the bytes multiplied in pairs as integers, the first pair's float
    times the factor by one fused multiply-add (exact, then one rounding), the second pair's float multiplied in,
    narrowed to bf16 by round to nearest."""
    pairs = [digits[i] if i + 1 == len(digits) else digits[i] * digits[i + 1] for i in range(0, len(digits), 2)]
    v = _f32(pairs[0].double() * factor.double())
    if len(pairs) == 2:
        v = _f32(v.double() * pairs[1].double())
    return v.to(torch.bfloat16)


def _blocks(widths, tokens: int, seed: int) -> list[quant.ScaledBlock]:
    g = torch.Generator().manual_seed(seed)
    out = []
    for w in widths:
        x = torch.rand(1, tokens, 1, w, generator=g, dtype=torch.float64).float()
        #: a quarter of the digits exact zeros (a sparse level), the scales a few orders either side of one
        x = x * (torch.rand(x.shape, generator=g) > 0.25) * 2.0 ** torch.randint(-8, 8, (1, tokens, 1, 1), generator=g)
        out.append(quant.ScaledBlock.quantize(x, quant.ROWS))
    return out


def kernel_coefficients(blocks: list[quant.ScaledBlock], widths, unit: float) -> torch.Tensor:
    """``[T, N]`` fp64: every token's coefficient on every leaf (the canonical leaf order), as the kernel forms it."""
    N = 1
    for w in widths:
        N *= w
    leaf = torch.arange(N)
    digits = [b.rows()[0, :, 0].long()[:, (leaf // stride) % w]
              for b, stride, w in zip(blocks, reference.radix_strides(widths), widths)]
    factor = factor_of([b.scale[0, 0] for b in blocks], unit)
    return coefficient_of(digits, factor.unsqueeze(-1)).double()


def oracle_weights(blocks: list[quant.ScaledBlock], widths) -> torch.Tensor:
    """``[T, N]`` fp64: the oracle's leaf product of the dequantized levels."""
    return reference.leaf_product([b.dequantized().double() for b in blocks], widths)[0, :, 0]


def test_the_kernel_text_is_the_model():
    """The lines the model transcribes: the host's unit, the factor's multiply by it on both sides, the expansion's
    form, and the row's top digit the format's."""
    assert _top() == quant.AMP_LEVELS, "the kernels' digit top is the format's"
    host = (CARRY / "carry.cu").read_text()
    assert "unit /= plan::kRowTop;" in host and "a.unit = static_cast<float>(unit);" in host, "a level's unit kRowTop^-1"
    fold, read = (CARRY / "carry_fold.cuh").read_text(), (CARRY / "carry_read.cuh").read_text()
    assert "return ops::load_shared_f32(at) * unit;" in fold
    assert "return (__uint_as_float(s.x) * __uint_as_float(s.y)) * unit;" in fold
    assert "return ((__uint_as_float(s.x) * __uint_as_float(s.y)) * hi) * unit;" in fold
    assert "float v = fmaf(__uint_as_float(pair[0] + kMagicBits), s, bias);" in fold
    assert "if constexpr (kDepth >= 3) v *= __uint_as_float(pair[1] + kMagicBits) - kMagic;" in fold
    assert "scales_product<F::kDepth>(row + f.scales, unit)" in fold, "the fold's factor"
    assert "fold_slot<F, kMB, kDen>(s, f, block, at, word, a.unit);" in fold, "the fold's unit the host's"
    assert "read_facts(f, a.unit, word.count)" in read, "the readout's factor, the host's unit"
    assert "? unit\n                 : 0.0f;" in read, "a reader's factor the unit alone, a pad's zero"
    assert "scales_product" not in read, "the readout reads no scale: its sums leave the reader factor out"


def test_a_coefficient_is_the_oracles_product_of_levels():
    """Every token's coefficient on every leaf, depth 1 to 4, within a coefficient's share of the oracle's product of
    dequantized levels; without the unit it is ``255^D`` times it."""
    for depth, widths in enumerate(WIDTHS, start=1):
        blocks = _blocks(widths, tokens=8, seed=depth)
        want = oracle_weights(blocks, widths)
        got = kernel_coefficients(blocks, widths, unit_of(depth))
        assert ((got - want).abs() <= COEFFICIENT * want.abs()).all(), (widths, (got - want).abs().max())
        assert torch.equal(got == 0, want == 0), "a route not taken is an exact zero"
        digits = kernel_coefficients(blocks, widths, 1.0)
        live = want != 0
        ratio = digits[live] / want[live]
        assert ((ratio / 255.0**depth - 1).abs() < 2 * COEFFICIENT).all(), "a digit-unit coefficient is 255^D the oracle's"


def test_a_read_coefficient_leaves_the_reader_factor_out():
    """A reader's coefficient is its bytes in the digits' unit alone (the factor the readout forms, ``unit``): times the
    reader factor ``r`` (its scales' product, which `fsla.ops.prefill.readout` applies once) it is the oracle's product of
    dequantized levels within a coefficient's share; with the scales multiplied in as well, ``r`` would be applied twice."""
    for depth, widths in enumerate(WIDTHS, start=1):
        blocks = _blocks(widths, tokens=8, seed=200 + depth)
        want = oracle_weights(blocks, widths)
        r = torch.stack([b.scale[0, 0].double() for b in blocks]).prod(0).unsqueeze(-1)
        ones = [torch.ones_like(b.scale[0, 0]) for b in blocks]
        N = want.shape[-1]
        leaf = torch.arange(N)
        digits = [b.rows()[0, :, 0].long()[:, (leaf // stride) % w]
                  for b, stride, w in zip(blocks, reference.radix_strides(widths), widths)]
        got = coefficient_of(digits, factor_of(ones, unit_of(depth)).unsqueeze(-1)).double()
        assert ((got * r - want).abs() <= COEFFICIENT * want.abs()).all(), widths
        twice = kernel_coefficients(blocks, widths, unit_of(depth)) * r
        live = want != 0
        assert not ((twice - want).abs() <= COEFFICIENT * want.abs())[live].all(), "r applied twice is caught"


def _deposit(blocks, widths, v: torch.Tensor, entry: torch.Tensor | None, unit: float) -> torch.Tensor:
    """``[N, C + 1]``: the state after one token's deposit as the fold holds it -- each leaf-channel its entry (loaded
    exactly) plus the bf16 coefficient times the bf16 value (an exact product) in one fp32 add; the mass the entry's plus
    the coefficient (the den's sum of the bf16 coefficients)."""
    c = kernel_coefficients(blocks, widths, unit)[0]
    deposit = torch.cat((c.unsqueeze(-1) * v.double().unsqueeze(0), c.unsqueeze(-1)), dim=-1).float()
    return deposit.double() if entry is None else _f32(entry.float().double() + deposit.double()).double()


def test_the_state_after_one_deposit_is_the_recurrences():
    """One token's deposit onto a fresh state and onto an entry in the operands' units: every leaf's channels and mass
    within the carry's state share of their operand magnitude (``|entry| + w |v|``, the rule's `CARRY_STATE_MAGNITUDE`) of
    the fp64 recurrence's state (`reference.inter_reference`); a digit-unit deposit fails it, fresh and carried."""
    g = torch.Generator().manual_seed(20261202)
    C = 8
    for depth, widths in enumerate(WIDTHS, start=1):
        blocks = _blocks(widths, tokens=1, seed=100 + depth)
        levels = tuple(b.dequantized().double() for b in blocks)
        v = torch.randn(1, 1, 1, C, generator=g).to(torch.bfloat16)
        N = oracle_weights(blocks, widths).shape[-1]
        w = oracle_weights(blocks, widths)[0]
        #: an entry of the deposits' order of magnitude, as a carried call's state is
        entry = torch.randn(N, C + 1, generator=g, dtype=torch.float64) * w.abs().max()
        entry[:, C] = entry[:, C].abs()
        for start in (None, entry):
            state_in = None if start is None else start.float().double().view(1, 1, N, C + 1)
            _, _, want = reference.inter_reference(levels, levels, v.double(), widths, 1, state_in=state_in)
            want = want[0, 0]
            magnitude = w.unsqueeze(-1) * torch.cat((v.double().abs()[0, 0, 0], torch.ones(1, dtype=torch.float64)))
            if start is not None:
                magnitude = magnitude + start.float().double().abs()
            got = _deposit(blocks, widths, v[0, 0, 0], start, unit_of(depth))
            assert ((got - want).abs() <= CARRY_STATE_MAGNITUDE * magnitude).all(), (widths, start is None)
            digits = _deposit(blocks, widths, v[0, 0, 0], start, 1.0)
            assert not ((digits - want).abs() <= CARRY_STATE_MAGNITUDE * magnitude).all(), "a digit-unit deposit is caught"
