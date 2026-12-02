"""THE PRODUCER'S PLAN FACTS ON BOTH SIDES OF THE CALL (fsla/ops/produce.py's `launch`, csrc/fsla/src/produce/produce.cu's
`produce_forward`): the call hands the kernel integers whose meaning is the C++'s -- the solve's codes (solve.cuh's
`Activation`), a mask's slot (`row * kMaxLevels + level`), the live counts' size (`kMaxRows * kMaxLevels`) and the rows'
tile-major grains (common/plan/levels.h) -- and this reads the headers and holds the Python's names equal to them, so a
plan edit on one side fails here, with no device and no build, rather than as a refused call on a card; and the call's
own refusal of an activation the kernel does not solve, by name.

Symbols: none beyond the headers' names.
"""
from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

from fsla.ops import produce
from fsla.routing import quant

SRC = Path(__file__).resolve().parents[2] / "csrc" / "fsla" / "src"


def _constant(header: str, name: str) -> int:
    """`name`'s value in `header`: a literal, or a sum or product of the header's other constants."""
    found = re.search(rf"\b{name}\s*=\s*([^,;]+)[,;]", (SRC / header).read_text())
    assert found, f"{header} defines {name}"
    return _value(ast.parse(found.group(1).strip(), mode="eval").body, header)


def _value(node: ast.expr, header: str) -> int:
    if isinstance(node, ast.Constant) and isinstance(node.value, int):
        return node.value
    if isinstance(node, ast.Name):
        return _constant(header, node.id)
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Mult)):
        left, right = _value(node.left, header), _value(node.right, header)
        return left + right if isinstance(node.op, ast.Add) else left * right
    raise AssertionError(f"{header}: a plan constant is a literal, a sum or a product, got {ast.dump(node)}")


def test_the_solve_codes_are_solve_cuh_activation_order():
    text = (SRC / "produce" / "solve.cuh").read_text()
    enum = re.search(r"enum Activation\s*:\s*\w+\s*\{([^}]*)\}", text)
    assert enum, "solve.cuh declares `enum Activation`"
    order = {m.split("=")[0].strip(): i for i, m in enumerate(enum.group(1).split(","))}
    assert order.get("kSoftmax") == 0 and "= 0" in enum.group(1), "the codes count from kSoftmax = 0"
    tags = {("softmax", None): order["kSoftmax"], ("entmax", 1.5): order["kEntmax15"], ("entmax", 2.0): order["kEntmax2"]}
    assert tags == produce._CODES
    assert len(produce._CODES) == order["kActivations"], "every solve the kernel serves has its tag"
    assert produce._TIED < 0, "a tied read entry is below every code (produce.cu's `code_of`)"


def test_the_plan_bounds_are_produce_cuh_s():
    assert _constant("produce/produce.cuh", "kMaxLevels") == produce._MAX_LEVELS
    assert _constant("produce/produce.cuh", "kMaxRows") == produce._MAX_ROWS


def test_the_row_grains_are_levels_h_s():
    assert _constant("common/plan/levels.h", "kRowTileTokens") == quant.TILE_TOKENS
    assert _constant("common/plan/levels.h", "kRowBlockDigits") == quant.BLOCK_DIGITS
    assert _constant("common/plan/levels.h", "kRowBlockBytes") == quant.TILE_TOKENS * quant.BLOCK_DIGITS
    assert _constant("common/plan/levels.h", "kRowTop") == quant.AMP_LEVELS


def test_the_call_refuses_an_activation_the_kernel_does_not_solve_by_name():
    from fsla.routing.types import OpaqueActivation, entmax, softmax, tied

    assert [produce._code(a) for a in (softmax(), entmax(1.5), entmax(2.0))] == [0, 1, 2]
    assert produce._code(tied()) == produce._TIED
    with pytest.raises(ValueError, match="solves softmax and entmax at alpha 1.5 and 2"):
        produce._code(OpaqueActivation())
