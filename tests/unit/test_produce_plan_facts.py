"""THE PRODUCER'S PLAN FACTS ON BOTH SIDES OF THE CALL (fsla/ops/produce.py): the rows' tile-major grains are the planner's
(common/plan/levels.h) -- this reads the header and holds the Python's names equal to them, so a plan edit on one side fails
here, with no device and no build, rather than as a refused call on a card -- and the call refuses an activation the kernel
does not solve, by name. The producer's kernel is not built, so no kernel header binds the solve's codes.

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
