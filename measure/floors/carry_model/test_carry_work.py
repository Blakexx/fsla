"""THE CARRY'S WORK FUNCTION AGAINST THE DESK MODEL (csrc/fsla/src/common/plan/carry_work.h,
docs/internals/common/plan/carry_work.md): `plan_tool --carry-carve` runs the C++ search, a box's solve and a tile's
price on every cell of `desk.cells()` and refine.py's d_v 32 cell, in every form the desk prices (each supply with the
per-level pass's range words; the refined supply also with no mask pass), and each answer is the desk's: the box, the folds' half, both tiles and the binding stream exactly; the binding cycles, every stream and count of
every side within TOLERANCE; the call's floor the desk's `call_us` times the wave tail; the device's tile tables the
work function's own.
Run: python3 -m pytest -q test_carry_work.py (the gate's //measure/floors:carry_model_test builds the tool)"""
from __future__ import annotations

import contextlib
import json
import math
import subprocess
from pathlib import Path

import desk
import pytest

#: desk's globals and tile costs as desk states them: refine.py re-points the costs at its import, undone here, so every
#: form is applied for its own test and restored after
_DESK = {k: getattr(desk, k) for k in ("DV", "STEP", "B_READ", "CTA", "FOLD_CAP", "fold_tile_cost", "read_tile_cost")}
import refine  # noqa: E402

for _k, _v in _DESK.items():
    setattr(desk, _k, _v)

HERE = Path(__file__).resolve().parent
TOOL = HERE.parents[2] / "csrc" / "fsla" / "plan_tool"
#: the work function's sums run over a narrower span, renormalized, in 16-term chunks; the desk takes each term by its log-gammas:
#: 5.8e-12 is the largest relative difference of any number over every cell and form (`match_table`); the bound stated is 1e-9
TOLERANCE = 1e-9
SUPPLY = {"self": 0, "self_low": 1, "staged": 2, "refined": 3}
MAPPING = {"square": 0, "line": 1}
#: the mask's two forms (desk.MASK_FORMS), `CarryMask`'s numbers
MASK = {"per_level": 0, "no_pass": 1}
#: the desk's coefficient form a supply is priced with (refine.py's costs take none)
COEF = {"self": "high", "self_low": "low", "staged": "staged", "refined": "staged"}
#: every form the desk prices: desk.py's (its own coefficients, the low and the staged), layouts.py's caps, refine.py's
#: two mappings
FORMS = [("self", "square", None), ("self_low", "square", None), ("staged", "square", 64), ("staged", "square", 256),
         ("refined", "square", None), ("refined", "line", None)]
STREAMS = ("tensor", "smem", "issue", "drain", "l2")
COUNTS = ("steps", "lists", "list_tokens", "adds_lines", "supply_issue")


def _cells():
    out = [(name, cell, 64) for name, cell, _ in desk.cells()]
    _, c, _ = next(x for x in desk.cells() if x[0].startswith("design:"))
    out.append(("design at d_v 32", desk.Cell("design at d_v 32", c.widths, c.wp, c.rp, 1, c.T), 32))
    return out


CELLS = _cells()


@contextlib.contextmanager
def form(supply, mapping, dv, cap):
    """desk priced in a form: refine.py's channel share (the step, B, the budget, the fold cap a half of it), refine's or
    desk's own tile costs, a fold cap where layouts.py sets one; the mask's form is `best_box`'s and `solve`'s argument."""
    saved, saved_mapping = {k: getattr(desk, k) for k in _DESK}, refine.MAPPING
    try:
        refine.set_dv(dv)
        if supply == "refined":
            desk.fold_tile_cost, desk.read_tile_cost, refine.MAPPING = refine.fold_cost, refine.read_cost, mapping
        else:
            desk.fold_tile_cost, desk.read_tile_cost = _DESK["fold_tile_cost"], _DESK["read_tile_cost"]
        if cap is not None:
            desk.FOLD_CAP = cap
        yield desk.FOLD_CAP
    finally:
        for k, v in saved.items():
            setattr(desk, k, v)
        refine.MAPPING = saved_mapping


def _256ths(p):
    out = [round(x * 256) for x in p]
    assert [x / 256 for x in out] == list(p), "a cell's density is a whole number of 256ths"
    return out


def spec(cell, dv, supply, mapping, mask, cap, box=None, tiles=None):
    """The tool's text of a call: the cell, its arm (one write head of `dv` channels), the form; a box to solve, tiles to
    price."""
    nums = [cell.G, cell.T, dv, desk.CTA, dv, 1, desk.storage_inner(cell)]
    parts = [cell.widths, _256ths(cell.wp), _256ths(cell.rp), nums, [SUPPLY[supply], MAPPING[mapping], MASK[mask], cap]]
    parts += [box] if box is not None else []
    parts += list(tiles) if tiles is not None else []
    return "/".join(",".join(map(str, p)) for p in parts)


def run(specs):
    done = subprocess.run([str(TOOL), "--carry-carve", ";".join(specs)], capture_output=True, text=True, timeout=600)
    assert done.returncode == 0, done.stderr
    out = [json.loads(line) for line in done.stdout.splitlines()]
    assert len(out) == len(specs)
    return out


def rel(a, b):
    return abs(a - b) / max(abs(a), abs(b)) if a != b else 0.0


def worst(py, cc):
    """The largest relative difference of a side's streams and counts."""
    return max(rel(cc[k], py[k]) for k in STREAMS + COUNTS)


def check_solve(cell, py, cc):
    """A box solved, the desk's (`desk.solve`'s dict) against the tool's: shapes and stream exact, numbers within
    TOLERANCE. Returns the largest relative difference seen."""
    assert (cc["box"], cc["fold_box"], cc["fold_tile"], cc["read_tile"]) == \
        (py["box"], py["fold_box"], py["fold_tile"], py["read_tile"])
    stream, cycles, _ = desk.binding(py["total"], cell)
    assert cc["binding"] == stream
    seen = max([rel(cc["cycles"], cycles)] + [worst(py[k], cc[k]) for k in ("fold", "read", "publish", "total")])
    assert seen <= TOLERANCE
    assert cc["read"]["kmax"] == py["read"]["kmax"] and cc["read"]["f16"] == py["read"]["f16"]
    return seen


def check_call(cell, py_solve, cc):
    """The call's floor: the desk's `call_us` is a write head's CTA-windows spread over every SM; the work function's runs
    them in waves, so each of the CTA's own rows is the desk's times the waves' SMs over the CTAs, the device's rows the
    desk's."""
    py = desk.call_us(cell, py_solve)
    call = cc["call"]
    assert call["ctas"] == cell.ctas and call["windows"] == math.ceil(cell.T / desk.W)
    waves = math.ceil(cell.ctas / desk.SMS)
    assert call["waves"] == waves
    tail = waves * desk.SMS / cell.ctas
    want = {k: py["rows"][k] * (tail if k in desk.STREAMS else 1.0) for k in py["rows"]}
    for k, v in want.items():
        assert rel(call["rows"][k], v) <= TOLERANCE, k
    assert call["binding"] == max(want, key=want.get)
    assert rel(call["us"], max(want.values())) <= TOLERANCE


#: the searches the test holds: every form with the per-level pass (the 72, `match_table`), and the refined supply's two
#: mappings with no pass
SEARCHES = [(s, m, c, "per_level") for s, m, c in FORMS] + \
    [(s, m, c, "no_pass") for s, m, c in FORMS if s == "refined"]


@pytest.mark.parametrize("supply, mapping, cap, mask", SEARCHES)
def test_the_search_is_the_desks_best_box_on_every_cell(supply, mapping, cap, mask):
    specs, want = [], []
    for name, cell, dv in CELLS:
        with form(supply, mapping, dv, cap) as fold_cap:
            want.append((cell, desk.best_box(cell, coef=COEF[supply], mask=mask)))
            specs.append(spec(cell, dv, supply, mapping, mask, fold_cap))
    for (cell, py), cc, (name, _, dv) in zip(want, run(specs), CELLS):
        with form(supply, mapping, dv, cap):
            check_solve(cell, py, cc)
            check_call(cell, py, cc)
        assert cc["search"]["tables_agree"], name
        assert cc["search"]["boxes"] == len(list(desk.boxes(cell))), name


def test_a_given_box_is_solved_as_the_desk_solves_it():
    """A box the search does not pick (its first), and desk.run()'s other rows: the low coefficients and no mask pass on
    the best box."""
    specs, want = [], []
    for name, cell, dv in CELLS[:-1]:
        with form("self", "square", dv, None) as cap:
            first = list(next(iter(desk.boxes(cell))))
            best = desk.best_box(cell)["box"]
            for supply, mask, box in (("self", "per_level", first), ("self_low", "per_level", best), ("self", "no_pass", best)):
                want.append((cell, desk.solve(cell, box, coef=COEF[supply], mask=mask)))
                specs.append(spec(cell, dv, supply, "square", mask, cap, box=box))
    for (cell, py), cc in zip(want, run(specs)):
        check_solve(cell, py, cc)
        assert cc["search"]["tables_agree"]


@pytest.mark.parametrize("mask", desk.MASK_FORMS)
@pytest.mark.parametrize("supply, mapping, cap", FORMS)
def test_a_tile_is_priced_as_the_desk_prices_it(supply, mapping, cap, mask):
    """test_desk.py's cells and tiles: the dense cell's fold [1, 256] and readout [2, 256], the four-level sparse cell's
    fold [1, 1, 4, 16] and readout [1, 1, 16, 16] (rows of 64 bytes, under a line); the design cell's (one level a side
    masked), fold [2, 128] and readout [8, 64]; the sparse (256, 256) cell's fold [1, 256] and readout [2, 256] (a masked
    range past a load's lanes); each in both mask forms."""
    dense = desk.Cell("d", (256, 256), [1, 1], [1, 1], 1, 65536)
    sparse = desk.Cell("s", (16, 16, 16, 16), [0.25] * 4, [0.25] * 4, 1, 65536)
    alt = desk.Cell("a", (256, 256), [4 / 256, 1], [1, 4 / 256], 1, 65536)
    wide = desk.Cell("w", (256, 256), [4 / 256] * 2, [4 / 256] * 2, 1, 65536)
    cases = [(dense, [2, 256], [1, 256], [2, 256]), (sparse, [1, 2, 16, 16], [1, 1, 4, 16], [1, 1, 16, 16]),
             (alt, [4, 128], [2, 128], [8, 64]), (wide, [2, 256], [1, 256], [2, 256])]
    specs, want = [], []
    with form(supply, mapping, 64, cap) as fold_cap:
        for cell, box, f, r in cases:
            coef = COEF[supply]
            want.append((desk.fold_tile_cost(cell, f, coef, mask), desk.read_tile_cost(cell, r, coef, mask)))
            specs.append(spec(cell, 64, supply, mapping, mask, fold_cap, box=box, tiles=(f, r)))
    for (fold, read), cc in zip(want, run(specs)):
        assert worst(fold, cc["fold"]) <= TOLERANCE and worst(read, cc["read"]) <= TOLERANCE


def test_the_ruled_box_holds_the_storage_innermost_level_16_digits():
    """The 8-read-head alternating cell: its storage-innermost level is level 0 (eight heads read it dense), so its box
    of 128 x 4 holds the rule; level 1 innermost instead, a box must hold 16 digits there."""
    _, cell, _ = CELLS[1]
    assert desk.storage_inner(cell) == 0
    with form("refined", "square", 64, None) as cap:
        text = spec(cell, 64, "refined", "square", "per_level", cap).split("/")
        nums = text[3].split(",")
        nums[6] = "1"
        text[3] = ",".join(nums)
        moved, = run(["/".join(text)])
    assert moved["box"][1] >= 16 and moved["search"]["boxes"] == 5


def test_a_digit_by_its_magic_is_exact():
    """carry_work.h's codes (`carry_digits`, `carry_magic`): a digit is `(n x magic) >> 16`; for every radix 1 to 9 its
    magic ceil(2^16 / radix) -- and one past it, the device's where the radix is a power of two -- gives every quotient
    below 2^16 / 8 (a code is below 9^4, a lattice's node below 3^4)."""
    for radix in range(1, 10):
        magic = -(-(1 << 16) // radix)
        for m in (magic, magic + 1) if radix & (radix - 1) == 0 else (magic,):
            assert all((n * m) >> 16 == n // radix for n in range((1 << 16) // 8)), (radix, m)


def match_table():
    """The model-match table: a row a (form, cell) of the search (SEARCHES), the desk's best box and binding against the tool's, the
    largest relative difference of any number, the call's microseconds (the desk's spread, the tool's in waves)."""
    lines = ["| form | cell | box | fold tile | read tile | binding | desk cycles | C++ cycles | max rel diff | desk us | C++ us |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for supply, mapping, cap, mask in SEARCHES:
        specs, want = [], []
        for name, cell, dv in CELLS:
            with form(supply, mapping, dv, cap) as fold_cap:
                want.append((name, cell, dv, desk.best_box(cell, coef=COEF[supply], mask=mask)))
                specs.append(spec(cell, dv, supply, mapping, mask, fold_cap))
        label = supply + (f" {mapping}" if supply == "refined" else "") + (f" cap {cap}" if cap else "") + \
            (" no pass" if mask == "no_pass" else "")
        for (name, cell, dv, py), cc in zip(want, run(specs)):
            with form(supply, mapping, dv, cap):
                seen = check_solve(cell, py, cc)
                stream, cycles, _ = desk.binding(py["total"], cell)
                us = desk.call_us(cell, py)["us"]
            x = "x".join
            lines.append(f"| {label} | {name} | {x(map(str, py['box']))} | {x(map(str, py['fold_tile']))} | "
                         f"{x(map(str, py['read_tile']))} | {stream} | {cycles:.3f} | {cc['cycles']:.3f} | {seen:.1e} | "
                         f"{us:.1f} | {cc['call']['us']:.1f} |")
    return "\n".join(lines)


if __name__ == "__main__":
    import sys

    TOOL = Path(sys.argv[1]) if len(sys.argv) > 1 else TOOL
    print(match_table())
