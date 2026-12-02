# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""THE PRODUCER'S SOLVE ON THE HOST (measure/floors/produce_solve.py; docs/specs/kernels/producer.md#owed): its
constants held to solve.cuh's, its quad merge a sort, each row's threshold the exact entmax threshold at every width
class and both alphas, a warp's passes its slowest row's, the layer's weights its own, and a cell's passes counting
every warp the launch runs. No GPU: the device's check is tests/unit/test_produce_solve_device.py."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest
from fsla_devtools.cells import facts

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "measure" / "floors"))

import produce_solve  # noqa: E402
import produce_work  # noqa: E402

sys.path.insert(0, str(ROOT))

from tests.unit.test_produce_plan_facts import _constant  # noqa: E402

PERF_CELL = "layer-alt-entmax1.5-256x256-T65536-h4"


def _float(header: str, name: str) -> float:
    found = re.search(rf"\b{name}\s*=\s*([-0-9.e]+)f;", (ROOT / "csrc" / "fsla" / "src" / header).read_text())
    assert found, f"{header} defines {name}"
    return float(found.group(1))


def test_its_constants_are_the_kernels():
    assert _constant("produce/solve.cuh", "kCap") == produce_solve.CAP
    assert _constant("produce/solve.cuh", "kBins") == produce_solve.BINS
    assert _constant("produce/produce.cuh", "kGroupTokens") == produce_solve.GROUP_TOKENS
    assert _constant("produce/produce.cuh", "kTileTokens") == produce_solve.TILE_TOKENS
    stops = (("kSettle15", produce_solve.SETTLE15), ("kSettle2", produce_solve.SETTLE2), ("kPad", produce_solve.PAD))
    for name, value in stops:
        assert np.float32(_float("produce/solve.cuh", name)) == value, name


def test_the_quad_merge_is_a_sort():
    """Four lanes' descending runs of four, merged by the shuffle network as written, are the sixteen in descending order."""
    rng = np.random.default_rng(3)
    runs = -np.sort(-rng.standard_normal((4096, 4, 4)).astype(np.float32), axis=2)
    runs[:64] = np.round(runs[:64])
    merged = produce_solve.quad_merge(runs).reshape(4096, 16)
    assert np.array_equal(merged, -np.sort(-runs.reshape(4096, 16), axis=1))


def _exact_tau(z: np.ndarray, alpha: float) -> np.ndarray:
    """The exact threshold in fp64 of rows `z` shifted by their max: entmax 2's `sum (z - tau)_+ = 1`, entmax 1.5's
    `sum (z - tau)_+^2 = 4`, on the support the sorted prefix test gives."""
    s = -np.sort(-z.astype(np.float64), axis=1)
    k = np.arange(1, s.shape[1] + 1)
    P = np.cumsum(s, axis=1)
    if alpha == 2.0:
        taus = (P - 1) / k
    else:
        taus = (P - np.sqrt(np.maximum(P * P - k * (np.cumsum(s * s, axis=1) - 4), 0))) / k
    support = (s > taus).sum(axis=1) - 1
    return taus[np.arange(len(s)), support]


@pytest.mark.parametrize("width", [13, 16, 64, 200, 256])
@pytest.mark.parametrize("alpha", [1.5, 2.0])
def test_each_rows_threshold_is_the_exact_one(width, alpha):
    """Rows at two spreads at each width class (13 and 200 with their pads): every row settles before the cap at a threshold
    within 1e-5 of the exact one."""
    rng = np.random.default_rng(width)
    for spread in (0.5, 3.0):
        logits = (rng.standard_normal((2048, width)) * spread).astype(np.float32)
        first, tau = produce_solve.settle(logits, width, alpha)
        assert (first >= 1).all() and (first <= produce_solve.CAP).all()
        exact = _exact_tau(logits - logits.max(axis=1, keepdims=True), alpha)
        assert np.abs(tau - exact).max() < 1e-5


def test_a_warp_runs_its_slowest_rows_passes():
    first = np.array([[2] * 16 + [1] * 15 + [3], [0] + [1] * 15 + [2] * 16])
    assert produce_solve.warp_passes(first).tolist() == [[2, 3], [produce_solve.CAP, 2]]


def test_the_weights_are_the_layers_own():
    """`route_W` as produce_solve.py draws it is the cell's layer's, constructed on the host from the cell's seed."""
    import torch
    from fsla_devtools.cells import cell as named

    import fsla
    from measure.cells.layer import routing

    found = named(PERF_CELL)
    _, W, _ = produce_solve._draws(json.loads(json.dumps(facts()[PERF_CELL])))
    torch.manual_seed(found.seed)
    layer = fsla.FSLA(routing(found), hidden_size=found.hidden_size, num_heads=found.H, d_v=found.dv, decay=None, layer_idx=0)
    assert torch.equal(torch.from_numpy(W), layer.route_W.detach().to(torch.bfloat16).float())


def test_a_cells_passes_count_every_warp_the_launch_runs():
    """The perf cell at 150 tokens (two CTAs a head, the second's second warpgroup holding none): each entmax job's rows
    are its live tiles' (three tiles' 192 a head, 42 of them the zero fill past the call's end), its warps each
    warpgroup's, and the plan counts the same."""
    cell = {**json.loads(json.dumps(facts()[PERF_CELL])), "tokens": 150}
    jobs = produce_solve.job_passes(cell)
    assert [job["job"] for job in jobs] == [0, 3] and all(job["alpha"] == 1.5 and job["class"] == 256 for job in jobs)
    plan = produce_work.layout(cell)
    assert produce_work.roles_tiles(plan) == [4 * 2, 4 * 1]
    for job in jobs:
        assert sum(job["rows"]) == 4 * 192
        assert [sum(spread) for spread in job["warps"]] == [4 * 2 * 4, 4 * 1 * 4]
