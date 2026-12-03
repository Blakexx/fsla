# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""THE SOLVE'S PASSES ON A CARD (docs/specs/kernels/producer.md#owed): the producer's solve body (produce/solve.cuh's
`entmax`, compiled by the graph into the probe `tests/solve_passes_probe`) on the logits of the producer's floor cell as
the device draws them, each row's settled pass (the kernel's `first`) against the host model's
(measure/floors/produce_solve.py) on the same fp32 logits, and the device draw's passes against the host draw's, which
the floor prices.

The launch writes no row's pass, so the probe runs the body the launch inlines, at the warp's rows as the launch holds
them. The logits are the cell's layer's on its own device draw (measure/cells/layer.py), each the bf16 products summed
in fp64 and rounded once to fp32, the probe's and the model's input alike.

    bazel test //tests:unit_cuda --test_filter=test_produce_solve_device

HELD: a row's pass the model's in all but 1 in 10,000 rows, and those within one pass; each math warpgroup's warp passes, the
issue the floor prices, within 0.1% of the model's on the device's logits and within 1% of the host draw's."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "measure" / "floors"))

import produce_solve  # noqa: E402
import produce_work  # noqa: E402

pytestmark = [pytest.mark.cuda]

#: the probe, compiled by the graph for the build's architectures (tests/BUILD.bazel's `solve_passes_probe`)
PROBE = REPO / "tests" / "solve_passes_probe"
#: the producer's floor cell (measure/floors/BUILD.bazel's `produce`)
FLOOR_CELL = "layer-alt-entmax1.5-256x256-T65536-h4"


@pytest.fixture(scope="module")
def probe_binary() -> Path:
    if not torch.cuda.is_available():
        pytest.skip("the solve's passes on a card need the card")
    from hardware import registry

    arch = registry.device_arch(*torch.cuda.get_device_capability())
    built = sorted(registry.built())
    if arch not in built:
        pytest.skip(f"the probe is built for {built}, the build's architectures; this device is {arch}")
    return PROBE


@pytest.fixture(scope="module")
def device_rows() -> dict:
    """Each entmax job's rows on the device's draw, as produce_solve.py lays a job's rows out: `{job: (alpha, width,
    logits)}`."""
    from fsla_devtools.cells import cell as named
    from fsla_devtools.cells import facts

    from measure.cells.layer import build

    facts_of = json.loads(json.dumps(facts()[FLOOR_CELL]))
    plan = produce_work.layout(facts_of)
    fx = build(named(FLOOR_CELL))
    B, T, H_w = plan["B"], plan["tokens"], plan["H_w"]
    tiles = -(-T // produce_solve.GROUP_TOKENS)
    x = fx["x"][:, :T].double()
    W = fx["layer"].route_W.detach().double()
    kinds = list(plan["write"]) + [a for head in plan["heads"] for a in head if a[0] != "tied"]
    out = {}
    for index, ((kind, alpha), (_, level, column, _klass)) in enumerate(
            zip(kinds, (j for j in plan["jobs"] if j[0] != "value"), strict=True)):
        if kind != "entmax":
            continue
        width = plan["widths"][level]
        logits = np.zeros((B, H_w, tiles * produce_solve.GROUP_TOKENS, width), np.float32)
        for w in range(H_w):
            logits[:, w, :T] = (x @ W[w, column:column + width].T).float().cpu().numpy()
        out[index] = (alpha, width, logits.reshape(-1, width))
    return {"facts": facts_of, "tiles": tiles, "jobs": out}


def _probe(binary: Path, logits: np.ndarray, width: int, alpha: float, where: Path) -> np.ndarray:
    given, taken = where / "logits.f32", where / "first.i32"
    logits.astype(np.float32).tofile(given)
    done = subprocess.run([str(binary), str(given), str(taken), str(len(logits)), str(width), "15" if alpha == 1.5 else "2"],
                          capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stdout + done.stderr
    return np.fromfile(taken, np.int32)


def _trips(first: np.ndarray) -> np.ndarray:
    """A row's passes run: its settled pass, the cap where the cap ended it."""
    return np.where(first == 0, produce_solve.CAP, first)


def _ran(first: np.ndarray, tiles: int) -> list[int]:
    """Each math warpgroup's warps' passes summed, `first` a job's rows `tiles` row tiles a (sequence, head): the
    floor's priced quantity."""
    warps = produce_solve.warp_passes(first.reshape(-1, tiles, produce_solve.GROUP_TOKENS))
    return [int(warps[:, role::2].sum()) for role in (0, 1)]


def test_each_rows_pass_is_the_host_models(probe_binary, device_rows, tmp_path):
    tiles = device_rows["tiles"]
    for index, (alpha, width, logits) in device_rows["jobs"].items():
        kernel = _probe(probe_binary, logits, width, alpha, tmp_path)
        model, _ = produce_solve.settle(logits, width, alpha)
        apart = np.nonzero(kernel != model)[0]
        assert len(apart) <= len(model) // 10_000, (
            f"entmax job {index}: {len(apart)} of {len(model)} rows settle apart (kernel, model): "
            f"{list(zip(kernel[apart[:8]].tolist(), model[apart[:8]].tolist(), strict=True))}")
        assert (np.abs(_trips(kernel[apart]) - _trips(model[apart])) <= 1).all()
        for got, want in zip(_ran(kernel, tiles), _ran(model, tiles), strict=True):
            assert abs(got - want) <= want / 1000, \
                f"entmax job {index}: the kernel's warps run {got} passes, the model's {want}"


#: its hang guard: 10x its run with its fixture's host model, 33.2 s on the H100 (2026-12-02), capped at its target's 300 s
@pytest.mark.timeout(300)
def test_the_device_draws_passes_are_the_host_draws(device_rows):
    tiles = device_rows["tiles"]
    host = {job["job"]: job for job in produce_solve.job_passes(device_rows["facts"])}
    for index, (alpha, width, logits) in device_rows["jobs"].items():
        model, _ = produce_solve.settle(logits, width, alpha)
        priced = [sum(p * n for p, n in enumerate(spread, start=1)) for spread in host[index]["warps"]]
        for got, want in zip(_ran(model, tiles), priced, strict=True):
            assert abs(got - want) <= want / 100, \
                f"entmax job {index}: the device draw's warps run {got} passes, the host's {want}"
