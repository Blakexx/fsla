# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""THE PREFILL LAUNCH FUNCTION'S HOST HALF (`csrc/fsla/src/common/plan/prefill_launch.h`, docs/specs/kernels/carry-carve.md):
`plan_tool --launch json` prints what the host decides of a prefill call from its descriptor -- the levels' widths, the leaves
of a batch-head, the arm's channel share and a write head's slices of it, the share's leaf budget, a CTA's box leaves, the CTAs
a head, the state's storage-innermost level, the window and the windows -- with no GPU (the search split's host half). The
densities are no fact of the descriptor: the host never reads them, and the box and the tiles are the device's search's
(`plan_tool --carry-carve`, the same work function the planning launch runs)."""
from __future__ import annotations

import itertools
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from hardware import registry  # noqa: E402

TOOL = ROOT / "csrc" / "fsla" / "plan_tool"

HOPPER = registry.device_point()


def _launch(widths: list[int], tokens: int = 65536, **override):
    """The tool's run on a prefill call of the given levels' width bits, every other fact lawful."""
    levels = len(widths)
    facts = {"d_v": 64, "decay": 0, "tokens": tokens, "batch_heads": 1, "stateful": 0, "levels": levels}
    for k in range(1, 5):
        facts[f"width_bits_{k}"] = widths[k - 1] if k <= levels else 0
        facts[f"stored_level_{k}"] = k if k <= levels else 0
    facts.update(override)
    return subprocess.run([str(TOOL), "--kernel", "prefill", "--device", ",".join(f"{k}={v}" for k, v in HOPPER.items()),
                           "--call", ",".join(f"{k}={v}" for k, v in facts.items()), "--launch", "json"],
                          capture_output=True, text=True, timeout=120)


def _out(run) -> dict:
    assert run.returncode == 0, run.stderr
    return json.loads(run.stdout)


def _searches(widths: list[int], inner: int, dv: int, calls: list[tuple[list[int], list[int]]]) -> list[dict]:
    """The work function's searches (`plan_tool --carry-carve`, the planning launch's search on the host) of levels of `widths`
    bits under each (write densities, read densities) in 256ths, one read head, the ruled form (the refined supply, the square
    mapping, the per-level range words, a fold cap of half the budget), a hundred a process."""
    join = lambda v: ",".join(map(str, v))  # noqa: E731
    budget = 2 * 128 * 128 // dv
    digits = [1 << w for w in widths]
    out = []
    for at in range(0, len(calls), 100):
        chunk = calls[at:at + 100]
        spec = ";".join(f"{join(digits)}/{join(w)}/{join(r)}/1,65536,{dv},{budget},{dv},1,{inner},0/0,{budget // 2}"
                        for w, r in chunk)
        run = subprocess.run([str(TOOL), "--carry-carve", spec], capture_output=True, text=True, timeout=600)
        assert run.returncode == 0, run.stderr
        out += [json.loads(line) for line in run.stdout.splitlines()]
    return out


def test_two_levels_of_256_digits_are_65536_leaves_a_cta_of_512_and_128_ctas_a_head():
    out = _out(_launch([8, 8]))
    assert (out["levels"], out["width_bits"], out["leaves"], out["cta_leaves"], out["ctas_per_head"]) == (
        2,
        [8, 8],
        65536,
        512,
        128,
    )
    assert (out["dv"], out["slices"], out["leaf_budget"], out["inner"]) == (64, 1, 512, 1)
    assert (out["window"], out["windows"]) == (1024, 64)


@pytest.mark.parametrize("d_v, dv, slices, budget", [
    (64, 64, 1, 512), (32, 32, 1, 1024), (8, 32, 1, 1024), (40, 64, 1, 512), (48, 64, 1, 512), (96, 64, 2, 512),
    (128, 64, 2, 512), (12, 32, 1, 1024), (1, 32, 1, 1024)])
def test_the_arm_is_the_padded_heads_share_and_its_budget_the_cta(d_v, dv, slices, budget):
    # the host's half of the search split (ruled 2026-12-02, initially simple): the head padded to its 32-channel
    # group matched 1:1 by the share, 32 up to 32 and 64 up to 64, a wider head in slices of 64; the leaves the share
    # leaves a CTA. Any value width is the call's, never padded between ops: the stored width is the state's and the
    # carry's tile's, inside the CTA (Blake, 2026-12-03)
    out = _out(_launch([8, 8], d_v=d_v))
    assert (out["dv"], out["slices"], out["leaf_budget"]) == (dv, slices, budget)
    assert out["cta_leaves"] == min(budget, 65536) and out["ctas_per_head"] == 65536 // budget


def test_the_innermost_level_is_the_states_order():
    assert _out(_launch([8, 4]))["inner"] == 1
    assert _out(_launch([8, 4], stored_level_1=2, stored_level_2=1))["inner"] == 0


def test_one_level_of_256_digits_is_one_cta_of_256_leaves_and_one_level_of_16_a_cta_of_16():
    out = _out(_launch([8]))
    assert (out["leaves"], out["cta_leaves"], out["ctas_per_head"]) == (256, 256, 1)
    out = _out(_launch([4]))
    assert (out["leaves"], out["cta_leaves"], out["ctas_per_head"]) == (16, 16, 1)


def test_the_calls_kernels_are_built_at_every_value_width_the_carry_shares_serve():
    """A head up to 32 channels at the share of 32, up to 64 at 64 and wider in slices of 64: every one built, none owed."""
    for d_v, share, slices in ((32, 32, 1), (64, 64, 1), (96, 64, 2), (128, 64, 2)):
        out = _out(_launch([8, 8], d_v=d_v))
        assert out["kernels"] == "built" and out["owed"] == [] and (out["dv"], out["slices"]) == (share, slices)


def test_a_call_is_cut_into_the_matchers_windows():
    for tokens in (1, 1024, 1025, 65536, 65537):
        out = _out(_launch([8, 8], tokens))
        assert out["window"] == 1024 and out["windows"] == -(-tokens // 1024)


def test_the_ctas_a_head_do_not_depend_on_how_the_box_falls_across_the_levels():
    # ctas_per_head is the call's leaves over the CTA's leaves; every density pattern's search, whichever levels the box spans,
    # takes a box of exactly them
    for widths in ([8, 8], [4, 6, 8], [6, 6, 4], [4, 4, 4, 4], [3, 2], [8]):
        for d_v in (64, 32):
            launch = _out(_launch(widths, d_v=d_v))
            assert launch["ctas_per_head"] == launch["leaves"] // launch["cta_leaves"]
            assert launch["cta_leaves"] == min(launch["leaf_budget"], 1 << sum(widths))
            densities = [list(w) for w in itertools.product((5, 256), repeat=len(widths))]
            calls = [(w, r) for w in densities for r in densities]
            for call, search in zip(calls, _searches(widths, launch["inner"], d_v, calls)):
                leaves = 1
                for extent in search["box"]:
                    leaves *= extent
                assert leaves == launch["cta_leaves"], (widths, d_v, call)


@pytest.mark.parametrize("override", [dict(tokens=0), dict(levels=5), dict(write_density_1=256), dict(read_listed_1=1)])
def test_a_call_outside_the_contract_and_a_density_as_a_fact_are_refused(override):
    run = _launch([8, 8], **override)
    assert run.returncode != 0 and run.stdout == ""
