# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""The softmax level's forward work function (`softmax_forward_kernel`, csrc/fsla/src/entmax/factor.cu;
docs/internals/entmax/factor.md): a layer cell's facts to one launch of the full-support solve, the launch the cell's plan
issues (entmax_plan.py: its softmax launches agree, else the cell is refused).

A CTA is one word's 32 tokens of one stream and level, 128 threads; a logical warp solves one token's row a trip: the row's
max and its sum of exponentials by warp reduction (`WarpRedF(red_store).Reduce`, shuffles alone), then each amplitude stored
(`store_value(values, ...)`). No threshold, no support word, no shared memory.

- HBM: the level's logits read (bf16), its values written (bf16; twice with the second output).
- ISSUE: the arm's path from its SASS (`bazel build //csrc/fsla:factor_sass` at a54b10a6, sm_90a, `softmax_forward_kernel<...,
  (int)32, (int)2, __nv_bfloat16, __nv_bfloat16>`): no second output (the store blocks at 0x1470 on), every item's column
  inside the width (`expf` inline), the division's `FCHK` slow path not taken. Only the counted arm is priced.

THE L2-RESIDENCY RISK (entmax_plan.py): at the perf cell (layer-alt-entmax1.5-64x64-T2048) a launch reads 4 MiB and writes
4 MiB, inside the H100's 50 MB L2; the owed runs' counters and `at_least` will say whether the bytes reached HBM within it."""
from __future__ import annotations

import re

from entmax_plan import BF16, BLOCK_WARPS, arm_of, ctas, forward_launches, scaled, summed, the_launch, trips, whole_words

#: THE COUNTED ARMS' PATHS, by `(lw, ipt)` (sm_90a, a54b10a6): `warp`, a warp's prologue and exit; `trip`, one token's trip
PATHS = {
    (32, 2): {
        "warp": {"control": 3, "conversion_unit": 3, "float": 1, "integer_address": 63, "other": 2, "select_compare": 4},
        "trip": {"control": 23, "conversion_unit": 4, "float": 34, "global": 4, "integer_address": 92, "other": 4, "pack": 2,
                 "select_compare": 35, "shuffle": 12},
    },
}


def kernel_pattern(lw: int, ipt: int) -> str:
    """The arm's demangled name as a run manifest's kernel pattern (csrc/fsla/src/entmax/arms.bzl `ENTMAX_KERNEL`)."""
    return (re.escape("fsla::entmax::detail::softmax_forward_kernel<") + ".*"
            + re.escape(f", (int){lw}, (int){ipt}, __nv_bfloat16, __nv_bfloat16>"))


def work(cell: dict) -> dict:
    """The softmax forward's work on `cell` (a central cell's facts): `warpline-work/1`, one phase, its amounts computed."""
    launch = the_launch(forward_launches(cell), "softmax", "softmax_forward")
    tokens = int(cell["tokens"])
    whole_words(tokens, "softmax_forward")
    lw, ipt = arm_of(launch.widths[0])
    path = PATHS.get((lw, ipt))
    if path is None or launch.second:
        raise ValueError(f"softmax_forward: the arm (lw {lw}, ipt {ipt}){' with a second output' * launch.second} has no counted "
                         f"path (counted: {sorted(PATHS)}, no second output)")
    s, n, warps = launch.streams, sum(launch.widths), BLOCK_WARPS * ctas(launch, tokens)
    return {"format": "warpline-work/1", "kernel": kernel_pattern(lw, ipt),
            "about": f"the softmax forward, one launch of {len(launch.widths)} level(s) of width {launch.widths} on {s} streams "
                     f"x {tokens} tokens (measure/floors/softmax_forward_work.py)",
            "phases": [{"role": "solver", "phase": "phase.solve",
                        "work": {"hbm": {"read": s * tokens * n * BF16, "write": s * tokens * n * BF16},
                                 "issue": summed(scaled(path["warp"], warps), scaled(path["trip"], warps * trips(lw)))}}],
            "overlap": [], "serial": {}}
