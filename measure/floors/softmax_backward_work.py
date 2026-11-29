# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""The softmax level's backward work function (`softmax_backward_kernel`, csrc/fsla/src/entmax/factor.cu;
docs/internals/entmax/factor.md#backward-stages): a layer cell's facts to one launch of the softmax Jacobian action, the
level-side launch the cell's backward issues (entmax_plan.py: one a level-side, its softmax launches agree, else refused).

A CTA is one word's 32 tokens of one stream, 128 threads; a logical warp walks its tokens a stage ahead
(`BackwardReads::issue`), reduces `dot` by butterfly (`warp_sum<LW>`) and stores each column's `p * (dp - dot)`.

- HBM: the level's values and cotangents read (bf16; the second cotangent too where a read head ties the level), its logits'
  gradient written (bf16). No support word, no shared memory.
- ISSUE: the arm's path from its SASS (`bazel build //csrc/fsla:factor_sass` at a54b10a6, sm_90a, `softmax_backward_kernel<...,
  (int)32, (int)2, __nv_bfloat16, __nv_bfloat16>`): no second cotangent (the block at 0x1000 not run) and the next token's
  loads on every trip but the last. Only the counted arm is priced.

THE L2-RESIDENCY RISK (entmax_plan.py): at the perf cell (layer-alt-entmax1.5-64x64-T2048) a launch reads 8 MiB and writes
4 MiB, inside the H100's 50 MB L2; the owed runs' counters and `at_least` will say whether the bytes crossed HBM within it."""
from __future__ import annotations

import re

from entmax_plan import BF16, BLOCK_WARPS, arm_of, backward_launches, ctas, scaled, summed, the_launch, trips, whole_words

#: THE COUNTED ARMS' PATHS, by `(lw, ipt)` (sm_90a, a54b10a6): `warp`, a warp's prologue (the first token's loads) and exit;
#: `trip`, one token's reduction and stores; `next`, one issue of the next token's loads
PATHS = {
    (32, 2): {
        "warp": {"control": 2, "conversion_unit": 3, "global": 6, "integer_address": 213, "other": 4, "pack": 2,
                 "select_compare": 25},
        "trip": {"control": 3, "float": 11, "global": 2, "integer_address": 17, "other": 2, "pack": 3, "select_compare": 11,
                 "shuffle": 5},
        "next": {"global": 6, "integer_address": 25, "other": 1, "select_compare": 17},
    },
}


def kernel_pattern(lw: int, ipt: int) -> str:
    """The arm's demangled name as a run manifest's kernel pattern (csrc/fsla/src/entmax/arms.bzl `ENTMAX_KERNEL`)."""
    return (re.escape("fsla::entmax::detail::softmax_backward_kernel<") + ".*"
            + re.escape(f", (int){lw}, (int){ipt}, __nv_bfloat16, __nv_bfloat16>"))


def work(cell: dict) -> dict:
    """The softmax backward's work on `cell` (a central cell's facts): `warpline-work/1`, one phase, its amounts computed."""
    launch = the_launch(backward_launches(cell), "softmax", "softmax_backward")
    tokens = int(cell["tokens"])
    whole_words(tokens, "softmax_backward")
    lw, ipt = arm_of(launch.widths[0])
    path = PATHS.get((lw, ipt))
    if path is None or launch.second:
        raise ValueError(f"softmax_backward: the arm (lw {lw}, ipt {ipt}){' with a second cotangent' * launch.second} has no "
                         f"counted path (counted: {sorted(PATHS)}, one cotangent)")
    s, n, warps, k = launch.streams, sum(launch.widths), BLOCK_WARPS * ctas(launch, tokens), trips(lw)
    plane = s * tokens * n * BF16
    return {"format": "warpline-work/1", "kernel": kernel_pattern(lw, ipt),
            "about": f"the softmax backward, one level-side of width {launch.widths} on {s} streams x {tokens} tokens "
                     "(measure/floors/softmax_backward_work.py)",
            "phases": [{"role": "solver", "phase": "phase.solve",
                        "work": {"hbm": {"read": 2 * plane, "write": plane},
                                 "issue": summed(scaled(path["warp"], warps), scaled(path["trip"], warps * k),
                                                 scaled(path["next"], warps * (k - 1)))}}],
            "overlap": [], "serial": {}}
