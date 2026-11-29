# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""The entmax backward's work function (`factor_backward_kernel`, csrc/fsla/src/entmax/factor.cu;
docs/internals/entmax/factor.md#backward-stages): a layer cell's facts to one launch of the alpha-entmax Jacobian action, the
level-side launch the cell's backward issues (entmax_plan.py: one a level-side, its entmax launches agree, else refused).

A CTA is one word's 32 tokens of one stream, 128 threads. Each thread reads its columns' support words once (`wword[i]`), then
walks its logical warp's tokens a stage ahead (`BackwardReads::issue`: the next token's values and cotangents loaded while this
one reduces): `num` and `den` by butterfly (`warp_sum<LW>`), `shift = num / den`, each column's `dz` stored.

- HBM: the level's values and cotangents read (bf16; the second cotangent too where a read head ties the level), its support
  words read (int32, a word a column a CTA: the CTA's four warps read the same words, taken once, from L1 after the first), its
  logits' gradient written (bf16).
- ISSUE: the arm's path from its SASS (`bazel build //csrc/fsla:factor_sass` at a54b10a6, sm_90a, `factor_backward_kernel<...,
  (int)32, (int)2, (bool)1, __nv_bfloat16, __nv_bfloat16>`): no second cotangent (the blocks at 0x1210 not run), the next
  token's loads on every trip but the last (`if (it + 1 < ITERS) reads.issue(...)`), and each item's `sqrtf(load_value(v, i))`
  DIVERGENT: a column off the support holds a zero value, whose square root takes the slow path (`CALL.REL.NOINC 0x1f80`, its
  zero exit), beside the support's fast `MUFU.RSQ` one, so the warp runs both; the division's `FCHK` slow path not taken. Only
  the counted arm is priced.

THE L2-RESIDENCY RISK (entmax_plan.py): at the perf cell (layer-alt-entmax1.5-64x64-T2048) a launch reads 8.25 MiB and writes
4 MiB, inside the H100's 50 MB L2 -- and the backward runs after the forward that wrote its values; the owed runs' counters and
`at_least` will say whether the bytes crossed HBM within the launch."""
from __future__ import annotations

import re

from entmax_plan import (
    BF16,
    BLOCK_WARPS,
    SUPPORT_WORD,
    arm_of,
    backward_launches,
    ctas,
    scaled,
    summed,
    the_launch,
    trips,
    whole_words,
)

#: THE COUNTED ARMS' PATHS, by `(lw, ipt, alpha15)` (sm_90a, a54b10a6): `warp`, a warp's prologue (the support words and the
#: first token's loads) and exit; `trip`, one token's reduction and stores, both square-root paths; `next`, one issue of the
#: next token's loads
PATHS = {
    (32, 2, True): {
        "warp": {"control": 2, "conversion_unit": 3, "float": 1, "global": 8, "integer_address": 238, "other": 5, "pack": 2,
                 "select_compare": 29},
        "trip": {"control": 20, "conversion_unit": 3, "float": 31, "global": 2, "integer_address": 36, "other": 5, "pack": 3,
                 "select_compare": 18, "shuffle": 10},
        "next": {"global": 6, "integer_address": 25, "other": 1, "select_compare": 17},
    },
}


def kernel_pattern(lw: int, ipt: int, alpha15: bool) -> str:
    """The arm's demangled name as a run manifest's kernel pattern (csrc/fsla/src/entmax/arms.bzl `ENTMAX_KERNEL`)."""
    return (re.escape("fsla::entmax::detail::factor_backward_kernel<") + ".*"
            + re.escape(f", (int){lw}, (int){ipt}, (bool){int(alpha15)}, __nv_bfloat16, __nv_bfloat16>"))


def work(cell: dict) -> dict:
    """The backward's work on `cell` (a central cell's facts): `warpline-work/1`, one phase, its amounts computed."""
    launch = the_launch(backward_launches(cell), "entmax", "factor_backward")
    tokens = int(cell["tokens"])
    words = whole_words(tokens, "factor_backward")
    lw, ipt = arm_of(launch.widths[0])
    alpha15 = launch.alpha == 1.5
    path = PATHS.get((lw, ipt, alpha15))
    if path is None or launch.second:
        raise ValueError(f"factor_backward: the arm (lw {lw}, ipt {ipt}, alpha {launch.alpha})"
                         f"{' with a second cotangent' * launch.second} has no counted path (counted: {sorted(PATHS)}, one "
                         "cotangent)")
    s, n, warps, k = launch.streams, sum(launch.widths), BLOCK_WARPS * ctas(launch, tokens), trips(lw)
    plane = s * tokens * n * BF16
    return {"format": "warpline-work/1", "kernel": kernel_pattern(lw, ipt, alpha15),
            "about": f"the entmax backward, one level-side of width {launch.widths} on {s} streams x {tokens} tokens "
                     "(measure/floors/factor_backward_work.py)",
            "phases": [{"role": "solver", "phase": "phase.solve",
                        "work": {"hbm": {"read": 2 * plane + s * words * n * SUPPORT_WORD, "write": plane},
                                 "issue": summed(scaled(path["warp"], warps), scaled(path["trip"], warps * k),
                                                 scaled(path["next"], warps * (k - 1)))}}],
            "overlap": [], "serial": {}}
