# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""The entmax forward's work function (`factor_forward_kernel`, csrc/fsla/src/entmax/factor.cu; docs/internals/entmax/factor.md): a
layer cell's facts to one launch of the alpha-entmax threshold solve, the launch the cell's plan issues (entmax_plan.py: its
launches of this kernel agree, else the cell is refused).

A CTA is one support word's 32 tokens of one stream and level, 128 threads; a logical warp of `lw` lanes solves one token's row a
trip (`for (int it = 0; it < ITERS; ++it)`): PHASE A loads the row striped, PHASES B and C sort it and take the threshold
(`threshold<LW, IPT, ALPHA15>`), PHASE D stores the amplitudes and gathers the support bits; the EPILOGUE stages each warp's
bits in shared memory (`stage[lane + i * LW] = part[i]`, one barrier) and warp 0 ORs the four warps' words a column and stores
them (`support_words[...] = (int32_t)acc`).

- HBM: the level's logits read (bf16), its values written (bf16; twice with the second output), its support words written
  (int32, a word a column a CTA).
- SHARED: each warp's stage, `IPT` stores a warp (a wavefront each), and warp 0's loads, `BLOCK_WARPS` a column trip (the
  register sort's arms, `IPT <= 4`, use no other shared memory: `RowSort::kInRegisters`).
- ISSUE: the warp instructions of the arm's path, read from its SASS (`bazel build //csrc/fsla:factor_sass` at a54b10a6, sm_90a,
  the function `factor_forward_kernel<..., (int)32, (int)2, (bool)1, __nv_bfloat16, __nv_bfloat16>`) block by block on the path
  this cell takes: no second output (`values_second != nullptr` false: the store block at 0x27c0 not run), every item's column
  inside the width, and each item's `sqrtf(fmaxf(disc, 0.0f))` DIVERGENT -- every warp holds rank 0, whose discriminant is 4,
  on the fast `MUFU.RSQ` path, and ranks past the support, whose clamped zero takes the slow path (`CALL.REL.NOINC 0x6310`,
  its zero exit), so the warp runs both; the divisions' `FCHK` slow path not taken. Only the counted arm is priced: another arm,
  or the second output, is refused.

THE L2-RESIDENCY RISK (entmax_plan.py): at the perf cell (layer-alt-entmax1.5-64x64-T2048) a launch reads 4 MiB and writes
4.25 MiB, inside the H100's 50 MB L2; the counters and the floor's `at_least` on the owed runs will say whether the bytes
reached HBM within the launch."""
from __future__ import annotations

import re

from entmax_plan import (
    BF16,
    BLOCK_WARPS,
    SUPPORT_WORD,
    WAVEFRONT,
    arm_of,
    ctas,
    forward_launches,
    scaled,
    summed,
    the_launch,
    trips,
    whole_words,
)

#: THE COUNTED ARMS' PATHS, by `(lw, ipt, alpha15)`: warp instructions by class of each piece (sm_90a, a54b10a6). `warp`: a warp's
#: prologue (to the trip loop) and tail (the stage's stores, the barrier, the exit); `trip`: one token's trip; `warp0`: warp 0's
#: support-word store setup and exit; `column`: one trip of warp 0's columns (`for (int col = lane; col < width; col += LW)`)
PATHS = {
    (32, 2, True): {
        "warp": {"control": 5, "conversion_unit": 5, "integer_address": 73, "other": 4, "select_compare": 6, "shared_store": 2},
        "trip": {"control": 31, "conversion_unit": 6, "float": 64, "global": 4, "integer_address": 171, "other": 11,
                 "select_compare": 291, "shuffle": 66},
        "warp0": {"control": 1, "integer_address": 28},
        "column": {"control": 1, "global": 1, "integer_address": 6, "other": 2, "select_compare": 1, "shared_load": 4},
    },
}


def kernel_pattern(lw: int, ipt: int, alpha15: bool) -> str:
    """The arm's demangled name as a run manifest's kernel pattern (csrc/fsla/src/entmax/arms.bzl `ENTMAX_KERNEL`)."""
    return (re.escape("fsla::entmax::detail::factor_forward_kernel<") + ".*"
            + re.escape(f", (int){lw}, (int){ipt}, (bool){int(alpha15)}, __nv_bfloat16, __nv_bfloat16>"))


def work(cell: dict) -> dict:
    """The forward's work on `cell` (a central cell's facts): `warpline-work/1`, one phase, its amounts computed."""
    launch = the_launch(forward_launches(cell), "entmax", "factor_forward")
    tokens = int(cell["tokens"])
    words = whole_words(tokens, "factor_forward")
    lw, ipt = arm_of(launch.widths[0])
    alpha15 = launch.alpha == 1.5
    path = PATHS.get((lw, ipt, alpha15))
    if path is None or launch.second:
        raise ValueError(f"factor_forward: the arm (lw {lw}, ipt {ipt}, alpha {launch.alpha}){' with a second output' * launch.second}"
                         f" has no counted path (counted: {sorted(PATHS)}, no second output)")
    s, n = launch.streams, sum(launch.widths)
    per_level = words * s
    columns = sum(-(-w // lw) for w in launch.widths)
    issue = summed(scaled(path["warp"], BLOCK_WARPS * ctas(launch, tokens)),
                   scaled(path["trip"], BLOCK_WARPS * trips(lw) * ctas(launch, tokens)),
                   scaled(path["warp0"], ctas(launch, tokens)), scaled(path["column"], per_level * columns))
    stage = ctas(launch, tokens) * BLOCK_WARPS * ipt * WAVEFRONT
    gather = per_level * columns * BLOCK_WARPS * WAVEFRONT
    return {"format": "warpline-work/1", "kernel": kernel_pattern(lw, ipt, alpha15),
            "about": f"the entmax forward, one launch of {len(launch.widths)} level(s) of width {launch.widths} on {s} streams "
                     f"x {tokens} tokens (measure/floors/factor_forward_work.py)",
            "phases": [{"role": "solver", "phase": "phase.solve",
                        "work": {"hbm": {"read": s * tokens * n * BF16,
                                         "write": s * tokens * n * BF16 + s * words * n * SUPPORT_WORD},
                                 "shared": {"read": gather, "write": stage},
                                 "issue": issue}}],
            "overlap": [], "serial": {}}

