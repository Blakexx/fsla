---
id: kernels/entmax
spec: The producer's routing solves are hand-written CUDA, one routing row a warp: the exact alpha-entmax or softmax threshold solve forward, and a rank-1 backward taking the support as an input.
applies-to:
  - "csrc/fsla/src/entmax/**"
  - "fsla/routing/entmax/**"
  - "csrc/fsla/src/common/plan/entmax_launch.h"
---
## What

Each solve is one kernel family of its own (the factor forward and backward, the softmax forward and backward, each its own
registry under `hardware/kernels/`), compiled ahead of time. Every collective of the solve -- the sort, both prefix scans,
every reduction -- runs along ONE TOKEN'S ROW, so one row is one logical warp (`LW`, a power of two at most 32, `IPT` items a
lane, the padded width `LW * IPT`): every collective is warp-scope and shuffle-based, and the warp count is a lever. The
forward is the exact threshold solve of a logit row (alpha 1.5 or 2.0), emitting the route values and the packed per-leaf
SUPPORT WORD, 32 tokens a word, a layout frozen because its readers read it. The backward is a rank-1 correction with the
support as an INPUT, unpacked from the same word the forward emitted; its operands are staged a token ahead and read from
memory once. The arms are the padded width class (its lane width and items a thread), alpha and the two operand dtypes
(`csrc/fsla/src/entmax/arms.bzl`). The gates hold each solve against the fp64 oracle, never kernel against kernel.

## Why

Blake (approved 2026-12-01): "Hand-written CUDA, one row per warp."
