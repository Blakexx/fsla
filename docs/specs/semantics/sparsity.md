---
id: semantics/sparsity
spec: A skip is an exact zero the routing activation produced, never a threshold, an epsilon floor or a straight-through operator.
applies-to:
  - "fsla/routing/**"
  - "csrc/fsla/src/**"
---
## What

Work is skipped only where the routing activation (entmax, sparsemax) made an exact zero. No cutoff, no small-value
floor, and no operator that acts sparse forward and dense backward.

## Why

Blake (approved 2026-12-01): "Sparsity is the activation's exact zeros, nothing else."
