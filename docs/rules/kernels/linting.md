---
id: kernels/linting
rule: Each kernel passes warpline's static checks in every build, a kept signature declared beside the kernel with its count and reason.
applies-to:
  - "csrc/fsla/src/**"
  - "bazel/gate_declarations.py"
enforced-by: the library's SASS gate (warpline's check in every build, `bazel/private/extension.bzl`), //:declarations, //:ratchet_gate_gaps (shipped_arm_keeps_local_memory: a shipped arm may not declare a stack frame or a spill)
guide: docs/guides/ptxas-signatures.md
---
Every compiler notice has a disposition, and the stamped variant has its own declarations. A lesson the checker holds is one of its rules, refused in every build with fsla's note on it (`bazel/checker_guidance.json`, shown by `.claude/hooks/guidance.py` when an edit's kernel code matches the rule's triggers): a load issued a stage ahead of its use and a ring at fixed registers (`load_in_trip`); a value no other warp reads kept in a register (`store_reload`); shared stores fenced before the arrival that hands them to a step (`store_unfenced`); a step's accumulators read only after its own wait, its operands written before its commit group (`mma_serialized`, `step_serialized`, `accumulator_moved`); steps a straight block, never a rolled loop of a run-time count (`step_rolled`); every toolkit notice read against the ledger (the notice rules).

## Good

A kernel keeps one guarded convergence call and declares it beside its source with the count 1 and why.

## Bad

A stack frame in a shipped function, or a declaration with no count nor reason.
