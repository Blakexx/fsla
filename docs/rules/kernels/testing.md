---
id: kernels/testing
rule: Each kernel has unit, integration and oracle tests, a sanitizer row on its one-CTA cells, and runs first under a kill timeout.
applies-to:
  - "csrc/fsla/src/**"
  - "tests/**"
enforced-by: //:ratchet_coverage (the oracle, unit, integration and sanitizer pointers, and `first_run`, the tier whose Bazel timeout kills the first run; each owed or exempt with its reason; a stale `owed` is refused)
---
## Good

A component lands with its unit test, its oracle cells and its row in the sanitizer lane.

## Bad

A kernel tested only through the layer's integration test.
