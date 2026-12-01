---
id: kernels/testing
rule: Each kernel has unit, integration and oracle tests, a sanitizer row on its one-CTA cells, and runs first under a kill timeout.
applies-to:
  - "csrc/fsla/src/**"
  - "tests/**"
enforced-by: //:ratchet_coverage (the oracle and sanitizer pointers)
---
## Good

A component lands with its unit test, its oracle cells and its row in the sanitizer lane.

## Bad

A kernel tested only through the layer's integration test.
