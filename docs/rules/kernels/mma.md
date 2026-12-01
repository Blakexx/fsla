---
id: kernels/mma
rule: A tensor step is one block no wider than 64 columns, an accumulator becomes the next GEMM's operand by relayout, and an MMA phase decides coarsely then bursts statically.
applies-to:
  - "csrc/fsla/src/**"
enforced-by: //:wgmma_width, //:ratchet_burst_tier; the library's SASS gate (a branch inside a step)
guide: docs/guides/mma.md
---
## Good

An attention kernel's P relaid in place as its value step's A; a step of m64n64k16.

## Bad

A 256-column step; an accumulator moved between roles through shuffles.
