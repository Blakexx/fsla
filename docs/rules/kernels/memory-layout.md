---
id: kernels/memory-layout
rule: Every shared-memory buffer has a named layout whose swizzle is derived from its writers and readers, with a round-trip test; it is conflict-free by construction, and data stays in registers unless something stages it.
applies-to:
  - "csrc/fsla/src/**"
enforced-by: review: `tools/bank_model.py` checks a layout's access table
guide: docs/guides/memory-layout.md
---
A conflict a layout keeps on purpose is named in the kernel's spec with its cost.

## Good

A tenant's layout names its writers and its reader and derives the swizzle from both.

## Bad

A shared buffer indexed with ad-hoc arithmetic, staged through shared memory with no reader that needs it.
