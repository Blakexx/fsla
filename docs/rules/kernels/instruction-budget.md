---
id: kernels/instruction-budget
rule: Every component's instructions are budgeted by class before code and hoisted to the lowest frequency that serves them; no warp does work another warp also does.
applies-to:
  - "csrc/fsla/src/**"
  - "tools/budgets/**"
enforced-by: review: a kernel's `:inspect` regions (warpline's grouping, docs/guides/floors.md#a-kernels-measurements) attribute a shipped binary's counts to the budget
guide: docs/guides/budgets.md
---
## Good

A per-window derivation is done once a CTA, published behind a barrier the kernel already pays.

## Bad

Every warp recomputes the union list to avoid a barrier; an address computed in the inner step that depends only on the window.
