---
id: kernels/development-order
rule: A kernel is composed from stub components first, then each component is implemented into the skeleton and brought to its floor before any cross-phase lever.
applies-to:
  - "csrc/fsla/src/**"
enforced-by: review: the order is read from the change's history
guide: docs/guides/budgets.md
---
A stub has the real signature, shared-memory tenants and edges and does the cheapest correct-shaped thing. A design verdict is never drawn from a build whose components are not at their floors.

## Good

The skeleton compiles with every real signature, tenant and edge; one component lands, at its floor in the stamped run, then the next.

## Bad

Two components land at once and an overlap between them is tuned before either is at its floor.
