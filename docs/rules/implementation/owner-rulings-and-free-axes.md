---
id: implementation/owner-rulings-and-free-axes
rule: What Blake ruled binds; beneath it every choice is a free axis, taken by measured performance within genericness, maintainability, readability, simplicity, the lints and every card's budgets.
applies-to:
  - "csrc/**"
  - "fsla/**"
  - "hardware/**"
  - "measure/**"
  - "tools/**"
  - "bazel/**"
enforced-by: review: whether a choice crosses a ruling is a reading of the specs
---
Every axis is lean on every card: instructions, each pipe, shared-memory wavefronts and bytes are kept at what the design needs, and a trade between them is made only when forced and priced on every card. A refinement an agent prefers is a proposal for Blake.

## Good

A faster form that holds only on one card's shared memory is reported as a trade, not taken.

## Bad

An agent picks a less generic form because it measured 3% faster on one card and lands it as a free win.
