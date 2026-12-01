---
id: testing/first-run
rule: New device code runs first under a kill timeout that follows its measured runtime.
applies-to:
  - "csrc/fsla/src/**"
  - "measure/**"
enforced-by: review: the run's timeout
---
## Good

The first oracle run of a new component under its target's timeout.

## Bad

A new kernel launched bare on the card, hanging the host.
