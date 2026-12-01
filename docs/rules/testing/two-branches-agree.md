---
id: testing/two-branches-agree
rule: Engineered identity is asserted with torch.equal; reassociation-equivalent branches are each anchored to the oracle and held to the pair bound.
applies-to:
  - "tests/**"
enforced-by: review: which class a pair belongs to
---
## Good

Two geometries of one kernel compared with `torch.equal` where the design makes them identical.

## Bad

Two branches compared only with each other under a loose tolerance.
