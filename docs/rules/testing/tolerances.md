---
id: testing/tolerances
rule: A kernel-vs-oracle comparison is per slot, by the output's kind, under its envelope.
applies-to:
  - "tests/**"
enforced-by: the oracle tier's fixtures (`assert_slots_close`); review: a tolerance's clause
---
## Good

`assert_slots_close(y, ref, kind="output")`

## Bad

`torch.allclose(y, ref, atol=1e-2)` over the whole output.
