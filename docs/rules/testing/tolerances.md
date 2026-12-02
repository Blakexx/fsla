---
id: testing/tolerances
rule: A kernel-vs-oracle comparison is the kernel's output against the oracle's, slot by slot, each slot held to the clauses its kernel's tolerance rule returns, and to nothing else.
applies-to:
  - "tests/**"
enforced-by: the oracle tier's fixtures (`assert_slots_close`); review: a rule's clause
---
## Good

`assert_slots_close(y, ref, rule=DECODE_Y)`, the rule a function of the oracle output and the cell returning each slot's clauses `(atol, rtol)`.

## Bad

`torch.allclose(y, ref, atol=1e-2)` over the whole output; a second oracle run for an envelope, or a derived term the test adds beside the rule.
