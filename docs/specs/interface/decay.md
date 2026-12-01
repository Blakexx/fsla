---
id: interface/decay
spec: The decay-source slot is in the interface and every call refuses a decay at run time.
applies-to:
  - "fsla/routing/decay.py"
  - "fsla/ops/decode.py"
  - "fsla/ops/prefill.py"
---
## What

`fsla.ConstantDecay(rate, widths=..., num_heads=...)` and `fsla.LearnedDecay(rate, widths=..., num_heads=...,
scope='state'|'global')` emit a `LeafMassDecay` whose `dials[l]` is `[H_w, width_l]` in `[0, 1)`; a source is validated
against the topology at layer construction. The decay is write-conditioned (mass decay), never time decay: `keep = (1 -
prod_l delta_l) ^ c`, `c` the leaf's share of the token's write (scale-free, a row sum a level), so a leaf whose write is
exactly zero keeps its state bit-unchanged. `state` and `global` are the two resolutions the product structure can
distinguish. The oracle holds the recurrence; the decode step refuses a decay by name before it reads any other operand,
and the prefill refuses it as a call outside its contract.

## Why

Blake (2026-11-29): "im fine with whatever is easiest to maintain, since v1 isnt going to advertise decay even if its in
the interface (refused at runtime".
