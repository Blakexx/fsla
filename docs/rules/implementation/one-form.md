---
id: implementation/one-form
rule: One form per mechanism: no fallbacks, no dead code, no unused arguments, and one form across densities and cards unless measurements show none wins everywhere.
applies-to:
  - "**"
enforced-by: //:ratchet_vulture, //csrc/fsla:unused_instantiations, //:ratchet_drift_guards; review: a second form kept beside the first
---
## Good

The readout reads the image whether the two sides' carves differ or are equal.

## Bad

A fast path for the equal-carve case beside the general one, and a fallback branch for an older card.
