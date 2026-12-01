---
id: testing/sanitizer
rule: Each kernel's one-CTA cells run memcheck, synccheck and initcheck when a component lands and on a schedule, never per commit, with zero hazards and a killed run failing.
applies-to:
  - "tools/sanitize_oracle.py"
  - "tests/**"
enforced-by: //:ratchet_coverage (each kernel's sanitizer row); the lane `//tests:sanitizer`
---
## Good

`bazel test //tests:sanitizer` after a component lands; one warp writes and the readers stand behind an edge.

## Bad

A benign race tolerated because every warp stores the same word; a killed racecheck treated as a resource problem.
