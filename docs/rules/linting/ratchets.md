---
id: linting/ratchets
rule: A lint the tree does not pass yet is a ratchet: it refuses only what a change adds, and its baseline only shrinks.
applies-to:
  - "tools/lint/**"
enforced-by: //:ratchet_baselines
---
## Good

A ratchet refuses a new unused name; its baseline loses an entry when the name is used or deleted.

## Bad

A baseline regenerated to absorb a change's new findings.
