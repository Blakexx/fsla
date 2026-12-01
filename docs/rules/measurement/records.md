---
id: measurement/records
rule: A stored number names its commit and is keyed by its label.
applies-to:
  - "measure/**"
enforced-by: fsla-devtools' results store (refuses a dirty tree)
---
## Good

A session stored at its label, its record naming the commit it ran.

## Bad

A number pasted into a doc with no record behind it.
