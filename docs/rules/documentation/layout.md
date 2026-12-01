---
id: documentation/layout
rule: docs/ holds README.md, guides/, rules/ and specs/ only.
applies-to:
  - "docs/**"
enforced-by: review: a file under docs/ outside the three kinds' folders is read at the change
---
A guide (docs/guides/) says how to do a thing properly and gives the facts it rests on; a rule (docs/rules/<area>/) what every change in its paths must do; a spec (docs/specs/<topic>/) the final form to build against and why. Each `.md` keeps its `.md.refs` lock beside it. Status and plans live outside the repository.

## Good

docs/specs/kernels/carry.md, docs/guides/pipelining.md, docs/rules/kernels/atoms.md

## Bad

docs/carry-notes.md, a per-source mirror page, an open-work list
