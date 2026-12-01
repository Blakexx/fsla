---
id: documentation/names-exist
rule: A doc names only paths and identifiers the tree holds, each citation pinned to the content it was read against.
applies-to:
  - "docs/**"
  - "README.md"
  - "CLAUDE.md"
  - "measure/README.md"
enforced-by: //:docrefs
---
A citation in code font is a reference `//:docrefs` resolves and pins; a change that moves its target re-reads the sentence and re-pins it (`bazel run //:docrefs -- accept DOC`).

## Good

`fsla/ops/padding.py` pads every operand once, on the host.

## Bad

The old pad kernel (removed) used to pad on the device.
