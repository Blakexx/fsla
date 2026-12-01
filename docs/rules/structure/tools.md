---
id: structure/tools
rule: A tool nothing runs is deleted, and no tool writes a record except through a declared target.
applies-to:
  - "tools/**"
  - "measure/**"
enforced-by: //:ratchet_vulture; review: a tool's callers
---
## Good

A tool run by its `bazel run` target, writing through the store step.

## Bad

A script kept for later, or a tool writing a record into measure/ by hand.
