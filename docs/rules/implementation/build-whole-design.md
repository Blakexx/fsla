---
id: implementation/build-whole-design
rule: Build the whole design or stop and name the gap: a foundation lands first, then a new body in its final form, never a temporary patch.
applies-to:
  - "csrc/**"
  - "fsla/**"
  - "hardware/**"
  - "measure/**"
  - "tools/**"
  - "bazel/**"
enforced-by: review: whether a change is the whole design is judgment
---
A changed mechanism is rebuilt from its whole protocol, the previous one deleted, and walked against the bug list of the thing it replaces.

## Good

The descriptor, its derivations and primitives land; the body is then built bottom-up in its final form.

## Bad

A body ships with a stub component marked for later and a flag that routes around it.
