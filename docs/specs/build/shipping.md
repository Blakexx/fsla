---
id: build/shipping
spec: A package user never registers an arm at run time; the shipped set is what the build declares.
applies-to:
  - "csrc/fsla/src/**/arms.bzl"
  - "bazel/arms.bzl"
  - "fsla/ops/_ext.py"
---
## What

The shipped set is each family's declared arms (`csrc/fsla/src/<family>/arms.bzl`, the families of `ARM_FAMILIES`), per
built architecture; every other shape a family serves is served by run-time addressing, checked at the seam: a call is
lawful and runs, or the refusal names the field. There is no register function and no run-time compiling. A developer adds
an arm by adding descriptors ([descriptors](../interface/descriptors.md)). One body serves an op family: a single-valued
axis is not plumbed as a parameter.

## Why

Blake (approved 2026-12-01): "A user never registers an arm at run time; the shipped set is what the build declares."
