---
id: platform/targets
spec: The library builds for Hopper (sm_90a) only; sm_100 is next, other GPUs, Ampere among them, later.
applies-to:
  - "hardware/**"
  - "bazel/flags.bzl"
  - "csrc/fsla/src/**"
---
## What

The build is sm_90a and every GPU test and measurement runs on an H100. No Ampere card row, build, atom, schedule, tool
or tolerance is on master; the Ampere family is the branch `ampere`, a frozen reference and no input to a Hopper
design. A design names the architecture features it rests on ([`rules/kernels/architecture-dependencies.md`](../../rules/kernels/architecture-dependencies.md)),
so a later port swaps primitives and the designs above them stay. The order of the next targets: sm_100, then other
GPUs, Ampere among them, at lower priority.

## Why

Blake (2026-11-09, 2026-11-20): "it may be more simple to just completely delete all ampere and move to fully hopper,
since it seems very cheap adn easy to use an h100 at this point"; (2026-12-01) "Right now we are just doing hopper, later
we may extend support to all kinds of gpus including ampere, but that's low priority vs sm90 sm100".
