---
id: platform/contract
spec: `hardware/` is the public contract: every run-time context FSLA accepts, a fact each, and a context is never shaped by what a kernel can do.
applies-to:
  - "hardware/**"
  - "csrc/fsla/src/common/plan/arms_gen.cpp"
---
## What

A kernel is a thing with compiled arms; its DESCRIPTORS describe the public contract that enters those arms, and its
MATCHERS map that contract to arms. The registry is one shared table of the device's facts (`hardware/schema.json`,
`hardware/parts/device/`) and, beside it, a registry a kernel under `hardware/kernels/<kernel>/`: its `schema.json` (the
kernel's CALL facts), its `parts/` and its `descriptors/` (with `dev/`, the declared narrowed contracts, and `owed/`, a
descriptor that exists before its arm and is refused by name as not built). A fact belongs to the device table or to a
kernel, never both; `hardware/registry.py` refuses a malformed schema. A kernel's context holds the device's facts and then
its call facts, and `emit.py --kernel <k>` generates the kernel's `Facts` class its launch function is written over. The
build refuses a contract context no arm serves (`//csrc/fsla:arms_gen`), so a run-time refusal means one thing: the caller's
context is outside the contract. A device is onboarded by a reviewed candidate part.

## Why

Blake (2026-11-23): "a kernel is a thing that has compiled arms that we run, the desciproits describe the public contract
that enters into those arms, the matchers map that contract to arms. anything that compiles with a contract should have a
descriptor"; "each kernel gets its own descriptor registry"; "the descriptor is runtime context derived from hardware
facts and user input. the matchers contain our logic that distills that into an arm."
