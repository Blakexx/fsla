---
id: kernels/axis-law
rule: A compiled axis is a deterministic function of the declaration the selector picks; shape is compile-time, addressing run-time.
applies-to:
  - "csrc/fsla/src/**"
  - "hardware/**"
enforced-by: //:ratchet_drift_guards (arm_axes)
---
The register shape and the shared-memory layout are compiled; what a call needs of a tenant is checked against its capacity at the seam; no run-time trip count sits in a register-shaped loop.

## Good

The carve's plan per side is a compiled axis; per-level widths and the leaf order are run-time addressing.

## Bad

A template parameter for the call's token count, compiled per observed L.
