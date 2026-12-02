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

## Compiled or run time

Every value a kernel sees is exactly one of two kinds, declared once in its kernel's registry: COMPILED -- a template
parameter from a finite declared set, an arm built for each member; a value outside the set is refused, or mapped into
it by an explicit step before the launch, as `d_v` is padded -- or RUN TIME, an argument the kernel reads, valid over
its declared range, never selecting an arm. Nothing is in between.

Blake (2026-11-22): "either the value is from a known support runtime set, e.g. our supported d_v (handled by
padding), sm count, etc, that we precompile for, or its a true runtime value that hte knerle doesnt compile for and
reads at runtime, no in-between".
