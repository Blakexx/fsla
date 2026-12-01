---
id: kernels/uniform-switch
rule: Every CTA-uniform branch on structure is a uniform_switch over a generated set; the host's twin is arm_switch.
applies-to:
  - "csrc/fsla/src/**"
enforced-by: //:ratchet_drift_guards (device_switch_is_uniform)
---
The switch's four layers: a generated case set with a count assert, compile-time exhaustiveness, the seam's refusal reading the same set, and a trapping default with a coverage sweep.

## Good

`uniform_switch<Forms>(form, [&](auto f) { ... });`

## Bad

`switch (desc.width) { case 16: ...; case 32: ...; }` in device code.
