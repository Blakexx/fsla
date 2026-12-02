---
id: kernels/uniform-switch
rule: Every CTA-uniform branch on structure is a uniform_switch over a generated set; the host's twin is arm_switch.
applies-to:
  - "csrc/fsla/src/**"
enforced-by: //:ratchet_drift_guards (device_switch_is_uniform: a device `switch`; switch_keeps_its_layers: the count assert, exhaustiveness, refusal and trap in the two primitives; every_family_dispatches_through_its_set: the seam reads each declared family's set), //:ratchet_gate_gaps (host_dispatch_is_arm_switch: a host `==`/`!=`, `switch`, ternary or two-instantiation ternary on a key field, in every file, arm_switch or not); //tests:unit (test_arm_switch and test_structure_switch run the refusal and the trap); review: the coverage sweep of a given set
---
The switch's four layers: a generated case set with a count assert, compile-time exhaustiveness, the seam's refusal reading the same set, and a trapping default with a coverage sweep.

## Good

`uniform_switch<Forms>(form, [&](auto f) { ... });`

## Bad

`switch (desc.width) { case 16: ...; case 32: ...; }` in device code.
