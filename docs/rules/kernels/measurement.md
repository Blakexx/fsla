---
id: kernels/measurement
rule: Each kernel is measured in its own stamped run against warpline's floor at the run's clock: its stamps behind the compile switch, its timing entry, the floor's bound checked against the run's counters.
applies-to:
  - "csrc/fsla/src/**"
  - "measure/**"
enforced-by: //:ratchet_coverage (every kernel's stamped run and floor), //measure/floors:floor
guide: docs/guides/building-with-warpline.md
---
Count times rate is a floor, never a prediction. Real-world time is measured at the card's own clocks.

## Good

A component's cycles read in its kernel's stamped run, compared with warpline.floor at the run's effective clock.

## Bad

A component timed in a stand-alone harness, or a floor priced from a stored rate table.
