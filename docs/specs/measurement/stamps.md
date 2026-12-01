---
id: measurement/stamps
spec: A library kernel carries warpline's stamps only in the stamped variant, a build switch; the shipped build has none.
applies-to:
  - "csrc/fsla/src/common/trace.h"
  - "csrc/fsla/src/common/trace.cuh"
  - "bazel/clock_gate.py"
---
## What

The STAMPED VARIANT (`--//:stamped`; `//:library_stamped` builds it beside the shipped one) compiles in each library
kernel's launch edges and its components' regions through `FSLA_STAMPED`, which every unit compiles with; the shipped
build has none, and its clock gate refuses any clock read but the clock instrument's. The switch is the build's, never a
run-time flag: a stamp switched off by a run-time branch costs more than the stamp. The stamped variant is for measurement
alone -- a perf-cell row's stamped run, timed beside the shipped build in the same session; wheels and timing entries
refuse it. Each variant is gated against its own declarations.

## Why

Blake (2026-11-29): "i thought they are supposed to generally eb controlled by a compile flag so in actual prod they arent
used".
