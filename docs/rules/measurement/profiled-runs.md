---
id: measurement/profiled-runs
rule: A run that reads profiler counters runs on a host that grants them, declared in its needs.
applies-to:
  - "bazel/perf_run.bzl"
  - "measure/**"
enforced-by: `bazel/perf_run.bzl` (a run's needs route it)
---
## Good

A counted run declares `gpu_counters` and runs where the host grants them.

## Bad

A gate reading ncu counters on a host that refuses them, its row silently empty.
