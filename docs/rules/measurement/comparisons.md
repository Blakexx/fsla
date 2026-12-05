---
id: measurement/comparisons
rule: Two builds compare only in one interleaved session at real clocks, at both ends at scale, on the same grid with the baseline's own schedule and counts beside time.
applies-to:
  - "measure/**"
  - "bazel/measurements.bzl"
enforced-by: the session's needs (`bazel/measurements.bzl`); review: the cells compared
guide: docs/guides/measuring.md
---
A cross-system comparison lives in fsla-bench.

## Good

Both commits as bundles of one session, the sparse and the dense cell at scale, counts read beside time.

## Bad

Two times from two sessions on different days compared as a speedup.
