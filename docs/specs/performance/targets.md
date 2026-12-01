---
id: performance/targets
spec: At dense the kernels reach the tensor floor; at sparse they fall toward the overhead floor, far below FlashAttention; decode's latency falls with sparsity.
applies-to:
  - "csrc/fsla/src/**"
  - "measure/**"
---
## What

Every kernel is priced against its floors, never against FlashAttention parity. At dense the prefill is at the tensor
floor; at sparse it is significantly below FlashAttention, down to the overhead floor, which is small. Decode the same:
its latency falls nearly exactly with sparsity. The intra may be a constant cost at every density as long as it is low.
Matching FlashAttention at sparse while doing many times less useful work is a failure, reported as an unexplained loss
with each resource's floor against its measurement.

## Why

Blake (2026-09-30): "at dense we are at the tensor floor, at sparse we are significantly below FA, down to basically the
overhead floor which is ideally small"; decode "such that our latency nearly falls exactly with sparsity". Parity is a
failing grade (Blake, 2026-08-20).
