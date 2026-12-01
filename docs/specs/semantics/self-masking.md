---
id: semantics/self-masking
spec: A route not taken is an exact zero and changes nothing: reading too much costs time, never correctness.
applies-to:
  - "fsla/ops/naive.py"
  - "csrc/fsla/src/**"
---
## What

If `W[t,s] = 0` exactly, step `t` leaves leaf `s` bit-unchanged: the clock does not tick (`c = 0`, `keep = 1` exactly for
every rate in `[0, 1)`), the value state and the mass keep their bits. On the read side a leaf whose state is zero adds
exactly zero to the numerator and the denominator: it is absent from the ratio rather than diluting it. So a kernel may
read more leaves than are live (over-fetch costs bandwidth, never correctness); storing an untouched row and skipping it
give the same bits; and a flag that overstates what is live is safe to trust unchecked.

## Why

Blake (approved 2026-12-01): "Dead routes are exact zeros, so reading too much costs time but is never an error."
