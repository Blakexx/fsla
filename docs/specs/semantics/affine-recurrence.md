---
id: semantics/affine-recurrence
spec: The state update is affine in the input and never reads the state.
applies-to:
  - "fsla/ops/naive.py"
  - "csrc/fsla/src/carry/**"
  - "csrc/fsla/src/decode/**"
---
## What

M[t,s,:] = keep[t,s] M[t-1,s,:] + W[t,s] v[t,:]
    d[t,s]   = keep[t,s] d[t-1,s]   + W[t,s]

`keep`, `W` and `v` are functions of the inputs alone (routing amplitudes, decay dials, values). No update depends on what
the state holds: no delta rule, no erase-then-write against a read of the state.

## Why

Blake's veto (2026-07-31), and (approved 2026-12-01): "The update never reads the state: every window stays a matrix
multiply and every unit independent."
