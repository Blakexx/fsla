---
id: kernels/pipelines
rule: Overlap holds two stages in flight with full and empty barriers, and every asynchronous write states its issue edge and its completion edge.
applies-to:
  - "csrc/fsla/src/**"
enforced-by: review: a tenant's two edges are read from its ledger
guide: docs/guides/pipelining.md
---
A wait covers only completion; the issue edge is the barrier after the last read of the old contents by any warp. A role-to-role hand-off between whole warps may be a named barrier.

## Good

A TMA writes a stage after the empty barrier the readers' last read arrives on; the readers wait on its full barrier.

## Bad

A copy issued after the issuing warp's own wait, while another warp may still be reading the old bytes.
