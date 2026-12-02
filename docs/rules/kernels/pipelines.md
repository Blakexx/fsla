---
id: kernels/pipelines
rule: Overlap holds at least two stages in flight with full and empty barriers, a ring as deep as hides its latency within the resources, and every asynchronous write states its issue edge and its completion edge.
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

## Depth

A ring's depth is not fixed: it is what is needed to hide the latency, within the resources available -- the stages a
named tile of the card's budget holds, never a literal two. Two stages are the least that overlaps; a kernel takes its
ring tiles from what its layout leaves, and its depth is that count.

Blake (2026-12-02): "ring size need not be fixed, it is based on what is needed to hide latency, and what resources are
available, this is the case of all pipelining in kernels".
