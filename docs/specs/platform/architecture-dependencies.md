---
id: platform/architecture-dependencies
spec: Each mechanism's Hopper form, named with the architecture features it rests on.
applies-to:
  - "csrc/fsla/src/**"
---
## What

| mechanism | the form (Hopper, sm_90) |
|---|---|
| the operands | u8 rows expanded to bf16 where they are staged, a scale or coefficient multiplied in fp32 there; bf16 values as stored |
| the tensor products | `wgmma`: B from shared memory by descriptor, A from shared memory or registers; fp32 accumulate; integer u8 for a window's pair products of rows, exact |
| state in the register file | a role a warpgroup, registers moved between them by `setmaxnreg` (one count a whole warpgroup) |
| <a id="staging"></a>operand staging from DRAM | contiguous rows by TMA box loads into rings landed on mbarriers, descriptors built at run time; scattered rows, each its own request, by warps' own loads |
| run-time addressing | uniform-datapath registers from the prologue, paired with run-time descriptors |
| the output's sum | fp32 inside a CTA and across CTAs, `red.global` by the widest vector the channel span allows |
| <a id="smem-pressure"></a>shared memory under pressure | a continuum: the buffers' depths give way first, then the unit of work shrinks; the card's shared memory read where the kernel is entered (227 KB of 228 a CTA on the H100) |
| the closed world | the declared targets and the per-build gates, the device stamp |

A dependency the next generation changes is cited from a documented fact when the port is designed, never invented
beforehand.

## Why

Blake (2026-11-29): the earlier rule, a Hopper and a Blackwell form for every mechanism, "degrade[d] into agents
inventing things"; a design names what it rests on and the choices stay at the primitive.
