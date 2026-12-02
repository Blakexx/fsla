---
id: style/cuda
rule: Device code keeps its primitives and indices disciplined: inline PTX only in common/atoms/, threadIdx and blockIdx read only at a kernel's entry, every __global__ states __launch_bounds__, and only compile-time-bounded fragment loops unroll.
applies-to:
  - "csrc/fsla/src/**"
enforced-by: //:lint_standards (check_unroll_discipline), //csrc/fsla:ast_grep, //:inline_ptx, //:ratchet_index_at_entry (a read of a builtin below the entry; a host launch configuration's own `config.gridDim = ...` is a member write and passes), //:launch_bounds, //:ratchet_strong_types; review: whether a strong type is the interface's own unit
---
Shared-memory addresses and byte counts at an atom's interface are strong types, never raw integers. A `static_for` whose bound is a leaf count, a channel count or their product is wrong.

## Good

```
#pragma unroll 1
for (int w = 0; w < windows; ++w) { ... }        // a dynamic loop says so
static_for<kMTiles>([&](auto m) { ... });         // a fragment mode
```

## Bad

```
static_for<kLeaves * kChannels>(...);             // unrolled per leaf: thousands of bodies
asm volatile("ldmatrix...");                       // in a kernel body, not an atom
int lane = threadIdx.x & 31;                       // deep inside a component
```
