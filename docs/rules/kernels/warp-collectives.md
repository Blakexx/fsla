---
id: kernels/warp-collectives
rule: A warp collective never sits under a short-circuit or a lane-divergent predicate, every lane that accessed the data fences, and a barrier-free region is declared.
applies-to:
  - "csrc/fsla/src/**"
enforced-by: //csrc/fsla:ast_grep (warp_collective_shortcircuit, leader_only_fence), //:lint_standards (check_barrier_free_regions)
guide: docs/guides/debugging-hangs.md
---
A fence orders only the fencing thread's own accesses: every lane that wrote the data fences before the `__syncwarp` ahead of a one-lane publish, and every lane that reads after a one-lane check fences after the broadcast.

## Good

```
auto b = lane_broadcast(x);   // every lane
if (part) use(b);
```

## Bad

```
if (part && lane_broadcast(x)) ...   // splits the warp at the collective
```
