---
id: interface/descriptors
spec: Each call builds its descriptor -- the validated context of every device fact and call fact -- and matchers pick the arm; there is no plan object.
applies-to:
  - "fsla/ops/descriptor.py"
  - "fsla/ops/produce.py"
  - "csrc/fsla/src/common/plan/**"
  - "hardware/**"
---
## What

A DESCRIPTOR is the validated run-time context of a call: every device fact (from the card's hardware facts) and every
call fact (the bundles' extents and declaration, whether a decay and a state are handed, the operands' device), checked
against the contract before any launch, reusable and hashable. It is built by each call from what it is handed, through
the producer's memoized builders (`fsla.ops.produce`).

MATCHERS distil the descriptor to an ARM, one compiled instance of a kernel; the set of arms is generated from the
families' declarations, never kept as a list, and adding an arm is adding descriptors. A user never registers an arm at
run time ([shipping](../build/shipping.md)).

A descriptor field that states a choice names an ACTION (a side of a level walked by its lists), never a property of the
data (dense, sparse, an activation, a count of live digits). Everything derived from the facts -- the window, the grid,
the segment, the workspace's layout -- is computed by the family's ONE launch function in `common/plan/` right before the
launch and stored nowhere; only `common/plan/` reads hardware facts. <a id="plan-never-changes-result"></a>What a kernel decides during the call from the call's
own data (the prefill's carve and tiles, from its densities) never changes the result: forcing any of it on the same data
matches the oracle.

Inside, one launch bundle a kernel family (`DecodeLaunch`, `PrefillLaunch`) carries three named parts -- the descriptor,
the operands (the masks among them) and the workspace -- built by a call's launch step and never public. The workspace is
sized by the call's descriptor and passed between the call's steps. A mask is an operand, not a descriptor field.

SELECTION IS GENERIC AND SWAPPABLE: descriptor, then matcher, then arm; the dispatch consumes the arm alone, so a
matcher's logic -- a cost model among them -- is replaced without its callers changing.

## Why

Blake (2026-08-05): selection stays generic and swappable, so his own re-derivation of the heuristics later is a swap;
(2026-11-22) "data chagnes the mathematics, plan changes the execution of those mathematics. thats the exact spec
we want"; (2026-12-01) "There is no plan anymore, that's why there is the descriptor system" and "Arm registration is just
be adding new descriptors. That's the paved path".
