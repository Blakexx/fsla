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

<a id="widths"></a>A kernel's level width fact (`width_bits_k`) is the log2 of an ALIGNED width, a power of two from 16 to 256: the
kernel ops' descriptors take no other. Any logical width from 1 to 256 is the producer's, which writes the aligned
topology ([two topologies](../state/format.md#two-topologies)).

MATCHERS distil the descriptor to an ARM, one compiled instance of a kernel; the set of arms is generated from the
families' declarations, never kept as a list, and adding an arm is adding descriptors. A user never registers an arm at
run time ([shipping](../build/shipping.md)).

THE ARMS COME FROM THE DESCRIPTORS THROUGH THE MATCHER, one way for every family that has one: a kernel registry
(`hardware/kernels/<kernel>/`, its `schema.json`) holds its ACTIVE descriptors (`descriptors/`), the contract its kernels
serve, and its OWED ones (`descriptors/owed/`), the contract not served yet, each naming the kernels it waits on and refused
at run time as not built until it is folded into the active set. The build's arm generator (`arms_gen`) evaluates each
family's matcher -- its launch function's arm half, exact over a descriptor's ranges -- over its kernel's active descriptors:
decode's over decode's, the planning launch's, the carry's, the intra's and the readout's (`common/plan/prefill_arms.h`)
over the prefill's, each reading the part of the descriptor its arm is keyed by. A descriptor no arm covers fails the build, naming a
point of it; the arms the descriptors reach are the family's arms, so a listed arm no descriptor reaches cannot be built
(a family whose arms the graph needs at load time commits them, held to the generator's output:
[the build graph](../../guides/build-graph.md#arms)). Each of the prefill's hosts dispatches the arm its matcher picks from
the call's descriptor. An op's kernels share its descriptors (the prefill's four, each matcher mapping them its own way); a
different op, or a different profile of one, has its own registry: the PRODUCER's forward (`hardware/kernels/produce`) and
its backward profile (`hardware/kernels/produce_backward`, the training forward that writes the lo plane), each stating every
fact that enters it -- any logical level width 1 to 256 (`width_k`, 0 for an absent level; the aligned widths are the one
shared padding function's, never a fact) -- and the producer's matcher (`common/plan/produce_arms.h`) maps the forward's to
its arm without the lo plane and the backward profile's to its arm with it.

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
