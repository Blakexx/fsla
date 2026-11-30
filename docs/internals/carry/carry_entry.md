# The carry's entry (`csrc/fsla/src/carry/carry_entry.cuh`)

THE CARRY AS THE PLANNING LAUNCH'S DEPENDENT: its arguments, its prologue as the design states it, each role's head (its registers, the wait for the plan's
grid, the plan's read) and the dependent launch. ITS BODY IS THE CARRY'S CTA ([`carry_kernel.md`](carry_kernel.md#the-cta): `carry_cta` passes `roles`
each role's whole body); the lab's [`carry_plan`](../../lab/carry_plan.md) gives it a body of its own that checks the plan it read, so the planning
launch's cost behind the carry's prologue is measured apart from the carry's work.

## <a id="args"></a>The arguments

`CarryArgs`, the carry's whole signature, one `__grid_constant__` parameter: the workspace (the plan's record first, then the range words at the layout's
regions, [`../common/plan/carry_plan.md`](../common/plan/carry_plan.md)) and its layout; the values (bf16 `[B, T, H_w, d_v]`); each level-side's routing
bytes (u8 `[B, T, H_side, width]`, a row unit-max: the bundle's rows) and its rows' fp32 scales (`[B, T, H_side]`); the state's planes in and out ([the line](../../architecture/hopper-carry.md#the-scales-the-den-and-the-outputs-line) is
fp32: the `bound` and `growth` pointers no design reads, and the carry's rewrite deletes them); the output's `num` and `den`; the call's
sizes (tokens, windows, write and read heads a batch and the read heads a write head, `d_v`, the arm's channel share and slices, levels and widths, a CTA's leaves; the grid is (box, write head, batch)). The fields
are the design's operands; which of them the built carry reads, and how, is the carry's build's.

## <a id="prologue"></a>The prologue

WHAT A CARRY CTA DOES BEFORE IT READS ANYTHING THE PLAN'S GRID WRITES (`prologue`): the slots' barriers made -- a full and an empty `mbarrier` a
(consumer, slot), the two folds' and the readout's, two slots each ([`../../lab/carry_roles.md`](../../lab/carry_roles.md)'s composed CTA; the rings'
depths are NOT DESIGNED), a full one a (ring, slot) counted by its supply warp's lanes twice, each lane's copies landed and its stores released (`kFullArrivals`, 64), an empty one a (consumer, slot) by the consumer warpgroup's 128 threads -- the asynchronous
proxy's fence and the CTA's barrier. THEN EACH ROLE'S HEAD (`roles`): its registers set once (the folds up to 184, the readout down to 80, the supply
down to 64: [the supply's registers](carry_supply.md#registers)), then `griddepcontrol.wait` in every thread
([`dependency_wait`](../common/atoms/barrier.md#dependent-launch)), then the plan's record read (`read_plan`: the box, both tiles, the output line).
EVERYTHING ELSE THE DESIGN'S CTA DOES READS THE PLAN: the box's state load at entry (the box's shape is the plan's), the tiles' lists (the range words
and the tiles are the plan's), the work function's piece count (`kmax`, the carve's, read only by its line choice). So the prologue the search can hide behind is the barriers and the
registers alone, predicted a few hundred cycles against the search's measured 5.4 to 17.5 us ([`../../lab/carry_plan.md`](../../lab/carry_plan.md)):
THE SEARCH IS PREDICTED NOT TO HIDE. The ruling owes this check ("the built carry's prologue measured against the search; if the search does not hide,
the cost is re-examined"); it is reported, not decided here.

## <a id="launch"></a>The dependent launch

`launch_dependent(kernel, grid, smem, stream, programmatic, args...)`: `cudaLaunchKernelEx` with `cudaLaunchAttributeProgrammaticStreamSerialization`,
512 threads a CTA; captured in a graph, the attribute becomes the graph's programmatic edge. A carry CTA takes a whole SM, so under the programmatic
attribute its CTAs enter only on SMs no plan CTA holds: the search's and the writers' SMs take theirs after the plan ends
([`../carry_plan/carry_plan.md`](../carry_plan/carry_plan.md#writers)).
