# Pipelining a kernel

How a kernel keeps its binding stream busy: the steady state designed first, two stages in flight, every asynchronous
write's two edges, and no phase that idles the stream the kernel is priced on. The rule is
[`rules/kernels/pipelines.md`](../rules/kernels/pipelines.md).

## Design the steady state first

Before a component is written, the design states ONE WARP's steady-state window (or item) as a timeline: each phase,
the stream it runs under, every load issued a stage ahead of its use (its load-to-use distance in issue cycles against
the card's latencies, warpline's facts), and the registers live in each phase. Components get interfaces split at
those stages -- an issue half and a wait half -- so the composition overlaps by construction, never by a later
rebuild. More warps is not the overlap mechanism: a warp's own steps cover its pipe at the warps a scheduler its
registers admit. Components passing alone and the time going in the composition is the failure this prevents.

A kernel is priced at the LARGEST of its floors (issue, tensor, shared, DRAM), and its design names the overlap that
makes it so: which stream binds, and how every other phase runs under it -- the next stage's loads issued before it, a
second item in flight, steps interleaved. Never instructions alone, and never "fits in the headroom" without the
structure that puts it there.

- A phase between barriers that idles the binding stream is a design defect: overlap it, or show that no overlapped
  form exists within the resources (shared memory, registers) and price it serial. A line is never lowered to admit a
  serial phase.
- The same defect at the warp level: a phase whose warps stall on one dependent chain (low issue, about one eligible
  warp a scheduler) interleaves independent work into it -- the next entry, the next item's loads.
- Work moved across a rendezvous is priced on the critical path first: reordering around a barrier cannot shorten
  warps that all do the same work.

A kernel's `:inspect` shows this from its stamped runs: a measured phase whose binding stream has no declared work and no
declared overlap is idle time the work function must explain, declared serial with its reason or named as a miss
([floors](floors.md#a-kernels-measurements)).

## Two stages in flight

Overlap needs two stages in flight in any form: the second stage is a second shared-memory slot (a ring's next stage),
or registers where the operand is register-resident. FlashAttention-3's producer acquires a stage before issuing, the
consumer waits, issues the GEMM, waits for it and releases the stage at once
(`hopper/mainloop_fwd_sm90_tma_gmma_ws.hpp`, its pipeline types per operand and the invariant documented where it bites).

Synchronization carries exactly two facts, "landed" and "drained": a stage's FULL and EMPTY barriers (mbarriers), or,
where the fact is one role's hand-off to another and both are whole warps of the CTA, a NAMED BARRIER of the two
roles' threads, the producer arriving and the waiter syncing -- cheaper than shared-memory barriers with suspending
waits for a role-to-role hand-off. A copy's landing stays the copy's own. No pipeline state is implicit in loop parity
without a comment naming the invariant.

## The two edges of an asynchronous write

An asynchronous write -- TMA, `cp.async.bulk`, `wgmma`, `cp.async` -- has two hazards, and a wait covers only one:

- its COMPLETION edge (read after write): the wait or barrier phase behind which the first read of the new contents
  stands;
- its ISSUE edge (write after read): the barrier after the last read of the old contents by ANY warp. A warp's wait
  orders that warp against its own copies, never against another warp's reads of the bytes it is about to overwrite.

Every shared tenant an asynchronous operation writes states both edges in its ledger. The two edges are a stage's
empty and full barriers; where a kernel has no stage ring (per-lane copies behind the CTA's own edges), the issue is
placed past the edge that ends the last read.

## Work between an issue and its wait

A warpgroup that issues its steps, commits and at once waits (`wgmma.wait_group 0`) idles its warps for the steps'
whole run and the tensor pipe for the rest of the window. Work that reads none of the group's accumulators -- the next
window's fill, a copy's issue, an arrival -- goes between the issue and the wait. The SASS gate's `wait_after_issue`
counts a `WARPGROUP.DEPBAR` leaving no group in flight whose nearest `HGMMA` is followed by no work of substance (a
load or store, an asynchronous issue, a barrier arrival); a wait kept straight after its issue is declared with its
reason.

## A role's wait

A role's long wait for work suspends at its barrier (`mbarrier.try_wait`); a plain `test_wait` loop spins a test and a
branch a trip. A readiness test a warp branches on is one vote of the warp, never each lane's own read under a
collective.
