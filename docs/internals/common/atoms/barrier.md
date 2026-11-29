# `common/atoms/barrier.cuh` — the barriers

Mirrors `csrc/fsla/src/common/atoms/barrier.cuh`, a concern of the baseline operations ([`../ops.md`](../ops.md)): the CTA's and named rendezvous, the mbarrier's phases, the warp's edge and the publish fence.

- `rendezvous()`: every thread of the CTA arrives and all prior shared accesses are ordered before all subsequent
  ones; also the WAR fence that lets a ring slot be overwritten. <a id="rendezvous-group"></a>`rendezvous_group(id, n)`
  is the same restricted to `n` warp-aligned threads at named barrier `id` (id 0 is the CTA's and is not offered;
  sm_90 provides sixteen). `rendezvous_arrive(id, n)` arrives there without waiting: a producer's stores before
  it are visible to every thread past the barrier's `rendezvous_group` (PTX: an arrive synchronizes with the sync on
  the same barrier), so a role hands its output to another and runs on. <a id="rendezvous-if"></a>`rendezvous_if(cond)`
  is `rendezvous()` predicated on a CTA-uniform `cond` (PTX allows a predicated `bar.sync` where every thread
  evaluates the condition alike): one instruction, so where a barrier is needed only sometimes no branch splits the
  block (the carry's rendezvous on its step words' `reuse`; the carry is designed, not built).

- <a id="mbarrier"></a>`mbar_init`, `mbar_arrive`, `mbar_wait`: an `mbarrier`
  completes a phase at `count` arrivals and flips its parity. A thread's own arrive releases its
  prior shared stores; a wait acquires. `mbar_wait` is a `test_wait` spin, cheap when the phase is already complete,
  which is the case a design arranges. `mbar_test` asks once, for a loop that does other work while copies have not
  landed (its answer voted over the warp before it steers a branch). `mbar_arrive_landed` arrives when the thread's
  asynchronous copies issued before it land (`cp.async.mbarrier.arrive.noinc`): it does not raise the pending count, so
  the barrier's `count` includes it, and it releases no plain store -- a word stored beside the copies goes behind a
  plain `mbar_arrive` of its own thread.

- <a id="suspended"></a>`mbar_wait_suspended`: the same wait by `try_wait`, which may suspend the thread until the
  phase completes or the system's time limit passes, where `mbar_wait`'s `test_wait` issues every trip it waits: the
  wait of a role that has nothing to do until another role arrives (the carry's roles; the lab's composed kernel waits
  so, [`../../../lab/carry_token.md`](../../../lab/carry_token.md)).

- <a id="warp-sync"></a>`warp_sync()`: `bar.warp.sync 0xffffffff`. `__syncwarp()` at a site the compiler cannot prove
  convergent lowers to a CALL into `__cuda_sm70_warpsync`; the instruction keeps the edge a single WARPSYNC (no
  shipped caller).

- <a id="publish-fence"></a>`publish_fence()`: the order between a unit's shared writes and the flag that publishes
  them, at BLOCK scope: producers and consumers that are warps of one CTA need no device-scope fence, which would
  order traffic no participant can observe (no shipped caller).

- <a id="device-fence"></a>`device_fence()`: `fence.acq_rel.gpu`, the order between a thread's global accesses and the
  device counter that publishes them (release) or after which it reads them (acquire). It compiles to the GPU-scope
  memory barrier of all accesses and an L1 invalidation; `__threadfence()` is the sequentially consistent `fence.sc.gpu`
  (the barrier's sequentially consistent form), whose total
  order no publish or consume pair needs. Either is priced as a wait of at most a round trip on the thread's outstanding accesses
  ([`../../tools/budgets.md#prices`](../../tools/budgets.md#prices)); their difference on the card is unmeasured.

- <a id="async-fence"></a>`async_fence()`: `fence.proxy.async.shared::cta`, the order between threads' shared-memory
  writes and an asynchronous operation's read of them (a tensor step's operand tile, a bulk copy's source): issued
  after the stores and before the barrier that hands the tile on (no shipped caller; the carry is designed, not built).

- <a id="dependent-launch"></a>`dependents_launch()` and `dependency_wait()`: the two edges of a PROGRAMMATIC DEPENDENT LAUNCH (sm_90+;
  the dependent launched with `cudaLaunchAttributeProgrammaticStreamSerialization`). `griddepcontrol.launch_dependents` in a primary's
  CTA lets the grid's dependents be scheduled once every CTA of the primary has issued it or ended; a launch that is not programmatic
  ignores it. `griddepcontrol.wait` holds the issuing thread until every primary grid has ENDED and its writes are visible to the
  dependent's grid, so a thread's reads of what a primary wrote come after it, and what the dependent does before it (its prologue)
  overlaps the primary. The planning launch issues the first in every CTA at entry and the carry's entry the second in every thread
  after its prologue ([`carry_plan_kernel.md`](../../carry_plan/carry_plan_kernel.md#launch),
  [`carry_entry.md`](../../carry/carry_entry.md)); [`launch_gap`](../../../lab/launch_gap.md) asks what gap it leaves.

- <a id="grid-flag"></a>`flag_release(p, v)` and `flag_acquire(p)`: a word between CTAs of one grid, `st.release.gpu` and
  `ld.acquire.gpu`: the writer's prior writes are visible to a reader whose acquire returns the written value. A reader may spin on
  it only where the writer's CTA is resident whatever the reader does: the planning launch is launched cooperatively, every CTA
  resident at once ([`carry_plan_kernel.md`](../../carry_plan/carry_plan_kernel.md#flag)).

- <a id="expect-bytes"></a>`mbar_expect_bytes(a, bytes)`: an arrival on `a` that states the bytes an asynchronous copy
  (a tensor copy, [`copy.md`](copy.md#stage-box)) completes the phase with; the phase completes once its arrivals are in
  and the stated bytes have landed.
