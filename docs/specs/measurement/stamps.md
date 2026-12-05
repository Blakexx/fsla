---
id: measurement/stamps
spec: A library kernel carries warpline's stamps only in the stamped variant, a build switch; the shipped build has none.
applies-to:
  - "csrc/fsla/src/common/stamp_rows.cuh"
  - "csrc/fsla/src/*/*_stamps.cuh"
  - "bazel/clock_gate.py"
---
## What

The STAMPED VARIANT (`--//:stamped`; `//:library_stamped` builds it beside the shipped one) compiles in each library
kernel's launch edges and its components' regions through `FSLA_STAMPED`, which every unit compiles with; the shipped
build has none, and its clock gate refuses any clock read but the clock instrument's. The switch is the build's, never a
run-time flag: a stamp switched off by a run-time branch costs more than the stamp. The stamped variant is for measurement
alone -- a perf-cell row's stamped run, timed beside the shipped build in the same session; wheels and timing entries
refuse it. <a id="own-declarations"></a>Each variant is gated against its own declarations.

## The API

A kernel stamps with warpline's recorder itself (`warpline/stamp.cuh`: `Cursor`, `mark`, `stamp`; its entry kinds: `kLaunchBegin`/
`kLaunchEnd`, `kPhaseBegin` and a named region's site, `kWaitBegin`/`kWaitEnd`/`kArrive` and `kIssue` for an asynchronous operation),
under `#if FSLA_STAMPED`; the library wraps none of it. Fsla keeps only the switch and the rows' binding, which warpline lacks (it
has no per-library, per-launch binding of a buffer's rows to the launches of several kernels):

- the switch: `FSLA_STAMPED` 1 or 0, `//csrc/fsla:trace_switch`, every unit;
- a kernel DECLARES ITS ROW: `inline constexpr std::uint32_t kStampCap`, the entries a warp's row holds past warpline's head (a
  mark is two entries, a stamp one; the launch's two edges are 4, a region adds what its stamps do). A warp's row is `kHead + kStampCap`
  entries, so a launch's rows are sized from what its kernel declares, never from a fixed row;
- in the kernel: `auto stamps = stamp_rows::warp_cursor<kStampCap>(blockIdx, gridDim, blockDim, threadIdx);` (this warp's cursor over its row of the running launch), then
  `stamps.mark(warpline::id(warpline::kLaunchBegin, 0))`, its regions' `stamps.stamp(warpline::id(kind, site))`, and at its exit
  `stamps.mark(kLaunchEnd)` then `stamps.close()` (the count and capacity at the row's head). A warp that never closes its row
  stamped nothing;
- a kernel at its register budget PARKS the cursor (`stamps.park(&slot[warp])`, `stamps.resume(&slot[warp])`, the whole warp converged): the 16-byte
  `Cursor<kStampCap>::Parked` is the caller's, a named tile of the kernel's shared-memory layout under `FSLA_STAMPED` only (the shipped layout
  has none). The producer's math warps hold the cursor in their slot between their stamps (each stamp is the cursor back, the stamp, the
  cursor to its slot again), so the solve holds none of it in registers: the stamped LO kernel has no spill and no stack frame, as the
  shipped one; a job's window holds it in registers (a job's accumulators, under the solve's peak), where it stamps each stage's wait
  and release;
- at the launch's host site, before it on its stream: `stamp_rows::bind(stream, "kernel_name", grid, threads, kStampCap)` takes the
  launch's rows from the bound buffer (refused with no buffer, or a full one) and points the unit's row base at them (a copy into
  the unit's constant, on the stream), and says whether the site launches now (`if (!stamp_rows::bind(...)) return;`: always in the
  shipped build);
- <a id="bound-before-the-first-launch"></a>A CALL OF SEVERAL LAUNCHES BINDS EVERY LAUNCH'S ROWS BEFORE ITS FIRST LAUNCH, host copies
  only, so no copy sits between two of its launches and its dependent launches overlap as the shipped build's do. Its op runs its
  launches' host halves in the call's passes (`for _ in fsla.ops._ext.call_passes():`, the prefill's planning launch, carry and intra,
  the carry's planning launch and carry): one in the shipped build; in the stamped variant two, the first (`fsla_trace_hold`) taking
  and binding every launch's rows and launching none, the second (`fsla_trace_play`) launching each on the rows the first took and
  binding none, refused where it is not the first's call, and `fsla_trace_done` refusing a call whose second pass left a launch out
  (`stamp_rows::reach`, `hold`, `play`, `done`). A unit's row base is one constant, so a unit launched twice in one call is refused;
  a call made inside another's passes runs in them, and `fsla_trace_bind` ends a held call;
- a run binds `fsla_trace_bind(entries)` (a CUDA int32 `[entries, 2]` tensor, zeroed), lists the launches since with
  `fsla_trace_launches()` (one `kernel first blocks warps cap` line each, `first` in entries) and writes a launch's record with
  `fsla_trace_write(host_entries, launch, name, plain, recorded)`. The entries a call needs are the sum over its launches of
  `blocks * warps * (kHead + cap)` (`perf_run.entries_for`). A stamped task's build binds scratch rows first (`perf_run._built`): a subject's build calls its launch once, and the stamped variant refuses a launch with no rows bound. <a id="across-launches"></a>A call of several launches (the prefill's
  planning launch, carry and intra) is placed on the device's one nanosecond timer from its rows (`perf_run.call_spans`, the stamped
  run's `stamped.call.json`): each launch from its warps' earliest launch-begin mark to their latest launch-end mark, the call from its
  first launch's begin, and each launch's time under the one before it -- what a launch's own record cannot say, its nanosecond axis
  starting at its earliest tie. A kernel's regions are named for the record by the `declare` hook of
  `stamp_rows::write_record` (warpline's `rec.name`, `barrier`, `operation`): a kernel that stamps its edges alone declares none.
  Its `role` hook names a warp's role from its CTA and its warp, the record's `roles/<role>` its phases are under, so a kernel
  of several roles meets its work function's `role/phase` keys (the producer's and the carry's by warp, the planning launch's `search` and
  `writers` by CTA: each kernel's sites, names and roles in its `<kernel>_stamps.cuh`); a kernel of one role is `warp`.

A kernel at its register cap keeps its cursor out of the peak: `cursor.park(slot)` before a role's body and `cursor.resume(slot)` after it
(warpline's, its stamping guide's park and resume; the slot a warp's own 16 bytes in shared memory the stamped variant alone carries, in a tile's
slack so its tiles and rings are the shipped build's). The planning launch carries the coarse set alone: each warp marks its launch's edges and each phase's start (the search's `cell`, `keys`, `chunks`, `entries`, `boxes`, `least`; a writer's `stage`, `wait`, `write`), nothing inside a loop: its sites, names and roles in its stamps header. The carry stamps each warp's role phase (`fold`, `read`, `supply`, after the plan is read) and,
inside it, its regions, waits and arrivals a window, the cursor parked across the role's body and each group of stamps taking it back and parking it
again ([carry](../kernels/carry.md#the-stamps)): its sites, names, barriers and roles in its stamps header. The producer stamps
each warp's phases (`load`; a job's `window`, `solve`, `epilogue`) and every wait and arrival beside them: a stage's FULL wait
and EMPTY release by the math warps, the loader's EMPTY wait and the copies it issues (an operation each stage, its landing
the FULL wait's end), the CTA's two `__syncthreads` and a bias row's rendezvous (each a rendezvous, its end after
`after_wait`), so the record's waits, arrivals and path are measured, not inferred: its sites, names and barriers in its
stamps header. The intra stamps its roles'
phases and, inside them, its regions (a trip, a consumer's level and value steps, the producer's writer factors: warpline's user
kinds named `X.begin` and `X.end`), its waits on each barrier, its arrivals and its copies' issues, its row sized for a whole
window of trips: its sites, names, barriers and operations in its stamps header.

## Why

Blake (2026-11-29): "i thought they are supposed to generally eb controlled by a compile flag so in actual prod they arent
used". Blake (2026-12-02), on binding a call's launches' rows: "'Make all the copies before the first launch' is ok".
