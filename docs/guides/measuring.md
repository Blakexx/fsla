# Measuring a kernel

How a measurement is taken, compared and read. The rules are
[`rules/measurement/comparisons.md`](../rules/measurement/comparisons.md),
[`rules/measurement/verdicts.md`](../rules/measurement/verdicts.md) and
[`rules/kernels/measurement.md`](../rules/kernels/measurement.md); the kernel's own loop is
[building with warpline](building-with-warpline.md) and its bound is [floors](floors.md).

## Comparing two builds

- Two builds are compared only inside one interleaved session: the declared timing session, the baseline a bundle of its
  commit, at the card's own clocks, each member's clock reads recorded beside its samples -- or by the profiler's cycles of
  one launch each. Times from separate runs are never compared. A locked clock is for isolation work (a component's
  cycles in its kernel's stamped run, one mechanism targeted), never a claim about real-world performance.
- The comparison is valid only with the same grid and block (`launch__grid_size`), the baseline run with its own
  schedule for the cell, `smsp__inst_executed`, `sm__cycles_active` and `sm__cycles_elapsed` beside the time (idle SMs
  and tail waves are reported, not inferred), and the GPU quiet (no sanitizer or profiler child alive).
- A change to a shared body is timed at both ends at scale -- the sparse and the dense cell -- before it is called a win:
  a run-to-run swing of a couple of percent hides a dense loss a session's repeats show. A form that wins on one card and
  loses on another is taken only with the trade written down.

## Reading a measurement

- Time decides; counts describe. Two forms with identical sectors and issues can differ by a tenth in time on
  long-scoreboard stalls: time, IPC and stall reasons decide. A change whose instruction count falls while its time
  rises is a loss.
- "Issue active at X%" is a ratio over active cycles and says nothing of the instruction count; the count is read, never
  inferred. Tensor utilization is the MMA count times the cycles an MMA holds the pipe, over scheduler cycles -- never a
  profiler's pipe-active ratio normalized to a rate the kernel does not run at.
- An instruction count is time only when the sampler agrees (a spin that is 10% of instructions and 0.1% of samples is
  issue slots, not time); a bank conflict is time only when its line's sample share agrees.
- A barrier's wait belongs to whichever phase issues the first instruction depending on it: a deferred-blocking barrier
  lets a clock read placed after it issue at arrival, charging the wait to the next phase. A wait is read only from
  per-warp arrival stamps taken before the barrier.
- A stall census is read per line: per component it says a warp waits, per line on what.
- An instrument's denominator is read off the kernel: a tool comparing a measurement to an ideal states where the ideal's
  count comes from.
- A measured number is a correct kernel's: a kernel is measured only as a build its oracle tests grade.

## A miss

A component's theory -- what the form must do to its counts and why -- is written as its budget line before the build,
and the measurement is read against it. A miss is explained by a measurement that ISOLATES the mechanism (a line, a
counter, a life range, a variant that removes one thing) before anything is reverted; "it did not work" is no
explanation. A form that loses stays open until a mechanism-level explanation closes it.

When a model and a measurement disagree, find which one is wrong before trusting either. One point never validates a
model: a model's reading of a kernel is trusted after two forms of the same loop were measured and both reproduced, and
a second point that misses names what the model lacks. A stub prices only its own access pattern: before a part's trivial
form is read as a win, what it actually writes is read.

The measurement system is a decision tree that only grows: a number computed by hand in a debug session becomes a step of
it the same day, and a question two mechanisms fit equally stays open until a reading splits them. An instrument that can
report a stale artifact is fixed before its numbers are used again.
