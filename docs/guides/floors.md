# Floors: a kernel's work, its time and its bound

How a kernel's floor gate is built (`bazel/floor.bzl`, declared next to the kernel by `bazel/measurements.bzl`). The floor is
a lower bound and predicts nothing; this tree's part is each kernel's work function and the wiring -- which cell, which card,
which time, and the line. The pricing and the judging are warpline's (`warpline.floor`, at the commit `MODULE.bazel` pins). The rule is
[`rules/kernels/measurement.md`](../rules/kernels/measurement.md).

## How work becomes a floor

- A kernel's WORK is declared by phase, each phase the whole launch's work on each stream: HBM bytes read and written,
  L2 bytes (each SM's own lines, or a table every CTA shares, by its footprint), shared-memory bytes, MMAs of a shape and
  dtype, and warp instructions by class.
- The card's FACTS are warpline's, in their canonical units: an SM's own streams (tensor, issue, shared) a cycle an SM
  with no clock, the device's streams (HBM, L2) a nanosecond. A floor is therefore a function of the SM clock, and
  warpline.floor names the binding stream and the crossover clock where it changes; a stamped run records its effective
  clock (cycles over nanoseconds) and is compared with the floor at that clock.
- A PHASE'S FLOOR is the largest of its streams' times, and that stream BINDS it. Phases declared to run at once (an
  overlap set) take the largest of their summed work on each stream.
- THE LAUNCH'S FLOOR is the larger of the SMs' own streams' phase floors summed in sequence and each device stream's work
  over the whole launch. Its stream binds the launch, and the idle check reads its family.

## <a id="a-kernels-measurements"></a>A kernel's measurements

A kernel's measurements live next to it, in its own `BUILD.bazel` (`csrc/fsla/src/<kernel>/`). `:time` is the iterative run and
the canonical time: a devtools timing session (`device_session(..., split_store = True)`) over the kernel's timing entry
(`//measure:<arm>_<cell>`), on a card to itself at its own clock, which the session records; Modal or a box runs it,
whichever the router places it on. devtools' one stopwatch gives every call its host time, its GPU time (its kernels' own
device time, from activity tracing) and its breakdown (each kernel's window in the call's host window, and where the device
waited on the host). `bazel build :time` measures and prints them, its rounds' spread, the clock and the box, storing
nothing, so a tree with uncommitted changes is measured; `bazel build :time.store` stores the same measurement at its label,
refusing uncommitted changes, and the gate reads the stored GPU time. The op's own `:time` is the same session over the
whole call, and has no warpline run.

`:floor` is the gate on the stored time (`kernel_time_floor`, bazel/floor.bzl): the newest stored `:time` in the pinned
data (`stored_time`: its median and the clock it ran at), and the kernel's work function priced by warpline's floor at that
clock (`warpline floor --time`): within the project's factor (`FACTOR`) of the floor and not under it. A kernel known to be
over its bound has an OWED gate (`owed = "<why>"`): it passes while the kernel is over and fails once it is within, so a
kernel that arrives flips it. `:inspect` is for debugging and inspection, never a gate: one warpline session over the
kernel's call on its cell (`measure/kernel_inspect.py`, an instrument on a card that keeps its directory, `inspect.dir`),
the plain library profiled -- its samples grouped into the kernel's regions file beside it, its time-sampled series -- and
the coarse-stamped library's records, each build running the call `reps` times back to back, overlapped into one view
(warpline's set: each build's cost against plain, the samples folded over each build's segments -- its whole call where it
stamps none -- beside every record's phases). `:time` and `:inspect` are a target a clock of `kernel_measurements`'s
`clocks` (`:time.<mhz>`, `:inspect.<mhz>` locked by the router; the unsuffixed ones at the card's own clock).

    bazel build //csrc/fsla/src/carry_plan:time          # the planning launch, timed and printed
    bazel build //csrc/fsla/src/carry_plan:time.store    # the same, stored at @fsla//csrc/fsla/src/carry_plan:time
    bazel test //csrc/fsla/src/carry_plan:floor          # the stored time against the floor
    bazel build //csrc/fsla/src/carry_plan:inspect       # the session, kept in .bazel/bin/.../inspect.dir

## <a id="the-stored-record"></a>The stored record

A gate judges what the store holds, so no gate reruns the GPU. `:floor` reads the newest stored sample of the kernel's own
`:time` record, keyed by its label (`@fsla//csrc/fsla/src/<kernel>:time`) in the pinned data, through `stored_time`
(`bazel/floor.bzl`, `bazel/stored_time.py`): its one member's median GPU time and the clock it ran at. A new sample is judged
once it is stored and the data pin moves to the commit holding it; with no sample at the pin, the gate refuses by name. A
session that traced nothing (`trace = []`) holds no GPU time and is refused.

## <a id="the-obligation"></a>The obligation

`tools/coverage.json`'s `time`, `stored` and `floor` obligations: a kernel points at its `:time`
(`//csrc/fsla/src/<kernel>:time`), its stored record (`@fsla//csrc/fsla/src/<kernel>:time`) and its gate's test
(`//csrc/fsla/src/<kernel>:floor`), which `tools/lint/coverage.py` resolves to a `kernel_measurements` call in that package's
`BUILD.bazel`, or states why it has none. Beside them are the rest of a kernel's warpline setup: `manifest` and `stamps`,
which every library kernel meets at the build. A launch too small to have a stream to bound (the stamp and clock kernels) is
exempt.
