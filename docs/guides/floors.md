# Floors: a kernel's work, its bound and its runs

How a kernel's floor gate is built (`bazel/floor.bzl`, `bazel/perf_run.bzl`). The floor is a lower bound and predicts
nothing; this tree's part is each kernel's work function and the wiring -- which cell, which card, which runs, and the
line. The pricing and the judging are warpline's (`warpline.floor`, at the commit `MODULE.bazel` pins). The rule is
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
the coarse-stamped library's record, merged into one view (warpline's set: each variant's cost against plain, the merged
record, the samples laid under the stamped phases, a trace).

    bazel build //csrc/fsla/src/carry_plan:time          # the planning launch, timed and printed
    bazel build //csrc/fsla/src/carry_plan:time.store    # the same, stored at @fsla//csrc/fsla/src/carry_plan:time
    bazel test //csrc/fsla/src/carry_plan:floor          # the stored time against the floor
    bazel build //csrc/fsla/src/carry_plan:inspect       # the session, kept in .bazel/bin/.../inspect.dir

## A kernel's gate

    load("//bazel:floor.bzl", "kernel_floor")
    kernel_floor(name = "<kernel>", cell = "<a central cell>", rates = "<the card's facts>",
                 row = "<perf-cell row>", kernel = "<function>")

A kernel's work is a FUNCTION of its cell: `measure/floors/<name>_work.py`'s `work(descriptor, cell)` (the kernel's descriptor, `{}` where none is given, and the central cell's facts,
`@fsla_cells//:cells.bzl`'s `CELLS`) to the kernel's `warpline-work/1` object. A cell the function cannot price is refused
in words, never priced at a guess. A kernel whose design is priced at run time by a C++ model (the carry's carve, compiled for
the planning launch from `csrc/fsla/src/common/plan/carry_work.h`) declares its work from that same text: its work function
runs the planner's host tool (`plan_tool --carry-carve`) on the cell and declares the quantities the model prices, so a
measured miss corrects the model and the floor together. `kernel_floor` makes, in `measure/floors/`:

- `<name>_cell`: the cell's facts as JSON, the object the work function is called with;
- `<name>_bound`: the build action that prices the work at the card's facts into the FLOOR and the expected BAND of each
  profiled counter, and writes the bound: at most 1.15x the launch floor and at least the floor on `launch/grid_ns` (the
  span of every CTA's launch at once), the kernel present, the idle check, each counter within its band;
- `<name>_floor`: the bound over the kernel's run manifests on that cell, judged as one. A refusal names the figure, the
  floor and the binding stream, or the counter and whether the kernel's work is under- or over-declared.

## <a id="the-runs"></a>The runs

A gate's runs are `warpline run`'s run manifests: a STAMPED run's (`warpline run --stamps`: the launch, the window, the
roles' phases), which the time and the idle check read, and a PROFILED run's (`warpline run --profile` with the metrics
the floor prints), which the bands read. A stamped run that is also profiled is timed under the profiler's conditions, so
the two are separate runs of the same build on the same cell.

A library kernel's runs on a perf cell are one PERF-CELL ROW (`bazel build //measure/floors:<name>.perf_run.store`, declared in
`measure/floors/BUILD.bazel`), made of PIECES, each a device action of its own, so a spot box lost under the row reruns the
piece in flight and no other (Blake, 2026-12-02): `<name>.perf_run.profiled`, `.profiled_<variant>` and `.timed`, then
`<name>.perf_run`, a CPU action that assembles their directories into the sample the store step stores. Every piece's needs
are sm_90a with the device, its counters and its clock held by the worker (one need set, so every piece runs at the same
locked clock), so Bazel routes it to a platform that serves them; a machine that serves none refuses it by name. A piece's
action lays out the row's tree and runs `tools/perf_run.py piece` with the graph's Nsight Compute, and writes the piece's
directory and `piece.json`, the box it ran on (`host`, its devices and their SM clock, the date). The sample's inputs hold
both builds' static manifests, so the row runs only on builds whose checkers passed. The pieces, in order:

- THE PROFILED PIECE of each build (`<piece>/profiled`; the shipped build's, and a variant's own): the arm's first launch
  outside the profiled region and one inside, the metrics those the kernel's floor expects (`warpline.floor.metrics` of its
  work function), or warpline's standard counters for a kernel no work function prices yet; with `profiled.launches.json`,
  the launches in the order they ran;
- THE TIMED PIECE, every build in ONE session on ONE box, because a twin compares a plain time and a stamped time and the two
  must be one box's: THE PLAIN TWIN'S TIMES (`plain.times.json`: each kernel's median device time over `--reps` calls), then
  THE STAMPED RUN of the stamped variant (`//:library_stamped`, `stamped/`): its own times over the same calls, then one call
  with the rows bound, each launch's record written by warpline's host writer and its run manifest placed at the profiled
  launch of the same function and ordinal (the timed piece takes the profiled piece's `profiled.launches.json` for them), so
  the gate judges the two runs as one kernel.

THE ASSEMBLED SAMPLE keeps the files and names the one session wrote (`profiled/`, `plain.times.json`, `stamped/`,
`static/<build>/`), so the gate reads it as it did, and its `runs.json` names each piece (`pieces`: `profiled:<build>`,
`timed`; its box, devices and date); the provenance names `hosts`. THE PROFILED RUN AND THE TIMED RUN MAY BE TWO BOXES' (the
counters the bands read are the work's, not the clock's; the twin is one box's by construction); the assembly refuses pieces
of different card models. A stamped run that is also profiled is timed under the profiler's conditions, so the two stay
separate runs of the same build on the same cell.

A row may name BUILD VARIANTS (`perf_run(..., variants = ["decode_eight_warps"])`), each a measurement-only switch
(`VARIANT_SWITCHES`, `bazel/private/contract.bzl`; the gate and the wheels refuse every one). The row's tree then holds each
variant's plain and stamped library (`variant_library`: `//:library_<variant>`, `//:library_stamped_<variant>`) beside the
shipped build's and its static manifests among the row's inputs, and its pieces run the shipped build and each variant: one
profiled piece a build, and ONE timed piece (`perf_run.py piece --variant NAME=PLAIN,STAMPED`) holding the twins' times
INTERLEAVED (`ROUNDS` rounds, each build's calls in turn, its time the median of its rounds' medians), then the stamped runs. Its output is
a directory of samples, `shipped/` at the row's label as ever and `<variant>/` at `<label>.<variant>` -- its own runs and the
static manifests of its own builds (`static/<variant>/`, `static/stamped_<variant>/`), its semantics naming the variant -- so
the floor gate's newest sample at the row's label is still the shipped build's. The decode comparison's rows are
`decode_step_g1` and `decode_step_g4` (`measure/floors/BUILD.bazel`).

A STALL CENSUS row names profiler SECTIONS (`perf_run(..., sections = ["SourceCounters", "WarpStateStats"])`, `perf_run.py piece
--section NAME`) its profiled run collects beside the floor's metrics: the source page a launch (`profiled/source.<i>.csv`,
each SASS line's instructions and stall samples by reason) and the warp-state statistics, which say per line what a warp
waits on. The floor step's metrics are unchanged, and no other row collects a section, so a stored floor sample stays the
floor's counters alone. The decode step's census rows are `decode_step_stalls` and `decode_step_g4_stalls`, the producer's
`produce_stalls`, the carry's `carry_stalls` and the intra's `intra_stalls` (on warpline's standard counters, as the intra's own
row), each stored at its own label (`bazel build //measure/floors:decode_step_stalls.perf_run.store`), which no floor gate reads:
its stamped run is the stamped variant's, each warp's waits beside its phases.

<a id="regions"></a>A ROW'S REGIONS are the breakdown of its kernel's time (`perf_run(..., sections = ["SourceCounters"], regions =
"//csrc/fsla/src/<kernel>:<kernel>.regions.json")`): the kernel's regions file beside it (`warpline-regions/1`: each region a name
and its source spans, a file or a file's line range) and the shipped library's line listing (`nvdisasm -g -c` of every `sm_90a`
cubin the library embeds, built by the row's tree: `tools/toolchains.py lines`) are handed to the profiled piece, which has each
library launch's run manifest carry warpline's `regions` part -- the launch's source page grouped into the regions, each with its
share of the samples, its samples by stall reason, its executed instructions and its shared wavefronts (warpline's run-layer
guide, "The breakdown"). An instruction no region names is `other`. A variant's profile is not grouped (its
listing is not the shipped library's). The breakdown is the profiler's, on the plain build; the stamps are the timeline only
([stamps](../specs/measurement/stamps.md)).

EACH TASK IMPORTS ITS OWN LIBRARY: the tree holds the shipped build's `fsla_cu13`, so a task's own library (the stamped variant's,
a build variant's) is placed first on its import path and `fsla_cu13/__init__.py` orders the package's directories by that path.
`tests/unit/test_perf_run_tree.py` asks every row's every task, on a CPU (`perf_run.py sample --records-only`), which build
record it loads: `stamped` and `decode_eight_warps` as the task needs.

## <a id="the-stored-record"></a>The stored record

A gate judges what the store holds, so no gate reruns the GPU. The gate names its row: its runs are the kernel's launch in
the newest stored sample of the row's record, keyed by the producing target's label
(`@fsla//measure/floors:<row>.perf_run`) in the pinned data. `stored_runs` (`bazel/floor.bzl`) reads it through the
results store's reader. A new sample is judged once it is stored and the data pin moves to the commit holding it; with no
sample at the pin, the gate refuses by name and stays `manual`.

## <a id="the-idle-check"></a>The idle check

The floor writes warpline's `idle` declaration beside the bound: the phases (`role/phase`) in which the binding stream's
family (`hbm`, `l2`, `shared`, `tensor`, `issue`) has declared work or a declared overlap with a phase that has some, and
the `serial` phases, each with the reason no overlapped form exists within the resources. A measured phase in neither is
refused, and so is a declared phase the run does not measure.

## <a id="the-obligation"></a>The obligation

`tools/coverage.json`'s `floor` obligation: a kernel points at its gate's test, `//measure/floors:<name>_floor`, which
`tools/lint/coverage.py` resolves to a `kernel_floor` call in `measure/floors/BUILD.bazel`, or states why it has none.
Beside it are the rest of a kernel's warpline setup: `manifest` and `stamps`, which every library kernel meets at the
build, `runs` (its row) and `stored` (its row's sample at the pin). A launch too small to have a stream to bound (the
stamp and clock kernels) is exempt.

## Its own test

`measure/floors/`'s `wiring` is the gate on a test kernel (`wiring_work.py`) at a test card's rates
(`wiring.rates.json`), judged over a stamped run inside the line and a profiled run whose counters are the work's;
`tests/unit/test_floor_gate.py` evaluates the macro file as Bazel does and holds its arguments, and, through warpline's
floor and checkers, that a run over the line, a run under the floor and a run that counts twice the declared bytes are
refused.
