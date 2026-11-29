# `bazel/floor.bzl`, `bazel/perf_run.bzl` — the floor gate and its runs

KERNEL_STANDARDS [§28](../../KERNEL_STANDARDS.md#s28) prices a kernel at the largest of its floors and reds a time above 1.15x
of it, and a phase that idles the binding stream; the CONSTITUTION's performance targets price every kernel against floors.
The floor is a lower bound and predicts nothing (Blake, 2026-11-28: "warpline.floor seems fine as the first step of our simple
lower bound, and then we can build the predictive timeline model as its own thing later"). This tree's part is each kernel's
work function and the wiring: which cell, which card, which runs, and the line. The implementation is warpline's module warpline.floor (its file
warpline/floor.py, at the commit MODULE.bazel pins).

## How work over rates becomes a floor

- A kernel's WORK is declared by phase, each phase the whole launch's work on each stream: HBM bytes read and written, L2
  bytes (each SM's own lines, or a table every CTA shares, by its footprint), shared-memory bytes, MMAs of a shape and dtype,
  and warp instructions by class.
- The card's RATES are each stream's work a cycle an SM, measured by warpline's probes on the card. A stream's time is its
  work over its rate times the launch's SMs: an SM's own streams (shared memory, the tensor pipe, issue) in cycles at the
  card's highest probed clock, a device stream (HBM, L2) at the bytes a nanosecond its probe measured.
- A PHASE'S FLOOR is the largest of its streams' times, and that stream BINDS it. Phases declared to run at once (an overlap
  set) take the largest of their summed work on each stream.
- THE LAUNCH'S FLOOR is the larger of two: the SMs' own streams' phase floors summed in sequence, and each device stream's
  work over the whole launch (the CTAs need not pass a phase together, so HBM one SM leaves idle another may use). The
  stream of the larger term binds the launch, and the idle check reads its family.

## A kernel's gate

    load("//bazel:floor.bzl", "kernel_floor")
    kernel_floor(name = "decode_step", cell = "<a central cell>", rates = "@warpline//:warpline/facts/cards/h100-80gb-hbm3.json",
                 runs = ["<the stamped run's run.manifest.json>", "<the profiled run's run.manifest.json>"])

A kernel's WORK is a FUNCTION of its cell (Blake, 2026-11-28: "so we convert to real function"): `measure/floors/<name>_work.py`'s
`work(cell)`, from the central cell's facts (`@fsla_cells//:cells.bzl`'s `CELLS`: its sizes, its routing, its names) to the
kernel's `warpline-work/1` object, its amounts computed. A cell the function cannot price (a routing or a size no measured price
covers) is refused by the function in words, never priced at a guess. `kernel_floor` makes three targets in `measure/floors/`
(every kernel's gate lives there):

- `<name>_cell`: the cell's facts as JSON (`<name>.cell.json`), the object the work function is called with.
- `<name>_bound`: warpline's `warpline_floor_bound`, the build action that calls the work function (`<name>_work:work`, from
  `//measure/floors:works`) with the cell and prices the work at the card's rates (`warpline-rates/1`) into the FLOOR and into
  the expected BAND of each profiled counter (warpline's floor, `floor.COUNTERS`), and writes the bound declarations: at most
  `FACTOR` (1.15) x the launch floor and at least the floor, both on `FIGURE` (`launch/grid_ns`, the span of every CTA's
  launch at once, since the work declared is the launch's), the kernel present, the idle check, and each counter within its
  band. Its output group `floor` is the floor's text.
- `<name>_floor`: warpline's `warpline_compare_test`, the bound over the kernel's run manifests on that cell, judged as one. A
  refusal names the figure, the floor and the binding stream, or the counter, the work's count and UNDER-DECLARED (the kernel
  does work the function does not declare) or OVER-DECLARED.

fsla writes no comparison: the work function and this wiring are its part, and the pricing and the judging are warpline's
(Blake, 2026-11-28: a kernel's work is a function of its cell, which warpline prices into the floor and each counter's band
and judges; the floor loop is not done until a kernel's declared work is checked against its profiled run).

## <a id="the-runs"></a>The runs

A gate's runs are `warpline run`'s run manifests (warpline's form, kept as it writes them): a STAMPED run's (`warpline run
--stamps`: the launch, the window, the roles' phases), which the time and the idle check read, and a PROFILED run's (`warpline
run --profile` with the metrics the floor prints, `warpline.floor.metrics`: the counters), which the bands read. A stamped run
that is also profiled is timed under the profiler's conditions, so the two are separate runs of the same build on the same cell.
Each is stored with its run's record and read by the gate from the pinned data ([the stored record](#the-stored-record)). No
kernel's run manifests on a perf cell are stored yet: each gate is owed until they are ([the obligation](#the-obligation)).

A library kernel's runs on a perf cell are one PERF-CELL ROW, a build of a device action (`bazel/perf_run.bzl`'s `perf_run`:
`bazel build //measure/floors:<name>.perf_run.store`, declared in `measure/floors/BUILD.bazel`). Its needs are sm_90a with the
device and its counters (`sm_90a`, `gpu_exclusive`, `gpu_counters`: the measurements' rule), so Bazel routes it to a platform
that serves them and the router places it on a provider; a machine that serves none refuses it by name. The action lays out the
files it is handed as a tree (the library, its stamped variant, the tree's Python) and runs `tools/perf_run.py run <arm> <cell>
-o DIR` ([`tools/perf_run.py`](../../../tools/perf_run.py)) there with the graph's Nsight Compute, in one session on the card,
under the device (the platform's, or this machine's GPU lock); its output is the runs as a SAMPLE DIRECTORY at
`<name>.perf_run`'s label, which the store step stores (`<name>.perf_run.store`). The arm is built on the central cell as a
timing entry builds it (`measure.provider.timed`). The row's inputs hold THE STATIC MANIFESTS of both builds (`//:static_manifest`,
the shipped build's, and `//:static_manifest_stamped`, the stamped variant's, each its SASS gate's), so the row runs only on builds
whose checkers passed, and its sample keeps them as parts, `static/shipped/` and `static/stamped/`, beside the runs (Blake,
2026-11-26: the static manifest is what a store keeps beside a run's). The run makes three things, in order:
- THE PROFILED RUN, of the shipped build, in `DIR/profiled`. The arm's first launch runs outside the region and one launch inside
  it (`cudaProfilerStart` and `cudaProfilerStop` through torch), under `warpline run --profile`. The metrics are those the
  kernel's floor on the cell expects: `warpline.floor.metrics` of `measure/floors/<stem>_work.py`, the stem the arm's or
  `--work`'s (`entmax_solve`'s `factor_forward`); for a kernel no work function prices yet, warpline's standard counters
  (`perf_run(standard = True)`, `warpline.floor.metrics()`), the counts its work function is then written against. Each launch the region captured is written as its run manifest,
  `DIR/profiled/launch<i>.run.manifest.json` (`tools/perf_run.py`'s `write_manifests`: each launch's rows read as its kernel's only launch).
- THE PLAIN TWIN'S TIMES, `DIR/plain.times.json`. Each kernel's median device time over `--reps` calls of the shipped build,
  read from torch's profiler.
- THE STAMPED RUN, of the stamped variant, in `DIR/stamped`. The stamped variant is `//:library_stamped`, the library built
  under `--//:stamped`, which compiles in each library kernel's launch edges
  ([`common/trace.md`](../common/trace.md#the-stamped-variant)). The production build carries none, and its clock gate refuses
  any clock read but the clock instrument's (Blake, 2026-11-29: "i thought they are supposed to generally eb controlled by a
  compile flag so in actual prod they arent used"). The run is made by `warpline run --stamps`. Its task first takes the
  stamped variant's own times over the same calls, then makes one call with the rows bound. Each stamped launch's record,
  `DIR/stamped/records/launch<i>.record.json`, is written by warpline's host writer. Its `twin` holds the plain kernel's time
  and the stamped kernel's, measured in this session. Its run manifest, `DIR/stamped/launch<i>.run.manifest.json`
  (`run-manifest --record R --place K`), is placed at the profiled launch of the same function and ordinal, so the gate judges
  the two runs as one kernel. That manifest's `launch/grid_ns` is the figure the bound is on.

THE ROWS (`measure/floors/BUILD.bazel`): `entmax_solve` (the solve's launches, the two forward solves' gates), `entmax_backward`
(the solve and its backward, `measure/subjects.py`'s `entmax_backward`: the two backward solves' gates), `decode_step` (decode's
step on the one layer cell with decode steps at this pin, `layer-alt-entmax1.5-16x16-T128-h2-dec8-fp32`, standard counters) and
`carry_plan` (the planning launch on `carry-alt-k4-256x256-T65536`, standard counters). A row's stamped records are its
kernel's trace: `bazel run //tools:lab -- trace <row>.perf_run [--sample DIR | --data DIR]` reads each stamped launch's record
of the newest stored sample (or an unstored one), its CTAs' launch edges ([lab.md](lab.md#trace)).

A gate's `<name>.stamped.run.manifest.json` and `<name>.profiled.run.manifest.json` are its kernel's launch's two manifests.
warpline judges the twin, and fsla compares nothing. One gap is warpline's at the pinned commit: a twin is read by `merge`
(which flags it) and by `summary` over several records, but not by `run-manifest`, so a kernel's floor gate does not see its
stamped run's twin. The library kernels' records carry only the launch's edges, with no window, and `python -m warpline set`
compares variants by their windows, so it cannot take them either. Until a run manifest carries the twin as a figure a bound
names, the twin is in the stored record and nothing judges it.

Decode's step has a further gap: its work function prices a routing of fixed live
digits (`k<N>`), and the central cells the step runs on (a layer cell with decode steps) are entmax and softmax routings,
which it refuses, so its profiled run there takes `--metrics` and no bound judges it until a cell both hold exists.

## <a id="the-stored-record"></a>The stored record

A library kernel's gate names its ROW, not files (`kernel_floor(row = "<row>", kernel = "<function>")`): its runs are the newest
stored sample of the row's record, `@fsla//measure/floors:<row>.perf_run` (the producing target's label, Blake 2026-11-27: "a
record's key is the label"), in the pinned data (MODULE.bazel's `environment.data`, `@fsla_data//:records`). `stored_runs`
(bazel/floor.bzl, `bazel/stored_runs.py`) is the build action that reads it: the record's files alone (by the label's path in
the store) are its inputs; the newest sample is the greatest run id whose index says `ok`; in it the kernel's launch (its
`ordinal`th, by the function its manifest's kernel place names) is copied from the stamped run and from the profiled run to
`<name>.stamped.run.manifest.json` and `<name>.profiled.run.manifest.json`, which the test judges. The gate never reruns the
GPU: a new sample is judged once it is stored and the data pin moves to the commit that holds it. A record the pinned data
does not hold, or a sample with no launch of the kernel, is refused by name; while that holds the gate is `manual`.

## <a id="the-idle-check"></a>The idle check

§28.2's phase between barriers that idles the binding stream: the floor writes warpline's `idle` declaration beside the bound,
the phases (`role/phase`, as the run manifest's `roles/<role>/phases/<phase>` names them) in which the binding stream's
family (`hbm`, `l2`, `shared`, `tensor`, `issue`) has declared work or a declared overlap with a phase that has some, and the
`serial` phases, each with the reason no overlapped form exists within the resources. A measured phase in neither is refused,
and so is a declared phase the run does not measure. What it cannot see: whether two roles' phases declared to overlap ran at
once. A run manifest's phases carry their cycles, share, jitter and hold, each in its own role's window, and no start on one
frame; a phase's start on the scope's one window (`roles/<role>/phases/<phase>/start`, the roles' windows aligned on one
anchor) is what the run manifest would need for the check to refuse a declared overlap that did not happen.

## <a id="the-obligation"></a>The obligation

`tools/coverage.json`'s `floor` obligation ([`coverage.md`](coverage.md)): a kernel points at its gate's test,
`//measure/floors:<name>_floor`, which `tools/lint/coverage.py` resolves to a `kernel_floor(name = "<name>"` call in
`measure/floors/BUILD.bazel`, or it is `owed` or `exempt` with its reason. Beside it are the rest of a kernel's warpline setup
([coverage.md](coverage.md#warpline-setup)): `manifest` and `stamps`, which every library kernel meets at the build, `runs`
(its row) and `stored` (its row's sample at the pin). Today every kernel owes the floor, and every row's sample is owed.
The carry's planning launch has its row and no work function: its search's work is its data's (its cycles measured, its
SASS-priced prediction missed 2.3 to 3.0 times, [`../carry_plan/carry_plan_kernel.md`](../carry_plan/carry_plan_kernel.md#budget)),
so its row takes the standard counters, which its work function is then written against. Decode's step has its
work function ([`measure/floors/decode_step_work.py`](../../../measure/floors/decode_step_work.py), read in
[`decode_floor.md`](../decode/decode_floor.md)) and no stored run manifests on a perf cell. The entmax family's four solves
(`factor_forward_work.py`, `factor_backward_work.py`, `softmax_forward_work.py`, `softmax_backward_work.py`, their launches on a
cell `entmax_plan.py`'s, on `layer-alt-entmax1.5-64x64-T2048`) have their work functions and their gates, `manual` while the run manifests they name are owed
(one H100 hold: `perf_run`'s runs, the stamped variant's among them): each declares its bytes and its warp instructions by class, read block by block from its
arm's SASS (`bazel build //csrc/fsla:<unit>_sass`) on the path the cell takes, since warpline's counters hold
`sm__inst_executed.sum` on every profiled run, and each refuses a cell or an arm it has no counted path for. Each states its
L2-residency risk: at those cells a launch's bytes fit the H100's L2. The three stamp and clock kernels are exempt: one tiny
launch, no stream to bound.

## <a id="its-own-test"></a>Its own test

`measure/floors/`'s `wiring` is the gate on a kernel of the test's (`wiring_work.py`: 1 MiB from HBM a token of its cell, on
`carry-alt-k4-16x16-T64`'s 64 tokens) at a test card's rates (`wiring.rates.json`: one SM, 10 bytes a nanosecond), judged over
a stamped run inside the line (`wiring.run.manifest.json`) and a profiled run whose counters are the work's
(`wiring.profiled.run.manifest.json`); `tests/unit/test_floor_gate.py` evaluates the macro file as Bazel does and holds its
arguments (the cell's facts, the work function, the factor, the figure, the test's manifests), decode's work function on its
cells (`decode_floor.md`'s table), each library kernel's gate (its work function, its perf cell, its owed runs, `manual`),
the entmax family's plan and work on their perf cell counted by hand, and, through warpline's floor and checkers, that a run over the line
(`wiring.over.run.manifest.json`), a run under the floor and a run that counts twice the bytes the work declares are refused.
