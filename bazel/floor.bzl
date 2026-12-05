"""THE FLOOR GATE (docs/guides/pipelining.md, docs/specs/performance/targets.md; docs/guides/floors.md): a kernel's work
function on its perf cell, priced by warpline's floor at the card's rates into the floor and into each profiled counter's band, the
bound written by a build action and judged by warpline's checkers over the kernel's run manifests (`warpline run`'s, stamped and
profiled, kept with the runs' records). `kernel_floor` is the whole gate of one kernel on one cell: the cell's facts
(`<name>_cell`), the bound (`<name>_bound`, warpline's `warpline_floor_bound`) and the test (`<name>_floor`, warpline's
`warpline_compare_test`). fsla writes no comparison: the work function is its part, the judging is warpline's.
`tools/coverage.json`'s `floor` obligation points at the test, or says why a kernel has none. A library kernel's run manifests are
the NEWEST STORED SAMPLE of its perf-cell row's record (bazel/perf_run.bzl's `perf_run`), read from the pinned data by
`stored_runs`: the gate judges what the store holds and never reruns the GPU."""

load("@bazel_skylib//rules:write_file.bzl", "write_file")
load("@rules_python//python:defs.bzl", "py_test")
load("@fsla_devtools//bazel:defs.bzl", "environment")
load("@fsla_env//:flags.bzl", "VENV")
load("@fsla_cells//:cells.bzl", "CELLS")
load("@warpline//:defs.bzl", "warpline_compare_test")
load("@warpline//:defs.bzl", "warpline_floor_bound")

#: THE LINE (docs/guides/pipelining.md): a kernel's time at most 1.15x the largest of its floors
FACTOR = "1.15"

#: THE SM CLOCK THE FLOOR IS ASKED AT, GHz (warpline's floor is a function of it): the H100's highest clock, the one its rates' table
#: was a single row's at; the bound judges each run at the clock the run ran at, and this one prices the counters' bands
CLOCK_GHZ = "1.98"

#: THE CARD THE FLOORS AND THE CARRY'S CARVE PRICE WITH: warpline's H100 card, its facts and measured rates; the carve reads it at `CLOCK_GHZ`
#: through the hardware descriptor's card header (`//hardware:card`, `plan/card.h`)
CARD = "@warpline//:warpline/facts/cards/h100-80gb-hbm3.json"

#: the run manifest's figure the bound is on: the grid's span, every CTA's launch at once (the work declared is the launch's)
FIGURE = "launch/grid_ns"

#: THE WORK FUNCTIONS: every kernel's `<name>_work.py` in measure/floors, `work(descriptor, cell)` its work on a descriptor and a cell's facts
WORKS = "//measure/floors:works"

#: THE COVERAGE: every field of a kernel's run manifests held by the bound or by these declarations, or waived with its reason
#: (warpline's coverage check), read with the bound as one
COVERAGE = "//measure/floors:coverage.json"

#: THE PINNED DATA'S RECORDS (fsla-results at MODULE.bazel's `environment.data`): where a perf-cell row's samples are read
RECORDS = "@fsla_data//:records"

def _label_path(label):
    """`@ws//pkg:name` -> `ws/pkg/name`, where the store keeps a label's samples: `fsla_devtools.results.label_path`'s rule, which
    the action's reader applies (Starlark cannot import it), here only to hand the action one record's files."""
    workspace, _, rest = label.removeprefix("@").partition("//")
    package, _, name = rest.partition(":")
    return "/".join([p for p in (workspace, package, name) if p])

def _stored_runs_impl(ctx):
    #: the record's files alone, by its label's path in the store, so the action's inputs are one row's samples
    tail = "/records/%s/" % _label_path(ctx.attr.record)
    files = [f for f in ctx.files._records if tail in "/" + f.short_path]
    listing = ctx.actions.args()
    listing.set_param_file_format("multiline")
    listing.add_all(files)
    listed = ctx.actions.declare_file(ctx.label.name + ".files")
    ctx.actions.write(listed, listing)
    args = ctx.actions.args()
    args.add(ctx.file._tool)
    args.add_all(["--record", ctx.attr.record, "--kernel", ctx.attr.kernel, "--ordinal", str(ctx.attr.ordinal), "--files", listed])
    args.add("--stamped", ctx.outputs.stamped)
    args.add("--profiled", ctx.outputs.profiled)
    env = environment(ctx, ctx.attr._venv)
    ctx.actions.run(
        #: the environment's interpreter (its launcher, with its runfiles): the results store's reader
        executable = env.tool,
        arguments = [args],
        inputs = [ctx.file._tool, ctx.file._kernels, listed, env.key] + files,
        outputs = [ctx.outputs.stamped, ctx.outputs.profiled],
        mnemonic = "FslaStoredRuns",
        progress_message = "Reading %{label}'s newest stored runs",
    )
    return [DefaultInfo(files = depset([ctx.outputs.stamped, ctx.outputs.profiled]))]

stored_runs = rule(
    implementation = _stored_runs_impl,
    attrs = {
        "record": attr.string(mandatory = True, doc = "the record's label: the perf-cell row's own, `@fsla//measure/floors:<row>.perf_run`"),
        "kernel": attr.string(mandatory = True, doc = "the kernel's function (`tools/kernels.py`'s name)"),
        "ordinal": attr.int(default = 0, doc = "the kernel's launch among its launches in a call"),
        "stamped": attr.output(mandatory = True, doc = "the stamped run's manifest of the launch"),
        "profiled": attr.output(mandatory = True, doc = "the profiled run's manifest of the launch"),
        "_records": attr.label(default = RECORDS),
        "_tool": attr.label(default = "//bazel:stored_runs.py", allow_single_file = True),
        "_kernels": attr.label(default = "//tools:kernels.py", allow_single_file = True),
        "_venv": attr.label(default = VENV),
    },
    doc = "A kernel's run manifests from the newest stored sample of its perf-cell row's record in the pinned data " +
          "(`bazel/stored_runs.py`): the launch of the kernel in its stamped run and in its profiled run. A record the data does " +
          "not hold is refused by name.",
)

def cell_facts(cell):
    """A central cell's facts (`@fsla_cells//:cells.bzl`'s `CELLS`: its sizes, routing and names), the object a work function
    is called with; a cell no central registry has fails."""
    if cell not in CELLS:
        fail("kernel_floor: no central cell %r (@fsla_cells//:cells.bzl)" % cell)
    return CELLS[cell]

def kernel_floor(name, cell, rates, runs = None, row = None, kernel = None, ordinal = 0, clock_ghz = CLOCK_GHZ, descriptor = None, **kwargs):
    """One kernel's floor gate on one perf cell.

    Args:
      name: the kernel's stem: its work function is `<name>_work:work` (measure/floors/<name>_work.py); the targets are
        `<name>_cell` (the cell's facts as JSON), `<name>_bound` (the declarations, and the floor's text in its output group
        `floor`) and `<name>_floor` (the test).
      cell: the central cell's name (`@fsla_cells//:cells.bzl`'s `CELLS`): its facts are the work function's argument.
      rates: a label of the card's rates table (`warpline-rates/2`: warpline's probes on the card, or a descriptor warpline
        ships, `@warpline//:warpline/facts/cards/h100-80gb-hbm3.json`).
      runs: labels of the kernel's run manifests on that cell (`warpline run`'s `run.manifest.json`: a stamped run's for the
        time and the phases, a profiled run's for the counters), judged as one: a test's own files (`wiring`).
      row: in place of `runs`, the kernel's perf-cell row in this package (`perf_run(name = row)`, on `cell`): its runs are the
        newest stored sample of the row's record (`@<module>//<package>:<row>.perf_run`), read from the pinned data
        (`stored_runs`, `<name>_runs`: `<name>.stamped.run.manifest.json` and `<name>.profiled.run.manifest.json`).
      clock_ghz: the SM clock (GHz) the counters' bands are priced at (`CLOCK_GHZ`); a run is judged at its own.
      descriptor: a JSON file, the kernel's descriptor, the work function's first argument beside the cell (none: `{}`).
      kernel: with `row`, the kernel's function (`tools/kernels.py`'s name) whose launch is read; `ordinal` its launch in a call.
      **kwargs: passed to the test (`size`, `tags`).
    """
    if (runs == None) == (row == None):
        fail("kernel_floor %s: give exactly one of runs (a test's own files) and row (a perf-cell row's stored record)" % name)
    if row != None:
        if kernel == None:
            fail("kernel_floor %s: a row's record holds every launch of its arm, so `kernel` names the one judged" % name)
        stored_runs(
            name = name + "_runs",
            record = "@%s//%s:%s.perf_run" % (native.module_name(), native.package_name(), row),
            kernel = kernel,
            ordinal = ordinal,
            stamped = name + ".stamped.run.manifest.json",
            profiled = name + ".profiled.run.manifest.json",
            tags = kwargs.get("tags", []),
        )
        runs = [name + ".stamped.run.manifest.json", name + ".profiled.run.manifest.json"]
    write_file(
        name = name + "_cell",
        out = name + ".cell.json",
        content = [json.encode(cell_facts(cell))],
    )
    warpline_floor_bound(
        name = name + "_bound",
        work_function = "%s_work:work" % name,
        deps = [WORKS],
        rates = rates,
        clock_ghz = clock_ghz,
        parameters = ":" + name + "_cell",
        descriptor = descriptor,
        factor = FACTOR,
        figure = FIGURE,
        reason = "the perf cell %s" % cell,
    )
    warpline_compare_test(
        name = name + "_floor",
        manifests = runs,
        declare = [":" + name + "_bound", COVERAGE],
        **kwargs
    )

def _stored_time_impl(ctx):
    #: the record's files alone, by its label's path in the store, so the action's inputs are one record's samples
    tail = "/records/%s/" % _label_path(ctx.attr.record)
    files = [f for f in ctx.files._records if tail in "/" + f.short_path]
    listing = ctx.actions.args()
    listing.set_param_file_format("multiline")
    listing.add_all(files)
    listed = ctx.actions.declare_file(ctx.label.name + ".files")
    ctx.actions.write(listed, listing)
    env = environment(ctx, ctx.attr._venv)
    args = ctx.actions.args()
    args.add_all(["-I", ctx.file._tool, "--record", ctx.attr.record, "--files", listed, "--out", ctx.outputs.out])
    ctx.actions.run(
        executable = env.tool,
        arguments = [args],
        inputs = [ctx.file._tool, listed, env.key] + files,
        outputs = [ctx.outputs.out],
        mnemonic = "FslaStoredTime",
        progress_message = "Reading %{label}'s newest stored time",
    )
    return [DefaultInfo(files = depset([ctx.outputs.out]))]

stored_time = rule(
    implementation = _stored_time_impl,
    attrs = {
        "record": attr.string(mandatory = True, doc = "the record's label: the kernel's `:time`, `@fsla//<package>:time`"),
        "out": attr.output(mandatory = True, doc = "the stored time, JSON (`bazel/stored_time.py`)"),
        "_records": attr.label(default = RECORDS),
        "_tool": attr.label(default = "//bazel:stored_time.py", allow_single_file = True),
        "_venv": attr.label(default = VENV),
    },
    doc = "A kernel's time from the newest stored sample of its `:time` record in the pinned data (`bazel/stored_time.py`): " +
          "the session's one member's median and the clock it ran at. A record the data does not hold is refused by name.",
)

def kernel_time_floor(name, work, cell, rates = CARD, factor = FACTOR, owed = None, **kwargs):
    """A kernel's floor gate on its stored `:time` (docs/guides/floors.md#a-kernels-measurements), declared in the kernel's own
    package next to its `:time`: `<name>` the test, `<name>.time.json` the stored time, `<name>.cell.json` the cell's facts.

    Args:
      name: the test (`floor`).
      work: the kernel's work function, `<stem>_work:work` (measure/floors/<stem>_work.py).
      cell: the central cell its `:time` runs on (`@fsla_cells//:cells.bzl`'s `CELLS`).
      rates: the card's facts and rates (`CARD`).
      factor: the project's factor over the floor (`FACTOR`).
      owed: why the kernel is known to be over its bound: the gate then passes while it is over and fails once it is
        within, so a kernel that arrives flips it (`bazel/time_floor.py`'s `--owed`).
      **kwargs: passed to the test (`size`, `tags`).
    """
    stored_time(
        name = name + "_time",
        record = "@%s//%s:time" % (native.module_name(), native.package_name()),
        out = name + ".time.json",
        tags = kwargs.get("tags", []),
    )
    write_file(
        name = name + "_cell",
        out = name + ".cell.json",
        content = [json.encode(cell_facts(cell))],
    )
    py_test(
        name = name,
        srcs = [Label("//bazel:time_floor.py")],
        main = Label("//bazel:time_floor.py"),
        args = [
            "--time",
            "$(rootpath :%s.time.json)" % name,
            "--work",
            work,
            "--rates",
            "$(rootpath %s)" % rates,
            "--cell",
            "$(rootpath :%s.cell.json)" % name,
            "--factor",
            factor,
        ] + (["--owed", "'%s'" % owed.replace("'", "")] if owed else []),
        data = [":%s.time.json" % name, ":%s.cell.json" % name, rates],
        deps = [Label("@warpline//:checker"), Label(WORKS)],
        **kwargs
    )
