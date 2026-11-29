"""THE FLOOR GATE (KERNEL_STANDARDS section 28, CONSTITUTION's performance targets; docs/internals/tools/floor.md): a kernel's work
function on its perf cell, priced by warpline's floor at the card's rates into the floor and into each profiled counter's band, the
bound written by a build action and judged by warpline's checkers over the kernel's run manifests (`warpline run`'s, stamped and
profiled, kept with the runs' records). `kernel_floor` is the whole gate of one kernel on one cell: the cell's facts
(`<name>_cell`), the bound (`<name>_bound`, warpline's `warpline_floor_bound`) and the test (`<name>_floor`, warpline's
`warpline_compare_test`). fsla writes no comparison: the work function is its part, the judging is warpline's.
`tools/coverage.json`'s `floor` obligation points at the test, or says why a kernel has none."""

load("@bazel_skylib//rules:write_file.bzl", "write_file")
load("@fsla_devtools//bazel:defs.bzl", "DEVICE", "DEVICE_EXEC_GROUPS", "device_backend", "device_routing", "environment", "store_samples")
load("@fsla_env//:flags.bzl", "VENV")
load("@fsla_cells//:cells.bzl", "CELLS")
load("@warpline//:defs.bzl", "warpline_compare_test")
load("@warpline//:defs.bzl", "warpline_floor_bound")
load("//bazel:arms.bzl", "ARM_FAMILIES")
load("//bazel:defs.bzl", "warpline_root")

#: THE LINE (KERNEL_STANDARDS section 28): a kernel's time at most 1.15x the largest of its floors
FACTOR = "1.15"

#: the run manifest's figure the bound is on: the grid's span, every CTA's launch at once (the work declared is the launch's)
FIGURE = "launch/grid_ns"

#: THE WORK FUNCTIONS: every kernel's `<name>_work.py` in measure/floors, `work(cell)` its work on a cell's facts
WORKS = "//measure/floors:works"

#: THE COVERAGE: every field of a kernel's run manifests held by the bound or by these declarations, or waived with its reason
#: (warpline's coverage check), read with the bound as one
COVERAGE = "//measure/floors:coverage.json"

def cell_facts(cell):
    """A central cell's facts (`@fsla_cells//:cells.bzl`'s `CELLS`: its sizes, routing and names), the object a work function
    is called with; a cell no central registry has fails."""
    if cell not in CELLS:
        fail("kernel_floor: no central cell %r (@fsla_cells//:cells.bzl)" % cell)
    return CELLS[cell]

def kernel_floor(name, cell, rates, runs, **kwargs):
    """One kernel's floor gate on one perf cell.

    Args:
      name: the kernel's stem: its work function is `<name>_work:work` (measure/floors/<name>_work.py); the targets are
        `<name>_cell` (the cell's facts as JSON), `<name>_bound` (the declarations, and the floor's text in its output group
        `floor`) and `<name>_floor` (the test).
      cell: the central cell's name (`@fsla_cells//:cells.bzl`'s `CELLS`): its facts are the work function's argument.
      rates: a label of the card's rates table (`warpline-rates/1`: warpline's probes on the card, or a descriptor warpline
        ships, `@warpline//:warpline/facts/cards/h100-80gb-hbm3.json`).
      runs: labels of the kernel's run manifests on that cell (`warpline run`'s `run.manifest.json`: a stamped run's for the
        time and the phases, a profiled run's for the counters), judged as one.
      **kwargs: passed to the test (`size`, `tags`).
    """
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
        parameters = ":" + name + "_cell",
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

#: A PERF-CELL RUN'S NEEDS (the measurements' rule, Blake 2026-11-29): the stamped run's launch edges and the twin's times need the
#: lab's architecture with the device to itself, its profiled run the counters too -- one session on one card, so one need set
_PERF_RUN_NEEDS = ["sm_90a", "gpu_exclusive", "gpu_counters"]

def _tree_entry(f):
    """A file at its path in the row's tree (fsla-devtools' instrument list): the main repository's files alone."""
    return [f.short_path, f.path]

def _perf_run_impl(ctx):
    out = ctx.actions.declare_directory(ctx.label.name)
    own = device_backend(ctx)
    env = environment(ctx, ctx.attr._venv)
    files = depset(transitive = [t[DefaultInfo].files for t in ctx.attr._tree] + [ctx.attr._stamped[DefaultInfo].files])
    listing = ctx.actions.args()
    listing.set_param_file_format("multiline")
    listing.add_all(files, map_each = _tree_entry)
    tables = []
    for target, path in ctx.attr._tables.items():
        found = target[DefaultInfo].files.to_list()
        if len(found) != 1:
            fail("%s: %s names %d files, not one" % (ctx.label, target.label, len(found)))
        listing.add_all([path, found[0]])
        tables += found
    files_list = ctx.actions.declare_file(ctx.label.name + ".files")
    ctx.actions.write(files_list, listing)
    stamped = [f for f in ctx.files._stamped if f.basename == "_C.abi3.so"]
    if len(stamped) != 1:
        fail("%s: the stamped variant holds %d `_C.abi3.so`, not one" % (ctx.label, len(stamped)))
    package, warpline = warpline_root(ctx, ctx.attr._warpline)
    args = ctx.actions.args()
    args.add(ctx.file._tool)
    args.add_all(["sample", ctx.attr.arm, ctx.attr.cell, "--out", out.path, "--files", files_list])
    args.add("--stamped", stamped[0].short_path.rsplit("/fsla_cu13/", 1)[0])
    args.add_all(["--label", "@%s//%s:%s" % (ctx.attr.workspace, ctx.label.package, ctx.label.name), "--stamp", ctx.file.stamp])
    args.add("--ncu", ctx.file._ncu)
    args.add("--reps", str(ctx.attr.reps))
    if ctx.attr.work:
        args.add("--work", ctx.attr.work)
    if ctx.attr.metrics:
        args.add("--metrics", ",".join(ctx.attr.metrics))
    ctx.actions.run(
        executable = env.tool,
        arguments = [args],
        inputs = depset([ctx.file._tool, files_list, ctx.file.stamp, ctx.file._ncu, env.key] + warpline + ctx.files._ncu_files +
                        ctx.files._facts + own.inputs + tables, transitive = [files]),
        outputs = [out],
        env = own.env | {"FSLA_WARPLINE_PYTHON": package.dirname.removesuffix("/warpline")},
        exec_group = DEVICE,
        mnemonic = "PerfRun",
        progress_message = "Running %{label}'s perf-cell runs on its platform",
    )
    return [DefaultInfo(files = depset([out]))]

_perf_run = rule(
    implementation = _perf_run_impl,
    exec_groups = DEVICE_EXEC_GROUPS,
    attrs = {
        "arm": attr.string(mandatory = True, doc = "the arm launched on the cell (`measure.provider.timed`)"),
        "cell": attr.string(mandatory = True, doc = "the central cell"),
        "work": attr.string(doc = "the work function's stem whose floor names the metrics (default: the arm's)"),
        "metrics": attr.string_list(doc = "the metrics in place of the floor's (a cell its work function does not price)"),
        "reps": attr.int(default = 20, doc = "the calls each twin's time is the median of (`tools/perf_run.py`'s `REPS`)"),
        "stamp": attr.label(mandatory = True, allow_single_file = True, doc = "the workspace's stamp, the commit the sample names"),
        "workspace": attr.string(mandatory = True, doc = "the module's name: the sample is stored at `@<workspace>//<package>:<name>`"),
        "_tool": attr.label(default = "//tools:perf_run.py", allow_single_file = True),
        #: what the runs import, laid out as the tree they run in: the library and its package, the tree's Python the arm is built
        #: by, the work functions, and the tools the runs read
        "_tree": attr.label_list(default = ["//:library", "//:package", "//measure:bundle_code", "//measure/floors:works",
                                            "//tools:perf_run_sources"]),
        "_stamped": attr.label(default = "//:library_stamped"),
        #: the arm tables, where `measure/provider.py` reads a tree's (as a timing bundle lays them out)
        "_tables": attr.label_keyed_string_dict(
            default = {"//csrc/fsla:%s_table" % family: "build/generated/%s_arms.py" % family for family in ARM_FAMILIES},
            allow_files = True,
        ),
        "_warpline": attr.label(default = "@warpline//:warpline"),
        "_facts": attr.label(default = "@warpline//:facts_files"),
        "_ncu": attr.label(default = "@nsight_compute//:ncu", allow_single_file = True, cfg = config.exec(DEVICE)),
        "_ncu_files": attr.label(default = "@nsight_compute//:files", cfg = config.exec(DEVICE)),
        "_venv": attr.label(default = VENV),
    },
    doc = "A library kernel's perf-cell runs as a device action (`tools/perf_run.py sample`): the profiled run, the twin's times " +
          "and the stamped run in one session on the card its needs route it to, written as a sample directory.",
)

def perf_run(name, arm, cell, work = None, metrics = [], timeout_s = 1800):
    """A PERF-CELL ROW (docs/internals/tools/floor.md#the-runs), `manual`: `<name>.perf_run`, the device action (`_PERF_RUN_NEEDS`)
    whose output is the runs' sample directory, at its own label; and `<name>.perf_run.store`, the store step over it (fsla-devtools'
    `store_samples`). A machine that serves no platform for the needs refuses it by name."""
    _perf_run(
        name = name + ".perf_run",
        arm = arm,
        cell = cell,
        work = work,
        metrics = metrics,
        stamp = "//measure/lab:stamp",
        workspace = native.module_name(),
        tags = ["manual"],
        **device_routing(name + ".perf_run", _PERF_RUN_NEEDS, timeout_s)
    )
    store_samples(name = name + ".perf_run.store", samples = [":%s.perf_run" % name], venv = VENV)
