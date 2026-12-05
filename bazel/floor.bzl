"""THE FLOOR GATE (docs/guides/floors.md#a-kernels-measurements, docs/specs/performance/targets.md): a kernel's `:floor`, declared
next to it by `kernel_measurements` (bazel/measurements.bzl): the newest stored sample of its `:time` (`stored_time`, read from the
pinned data without a device), its GPU time against warpline's floor of its work function at the time's clock (`kernel_time_floor`,
`bazel/time_floor.py`), within the project's factor and not under it. fsla writes no pricing: the work function is its part, the
floor warpline's. `tools/coverage.json`'s `floor` obligation points at the test, or says why a kernel has none."""

load("@bazel_skylib//rules:write_file.bzl", "write_file")
load("@rules_python//python:defs.bzl", "py_test")
load("@fsla_devtools//bazel:defs.bzl", "environment")
load("@fsla_env//:flags.bzl", "VENV")
load("@fsla_cells//:cells.bzl", "CELLS")

#: THE LINE (docs/guides/pipelining.md): a kernel's time at most 1.15x the largest of its floors
FACTOR = "1.15"

#: THE SM CLOCK THE FLOOR IS ASKED AT, GHz (warpline's floor is a function of it): the H100's highest clock, the one its rates' table
#: was a single row's at; the bound judges each run at the clock the run ran at, and this one prices the counters' bands
CLOCK_GHZ = "1.98"

#: THE CARD THE FLOORS AND THE CARRY'S CARVE PRICE WITH: warpline's H100 card, its facts and measured rates; the carve reads it at `CLOCK_GHZ`
#: through the hardware descriptor's card header (`//hardware:card`, `plan/card.h`)
CARD = "@warpline//:warpline/facts/cards/h100-80gb-hbm3.json"

#: THE WORK FUNCTIONS: every kernel's `<name>_work.py` in measure/floors, `work(descriptor, cell)` its work on a descriptor and a cell's facts
WORKS = "//measure/floors:works"

#: THE PINNED DATA'S RECORDS (fsla-results at MODULE.bazel's `environment.data`): where a kernel's stored `:time` is read
RECORDS = "@fsla_data//:records"

def _label_path(label):
    """`@ws//pkg:name` -> `ws/pkg/name`, where the store keeps a label's samples: `fsla_devtools.results.label_path`'s rule, which
    the action's reader applies (Starlark cannot import it), here only to hand the action one record's files."""
    workspace, _, rest = label.removeprefix("@").partition("//")
    package, _, name = rest.partition(":")
    return "/".join([p for p in (workspace, package, name) if p])

def cell_facts(cell):
    """A central cell's facts (`@fsla_cells//:cells.bzl`'s `CELLS`: its sizes, routing and names), the object a work function
    is called with; a cell no central registry has fails."""
    if cell not in CELLS:
        fail("kernel_time_floor: no central cell %r (@fsla_cells//:cells.bzl)" % cell)
    return CELLS[cell]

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
