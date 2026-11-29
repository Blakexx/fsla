"""THE FLOOR GATE (KERNEL_STANDARDS section 28, CONSTITUTION's performance targets; docs/internals/tools/floor.md): a kernel's work
function on its perf cell, priced by warpline's floor at the card's rates into the floor and into each profiled counter's band, the
bound written by a build action and judged by warpline's checkers over the kernel's run manifests (`warpline run`'s, stamped and
profiled, kept with the runs' records). `kernel_floor` is the whole gate of one kernel on one cell: the cell's facts
(`<name>_cell`), the bound (`<name>_bound`, warpline's `warpline_floor_bound`) and the test (`<name>_floor`, warpline's
`warpline_compare_test`). fsla writes no comparison: the work function is its part, the judging is warpline's.
`tools/coverage.json`'s `floor` obligation points at the test, or says why a kernel has none."""

load("@bazel_skylib//rules:write_file.bzl", "write_file")
load("@fsla_cells//:cells.bzl", "CELLS")
load("@warpline//:defs.bzl", "warpline_compare_test")
load("@warpline//:defs.bzl", "warpline_floor_bound")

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
