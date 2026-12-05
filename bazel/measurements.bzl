"""A KERNEL'S MEASUREMENTS (docs/guides/floors.md#a-kernels-measurements), declared next to the kernel by one macro: `:time` (the
iterative run and the canonical time: a devtools timing session over the kernel's timing entry, printed by `bazel build`,
stored by `.store`), `:inspect` (one warpline session over the plain and the coarse-stamped library, for debugging and
inspection) and `:floor` (the gate on the stored `:time`). Each of `:time` and `:inspect` is a target a clock of `clocks`:
the card's own clock (`None`: the unsuffixed target, served anywhere, Modal for the fast loop) and each locked level
(`.<mhz>`: `gpu_clock_lock` at that level, served where a lock is), `.clocks` building them all."""

load("//bazel:defs.bzl", "device_session", "instrument")
load("//bazel:floor.bzl", "kernel_time_floor")
load("//bazel:lines.bzl", "library_lines")

#: what a kernel's timing needs: the timing architecture and the device to itself
TIME_NEEDS = ["sm_90a", "gpu_exclusive"]
#: what its inspection needs beside them: the profiler's counters
INSPECT_NEEDS = TIME_NEEDS + ["gpu_counters"]

def _suffix(clock):
    return "" if clock == None else ".%d" % clock

def kernel_measurements(arm, cell, kernel, regions, work, clocks = [None], owed = None, reps = 30, data = []):
    """`:time`, `:inspect` (a target a clock each) and `:floor` of the kernel `arm` on the central cell `cell`.

    Args:
      arm: the kernel's timing subject (`measure/subjects.py`), its timing entry `//measure:<arm>_<cell>`.
      cell: the central cell it is measured on.
      kernel: the kernel's name as the profiler prints it, `:inspect`'s place.
      regions: the kernel's regions file (`warpline-regions/1`), which `:inspect` groups its samples by.
      work: the kernel's work function, `<stem>_work:work`, which `:floor` prices.
      clocks: `None` (the card's own clock) and the levels to lock, MHz: a `:time` and an `:inspect` each.
      owed: why the kernel is known to be over its bound (`:floor` an owed gate).
      reps: the call's repetitions in each `:inspect` variant.
      data: what the kernel's library reads beside its own (its arm table).
    """
    library_lines(name = "lines", library = "//:library")
    for clock in clocks:
        locked = [] if clock == None else ["gpu_clock_lock"]
        device_session(
            name = "time" + _suffix(clock),
            clock = "//measure:clock",
            claim = "" if clock == None else "locked",
            clock_mhz = clock,
            entries = ["//measure:%s_%s" % (arm, cell)],
            needs = TIME_NEEDS + locked,
            split_store = True,
        )
        instrument(
            name = "inspect" + _suffix(clock),
            timeout_s = 1800,
            arguments = [arm, cell, "--kernel", kernel, "--regions", "$(rootpath %s)" % regions, "--lines", "$(rootpath :lines)",
                         "--reps", str(reps)],
            clock_mhz = clock,
            data = [
                regions,
                ":lines",
                "//:library",
                "//:library_stamped",
                "//measure:bundle_code",
                "//measure:inspect_task.py",
                "@nsight_compute//:files",
                "@nsight_compute//:ncu",
                "@warpline//:checker",
                "@warpline//:facts",
                "@warpline//:facts_files",
                "@warpline//:recorder",
                "@warpline//:shared",
                "@warpline//:warpline/_pricing.so",
            ] + data,
            keep_dir = True,
            needs = INSPECT_NEEDS + locked,
            tags = ["manual"],
            tool = "//measure:kernel_inspect.py",
        )
    native.filegroup(name = "time.clocks", srcs = [":time" + _suffix(c) for c in clocks], tags = ["manual"])
    native.filegroup(name = "inspect.clocks", srcs = [":inspect" + _suffix(c) for c in clocks], tags = ["manual"])
    kernel_time_floor(name = "floor", cell = cell, owed = owed, work = work)
