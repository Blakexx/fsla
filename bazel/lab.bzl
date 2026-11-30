"""THE LAB'S EXPERIMENTS AS THE GRAPH'S TARGETS (docs/internals/tools/lab.md#graph): each `measure/lab/experiments/<name>.cu` is compiled by
the graph's own CUDA rule (`bazel/cuda.bzl`'s `cuda_unit`, the rule that builds the library) for sm_90a -- as one unit, or a unit a kernel it
parts out and its host's (`kernel_units`, docs/internals/tools/lab.md#units) -- and linked into its binary; the graph's disassemblers read
each unit's object once (`tools/lab_facts.py`); and the checks -- the SASS checker, the notices' ledger, the declarations'
(`tools/lab_check.py`) -- are validation actions over those files, a unit's over its own kernels and the experiment's over every unit's
verdict, so a refusal fails the build. Each experiment's ROWS (`lab_row`, docs/internals/tools/lab.md#rows) are device actions routed by
their needs, whose outputs are its measurements and its record a sample directory, and the store step that stores it; its TIMED ROWS
(`lab_session`, docs/internals/tools/lab.md#timed) are fsla-devtools' timing entries, timed by a session that is a device action; its RUN TARGET,
`<name>.lab`, is the lab (`tools/lab.py`) with that build in its runfiles, which reads it. None runs a compiler, a disassembler or a nested
build."""

load("@bazel_skylib//rules:common_settings.bzl", "BuildSettingInfo")
load("@rules_cc//cc:defs.bzl", "cc_binary")
load("@fsla_devtools//bazel:defs.bzl", "DEVICE", "DEVICE_EXEC_GROUPS", "CellInfo", "device_backend", "device_routing", "device_session", "environment", "python_inputs", "store_samples", "timing_bundle", "timing_entry")
load("@fsla_env//:flags.bzl", "VENV")
load("//bazel:cuda.bzl", "cuda_unit")
load("//bazel:defs.bzl", "device_lane", "lab_run", "warpline_root")

#: the lab's architecture: the one of this tree (`tools/lab.py`'s `ARCH`), and `lab.cuh`'s `kLabBuild` compute capability (`hardware/registry.py`'s
#: `cc_of`: x 10, as `__CUDA_ARCH__` reads it)
_ARCH = "sm_90a"
_CC = "900"

#: the experiment's compile: the lab's own flags. ptxas's own options the build switches on (`ptxas --help`, passed through nvcc's
#: `-Xptxas`): the warning where a function spills registers to local memory, the warning where a function uses local memory (its
#: stack frame's size in the text) and the verbose per-function summary
_COPTS = [
    "-O3",
    "-std=c++20",
    "-DFSLA_LAB_CC=" + _CC,
    "-lineinfo",
    "-Xptxas",
    "--warn-on-spills,--warn-on-local-memory-usage,--verbose",
    "--expt-relaxed-constexpr",
]

#: a unit's compile beside the others': a template kernel's host stub, which whole-program compilation gives internal linkage
#: (nvcc's `--static-global-template-stub`, true by default), linked by the name the host's launches declare (`extern template`)
_UNIT_COPTS = ["--static-global-template-stub=false"]

#: the compute-sanitizer tools an experiment's lanes run it under (`<name>.<tool>`)
_SANITIZER_TOOLS = ["memcheck", "racecheck", "synccheck", "initcheck"]

#: what the facts action writes beside the binary, each `<name>.<arch>.<part>` (`tools/lab.py`'s `PARTS`)
_FACTS = ["cubin", "sass", "usage", "graph", "lines", "names", "toolkit"]

def _lab_experiment_impl(ctx):
    stem = "%s.%s" % (ctx.label.name, _ARCH)
    binary = ctx.executable.binary
    if binary.basename != stem:
        fail("%s: its binary is %s, not %s" % (ctx.label, binary.basename, stem))
    package, warpline = warpline_root(ctx, ctx.attr._warpline)
    env = {"FSLA_WARPLINE_PYTHON": package.dirname.removesuffix("/warpline")}
    tools = [ctx.file._cuobjdump, ctx.file._nvdisasm, ctx.file._cuxxfilt, ctx.file._nvcc]
    units = ctx.actions.declare_file("%s.units" % stem)
    ctx.actions.write(units, "%d\n" % len(ctx.attr.units))

    #: WHAT THE BINARY STATES (`--expect`, which runs nothing: its expectations, budgets, exemptions), read once: the checks
    #: read it, so a unit's check keys on what the experiment states and its own unit's files, never on the binary
    stated = ctx.actions.declare_file("%s.expect" % stem)
    ctx.actions.run_shell(
        inputs = [binary],
        outputs = [stated],
        command = "\"$1\" --expect > \"$2\"",
        arguments = [binary.path, stated.path],
        mnemonic = "LabExpect",
        progress_message = "What %s states of its kernels" % ctx.label.name,
    )
    files, checked, manifests = [binary, units, stated], [], []
    for at, unit in enumerate(ctx.attr.units):
        #: a unit's files: the host's (unit 0) `<stem>.<part>`, kernel unit k's `<stem>.unit<k>.<part>` (`tools/lab.py`'s `Built`)
        prefix = stem if at == 0 else "%s.unit%d" % (stem, at)
        ptxas = unit[OutputGroupInfo].ptxas_reports.to_list()
        objects = unit[DefaultInfo].files.to_list()
        if len(ptxas) != 1 or len(objects) != 1:
            fail("%s: its unit %s compiles %d sources, not one" % (ctx.label, unit.label, len(ptxas)))
        parts = {part: ctx.actions.declare_file("%s.%s" % (prefix, part)) for part in _FACTS + ["ptxas"]}
        ctx.actions.run_shell(
            inputs = [ptxas[0]],
            outputs = [parts["ptxas"]],
            command = "cp \"$1\" \"$2\"",
            arguments = [ptxas[0].path, parts["ptxas"].path],
            mnemonic = "LabDiagnostics",
            progress_message = "The diagnostics of %s's compile" % unit.label.name,
        )

        #: THE FACTS: the graph's disassemblers over the unit's object, once
        args = ctx.actions.args()
        args.add(ctx.file._facts)
        args.add("--object", objects[0])
        args.add("--ptxas", parts["ptxas"])
        args.add("--cuobjdump", ctx.file._cuobjdump)
        args.add("--nvdisasm", ctx.file._nvdisasm)
        args.add("--cuxxfilt", ctx.file._cuxxfilt)
        args.add("--nvcc", ctx.file._nvcc)
        for part in _FACTS:
            args.add("--" + part, parts[part])
        ctx.actions.run(
            executable = ctx.file._python,
            arguments = [args],
            inputs = python_inputs(ctx.attr._python, [objects[0], parts["ptxas"], ctx.file._facts, ctx.file._checked, ctx.file._toolchains] + tools + warpline),
            outputs = [parts[part] for part in _FACTS],
            env = env,
            mnemonic = "LabFacts",
            progress_message = "Reading %s's code with the graph's disassemblers" % unit.label.name,
        )

        #: THE UNIT'S CHECKS: the lab's check over its kernels alone; its verdict names them, which the experiment's check reads, and
        #: its STATIC MANIFEST is what it judged (warpline's, KERNEL_STANDARDS #stepped-component), which a row's record keeps
        verdict = ctx.actions.declare_file("%s.kernels" % prefix)
        manifest = ctx.actions.declare_file("%s.manifest.json" % prefix)
        check = ctx.actions.args()
        check.add(ctx.file._check)
        check.add("--built", binary.dirname)
        check.add("--experiment", ctx.label.name)
        check.add("--arch", _ARCH)
        check.add("--unit", at)
        check.add("--expect", stated)
        check.add("--verdict", verdict)
        check.add("--manifest", manifest)
        ctx.actions.run(
            executable = ctx.file._python,
            arguments = [check],
            inputs = python_inputs(ctx.attr._python, [stated, ctx.file.source, ctx.file._check, ctx.file._rules] + parts.values() + ctx.files._lab_sources + warpline),
            outputs = [verdict, manifest],
            env = env,
            mnemonic = "LabCheck",
            progress_message = "Checking %s's code against what it declares" % unit.label.name,
        )
        files += parts.values()
        checked.append(verdict)
        manifests.append(manifest)

    #: THE CHECKS, a validation: the experiment's own over every unit's verdict (a declaration that names none of its kernels, its
    #: source's), and the units' static manifests beside it; a refusal fails the build with the lab's text, and `--norun_validations`
    #: builds the target without them (the lab's other commands print the findings themselves)
    verdict = ctx.actions.declare_file("%s.check" % stem)
    check = ctx.actions.args()
    check.add(ctx.file._check)
    check.add("--built", binary.dirname)
    check.add("--experiment", ctx.label.name)
    check.add("--arch", _ARCH)
    check.add("--expect", stated)
    check.add("--verdict", verdict)
    check.add_all("--checked", checked)
    ctx.actions.run(
        executable = ctx.file._python,
        arguments = [check],
        inputs = python_inputs(ctx.attr._python, [stated, units, ctx.file.source, ctx.file._check, ctx.file._rules] + checked + ctx.files._lab_sources + warpline),
        outputs = [verdict],
        env = env,
        mnemonic = "LabCheck",
        progress_message = "Checking %s whole against what it declares" % ctx.label.name,
    )
    return [
        DefaultInfo(files = depset(files), runfiles = ctx.runfiles(files = files)),
        OutputGroupInfo(_validation = depset([verdict] + manifests), manifest = depset(manifests)),
    ]

_lab_experiment = rule(
    implementation = _lab_experiment_impl,
    attrs = {
        "binary": attr.label(mandatory = True, executable = True, cfg = "target", doc = "the experiment's binary, linked from its units"),
        "units": attr.label_list(mandatory = True, doc = "the experiment's compiles (`cuda_unit`, one source each), the host's first: each is read and checked by actions of its own"),
        "source": attr.label(mandatory = True, allow_single_file = [".cu"], doc = "the experiment's source, which its checks read (its header, its comments)"),
        "_facts": attr.label(default = "//tools:lab_facts.py", allow_single_file = True),
        "_checked": attr.label(default = "//tools:checked.py", allow_single_file = True),
        "_toolchains": attr.label(default = "//tools:toolchains.py", allow_single_file = True),
        "_check": attr.label(default = "//tools:lab_check.py", allow_single_file = True),
        "_lab_sources": attr.label(default = "//tools:lab_sources"),
        "_rules": attr.label(default = "//:docs/rules.json", allow_single_file = True),
        "_warpline": attr.label(default = "@warpline//:checker"),
        "_cuobjdump": attr.label(default = "@cuda_tools//:bin/cuobjdump", allow_single_file = True, cfg = "exec"),
        "_nvdisasm": attr.label(default = "@cuda_tools//:bin/nvdisasm", allow_single_file = True, cfg = "exec"),
        "_cuxxfilt": attr.label(default = "@cuda_tools//:bin/cu++filt", allow_single_file = True, cfg = "exec"),
        "_nvcc": attr.label(default = "@cuda_tools//:bin/nvcc", allow_single_file = True, cfg = "exec"),
        "_python": attr.label(default = "@fsla_env//:python", allow_single_file = True, cfg = "exec"),
    },
    doc = "One lab experiment's outputs: its binary, and beside it, a unit at a time, what the graph's disassemblers read of the unit (the " +
          "cubin, the listings, the demangled names, the toolkit's version) and the compile's diagnostics; its checks are the target's validation.",
)

#: A LAB ROW (docs/internals/tools/lab.md#rows): a build of device actions routed by their needs (fsla-devtools' README.md#gpu-routing;
#: the measurements' rule, Blake 2026-11-29): the timed repetitions and the traced rows' stamps need the lab's architecture with the
#: device to itself, the profiler's counts add its counters and the card's clock held by the worker (the profiler leaves the
#: clocks as they are, `tools/lab.py`'s PROFILE_CLOCK); no timed row locks the clock and none needs a quiet host
TIMED_NEEDS = [_ARCH, "gpu_exclusive"]
_COUNTED_NEEDS = [_ARCH, "gpu_exclusive", "gpu_counters", "gpu_clock_lock"]

#: each action's stated timeout, seconds (the router places a step on a provider whose box outlives it): the timed run's kill
#: timeout (`--timeout`, 900) and a margin; a profiled run replays every kernel once a counter group
_TIMED_TIMEOUT_S = 1200
_COUNTED_TIMEOUT_S = 1800

#: the row's settings, build flags of `//measure/lab` (measure/lab/BUILD.bazel): each is in the actions' keys, so a row held
#: to another grid or condition is another row and a new take is a new sample
_ROW_SETTINGS = {
    "_reps": "//measure/lab:reps",
    "_blocks": "//measure/lab:blocks",
    "_force": "//measure/lab:force",
    "_variant": "//measure/lab:variant",
    "_no_counters": "//measure/lab:no_counters",
    "_metrics": "//measure/lab:metrics",
    "_take": "//measure/lab:take",
}

def _setting(ctx, name):
    return getattr(ctx.attr, name)[BuildSettingInfo].value

def _row_attrs():
    return {name: attr.label(default = label) for name, label in _ROW_SETTINGS.items()} | {
        "experiment": attr.label(mandatory = True, providers = [OutputGroupInfo], doc = "the experiment's target (`lab_experiment`)"),
        "source": attr.label(mandatory = True, allow_single_file = [".cu"], doc = "its source: its QUESTION, read into the record"),
        "stamp": attr.label(mandatory = True, allow_single_file = True, doc = "the workspace's stamp, the commit the record names"),
        "record": attr.string(mandatory = True, doc = "the label the record is stored at: `@<workspace>//<package>:<name>.run`"),
        "_lab": attr.label(default = "//tools:lab.py", allow_single_file = True),
        "_sources": attr.label(default = "//tools:lab_row_sources", doc = "what the lab's driver imports in a row's action"),
        "_warpline": attr.label(default = "@warpline//:warpline"),
        "_venv": attr.label(default = VENV),
    }

def _row_action(ctx, command, out, extra, inputs, device = None):
    """`tools/lab.py <command>` over the experiment's build, into `out`: on the environment's interpreter, handed the build,
    the stamp and the record's label as a run target is; a device action where `device` is its platform's backend."""
    name = ctx.attr.experiment.label.name
    binary = [f for f in ctx.files.experiment if f.basename == "%s.%s" % (name, _ARCH)]
    if len(binary) != 1:
        fail("%s: %s builds no %s.%s" % (ctx.label, ctx.attr.experiment.label, name, _ARCH))
    package, warpline = warpline_root(ctx, ctx.attr._warpline)
    env = environment(ctx, ctx.attr._venv)
    args = ctx.actions.args()
    args.add(ctx.file._lab)
    args.add_all(["--built", binary[0].dirname, "--stamp", ctx.file.stamp, "--label", ctx.attr.record, name, command])
    args.add("--out", out.path)
    args.add_all(extra)
    ctx.actions.run(
        #: the environment's interpreter (its launcher, with its runfiles): torch, fsla-devtools' store contract and locks
        executable = env.tool,
        arguments = [args],
        inputs = depset([ctx.file._lab, ctx.file.source, ctx.file.stamp, env.key] + warpline + inputs + (device.inputs if device else []),
                        transitive = [ctx.attr.experiment[DefaultInfo].files, ctx.attr._sources[DefaultInfo].files]),
        outputs = [out],
        env = (device.env if device else {}) | {"FSLA_WARPLINE_PYTHON": package.dirname.removesuffix("/warpline")},
        exec_group = DEVICE if device else None,
        mnemonic = "LabRow" + command.capitalize(),
        progress_message = "%s: %s" % ("Measuring %{label} on its platform" if device else "Writing %{label}'s record", command),
    )

def _lab_device_impl(ctx):
    out = ctx.actions.declare_directory(ctx.label.name)
    extra, inputs = ["--take", _setting(ctx, "_take") or "0"], []
    if ctx.attr.command in ("timed", "counted"):
        extra += ["--blocks", str(_setting(ctx, "_blocks"))]
    if ctx.attr.command == "timed":
        extra += ["--reps", str(_setting(ctx, "_reps")), "--timed-rows", str(ctx.attr.timed_rows)] + (["--force"] if _setting(ctx, "_force") else [])
    if ctx.attr.command == "counters":
        extra += ["--metric=" + m for m in _setting(ctx, "_metrics")]
    if ctx.attr.command in ("counted", "counters"):
        extra += ["--ncu", ctx.file._ncu.path]
        inputs += ctx.files._ncu_files
    #: the experiment's checks must have passed: its verdict (the validation output) is an input of every device action
    inputs += ctx.attr.experiment[OutputGroupInfo]._validation.to_list()
    _row_action(ctx, ctx.attr.command, out, extra, inputs, device = device_backend(ctx))
    return [DefaultInfo(files = depset([out]))]

_lab_device = rule(
    implementation = _lab_device_impl,
    exec_groups = DEVICE_EXEC_GROUPS,
    attrs = _row_attrs() | {
        "command": attr.string(mandatory = True, values = ["timed", "counted", "counters"], doc = "the lab's row command the action runs"),
        "timed_rows": attr.int(doc = "the experiment's timed rows (`Bench::timed`), which its plain run must reach: its session's entries"),
        "_ncu": attr.label(default = "@nsight_compute//:ncu", allow_single_file = True, cfg = config.exec(DEVICE)),
        "_ncu_files": attr.label(default = "@nsight_compute//:files", cfg = config.exec(DEVICE)),
    },
    doc = "A lab row's device action (`lab.py timed|counted|counters`): its measurement a directory, an ordinary build output, " +
          "cached and keyed on the platform it ran on; a counters row's a sample directory.",
)

def _lab_sample_impl(ctx):
    out = ctx.actions.declare_directory(ctx.label.name)
    timed = ctx.attr.timed[DefaultInfo].files.to_list()
    extra, inputs = ["--timed", timed[0].path], timed
    if ctx.attr.counted:
        counted = ctx.attr.counted[DefaultInfo].files.to_list()
        extra += ["--counted", counted[0].path]
        inputs += counted
    else:
        extra += ["--no-counters", _setting(ctx, "_no_counters")]
    extra += ["--blocks", str(_setting(ctx, "_blocks"))] + (["--force"] if _setting(ctx, "_force") else [])
    if _setting(ctx, "_variant"):
        extra += ["--variant", _setting(ctx, "_variant")]

    #: THE BUILD'S STATIC MANIFESTS, a unit's each (its check's): the record keeps them, and refuses a part harness without
    #: them (KERNEL_STANDARDS #stepped-component)
    manifests = ctx.attr.experiment[OutputGroupInfo].manifest.to_list()
    for manifest in manifests:
        extra += ["--manifest", manifest.path]
    _row_action(ctx, "sample", out, extra, inputs + manifests + ctx.files._composed)
    return [DefaultInfo(files = depset([out]))]

_lab_sample = rule(
    implementation = _lab_sample_impl,
    attrs = _row_attrs() | {
        "timed": attr.label(mandatory = True, doc = "the row's timed action (`<name>.timed`)"),
        "counted": attr.label(doc = "the row's counted action (`<name>.counted`); none where the row declares a host that grants no counters"),
        "_composed": attr.label(default = "//tools:lab_composed", doc = "the library's sources, the lab's headers and the budgets, which tell a composed kernel's row and a part harness's (KERNEL_STANDARDS #stepped)"),
    },
    doc = "A lab row's record (`lab.py sample`): the checks again, the budgets over the counted action's counters, and the record " +
          "as a SAMPLE DIRECTORY (fsla-devtools' store_step), the build's static manifests its parts, at the label `record` names, " +
          "which the store step stores.",
)

def lab_row(name, experiment, src, timed_rows = 0, timeout_s = _TIMED_TIMEOUT_S, counted_timeout_s = _COUNTED_TIMEOUT_S):
    """THE EXPERIMENT'S ROWS (docs/internals/tools/lab.md#rows), every one `manual`: `<name>.timed` and `<name>.counted`, its device
    actions (`TIMED_NEEDS`, `_COUNTED_NEEDS`); `<name>.run`, the record they make, a sample directory at the label
    `@<workspace>//<package>:<name>.run`; `<name>.counters`, a counters row's device action, its own sample directory; and
    `<name>.store` and `<name>.counters.store`, the store step over each (fsla-devtools' `store_samples`). A machine that serves no
    platform for a row's needs refuses it by name (`no_platform_serves_<needs>`); one that mounts no store refuses its store."""
    common = {
        "experiment": experiment,
        "source": src,
        "stamp": ":stamp",
        "record": "@%s//%s:%s.run" % (native.module_name(), native.package_name(), name),
        "tags": ["manual"],
    }
    _lab_device(name = name + ".timed", command = "timed", timed_rows = timed_rows, **(common | device_routing(name + ".timed", TIMED_NEEDS, timeout_s)))
    _lab_device(name = name + ".counted", command = "counted", **(common | device_routing(name + ".counted", _COUNTED_NEEDS, counted_timeout_s)))
    _lab_device(name = name + ".counters", command = "counters", **(common | device_routing(name + ".counters", _COUNTED_NEEDS, counted_timeout_s)))
    _lab_sample(
        name = name + ".run",
        timed = ":%s.timed" % name,
        counted = select({
            "//measure/lab:counted_rows": ":%s.counted" % name,
            "//conditions:default": None,
        }),
        **common
    )
    store_samples(name = name + ".store", samples = [":%s.run" % name], venv = VENV)
    store_samples(name = name + ".counters.store", samples = [":%s.counters" % name], venv = VENV)


#: A TIMED ROW'S SESSION (docs/internals/tools/lab.md#timed; the ruling 2026-11-29 "one bare-timing path"): a launch's time is
#: read by fsla-devtools' timing session alone -- interleaved call by call in a fresh order each rep, behind its barrier, past its
#: warm-up floor, on its one stopwatch (`cuda_events`) -- never by the lab's own loop. The session is measured as a DEVICE ACTION
#: (`device_session`) on the timing needs, at the card's own clocks (the ruling 2026-11-27: a real launch's time, recorded),
#: and stored at its own label
_SESSION_TIMEOUT_S = 1800

#: THE LAB'S CELL'S DESCRIPTION, as fsla-devtools' `cell` describes one: its record (the lab's provider, `measure/lab/entry.py`'s
#: `fixture`: an experiment draws its own inputs in its binary) and the digest of the code that draws cells (`draw_digest`, the
#: pinned fsla_devtools' own), which the entry's worker checks against its own
_CELL = """
import json, sys
from fsla_devtools.cells import draw_digest
json.dump({"name": sys.argv[2], "data": "measure.lab.entry:fixture", "params": {}, "draw": draw_digest()},
          open(sys.argv[1], "w"), indent=1, sort_keys=True)
"""

def _lab_cell_impl(ctx):
    out = ctx.actions.declare_file(ctx.label.name + ".json")
    env = environment(ctx, ctx.attr._venv)
    ctx.actions.run(
        executable = env.tool,
        arguments = ["-I", "-c", _CELL, out.path, "lab-" + ctx.label.name],
        inputs = [env.key],
        outputs = [out],
        mnemonic = "LabCell",
        progress_message = "Describing the lab's cell %{label}",
    )
    return [DefaultInfo(files = depset([out])), CellInfo(name = ctx.label.name, description = out)]

lab_cell = rule(
    implementation = _lab_cell_impl,
    attrs = {"_venv": attr.label(default = VENV)},
    doc = "THE LAB'S CELL (`//measure/lab:fixture`): every lab entry's one cell, whose data is the experiment's own inputs, drawn by " +
          "its binary -- a cell's description (fsla-devtools' `CellInfo`) as the central cells' are, never its tensors.",
)

def lab_session(name, timed_rows):
    """THE EXPERIMENT'S TIMED ROWS AS TIMING ENTRIES (docs/internals/tools/lab.md#timed), every target `manual`: `<name>.bundle`, the
    experiment's binary, its verdict (`<name>.verdict`: the checks' validation output, so nothing times a binary they refuse) and the
    lab's entry executor (`measure/lab/entry.py`) as a timing bundle; `<name>.row<k>`, one entry a timed row
    (its ordinal `k`, the order `Bench::timed` reaches it), on the lab's cell; and `<name>.session`, the session over them at
    the card's own clocks, a DEVICE ACTION on the timing needs (`TIMED_NEEDS`), its worker holding the card, storing its
    sample at its own label (`@fsla//measure/lab:<name>.session`). Its rows are compared with each other inside it, one
    bundle's, so it runs at fsla-devtools' default of one process a bundle: no difference it reads crosses two bundles."""
    #: the experiment's verdict (its checks' validation output): the bundle carries it, so nothing times a binary its checks refuse
    native.filegroup(name = name + ".verdict", srcs = [":" + name], output_group = "_validation", tags = ["manual"])
    timing_bundle(
        name = name + ".bundle",
        data = [":%s.%s" % (name, _ARCH), ":%s.verdict" % name, "//measure/lab:entry_code"],
        binds = ["measure.lab.entry"],
        venv = VENV,
        python = Label("@fsla_env//:python"),
        tags = ["manual"],
    )
    entries = []
    for k in range(timed_rows):
        timing_entry(
            name = "%s.row%d" % (name, k),
            bundle = ":%s.bundle" % name,
            executor = "measure.lab.entry:timed",
            params = {"experiment": name, "row": k, "rows": timed_rows},
            cells = ["//measure/lab:fixture"],
            tags = ["manual"],
        )
        entries.append(":%s.row%d" % (name, k))
    device_session(name = name + ".session", entries = entries, needs = TIMED_NEEDS, venv = VENV, timeout_s = _SESSION_TIMEOUT_S)

def lab_experiment(name, src, includes = [], deps = [], kernel_units = 0, timed_rows = 0):
    """The lab experiment `name` (`src`, its source): its units, its binary, the outputs the lab reads and its run target
    `<name>.run` (the package's `:stamp`, `workspace_stamp`, the commit its records name). `includes`: the sources of
    other experiments it includes by name (`call_pair` is built of two others'). `deps`: the kernels' headers it includes beyond the
    harness's own (`//csrc/fsla:harness_headers`), so that an edit to a kernel's header rebuilds only the experiments that name it.
    `kernel_units`: how many kernels the source parts out (`lab.cuh`'s `LAB_HOST`): the source is compiled once a kernel, each unit
    `-DFSLA_LAB_UNIT=<k>` its kernel alone, and once more as the host's unit (`FSLA_LAB_UNIT` 0), all linked into the one binary, so
    the kernels compile, are read and are checked in parallel; none (0), the source is one unit, as it is written. `timed_rows`: the
    timed rows its binary reaches (`Bench::timed`), each a timing entry of its session (`lab_session`), which its plain run checks."""
    units = [name + "_unit"] + ["%s_unit%d" % (name, k) for k in range(1, kernel_units + 1)]
    for k, unit in enumerate(units):
        cuda_unit(
            name = unit,
            srcs = [src],
            hdrs = includes,
            archs = ["compute_90a:" + _ARCH],
            copts = _COPTS + (["-DFSLA_LAB_UNIT=%d" % k] + _UNIT_COPTS if kernel_units else []),
            deps = [
                "//csrc/fsla:harness_headers",
                ":lab_headers",
                "@warpline//:host",
                "@warpline//:run",
                "@warpline//:stamp",
            ] + deps,
        )

    #: the binary is named `<name>.<arch>`
    cc_binary(
        name = "%s.%s" % (name, _ARCH),
        deps = [":" + unit for unit in units] + ["@cuda_tools//:cuda_runtime_static"],
    )
    _lab_experiment(
        name = name,
        binary = ":%s.%s" % (name, _ARCH),
        units = [":" + unit for unit in units],
        source = src,
    )

    #: THE EXPERIMENT UNDER THE TOOLKIT'S COMPUTE-SANITIZER, a device lane a tool (`bazel test //measure/lab:<name>.<tool>`): one
    #: repetition of its binary under the graph's compute-sanitizer (pinned with nvcc, the sanitizer lane's), its worker holding the
    #: card's GPU lock, its grid one CTA under racecheck (its host memory grows with the CTAs it tracks), killed at the test's
    #: timeout -- a device
    #: fault a run cannot place is placed there by kernel, access and source line (the lab compiles `-lineinfo`); never a
    #: commit's suite
    for tool in _SANITIZER_TOOLS:
        device_lane(
            name = "%s.%s" % (name, tool),
            timeout = "long",
            #: the experiment's architecture: the lane runs on an execution platform that has it
            needs = [_ARCH],
            cmd = ["{compute-sanitizer}", "--tool", tool,
                   "--error-exitcode", "1", "--show-backtrace", "device", "{%s.%s}" % (name, _ARCH), "--reps", "1"] +
                  (["--blocks", "1"] if tool == "racecheck" else []),
            tools = {
                "@cuda_tools//:compute_sanitizer": "compute-sanitizer",
                ":%s.%s" % (name, _ARCH): "%s.%s" % (name, _ARCH),
            },
        )

    #: THE EXPERIMENT'S ROWS: `bazel build //measure/lab:<name>.store` measures it on a platform its needs route it to and stores
    #: its record (`lab_row`)
    lab_row(name = name, experiment = ":" + name, src = src, timed_rows = timed_rows)

    #: THE EXPERIMENT'S TIMED ROWS: `bazel build //measure/lab:<name>.session` times them in a session on a platform its needs
    #: route it to and stores the session's sample (`lab_session`)
    if timed_rows:
        lab_session(name = name, timed_rows = timed_rows)

    #: THE EXPERIMENT'S RUN TARGET: `bazel run //measure/lab:<name>.lab -- <command> ...`, a lab command that reads its build
    #: (`sass`, `ledger`, `waits`, `steps`)
    lab_run(
        name = name + ".lab",
        experiment = ":" + name,
        library = "@warpline//:warpline",
        stamp = ":stamp",
        workspace = native.module_name(),
    )

_CHECKED_TEST = """\
#!/bin/sh
# the lab's checks passed to build these verdicts (a check that refuses fails its action, so a verdict exists only for an experiment that passed): each is there and says so
status=0
for verdict in {verdicts}; do
  if ! test -s "$TEST_SRCDIR/_main/$verdict"; then
    echo "no verdict: $verdict" >&2
    status=1
  fi
done
exit $status
"""

def _lab_checked_test_impl(ctx):
    verdicts = []
    for experiment in ctx.attr.experiments:
        files = experiment[OutputGroupInfo]._validation.to_list()
        verdicts.extend(files)
    script = ctx.actions.declare_file(ctx.label.name + ".sh")
    ctx.actions.write(script, _CHECKED_TEST.format(verdicts = " ".join(["'%s'" % v.short_path for v in verdicts])), is_executable = True)
    return [DefaultInfo(executable = script, runfiles = ctx.runfiles(files = verdicts))]

lab_checked_test = rule(
    implementation = _lab_checked_test_impl,
    test = True,
    attrs = {"experiments": attr.label_list(mandatory = True, providers = [OutputGroupInfo], doc = "the lab's experiments (`lab_experiment`), each whose verdict (its LabCheck action's output) the test depends on")},
    doc = "The gate's lab build: depends on every experiment's verdict, so each experiment is compiled and read by the graph's disassemblers " +
          "and refused by the lab's checks in the commit that breaks it (the lab build is cached; `bazel build //measure/lab/...` runs the same).",
)
