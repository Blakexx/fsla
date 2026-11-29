"""THE LAB'S EXPERIMENTS AS THE GRAPH'S TARGETS (docs/internals/tools/lab.md#graph): each `measure/lab/experiments/<name>.cu` is compiled by
the graph's own CUDA rule (`bazel/cuda.bzl`'s `cuda_unit`, the rule that builds the library) for sm_90a -- as one unit, or a unit a kernel it
parts out and its host's (`kernel_units`, docs/internals/tools/lab.md#units) -- and linked into its binary; the graph's disassemblers read
each unit's object once (`tools/lab_facts.py`); and the checks -- the SASS checker, the notices' ledger, the declarations'
(`tools/lab_check.py`) -- are validation actions over those files, a unit's over its own kernels and the experiment's over every unit's
verdict, so a refusal fails the build. Each experiment's RUN TARGET, `<name>.run`, is the lab (`tools/lab.py`) with that build in its
runfiles: it runs and stores the experiment, or reads its build, and runs no compiler, no disassembler and no nested build."""

load("@rules_cc//cc:defs.bzl", "cc_binary")
load("@fsla_devtools//bazel:defs.bzl", "python_inputs")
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
    files, checked = [binary, units, stated], []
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

        #: THE UNIT'S CHECKS: the lab's check over its kernels alone; its verdict names them, which the experiment's check reads
        verdict = ctx.actions.declare_file("%s.kernels" % prefix)
        check = ctx.actions.args()
        check.add(ctx.file._check)
        check.add("--built", binary.dirname)
        check.add("--experiment", ctx.label.name)
        check.add("--arch", _ARCH)
        check.add("--unit", at)
        check.add("--expect", stated)
        check.add("--verdict", verdict)
        ctx.actions.run(
            executable = ctx.file._python,
            arguments = [check],
            inputs = python_inputs(ctx.attr._python, [stated, ctx.file.source, ctx.file._check, ctx.file._rules] + parts.values() + ctx.files._lab_sources + warpline),
            outputs = [verdict],
            env = env,
            mnemonic = "LabCheck",
            progress_message = "Checking %s's code against what it declares" % unit.label.name,
        )
        files += parts.values()
        checked.append(verdict)

    #: THE CHECKS, a validation: the experiment's own over every unit's verdict (a declaration that names none of its kernels, its
    #: source's); a refusal fails the build with the lab's text, and `--norun_validations` builds the target without them (the
    #: lab's other commands print the findings themselves)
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
        OutputGroupInfo(_validation = depset([verdict])),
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

def lab_experiment(name, src, includes = [], deps = [], kernel_units = 0):
    """The lab experiment `name` (`src`, its source): its units, its binary, the outputs the lab reads and its run target
    `<name>.run` (the package's `:stamp`, `workspace_stamp`, the commit its records name). `includes`: the sources of
    other experiments it includes by name (`call_pair` is built of two others'). `deps`: the kernels' headers it includes beyond the
    harness's own (`//csrc/fsla:harness_headers`), so that an edit to a kernel's header rebuilds only the experiments that name it.
    `kernel_units`: how many kernels the source parts out (`lab.cuh`'s `LAB_HOST`): the source is compiled once a kernel, each unit
    `-DFSLA_LAB_UNIT=<k>` its kernel alone, and once more as the host's unit (`FSLA_LAB_UNIT` 0), all linked into the one binary, so
    the kernels compile, are read and are checked in parallel; none (0), the source is one unit, as it is written."""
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
    #: repetition of its binary under the graph's compute-sanitizer (pinned with nvcc, the sanitizer lane's) and the GPU lock, its
    #: grid one CTA under racecheck (its host memory grows with the CTAs it tracks), killed at the test's timeout -- a device
    #: fault a run cannot place is placed there by kernel, access and source line (the lab compiles `-lineinfo`); never a
    #: commit's suite
    for tool in _SANITIZER_TOOLS:
        device_lane(
            name = "%s.%s" % (name, tool),
            timeout = "long",
            #: the experiment's architecture: the lane runs on an execution platform that has it
            needs = [_ARCH],
            cmd = ["python3", "-m", "fsla_devtools.locks.gpu", "--", "{compute-sanitizer}", "--tool", tool,
                   "--error-exitcode", "1", "--show-backtrace", "device", "{%s.%s}" % (name, _ARCH), "--reps", "1"] +
                  (["--blocks", "1"] if tool == "racecheck" else []),
            tools = {
                "@cuda_tools//:compute_sanitizer": "compute-sanitizer",
                ":%s.%s" % (name, _ARCH): "%s.%s" % (name, _ARCH),
            },
        )

    #: THE EXPERIMENT'S RUN TARGET: `bazel run //measure/lab:<name>.run` measures and stores it (`lab run`), and
    #: `-- <command> ...` is any other lab command that reads its build (`sass`, `ncu`, `ledger`, `waits`, `steps`)
    lab_run(
        name = name + ".run",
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
