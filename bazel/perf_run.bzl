"""A PERF-CELL ROW (docs/guides/floors.md#the-runs): a library kernel's perf-cell runs as one device action, routed by its
needs, its runs a sample directory the store step stores, the static manifests of both builds beside them -- the record a kernel's
floor gate (`bazel/floor.bzl`'s `kernel_floor`) reads, the newest stored sample at the row's label (`stored_runs`)."""

load("@bazel_skylib//lib:unittest.bzl", "analysistest", "asserts")
load("@fsla_devtools//bazel:defs.bzl", "DEVICE", "DEVICE_EXEC_GROUPS", "device_backend", "device_routing", "environment", "store_samples")
load("@fsla_env//:flags.bzl", "VENV")
load("//bazel:arms.bzl", "ARM_FAMILIES")
load("//bazel:defs.bzl", "VARIANT_SWITCHES", "warpline_root")

#: A PERF-CELL RUN'S NEEDS (the measurements' rule, Blake 2026-11-29): the stamped run's launch edges and the twin's times need the
#: timing architecture with the device to itself, its profiled run the counters and the card's clock held by the worker too (the
#: profiler leaves the clocks as they are) -- one session on one card, so one need set
_PERF_RUN_NEEDS = ["sm_90a", "gpu_exclusive", "gpu_counters", "gpu_clock_lock"]

#: WHERE THE PRICING PRIMITIVE'S LIBRARY IS IN THE TREE: warpline's `pricing.py` looks for `_pricing.so` beside itself, but a built
#: file is under the build's output tree, never beside the package's sources, so the row stages it here and names it
#: (`WARPLINE_PRICING_LIB`, `--pricing`)
_PRICING_IN_TREE = "warpline_lib/_pricing.so"

PerfRunTree = provider(
    doc = "a row's tree: every file its device action takes to lay out and run the floor step, and the arguments it starts `tools/perf_run.py sample` with",
    fields = {
        "inputs": "the depset of files the action reads: the tree's, the tables, the pricing library, warpline's package and facts, the static manifests, the stamp",
        "argv": "the arguments of `tools/perf_run.py sample` but the output's (`--out`) and the profiler's (`--ncu`)",
        "warpline_python": "the directory that holds warpline's `warpline` package (`FSLA_WARPLINE_PYTHON`), relative to the action's directory",
    },
)

def _tree_entry(f):
    """A file at its path in the row's tree (fsla-devtools' instrument list): the main repository's files alone."""
    return [f.short_path, f.path]

def _runfile(ctx, f):
    """A file's path in a test's runfiles."""
    return f.short_path[3:] if f.short_path.startswith("../") else ctx.workspace_name + "/" + f.short_path

def _perf_run_tree_impl(ctx):
    """THE ROW'S TREE and the arguments of its run, made once for both the device action and the test that lays the same files out
    (`tests/unit/test_perf_run_tree.py`): the files as the tree's list, the arguments, and a manifest of the inputs with their paths."""
    variants = ctx.attr.variants
    if len(ctx.attr.variant_libs) != 4 * len(variants):
        fail("%s: %d variants name %d targets, not four each" % (ctx.label, len(variants), len(ctx.attr.variant_libs)))
    built = [ctx.attr.variant_libs[4 * i:4 * i + 4] for i in range(len(variants))]
    files = depset(transitive = [t[DefaultInfo].files for t in ctx.attr._tree] + [ctx.attr._works_data[DefaultInfo].default_runfiles.files] + [ctx.attr._stamped[DefaultInfo].files] +
                                [t[DefaultInfo].files for four in built for t in four[:2]])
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

    #: the pricing library, at the tree path the floor's import is told (a built file is never beside warpline's sources)
    listing.add_all([_PRICING_IN_TREE, ctx.file._pricing])
    files_list = ctx.actions.declare_file(ctx.label.name + ".files")
    ctx.actions.write(files_list, listing)
    stamped = [f for f in ctx.files._stamped if f.basename == "_C.abi3.so"]
    if len(stamped) != 1:
        fail("%s: the stamped variant holds %d `_C.abi3.so`, not one" % (ctx.label, len(stamped)))
    package, warpline = warpline_root(ctx, ctx.attr._warpline)
    argv = [ctx.attr.arm, ctx.attr.cell, "--files", files_list.path, "--pricing", _PRICING_IN_TREE]
    argv += ["--stamped", stamped[0].short_path.rsplit("/fsla_cu13/", 1)[0]]
    for variant, four in zip(variants, built):
        found = [[f for f in t[DefaultInfo].files.to_list() if f.basename == "_C.abi3.so"] for t in four[:2]]
        if len(found[0]) != 1 or len(found[1]) != 1:
            fail("%s: variant %s's libraries hold %d and %d `_C.abi3.so`, not one each" % (ctx.label, variant, len(found[0]), len(found[1])))
        argv += ["--variant", "%s=%s,%s" % (variant, found[0][0].short_path.rsplit("/fsla_cu13/", 1)[0], found[1][0].short_path.rsplit("/fsla_cu13/", 1)[0])]
    argv += ["--label", "@%s//%s:%s" % (ctx.attr.workspace, ctx.label.package, ctx.attr.row), "--stamp", ctx.file.stamp.path]
    argv += ["--reps", str(ctx.attr.reps)]
    if ctx.attr.work:
        argv += ["--work", ctx.attr.work]
    if ctx.attr.standard:
        argv.append("--standard")
    for section in ctx.attr.sections:
        argv += ["--section", section]

    #: THE STATIC MANIFESTS, the shipped build's and the stamped variant's (each its SASS gate's, a built architecture each): inputs
    #: of the row, so it runs only on builds their checkers passed, and parts of its sample, kept beside its run manifests
    static = []
    for target, variant in ctx.attr._static.items():
        for f in target[DefaultInfo].files.to_list():
            argv += ["--static", "%s=%s" % (variant, f.path)]
            static.append(f)

    #: a variant's static manifests, its plain build's as `<variant>` and its stamped build's as `stamped_<variant>`
    for variant, four in zip(variants, built):
        for target, part in [(four[2], variant), (four[3], "stamped_" + variant)]:
            for f in target[DefaultInfo].files.to_list():
                argv += ["--static", "%s=%s" % (part, f.path)]
                static.append(f)
    inputs = depset([files_list, ctx.file.stamp, ctx.file._pricing] + warpline + ctx.files._facts + tables + static, transitive = [files])
    warpline_python = package.dirname.removesuffix("/warpline")
    manifest = ctx.actions.declare_file(ctx.label.name + ".json")
    ctx.actions.write(manifest, json.encode({
        "argv": argv,
        "warpline_python": warpline_python,
        "arm": ctx.attr.arm,
        "cell": ctx.attr.cell,
        "work": ctx.attr.work,
        "standard": ctx.attr.standard,
        "inputs": [[f.path, _runfile(ctx, f)] for f in inputs.to_list()],
    }))
    return [
        #: the manifest and every input as the target's files: a test tier takes its data's files, not their runfiles
        DefaultInfo(files = depset([manifest], transitive = [inputs])),
        PerfRunTree(inputs = inputs, argv = argv, warpline_python = warpline_python),
    ]

_perf_run_tree = rule(
    implementation = _perf_run_tree_impl,
    attrs = {
        "arm": attr.string(mandatory = True),
        "cell": attr.string(mandatory = True),
        "row": attr.string(mandatory = True, doc = "the row's name, whose label the sample is stored at"),
        "work": attr.string(),
        "standard": attr.bool(),
        "sections": attr.string_list(doc = "a stall census row's profiler sections, collected beside the floor's metrics"),
        "variants": attr.string_list(),
        "variant_libs": attr.label_list(doc = "four targets a variant, in `variants`' order: its library, its stamped library, and the static manifests of each"),
        "reps": attr.int(default = 20),
        "stamp": attr.label(mandatory = True, allow_single_file = True),
        "workspace": attr.string(mandatory = True),
        #: what the runs import, laid out as the tree they run in: the library and its package, the tree's Python the arm is built
        #: by, the work functions and the planner's host tool the carry's run (measure/floors/carry_work.py), and the tools the
        #: runs read
        "_tree": attr.label_list(default = ["//:library", "//:package", "//measure:bundle_code", "//measure/floors:works",
                                            "//csrc/fsla:plan_tool", "//tools:perf_run_sources"]),
        #: the work functions' DATA (`py_library`'s `data` is runfiles, which a tree's files do not take): every file they read -- the
        #: producer's solve passes beside produce_work.py, the carry's planning budget, the planner's tool -- staged at its path
        "_works_data": attr.label(default = "//measure/floors:works"),
        "_stamped": attr.label(default = "//:library_stamped"),
        #: the two builds' static manifests, by the variant each is stored as (`static/<variant>/` of the sample)
        "_static": attr.label_keyed_string_dict(default = {"//:static_manifest": "shipped", "//:static_manifest_stamped": "stamped"}),
        #: the arm tables, where `measure/provider.py` reads a tree's (as a timing bundle lays them out)
        "_tables": attr.label_keyed_string_dict(
            default = {"//csrc/fsla:%s_table" % family: "build/generated/%s_arms.py" % family for family in ARM_FAMILIES},
            allow_files = True,
        ),
        "_warpline": attr.label(default = "@warpline//:warpline"),
        "_facts": attr.label(default = "@warpline//:facts_files"),
        #: the pricing primitive the floor prices through (warpline's Python binds it: `warpline/pricing.py`)
        "_pricing": attr.label(default = "@warpline//:warpline/_pricing.so", allow_single_file = True),
    },
    doc = "A perf-cell row's tree: its files, the arguments of its run, and a manifest of its inputs for the test that lays the same tree out on a CPU.",
)

def _perf_run_impl(ctx):
    out = ctx.actions.declare_directory(ctx.label.name)
    own = device_backend(ctx)
    env = environment(ctx, ctx.attr._venv)
    tree = ctx.attr.tree[PerfRunTree]
    args = ctx.actions.args()
    args.add(ctx.file._tool)
    args.add("sample")
    args.add_all(tree.argv)
    args.add_all(["--out", out.path, "--ncu", ctx.file._ncu])
    ctx.actions.run(
        executable = env.tool,
        arguments = [args],
        inputs = depset([ctx.file._tool, ctx.file._ncu, env.key] + ctx.files._ncu_files + own.inputs, transitive = [tree.inputs]),
        outputs = [out],
        env = own.env | {"FSLA_WARPLINE_PYTHON": tree.warpline_python},
        exec_group = DEVICE,
        mnemonic = "PerfRun",
        progress_message = "Running %{label}'s perf-cell runs on its platform",
    )
    return [DefaultInfo(files = depset([out]))]

_perf_run = rule(
    implementation = _perf_run_impl,
    exec_groups = DEVICE_EXEC_GROUPS,
    attrs = {
        "tree": attr.label(mandatory = True, providers = [PerfRunTree], doc = "the row's tree (`_perf_run_tree`): the files and arguments the action runs"),
        "_tool": attr.label(default = "//tools:perf_run.py", allow_single_file = True),
        "_ncu": attr.label(default = "@nsight_compute//:ncu", allow_single_file = True, cfg = config.exec(DEVICE)),
        "_ncu_files": attr.label(default = "@nsight_compute//:files", cfg = config.exec(DEVICE)),
        "_venv": attr.label(default = VENV),
    },
    doc = "A library kernel's perf-cell runs as a device action (`tools/perf_run.py sample`): the profiled run, the twin's times " +
          "and the stamped run in one session on the card its needs route it to, written as a sample directory.",
)

def perf_run(name, arm, cell, work = None, standard = False, variants = [], sections = [], timeout_s = 1800):
    """A PERF-CELL ROW (docs/guides/floors.md#the-runs), `manual`: `<name>.perf_run`, the device action (`_PERF_RUN_NEEDS`)
    whose output is the runs' sample directory, at its own label; and `<name>.perf_run.store`, the store step over it (fsla-devtools'
    `store_samples`). A machine that serves no platform for the needs refuses it by name. The profiled run's metrics are the floor's
    of the work function `work` (default: the arm's), or warpline's standard counters (`standard`) for a kernel no work function
    prices on its cell. A STALL CENSUS row names profiler `sections` its profiled run collects beside them (`SourceCounters`: each
    SASS line's stall samples by reason, a source page a launch; `WarpStateStats`). The calling package defines `:stamp`
    (`workspace_stamp`), the commit the sample names."""
    if standard and work:
        fail("perf_run %s: the standard counters stand in place of a work function's" % name)
    for variant in variants:
        if variant not in VARIANT_SWITCHES:
            fail("perf_run %s: no build variant %s (the variants: %s)" % (name, variant, ", ".join(VARIANT_SWITCHES)))
    #: the row's tree and its run's arguments (`_perf_run_tree`), which the device action takes and the CPU test lays out (`tests/unit/test_perf_run_tree.py`)
    _perf_run_tree(
        name = name + ".perf_run_tree",
        arm = arm,
        cell = cell,
        row = name + ".perf_run",
        work = work,
        standard = standard,
        sections = sections,
        variants = variants,
        variant_libs = ["//:%s%s" % (kind, variant) for variant in variants for kind in ("library_", "library_stamped_", "static_manifest_", "static_manifest_stamped_")],
        stamp = ":stamp",
        workspace = native.module_name(),
        tags = ["manual"],
        visibility = ["//tests:__pkg__", "//tests/unit:__pkg__"],
    )
    _perf_run(
        name = name + ".perf_run",
        tree = ":%s.perf_run_tree" % name,
        tags = ["manual"],
        **device_routing(name + ".perf_run", _PERF_RUN_NEEDS, timeout_s)
    )
    store_samples(name = name + ".perf_run.store", samples = [":%s.perf_run" % name], venv = VENV)

def _perf_run_inputs_impl(ctx):
    env = analysistest.begin(ctx)
    actions = [a for a in analysistest.target_actions(env) if a.mnemonic == "PerfRun"]
    asserts.equals(env, 1, len(actions), "the row has one PerfRun action")
    inputs = {f.short_path: True for f in actions[0].inputs.to_list()}
    for want in ctx.attr.inputs:
        asserts.true(env, [p for p in inputs if p.endswith("/" + want) or p == want], "the perf_run action's inputs lack %s" % want)
    return analysistest.end(env)

_perf_run_inputs_test = analysistest.make(_perf_run_inputs_impl, attrs = {"inputs": attr.string_list()})

def perf_run_inputs_test(name, row, inputs, **kwargs):
    """THE ROW'S ACTION CARRIES WHAT ITS FLOOR STEP READS (`inputs`, file names): the pricing primitive (`_pricing.so`), the producer's
    solve passes (`produce.passes.json`) and the carry's planning budget, none of which a tree's files carry on their own."""
    _perf_run_inputs_test(name = name, target_under_test = row, inputs = inputs, **kwargs)
